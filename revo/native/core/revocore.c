/* revocore -- the compute core of revo's own inference engine.
 *
 * What this is for. A 30B model quantised to ~2.7 bits per weight is 10.8 GB
 * on disk. Expanding it to float32 to run it would take 120 GB, so the
 * weights have to be used exactly as they are stored: memory-mapped, packed,
 * and multiplied in that form. Everything here exists to compute
 *
 *      y = W x        with W still in its GGUF block format
 *
 * quickly, for the eight formats one real file was found to contain
 * (IQ4_XS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q4_K, Q5_K, Q6_K).
 *
 * How. Each 256-weight block is unpacked into small signed integers plus one
 * integer scale per 16 weights, the activation vector is quantised to int8,
 * and the inner product is done in integers -- 32 multiplies per instruction
 * instead of 8 -- with a single float multiply per block at the end. Rows are
 * independent, so they are spread across cores.
 *
 * The formats and their codebooks are GGUF's (see tables.h). The code is
 * revo's.
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE                  /* O_DIRECT: glibc hides it otherwise */
#endif
#include <stdint.h>
#include <stddef.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0602          /* PrefetchVirtualMemory: Windows 8 */
#endif
#include <windows.h>
#endif
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(RC_PORTABLE)
#define RC_AVX2 1
#include <immintrin.h>
#elif defined(__aarch64__) && !defined(RC_PORTABLE) && \
      defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define RC_NEON 1
#include <arm_neon.h>
#endif
/* Hand-written kernels, of either kind, are never used on trust. Each has a
 * plain-C twin (portable.h, built into this file under pc_ names), is
 * compared with it when the core loads, and is replaced by it if the two
 * disagree: selfcheck.h. */
#if defined(RC_AVX2) || defined(RC_NEON)
#define RC_SIMD 1
#define RC_TWINS 1
#endif
/* The twins give the portable build's numbers to the bit. On x86 that build
 * has no fused multiply-add, so here they are compiled without it too. */
#if defined(RC_AVX2) && defined(__clang__)
#define RC_TWINS_BEGIN _Pragma("STDC FP_CONTRACT OFF")
#define RC_TWINS_END _Pragma("STDC FP_CONTRACT DEFAULT")
#elif defined(RC_AVX2) && defined(__GNUC__)
#define RC_TWINS_BEGIN _Pragma("GCC push_options") _Pragma("GCC target(\"no-fma\")")
#define RC_TWINS_END _Pragma("GCC pop_options")
#else
#define RC_TWINS_BEGIN
#define RC_TWINS_END
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
/* wall time. Not clock(): without OpenMP (Apple's compiler) that counts
 * processor time, summed over threads */
static double pl_now(void);
#define rc_now() pl_now()
#include "tables.h"

#if defined(_WIN32)
#define RC_API_DECL __declspec(dllexport)
#else
#define RC_API_DECL __attribute__((visibility("default")))
#endif
RC_API_DECL int rc_block_elems(int type);   /* defined below; Apple's compiler
                                               refuses a call before a declaration */

#if defined(_WIN32)
#define RC_API __declspec(dllexport)
#else
#define RC_API __attribute__((visibility("default")))
#endif

enum {
    T_Q5_0 = 6, T_Q8_0 = 8, T_MXFP4 = 39,
    T_Q2_K = 10, T_IQ1_S = 19, T_IQ1_M = 29,
    T_Q4_0 = 2, T_IQ4_NL = 20, T_Q3_K = 11, T_IQ2_XXS = 16,
    T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14,
    T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ3_S = 21, T_IQ2_S = 22, T_IQ4_XS = 23
};

RC_API int rc_block_bytes(int type) {
    switch (type) {
        case T_Q5_0:    return 22;
        case T_Q8_0:    return 34;
        case T_MXFP4:   return 17;
        case T_Q4_0:    return 18;
        case T_IQ4_NL:  return 18;
        case T_Q3_K:    return 110;
        case T_IQ2_XXS: return 66;
        case T_Q2_K:    return 84;
        case T_IQ1_S:   return 50;
        case T_IQ1_M:   return 56;
        case T_Q4_K:    return 144;
        case T_Q5_K:    return 176;
        case T_Q6_K:    return 210;
        case T_IQ2_XS:  return 74;
        case T_IQ2_S:   return 82;
        case T_IQ3_XXS: return 98;
        case T_IQ3_S:   return 110;
        case T_IQ4_XS:  return 136;
        default:        return 0;
    }
}

#ifdef RC_SIMD
static void simd_boot(void);         /* checks every kernel, once: selfcheck.h */
/* --------------------------------------------------------------- dispatch
 * Which kernels are in use. 1: the hand-written one. 0: its plain-C twin,
 * because the kernel failed the check when the core loaded, was never
 * written for this processor, or was turned off (REVO_SIMD=0, REVO_NEON=0).
 * 2: the hand-written one made to give wrong answers, which only a test
 * asks for, to see the check catch it. Anything but 1 leaves the fast path
 * through one branch into a function kept out of line. */
enum { SK_QUANT, SK_QUANT32, SK_IDOT, SK_ROWK, SK_DOTF, SK_RMS, SK_IDOT16, SK_MIX, SK_EXPSUM, SK_EXP, SK_N };
static int g_sk[SK_N];
static int g_row[64];               /* row kernels, by matrix type */
#define SK_ON(i) __builtin_expect(g_sk[i] == 1, 1)
#define ROW_ON(t) __builtin_expect(g_row[(t) & 63] == 1, 1)
#endif
#ifdef RC_AVX2
/* One block, unpacked.  weight[j] = mult * sc[j/16] * q[j] + mmult * mn[j/16] */
typedef struct {
    int8_t  q[256];
    int16_t sc[16];
    int16_t mn[16];
    float   mult;
    float   mmult;
} __attribute__((aligned(32))) ublock;

static uint64_t sign64[256];     /* byte j is 0xFF when bit j is set */
static uint64_t sgn64[256];      /* byte j is -1 when bit j is set, else +1 */
static uint64_t sgn_xs[128];     /* the same, through the 7-bit sign code */
static int g_ready = 0;

RC_API int rc_init(void) {
    if (!g_ready) {
        for (int i = 0; i < 256; i++) {
            uint64_t m = 0;
            for (int j = 0; j < 8; j++)
                if (i & (1 << j)) m |= (uint64_t)0xFF << (8 * j);
            sign64[i] = m;
            sgn64[i] = (m & 0xFEFEFEFEFEFEFEFEULL) | 0x0101010101010101ULL;
        }
        for (int i = 0; i < 128; i++) sgn_xs[i] = sgn64[ksigns_iq2xs[i]];
        g_ready = 1;
    }
    __builtin_cpu_init();
    if (!(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")
          && __builtin_cpu_supports("f16c"))) return 0;
    simd_boot();
    return 1;
}
#elif defined(RC_NEON)
RC_API int rc_init(void) { simd_boot(); return 1; }
#else
RC_API int rc_init(void) { return 1; }
#endif

/* 1 = hand-written AVX2 kernels, 2 = hand-written NEON kernels, 0 = portable C */
RC_API int rc_kernels(void) {
#if defined(RC_AVX2)
    return 1;
#elif defined(RC_NEON)
    return 2;
#else
    return 0;
#endif
}


static void g_pool_threads_set(int n);
RC_API void rc_set_threads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
#else
    (void)n;
#endif
    if (n > 0) g_pool_threads_set(n);
}

static int g_pool_threads;
RC_API int rc_get_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return g_pool_threads > 0 ? g_pool_threads : 1;   /* the pool needs no OpenMP */
#endif
}

/* ------------------------------------------------------------ worker pool
 * A token is a few hundred small matrix products, each worth splitting
 * across cores but each only tens of microseconds long. Waking sleeping
 * threads costs about that much again, so most of the cores' time went on
 * waking up. These workers stay awake between products instead: they watch
 * one number and start within a fraction of a microsecond. After a short
 * while with nothing to do they go to sleep, so an idle model costs nothing.
 *
 * A job is n items cut into chunks. `state` holds the job's number and how
 * many chunks nobody has taken yet; taking one is a single compare-and-swap.
 * The caller takes chunks like everyone else, so the work finishes even if
 * no worker ever shows up. */
typedef void (*rc_pf)(void *ctx, int64_t lo, int64_t hi);

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#define cpu_relax() __builtin_ia32_pause()
#elif defined(__aarch64__)
#define cpu_relax() __asm__ __volatile__("yield")
#else
#define cpu_relax() ((void)0)
#endif

#if defined(_WIN32)
typedef CRITICAL_SECTION pl_mutex;
typedef CONDITION_VARIABLE pl_cond;
#define pl_lock(m) EnterCriticalSection(m)
#define pl_unlock(m) LeaveCriticalSection(m)
#define pl_wait(c, m) SleepConditionVariableCS(c, m, INFINITE)
#define pl_wake(c) WakeAllConditionVariable(c)
#define pl_yield() SwitchToThread()
static double pl_now(void) {
    static double inv = 0.0;
    LARGE_INTEGER t;
    if (inv == 0.0) { LARGE_INTEGER f; QueryPerformanceFrequency(&f); inv = 1.0 / (double)f.QuadPart; }
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * inv;
}
#else
#include <pthread.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif
typedef pthread_mutex_t pl_mutex;
typedef pthread_cond_t pl_cond;
#define pl_lock(m) pthread_mutex_lock(m)
#define pl_unlock(m) pthread_mutex_unlock(m)
#define pl_wait(c, m) pthread_cond_wait(c, m)
#define pl_wake(c) pthread_cond_broadcast(c)
#include <sched.h>
#define pl_yield() sched_yield()
static double pl_now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
#endif

#define PL_MAX 64
static struct {
    uint64_t state;                 /* job number << 32 | chunks not yet taken */
    int64_t done;                   /* chunks finished in this job */
    rc_pf fn; void *ctx;
    int64_t n, chunk, nchunks;
    int32_t workers;                /* how many may join this job */
    int32_t made, sleepers, busy, ready;
    double spin;                    /* seconds a worker stays awake with no work */
    pl_mutex mx; pl_cond cv;
} PL;
static int g_pool_on = 1, g_pool_yield = 1;
RC_API void rc_pool_yield(int on) { g_pool_yield = on ? 1 : 0; }

static inline int pl_take(int64_t *chunk_ix) {
    uint64_t s = __atomic_load_n(&PL.state, __ATOMIC_SEQ_CST);
    while ((uint32_t)s != 0) {
        if (__atomic_compare_exchange_n(&PL.state, &s, s - 1, 0,
                                        __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
            *chunk_ix = (int64_t)(uint32_t)s - 1;
            return 1;
        }
    }
    return 0;
}

static inline void pl_run_chunk(int64_t c) {
    const int64_t lo = c * PL.chunk;
    const int64_t hi = lo + PL.chunk < PL.n ? lo + PL.chunk : PL.n;
    PL.fn(PL.ctx, lo, hi);
    __atomic_add_fetch(&PL.done, 1, __ATOMIC_SEQ_CST);
}

#if defined(_WIN32)
static DWORD WINAPI pl_worker(LPVOID arg) {
#else
static void *pl_worker(void *arg) {
#endif
    const int id = (int)(intptr_t)arg;
#if defined(__APPLE__)
    /* macOS puts a thread on the efficiency cores unless told its work is
     * being waited for */
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    double idle_since = pl_now();
    int spins = 0;
    for (;;) {
        int64_t c;
        if (id < __atomic_load_n(&PL.workers, __ATOMIC_RELAXED) && pl_take(&c)) {
            pl_run_chunk(c);
            spins = 0;
            idle_since = 0.0;
            continue;
        }
        cpu_relax();
        if (++spins < 64) continue;
        spins = 0;
        /* A laptop that is hot or charging has most of its cores taken away
         * (measured: 8 of 12 parked), and then there are more threads here
         * than cores. A waiting thread that only spins is holding a core
         * that one with work needs, so it offers the core up: at once when
         * nobody wants it, and otherwise to the thread that does. */
        if (g_pool_yield) pl_yield();
        const double now = pl_now();
        if (idle_since == 0.0) { idle_since = now; continue; }
        if (now - idle_since < PL.spin) continue;
        /* nothing for a while: sleep until a job is published */
        pl_lock(&PL.mx);
        __atomic_add_fetch(&PL.sleepers, 1, __ATOMIC_SEQ_CST);
        while ((uint32_t)__atomic_load_n(&PL.state, __ATOMIC_SEQ_CST) == 0 ||
               id >= __atomic_load_n(&PL.workers, __ATOMIC_SEQ_CST))
            pl_wait(&PL.cv, &PL.mx);
        __atomic_sub_fetch(&PL.sleepers, 1, __ATOMIC_SEQ_CST);
        pl_unlock(&PL.mx);
        idle_since = 0.0;
    }
    return 0;
}

static void pl_start(int want) {
    if (!PL.ready) {
#if defined(_WIN32)
        InitializeCriticalSection(&PL.mx);
        InitializeConditionVariable(&PL.cv);
#else
        pthread_mutex_init(&PL.mx, NULL);
        pthread_cond_init(&PL.cv, NULL);
#endif
        const char *e = getenv("REVO_SPIN_US");
        PL.spin = (e ? atof(e) : 2000.0) * 1e-6;
        PL.ready = 1;
    }
    while (PL.made < want && PL.made < PL_MAX) {
#if defined(_WIN32)
        HANDLE h = CreateThread(NULL, 0, pl_worker, (LPVOID)(intptr_t)PL.made, 0, NULL);
        if (!h) break;
        CloseHandle(h);
#else
        pthread_t t;
        if (pthread_create(&t, NULL, pl_worker, (void *)(intptr_t)PL.made)) break;
        pthread_detach(t);
#endif
        PL.made++;
    }
}

/* fn(ctx, lo, hi) over [0, n) in chunks, on every core, returning when all
 * of it is done. Runs it here and now when there is too little to share or
 * the pool is already busy (a second caller, or a call from inside a job). */
static void rc_pfor(int64_t n, int64_t chunk, rc_pf fn, void *ctx) {
    if (n <= 0) return;
    if (chunk < 1) chunk = 1;
    const int threads = g_pool_threads > 0 ? g_pool_threads : rc_get_threads();
    int32_t zero = 0;
    if (!g_pool_on || threads <= 1 || n <= chunk ||
        !__atomic_compare_exchange_n(&PL.busy, &zero, 1, 0,
                                     __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
        fn(ctx, 0, n);
        return;
    }
#if defined(__APPLE__)
    {   /* the calling thread does a share of every job; on a Mac it too has
         * to say its work is being waited for, or it may be put on an
         * efficiency core while the workers have the fast ones. Once per
         * thread; a refusal changes nothing. */
        static __thread int qos_said = 0;
        if (!qos_said) {
            qos_said = 1;
            (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        }
    }
#endif
    if (PL.made < threads - 1) pl_start(threads - 1);
    const int64_t nch = (n + chunk - 1) / chunk;
    PL.fn = fn; PL.ctx = ctx; PL.n = n; PL.chunk = chunk; PL.nchunks = nch;
    __atomic_store_n(&PL.workers, threads - 1 < PL.made ? threads - 1 : PL.made,
                     __ATOMIC_SEQ_CST);
    __atomic_store_n(&PL.done, 0, __ATOMIC_SEQ_CST);
    const uint64_t gen = (__atomic_load_n(&PL.state, __ATOMIC_SEQ_CST) >> 32) + 1;
    __atomic_store_n(&PL.state, (gen << 32) | (uint64_t)nch, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&PL.sleepers, __ATOMIC_SEQ_CST) > 0) {
        pl_lock(&PL.mx);
        pl_wake(&PL.cv);
        pl_unlock(&PL.mx);
    }
    int64_t c;
    while (pl_take(&c)) pl_run_chunk(c);
    for (int spins = 0; __atomic_load_n(&PL.done, __ATOMIC_SEQ_CST) < nch; ) {
        cpu_relax();
        /* the last chunk may be held by a thread that lost its core */
        if (++spins >= 64) { spins = 0; if (g_pool_yield) pl_yield(); }
    }
    __atomic_store_n(&PL.busy, 0, __ATOMIC_SEQ_CST);
}

static void g_pool_threads_set(int n) { g_pool_threads = n < PL_MAX ? n : PL_MAX; }

/* 1 = the K formats' own row kernels; 0 = through the unpacker, which the
 * tests use to check the two agree */
static int g_fused_k = 1;
RC_API void rc_fused(int on) { g_fused_k = on ? 1 : 0; }

/* 0 = split work with OpenMP as before; 1 = the pool above */
RC_API void rc_pool(int on) { g_pool_on = on ? 1 : 0; }

#ifdef RC_AVX2
static inline float h2f(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return _cvtsh_ss(h);
}

/* ------------------------------------------------------------------- exp */

/* The C library's expf on this toolchain costs ~100 ns, and attention needs
 * one per (head, cached token): three million a token at a 2,000-token
 * context, which was a third of all time. This is the usual range-reduced
 * polynomial, eight at a time; relative error about 1e-7. */
static inline __m256 exp256(__m256 x) {
    x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.0f)), _mm256_set1_ps(-88.0f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    const __m256 z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_add_ps(_mm256_fmadd_ps(y, z, x), _mm256_set1_ps(1.0f));
    const __m256i n = _mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(n));
}

static inline float v_fexpf(float x) {
    return _mm256_cvtss_f32(exp256(_mm256_set1_ps(x)));
}
static float fexpf_cold(float x);
static inline float fexpf(float x) { return SK_ON(SK_EXP) ? v_fexpf(x) : fexpf_cold(x); }

static inline float siluf(float g) { return g / (1.0f + fexpf(-g)); }

RC_API void rc_exp(const float *x, int64_t n, float *y) {   /* for the tests */
    for (int64_t i = 0; i < n; i++) y[i] = fexpf(x[i]);
}

/* eight magnitudes from a codebook entry, negated where the mask says so */
static inline void put8(int8_t *dst, uint64_t grid, uint64_t mask) {
    __m128i g = _mm_cvtsi64_si128((long long)grid);
    __m128i m = _mm_cvtsi64_si128((long long)mask);
    _mm_storel_epi64((__m128i *)dst, _mm_sub_epi8(_mm_xor_si128(g, m), m));
}

/* ------------------------------------------------------------------ unpack */

static void unpack_iq2_xs(const uint8_t *p, ublock *u) {
    const uint8_t *qs = p + 2, *scales = p + 2 + 64;
    u->mult = h2f(p) * 0.125f;
    u->mmult = 0.0f;
    for (int ib = 0; ib < 8; ib++) {
        u->sc[2 * ib]     = (int16_t)(2 * (scales[ib] & 0xf) + 1);
        u->sc[2 * ib + 1] = (int16_t)(2 * (scales[ib] >> 4) + 1);
        for (int l = 0; l < 4; l++) {
            uint16_t v;
            memcpy(&v, qs + 2 * (4 * ib + l), 2);
            put8(u->q + 32 * ib + 8 * l, iq2xs_grid[v & 511],
                 sign64[ksigns_iq2xs[v >> 9]]);
        }
    }
}

static void unpack_iq2_s(const uint8_t *p, ublock *u) {
    const uint8_t *qs = p + 2, *signs = p + 2 + 32;
    const uint8_t *qh = p + 66, *scales = p + 74;
    u->mult = h2f(p) * 0.125f;
    u->mmult = 0.0f;
    for (int ib = 0; ib < 8; ib++) {
        u->sc[2 * ib]     = (int16_t)(2 * (scales[ib] & 0xf) + 1);
        u->sc[2 * ib + 1] = (int16_t)(2 * (scales[ib] >> 4) + 1);
        for (int l = 0; l < 4; l++) {
            int idx = qs[4 * ib + l] | ((qh[ib] << (8 - 2 * l)) & 0x300);
            put8(u->q + 32 * ib + 8 * l, iq2s_grid[idx],
                 sign64[signs[4 * ib + l]]);
        }
    }
}

static void unpack_iq3_xxs(const uint8_t *p, ublock *u) {
    const uint8_t *qs = p + 2, *sas = p + 2 + 64;
    u->mult = h2f(p) * 0.25f;
    u->mmult = 0.0f;
    for (int ib = 0; ib < 8; ib++) {
        uint32_t aux;
        memcpy(&aux, sas + 4 * ib, 4);
        int16_t s = (int16_t)(2 * (aux >> 28) + 1);
        u->sc[2 * ib] = s;
        u->sc[2 * ib + 1] = s;
        for (int l = 0; l < 4; l++) {
            uint64_t g = (uint64_t)iq3xxs_grid[qs[8 * ib + 2 * l]]
                       | ((uint64_t)iq3xxs_grid[qs[8 * ib + 2 * l + 1]] << 32);
            put8(u->q + 32 * ib + 8 * l, g,
                 sign64[ksigns_iq2xs[(aux >> (7 * l)) & 127]]);
        }
    }
}

static void unpack_iq3_s(const uint8_t *p, ublock *u) {
    const uint8_t *qs = p + 2, *qh = p + 66, *signs = p + 74, *scales = p + 106;
    u->mult = h2f(p);
    u->mmult = 0.0f;
    for (int ib = 0; ib < 8; ib++) {
        uint8_t s = scales[ib / 2];
        int16_t sv = (int16_t)(1 + 2 * ((ib & 1) ? (s >> 4) : (s & 0xf)));
        u->sc[2 * ib] = sv;
        u->sc[2 * ib + 1] = sv;
        for (int l = 0; l < 4; l++) {
            int i1 = qs[8 * ib + 2 * l]     | ((qh[ib] << (8 - 2 * l)) & 256);
            int i2 = qs[8 * ib + 2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256);
            uint64_t g = (uint64_t)iq3s_grid[i1] | ((uint64_t)iq3s_grid[i2] << 32);
            put8(u->q + 32 * ib + 8 * l, g, sign64[signs[4 * ib + l]]);
        }
    }
}

static void unpack_iq4_xs(const uint8_t *p, ublock *u) {
    uint16_t scales_h;
    memcpy(&scales_h, p + 2, 2);
    const uint8_t *scales_l = p + 4, *qs = p + 8;
    const __m128i tbl = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    u->mult = h2f(p);
    u->mmult = 0.0f;
    for (int ib = 0; ib < 8; ib++) {
        int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf)
               | (((scales_h >> (2 * ib)) & 3) << 4);
        u->sc[2 * ib] = (int16_t)(ls - 32);
        u->sc[2 * ib + 1] = (int16_t)(ls - 32);
        __m128i v = _mm_loadu_si128((const __m128i *)(qs + 16 * ib));
        __m128i lo = _mm_and_si128(v, m4);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), m4);
        _mm_storeu_si128((__m128i *)(u->q + 32 * ib), _mm_shuffle_epi8(tbl, lo));
        _mm_storeu_si128((__m128i *)(u->q + 32 * ib + 16), _mm_shuffle_epi8(tbl, hi));
    }
}

static inline void scale_min_k4(int j, const uint8_t *q, int16_t *d, int16_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (int16_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (int16_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void unpack_q4_k(const uint8_t *p, ublock *u) {
    const uint8_t *scales = p + 4, *qs = p + 16;
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    u->mult = h2f(p);
    u->mmult = -h2f(p + 2);
    for (int j = 0; j < 8; j++) {
        int16_t s, m;
        scale_min_k4(j, scales, &s, &m);
        u->sc[2 * j] = s; u->sc[2 * j + 1] = s;
        u->mn[2 * j] = m; u->mn[2 * j + 1] = m;
    }
    for (int c = 0; c < 4; c++) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(qs + 32 * c));
        _mm256_storeu_si256((__m256i *)(u->q + 64 * c), _mm256_and_si256(v, m4));
        _mm256_storeu_si256((__m256i *)(u->q + 64 * c + 32),
                            _mm256_and_si256(_mm256_srli_epi16(v, 4), m4));
    }
}

static void unpack_q5_k(const uint8_t *p, ublock *u) {
    const uint8_t *scales = p + 4, *qh = p + 16, *ql = p + 48;
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i b16 = _mm256_set1_epi8(16);
    u->mult = h2f(p);
    u->mmult = -h2f(p + 2);
    for (int j = 0; j < 8; j++) {
        int16_t s, m;
        scale_min_k4(j, scales, &s, &m);
        u->sc[2 * j] = s; u->sc[2 * j + 1] = s;
        u->mn[2 * j] = m; u->mn[2 * j + 1] = m;
    }
    const __m256i h = _mm256_loadu_si256((const __m256i *)qh);
    for (int c = 0; c < 4; c++) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(ql + 32 * c));
        __m256i u1 = _mm256_set1_epi8((char)(1 << (2 * c)));
        __m256i u2 = _mm256_set1_epi8((char)(2 << (2 * c)));
        __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(h, u1), u1), b16);
        __m256i h2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(h, u2), u2), b16);
        _mm256_storeu_si256((__m256i *)(u->q + 64 * c),
                            _mm256_add_epi8(_mm256_and_si256(v, m4), h1));
        _mm256_storeu_si256((__m256i *)(u->q + 64 * c + 32),
                            _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(v, 4), m4), h2));
    }
}

static void unpack_q6_k(const uint8_t *p, ublock *u) {
    const uint8_t *ql = p, *qh = p + 128;
    const int8_t *scales = (const int8_t *)(p + 192);
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i m2 = _mm256_set1_epi8(3);
    const __m256i off = _mm256_set1_epi8(32);
    u->mult = h2f(p + 208);
    u->mmult = 0.0f;
    for (int g = 0; g < 16; g++) u->sc[g] = scales[g];
    for (int n = 0; n < 2; n++) {
        __m256i la = _mm256_loadu_si256((const __m256i *)(ql + 64 * n));
        __m256i lb = _mm256_loadu_si256((const __m256i *)(ql + 64 * n + 32));
        __m256i h  = _mm256_loadu_si256((const __m256i *)(qh + 32 * n));
        __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(h, m2), 4);
        __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m2), 4);
        __m256i h2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m2), 4);
        __m256i h3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m2), 4);
        __m256i q1 = _mm256_or_si256(_mm256_and_si256(la, m4), h0);
        __m256i q2 = _mm256_or_si256(_mm256_and_si256(lb, m4), h1);
        __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), m4), h2);
        __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m4), h3);
        int8_t *o = u->q + 128 * n;
        _mm256_storeu_si256((__m256i *)(o),      _mm256_sub_epi8(q1, off));
        _mm256_storeu_si256((__m256i *)(o + 32), _mm256_sub_epi8(q2, off));
        _mm256_storeu_si256((__m256i *)(o + 64), _mm256_sub_epi8(q3, off));
        _mm256_storeu_si256((__m256i *)(o + 96), _mm256_sub_epi8(q4, off));
    }
}

#include "iq1.h"

static inline int unpack(int type, const uint8_t *p, ublock *u) {
    switch (type) {
        case T_IQ1_S:   unpack_iq1_s(p, u);   return 0;
        case T_IQ1_M:   unpack_iq1_m(p, u);   return 0;
        case T_Q2_K:    unpack_q2_k(p, u);    return 1;
        case T_Q3_K:    unpack_q3_k(p, u);    return 0;
        case T_IQ2_XXS: unpack_iq2_xxs(p, u); return 0;
        case T_IQ4_XS:  unpack_iq4_xs(p, u);  return 0;
        case T_IQ2_XS:  unpack_iq2_xs(p, u);  return 0;
        case T_IQ2_S:   unpack_iq2_s(p, u);   return 0;
        case T_IQ3_XXS: unpack_iq3_xxs(p, u); return 0;
        case T_IQ3_S:   unpack_iq3_s(p, u);   return 0;
        case T_Q6_K:    unpack_q6_k(p, u);    return 0;
        case T_Q4_K:    unpack_q4_k(p, u);    return 1;
        case T_Q5_K:    unpack_q5_k(p, u);    return 1;
        default:        return -1;
    }
}

#endif
RC_TWINS_BEGIN
#include "portable.h"
RC_TWINS_END

/* Expand blocks to float. Used for embedding rows, and to check every
 * unpacker against a reference dequantiser. */
static inline float scale32(int type, const uint8_t *p);
static inline void unpack32(int type, const uint8_t *p, int8_t *q);
RC_API int rc_dequant(int type, const uint8_t *w, int64_t n_blocks, float *out) {
    if (rc_block_elems(type) == 32) {
        const int bsz = rc_block_bytes(type);
        for (int64_t b = 0; b < n_blocks; b++) {
            int8_t q[32];
            unpack32(type, w + b * bsz, q);
            const float d = scale32(type, w + b * bsz);
            for (int j = 0; j < 32; j++) out[b * 32 + j] = d * (float)q[j];
        }
        return 0;
    }
    int bsz = rc_block_bytes(type);
    if (!bsz) return -1;
    rc_init();
    for (int64_t b = 0; b < n_blocks; b++) {
        ublock u;
        memset(u.mn, 0, sizeof u.mn);
        unpack(type, w + b * bsz, &u);
        for (int j = 0; j < 256; j++)
            out[b * 256 + j] = u.mult * (float)u.sc[j / 16] * (float)u.q[j]
                             + u.mmult * (float)u.mn[j / 16];
    }
    return 0;
}

#ifdef RC_AVX2
/* -------------------------------------------------------------- activations */

/* x -> int8 with one scale per 256, plus the sum of every 16 (needed by the
 * formats that store weights as scale*q - min). */
static void v_quantize_x(const float *x, int64_t n, int8_t *xq, float *xs, int16_t *bs) {
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; b++) {
        const float *xb = x + b * 256;
        __m256 mx = _mm256_setzero_ps();
        for (int j = 0; j < 256; j += 8)
            mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(xb + j), absmask));
        float t[8];
        _mm256_storeu_ps(t, mx);
        float amax = 0.0f;
        for (int j = 0; j < 8; j++) if (t[j] > amax) amax = t[j];
        int8_t *qb = xq + b * 256;
        int16_t *sb = bs + b * 16;
        if (!(amax > 0.0f) || !isfinite(amax)) {
            memset(qb, 0, 256);
            memset(sb, 0, 16 * sizeof(int16_t));
            xs[b] = 0.0f;
            continue;
        }
        const __m256 inv = _mm256_set1_ps(127.0f / amax);
        for (int j = 0; j < 256; j += 8) {
            __m256i v = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + j), inv));
            __m128i p16 = _mm_packs_epi32(_mm256_castsi256_si128(v),
                                          _mm256_extracti128_si256(v, 1));
            _mm_storel_epi64((__m128i *)(qb + j), _mm_packs_epi16(p16, p16));
        }
        for (int g = 0; g < 16; g++) {
            int s = 0;
            for (int j = 0; j < 16; j++) s += qb[g * 16 + j];
            sb[g] = (int16_t)s;
        }
        xs[b] = amax / 127.0f;
    }
}

static inline int32_t hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return _mm_cvtsi128_si32(s);
}

/* sum over the block of sc[g] * (q . xq), all in integers */
static inline int32_t v_block_idot(const ublock *u, const int8_t *xq) {
    __m256i acc = _mm256_setzero_si256();
    for (int k = 0; k < 8; k++) {
        __m256i a = _mm256_load_si256((const __m256i *)(u->q + 32 * k));
        __m256i b = _mm256_loadu_si256((const __m256i *)(xq + 32 * k));
        __m256i p = _mm256_maddubs_epi16(_mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a));
        __m256i s = _mm256_set_m128i(_mm_set1_epi16(u->sc[2 * k + 1]),
                                     _mm_set1_epi16(u->sc[2 * k]));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, s));
    }
    return hsum_i32(acc);
}

static inline int32_t v_min_term(const ublock *u, const int16_t *bs) {
    __m256i m = _mm256_loadu_si256((const __m256i *)u->mn);
    __m256i b = _mm256_loadu_si256((const __m256i *)bs);
    return hsum_i32(_mm256_madd_epi16(m, b));
}


/* ------------------------------------------------------------ fused paths */

/* For one vector there is no point writing a block out and reading it back.
 * The codebook formats store magnitudes and signs separately, so the signs
 * can be moved onto the activations instead:  (|w| * s) . x  =  |w| . (s * x)
 * -- one multiply-add per 32 weights straight from the tables. */

#define SC2(lo, hi) _mm256_set_m128i(_mm_set1_epi16((short)(hi)), _mm_set1_epi16((short)(lo)))

/* PICK(v, k): 16-bit word k of each half of v, repeated across that half */
#define PK(k) { 2*k, 2*k+1, 2*k, 2*k+1, 2*k, 2*k+1, 2*k, 2*k+1, 2*k, 2*k+1, 2*k, 2*k+1, 2*k, 2*k+1, 2*k, 2*k+1, \
                2*k, 2*k+1, 2*k, 2*k+1, 2*k, 2*k+1, 2*k, 2*k+1, 2*k, 2*k+1, 2*k, 2*k+1, 2*k, 2*k+1, 2*k, 2*k+1 }
static const uint8_t k_pick[8][32] __attribute__((aligned(32))) =
    { PK(0), PK(1), PK(2), PK(3), PK(4), PK(5), PK(6), PK(7) };
#undef PK
#define PICK(v, k) _mm256_shuffle_epi8(v, _mm256_load_si256((const __m256i *)k_pick[k]))

/* Eight bytes holding two 4-bit scales each, as the multipliers 2s + 1 in
 * 16 bits: the low nibbles in the low half, the high ones in the high half.
 * PICK(.., ib) is then the pair of scales for weights [32ib, 32ib + 16) and
 * [32ib + 16, 32ib + 32), where building it from two numbers per 32 weights
 * took as long as the multiply it feeds. */
static inline __m256i scales_lh(const uint8_t *scales) {
    const __m128i s8 = _mm_loadl_epi64((const __m128i *)scales), m = _mm_set1_epi8(0x0f);
    const __m128i lo = _mm_cvtepu8_epi16(_mm_and_si128(s8, m));
    const __m128i hi = _mm_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(s8, 4), m));
    return _mm256_or_si256(_mm256_slli_epi16(_mm256_set_m128i(hi, lo), 1), _mm256_set1_epi16(1));
}

/* 32 sign bits -> a byte each: -1 where the bit is set, +1 where not */
static inline __m256i signs32(const uint8_t *sn) {
    int32_t w;
    memcpy(&w, sn, 4);
    __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32(w),
        _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                          0x0101010101010101LL, 0x0000000000000000LL));
    b = _mm256_cmpeq_epi8(_mm256_or_si256(b, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeLL)),
                          _mm256_set1_epi64x(-1LL));
    return _mm256_or_si256(b, _mm256_set1_epi8(1));
}

static inline __m256i fdot_iq2_xs(const uint8_t *p, const int8_t *xq) {
    const uint8_t *qs = p + 2;
    const __m256i sv = scales_lh(p + 66);
    __m256i acc = _mm256_setzero_si256();
    for (int ib = 0; ib < 8; ib++) {
#ifdef RC_GATHER
        __m256i vi = _mm256_cvtepu16_epi64(_mm_loadl_epi64((const __m128i *)(qs + 8 * ib)));
        __m256i g = _mm256_i64gather_epi64((const long long *)iq2xs_grid,
                                           _mm256_and_si256(vi, _mm256_set1_epi64x(511)), 8);
        __m256i sg = _mm256_i64gather_epi64((const long long *)sgn_xs, _mm256_srli_epi64(vi, 9), 8);
#else
        uint16_t v[4];
        memcpy(v, qs + 8 * ib, 8);
        __m256i g = _mm256_set_epi64x((long long)iq2xs_grid[v[3] & 511], (long long)iq2xs_grid[v[2] & 511],
                                      (long long)iq2xs_grid[v[1] & 511], (long long)iq2xs_grid[v[0] & 511]);
        __m256i sg = _mm256_set_epi64x((long long)sgn_xs[v[3] >> 9], (long long)sgn_xs[v[2] >> 9],
                                       (long long)sgn_xs[v[1] >> 9], (long long)sgn_xs[v[0] >> 9]);
#endif
        __m256i x = _mm256_loadu_si256((const __m256i *)(xq + 32 * ib));
        __m256i pr = _mm256_maddubs_epi16(g, _mm256_sign_epi8(x, sg));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pr, PICK(sv, ib)));
    }
    return acc;
}

/* IQ2_XXS: four table bytes and a 32-bit word of four 7-bit sign codes and
 * a 4-bit scale, per 32 weights */
static inline __m256i fdot_iq2_xxs(const uint8_t *p, const int8_t *xq) {
    __m256i acc = _mm256_setzero_si256();
    for (int ib = 0; ib < 8; ib++) {
        const uint8_t *q = p + 2 + 8 * ib;
        uint32_t aux;
        memcpy(&aux, q + 4, 4);
#ifdef RC_GATHER
        int qi;
        memcpy(&qi, q, 4);
        __m256i g = _mm256_i64gather_epi64((const long long *)iq2xxs_grid,
            _mm256_cvtepu8_epi64(_mm_cvtsi32_si128(qi)), 8);
        __m256i sg = _mm256_i64gather_epi64((const long long *)sgn_xs,
            _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x(aux), _mm256_set_epi64x(21, 14, 7, 0)),
                             _mm256_set1_epi64x(127)), 8);
#else
        __m256i g = _mm256_set_epi64x((long long)iq2xxs_grid[q[3]], (long long)iq2xxs_grid[q[2]],
                                      (long long)iq2xxs_grid[q[1]], (long long)iq2xxs_grid[q[0]]);
        __m256i sg = _mm256_set_epi64x(
            (long long)sgn_xs[(aux >> 21) & 127], (long long)sgn_xs[(aux >> 14) & 127],
            (long long)sgn_xs[(aux >> 7) & 127], (long long)sgn_xs[aux & 127]);
#endif
        __m256i x = _mm256_loadu_si256((const __m256i *)(xq + 32 * ib));
        __m256i pr = _mm256_maddubs_epi16(g, _mm256_sign_epi8(x, sg));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pr, _mm256_set1_epi16((short)(2 * (aux >> 28) + 1))));
    }
    return acc;
}

/* IQ1_S: a weight is (g + delta) * scale with g in {-1, 0, 1} from a table
 * and delta = +-1/8 for 32 weights at a time, so
 *   8 * (block . x) = sum over the eight 32s of scale * (8 g . x +- sum of x)
 * and the sums of x are already there (bs holds one per 16). All in
 * integers, so this is the very number block_idot gives for the unpacked
 * block. */
static inline int32_t idot_iq1_s(const uint8_t *p, const int8_t *xq, const int16_t *bs) {
    const uint8_t *qs = p + 2;
    const __m128i qh = _mm_loadu_si128((const __m128i *)(p + 34));
    /* 2s + 1 per 32 weights; times the sign of delta and that 32's sum of x */
    const __m128i sc = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 12),
                                                                 _mm_set1_epi16(7)), 1), _mm_set1_epi16(1));
    const __m128i ng = _mm_srai_epi16(qh, 15);
    const __m128i s32 = _mm_hadd_epi16(_mm_loadu_si128((const __m128i *)bs),
                                       _mm_loadu_si128((const __m128i *)(bs + 8)));
    const __m128i ex = _mm_madd_epi16(_mm_sub_epi16(_mm_xor_si128(sc, ng), ng), s32);
    const __m128i sc8 = _mm_slli_epi16(sc, 3);
    const __m256i sv = _mm256_set_m128i(sc8, sc8);
    __m256i acc = _mm256_castsi128_si256(ex);
    acc = _mm256_inserti128_si256(acc, _mm_setzero_si128(), 1);
    for (int ib = 0; ib < 8; ib++) {
        uint16_t h16;
        memcpy(&h16, p + 34 + 2 * ib, 2);
        const uint32_t h = h16;
        const uint8_t *q = qs + 4 * ib;
        const __m256i g = _mm256_set_epi64x(
            (long long)iq1s_grid[q[3] | ((h >> 1) & 0x700)], (long long)iq1s_grid[q[2] | ((h << 2) & 0x700)],
            (long long)iq1s_grid[q[1] | ((h << 5) & 0x700)], (long long)iq1s_grid[q[0] | ((h << 8) & 0x700)]);
        const __m256i x = _mm256_loadu_si256((const __m256i *)(xq + 32 * ib));
        const __m256i pr = _mm256_maddubs_epi16(_mm256_sign_epi8(g, g), _mm256_sign_epi8(x, g));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pr, PICK(sv, ib)));
    }
    return hsum_i32(acc);
}

static inline __m256i fdot_iq2_s(const uint8_t *p, const int8_t *xq) {
    const uint8_t *qs = p + 2, *signs = p + 34, *qh = p + 66;
    const __m256i sv = scales_lh(p + 74);
    __m256i acc = _mm256_setzero_si256();
    for (int ib = 0; ib < 8; ib++) {
        const uint8_t *q = qs + 4 * ib;
        const int h = qh[ib];
        __m256i g = _mm256_set_epi64x(
            (long long)iq2s_grid[q[3] | ((h << 2) & 0x300)], (long long)iq2s_grid[q[2] | ((h << 4) & 0x300)],
            (long long)iq2s_grid[q[1] | ((h << 6) & 0x300)], (long long)iq2s_grid[q[0] | ((h << 8) & 0x300)]);
        __m256i x = _mm256_loadu_si256((const __m256i *)(xq + 32 * ib));
        __m256i pr = _mm256_maddubs_epi16(g, _mm256_sign_epi8(x, signs32(signs + 4 * ib)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pr, PICK(sv, ib)));
    }
    return acc;
}

static inline __m256i fdot_iq3_xxs(const uint8_t *p, const int8_t *xq) {
    const uint8_t *qs = p + 2, *sas = p + 66;
    __m256i acc = _mm256_setzero_si256();
    for (int ib = 0; ib < 8; ib++) {
        const uint8_t *q = qs + 8 * ib;
        uint32_t aux;
        memcpy(&aux, sas + 4 * ib, 4);
#ifdef RC_GATHER
        __m256i g = _mm256_i32gather_epi32((const int *)iq3xxs_grid,
            _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)q)), 4);
        __m256i sg = _mm256_i64gather_epi64((const long long *)sgn_xs,
            _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x(aux), _mm256_set_epi64x(21, 14, 7, 0)),
                             _mm256_set1_epi64x(127)), 8);
#else
        __m256i g = _mm256_set_epi32(
            (int)iq3xxs_grid[q[7]], (int)iq3xxs_grid[q[6]], (int)iq3xxs_grid[q[5]], (int)iq3xxs_grid[q[4]],
            (int)iq3xxs_grid[q[3]], (int)iq3xxs_grid[q[2]], (int)iq3xxs_grid[q[1]], (int)iq3xxs_grid[q[0]]);
        __m256i sg = _mm256_set_epi64x(
            (long long)sgn_xs[(aux >> 21) & 127], (long long)sgn_xs[(aux >> 14) & 127],
            (long long)sgn_xs[(aux >> 7) & 127], (long long)sgn_xs[aux & 127]);
#endif
        __m256i x = _mm256_loadu_si256((const __m256i *)(xq + 32 * ib));
        __m256i pr = _mm256_maddubs_epi16(g, _mm256_sign_epi8(x, sg));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
            pr, _mm256_set1_epi16((short)(2 * (aux >> 28) + 1))));
    }
    return acc;
}

static inline __m256i fdot_iq3_s(const uint8_t *p, const int8_t *xq) {
    const uint8_t *qs = p + 2, *qh = p + 66, *signs = p + 74, *scales = p + 106;
    __m256i acc = _mm256_setzero_si256();
    for (int ib = 0; ib < 8; ib++) {
        const uint8_t *q = qs + 8 * ib, *sn = signs + 4 * ib;
        const int h = qh[ib];
        __m256i g = _mm256_set_epi32(
            (int)iq3s_grid[q[7] | ((h << 1) & 256)], (int)iq3s_grid[q[6] | ((h << 2) & 256)],
            (int)iq3s_grid[q[5] | ((h << 3) & 256)], (int)iq3s_grid[q[4] | ((h << 4) & 256)],
            (int)iq3s_grid[q[3] | ((h << 5) & 256)], (int)iq3s_grid[q[2] | ((h << 6) & 256)],
            (int)iq3s_grid[q[1] | ((h << 7) & 256)], (int)iq3s_grid[q[0] | ((h << 8) & 256)]);
        __m256i sg = _mm256_set_epi64x((long long)sgn64[sn[3]], (long long)sgn64[sn[2]],
                                       (long long)sgn64[sn[1]], (long long)sgn64[sn[0]]);
        __m256i x = _mm256_loadu_si256((const __m256i *)(xq + 32 * ib));
        __m256i pr = _mm256_maddubs_epi16(g, _mm256_sign_epi8(x, sg));
        const uint8_t s = scales[ib / 2];
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
            pr, _mm256_set1_epi16((short)(1 + 2 * ((ib & 1) ? (s >> 4) : (s & 0xf))))));
    }
    return acc;
}

static inline __m256i fdot_iq4_xs(const uint8_t *p, const int8_t *xq) {
    uint16_t scales_h;
    memcpy(&scales_h, p + 2, 2);
    const uint8_t *scales_l = p + 4, *qs = p + 8;
    const __m256i tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    __m256i acc = _mm256_setzero_si256();
    for (int ib = 0; ib < 8; ib++) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf)
                     | (((scales_h >> (2 * ib)) & 3) << 4);
        __m128i v = _mm_loadu_si128((const __m128i *)(qs + 16 * ib));
        __m256i idx = _mm256_and_si256(
            _mm256_set_m128i(_mm_srli_epi16(v, 4), v), m4);
        __m256i w = _mm256_shuffle_epi8(tbl, idx);
        __m256i x = _mm256_loadu_si256((const __m256i *)(xq + 32 * ib));
        __m256i pr = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pr, _mm256_set1_epi16((short)(ls - 32))));
    }
    return acc;
}

/* ---------------------------------------------------- K formats, one row */

/* The K formats (Q3_K, Q4_K, Q6_K) are what most small files are made of.
 * Going through the unpacker costs a store and a reload of every weight and
 * a sign fix-up on each; none of it is needed. Their weights are an unsigned
 * number minus a constant:
 *     w = scale * (u - c)      so      w . x  =  scale * (u . x)  -  scale * c * sum(x)
 * u goes straight from the file's bits into the multiply, and sum(x) per
 * sixteen is already known (it is computed once per input vector). The whole
 * row is added up in float lanes and reduced once at the end. */


static inline float hsum_ps8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

/* sixteen scales, one per 16 weights -> even ones in the low half, odd ones
 * in the high half, as 16-bit: word k of each half is then the pair of
 * scales for weights [32k, 32k+16) and [32k+16, 32k+32). */
static inline __m256i scales_eo(__m128i s8) {
    const __m128i ev = _mm_shuffle_epi8(s8, _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 14, 12, 10, 8, 6, 4, 2, 0));
    const __m128i od = _mm_shuffle_epi8(s8, _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 15, 13, 11, 9, 7, 5, 3, 1));
    return _mm256_set_m128i(_mm_cvtepi8_epi16(od), _mm_cvtepi8_epi16(ev));
}

#define KSTEP(w, xoff, k) acc = _mm256_add_epi32(acc, _mm256_madd_epi16( \
        _mm256_maddubs_epi16(w, _mm256_loadu_si256((const __m256i *)(x + (xoff)))), PICK(eo, k)))

static inline float frow_q3_k(const uint8_t *row, int64_t nb, const int8_t *xq,
                              const float *xs, const int16_t *bs) {
    const __m256i m3 = _mm256_set1_epi8(3), m4 = _mm256_set1_epi8(4);
    __m256 accf = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 110;
        const int8_t *x = xq + b * 256;
        uint32_t aux[4];
        memcpy(aux, p + 96, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
        aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
        aux[0] = (aux[0] & 0x0f0f0f0fu) | ((tmp & 0x03030303u) << 4);
        aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
        /* built from the registers: reading 16 bytes back from four 4-byte
         * stores would wait for them to reach memory, every block */
        const __m128i s8 = _mm_sub_epi8(_mm_set_epi32((int)aux[3], (int)aux[2], (int)aux[1], (int)aux[0]),
                                        _mm_set1_epi8(32));
        const __m256i eo = scales_eo(s8);
        const __m256i H = _mm256_loadu_si256((const __m256i *)p);
        const __m256i Q0 = _mm256_loadu_si256((const __m256i *)(p + 32));
        const __m256i Q1 = _mm256_loadu_si256((const __m256i *)(p + 64));
        __m256i acc = _mm256_setzero_si256();
        /* weight = (2 bits) + 4 * (its bit of the mask) - 4 */
#define W3(Q, qsh, hexpr) _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(Q, qsh), m3), \
                                          _mm256_and_si256(hexpr, m4))
        KSTEP(W3(Q0, 0, _mm256_slli_epi16(H, 2)),   0, 0);
        KSTEP(W3(Q0, 2, _mm256_slli_epi16(H, 1)),  32, 1);
        KSTEP(W3(Q0, 4, H),                        64, 2);
        KSTEP(W3(Q0, 6, _mm256_srli_epi16(H, 1)),  96, 3);
        KSTEP(W3(Q1, 0, _mm256_srli_epi16(H, 2)), 128, 4);
        KSTEP(W3(Q1, 2, _mm256_srli_epi16(H, 3)), 160, 5);
        KSTEP(W3(Q1, 4, _mm256_srli_epi16(H, 4)), 192, 6);
        KSTEP(W3(Q1, 6, _mm256_srli_epi16(H, 5)), 224, 7);
#undef W3
        const __m256i mt = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s8),
                                             _mm256_loadu_si256((const __m256i *)(bs + b * 16)));
        acc = _mm256_sub_epi32(acc, _mm256_slli_epi32(mt, 2));
        accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(h2f(p + 108) * xs[b]), accf);
    }
    return hsum_ps8(accf);
}

/* Q2_K: weight = d * scale * (2 bits) - dmin * min; a 4-bit scale and a
 * 4-bit min per 16 weights, sharing a byte */
static inline float frow_q2_k(const uint8_t *row, int64_t nb, const int8_t *xq,
                              const float *xs, const int16_t *bs) {
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m15 = _mm_set1_epi8(0x0f);
    __m256 accf = _mm256_setzero_ps(), accm = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 84;
        const int8_t *x = xq + b * 256;
        const __m128i sm = _mm_loadu_si128((const __m128i *)p);
        const __m256i eo = scales_eo(_mm_and_si128(sm, m15));
        const __m256i mn = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(sm, 4), m15));
        const __m256i Q0 = _mm256_loadu_si256((const __m256i *)(p + 16));
        const __m256i Q1 = _mm256_loadu_si256((const __m256i *)(p + 48));
        __m256i acc = _mm256_setzero_si256();
        KSTEP(_mm256_and_si256(Q0, m3),                         0, 0);
        KSTEP(_mm256_and_si256(_mm256_srli_epi16(Q0, 2), m3),  32, 1);
        KSTEP(_mm256_and_si256(_mm256_srli_epi16(Q0, 4), m3),  64, 2);
        KSTEP(_mm256_and_si256(_mm256_srli_epi16(Q0, 6), m3),  96, 3);
        KSTEP(_mm256_and_si256(Q1, m3),                       128, 4);
        KSTEP(_mm256_and_si256(_mm256_srli_epi16(Q1, 2), m3), 160, 5);
        KSTEP(_mm256_and_si256(_mm256_srli_epi16(Q1, 4), m3), 192, 6);
        KSTEP(_mm256_and_si256(_mm256_srli_epi16(Q1, 6), m3), 224, 7);
        const __m256i mt = _mm256_madd_epi16(mn, _mm256_loadu_si256((const __m256i *)(bs + b * 16)));
        accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(h2f(p + 80) * xs[b]), accf);
        accm = _mm256_fmadd_ps(_mm256_cvtepi32_ps(mt), _mm256_set1_ps(h2f(p + 82) * xs[b]), accm);
    }
    return hsum_ps8(_mm256_sub_ps(accf, accm));
}

static inline float frow_q6_k(const uint8_t *row, int64_t nb, const int8_t *xq,
                              const float *xs, const int16_t *bs) {
    const __m256i m4 = _mm256_set1_epi8(0x0f), mh = _mm256_set1_epi8(0x30);
    __m256 accf = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 210;
        const int8_t *x = xq + b * 256;
        const __m128i s8 = _mm_loadu_si128((const __m128i *)(p + 192));
        const __m256i eo = scales_eo(s8);
        __m256i acc = _mm256_setzero_si256();
        for (int n = 0; n < 2; n++) {
            const __m256i la = _mm256_loadu_si256((const __m256i *)(p + 64 * n));
            const __m256i lb = _mm256_loadu_si256((const __m256i *)(p + 64 * n + 32));
            const __m256i h  = _mm256_loadu_si256((const __m256i *)(p + 128 + 32 * n));
            /* weight = (4 bits) + 16 * (2 bits) - 32 */
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(la, m4),
                                               _mm256_and_si256(_mm256_slli_epi16(h, 4), mh));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(lb, m4),
                                               _mm256_and_si256(_mm256_slli_epi16(h, 2), mh));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), m4),
                                               _mm256_and_si256(h, mh));
            const __m256i q4 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m4),
                                               _mm256_and_si256(_mm256_srli_epi16(h, 2), mh));
            KSTEP(q1, 128 * n,      4 * n);
            KSTEP(q2, 128 * n + 32, 4 * n + 1);
            KSTEP(q3, 128 * n + 64, 4 * n + 2);
            KSTEP(q4, 128 * n + 96, 4 * n + 3);
        }
        const __m256i mt = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s8),
                                             _mm256_loadu_si256((const __m256i *)(bs + b * 16)));
        acc = _mm256_sub_epi32(acc, _mm256_slli_epi32(mt, 5));
        accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(h2f(p + 208) * xs[b]), accf);
    }
    return hsum_ps8(accf);
}
#undef KSTEP

/* Q4_K: weight = d * scale * (4 bits) - dmin * min, a scale and a min per 32 */
static inline float frow_q4_k(const uint8_t *row, int64_t nb, const int8_t *xq,
                              const float *xs, const int16_t *bs) {
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    __m256 accf = _mm256_setzero_ps();
    __m128 accm = _mm_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 144;
        const int8_t *x = xq + b * 256;
        uint32_t ut[4];
        memcpy(ut, p + 4, 12);
        ut[3] = ((ut[2] >> 4) & 0x0f0f0f0fu) | (((ut[1] >> 6) & 0x03030303u) << 4);
        const uint32_t ua = ut[1] & 0x3f3f3f3fu;
        ut[1] = (ut[2] & 0x0f0f0f0fu) | (((ut[0] >> 6) & 0x03030303u) << 4);
        ut[2] = ua;
        ut[0] &= 0x3f3f3f3fu;                 /* bytes 0-7: scales, 8-15: mins */
        const __m256i sm = _mm256_cvtepu8_epi16(
            _mm_set_epi32((int)ut[3], (int)ut[2], (int)ut[1], (int)ut[0]));
        const __m128i sc = _mm256_castsi256_si128(sm);
        const __m256i scv = _mm256_set_m128i(sc, sc);
        __m256i acc = _mm256_setzero_si256();
        for (int c = 0; c < 4; c++) {
            const __m256i v = _mm256_loadu_si256((const __m256i *)(p + 16 + 32 * c));
            const __m256i lo = _mm256_and_si256(v, m4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(x + 64 * c))),
                PICK(scv, 2 * c)));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(x + 64 * c + 32))),
                PICK(scv, 2 * c + 1)));
        }
        const __m128i s32 = _mm_hadd_epi16(_mm_loadu_si128((const __m128i *)(bs + b * 16)),
                                           _mm_loadu_si128((const __m128i *)(bs + b * 16 + 8)));
        const __m128i mt = _mm_madd_epi16(_mm256_extracti128_si256(sm, 1), s32);
        accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(h2f(p) * xs[b]), accf);
        accm = _mm_fmadd_ps(_mm_cvtepi32_ps(mt), _mm_set1_ps(h2f(p + 2) * xs[b]), accm);
    }
    accm = _mm_add_ps(accm, _mm_movehl_ps(accm, accm));
    accm = _mm_add_ss(accm, _mm_shuffle_ps(accm, accm, 1));
    return hsum_ps8(accf) - _mm_cvtss_f32(accm);
}
/* Q5_K: Q4_K with a fifth bit per weight, kept in 32 bytes of bit planes */
static inline float frow_q5_k(const uint8_t *row, int64_t nb, const int8_t *xq,
                              const float *xs, const int16_t *bs) {
    const __m256i m4 = _mm256_set1_epi8(0x0f), b16 = _mm256_set1_epi8(16);
    __m256 accf = _mm256_setzero_ps();
    __m128 accm = _mm_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 176;
        const int8_t *x = xq + b * 256;
        uint32_t ut[4];
        memcpy(ut, p + 4, 12);
        ut[3] = ((ut[2] >> 4) & 0x0f0f0f0fu) | (((ut[1] >> 6) & 0x03030303u) << 4);
        const uint32_t ua = ut[1] & 0x3f3f3f3fu;
        ut[1] = (ut[2] & 0x0f0f0f0fu) | (((ut[0] >> 6) & 0x03030303u) << 4);
        ut[2] = ua;
        ut[0] &= 0x3f3f3f3fu;                 /* bytes 0-7: scales, 8-15: mins */
        const __m256i sm = _mm256_cvtepu8_epi16(
            _mm_set_epi32((int)ut[3], (int)ut[2], (int)ut[1], (int)ut[0]));
        const __m128i sc = _mm256_castsi256_si128(sm);
        const __m256i scv = _mm256_set_m128i(sc, sc);
        const __m256i h = _mm256_loadu_si256((const __m256i *)(p + 16));
        __m256i acc = _mm256_setzero_si256();
#define Q5(c, hlo, hhi) do { \
            const __m256i v = _mm256_loadu_si256((const __m256i *)(p + 48 + 32 * c)); \
            const __m256i lo = _mm256_or_si256(_mm256_and_si256(v, m4), _mm256_and_si256(hlo, b16)); \
            const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 4), m4), \
                                               _mm256_and_si256(hhi, b16)); \
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16( \
                _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *)(x + 64 * c))), \
                PICK(scv, 2 * c))); \
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16( \
                _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *)(x + 64 * c + 32))), \
                PICK(scv, 2 * c + 1))); } while (0)
        Q5(0, _mm256_slli_epi16(h, 4), _mm256_slli_epi16(h, 3));
        Q5(1, _mm256_slli_epi16(h, 2), _mm256_slli_epi16(h, 1));
        Q5(2, h,                       _mm256_srli_epi16(h, 1));
        Q5(3, _mm256_srli_epi16(h, 2), _mm256_srli_epi16(h, 3));
#undef Q5
        const __m128i s32 = _mm_hadd_epi16(_mm_loadu_si128((const __m128i *)(bs + b * 16)),
                                           _mm_loadu_si128((const __m128i *)(bs + b * 16 + 8)));
        const __m128i mt = _mm_madd_epi16(_mm256_extracti128_si256(sm, 1), s32);
        accf = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(h2f(p) * xs[b]), accf);
        accm = _mm_fmadd_ps(_mm_cvtepi32_ps(mt), _mm_set1_ps(h2f(p + 2) * xs[b]), accm);
    }
    accm = _mm_add_ps(accm, _mm_movehl_ps(accm, accm));
    accm = _mm_add_ss(accm, _mm_shuffle_ps(accm, accm, 1));
    return hsum_ps8(accf) - _mm_cvtss_f32(accm);
}

/* One row against K inputs. A row's weights are taken out of the file's bits
 * once and multiplied into each input in turn, instead of being taken out
 * again for every input: for the 4-, 5- and 6-bit formats that is about
 * half of what a row costs. Every sum is the one frow_q4_k / frow_q5_k /
 * frow_q6_k makes for that input, in the same order: whole numbers per
 * block, then the same float steps, so the results are the same to the bit.
 * xq / xs / bs: K of each, as quantize_x leaves them. */
#define FROWK_MAX 8
static inline void frowk_q45_k(int five, const uint8_t *row, int64_t nb, int K,
                               const int8_t *const *xq, const float *const *xs,
                               const int16_t *const *bs, float *out) {
    const __m256i m4 = _mm256_set1_epi8(0x0f), b16 = _mm256_set1_epi8(16);
    const int bsz = five ? 176 : 144;
    __m256 accf[FROWK_MAX];
    __m128 accm[FROWK_MAX];
    for (int j = 0; j < K; j++) { accf[j] = _mm256_setzero_ps(); accm[j] = _mm_setzero_ps(); }
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *p = row + b * bsz;
        uint32_t ut[4];
        memcpy(ut, p + 4, 12);
        ut[3] = ((ut[2] >> 4) & 0x0f0f0f0fu) | (((ut[1] >> 6) & 0x03030303u) << 4);
        const uint32_t ua = ut[1] & 0x3f3f3f3fu;
        ut[1] = (ut[2] & 0x0f0f0f0fu) | (((ut[0] >> 6) & 0x03030303u) << 4);
        ut[2] = ua;
        ut[0] &= 0x3f3f3f3fu;                 /* bytes 0-7: scales, 8-15: mins */
        const __m256i sm = _mm256_cvtepu8_epi16(
            _mm_set_epi32((int)ut[3], (int)ut[2], (int)ut[1], (int)ut[0]));
        const __m128i sc = _mm256_castsi256_si128(sm);
        const __m256i scv = _mm256_set_m128i(sc, sc);
        const __m128i mn = _mm256_extracti128_si256(sm, 1);
        __m256i w[8], pk[8];
        if (five) {
            const __m256i h = _mm256_loadu_si256((const __m256i *)(p + 16));
#define Q5W(c, hlo, hhi) do { \
            const __m256i v = _mm256_loadu_si256((const __m256i *)(p + 48 + 32 * c)); \
            w[2 * c] = _mm256_or_si256(_mm256_and_si256(v, m4), _mm256_and_si256(hlo, b16)); \
            w[2 * c + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 4), m4), \
                                           _mm256_and_si256(hhi, b16)); } while (0)
            Q5W(0, _mm256_slli_epi16(h, 4), _mm256_slli_epi16(h, 3));
            Q5W(1, _mm256_slli_epi16(h, 2), _mm256_slli_epi16(h, 1));
            Q5W(2, h,                       _mm256_srli_epi16(h, 1));
            Q5W(3, _mm256_srli_epi16(h, 2), _mm256_srli_epi16(h, 3));
#undef Q5W
        } else {
            for (int c = 0; c < 4; c++) {
                const __m256i v = _mm256_loadu_si256((const __m256i *)(p + 16 + 32 * c));
                w[2 * c] = _mm256_and_si256(v, m4);
                w[2 * c + 1] = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
            }
        }
        for (int c = 0; c < 8; c++) pk[c] = PICK(scv, c);
        const float d = h2f(p), dm = h2f(p + 2);
        for (int j = 0; j < K; j++) {
            const int8_t *x = xq[j] + b * 256;
            const int16_t *sb = bs[j] + b * 16;
            __m256i acc = _mm256_setzero_si256();
            for (int c = 0; c < 8; c++)
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(w[c], _mm256_loadu_si256((const __m256i *)(x + 32 * c))),
                    pk[c]));
            const __m128i s32 = _mm_hadd_epi16(_mm_loadu_si128((const __m128i *)sb),
                                               _mm_loadu_si128((const __m128i *)(sb + 8)));
            const __m128i mt = _mm_madd_epi16(mn, s32);
            accf[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(d * xs[j][b]), accf[j]);
            accm[j] = _mm_fmadd_ps(_mm_cvtepi32_ps(mt), _mm_set1_ps(dm * xs[j][b]), accm[j]);
        }
    }
    for (int j = 0; j < K; j++) {
        __m128 am = accm[j];
        am = _mm_add_ps(am, _mm_movehl_ps(am, am));
        am = _mm_add_ss(am, _mm_shuffle_ps(am, am, 1));
        out[j] = hsum_ps8(accf[j]) - _mm_cvtss_f32(am);
    }
}
static inline void frowk_q6_k(const uint8_t *row, int64_t nb, int K,
                              const int8_t *const *xq, const float *const *xs,
                              const int16_t *const *bs, float *out) {
    const __m256i m4 = _mm256_set1_epi8(0x0f), mh = _mm256_set1_epi8(0x30);
    __m256 accf[FROWK_MAX];
    for (int j = 0; j < K; j++) accf[j] = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *p = row + b * 210;
        const __m128i s8 = _mm_loadu_si128((const __m128i *)(p + 192));
        const __m256i eo = scales_eo(s8);
        const __m256i s16 = _mm256_cvtepi8_epi16(s8);
        __m256i w[8], pk[8];
        for (int n = 0; n < 2; n++) {
            const __m256i la = _mm256_loadu_si256((const __m256i *)(p + 64 * n));
            const __m256i lb = _mm256_loadu_si256((const __m256i *)(p + 64 * n + 32));
            const __m256i h  = _mm256_loadu_si256((const __m256i *)(p + 128 + 32 * n));
            w[4 * n]     = _mm256_or_si256(_mm256_and_si256(la, m4),
                                           _mm256_and_si256(_mm256_slli_epi16(h, 4), mh));
            w[4 * n + 1] = _mm256_or_si256(_mm256_and_si256(lb, m4),
                                           _mm256_and_si256(_mm256_slli_epi16(h, 2), mh));
            w[4 * n + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), m4),
                                           _mm256_and_si256(h, mh));
            w[4 * n + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m4),
                                           _mm256_and_si256(_mm256_srli_epi16(h, 2), mh));
        }
        for (int c = 0; c < 8; c++) pk[c] = PICK(eo, c);
        const float d = h2f(p + 208);
        for (int j = 0; j < K; j++) {
            const int8_t *x = xq[j] + b * 256;
            __m256i acc = _mm256_setzero_si256();
            for (int c = 0; c < 8; c++)
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(w[c], _mm256_loadu_si256((const __m256i *)(x + 32 * c))),
                    pk[c]));
            const __m256i mt = _mm256_madd_epi16(
                s16, _mm256_loadu_si256((const __m256i *)(bs[j] + b * 16)));
            acc = _mm256_sub_epi32(acc, _mm256_slli_epi32(mt, 5));
            accf[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(d * xs[j][b]), accf[j]);
        }
    }
    for (int j = 0; j < K; j++) out[j] = hsum_ps8(accf[j]);
}
#undef PICK

static inline int v_rowk(int type, const uint8_t *row, int64_t nb, int K,
                         const int8_t *const *xq, const float *const *xs,
                         const int16_t *const *bs, float *out) {
    if (type == T_Q6_K) frowk_q6_k(row, nb, K, xq, xs, bs, out);
    else if (type == T_Q4_K || type == T_Q5_K) frowk_q45_k(type == T_Q5_K, row, nb, K, xq, xs, bs, out);
    else return 0;
    return 1;
}
#endif

#ifdef RC_SIMD

#ifdef RC_NEON
#include "neon.h"
#endif

static void quantize_x_cold(const float *x, int64_t n, int8_t *xq, float *xs, int16_t *bs);
static int32_t block_idot_cold(const ublock *u, const int8_t *xq);
static int32_t min_term_cold(const ublock *u, const int16_t *bs);
static float row_dot_cold(int type, const uint8_t *row, int64_t nb, int bsz,
                          const int8_t *xq, const float *xs, const int16_t *bs);
static void rowk_cold(int type, const uint8_t *row, int64_t nb, int K,
                      const int8_t *const *xq, const float *const *xs,
                      const int16_t *const *bs, float *out);

static inline void quantize_x(const float *x, int64_t n, int8_t *xq, float *xs, int16_t *bs) {
    if (SK_ON(SK_QUANT)) v_quantize_x(x, n, xq, xs, bs);
    else quantize_x_cold(x, n, xq, xs, bs);
}
static inline int32_t block_idot(const ublock *u, const int8_t *xq) {
    return SK_ON(SK_IDOT) ? v_block_idot(u, xq) : block_idot_cold(u, xq);
}
static inline int32_t min_term(const ublock *u, const int16_t *bs) {
    return SK_ON(SK_IDOT) ? v_min_term(u, bs) : min_term_cold(u, bs);
}
/* one row against K inputs; the caller has seen that this format's row
 * kernel and the K kernel are both in use */
static inline void rowk(int type, const uint8_t *row, int64_t nb, int K,
                        const int8_t *const *xq, const float *const *xs,
                        const int16_t *const *bs, float *out) {
    if (SK_ON(SK_ROWK)) v_rowk(type, row, nb, K, xq, xs, bs, out);
    else rowk_cold(type, row, nb, K, xq, xs, bs, out);
}
#endif

/* one row of W against one quantised vector */
#ifdef RC_AVX2
/* A block made ready to be used on many vectors: magnitudes, signs and the
 * sub-block scales laid out as the multiply wants them, once. */
typedef struct { __m256i a[8], ab[8], s[8], mn; float mult, mmult; int has_min; } upre;
static inline void upre_make(const ublock *u, int has_min, upre *p) {
    for (int k = 0; k < 8; k++) {
        const __m256i a = _mm256_load_si256((const __m256i *)(u->q + 32 * k));
        p->a[k] = a;
        p->ab[k] = _mm256_sign_epi8(a, a);
        p->s[k] = _mm256_set_m128i(_mm_set1_epi16(u->sc[2 * k + 1]), _mm_set1_epi16(u->sc[2 * k]));
    }
    p->mn = _mm256_loadu_si256((const __m256i *)u->mn);
    p->mult = u->mult; p->mmult = u->mmult; p->has_min = has_min;
}
/* acc += w * (block . x), kept in eight float lanes: summed once per row */
static inline __m256 upre_acc(const upre *p, const int8_t *xq, const int16_t *bs,
                              float w, __m256 acc) {
    __m256i ia = _mm256_setzero_si256();
    for (int k = 0; k < 8; k++) {
        const __m256i b = _mm256_loadu_si256((const __m256i *)(xq + 32 * k));
        const __m256i pr = _mm256_maddubs_epi16(p->ab[k], _mm256_sign_epi8(b, p->a[k]));
        ia = _mm256_add_epi32(ia, _mm256_madd_epi16(pr, p->s[k]));
    }
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ia), _mm256_set1_ps(p->mult * w), acc);
    if (p->has_min)
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(
                  p->mn, _mm256_loadu_si256((const __m256i *)bs))),
              _mm256_set1_ps(p->mmult * w), acc);
    return acc;
}
#endif

#ifdef RC_AVX2
static inline float v_row_dot(int type, const uint8_t *row, int64_t nb, int bsz,
                              const int8_t *xq, const float *xs, const int16_t *bs) {
    float acc = 0.0f;
    /* a block's integer lanes times its scale, summed in float lanes: one
     * reduction per row instead of one per block */
#define FUSED(fn, k) do { \
        __m256 af = _mm256_setzero_ps(); \
        for (int64_t b = 0; b < nb; b++) { \
            const uint8_t *pb = row + b * bsz; \
            af = _mm256_fmadd_ps(_mm256_cvtepi32_ps(fn(pb, xq + b * 256)), \
                                 _mm256_set1_ps(h2f(pb) * (k) * xs[b]), af); } \
        return hsum_ps8(af); } while (0)
    switch (type) {
        case T_IQ2_XXS: FUSED(fdot_iq2_xxs, 0.125f);
        case T_IQ2_XS:  FUSED(fdot_iq2_xs, 0.125f);
        case T_IQ2_S:   FUSED(fdot_iq2_s, 0.125f);
        case T_IQ3_XXS: FUSED(fdot_iq3_xxs, 0.25f);
        case T_IQ3_S:   FUSED(fdot_iq3_s, 1.0f);
        case T_IQ4_XS:  FUSED(fdot_iq4_xs, 1.0f);
        case T_IQ1_S:
            if (g_fused_k) {              /* block by block, as the unpacker's route adds them */
                for (int64_t b = 0; b < nb; b++) {
                    const uint8_t *pb = row + b * bsz;
                    const float v = (h2f(pb) * 0.125f) * (float)idot_iq1_s(pb, xq + b * 256, bs + b * 16);
                    acc += v * xs[b];
                }
                return acc;
            }
            break;
        case T_Q2_K:    if (g_fused_k) return frow_q2_k(row, nb, xq, xs, bs); break;
        case T_Q3_K:    if (g_fused_k) return frow_q3_k(row, nb, xq, xs, bs); break;
        case T_Q4_K:    if (g_fused_k) return frow_q4_k(row, nb, xq, xs, bs); break;
        case T_Q5_K:    if (g_fused_k) return frow_q5_k(row, nb, xq, xs, bs); break;
        case T_Q6_K:    if (g_fused_k) return frow_q6_k(row, nb, xq, xs, bs); break;
        default: break;
    }
#undef FUSED
    ublock u;
    for (int64_t b = 0; b < nb; b++) {
        int has_min = unpack(type, row + b * bsz, &u);
        float v = u.mult * (float)v_block_idot(&u, xq + b * 256);
        if (has_min) v += u.mmult * (float)v_min_term(&u, bs + b * 16);
        acc += v * xs[b];
    }
    return acc;
}
#endif

static inline float row_dot(int type, const uint8_t *row, int64_t nb, int bsz,
                            const int8_t *xq, const float *xs, const int16_t *bs) {
#ifdef RC_SIMD
    if (ROW_ON(type)) return v_row_dot(type, row, nb, bsz, xq, xs, bs);
    return row_dot_cold(type, row, nb, bsz, xq, xs, bs);
#else
    return row_plain(type, row, nb, bsz, xq, xs, bs);
#endif
}

/* --------------------------------------------- formats in blocks of 32 */

/* Q5_0, Q8_0 and MXFP4 store 32 weights to a block with one scale and no
 * offset. A matrix whose width is not a multiple of 256 (gpt-oss is 2880
 * wide) can only be stored this way, so these are what its files contain;
 * MXFP4 is the 4-bit float format its expert weights ship in. */

RC_API int rc_block_elems(int type) {
    switch (type) {
        case T_Q5_0: case T_Q8_0: case T_MXFP4: case T_Q4_0: case T_IQ4_NL: return 32;
        default: return rc_block_bytes(type) ? 256 : 0;
    }
}

static const int8_t kvalues_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
static float e8m0_half[256];             /* 2^(e - 128), MXFP4's block scale */
__attribute__((constructor)) static void e8m0_init(void) {
    for (int e = 0; e < 256; e++) e8m0_half[e] = ldexpf(1.0f, e - 128);
}

static inline float scale32(int type, const uint8_t *p) {
    if (type == T_MXFP4) return e8m0_half[p[0]];
    return h2f(p);
}

/* the 32 weights of one block as int8 */
static inline void unpack32(int type, const uint8_t *p, int8_t *q) {
    if (type == T_Q8_0) {
        memcpy(q, p + 2, 32);
    } else if (type == T_Q4_0 || type == T_IQ4_NL) {
        const uint8_t *qs = p + 2;
        for (int j = 0; j < 16; j++) {
            const int lo = qs[j] & 0x0F, hi = qs[j] >> 4;
            q[j]      = type == T_Q4_0 ? (int8_t)(lo - 8) : kvalues_iq4nl[lo];
            q[j + 16] = type == T_Q4_0 ? (int8_t)(hi - 8) : kvalues_iq4nl[hi];
        }
    } else if (type == T_Q5_0) {
        uint32_t qh;
        memcpy(&qh, p + 2, 4);
        const uint8_t *qs = p + 6;
        for (int j = 0; j < 16; j++) {
            q[j]      = (int8_t)(((qs[j] & 0x0F) | (((qh >> j) << 4) & 0x10)) - 16);
            q[j + 16] = (int8_t)(((qs[j] >> 4)   | ((qh >> (j + 12)) & 0x10)) - 16);
        }
    } else {
        const uint8_t *qs = p + 1;
        for (int j = 0; j < 16; j++) {
            q[j]      = kvalues_fp4[qs[j] & 0x0F];
            q[j + 16] = kvalues_fp4[qs[j] >> 4];
        }
    }
}

RC_TWINS_BEGIN
PC_FLT float PC(row_dot32)(int type, const uint8_t *row, int64_t nb, int bsz,
                           const int8_t *xq, const float *xs) {
    float acc = 0.0f;
    int8_t q[32];
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *p = row + b * bsz;
        unpack32(type, p, q);
        int32_t s = 0;
        for (int j = 0; j < 32; j++) s += (int32_t)q[j] * (int32_t)xq[32 * b + j];
        acc += (float)s * scale32(type, p) * xs[b];
    }
    return acc;
}

/* x -> int8 with one scale per 32 */
PC_FLT void PC(quantize_x32)(const float *x, int64_t n, int8_t *xq, float *xs) {
    for (int64_t b = 0; b < n / 32; b++) {
        const float *xb = x + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) { float a = fabsf(xb[j]); if (a > amax) amax = a; }
        if (!(amax > 0.0f) || !isfinite(amax)) {
            memset(xq + b * 32, 0, 32); xs[b] = 0.0f;
            continue;
        }
        const float inv = 127.0f / amax;
        for (int j = 0; j < 32; j++) xq[b * 32 + j] = (int8_t)lrintf(xb[j] * inv);
        xs[b] = amax / 127.0f;
    }
}
RC_TWINS_END

#ifdef RC_AVX2
static inline __m256i w32(int type, const uint8_t *p) {
    if (type == T_Q8_0) return _mm256_loadu_si256((const __m256i *)(p + 2));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    if (type == T_Q4_0 || type == T_IQ4_NL) {
        const __m128i v = _mm_loadu_si128((const __m128i *)(p + 2));
        const __m256i idx = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(v, 4), v), m4);
        if (type == T_Q4_0) return _mm256_sub_epi8(idx, _mm256_set1_epi8(8));
        const __m256i tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
        return _mm256_shuffle_epi8(tbl, idx);
    }
    if (type == T_MXFP4) {
        const __m128i v = _mm_loadu_si128((const __m128i *)(p + 1));
        const __m256i idx = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(v, 4), v), m4);
        const __m256i tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)kvalues_fp4));
        return _mm256_shuffle_epi8(tbl, idx);
    }
    uint32_t qh;
    memcpy(&qh, p + 2, 4);
    const __m128i v = _mm_loadu_si128((const __m128i *)(p + 6));
    const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(v, 4), v), m4);
    /* bit i of qh -> byte i */
    __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi32((int)qh),
        _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                          0x0101010101010101LL, 0x0000000000000000LL));
    b = _mm256_or_si256(b, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeLL));
    b = _mm256_cmpeq_epi8(b, _mm256_set1_epi64x(-1LL));
    return _mm256_sub_epi8(_mm256_or_si256(nib, _mm256_and_si256(b, _mm256_set1_epi8(16))),
                           _mm256_set1_epi8(16));
}

static inline float v_row_dot32(int type, const uint8_t *row, int64_t nb, int bsz,
                                const int8_t *xq, const float *xs) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *p = row + b * bsz;
        const __m256i w = w32(type, p);
        const __m256i x = _mm256_loadu_si256((const __m256i *)(xq + 32 * b));
        const __m256i pr = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(pr, ones)),
                              _mm256_set1_ps(scale32(type, p) * xs[b]), acc);
    }
    float t[8];
    _mm256_storeu_ps(t, acc);
    return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
}

/* x -> int8 with one scale per 32 */
static void v_quantize_x32(const float *x, int64_t n, int8_t *xq, float *xs) {
    for (int64_t b = 0; b < n / 32; b++) {
        const float *xb = x + b * 32;
        const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        __m256 v0 = _mm256_loadu_ps(xb), v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16), v3 = _mm256_loadu_ps(xb + 24);
        __m256 mx = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(v0, absm), _mm256_and_ps(v1, absm)),
                                  _mm256_max_ps(_mm256_and_ps(v2, absm), _mm256_and_ps(v3, absm)));
        float t[8];
        _mm256_storeu_ps(t, mx);
        float amax = t[0];
        for (int j = 1; j < 8; j++) if (t[j] > amax) amax = t[j];
        if (!(amax > 0.0f) || !isfinite(amax)) {
            memset(xq + b * 32, 0, 32); xs[b] = 0.0f;
            continue;
        }
        const __m256 inv = _mm256_set1_ps(127.0f / amax);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, inv));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, inv));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, inv));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, inv));
        __m256i p8 = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
        p8 = _mm256_permutevar8x32_epi32(p8, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256((__m256i *)(xq + b * 32), p8);
        xs[b] = amax / 127.0f;
    }
}

static float row_dot32_cold(int type, const uint8_t *row, int64_t nb, int bsz,
                            const int8_t *xq, const float *xs);
static void quantize_x32_cold(const float *x, int64_t n, int8_t *xq, float *xs);
static inline float row_dot32(int type, const uint8_t *row, int64_t nb, int bsz,
                              const int8_t *xq, const float *xs) {
    if (ROW_ON(type)) return v_row_dot32(type, row, nb, bsz, xq, xs);
    return row_dot32_cold(type, row, nb, bsz, xq, xs);
}
static inline void quantize_x32(const float *x, int64_t n, int8_t *xq, float *xs) {
    if (SK_ON(SK_QUANT32)) v_quantize_x32(x, n, xq, xs);
    else quantize_x32_cold(x, n, xq, xs);
}
#elif defined(RC_NEON)
/* the formats in blocks of 32 have no NEON kernel: plain C, which the
 * compiler vectorises */
static inline float row_dot32(int type, const uint8_t *row, int64_t nb, int bsz,
                              const int8_t *xq, const float *xs) {
    return pc_row_dot32(type, row, nb, bsz, xq, xs);
}
static inline void quantize_x32(const float *x, int64_t n, int8_t *xq, float *xs) {
    pc_quantize_x32(x, n, xq, xs);
}
#endif

/* A vector quantised the way a given matrix format needs it. */
typedef struct { int8_t *q; float *s; int16_t *b; const float *x; } qvec;
static float dotf(const float *a, const float *b, int n);

/* A matrix type below zero is plain float32, multiplied as it is: nothing is
 * rounded, which is what an unquantised file needs and what lets a test
 * compare this engine with a reference to five decimal places. */
static inline int elems_any(int type) { return type < 0 ? 1 : rc_block_elems(type); }

/* 16-bit floats, multiplied as they are stored: type -2 is BF16 (the top
 * half of a float32), -3 the IEEE half. Nothing is rounded, and a matrix
 * takes half the memory, and half the reading, of its float32 copy. */
static inline float f16_one(int type, const uint8_t *p) {
    if (type == -3) {
#if defined(__aarch64__)
        __fp16 h;
        memcpy(&h, p, 2);
        return (float)h;
#else
        return h2f(p);
#endif
    }
    uint16_t h;
    memcpy(&h, p, 2);
    const uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static float dot16_plain(int type, const uint8_t *w, const float *x, int n) {
    float a[16] = {0};
    int j = 0;
    if (type == -2) {
        for (; j + 16 <= n; j += 16)
            for (int k = 0; k < 16; k++) {
                uint16_t h;
                memcpy(&h, w + 2 * (size_t)(j + k), 2);
                const uint32_t u = (uint32_t)h << 16;
                float f;
                memcpy(&f, &u, 4);
                a[k] += f * x[j + k];
            }
    } else {
        for (; j + 16 <= n; j += 16)
            for (int k = 0; k < 16; k++)
                a[k] += f16_one(type, w + 2 * (size_t)(j + k)) * x[j + k];
    }
    float s = 0.0f;
    for (int k = 0; k < 16; k++) s += a[k];
    for (; j < n; j++) s += f16_one(type, w + 2 * (size_t)j) * x[j];
    return s;
}
#ifdef RC_AVX2
static inline __m256 ld16(int type, const uint8_t *p) {
    const __m128i h = _mm_loadu_si128((const __m128i *)p);
    if (type == -3) return _mm256_cvtph_ps(h);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
}
static float v_dot16(int type, const uint8_t *w, const float *x, int n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    int j = 0;
    for (; j + 32 <= n; j += 32) {
        const uint8_t *p = w + 2 * (size_t)j;
        a0 = _mm256_fmadd_ps(ld16(type, p),      _mm256_loadu_ps(x + j),      a0);
        a1 = _mm256_fmadd_ps(ld16(type, p + 16), _mm256_loadu_ps(x + j + 8),  a1);
        a2 = _mm256_fmadd_ps(ld16(type, p + 32), _mm256_loadu_ps(x + j + 16), a2);
        a3 = _mm256_fmadd_ps(ld16(type, p + 48), _mm256_loadu_ps(x + j + 24), a3);
    }
    for (; j + 8 <= n; j += 8)
        a0 = _mm256_fmadd_ps(ld16(type, w + 2 * (size_t)j), _mm256_loadu_ps(x + j), a0);
    float t[8];
    _mm256_storeu_ps(t, _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    float s = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
    for (; j < n; j++) s += f16_one(type, w + 2 * (size_t)j) * x[j];
    return s;
}
#endif
static inline float dot16(int type, const uint8_t *w, const float *x, int n) {
#ifdef RC_AVX2
    if (SK_ON(SK_DOTF)) return v_dot16(type, w, x, n);
#endif
    return dot16_plain(type, w, x, n);
}
/* for the tests: the kernel and its plain form, on one row */
RC_API float rc_dot16(int type, const uint8_t *w, const float *x, int n, int plain) {
    rc_init();
    return plain ? dot16_plain(type, w, x, n) : dot16(type, w, x, n);
}

static int qvec_alloc(qvec *v, int64_t n) {
    v->q = (int8_t *)_mm_malloc((size_t)n + 64, 32);
    v->s = (float *)malloc(sizeof(float) * (size_t)(n / 32 + 8));
    v->b = (int16_t *)malloc(sizeof(int16_t) * (size_t)(n / 16 + 16));
    return v->q && v->s && v->b;
}
static void qvec_free(qvec *v) { _mm_free(v->q); free(v->s); free(v->b); }

static int quantize_for(int type, const float *x, int64_t n, qvec *v) {
    if (type < 0) { v->x = x; return 0; }
    const int g = rc_block_elems(type);
    if (!g || n % g) return -1;
    if (g == 32) quantize_x32(x, n, v->q, v->s);
    else quantize_x(x, n, v->q, v->s, v->b);
    return 0;
}

static inline float row_dot_any(int type, const uint8_t *row, int64_t n, const qvec *v) {
    if (type < -1) return dot16(type, row, v->x, (int)n);
    if (type < 0) return dotf((const float *)row, v->x, (int)n);
    const int bsz = rc_block_bytes(type);
    if (rc_block_elems(type) == 32) return row_dot32(type, row, n / 32, bsz, v->q, v->s);
    return row_dot(type, row, n / 256, bsz, v->q, v->s, v->b);
}

static inline int64_t row_bytes_any(int type, int64_t cols) {
    if (type < -1) return cols * 2;
    if (type < 0) return cols * (int64_t)sizeof(float);
    return cols / rc_block_elems(type) * rc_block_bytes(type);
}

/* Read-ahead. When a model is larger than the free RAM, the experts a token
 * picks are usually not in memory, and touching them faults them in one 4 KB
 * page at a time, one thread waiting on each. Telling the OS the whole list
 * up front turns that into a few large reads issued together. Costs a system
 * call and nothing else when the pages are already in memory. */
typedef struct { void *addr; size_t len; } rc_range;
#if defined(_WIN32)
/* Looked up by name: not every compiler's Windows headers declare it. */
static void rc_prefetch_ranges(rc_range *r, int c) {
    typedef BOOL (WINAPI *pf_fn)(HANDLE, ULONG_PTR, void *, ULONG);
    static pf_fn fn = NULL;
    static int looked = 0;
    if (!looked) {
        HMODULE k = GetModuleHandleA("kernel32.dll");
        fn = k ? (pf_fn)(void *)GetProcAddress(k, "PrefetchVirtualMemory") : NULL;
        looked = 1;
    }
    if (fn) fn(GetCurrentProcess(), (ULONG_PTR)c, r, 0);
}
#else
#include <sys/mman.h>
#include <unistd.h>
static void rc_prefetch_ranges(rc_range *r, int c) {
    const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
    for (int i = 0; i < c; i++) {
        const uintptr_t a = (uintptr_t)r[i].addr, a0 = a & ~(pg - 1);
        madvise((void *)a0, (size_t)(a - a0) + r[i].len, MADV_WILLNEED);
    }
}
#endif
static int g_prefetch = 1;
static int g_pf_skip = 0;           /* set while the experts come from the cache */
RC_API void rc_set_prefetch(int on) { g_prefetch = on; }

static pl_mutex pf_lock;
static pl_cond pf_cv;
static rc_range pf_req[192];
static int pf_n = 0, pf_started = 0;
#if defined(_WIN32)
static DWORD WINAPI pf_worker(LPVOID arg) {
#else
static void *pf_worker(void *arg) {
#endif
    (void)arg;
    rc_range r[192];
    for (;;) {
        pl_lock(&pf_lock);
        while (pf_n == 0) pl_wait(&pf_cv, &pf_lock);
        const int c = pf_n;
        memcpy(r, pf_req, sizeof(rc_range) * (size_t)c);
        pf_n = 0;
        pl_unlock(&pf_lock);
        rc_prefetch_ranges(r, c);
    }
    return 0;
}

static void prefetch_experts(const uint8_t *wg, int64_t gsz, const uint8_t *wu, int64_t usz,
                             const uint8_t *wd, int64_t dsz, const int32_t *ex, int n) {
    if (!g_prefetch || g_pf_skip || n < 1) return;
    if (n > 64) n = 64;
    /* Asking the system to read ahead is not free even when every page is
     * already in memory: about half a millisecond on Windows, and on Linux
     * a walk over every page of the range; a token asks once per layer. So
     * the request is handed to a helper thread: the token starts computing
     * at once, and when the pages do have to come from the drive the
     * helper's one large read is already under way by the time a worker
     * faults on them. */
    rc_range r[192];
    int c = 0;
    for (int i = 0; i < n; i++) {
        r[c].addr = (void *)(wg + ex[i] * gsz); r[c++].len = (size_t)gsz;
        r[c].addr = (void *)(wu + ex[i] * usz); r[c++].len = (size_t)usz;
        r[c].addr = (void *)(wd + ex[i] * dsz); r[c++].len = (size_t)dsz;
    }
    if (!pf_started) {
#if defined(_WIN32)
        InitializeCriticalSection(&pf_lock);
        InitializeConditionVariable(&pf_cv);
        HANDLE th = CreateThread(NULL, 0, pf_worker, NULL, 0, NULL);
        if (th) { CloseHandle(th); pf_started = 1; } else pf_started = -1;
#else
        pthread_t th;
        pthread_mutex_init(&pf_lock, NULL);
        pthread_cond_init(&pf_cv, NULL);
        if (pthread_create(&th, NULL, pf_worker, NULL) == 0) {
            pthread_detach(th); pf_started = 1;
        } else pf_started = -1;
#endif
    }
    if (pf_started < 0) { rc_prefetch_ranges(r, c); return; }
    pl_lock(&pf_lock);
    memcpy(pf_req, r, sizeof(rc_range) * (size_t)c);     /* the newest request wins */
    pf_n = c;
    pl_unlock(&pf_lock);
    pl_wake(&pf_cv);
}

/* rows per chunk: small enough that fast and slow cores even out, large
 * enough that taking a chunk costs nothing beside doing it */
static int64_t g_chunk_big = 64, g_chunk_mid = 16;
RC_API void rc_chunks(int big, int mid) { g_chunk_big = big; g_chunk_mid = mid; }
static inline int64_t pf_chunk(int64_t rows) {
    return rows >= 4096 ? g_chunk_big : rows >= 512 ? g_chunk_mid : 8;
}

typedef struct { int type; const uint8_t *w; int64_t cols, rb; const float *bias;
                 float *y; qvec *v; } ga_ctx;
static void ga_run(void *p, int64_t lo, int64_t hi) {
    const ga_ctx *c = (const ga_ctx *)p;
    for (int64_t r = lo; r < hi; r++)
        c->y[r] = row_dot_any(c->type, c->w + r * c->rb, c->cols, c->v)
                + (c->bias ? c->bias[r] : 0.0f);
}

/* Reading a prompt a layer at a time (rc_prompt_any). The per-token code
 * runs as it is, but a matrix product whose input is known for every token
 * of the prompt has been worked out for all of them at once ("given"), and
 * one whose input a token only produces now is put aside to be done for all
 * of them afterwards ("taken": the input is kept, the result is zero). */
typedef struct { const uint8_t *w; float *buf; int64_t rows, cols; int take, hits; } bh_ent;
static bh_ent g_bh[8];
static int g_bh_n = 0;
static __thread int64_t g_bh_t = 0;        /* which token of the batch */
static int g_bl_on = 0, g_bl_L = 0, g_bl_part = 0;   /* one layer; 1 = attention half, 2 = the rest */
static int g_bx_on = 0, g_bx_k = 0;        /* experts: note the choice, run them later */
static int32_t *g_bx_ex = NULL;
static float *g_bx_wt = NULL;

static inline int bh_try(const uint8_t *w, int64_t rows, int64_t cols,
                         const float *x, const float *bias, float *y) {
    for (int i = 0; i < g_bh_n; i++) {
        bh_ent *e = &g_bh[i];
        if (e->w != w || e->rows != rows || e->cols != cols) continue;
        if (e->take) {
            memcpy(e->buf + g_bh_t * cols, x, sizeof(float) * (size_t)cols);
            memset(y, 0, sizeof(float) * (size_t)rows);
        } else {
            memcpy(y, e->buf + g_bh_t * rows, sizeof(float) * (size_t)rows);
            if (bias) for (int64_t r = 0; r < rows; r++) y[r] += bias[r];
        }
        __atomic_fetch_add(&e->hits, 1, __ATOMIC_RELAXED);
        return 1;
    }
    return 0;
}

/* y = W x (+ bias) for a float x; W in any supported format */
static int gemv_any(int type, const uint8_t *w, int64_t rows, int64_t cols,
                    const float *x, const float *bias, float *y, qvec *v) {
    if (g_bh_n && bh_try(w, rows, cols, x, bias, y)) return 0;
    if (quantize_for(type, x, cols, v)) return -1;
    ga_ctx c = { type, w, cols, row_bytes_any(type, cols), bias, y, v };
    rc_pfor(rows, pf_chunk(rows), ga_run, &c);
    return 0;
}

/* NemoChonk's activation: the square of what is above zero, after a soft
 * cap at `lim` (lim * tanh(u / lim)). No gate. */
static float g_relu_clamp = 16.0f;
static inline float relu_sq(float u, float lim) {
    if (!(u > 0.0f)) return 0.0f;
    if (lim > 0.0f) u = lim * tanhf(u / lim);
    return u * u;
}

/* silu(g) * u, each half limited first where the layer says so. Set around
 * one layer's experts, by the thread that then runs them on the pool. */
static float g_glu_lim = 0.0f;
static int g_glu_pre = 0;           /* DeepSeek V4.1: the gate is limited before silu */
static inline float glu_lim(float g, float u, float lim) {
    if (g_glu_pre && lim > 0.0f && g > lim) g = lim;
    float a = siluf(g);
    if (lim > 0.0f) {
        if (!g_glu_pre && a > lim) a = lim;
        u = u > lim ? lim : (u < -lim ? -lim : u);
    }
    return a * u;
}

static inline float act_glu(int act, float g, float u) {
    if (act == 1) {                       /* gpt-oss: clamped, sharper gate */
        const float x = g < 7.0f ? g : 7.0f;
        const float y = u > 7.0f ? 7.0f : (u < -7.0f ? -7.0f : u);
        return x / (1.0f + fexpf(-1.702f * x)) * (y + 1.0f);
    }
    if (act == 2) {                       /* Gemma: GELU, tanh form */
        const float t = tanhf(0.7978845608f * (g + 0.044715f * g * g * g));
        return 0.5f * g * (1.0f + t) * u;
    }
    return glu_lim(g, u, g_glu_lim);
}

/* Mixture of experts for any format, with optional biases.
 *   out[i] = sum_j wt[i,j] * (down_e(act(gate_e x_i + bg_e, up_e x_i + bu_e)) + bd_e)
 * bg, bu: [n_expert, n_ff] or NULL.  bd: [n_expert, n_embd] or NULL.
 * act: 0 = SiLU gate (Qwen), 1 = gpt-oss. */
static int moe_any_per(int tg, const uint8_t *wg, int tu, const uint8_t *wu,
                      int td, const uint8_t *wd,
                      const float *bg, const float *bu, const float *bd,
                      int n_expert, int64_t n_ff, int64_t n_embd,
                      const float *x, int n, const int32_t *ex, const float *wt,
                      int k, int act, float *out, int64_t per);

RC_API int rc_moe_any(int tg, const uint8_t *wg, int tu, const uint8_t *wu,
                      int td, const uint8_t *wd,
                      const float *bg, const float *bu, const float *bd,
                      int n_expert, int64_t n_ff, int64_t n_embd,
                      const float *x, int n, const int32_t *ex, const float *wt,
                      int k, int act, float *out) {
    return moe_any_per(tg, wg, tu, wu, td, wd, bg, bu, bd, n_expert, n_ff, n_embd,
                       x, n, ex, wt, k, act, out, n_ff);
}

typedef struct {
    int tg, tu, td; const uint8_t *wg, *wu, *wd; const float *bg, *bu, *bd;
    int64_t n_ff, n_embd, per, grow, urow, drow;
    const int32_t *ei; const float *wi; int k, act;
    qvec *qg, *qu, *qh; float *h, *oi;
} ma_ctx;
static void ma_up(void *p, int64_t lo, int64_t hi) {
    const ma_ctx *c = (const ma_ctx *)p;
    for (int64_t j = lo; j < hi; j++) {
        const int64_t e = j / c->n_ff, r = j % c->n_ff, E = c->ei[e];
        if (c->act == 3) {                /* no gate: up, squared ReLU, down */
            float u1 = row_dot_any(c->tu, c->wu + (E * c->per + r) * c->urow, c->n_embd, c->qu);
            if (c->bu) u1 += c->bu[E * c->n_ff + r];
            c->h[j] = relu_sq(u1, g_relu_clamp);
            continue;
        }
        float g = row_dot_any(c->tg, c->wg + (E * c->per + r) * c->grow, c->n_embd, c->qg);
        float u = row_dot_any(c->tu, c->wu + (E * c->per + r) * c->urow, c->n_embd, c->qu);
        if (c->bg) g += c->bg[E * c->n_ff + r];
        if (c->bu) u += c->bu[E * c->n_ff + r];
        c->h[j] = act_glu(c->act, g, u);
    }
}
static void ma_down(void *p, int64_t lo, int64_t hi) {
    const ma_ctx *c = (const ma_ctx *)p;
    for (int64_t r = lo; r < hi; r++) {
        float acc = 0.0f;
        for (int e = 0; e < c->k; e++) {
            const int64_t E = c->ei[e];
            float d = row_dot_any(c->td, c->wd + (E * c->n_embd + r) * c->drow, c->n_ff, &c->qh[e]);
            if (c->bd) d += c->bd[E * c->n_embd + r];
            acc += c->wi[e] * d;
        }
        c->oi[r] = acc;
    }
}

/* per: rows each expert takes in the gate and up stacks. It is n_ff, or
 * 2 n_ff when a file keeps an expert's gate and up rows in one matrix
 * (Mistral 4): then wu points n_ff rows into the same stack as wg. */
static int moe_any_per(int tg, const uint8_t *wg, int tu, const uint8_t *wu,
                      int td, const uint8_t *wd,
                      const float *bg, const float *bu, const float *bd,
                      int n_expert, int64_t n_ff, int64_t n_embd,
                      const float *x, int n, const int32_t *ex, const float *wt,
                      int k, int act, float *out, int64_t per) {
    if (!elems_any(tg) || !elems_any(tu) || !elems_any(td) ||
        n_embd % elems_any(tg) || n_embd % elems_any(tu) ||
        n_ff % elems_any(td) || k < 1 || k > 64 || n < 1) return -1;
    rc_init();
    for (int p = 0; p < n * k; p++) if (ex[p] < 0 || ex[p] >= n_expert) return -3;
    const int64_t grow = row_bytes_any(tg, n_embd), urow = row_bytes_any(tu, n_embd);
    if (per == n_ff)
        prefetch_experts(wg, n_ff * grow, wu, n_ff * urow, wd,
                         n_embd * row_bytes_any(td, n_ff), ex, n * k);
    const int64_t drow = row_bytes_any(td, n_ff);
    qvec qg, qu, qh[64];
    float *h = (float *)malloc(sizeof(float) * (size_t)k * n_ff);
    int ok = qvec_alloc(&qg, n_embd) && qvec_alloc(&qu, n_embd) && h != NULL;
    for (int e = 0; e < k; e++) ok = qvec_alloc(&qh[e], n_ff) && ok;
    int rc = ok ? 0 : -2;
    for (int i = 0; i < n && rc == 0; i++) {
        const float *xi = x + (size_t)i * n_embd;
        const int32_t *ei = ex + (size_t)i * k;
        const float *wi = wt + (size_t)i * k;
        quantize_for(tg, xi, n_embd, &qg);
        quantize_for(tu, xi, n_embd, &qu);
        float *oi = out + (size_t)i * n_embd;
        ma_ctx c = { tg, tu, td, wg, wu, wd, bg, bu, bd, n_ff, n_embd, per,
                     grow, urow, drow, ei, wi, k, act, &qg, &qu, qh, h, oi };
        rc_pfor((int64_t)k * n_ff, pf_chunk(n_ff), ma_up, &c);
        for (int e = 0; e < k; e++) quantize_for(td, h + (size_t)e * n_ff, n_ff, &qh[e]);
        rc_pfor(n_embd, pf_chunk(n_embd), ma_down, &c);
    }
    qvec_free(&qg); qvec_free(&qu);
    for (int e = 0; e < k; e++) qvec_free(&qh[e]);
    free(h);
    return rc;
}

/* Several matrices applied to one input as a single job for the cores: one
 * hand-out and one wait instead of one per matrix, which is what a layer
 * with six of them (two only a few rows tall) otherwise pays. Every row is
 * computed exactly as gemv_any computes it. v256 / v32: scratch for the
 * input rounded per 256 and per 32, as the formats in use need. */
#define GX_MAX 8
typedef struct { int n; int type[GX_MAX]; const uint8_t *w[GX_MAX]; int64_t rb[GX_MAX];
                 int64_t first[GX_MAX + 1]; float *y[GX_MAX]; int64_t cols;
                 const qvec *v[GX_MAX]; } gx_ctx;
static void gx_run(void *p, int64_t lo, int64_t hi) {
    const gx_ctx *c = (const gx_ctx *)p;
    for (int i = 0; i < c->n; i++) {
        const int64_t a = lo > c->first[i] ? lo : c->first[i];
        const int64_t b = hi < c->first[i + 1] ? hi : c->first[i + 1];
        for (int64_t r = a; r < b; r++) {
            const int64_t rr = r - c->first[i];
            c->y[i][rr] = row_dot_any(c->type[i], c->w[i] + rr * c->rb[i], c->cols, c->v[i]);
        }
    }
}
static int gemv_multi(int n, const int *type, const uint8_t *const *w, const int64_t *rows,
                      float *const *y, int64_t cols, const float *x, qvec *v256, qvec *v32) {
    int multi = n >= 2 && n <= GX_MAX && !g_bh_n;
    if (!multi) {
        for (int i = 0; i < n; i++)
            if (gemv_any(type[i], w[i], rows[i], cols, x, NULL, y[i], v256)) return -1;
        return 0;
    }
    gx_ctx c;
    int did256 = 0, did32 = 0;
    c.n = n; c.cols = cols; c.first[0] = 0;
    v256->x = x; v32->x = x;
    for (int i = 0; i < n; i++) {
        const int g = elems_any(type[i]);
        if (!g || cols % g) return -1;
        if (type[i] >= 0 && g == 32 && !did32) { quantize_for(type[i], x, cols, v32); did32 = 1; }
        if (type[i] >= 0 && g != 32 && !did256) { quantize_for(type[i], x, cols, v256); did256 = 1; }
        c.type[i] = type[i]; c.w[i] = w[i]; c.y[i] = y[i];
        c.rb[i] = row_bytes_any(type[i], cols);
        c.v[i] = g == 32 ? v32 : v256;
        c.first[i + 1] = c.first[i] + rows[i];
    }
    rc_pfor(c.first[n], pf_chunk(c.first[n]), gx_run, &c);
    return 0;
}

/* NemoChonk's experts: no gate, `lat` wide in and out.
 *   out = sum_j wt[j] * down_e( relu_sq(up_e x) ),  e = ex[j]
 * The scratch (see nx_alloc) is the caller's, kept for the whole token. */
typedef struct {
    int tu, td, bu, bd, k; float lim;
    const uint8_t *wu, *wd; int64_t n_ff, lat, nbx, nbh, urow, drow, uexp, dexp;
    const int32_t *ei; const float *wi;
    qvec xq; float *h; int8_t *hq; float *hs; int16_t *hb; float *out;
} nx_ctx;
static void nx_up(void *p, int64_t lo, int64_t hi) {
    const nx_ctx *c = (const nx_ctx *)p;
    for (int64_t j = lo; j < hi; j++) {
        const int64_t e = j / c->n_ff, r = j - e * c->n_ff;
        c->h[j] = relu_sq(row_dot(c->tu, c->wu + c->ei[e] * c->uexp + r * c->urow, c->nbx, c->bu,
                                  c->xq.q, c->xq.s, c->xq.b), c->lim);
    }
}
static void nx_quant(void *p, int64_t lo, int64_t hi) {
    const nx_ctx *c = (const nx_ctx *)p;
    for (int64_t e = lo; e < hi; e++)
        quantize_x(c->h + e * c->n_ff, c->n_ff, c->hq + e * c->n_ff,
                   c->hs + e * c->nbh, c->hb + e * c->nbh * 16);
}
static void nx_down(void *p, int64_t lo, int64_t hi) {
    const nx_ctx *c = (const nx_ctx *)p;
    for (int64_t r = lo; r < hi; r++) {
        float acc = 0.0f;
        for (int e = 0; e < c->k; e++) {
            const float d = row_dot(c->td, c->wd + c->ei[e] * c->dexp + r * c->drow, c->nbh, c->bd,
                                    c->hq + e * c->n_ff, c->hs + e * c->nbh, c->hb + e * c->nbh * 16);
            acc += c->wi[e] * d;
        }
        c->out[r] = acc;
    }
}
static void nx_free(nx_ctx *c) {
    qvec_free(&c->xq); _mm_free(c->h); _mm_free(c->hq); free(c->hs); free(c->hb);
}
static int nx_alloc(nx_ctx *c, int64_t lat, int64_t n_ff, int k) {
    memset(c, 0, sizeof *c);
    int ok = qvec_alloc(&c->xq, lat);
    c->h = (float *)_mm_malloc(sizeof(float) * (size_t)(k * n_ff + 16), 32);
    c->hq = (int8_t *)_mm_malloc((size_t)(k * n_ff + 64), 32);
    c->hs = (float *)malloc(sizeof(float) * (size_t)(k * (n_ff / 256 + 1)));
    c->hb = (int16_t *)malloc(sizeof(int16_t) * (size_t)(k * (n_ff / 256 + 1) * 16));
    return ok && c->h && c->hq && c->hs && c->hb;
}
/* 1 when these experts can go through nemo_moe: both stacks in a format
 * with 256 weights to a block, and widths that are whole blocks */
static int nx_can(int tu, int td, int64_t n_ff, int64_t lat) {
    return tu >= 0 && td >= 0 && rc_block_elems(tu) == 256 && rc_block_elems(td) == 256 &&
           n_ff > 0 && lat > 0 && n_ff % 256 == 0 && lat % 256 == 0;
}
static int nemo_moe(nx_ctx *c, int tu, const uint8_t *wu, int td, const uint8_t *wd,
                    int n_expert, int64_t n_ff, int64_t lat, const float *x,
                    const int32_t *ex, const float *wt, int k, float lim, float *out) {
    for (int j = 0; j < k; j++) if (ex[j] < 0 || ex[j] >= n_expert) return -3;
    c->tu = tu; c->td = td; c->bu = rc_block_bytes(tu); c->bd = rc_block_bytes(td);
    c->k = k; c->lim = lim; c->wu = wu; c->wd = wd; c->n_ff = n_ff; c->lat = lat;
    c->nbx = lat / 256; c->nbh = n_ff / 256;
    c->urow = c->nbx * c->bu; c->drow = c->nbh * c->bd;
    c->uexp = n_ff * c->urow; c->dexp = lat * c->drow;
    c->ei = ex; c->wi = wt; c->out = out;
    prefetch_experts(wu, c->uexp, wu, c->uexp, wd, c->dexp, ex, k);
    quantize_x(x, lat, c->xq.q, c->xq.s, c->xq.b);
    rc_pfor((int64_t)k * n_ff, 128, nx_up, c);
    nx_quant(c, 0, k);
    rc_pfor(lat, 8, nx_down, c);
    return 0;
}

/* ------------------------------------------------------------------- gemm */
/* Up to three matrices applied to the same input as one job: a layer's
 * query, key and value, or its gate and up. One hand-out to the cores
 * instead of three. */
typedef struct { int n; int type[3]; const uint8_t *w[3]; int64_t rows[3]; float *y[3];
                 int64_t nb; const int8_t *xq; const float *xs; const int16_t *bs;
                 int silu; float *out; } gm_ctx;
static inline float row_dot(int type, const uint8_t *row, int64_t nb, int bsz,
                            const int8_t *xq, const float *xs, const int16_t *bs);
static inline float siluf(float x);
static void gm_run(void *p, int64_t lo, int64_t hi) {
    const gm_ctx *c = (const gm_ctx *)p;
    if (c->silu) {                        /* gate and up, row by row, then the product */
        const int b0 = rc_block_bytes(c->type[0]), b1 = rc_block_bytes(c->type[1]);
        for (int64_t r = lo; r < hi; r++) {
            const float g = row_dot(c->type[0], c->w[0] + r * c->nb * b0, c->nb, b0, c->xq, c->xs, c->bs);
            const float u = row_dot(c->type[1], c->w[1] + r * c->nb * b1, c->nb, b1, c->xq, c->xs, c->bs);
            c->out[r] = glu_lim(g, u, g_glu_lim);
        }
        return;
    }
    int64_t base = 0;
    for (int i = 0; i < c->n; i++) {
        const int64_t a = lo > base ? lo : base;
        const int64_t b = hi < base + c->rows[i] ? hi : base + c->rows[i];
        if (a < b) {
            const int bsz = rc_block_bytes(c->type[i]);
            for (int64_t r = a - base; r < b - base; r++)
                c->y[i][r] = row_dot(c->type[i], c->w[i] + r * c->nb * bsz, c->nb, bsz,
                                     c->xq, c->xs, c->bs);
        }
        base += c->rows[i];
    }
}

typedef struct { int type; const uint8_t *w; int64_t nb, row_bytes; int bsz;
                 const int8_t *xq; const float *xs; const int16_t *bs; float *y; } gp_ctx;
static void gp_run(void *p, int64_t lo, int64_t hi) {
    const gp_ctx *c = (const gp_ctx *)p;
    for (int64_t r = lo; r < hi; r++)
        c->y[r] = row_dot(c->type, c->w + r * c->row_bytes, c->nb, c->bsz,
                          c->xq, c->xs, c->bs);
}


#ifdef RC_AVX2
/* The batched product, laid out for the cache. The inputs are regrouped by
 * block column and cut into runs of GB_SB vectors; a thread takes GB_RC rows
 * and, for one block column at a time, uses those rows' blocks on one run.
 * What the inner loop touches (a run's slice of the inputs, the sums) is
 * about 25 KB and stays in the nearest cache. */
#define GB_SB 48
#define GB_RC 8
typedef struct { int type; const uint8_t *w; int64_t nb, row_bytes; int bsz; int64_t rows;
                 int B; const int8_t *xq; const float *xs; const int16_t *bs; float *y; } gb_ctx;
/* The same with fewer instructions to a weight. Moving a weight's sign onto
 * the input (upre_acc) costs a load and a shuffle for every 32 products. Here
 * the weights are made positive instead, by adding 64 to those of formats
 * that have negative ones; what that adds to the product is 64 x scale x the
 * input's sum, and those sums are at hand, so it is taken off again in whole
 * numbers, once per block. Processors with AVX-VNNI also multiply by the
 * scale and add in one instruction: two per 32 weights in all, from five. */
typedef struct { __m256i a[8], s[8], mn; float mult, mmult; int has_min; } upos;
static inline int upos_make(const ublock *u, int has_min, upos *p) {
    __m256i low = _mm256_setzero_si256(), high = low;
    for (int k = 0; k < 8; k++) {
        p->a[k] = _mm256_load_si256((const __m256i *)(u->q + 32 * k));
        low = _mm256_min_epi8(low, p->a[k]); high = _mm256_max_epi8(high, p->a[k]);
        p->s[k] = _mm256_set_m128i(_mm_set1_epi16(u->sc[2 * k + 1]), _mm_set1_epi16(u->sc[2 * k]));
    }
    p->mult = u->mult; p->mmult = u->mmult; p->has_min = has_min;
    if (has_min) p->mn = _mm256_loadu_si256((const __m256i *)u->mn);
    if (_mm256_testz_si256(low, low)) return 1;               /* none below zero */
    if (has_min) return 0;                                    /* no format has both */
    /* beyond 64 either way (IQ4_XS: -127 to 113) the offset does not help, or
     * a sum of two products would not fit in 16 bits */
    if (_mm256_movemask_epi8(_mm256_or_si256(_mm256_cmpgt_epi8(_mm256_set1_epi8(-64), low),
                                             _mm256_cmpgt_epi8(high, _mm256_set1_epi8(64))))) return 0;
    int16_t mn[16];
    for (int k = 0; k < 8; k++) p->a[k] = _mm256_add_epi8(p->a[k], _mm256_set1_epi8(64));
    for (int j = 0; j < 16; j++) mn[j] = (int16_t)(-64 * u->sc[j]);
    p->mn = _mm256_loadu_si256((const __m256i *)mn);
    p->mmult = u->mult; p->has_min = 1;
    return 1;
}
#define GB_POS(NAME, ATTR, MADD) \
ATTR static void NAME(void *p, int64_t lo, int64_t hi) { \
    const gb_ctx *c = (const gb_ctx *)p; \
    const int B = c->B; \
    const int64_t nb = c->nb; \
    __m256 acc[GB_RC][GB_SB]; \
    ublock u; \
    upos pu; \
    upre ps; \
    for (int64_t r0 = lo; r0 < hi; r0 += GB_RC) { \
        const int nr = (int)(hi - r0 < GB_RC ? hi - r0 : GB_RC); \
        for (int b0 = 0, sb = 0; b0 < B; b0 += GB_SB, sb++) { \
            const int cnt = B - b0 < GB_SB ? B - b0 : GB_SB; \
            for (int rr = 0; rr < nr; rr++) \
                for (int b = 0; b < cnt; b++) acc[rr][b] = _mm256_setzero_ps(); \
            for (int64_t k = 0; k < nb; k++) { \
                const size_t at = ((size_t)sb * nb + k) * GB_SB; \
                const int8_t *xk = c->xq + at * 256; \
                const int16_t *bk = c->bs + at * 16; \
                const float *sk = c->xs + at; \
                for (int rr = 0; rr < nr; rr++) { \
                    const uint8_t *blk = c->w + (r0 + rr) * c->row_bytes + k * c->bsz; \
                    const int hm = unpack(c->type, blk, &u); \
                    if (!upos_make(&u, hm, &pu)) { \
                        upre_make(&u, hm, &ps); \
                        for (int b = 0; b < cnt; b++) \
                            acc[rr][b] = upre_acc(&ps, xk + (size_t)b * 256, bk + (size_t)b * 16, \
                                                  sk[b], acc[rr][b]); \
                        continue; \
                    } \
                    const __m256i a0 = pu.a[0], a1 = pu.a[1], a2 = pu.a[2], a3 = pu.a[3], \
                                  a4 = pu.a[4], a5 = pu.a[5], a6 = pu.a[6], a7 = pu.a[7]; \
                    for (int b = 0; b < cnt; b++) { \
                        const __m256i *x = (const __m256i *)(xk + (size_t)b * 256); \
                        __m256i ia = _mm256_madd_epi16(_mm256_maddubs_epi16(a0, _mm256_load_si256(x)), pu.s[0]); \
                        ia = MADD(ia, _mm256_maddubs_epi16(a1, _mm256_load_si256(x + 1)), pu.s[1]); \
                        ia = MADD(ia, _mm256_maddubs_epi16(a2, _mm256_load_si256(x + 2)), pu.s[2]); \
                        ia = MADD(ia, _mm256_maddubs_epi16(a3, _mm256_load_si256(x + 3)), pu.s[3]); \
                        ia = MADD(ia, _mm256_maddubs_epi16(a4, _mm256_load_si256(x + 4)), pu.s[4]); \
                        ia = MADD(ia, _mm256_maddubs_epi16(a5, _mm256_load_si256(x + 5)), pu.s[5]); \
                        ia = MADD(ia, _mm256_maddubs_epi16(a6, _mm256_load_si256(x + 6)), pu.s[6]); \
                        ia = MADD(ia, _mm256_maddubs_epi16(a7, _mm256_load_si256(x + 7)), pu.s[7]); \
                        __m256 r = acc[rr][b]; \
                        r = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ia), _mm256_set1_ps(pu.mult * sk[b]), r); \
                        if (pu.has_min) \
                            r = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(pu.mn, \
                                    _mm256_loadu_si256((const __m256i *)(bk + (size_t)b * 16)))), \
                                    _mm256_set1_ps(pu.mmult * sk[b]), r); \
                        acc[rr][b] = r; \
                    } \
                } \
            } \
            for (int rr = 0; rr < nr; rr++) \
                for (int b = 0; b < cnt; b++) \
                    c->y[(size_t)(b0 + b) * c->rows + r0 + rr] = hsum_ps8(acc[rr][b]); \
        } \
    } \
}
#define GB_ADD2(ia, p, s) _mm256_add_epi32(ia, _mm256_madd_epi16(p, s))
GB_POS(gb_run_pos, , GB_ADD2)
#if (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11) || (defined(__clang__) && __clang_major__ >= 12)
#define RC_VNNI 1
GB_POS(gb_run_vnni, __attribute__((target("avx2,fma,f16c,avxvnni"))), _mm256_dpwssd_avx_epi32)
#include <cpuid.h>
static int has_vnni(void) {
    static int has = -1;
    if (has < 0) {
        unsigned a = 0, b = 0, c = 0, d = 0;
        has = __get_cpuid_count(7, 0, &a, &b, &c, &d) && a >= 1 &&
              __get_cpuid_count(7, 1, &a, &b, &c, &d) && ((a >> 4) & 1);
    }
    return has;
}
#else
#define gb_run_vnni gb_run_pos
static int has_vnni(void) { return 0; }
#endif
/* which of them rc_gemm uses: 0 signs moved (the oldest), 1 positive weights,
 * 2 with AVX-VNNI; -1: the best there is, once it has been seen to agree */
static int g_gb_kind = -1;
RC_API int rc_gemm_kind(int kind) {
    if (kind == 2 && !has_vnni()) return -1;
    if (kind >= -1 && kind <= 2) g_gb_kind = kind;
    return g_gb_kind;
}
static void gb_run_signs(void *p, int64_t lo, int64_t hi);
static void gb_run(void *p, int64_t lo, int64_t hi) {
    if (g_gb_kind == 2) gb_run_vnni(p, lo, hi);
    else if (g_gb_kind == 1) gb_run_pos(p, lo, hi);
    else gb_run_signs(p, lo, hi);
}
/* Like every vector kernel here these are not used on trust: made-up blocks of
 * the format at hand go through the old way and the new, and the new one is
 * used only if they agree. */
static void gb_choose(int type) {
    static int seen[64];
    if (g_gb_kind >= 0 && (type < 0 || type > 63 || seen[type])) return;
    enum { NB = 2, R = 4, V = 3 };
    const int bsz = rc_block_bytes(type);
    uint8_t *w = (uint8_t *)malloc((size_t)R * NB * bsz);
    int8_t *q = (int8_t *)_mm_malloc(NB * GB_SB * 256, 32);
    int16_t *bs = (int16_t *)_mm_malloc(NB * GB_SB * 32, 32);
    float s[NB * GB_SB], y[3][R * V];
    int best = g_gb_kind >= 0 ? g_gb_kind : has_vnni() ? 2 : 1;
    if (!w || !q || !bs) best = 0;
    if (best > 0) {
        uint32_t z = 2463534242u + (uint32_t)type;
#define RND (z ^= z << 13, z ^= z >> 17, z ^= z << 5, z)
        for (int i = 0; i < R * NB * bsz; i++) w[i] = (uint8_t)(RND >> 11);
        for (int i = 0; i < R * NB; i++) {              /* scales that are ordinary numbers */
            uint8_t *b = w + i * bsz;
            const int at[4] = { 0, 2, bsz - 2, bsz - 4 };
            for (int k = 0; k < 4; k++) { b[at[k]] = 0x66; b[at[k] + 1] = 0x1c; }
        }
        for (int i = 0; i < NB * GB_SB; i++) {
            s[i] = 0.01f * (float)(1 + i % 7);
            for (int j = 0; j < 256; j++)               /* the largest inputs among them */
                q[i * 256 + j] = (int8_t)(i % GB_SB == 0 ? 127 : i % GB_SB == 1 ? -127 : (int)(RND % 255) - 127);
            for (int g = 0; g < 16; g++) {
                int t = 0;
                for (int j = 0; j < 16; j++) t += q[i * 256 + g * 16 + j];
                bs[i * 16 + g] = (int16_t)t;
            }
        }
#undef RND
        gb_ctx c = { type, w, NB, NB * bsz, bsz, R, V, q, s, bs, y[0] };
        gb_run_signs(&c, 0, R);
        for (; best > 0; best--) {
            c.y = y[best];
            if (best == 2) gb_run_vnni(&c, 0, R); else gb_run_pos(&c, 0, R);
            float mx = 0, err = 0;
            for (int i = 0; i < R * V; i++) {
                const float a = fabsf(y[0][i]), d = fabsf(y[best][i] - y[0][i]);
                if (a > mx) mx = a;
                if (!(d <= err)) err = d;
            }
            if (mx > 0 && err <= 1e-4f * mx) break;
        }
    }
    free(w); _mm_free(q); _mm_free(bs);
    g_gb_kind = best;
    if (type >= 0 && type < 64) seen[type] = 1;
}
static void gb_run_signs(void *p, int64_t lo, int64_t hi) {
    const gb_ctx *c = (const gb_ctx *)p;
    const int B = c->B;
    const int64_t nb = c->nb;
    __m256 acc[GB_RC][GB_SB];
    ublock u;
    upre pu;
    for (int64_t r0 = lo; r0 < hi; r0 += GB_RC) {
        const int nr = (int)(hi - r0 < GB_RC ? hi - r0 : GB_RC);
        for (int b0 = 0, sb = 0; b0 < B; b0 += GB_SB, sb++) {
            const int cnt = B - b0 < GB_SB ? B - b0 : GB_SB;
            for (int rr = 0; rr < nr; rr++)
                for (int b = 0; b < cnt; b++) acc[rr][b] = _mm256_setzero_ps();
            for (int64_t k = 0; k < nb; k++) {
                const size_t at = ((size_t)sb * nb + k) * GB_SB;
                const int8_t *xk = c->xq + at * 256;
                const int16_t *bk = c->bs + at * 16;
                const float *sk = c->xs + at;
                for (int rr = 0; rr < nr; rr++) {
                    const uint8_t *blk = c->w + (r0 + rr) * c->row_bytes + k * c->bsz;
                    upre_make(&u, unpack(c->type, blk, &u), &pu);
                    for (int b = 0; b < cnt; b++)
                        acc[rr][b] = upre_acc(&pu, xk + (size_t)b * 256, bk + (size_t)b * 16,
                                              sk[b], acc[rr][b]);
                }
            }
            for (int rr = 0; rr < nr; rr++)
                for (int b = 0; b < cnt; b++)
                    c->y[(size_t)(b0 + b) * c->rows + r0 + rr] = hsum_ps8(acc[rr][b]);
        }
    }
}
#endif

/* Y[b, r] = sum_j W[r, j] X[b, j].  X is [B, cols] float32, Y is [B, rows].
 * Each block of W is unpacked once and used for all B vectors, which is what
 * makes reading a prompt cheaper per token than generating one. */
RC_API int rc_gemm(int type, const uint8_t *w, int64_t rows, int64_t cols,
                   const float *x, int B, float *y) {
    int bsz = rc_block_bytes(type);
    if (!bsz || cols % 256 || B < 1) return -1;
    rc_init();
    int64_t nb = cols / 256;
    int8_t *xq = (int8_t *)_mm_malloc((size_t)B * cols, 32);
    float *xs = (float *)malloc(sizeof(float) * (size_t)B * nb);
    int16_t *bs = (int16_t *)malloc(sizeof(int16_t) * (size_t)B * nb * 16);
    if (!xq || !xs || !bs) { _mm_free(xq); free(xs); free(bs); return -2; }
    #pragma omp parallel for schedule(static) if (B > 8)
    for (int b = 0; b < B; b++)
        quantize_x(x + (size_t)b * cols, cols, xq + (size_t)b * cols,
                   xs + (size_t)b * nb, bs + (size_t)b * nb * 16);
    const int64_t row_bytes = nb * bsz;

    if (B == 1) {
        gp_ctx c = { type, w, nb, row_bytes, bsz, xq, xs, bs, y };
        rc_pfor(rows, pf_chunk(rows), gp_run, &c);
    } else {
#ifdef RC_AVX2
        /* regroup: [run][block column][vector] */
        const int nsb = (B + GB_SB - 1) / GB_SB;
        const size_t slots = (size_t)nsb * nb * GB_SB;
        int8_t *tq = (int8_t *)_mm_malloc(slots * 256 + 64, 32);
        int16_t *tb = (int16_t *)_mm_malloc(slots * 16 * sizeof(int16_t) + 64, 32);
        float *ts = (float *)_mm_malloc(slots * sizeof(float) + 64, 32);
        if (!tq || !tb || !ts) {
            _mm_free(tq); _mm_free(tb); _mm_free(ts);
            _mm_free(xq); free(xs); free(bs);
            return -2;
        }
        memset(ts, 0, slots * sizeof(float));
        #pragma omp parallel for schedule(static) if (B > 8)
        for (int b = 0; b < B; b++) {
            const int sb = b / GB_SB, i = b % GB_SB;
            for (int64_t k = 0; k < nb; k++) {
                const size_t at = ((size_t)sb * nb + k) * GB_SB + i;
                memcpy(tq + at * 256, xq + (size_t)b * cols + k * 256, 256);
                memcpy(tb + at * 16, bs + ((size_t)b * nb + k) * 16, 16 * sizeof(int16_t));
                ts[at] = xs[(size_t)b * nb + k];
            }
        }
        gb_choose(type);
        gb_ctx c = { type, w, nb, row_bytes, bsz, rows, B, tq, ts, tb, y };
        rc_pfor(rows, 2 * GB_RC, gb_run, &c);
        _mm_free(tq); _mm_free(tb); _mm_free(ts);
#else
        #pragma omp parallel
        {
            float *acc = (float *)malloc(sizeof(float) * B);
            ublock u;
            #pragma omp for schedule(dynamic, 16)
            for (int64_t r = 0; r < rows; r++) {
                const uint8_t *row = w + r * row_bytes;
                for (int b = 0; b < B; b++) acc[b] = 0.0f;
                for (int64_t k = 0; k < nb; k++) {
                    int has_min = unpack(type, row + k * bsz, &u);
                    for (int b = 0; b < B; b++) {
                        float v = u.mult * (float)block_idot(&u, xq + (size_t)b * cols + k * 256);
                        if (has_min)
                            v += u.mmult * (float)min_term(&u, bs + ((size_t)b * nb + k) * 16);
                        acc[b] += v * xs[(size_t)b * nb + k];
                    }
                }
                for (int b = 0; b < B; b++) y[(size_t)b * rows + r] = acc[b];
            }
            free(acc);
        }
#endif
    }
    _mm_free(xq); free(xs); free(bs);
    return 0;
}

/* -------------------------------------------------------------------- MoE */

typedef struct {
    int tg, tu, td; const uint8_t *wg, *wu, *wd;
    int64_t n_ff, n_embd, nbx, nbh; int bg, bu, bd;
    int64_t grow, urow, drow, gexp, uexp, dexp;
    const int *act, *first, *ptok; const float *pw; int n_act, max_cnt, n;
    const int8_t *xq; const float *xs; const int16_t *bs;
    float *h; const int8_t *hq; const float *hs; const int16_t *hb; float *out;
} mo_ctx;

/* gate and up of every row of every expert in use, for the tokens routed to it */
static void mo_up(void *p, int64_t lo, int64_t hi) {
    const mo_ctx *c = (const mo_ctx *)p;
    const int64_t n_ff = c->n_ff, n_embd = c->n_embd, nbx = c->nbx;
    float stack[128], *ag = stack;
    if (c->max_cnt > 64) ag = (float *)malloc(sizeof(float) * (size_t)c->max_cnt * 2);
    float *au = ag + c->max_cnt;
    ublock u;
#ifdef RC_AVX2
    __m256 *vg = NULL;
#endif
    for (int64_t j = lo; j < hi; j++) {
        const int a = (int)(j / n_ff);
        const int64_t r = j % n_ff;
        const int e = c->act[a], p0 = c->first[e], cnt = c->first[e + 1] - p0;
        const uint8_t *grw = c->wg + (int64_t)e * c->gexp + r * c->grow;
        const uint8_t *urw = c->wu + (int64_t)e * c->uexp + r * c->urow;
        if (cnt == 1) {
            const int t = c->ptok[p0];
            float g = row_dot(c->tg, grw, nbx, c->bg, c->xq + (size_t)t * n_embd,
                              c->xs + (size_t)t * nbx, c->bs + (size_t)t * nbx * 16);
            float v = row_dot(c->tu, urw, nbx, c->bu, c->xq + (size_t)t * n_embd,
                              c->xs + (size_t)t * nbx, c->bs + (size_t)t * nbx * 16);
            c->h[(size_t)p0 * n_ff + r] = glu_lim(g, v, g_glu_lim);
            continue;
        }
#ifdef RC_AVX2
        if (!vg) {
            vg = (__m256 *)_mm_malloc(sizeof(__m256) * (size_t)c->max_cnt * 2, 32);
            if (!vg) continue;
        }
        __m256 *vu = vg + c->max_cnt;
        upre pu;
        for (int q = 0; q < cnt; q++) { vg[q] = _mm256_setzero_ps(); vu[q] = _mm256_setzero_ps(); }
        for (int64_t b = 0; b < nbx; b++) {
            upre_make(&u, unpack(c->tg, grw + b * c->bg, &u), &pu);
            for (int q = 0; q < cnt; q++) {
                const size_t t = (size_t)c->ptok[p0 + q];
                vg[q] = upre_acc(&pu, c->xq + t * n_embd + b * 256, c->bs + (t * nbx + b) * 16,
                                 c->xs[t * nbx + b], vg[q]);
            }
            upre_make(&u, unpack(c->tu, urw + b * c->bu, &u), &pu);
            for (int q = 0; q < cnt; q++) {
                const size_t t = (size_t)c->ptok[p0 + q];
                vu[q] = upre_acc(&pu, c->xq + t * n_embd + b * 256, c->bs + (t * nbx + b) * 16,
                                 c->xs[t * nbx + b], vu[q]);
            }
        }
        for (int q = 0; q < cnt; q++)
            c->h[(size_t)(p0 + q) * n_ff + r] = glu_lim(hsum_ps8(vg[q]), hsum_ps8(vu[q]), g_glu_lim);
        continue;
#endif
        for (int q = 0; q < cnt; q++) { ag[q] = 0.0f; au[q] = 0.0f; }
        for (int64_t b = 0; b < nbx; b++) {
            int has_min = unpack(c->tg, grw + b * c->bg, &u);
            for (int q = 0; q < cnt; q++) {
                const size_t t = (size_t)c->ptok[p0 + q];
                float v = u.mult * (float)block_idot(&u, c->xq + t * n_embd + b * 256);
                if (has_min) v += u.mmult * (float)min_term(&u, c->bs + (t * nbx + b) * 16);
                ag[q] += v * c->xs[t * nbx + b];
            }
            has_min = unpack(c->tu, urw + b * c->bu, &u);
            for (int q = 0; q < cnt; q++) {
                const size_t t = (size_t)c->ptok[p0 + q];
                float v = u.mult * (float)block_idot(&u, c->xq + t * n_embd + b * 256);
                if (has_min) v += u.mmult * (float)min_term(&u, c->bs + (t * nbx + b) * 16);
                au[q] += v * c->xs[t * nbx + b];
            }
        }
        for (int q = 0; q < cnt; q++)
            c->h[(size_t)(p0 + q) * n_ff + r] = glu_lim(ag[q], au[q], g_glu_lim);
    }
#ifdef RC_AVX2
    _mm_free(vg);
#endif
    if (ag != stack) free(ag);
}

/* down: every output row, summed over the experts in use */
static void mo_down(void *p, int64_t lo, int64_t hi) {
    const mo_ctx *c = (const mo_ctx *)p;
    const int64_t n_ff = c->n_ff, nbh = c->nbh;
    const int n = c->n;
    float stack[64], *acc = stack;
    if (n > 64) acc = (float *)malloc(sizeof(float) * (size_t)n);
    ublock u;
#ifdef RC_AVX2
    __m256 *va = NULL;
#endif
    for (int64_t r = lo; r < hi; r++) {
        if (n == 1 ) {
            /* one token: each of its experts is a plain row product */
            float sum = 0.0f;
            for (int a = 0; a < c->n_act; a++) {
                const int e = c->act[a], p0 = c->first[e], cnt = c->first[e + 1] - p0;
                const uint8_t *drw = c->wd + (int64_t)e * c->dexp + r * c->drow;
                for (int q = 0; q < cnt; q++) {
                    const size_t pp = (size_t)(p0 + q);
                    sum += c->pw[pp] * row_dot(c->td, drw, nbh, c->bd, c->hq + pp * n_ff,
                                               c->hs + pp * nbh, c->hb + pp * nbh * 16);
                }
            }
            c->out[r] = sum;
            continue;
        }
#ifdef RC_AVX2
        if (!va) va = (__m256 *)_mm_malloc(sizeof(__m256) * (size_t)n, 32);
        if (va) {
            upre pu;
            for (int i = 0; i < n; i++) va[i] = _mm256_setzero_ps();
            for (int a = 0; a < c->n_act; a++) {
                const int e = c->act[a], p0 = c->first[e], cnt = c->first[e + 1] - p0;
                const uint8_t *drw = c->wd + (int64_t)e * c->dexp + r * c->drow;
                for (int64_t b = 0; b < nbh; b++) {
                    upre_make(&u, unpack(c->td, drw + b * c->bd, &u), &pu);
                    for (int q = 0; q < cnt; q++) {
                        const size_t pp = (size_t)(p0 + q);
                        const int i = c->ptok[pp];
                        va[i] = upre_acc(&pu, c->hq + pp * n_ff + b * 256,
                                         c->hb + (pp * nbh + b) * 16,
                                         c->pw[pp] * c->hs[pp * nbh + b], va[i]);
                    }
                }
            }
            for (int i = 0; i < n; i++) c->out[(size_t)i * c->n_embd + r] = hsum_ps8(va[i]);
            continue;
        }
#endif
        for (int i = 0; i < n; i++) acc[i] = 0.0f;
        for (int a = 0; a < c->n_act; a++) {
            const int e = c->act[a], p0 = c->first[e], cnt = c->first[e + 1] - p0;
            const uint8_t *drw = c->wd + (int64_t)e * c->dexp + r * c->drow;
            for (int64_t b = 0; b < nbh; b++) {
                int has_min = unpack(c->td, drw + b * c->bd, &u);
                for (int q = 0; q < cnt; q++) {
                    const size_t pp = (size_t)(p0 + q);
                    float v = u.mult * (float)block_idot(&u, c->hq + pp * n_ff + b * 256);
                    if (has_min) v += u.mmult * (float)min_term(&u, c->hb + (pp * nbh + b) * 16);
                    acc[c->ptok[pp]] += c->pw[pp] * v * c->hs[pp * nbh + b];
                }
            }
        }
        for (int i = 0; i < n; i++) c->out[(size_t)i * c->n_embd + r] = acc[i];
    }
#ifdef RC_AVX2
    _mm_free(va);
#endif
    if (acc != stack) free(acc);
}

/* The mixture-of-experts feed-forward for n tokens at once.
 *
 *   out[i] = sum_j wt[i,j] * down_e( silu(gate_e x_i) * up_e x_i ),  e = ex[i,j]
 *
 * Tokens are regrouped by expert first. When several tokens in a batch pick
 * the same expert -- usual when reading a prompt -- each of that expert's
 * blocks is unpacked once and used for all of them.
 *   x [n, n_embd]   ex, wt [n, k]   out [n, n_embd]                       */
/* Experts read from the drive sit in whatever slots of the cache were free,
 * and `ex` then names slots. One token's experts are added up in the order
 * of their numbers; so that the sum does not depend on which slots they
 * happen to be in (it would, in its last bit), the caller says here which
 * expert each of ex is, and they are added up in the order of those: the
 * very order used when all experts are in memory. NULL: ex are the experts. */
static const int32_t *g_moe_ids = NULL;

RC_API int rc_moe(int tg, const uint8_t *wg, int tu, const uint8_t *wu,
                  int td, const uint8_t *wd, int n_expert,
                  int64_t n_ff, int64_t n_embd,
                  const float *x, int n, const int32_t *ex, const float *wt,
                  int k, float *out) {
    int bg = rc_block_bytes(tg), bu = rc_block_bytes(tu), bd = rc_block_bytes(td);
    if (!bg || !bu || !bd || n_embd % 256 || n_ff % 256 || k < 1 || n < 1) return -1;
    rc_init();
    const int64_t nbx = n_embd / 256, nbh = n_ff / 256;
    const int P = n * k;
    for (int p = 0; p < P; p++) if (ex[p] < 0 || ex[p] >= n_expert) return -3;
    prefetch_experts(wg, n_ff * nbx * bg, wu, n_ff * nbx * bu, wd, n_embd * nbh * bd, ex, P);

    /* pairs (token, weight) sorted by expert */
    int *first = (int *)calloc((size_t)n_expert + 1, sizeof(int));
    int *fill  = (int *)malloc(sizeof(int) * (size_t)n_expert);
    int *ptok  = (int *)malloc(sizeof(int) * (size_t)P);
    float *pw  = (float *)malloc(sizeof(float) * (size_t)P);
    int *act   = (int *)malloc(sizeof(int) * (size_t)n_expert);
    int8_t *xq = (int8_t *)_mm_malloc((size_t)n * n_embd, 32);
    float *xs = (float *)malloc(sizeof(float) * (size_t)n * nbx);
    int16_t *bs = (int16_t *)malloc(sizeof(int16_t) * (size_t)n * nbx * 16);
    float *h = (float *)malloc(sizeof(float) * (size_t)P * n_ff);
    int8_t *hq = (int8_t *)_mm_malloc((size_t)P * n_ff, 32);
    float *hs = (float *)malloc(sizeof(float) * (size_t)P * nbh);
    int16_t *hb = (int16_t *)malloc(sizeof(int16_t) * (size_t)P * nbh * 16);
    int rc = 0;
    if (!first || !fill || !ptok || !pw || !act || !xq || !xs || !bs || !h || !hq || !hs || !hb) {
        rc = -2;
        goto done;
    }
    for (int p = 0; p < P; p++) first[ex[p] + 1]++;
    for (int e = 0; e < n_expert; e++) first[e + 1] += first[e];
    memcpy(fill, first, sizeof(int) * (size_t)n_expert);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < k; j++) {
            int p = fill[ex[i * k + j]]++;
            ptok[p] = i;
            pw[p] = wt[i * k + j];
        }
    int n_act = 0, max_cnt = 0;
    for (int e = 0; e < n_expert; e++) {
        int c = first[e + 1] - first[e];
        if (c) act[n_act++] = e;
        if (c > max_cnt) max_cnt = c;
    }
    if (g_moe_ids && n == 1 && n_act > 1 && n_act <= 64) {
        int32_t key[64];
        for (int a = 0; a < n_act; a++) {
            key[a] = act[a];
            for (int j = 0; j < k; j++) if (ex[j] == act[a]) { key[a] = g_moe_ids[j]; break; }
        }
        for (int a = 1; a < n_act; a++) {           /* few: sorted by insertion */
            const int e = act[a]; const int32_t ke = key[a];
            int b = a - 1;
            for (; b >= 0 && key[b] > ke; b--) { act[b + 1] = act[b]; key[b + 1] = key[b]; }
            act[b + 1] = e; key[b + 1] = ke;
        }
    }

    #pragma omp parallel for schedule(static) if (n > 8)
    for (int i = 0; i < n; i++)
        quantize_x(x + (size_t)i * n_embd, n_embd, xq + (size_t)i * n_embd,
                   xs + (size_t)i * nbx, bs + (size_t)i * nbx * 16);

    const int64_t grow = nbx * bg, urow = nbx * bu, drow = nbh * bd;
    const int64_t gexp = n_ff * grow, uexp = n_ff * urow, dexp = n_embd * drow;

    mo_ctx mc = { tg, tu, td, wg, wu, wd, n_ff, n_embd, nbx, nbh, bg, bu, bd,
                  grow, urow, drow, gexp, uexp, dexp, act, first, ptok, pw, n_act,
                  max_cnt, n, xq, xs, bs, h, hq, hs, hb, out };
    rc_pfor((int64_t)n_act * n_ff, pf_chunk(n_ff), mo_up, &mc);

    #pragma omp parallel for schedule(static) if (P > 64)
    for (int p = 0; p < P; p++)
        quantize_x(h + (size_t)p * n_ff, n_ff, hq + (size_t)p * n_ff,
                   hs + (size_t)p * nbh, hb + (size_t)p * nbh * 16);

    rc_pfor(n_embd, pf_chunk(n_embd), mo_down, &mc);
done:
    free(first); free(fill); free(ptok); free(pw); free(act);
    _mm_free(xq); free(xs); free(bs); free(h); _mm_free(hq); free(hs); free(hb);
    return rc;
}

/* -------------------------------------------------------------- attention */

#ifdef RC_AVX2
static inline int32_t idot8(const int8_t *a, const int8_t *b, int n) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    for (int j = 0; j < n; j += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + j));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + j));
        __m256i p = _mm256_maddubs_epi16(_mm256_sign_epi8(va, va), _mm256_sign_epi8(vb, va));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones));
    }
    return hsum_i32(acc);
}

static float *score_alloc(int64_t n) { return (float *)_mm_malloc(sizeof(float) * (size_t)(n + 16), 32); }
static void score_free(float *p) { _mm_free(p); }

/* sc[t] = exp(sc[t] - mx); returns the sum. sc is aligned and padded. */
static float v_exp_sub_sum(float *sc, int64_t T, float mx) {
    for (int64_t t = T; t < ((T + 7) & ~(int64_t)7); t++) sc[t] = -1e30f;
    __m256 vsum = _mm256_setzero_ps();
    const __m256 vmx = _mm256_set1_ps(mx);
    for (int64_t t = 0; t < T; t += 8) {
        __m256 e = exp256(_mm256_sub_ps(_mm256_load_ps(sc + t), vmx));
        _mm256_store_ps(sc + t, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    float ts[8];
    _mm256_storeu_ps(ts, vsum);
    return ts[0] + ts[1] + ts[2] + ts[3] + ts[4] + ts[5] + ts[6] + ts[7];
}

/* o[d] = sum_t w[t] * v[t][d]. 32 dimensions at a time, so the four running
 * sums stay in registers; the values are read hd/32 times but from cache. */
static void v_mix_values(const float *w, int64_t T, const int16_t *vb0, size_t step,
                         int hd, float *o) {
    for (int j0 = 0; j0 < hd; j0 += 32) {
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        const int16_t *vb = vb0 + j0;
        for (int64_t t = 0; t < T; t++) {
            const __m256 c = _mm256_broadcast_ss(w + t);
            const int16_t *vt = vb + (size_t)t * step;
            a0 = _mm256_fmadd_ps(c, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
                _mm_loadu_si128((const __m128i *)(vt)))), a0);
            a1 = _mm256_fmadd_ps(c, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
                _mm_loadu_si128((const __m128i *)(vt + 8)))), a1);
            a2 = _mm256_fmadd_ps(c, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
                _mm_loadu_si128((const __m128i *)(vt + 16)))), a2);
            a3 = _mm256_fmadd_ps(c, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
                _mm_loadu_si128((const __m128i *)(vt + 24)))), a3);
        }
        _mm256_storeu_ps(o + j0, a0);
        _mm256_storeu_ps(o + j0 + 8, a1);
        _mm256_storeu_ps(o + j0 + 16, a2);
        _mm256_storeu_ps(o + j0 + 24, a3);
    }
}

/* dot of two int16 vectors; the sum is kept in float because it outgrows 32 bits */
static inline float v_idot16(const int16_t *a, const int16_t *b, int n) {
    __m256 acc = _mm256_setzero_ps();
    for (int j = 0; j < n; j += 16)
        acc = _mm256_add_ps(acc, _mm256_cvtepi32_ps(_mm256_madd_epi16(
            _mm256_loadu_si256((const __m256i *)(a + j)),
            _mm256_loadu_si256((const __m256i *)(b + j)))));
    float t[8];
    _mm256_storeu_ps(t, acc);
    return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
}
#endif

#ifdef RC_SIMD
static float exp_sub_sum_cold(float *sc, int64_t T, float mx);
static void mix_values_cold(const float *w, int64_t T, const int16_t *vb0, size_t step,
                            int hd, float *o);
static float idot16_cold(const int16_t *a, const int16_t *b, int n);
/* sc[t] = exp(sc[t] - mx); returns the sum. sc is from score_alloc. */
static inline float exp_sub_sum(float *sc, int64_t T, float mx) {
    return SK_ON(SK_EXPSUM) ? v_exp_sub_sum(sc, T, mx) : exp_sub_sum_cold(sc, T, mx);
}
static inline void mix_values(const float *w, int64_t T, const int16_t *vb0, size_t step,
                              int hd, float *o) {
    if (SK_ON(SK_MIX)) v_mix_values(w, T, vb0, step, hd, o);
    else mix_values_cold(w, T, vb0, step, hd, o);
}
static inline float idot16(const int16_t *a, const int16_t *b, int n) {
    return SK_ON(SK_IDOT16) ? v_idot16(a, b, n) : idot16_cold(a, b, n);
}
#endif

/* Causal attention for n new tokens against the cache, which already holds
 * them: token i sees entries 0 .. T0 + i. Keys and values are int16 with one
 * float scale per (token, kv head) -- half the memory traffic of
 * float32, with no loss that shows (int8 was tried: it cost accuracy), and at long contexts the cache is most of what a token reads.
 *   q   [n, n_head, hd] float32     out [n, n_head, hd] float32
 *   K,V [T, n_kv, hd] int16         ks,vs [T, n_kv] float32
 * hd must be a multiple of 32, at most 256.                              */
RC_API void rc_quant_rows(const float *x, int64_t n, int hd, int16_t *xq, float *xs);
typedef struct {
    const float *q; const int16_t *K, *V; const float *ks, *vs, *sinks;
    int64_t T0, window; int n, n_head, n_kv, hd, rep; float scale; float *out;
} at_ctx;
static void at_run(void *p, int64_t lo_, int64_t hi_) {
    const at_ctx *c_ = (const at_ctx *)p;
    const float *q = c_->q, *ks = c_->ks, *vs = c_->vs, *sinks = c_->sinks;
    const int16_t *K = c_->K, *V = c_->V;
    const int64_t T0 = c_->T0, window = c_->window;
    const int n_head = c_->n_head, n_kv = c_->n_kv, hd = c_->hd, rep = c_->rep;
    const float scale = c_->scale;
    float *out = c_->out;
    float *sc = score_alloc(T0 + c_->n);
    for (int ih = (int)lo_; ih < (int)hi_; ih++) {
            const int i = ih / n_head, h = ih % n_head;
            const int g = h / rep;
            const int64_t T = T0 + i + 1;
            const float *qh = q + (size_t)ih * hd;
            float *o = out + (size_t)ih * hd;
            int16_t qq[256] __attribute__((aligned(32)));
            float qstep;
            rc_quant_rows(qh, 1, hd, qq, &qstep);     /* same rounding as the cache */
            if (!(qstep > 0.0f)) { memset(o, 0, sizeof(float) * hd); continue; }
            const float qs = scale * qstep;

            /* a windowed layer sees only the last `window` tokens */
            const int64_t lo = (window > 0 && T > window) ? T - window : 0;
            const int64_t nT = T - lo;
            float mx = -INFINITY;
            for (int64_t t = 0; t < nT; t++) {
                const int64_t tt = lo + t;
                float s = qs * ks[tt * n_kv + g]
                        * idot16(qq, K + ((size_t)tt * n_kv + g) * hd, hd);
                sc[t] = s;
                if (s > mx) mx = s;
            }
            /* a sink is one more place for attention to go: it takes its
             * share of the probability and contributes nothing */
            if (sinks && sinks[h] > mx) mx = sinks[h];
            float sum = exp_sub_sum(sc, nT, mx);
            if (sinks) sum += expf(sinks[h] - mx);
            const float isum = 1.0f / sum;
            /* weight of each cached token's value: probability x its scale */
            for (int64_t t = 0; t < nT; t++) sc[t] *= isum * vs[(lo + t) * n_kv + g];
            mix_values(sc, nT, V + ((size_t)lo * n_kv + g) * hd, (size_t)n_kv * hd, hd, o);
        }
    score_free(sc);
}

static int attn_impl(const float *q, const int16_t *K, const float *ks,
                     const int16_t *V, const float *vs, int64_t T0, int n,
                     int n_head, int n_kv, int hd, float scale,
                     int64_t window, const float *sinks, float *out) {
    if (hd % 32 || hd > 256 || n < 1 || T0 < 0 || n_kv < 1 || n_head % n_kv) return -1;
    const int rep = n_head / n_kv;
    const int total = n * n_head;
    at_ctx ac = { q, K, V, ks, vs, sinks, T0, window, n, n_head, n_kv, hd, rep, scale, out };
    /* a short context is less work than handing it out */
    rc_pfor(total, (T0 + n) * (int64_t)total > 6000 ? 1 : total, at_run, &ac);
    return 0;
}

RC_API int rc_attn(const float *q, const int16_t *K, const float *ks,
                   const int16_t *V, const float *vs, int64_t T0, int n,
                   int n_head, int n_kv, int hd, float scale, float *out) {
    return attn_impl(q, K, ks, V, vs, T0, n, n_head, n_kv, hd, scale, 0, NULL, out);
}

/* the same with a window (0 = none) and per-head sinks (NULL = none) */
RC_API int rc_attn_ext(const float *q, const int16_t *K, const float *ks,
                       const int16_t *V, const float *vs, int64_t T0, int n,
                       int n_head, int n_kv, int hd, float scale,
                       int64_t window, const float *sinks, float *out) {
    return attn_impl(q, K, ks, V, vs, T0, n, n_head, n_kv, hd, scale, window, sinks, out);
}

/* The k largest of x[0, n): their positions in idx, in no particular order.
 * Returns how many (k, or n if smaller). One pass against the smallest kept
 * value, eight at a time: almost every element fails that one comparison. */
RC_API int rc_topk(const float *x, int64_t n, int k, int32_t *idx) {
    if (k < 1 || n < 1) return 0;
    if (k > n) k = (int)n;
    if (k > 1024) return -1;
    float val[1024];
    float thr = INFINITY;
    int at = 0;
    for (int i = 0; i < k; i++) {
        val[i] = x[i]; idx[i] = i;
        if (!(x[i] >= thr)) { thr = x[i]; at = i; }
    }
    int64_t i = k;
#define TOPK_PUT(j) do { \
        if (x[j] > thr) { \
            val[at] = x[j]; idx[at] = (int32_t)(j); \
            thr = val[0]; at = 0; \
            for (int q_ = 1; q_ < k; q_++) if (!(val[q_] >= thr)) { thr = val[q_]; at = q_; } \
        } } while (0)
#ifdef RC_AVX2
    for (; i + 8 <= n; i += 8) {
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x + i),
                                                    _mm256_set1_ps(thr), _CMP_GT_OQ));
        while (mask) {
            const int b = __builtin_ctz(mask);
            mask &= mask - 1;
            TOPK_PUT(i + b);
        }
    }
#endif
    for (; i < n; i++) TOPK_PUT(i);
#undef TOPK_PUT
    return k;
}

/* float32 [n, hd] -> int16 [n, hd] with one scale per row; for the KV cache */
RC_API void rc_quant_rows(const float *x, int64_t n, int hd, int16_t *xq, float *xs) {
    for (int64_t i = 0; i < n; i++) {
        const float *r = x + i * hd;
        int16_t *o = xq + i * hd;
        float amax = 0.0f;
        int d0 = 0;
#ifdef RC_AVX2
        {
            const __m256 am = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
            __m256 mx = _mm256_setzero_ps();
            for (; d0 + 8 <= hd; d0 += 8)
                mx = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(r + d0), am), mx);
            float t8[8];
            _mm256_storeu_ps(t8, mx);
            for (int j = 0; j < 8; j++) if (t8[j] > amax) amax = t8[j];
            /* max_ps drops a NaN; the sum finds one, so the row is zeroed as before */
            if (amax > 0.0f) { float chk = 0.0f; for (int j = 0; j < hd; j++) chk += r[j]; if (chk != chk) amax = NAN; }
        }
#endif
        for (int d = d0; d < hd; d++) { float a = fabsf(r[d]); if (a > amax) amax = a; }
        if (!(amax > 0.0f) || !isfinite(amax)) {
            memset(o, 0, sizeof(int16_t) * hd); xs[i] = 0.0f;
            continue;
        }
        const float inv = 32767.0f / amax;
        int d = 0;
#ifdef RC_AVX2
        const __m256 vinv = _mm256_set1_ps(inv);
        for (; d + 16 <= hd; d += 16) {
            __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(r + d), vinv));
            __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(r + d + 8), vinv));
            __m256i p = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xD8);
            _mm256_storeu_si256((__m256i *)(o + d), p);
        }
#endif
        for (; d < hd; d++) o[d] = (int16_t)lrintf(r[d] * inv);
        xs[i] = amax / 32767.0f;
    }
}

/* ------------------------------------------------------- one whole token */

/* Generating is one token at a time through every layer. Doing the outline
 * of that in Python cost 20 ms a token on a 48-layer model -- a fifth of the
 * total -- so the single-token path lives here in full. Reading a prompt
 * stays batched and is driven from Python, where the overhead is shared by
 * every token in the batch. */

typedef struct {
    int32_t tq, tk, tv, to, tg, tu, td, window;   /* window: 0 = sees everything */
    const uint8_t *q, *k, *v, *o;
    const uint8_t *g, *u, *d;       /* expert stacks when router != NULL */
    const float *router;            /* [n_expert, n_embd] or NULL (dense) */
    const float *attn_norm, *ffn_norm, *q_norm, *k_norm;
    int16_t *kq, *vq;               /* this layer's cache [n_ctx, n_kv, hd] */
    float *ks, *vs;                 /* [n_ctx, n_kv] */
    const float *bq, *bk, *bv, *bo; /* biases, or NULL (Qwen2 has q/k/v) */
    const float *sinks;             /* [n_head] or NULL */
    const float *b_router, *bg, *bu, *bd;   /* gpt-oss: router and expert biases */
    /* Qwen3-Next. kind 1 is a "gated delta net" layer: no cache of past
     * tokens, just a small matrix per head that each token updates. For such
     * a layer `q` holds the joint q|k|v projection. */
    int32_t kind, tz, tba, tso, tsg, tsu, tsd, pad3;
    const uint8_t *z, *ba, *so;     /* output gate, beta|alpha, output projection */
    const float *conv, *ssm_dt, *ssm_a, *ssm_norm;
    float *conv_state;              /* [conv_dim, d_conv - 1], oldest first */
    float *S;                       /* [nv, d_state, d_state] */
    const uint8_t *sg, *su, *sd;    /* the always-on shared expert, or NULL */
    const float *sh_gate;           /* [n_embd] */
    /* Qwen3.5 stores beta and alpha as two matrices: then `ba` is beta and
     * `al` is alpha, one row per value head. */
    int32_t tal, ktile;             /* ktile: value head h uses key head h % nk */
    const uint8_t *al;
    /* GLM-5 / DeepSeek "latent" attention (kind 2). Queries and keys are
     * made in two steps through a narrow middle, every head shares one
     * compressed key per token, and a matrix per head expands the result.
     * A type of -1 means plain float32. */
    int32_t tqa, tqb, tkva, tkb, tvb, n_ff_l;   /* n_ff_l: this layer's own
                                                   feed-forward width, 0 = the model's */
    const uint8_t *qa, *qb, *kva, *kb, *vb;
    const float *qa_norm, *kva_norm;
    const float *probs_b;           /* added to expert scores for choosing only */
    float *mk;                      /* [n_ctx, kv_rank + n_rot]: the compressed keys */
    void *xc;                       /* expert cache (rc_xc), or NULL: use g/u/d as mapped */
    /* Gemma: a norm on what attention and the feed-forward put out, before
     * it is added back; and its own position table for windowed layers */
    const float *post_attn, *post_ffn;
    const float *cos, *sin;         /* NULL = the model's */
    float q_mul;                    /* queries are multiplied by this; 0 = 1 */
    int32_t fused;                  /* 1: an expert's gate and up rows share a stack */
    /* Qwen4 keeps several copies of the token's state ("streams") instead of
     * one. Before attention and before the feed-forward the streams are
     * normed, weighed and averaged into one input (see hc_mix); what comes
     * out is added to every stream with a weight of its own. had/hfd:
     * [rank + streams, streams * n_embd], the last `streams` rows give the
     * weights for writing back; hau/hfu: [streams * n_embd, rank]. */
    int32_t thad, thau, thfd, thfu;
    const uint8_t *had, *hau, *hfd, *hfu;
    const float *han, *hfn;         /* [streams * n_embd] */
    /* and one layer adds an embedding of the last few tokens taken together
     * (see ple_apply) */
    int32_t tpk, tpv;
    const uint8_t *pk, *pv;         /* [streams * n_embd, ple_dim], [n_embd, ple_dim] */
    const float *pnk, *pnq, *pnc;   /* [streams * n_embd] each */
    const float *pconv;             /* [streams * n_embd, ple_k] */
    float *phist;                   /* [(ple_k - 1) * ple_dil, streams * n_embd], oldest first */
    /* Muse Glimmer: what attention puts out is multiplied by a sigmoid of
     * this matrix times the layer's input ([n_head * hd, n_embd]), and its
     * two "post" norms use a small epsilon of their own (0 = the model's) */
    const uint8_t *ag;
    int32_t tag;
    float post_eps;
    /* NemoChonk (Mistral 5 Nano). Streams again, but mixed plainly: a
     * sub-block reads sum_s read[s] * R_s (then the norm), and writes back
     * R = mix R + write (x) out, mix being [streams, streams]. ha_*: around
     * attention, hf_*: around the feed-forward, hm_read: what the router and
     * the experts read, taken before attention runs.
     * Its experts work on a narrow copy of that: ld [lat, n_embd] takes it
     * down, the chosen experts (u: [n_ff, lat], d: [lat, n_ff], no gate) add
     * up, routed_norm norms the sum and lu [n_embd, lat] brings it back.
     * A delta-net layer here is kind 3 (see nemo_delta): q, k, v, o are its
     * four matrices, z its output gate, ba beta and al alpha. */
    const float *ha_read, *ha_write, *ha_mix;
    const float *hf_read, *hf_write, *hf_mix;
    const float *hm_read;
    const float *pre_exp_norm, *routed_norm;
    const uint8_t *ld, *lu;
    int32_t tld, tlu;
    /* NemoChonk's draft head (see rc_nemo_draft): eh [n_embd, 2 n_embd] and
     * the norms of its two inputs and of what it puts out */
    const uint8_t *eh;
    int32_t teh, pad8;
    const float *enorm, *hnorm, *shnorm;
    /* Step 3.5: layers with different numbers of query heads and rotated
     * dimensions (0 = the model's; a layer with its own n_rot_l has its own
     * cos/sin too), an `ag` with one row per head instead of one per value,
     * and limits on what a feed-forward's two halves may reach before they
     * are multiplied, for the experts and the shared expert (0 = none) */
    int32_t n_head_l, n_rot_l, ag_heads, pad9;
    float lim_exp, lim_sh;
} rc_layer;

typedef struct {
    int32_t n_layer, n_embd, n_head, n_kv, hd, n_ff, n_expert, n_used;
    int32_t moe_norm, t_out;
    float eps, min_w;
    int64_t n_vocab;
    const uint8_t *out;
    const float *out_norm;
    const float *cos, *sin;         /* [n_ctx, hd/2] */
    const rc_layer *layers;
    int32_t act, gating;            /* 0 = Qwen's; 1 = gpt-oss's */
    int32_t rope_pairs, n_rot;      /* 1 = Llama's layout; n_rot: rotated dims (0 = all) */
    int32_t q_gate, nk, nv, d_state, d_conv, n_ff_sh;   /* Qwen3-Next */
    float resid_scale, attn_scale;  /* Granite: 0 = not used */
    int32_t q_rank, kv_rank, hk_mla, hv_mla;    /* latent attention */
    int32_t n_ff_max;               /* the widest feed-forward of any layer */
    int32_t n_group;                /* experts are chosen from the best `topk_group` */
    float w_scale;                  /* expert weights are multiplied by this; 0 = 1 */
    int32_t topk_group;             /* of n_group equal groups; 0 or 1 group = from all */
    int32_t w_in;                   /* 1: an expert's weight multiplies what goes into
                                       it, not what comes out (Llama 4) */
    int32_t pad6;
    /* Qwen4 */
    int32_t hc, hc_rank;            /* streams (0 = the usual single state) and the
                                       width of the narrow middle that weighs them */
    int32_t z_sigmoid;              /* delta-net output gate: sigmoid, not silu */
    int32_t ple_dim, ple_k, ple_dil;
    int32_t t_ohd, t_ohu;
    const uint8_t *ohd, *ohu;       /* the mix before the vocabulary: [rank, streams * n_embd], back */
    const float *ohn;
    const float *ple_emb;           /* [ple_dim] for this token, or NULL */
    /* NemoChonk: nemo = 1 sends a token through nemo_decode. lat: width the
     * experts work at; dv: width of a delta-net head's value (its key is
     * d_state wide); n_rep: key/value pairs a token writes per head;
     * bias_logit: the router's bias is added to the raw score, not to its
     * sigmoid; decay_min < 0: the decay's exponent is kept above it;
     * head_read: [streams], the read before the vocabulary. hc = streams. */
    int32_t nemo, lat, dv, n_rep;
    int32_t bias_logit, pad7;
    float relu_clamp, decay_min;
    const float *head_read;
    float *hout;                    /* NemoChonk: when set, what the vocabulary
                                       matrix is given [n_embd] is copied here */
    void *head;                     /* a sketch of the vocabulary matrix (head.h), or NULL */
} rc_model;
static int head_mul(void *p, int type, const uint8_t *w, int64_t rows, int64_t cols,
                    const float *x, float *y, qvec *qv);          /* head.h */

#ifdef RC_AVX2
static void v_rms_norm(const float *x, const float *w, int n, float eps, float *y) {
    __m256 acc = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        __m256 v = _mm256_loadu_ps(x + j);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    float t[8];
    _mm256_storeu_ps(t, acc);
    float ss = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
    for (; j < n; j++) ss += x[j] * x[j];
    const float sc = 1.0f / sqrtf(ss / (float)n + eps);
    for (j = 0; j < n; j++) y[j] = x[j] * sc * w[j];
}
#endif
#ifdef RC_SIMD
static void rms_norm_cold(const float *x, const float *w, int n, float eps, float *y);
static inline void rms_norm(const float *x, const float *w, int n, float eps, float *y) {
    if (SK_ON(SK_RMS)) v_rms_norm(x, w, n, eps, y);
    else rms_norm_cold(x, w, n, eps, y);
}
#endif

static void rope1(float *x, int hd, const float *c, const float *s, int pairs) {
    const int half = hd / 2;
    if (pairs) {                    /* Llama: neighbours (2i, 2i+1) turn together */
        for (int i = 0; i < half; i++) {
            const float a = x[2 * i], b = x[2 * i + 1];
            x[2 * i] = a * c[i] - b * s[i];
            x[2 * i + 1] = b * c[i] + a * s[i];
        }
        return;
    }
    for (int i = 0; i < half; i++) {
        const float a = x[i], b = x[i + half];
        x[i] = a * c[i] - b * s[i];
        x[i + half] = b * c[i] + a * s[i];
    }
}

/* y = W x for an already-quantised x */
static void gemv_pre(int type, const uint8_t *w, int64_t rows, int64_t nb,
                     const int8_t *xq, const float *xs, const int16_t *bs, float *y) {
    const int bsz = rc_block_bytes(type);
    gp_ctx c = { type, w, nb, nb * bsz, bsz, xq, xs, bs, y };
    rc_pfor(rows, pf_chunk(rows), gp_run, &c);
}

#ifdef RC_AVX2
static float v_dotf(const float *a, const float *b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= n; j += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), acc);
    float t[8];
    _mm256_storeu_ps(t, acc);
    float s = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
    for (; j < n; j++) s += a[j] * b[j];
    return s;
}
#endif
#ifdef RC_SIMD
static float dotf_cold(const float *a, const float *b, int n);
static float dotf(const float *a, const float *b, int n) {
    return SK_ON(SK_DOTF) ? v_dotf(a, b, n) : dotf_cold(a, b, n);
}
#endif

/* ----------------------------------------------------------- expert cache */

/* A hard, portable limit on how much memory the experts take.
 *
 * Mapping a 200 GB file and letting the operating system decide what stays
 * in memory works, but the OS will happily fill every free gigabyte with it,
 * and only Windows offers a per-process ceiling. So for a model much larger
 * than the machine, each layer instead gets a fixed number of slots, each
 * big enough for one expert. A token asks for its experts; the ones not in a
 * slot are read from the file into the slot unused for longest. Memory used
 * is slots x expert size, exactly, on any system. The reads go around the
 * OS file cache where the system allows, so that does not grow either. */
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

#define RC_XC_FILES 64
#if defined(_WIN32)
static HANDLE xc_files[RC_XC_FILES];
/* Windows runs the reads on one handle one after another, however many
 * threads ask (measured: 1.4 GB/s on one handle at any thread count, 4.4
 * GB/s with a handle per reader). So each file is opened several times and
 * a reader takes whichever handle is free. */
#define XC_HPOOL 16
static HANDLE xc_pool[RC_XC_FILES][XC_HPOOL];
static volatile LONG xc_busy[RC_XC_FILES][XC_HPOOL];
static int xc_pool_n[RC_XC_FILES];
#else
static int xc_files[RC_XC_FILES];
#endif
static int xc_n_files = 0;          /* highest id handed out, plus one */
static int xc_open_[RC_XC_FILES];   /* 1 while that id is open */
static int xc_is_direct[RC_XC_FILES];
static int g_xc_direct = 1;         /* read around the system's file cache */
static double g_xc_secs = 0.0;      /* time tokens spent waiting for experts */
static int64_t g_xc_bytes = 0;      /* bytes read for them */

/* 1: read straight from the drive, around the system's file cache (the
 * default: measured 1.8 GB/s against 1.1-1.3 on an NVMe drive, and the
 * system's cache does not fill with the model). 0: ordinary reads. Applies
 * to files opened afterwards. */
RC_API void rc_xc_set_direct(int on) { g_xc_direct = on ? 1 : 0; }

/* Thread-seconds inside the drive reads and inside the copies after them. */
static volatile int64_t g_xc_read_us = 0, g_xc_copy_us = 0, g_xc_read_n = 0;
RC_API void rc_xc_times(double *read_s, double *copy_s, int64_t *reads, int reset) {
    if (read_s) *read_s = (double)g_xc_read_us * 1e-6;
    if (copy_s) *copy_s = (double)g_xc_copy_us * 1e-6;
    if (reads) *reads = g_xc_read_n;
    if (reset) { g_xc_read_us = 0; g_xc_copy_us = 0; g_xc_read_n = 0; }
}
/* Seconds spent fetching experts and bytes fetched, since the last reset. */
RC_API void rc_xc_io(double *secs, int64_t *bytes, int reset) {
    if (secs) *secs = g_xc_secs;
    if (bytes) *bytes = g_xc_bytes;
    if (reset) { g_xc_secs = 0.0; g_xc_bytes = 0; }
}

/* Open one file of the model for cached reads. Returns its id, or -1. */
RC_API int rc_xc_open(const char *path) {
    int id = -1;
    for (int i = 0; i < RC_XC_FILES && id < 0; i++)
        if (!xc_open_[i]) id = i;           /* reuse an id that was closed */
    if (id < 0) return -1;
    xc_is_direct[id] = 0;
#if defined(_WIN32)
    HANDLE h = INVALID_HANDLE_VALUE;
    if (g_xc_direct) {
        h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                        OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, NULL);
        if (h != INVALID_HANDLE_VALUE) xc_is_direct[id] = 1;
    }
    if (h == INVALID_HANDLE_VALUE)
        h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                        OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, NULL);
    if (h == INVALID_HANDLE_VALUE) return -1;
    xc_files[id] = h;
    xc_pool[id][0] = h; xc_busy[id][0] = 0; xc_pool_n[id] = 1;
    for (int i = 1; i < XC_HPOOL; i++) {
        HANDLE h2 = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                                OPEN_EXISTING, xc_is_direct[id] ? FILE_FLAG_NO_BUFFERING
                                                               : FILE_FLAG_RANDOM_ACCESS, NULL);
        if (h2 == INVALID_HANDLE_VALUE) break;
        xc_pool[id][xc_pool_n[id]] = h2; xc_busy[id][xc_pool_n[id]++] = 0;
    }
#else
    int fd = -1;
#if defined(__linux__) && defined(O_DIRECT)
    if (g_xc_direct) {
        fd = open(path, O_RDONLY | O_DIRECT);
        if (fd >= 0) xc_is_direct[id] = 1;
    }
#endif
    if (fd < 0) fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
#if defined(__APPLE__) && defined(F_NOCACHE)
    fcntl(fd, F_NOCACHE, 1);                 /* do not keep what is read in the file cache */
#endif
    xc_files[id] = fd;
#endif
    xc_open_[id] = 1;
    if (id >= xc_n_files) xc_n_files = id + 1;
    return id;
}

/* How many readers can be inside file `id` at once. */
RC_API int rc_xc_handles(int id) {
    if (id < 0 || id >= RC_XC_FILES || !xc_open_[id]) return 0;
#if defined(_WIN32)
    return xc_pool_n[id];
#else
    return 1 << 10;                         /* one descriptor serves any number */
#endif
}

/* Close a file opened with rc_xc_open. Free every cache that reads from it
 * first (rc_xc_free waits for background reads to finish). */
RC_API void rc_xc_close(int id) {
    if (id < 0 || id >= RC_XC_FILES || !xc_open_[id]) return;
#if defined(_WIN32)
    for (int i = 0; i < xc_pool_n[id]; i++) CloseHandle(xc_pool[id][i]);
    xc_pool_n[id] = 0;
#else
    close(xc_files[id]);
#endif
    xc_open_[id] = 0;
}

/* One positioned read; returns bytes read, or -1. */
static int64_t xc_pread(int file, int64_t off, uint8_t *dst, int64_t want) {
#if defined(_WIN32)
    OVERLAPPED ov;
    memset(&ov, 0, sizeof ov);
    ov.Offset = (DWORD)((uint64_t)off & 0xFFFFFFFFu);
    ov.OffsetHigh = (DWORD)((uint64_t)off >> 32);
    DWORD got = 0;
    int hi = -1;
    for (;;) {                              /* a handle nobody is reading on */
        for (int i = 0; i < xc_pool_n[file] && hi < 0; i++)
            if (InterlockedCompareExchange(&xc_busy[file][i], 1, 0) == 0) hi = i;
        if (hi >= 0) break;
        SwitchToThread();
    }
    const BOOL ok = ReadFile(xc_pool[file][hi], dst, (DWORD)want, &got, &ov);
    InterlockedExchange(&xc_busy[file][hi], 0);
    if (!ok) return -1;
    return (int64_t)got;
#else
    return (int64_t)pread(xc_files[file], dst, (size_t)want, (off_t)off);
#endif
}

/* A direct read must start and end on a 4,096-byte boundary and land in an
 * aligned buffer, and an expert starts wherever the file put it. So the
 * surrounding aligned range is read into a buffer each thread keeps, and
 * the expert is copied out of it: a copy at memory speed, several times
 * faster than the drive. */
#define XC_ALIGN 4096
static int xc_read_direct(int file, int64_t off, uint8_t *dst, int64_t len) {
    static _Thread_local uint8_t *buf = NULL;
    static _Thread_local int64_t cap = 0;
    const int64_t a0 = off & ~(int64_t)(XC_ALIGN - 1);
    const int64_t a1 = (off + len + XC_ALIGN - 1) & ~(int64_t)(XC_ALIGN - 1);
    const int64_t span = a1 - a0;
    if (span > cap) {
        _mm_free(buf);
        buf = (uint8_t *)_mm_malloc((size_t)span, XC_ALIGN);
        cap = buf ? span : 0;
        if (!buf) return -1;
    }
    int64_t done = 0;
    const double t_r = rc_now();
    while (done < (off - a0) + len) {
        /* whole blocks only; the last one may be cut short by the end of the file */
        const int64_t want = span - done > (1 << 30) ? (1 << 30) : span - done;
        const int64_t got = xc_pread(file, a0 + done, buf + done, want);
        if (got <= 0) return -1;
        done += got;
        if (got % XC_ALIGN) break;
    }
    if (done < (off - a0) + len) return -1;
    const double t_c = rc_now();
    memcpy(dst, buf + (off - a0), (size_t)len);
    __sync_fetch_and_add(&g_xc_read_us, (int64_t)((t_c - t_r) * 1e6));
    __sync_fetch_and_add(&g_xc_copy_us, (int64_t)((rc_now() - t_c) * 1e6));
    __sync_fetch_and_add(&g_xc_read_n, 1);
    return 0;
}

static int xc_read(int file, int64_t off, uint8_t *dst, int64_t len) {
    if (file < 0 || file >= xc_n_files || !xc_open_[file]) return -1;
    if (len <= 0) return 0;
    if (xc_is_direct[file]) return xc_read_direct(file, off, dst, len);
    int64_t done = 0;
    while (done < len) {
        const int64_t want = len - done > (1 << 30) ? (1 << 30) : len - done;
#if defined(_WIN32)
        const int64_t got = xc_pread(file, off + done, dst + done, want);
        if (got <= 0) return -1;
#else
        const ssize_t got = pread(xc_files[file], dst + done, (size_t)want, (off_t)(off + done));
        if (got <= 0) return -1;
#endif
        done += got;
    }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    posix_fadvise(xc_files[file], (off_t)off, (off_t)len, POSIX_FADV_DONTNEED);
#endif
    return 0;
}

/* Read len bytes at off of file `id` into dst, around the system's file
 * cache where the file was opened that way. For loading the parts of a model
 * that every token uses when the file itself is not mapped. */
RC_API int rc_xc_load(int id, int64_t off, uint8_t *dst, int64_t len) {
    const int64_t step = 8 << 20;
    for (int64_t done = 0; done < len; done += step) {
        const int64_t n = len - done < step ? len - done : step;
        if (xc_read(id, off + done, dst + done, n) != 0) return -1;
    }
    return 0;
}

typedef struct rc_xc_s {
    int32_t n_expert, slots;
    int64_t sz[3];                  /* bytes of one expert's gate, up, down */
    int32_t file[3];
    int64_t off[3];                 /* where expert 0 starts in that file */
    uint8_t *arena[3];              /* [slots * sz] each */
    int32_t *slot_of;               /* [n_expert], -1 = not held */
    int32_t *owner;                 /* [slots], -1 = empty */
    uint64_t *stamp;                /* [slots], when last used */
    uint8_t *loading;               /* [slots], background reads still filling it */
    uint8_t *failed;                /* [slots], one of those reads went wrong */
    uint64_t clock, hits, misses;
    uint64_t ahead, ahead_used;     /* experts read ahead, and how many were then used */
    uint8_t *was_ahead;             /* [slots], read ahead and not used yet */
    /* Layers may share one set of slots (rc_xc_new_shared): the arrays above
     * except slot_of are then the first layer's, and a slot goes to whichever
     * layer asked longest ago, so layers that spread over many experts hold
     * more of them than layers that keep to a few. */
    struct rc_xc_s **owner_x;       /* [slots], whose expert it is */
    uint64_t *clk;                  /* the clock the stamps are read against */
    int32_t *users;                 /* how many layers share the slots */
    int32_t n_users, shared;        /* shared: the arrays belong to another */
    int32_t warm_from;              /* rc_xc_warm: no empty slot before this one */
} rc_xc;

/* ---- reading ahead in the background ----
 * A few threads that do nothing but read experts. The decoder names experts
 * it expects a later layer to pick (see look_ahead); they are read while the
 * layers in between are computed, so the token does not stop for the drive.
 * One lock guards every cache's bookkeeping; the bytes of a slot are written
 * only by the one job that owns it while it is marked loading, and a loading
 * slot is never given to anyone else. */
#if defined(_WIN32)
typedef CRITICAL_SECTION xio_mutex;
typedef CONDITION_VARIABLE xio_cond;
#define xio_lock(m) EnterCriticalSection(m)
#define xio_unlock(m) LeaveCriticalSection(m)
#define xio_wait(c, m) SleepConditionVariableCS(c, m, INFINITE)
#define xio_wake(c) WakeAllConditionVariable(c)
#else
#include <pthread.h>
typedef pthread_mutex_t xio_mutex;
typedef pthread_cond_t xio_cond;
#define xio_lock(m) pthread_mutex_lock(m)
#define xio_unlock(m) pthread_mutex_unlock(m)
#define xio_wait(c, m) pthread_cond_wait(c, m)
#define xio_wake(c) pthread_cond_broadcast(c)
#endif

#define XIO_Q 2048
#define XIO_THREADS 8
typedef struct { rc_xc *x; int32_t expert, slot, part; } xio_job;
static xio_job xio_q[XIO_Q];
static int xio_head = 0, xio_count = 0, xio_active = 0, xio_ready = 0;
static xio_mutex xio_mx;
static xio_cond xio_cv_work, xio_cv_done;
static int64_t g_xc_ahead_bytes = 0;

static int xc_read(int file, int64_t off, uint8_t *dst, int64_t len);

#if defined(_WIN32)
static DWORD WINAPI xio_worker(LPVOID arg) {
#else
static void *xio_worker(void *arg) {
#endif
    (void)arg;
    for (;;) {
        xio_lock(&xio_mx);
        while (xio_count == 0) xio_wait(&xio_cv_work, &xio_mx);
        const xio_job j = xio_q[xio_head];
        xio_head = (xio_head + 1) % XIO_Q;
        xio_count--; xio_active++;
        xio_unlock(&xio_mx);
        rc_xc *x = j.x;
        const int t = j.part;           /* gate, up and down are three jobs, read side by side */
        const int bad = xc_read(x->file[t], x->off[t] + (int64_t)j.expert * x->sz[t],
                                x->arena[t] + (size_t)j.slot * (size_t)x->sz[t], x->sz[t]) != 0;
        xio_lock(&xio_mx);
        if (bad) x->failed[j.slot] = 1;
        else g_xc_ahead_bytes += x->sz[t];
        if (--x->loading[j.slot] == 0 && x->failed[j.slot]) {
            /* as if it had never been asked for */
            x->slot_of[j.expert] = -1; x->owner[j.slot] = -1;
            x->stamp[j.slot] = 0; x->was_ahead[j.slot] = 0; x->failed[j.slot] = 0;
        }
        xio_active--;
        xio_wake(&xio_cv_done);
        xio_unlock(&xio_mx);
    }
    return 0;
}

static void xio_start(void) {
    if (xio_ready) return;
#if defined(_WIN32)
    InitializeCriticalSection(&xio_mx);
    InitializeConditionVariable(&xio_cv_work);
    InitializeConditionVariable(&xio_cv_done);
    int made = 0;
    for (int i = 0; i < XIO_THREADS; i++) {
        HANDLE h = CreateThread(NULL, 0, xio_worker, NULL, 0, NULL);
        if (h) { CloseHandle(h); made++; }
    }
#else
    pthread_mutex_init(&xio_mx, NULL);
    pthread_cond_init(&xio_cv_work, NULL);
    pthread_cond_init(&xio_cv_done, NULL);
    int made = 0;
    for (int i = 0; i < XIO_THREADS; i++) {
        pthread_t t;
        if (pthread_create(&t, NULL, xio_worker, NULL) == 0) { pthread_detach(t); made++; }
    }
#endif
    xio_ready = made > 0 ? 1 : -1;     /* -1: no threads, so nothing is read ahead */
}

/* The slot to reuse: not being filled, not one of this token's own, and
 * used longest ago. -1 when there is none. */
static int xc_victim(const rc_xc *x) {
    int victim = -1;
    for (int i = 0; i < x->slots; i++)
        if (!x->loading[i] && x->stamp[i] != *x->clk &&
            (victim < 0 || x->stamp[i] < x->stamp[victim]))
            victim = i;
    return victim;
}

/* Start reading the experts in ex that are not held. Returns at once, with
 * how many it started. only_empty: use slots nothing is in, and never take
 * one from an expert that is held. */
static int xc_read_ahead(rc_xc *x, const int32_t *ex, int k, int only_empty) {
    if (xio_ready != 1) return 0;
    int queued = 0;
    xio_lock(&xio_mx);
    for (int j = 0; j < k; j++) {
        const int e = ex[j];
        if (e < 0 || e >= x->n_expert || x->slot_of[e] >= 0) continue;
        if (xio_count >= XIO_Q - 3) break;
        int victim = -1;
        if (only_empty) {
            for (int i = x->warm_from; i < x->slots; i++)
                if (x->owner[i] < 0 && !x->loading[i]) { victim = i; break; }
            x->warm_from = victim < 0 ? x->slots : victim + 1;
        } else victim = xc_victim(x);
        if (victim < 0) break;
        if (x->owner[victim] >= 0) x->owner_x[victim]->slot_of[x->owner[victim]] = -1;
        x->owner[victim] = e; x->owner_x[victim] = x; x->slot_of[e] = victim;
        x->loading[victim] = 3; x->was_ahead[victim] = 1; x->failed[victim] = 0;
        /* a guess counts as used one token ago: kept for now, first to go
         * if it turns out wrong */
        x->stamp[victim] = *x->clk > (uint64_t)*x->users ? *x->clk - (uint64_t)*x->users : 0;
        for (int t = 0; t < 3; t++) {
            xio_job *q = &xio_q[(xio_head + xio_count) % XIO_Q];
            q->x = x; q->expert = e; q->slot = victim; q->part = t;
            xio_count++;
        }
        queued++;
        x->ahead++;
    }
    if (queued) xio_wake(&xio_cv_work);
    xio_unlock(&xio_mx);
    return queued;
}

/* Fill empty slots with experts that are likely to be wanted (the ones in
 * use when the model was last closed), in the background. Returns how many
 * reads it started; *pending gets how many reads are still to finish. */
RC_API int rc_xc_warm(void *p, const int32_t *ex, int k, int32_t *pending) {
    rc_xc *x = (rc_xc *)p;
    int n = 0;
    if (x && xio_ready == 1) {
        n = xc_read_ahead(x, ex, k, 1);
        xio_lock(&xio_mx);
        x->ahead -= (uint64_t)n;                  /* not a guess about a token */
        if (pending) *pending = xio_count + xio_active;
        xio_unlock(&xio_mx);
    } else if (pending) *pending = 0;
    return n;
}

/* The experts this layer holds, most recently used first. */
RC_API int rc_xc_held(const void *p, int32_t *out, int cap) {
    const rc_xc *x = (const rc_xc *)p;
    if (!x) return 0;
    const int locked = xio_ready == 1;
    int n = 0;
    if (locked) xio_lock(&xio_mx);
    uint64_t *st = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)(cap > 0 ? cap : 1));
    for (int i = 0; st && i < x->slots && n < cap; i++)
        if (x->owner[i] >= 0 && x->owner_x[i] == x && !x->loading[i]) {
            int j = n++;
            while (j > 0 && st[j - 1] < x->stamp[i]) { st[j] = st[j - 1]; out[j] = out[j - 1]; j--; }
            st[j] = x->stamp[i]; out[j] = x->owner[i];
        }
    if (locked) xio_unlock(&xio_mx);
    free(st);
    return n;
}

RC_API void rc_xc_free(void *p) {
    rc_xc *x = (rc_xc *)p;
    if (!x) return;
    if (xio_ready == 1) {               /* let background reads finish first */
        xio_lock(&xio_mx);
        while (xio_count > 0 || xio_active > 0) xio_wait(&xio_cv_done, &xio_mx);
        xio_unlock(&xio_mx);
    }
    if (!x->shared) {
        for (int j = 0; j < 3; j++) _mm_free(x->arena[j]);
        free(x->owner); free(x->stamp); free(x->owner_x);
        free(x->loading); free(x->failed); free(x->was_ahead);
    }
    free(x->slot_of); free(x);
}

/* A cache for one layer's experts. file/off/sz: three entries, for the gate,
 * up and down tensors. Nothing is read until a token asks. */
static void *xc_make(int n_expert, int slots, const int32_t *file,
                     const int64_t *off, const int64_t *sz) {
    if (n_expert < 1 || slots < 1) return NULL;
    rc_xc *x = (rc_xc *)calloc(1, sizeof(rc_xc));
    if (!x) return NULL;
    x->n_expert = n_expert; x->slots = slots;
    int ok = 1;
    for (int j = 0; j < 3; j++) {
        x->file[j] = file[j]; x->off[j] = off[j]; x->sz[j] = sz[j];
        x->arena[j] = (uint8_t *)_mm_malloc((size_t)slots * (size_t)sz[j] + 64, 64);
        ok = ok && x->arena[j] != NULL;
    }
    x->slot_of = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_expert);
    x->owner = (int32_t *)malloc(sizeof(int32_t) * (size_t)slots);
    x->stamp = (uint64_t *)calloc((size_t)slots, sizeof(uint64_t));
    x->loading = (uint8_t *)calloc((size_t)slots, 1);
    x->failed = (uint8_t *)calloc((size_t)slots, 1);
    x->was_ahead = (uint8_t *)calloc((size_t)slots, 1);
    x->owner_x = (rc_xc **)calloc((size_t)slots, sizeof(rc_xc *));
    x->clk = &x->clock; x->users = &x->n_users; x->n_users = 1;
    xio_start();
    if (!ok || !x->slot_of || !x->owner || !x->stamp || !x->loading || !x->failed ||
        !x->was_ahead || !x->owner_x) {
        rc_xc_free(x); return NULL;
    }
    for (int e = 0; e < n_expert; e++) x->slot_of[e] = -1;
    for (int i = 0; i < slots; i++) x->owner[i] = -1;
    return x;
}
RC_API void *rc_xc_new(int n_expert, int slots, const int32_t *file,
                       const int64_t *off, const int64_t *sz) {
    return xc_make(n_expert, slots > n_expert ? n_expert : slots, file, off, sz);
}
/* The first of several layers that share their slots: `slots` is the total. */
RC_API void *rc_xc_new_pool(int n_expert, int slots, const int32_t *file,
                            const int64_t *off, const int64_t *sz) {
    return xc_make(n_expert, slots, file, off, sz);
}
/* Another layer on the slots of `first` (made by rc_xc_new_pool). Its experts
 * must be the same size. Free `first` before the layers that share with it,
 * and all of them together. */
RC_API void *rc_xc_new_shared(void *first, int n_expert, const int32_t *file,
                              const int64_t *off, const int64_t *sz) {
    rc_xc *o = (rc_xc *)first;
    if (!o || o->shared || n_expert < 1) return NULL;
    for (int j = 0; j < 3; j++) if (sz[j] != o->sz[j]) return NULL;
    rc_xc *x = (rc_xc *)calloc(1, sizeof(rc_xc));
    if (!x) return NULL;
    *x = *o;
    x->shared = 1; x->n_expert = n_expert;
    x->clock = x->hits = x->misses = x->ahead = x->ahead_used = 0;
    for (int j = 0; j < 3; j++) { x->file[j] = file[j]; x->off[j] = off[j]; }
    x->slot_of = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_expert);
    if (!x->slot_of) { free(x); return NULL; }
    for (int e = 0; e < n_expert; e++) x->slot_of[e] = -1;
    if (xio_ready == 1) xio_lock(&xio_mx);
    o->n_users++;
    if (xio_ready == 1) xio_unlock(&xio_mx);
    return x;
}

RC_API void rc_xc_stats(const void *p, uint64_t *hits, uint64_t *misses) {
    const rc_xc *x = (const rc_xc *)p;
    *hits = x ? x->hits : 0; *misses = x ? x->misses : 0;
}

/* Measuring only. REVO_XC_TRACE=<file>: every request for experts is written
 * there (which cache, how many, which experts), so that ways of choosing what
 * to keep can be compared on what a real model asked for. */
static FILE *g_xc_trace = NULL;
static int g_xc_trace_on = -1;
static void xc_trace(const rc_xc *x, const int32_t *ex, int k) {
    if (g_xc_trace_on < 0) {
        const char *p = getenv("REVO_XC_TRACE");
        g_xc_trace = p && *p ? fopen(p, "wb") : NULL;
        g_xc_trace_on = g_xc_trace != NULL;
    }
    if (!g_xc_trace_on) return;
    const int64_t id = (int64_t)(intptr_t)x->slot_of;
    const int32_t kk = k;
    fwrite(&id, sizeof id, 1, g_xc_trace);
    fwrite(&kk, sizeof kk, 1, g_xc_trace);
    fwrite(ex, sizeof(int32_t), (size_t)k, g_xc_trace);
    fflush(g_xc_trace);
}

/* Make sure the k experts in ex are held; write their slots to sx. */
static int xc_get(rc_xc *x, const int32_t *ex, int k, int32_t *sx) {
    if (k > x->slots || k > 64) return -5;
    xc_trace(x, ex, k);
    int32_t need[64], nslot[64];
    int n_need = 0, waiting = 0, rc = 0;
    const int locked = xio_ready == 1;
    const double t_io = rc_now();
    if (locked) xio_lock(&xio_mx);
    (*x->clk)++;
    for (int j = 0; j < k; j++) {
        if (ex[j] < 0 || ex[j] >= x->n_expert) { rc = -3; break; }
        const int sl = x->slot_of[ex[j]];
        if (sl >= 0) {
            x->stamp[sl] = *x->clk; sx[j] = sl; x->hits++;
            if (x->was_ahead[sl]) { x->was_ahead[sl] = 0; x->ahead_used++; }
            waiting += x->loading[sl] != 0;
        } else sx[j] = -1;
    }
    for (int j = 0; j < k && !rc; j++) {
        if (sx[j] >= 0) continue;
        const int victim = xc_victim(x);
        if (victim < 0) { rc = -5; break; }
        if (x->owner[victim] >= 0) x->owner_x[victim]->slot_of[x->owner[victim]] = -1;
        x->owner[victim] = ex[j]; x->owner_x[victim] = x; x->slot_of[ex[j]] = victim;
        x->stamp[victim] = *x->clk; x->was_ahead[victim] = 0;
        sx[j] = victim;
        need[n_need] = ex[j]; nslot[n_need++] = victim;
        x->misses++;
    }
    if (locked) xio_unlock(&xio_mx);
    if (rc) return rc;
    int bad = 0;
    if (n_need) {
        #pragma omp parallel for collapse(2) schedule(dynamic, 1) reduction(|:bad)
        for (int i = 0; i < n_need; i++)
            for (int j = 0; j < 3; j++)
                bad |= xc_read(x->file[j], x->off[j] + (int64_t)need[i] * x->sz[j],
                               x->arena[j] + (size_t)nslot[i] * (size_t)x->sz[j], x->sz[j]) != 0;
        g_xc_bytes += (int64_t)n_need * (x->sz[0] + x->sz[1] + x->sz[2]);
    }
    if (waiting) {                                  /* still on their way in */
        xio_lock(&xio_mx);
        for (;;) {
            int busy = 0;
            for (int j = 0; j < k; j++) {
                if (x->slot_of[ex[j]] != sx[j]) bad = 1;        /* its read failed */
                else busy += x->loading[sx[j]];
            }
            if (!busy || bad) break;
            xio_wait(&xio_cv_done, &xio_mx);
        }
        xio_unlock(&xio_mx);
    }
    g_xc_secs += rc_now() - t_io;
    if (bad) {                                      /* forget what failed to load */
        if (locked) xio_lock(&xio_mx);
        for (int i = 0; i < n_need; i++) {
            x->slot_of[need[i]] = -1; x->owner[nslot[i]] = -1; x->stamp[nslot[i]] = 0;
        }
        if (locked) xio_unlock(&xio_mx);
        return -6;
    }
    return 0;
}

RC_API void rc_xc_ahead(const void *p, uint64_t *ahead, uint64_t *used) {
    const rc_xc *x = (const rc_xc *)p;
    *ahead = x ? x->ahead : 0; *used = x ? x->ahead_used : 0;
}

/* For measuring the drive path only. A file of random weights picks the same
 * experts for every token, so it never reads anything. With noise > 0 every
 * router score gets a pseudo-random amount added that depends on the token's
 * position, the layer and the expert: picks then change from token to token
 * like a real model's worst case. Looking ahead sees the same amounts plus
 * `jitter` of its own, which sets how often its guesses are right. `skew`
 * adds a fixed liking per expert, so some are picked far more often than
 * others, as real models do (0.45 gives about the reuse measured on the
 * real Qwen3 30B: 97% of picks already held with 2/3 of the experts in
 * memory). */
static float g_rt_noise = 0.0f, g_rt_jitter = 0.0f;
static uint32_t g_rt_seed = 1;
static int g_rt_among = 0;          /* > 0: only the first so many experts can be picked */
static float g_rt_skew = 0.0f;
RC_API void rc_route_test(float noise, float jitter, int seed, int among, float skew) {
    g_rt_noise = noise; g_rt_jitter = jitter; g_rt_seed = (uint32_t)seed; g_rt_among = among;
    g_rt_skew = skew;
}
static inline float rt_rand(int64_t pos, int layer, int e, int salt) {
    uint64_t z = (uint64_t)pos * 0x9E3779B97F4A7C15ull + (uint64_t)layer * 0xBF58476D1CE4E5B9ull
               + (uint64_t)e * 0x94D049BB133111EBull + (uint64_t)salt * 0xD6E8FEB86659FD93ull + g_rt_seed;
    z ^= z >> 30; z *= 0xBF58476D1CE4E5B9ull; z ^= z >> 27; z *= 0x94D049BB133111EBull; z ^= z >> 31;
    if (g_rt_among > 0 && e >= g_rt_among) return -1.0e4f;
    return (float)(z >> 40) * (2.0f / 16777216.0f) - 1.0f;
}
static inline float rt_score(int64_t pos, int layer, int e) {
    return g_rt_noise * (rt_rand(pos, layer, e, 0) + g_rt_skew * rt_rand(-7, layer, e, 0));
}

/* Where a token's time went, in seconds, summed since the last reset:
 * 0 q/k/v matrices, 1 attention itself, 2 output matrix, 3 router,
 * 4 experts (or the feed-forward), 5 the vocabulary head.
 * rc_decode_any: 0 choosing experts, 1 attention, 2 fetching experts,
 * 3 look-ahead, 4 experts, 5 head, 6 mixing, 7 shared expert and the rest. */
static double g_prof[8];
RC_API void rc_prof(double *out, int reset) {
    if (out) memcpy(out, g_prof, sizeof g_prof);
    if (reset) memset(g_prof, 0, sizeof g_prof);
}
#define PROF(i) do { double t_ = rc_now(); g_prof[i] += t_ - t0_; t0_ = t_; } while (0)

/* h: the token's embedding on entry [n_embd]; destroyed.
 * logits: [n_vocab], or NULL to only extend the cache.
 * used: if not NULL, receives the number of experts run, summed over layers. */
RC_API int rc_decode(const rc_model *m, float *h, int64_t pos, float *logits,
                     int32_t *used) {
    const int E = m->n_embd, hd = m->hd, nh = m->n_head, nkv = m->n_kv;
    if (E % 256 || (nh * hd) % 256 || (!m->layers[0].router && m->n_ff % 256)) return -1;
    rc_init();
    const int64_t nbE = E / 256, nbA = (int64_t)nh * hd / 256;
    const int big = (nh * hd > E ? nh * hd : E);
    const int ffd = m->n_ff > 0 ? m->n_ff : 256;
    float *x = (float *)_mm_malloc(sizeof(float) * (size_t)(E * 2 + big * 3 + nkv * hd * 2 + ffd * 3 + m->n_expert * 2 + 64), 32);
    int8_t *xq = (int8_t *)_mm_malloc((size_t)(big > ffd ? big : ffd) + 64, 32);
    float xs[64];
    int16_t bs[64 * 16];
    if (!x || !xq || big / 256 > 64 || ffd / 256 > 64) { _mm_free(x); _mm_free(xq); return -2; }
    float *tmp = x + E, *q = tmp + E, *att = q + big, *ao = att + big;
    float *k = ao + big, *v = k + nkv * hd;
    float *fg = v + nkv * hd, *fu = fg + ffd, *fa = fu + ffd;
    float *probs = fa + ffd, *wts = probs + m->n_expert;
    int32_t ex[64];
    int n_run = 0, rc = 0;
    const float *c = m->cos + pos * (hd / 2), *s = m->sin + pos * (hd / 2);

    for (int L = 0; L < m->n_layer && rc == 0; L++) {
        const rc_layer *ly = &m->layers[L];
        double t0_ = rc_now();
        rms_norm(h, ly->attn_norm, E, m->eps, x);
        quantize_x(x, E, xq, xs, bs);
        {
            gm_ctx gc = { 3, { ly->tq, ly->tk, ly->tv }, { ly->q, ly->k, ly->v },
                          { (int64_t)nh * hd, (int64_t)nkv * hd, (int64_t)nkv * hd },
                          { q, k, v }, nbE, xq, xs, bs, 0, NULL };
            rc_pfor((int64_t)(nh + 2 * nkv) * hd, pf_chunk((int64_t)nh * hd), gm_run, &gc);
        }
        PROF(0);
        if (ly->bq) for (int j = 0; j < nh * hd; j++) q[j] += ly->bq[j];
        if (ly->bk) for (int j = 0; j < nkv * hd; j++) k[j] += ly->bk[j];
        if (ly->bv) for (int j = 0; j < nkv * hd; j++) v[j] += ly->bv[j];
        for (int i = 0; i < nh; i++) {
            if (ly->q_norm) rms_norm(q + i * hd, ly->q_norm, hd, m->eps, q + i * hd);
            rope1(q + i * hd, hd, c, s, m->rope_pairs);
        }
        for (int i = 0; i < nkv; i++) {
            if (ly->k_norm) rms_norm(k + i * hd, ly->k_norm, hd, m->eps, k + i * hd);
            rope1(k + i * hd, hd, c, s, m->rope_pairs);
        }
        rc_quant_rows(k, nkv, hd, ly->kq + pos * nkv * hd, ly->ks + pos * nkv);
        rc_quant_rows(v, nkv, hd, ly->vq + pos * nkv * hd, ly->vs + pos * nkv);
        rc = rc_attn(q, ly->kq, ly->ks, ly->vq, ly->vs, pos, 1, nh, nkv, hd,
                     1.0f / sqrtf((float)hd), att);
        if (rc) break;
        PROF(1);
        quantize_x(att, nh * hd, xq, xs, bs);
        gemv_pre(ly->to, ly->o, E, nbA, xq, xs, bs, ao);
        PROF(2);
        if (ly->bo) for (int j = 0; j < E; j++) ao[j] += ly->bo[j];
        for (int j = 0; j < E; j++) h[j] += ao[j];

        rms_norm(h, ly->ffn_norm, E, m->eps, x);
        if (!ly->router) {
            const int64_t nbF = m->n_ff / 256;
            quantize_x(x, E, xq, xs, bs);
            gm_ctx gc = { 2, { ly->tg, ly->tu, 0 }, { ly->g, ly->u, NULL },
                          { m->n_ff, m->n_ff, 0 }, { fg, fu, NULL }, nbE, xq, xs, bs, 1, fa };
            rc_pfor(m->n_ff, pf_chunk(m->n_ff), gm_run, &gc);
            quantize_x(fa, m->n_ff, xq, xs, bs);
            gemv_pre(ly->td, ly->d, E, nbF, xq, xs, bs, tmp);
        } else {
            const int ne = m->n_expert;
            int kk = m->n_used > 64 ? 64 : m->n_used;
            float mx = -INFINITY, sum = 0.0f;
            for (int e = 0; e < ne; e++) {
                probs[e] = dotf(ly->router + (size_t)e * E, x, E);
                if (g_rt_noise > 0.0f) probs[e] += rt_score(pos, L, e);
                if (probs[e] > mx) mx = probs[e];
            }
            for (int e = 0; e < ne; e++) { probs[e] = expf(probs[e] - mx); sum += probs[e]; }
            for (int e = 0; e < ne; e++) probs[e] /= sum;
            float tot = 0.0f;
            for (int j = 0; j < kk; j++) {          /* k largest, in order */
                int best = 0;
                for (int e = 1; e < ne; e++) if (probs[e] > probs[best]) best = e;
                ex[j] = best; wts[j] = probs[best]; tot += probs[best];
                probs[best] = -1.0f;
            }
            /* An expert whose share of the mix is below min_w changes the
             * output by less than that fraction; it can be skipped. Off
             * (min_w = 0) unless asked for. */
            if (m->min_w > 0.0f && tot > 0.0f) {
                int keep = kk;
                while (keep > 1 && wts[keep - 1] / tot < m->min_w) keep--;
                kk = keep;
            }
            if (m->moe_norm) {
                float t2 = 0.0f;
                for (int j = 0; j < kk; j++) t2 += wts[j];
                for (int j = 0; j < kk; j++) wts[j] /= t2;
            }
            n_run += kk;
            PROF(3);
            if (ly->xc) {
                rc_xc *xc = (rc_xc *)ly->xc;
                int32_t sx[64];
                rc = xc_get(xc, ex, kk, sx);
                if (rc) break;
                g_pf_skip = 1;
                g_moe_ids = ex;
                rc = rc_moe(ly->tg, xc->arena[0], ly->tu, xc->arena[1], ly->td, xc->arena[2],
                            xc->slots, m->n_ff, E, x, 1, sx, wts, kk, tmp);
                g_moe_ids = NULL;
                g_pf_skip = 0;
            } else
            rc = rc_moe(ly->tg, ly->g, ly->tu, ly->u, ly->td, ly->d, ne, m->n_ff, E,
                        x, 1, ex, wts, kk, tmp);
            if (rc) break;
        }
        for (int j = 0; j < E; j++) h[j] += tmp[j];
        PROF(4);
    }
    if (rc == 0 && logits) {
        double t0_ = rc_now();
        rms_norm(h, m->out_norm, E, m->eps, x);
        if (m->head) {
            qvec hv;
            rc = qvec_alloc(&hv, E)
                ? head_mul(m->head, m->t_out, m->out, m->n_vocab, E, x, logits, &hv) : -1;
            qvec_free(&hv);
        } else {
            quantize_x(x, E, xq, xs, bs);
            gemv_pre(m->t_out, m->out, m->n_vocab, nbE, xq, xs, bs, logits);
        }
        PROF(5);
    }
    if (used) *used = n_run;
    _mm_free(x); _mm_free(xq);
    return rc;
}

/* ------------------------------------------- one whole token, any model */

/* The general form of rc_decode: any mix of weight formats, plus the parts
 * gpt-oss adds to the plain transformer -- biases everywhere, a learned
 * "sink" logit per attention head, a sliding window on some layers, its own
 * gated activation, and expert weights taken from the chosen logits. */
RC_API int rc_gemv_any(int type, const uint8_t *w, int64_t rows, int64_t cols,
                       const float *x, const float *bias, float *y) {
    if (!elems_any(type) || cols % elems_any(type)) return -1;
    rc_init();
    qvec v;
    if (!qvec_alloc(&v, cols)) { qvec_free(&v); return -2; }
    int rc = gemv_any(type, w, rows, cols, x, bias, y, &v);
    qvec_free(&v);
    return rc;
}

/* One token through a gated delta net layer (Qwen3-Next's linear attention).
 * Each head keeps a d x d matrix M. A token decays it, writes its key->value
 * pair into it by a delta rule, and reads it with its query:
 *     M *= exp(g);  M[j] += beta * (v[j] - M[j].k) * k;  out[j] = M[j].q / sqrt(d)
 * Cost per token is fixed however long the conversation is.
 * x: the normed input [n_embd]. out: [n_embd]. wk: scratch. */
/* the two per-token loops of a delta net layer, as jobs for the pool: the
 * cores are already awake for the matrix products on either side */
/* st_src / st_dst: where the convolution's history is read and where the
 * new one is written (NULL = the layer's own, in place); a token decoded
 * ahead of time writes somewhere else, so that it can be taken back */
typedef struct { const rc_model *m; const rc_layer *ly; const float *qkv, *z, *ba;
                 float *cv, *o; const float *st_src; float *st_dst;
                 const float *S_src; float *S_dst; } dl_ctx;   /* the heads' matrices, likewise */
static void dl_conv(void *p, int64_t lo, int64_t hi) {
    const dl_ctx *x = (const dl_ctx *)p;
    const rc_layer *ly = x->ly;
    const int kc = x->m->d_conv;
    const float *qkv = x->qkv;
    float *cv = x->cv;
    const float *sb = x->st_src ? x->st_src : ly->conv_state;
    float *db = x->st_dst ? x->st_dst : ly->conv_state;
    for (int64_t c = lo; c < hi; c++) {
        const float *st = sb + (size_t)c * (kc - 1);
        float *sd = db + (size_t)c * (kc - 1);
        const float *w = ly->conv + (size_t)c * kc;
        float sum = qkv[c] * w[kc - 1];
        for (int i = 0; i < kc - 1; i++) sum += st[i] * w[i];
        for (int i = 0; i < kc - 2; i++) sd[i] = st[i + 1];
        sd[kc - 2] = qkv[c];
        cv[c] = siluf(sum);
    }
}
static void dl_heads(void *p, int64_t lo, int64_t hi) {
    const dl_ctx *x = (const dl_ctx *)p;
    const rc_model *m = x->m;
    const rc_layer *ly = x->ly;
    const int nk = m->nk, nv = m->nv, ds = m->d_state;
    const int key = nk * ds, rf = nv / nk;
    const float *ba = x->ba, *z = x->z;
    float *cv = x->cv, *o = x->o;
    const float oscale = 1.0f / sqrtf((float)ds);
    for (int64_t hh = lo; hh < hi; hh++) {
        /* the 80B repeats each key head for rf value heads in a row; Qwen3.5
         * cycles through the key heads instead */
        const int g = ly->ktile ? hh % nk : hh / rf, r = hh % rf;
        const float beta = 1.0f / (1.0f + expf(-(ly->al ? ba[hh] : ba[g * 2 * rf + r])));
        const float al = (ly->al ? ba[nv + hh] : ba[g * 2 * rf + rf + r]) + ly->ssm_dt[hh];
        const float decay = expf((al > 20.0f ? al : log1pf(expf(al))) * ly->ssm_a[hh]);
        const float *qh = cv + g * ds, *kh = cv + key + g * ds, *vh = cv + 2 * key + hh * ds;
        const float *M0 = (x->S_src ? x->S_src : ly->S) + (size_t)hh * ds * ds;
        float *M = (x->S_dst ? x->S_dst : ly->S) + (size_t)hh * ds * ds, *oh = o + hh * ds;
        float ss = 0.0f;
        for (int j = 0; j < ds; j++) {
            const float *Sj = M0 + (size_t)j * ds;
            float *Mj = M + (size_t)j * ds;
            for (int i = 0; i < ds; i++) Mj[i] = Sj[i] * decay;
            const float d = (vh[j] - dotf(Mj, kh, ds)) * beta;
            for (int i = 0; i < ds; i++) Mj[i] += d * kh[i];
            oh[j] = dotf(Mj, qh, ds) * oscale;
            ss += oh[j] * oh[j];
        }
        /* RMS norm of the head's output, times silu of the output gate
         * (Qwen4: its sigmoid) */
        const float sc = 1.0f / sqrtf(ss / (float)ds + m->eps);
        if (m->z_sigmoid)
            for (int j = 0; j < ds; j++)
                oh[j] = oh[j] * sc * ly->ssm_norm[j] / (1.0f + fexpf(-z[hh * ds + j]));
        else
        for (int j = 0; j < ds; j++)
            oh[j] = oh[j] * sc * ly->ssm_norm[j] * siluf(z[hh * ds + j]);
        }
}

/* A delta-net layer between its matrices: the convolution, the unit-length
 * queries and keys, the heads. wk: [qkv | cv | z | o] as delta_layer lays it
 * out, qkv and z filled in; ba: beta and alpha. c_src / c_dst, S_src / S_dst:
 * where this layer's convolution history and head matrices are read and
 * where the new ones are written (NULL = the layer's own, in place). */
static void delta_mid(const rc_model *m, const rc_layer *ly, float *wk, const float *ba,
                      const float *c_src, float *c_dst, const float *S_src, float *S_dst) {
    const int nk = m->nk, nv = m->nv, ds = m->d_state;
    const int key = nk * ds, val = nv * ds, cd = 2 * key + val;
    float *qkv = wk, *cv = qkv + cd, *z = cv + cd, *o = z + val;
    /* a short causal convolution over the last d_conv tokens, per channel */
    dl_ctx dc = { m, ly, qkv, z, ba, cv, o, c_src, c_dst, S_src, S_dst };
    rc_pfor(cd, 512, dl_conv, &dc);
    for (int g = 0; g < 2 * nk; g++) {            /* unit-length queries and keys */
        float *p = cv + g * ds, ss = 0.0f;
        for (int j = 0; j < ds; j++) ss += p[j] * p[j];
        const float sc = 1.0f / sqrtf(ss + m->eps);
        for (int j = 0; j < ds; j++) p[j] *= sc;
    }
    rc_pfor(nv, 1, dl_heads, &dc);
}

static int delta_ok(const rc_model *m) {
    const int nk = m->nk, nv = m->nv, ds = m->d_state, kc = m->d_conv;
    return !(nk < 1 || nv < nk || nv % nk || nv > 256 || ds < 1 || ds > 512 || kc < 2);
}

static int delta_layer(const rc_model *m, const rc_layer *ly, const float *x,
                       float *out, float *wk, qvec *qv) {
    const int E = m->n_embd, nk = m->nk, nv = m->nv, ds = m->d_state;
    const int key = nk * ds, val = nv * ds, cd = 2 * key + val;
    if (!delta_ok(m)) return -1;
    float *qkv = wk, *cv = qkv + cd, *z = cv + cd, *o = z + val;
    float ba[512];
    int rc = gemv_any(ly->tq, ly->q, cd, E, x, NULL, qkv, qv);
    if (!rc) rc = gemv_any(ly->tz, ly->z, val, E, x, NULL, z, qv);
    if (ly->al) {
        if (!rc) rc = gemv_any(ly->tba, ly->ba, nv, E, x, NULL, ba, qv);
        if (!rc) rc = gemv_any(ly->tal, ly->al, nv, E, x, NULL, ba + nv, qv);
    } else if (!rc) {
        rc = gemv_any(ly->tba, ly->ba, 2 * nv, E, x, NULL, ba, qv);
    }
    if (rc) return rc;
    (void)cv;
    delta_mid(m, ly, wk, ba, NULL, NULL, NULL, NULL);
    rc = gemv_any(ly->tso, ly->so, E, val, o, NULL, out, qv);
    return rc;
}

/* delta_layer for T tokens whose projections are already worked out: the
 * same sums in the same order, but each channel and each head runs through
 * all the tokens on one thread instead of the threads meeting at every token.
 *   QKV [T, cd] (overwritten)  Z [T, val]  BA [T, nv or 2nv]  AL [T, nv] or NULL
 *   O [T, val]: what goes into the output matrix */
/* The three parts of delta_batch, each handed out over what is independent:
 * channels, tokens, heads. A range of channels is taken through all the
 * tokens, so its history stays in the near cache and the sums go side by side. */
typedef struct { const rc_model *m; const rc_layer *ly; float *QKV; const float *Z, *BA, *AL;
                 int T; float *O; } db_ctx;
static void nd_conv(void *p, int64_t lo, int64_t hi);
static void db_conv(void *p, int64_t lo, int64_t hi) {
    const db_ctx *c = (const db_ctx *)p;
    const int cd = 2 * c->m->nk * c->m->d_state + c->m->nv * c->m->d_state;
    for (int t = 0; t < c->T; t++) {
        float *q = c->QKV + (size_t)t * cd;
        dl_ctx d = { c->m, c->ly, q, NULL, NULL, q, NULL, NULL, NULL, NULL, NULL };
        nd_conv(&d, lo, hi);
    }
}
static void db_unit(void *p, int64_t lo, int64_t hi) {
    const db_ctx *c = (const db_ctx *)p;
    const int nk = c->m->nk, ds = c->m->d_state, cd = 2 * nk * ds + c->m->nv * ds;
    for (int64_t t = lo; t < hi; t++) {
        float *cv = c->QKV + (size_t)t * cd;
        for (int g = 0; g < 2 * nk; g++) {
            float *q = cv + g * ds, ss = 0.0f;
            for (int j = 0; j < ds; j++) ss += q[j] * q[j];
            const float sc = 1.0f / sqrtf(ss + c->m->eps);
            for (int j = 0; j < ds; j++) q[j] *= sc;
        }
    }
}
static void db_heads(void *p, int64_t lo, int64_t hi) {
    const db_ctx *c = (const db_ctx *)p;
    const rc_model *m = c->m;
    const rc_layer *ly = c->ly;
    const float *QKV = c->QKV, *Z = c->Z, *BA = c->BA, *AL = c->AL;
    float *O = c->O;
    const int T = c->T, nk = m->nk, nv = m->nv, ds = m->d_state;
    const int key = nk * ds, val = nv * ds, cd = 2 * key + val, rf = nv / nk;
    const float oscale = 1.0f / sqrtf((float)ds);
    for (int hh = (int)lo; hh < (int)hi; hh++) {
        const int g = ly->ktile ? hh % nk : hh / rf, r = hh % rf;
        float *M = ly->S + (size_t)hh * ds * ds;
        for (int t = 0; t < T; t++) {
            const float *cv = QKV + (size_t)t * cd, *z = Z + (size_t)t * val;
            const float bv = AL ? BA[(size_t)t * nv + hh] : BA[(size_t)t * 2 * nv + g * 2 * rf + r];
            const float av = AL ? AL[(size_t)t * nv + hh] : BA[(size_t)t * 2 * nv + g * 2 * rf + rf + r];
            const float beta = 1.0f / (1.0f + expf(-bv));
            const float al = av + ly->ssm_dt[hh];
            const float decay = expf((al > 20.0f ? al : log1pf(expf(al))) * ly->ssm_a[hh]);
            const float *qh = cv + g * ds, *kh = cv + key + g * ds, *vh = cv + 2 * key + hh * ds;
            float *oh = O + (size_t)t * val + hh * ds;
            float ss = 0.0f;
            for (int j = 0; j < ds; j++) {
                float *Mj = M + (size_t)j * ds;
                for (int i = 0; i < ds; i++) Mj[i] *= decay;
                const float d = (vh[j] - dotf(Mj, kh, ds)) * beta;
                for (int i = 0; i < ds; i++) Mj[i] += d * kh[i];
                oh[j] = dotf(Mj, qh, ds) * oscale;
                ss += oh[j] * oh[j];
            }
            const float sc = 1.0f / sqrtf(ss / (float)ds + m->eps);
            if (m->z_sigmoid)
                for (int j = 0; j < ds; j++)
                    oh[j] = oh[j] * sc * ly->ssm_norm[j] / (1.0f + fexpf(-z[hh * ds + j]));
            else
                for (int j = 0; j < ds; j++)
                    oh[j] = oh[j] * sc * ly->ssm_norm[j] * siluf(z[hh * ds + j]);
        }
    }
}
static int delta_batch(const rc_model *m, const rc_layer *ly, float *QKV, const float *Z,
                       const float *BA, const float *AL, int T, float *O) {
    const int nk = m->nk, nv = m->nv, ds = m->d_state, kc = m->d_conv;
    if (nk < 1 || nv < nk || nv % nk || nv > 256 || ds < 1 || ds > 512 || kc < 2) return -1;
    db_ctx c = { m, ly, QKV, Z, BA, AL, T, O };
    rc_pfor(2 * nk * ds + nv * ds, 256, db_conv, &c);
    rc_pfor(T, 4, db_unit, &c);
    rc_pfor(nv, 1, db_heads, &c);
    return 0;
}

typedef struct { const float *f, *x; float *y; int64_t cols; } mf_ctx;
static void mf_run(void *p, int64_t lo, int64_t hi) {
    const mf_ctx *c = (const mf_ctx *)p;
    for (int64_t r = lo; r < hi; r++) c->y[r] = dotf(c->f + r * c->cols, c->x, (int)c->cols);
}

/* y = W x where W is in a quantised format, or float32 when type < 0 */
static int mat_mul(int type, const uint8_t *w, int64_t rows, int64_t cols,
                   const float *x, float *y, qvec *qv) {
    if (type >= 0 || type < -1) return gemv_any(type, w, rows, cols, x, NULL, y, qv);
    mf_ctx c = { (const float *)w, x, y, cols };
    rc_pfor(rows, rows * cols > 60000 ? pf_chunk(rows) : rows, mf_run, &c);
    return 0;
}

#include "head.h"

/* One token through a latent-attention layer.
 *   qr = norm(Wqa x)                       the query, squeezed to q_rank
 *   q  = Wqb qr                            per head: [content | position]
 *   kv = Wkva x -> c = norm(kv[:kv_rank])  one compressed key for all heads,
 *                  kpos = rope(kv[kv_rank:])
 *   Q_h = [ Wkb_h q_content | rope(q_position) ]      (the "absorbed" form)
 *   score_h[t] = Q_h . [c_t | kpos_t] / sqrt(hk);  mix_h = sum softmax * c_t
 *   out = Wo concat_h( Wvb_h mix_h )
 * Only [c | kpos] is cached per token: kv_rank + n_rot numbers, for every
 * head together. x: the normed input. out: [n_embd]. wk: scratch. */
static int mla_mid(const rc_model *m, const rc_layer *ly, int64_t pos,
                   const float *c, const float *s, float *wk, qvec *qv);
static int mla_layer(const rc_model *m, const rc_layer *ly, const float *x, int64_t pos,
                     const float *c, const float *s, float *out, float *wk, qvec *qv) {
    const int E = m->n_embd, nh = m->n_head, QR = m->q_rank, KR = m->kv_rank;
    const int hk = m->hk_mla, hv = m->hv_mla, nrot = m->n_rot, nope = hk - nrot;
    const int D = KR + nrot;
    float *qr = wk, *q = qr + QR, *kvp = q + (size_t)nh * hk;
    float *att = kvp + D + (size_t)nh * D + (size_t)nh * KR;
    (void)hv; (void)nope;
    int rc = mat_mul(ly->tqa, ly->qa, QR, E, x, qr, qv);
    if (rc) return rc;
    rms_norm(qr, ly->qa_norm, QR, m->eps, qr);
    rc = mat_mul(ly->tqb, ly->qb, (int64_t)nh * hk, QR, qr, q, qv);
    if (!rc) rc = mat_mul(ly->tkva, ly->kva, D, E, x, kvp, qv);
    if (!rc) rc = mla_mid(m, ly, pos, c, s, wk, qv);
    if (rc) return rc;
    return gemv_any(ly->to, ly->o, E, (int64_t)nh * hv, att, ly->bo, out, qv);
}

/* mla_layer between its matrices: from q (per head) and the compressed key
 * in wk (laid out as mla_layer lays it out) to what the output matrix is
 * given. Stores this position's key. */
static int mla_mid(const rc_model *m, const rc_layer *ly, int64_t pos,
                   const float *c, const float *s, float *wk, qvec *qv) {
    const int nh = m->n_head, QR = m->q_rank, KR = m->kv_rank;
    const int hk = m->hk_mla, hv = m->hv_mla, nrot = m->n_rot, nope = hk - nrot;
    const int D = KR + nrot;
    float *qr = wk, *q = qr + QR, *kvp = q + (size_t)nh * hk;
    float *Q = kvp + D, *mix = Q + (size_t)nh * D, *att = mix + (size_t)nh * KR;
    int rc = 0;
    float *krow = ly->mk + (size_t)pos * D;
    rms_norm(kvp, ly->kva_norm, KR, m->eps, krow);
    memcpy(krow + KR, kvp + KR, sizeof(float) * (size_t)nrot);
    rope1(krow + KR, nrot, c, s, m->rope_pairs);
    for (int i = 0; i < nh && !rc; i++) {
        float *qh = q + (size_t)i * hk, *Qh = Q + (size_t)i * D;
        rc = mat_mul(ly->tkb, ly->kb + (size_t)i * KR *
                     (size_t)row_bytes_any(ly->tkb, nope),
                     KR, nope, qh, Qh, qv);
        memcpy(Qh + KR, qh + nope, sizeof(float) * (size_t)nrot);
        rope1(Qh + KR, nrot, c, s, m->rope_pairs);
    }
    if (rc) return rc;
    const int64_t T = pos + 1;
    const float scale = m->attn_scale != 0.0f ? m->attn_scale : 1.0f / sqrtf((float)hk);
    #pragma omp parallel
    {
        float *sc = score_alloc(T);
        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < nh; i++) {
            const float *Qh = Q + (size_t)i * D;
            float mx = -INFINITY;
            for (int64_t t = 0; t < T; t++) {
                sc[t] = dotf(Qh, ly->mk + (size_t)t * D, D) * scale;
                if (sc[t] > mx) mx = sc[t];
            }
            float sum = 0.0f;
            for (int64_t t = 0; t < T; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
            float *mi = mix + (size_t)i * KR;
            memset(mi, 0, sizeof(float) * (size_t)KR);
            for (int64_t t = 0; t < T; t++) {
                const float w = sc[t] / sum;
                const float *kt = ly->mk + (size_t)t * D;
                for (int j = 0; j < KR; j++) mi[j] += w * kt[j];
            }
        }
        score_free(sc);
    }
    for (int i = 0; i < nh && !rc; i++)
        rc = mat_mul(ly->tvb, ly->vb + (size_t)i * hv *
                     (size_t)row_bytes_any(ly->tvb, KR),
                     hv, KR, mix + (size_t)i * KR, att + (size_t)i * hv, qv);
    return rc;
}

/* ----------------------------------------------- Qwen4: several streams */

/* One input for a sub-block out of the streams R [streams][n_embd]:
 *   xn_s  = rms_norm(R_s) * gamma_s
 *   lo    = (down . concat(xn)) / streams      rows [0, rank) | [rank, rank + streams)
 *   gate  = up . silu(lo[:rank])
 *   out   = mean over s of xn_s * sigmoid(gate_s)
 *   inj_s = 2 * sigmoid(lo[rank + s])          how much of the sub-block's
 *                                              output stream s takes back
 * rows is rank + streams, or just rank before the vocabulary (inj unused).
 * wk: 2 * streams * n_embd + rows floats. */
static int hc_mix(const rc_model *m, const float *R, const float *gamma,
                  int td, const uint8_t *down, int rows, int tu, const uint8_t *up,
                  float *wk, float *out, float *inj, qvec *qv) {
    const int E = m->n_embd, H = m->hc, r = m->hc_rank;
    float *xn = wk, *gate = xn + (size_t)H * E, *lo = gate + (size_t)H * E;
    for (int s = 0; s < H; s++)
        rms_norm(R + (size_t)s * E, gamma + (size_t)s * E, E, m->eps, xn + (size_t)s * E);
    int rc = mat_mul(td, down, rows, (int64_t)H * E, xn, lo, qv);
    if (rc) return rc;
    const float inv = 1.0f / (float)H;
    for (int i = 0; i < rows; i++) lo[i] *= inv;
    if (inj)
        for (int s = 0; s < H; s++)
            inj[s] = rows >= r + H ? 2.0f / (1.0f + fexpf(-lo[r + s])) : 1.0f;
    for (int i = 0; i < r; i++) lo[i] = lo[i] / (1.0f + fexpf(-lo[i]));
    rc = mat_mul(tu, up, (int64_t)H * E, r, lo, gate, qv);
    if (rc) return rc;
    /* out = mean over streams of xn_s * sigmoid(gate_s): 8,192 sigmoids, 120
     * times a token, so eight at a time where the CPU can */
    memset(out, 0, sizeof(float) * (size_t)E);
    for (int s = 0; s < H; s++) {
        const float *xs = xn + (size_t)s * E, *gs = gate + (size_t)s * E;
        int j = 0;
#ifdef RC_AVX2
        const __m256 one = _mm256_set1_ps(1.0f), vinv = _mm256_set1_ps(inv);
        const __m256 neg = _mm256_set1_ps(-0.0f);
        for (; SK_ON(SK_EXP) && j + 8 <= E; j += 8) {
            const __m256 e = exp256(_mm256_xor_ps(_mm256_loadu_ps(gs + j), neg));
            const __m256 v = _mm256_div_ps(_mm256_mul_ps(_mm256_loadu_ps(xs + j), vinv),
                                           _mm256_add_ps(one, e));
            _mm256_storeu_ps(out + j, _mm256_add_ps(_mm256_loadu_ps(out + j), v));
        }
#endif
        for (; j < E; j++) out[j] += xs[j] * inv / (1.0f + fexpf(-gs[j]));
    }
    return 0;
}

/* Add a sub-block's output to every stream, each with its own weight. */
static void hc_add(const rc_model *m, float *R, const float *v, const float *inj) {
    const int E = m->n_embd;
    for (int s = 0; s < m->hc; s++) {
        float *Rs = R + (size_t)s * E;
        const float w = inj[s];
        for (int j = 0; j < E; j++) Rs[j] += v[j] * w;
    }
}

/* NemoChonk: one input out of the streams R [streams][n_embd]:
 *   out = rms_norm(sum_s w[s] * R_s) * norm */
static void nemo_read(const rc_model *m, const float *R, const float *w,
                      const float *norm, float *out) {
    const int E = m->n_embd;
    for (int j = 0; j < E; j++) out[j] = w[0] * R[j];
    for (int s = 1; s < m->hc; s++) {
        const float *Rs = R + (size_t)s * E;
        const float ws = w[s];
        for (int j = 0; j < E; j++) out[j] += ws * Rs[j];
    }
    rms_norm(out, norm, E, m->eps, out);
}

/* and a sub-block's output put back: R_i = sum_k mix[i][k] R_k + w[i] * v.
 * tmp: streams * n_embd floats. */
static void nemo_write(const rc_model *m, float *R, const float *mix, const float *w,
                       const float *v, float *tmp) {
    const int E = m->n_embd, H = m->hc;
    for (int i = 0; i < H; i++) {
        float *t = tmp + (size_t)i * E;
        const float wi = w[i];
        for (int j = 0; j < E; j++) t[j] = wi * v[j];
        for (int k = 0; k < H; k++) {
            const float a = mix[i * H + k];
            const float *Rk = R + (size_t)k * E;
            for (int j = 0; j < E; j++) t[j] += a * Rk[j];
        }
    }
    memcpy(R, tmp, sizeof(float) * (size_t)H * E);
}

/* Qwen4's embedding of the last few tokens taken together. m->ple_emb holds
 * rows of a very large table picked by hashing the current token with the
 * one or two before it. Per stream s:
 *   gate_s  = sigmoid(sign(d) sqrt(|d|)),  d = norm(key_s) . norm(R_s) / sqrt(n_embd)
 *   gated_s = value * gate_s
 *   nz_s    = norm(gated_s)
 *   conv    = silu(sum over taps k of w[k] * nz at (ple_k - 1 - k) * ple_dil tokens back)
 *   R_s    += gated_s + conv_s
 * wk: 3 * streams * n_embd + 2 * n_embd floats. */
static int ple_apply(const rc_model *m, const rc_layer *ly, float *R, float *wk, qvec *qv) {
    const int E = m->n_embd, H = m->hc, P = m->ple_dim, K = m->ple_k, dil = m->ple_dil;
    const size_t HE = (size_t)H * E;
    const int nh = (K - 1) * dil;
    float *key = wk, *g = key + HE, *nz = g + HE, *val = nz + HE, *t = val + E;
    int rc = mat_mul(ly->tpk, ly->pk, (int64_t)HE, P, m->ple_emb, key, qv);
    if (!rc) rc = mat_mul(ly->tpv, ly->pv, E, P, m->ple_emb, val, qv);
    if (rc) return rc;
    for (int s = 0; s < H; s++) {
        const size_t o = (size_t)s * E;
        rms_norm(key + o, ly->pnk + o, E, m->eps, key + o);
        rms_norm(R + o, ly->pnq + o, E, m->eps, t);
        const float d = dotf(key + o, t, E) / sqrtf((float)E);
        const float a = sqrtf(fabsf(d) > 1e-6f ? fabsf(d) : 1e-6f);
        const float gate = 1.0f / (1.0f + fexpf(-(d > 0.0f ? a : (d < 0.0f ? -a : 0.0f))));
        for (int j = 0; j < E; j++) g[o + j] = val[j] * gate;
        rms_norm(g + o, ly->pnc + o, E, m->eps, nz + o);
    }
    for (size_t c = 0; c < HE; c++) {
        const float *w = ly->pconv + c * K;
        float sum = nz[c] * w[K - 1];
        for (int k = 0; k < K - 1; k++)
            sum += ly->phist[(size_t)(nh - (K - 1 - k) * dil) * HE + c] * w[k];
        R[c] += g[c] + sum / (1.0f + fexpf(-sum));
    }
    if (nh > 1) memmove(ly->phist, ly->phist + HE, sizeof(float) * HE * (size_t)(nh - 1));
    if (nh > 0) memcpy(ly->phist + HE * (size_t)(nh - 1), nz, sizeof(float) * HE);
    return 0;
}

/* ------------------------------------------------- looking ahead for experts */

/* Which experts a layer will pick is decided by that layer's router from the
 * token's state when it gets there. The state changes a little per layer,
 * so the router of a layer further on, run on the state as it is now,
 * already names most of what that layer will pick. That is enough to start
 * reading those experts from the drive while the layers before are being
 * computed. `scores` is scratch for n_expert floats; writes k experts to out. */
/* every expert's score for one token: a few hundred long dot products, worth
 * sharing between the cores (each score is computed exactly as before) */
typedef struct { const float *w, *x; float *out; int E; } rd_ctx;
static void rd_run(void *p, int64_t lo, int64_t hi) {
    const rd_ctx *c = (const rd_ctx *)p;
    for (int64_t e = lo; e < hi; e++) c->out[e] = dotf(c->w + (size_t)e * c->E, c->x, c->E);
}
static void router_dots(const float *w, const float *x, int ne, int E, float *out) {
    rd_ctx c = { w, x, out, E };
    rc_pfor(ne, (int64_t)ne * E >= 65536 ? 8 : ne, rd_run, &c);
}

static void look_ahead(const rc_model *m, const rc_layer *ly, const float *h,
                       float *xn, float *scores, int k, int32_t *out,
                       int64_t pos, int from, float *hcw, qvec *qv) {
    const int E = m->n_embd, ne = m->n_expert;
    if (m->nemo) nemo_read(m, h, ly->hm_read, ly->pre_exp_norm, xn);
    else if (m->hc) {
        if (hc_mix(m, h, ly->hfn, ly->thfd, ly->hfd, m->hc_rank + m->hc,
                   ly->thfu, ly->hfu, hcw, xn, NULL, qv)) memset(xn, 0, sizeof(float) * (size_t)E);
    } else
    rms_norm(h, ly->ffn_norm, E, m->eps, xn);
    router_dots(ly->router, xn, ne, E, scores);
    for (int e = 0; e < ne; e++) {
        if (m->nemo && !m->bias_logit)    /* its bias joins the sigmoid, as when choosing */
            scores[e] = 1.0f / (1.0f + expf(-scores[e]));
        scores[e] = scores[e]
                  + (ly->b_router ? ly->b_router[e] : 0.0f)
                  + (ly->probs_b ? ly->probs_b[e] : 0.0f);
        if (g_rt_noise > 0.0f) {
            const int to = (int)(ly - m->layers);
            scores[e] += rt_score(pos, to, e)
                       + g_rt_jitter * (float)(to - from) * rt_rand(pos, to, e, from + 1);
        }
    }
    for (int j = 0; j < k; j++) {
        int best = 0;
        for (int e = 1; e < ne; e++) if (scores[e] > scores[best]) best = e;
        out[j] = best;
        scores[best] = -INFINITY;
    }
}

static int g_look_depth = 3;        /* read ahead for the layer this many on; 0 = off */
static int g_look_k = 12;           /* experts named per layer */
static int g_look_near = 0;         /* > 0: also name this many for the very next layer */
RC_API void rc_xc_set_near(int k) { g_look_near = k < 0 ? 0 : (k > 64 ? 64 : k); }

/* How far ahead experts are read (0 turns it off) and how many are named. */
RC_API void rc_xc_set_look(int depth, int k) {
    g_look_depth = depth < 0 ? 0 : depth;
    g_look_k = k < 1 ? 1 : (k > 64 ? 64 : k);
}

#define LOOK_MAX 8                  /* layers ahead that can be looked at */
#define LOOK_K 16                   /* experts guessed per layer, at most */
static int g_look_stats = 0;
static int64_t g_look_hit[LOOK_MAX + 1][3], g_look_tot[LOOK_MAX + 1];

/* Measuring only: how many of the experts a layer really picked were named
 * by looking ahead from d layers before, guessing k, 1.5k and 2k experts.
 * out: [LOOK_MAX + 1][4] = hits at k, 1.5k, 2k, and picks counted. */
RC_API void rc_look_stats(int on, int64_t *out) {
    if (out)
        for (int d = 0; d <= LOOK_MAX; d++) {
            for (int j = 0; j < 3; j++) out[d * 4 + j] = g_look_hit[d][j];
            out[d * 4 + 3] = g_look_tot[d];
        }
    if (on != g_look_stats) {
        memset(g_look_hit, 0, sizeof g_look_hit);
        memset(g_look_tot, 0, sizeof g_look_tot);
    }
    g_look_stats = on;
}

/* ----------------------------------------- NemoChonk (Mistral 5 Nano) */

/* Where a NemoChonk token's time went, in seconds since the last reset:
 *  0 looking ahead for experts   1 reading the streams   2 writing them
 *  3 delta-net matrices   4 its convolution   5 its state   6 its output matrix
 *  7 attention's q/k/v   8 attention and its output matrix
 *  9 router   10 latent down   11 fetching experts   12 experts
 * 13 latent up   14 shared expert   15 plain feed-forward   16 vocabulary head
 * (each also counts towards the nearest of rc_prof's eight). */
/* Which of the faster routes are taken (all by default); a test turns them
 * off one at a time to compare with the plain ones they replace.
 *  1 experts through nemo_moe   2 delta-net state four rows at a time
 *  4 a layer's matrices on one input as one job   8 the convolution's SiLU
 *  eight at a time
 * Each gives the same numbers, bit for bit, as the route it replaces. */
static int g_nemo_opt = 15;
RC_API void rc_nemo_opt(int mask) { g_nemo_opt = mask; }

#define NPROF_N 24
static double g_nprof[NPROF_N];
RC_API void rc_nemo_prof(double *out, int reset) {
    if (out) memcpy(out, g_nprof, sizeof g_nprof);
    if (reset) memset(g_nprof, 0, sizeof g_nprof);
}
#define NPROF(i, j) do { double t_ = rc_now(); g_nprof[i] += t_ - t0_; \
                         g_prof[j] += t_ - t0_; t0_ = t_; } while (0)

/* One token through one of its delta-net layers. As delta_layer, with these
 * differences: queries, keys and values come from three matrices; a token
 * writes n_rep key/value pairs per head, one after another, each with its own
 * beta (the matrix decays before the first only) and is read once, after the
 * last; a value is dv wide while a key is d_state wide, so a head's matrix is
 * [dv, d_state]; and the output gate is applied before the head's norm, whose
 * weight covers all heads.
 *   channels: q [h, ds] | k [n_rep, h, ds] | v [n_rep, h, dv]
 * x: the normed input [n_embd]. out: [n_embd]. wk: 2 * cd + 2 * h * dv. */
typedef struct { const rc_model *m; const rc_layer *ly; const float *cv, *z, *ba, *al;
                 float *o; const float *Ssrc; float *Sdst; } nd_ctx;  /* NULL = ly->S */
static void nd_heads(void *p, int64_t lo, int64_t hi) {
    const nd_ctx *x = (const nd_ctx *)p;
    const rc_model *m = x->m;
    const rc_layer *ly = x->ly;
    const int h = m->nk, ds = m->d_state, dv = m->dv, r = m->n_rep;
    const int QD = h * ds, KD = QD * r;
    const float oscale = 1.0f / sqrtf((float)ds);
    for (int64_t hh = lo; hh < hi; hh++) {
        const float al = x->al[hh] + ly->ssm_dt[hh];
        float gexp = (al > 20.0f ? al : log1pf(expf(al))) * ly->ssm_a[hh];
        if (m->decay_min < 0.0f) gexp = gexp < m->decay_min ? m->decay_min : (gexp > 0.0f ? 0.0f : gexp);
        const float decay = expf(gexp);
        float *M = (x->Sdst ? x->Sdst : ly->S) + (size_t)hh * dv * ds, *oh = x->o + hh * dv;
        const float *M0 = (x->Ssrc ? x->Ssrc : ly->S) + (size_t)hh * dv * ds;
        const float *qh = x->cv + hh * ds;
        for (int s = 0; s < r; s++) {
            const float *kh = x->cv + QD + ((size_t)s * h + hh) * ds;
            const float *vh = x->cv + QD + KD + ((size_t)s * h + hh) * dv;
            const float beta = 1.0f / (1.0f + expf(-x->ba[s * h + hh]));
            for (int j = 0; j < dv; j++) {
                float *Mj = M + (size_t)j * ds;
                if (s == 0) {
                    const float *Sj = M0 + (size_t)j * ds;
                    for (int i = 0; i < ds; i++) Mj[i] = Sj[i] * decay;
                }
                const float d = (vh[j] - dotf(Mj, kh, ds)) * beta;
                for (int i = 0; i < ds; i++) Mj[i] += d * kh[i];
            }
        }
        float ss = 0.0f;
        for (int j = 0; j < dv; j++) {
            oh[j] = dotf(M + (size_t)j * ds, qh, ds) * oscale * siluf(x->z[hh * dv + j]);
            ss += oh[j] * oh[j];
        }
        const float sc = 1.0f / sqrtf(ss / (float)dv + m->eps);
        for (int j = 0; j < dv; j++) oh[j] = oh[j] * sc * ly->ssm_norm[hh * dv + j];
    }
}

#ifdef RC_AVX2
/* eight lanes added up in the order dotf adds them */
static inline float hsum_seq(__m256 v) {
    float t[8];
    _mm256_storeu_ps(t, v);
    return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
}

#define COMMA ,
/* G rows of one head's matrix through a whole token: decay, the n_rep
 * writes, and the read. A row's arithmetic is nd_heads' own, operation for
 * operation; what changes is that each pass over the row does two things
 * (the write of one key and the dot product with the next), and that G rows
 * go side by side, so the adds of one row do not wait for each other.
 * k0, v0: this head's first key and value; the next write's are kstep and
 * vstep further on. dots[g]: row g . q. Written out for four rows and for
 * one: with the sums in an array the compiler keeps them in memory, and
 * each add then waits for the one before it to be stored and read back. */
#define ND_ROWS(NAME, DECL, ZERO, FIRST, DIFF, STEP, OUT) \
static inline void NAME(float *M, const float *M0, const int ds, const int r, const float decay, \
        const float *k0, const size_t kstep, const float *v0, const size_t vstep, \
        const float *beta, const float *q, float *dots) { \
    const __m256 vd = _mm256_set1_ps(decay); \
    DECL \
    ZERO \
    for (int i = 0; i < ds; i += 8) { \
        const __m256 kv = _mm256_loadu_ps(k0 + i); \
        FIRST \
    } \
    for (int s = 0; s < r; s++) { \
        const float *k = k0 + (size_t)s * kstep; \
        const float *kn = s + 1 < r ? k + kstep : q; \
        const float *vs = v0 + (size_t)s * vstep; \
        const float bt = beta[s]; \
        DIFF \
        ZERO \
        for (int i = 0; i < ds; i += 8) { \
            const __m256 kv = _mm256_loadu_ps(k + i), kq = _mm256_loadu_ps(kn + i); \
            STEP \
        } \
    } \
    OUT \
}
#define ND_FIRST(g) { float *mp = M + (size_t)(g) * ds + i; \
    const __m256 mv = _mm256_mul_ps(_mm256_loadu_ps(M0 + (size_t)(g) * ds + i), vd); \
    _mm256_storeu_ps(mp, mv); a##g = _mm256_fmadd_ps(mv, kv, a##g); }
#define ND_DIFF(g) const __m256 d##g = _mm256_set1_ps((vs[g] - hsum_seq(a##g)) * bt);
#define ND_STEP(g) { float *mp = M + (size_t)(g) * ds + i; \
    const __m256 mv = _mm256_fmadd_ps(d##g, kv, _mm256_loadu_ps(mp)); \
    _mm256_storeu_ps(mp, mv); a##g = _mm256_fmadd_ps(mv, kq, a##g); }
ND_ROWS(nd_rows4,
        __m256 a0 COMMA a1 COMMA a2 COMMA a3;,
        a0 = a1 = a2 = a3 = _mm256_setzero_ps();,
        ND_FIRST(0) ND_FIRST(1) ND_FIRST(2) ND_FIRST(3),
        ND_DIFF(0) ND_DIFF(1) ND_DIFF(2) ND_DIFF(3),
        ND_STEP(0) ND_STEP(1) ND_STEP(2) ND_STEP(3),
        dots[0] = hsum_seq(a0); dots[1] = hsum_seq(a1); dots[2] = hsum_seq(a2); dots[3] = hsum_seq(a3);)
ND_ROWS(nd_rows1,
        __m256 a0;,
        a0 = _mm256_setzero_ps();,
        ND_FIRST(0),
        ND_DIFF(0),
        ND_STEP(0),
        dots[0] = hsum_seq(a0);)
#undef ND_ROWS
#undef ND_FIRST
#undef ND_DIFF
#undef ND_STEP

static void nd_heads_fast(void *p, int64_t lo, int64_t hi) {
    const nd_ctx *x = (const nd_ctx *)p;
    const rc_model *m = x->m;
    const rc_layer *ly = x->ly;
    const int h = m->nk, ds = m->d_state, dv = m->dv, r = m->n_rep;
    const int QD = h * ds, KD = QD * r;
    const float oscale = 1.0f / sqrtf((float)ds);
    for (int64_t hh = lo; hh < hi; hh++) {
        const float al = x->al[hh] + ly->ssm_dt[hh];
        float gexp = (al > 20.0f ? al : log1pf(expf(al))) * ly->ssm_a[hh];
        if (m->decay_min < 0.0f) gexp = gexp < m->decay_min ? m->decay_min : (gexp > 0.0f ? 0.0f : gexp);
        const float decay = expf(gexp);
        float *M = (x->Sdst ? x->Sdst : ly->S) + (size_t)hh * dv * ds, *oh = x->o + hh * dv;
        const float *M0 = (x->Ssrc ? x->Ssrc : ly->S) + (size_t)hh * dv * ds;
        const float *qh = x->cv + hh * ds;
        const float *k0 = x->cv + QD + hh * ds, *v0 = x->cv + QD + KD + hh * dv;
        float beta[8];
        for (int s = 0; s < r; s++) beta[s] = 1.0f / (1.0f + expf(-x->ba[s * h + hh]));
        int j = 0;
        for (; j + 4 <= dv; j += 4)
            nd_rows4(M + (size_t)j * ds, M0 + (size_t)j * ds, ds, r, decay, k0, (size_t)h * ds, v0 + j,
                     (size_t)h * dv, beta, qh, oh + j);
        for (; j < dv; j++)
            nd_rows1(M + (size_t)j * ds, M0 + (size_t)j * ds, ds, r, decay, k0, (size_t)h * ds, v0 + j,
                     (size_t)h * dv, beta, qh, oh + j);
        float ss = 0.0f;
        for (j = 0; j < dv; j++) {
            oh[j] = oh[j] * oscale * siluf(x->z[hh * dv + j]);
            ss += oh[j] * oh[j];
        }
        const float sc = 1.0f / sqrtf(ss / (float)dv + m->eps);
        for (j = 0; j < dv; j++) oh[j] = oh[j] * sc * ly->ssm_norm[hh * dv + j];
    }
}
#endif

/* dl_conv, with the SiLU of a whole chunk worked out together (each value
 * comes out as siluf gives it) */
static void nd_conv(void *p, int64_t lo, int64_t hi) {
    const dl_ctx *x = (const dl_ctx *)p;
    const rc_layer *ly = x->ly;
    const int kc = x->m->d_conv;
    const float *qkv = x->qkv;
    float *cv = x->cv;
    const float *sb = x->st_src ? x->st_src : ly->conv_state;
    float *db = x->st_dst ? x->st_dst : ly->conv_state;
    for (int64_t c = lo; c < hi; c++) {
        const float *st = sb + (size_t)c * (kc - 1);
        float *sd = db + (size_t)c * (kc - 1);
        const float *w = ly->conv + (size_t)c * kc;
        float sum = qkv[c] * w[kc - 1];
        for (int i = 0; i < kc - 1; i++) sum += st[i] * w[i];
        for (int i = 0; i < kc - 2; i++) sd[i] = st[i + 1];
        sd[kc - 2] = qkv[c];
        cv[c] = sum;
    }
    int64_t c = lo;
#ifdef RC_AVX2
    const __m256 one = _mm256_set1_ps(1.0f), neg = _mm256_set1_ps(-0.0f);
    for (; SK_ON(SK_EXP) && c + 8 <= hi; c += 8) {
        const __m256 v = _mm256_loadu_ps(cv + c);
        _mm256_storeu_ps(cv + c, _mm256_div_ps(v, _mm256_add_ps(one, exp256(_mm256_xor_ps(v, neg)))));
    }
#endif
    for (; c < hi; c++) cv[c] = siluf(cv[c]);
}

/* The middle of a delta-net layer, between its six matrices and its output
 * matrix: the convolution, the state, the gate and the norm. wk as in
 * nemo_delta, with qkv and z filled in; leaves the layer's output at
 * wk + 2 cd + val. The convolution's history is read at st_src and written
 * at st_dst, the heads' matrices at Ssrc and Sdst (NULL: the layer's own). */
static void nemo_delta_mid(const rc_model *m, const rc_layer *ly, float *wk,
                           const float *ba, const float *al,
                           const float *st_src, float *st_dst,
                           const float *Ssrc, float *Sdst) {
    const int h = m->nk, ds = m->d_state, dv = m->dv, r = m->n_rep;
    const int QD = h * ds, KD = QD * r, VD = h * dv * r, cd = QD + KD + VD, val = h * dv;
    float *qkv = wk, *cv = qkv + cd, *z = cv + cd, *o = z + val;
    double t0_ = rc_now();
    dl_ctx dc = { m, ly, qkv, z, ba, cv, o, st_src, st_dst };  /* the same short convolution */
    rc_pfor(cd, 512, (g_nemo_opt & 8) ? nd_conv : dl_conv, &dc);
    for (int g = 0; g < h * (1 + r); g++) {        /* unit-length queries and keys */
        float *p = cv + (size_t)g * ds, ss = 0.0f;
        for (int j = 0; j < ds; j++) ss += p[j] * p[j];
        const float sc = 1.0f / sqrtf(ss + 1e-6f);
        for (int j = 0; j < ds; j++) p[j] *= sc;
    }
    NPROF(4, 1);
    nd_ctx nc = { m, ly, cv, z, ba, al, o, Ssrc, Sdst };
#ifdef RC_AVX2
    if ((g_nemo_opt & 2) && ds % 8 == 0 && SK_ON(SK_DOTF)) rc_pfor(h, 3, nd_heads_fast, &nc);
    else
#endif
    rc_pfor(h, 1, nd_heads, &nc);
    NPROF(5, 1);
}

static int nemo_delta(const rc_model *m, const rc_layer *ly, const float *x,
                      float *out, float *wk, qvec *qv, qvec *qv2) {
    const int E = m->n_embd, h = m->nk, ds = m->d_state, dv = m->dv, r = m->n_rep;
    const int QD = h * ds, KD = QD * r, VD = h * dv * r, cd = QD + KD + VD, val = h * dv;
    float *qkv = wk, *cv = qkv + cd, *z = cv + cd, *o = z + val;
    float ba[256 * 8], al[256];
    double t0_ = rc_now();
    int rc = 0;
    if (g_nemo_opt & 4) {                         /* all six as one job */
        const int ty[6] = { ly->tq, ly->tk, ly->tv, ly->tz, ly->tba, ly->tal };
        const uint8_t *const ws[6] = { ly->q, ly->k, ly->v, ly->z, ly->ba, ly->al };
        const int64_t rows[6] = { QD, KD, VD, val, (int64_t)h * r, h };
        float *const ys[6] = { qkv, qkv + QD, qkv + QD + KD, z, ba, al };
        rc = gemv_multi(6, ty, ws, rows, ys, E, x, qv, qv2);
    } else {
        rc = gemv_any(ly->tq, ly->q, QD, E, x, NULL, qkv, qv);
        if (!rc) rc = gemv_any(ly->tk, ly->k, KD, E, x, NULL, qkv + QD, qv);
        if (!rc) rc = gemv_any(ly->tv, ly->v, VD, E, x, NULL, qkv + QD + KD, qv);
        if (!rc) rc = gemv_any(ly->tz, ly->z, val, E, x, NULL, z, qv);
        if (!rc) rc = gemv_any(ly->tba, ly->ba, (int64_t)h * r, E, x, NULL, ba, qv);
        if (!rc) rc = gemv_any(ly->tal, ly->al, h, E, x, NULL, al, qv);
    }
    if (rc) return rc;
    NPROF(3, 1);
    nemo_delta_mid(m, ly, wk, ba, al, NULL, NULL, NULL, NULL);
    t0_ = rc_now();
    rc = gemv_any(ly->to, ly->o, E, val, o, NULL, out, qv);
    NPROF(6, 1);
    return rc;
}

/* One token through the whole model. h0: its embedding [n_embd] (not
 * changed). The layer, in the order things happen:
 *   x      = read(ha)                       what attention sees
 *   routed = read(hm), if the layer has experts   (before attention writes)
 *   write(ha, delta-net or attention of x)
 *   -- a layer may stop here: some have no feed-forward at all --
 *   x      = read(hf)
 *   plain:   out = down . act(up . x)
 *   experts: scores = sigmoid(router . routed); the n_used best by score +
 *            bias are chosen and weighed by their bare score, normed, scaled;
 *            lat = ld . routed; lat' = sum_e w_e down_e . act(up_e . lat);
 *            out = down_sh . act(up_sh . x) + lu . norm(lat')
 *   write(hf, out)
 * The attention layers have 16 query heads on one key/value head and no
 * position encoding (the delta-net layers carry the order). Their "indexer"
 * is not built: see FastModel, the context stops where it would begin. */
static int nemo_decode(const rc_model *m, const float *h0, int64_t pos, float *logits,
                       int32_t *used) {
    const int E = m->n_embd, H = m->hc, hd = m->hd, nh = m->n_head, nkv = m->n_kv;
    const int A = nh * hd, KV = nkv * hd, Lat = m->lat > 0 ? m->lat : 1;
    const int ne = m->n_expert > 0 ? m->n_expert : 1;
    const int hg = m->nk, ds = m->d_state, dv = m->dv, r = m->n_rep;
    const int val = hg * dv, cd = hg * (ds + r * (ds + dv));
    if (H < 1 || H > 8 || hg < 0 || hg > 256 || r < 1 || r > 8 || ds < 0 || dv < 0 ||
        m->d_conv < 2 || nkv < 1 || !m->head_read) return -1;
    int F = m->n_ff > m->n_ff_sh ? m->n_ff : m->n_ff_sh;
    if (m->n_ff_max > F) F = m->n_ff_max;
    if (F <= 0) F = 32;
    int big = E > A ? E : A;
    if (F > big) big = F;
    if (val > big) big = val;
    if (Lat > big) big = Lat;
    rc_init();
    g_relu_clamp = m->relu_clamp;
    const size_t HE = (size_t)H * E;
    float *R = (float *)_mm_malloc(sizeof(float) * (HE * 2 + (size_t)E * 4 + (size_t)A * 2
        + (size_t)KV * 2 + (size_t)F * 2 + (size_t)ne * 2 + (size_t)Lat * 2
        + (size_t)cd * 2 + (size_t)val * 2 + 512), 32);
    qvec qv, qv2;
    nx_ctx nx;
    int kmax = m->n_used > 64 ? 64 : m->n_used;
    if (kmax > ne) kmax = ne;
    if (kmax < 1) kmax = 1;
    const int has_exp = m->n_expert > 0 && m->n_ff > 0;
    int ok = qvec_alloc(&qv, big);
    ok = qvec_alloc(&qv2, big) && ok;
    if (has_exp) ok = nx_alloc(&nx, Lat, m->n_ff, kmax) && ok;
    else memset(&nx, 0, sizeof nx);
    if (!R || !ok) { _mm_free(R); qvec_free(&qv); qvec_free(&qv2); nx_free(&nx); return -2; }
    float *Rt = R + HE, *x = Rt + HE, *routed = x + E, *ao = routed + E, *tmp = ao + E;
    float *q = tmp + E, *att = q + A, *k = att + A, *v = k + KV;
    float *fu = v + KV, *fa = fu + F, *probs = fa + F, *sel = probs + ne + 8;
    float *lat = sel + ne + 8, *lo = lat + Lat, *wk = lo + Lat + 16;
    for (int s = 0; s < H; s++) memcpy(R + (size_t)s * E, h0, sizeof(float) * (size_t)E);
    float wts[64];
    int32_t ex[64];
    int n_run = 0, rc = 0;
    double t0_ = rc_now();
    for (int L = 0; L < m->n_layer && rc == 0; L++) {
        const rc_layer *ly = &m->layers[L];
        for (int pass = 0; pass < 2; pass++) {     /* experts read ahead from the drive */
            const int d = pass ? 1 : g_look_depth;
            const int kn0 = pass ? g_look_near : g_look_k;
            if (d < 1 || kn0 < 1 || (pass && g_look_depth == 1) || L + d >= m->n_layer) continue;
            const rc_layer *fwd = &m->layers[L + d];
            if (fwd->xc && fwd->router) {
                int32_t named[64];
                const int kn = kn0 > ne ? ne : kn0;
                look_ahead(m, fwd, R, x, probs, kn, named, pos, L, NULL, &qv);
                xc_read_ahead((rc_xc *)fwd->xc, named, kn, 0);
            }
        }
        NPROF(0, 3);
        nemo_read(m, R, ly->ha_read, ly->attn_norm, x);
        if (ly->router) nemo_read(m, R, ly->hm_read, ly->pre_exp_norm, routed);
        NPROF(1, 6);
        if (ly->kind == 3) {
            rc = nemo_delta(m, ly, x, ao, wk, &qv, &qv2);
            if (rc) break;
            t0_ = rc_now();                        /* timed inside, parts 3 to 6 */
        } else {
            if (g_nemo_opt & 4) {
                const int ty[3] = { ly->tq, ly->tk, ly->tv };
                const uint8_t *const ws[3] = { ly->q, ly->k, ly->v };
                const int64_t rows[3] = { A, KV, KV };
                float *const ys[3] = { q, k, v };
                rc = gemv_multi(3, ty, ws, rows, ys, E, x, &qv, &qv2);
            } else {
                rc = gemv_any(ly->tq, ly->q, A, E, x, NULL, q, &qv);
                if (!rc) rc = gemv_any(ly->tk, ly->k, KV, E, x, NULL, k, &qv);
                if (!rc) rc = gemv_any(ly->tv, ly->v, KV, E, x, NULL, v, &qv);
            }
            if (rc) break;
            NPROF(7, 1);
            rc_quant_rows(k, nkv, hd, ly->kq + pos * nkv * hd, ly->ks + pos * nkv);
            rc_quant_rows(v, nkv, hd, ly->vq + pos * nkv * hd, ly->vs + pos * nkv);
            rc = attn_impl(q, ly->kq, ly->ks, ly->vq, ly->vs, pos, 1, nh, nkv, hd,
                           1.0f / sqrtf((float)hd), 0, NULL, att);
            if (!rc) rc = gemv_any(ly->to, ly->o, E, A, att, NULL, ao, &qv);
            if (rc) break;
            NPROF(8, 1);
        }
        nemo_write(m, R, ly->ha_mix, ly->ha_write, ao, Rt);
        NPROF(2, 1);
        if (!ly->ffn_norm) continue;               /* a layer with attention only */
        nemo_read(m, R, ly->hf_read, ly->ffn_norm, x);
        NPROF(1, 6);
        if (!ly->router) {
            const int nf = ly->n_ff_l;
            rc = gemv_any(ly->tu, ly->u, nf, E, x, NULL, fu, &qv);
            if (rc) break;
            for (int j = 0; j < nf; j++) fa[j] = relu_sq(fu[j], m->relu_clamp);
            rc = gemv_any(ly->td, ly->d, E, nf, fa, NULL, tmp, &qv);
            if (rc) break;
            NPROF(15, 4);
        } else {
            int kk = m->n_used > 64 ? 64 : m->n_used;
            if (kk > ne) kk = ne;
            router_dots(ly->router, routed, ne, E, probs);
            for (int e = 0; e < ne; e++) {
                float lg = probs[e];
                if (g_rt_noise > 0.0f) lg += rt_score(pos, L, e);
                probs[e] = 1.0f / (1.0f + expf(-lg));
                sel[e] = (m->bias_logit ? lg : probs[e]) + (ly->probs_b ? ly->probs_b[e] : 0.0f);
            }
            for (int j = 0; j < kk; j++) {
                int best = 0;
                for (int e = 1; e < ne; e++) if (sel[e] > sel[best]) best = e;
                ex[j] = best; wts[j] = probs[best];
                sel[best] = -INFINITY;
            }
            if (m->moe_norm) {
                float t2 = 0.0f;
                for (int j = 0; j < kk; j++) t2 += wts[j];
                if (t2 < 6.103515625e-5f) t2 = 6.103515625e-5f;
                for (int j = 0; j < kk; j++) wts[j] /= t2;
            }
            if (m->w_scale != 0.0f)
                for (int j = 0; j < kk; j++) wts[j] *= m->w_scale;
            n_run += kk;
            NPROF(9, 0);
            rc = gemv_any(ly->tld, ly->ld, Lat, E, routed, NULL, lat, &qv);
            if (rc) break;
            NPROF(10, 0);
            const uint8_t *eu = ly->u, *ed = ly->d;
            int32_t sx[64];
            const int32_t *eex = ex;
            int ene = ne;
            if (ly->xc) {
                rc_xc *xc = (rc_xc *)ly->xc;
                rc = xc_get(xc, ex, kk, sx);
                if (rc) break;
                eu = xc->arena[1]; ed = xc->arena[2];
                eex = sx; ene = xc->slots;
                g_pf_skip = 1;
            }
            NPROF(11, 2);
            if ((g_nemo_opt & 1) && nx.h && nx_can(ly->tu, ly->td, m->n_ff, Lat))
                rc = nemo_moe(&nx, ly->tu, eu, ly->td, ed, ene, m->n_ff, Lat, lat,
                              eex, wts, kk, m->relu_clamp, lo);
            else
            rc = moe_any_per(ly->tu, eu, ly->tu, eu, ly->td, ed, NULL, NULL, NULL,
                             ene, m->n_ff, Lat, lat, 1, eex, wts, kk, 3, lo, m->n_ff);
            g_pf_skip = 0;
            if (rc) break;
            NPROF(12, 4);
            rms_norm(lo, ly->routed_norm, Lat, m->eps, lo);
            rc = gemv_any(ly->tlu, ly->lu, E, Lat, lo, NULL, tmp, &qv);
            if (rc) break;
            NPROF(13, 7);
            const int fs = m->n_ff_sh;             /* the shared expert, on the feed-forward's own input */
            rc = gemv_any(ly->tsu, ly->su, fs, E, x, NULL, fu, &qv);
            if (rc) break;
            for (int j = 0; j < fs; j++) fa[j] = relu_sq(fu[j], m->relu_clamp);
            rc = gemv_any(ly->tsd, ly->sd, E, fs, fa, NULL, ao, &qv);
            if (rc) break;
            for (int j = 0; j < E; j++) tmp[j] += ao[j];
            NPROF(14, 7);
        }
        nemo_write(m, R, ly->hf_mix, ly->hf_write, tmp, Rt);
        NPROF(2, 7);
    }
    if (rc == 0 && (logits || m->hout)) {
        nemo_read(m, R, m->head_read, m->out_norm, x);
        if (m->hout) memcpy(m->hout, x, sizeof(float) * (size_t)E);
        if (logits) rc = head_mul(m->head, m->t_out, m->out, m->n_vocab, E, x, logits, &qv);
        NPROF(16, 5);
    }
    if (used) *used = n_run;
    _mm_free(R); qvec_free(&qv); qvec_free(&qv2); nx_free(&nx);
    return rc;
}

/* ------------------------------------------- several tokens in one pass */

/* Checking a draft. A token costs what it does mostly because every weight
 * matrix has to come through memory once; when the next few tokens have
 * been guessed, they can all be put through a matrix while its rows are at
 * hand. gemv_k is gemv_multi for K inputs: row by row, the row against each
 * input in turn, each product computed exactly as gemv_any computes it.
 * y[i * K + j]: matrix i applied to input j. v256 / v32: K of each. */
#define NK_MAX 8
/* 1: a row's weights are unpacked once for all the inputs of a pass over
 * several tokens (frowk_*); 0: once per input. Both give the same bits; the
 * tests compare them. */
static int g_kshare = 1;
RC_API void rc_kshare(int on) { g_kshare = on ? 1 : 0; }
typedef struct { int n, K; int type[GX_MAX]; const uint8_t *w[GX_MAX]; int64_t rb[GX_MAX];
                 int64_t first[GX_MAX + 1]; float *y[GX_MAX][NK_MAX]; int64_t cols;
                 const qvec *v[GX_MAX][NK_MAX]; const float *b[GX_MAX]; } gk_ctx;
static void gk_run(void *p, int64_t lo, int64_t hi) {
    const gk_ctx *c = (const gk_ctx *)p;
    const int K = c->K;
    for (int i = 0; i < c->n; i++) {
        const int64_t a = lo > c->first[i] ? lo : c->first[i];
        const int64_t b = hi < c->first[i + 1] ? hi : c->first[i + 1];
        const int type = c->type[i];
        const float *bias = c->b[i];
#ifdef RC_SIMD
        if (K > 1 && K <= FROWK_MAX && g_fused_k && g_kshare &&
            (type == T_Q4_K || type == T_Q5_K || type == T_Q6_K) &&
            g_sk[SK_ROWK] && ROW_ON(type)) {
            /* the row's weights taken out of its bits once for all K inputs */
            const int8_t *xq[FROWK_MAX]; const float *xs[FROWK_MAX]; const int16_t *bs[FROWK_MAX];
            float o[FROWK_MAX];
            const int64_t nb = c->cols / 256;
            for (int j = 0; j < K; j++) {
                xq[j] = c->v[i][j]->q; xs[j] = c->v[i][j]->s; bs[j] = c->v[i][j]->b;
            }
            for (int64_t r = a; r < b; r++) {
                const int64_t rr = r - c->first[i];
                const uint8_t *row = c->w[i] + rr * c->rb[i];
                rowk(type, row, nb, K, xq, xs, bs, o);
                for (int j = 0; j < K; j++) c->y[i][j][rr] = o[j] + (bias ? bias[rr] : 0.0f);
            }
            continue;
        }
#endif
        for (int64_t r = a; r < b; r++) {
            const int64_t rr = r - c->first[i];
            const uint8_t *row = c->w[i] + rr * c->rb[i];
            for (int j = 0; j < K; j++)
                c->y[i][j][rr] = row_dot_any(type, row, c->cols, c->v[i][j])
                               + (bias ? bias[rr] : 0.0f);
        }
    }
}
static int gemv_kb(int n, const int *type, const uint8_t *const *w, const int64_t *rows,
                   const float *const *bias, int K, float *const *y, int64_t cols,
                   const float *const *x, qvec *v256, qvec *v32) {
    if (n < 1 || n > GX_MAX || K < 1 || K > NK_MAX) return -1;
    gk_ctx c;
    int did256 = 0, did32 = 0;
    c.n = n; c.K = K; c.cols = cols; c.first[0] = 0;
    for (int j = 0; j < K; j++) { v256[j].x = x[j]; v32[j].x = x[j]; }
    for (int i = 0; i < n; i++) {
        const int g = elems_any(type[i]);
        if (!g || cols % g) return -1;
        if (type[i] >= 0 && g == 32 && !did32) {
            for (int j = 0; j < K; j++) quantize_for(type[i], x[j], cols, &v32[j]);
            did32 = 1;
        }
        if (type[i] >= 0 && g != 32 && !did256) {
            for (int j = 0; j < K; j++) quantize_for(type[i], x[j], cols, &v256[j]);
            did256 = 1;
        }
        c.type[i] = type[i]; c.w[i] = w[i];
        c.b[i] = bias ? bias[i] : NULL;
        c.rb[i] = row_bytes_any(type[i], cols);
        for (int j = 0; j < K; j++) {
            c.y[i][j] = y[i * K + j];
            c.v[i][j] = g == 32 ? &v32[j] : &v256[j];
        }
        c.first[i + 1] = c.first[i] + rows[i];
    }
    rc_pfor(c.first[n], pf_chunk(c.first[n]), gk_run, &c);
    return 0;
}
static int gemv_k(int n, const int *type, const uint8_t *const *w, const int64_t *rows,
                  int K, float *const *y, int64_t cols, const float *const *x,
                  qvec *v256, qvec *v32) {
    return gemv_kb(n, type, w, rows, NULL, K, y, cols, x, v256, v32);
}
static int gemv_k1(int type, const uint8_t *w, int64_t rows, int K, float *const *y,
                   int64_t cols, const float *const *x, qvec *v256, qvec *v32) {
    return gemv_k(1, &type, &w, &rows, K, y, cols, x, v256, v32);
}
static int gemv_k1b(int type, const uint8_t *w, int64_t rows, const float *bias, int K,
                    float *const *y, int64_t cols, const float *const *x,
                    qvec *v256, qvec *v32);
/* the vocabulary scores of K tokens: each by the sketch when there is one in use */
static int head_mul_k(const rc_model *m, int K, float *const *y, const float *const *x,
                      qvec *v256, qvec *v32) {
    const hsk *s = (const hsk *)m->head;
    if (!s || !s->k || s->off)
        return gemv_k1(m->t_out, m->out, m->n_vocab, K, y, m->n_embd, x, v256, v32);
    int rc = 0;
    for (int j = 0; j < K && !rc; j++)
        rc = head_mul(m->head, m->t_out, m->out, m->n_vocab, m->n_embd, x[j], y[j], &v256[j]);
    return rc;
}
/* y[j] = W x[j] (+ bias) for K inputs, as a pass over several tokens does it.
 * x: [K][cols], y: [K][rows]. For the tests: each y[j] must be rc_gemv_any's. */
RC_API int rc_gemv_k(int type, const uint8_t *w, int64_t rows, int64_t cols, int K,
                     const float *x, const float *bias, float *y) {
    if (K < 1 || K > NK_MAX || !elems_any(type) || cols % elems_any(type)) return -1;
    rc_init();
    qvec a[NK_MAX], b[NK_MAX];
    const float *xin[NK_MAX];
    float *yo[NK_MAX];
    int ok = 1;
    memset(a, 0, sizeof a); memset(b, 0, sizeof b);
    for (int j = 0; j < K; j++) {
        ok = qvec_alloc(&a[j], cols) && ok;
        ok = qvec_alloc(&b[j], cols) && ok;
        xin[j] = x + (size_t)j * cols; yo[j] = y + (size_t)j * rows;
    }
    int rc = ok ? gemv_k1b(type, w, rows, bias, K, yo, cols, xin, a, b) : -2;
    for (int j = 0; j < K; j++) { qvec_free(&a[j]); qvec_free(&b[j]); }
    return rc;
}
static int gemv_k1b(int type, const uint8_t *w, int64_t rows, const float *bias, int K,
                    float *const *y, int64_t cols, const float *const *x,
                    qvec *v256, qvec *v32) {
    return gemv_kb(1, &type, &w, &rows, &bias, K, y, cols, x, v256, v32);
}

/* the router's scores for K inputs, each as router_dots gives it */
typedef struct { const float *w; const float *const *x; float *const *out; int E, K; } rdk_ctx;
static void rdk_run(void *p, int64_t lo, int64_t hi) {
    const rdk_ctx *c = (const rdk_ctx *)p;
    for (int64_t e = lo; e < hi; e++)
        for (int j = 0; j < c->K; j++)
            c->out[j][e] = dotf(c->w + (size_t)e * c->E, c->x[j], c->E);
}

/* NemoChonk's choice of experts from the router's raw scores (probs, which
 * become the sigmoids). sel: scratch [n_expert]. Returns how many. */
static int nemo_route(const rc_model *m, const rc_layer *ly, float *probs, float *sel,
                      int64_t pos, int L, int32_t *ex, float *wts) {
    const int ne = m->n_expert > 0 ? m->n_expert : 1;
    int kk = m->n_used > 64 ? 64 : m->n_used;
    if (kk > ne) kk = ne;
    for (int e = 0; e < ne; e++) {
        float lg = probs[e];
        if (g_rt_noise > 0.0f) lg += rt_score(pos, L, e);
        probs[e] = 1.0f / (1.0f + expf(-lg));
        sel[e] = (m->bias_logit ? lg : probs[e]) + (ly->probs_b ? ly->probs_b[e] : 0.0f);
    }
    for (int j = 0; j < kk; j++) {
        int best = 0;
        for (int e = 1; e < ne; e++) if (sel[e] > sel[best]) best = e;
        ex[j] = best; wts[j] = probs[best];
        sel[best] = -INFINITY;
    }
    if (m->moe_norm) {
        float t2 = 0.0f;
        for (int j = 0; j < kk; j++) t2 += wts[j];
        if (t2 < 6.103515625e-5f) t2 = 6.103515625e-5f;
        for (int j = 0; j < kk; j++) wts[j] /= t2;
    }
    if (m->w_scale != 0.0f)
        for (int j = 0; j < kk; j++) wts[j] *= m->w_scale;
    return kk;
}

/* the chosen experts on one token's narrow input, from memory or the cache */
static int nemo_experts(const rc_model *m, const rc_layer *ly, nx_ctx *nx, const float *lat,
                        const int32_t *ex, const float *wts, int kk, float *lo) {
    const int ne = m->n_expert > 0 ? m->n_expert : 1, Lat = m->lat > 0 ? m->lat : 1;
    const uint8_t *eu = ly->u, *ed = ly->d;
    int32_t sx[64];
    const int32_t *eex = ex;
    int ene = ne, rc;
    double t0_ = rc_now();
    if (ly->xc) {
        rc_xc *xc = (rc_xc *)ly->xc;
        rc = xc_get(xc, ex, kk, sx);
        if (rc) return rc;
        eu = xc->arena[1]; ed = xc->arena[2];
        eex = sx; ene = xc->slots;
        g_pf_skip = 1;
    }
    NPROF(11, 2);
    if ((g_nemo_opt & 1) && nx->h && nx_can(ly->tu, ly->td, m->n_ff, Lat))
        rc = nemo_moe(nx, ly->tu, eu, ly->td, ed, ene, m->n_ff, Lat, lat,
                      eex, wts, kk, m->relu_clamp, lo);
    else
        rc = moe_any_per(ly->tu, eu, ly->tu, eu, ly->td, ed, NULL, NULL, NULL,
                         ene, m->n_ff, Lat, lat, 1, eex, wts, kk, 3, lo, m->n_ff);
    g_pf_skip = 0;
    NPROF(12, 4);
    return rc;
}

typedef struct {
    float *R, *x, *routed, *ao, *tmp, *q, *att, *k, *v, *fu, *fa, *probs, *lat, *lo, *wk;
    float ba[256 * 8], al[256], wts[64];
    int32_t ex[64];
    int kk;
} nk_tok;

/* K tokens through the whole model in one pass: the token at `pos` and the
 * K - 1 guessed to follow it. Layer by layer, and within a layer token by
 * token in order, so that each token finds what the ones before it wrote
 * there (the delta-net state, the convolution's history, keys and values):
 * every number is the one K calls of nemo_decode would give.
 *
 * Taking a guess back. Keys and values are stored by position, so a wrong
 * guess's are simply written over later. The running state is not: token j
 * reads state set j - 1 and writes set j (token 0 works in place on set 0,
 * the layer's own), so afterwards set j holds the state as of token j, for
 * every j, and the caller makes the set of the last token it keeps the
 * model's own by exchanging pointers. Sset / Cset: K pointers each, to the
 * whole state arrays (the heads' matrices, the convolution histories) laid
 * out as set 0 is; Sset[0] / Cset[0] must be the arrays the layers point
 * into. With K = 1 they may be NULL.
 * h0: [K][n_embd]. logits: [K][n_vocab] or NULL. hout: [K][n_embd] or NULL,
 * what the vocabulary matrix is given. used: experts run, all tokens. */
RC_API int rc_nemo_decode_k(const rc_model *m, int K, const float *h0, int64_t pos,
                            float *logits, float *hout, float *const *Sset,
                            float *const *Cset, int32_t *used) {
    const int E = m->n_embd, H = m->hc, hd = m->hd, nh = m->n_head, nkv = m->n_kv;
    const int A = nh * hd, KV = nkv * hd, Lat = m->lat > 0 ? m->lat : 1;
    const int ne = m->n_expert > 0 ? m->n_expert : 1;
    const int hg = m->nk, ds = m->d_state, dv = m->dv, r = m->n_rep;
    const int val = hg * dv, cd = hg * (ds + r * (ds + dv));
    if (!m->nemo || K < 1 || K > NK_MAX) return -1;
    if (H < 1 || H > 8 || hg < 0 || hg > 256 || r < 1 || r > 8 || ds < 0 || dv < 0 ||
        m->d_conv < 2 || nkv < 1 || !m->head_read) return -1;
    int F = m->n_ff > m->n_ff_sh ? m->n_ff : m->n_ff_sh;
    if (m->n_ff_max > F) F = m->n_ff_max;
    if (F <= 0) F = 32;
    int big = E > A ? E : A;
    if (F > big) big = F;
    if (val > big) big = val;
    if (Lat > big) big = Lat;
    const float *S0 = NULL, *C0 = NULL;
    for (int L = 0; L < m->n_layer; L++)
        if (m->layers[L].kind == 3) {
            if (K > 1 && (!Sset || !Cset)) return -1;
            if (K > 1 && !S0) { S0 = Sset[0]; C0 = Cset[0]; }
        }
    rc_init();
    g_relu_clamp = m->relu_clamp;
    const size_t HE = (size_t)H * E;
    const size_t per = HE + (size_t)E * 4 + (size_t)A * 2 + (size_t)KV * 2 + (size_t)F * 2
                     + (size_t)ne + 8 + (size_t)Lat * 2 + 16 + (size_t)cd * 2 + (size_t)val * 2 + 64;
    float *buf = (float *)_mm_malloc(sizeof(float) * (per * K + HE + (size_t)ne + 16 + (size_t)E), 32);
    nk_tok *tk = (nk_tok *)malloc(sizeof(nk_tok) * (size_t)K);
    qvec qv[NK_MAX], qv2[NK_MAX];
    nx_ctx nx;
    int kmax = m->n_used > 64 ? 64 : m->n_used;
    if (kmax > ne) kmax = ne;
    if (kmax < 1) kmax = 1;
    const int has_exp = m->n_expert > 0 && m->n_ff > 0;
    int ok = buf != NULL && tk != NULL;
    memset(qv, 0, sizeof qv); memset(qv2, 0, sizeof qv2);
    for (int j = 0; j < K; j++) {
        ok = qvec_alloc(&qv[j], big) && ok;
        ok = qvec_alloc(&qv2[j], big) && ok;
    }
    if (has_exp) ok = nx_alloc(&nx, Lat, m->n_ff, kmax) && ok;
    else memset(&nx, 0, sizeof nx);
    int n_run = 0, rc = ok ? 0 : -2;
    float *Rt = NULL, *sel = NULL, *xs = NULL;
    if (ok) {
        float *p = buf;
        for (int j = 0; j < K; j++) {
            nk_tok *t = &tk[j];
            t->R = p; p += HE;
            t->x = p; p += E; t->routed = p; p += E; t->ao = p; p += E; t->tmp = p; p += E;
            t->q = p; p += A; t->att = p; p += A; t->k = p; p += KV; t->v = p; p += KV;
            t->fu = p; p += F; t->fa = p; p += F; t->probs = p; p += ne + 8;
            t->lat = p; p += Lat; t->lo = p; p += Lat + 16;
            t->wk = p; p += (size_t)cd * 2 + (size_t)val * 2 + 64;
            t->kk = 0;
            for (int s = 0; s < H; s++)
                memcpy(t->R + (size_t)s * E, h0 + (size_t)j * E, sizeof(float) * (size_t)E);
        }
        Rt = p; p += HE; sel = p; p += ne + 16; xs = p;
    }
    const float *xin[NK_MAX];
    float *yv[GX_MAX * NK_MAX];
    double t0_ = rc_now();
    for (int L = 0; L < m->n_layer && rc == 0; L++) {
        const rc_layer *ly = &m->layers[L];
        for (int pass = 0; pass < 2; pass++) {     /* experts read ahead from the drive */
            const int d = pass ? 1 : g_look_depth;
            const int kn0 = pass ? g_look_near : g_look_k;
            if (d < 1 || kn0 < 1 || (pass && g_look_depth == 1) || L + d >= m->n_layer) continue;
            const rc_layer *fwd = &m->layers[L + d];
            if (fwd->xc && fwd->router) {
                int32_t named[64];
                const int kn = kn0 > ne ? ne : kn0;
                for (int j = 0; j < K; j++) {
                    look_ahead(m, fwd, tk[j].R, xs, sel, kn, named, pos + j, L, NULL, &qv[0]);
                    xc_read_ahead((rc_xc *)fwd->xc, named, kn, 0);
                }
            }
        }
        NPROF(0, 3);
        for (int j = 0; j < K; j++) {
            nemo_read(m, tk[j].R, ly->ha_read, ly->attn_norm, tk[j].x);
            if (ly->router) nemo_read(m, tk[j].R, ly->hm_read, ly->pre_exp_norm, tk[j].routed);
            xin[j] = tk[j].x;
        }
        NPROF(1, 6);
        if (ly->kind == 3) {
            const int QD = hg * ds, KD = QD * r, VD = hg * dv * r;
            const int ty[6] = { ly->tq, ly->tk, ly->tv, ly->tz, ly->tba, ly->tal };
            const uint8_t *const ws[6] = { ly->q, ly->k, ly->v, ly->z, ly->ba, ly->al };
            const int64_t rows[6] = { QD, KD, VD, val, (int64_t)hg * r, hg };
            for (int j = 0; j < K; j++) {
                float *qkv = tk[j].wk, *z = qkv + (size_t)cd * 2;
                yv[0 * K + j] = qkv; yv[1 * K + j] = qkv + QD; yv[2 * K + j] = qkv + QD + KD;
                yv[3 * K + j] = z; yv[4 * K + j] = tk[j].ba; yv[5 * K + j] = tk[j].al;
            }
            rc = gemv_k(6, ty, ws, rows, K, yv, E, xin, qv, qv2);
            if (rc) break;
            NPROF(3, 1);
            const size_t offS = S0 ? (size_t)(ly->S - S0) : 0, offC = C0 ? (size_t)(ly->conv_state - C0) : 0;
            for (int j = 0; j < K; j++) {
                if (j == 0)
                    nemo_delta_mid(m, ly, tk[j].wk, tk[j].ba, tk[j].al, NULL, NULL, NULL, NULL);
                else
                    nemo_delta_mid(m, ly, tk[j].wk, tk[j].ba, tk[j].al,
                                   Cset[j - 1] + offC, Cset[j] + offC,
                                   Sset[j - 1] + offS, Sset[j] + offS);
                xin[j] = tk[j].wk + (size_t)cd * 2 + val;
                yv[j] = tk[j].ao;
            }
            t0_ = rc_now();
            rc = gemv_k1(ly->to, ly->o, E, K, yv, val, xin, qv, qv2);
            if (rc) break;
            NPROF(6, 1);
        } else {
            const int ty[3] = { ly->tq, ly->tk, ly->tv };
            const uint8_t *const ws[3] = { ly->q, ly->k, ly->v };
            const int64_t rows[3] = { A, KV, KV };
            for (int j = 0; j < K; j++) {
                yv[0 * K + j] = tk[j].q; yv[1 * K + j] = tk[j].k; yv[2 * K + j] = tk[j].v;
            }
            rc = gemv_k(3, ty, ws, rows, K, yv, E, xin, qv, qv2);
            if (rc) break;
            NPROF(7, 1);
            for (int j = 0; j < K && rc == 0; j++) {
                const int64_t pj = pos + j;
                rc_quant_rows(tk[j].k, nkv, hd, ly->kq + pj * nkv * hd, ly->ks + pj * nkv);
                rc_quant_rows(tk[j].v, nkv, hd, ly->vq + pj * nkv * hd, ly->vs + pj * nkv);
                rc = attn_impl(tk[j].q, ly->kq, ly->ks, ly->vq, ly->vs, pj, 1, nh, nkv, hd,
                               1.0f / sqrtf((float)hd), 0, NULL, tk[j].att);
                xin[j] = tk[j].att; yv[j] = tk[j].ao;
            }
            if (!rc) rc = gemv_k1(ly->to, ly->o, E, K, yv, A, xin, qv, qv2);
            if (rc) break;
            NPROF(8, 1);
        }
        for (int j = 0; j < K; j++)
            nemo_write(m, tk[j].R, ly->ha_mix, ly->ha_write, tk[j].ao, Rt);
        NPROF(2, 1);
        if (!ly->ffn_norm) continue;               /* a layer with attention only */
        for (int j = 0; j < K; j++) {
            nemo_read(m, tk[j].R, ly->hf_read, ly->ffn_norm, tk[j].x);
            xin[j] = tk[j].x;
        }
        NPROF(1, 6);
        if (!ly->router) {
            const int nf = ly->n_ff_l;
            for (int j = 0; j < K; j++) yv[j] = tk[j].fu;
            rc = gemv_k1(ly->tu, ly->u, nf, K, yv, E, xin, qv, qv2);
            if (rc) break;
            for (int j = 0; j < K; j++) {
                for (int i = 0; i < nf; i++) tk[j].fa[i] = relu_sq(tk[j].fu[i], m->relu_clamp);
                xin[j] = tk[j].fa; yv[j] = tk[j].tmp;
            }
            rc = gemv_k1(ly->td, ly->d, E, K, yv, nf, xin, qv, qv2);
            if (rc) break;
            NPROF(15, 4);
        } else {
            const float *rin[NK_MAX];
            float *rout[NK_MAX];
            for (int j = 0; j < K; j++) { rin[j] = tk[j].routed; rout[j] = tk[j].probs; }
            rdk_ctx rk = { ly->router, rin, rout, E, K };
            rc_pfor(ne, (int64_t)ne * E >= 65536 ? 8 : ne, rdk_run, &rk);
            for (int j = 0; j < K; j++) {
                tk[j].kk = nemo_route(m, ly, tk[j].probs, sel, pos + j, L, tk[j].ex, tk[j].wts);
                n_run += tk[j].kk;
                yv[j] = tk[j].lat;
            }
            NPROF(9, 0);
            rc = gemv_k1(ly->tld, ly->ld, Lat, K, yv, E, rin, qv, qv2);
            if (rc) break;
            NPROF(10, 0);
            /* the experts a token at a time: two tokens rarely pick the same
             * ones, and one that both pick is still in the cache from the
             * first when the second comes to it */
            for (int j = 0; j < K && rc == 0; j++) {
                rc = nemo_experts(m, ly, &nx, tk[j].lat, tk[j].ex, tk[j].wts, tk[j].kk, tk[j].lo);
                if (rc) break;
                rms_norm(tk[j].lo, ly->routed_norm, Lat, m->eps, tk[j].lo);
                rin[j] = tk[j].lo; yv[j] = tk[j].tmp;
            }
            if (rc) break;
            t0_ = rc_now();
            rc = gemv_k1(ly->tlu, ly->lu, E, K, yv, Lat, rin, qv, qv2);
            if (rc) break;
            NPROF(13, 7);
            const int fs = m->n_ff_sh;             /* the shared expert, on the feed-forward's own input */
            for (int j = 0; j < K; j++) yv[j] = tk[j].fu;
            rc = gemv_k1(ly->tsu, ly->su, fs, K, yv, E, xin, qv, qv2);
            if (rc) break;
            for (int j = 0; j < K; j++) {
                for (int i = 0; i < fs; i++) tk[j].fa[i] = relu_sq(tk[j].fu[i], m->relu_clamp);
                xin[j] = tk[j].fa; yv[j] = tk[j].ao;
            }
            rc = gemv_k1(ly->tsd, ly->sd, E, K, yv, fs, xin, qv, qv2);
            if (rc) break;
            for (int j = 0; j < K; j++)
                for (int i = 0; i < E; i++) tk[j].tmp[i] += tk[j].ao[i];
            NPROF(14, 7);
        }
        for (int j = 0; j < K; j++)
            nemo_write(m, tk[j].R, ly->hf_mix, ly->hf_write, tk[j].tmp, Rt);
        NPROF(2, 7);
    }
    if (rc == 0 && (logits || hout)) {
        for (int j = 0; j < K; j++) {
            nemo_read(m, tk[j].R, m->head_read, m->out_norm, tk[j].x);
            if (hout) memcpy(hout + (size_t)j * E, tk[j].x, sizeof(float) * (size_t)E);
            xin[j] = tk[j].x;
            if (logits) yv[j] = logits + (size_t)j * (size_t)m->n_vocab;
        }
        if (logits) rc = head_mul_k(m, K, yv, xin, qv, qv2);
        NPROF(16, 5);
    }
    if (used) *used = n_run;
    _mm_free(buf); free(tk);
    for (int j = 0; j < K; j++) { qvec_free(&qv[j]); qvec_free(&qv2[j]); }
    nx_free(&nx);
    return rc;
}

/* NemoChonk's draft head: one extra block that guesses the token after
 * next. m: a model of one layer, the draft block (attention with a cache of
 * its own, experts), with the vocabulary matrix to score with.
 *   x   = eh . [norm(e) ; norm(h)]      e: the embedding of the token just
 *                                       chosen, h: what the vocabulary matrix
 *                                       was given at the token before it
 *   res = x + attention(norm(x))
 *   out = norm(res + experts(norm(res), routed = norm(x)))
 * and the scores are the vocabulary matrix times out. The block keeps keys
 * and values of its own for every position, so it is run on each token as
 * the model goes: with hout and logits both NULL it stops once this
 * position's key and value are stored. first: the earliest position its
 * cache holds. To guess further ahead, out goes back in as h with the
 * embedding of the token just guessed. */
RC_API int rc_nemo_draft(const rc_model *m, const float *e, const float *h, int64_t pos,
                         int64_t first, float *hout, float *logits, int32_t *used) {
    const rc_layer *ly = &m->layers[0];
    const int E = m->n_embd, hd = m->hd, nh = m->n_head, nkv = m->n_kv;
    const int A = nh * hd, KV = nkv * hd, Lat = m->lat > 0 ? m->lat : 1;
    const int ne = m->n_expert > 0 ? m->n_expert : 1;
    if (!ly->eh || !ly->enorm || !ly->hnorm || !ly->shnorm || !ly->router || !ly->ffn_norm ||
        nkv < 1 || first < 0 || first > pos) return -1;
    int F = m->n_ff > m->n_ff_sh ? m->n_ff : m->n_ff_sh;
    if (F <= 0) F = 32;
    int big = 2 * E > A ? 2 * E : A;
    if (F > big) big = F;
    if (Lat > big) big = Lat;
    rc_init();
    g_relu_clamp = m->relu_clamp;
    float *buf = (float *)_mm_malloc(sizeof(float) * ((size_t)E * 8 + (size_t)A * 2 + (size_t)KV * 2
        + (size_t)F * 2 + (size_t)ne * 2 + (size_t)Lat * 2 + 128), 32);
    qvec qv, qv2;
    nx_ctx nx;
    int kmax = m->n_used > 64 ? 64 : m->n_used;
    if (kmax > ne) kmax = ne;
    if (kmax < 1) kmax = 1;
    int ok = qvec_alloc(&qv, big);
    ok = qvec_alloc(&qv2, big) && ok;
    ok = nx_alloc(&nx, Lat, m->n_ff, kmax) && ok;
    if (!buf || !ok) { _mm_free(buf); qvec_free(&qv); qvec_free(&qv2); nx_free(&nx); return -2; }
    float *cat = buf, *x = cat + 2 * E, *cur = x + E, *routed = cur + E, *ao = routed + E;
    float *res = ao + E, *tmp = res + E, *q = tmp + E, *att = q + A, *k = att + A, *v = k + KV;
    float *fu = v + KV, *fa = fu + F, *probs = fa + F, *sel = probs + ne + 8;
    float *lat = sel + ne + 8, *lo = lat + Lat + 16;
    float wts[64];
    int32_t ex[64];
    int rc, kk = 0;
    rms_norm(e, ly->enorm, E, m->eps, cat);
    rms_norm(h, ly->hnorm, E, m->eps, cat + E);
    rc = gemv_any(ly->teh, ly->eh, E, 2 * E, cat, NULL, x, &qv);
    if (rc) goto done;
    rms_norm(x, ly->attn_norm, E, m->eps, cur);
    {
        const int ty[3] = { ly->tk, ly->tv, ly->tq };
        const uint8_t *const ws[3] = { ly->k, ly->v, ly->q };
        const int64_t rows[3] = { KV, KV, A };
        float *const ys[3] = { k, v, q };
        rc = gemv_multi(hout || logits ? 3 : 2, ty, ws, rows, ys, E, cur, &qv, &qv2);
    }
    if (rc) goto done;
    rc_quant_rows(k, nkv, hd, ly->kq + pos * nkv * hd, ly->ks + pos * nkv);
    rc_quant_rows(v, nkv, hd, ly->vq + pos * nkv * hd, ly->vs + pos * nkv);
    if (!hout && !logits) goto done;
    rc = attn_impl(q, ly->kq + first * nkv * hd, ly->ks + first * nkv,
                   ly->vq + first * nkv * hd, ly->vs + first * nkv, pos - first, 1,
                   nh, nkv, hd, 1.0f / sqrtf((float)hd), 0, NULL, att);
    if (!rc) rc = gemv_any(ly->to, ly->o, E, A, att, NULL, ao, &qv);
    if (rc) goto done;
    for (int j = 0; j < E; j++) res[j] = x[j] + ao[j];
    rms_norm(res, ly->ffn_norm, E, m->eps, cur);
    if (ly->pre_exp_norm) rms_norm(x, ly->pre_exp_norm, E, m->eps, routed);
    else memcpy(routed, cur, sizeof(float) * (size_t)E);
    router_dots(ly->router, routed, ne, E, probs);
    kk = nemo_route(m, ly, probs, sel, pos, 0, ex, wts);
    rc = gemv_any(ly->tld, ly->ld, Lat, E, routed, NULL, lat, &qv);
    if (!rc) rc = nemo_experts(m, ly, &nx, lat, ex, wts, kk, lo);
    if (rc) goto done;
    rms_norm(lo, ly->routed_norm, Lat, m->eps, lo);
    rc = gemv_any(ly->tlu, ly->lu, E, Lat, lo, NULL, tmp, &qv);
    if (!rc) rc = gemv_any(ly->tsu, ly->su, m->n_ff_sh, E, cur, NULL, fu, &qv);
    if (rc) goto done;
    for (int j = 0; j < m->n_ff_sh; j++) fa[j] = relu_sq(fu[j], m->relu_clamp);
    rc = gemv_any(ly->tsd, ly->sd, E, m->n_ff_sh, fa, NULL, ao, &qv);
    if (rc) goto done;
    for (int j = 0; j < E; j++) res[j] += tmp[j] + ao[j];
    rms_norm(res, ly->shnorm, E, m->eps, cur);
    if (hout) memcpy(hout, cur, sizeof(float) * (size_t)E);
    if (logits) rc = mat_mul(m->t_out, m->out, m->n_vocab, E, cur, logits, &qv);
done:
    if (used) *used = kk;
    _mm_free(buf); qvec_free(&qv); qvec_free(&qv2); nx_free(&nx);
    return rc;
}

/* Which experts a token uses and how much of each, from the router's raw
 * scores (probs [n_expert], used up). Every way of choosing the models have:
 * see rc_decode_any. Returns how many. */
static int route_any(const rc_model *m, const rc_layer *ly, float *probs, int64_t pos, int L,
                     int32_t *ex, float *wts) {
    const int ne = m->n_expert > 0 ? m->n_expert : 1;
    int kk = m->n_used > 64 ? 64 : m->n_used;
    if (kk > ne) kk = ne;
    float mx = -INFINITY, sum = 0.0f;
    for (int e = 0; e < ne; e++) {
        probs[e] = probs[e]
                 + (ly->b_router ? ly->b_router[e] : 0.0f);
        if (g_rt_noise > 0.0f) probs[e] += rt_score(pos, L, e);
        if (probs[e] > mx) mx = probs[e];
    }
    if (m->gating == 0) {         /* probabilities first, then choose */
        for (int e = 0; e < ne; e++) { probs[e] = expf(probs[e] - mx); sum += probs[e]; }
        for (int e = 0; e < ne; e++) probs[e] /= sum;
    }
    if (m->gating == 2) {
        /* each expert scored on its own (sigmoid); a per-expert bias
         * joins in for choosing, but the weight is the bare score */
        for (int e = 0; e < ne; e++) probs[e] = 1.0f / (1.0f + expf(-probs[e]));
        if (m->n_group > 1 && m->n_group <= 64 && m->topk_group > 0 &&
            m->topk_group < m->n_group && ne % m->n_group == 0) {
            /* DeepSeek V3: a group's worth is its two best experts;
             * only the best groups may supply experts at all */
            const int ng = m->n_group, per = ne / ng;
            float gs[64];
            for (int g = 0; g < ng; g++) {
                float a = -INFINITY, b = -INFINITY;
                for (int e = g * per; e < (g + 1) * per; e++) {
                    const float sv = probs[e] + (ly->probs_b ? ly->probs_b[e] : 0.0f);
                    if (sv > a) { b = a; a = sv; } else if (sv > b) b = sv;
                }
                gs[g] = per > 1 ? a + b : a;
            }
            for (int j = 0; j < m->topk_group; j++) {
                int best = 0;
                for (int g = 1; g < ng; g++) if (gs[g] > gs[best]) best = g;
                gs[best] = -INFINITY;            /* kept */
            }
            for (int g = 0; g < ng; g++)
                if (gs[g] != -INFINITY)
                    for (int e = g * per; e < (g + 1) * per; e++) probs[e] = -1.0f;
        }
        for (int j = 0; j < kk; j++) {
            int best = -1;
            float bv = -INFINITY;
            for (int e = 0; e < ne; e++) {
                if (probs[e] < 0.0f) continue;          /* taken */
                const float sv = probs[e] + (ly->probs_b ? ly->probs_b[e] : 0.0f);
                if (sv > bv) { bv = sv; best = e; }
            }
            ex[j] = best; wts[j] = probs[best];
            probs[best] = -1.0f;
        }
    } else
    for (int j = 0; j < kk; j++) {
        int best = 0;
        for (int e = 1; e < ne; e++) if (probs[e] > probs[best]) best = e;
        ex[j] = best; wts[j] = probs[best];
        probs[best] = -INFINITY;
    }
    if (m->gating == 3) {         /* Llama 4: each chosen expert's own sigmoid */
        for (int j = 0; j < kk; j++) wts[j] = 1.0f / (1.0f + expf(-wts[j]));
    } else
    if (m->gating == 1) {         /* choose by logit, then weigh the chosen */
        float t2 = 0.0f;
        for (int j = 0; j < kk; j++) { wts[j] = expf(wts[j] - wts[0]); t2 += wts[j]; }
        for (int j = 0; j < kk; j++) wts[j] /= t2;
    } else {
        float tot = 0.0f;
        for (int j = 0; j < kk; j++) tot += wts[j];
        if (m->min_w > 0.0f && tot > 0.0f) {
            int keep = kk;
            while (keep > 1 && wts[keep - 1] / tot < m->min_w) keep--;
            kk = keep;
        }
        if (m->moe_norm) {
            float t2 = 0.0f;
            for (int j = 0; j < kk; j++) t2 += wts[j];
            for (int j = 0; j < kk; j++) wts[j] /= t2;
        }
        if (m->w_scale != 0.0f)
            for (int j = 0; j < kk; j++) wts[j] *= m->w_scale;
    }
    return kk;
}

/* The chosen experts on one token's input x, from memory or from the cache
 * of experts read from the drive. out: [n_embd]. t0p: profiling, or NULL. */
static int experts_any(const rc_model *m, const rc_layer *ly, const float *x,
                       const int32_t *ex, const float *wts, int kk, float *tmp, double *t0p) {
    const int E = m->n_embd, ne = m->n_expert > 0 ? m->n_expert : 1;
    int rc = 0;
    const int plain = m->act == 0 && !ly->bg && !ly->bu && !ly->bd &&
        rc_block_elems(ly->tg) == 256 && rc_block_elems(ly->tu) == 256 &&
        rc_block_elems(ly->td) == 256 && E % 256 == 0 && m->n_ff % 256 == 0;
    const uint8_t *eg = ly->g, *eu = ly->u, *ed = ly->d;
    int32_t sx[64];
    const int32_t *eex = ex;
    int ene = ne;
    /* per-expert biases are indexed by expert, so a model that has
     * them (gpt-oss) is never given a cache */
    if (ly->xc) {
        rc_xc *xc = (rc_xc *)ly->xc;
        rc = xc_get(xc, ex, kk, sx);
        if (rc) return rc;
        eg = xc->arena[0]; eu = xc->arena[1]; ed = xc->arena[2];
        eex = sx; ene = xc->slots;
        g_pf_skip = 1;
    }
    if (t0p) { double t_ = rc_now(); g_prof[2] += t_ - *t0p; *t0p = t_; }
    const int64_t per = ly->fused ? 2 * (int64_t)m->n_ff : m->n_ff;
    g_glu_lim = ly->lim_exp;
    if (m->w_in) {
        /* weight first, expert after: one expert at a time, each on
         * its own scaled copy of the input */
        float *xs = (float *)_mm_malloc(sizeof(float) * (size_t)E * 2, 32);
        const float one = 1.0f;
        if (!xs) return -2;
        memset(tmp, 0, sizeof(float) * (size_t)E);
        for (int j = 0; j < kk && !rc; j++) {
            for (int i = 0; i < E; i++) xs[i] = x[i] * wts[j];
            rc = moe_any_per(ly->tg, eg, ly->tu, eu, ly->td, ed,
                             ly->bg, ly->bu, ly->bd, ene, m->n_ff, E,
                             xs, 1, eex + j, &one, 1, m->act, xs + E, per);
            for (int i = 0; i < E; i++) tmp[i] += xs[E + i];
        }
        _mm_free(xs);
    } else if (plain && !ly->fused) {
        g_moe_ids = ly->xc ? ex : NULL;
        rc = rc_moe(ly->tg, eg, ly->tu, eu, ly->td, ed, ene, m->n_ff, E,
                    x, 1, eex, wts, kk, tmp);
        g_moe_ids = NULL;
    }
    else
        rc = moe_any_per(ly->tg, eg, ly->tu, eu, ly->td, ed,
                         ly->bg, ly->bu, ly->bd, ene, m->n_ff, E,
                         x, 1, eex, wts, kk, m->act, tmp, per);
    g_glu_lim = 0.0f;
    g_pf_skip = 0;
    return rc;
}

/* what attention put out times the sigmoid of its gate: a gate for every
 * value, or one for each head */
static void gate_att(const rc_layer *ly, float *att, const float *g, int nh, int hd) {
    if (!ly->ag_heads) {
        for (int i = 0; i < nh * hd; i++) att[i] *= 1.0f / (1.0f + fexpf(-g[i]));
        return;
    }
    for (int h = 0; h < nh; h++) {
        const float s = 1.0f / (1.0f + fexpf(-g[h]));
        for (int i = 0; i < hd; i++) att[(size_t)h * hd + i] *= s;
    }
}

RC_API int rc_decode_any(const rc_model *m, float *h, int64_t pos, float *logits,
                         int32_t *used) {
    if (m->nemo) return nemo_decode(m, h, pos, logits, used);
    const int E = m->n_embd, hd = m->hd, nh = m->n_head, nkv = m->n_kv;
    const int A = nh * hd, KV = nkv * hd;
    int F = m->n_ff > m->n_ff_sh ? m->n_ff : m->n_ff_sh;
    if (m->n_ff_max > F) F = m->n_ff_max;
    if (F <= 0) F = 32;
    /* latent attention: scratch for one layer, see mla_layer */
    const int mD = m->kv_rank + (m->n_rot > 0 ? m->n_rot : 0);
    const size_t mla = m->q_rank > 0
        ? (size_t)m->q_rank + (size_t)nh * m->hk_mla + mD + (size_t)nh * mD
          + (size_t)nh * m->kv_rank + (size_t)nh * m->hv_mla + 64 : 0;
    const int ne = m->n_expert > 0 ? m->n_expert : 1;
    const int nrot = m->n_rot > 0 ? m->n_rot : hd;
    const int QW = m->q_gate ? 2 * A : A;            /* q carries a gate half */
    const int val = m->nv * m->d_state, cd = 2 * m->nk * m->d_state + val;
    rc_init();
    int big = E > A ? E : A;
    if (F > big) big = F;
    if (val > big) big = val;
    if (m->q_rank > big) big = m->q_rank;
    if (nh * m->hv_mla > big) big = nh * m->hv_mla;
    if (m->kv_rank > big) big = m->kv_rank;
    /* Qwen4: h is [streams][n_embd] */
    const int HC = m->hc;
    float *hcw = NULL, inj[64];
    if (HC) {
        if (HC > 64 || m->hc_rank < 1) return -1;
        if (HC * E > big) big = HC * E;
        if (m->hc_rank > big) big = m->hc_rank;
        if (m->ple_dim > big) big = m->ple_dim;
        hcw = (float *)_mm_malloc(sizeof(float) * ((size_t)HC * E * 3 + (size_t)E * 2
                                                   + (size_t)m->hc_rank + HC + 64), 32);
        if (!hcw) return -2;
    }
    float *x = (float *)_mm_malloc(sizeof(float) * ((size_t)(E * 3 + QW + A * 2 + KV * 2 + F * 3 + ne + cd * 2 + val * 2 + 256) + mla), 32);
    qvec qv;
    int ok = qvec_alloc(&qv, big);
    if (!x || !ok) { _mm_free(x); _mm_free(hcw); qvec_free(&qv); return -2; }
    float *tmp = x + E, *ao = tmp + E, *q = ao + E, *att = q + QW;
    float *k = att + A, *v = k + KV;
    float *fg = v + KV, *fu = fg + F, *fa = fu + F;
    float *probs = fa + F;
    float *wk = probs + ne + 8;                      /* delta-net scratch */
    float *mwk = wk + cd * 2 + val * 2 + 64;         /* latent-attention scratch */
    float wts[64];
    int32_t ex[64];
    int n_run = 0, rc = 0;
    const float rsc = m->resid_scale != 0.0f ? m->resid_scale : 1.0f;
    const float *c = m->cos + pos * (nrot / 2), *s = m->sin + pos * (nrot / 2);
    int32_t (*guess)[LOOK_MAX + 1][LOOK_K * 2] = NULL;   /* [layer][depth][2k] */
    if (g_look_stats)
        guess = calloc((size_t)m->n_layer, sizeof *guess);

    double t0_ = rc_now();
    for (int L = g_bl_on ? g_bl_L : 0;
         L < (g_bl_on ? g_bl_L + 1 : m->n_layer) && rc == 0; L++) {
        const rc_layer *ly = &m->layers[L];
        /* this layer's own numbers of heads and rotated dimensions */
        const int nh = ly->n_head_l > 0 ? ly->n_head_l : m->n_head;
        const int nrot = ly->n_rot_l > 0 ? ly->n_rot_l : (m->n_rot > 0 ? m->n_rot : hd);
        const int A = nh * hd, QW = m->q_gate ? 2 * A : A;
        if (g_bl_on && g_bl_part == 2) goto ffn;
        if (!g_bl_on && g_look_depth > 0 && L + g_look_depth < m->n_layer) {
            const rc_layer *fwd = &m->layers[L + g_look_depth];
            if (fwd->xc && fwd->router) {
                int32_t named[64];
                const int kn = g_look_k > ne ? ne : g_look_k;
                look_ahead(m, fwd, h, x, probs, kn, named, pos, L, hcw, &qv);
                xc_read_ahead((rc_xc *)fwd->xc, named, kn, 0);
            }
        }
        if (!g_bl_on && g_look_near > 0 && g_look_depth != 1 && L + 1 < m->n_layer) {
            /* a second, surer guess one layer before it is needed: it finds
             * most of what the far guess got wrong */
            const rc_layer *fwd = &m->layers[L + 1];
            if (fwd->xc && fwd->router) {
                int32_t named[64];
                const int kn = g_look_near > ne ? ne : g_look_near;
                look_ahead(m, fwd, h, x, probs, kn, named, pos, L, hcw, &qv);
                xc_read_ahead((rc_xc *)fwd->xc, named, kn, 0);
            }
        }
        if (guess) {
            const int k2 = (m->n_used > LOOK_K ? LOOK_K : m->n_used) * 2;
            for (int d = 0; d <= LOOK_MAX && L + d < m->n_layer; d++)
                if (m->layers[L + d].router)
                    look_ahead(m, &m->layers[L + d], h, x, probs,
                               k2 > ne ? ne : k2, guess[L + d][d], pos, L, hcw, &qv);
        }
        PROF(3);
        if (HC) {
            if (ly->pk && m->ple_emb) rc = ple_apply(m, ly, h, hcw, &qv);
            if (!rc) rc = hc_mix(m, h, ly->han, ly->thad, ly->had, m->hc_rank + HC,
                                 ly->thau, ly->hau, hcw, x, inj, &qv);
            if (rc) break;
        } else
        rms_norm(h, ly->attn_norm, E, m->eps, x);
        PROF(6);
        const float *lc = ly->cos ? ly->cos + pos * (nrot / 2) : c;
        const float *ls = ly->sin ? ly->sin + pos * (nrot / 2) : s;
        if (ly->kind == 1) {
            rc = delta_layer(m, ly, x, ao, wk, &qv);
            if (rc) break;
            if (HC) hc_add(m, h, ao, inj); else
            for (int j = 0; j < E; j++) h[j] += rsc * ao[j];
            goto ffn;
        }
        if (ly->kind == 2) {
            rc = mla_layer(m, ly, x, pos, c, s, ao, mwk, &qv);
            if (rc) break;
            for (int j = 0; j < E; j++) h[j] += rsc * ao[j];
            goto ffn;
        }
        rc = gemv_any(ly->tq, ly->q, QW, E, x, ly->bq, q, &qv);
        if (m->q_gate) {                 /* per head: [q | gate] -> q packed, gate kept */
            for (int i = 0; i < nh; i++) {
                memcpy(wk + i * hd, q + (size_t)i * 2 * hd + hd, sizeof(float) * hd);
                memmove(q + i * hd, q + (size_t)i * 2 * hd, sizeof(float) * hd);
            }
        }
        if (!rc) rc = gemv_any(ly->tk, ly->k, KV, E, x, ly->bk, k, &qv);
        if (!rc) rc = gemv_any(ly->tv, ly->v, KV, E, x, ly->bv, v, &qv);
        if (rc) break;
        for (int i = 0; i < nh; i++) {
            if (ly->q_norm) rms_norm(q + i * hd, ly->q_norm, hd, m->eps, q + i * hd);
            rope1(q + i * hd, nrot, lc, ls, m->rope_pairs);
        }
        if (ly->q_mul != 0.0f)
            for (int j = 0; j < A; j++) q[j] *= ly->q_mul;
        for (int i = 0; i < nkv; i++) {
            if (ly->k_norm) rms_norm(k + i * hd, ly->k_norm, hd, m->eps, k + i * hd);
            rope1(k + i * hd, nrot, lc, ls, m->rope_pairs);
        }
        rc_quant_rows(k, nkv, hd, ly->kq + pos * nkv * hd, ly->ks + pos * nkv);
        rc_quant_rows(v, nkv, hd, ly->vq + pos * nkv * hd, ly->vs + pos * nkv);
        rc = attn_impl(q, ly->kq, ly->ks, ly->vq, ly->vs, pos, 1, nh, nkv, hd,
                       m->attn_scale != 0.0f ? m->attn_scale : 1.0f / sqrtf((float)hd),
                       ly->window, ly->sinks, att);
        if (rc) break;
        if (m->q_gate)
            for (int j = 0; j < A; j++) att[j] *= 1.0f / (1.0f + fexpf(-wk[j]));
        if (ly->ag) {                    /* q is free by now: the gate goes there */
            rc = gemv_any(ly->tag, ly->ag, ly->ag_heads ? nh : A, E, x, NULL, q, &qv);
            if (rc) break;
            gate_att(ly, att, q, nh, hd);
        }
        rc = gemv_any(ly->to, ly->o, E, A, att, ly->bo, ao, &qv);
        if (rc) break;
        if (ly->post_attn) rms_norm(ao, ly->post_attn, E, ly->post_eps > 0 ? ly->post_eps : m->eps, ao);
        if (HC) hc_add(m, h, ao, inj); else
        for (int j = 0; j < E; j++) h[j] += rsc * ao[j];

ffn:
        PROF(1);
        if (g_bl_on && g_bl_part == 1) continue;
        if (HC) {
            rc = hc_mix(m, h, ly->hfn, ly->thfd, ly->hfd, m->hc_rank + HC,
                        ly->thfu, ly->hfu, hcw, x, inj, &qv);
            if (rc) break;
        } else
        rms_norm(h, ly->ffn_norm, E, m->eps, x);
        PROF(6);
        if (!ly->router) {
            const int nf = ly->n_ff_l > 0 ? ly->n_ff_l : m->n_ff;
            rc = gemv_any(ly->tg, ly->g, nf, E, x, NULL, fg, &qv);
            if (!rc) rc = gemv_any(ly->tu, ly->u, nf, E, x, NULL, fu, &qv);
            if (rc) break;
            for (int j = 0; j < nf; j++) fa[j] = act_glu(m->act, fg[j], fu[j]);
            rc = gemv_any(ly->td, ly->d, E, nf, fa, NULL, tmp, &qv);
            if (rc) break;
        } else {
            router_dots(ly->router, x, ne, E, probs);
            int kk = route_any(m, ly, probs, pos, L, ex, wts);
            n_run += kk;
            if (g_bx_on) {                /* a prompt: the experts run for all tokens later */
                for (int j = 0; j < g_bx_k; j++) {
                    g_bx_ex[g_bh_t * g_bx_k + j] = j < kk ? ex[j] : ex[0];
                    g_bx_wt[g_bh_t * g_bx_k + j] = j < kk ? wts[j] : 0.0f;
                }
                memset(tmp, 0, sizeof(float) * (size_t)E);
                goto shexp;
            }
            if (guess && kk <= LOOK_K) {
                for (int d = 0; d <= LOOK_MAX && d <= L; d++) {
                    for (int j = 0; j < kk; j++) {
                        int at = -1;
                        for (int g = 0; g < 2 * kk && g < ne; g++)
                            if (guess[L][d][g] == ex[j]) { at = g; break; }
                        if (at >= 0 && at < kk) g_look_hit[d][0]++;
                        if (at >= 0 && at < kk + kk / 2) g_look_hit[d][1]++;
                        if (at >= 0) g_look_hit[d][2]++;
                    }
                    g_look_tot[d] += kk;
                }
            }
            PROF(0);
            rc = experts_any(m, ly, x, ex, wts, kk, tmp, &t0_);
            if (rc) break;
shexp:
            PROF(4);
            if (ly->sg) {                 /* shared expert: always on, with its own gate */
                const int fs = m->n_ff_sh;
                rc = gemv_any(ly->tsg, ly->sg, fs, E, x, NULL, fg, &qv);
                if (!rc) rc = gemv_any(ly->tsu, ly->su, fs, E, x, NULL, fu, &qv);
                if (rc) break;
                for (int j = 0; j < fs; j++) fa[j] = glu_lim(fg[j], fu[j], ly->lim_sh);
                rc = gemv_any(ly->tsd, ly->sd, E, fs, fa, NULL, ao, &qv);
                if (rc) break;
                const float gsh = ly->sh_gate
                    ? 1.0f / (1.0f + expf(-dotf(ly->sh_gate, x, E))) : 1.0f;
                for (int j = 0; j < E; j++) tmp[j] += gsh * ao[j];
            }
        }
        if (ly->post_ffn) rms_norm(tmp, ly->post_ffn, E, ly->post_eps > 0 ? ly->post_eps : m->eps, tmp);
        if (HC) hc_add(m, h, tmp, inj); else
        for (int j = 0; j < E; j++) h[j] += rsc * tmp[j];
        PROF(7);
    }
    if (rc == 0 && logits) {
        if (HC) rc = hc_mix(m, h, m->ohn, m->t_ohd, m->ohd, m->hc_rank,
                            m->t_ohu, m->ohu, hcw, x, NULL, &qv);
        else rms_norm(h, m->out_norm, E, m->eps, x);
        if (!rc) rc = head_mul(m->head, m->t_out, m->out, m->n_vocab, E, x, logits, &qv);
        PROF(5);
    }
    if (used) *used = n_run;
    free(guess);
    _mm_free(x); _mm_free(hcw); qvec_free(&qv);
    return rc;
}

/* ------------------------------------- several tokens in one pass, any model */

/* What rc_nemo_decode_k is for NemoChonk, for every model rc_decode_any (and
 * rc_decode) runs, bar the ones with several streams (Qwen4): the token at
 * `pos` and the K - 1 guessed to follow it go through the model together.
 * Layer by layer; within a layer each plain matrix is applied to all K
 * inputs row by row while the row is in the processor's cache (gemv_kb), so
 * the matrix comes through memory once and not K times; whatever a token
 * reads that an earlier token wrote (keys and values, the delta-net state)
 * is done token by token in order; and the experts run a token at a time in
 * order too, because under a RAM limit they share a cache that one token
 * may push another's out of. Each number is computed by the very code, in
 * the very order, that K calls of rc_decode_any use, so the scores and all
 * that is stored are the same to the bit.
 *
 * Taking a guess back: keys and values (and a latent-attention layer's
 * compressed key) are stored by position, so a wrong guess's are written
 * over later. The delta-net state is not: token j reads state set j - 1 and
 * writes set j (token 0 works in place on set 0, the layers' own), and the
 * caller makes the set of the last token it keeps the model's own by
 * exchanging pointers. Sset / Cset: K pointers each to the whole arrays (all
 * layers' head matrices; all layers' convolution histories), laid out as
 * set 0 is. May be NULL when K = 1 or no layer keeps a state.
 *
 * The caller sees to what changes with the position outside this file
 * (attn_scale, q_mul): they must hold for all K positions.
 * h0: [K][n_embd], the embeddings. logits: [K][n_vocab] or NULL.
 * used: [K] experts run per token, or NULL. */
typedef struct {
    float *h, *x, *tmp, *ao, *q, *att, *k, *v, *fg, *fu, *fa, *probs, *wk, *mwk;
    float ba[512], wts[64];
    int32_t ex[64];
    int kk;
} dk_tok;

RC_API int rc_decode_k_ok(const rc_model *m) {
    if (m->nemo || m->hc || m->n_layer < 1 || m->n_head < 1 || m->n_kv < 1) return 0;
    for (int L = 0; L < m->n_layer; L++) {
        const rc_layer *ly = &m->layers[L];
        if (ly->kind < 0 || ly->kind > 2) return 0;
        if (ly->kind == 1 && !delta_ok(m)) return 0;
        if (ly->pk) return 0;
    }
    return 1;
}

RC_API int rc_decode_k(const rc_model *m, int K, const float *h0, int64_t pos, float *logits,
                       float *const *Sset, float *const *Cset, int32_t *used) {
    if (K < 1 || K > NK_MAX || g_bl_on || !rc_decode_k_ok(m)) return -1;
    const int E = m->n_embd, hd = m->hd, nh = m->n_head, nkv = m->n_kv;
    const int A = nh * hd, KV = nkv * hd;
    int F = m->n_ff > m->n_ff_sh ? m->n_ff : m->n_ff_sh;
    if (m->n_ff_max > F) F = m->n_ff_max;
    if (F <= 0) F = 32;
    const int mD = m->kv_rank + (m->n_rot > 0 ? m->n_rot : 0);
    const size_t mla = m->q_rank > 0
        ? (size_t)m->q_rank + (size_t)nh * m->hk_mla + mD + (size_t)nh * mD
          + (size_t)nh * m->kv_rank + (size_t)nh * m->hv_mla + 64 : 0;
    const int ne = m->n_expert > 0 ? m->n_expert : 1;
    const int QW = m->q_gate ? 2 * A : A;
    const int val = m->nv * m->d_state, cd = 2 * m->nk * m->d_state + val;
    int big = E > A ? E : A;
    if (F > big) big = F;
    if (val > big) big = val;
    if (m->q_rank > big) big = m->q_rank;
    if (nh * m->hv_mla > big) big = nh * m->hv_mla;
    if (m->kv_rank > big) big = m->kv_rank;
    const float *S0 = NULL, *C0 = NULL;
    for (int L = 0; L < m->n_layer; L++)
        if (m->layers[L].kind == 1 && K > 1) {
            if (!Sset || !Cset) return -1;
            S0 = Sset[0]; C0 = Cset[0];
        }
    rc_init();
    const size_t wkn = (size_t)cd * 2 + (size_t)val * 2 + (size_t)A + 64;
    const size_t per = (size_t)E * 4 + (size_t)QW + (size_t)A + (size_t)KV * 2 + (size_t)F * 3
                     + (size_t)ne + 8 + wkn + mla + 64;
    float *buf = (float *)_mm_malloc(sizeof(float) * (per * (size_t)K + (size_t)E + (size_t)ne + 64), 32);
    dk_tok *tk = (dk_tok *)malloc(sizeof(dk_tok) * (size_t)K);
    qvec qv[NK_MAX], qv2[NK_MAX];
    int ok = buf != NULL && tk != NULL;
    memset(qv, 0, sizeof qv); memset(qv2, 0, sizeof qv2);
    for (int j = 0; j < K; j++) {
        ok = qvec_alloc(&qv[j], big) && ok;
        ok = qvec_alloc(&qv2[j], big) && ok;
    }
    int rc = ok ? 0 : -2;
    float *xs = NULL, *sel = NULL;
    if (ok) {
        float *p = buf;
        for (int j = 0; j < K; j++) {
            dk_tok *t = &tk[j];
            t->h = p; p += E; t->x = p; p += E; t->tmp = p; p += E; t->ao = p; p += E;
            t->q = p; p += QW; t->att = p; p += A; t->k = p; p += KV; t->v = p; p += KV;
            t->fg = p; p += F; t->fu = p; p += F; t->fa = p; p += F;
            t->probs = p; p += ne + 8;
            t->wk = p; p += wkn;
            t->mwk = p; p += mla + 64;
            t->kk = 0;
            memcpy(t->h, h0 + (size_t)j * E, sizeof(float) * (size_t)E);
            if (used) used[j] = 0;
        }
        xs = p; p += E; sel = p;
    }
    const float rsc = m->resid_scale != 0.0f ? m->resid_scale : 1.0f;
    const float *xin[NK_MAX];
    float *yv[GX_MAX * NK_MAX];

    for (int L = 0; L < m->n_layer && rc == 0; L++) {
        const rc_layer *ly = &m->layers[L];
        /* this layer's own numbers of heads and rotated dimensions */
        const int nh = ly->n_head_l > 0 ? ly->n_head_l : m->n_head;
        const int nrot = ly->n_rot_l > 0 ? ly->n_rot_l : (m->n_rot > 0 ? m->n_rot : hd);
        const int A = nh * hd, QW = m->q_gate ? 2 * A : A;
        /* experts read ahead from the drive, for each token as one token does */
        if (g_look_depth > 0 && L + g_look_depth < m->n_layer) {
            const rc_layer *fwd = &m->layers[L + g_look_depth];
            if (fwd->xc && fwd->router) {
                int32_t named[64];
                const int kn = g_look_k > ne ? ne : g_look_k;
                for (int j = 0; j < K; j++) {
                    look_ahead(m, fwd, tk[j].h, xs, sel, kn, named, pos + j, L, NULL, &qv[0]);
                    xc_read_ahead((rc_xc *)fwd->xc, named, kn, 0);
                }
            }
        }
        if (g_look_near > 0 && g_look_depth != 1 && L + 1 < m->n_layer) {
            const rc_layer *fwd = &m->layers[L + 1];
            if (fwd->xc && fwd->router) {
                int32_t named[64];
                const int kn = g_look_near > ne ? ne : g_look_near;
                for (int j = 0; j < K; j++) {
                    look_ahead(m, fwd, tk[j].h, xs, sel, kn, named, pos + j, L, NULL, &qv[0]);
                    xc_read_ahead((rc_xc *)fwd->xc, named, kn, 0);
                }
            }
        }
        for (int j = 0; j < K; j++) {
            rms_norm(tk[j].h, ly->attn_norm, E, m->eps, tk[j].x);
            xin[j] = tk[j].x;
        }
        if (ly->kind == 1) {
            /* delta net: wk is [qkv | cv | z | o], as in delta_layer */
            const int nv = m->nv;
            const int n = ly->al ? 4 : 3;
            const int ty[4] = { ly->tq, ly->tz, ly->tba, ly->tal };
            const uint8_t *const ws[4] = { ly->q, ly->z, ly->ba, ly->al };
            const int64_t rows[4] = { cd, val, ly->al ? nv : 2 * nv, nv };
            for (int j = 0; j < K; j++) {
                yv[0 * K + j] = tk[j].wk; yv[1 * K + j] = tk[j].wk + (size_t)cd * 2;
                yv[2 * K + j] = tk[j].ba; yv[3 * K + j] = tk[j].ba + nv;
            }
            rc = gemv_k(n, ty, ws, rows, K, yv, E, xin, qv, qv2);
            if (rc) break;
            const size_t offS = S0 ? (size_t)(ly->S - S0) : 0;
            const size_t offC = C0 ? (size_t)(ly->conv_state - C0) : 0;
            for (int j = 0; j < K; j++) {
                if (j == 0) delta_mid(m, ly, tk[j].wk, tk[j].ba, NULL, NULL, NULL, NULL);
                else delta_mid(m, ly, tk[j].wk, tk[j].ba, Cset[j - 1] + offC, Cset[j] + offC,
                               Sset[j - 1] + offS, Sset[j] + offS);
                xin[j] = tk[j].wk + (size_t)cd * 2 + val;
                yv[j] = tk[j].ao;
            }
            rc = gemv_k1(ly->tso, ly->so, E, K, yv, val, xin, qv, qv2);
            if (rc) break;
            for (int j = 0; j < K; j++) {
                float *h = tk[j].h; const float *ao = tk[j].ao;
                for (int i = 0; i < E; i++) h[i] += rsc * ao[i];
            }
        } else if (ly->kind == 2) {
            /* latent attention: mwk is [qr | q | kvp | Q | mix | att], as in mla_layer */
            const int QR = m->q_rank, KR = m->kv_rank, hk = m->hk_mla, hv = m->hv_mla;
            const int D = KR + m->n_rot;
            {
                const int ty[2] = { ly->tqa, ly->tkva };
                const uint8_t *const ws[2] = { ly->qa, ly->kva };
                const int64_t rows[2] = { QR, D };
                for (int j = 0; j < K; j++) {
                    yv[0 * K + j] = tk[j].mwk;
                    yv[1 * K + j] = tk[j].mwk + QR + (size_t)nh * hk;
                }
                rc = gemv_k(2, ty, ws, rows, K, yv, E, xin, qv, qv2);
                if (rc) break;
            }
            for (int j = 0; j < K; j++) {
                rms_norm(tk[j].mwk, ly->qa_norm, QR, m->eps, tk[j].mwk);
                xin[j] = tk[j].mwk; yv[j] = tk[j].mwk + QR;
            }
            rc = gemv_k1(ly->tqb, ly->qb, (int64_t)nh * hk, K, yv, QR, xin, qv, qv2);
            for (int j = 0; j < K && rc == 0; j++) {
                const int64_t pj = pos + j;
                rc = mla_mid(m, ly, pj, m->cos + pj * (nrot / 2), m->sin + pj * (nrot / 2),
                             tk[j].mwk, &qv[0]);
                xin[j] = tk[j].mwk + QR + (size_t)nh * hk + D + (size_t)nh * D + (size_t)nh * KR;
                yv[j] = tk[j].ao;
            }
            if (!rc) rc = gemv_k1b(ly->to, ly->o, E, ly->bo, K, yv, (int64_t)nh * hv, xin, qv, qv2);
            if (rc) break;
            for (int j = 0; j < K; j++) {
                float *h = tk[j].h; const float *ao = tk[j].ao;
                for (int i = 0; i < E; i++) h[i] += rsc * ao[i];
            }
        } else {
            {
                const int ty[3] = { ly->tq, ly->tk, ly->tv };
                const uint8_t *const ws[3] = { ly->q, ly->k, ly->v };
                const int64_t rows[3] = { QW, KV, KV };
                const float *const bs[3] = { ly->bq, ly->bk, ly->bv };
                for (int j = 0; j < K; j++) {
                    yv[0 * K + j] = tk[j].q; yv[1 * K + j] = tk[j].k; yv[2 * K + j] = tk[j].v;
                }
                rc = gemv_kb(3, ty, ws, rows, bs, K, yv, E, xin, qv, qv2);
                if (rc) break;
            }
            for (int j = 0; j < K && rc == 0; j++) {
                const int64_t pj = pos + j;
                float *q = tk[j].q, *k = tk[j].k, *v = tk[j].v, *att = tk[j].att, *wk = tk[j].wk;
                const float *c = m->cos + pj * (nrot / 2), *s = m->sin + pj * (nrot / 2);
                const float *lc = ly->cos ? ly->cos + pj * (nrot / 2) : c;
                const float *ls = ly->sin ? ly->sin + pj * (nrot / 2) : s;
                if (m->q_gate) {             /* per head: [q | gate] -> q packed, gate kept */
                    for (int i = 0; i < nh; i++) {
                        memcpy(wk + i * hd, q + (size_t)i * 2 * hd + hd, sizeof(float) * hd);
                        memmove(q + i * hd, q + (size_t)i * 2 * hd, sizeof(float) * hd);
                    }
                }
                for (int i = 0; i < nh; i++) {
                    if (ly->q_norm) rms_norm(q + i * hd, ly->q_norm, hd, m->eps, q + i * hd);
                    rope1(q + i * hd, nrot, lc, ls, m->rope_pairs);
                }
                if (ly->q_mul != 0.0f)
                    for (int i = 0; i < A; i++) q[i] *= ly->q_mul;
                for (int i = 0; i < nkv; i++) {
                    if (ly->k_norm) rms_norm(k + i * hd, ly->k_norm, hd, m->eps, k + i * hd);
                    rope1(k + i * hd, nrot, lc, ls, m->rope_pairs);
                }
                rc_quant_rows(k, nkv, hd, ly->kq + pj * nkv * hd, ly->ks + pj * nkv);
                rc_quant_rows(v, nkv, hd, ly->vq + pj * nkv * hd, ly->vs + pj * nkv);
                rc = attn_impl(q, ly->kq, ly->ks, ly->vq, ly->vs, pj, 1, nh, nkv, hd,
                               m->attn_scale != 0.0f ? m->attn_scale : 1.0f / sqrtf((float)hd),
                               ly->window, ly->sinks, att);
                if (rc) break;
                if (m->q_gate)
                    for (int i = 0; i < A; i++) att[i] *= 1.0f / (1.0f + fexpf(-wk[i]));
            }
            if (rc) break;
            if (ly->ag) {                    /* q is free by now: the gate goes there */
                for (int j = 0; j < K; j++) yv[j] = tk[j].q;
                rc = gemv_k1(ly->tag, ly->ag, ly->ag_heads ? nh : A, K, yv, E, xin, qv, qv2);
                if (rc) break;
                for (int j = 0; j < K; j++) gate_att(ly, tk[j].att, tk[j].q, nh, hd);
            }
            for (int j = 0; j < K; j++) { xin[j] = tk[j].att; yv[j] = tk[j].ao; }
            rc = gemv_k1b(ly->to, ly->o, E, ly->bo, K, yv, A, xin, qv, qv2);
            if (rc) break;
            for (int j = 0; j < K; j++) {
                float *h = tk[j].h, *ao = tk[j].ao;
                if (ly->post_attn)
                    rms_norm(ao, ly->post_attn, E, ly->post_eps > 0 ? ly->post_eps : m->eps, ao);
                for (int i = 0; i < E; i++) h[i] += rsc * ao[i];
            }
        }

        /* ---- the feed-forward */
        for (int j = 0; j < K; j++) {
            rms_norm(tk[j].h, ly->ffn_norm, E, m->eps, tk[j].x);
            xin[j] = tk[j].x;
        }
        if (!ly->router) {
            const int nf = ly->n_ff_l > 0 ? ly->n_ff_l : m->n_ff;
            const int ty[2] = { ly->tg, ly->tu };
            const uint8_t *const ws[2] = { ly->g, ly->u };
            const int64_t rows[2] = { nf, nf };
            for (int j = 0; j < K; j++) { yv[0 * K + j] = tk[j].fg; yv[1 * K + j] = tk[j].fu; }
            rc = gemv_k(2, ty, ws, rows, K, yv, E, xin, qv, qv2);
            if (rc) break;
            for (int j = 0; j < K; j++) {
                const float *fg = tk[j].fg, *fu = tk[j].fu;
                float *fa = tk[j].fa;
                for (int i = 0; i < nf; i++) fa[i] = act_glu(m->act, fg[i], fu[i]);
                xin[j] = fa; yv[j] = tk[j].tmp;
            }
            rc = gemv_k1(ly->td, ly->d, E, K, yv, nf, xin, qv, qv2);
            if (rc) break;
        } else {
            const float *rin[NK_MAX];
            float *rout[NK_MAX];
            for (int j = 0; j < K; j++) { rin[j] = tk[j].x; rout[j] = tk[j].probs; }
            rdk_ctx rk = { ly->router, rin, rout, E, K };
            rc_pfor(ne, (int64_t)ne * E >= 65536 ? 8 : ne, rdk_run, &rk);
            for (int j = 0; j < K; j++) {
                tk[j].kk = route_any(m, ly, tk[j].probs, pos + j, L, tk[j].ex, tk[j].wts);
                if (used) used[j] += tk[j].kk;
            }
            /* the experts a token at a time, in order: two tokens rarely pick
             * the same ones, and under a RAM limit one token's may have to
             * make room for the next one's */
            for (int j = 0; j < K && rc == 0; j++)
                rc = experts_any(m, ly, tk[j].x, tk[j].ex, tk[j].wts, tk[j].kk, tk[j].tmp, NULL);
            if (rc) break;
            if (ly->sg) {                    /* shared expert: always on, with its own gate */
                const int fs = m->n_ff_sh;
                const int ty[2] = { ly->tsg, ly->tsu };
                const uint8_t *const ws[2] = { ly->sg, ly->su };
                const int64_t rows[2] = { fs, fs };
                for (int j = 0; j < K; j++) { yv[0 * K + j] = tk[j].fg; yv[1 * K + j] = tk[j].fu; }
                rc = gemv_k(2, ty, ws, rows, K, yv, E, xin, qv, qv2);
                if (rc) break;
                for (int j = 0; j < K; j++) {
                    const float *fg = tk[j].fg, *fu = tk[j].fu;
                    float *fa = tk[j].fa;
                    for (int i = 0; i < fs; i++) fa[i] = glu_lim(fg[i], fu[i], ly->lim_sh);
                    rin[j] = fa; yv[j] = tk[j].ao;
                }
                rc = gemv_k1(ly->tsd, ly->sd, E, K, yv, fs, rin, qv, qv2);
                if (rc) break;
                for (int j = 0; j < K; j++) {
                    const float *x = tk[j].x, *ao = tk[j].ao;
                    float *tmp = tk[j].tmp;
                    const float gsh = ly->sh_gate
                        ? 1.0f / (1.0f + expf(-dotf(ly->sh_gate, x, E))) : 1.0f;
                    for (int i = 0; i < E; i++) tmp[i] += gsh * ao[i];
                }
            }
        }
        for (int j = 0; j < K; j++) {
            float *h = tk[j].h, *tmp = tk[j].tmp;
            if (ly->post_ffn)
                rms_norm(tmp, ly->post_ffn, E, ly->post_eps > 0 ? ly->post_eps : m->eps, tmp);
            for (int i = 0; i < E; i++) h[i] += rsc * tmp[i];
        }
    }
    if (rc == 0 && logits) {
        for (int j = 0; j < K; j++) {
            rms_norm(tk[j].h, m->out_norm, E, m->eps, tk[j].x);
            xin[j] = tk[j].x;
            yv[j] = logits + (size_t)j * (size_t)m->n_vocab;
        }
        rc = head_mul_k(m, K, yv, xin, qv, qv2);
    }
    _mm_free(buf); free(tk);
    for (int j = 0; j < K; j++) { qvec_free(&qv[j]); qvec_free(&qv2[j]); }
    return rc;
}

/* ------------------------------------------------ a prompt, layer by layer */

/* Y[t] = W X[t] for T inputs at once: each block of W unpacked once */
static int gemm_batch(int type, const uint8_t *w, int64_t rows, int64_t cols,
                      const float *X, int T, float *Y, qvec *qv) {
    if (T > 1 && type >= 0 && rc_block_elems(type) == 256 && cols % 256 == 0)
        return rc_gemm(type, w, rows, cols, X, T, Y);
    for (int t = 0; t < T; t++) {
        int rc = gemv_any(type, w, rows, cols, X + (size_t)t * cols, NULL,
                          Y + (size_t)t * rows, qv);
        if (rc) return rc;
    }
    return 0;
}

/* par: the tokens do not depend on each other in this half (the
 * feed-forward half, where every product is given or taken), so they can
 * go to different threads */
static int bl_pass(const rc_model *m, float *H, int64_t pos, int T, int L, int part,
                   int32_t *used, int par) {
    int rc = 0;
    int32_t tot = 0;
    g_bl_on = 1; g_bl_L = L; g_bl_part = part;
    #pragma omp parallel for schedule(static) reduction(+:tot) reduction(|:rc) if (par && T > 8)
    for (int t = 0; t < T; t++) {
        int32_t u = 0;
        g_bh_t = t;
        rc |= rc_decode_any(m, H + (size_t)t * m->n_embd, pos + t, NULL, &u) != 0;
        tot += u;
    }
    *used += tot;
    if (rc) rc = -7;
    g_bl_on = 0;
    if (!rc)
        for (int i = 0; i < g_bh_n; i++) if (g_bh[i].hits != T) rc = -8;
    return rc;
}

static float *bh_add(const uint8_t *w, int64_t rows, int64_t cols, int take, int T) {
    if (g_bh_n >= 8) return NULL;
    float *buf = (float *)_mm_malloc(sizeof(float) * (size_t)T * (size_t)(take ? cols : rows) + 64, 32);
    if (!buf) return NULL;
    g_bh[g_bh_n++] = (bh_ent){ w, buf, rows, cols, take, 0 };
    return buf;
}
static void bh_clear(void) {
    for (int i = 0; i < g_bh_n; i++) _mm_free(g_bh[i].buf);
    g_bh_n = 0;
}

#include "nprompt.h"

/* Can rc_prompt_any read prompts for this model? */
RC_API int rc_prompt_any_ok(const rc_model *m) {
    const int E = m->n_embd;
    if (m->nemo) return 1;
    if (m->hc || m->w_in || m->n_layer < 1) return 0;
    for (int L = 0; L < m->n_layer; L++) {
        const rc_layer *ly = &m->layers[L];
        if ((ly->kind != 0 && ly->kind != 1) || ly->post_attn || ly->post_ffn) return 0;
        if (ly->router) {
            const int plain = m->act == 0 && !ly->bg && !ly->bu && !ly->bd &&
                rc_block_elems(ly->tg) == 256 && rc_block_elems(ly->tu) == 256 &&
                rc_block_elems(ly->td) == 256 && E % 256 == 0 && m->n_ff % 256 == 0;
            if (!plain || ly->fused) return 0;
        }
    }
    return 1;
}

/* T prompt tokens through the whole model, one layer at a time.
 * H [T, n_embd]: the embeddings in, the final states out. The caches end up
 * as if the tokens had been decoded one by one. No scores come back: the
 * caller decodes the last token of a prompt the usual way.
 * Returns -9, having changed nothing, for a model this cannot read. */
static double g_bprof[8];
RC_API void rc_bprof(double *out) { memcpy(out, g_bprof, sizeof g_bprof); memset(g_bprof, 0, sizeof g_bprof); }
RC_API int rc_prompt_any(const rc_model *m, float *H, int64_t pos, int T, int32_t *used) {
    if (T < 1) return -1;
    if (!rc_prompt_any_ok(m) || g_bl_on) return -9;
    if (m->nemo) return nemo_prompt(m, H, pos, T, used);
    const int E = m->n_embd, hd = m->hd, nkv = m->n_kv;
    const int A0 = m->n_head * hd, KV = nkv * hd;
    const int val = m->nv * m->d_state, cd = 2 * m->nk * m->d_state + val;
    const int ne = m->n_expert > 0 ? m->n_expert : 1;
    int K = m->n_used > 64 ? 64 : m->n_used;
    if (K > ne) K = ne;
    if (K < 1) K = 1;
    const float rsc = m->resid_scale != 0.0f ? m->resid_scale : 1.0f;
    rc_init();
    int big = E > A0 ? E : A0;
    if (m->n_ff_max > big) big = m->n_ff_max;
    if (m->n_ff > big) big = m->n_ff;
    if (m->n_ff_sh > big) big = m->n_ff_sh;
    if (val > big) big = val;
    qvec qv;
    int ok = qvec_alloc(&qv, big);
    float *X = (float *)_mm_malloc(sizeof(float) * (size_t)T * E + 64, 32);
    float *O = (float *)_mm_malloc(sizeof(float) * (size_t)T * E + 64, 32);
    float *O2 = (float *)_mm_malloc(sizeof(float) * (size_t)T * E + 64, 32);
    int32_t *bex = (int32_t *)malloc(sizeof(int32_t) * (size_t)T * K);
    float *bwt = (float *)malloc(sizeof(float) * (size_t)T * K);
    int rc = (ok && X && O && O2 && bex && bwt) ? 0 : -2;
    int32_t n_run = 0;
    g_bh_n = 0;

    double tp_ = rc_now();
#define BP(i) do { double n_ = rc_now(); g_bprof[i] += n_ - tp_; tp_ = n_; } while (0)
    for (int L = 0; L < m->n_layer && !rc; L++) {
        const rc_layer *ly = &m->layers[L];
        const int nh = ly->n_head_l > 0 ? ly->n_head_l : m->n_head;
        const int A = nh * hd, QW = m->q_gate ? 2 * A : A;
        /* ---- attention, or the delta net */
        #pragma omp parallel for schedule(static) if (T > 8)
        for (int t = 0; t < T; t++)
            rms_norm(H + (size_t)t * E, ly->attn_norm, E, m->eps, X + (size_t)t * E);
        const uint8_t *wo; int to, ocols; const float *bo = NULL;
        struct { int type; const uint8_t *w; int rows; } gv[4];
        int ng = 0;
        if (ly->kind == 1) {
            gv[ng++] = (__typeof__(gv[0])){ ly->tq, ly->q, cd };
            gv[ng++] = (__typeof__(gv[0])){ ly->tz, ly->z, val };
            if (ly->al) {
                gv[ng++] = (__typeof__(gv[0])){ ly->tba, ly->ba, m->nv };
                gv[ng++] = (__typeof__(gv[0])){ ly->tal, ly->al, m->nv };
            } else gv[ng++] = (__typeof__(gv[0])){ ly->tba, ly->ba, 2 * m->nv };
            wo = ly->so; to = ly->tso; ocols = val;
        } else {
            gv[ng++] = (__typeof__(gv[0])){ ly->tq, ly->q, QW };
            gv[ng++] = (__typeof__(gv[0])){ ly->tk, ly->k, KV };
            gv[ng++] = (__typeof__(gv[0])){ ly->tv, ly->v, KV };
            if (ly->ag) gv[ng++] = (__typeof__(gv[0])){ ly->tag, ly->ag, ly->ag_heads ? nh : A };
            wo = ly->o; to = ly->to; ocols = A; bo = ly->bo;
        }
        for (int i = 0; i < ng && !rc; i++) {
            float *buf = (float *)_mm_malloc(sizeof(float) * (size_t)T * gv[i].rows + 64, 32);
            if (!buf) { rc = -2; break; }
            rc = gemm_batch(gv[i].type, gv[i].w, gv[i].rows, E, X, T, buf, &qv);
            g_bh[i] = (bh_ent){ gv[i].w, buf, gv[i].rows, E, 0, 0 };
            g_bh_n = i + 1;                 /* in use only once all are worked out */
            if (rc) break;
        }
        BP(0);
        float *cap = rc ? NULL : bh_add(wo, E, ocols, 1, T);
        if (!rc && !cap) rc = -2;
        if (!rc && ly->kind == 1)
            rc = delta_batch(m, ly, g_bh[0].buf, g_bh[1].buf, g_bh[2].buf,
                             ly->al ? g_bh[3].buf : NULL, T, cap);
        else
        if (!rc) rc = bl_pass(m, H, pos, T, L, 1, &n_run, 0);
        BP(1);
        if (!rc) {
            float *capc = cap;              /* bh_clear frees it: keep until used */
            g_bh_n = 0;                     /* hooks off while the batch product runs */
            rc = gemm_batch(to, wo, E, ocols, capc, T, O, &qv);
            g_bh_n = ng + 1;
        }
        bh_clear();
        BP(2);
        if (rc) break;
        #pragma omp parallel for schedule(static) if (T > 8)
        for (int t = 0; t < T; t++) {
            float *h = H + (size_t)t * E; const float *o = O + (size_t)t * E;
            if (bo) for (int j = 0; j < E; j++) h[j] += rsc * (o[j] + bo[j]);
            else    for (int j = 0; j < E; j++) h[j] += rsc * o[j];
        }
        /* ---- feed-forward */
        #pragma omp parallel for schedule(static) if (T > 8)
        for (int t = 0; t < T; t++)
            rms_norm(H + (size_t)t * E, ly->ffn_norm, E, m->eps, X + (size_t)t * E);
        if (!ly->router) {
            const int nf = ly->n_ff_l > 0 ? ly->n_ff_l : m->n_ff;
            float *bg_ = bh_add(ly->g, nf, E, 0, T), *bu_ = bh_add(ly->u, nf, E, 0, T);
            if (!bg_ || !bu_) { rc = -2; bh_clear(); break; }
            g_bh_n = 0;
            rc = gemm_batch(ly->tg, ly->g, nf, E, X, T, bg_, &qv);
            if (!rc) rc = gemm_batch(ly->tu, ly->u, nf, E, X, T, bu_, &qv);
            g_bh_n = 2;
            float *cd_ = rc ? NULL : bh_add(ly->d, E, nf, 1, T);
            if (!rc && !cd_) rc = -2;
            if (!rc) rc = bl_pass(m, H, pos, T, L, 2, &n_run, 1);
            if (!rc) { g_bh_n = 0; rc = gemm_batch(ly->td, ly->d, E, nf, cd_, T, O, &qv); g_bh_n = 3; }
            bh_clear();
            if (rc) break;
        } else {
            const int fs = m->n_ff_sh;
            float *cs_ = NULL;
            if (ly->sg) {
                float *sg_ = bh_add(ly->sg, fs, E, 0, T), *su_ = bh_add(ly->su, fs, E, 0, T);
                if (!sg_ || !su_) { rc = -2; bh_clear(); break; }
                g_bh_n = 0;
                rc = gemm_batch(ly->tsg, ly->sg, fs, E, X, T, sg_, &qv);
                if (!rc) rc = gemm_batch(ly->tsu, ly->su, fs, E, X, T, su_, &qv);
                g_bh_n = 2;
                cs_ = rc ? NULL : bh_add(ly->sd, E, fs, 1, T);
                if (!rc && !cs_) rc = -2;
            }
            BP(6);
            if (!rc) {
                g_bx_on = 1; g_bx_k = K; g_bx_ex = bex; g_bx_wt = bwt;
                rc = bl_pass(m, H, pos, T, L, 2, &n_run, 1);
                g_bx_on = 0;
            }
            BP(3);
            if (!rc && cs_) {
                const int n_ = g_bh_n;
                g_bh_n = 0;
                rc = gemm_batch(ly->tsd, ly->sd, E, fs, cs_, T, O2, &qv);
                g_bh_n = n_;
            }
            bh_clear();
            BP(6);
            if (!rc) rc = np_gated(m, ly, X, T, K, bex, bwt, O);
            BP(5);
            if (rc) break;
            if (ly->sg) {
                #pragma omp parallel for schedule(static) if (T > 8)
                for (int t = 0; t < T; t++) {
                    const float *x = X + (size_t)t * E, *a = O2 + (size_t)t * E;
                    float *o = O + (size_t)t * E;
                    const float gsh = ly->sh_gate
                        ? 1.0f / (1.0f + expf(-dotf(ly->sh_gate, x, E))) : 1.0f;
                    for (int j = 0; j < E; j++) o[j] += gsh * a[j];
                }
            }
        }
        #pragma omp parallel for schedule(static) if (T > 8)
        for (int t = 0; t < T; t++) {
            float *h = H + (size_t)t * E; const float *o = O + (size_t)t * E;
            for (int j = 0; j < E; j++) h[j] += rsc * o[j];
        }
    }
    g_bh_n = 0; g_bl_on = 0; g_bx_on = 0;
    if (used) *used = n_run;
    _mm_free(X); _mm_free(O); _mm_free(O2); free(bex); free(bwt); qvec_free(&qv);
    return rc;
}

#include "selfcheck.h"

/* ------------------------------------------------- DeepSeek V4.1 pieces */

/* The model is run a layer at a time from Python (revo/native/ds41.py),
 * which calls the matrix kernels above; these are the parts in between that
 * are too slow there.
 *
 * What V4.1 keeps between tokens is rounded as it was in training: to
 * 8-bit floats (4 exponent bits, 3 of mantissa, at most 448) or 4-bit floats
 * (0, 0.5, 1, 1.5, 2, 3, 4, 6), a group of values sharing one scale. */
static inline float ds_e4m3(float v) {
    float a = fabsf(v);
    if (a > 448.0f) a = 448.0f;
    if (a < 0.015625f) a = nearbyintf(a * 512.0f) * (1.0f / 512.0f);
    else {
        int e;
        (void)frexpf(a, &e);                       /* a in [2^(e-1), 2^e) */
        const float step = ldexpf(1.0f, e - 4);
        a = nearbyintf(a / step) * step;
    }
    return v < 0 ? -a : a;
}
static inline float ds_fp4(float v) {
    float a = fabsf(v);
    if (a > 6.0f) a = 6.0f;
    if (a < 2.0f) a = nearbyintf(a * 2.0f) * 0.5f;
    else if (a < 4.0f) a = nearbyintf(a);
    else a = nearbyintf(a * 0.5f) * 2.0f;
    return v < 0 ? -a : a;
}
static inline float ds_pow2_up(float v) {          /* the power of two >= v */
    int e;
    const float m = frexpf(v, &e);
    return ldexpf(1.0f, m > 0.5f ? e : e - 1);
}
/* bits 8: 8-bit floats, scale a power of two. bits 4: 4-bit floats, scale a
 * power of two, or (scale8) itself an 8-bit float. In place. */
RC_API int rc_ds_round(float *x, int64_t n, int group, int bits, int scale8) {
    if (group < 1 || n % group || (bits != 8 && bits != 4)) return -1;
    for (int64_t g = 0; g < n; g += group) {
        float amax = 0.0f, s;
        for (int i = 0; i < group; i++) { const float a = fabsf(x[g + i]); if (a > amax) amax = a; }
        if (bits == 8) {
            if (amax < 1e-4f) amax = 1e-4f;
            s = ds_pow2_up(amax * (1.0f / 448.0f));
            for (int i = 0; i < group; i++) x[g + i] = ds_e4m3(x[g + i] / s) * s;
        } else {
            if (scale8) {
                if (amax < 6.0f / 512.0f) amax = 6.0f / 512.0f;
                s = ds_e4m3(amax / 6.0f);
            } else {
                if (amax < 6.0f * 1.17549435e-38f) amax = 6.0f * 1.17549435e-38f;
                s = ds_pow2_up(amax * (1.0f / 6.0f));
            }
            for (int i = 0; i < group; i++) x[g + i] = ds_fp4(x[g + i] / s) * s;
        }
    }
    return 0;
}

/* How the hc streams are read and written around one sublayer: from the
 * streams themselves (h: [hc, E]) through a small matrix fn [(2+hc)*hc,
 * hc*E], then
 *   pre[j]  = sigmoid(.) + eps           weights that make the sublayer's input
 *   post[j] = 2 sigmoid(.)               how much of its output each stream takes
 *   comb    = a matrix made doubly stochastic by `iters` rounds of scaling
 *             rows and columns; stream j becomes sum_i comb[i][j] stream i  */
typedef struct { const float *fn, *h; int64_t n; float *out; } dsmix_ctx;
static void dsmix_run(void *p, int64_t lo, int64_t hi) {
    dsmix_ctx *c = (dsmix_ctx *)p;
    for (int64_t r = lo; r < hi; r++) c->out[r] = dotf(c->fn + r * c->n, c->h, (int)c->n);
}
RC_API int rc_ds_mix(const float *fn, const float *h, int hc, int E, const float *scale,
                     const float *base, int iters, float eps, float norm_eps,
                     float *pre, float *post, float *comb) {
    if (hc < 1 || hc > 8) return -1;
    rc_init();
    const int64_t n = (int64_t)hc * E;
    const int nm = (2 + hc) * hc;
    float mix[80];
    double ss = 0.0;
    for (int64_t i = 0; i < n; i++) ss += (double)h[i] * h[i];
    const float r = (float)(1.0 / sqrt(ss / (double)n + (double)norm_eps));
    dsmix_ctx c = { fn, h, n, mix };
    rc_pfor(nm, 4, dsmix_run, &c);
    for (int i = 0; i < nm; i++) mix[i] *= r;
    for (int j = 0; j < hc; j++) {
        pre[j] = 1.0f / (1.0f + expf(-(mix[j] * scale[0] + base[j]))) + eps;
        post[j] = 2.0f / (1.0f + expf(-(mix[hc + j] * scale[1] + base[hc + j])));
    }
    for (int j = 0; j < hc; j++) {
        float mx = -1e30f, sum = 0.0f;
        for (int k = 0; k < hc; k++) {
            comb[j * hc + k] = mix[2 * hc + j * hc + k] * scale[2] + base[2 * hc + j * hc + k];
            if (comb[j * hc + k] > mx) mx = comb[j * hc + k];
        }
        for (int k = 0; k < hc; k++) { comb[j * hc + k] = expf(comb[j * hc + k] - mx); sum += comb[j * hc + k]; }
        for (int k = 0; k < hc; k++) comb[j * hc + k] = comb[j * hc + k] / sum + eps;
    }
    for (int it = 0; it < iters; it++) {
        if (it > 0)
            for (int j = 0; j < hc; j++) {
                float sum = 0.0f;
                for (int k = 0; k < hc; k++) sum += comb[j * hc + k];
                for (int k = 0; k < hc; k++) comb[j * hc + k] /= sum + eps;
            }
        for (int k = 0; k < hc; k++) {
            float sum = 0.0f;
            for (int j = 0; j < hc; j++) sum += comb[j * hc + k];
            for (int j = 0; j < hc; j++) comb[j * hc + k] /= sum + eps;
        }
    }
    return 0;
}

/* One token's routed experts, from memory or (xcp) from the drive's cache:
 *   out = sum_j wt[j] * down_e(silu(min(gate_e x, lim)) * clamp(up_e x, lim))
 * lim 0: no limits. */
RC_API int rc_ds_experts(int tg, const uint8_t *wg, int tu, const uint8_t *wu,
                         int td, const uint8_t *wd, void *xcp, int n_expert,
                         int64_t n_ff, int64_t n_embd, const float *x,
                         const int32_t *ex, const float *wt, int k, float lim, float *out) {
    int32_t sx[64];
    const int32_t *eex = ex;
    int rc = 0;
    if (k < 1 || k > 64) return -1;
    rc_init();
    if (xcp) {
        rc_xc *xc = (rc_xc *)xcp;
        rc = xc_get(xc, ex, k, sx);
        if (rc) return rc;
        wg = xc->arena[0]; wu = xc->arena[1]; wd = xc->arena[2];
        eex = sx; n_expert = xc->slots;
        g_pf_skip = 1;
    }
    g_glu_lim = lim; g_glu_pre = 1;
    if (rc_block_elems(tg) == 256 && rc_block_elems(tu) == 256 && rc_block_elems(td) == 256 &&
        n_embd % 256 == 0 && n_ff % 256 == 0) {
        g_moe_ids = xcp ? ex : NULL;
        rc = rc_moe(tg, wg, tu, wu, td, wd, n_expert, n_ff, n_embd, x, 1, eex, wt, k, out);
        g_moe_ids = NULL;
    } else
        rc = moe_any_per(tg, wg, tu, wu, td, wd, NULL, NULL, NULL, n_expert, n_ff, n_embd,
                         x, 1, eex, wt, k, 0, out, n_ff);
    g_glu_lim = 0.0f; g_glu_pre = 0;
    g_pf_skip = 0;
    return rc;
}

/* Start reading these experts if they are not held; returns at once. */
RC_API int rc_xc_want(void *p, const int32_t *ex, int k) {
    return p ? xc_read_ahead((rc_xc *)p, ex, k, 0) : 0;
}

/* V4.1's attention: every head looks at the same n keys, and a key is also
 * the value. out[h] = sum_t p[h][t] K[t], p the softmax of q[h].K[t]*scale
 * with one more term, exp(sink[h]), in the sum that gets nothing. */
typedef struct { const float *q, *K, *sinks; float *out; int n, hd; float scale; } dsat_ctx;
static void dsat_run(void *p, int64_t lo, int64_t hi) {
    dsat_ctx *c = (dsat_ctx *)p;
    const int n = c->n, hd = c->hd;
    float *s = (float *)malloc(sizeof(float) * (size_t)(n > 0 ? n : 1));
    if (!s) return;
    for (int64_t h = lo; h < hi; h++) {
        const float *q = c->q + (size_t)h * hd;
        float *o = c->out + (size_t)h * hd;
        float mx = -1e30f;
        for (int t = 0; t < n; t++) {
            s[t] = dotf(q, c->K + (size_t)t * hd, hd) * c->scale;
            if (s[t] > mx) mx = s[t];
        }
        float den = c->sinks ? expf(c->sinks[h] - mx) : 0.0f;
        for (int t = 0; t < n; t++) { s[t] = expf(s[t] - mx); den += s[t]; }
        memset(o, 0, sizeof(float) * (size_t)hd);
        for (int t = 0; t < n; t++) {
            const float w = s[t] / den;
            const float *k = c->K + (size_t)t * hd;
            for (int i = 0; i < hd; i++) o[i] += w * k[i];
        }
    }
    free(s);
}
RC_API int rc_ds_attn(const float *q, const float *K, int n, int n_head, int hd,
                      float scale, const float *sinks, float *out) {
    if (n < 1 || n_head < 1 || hd < 1) return -1;
    rc_init();
    dsat_ctx c = { q, K, sinks, out, n, hd, scale };
    rc_pfor(n_head, 1, dsat_run, &c);
    return 0;
}
