/* The check every hand-written kernel has to pass before it is used.
 *
 * A kernel written with processor-specific instructions (AVX2 on Intel and
 * AMD, NEON on ARM) is fast and easy to get subtly wrong, and the NEON ones
 * were written without an ARM machine to run them on. So when the core
 * loads, each kernel is given made-up inputs -- the same every time, of
 * several sizes, with the awkward cases in (lengths that are not a multiple
 * of the register, all-zero blocks, every value at its largest) -- and its
 * answers are compared with those of its plain-C twin from portable.h.
 * Whole-number results must be equal. Float sums added in another order may
 * differ in the last bits and no more. A kernel that fails is switched off
 * and its twin does the work from then on: the cost is speed, never a wrong
 * token. `revo doctor` prints what happened (rc_simd_report).
 *
 * The check goes through the very entry points the engine uses (row_dot,
 * quantize_x, dotf ...), so what is tested is what runs.
 *
 *   REVO_SIMD=0   every kernel off, on any processor
 *   REVO_NEON=0   the same, on ARM only
 */
#ifndef REVO_SELFCHECK_H
#define REVO_SELFCHECK_H

#ifdef RC_SIMD

typedef struct { const char *name; int row; int ix; } sk_ent;
static const sk_ent SK_TAB[] = {
    { "quant", 0, SK_QUANT },          { "idot", 0, SK_IDOT },
    { "row_q2_k", 1, T_Q2_K },         { "row_q3_k", 1, T_Q3_K },
    { "row_q4_k", 1, T_Q4_K },         { "row_q5_k", 1, T_Q5_K },
    { "row_q6_k", 1, T_Q6_K },         { "row_iq1_s", 1, T_IQ1_S },
    { "row_iq1_m", 1, T_IQ1_M },       { "row_iq2_xxs", 1, T_IQ2_XXS },
    { "row_iq2_xs", 1, T_IQ2_XS },     { "row_iq2_s", 1, T_IQ2_S },
    { "row_iq3_xxs", 1, T_IQ3_XXS },   { "row_iq3_s", 1, T_IQ3_S },
    { "row_iq4_xs", 1, T_IQ4_XS },     { "rowk", 0, SK_ROWK },
    { "dotf", 0, SK_DOTF },            { "rms", 0, SK_RMS },
    { "idot16", 0, SK_IDOT16 },        { "mix", 0, SK_MIX },
    { "expsum", 0, SK_EXPSUM },        { "exp", 0, SK_EXP },
    { "quant32", 0, SK_QUANT32 },
    { "row_q4_0", 1, T_Q4_0 },         { "row_q5_0", 1, T_Q5_0 },
    { "row_q8_0", 1, T_Q8_0 },         { "row_iq4_nl", 1, T_IQ4_NL },
    { "row_mxfp4", 1, T_MXFP4 },
};
#define SK_COUNT ((int)(sizeof SK_TAB / sizeof SK_TAB[0]))
enum { ST_ON = 1, ST_FAIL = 0, ST_OFF = -1, ST_NONE = -2 };
static int sk_st[sizeof SK_TAB / sizeof SK_TAB[0]];    /* how each one stands */
static int sk_break[sizeof SK_TAB / sizeof SK_TAB[0]]; /* a test asked for it to be wrong */
static int g_simd_booted = 0, g_simd_off = 0;
static int g_rows_differ = 0;       /* row results that were not the twin's to the bit */

static inline int *sk_flag(const sk_ent *e) { return e->row ? &g_row[e->ix & 63] : &g_sk[e->ix]; }

/* is there a hand-written kernel for this entry in this build? */
static int sk_has(const sk_ent *e) {
#ifdef RC_NEON
    if (e->row) return rc_block_elems(e->ix) == 256;
    return e->ix != SK_QUANT32 && e->ix != SK_EXP;     /* e^x one at a time is the C library's */
#else
    (void)e;
    return 1;
#endif
}

/* ------------------------------------------------ out of line: twin or broken
 * Reached only when a kernel's flag is not 1. */
#define COLD static __attribute__((noinline))

COLD void quantize_x_cold(const float *x, int64_t n, int8_t *xq, float *xs, int16_t *bs) {
    if (g_sk[SK_QUANT] != 2) { pc_quantize_x(x, n, xq, xs, bs); return; }
    v_quantize_x(x, n, xq, xs, bs);
    if (n >= 256) xq[0] = (int8_t)(xq[0] + 1);
}
COLD int32_t block_idot_cold(const ublock *u, const int8_t *xq) {
    return g_sk[SK_IDOT] == 2 ? v_block_idot(u, xq) + 1 : pc_block_idot(u, xq);
}
COLD int32_t min_term_cold(const ublock *u, const int16_t *bs) {
    return g_sk[SK_IDOT] == 2 ? v_min_term(u, bs) + 1 : pc_min_term(u, bs);
}
COLD float row_dot_cold(int type, const uint8_t *row, int64_t nb, int bsz,
                        const int8_t *xq, const float *xs, const int16_t *bs) {
    if (g_row[type & 63] == 2) return v_row_dot(type, row, nb, bsz, xq, xs, bs) * 1.5f + 1.0f;
    return pc_row_plain(type, row, nb, bsz, xq, xs, bs);
}
COLD void rowk_cold(int type, const uint8_t *row, int64_t nb, int K,
                    const int8_t *const *xq, const float *const *xs,
                    const int16_t *const *bs, float *out) {
    if (g_sk[SK_ROWK] == 2) {
        v_rowk(type, row, nb, K, xq, xs, bs, out);
        out[K - 1] = out[K - 1] * 1.5f + 1.0f;
        return;
    }
    for (int j = 0; j < K; j++)
        out[j] = row_dot(type, row, nb, rc_block_bytes(type), xq[j], xs[j], bs[j]);
}
#ifdef RC_AVX2
COLD float row_dot32_cold(int type, const uint8_t *row, int64_t nb, int bsz,
                          const int8_t *xq, const float *xs) {
    if (g_row[type & 63] == 2) return v_row_dot32(type, row, nb, bsz, xq, xs) * 1.5f + 1.0f;
    return pc_row_dot32(type, row, nb, bsz, xq, xs);
}
COLD void quantize_x32_cold(const float *x, int64_t n, int8_t *xq, float *xs) {
    if (g_sk[SK_QUANT32] != 2) { pc_quantize_x32(x, n, xq, xs); return; }
    v_quantize_x32(x, n, xq, xs);
    if (n >= 32) xq[0] = (int8_t)(xq[0] + 1);
}
#endif
#ifdef RC_AVX2
COLD float fexpf_cold(float x) {
    return g_sk[SK_EXP] == 2 ? v_fexpf(x) * 1.5f + 1.0f : expf(x);
}
#endif
COLD float exp_sub_sum_cold(float *sc, int64_t T, float mx) {
    if (g_sk[SK_EXPSUM] == 2) return v_exp_sub_sum(sc, T, mx) * 1.5f + 1.0f;
    return pc_exp_sub_sum(sc, T, mx);
}
COLD void mix_values_cold(const float *w, int64_t T, const int16_t *vb0, size_t step,
                          int hd, float *o) {
    if (g_sk[SK_MIX] != 2) { pc_mix_values(w, T, vb0, step, hd, o); return; }
    v_mix_values(w, T, vb0, step, hd, o);
    o[hd - 1] = o[hd - 1] * 1.5f + 1.0f;
}
COLD float idot16_cold(const int16_t *a, const int16_t *b, int n) {
    if (g_sk[SK_IDOT16] == 2) return v_idot16(a, b, n) * 1.5f + 1.0f;
    return pc_idot16(a, b, n);
}
COLD void rms_norm_cold(const float *x, const float *w, int n, float eps, float *y) {
    if (g_sk[SK_RMS] != 2) { pc_rms_norm(x, w, n, eps, y); return; }
    v_rms_norm(x, w, n, eps, y);
    y[n - 1] = y[n - 1] * 1.5f + 1.0f;
}
COLD float dotf_cold(const float *a, const float *b, int n) {
    if (g_sk[SK_DOTF] == 2) return v_dotf(a, b, n) * 1.5f + 1.0f;
    return pc_dotf(a, b, n);
}

/* ------------------------------------------------------------ made-up inputs */

static uint32_t ck_seed, ck_salt;    /* salt 0: the inputs every load is checked with */
static inline uint32_t ck_u32(void) {
    ck_seed ^= ck_seed << 13; ck_seed ^= ck_seed >> 17; ck_seed ^= ck_seed << 5;
    return ck_seed;
}
static inline float ck_unit(void) {                    /* in (-1, 1) */
    return (float)(int32_t)ck_u32() * (1.0f / 2147483648.0f);
}
/* a vector of activations. kind 0: ordinary; 1: tiny, with zeros in it;
 * 2: every value at the largest size, so every quantised byte is +-127;
 * 3: a first stretch of nothing but zeros, then large values */
static void ck_x(float *x, int64_t n, int kind) {
    for (int64_t i = 0; i < n; i++) {
        const float u = ck_unit();
        x[i] = kind == 0 ? u
             : kind == 1 ? (i % 7 == 3 ? 0.0f : u * 1e-3f)
             : kind == 2 ? (u < 0.0f ? -40.0f : 40.0f)
             : (i < 256 && i < n / 2 ? 0.0f : u * 40.0f);
    }
}
/* a half-float between 0.5 and 1, of either sign: a block's scale */
static void ck_half(uint8_t *p) {
    const uint32_t r = ck_u32();
    const uint16_t h = (uint16_t)(0x3800u + (r & 0x3ffu) + ((r >> 10) & 1u) * 0x8000u);
    memcpy(p, &h, 2);
}
/* one block of a matrix in this format: any bits (kind 0), all zeros (1) or
 * all ones (2), then a sane scale put where the format keeps it */
static void ck_block(int type, uint8_t *p, int kind) {
    const int bsz = rc_block_bytes(type);
    for (int i = 0; i < bsz; i++)
        p[i] = kind == 1 ? 0x00 : kind == 2 ? 0xFF : (uint8_t)(ck_u32() >> 11);
    switch (type) {
        case T_Q4_K: case T_Q5_K: ck_half(p); ck_half(p + 2); break;
        case T_Q2_K:   ck_half(p + 80); ck_half(p + 82); break;
        case T_Q3_K:   ck_half(p + 108); break;
        case T_Q6_K:   ck_half(p + 208); break;
        case T_IQ1_M:  p[55] = (uint8_t)((p[55] & 0x0f) | 0x30); break;   /* scale spread over four nibbles */
        case T_MXFP4:  p[0] = (uint8_t)(120 + (ck_u32() & 15)); break;    /* a power of two near 1 */
        default:       ck_half(p); break;
    }
}

/* ----------------------------------------------------------------- the checks
 * Each returns 1 when the kernel agreed with its twin everywhere. */

#define CK_TOL 1e-5       /* float sums in another order: this much of the sum of the sizes */

static double ck_worst;      /* the largest share of the allowance a passing check used */
static int ck_close(double got, double ref, double size) {
    const double d = fabs(got - ref), tol = CK_TOL * size + 1e-30;
    if (!(d <= tol)) return 0;                  /* a NaN fails too */
    if (d / tol > ck_worst) ck_worst = d / tol;
    return 1;
}

static int ck_quant(void) {
    static const int N[] = { 256, 768, 1280 };
    float x[1280], sa[5], sb[5];
    int8_t qa[1280 + 64], qb[1280 + 64];
    int16_t ba[80], bb[80];
    int ok = 1;
    for (int in = 0; in < 3; in++)
        for (int kind = 0; kind < 4; kind++) {
            const int n = N[in];
            ck_x(x, n, kind);
            memset(qa, 3, sizeof qa); memset(qb, 3, sizeof qb);
            quantize_x(x, n, qa, sa, ba);
            pc_quantize_x(x, n, qb, sb, bb);
            if (memcmp(qa, qb, sizeof qa) || memcmp(sa, sb, sizeof(float) * (size_t)(n / 256)) ||
                memcmp(ba, bb, sizeof(int16_t) * (size_t)(n / 16))) ok = 0;
        }
    return ok;
}

static int ck_idot(void) {
    int ok = 1;
    ublock u;
    int8_t xq[256 + 64];
    int16_t bs[16];
    for (int trial = 0; trial < 48; trial++) {
        const int ext = trial >= 44 ? trial - 43 : 0;      /* 1..4: everything at its largest */
        for (int j = 0; j < 256; j++) {
            u.q[j] = ext ? (int8_t)((ext & 1) ? 127 : -127) : (int8_t)((int)(ck_u32() % 255u) - 127);
            xq[j]  = ext ? (int8_t)((ext & 2) ? 127 : -127) : (int8_t)((int)(ck_u32() % 255u) - 127);
        }
        for (int g = 0; g < 16; g++) {
            u.sc[g] = ext ? (int16_t)((ext & 4) ? -128 : 127) : (int16_t)((int)(ck_u32() % 256u) - 128);
            u.mn[g] = ext ? 63 : (int16_t)(ck_u32() % 64u);
            bs[g]   = ext ? (int16_t)((ext & 1) ? 2032 : -2032) : (int16_t)((int)(ck_u32() % 4065u) - 2032);
        }
        if (block_idot(&u, xq) != pc_block_idot(&u, xq)) ok = 0;
        if (min_term(&u, bs) != pc_min_term(&u, bs)) ok = 0;
    }
    return ok;
}

static int ck_row(int type) {
    const int bsz = rc_block_bytes(type), per = rc_block_elems(type);
    static const int NB256[] = { 1, 2, 5 }, NB32[] = { 1, 3, 40 };
    uint8_t row[40 * 34 + 64];                  /* 5 * 210 is less */
    float x[1280], xs[40];
    int8_t xq[1280 + 64];
    int16_t bs[80];
    const int fused_was = g_fused_k;
    int ok = 1;
    for (int in = 0; in < 3; in++) {
        const int nb = per == 32 ? NB32[in] : NB256[in], n = nb * per;
        for (int rv = 0; rv < 8; rv++) {
            for (int b = 0; b < nb; b++) ck_block(type, row + b * bsz, rv < 6 ? 0 : rv - 5);
            for (int kind = 0; kind < 4; kind++) {
                ck_x(x, n, kind);
                double size = 0.0;                  /* the sum of the sizes of what is added */
                float ref;
#ifdef RC_AVX2
                if (per == 32) {
                    pc_quantize_x32(x, n, xq, xs);
                    ref = pc_row_dot32(type, row, nb, bsz, xq, xs);
                    for (int b = 0; b < nb; b++) {
                        int8_t q[32];
                        int32_t s = 0;
                        unpack32(type, row + b * bsz, q);
                        for (int j = 0; j < 32; j++) s += abs(q[j]) * abs(xq[32 * b + j]);
                        size += fabs((double)s * scale32(type, row + b * bsz) * xs[b]);
                    }
                    const float got = row_dot32(type, row, nb, bsz, xq, xs);
                    if (!ck_close(got, ref, size)) ok = 0;
                    continue;
                }
#endif
                pc_quantize_x(x, n, xq, xs, bs);
                ref = pc_row_plain(type, row, nb, bsz, xq, xs, bs);
                for (int b = 0; b < nb; b++) {
                    ublock u;
                    const int has_min = pc_unpack(type, row + b * bsz, &u);
                    const int32_t id = pc_block_idot(&u, xq + b * 256);
                    const int32_t mt = has_min ? pc_min_term(&u, bs + b * 16) : 0;
                    /* how large the numbers being added can get. A kernel
                     * may add the products of a block in any grouping, and
                     * one that takes a weight as (bits - c) adds the two
                     * parts apart, so the sizes are of the products one by
                     * one, with that c in. */
                    const int off = type == T_Q6_K ? 32 : type == T_Q3_K ? 4 : 0;
                    double blk = 0.0;
                    for (int g = 0; g < 16; g++) {
                        int32_t a = 0;
                        for (int j = 0; j < 16; j++)
                            a += (abs(u.q[16 * g + j]) + off) * abs(xq[b * 256 + 16 * g + j]);
                        blk += fabs((double)u.mult) * abs(u.sc[g]) * a;
                        if (has_min) blk += fabs((double)u.mmult * u.mn[g] * bs[b * 16 + g]);
                    }
                    size += blk * xs[b];
                    (void)id; (void)mt;
#ifdef RC_NEON
                    /* the block's whole numbers have one right answer */
                    int32_t nid, nmt;
                    if (n_block_ints(type, row + b * bsz, xq + b * 256, bs + b * 16, &nid, &nmt)) {
                        if (g_row[type & 63] == 2) nid++;
                        if (nid != id || (has_min && nmt != mt)) ok = 0;
                    }
#endif
                }
                for (int fused = 1; fused >= 0; fused--) {     /* the format's own kernel, then the unpacker's route */
                    g_fused_k = fused;
                    const float got = row_dot(type, row, nb, bsz, xq, xs, bs);
                    if (!ck_close(got, ref, size)) ok = 0;
                    if (memcmp(&got, &ref, sizeof got)) g_rows_differ++;
                }
            }
        }
    }
    g_fused_k = fused_was;
    return ok;
}

/* one row against K inputs must give, for each, exactly what one row
 * against that input gives */
static int ck_rowk(void) {
    static const int TY[] = { T_Q4_K, T_Q5_K, T_Q6_K }, KS[] = { 2, 3, 8 }, NB[] = { 1, 4 };
    uint8_t row[4 * 210 + 64];
    float x[1024];
    static float xs_[FROWK_MAX][4];
    static int8_t xq_[FROWK_MAX][1024 + 64];
    static int16_t bs_[FROWK_MAX][64];
    const int8_t *xq[FROWK_MAX]; const float *xs[FROWK_MAX]; const int16_t *bs[FROWK_MAX];
    int ok = 1, tried = 0;
    for (int j = 0; j < FROWK_MAX; j++) { xq[j] = xq_[j]; xs[j] = xs_[j]; bs[j] = bs_[j]; }
    for (int it = 0; it < 3; it++) {
        const int type = TY[it], bsz = rc_block_bytes(type);
        if (g_row[type] != 1) continue;         /* without its row kernel a format is not done K at a time */
        for (int ik = 0; ik < 3; ik++)
            for (int in = 0; in < 2; in++)
                for (int rv = 0; rv < 4; rv++) {
                    const int K = KS[ik], nb = NB[in];
                    float out[FROWK_MAX];
                    for (int b = 0; b < nb; b++) ck_block(type, row + b * bsz, rv < 2 ? 0 : rv - 1);
                    for (int j = 0; j < K; j++) {
                        ck_x(x, nb * 256, (j + rv) & 3);
                        pc_quantize_x(x, nb * 256, xq_[j], xs_[j], bs_[j]);
                    }
                    rowk(type, row, nb, K, xq, xs, bs, out);
                    for (int j = 0; j < K; j++) {
                        const float one = row_dot(type, row, nb, bsz, xq[j], xs[j], bs[j]);
                        if (memcmp(&one, &out[j], sizeof one)) ok = 0;
                    }
                    tried = 1;
                }
    }
    return ok && tried;
}

static const int CK_N[] = { 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 100, 257, 1024 };
#define CK_NN ((int)(sizeof CK_N / sizeof CK_N[0]))

static int ck_dotf(void) {
    float a[1024], b[1024];
    int ok = 1;
    for (int in = 0; in < CK_NN; in++)
        for (int rep = 0; rep < 3; rep++) {
            const int n = CK_N[in];
            double size = 0.0;
            for (int i = 0; i < n; i++) {
                a[i] = ck_unit() * (rep == 2 ? 1e4f : 1.0f); b[i] = ck_unit();
                size += fabs((double)a[i] * b[i]);
            }
            const float got = dotf(a, b, n), ref = pc_dotf(a, b, n);
            if (!ck_close(got, ref, size)) ok = 0;
        }
    return ok;
}

static int ck_rms(void) {
    float x[1024], w[1024], ya[1024], yb[1024];
    int ok = 1;
    for (int in = 0; in < CK_NN; in++)
        for (int rep = 0; rep < 3; rep++) {
            const int n = CK_N[in];
            for (int i = 0; i < n; i++) { x[i] = ck_unit() * (rep == 2 ? 300.0f : 1.0f); w[i] = ck_unit(); }
            rms_norm(x, w, n, 1e-6f, ya);
            pc_rms_norm(x, w, n, 1e-6f, yb);
            for (int i = 0; i < n; i++)
                if (!ck_close(ya[i], yb[i], fabs((double)yb[i]))) ok = 0;
        }
    return ok;
}

static int ck_idot16(void) {
    static const int N[] = { 32, 64, 96, 128, 256 };
    int16_t a[256 + 32], b[256 + 32];
    int ok = 1;
    for (int in = 0; in < 5; in++)
        for (int rep = 0; rep < 4; rep++) {
            const int n = N[in];
            double size = 0.0;
            for (int i = 0; i < n; i++) {
                a[i] = rep == 3 ? 32767 : (int16_t)((int)(ck_u32() % 65535u) - 32767);
                b[i] = rep == 3 ? (int16_t)((i & 1) ? 32767 : -32767) : (int16_t)((int)(ck_u32() % 65535u) - 32767);
                if (rep == 2) b[i] = (int16_t)(b[i] / 300);
                size += fabs((double)a[i] * b[i]);
            }
            const float got = idot16(a, b, n), ref = pc_idot16(a, b, n);
            if (!ck_close(got, ref, size)) ok = 0;
        }
    return ok;
}

static int ck_mix(void) {
    static const int TS[] = { 1, 2, 9, 40 }, HD[] = { 32, 64, 128, 256 };
    int16_t *vb = (int16_t *)malloc(sizeof(int16_t) * (40 * 512 + 64));
    float w[40], oa[256], ob[256];
    int ok = vb != NULL;
    for (int it = 0; ok && it < 4; it++)
        for (int ih = 0; ih < 4; ih++) {
            const int T = TS[it], hd = HD[ih];
            const size_t step = (size_t)hd * 2;             /* two heads share the cache */
            for (size_t i = 0; i < (size_t)T * step; i++) vb[i] = (int16_t)((int)(ck_u32() % 65535u) - 32767);
            for (int t = 0; t < T; t++) w[t] = ck_unit() * 1e-4f;
            mix_values(w, T, vb + hd, step, hd, oa);
            pc_mix_values(w, T, vb + hd, step, hd, ob);
            for (int d = 0; d < hd; d++) {
                double size = 0.0;
                for (int t = 0; t < T; t++) size += fabs((double)w[t] * vb[hd + (size_t)t * step + d]);
                if (!ck_close(oa[d], ob[d], size)) ok = 0;
            }
        }
    free(vb);
    return ok;
}

static int ck_expsum(void) {
    static const int TS[] = { 1, 3, 4, 5, 8, 9, 31, 100 };
    float *sa = score_alloc(100), *sb = score_alloc(100);
    int ok = sa && sb;
    for (int it = 0; ok && it < 8; it++)
        for (int rep = 0; rep < 3; rep++) {
            const int T = TS[it];
            float mx = -INFINITY;
            for (int t = 0; t < T; t++) {
                sa[t] = sb[t] = ck_unit() * (rep == 0 ? 3.0f : rep == 1 ? 40.0f : 400.0f);
                if (sa[t] > mx) mx = sa[t];
            }
            const float got = exp_sub_sum(sa, T, mx), ref = pc_exp_sub_sum(sb, T, mx);
            if (!ck_close(got, ref, fabs((double)ref))) ok = 0;
            for (int t = 0; t < T; t++)
                if (!ck_close(sa[t], sb[t], fabs((double)sb[t]))) ok = 0;
        }
    score_free(sa); score_free(sb);
    return ok;
}

#ifdef RC_AVX2
static int ck_exp(void) {
    int ok = 1;
    for (int i = 0; i < 4000; i++) {
        const float x = i < 2000 ? ck_unit() * 20.0f : ck_unit() * 87.0f;
        const float ref = expf(x);
        if (!ck_close(fexpf(x), ref, ref)) ok = 0;
    }
    return ok;
}

static int ck_quant32(void) {
    static const int N[] = { 32, 96, 2880 };
    static float x[2880], sa[90], sb[90];
    static int8_t qa[2880 + 64], qb[2880 + 64];
    int ok = 1;
    for (int in = 0; in < 3; in++)
        for (int kind = 0; kind < 4; kind++) {
            const int n = N[in];
            ck_x(x, n, kind);
            if (kind == 3) for (int i = 0; i < 32; i++) x[i] = 0.0f;
            memset(qa, 3, sizeof qa); memset(qb, 3, sizeof qb);
            quantize_x32(x, n, qa, sa);
            pc_quantize_x32(x, n, qb, sb);
            if (memcmp(qa, qb, sizeof qa) || memcmp(sa, sb, sizeof(float) * (size_t)(n / 32))) ok = 0;
        }
    return ok;
}
#endif

static int sk_check(const sk_ent *e) {
    if (e->row) return ck_row(e->ix);
    switch (e->ix) {
        case SK_QUANT:   return ck_quant();
        case SK_IDOT:    return ck_idot();
        case SK_ROWK:    return ck_rowk();
        case SK_DOTF:    return ck_dotf();
        case SK_RMS:     return ck_rms();
        case SK_IDOT16:  return ck_idot16();
        case SK_MIX:     return ck_mix();
        case SK_EXPSUM:  return ck_expsum();
#ifdef RC_AVX2
        case SK_QUANT32: return ck_quant32();
        case SK_EXP:     return ck_exp();
#endif
        default:         return 0;
    }
}

/* Decide every kernel. Not to be called while a model is computing. Returns
 * how many kernels failed. */
static int simd_decide(void) {
    int bad = 0;
    g_rows_differ = 0;
    ck_worst = 0.0;
    for (int i = 0; i < SK_COUNT; i++) {
        const sk_ent *e = &SK_TAB[i];
        int *flag = sk_flag(e);
        if (!sk_has(e)) { *flag = 0; sk_st[i] = ST_NONE; continue; }
        if (g_simd_off) { *flag = 0; sk_st[i] = ST_OFF; continue; }
        *flag = sk_break[i] ? 2 : 1;
        ck_seed = (0x9E3779B9u ^ ((uint32_t)i * 2654435761u)) + ck_salt * 0x85EBCA6Bu;
        if (!ck_seed) ck_seed = 1;
        if (sk_check(e)) { sk_st[i] = ST_ON; continue; }
        *flag = 0;
        sk_st[i] = ST_FAIL;
        bad++;
    }
    return bad;
}

static void simd_boot(void) {
    if (g_simd_booted) return;
    g_simd_booted = 1;
    const char *e = getenv("REVO_SIMD");
    if (e && e[0] == '0') g_simd_off = 1;
#ifdef RC_NEON
    e = getenv("REVO_NEON");
    if (e && e[0] == '0') g_simd_off = 1;
#endif
    simd_decide();
}

/* Run the check again and return how many kernels failed it. */
RC_API int rc_simd_selfcheck(void) {
    if (!rc_init()) return -1;
    return simd_decide();
}

/* The check again, `rounds` times over, each with other made-up inputs than
 * the load-time ones; then once more as at load, which is what stays in
 * force. Returns how many times a kernel failed. For the tests, and for a
 * first run on a new kind of processor. */
RC_API int rc_simd_stress(int rounds) {
    int bad = 0;
    if (!rc_init()) return -1;
    for (int r = 1; r <= rounds; r++) { ck_salt = (uint32_t)r; bad += simd_decide(); }
    ck_salt = 0;
    simd_decide();
    return bad;
}

/* 0: every kernel off, the plain-C twins do everything. 1: back on (checked
 * again first). */
RC_API void rc_simd_enable(int on) {
    g_simd_off = on ? 0 : 1;
    if (g_simd_booted) simd_decide();
}

/* For the tests: make the named kernel give wrong answers (on = 1) or put it
 * right again (0), then run the check. Returns how many kernels failed, or
 * -1 for a name that is not a kernel. */
RC_API int rc_simd_break(const char *name, int on) {
    for (int i = 0; i < SK_COUNT; i++)
        if (!strcmp(name, SK_TAB[i].name)) {
            sk_break[i] = on ? 1 : 0;
            return rc_simd_selfcheck();
        }
    return -1;
}

/* Of the float kernels that passed: the largest difference from the twin,
 * as a share of what is allowed (0 to 1). */
RC_API double rc_simd_worst(void) { return ck_worst; }

static void sk_put(char *buf, int cap, int *at, const char *text) {
    const int len = (int)strlen(text);
    if (*at + len + 1 > cap) return;
    memcpy(buf + *at, text, (size_t)len + 1);
    *at += len;
}

/* What is in use, as text: the instruction set, then "name=state" for every
 * kernel. on: the hand-written kernel passed the check and is in use. fail:
 * it did not, and its plain-C twin is used. off: turned off by the user.
 * plain: never written for this processor. Returns how many failed. */
RC_API int rc_simd_report(char *buf, int cap) {
    int bad = 0, at = 0;
    if (cap < 1) return 0;
    rc_init();
#if defined(RC_AVX2)
    const char *isa = "avx2";
#elif defined(__ARM_FEATURE_DOTPROD)
    const char *isa = "neon+dotprod";
#else
    const char *isa = "neon";
#endif
    buf[0] = 0;
    sk_put(buf, cap, &at, isa);
    for (int i = 0; i < SK_COUNT; i++) {
        const int st = sk_st[i];
        if (st == ST_FAIL) bad++;
        sk_put(buf, cap, &at, " ");
        sk_put(buf, cap, &at, SK_TAB[i].name);
        sk_put(buf, cap, &at, st == ST_ON ? "=on" : st == ST_FAIL ? "=fail" : st == ST_OFF ? "=off" : "=plain");
    }
#ifdef RC_NEON
    /* the NEON row kernels are built to give the twin's answer exactly */
    sk_put(buf, cap, &at, g_rows_differ == 0 ? " rows_to_the_bit=1" : " rows_to_the_bit=0");
#endif
    return bad;
}

#else   /* the portable build: there is nothing to check */

RC_API int rc_simd_selfcheck(void) { return 0; }
RC_API int rc_simd_stress(int rounds) { (void)rounds; return 0; }
RC_API void rc_simd_enable(int on) { (void)on; }
RC_API int rc_simd_break(const char *name, int on) { (void)name; (void)on; return -1; }
RC_API double rc_simd_worst(void) { return 0.0; }
RC_API int rc_simd_report(char *buf, int cap) {
    if (cap >= 5) memcpy(buf, "none", 5);
    else if (cap > 0) buf[0] = 0;
    return 0;
}

#endif
#endif
