/* The vocabulary head without computing all of it.
 *
 * The next token is picked from the best few scores (top-k), yet the head
 * multiplies every one of its rows, a quarter of a million of them, for
 * every token. Here each row also has a sketch: the row less the average
 * row, turned by a random rotation, and of that only the signs, one bit a
 * weight. Scoring the sketches says roughly where every word stands, and how
 * roughly is known: because the rotation is random, the error of a word's
 * rough score follows a bell curve whose width can be worked out from the
 * row. Words whose rough score is more than HS_SIGMA widths short of the
 * k-th best are left at their rough score; all others get the real row, by
 * the same kernel as ever, so their scores are the same to the bit.
 *
 * It is not a proof: a word that belongs in the best k is missed when its
 * error is beyond HS_SIGMA on the low side, 1.9 in 100 million per word.
 *
 * The random rotation with one bit a dimension, and its error bound, are
 * known from searching vector databases (RaBitQ, Gao & Long 2024), as is
 * adding up table look-ups for 32 rows at a time. */
#ifndef REVO_HEAD_H
#define REVO_HEAD_H

#define HS_SIGMA 5.5f
#define HS_ROUNDS 4
#define HS_KMAX 64
#define HS_RECENT 256

typedef struct {
    int type, E, p;                 /* p: the largest power of two within E */
    int64_t V, rb;
    const uint8_t *w;
    float *sign;                    /* [HS_ROUNDS][E], +1 or -1 */
    float *mu;                      /* [E], the average row */
    uint8_t *bits;                  /* [V/32][E/4][16] */
    float *c, *sg;                  /* per row: what a sum of signs is worth; the error's width */
    int k, n_recent, mode;          /* mode: 0 whichever is faster, 1 always the sketch */
    int32_t recent[HS_RECENT];
    int plain;                      /* the vector scan was wrong here: use the plain one */
    int trial; double t_full, t_sk; int off;
    int64_t calls, rows;            /* how often used, and real rows it computed */
} hsk;

/* x -> a random rotation of x. Each round: random signs, a Hadamard transform
 * over the first (then the last) p entries, and for widths that are not a
 * power of two the two halves mixed. Every step keeps lengths and angles. */
static void hs_fht(float *x, int n) {
    for (int h = 1; h < n; h *= 2)
        for (int i = 0; i < n; i += 2 * h)
            for (int j = i; j < i + h; j++) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b; x[j + h] = a - b;
            }
    const float s = 1.0f / sqrtf((float)n);
    for (int i = 0; i < n; i++) x[i] *= s;
}
static void hs_rotate(const hsk *s, float *x) {
    const int E = s->E;
    for (int r = 0; r < HS_ROUNDS; r++) {
        const float *g = s->sign + (size_t)r * (size_t)E;
        for (int i = 0; i < E; i++) x[i] *= g[i];
        hs_fht(r & 1 ? x + (E - s->p) : x, s->p);
        if (s->p < E)
            for (int i = 0; i < E / 2; i++) {
                const float a = x[i], b = x[i + E / 2];
                x[i] = (a + b) * 0.70710678f; x[i + E / 2] = (a - b) * 0.70710678f;
            }
    }
}

static int hs_row(const hsk *s, int64_t r, float *out) {
    const uint8_t *row = s->w + r * s->rb;
    if (s->type == -1) { memcpy(out, row, sizeof(float) * (size_t)s->E); return 0; }
    if (s->type < -1) return -1;
    return rc_dequant(s->type, row, s->E / rc_block_elems(s->type), out);
}

/* the average is taken over one row in HS_EACH: it only has to be close, since
 * the same vector is added back to every rough score */
#define HS_EACH 16
typedef struct { hsk *s; double *mu; xio_mutex *mx; int bad; } hs_bctx;
static void hs_mean(void *p, int64_t lo, int64_t hi) {
    hs_bctx *b = (hs_bctx *)p;
    const int E = b->s->E;
    float *t = (float *)malloc(sizeof(float) * (size_t)E);
    double *m = (double *)calloc((size_t)E, sizeof(double));
    int bad = !t || !m;
    for (int64_t r = lo; r < hi && !bad; r++) {
        bad = hs_row(b->s, r * HS_EACH, t) != 0;
        for (int i = 0; i < E; i++) m[i] += t[i];
    }
    xio_lock(b->mx);
    if (bad) b->bad = 1;
    else for (int i = 0; i < E; i++) b->mu[i] += m[i];
    xio_unlock(b->mx);
    free(t); free(m);
}
/* hs_rotate for 8 rows at once, x[i][row]: the same steps, each on 8 numbers */
#define HS_L 8
static void hs_fht8(float *x, int n) {
    for (int h = 1; h < n; h *= 2)
        for (int i = 0; i < n; i += 2 * h)
            for (int j = i; j < i + h; j++) {
                float *u = x + (size_t)j * HS_L, *v = x + (size_t)(j + h) * HS_L;
                for (int l = 0; l < HS_L; l++) {
                    const float a = u[l], b = v[l];
                    u[l] = a + b; v[l] = a - b;
                }
            }
    const float s = 1.0f / sqrtf((float)n);
    for (int i = 0; i < n * HS_L; i++) x[i] *= s;
}
static void hs_rotate8(const hsk *s, float *x) {
    const int E = s->E;
    for (int r = 0; r < HS_ROUNDS; r++) {
        const float *g = s->sign + (size_t)r * (size_t)E;
        for (int i = 0; i < E; i++)
            for (int l = 0; l < HS_L; l++) x[i * HS_L + l] *= g[i];
        hs_fht8(r & 1 ? x + (size_t)(E - s->p) * HS_L : x, s->p);
        if (s->p < E)
            for (int i = 0; i < E / 2 * HS_L; i++) {
                const float a = x[i], b = x[i + E / 2 * HS_L];
                x[i] = (a + b) * 0.70710678f; x[i + E / 2 * HS_L] = (a - b) * 0.70710678f;
            }
    }
}
static void hs_build(void *p, int64_t lo, int64_t hi) {      /* blocks of 32 rows */
    hs_bctx *b = (hs_bctx *)p;
    hsk *s = b->s;
    const int E = s->E;
    float *t = (float *)malloc(sizeof(float) * (size_t)E);
    float *q = (float *)_mm_malloc(sizeof(float) * (size_t)E * HS_L, 32);
    if (!t || !q) b->bad = 1;
    for (int64_t k = lo; k < hi && !b->bad; k++) {
        uint8_t *o = s->bits + (size_t)k * (size_t)E * 4;
        memset(o, 0, (size_t)E * 4);
        for (int i0 = 0; i0 < 32; i0 += HS_L) {
            for (int l = 0; l < HS_L; l++) {
                const int64_t r = k * 32 + i0 + l;
                if (r < s->V) { if (hs_row(s, r, t)) b->bad = 1; }
                else memcpy(t, s->mu, sizeof(float) * (size_t)E);
                for (int j = 0; j < E; j++) q[j * HS_L + l] = t[j] - s->mu[j];
            }
            hs_rotate8(s, q);
            float n2[HS_L] = {0}, l1[HS_L] = {0};
            for (int j = 0; j < E; j++)
                for (int l = 0; l < HS_L; l++) {
                    const float v = q[j * HS_L + l];
                    n2[l] += v * v; l1[l] += fabsf(v);
                }
            for (int l = 0; l < HS_L; l++) {
                const int64_t r = k * 32 + i0 + l;
                const double c = l1[l] > 0 ? (double)n2[l] / l1[l] : 0.0;
                const double e = (c * c * E - n2[l]) / E;
                s->c[r] = (float)c; s->sg[r] = (float)sqrt(e > 0 ? e : 0.0);
                const int i = i0 + l;
                for (int g = 0; g < E / 4; g++) {
                    int v = 0;
                    for (int j = 0; j < 4; j++) v |= (q[(g * 4 + j) * HS_L + l] >= 0) << j;
                    o[g * 16 + (i & 15)] |= (uint8_t)(i < 16 ? v : v << 4);
                }
            }
        }
    }
    free(t); _mm_free(q);
}

/* sum over the groups of lut[g][nibble], for 32 rows */
static void hs_scan_plain(const uint8_t *o, const uint8_t *lut, int G, uint32_t *sum) {
    memset(sum, 0, 32 * sizeof *sum);
    for (int g = 0; g < G; g++)
        for (int i = 0; i < 16; i++) {
            sum[i] += lut[g * 16 + (o[g * 16 + i] & 15)];
            sum[i + 16] += lut[g * 16 + (o[g * 16 + i] >> 4)];
        }
}
static void hs_scan(const uint8_t *o, const uint8_t *lut, int G, uint32_t *sum) {
#if defined(RC_AVX2)
    memset(sum, 0, 32 * sizeof *sum);
    const __m256i m4 = _mm256_set1_epi8(15), lo8 = _mm256_set1_epi16(255);
    for (int g = 0; g < G; ) {
        const int end = G - g > 512 ? g + 512 : G;      /* 256 sums of a byte fit in 16 bits */
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, b0 = a0, b1 = a0;
        for (; g < end; g += 2) {
            const __m256i v = _mm256_loadu_si256((const __m256i *)(o + g * 16));
            const __m256i l = _mm256_loadu_si256((const __m256i *)(lut + g * 16));
            const __m256i x = _mm256_shuffle_epi8(l, _mm256_and_si256(v, m4));
            const __m256i y = _mm256_shuffle_epi8(l, _mm256_and_si256(_mm256_srli_epi16(v, 4), m4));
            a0 = _mm256_add_epi16(a0, _mm256_and_si256(x, lo8));
            a1 = _mm256_add_epi16(a1, _mm256_srli_epi16(x, 8));
            b0 = _mm256_add_epi16(b0, _mm256_and_si256(y, lo8));
            b1 = _mm256_add_epi16(b1, _mm256_srli_epi16(y, 8));
        }
        uint16_t t[4][16];
        _mm256_storeu_si256((__m256i *)t[0], a0); _mm256_storeu_si256((__m256i *)t[1], a1);
        _mm256_storeu_si256((__m256i *)t[2], b0); _mm256_storeu_si256((__m256i *)t[3], b1);
        for (int i = 0; i < 8; i++) {
            sum[2 * i] += (uint32_t)t[0][i] + t[0][i + 8];
            sum[2 * i + 1] += (uint32_t)t[1][i] + t[1][i + 8];
            sum[2 * i + 16] += (uint32_t)t[2][i] + t[2][i + 8];
            sum[2 * i + 17] += (uint32_t)t[3][i] + t[3][i + 8];
        }
    }
#elif defined(RC_NEON)
    memset(sum, 0, 32 * sizeof *sum);
    const uint8x16_t m4 = vdupq_n_u8(15);
    for (int g = 0; g < G; ) {
        const int end = G - g > 256 ? g + 256 : G;
        uint16x8_t a0 = vdupq_n_u16(0), a1 = a0, b0 = a0, b1 = a0;
        for (; g < end; g++) {
            const uint8x16_t v = vld1q_u8(o + g * 16), l = vld1q_u8(lut + g * 16);
            const uint8x16_t x = vqtbl1q_u8(l, vandq_u8(v, m4)), y = vqtbl1q_u8(l, vshrq_n_u8(v, 4));
            a0 = vaddw_u8(a0, vget_low_u8(x)); a1 = vaddw_u8(a1, vget_high_u8(x));
            b0 = vaddw_u8(b0, vget_low_u8(y)); b1 = vaddw_u8(b1, vget_high_u8(y));
        }
        uint16_t t[32];
        vst1q_u16(t, a0); vst1q_u16(t + 8, a1); vst1q_u16(t + 16, b0); vst1q_u16(t + 24, b1);
        for (int i = 0; i < 32; i++) sum[i] += t[i];
    }
#else
    hs_scan_plain(o, lut, G, sum);
#endif
}

RC_API void rc_head_free(void *p) {
    hsk *s = (hsk *)p;
    if (!s) return;
    free(s->sign); free(s->mu); free(s->c); free(s->sg); _mm_free(s->bits); free(s);
}

/* A sketch of the head `w`, or NULL (too narrow, a format it cannot read, no
 * memory). Takes E/8 bytes a word. w must outlive it. */
RC_API void *rc_head_new(int type, const uint8_t *w, int64_t V, int64_t E) {
    if (!w || V < 1024 || E < 256 || E % 8 || E > (1 << 16) || type < -1) return NULL;
    if (type >= 0 && (!elems_any(type) || E % elems_any(type))) return NULL;
    rc_init();
    hsk *s = (hsk *)calloc(1, sizeof *s);
    if (!s) return NULL;
    s->type = type; s->w = w; s->V = V; s->E = (int)E; s->rb = row_bytes_any(type, E);
    for (s->p = 1; s->p * 2 <= E; ) s->p *= 2;
    const int64_t nb = (V + 31) / 32;
    s->sign = (float *)malloc(sizeof(float) * HS_ROUNDS * (size_t)E);
    s->mu = (float *)malloc(sizeof(float) * (size_t)E);
    s->c = (float *)calloc((size_t)nb * 32, sizeof(float));
    s->sg = (float *)calloc((size_t)nb * 32, sizeof(float));
    s->bits = (uint8_t *)_mm_malloc((size_t)nb * (size_t)E * 4, 64);
    double *mu = (double *)calloc((size_t)E, sizeof(double));
    hs_bctx b = { s, mu, NULL, 0 };
    if (!s->sign || !s->mu || !s->c || !s->sg || !s->bits || !mu) b.bad = 1;
    if (!b.bad) {
        uint64_t z = 0x9E3779B97F4A7C15ull;              /* the same rotation every time */
        for (size_t i = 0; i < HS_ROUNDS * (size_t)E; i++) {
            z ^= z << 13; z ^= z >> 7; z ^= z << 17;
            s->sign[i] = (z >> 40) & 1 ? 1.0f : -1.0f;
        }
        xio_mutex mx;
#if defined(_WIN32)
        InitializeCriticalSection(&mx);
#else
        pthread_mutex_init(&mx, NULL);
#endif
        b.mx = &mx;
        rc_pfor(V / HS_EACH, 64, hs_mean, &b);
        for (int i = 0; i < E; i++) s->mu[i] = (float)(mu[i] / (double)(V / HS_EACH));
        if (!b.bad) rc_pfor(nb, 32, hs_build, &b);
#if defined(_WIN32)
        DeleteCriticalSection(&mx);
#else
        pthread_mutex_destroy(&mx);
#endif
    }
    free(mu);
    if (b.bad) { rc_head_free(s); return NULL; }
    /* like every vector kernel here, the scan is compared with its plain
     * twin before it is used */
    uint8_t *lut = (uint8_t *)malloc((size_t)E * 4);
    if (lut) {
        for (int i = 0; i < E * 4; i++) lut[i] = (uint8_t)(i % 7 == 0 ? 255 : i * 151 + (i >> 8));
        uint32_t u[32], v[32];
        hs_scan(s->bits, lut, (int)E / 4, u); hs_scan_plain(s->bits, lut, (int)E / 4, v);
        s->plain = memcmp(u, v, sizeof u) != 0;
        free(lut);
    } else s->plain = 1;
    return s;
}

/* What the next scores are for: the best k words, when words in `recent` may
 * still be moved down (never up). k = 0: every score is wanted. */
RC_API void rc_head_want(void *p, int k, const int32_t *recent, int n, int mode) {
    hsk *s = (hsk *)p;
    if (!s) return;
    s->k = k >= 1 && k <= HS_KMAX && n <= HS_RECENT ? k : 0;
    s->mode = mode; s->n_recent = 0;
    for (int i = 0; s->k && i < n; i++)
        if (recent[i] >= 0 && recent[i] < s->V) s->recent[s->n_recent++] = recent[i];
}
/* out: [passes that used it, real rows computed in them, 1 if found slower and
 * switched off, full ms, sketch ms] */
RC_API void rc_head_stats(const void *p, double *out) {
    const hsk *s = (const hsk *)p;
    memset(out, 0, 5 * sizeof(double));
    if (!s) return;
    out[0] = (double)s->calls; out[1] = (double)s->rows; out[2] = s->off;
    out[3] = s->t_full * 1e3; out[4] = s->t_sk * 1e3;
}

typedef struct { const hsk *s; const uint8_t *lut; float base, low, step; float *y; } hs_sctx;
static void hs_srun(void *p, int64_t lo, int64_t hi) {
    const hs_sctx *c = (const hs_sctx *)p;
    const hsk *s = c->s;
    for (int64_t k = lo; k < hi; k++) {
        uint32_t u[32];
        const uint8_t *o = s->bits + (size_t)k * (size_t)s->E * 4;
        if (s->plain) hs_scan_plain(o, c->lut, s->E / 4, u); else hs_scan(o, c->lut, s->E / 4, u);
        const int64_t r0 = k * 32, n = s->V - r0 < 32 ? s->V - r0 : 32;
        for (int64_t i = 0; i < n; i++)
            c->y[r0 + i] = s->c[r0 + i] * (c->low + c->step * (float)u[i]) + c->base;
    }
}
typedef struct { const hsk *s; const qvec *v; const int32_t *id; float *y; } hs_rctx;
static void hs_rrun(void *p, int64_t lo, int64_t hi) {
    const hs_rctx *c = (const hs_rctx *)p;
    for (int64_t i = lo; i < hi; i++)
        c->y[c->id[i]] = row_dot_any(c->s->type, c->s->w + c->id[i] * c->s->rb, c->s->E, c->v);
}

/* 1 when y holds the scores, 0 when the whole head has to be computed */
static int hs_try(hsk *s, const float *x, float *y, qvec *qv) {
    const int E = s->E, G = E / 4, K = s->k;
    if (s->V < 8 * HS_KMAX + s->n_recent) return 0;
    int done = 0;
    float *h = (float *)malloc(sizeof(float) * (size_t)E);
    uint8_t *lut = (uint8_t *)malloc((size_t)G * 16);
    const int64_t most = s->V * 3 / 10;
    int32_t *id = (int32_t *)malloc(sizeof(int32_t) * (size_t)most);
    if (!h || !lut || !id) goto out;
    memcpy(h, x, sizeof(float) * (size_t)E);
    hs_rotate(s, h);
    double n2 = 0, base = 0, low = 0;
    float span = 0;
    for (int i = 0; i < E; i++) { n2 += (double)h[i] * h[i]; base += (double)x[i] * s->mu[i]; }
    for (int g = 0; g < G; g++) {
        const float a = fabsf(h[4*g]) + fabsf(h[4*g+1]) + fabsf(h[4*g+2]) + fabsf(h[4*g+3]);
        low -= a;
        if (2 * a > span) span = 2 * a;
    }
    if (!isfinite(n2) || !isfinite(base) || !(span > 0)) goto out;
    const float step = span / 255.0f;
    for (int g = 0; g < G; g++) {
        const float a = fabsf(h[4*g]) + fabsf(h[4*g+1]) + fabsf(h[4*g+2]) + fabsf(h[4*g+3]);
        for (int v = 0; v < 16; v++) {
            float t = a;
            for (int j = 0; j < 4; j++) t += (v >> j) & 1 ? h[4*g+j] : -h[4*g+j];
            const int q = (int)(t / step + 0.5f);
            lut[g * 16 + v] = (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q);
        }
    }
    hs_sctx sc = { s, lut, (float)base, (float)low, step, y };
    rc_pfor((s->V + 31) / 32, 64, hs_srun, &sc);

    if (quantize_for(s->type, x, E, qv)) goto out;
    hs_rctx rx = { s, qv, id, y };
    /* a score the k-th best is sure to reach: the k-th best of the real
     * scores of the words that look best, leaving recent ones out */
    float keep[HS_RECENT];
    for (int i = 0; i < s->n_recent; i++) keep[i] = y[s->recent[i]];
    for (int i = 0; i < s->n_recent; i++) y[s->recent[i]] = -INFINITY;
    const int M = 4 * K;
    if (rc_topk(y, s->V, M, id) != M) goto out;
    for (int i = s->n_recent - 1; i >= 0; i--) y[s->recent[i]] = keep[i];
    float est[4 * HS_KMAX], real[4 * HS_KMAX];
    for (int i = 0; i < M; i++) est[i] = y[id[i]];
    hs_rrun(&rx, 0, M);
    int32_t at[HS_KMAX];
    for (int i = 0; i < M; i++) { real[i] = y[id[i]]; y[id[i]] = est[i]; }
    if (rc_topk(real, M, K, at) != K) goto out;
    float thr = INFINITY;
    for (int i = 0; i < K; i++) if (real[at[i]] < thr) thr = real[at[i]];

    const float len = HS_SIGMA * (float)sqrt(n2);
    const float rnd = HS_SIGMA * step * sqrtf((float)G / 12.0f);     /* the table's rounding */
    int64_t n = 0;
    for (int64_t r = 0; r < s->V; r++)
        if (y[r] + len * s->sg[r] + rnd * s->c[r] >= thr) {
            if (n == most) goto out;                    /* nothing stands out: do it all */
            id[n++] = (int32_t)r;
        }
    rc_pfor(n, 32, hs_rrun, &rx);
    for (int i = 0; i < s->n_recent; i++)
        y[s->recent[i]] = row_dot_any(s->type, s->w + s->recent[i] * s->rb, E, qv);
    s->calls++; s->rows += n;
    done = 1;
out:
    free(h); free(lut); free(id);
    return done;
}

/* The head's scores for one input. Without a sketch, or when all scores are
 * wanted, exactly mat_mul. Otherwise the first few passes time both ways and
 * the slower one is dropped. */
static int head_mul(void *p, int type, const uint8_t *w, int64_t rows, int64_t cols,
                    const float *x, float *y, qvec *qv) {
    hsk *s = (hsk *)p;
    if (!s || !s->k || s->off || s->w != w || s->V != rows || s->E != cols)
        return mat_mul(type, w, rows, cols, x, y, qv);
    const int timing = !s->mode && s->trial < 8;
    const double t0 = rc_now();
    if (!(timing && (s->trial & 1)) && hs_try(s, x, y, qv)) {
        const double t = rc_now() - t0;
        if (timing && (s->t_sk == 0 || t < s->t_sk)) s->t_sk = t;
    } else {
        const int rc = mat_mul(type, w, rows, cols, x, y, qv);
        const double t = rc_now() - t0;
        if (rc) return rc;
        if (timing && (s->trial & 1) && (s->t_full == 0 || t < s->t_full)) s->t_full = t;
    }
    if (timing && ++s->trial == 8 && !(s->t_sk > 0 && s->t_sk < s->t_full)) s->off = 1;
    return 0;
}
/* For tests and timing. */
RC_API int rc_head_mul(void *p, int type, const uint8_t *w, int64_t rows, int64_t cols,
                       const float *x, float *y) {
    qvec qv;
    if (!qvec_alloc(&qv, cols)) { qvec_free(&qv); return -1; }
    const int rc = head_mul(p, type, w, rows, cols, x, y, &qv);
    qvec_free(&qv);
    return rc;
}
#endif
