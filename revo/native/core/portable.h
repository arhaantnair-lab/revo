/* Plain-C versions of the core's primitives, for CPUs without AVX2
 * (Apple Silicon, ARM Linux, old x86). Same results as the AVX2 ones; the
 * loops are written so the compiler can vectorise them for whatever the
 * machine has (NEON on ARM). */
#ifndef REVO_PORTABLE_H
#define REVO_PORTABLE_H

#define _mm_malloc(n, a) malloc(n)
#define _mm_free(p) free(p)

typedef struct {
    int8_t  q[256];
    int16_t sc[16];
    int16_t mn[16];
    float   mult;
    float   mmult;
} ublock;

static inline float h2f(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {
            int e = -1;
            do { e++; man <<= 1; } while (!(man & 0x400));
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | ((man & 0x3ff) << 13);
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | (man << 13);
    else bits = sign | ((exp + 112) << 23) | (man << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline float fexpf(float x) { return expf(x); }
static inline float siluf(float g) { return g / (1.0f + expf(-g)); }

RC_API void rc_exp(const float *x, int64_t n, float *y) {
    for (int64_t i = 0; i < n; i++) y[i] = fexpf(x[i]);
}

static inline void put8(int8_t *dst, const uint8_t *grid, uint8_t signs) {
    for (int j = 0; j < 8; j++)
        dst[j] = (int8_t)((signs >> j) & 1 ? -(int)grid[j] : (int)grid[j]);
}

static void unpack_iq2_xs(const uint8_t *p, ublock *u) {
    const uint8_t *qs = p + 2, *scales = p + 66;
    u->mult = h2f(p) * 0.125f; u->mmult = 0.0f;
    for (int ib = 0; ib < 8; ib++) {
        u->sc[2 * ib]     = (int16_t)(2 * (scales[ib] & 0xf) + 1);
        u->sc[2 * ib + 1] = (int16_t)(2 * (scales[ib] >> 4) + 1);
        for (int l = 0; l < 4; l++) {
            uint16_t v;
            memcpy(&v, qs + 2 * (4 * ib + l), 2);
            put8(u->q + 32 * ib + 8 * l, (const uint8_t *)(iq2xs_grid + (v & 511)),
                 ksigns_iq2xs[v >> 9]);
        }
    }
}

static void unpack_iq2_s(const uint8_t *p, ublock *u) {
    const uint8_t *qs = p + 2, *signs = p + 34, *qh = p + 66, *scales = p + 74;
    u->mult = h2f(p) * 0.125f; u->mmult = 0.0f;
    for (int ib = 0; ib < 8; ib++) {
        u->sc[2 * ib]     = (int16_t)(2 * (scales[ib] & 0xf) + 1);
        u->sc[2 * ib + 1] = (int16_t)(2 * (scales[ib] >> 4) + 1);
        for (int l = 0; l < 4; l++) {
            int idx = qs[4 * ib + l] | ((qh[ib] << (8 - 2 * l)) & 0x300);
            put8(u->q + 32 * ib + 8 * l, (const uint8_t *)(iq2s_grid + idx),
                 signs[4 * ib + l]);
        }
    }
}

static void unpack_iq3_xxs(const uint8_t *p, ublock *u) {
    const uint8_t *qs = p + 2, *sas = p + 66;
    u->mult = h2f(p) * 0.25f; u->mmult = 0.0f;
    for (int ib = 0; ib < 8; ib++) {
        uint32_t aux;
        memcpy(&aux, sas + 4 * ib, 4);
        int16_t s = (int16_t)(2 * (aux >> 28) + 1);
        u->sc[2 * ib] = s; u->sc[2 * ib + 1] = s;
        for (int l = 0; l < 4; l++) {
            uint8_t g[8];
            memcpy(g, iq3xxs_grid + qs[8 * ib + 2 * l], 4);
            memcpy(g + 4, iq3xxs_grid + qs[8 * ib + 2 * l + 1], 4);
            put8(u->q + 32 * ib + 8 * l, g, ksigns_iq2xs[(aux >> (7 * l)) & 127]);
        }
    }
}

static void unpack_iq3_s(const uint8_t *p, ublock *u) {
    const uint8_t *qs = p + 2, *qh = p + 66, *signs = p + 74, *scales = p + 106;
    u->mult = h2f(p); u->mmult = 0.0f;
    for (int ib = 0; ib < 8; ib++) {
        uint8_t s = scales[ib / 2];
        int16_t sv = (int16_t)(1 + 2 * ((ib & 1) ? (s >> 4) : (s & 0xf)));
        u->sc[2 * ib] = sv; u->sc[2 * ib + 1] = sv;
        for (int l = 0; l < 4; l++) {
            int i1 = qs[8 * ib + 2 * l]     | ((qh[ib] << (8 - 2 * l)) & 256);
            int i2 = qs[8 * ib + 2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256);
            uint8_t g[8];
            memcpy(g, iq3s_grid + i1, 4);
            memcpy(g + 4, iq3s_grid + i2, 4);
            put8(u->q + 32 * ib + 8 * l, g, signs[4 * ib + l]);
        }
    }
}

static void unpack_iq4_xs(const uint8_t *p, ublock *u) {
    uint16_t scales_h;
    memcpy(&scales_h, p + 2, 2);
    const uint8_t *scales_l = p + 4, *qs = p + 8;
    u->mult = h2f(p); u->mmult = 0.0f;
    for (int ib = 0; ib < 8; ib++) {
        int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf)
               | (((scales_h >> (2 * ib)) & 3) << 4);
        u->sc[2 * ib] = (int16_t)(ls - 32); u->sc[2 * ib + 1] = (int16_t)(ls - 32);
        for (int j = 0; j < 16; j++) {
            u->q[32 * ib + j]      = kvalues_iq4nl[qs[16 * ib + j] & 0xf];
            u->q[32 * ib + 16 + j] = kvalues_iq4nl[qs[16 * ib + j] >> 4];
        }
    }
}

static inline void scale_min_k4(int j, const uint8_t *q, int16_t *d, int16_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (int16_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (int16_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void k4_scales(const uint8_t *p, ublock *u) {
    u->mult = h2f(p); u->mmult = -h2f(p + 2);
    for (int j = 0; j < 8; j++) {
        int16_t s, m;
        scale_min_k4(j, p + 4, &s, &m);
        u->sc[2 * j] = s; u->sc[2 * j + 1] = s;
        u->mn[2 * j] = m; u->mn[2 * j + 1] = m;
    }
}

static void unpack_q4_k(const uint8_t *p, ublock *u) {
    const uint8_t *qs = p + 16;
    k4_scales(p, u);
    for (int c = 0; c < 4; c++)
        for (int l = 0; l < 32; l++) {
            u->q[64 * c + l]      = (int8_t)(qs[32 * c + l] & 0xf);
            u->q[64 * c + 32 + l] = (int8_t)(qs[32 * c + l] >> 4);
        }
}

static void unpack_q5_k(const uint8_t *p, ublock *u) {
    const uint8_t *qh = p + 16, *ql = p + 48;
    k4_scales(p, u);
    for (int c = 0; c < 4; c++)
        for (int l = 0; l < 32; l++) {
            u->q[64 * c + l]      = (int8_t)((ql[32 * c + l] & 0xf) + ((qh[l] >> (2 * c)) & 1 ? 16 : 0));
            u->q[64 * c + 32 + l] = (int8_t)((ql[32 * c + l] >> 4) + ((qh[l] >> (2 * c + 1)) & 1 ? 16 : 0));
        }
}

static void unpack_q6_k(const uint8_t *p, ublock *u) {
    const uint8_t *ql = p, *qh = p + 128;
    const int8_t *scales = (const int8_t *)(p + 192);
    u->mult = h2f(p + 208); u->mmult = 0.0f;
    for (int g = 0; g < 16; g++) u->sc[g] = scales[g];
    for (int n = 0; n < 2; n++) {
        const uint8_t *a = ql + 64 * n, *h = qh + 32 * n;
        int8_t *o = u->q + 128 * n;
        for (int l = 0; l < 32; l++) {
            o[l]      = (int8_t)(((a[l] & 0xf)      | (((h[l] >> 0) & 3) << 4)) - 32);
            o[l + 32] = (int8_t)(((a[l + 32] & 0xf) | (((h[l] >> 2) & 3) << 4)) - 32);
            o[l + 64] = (int8_t)(((a[l] >> 4)       | (((h[l] >> 4) & 3) << 4)) - 32);
            o[l + 96] = (int8_t)(((a[l + 32] >> 4)  | (((h[l] >> 6) & 3) << 4)) - 32);
        }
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

static void quantize_x(const float *x, int64_t n, int8_t *xq, float *xs, int16_t *bs) {
    for (int64_t b = 0; b < n / 256; b++) {
        const float *xb = x + b * 256;
        int8_t *qb = xq + b * 256;
        int16_t *sb = bs + b * 16;
        float amax = 0.0f;
        for (int j = 0; j < 256; j++) { float a = fabsf(xb[j]); if (a > amax) amax = a; }
        if (!(amax > 0.0f) || !isfinite(amax)) {
            memset(qb, 0, 256); memset(sb, 0, 32); xs[b] = 0.0f;
            continue;
        }
        const float inv = 127.0f / amax;
        for (int j = 0; j < 256; j++) qb[j] = (int8_t)lrintf(xb[j] * inv);
        for (int g = 0; g < 16; g++) {
            int s = 0;
            for (int j = 0; j < 16; j++) s += qb[g * 16 + j];
            sb[g] = (int16_t)s;
        }
        xs[b] = amax / 127.0f;
    }
}

static inline int32_t block_idot(const ublock *u, const int8_t *xq) {
    int32_t acc = 0;
    for (int g = 0; g < 16; g++) {
        int32_t s = 0;
        for (int j = 0; j < 16; j++) s += (int32_t)u->q[16 * g + j] * (int32_t)xq[16 * g + j];
        acc += s * u->sc[g];
    }
    return acc;
}

static inline int32_t min_term(const ublock *u, const int16_t *bs) {
    int32_t acc = 0;
    for (int g = 0; g < 16; g++) acc += (int32_t)u->mn[g] * (int32_t)bs[g];
    return acc;
}

static inline int32_t idot8(const int8_t *a, const int8_t *b, int n) {
    int32_t s = 0;
    for (int j = 0; j < n; j++) s += (int32_t)a[j] * (int32_t)b[j];
    return s;
}

static float *score_alloc(int64_t n) { return (float *)malloc(sizeof(float) * (size_t)(n + 16)); }
static void score_free(float *p) { free(p); }

/* sc[t] = exp(sc[t] - mx); returns the sum */
static float exp_sub_sum(float *sc, int64_t T, float mx) {
    float sum = 0.0f;
    for (int64_t t = 0; t < T; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
    return sum;
}

/* o[d] = sum_t w[t] * v[t][d], values int8 spaced `step` bytes apart */
static inline float idot16(const int16_t *a, const int16_t *b, int n) {
    float s = 0.0f;
    for (int j = 0; j < n; j += 4) {
        int64_t t = 0;
        for (int i = 0; i < 4; i++) t += (int32_t)a[j + i] * (int32_t)b[j + i];
        s += (float)t;
    }
    return s;
}
static void mix_values(const float *w, int64_t T, const int16_t *vb, size_t step,
                       int hd, float *o) {
    for (int d = 0; d < hd; d++) o[d] = 0.0f;
    for (int64_t t = 0; t < T; t++) {
        const float c = w[t];
        const int16_t *vt = vb + (size_t)t * step;
        for (int d = 0; d < hd; d++) o[d] += c * (float)vt[d];
    }
}

static void rms_norm(const float *x, const float *w, int n, float eps, float *y) {
    float ss = 0.0f;
    for (int j = 0; j < n; j++) ss += x[j] * x[j];
    const float sc = 1.0f / sqrtf(ss / (float)n + eps);
    for (int j = 0; j < n; j++) y[j] = x[j] * sc * w[j];
}

static float dotf(const float *a, const float *b, int n) {
    float s = 0.0f;
    for (int j = 0; j < n; j++) s += a[j] * b[j];
    return s;
}

#endif
