/* NEON kernels, for 64-bit ARM (Apple silicon, ARM Linux).
 *
 * These have never been run on a real ARM processor: they were written on an
 * x86 machine, compiled for ARM with a cross-compiler, and run only under an
 * instruction-level emulator. So nothing here is trusted. When the core loads,
 * every kernel in this file is given the same made-up inputs as its plain-C
 * twin in portable.h, and one that does not give the same answer is switched
 * off for good, its work going to the twin instead (selfcheck.h). A mistake
 * in this file can cost speed; it cannot change a token.
 *
 * To make that check as sharp as it can be, the row kernels are built to
 * give the twin's answer to the bit, not just nearly: a block's product is
 * finished in whole numbers, which have one right answer, and the few float
 * steps that follow are the twin's own, in the twin's order.
 *
 * Kept simple on purpose. One idea carries nearly all of it: sixteen weights
 * are put in a register as signed bytes, straight from the file's bits, and
 * multiplied into sixteen bytes of the input (n_dot16). With the dot-product
 * instruction (every Apple chip has it) that is one instruction. */
#ifndef REVO_NEON_H
#define REVO_NEON_H

/* four partial sums of w . x over sixteen bytes; only their total is used.
 * Nothing overflows: a product is at most 128 * 127, a partial sum four of
 * those. */
static inline int32x4_t n_dot16(int8x16_t w, int8x16_t x) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(vdupq_n_s32(0), w, x);
#else
    const int16x8_t lo = vmull_s8(vget_low_s8(w), vget_low_s8(x));
    const int16x8_t hi = vmull_s8(vget_high_s8(w), vget_high_s8(x));
    return vaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi));
#endif
}

/* the same over 32 weights that share a scale */
static inline int32x4_t n_dot32(int8x16_t w0, int8x16_t w1, const int8_t *x) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(x)), w1, vld1q_s8(x + 16));
#else
    return vaddq_s32(n_dot16(w0, vld1q_s8(x)), n_dot16(w1, vld1q_s8(x + 16)));
#endif
}

/* two bytes of sign bits -> sixteen bytes, 0xFF where the bit is set: bit j
 * of s0 is byte j, bit j of s1 is byte 8 + j */
static inline uint8x16_t n_signs(uint8_t s0, uint8_t s1) {
    static const uint8_t bit[16] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
    return vtstq_u8(vcombine_u8(vdup_n_u8(s0), vdup_n_u8(s1)), vld1q_u8(bit));
}

/* magnitudes g, negated where m is 0xFF */
static inline int8x16_t n_neg(uint8x16_t g, uint8x16_t m) {
    return vreinterpretq_s8_u8(vsubq_u8(veorq_u8(g, m), m));
}

/* table entries side by side, lowest byte first, as they lie in memory */
static inline uint8x16_t n_g64(uint64_t a, uint64_t b) {
    return vcombine_u8(vcreate_u8(a), vcreate_u8(b));
}
static inline uint8x16_t n_g32(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return vcombine_u8(vcreate_u8((uint64_t)a | ((uint64_t)b << 32)),
                       vcreate_u8((uint64_t)c | ((uint64_t)d << 32)));
}

/* ----------------------------------------------- one unpacked block (any format) */

static inline int32_t v_block_idot(const ublock *u, const int8_t *xq) {
    int32x4_t acc = vdupq_n_s32(0);
    for (int g = 0; g < 16; g++)
        acc = vmlaq_n_s32(acc, n_dot16(vld1q_s8(u->q + 16 * g), vld1q_s8(xq + 16 * g)),
                          (int32_t)u->sc[g]);
    return vaddvq_s32(acc);
}

static inline int32_t v_min_term(const ublock *u, const int16_t *bs) {
    int32x4_t acc = vmull_s16(vld1_s16(u->mn), vld1_s16(bs));
    acc = vmlal_s16(acc, vld1_s16(u->mn + 4), vld1_s16(bs + 4));
    acc = vmlal_s16(acc, vld1_s16(u->mn + 8), vld1_s16(bs + 8));
    acc = vmlal_s16(acc, vld1_s16(u->mn + 12), vld1_s16(bs + 12));
    return vaddvq_s32(acc);
}

/* ------------------------------------------------------------ activations */

/* x -> int8 with one scale per 256 and the sum of every 16: quantize_x */
static void v_quantize_x(const float *x, int64_t n, int8_t *xq, float *xs, int16_t *bs) {
    for (int64_t b = 0; b < n / 256; b++) {
        const float *xb = x + b * 256;
        int8_t *qb = xq + b * 256;
        int16_t *sb = bs + b * 16;
        float32x4_t mx = vdupq_n_f32(0.0f);
        for (int j = 0; j < 256; j += 4)
            mx = vmaxnmq_f32(mx, vabsq_f32(vld1q_f32(xb + j)));   /* a NaN is passed over, as in C */
        const float amax = vmaxnmvq_f32(mx);
        if (!(amax > 0.0f) || !isfinite(amax)) {
            memset(qb, 0, 256); memset(sb, 0, 32); xs[b] = 0.0f;
            continue;
        }
        const float inv = 127.0f / amax;
        for (int j = 0; j < 256; j += 8) {
            /* to the nearest whole number, halves to even: what lrintf does */
            const int32x4_t i0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + j), inv));
            const int32x4_t i1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(xb + j + 4), inv));
            vst1_s8(qb + j, vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))));
        }
        for (int g = 0; g < 16; g++) sb[g] = vaddlvq_s8(vld1q_s8(qb + 16 * g));
        xs[b] = amax / 127.0f;
    }
}

/* ------------------------------------- a block's weights, from the file's bits */

/* Q4_K / Q5_K: w[2k], w[2k+1] are weights [32k, 32k+32); sc[k] and mn[k] their
 * scale and offset */
static inline void n_k4_scales(const uint8_t *p, int32_t *sc, int32_t *mn) {
    for (int j = 0; j < 8; j++) {
        int16_t s, m;
        pc_scale_min_k4(j, p + 4, &s, &m);
        sc[j] = s; mn[j] = m;
    }
}
static inline void n_w_q4_k(const uint8_t *p, int8x16_t *w) {
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    for (int c = 0; c < 4; c++) {
        const uint8x16_t a = vld1q_u8(p + 16 + 32 * c), b = vld1q_u8(p + 16 + 32 * c + 16);
        w[4 * c]     = vreinterpretq_s8_u8(vandq_u8(a, m4));
        w[4 * c + 1] = vreinterpretq_s8_u8(vandq_u8(b, m4));
        w[4 * c + 2] = vreinterpretq_s8_u8(vshrq_n_u8(a, 4));
        w[4 * c + 3] = vreinterpretq_s8_u8(vshrq_n_u8(b, 4));
    }
}
static inline void n_w_q5_k(const uint8_t *p, int8x16_t *w) {
    const uint8x16_t m4 = vdupq_n_u8(0x0f), b16 = vdupq_n_u8(16);
    const uint8x16_t h0 = vld1q_u8(p + 16), h1 = vld1q_u8(p + 32);
    for (int c = 0; c < 4; c++) {
        const uint8x16_t a = vld1q_u8(p + 48 + 32 * c), b = vld1q_u8(p + 48 + 32 * c + 16);
        /* the fifth bit of weight l of this 64 is bit 2c (low nibbles) or
         * 2c + 1 (high nibbles) of byte l of the bit planes */
        const uint8x16_t lo = vdupq_n_u8((uint8_t)(1u << (2 * c)));
        const uint8x16_t hi = vdupq_n_u8((uint8_t)(2u << (2 * c)));
        w[4 * c]     = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(a, m4), vandq_u8(vtstq_u8(h0, lo), b16)));
        w[4 * c + 1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b, m4), vandq_u8(vtstq_u8(h1, lo), b16)));
        w[4 * c + 2] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(a, 4), vandq_u8(vtstq_u8(h0, hi), b16)));
        w[4 * c + 3] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b, 4), vandq_u8(vtstq_u8(h1, hi), b16)));
    }
}
/* Q6_K: w[g] is weights [16g, 16g+16), with the 32 already taken off */
static inline void n_w_q6_k(const uint8_t *p, int8x16_t *w) {
    const uint8x16_t m4 = vdupq_n_u8(0x0f), m2 = vdupq_n_u8(3);
    const int8x16_t off = vdupq_n_s8(32);
    for (int n = 0; n < 2; n++)
        for (int half = 0; half < 2; half++) {
            const uint8x16_t la = vld1q_u8(p + 64 * n + 16 * half);
            const uint8x16_t lb = vld1q_u8(p + 64 * n + 32 + 16 * half);
            const uint8x16_t h = vld1q_u8(p + 128 + 32 * n + 16 * half);
            const uint8x16_t q1 = vorrq_u8(vandq_u8(la, m4), vshlq_n_u8(vandq_u8(h, m2), 4));
            const uint8x16_t q2 = vorrq_u8(vandq_u8(lb, m4),
                                           vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), m2), 4));
            const uint8x16_t q3 = vorrq_u8(vshrq_n_u8(la, 4),
                                           vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), m2), 4));
            const uint8x16_t q4 = vorrq_u8(vshrq_n_u8(lb, 4), vshlq_n_u8(vshrq_n_u8(h, 6), 4));
            w[8 * n + half]     = vsubq_s8(vreinterpretq_s8_u8(q1), off);
            w[8 * n + 2 + half] = vsubq_s8(vreinterpretq_s8_u8(q2), off);
            w[8 * n + 4 + half] = vsubq_s8(vreinterpretq_s8_u8(q3), off);
            w[8 * n + 6 + half] = vsubq_s8(vreinterpretq_s8_u8(q4), off);
        }
}

/* --------------------------- a block against one vector, in whole numbers.
 * nb_X(p, x) is pc_block_idot of pc_unpack_X(p), and *mt its pc_min_term. */

static inline int32_t n_k45_dot(const int8x16_t *w, const int32_t *sc, const int32_t *mn,
                                const int8_t *x, const int16_t *bs, int32_t *mt) {
    int32x4_t acc = vdupq_n_s32(0);
    int32_t m = 0;
    for (int k = 0; k < 8; k++) {
        acc = vmlaq_n_s32(acc, n_dot32(w[2 * k], w[2 * k + 1], x + 32 * k), sc[k]);
        m += mn[k] * ((int32_t)bs[2 * k] + (int32_t)bs[2 * k + 1]);
    }
    *mt = m;
    return vaddvq_s32(acc);
}
static inline int32_t n_q6_dot(const int8x16_t *w, const int8_t *sc, const int8_t *x) {
    int32x4_t acc = vdupq_n_s32(0);
    for (int g = 0; g < 16; g++)
        acc = vmlaq_n_s32(acc, n_dot16(w[g], vld1q_s8(x + 16 * g)), (int32_t)sc[g]);
    return vaddvq_s32(acc);
}

static inline int32_t nb_q4_k(const uint8_t *p, const int8_t *x, const int16_t *bs, int32_t *mt) {
    int8x16_t w[16];
    int32_t sc[8], mn[8];
    n_k4_scales(p, sc, mn);
    n_w_q4_k(p, w);
    return n_k45_dot(w, sc, mn, x, bs, mt);
}
static inline int32_t nb_q5_k(const uint8_t *p, const int8_t *x, const int16_t *bs, int32_t *mt) {
    int8x16_t w[16];
    int32_t sc[8], mn[8];
    n_k4_scales(p, sc, mn);
    n_w_q5_k(p, w);
    return n_k45_dot(w, sc, mn, x, bs, mt);
}
static inline int32_t nb_q6_k(const uint8_t *p, const int8_t *x) {
    int8x16_t w[16];
    n_w_q6_k(p, w);
    return n_q6_dot(w, (const int8_t *)(p + 192), x);
}

static inline int32_t nb_iq4_xs(const uint8_t *p, const int8_t *x) {
    uint16_t scales_h;
    memcpy(&scales_h, p + 2, 2);
    const uint8_t *scales_l = p + 4, *qs = p + 8;
    const int8x16_t tbl = vld1q_s8(kvalues_iq4nl);
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    int32x4_t acc = vdupq_n_s32(0);
    for (int ib = 0; ib < 8; ib++) {
        const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf)
                     | (((scales_h >> (2 * ib)) & 3) << 4);
        const uint8x16_t v = vld1q_u8(qs + 16 * ib);
        const int8x16_t w0 = vqtbl1q_s8(tbl, vandq_u8(v, m4));
        const int8x16_t w1 = vqtbl1q_s8(tbl, vshrq_n_u8(v, 4));
        acc = vmlaq_n_s32(acc, n_dot32(w0, w1, x + 32 * ib), (int32_t)(ls - 32));
    }
    return vaddvq_s32(acc);
}

static inline int32_t nb_iq2_xxs(const uint8_t *p, const int8_t *x) {
    int32x4_t acc = vdupq_n_s32(0);
    for (int ib = 0; ib < 8; ib++) {
        const uint8_t *q = p + 2 + 8 * ib;
        uint32_t aux;
        memcpy(&aux, q + 4, 4);
        const int8x16_t w0 = n_neg(n_g64(iq2xxs_grid[q[0]], iq2xxs_grid[q[1]]),
                                   n_signs(ksigns_iq2xs[aux & 127], ksigns_iq2xs[(aux >> 7) & 127]));
        const int8x16_t w1 = n_neg(n_g64(iq2xxs_grid[q[2]], iq2xxs_grid[q[3]]),
                                   n_signs(ksigns_iq2xs[(aux >> 14) & 127], ksigns_iq2xs[(aux >> 21) & 127]));
        acc = vmlaq_n_s32(acc, n_dot32(w0, w1, x + 32 * ib), (int32_t)(2 * (aux >> 28) + 1));
    }
    return vaddvq_s32(acc);
}

static inline int32_t nb_iq2_xs(const uint8_t *p, const int8_t *x) {
    const uint8_t *qs = p + 2, *scales = p + 66;
    int32x4_t acc = vdupq_n_s32(0);
    for (int ib = 0; ib < 8; ib++) {
        uint16_t v[4];
        memcpy(v, qs + 8 * ib, 8);
        const int8x16_t w0 = n_neg(n_g64(iq2xs_grid[v[0] & 511], iq2xs_grid[v[1] & 511]),
                                   n_signs(ksigns_iq2xs[v[0] >> 9], ksigns_iq2xs[v[1] >> 9]));
        const int8x16_t w1 = n_neg(n_g64(iq2xs_grid[v[2] & 511], iq2xs_grid[v[3] & 511]),
                                   n_signs(ksigns_iq2xs[v[2] >> 9], ksigns_iq2xs[v[3] >> 9]));
        acc = vmlaq_n_s32(acc, n_dot16(w0, vld1q_s8(x + 32 * ib)), (int32_t)(2 * (scales[ib] & 0xf) + 1));
        acc = vmlaq_n_s32(acc, n_dot16(w1, vld1q_s8(x + 32 * ib + 16)), (int32_t)(2 * (scales[ib] >> 4) + 1));
    }
    return vaddvq_s32(acc);
}

static inline int32_t nb_iq2_s(const uint8_t *p, const int8_t *x) {
    const uint8_t *qs = p + 2, *signs = p + 34, *qh = p + 66, *scales = p + 74;
    int32x4_t acc = vdupq_n_s32(0);
    for (int ib = 0; ib < 8; ib++) {
        const uint8_t *q = qs + 4 * ib, *sn = signs + 4 * ib;
        const int h = qh[ib];
        const int8x16_t w0 = n_neg(n_g64(iq2s_grid[q[0] | ((h << 8) & 0x300)],
                                         iq2s_grid[q[1] | ((h << 6) & 0x300)]), n_signs(sn[0], sn[1]));
        const int8x16_t w1 = n_neg(n_g64(iq2s_grid[q[2] | ((h << 4) & 0x300)],
                                         iq2s_grid[q[3] | ((h << 2) & 0x300)]), n_signs(sn[2], sn[3]));
        acc = vmlaq_n_s32(acc, n_dot16(w0, vld1q_s8(x + 32 * ib)), (int32_t)(2 * (scales[ib] & 0xf) + 1));
        acc = vmlaq_n_s32(acc, n_dot16(w1, vld1q_s8(x + 32 * ib + 16)), (int32_t)(2 * (scales[ib] >> 4) + 1));
    }
    return vaddvq_s32(acc);
}

static inline int32_t nb_iq3_xxs(const uint8_t *p, const int8_t *x) {
    const uint8_t *qs = p + 2, *sas = p + 66;
    int32x4_t acc = vdupq_n_s32(0);
    for (int ib = 0; ib < 8; ib++) {
        const uint8_t *q = qs + 8 * ib;
        uint32_t aux;
        memcpy(&aux, sas + 4 * ib, 4);
        const int8x16_t w0 = n_neg(n_g32(iq3xxs_grid[q[0]], iq3xxs_grid[q[1]],
                                         iq3xxs_grid[q[2]], iq3xxs_grid[q[3]]),
                                   n_signs(ksigns_iq2xs[aux & 127], ksigns_iq2xs[(aux >> 7) & 127]));
        const int8x16_t w1 = n_neg(n_g32(iq3xxs_grid[q[4]], iq3xxs_grid[q[5]],
                                         iq3xxs_grid[q[6]], iq3xxs_grid[q[7]]),
                                   n_signs(ksigns_iq2xs[(aux >> 14) & 127], ksigns_iq2xs[(aux >> 21) & 127]));
        acc = vmlaq_n_s32(acc, n_dot32(w0, w1, x + 32 * ib), (int32_t)(2 * (aux >> 28) + 1));
    }
    return vaddvq_s32(acc);
}

static inline int32_t nb_iq3_s(const uint8_t *p, const int8_t *x) {
    const uint8_t *qs = p + 2, *qh = p + 66, *signs = p + 74, *scales = p + 106;
    int32x4_t acc = vdupq_n_s32(0);
    for (int ib = 0; ib < 8; ib++) {
        const uint8_t *q = qs + 8 * ib, *sn = signs + 4 * ib;
        const int h = qh[ib];
#define N_G3S(k) iq3s_grid[q[k] | ((h << (8 - (k))) & 256)]
        const int8x16_t w0 = n_neg(n_g32(N_G3S(0), N_G3S(1), N_G3S(2), N_G3S(3)), n_signs(sn[0], sn[1]));
        const int8x16_t w1 = n_neg(n_g32(N_G3S(4), N_G3S(5), N_G3S(6), N_G3S(7)), n_signs(sn[2], sn[3]));
#undef N_G3S
        const uint8_t s = scales[ib / 2];
        acc = vmlaq_n_s32(acc, n_dot32(w0, w1, x + 32 * ib),
                          (int32_t)(1 + 2 * ((ib & 1) ? (s >> 4) : (s & 0xf))));
    }
    return vaddvq_s32(acc);
}

/* for the check when the core loads: 1 if this format has a kernel above,
 * with the block's two whole numbers in *id and *mt (0 when it has no offset) */
static int n_block_ints(int type, const uint8_t *p, const int8_t *x, const int16_t *bs,
                        int32_t *id, int32_t *mt) {
    *mt = 0;
    switch (type) {
        case T_Q4_K:    *id = nb_q4_k(p, x, bs, mt); return 1;
        case T_Q5_K:    *id = nb_q5_k(p, x, bs, mt); return 1;
        case T_Q6_K:    *id = nb_q6_k(p, x);         return 1;
        case T_IQ4_XS:  *id = nb_iq4_xs(p, x);       return 1;
        case T_IQ2_XXS: *id = nb_iq2_xxs(p, x);      return 1;
        case T_IQ2_XS:  *id = nb_iq2_xs(p, x);       return 1;
        case T_IQ2_S:   *id = nb_iq2_s(p, x);        return 1;
        case T_IQ3_XXS: *id = nb_iq3_xxs(p, x);      return 1;
        case T_IQ3_S:   *id = nb_iq3_s(p, x);        return 1;
        default:        return 0;
    }
}

/* ------------------------------------------------------------------ one row */

/* the float end of a block, exactly as pc_row_plain does it */
static inline float n_fold(float acc, float mult, int32_t id, float xs) {
    float v = mult * (float)id;
    acc += v * xs;
    return acc;
}
static inline float n_fold_min(float acc, float mult, int32_t id, float mmult, int32_t mt, float xs) {
    float v = mult * (float)id;
    v += mmult * (float)mt;
    acc += v * xs;
    return acc;
}

static inline int32_t block_idot(const ublock *u, const int8_t *xq);
static inline int32_t min_term(const ublock *u, const int16_t *bs);

/* one row of W against one quantised vector. Formats with a kernel above go
 * straight from the file's bits; the rest (Q2_K, Q3_K, IQ1_S, IQ1_M) are
 * unpacked in plain C and multiplied with NEON. */
static inline float v_row_dot(int type, const uint8_t *row, int64_t nb, int bsz,
                              const int8_t *xq, const float *xs, const int16_t *bs) {
    float acc = 0.0f;
#define N_ROW(fn, mult) do { \
        for (int64_t b = 0; b < nb; b++) { \
            const uint8_t *p = row + b * bsz; \
            const float mu = (mult); \
            acc = n_fold(acc, mu, fn(p, xq + b * 256), xs[b]); } \
        return acc; } while (0)
#define N_ROW_MIN(fn) do { \
        for (int64_t b = 0; b < nb; b++) { \
            const uint8_t *p = row + b * bsz; \
            const float mu = pc_h2f(p), mm = -pc_h2f(p + 2); \
            int32_t mt; \
            const int32_t id = fn(p, xq + b * 256, bs + b * 16, &mt); \
            acc = n_fold_min(acc, mu, id, mm, mt, xs[b]); } \
        return acc; } while (0)
    switch (type) {
        case T_IQ2_XXS: N_ROW(nb_iq2_xxs, pc_h2f(p) * 0.125f);
        case T_IQ2_XS:  N_ROW(nb_iq2_xs, pc_h2f(p) * 0.125f);
        case T_IQ2_S:   N_ROW(nb_iq2_s, pc_h2f(p) * 0.125f);
        case T_IQ3_XXS: N_ROW(nb_iq3_xxs, pc_h2f(p) * 0.25f);
        case T_IQ3_S:   N_ROW(nb_iq3_s, pc_h2f(p));
        case T_IQ4_XS:  N_ROW(nb_iq4_xs, pc_h2f(p));
        case T_Q4_K:    if (g_fused_k) N_ROW_MIN(nb_q4_k); break;
        case T_Q5_K:    if (g_fused_k) N_ROW_MIN(nb_q5_k); break;
        case T_Q6_K:    if (g_fused_k) N_ROW(nb_q6_k, pc_h2f(p + 208)); break;
        default: break;
    }
#undef N_ROW
#undef N_ROW_MIN
    ublock u;
    for (int64_t b = 0; b < nb; b++) {
        int has_min = pc_unpack(type, row + b * bsz, &u);
        float v = u.mult * (float)block_idot(&u, xq + b * 256);
        if (has_min) v += u.mmult * (float)min_term(&u, bs + b * 16);
        acc += v * xs[b];
    }
    return acc;
}

/* One row against K inputs: the row's weights are taken out of the file's
 * bits once and used K times. Each out[j] is v_row_dot's for input j, to the
 * bit. Returns 0 for a format it does not do. */
#define FROWK_MAX 8
static inline int v_rowk(int type, const uint8_t *row, int64_t nb, int K,
                         const int8_t *const *xq, const float *const *xs,
                         const int16_t *const *bs, float *out) {
    if (type != T_Q4_K && type != T_Q5_K && type != T_Q6_K) return 0;
    for (int j = 0; j < K; j++) out[j] = 0.0f;
    int8x16_t w[16];
    if (type == T_Q6_K) {
        for (int64_t b = 0; b < nb; b++) {
            const uint8_t *p = row + b * 210;
            const float mu = pc_h2f(p + 208);
            n_w_q6_k(p, w);
            for (int j = 0; j < K; j++)
                out[j] = n_fold(out[j], mu, n_q6_dot(w, (const int8_t *)(p + 192), xq[j] + b * 256),
                                xs[j][b]);
        }
        return 1;
    }
    const int bsz = type == T_Q5_K ? 176 : 144;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *p = row + b * bsz;
        const float mu = pc_h2f(p), mm = -pc_h2f(p + 2);
        int32_t sc[8], mn[8];
        n_k4_scales(p, sc, mn);
        if (type == T_Q5_K) n_w_q5_k(p, w); else n_w_q4_k(p, w);
        for (int j = 0; j < K; j++) {
            int32_t mt;
            const int32_t id = n_k45_dot(w, sc, mn, xq[j] + b * 256, bs[j] + b * 16, &mt);
            out[j] = n_fold_min(out[j], mu, id, mm, mt, xs[j][b]);
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ floats */

/* a . b in sixteen running sums. Not the twin's order of adding (one sum, in
 * turn), so the result differs from it in the last bits, as the AVX2 one
 * does; the check allows for that. */
static float v_dotf(const float *a, const float *b, int n) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    int j = 0;
    for (; j + 16 <= n; j += 16) {
        a0 = vfmaq_f32(a0, vld1q_f32(a + j), vld1q_f32(b + j));
        a1 = vfmaq_f32(a1, vld1q_f32(a + j + 4), vld1q_f32(b + j + 4));
        a2 = vfmaq_f32(a2, vld1q_f32(a + j + 8), vld1q_f32(b + j + 8));
        a3 = vfmaq_f32(a3, vld1q_f32(a + j + 12), vld1q_f32(b + j + 12));
    }
    for (; j + 4 <= n; j += 4) a0 = vfmaq_f32(a0, vld1q_f32(a + j), vld1q_f32(b + j));
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; j < n; j++) s += a[j] * b[j];
    return s;
}

static void v_rms_norm(const float *x, const float *w, int n, float eps, float *y) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    int j = 0;
    for (; j + 16 <= n; j += 16) {
        const float32x4_t v0 = vld1q_f32(x + j), v1 = vld1q_f32(x + j + 4);
        const float32x4_t v2 = vld1q_f32(x + j + 8), v3 = vld1q_f32(x + j + 12);
        a0 = vfmaq_f32(a0, v0, v0); a1 = vfmaq_f32(a1, v1, v1);
        a2 = vfmaq_f32(a2, v2, v2); a3 = vfmaq_f32(a3, v3, v3);
    }
    for (; j + 4 <= n; j += 4) { const float32x4_t v = vld1q_f32(x + j); a0 = vfmaq_f32(a0, v, v); }
    float ss = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; j < n; j++) ss += x[j] * x[j];
    const float sc = 1.0f / sqrtf(ss / (float)n + eps);
    for (j = 0; j < n; j++) y[j] = x[j] * sc * w[j];
}

/* dot of two int16 vectors, added up exactly in 64 bits and turned into a
 * float once (the twin turns every four products into a float and adds
 * those, so the two differ by rounding) */
static inline float v_idot16(const int16_t *a, const int16_t *b, int n) {
    int64x2_t acc = vdupq_n_s64(0);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        const int16x8_t va = vld1q_s16(a + j), vb = vld1q_s16(b + j);
        acc = vpadalq_s32(acc, vmull_s16(vget_low_s16(va), vget_low_s16(vb)));
        acc = vpadalq_s32(acc, vmull_s16(vget_high_s16(va), vget_high_s16(vb)));
    }
    int64_t t = vaddvq_s64(acc);
    for (; j < n; j++) t += (int32_t)a[j] * (int32_t)b[j];
    return (float)t;
}

/* o[d] = sum_t w[t] * v[t][d], values int16 `step` apart. 32 dimensions at
 * a time, so the eight running sums stay in registers. */
static void v_mix_values(const float *w, int64_t T, const int16_t *vb0, size_t step,
                         int hd, float *o) {
    int j0 = 0;
    for (; j0 + 32 <= hd; j0 += 32) {
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        const int16_t *vb = vb0 + j0;
        for (int64_t t = 0; t < T; t++) {
            const float32x4_t c = vdupq_n_f32(w[t]);
            const int16_t *vt = vb + (size_t)t * step;
            const int16x8_t v0 = vld1q_s16(vt), v1 = vld1q_s16(vt + 8);
            const int16x8_t v2 = vld1q_s16(vt + 16), v3 = vld1q_s16(vt + 24);
            a0 = vfmaq_f32(a0, c, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0))));
            a1 = vfmaq_f32(a1, c, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v0))));
            a2 = vfmaq_f32(a2, c, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1))));
            a3 = vfmaq_f32(a3, c, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v1))));
            a4 = vfmaq_f32(a4, c, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v2))));
            a5 = vfmaq_f32(a5, c, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v2))));
            a6 = vfmaq_f32(a6, c, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v3))));
            a7 = vfmaq_f32(a7, c, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v3))));
        }
        vst1q_f32(o + j0, a0);      vst1q_f32(o + j0 + 4, a1);
        vst1q_f32(o + j0 + 8, a2);  vst1q_f32(o + j0 + 12, a3);
        vst1q_f32(o + j0 + 16, a4); vst1q_f32(o + j0 + 20, a5);
        vst1q_f32(o + j0 + 24, a6); vst1q_f32(o + j0 + 28, a7);
    }
    for (int d = j0; d < hd; d++) {          /* a width that is not a multiple of 32 */
        float s = 0.0f;
        for (int64_t t = 0; t < T; t++) s += w[t] * (float)vb0[(size_t)t * step + d];
        o[d] = s;
    }
}

/* e^x, four at a time: the AVX2 kernel's polynomial, step for step */
static inline float32x4_t n_exp(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
    const float32x4_t fx = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    x = vfmsq_f32(x, fx, vdupq_n_f32(0.693359375f));
    x = vfmsq_f32(x, fx, vdupq_n_f32(-2.12194440e-4f));
    const float32x4_t z = vmulq_f32(x, x);
    float32x4_t y = vdupq_n_f32(1.9875691500e-4f);
    y = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), y, x);
    y = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), y, x);
    y = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), y, x);
    y = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), y, x);
    y = vaddq_f32(vfmaq_f32(x, y, z), vdupq_n_f32(1.0f));
    const int32x4_t n = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(n));
}

/* sc[t] = exp(sc[t] - mx); returns the sum. Touches nothing past sc[T). */
static float v_exp_sub_sum(float *sc, int64_t T, float mx) {
    const float32x4_t vmx = vdupq_n_f32(mx);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    int64_t t = 0;
    for (; t + 4 <= T; t += 4) {
        const float32x4_t e = n_exp(vsubq_f32(vld1q_f32(sc + t), vmx));
        vst1q_f32(sc + t, e);
        vsum = vaddq_f32(vsum, e);
    }
    float sum = vaddvq_f32(vsum);
    if (t < T) {
        float tmp[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
        for (int64_t i = t; i < T; i++) tmp[i - t] = sc[i];
        vst1q_f32(tmp, n_exp(vsubq_f32(vld1q_f32(tmp), vmx)));
        for (int64_t i = t; i < T; i++) { sc[i] = tmp[i - t]; sum += tmp[i - t]; }
    }
    return sum;
}

#endif
