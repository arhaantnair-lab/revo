/* The 1-bit formats (IQ1_S, IQ1_M) and Q2_K, unpacked into the same block
 * form as every other format. Plain C: it is the table lookups that cost,
 * and they do not vectorise.
 *
 * IQ1 weights are (g + delta) * scale with g in {-1, 0, 1} and delta = +-1/8.
 * Multiplied by 8 that is the integer 8g +- 1, which is what is stored here;
 * the 1/8 goes into the block's float multiplier. */

static inline uint64_t swar_add8(uint64_t a, uint64_t b) {     /* bytewise a + b */
    const uint64_t L = 0x7f7f7f7f7f7f7f7fULL, H = 0x8080808080808080ULL;
    return ((a & L) + (b & L)) ^ ((a ^ b) & H);
}

static inline void iq1_group(uint64_t g, int neg, int8_t *out) {
    uint64_t v = (g << 3) & 0xF8F8F8F8F8F8F8F8ULL;              /* 8g per byte */
    v = swar_add8(v, neg ? 0xFFFFFFFFFFFFFFFFULL : 0x0101010101010101ULL);
    memcpy(out, &v, 8);
}

/* { half d; uint8 qs[32]; uint16 qh[8]; } = 50 bytes */
static inline void unpack_iq1_s(const uint8_t *p, ublock *u) {
    const uint8_t *qs = p + 2;
    uint16_t qh[8];
    memcpy(qh, p + 34, 16);
    for (int ib = 0; ib < 8; ib++) {
        const int16_t sc = (int16_t)(2 * ((qh[ib] >> 12) & 7) + 1);
        const int neg = qh[ib] & 0x8000;
        u->sc[2 * ib] = u->sc[2 * ib + 1] = sc;
        for (int l = 0; l < 4; l++) {
            const int idx = qs[4 * ib + l] | (((qh[ib] >> (3 * l)) & 7) << 8);
            iq1_group(iq1s_grid[idx], neg, u->q + 32 * ib + 8 * l);
        }
    }
    u->mult = h2f(p) * 0.125f; u->mmult = 0.0f;
}

/* { uint8 qs[32]; uint8 qh[16]; uint8 scales[8]; } = 56 bytes; the block's
 * half-float scale is spread over the top nibbles of the four scale words */
static inline void unpack_iq1_m(const uint8_t *p, ublock *u) {
    const uint8_t *qs = p, *qh = p + 32;
    uint16_t sc[4];
    memcpy(sc, p + 48, 8);
    const uint16_t dbits = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                      ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    for (int ib = 0; ib < 8; ib++) {
        const uint8_t h0 = qh[2 * ib], h1 = qh[2 * ib + 1];
        u->sc[2 * ib]     = (int16_t)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);
        u->sc[2 * ib + 1] = (int16_t)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
        int8_t *o = u->q + 32 * ib;
        iq1_group(iq1s_grid[qs[4 * ib + 0] | ((h0 << 8) & 0x700)], h0 & 0x08, o);
        iq1_group(iq1s_grid[qs[4 * ib + 1] | ((h0 << 4) & 0x700)], h0 & 0x80, o + 8);
        iq1_group(iq1s_grid[qs[4 * ib + 2] | ((h1 << 8) & 0x700)], h1 & 0x08, o + 16);
        iq1_group(iq1s_grid[qs[4 * ib + 3] | ((h1 << 4) & 0x700)], h1 & 0x80, o + 24);
    }
    u->mult = h2f((const uint8_t *)&dbits) * 0.125f; u->mmult = 0.0f;
}

/* { uint8 scales[16]; uint8 qs[64]; half d; half dmin; } = 84 bytes.
 * value = d * scale * q - dmin * min, q in 0..3 */
static inline void unpack_q2_k(const uint8_t *p, ublock *u) {
    const uint8_t *qs = p + 16;
    for (int g = 0; g < 16; g++) {
        u->sc[g] = p[g] & 0x0F;
        u->mn[g] = p[g] >> 4;
        const int n = g / 8, j = (g % 8) / 2, half = g % 2;
        const uint8_t *q = qs + 32 * n + 16 * half;
        for (int l = 0; l < 16; l++) u->q[16 * g + l] = (int8_t)((q[l] >> (2 * j)) & 3);
    }
    u->mult = h2f(p + 80); u->mmult = -h2f(p + 82);
}

/* IQ2_XXS: { half d; uint16 qs[32]; } = 66 bytes. Per 32 weights, four bytes
 * pick four groups of eight magnitudes from a table, and the next 32 bits
 * hold four 7-bit sign patterns and a 4-bit scale. */
static inline void unpack_iq2_xxs(const uint8_t *p, ublock *u) {
    u->mult = h2f(p) * 0.125f; u->mmult = 0.0f;
    for (int ib = 0; ib < 8; ib++) {
        uint32_t aux[2];
        memcpy(aux, p + 2 + 8 * ib, 8);
        const uint8_t *a8 = (const uint8_t *)aux;
        u->sc[2 * ib] = u->sc[2 * ib + 1] = (int16_t)(2 * (aux[1] >> 28) + 1);
        for (int l = 0; l < 4; l++) {
            uint64_t g = iq2xxs_grid[a8[l]];
            const uint8_t signs = ksigns_iq2xs[(aux[1] >> (7 * l)) & 127];
            int8_t *o = u->q + 32 * ib + 8 * l;
            for (int j = 0; j < 8; j++) {
                const int8_t v = (int8_t)(g >> (8 * j));
                o[j] = (signs >> j) & 1 ? (int8_t)-v : v;
            }
        }
    }
}

/* Q3_K: { uint8 hmask[32]; uint8 qs[64]; uint8 scales[12]; half d; } = 110
 * bytes. Sixteen 6-bit scales; each weight is 2 low bits plus one high bit,
 * giving -4..3. */
static inline void unpack_q3_k(const uint8_t *p, ublock *u) {
    const uint8_t *hm = p, *q = p + 32;
    uint32_t aux[4];
    memcpy(aux, p + 96, 12);
    const uint32_t k1 = 0x03030303u, k2 = 0x0f0f0f0fu, tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
    aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
    aux[0] = (aux[0] & k2) | (((tmp >> 0) & k1) << 4);
    aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
    const int8_t *sc = (const int8_t *)aux;
    for (int i = 0; i < 16; i++) u->sc[i] = (int16_t)(sc[i] - 32);
    for (int half = 0; half < 2; half++) {
        for (int j = 0; j < 4; j++) {
            const int shift = 2 * j;
            const uint8_t m = (uint8_t)(1u << (half * 4 + j));
            int8_t *o = u->q + half * 128 + j * 32;
            for (int l = 0; l < 32; l++)
                o[l] = (int8_t)(((q[half * 32 + l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
        }
    }
    u->mult = h2f(p + 108); u->mmult = 0.0f;
}
