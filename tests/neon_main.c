/* The core with a main(), for tests/test_neon_emulated.py: built for 64-bit
 * ARM with a cross-compiler and run under an instruction-level emulator,
 * which is the only way the NEON kernels can be run on an x86 machine.
 *
 * Prints the load-time check's report, runs the check on other inputs, makes
 * each kernel named on the command line wrong to see it caught, and then
 * multiplies matrices of every format through the public entry points with
 * the kernels on and with them off: the same numbers must come out. */
#include "revocore.c"
#include <stdio.h>

static uint32_t mz = 12345;
static uint32_t mr(void) { mz ^= mz << 13; mz ^= mz >> 17; mz ^= mz << 5; return mz; }
static float mu(void) { return (float)(int32_t)mr() * (1.0f / 2147483648.0f); }

int main(int argc, char **argv) {
    static char buf[4096];
    const int ok = rc_init();
    const int bad = rc_simd_report(buf, sizeof buf);
    printf("init=%d kernels=%d failed=%d\nreport %s\n", ok, rc_kernels(), bad, buf);
    printf("worst=%.4f\n", rc_simd_worst());
    printf("stress=%d\n", rc_simd_stress(4));
    for (int i = 1; i < argc; i++) {
        const int b = rc_simd_break(argv[i], 1);
        rc_simd_report(buf, sizeof buf);
        char want[64];
        snprintf(want, sizeof want, " %s=fail", argv[i]);
        printf("break %s failed=%d marked=%d restored=%d\n", argv[i], b,
               strstr(buf, want) != NULL, rc_simd_break(argv[i], 0));
    }
    {   /* the vocabulary sketch's scan: whole numbers, so exactly the plain one's */
        enum { G = 768 };
        static uint8_t o[G * 16], lut[G * 16];
        uint32_t u[32], v[32];
        int same = 1;
        for (int rep = 0; rep < 4; rep++) {
            for (int i = 0; i < G * 16; i++) {
                o[i] = (uint8_t)mr();
                lut[i] = rep == 0 ? 255 : (uint8_t)mr();       /* 255: the largest sums */
            }
            hs_scan(o, lut, G, u); hs_scan_plain(o, lut, G, v);
            if (memcmp(u, v, sizeof u)) same = 0;
        }
        printf("head_scan same=%d largest=%d\n", same, (int)(255 * G));
    }
#ifdef RC_SIMD
    /* every format, kernels on against kernels off, through rc_gemv_any */
    static const int TY[] = { T_Q2_K, T_Q3_K, T_Q4_K, T_Q5_K, T_Q6_K, T_IQ1_S, T_IQ1_M, T_IQ2_XXS,
                              T_IQ2_XS, T_IQ2_S, T_IQ3_XXS, T_IQ3_S, T_IQ4_XS, T_Q8_0, T_Q4_0 };
    enum { ROWS = 19, COLS = 768 };
    static uint8_t w[ROWS * 24 * 210];
    static float x[COLS], y1[ROWS], y0[ROWS], yk[3 * ROWS], xk[3 * COLS];
    for (unsigned t = 0; t < sizeof TY / sizeof TY[0]; t++) {
        const int type = TY[t], per = rc_block_elems(type), bsz = rc_block_bytes(type);
        ck_seed = 777u + (uint32_t)type;
        for (int b = 0; b < ROWS * COLS / per; b++) ck_block(type, w + (size_t)b * bsz, 0);
        int same = 1, nonzero = 0;
        for (int rep = 0; rep < 3; rep++) {
            for (int i = 0; i < COLS; i++) x[i] = mu() * (rep == 0 ? 1.0f : rep == 1 ? 1e-3f : 40.0f);
            rc_simd_enable(1);
            if (rc_gemv_any(type, w, ROWS, COLS, x, NULL, y1)) same = 0;
            rc_simd_enable(0);
            if (rc_gemv_any(type, w, ROWS, COLS, x, NULL, y0)) same = 0;
            if (memcmp(y1, y0, sizeof y1)) same = 0;
            for (int r = 0; r < ROWS; r++) if (y1[r] != 0.0f) nonzero = 1;
        }
        rc_simd_enable(1);
        printf("gemv type=%d same_bits=%d nonzero=%d\n", type, same, nonzero);
        if (type == T_Q4_K || type == T_Q5_K || type == T_Q6_K) {
            for (int i = 0; i < 3 * COLS; i++) xk[i] = mu();
            int samek = rc_gemv_k(type, w, ROWS, COLS, 3, xk, NULL, yk) == 0;
            for (int j = 0; j < 3; j++) {
                rc_gemv_any(type, w, ROWS, COLS, xk + j * COLS, NULL, y1);
                if (memcmp(y1, yk + j * ROWS, sizeof y1)) samek = 0;
            }
            rc_simd_enable(0);
            rc_gemv_any(type, w, ROWS, COLS, xk, NULL, y0);
            if (memcmp(y0, yk, sizeof y0)) samek = 0;
            rc_simd_enable(1);
            printf("gemv_k type=%d same_bits=%d\n", type, samek);
        }
    }
    /* an unquantised matrix (the float dot product) and attention: sums in
     * another order, so close and not equal */
    {
        enum { FR = 7, FC = 301 };
        static float fw[FR * FC], fx[FC], f1[FR], f0[FR];
        double worst = 0.0;
        for (int i = 0; i < FR * FC; i++) fw[i] = mu();
        for (int i = 0; i < FC; i++) fx[i] = mu();
        rc_gemv_any(-1, (const uint8_t *)fw, FR, FC, fx, NULL, f1);
        rc_simd_enable(0);
        rc_gemv_any(-1, (const uint8_t *)fw, FR, FC, fx, NULL, f0);
        rc_simd_enable(1);
        for (int r = 0; r < FR; r++) { const double d = fabs((double)f1[r] - f0[r]); if (d > worst) worst = d; }
        printf("float_gemv close=%d\n", worst < 1e-4);
    }
    {
        enum { T = 40, NH = 4, NKV = 2, HD = 64 };
        static float kf[(T + 1) * NKV * HD], ks[(T + 1) * NKV], q[NH * HD], o1[NH * HD], o0[NH * HD];
        static int16_t K[(T + 1) * NKV * HD];
        for (int i = 0; i < (T + 1) * NKV * HD; i++) kf[i] = mu();
        for (int i = 0; i < NH * HD; i++) q[i] = mu();
        rc_quant_rows(kf, (T + 1) * NKV, HD, K, ks);
        rc_attn(q, K, ks, K, ks, T, 1, NH, NKV, HD, 0.125f, o1);
        rc_simd_enable(0);
        rc_attn(q, K, ks, K, ks, T, 1, NH, NKV, HD, 0.125f, o0);
        rc_simd_enable(1);
        double worst = 0.0, big = 0.0;
        for (int i = 0; i < NH * HD; i++) {
            const double d = fabs((double)o1[i] - o0[i]);
            if (d > worst) worst = d;
            if (fabs((double)o0[i]) > big) big = fabs((double)o0[i]);
        }
        printf("attention close=%d\n", big > 0.0 && worst <= 1e-4 * big);
    }
#endif
    printf("done\n");
    return 0;
}
