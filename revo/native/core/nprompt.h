/* Reading a prompt with NemoChonk (Mistral 5 Nano), a layer at a time.
 *
 * One token after another, every token drags the whole of every matrix
 * through memory and waits for its own experts from the drive. Here all the
 * prompt's tokens (up to a batch of them) go through a layer before the next
 * layer starts:
 *   - a matrix comes through memory once and is unpacked once for the batch;
 *   - what does depend on the token before (the delta-net's state) runs in
 *     order, head by head, with a head's state staying in one core's cache;
 *   - an expert is used once, for every token that chose it. When experts
 *     are on the drive the thread that reads one is the thread that then
 *     uses it, so the drive and the processor work at the same time, and
 *     nothing held in the cache for the reply is pushed out.
 * The caches end as if nemo_decode had been called for each token. */
#ifndef REVO_NPROMPT_H
#define REVO_NPROMPT_H

#define NP_SLICE 48                     /* tokens whose dense products are done together */
#define GX_RUN 48                       /* and an expert's */

/* ---- W X for many inputs, any format */
typedef struct { int type; const uint8_t *w; int64_t rb, rows, cols; const float *x; int B;
                 float *y; const qvec *v; } npm_ctx;
static void npm_run(void *p, int64_t lo, int64_t hi) {
    const npm_ctx *c = (const npm_ctx *)p;
    for (int64_t r0 = lo; r0 < hi; r0 += 8) {       /* eight rows stay in the near cache */
        const int64_t r1 = r0 + 8 < hi ? r0 + 8 : hi;
        for (int b = 0; b < c->B; b++)
            for (int64_t r = r0; r < r1; r++)
                c->y[(size_t)b * c->rows + r] = row_dot_any(c->type, c->w + r * c->rb, c->cols, &c->v[b]);
    }
}
static int np_mul(int type, const uint8_t *w, int64_t rows, int64_t cols,
                  const float *x, int B, float *y) {
    if (type >= 0 && B > 1 && rc_block_elems(type) == 256 && cols % 256 == 0)
        return rc_gemm(type, w, rows, cols, x, B, y);
    qvec *v = (qvec *)calloc((size_t)B, sizeof(qvec));
    int rc = v ? 0 : -2;
    for (int b = 0; b < B && !rc; b++) {
        v[b].x = x + (size_t)b * cols;
        if (type < 0) continue;
        if (!qvec_alloc(&v[b], cols)) rc = -2;
        else rc = quantize_for(type, x + (size_t)b * cols, cols, &v[b]);
        v[b].x = x + (size_t)b * cols;
    }
    if (!rc) {
        npm_ctx c = { type, w, row_bytes_any(type, cols), rows, cols, x, B, y, v };
        rc_pfor(rows, 16, npm_run, &c);
    }
    for (int b = 0; v && b < B; b++) if (type >= 0) qvec_free(&v[b]);
    free(v);
    return rc;
}

/* the same on the calling thread alone, for an expert: few rows, few inputs */
static int np_mul_here(int type, const uint8_t *w, int64_t rows, int64_t cols,
                       const float *x, int B, float *y) {
    const int64_t rb = row_bytes_any(type, cols);
    int rc = 0;
#ifdef RC_AVX2
    if (B >= 3 && type >= 0 && rc_block_elems(type) == 256 && cols % 256 == 0) {
        const int64_t nb = cols / 256;
        const int nsb = (B + GB_SB - 1) / GB_SB;
        const size_t slots = (size_t)nsb * nb * GB_SB;
        int8_t *tq = (int8_t *)_mm_malloc(slots * 256 + 64, 32);
        int16_t *tb = (int16_t *)_mm_malloc(slots * 32 + 64, 32);
        float *ts = (float *)_mm_malloc(slots * sizeof(float) + 64, 32);
        int8_t *q = (int8_t *)_mm_malloc((size_t)cols + 64, 32);
        float *s = (float *)malloc(sizeof(float) * (size_t)nb);
        int16_t *bs = (int16_t *)malloc(32 * (size_t)nb);
        if (!tq || !tb || !ts || !q || !s || !bs) rc = -2;
        for (int b = 0; b < B && !rc; b++) {
            quantize_x(x + (size_t)b * cols, cols, q, s, bs);
            for (int64_t k = 0; k < nb; k++) {
                const size_t at = ((size_t)(b / GB_SB) * nb + k) * GB_SB + b % GB_SB;
                memcpy(tq + at * 256, q + k * 256, 256);
                memcpy(tb + at * 16, bs + k * 16, 32);
                ts[at] = s[k];
            }
        }
        if (!rc) {
            gb_ctx c = { type, w, nb, rb, rc_block_bytes(type), rows, B, tq, ts, tb, y };
            gb_run(&c, 0, rows);
        }
        _mm_free(tq); _mm_free(tb); _mm_free(ts); _mm_free(q); free(s); free(bs);
        return rc;
    }
#endif
    qvec v;
    if (!qvec_alloc(&v, cols)) { qvec_free(&v); return -2; }
    for (int b = 0; b < B && !rc; b++) {
        v.x = x + (size_t)b * cols;
        rc = quantize_for(type, v.x, cols, &v);
        for (int64_t r = 0; r < rows && !rc; r++)
            y[(size_t)b * rows + r] = row_dot_any(type, w + r * rb, cols, &v);
    }
    qvec_free(&v);
    return rc;
}

/* ---- the steps that are one token's own business, for a range of tokens */
typedef struct {
    const rc_model *m; const rc_layer *ly; int L, K, what, bad;
    int64_t pos;
    float *R, *X, *routed, *O, *probs, *dout, *lo; int32_t *ex; float *wt;
    size_t HE;
} np_ctx;
enum { NP_READ_A, NP_WRITE_A, NP_READ_F, NP_WRITE_F, NP_PICK, NP_SUM, NP_HEAD };
static void np_run(void *p, int64_t lo, int64_t hi) {
    np_ctx *c = (np_ctx *)p;
    const rc_model *m = c->m;
    const rc_layer *ly = c->ly;
    const int E = m->n_embd, ne = m->n_expert, Lat = m->lat, K = c->K;
    float *tmp = NULL;
    if (c->what == NP_WRITE_A || c->what == NP_WRITE_F || c->what == NP_PICK) {
        const size_t n = c->what == NP_PICK ? (size_t)ne : c->HE;
        tmp = (float *)malloc(sizeof(float) * n);
        if (!tmp) { c->bad = 1; return; }
    }
    for (int64_t t = lo; t < hi; t++) {
        float *R = c->R + (size_t)t * c->HE, *x = c->X + (size_t)t * E;
        switch (c->what) {
        case NP_READ_A:
            nemo_read(m, R, ly->ha_read, ly->attn_norm, x);
            if (ly->router) nemo_read(m, R, ly->hm_read, ly->pre_exp_norm, c->routed + (size_t)t * E);
            break;
        case NP_WRITE_A: nemo_write(m, R, ly->ha_mix, ly->ha_write, c->O + (size_t)t * E, tmp); break;
        case NP_READ_F: nemo_read(m, R, ly->hf_read, ly->ffn_norm, x); break;
        case NP_WRITE_F: nemo_write(m, R, ly->hf_mix, ly->hf_write, c->O + (size_t)t * E, tmp); break;
        case NP_PICK:
            nemo_route(m, ly, c->probs + (size_t)t * ne, tmp, c->pos + t, c->L,
                       c->ex + (size_t)t * K, c->wt + (size_t)t * K);
            break;
        case NP_SUM: {
            float *o = c->lo + (size_t)t * Lat;
            memset(o, 0, sizeof(float) * (size_t)Lat);
            for (int j = 0; j < K; j++) {
                const float *d = c->dout + ((size_t)t * K + j) * Lat, w = c->wt[(size_t)t * K + j];
                for (int i = 0; i < Lat; i++) o[i] += w * d[i];
            }
            rms_norm(o, ly->routed_norm, Lat, m->eps, o);
            break; }
        case NP_HEAD: nemo_read(m, R, m->head_read, m->out_norm, x); break;
        }
    }
    free(tmp);
}
static int np_each(np_ctx *c, int what, int T) {
    c->what = what;
    rc_pfor(T, 4, np_run, c);
    return c->bad ? -2 : 0;
}

/* ---- experts: one at a time, each for all the tokens that chose it */
typedef struct {
    const rc_layer *ly;
    int K; int64_t F, W;                      /* their width inside, and in and out */
    int gate; float lim;                      /* gate: silu(g x) * (u x); else the squared ReLU */
    const float *lat; float *dout;
    const int32_t *active, *first, *who;      /* who[first[e]..first[e+1]): token * K + place */
    int bad;
} npx_ctx;
static void npx_run(void *p, int64_t lo, int64_t hi) {
    npx_ctx *c = (npx_ctx *)p;
    const rc_layer *ly = c->ly;
    const int K = c->K, G = c->gate;
    const int64_t F = c->F, Lat = c->W;
    const int64_t gb = G ? F * row_bytes_any(ly->tg, Lat) : 0;
    const int64_t ub = F * row_bytes_any(ly->tu, Lat), db = Lat * row_bytes_any(ly->td, F);
    rc_xc *xc = (rc_xc *)ly->xc;
    uint8_t *own = NULL;
    for (int64_t i = lo; i < hi && !c->bad; i++) {
        const int e = c->active[i];
        const int32_t *who = c->who + c->first[e];
        const int n = c->first[e + 1] - c->first[e];
        const uint8_t *u = ly->u + (xc ? 0 : e * ub), *d = ly->d + (xc ? 0 : e * db);
        const uint8_t *g = G ? ly->g + (xc ? 0 : e * gb) : NULL;
        if (xc) {
            /* from its slot if the cache holds it. Nothing takes a slot away
             * while a prompt is being read: only a token's own pass does. */
            if (xio_ready == 1) xio_lock(&xio_mx);
            const int sl = xc->slot_of[e];
            const int held = sl >= 0 && !xc->loading[sl] && !xc->failed[sl];
            if (xio_ready == 1) xio_unlock(&xio_mx);
            if (held) {
                u = xc->arena[1] + (size_t)sl * xc->sz[1]; d = xc->arena[2] + (size_t)sl * xc->sz[2];
                if (G) g = xc->arena[0] + (size_t)sl * xc->sz[0];
            }
            else {
                if (!own) own = (uint8_t *)_mm_malloc((size_t)(xc->sz[0] + xc->sz[1] + xc->sz[2]) + 64, 64);
                if (!own || xc_read(xc->file[1], xc->off[1] + (int64_t)e * xc->sz[1], own, xc->sz[1]) ||
                    xc_read(xc->file[2], xc->off[2] + (int64_t)e * xc->sz[2], own + xc->sz[1], xc->sz[2]) ||
                    (G && xc_read(xc->file[0], xc->off[0] + (int64_t)e * xc->sz[0],
                                  own + xc->sz[1] + xc->sz[2], xc->sz[0]))) {
                    c->bad = own ? -6 : -2;
                    break;
                }
                u = own; d = own + xc->sz[1];
                if (G) g = d + xc->sz[2];
                __atomic_fetch_add(&g_xc_bytes, xc->sz[1] + xc->sz[2] + (G ? xc->sz[0] : 0), __ATOMIC_RELAXED);
            }
        }
        /* in runs, so that what an expert works on stays small */
        for (int a = 0; a < n && !c->bad; a += GX_RUN) {
            const int B = n - a < GX_RUN ? n - a : GX_RUN;
            float *x = (float *)_mm_malloc(sizeof(float) * (size_t)B * (size_t)(2 * Lat + (G ? 2 : 1) * F) + 64, 32);
            if (!x) { c->bad = -2; break; }
            float *y = x + (size_t)B * Lat, *h = y + (size_t)B * Lat;
            for (int b = 0; b < B; b++)
                memcpy(x + (size_t)b * Lat, c->lat + (size_t)(who[a + b] / K) * Lat, sizeof(float) * (size_t)Lat);
            int rc = np_mul_here(ly->tu, u, F, Lat, x, B, h);
            if (G) {
                float *hg = h + (size_t)B * F;
                if (!rc) rc = np_mul_here(ly->tg, g, F, Lat, x, B, hg);
                for (int64_t j = 0; j < B * F; j++) h[j] = glu_lim(hg[j], h[j], c->lim);
            } else
            for (int64_t j = 0; j < B * F; j++) h[j] = relu_sq(h[j], c->lim);
            if (!rc) rc = np_mul_here(ly->td, d, Lat, F, h, B, y);
            for (int b = 0; b < B && !rc; b++)
                memcpy(c->dout + (size_t)who[a + b] * Lat, y + (size_t)b * Lat, sizeof(float) * (size_t)Lat);
            if (rc) c->bad = rc;
            _mm_free(x);
        }
    }
    _mm_free(own);
}

/* X [T][W] -> dout [T * K][W]: what each chosen expert makes of its token, not
 * yet weighed. who: T * K + 2 * n_expert + 2 numbers of scratch. */
static int np_experts(npx_ctx *x, int ne, int T, const int32_t *ex, int32_t *who) {
    const int P = T * x->K;
    int32_t *first = who + P, *active = first + ne + 1;
    for (int i = 0; i < P; i++) if (ex[i] < 0 || ex[i] >= ne) return -3;
    memset(first, 0, sizeof(int32_t) * (size_t)(ne + 1));
    for (int i = 0; i < P; i++) first[ex[i] + 1]++;
    int na = 0;
    for (int e = 0; e < ne; e++) { if (first[e + 1]) active[na++] = e; first[e + 1] += first[e]; }
    for (int i = 0; i < P; i++) who[first[ex[i]]++] = i;
    for (int e = ne; e > 0; e--) first[e] = first[e - 1];
    first[0] = 0;
#ifdef RC_AVX2
    const int ty[3] = { x->ly->tu, x->ly->td, x->gate ? x->ly->tg : -1 };
    for (int i = 0; i < 3; i++) if (ty[i] >= 0 && rc_block_elems(ty[i]) == 256) gb_choose(ty[i]);
#endif
    x->active = active; x->first = first; x->who = who; x->bad = 0;
    rc_pfor(na, 1, npx_run, x);
    return x->bad;
}

/* The gated experts of the other families for T tokens: Yo[t] = the chosen
 * ones' outputs, weighed and added in the order they were chosen. */
typedef struct { const float *d, *wt; int K; int64_t W; float *o; } npg_ctx;
static void npg_run(void *p, int64_t lo, int64_t hi) {
    const npg_ctx *c = (const npg_ctx *)p;
    for (int64_t t = lo; t < hi; t++) {
        float *o = c->o + (size_t)t * c->W;
        memset(o, 0, sizeof(float) * (size_t)c->W);
        for (int j = 0; j < c->K; j++) {
            const float *d = c->d + ((size_t)t * c->K + j) * c->W, w = c->wt[(size_t)t * c->K + j];
            for (int64_t i = 0; i < c->W; i++) o[i] += w * d[i];
        }
    }
}
static int np_gated(const rc_model *m, const rc_layer *ly, const float *X, int T, int K,
                    const int32_t *ex, const float *wt, float *Yo) {
    const int E = m->n_embd, ne = m->n_expert;
    float *d = (float *)_mm_malloc(sizeof(float) * (size_t)T * K * E + 64, 32);
    int32_t *who = (int32_t *)malloc(sizeof(int32_t) * ((size_t)T * K + 2 * (size_t)ne + 2));
    int rc = d && who ? 0 : -2;
    if (!rc) {
        npx_ctx x = { ly, K, m->n_ff, E, 1, ly->lim_exp, X, d, NULL, NULL, NULL, 0 };
        rc = np_experts(&x, ne, T, ex, who);
    }
    if (!rc) {
        npg_ctx g = { d, wt, K, E, Yo };
        rc_pfor(T, 4, npg_run, &g);
    }
    _mm_free(d); free(who);
    return rc;
}

/* ---- the delta-net's middle, for a slice of tokens in order */
typedef struct { const dl_ctx *dc; const nd_ctx *nc; const rc_model *m; int n, cd; } npd_ctx;
static void npd_conv(void *p, int64_t lo, int64_t hi) {
    const npd_ctx *c = (const npd_ctx *)p;
    for (int t = 0; t < c->n; t++)
        ((g_nemo_opt & 8) ? nd_conv : dl_conv)((void *)&c->dc[t], lo, hi);
}
static void npd_unit(void *p, int64_t lo, int64_t hi) {
    const npd_ctx *c = (const npd_ctx *)p;
    const int ds = c->m->d_state, g1 = c->m->nk * (1 + c->m->n_rep);
    for (int64_t t = lo; t < hi; t++)
        for (int g = 0; g < g1; g++) {
            float *q = c->dc[t].cv + (size_t)g * ds, ss = 0.0f;
            for (int j = 0; j < ds; j++) ss += q[j] * q[j];
            const float sc = 1.0f / sqrtf(ss + 1e-6f);
            for (int j = 0; j < ds; j++) q[j] *= sc;
        }
}
static void npd_heads(void *p, int64_t lo, int64_t hi) {
    const npd_ctx *c = (const npd_ctx *)p;
#ifdef RC_AVX2
    if ((g_nemo_opt & 2) && c->m->d_state % 8 == 0 && SK_ON(SK_DOTF)) {
        for (int t = 0; t < c->n; t++) nd_heads_fast((void *)&c->nc[t], lo, hi);
        return;
    }
#endif
    for (int t = 0; t < c->n; t++) nd_heads((void *)&c->nc[t], lo, hi);
}

/* X [n][E] -> O [n][E] for n tokens of a delta-net layer. wk: see the caller. */
static int np_delta(const rc_model *m, const rc_layer *ly, const float *X, int n, float *O, float *wk) {
    const int E = m->n_embd, h = m->nk, ds = m->d_state, dv = m->dv, r = m->n_rep;
    const int QD = h * ds, KD = QD * r, VD = h * dv * r, cd = QD + KD + VD, val = h * dv;
    const int part[3] = { QD, KD, VD };
    const int ty[3] = { ly->tq, ly->tk, ly->tv };
    const uint8_t *const w3[3] = { ly->q, ly->k, ly->v };
    float *qkv = wk, *cv = qkv + (size_t)n * cd, *t3 = cv + (size_t)n * cd, *z = t3 + (size_t)n * cd;
    float *o = z + (size_t)n * val, *ba = o + (size_t)n * val, *al = ba + (size_t)n * h * r;
    double t0_ = rc_now();
    int rc = 0, at = 0;
    for (int i = 0; i < 3 && !rc; at += part[i++]) {
        rc = np_mul(ty[i], w3[i], part[i], E, X, n, t3);
        for (int t = 0; t < n && !rc; t++)
            memcpy(qkv + (size_t)t * cd + at, t3 + (size_t)t * part[i], sizeof(float) * (size_t)part[i]);
    }
    if (!rc) rc = np_mul(ly->tz, ly->z, val, E, X, n, z);
    if (!rc) rc = np_mul(ly->tba, ly->ba, (int64_t)h * r, E, X, n, ba);
    if (!rc) rc = np_mul(ly->tal, ly->al, h, E, X, n, al);
    if (rc) return rc;
    NPROF(3, 1);
    dl_ctx dc[NP_SLICE];
    nd_ctx nc[NP_SLICE];
    for (int t = 0; t < n; t++) {
        float *c1 = cv + (size_t)t * cd, *o1 = o + (size_t)t * val;
        const float *z1 = z + (size_t)t * val, *b1 = ba + (size_t)t * h * r;
        dc[t] = (dl_ctx){ m, ly, qkv + (size_t)t * cd, z1, b1, c1, o1, NULL, NULL };
        nc[t] = (nd_ctx){ m, ly, c1, z1, b1, al + (size_t)t * h, o1, NULL, NULL };
    }
    npd_ctx c = { dc, nc, m, n, cd };
    rc_pfor(cd, 256, npd_conv, &c);
    rc_pfor(n, 4, npd_unit, &c);
    NPROF(4, 1);
    rc_pfor(h, 1, npd_heads, &c);
    NPROF(5, 1);
    rc = np_mul(ly->to, ly->o, E, val, o, n, O);
    NPROF(6, 1);
    return rc;
}

/* T prompt tokens. H [T, n_embd]: the embeddings in; out, what the head (and
 * a draft head) is given for each token. */
static int nemo_prompt(const rc_model *m, float *H, int64_t pos, int T, int32_t *used) {
    const int E = m->n_embd, hs = m->hc, hd = m->hd, nh = m->n_head, nkv = m->n_kv;
    const int A = nh * hd, KV = nkv * hd, Lat = m->lat > 0 ? m->lat : 1;
    const int ne = m->n_expert > 0 ? m->n_expert : 1;
    const int hg = m->nk, r = m->n_rep, val = hg * m->dv, cd = hg * (m->d_state + r * (m->d_state + m->dv));
    if (hs < 1 || hs > 8 || hg < 0 || hg > 256 || r < 1 || r > 8 || m->d_conv < 2 || nkv < 1 ||
        !m->head_read) return -1;
    int K = m->n_used > 64 ? 64 : m->n_used;
    if (K > ne) K = ne;
    if (K < 1) K = 1;
    int F = m->n_ff_sh > m->n_ff_max ? m->n_ff_sh : m->n_ff_max;
    if (F < 32) F = 32;
    rc_init();
    g_relu_clamp = m->relu_clamp;
    const size_t HE = (size_t)hs * E, S = T < NP_SLICE ? T : NP_SLICE;
    size_t ws = (size_t)(3 * cd + 2 * val + hg * r + hg);           /* a slice's scratch */
    if ((size_t)(2 * A + 2 * KV) > ws) ws = (size_t)(2 * A + 2 * KV);
    if ((size_t)F > ws) ws = (size_t)F;
    const int moe = m->n_expert > 0 && m->n_ff > 0;
    np_ctx c;
    memset(&c, 0, sizeof c);
    c.m = m; c.K = K; c.pos = pos; c.HE = HE; c.X = H;
    float *wk = (float *)_mm_malloc(sizeof(float) * (S * ws + 64), 32);
    c.R = (float *)_mm_malloc(sizeof(float) * (size_t)T * HE + 64, 32);
    c.O = (float *)_mm_malloc(sizeof(float) * (size_t)T * E + 64, 32);
    c.routed = (float *)_mm_malloc(sizeof(float) * (size_t)T * E + 64, 32);
    c.probs = (float *)_mm_malloc(sizeof(float) * (size_t)T * ne + 64, 32);
    c.lo = (float *)_mm_malloc(sizeof(float) * (size_t)T * Lat + 64, 32);
    c.dout = moe ? (float *)_mm_malloc(sizeof(float) * (size_t)T * K * Lat + 64, 32) : NULL;
    float *lat = (float *)_mm_malloc(sizeof(float) * (size_t)T * Lat + 64, 32);
    float *O2 = (float *)_mm_malloc(sizeof(float) * S * E + 64, 32);
    c.ex = (int32_t *)malloc(sizeof(int32_t) * (size_t)T * K);
    c.wt = (float *)malloc(sizeof(float) * (size_t)T * K);
    int32_t *who = (int32_t *)malloc(sizeof(int32_t) * ((size_t)T * K + 2 * (size_t)ne + 2));
    int rc = wk && c.R && c.O && c.routed && c.probs && c.lo && (c.dout || !moe) && lat && O2 &&
             c.ex && c.wt && who ? 0 : -2;
    int n_run = 0;
    for (int t = 0; t < T && !rc; t++)
        for (int s = 0; s < hs; s++)
            memcpy(c.R + (size_t)t * HE + (size_t)s * E, H + (size_t)t * E, sizeof(float) * (size_t)E);
    double t0_ = rc_now();
    for (int L = 0; L < m->n_layer && !rc; L++) {
        const rc_layer *ly = &m->layers[L];
        c.ly = ly; c.L = L;
        if ((rc = np_each(&c, NP_READ_A, T))) break;
        NPROF(1, 6);
        for (int a = 0; a < T && !rc; a += NP_SLICE) {
            const int n = T - a < NP_SLICE ? T - a : NP_SLICE;
            const float *x = c.X + (size_t)a * E;
            float *o = c.O + (size_t)a * E;
            if (ly->kind == 3) { rc = np_delta(m, ly, x, n, o, wk); t0_ = rc_now(); continue; }
            float *q = wk, *att = q + (size_t)n * A, *k = att + (size_t)n * A, *v = k + (size_t)n * KV;
            rc = np_mul(ly->tq, ly->q, A, E, x, n, q);
            if (!rc) rc = np_mul(ly->tk, ly->k, KV, E, x, n, k);
            if (!rc) rc = np_mul(ly->tv, ly->v, KV, E, x, n, v);
            NPROF(7, 1);
            if (rc) break;
            const int64_t p = pos + a;
            rc_quant_rows(k, (int64_t)n * nkv, hd, ly->kq + p * nkv * hd, ly->ks + p * nkv);
            rc_quant_rows(v, (int64_t)n * nkv, hd, ly->vq + p * nkv * hd, ly->vs + p * nkv);
            rc = attn_impl(q, ly->kq, ly->ks, ly->vq, ly->vs, p, n, nh, nkv, hd,
                           1.0f / sqrtf((float)hd), 0, NULL, att);
            if (!rc) rc = np_mul(ly->to, ly->o, E, A, att, n, o);
            NPROF(8, 1);
        }
        if (!rc) rc = np_each(&c, NP_WRITE_A, T);
        NPROF(2, 1);
        if (rc || !ly->ffn_norm) continue;          /* a layer with attention only */
        if ((rc = np_each(&c, NP_READ_F, T))) break;
        NPROF(1, 6);
        const int nf = ly->router ? m->n_ff_sh : ly->n_ff_l;
        const int tu = ly->router ? ly->tsu : ly->tu, td = ly->router ? ly->tsd : ly->td;
        const uint8_t *up = ly->router ? ly->su : ly->u, *dn = ly->router ? ly->sd : ly->d;
        for (int a = 0; a < T && !rc; a += NP_SLICE) {      /* plain, or the shared expert */
            const int n = T - a < NP_SLICE ? T - a : NP_SLICE;
            rc = np_mul(tu, up, nf, E, c.X + (size_t)a * E, n, wk);
            for (size_t j = 0; j < (size_t)n * nf; j++) wk[j] = relu_sq(wk[j], m->relu_clamp);
            if (!rc) rc = np_mul(td, dn, E, nf, wk, n, c.O + (size_t)a * E);
        }
        NPROF(ly->router ? 14 : 15, 7);
        if (ly->router && !rc) {
            for (int a = 0; a < T && !rc; a += NP_SLICE) {
                const int n = T - a < NP_SLICE ? T - a : NP_SLICE;
                rc = np_mul(-1, (const uint8_t *)ly->router, ne, E, c.routed + (size_t)a * E, n,
                            c.probs + (size_t)a * ne);
                if (!rc) rc = np_mul(ly->tld, ly->ld, Lat, E, c.routed + (size_t)a * E, n,
                                     lat + (size_t)a * Lat);
            }
            if (!rc) rc = np_each(&c, NP_PICK, T);
            NPROF(9, 0);
            if (rc) break;
            npx_ctx x = { ly, K, m->n_ff, Lat, 0, m->relu_clamp, lat, c.dout, NULL, NULL, NULL, 0 };
            rc = np_experts(&x, ne, T, c.ex, who);
            n_run += T * K;
            NPROF(12, 4);
            if (!rc) rc = np_each(&c, NP_SUM, T);
            for (int a = 0; a < T && !rc; a += NP_SLICE) {
                const int n = T - a < NP_SLICE ? T - a : NP_SLICE;
                rc = np_mul(ly->tlu, ly->lu, E, Lat, c.lo + (size_t)a * Lat, n, O2);
                float *o = c.O + (size_t)a * E;
                for (size_t j = 0; j < (size_t)n * E; j++) o[j] += O2[j];
            }
            NPROF(13, 7);
        }
        if (!rc) rc = np_each(&c, NP_WRITE_F, T);
        NPROF(2, 7);
    }
    if (!rc) rc = np_each(&c, NP_HEAD, T);
    if (used) *used = n_run;
    _mm_free(wk); _mm_free(c.R); _mm_free(c.O); _mm_free(c.routed); _mm_free(c.probs); _mm_free(c.lo);
    _mm_free(c.dout); _mm_free(lat); _mm_free(O2); free(c.ex); free(c.wt); free(who);
    return rc;
}
#endif
