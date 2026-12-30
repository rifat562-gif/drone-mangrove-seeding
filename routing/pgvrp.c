/* Pose-aware routing core for the release-pose GVRP.
   Costs: C[N][N][D][D] (float), st[N][D], en[N][D]. Objective = sum of sortie flight
   times + turnaround per sortie. Every route cost is the exact heading DP. */
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int N, D;
static const float *C, *ST, *EN;
#define CC(a,b,h,k) C[(((size_t)(a)*N+(b))*D+(h))*D+(k)]

void set_data(int n, int d, const float *c, const float *st, const float *en) {
    N = n; D = d; C = c; ST = st; EN = en;
}

/* exact best-heading cost of one sortie (base -> r[0..L-1] -> base) */
double route_cost(const int *r, int L) {
    if (L == 0) return 0.0;
    double f[64], g[64];
    for (int h = 0; h < D; h++) f[h] = ST[r[0]*D+h];
    for (int k = 1; k < L; k++) {
        int a = r[k-1], b = r[k];
        for (int q = 0; q < D; q++) {
            double m = 1e30;
            for (int h = 0; h < D; h++) { double v = f[h] + CC(a,b,h,q); if (v < m) m = v; }
            g[q] = m;
        }
        memcpy(f, g, sizeof(double)*D);
    }
    double m = 1e30;
    for (int h = 0; h < D; h++) { double v = f[h] + EN[r[L-1]*D+h]; if (v < m) m = v; }
    return m;
}

/* headings of one sortie (for output) */
double route_heads(const int *r, int L, int *heads) {
    double f[64], g[64]; int *bp = malloc(sizeof(int)*L*D);
    for (int h = 0; h < D; h++) f[h] = ST[r[0]*D+h];
    for (int k = 1; k < L; k++) {
        int a = r[k-1], b = r[k];
        for (int q = 0; q < D; q++) {
            double m = 1e30; int arg = 0;
            for (int h = 0; h < D; h++) { double v = f[h] + CC(a,b,h,q); if (v < m) { m = v; arg = h; } }
            g[q] = m; bp[k*D+q] = arg;
        }
        memcpy(f, g, sizeof(double)*D);
    }
    double m = 1e30; int arg = 0;
    for (int h = 0; h < D; h++) { double v = f[h] + EN[r[L-1]*D+h]; if (v < m) { m = v; arg = h; } }
    heads[L-1] = arg;
    for (int k = L-1; k > 0; k--) heads[k-1] = bp[k*D+heads[k]];
    free(bp);
    return m;
}

/* Pose-aware Split: for a giant tour, choose sortie breaks AND all headings exactly.
   O(n Q D^2). cuts_out gets the start index of each sortie; returns objective. */
double split(const int *o, int n, int cap, double battery, double turn, int *cuts_out, int *nsort) {
    double *f = malloc(sizeof(double)*(n+1)); int *pred = malloc(sizeof(int)*(n+1));
    double g[64], h2[64];
    for (int j = 0; j <= n; j++) { f[j] = 1e30; pred[j] = -1; }
    f[0] = 0.0;
    for (int i = 0; i < n; i++) {
        if (f[i] >= 1e29) continue;
        for (int h = 0; h < D; h++) g[h] = ST[o[i]*D+h];
        for (int j = i; j < n && j < i + cap; j++) {
            if (j > i) {
                int a = o[j-1], b = o[j];
                for (int q = 0; q < D; q++) {
                    double m = 1e30;
                    for (int h = 0; h < D; h++) { double v = g[h] + CC(a,b,h,q); if (v < m) m = v; }
                    h2[q] = m;
                }
                memcpy(g, h2, sizeof(double)*D);
            }
            double m = 1e30;
            for (int h = 0; h < D; h++) { double v = g[h] + EN[o[j]*D+h]; if (v < m) m = v; }
            if (m > battery) break;
            if (f[i] + m + turn < f[j+1]) { f[j+1] = f[i] + m + turn; pred[j+1] = i; }
        }
    }
    double obj = f[n];
    int cnt = 0, j = n, tmp[4096];
    while (j > 0 && pred[j] >= 0) { tmp[cnt++] = pred[j]; j = pred[j]; }
    for (int k = 0; k < cnt; k++) cuts_out[k] = tmp[cnt-1-k];
    *nsort = cnt;
    free(f); free(pred);
    return obj;
}

/* ---------------- local search over a set of sorties ----------------
   Each sortie keeps forward vectors F[k][h] (best time base -> site k, leaving k on
   heading h) and backward vectors B[k][h] (best time from site k on heading h -> base).
   Moves between sorties are then evaluated in O(D^2) per changed sortie. */
static int R, CAP;
static int *RT, *LEN, *RID, *POS;
static double *RC, *FW, *BW;      /* FW[(r*CAP+k)*D+h] */
static double BAT, TURN;
static int bufA[512], bufB[512];
#define FV(r,k) (&FW[((size_t)(r)*CAP+(k))*D])
#define BV(r,k) (&BW[((size_t)(r)*CAP+(k))*D])

static void rebuild(int r) {
    int L = LEN[r]; int *x = &RT[r*CAP];
    for (int k = 0; k < L; k++) { RID[x[k]] = r; POS[x[k]] = k; }
    if (!L) { RC[r] = 0.0; return; }
    double *f = FV(r,0);
    for (int h = 0; h < D; h++) f[h] = ST[x[0]*D+h];
    for (int k = 1; k < L; k++) {
        double *p = FV(r,k-1), *q = FV(r,k);
        for (int b = 0; b < D; b++) { double m = 1e30;
            for (int a = 0; a < D; a++) { double v = p[a] + CC(x[k-1],x[k],a,b); if (v < m) m = v; }
            q[b] = m; }
    }
    double *bl = BV(r,L-1);
    for (int h = 0; h < D; h++) bl[h] = EN[x[L-1]*D+h];
    for (int k = L-2; k >= 0; k--) {
        double *nx = BV(r,k+1), *q = BV(r,k);
        for (int a = 0; a < D; a++) { double m = 1e30;
            for (int b = 0; b < D; b++) { double v = CC(x[k],x[k+1],a,b) + nx[b]; if (v < m) m = v; }
            q[a] = m; }
    }
    double m = 1e30; double *f0 = FV(r,0), *b0 = BV(r,0);
    for (int h = 0; h < D; h++) { double v = b0[h] + ST[x[0]*D+h]; if (v < m) m = v; }
    (void)f0; RC[r] = m;
}

/* forward-propagate vector g (leaving node a) into node b */
static void step(const double *g, int a, int b, double *out) {
    for (int q = 0; q < D; q++) { double m = 1e30;
        for (int h = 0; h < D; h++) { double v = g[h] + CC(a,b,h,q); if (v < m) m = v; }
        out[q] = m; }
}
static double close_join(const double *g, int a, int b, const double *bw) {
    double m = 1e30;
    for (int h = 0; h < D; h++) for (int q = 0; q < D; q++) {
        double v = g[h] + CC(a,b,h,q) + bw[q]; if (v < m) m = v; }
    return m;
}
static double close_end(const double *g, int a) {
    double m = 1e30; for (int h = 0; h < D; h++) { double v = g[h] + EN[a*D+h]; if (v < m) m = v; } return m;
}

/* cost of route r with positions [i..j] replaced by seg[0..sl-1] (sl may be 0) */
static double eval_replace(int r, int i, int j, const int *seg, int sl) {
    int L = LEN[r]; int *x = &RT[r*CAP];
    int has_pre = i > 0, has_suf = j < L-1;
    if (!has_pre && !sl && !has_suf) return 0.0;
    double g[64], t[64]; int last;
    if (has_pre) { memcpy(g, FV(r,i-1), sizeof(double)*D); last = x[i-1];
        for (int s = 0; s < sl; s++) { step(g, last, seg[s], t); memcpy(g, t, sizeof(double)*D); last = seg[s]; }
    } else if (sl) { for (int h = 0; h < D; h++) g[h] = ST[seg[0]*D+h]; last = seg[0];
        for (int s = 1; s < sl; s++) { step(g, last, seg[s], t); memcpy(g, t, sizeof(double)*D); last = seg[s]; }
    } else { /* only suffix */
        double m = 1e30, *b = BV(r,j+1);
        for (int h = 0; h < D; h++) { double v = ST[x[j+1]*D+h] + b[h]; if (v < m) m = v; }
        return m; }
    if (has_suf) return close_join(g, last, x[j+1], BV(r,j+1));
    return close_end(g, last);
}
/* cost of route r with seg inserted before position p (0..L) */
static double eval_insert(int r, int p, const int *seg, int sl) {
    int L = LEN[r]; int *x = &RT[r*CAP];
    double g[64], t[64]; int last;
    if (p > 0) { memcpy(g, FV(r,p-1), sizeof(double)*D); last = x[p-1];
        for (int s = 0; s < sl; s++) { step(g, last, seg[s], t); memcpy(g, t, sizeof(double)*D); last = seg[s]; } }
    else { for (int h = 0; h < D; h++) g[h] = ST[seg[0]*D+h]; last = seg[0];
        for (int s = 1; s < sl; s++) { step(g, last, seg[s], t); memcpy(g, t, sizeof(double)*D); last = seg[s]; } }
    if (p < L) return close_join(g, last, x[p], BV(r,p));
    return close_end(g, last);
}
/* prefix of r1 up to i (inclusive, i=-1: empty) joined to suffix of r2 from j (j=LEN: empty) */
static double eval_cross(int r1, int i, int r2, int j) {
    int L2 = LEN[r2];
    if (i < 0 && j >= L2) return 0.0;
    if (i < 0) { double m = 1e30, *b = BV(r2,j); int y = RT[r2*CAP+j];
        for (int h = 0; h < D; h++) { double v = ST[y*D+h] + b[h]; if (v < m) m = v; } return m; }
    int a = RT[r1*CAP+i];
    if (j >= L2) return close_end(FV(r1,i), a);
    return close_join(FV(r1,i), a, RT[r2*CAP+j], BV(r2,j));
}

static double pen(int ln, int lo) { return TURN * ((ln > 0) - (lo > 0)); }


/* node-level activity queue: only sites whose neighbours in a sortie changed are re-examined */
static int *TOUCH, *PRV, *NXT, *ACT, *QU, QH, QN, NN;
static void activate(int u) { if (!ACT[u]) { ACT[u] = 1; QU[(QH+QN) % NN] = u; QN++; } }
static void links(int r, int act) {
    int L = LEN[r], *x = &RT[r*CAP];
    for (int k = 0; k < L; k++) {
        int p = k ? x[k-1] : -1, q = k < L-1 ? x[k+1] : -1, u = x[k];
        if (act && (PRV[u] != p || NXT[u] != q)) activate(u);
        PRV[u] = p; NXT[u] = q;
    }
}
static void commit(int r, const int *buf, int L) {
    memcpy(&RT[r*CAP], buf, sizeof(int)*L); LEN[r] = L; rebuild(r); links(r, 1); TOUCH[r] = 1;
}
static void ls_core(int n, const int *nbr, int K) {
    while (QN > 0) {
        int u = QU[QH]; QH = (QH+1) % NN; QN--; ACT[u] = 0;
        {
            int improved = 0;
            for (int kk = 0; kk < K; kk++) {
                int v = nbr[u*K+kk];
                int ru = RID[u], rv = RID[v], pu = POS[u], pv = POS[v];
                int Lu = LEN[ru], Lv = LEN[rv];
                if (ru != rv) {
                    double old = RC[ru] + RC[rv];
                    /* relocate segment (len 1..3, maybe reversed) starting at u, before/after v */
                    for (int sl = 1; sl <= 3 && pu + sl <= Lu; sl++) {
                        if (Lv + sl > CAP) break;
                        double ca = eval_replace(ru, pu, pu+sl-1, NULL, 0);
                        if (ca > BAT) continue;
                        for (int rev = 0; rev < 2; rev++) {
                            if (sl == 1 && rev) continue;
                            int seg[3]; for (int s = 0; s < sl; s++) seg[s] = RT[ru*CAP+pu+(rev ? sl-1-s : s)];
                            for (int side = 0; side < 2; side++) {
                                int p = pv + side;
                                double cb = eval_insert(rv, p, seg, sl);
                                if (cb > BAT) continue;
                                double neu = ca + cb + pen(Lu-sl, Lu);
                                if (neu < old - 1e-7) {
                                    int La = 0, Lb = 0;
                                    for (int k = 0; k < Lu; k++) if (k < pu || k >= pu+sl) bufA[La++] = RT[ru*CAP+k];
                                    for (int k = 0; k <= Lv; k++) { if (k == p) for (int s = 0; s < sl; s++) bufB[Lb++] = seg[s];
                                        if (k < Lv) bufB[Lb++] = RT[rv*CAP+k]; }
                                    commit(ru, bufA, La); commit(rv, bufB, Lb);
                                    improved = 1; goto next_u;
                                }
                            }
                        }
                    }
                    /* swap u <-> v */
                    { double ca = eval_replace(ru, pu, pu, &v, 1), cb = eval_replace(rv, pv, pv, &u, 1);
                      if (ca <= BAT && cb <= BAT && ca + cb < old - 1e-7) {
                        memcpy(bufA, &RT[ru*CAP], sizeof(int)*Lu); bufA[pu] = v;
                        memcpy(bufB, &RT[rv*CAP], sizeof(int)*Lv); bufB[pv] = u;
                        commit(ru, bufA, Lu); commit(rv, bufB, Lv); improved = 1; goto next_u; } }
                    /* 2-opt*: (ru[..pu] + rv[pv+1..]) and (rv[..pv] + ru[pu+1..]); also the mirrored cut */
                    for (int mode = 0; mode < 2; mode++) {
                        int i1 = mode ? pu-1 : pu, j1 = mode ? pv : pv+1;   /* mode 1: cut before u and before v */
                        int La = (i1+1) + (Lv - j1), Lb = (j1) + (Lu - i1 - 1);
                        if (La > CAP || Lb > CAP) continue;
                        double ca = eval_cross(ru, i1, rv, j1), cb = eval_cross(rv, j1-1, ru, i1+1);
                        if (ca > BAT || cb > BAT) continue;
                        double neu = ca + cb + pen(La, Lu) + pen(Lb, Lv);
                        if (neu < old - 1e-7) {
                            int a = 0, b = 0;
                            for (int k = 0; k <= i1; k++) bufA[a++] = RT[ru*CAP+k];
                            for (int k = j1; k < Lv; k++) bufA[a++] = RT[rv*CAP+k];
                            for (int k = 0; k < j1; k++) bufB[b++] = RT[rv*CAP+k];
                            for (int k = i1+1; k < Lu; k++) bufB[b++] = RT[ru*CAP+k];
                            commit(ru, bufA, a); commit(rv, bufB, b); improved = 1; goto next_u;
                        }
                    }
                } else {
                    /* intra-sortie moves, evaluated on the changed window only */
                    double old = RC[ru]; int win[512];
                    for (int sl = 1; sl <= 3 && pu + sl <= Lu; sl++) {
                        if (pv >= pu && pv < pu + sl) break;
                        for (int rev = 0; rev < 2; rev++) { if (sl == 1 && rev) continue;
                            for (int side = 0; side < 2; side++) {
                                int p = pv + side;               /* insert before position p (old indexing) */
                                if (p >= pu && p <= pu + sl) continue;   /* no-op */
                                int lo = p < pu ? p : pu, hi = p < pu ? pu + sl - 1 : p - 1;
                                int w = 0, seg[3];
                                for (int t = 0; t < sl; t++) seg[t] = RT[ru*CAP+pu+(rev ? sl-1-t : t)];
                                if (p < pu) { for (int t = 0; t < sl; t++) win[w++] = seg[t];
                                              for (int k = p; k < pu; k++) win[w++] = RT[ru*CAP+k]; }
                                else { for (int k = pu+sl; k < p; k++) win[w++] = RT[ru*CAP+k];
                                       for (int t = 0; t < sl; t++) win[w++] = seg[t]; }
                                double c = eval_replace(ru, lo, hi, win, w);
                                if (c <= BAT && c < old - 1e-7) {
                                    int La = 0;
                                    for (int k = 0; k < lo; k++) bufA[La++] = RT[ru*CAP+k];
                                    for (int t = 0; t < w; t++) bufA[La++] = win[t];
                                    for (int k = hi+1; k < Lu; k++) bufA[La++] = RT[ru*CAP+k];
                                    commit(ru, bufA, La); improved = 1; goto next_u; }
                            } }
                    }
                    { int a = pu < pv ? pu : pv, b = pu < pv ? pv : pu, w = 0;
                      for (int k = b; k >= a; k--) win[w++] = RT[ru*CAP+k];
                      double c = eval_replace(ru, a, b, win, w);
                      if (c <= BAT && c < old - 1e-7) {
                          int La = 0;
                          for (int k = 0; k < a; k++) bufA[La++] = RT[ru*CAP+k];
                          for (int t = 0; t < w; t++) bufA[La++] = win[t];
                          for (int k = b+1; k < Lu; k++) bufA[La++] = RT[ru*CAP+k];
                          commit(ru, bufA, La); improved = 1; goto next_u; } }
                }
            }
            next_u:;
            if (improved) activate(u);
        }
    }
}
static void alloc_state(int n) {
    NN = n; QH = QN = 0;
    RID = malloc(sizeof(int)*n); POS = malloc(sizeof(int)*n); RC = malloc(sizeof(double)*R);
    FW = malloc(sizeof(double)*R*CAP*D); BW = malloc(sizeof(double)*R*CAP*D);
    TOUCH = calloc(R, sizeof(int)); PRV = malloc(sizeof(int)*n); NXT = malloc(sizeof(int)*n);
    ACT = calloc(n, sizeof(int)); QU = malloc(sizeof(int)*n);
}
static void free_state(void) { free(RID); free(POS); free(RC); free(FW); free(BW); free(TOUCH); free(PRV); free(NXT); free(ACT); free(QU); }
static void init_all(int n) {   /* evaluate every sortie, all sites active in random order */
    for (int r = 0; r < R; r++) { rebuild(r); links(r, 0); }
    int *p = malloc(sizeof(int)*n); for (int i = 0; i < n; i++) p[i] = i;
    for (int i = n-1; i > 0; i--) { int j = rand() % (i+1); int t = p[i]; p[i] = p[j]; p[j] = t; }
    for (int i = 0; i < n; i++) activate(p[i]);
    free(p);
}
static double total_obj(void) { double o = 0; for (int r = 0; r < R; r++) if (LEN[r]) o += RC[r] + TURN; return o; }

double local_search(int n, int nroutes, int cap, double battery, double turn,
                    int *rt, int *len, const int *nbr, int K, int max_pass, unsigned seed) {
    R = nroutes; CAP = cap; RT = rt; LEN = len; BAT = battery; TURN = turn;
    alloc_state(n); srand(seed);
    (void)max_pass; init_all(n); ls_core(n, nbr, K);
    double obj = total_obj(); free_state(); return obj;
}


/* ---------------- ruin & recreate iterated local search ---------------- */
static void remove_node(int x) {
    int r = RID[x], p = POS[x], L = LEN[r], b = 0;
    for (int k = 0; k < L; k++) if (k != p) bufA[b++] = RT[r*CAP+k];
    commit(r, bufA, b);
}
static int best_insert(int x, int n) {
    double bestd = 1e30; int br = -1, bp = 0;
    for (int r = 0; r < R; r++) {
        int L = LEN[r];
        if (L >= CAP) continue;
        double old = RC[r] + (L ? 0 : -TURN);
        for (int p = 0; p <= L; p++) {
            double c = eval_insert(r, p, &x, 1);
            if (c > BAT) continue;
            double d = c - old + (L ? 0 : 0) + (L ? 0 : TURN) - (L ? 0 : 0);
            if (!L) d = c + TURN;
            else d = c - RC[r];
            if (d < bestd) { bestd = d; br = r; bp = p; }
            if (!L) break;
        }
    }
    if (br < 0) return 0;
    int L = LEN[br], b = 0;
    for (int k = 0; k <= L; k++) { if (k == bp) bufA[b++] = x; if (k < L) bufA[b++] = RT[br*CAP+k]; }
    commit(br, bufA, b);
    return 1;
}

static double rnd(void) { return rand() / (RAND_MAX + 1.0); }

/* ILS. routes in/out (rt[R*cap], len[R]); xy: site coords for sorting; returns best objective.
   hist_out[2*k]: time, value of improvements (up to hist_max). */
#include <time.h>
double ils(int n, int nroutes, int cap, double battery, double turn, int *rt, int *len,
           const int *nbr, int K, const double *xy, double time_limit, unsigned seed,
           int rmin, int rmax, double temp0, double *hist_out, int hist_max, int *n_hist, long *iters) {
    R = nroutes; CAP = cap; RT = rt; LEN = len; BAT = battery; TURN = turn;
    alloc_state(n); srand(seed);
    init_all(n); ls_core(n, nbr, K);
    int *brt = malloc(sizeof(int)*R*CAP), *blen = malloc(sizeof(int)*R);
    int *crt = malloc(sizeof(int)*R*CAP), *clen = malloc(sizeof(int)*R);
    double best = total_obj(), cur = best;
    memcpy(brt, RT, sizeof(int)*R*CAP); memcpy(blen, LEN, sizeof(int)*R);
    memcpy(crt, RT, sizeof(int)*R*CAP); memcpy(clen, LEN, sizeof(int)*R);
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    int nh = 0; long it = 0; int removed[256];
    if (hist_max) { hist_out[0] = 0; hist_out[1] = best; nh = 1; }
    for (;;) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double el = (t1.tv_sec - t0.tv_sec) + 1e-9*(t1.tv_nsec - t0.tv_nsec);
        if (el > time_limit) break;
        it++;
        for (int r = 0; r < R; r++) TOUCH[r] = 0;
        /* ruin: a random site and its nearest neighbours */
        int nr = rmin + rand() % (rmax - rmin + 1); if (nr > K + 1) nr = K + 1;
        int c = rand() % n; int m = 0;
        removed[m++] = c;
        for (int k = 0; k < K && m < nr; k++) if (rnd() < 0.8) removed[m++] = nbr[c*K+k];
        for (int k = 0; k < m; k++) remove_node(removed[k]);
        /* recreate in random order (or by distance from the base) */
        for (int k = m-1; k > 0; k--) { int j = rand() % (k+1); int t = removed[k]; removed[k] = removed[j]; removed[j] = t; }
        int ok = 1;
        for (int k = 0; k < m; k++) if (!best_insert(removed[k], n)) { ok = 0; break; }
        if (ok) ls_core(n, nbr, K);
        double o = ok ? total_obj() : 1e30;
        double T = temp0 * (1.0 - el / time_limit);
        if (o < cur - 1e-7 || (T > 0 && rnd() < exp(-(o - cur) / T))) {
            cur = o; for (int r = 0; r < R; r++) if (TOUCH[r]) { memcpy(&crt[r*CAP], &RT[r*CAP], sizeof(int)*CAP); clen[r] = LEN[r]; }
            if (o < best - 1e-7) {
                best = o; memcpy(brt, RT, sizeof(int)*R*CAP); memcpy(blen, LEN, sizeof(int)*R);
                if (nh < hist_max) { hist_out[2*nh] = el; hist_out[2*nh+1] = best; nh++; }
            }
        } else {
            while (QN > 0) { ACT[QU[QH]] = 0; QH = (QH+1) % NN; QN--; }
            for (int r = 0; r < R; r++) if (TOUCH[r]) { memcpy(&RT[r*CAP], &crt[r*CAP], sizeof(int)*CAP); LEN[r] = clen[r]; rebuild(r); links(r, 0); }
        }
    }
    memcpy(RT, brt, sizeof(int)*R*CAP); memcpy(LEN, blen, sizeof(int)*R);
    free(brt); free(blen); free(crt); free(clen); free_state();
    *n_hist = nh; *iters = it;
    return best;
}
