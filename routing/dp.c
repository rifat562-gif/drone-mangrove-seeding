/* cheapest way through a short window of seeds, both ends fixed; velocities from the 120-lattice (or a subset) */
#include <string.h>
#include "cost.c"
#define DM 120
#define ML 24
/* one window: m free seeds x[], left/right end: kind 0 = base at rest, 1 = seed with given release point / run-in start and nearest lattice pose */
static double one(int m, const double *x, int lk, const double *lr, int lp, int rk, const double *ra, int rp, int D, const int *ps, const double *off, const double *run, const double *add, double Tu, int *arg) {
    static __thread double f[DM], g[DM]; static __thread short bp[ML][DM];
    for (int b = 0; b < D; b++) { int p = ps[b]; double ax = x[0]-off[2*p]-run[2*p], ay = x[1]-off[2*p+1]-run[2*p+1]; f[b] = (lk ? mvt(lp/H, p/H, ax-lr[0], ay-lr[1], lp%H, p%H) : rst(p/H, ax, ay, p%H))*Tu + add[p]; }
    for (int k = 1; k < m; k++) { double mn = 1e30; for (int a = 0; a < D; a++) mn = f[a] < mn ? f[a] : mn;
        for (int b = 0; b < D; b++) { int p = ps[b]; double ax = x[2*k]-off[2*p]-run[2*p], ay = x[2*k+1]-off[2*p+1]-run[2*p+1], best = 1e30; int ar = 0;
            for (int a = 0; a < D; a++) { int o = ps[a]; double dx = ax-x[2*k-2]+off[2*o], dy = ay-x[2*k-1]+off[2*o+1]; if (f[a]+hypot(dx,dy)*Tu >= best) continue; double v = f[a]+mvt(o/H, p/H, dx, dy, o%H, p%H)*Tu; if (v < best) { best = v; ar = a; } }
            g[b] = best+add[p]; bp[k][b] = ar; } memcpy(f, g, sizeof(double)*D); }
    double best = 1e30; int ar = 0; for (int a = 0; a < D; a++) { int o = ps[a]; double rx = x[2*m-2]-off[2*o], ry = x[2*m-1]-off[2*o+1]; double v = f[a] + (rk ? mvt(o/H, rp/H, ra[0]-rx, ra[1]-ry, o%H, rp%H) : rst(o/H, rx, ry, (o%H+H/2)%H))*Tu; if (v < best) { best = v; ar = a; } }
    if (arg) for (int k = m-1; k >= 0; k--) { arg[k] = ps[ar]; if (k) ar = bp[k][ar]; }
    return best; }
void windows(int nw, const int *m, const double *x, const int *lk, const double *lr, const int *lp, const int *rk, const double *ra, const int *rp, int D, const int *ps, const double *off, const double *run, const double *add, double Tu, double *out, int *arg) {
    #pragma omp parallel for schedule(dynamic,16)
    for (int w = 0; w < nw; w++) out[w] = m[w] ? one(m[w], x+(size_t)w*2*ML, lk[w], lr+2*w, lp[w], rk[w], ra+2*w, rp[w], D, ps, off, run, add, Tu, arg ? arg+(size_t)w*ML : 0) : 0; }
double tq(double dx, double dy, int p, int o) { return p < 0 ? rst(o/H, dx, dy, o%H) : o < 0 ? rst(p/H, dx, dy, (p%H+H/2)%H) : mvt(p/H, o/H, dx, dy, p%H, o%H); }
