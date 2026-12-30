/* Bound for any speed, heading and steering: poses are cells (speed band x heading sector) that cover everything. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define HH 48
#define INF 1e20f
#define QU 1e-4            /* leg costs stored in 0.1 ms steps, rounded down */
static const uint16_t *CT; static int cn, NB; static double cw; static double LO[32], HI[32], NM[32], WD[32], EP[32]; static const double KR = .55, KS = .91;
void set_cells(const uint16_t *t, int nb, int n, double w, const double *lo, const double *hi, const double *nm, const double *wd, const double *ep) { CT = t; NB = nb; cn = n; cw = w; for (int k = 0; k < nb; k++) { LO[k] = lo[k]; HI[k] = hi[k]; NM[k] = nm[k]; WD[k] = wd[k]; EP[k] = ep[k]; } }
static double pmax(int s, double ph) { ph = fabs(remainder(ph, 2*M_PI)); double c = ph <= WD[s] ? 1 : cos(ph-WD[s]); return c > 0 ? HI[s]*c : LO[s]*c; }
static double pmin(int s, double ph) { return -pmax(s, ph+M_PI); }
static inline double leg(int s0, int s1, double x, double y, int k, double co, double si) {   /* k = relative heading 0..47, frame of heading0 */
    if (k > 24) { k = HH-k; y = -y; } int i = (int)floor((x+cw)/(2*cw)*cn), j = (int)floor((y+cw)/(2*cw)*cn);
    if (i >= 0 && j >= 0 && i < cn && j < cn) return CT[((((size_t)s0*NB+s1)*25+k)*cn+i)*cn+j]*.001;
    double ph = atan2(y, x), q1 = ph - k*2*M_PI/HH, r = hypot(x, y), a = fmin(fmax(1-KR, pmin(s0, ph)), pmax(s0, ph)), b = pmax(s1, q1);
    return r + KR*(a-NM[s0]*cos(ph)) - KS*(b-NM[s1]*cos(q1)) - EP[s0] - EP[s1] + .5*(1-a)*(1-a) + .5*(1-b)*(1-b); }
double base_far(int s, int h, double dx, double dy, int out) { double ph = atan2(dy, dx) - h*2*M_PI/HH, r = hypot(dx, dy); if (r < 2.) return -1;
    if (out) { double b = pmax(s, ph); return r - KS*(b-NM[s]*cos(ph)) - EP[s] + .5 + .5*(1-b)*(1-b); }
    double a = fmin(fmax(1-KR, pmin(s, ph)), pmax(s, ph)); return r + KR*(a-NM[s]*cos(ph)) - EP[s] + .5 + .5*(1-a)*(1-a); }
void legs(int n, const int *s0, const int *s1, const int *h0, const int *h1, const double *d, double *o) { for (int i = 0; i < n; i++) { double an = h0[i]*2*M_PI/HH, c = cos(an), s = sin(an); o[i] = leg(s0[i], s1[i], c*d[2*i]+s*d[2*i+1], -s*d[2*i]+c*d[2*i+1], ((h1[i]-h0[i])%HH+HH)%HH, c, s); } }
/* R,A normalised points [n][D][2]; add in seconds per pose; Tu seconds per unit */
void build_min(int n, int D, const double *R, const double *A, const int *ps, const int *ph, const double *add, double Tu, const double *X, const unsigned char *full, float *cma, float *cmb) {
    double am = 1e9; for (int b = 0; b < D; b++) am = add[b] < am ? add[b] : am;
    #pragma omp parallel for schedule(dynamic,2)
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { float *ma = cma+((size_t)i*n+j)*D, *mb = cmb+((size_t)i*n+j)*D; for (int a = 0; a < D; a++) ma[a] = mb[a] = 1e6f; if (i == j) continue;
        /* far targets: progress along the straight line. The least value over all velocities u, w and both offsets o of  n.o(u) + (1-n.u)^2/2 - n.o(w) - .36 n.w + (1-n.w)^2/2  is -.5346 (bound_parts.py), so distance - .54 is a valid bound */
        double dd = hypot(X[2*i]-X[2*j], X[2*i+1]-X[2*j+1]); if (!full[i*n+j] && dd > 2.5) { for (int a = 0; a < D; a++) ma[a] = mb[a] = (dd-.54)*Tu + am; continue; }
        for (int a = 0; a < D; a++) { double an = ph[a]*2*M_PI/HH, c = cos(an), s = sin(an); for (int b = 0; b < D; b++) { double dx = A[(j*D+b)*2]-R[(i*D+a)*2], dy = A[(j*D+b)*2+1]-R[(i*D+a)*2+1]; float v = leg(ps[a], ps[b], c*dx+s*dy, -s*dx+c*dy, ((ph[b]-ph[a])%HH+HH)%HH, c, s)*Tu + add[b]; if (v < ma[a]) ma[a] = v; if (v < mb[b]) mb[b] = v; } } } }
void build_near(int n, int D, int nb, const int *nbr, const double *R, const double *A, const int *ps, const int *ph, const double *add, double Tu, uint16_t *Cn, uint16_t *rm) {
    #pragma omp parallel for schedule(dynamic,2)
    for (int j = 0; j < n; j++) for (int u = 0; u < nb; u++) { int i = nbr[j*nb+u]; for (int a = 0; a < D; a++) { double an = ph[a]*2*M_PI/HH, c = cos(an), s = sin(an); uint16_t m = 65535, *o = Cn+(((size_t)j*nb+u)*D+a)*D;
        for (int b = 0; b < D; b++) { double dx = A[(j*D+b)*2]-R[(i*D+a)*2], dy = A[(j*D+b)*2+1]-R[(i*D+a)*2+1]; double v = (leg(ps[a], ps[b], c*dx+s*dy, -s*dx+c*dy, ((ph[b]-ph[a])%HH+HH)%HH, c, s)*Tu + add[b])/QU; o[b] = v > 65535 ? 65535 : (uint16_t)v; if (o[b] < m) m = o[b]; } rm[((size_t)j*nb+u)*D+a] = m; } } }
/* cheapest priced route with l = 1..Q seeds, 2-cycles forbidden on near legs */
double route(int n, int D, int Q, int nb, const int *nbr, const uint16_t *Cn, const uint16_t *rm, const float *cma, const float *cmb, const unsigned char *isnear, int use, int far, const float *ST, const float *EN, const double *lam, int *cnt, double *rcl) {
    size_t W = (size_t)n*D; float *f1 = malloc(4*W*(Q+1)), *f2 = malloc(4*W*(Q+1)); int *p1 = malloc(4*W*(Q+1)), *p2 = malloc(4*W*(Q+1)); float *m1 = malloc(4*n); int *a1 = malloc(4*n);
    for (int i = 0; i < n; i++) for (int a = 0; a < D; a++) { size_t z = W+i*D+a; f1[z] = ST[i*D+a]-lam[i]; f2[z] = INF; p1[z] = p2[z] = -1; }
    for (int l = 1; l <= Q; l++) {
        double best = 1e30; for (size_t z = 0; z < W; z++) { double v = (double)f1[W*l+z]+EN[z]; if (v < best) best = v; } rcl[l] = best; if (l == Q) break;
        const float *g1 = f1+W*l, *g2 = f2+W*l; const int *q1 = p1+W*l;
        for (int i = 0; i < n; i++) { m1[i] = INF; for (int a = 0; a < D; a++) if (g1[i*D+a] < m1[i]) { m1[i] = g1[i*D+a]; a1[i] = i*D+a; } }
        #pragma omp parallel for schedule(dynamic,4)
        for (int j = 0; j < n; j++) { float b1[2048], b2[2048], t[2048]; int s1[2048], s2[2048], ta[2048]; for (int b = 0; b < D; b++) { b1[b] = b2[b] = INF; s1[b] = s2[b] = -1; }
            #define PUT for (int b = 0; b < D; b++) { int k1 = t[b] < b1[b], k2 = t[b] < b2[b]; b2[b] = k1 ? b1[b] : k2 ? t[b] : b2[b]; s2[b] = k1 ? s1[b] : k2 ? ta[b] : s2[b]; b1[b] = k1 ? t[b] : b1[b]; s1[b] = k1 ? ta[b] : s1[b]; }
            float worst = INF;
            for (int u = 0; u < use; u++) { int i = nbr[j*nb+u]; for (int b = 0; b < D; b++) t[b] = INF; int any = 0;
                for (int a = 0; a < D; a++) { size_t z = (size_t)i*D+a; float g = (q1[z] >= 0 && q1[z]/D == j) ? g2[z] : g1[z]; if (g + rm[((size_t)j*nb+u)*D+a]*(float)QU >= worst) continue; any = 1; const uint16_t *r = Cn+(((size_t)j*nb+u)*D+a)*D; int zi = (int)z; for (int b = 0; b < D; b++) { float v = g+r[b]*(float)QU; int k = v < t[b]; t[b] = k ? v : t[b]; ta[b] = k ? zi : ta[b]; } }
                if (any) { PUT worst = 0; float w = -INF; for (int b = 0; b < D; b++) w = b2[b] > w ? b2[b] : w; worst = w; } }
            if (far) for (int i = 0; i < n; i++) if (i != j && !isnear[i*n+j]) { const float *A = cma+((size_t)i*n+j)*D, *B = cmb+((size_t)i*n+j)*D; float w = INF; for (int a = 0; a < D; a++) { float v = g1[i*D+a]+A[a]; w = v < w ? v : w; } for (int b = 0; b < D; b++) { float v = m1[i]+B[b]; t[b] = v > w ? v : w; ta[b] = a1[i]; } PUT }
            for (int b = 0; b < D; b++) { size_t z = W*(l+1)+j*D+b; f1[z] = b1[b]-lam[j]; f2[z] = b2[b]-lam[j]; p1[z] = s1[b]; p2[z] = s2[b]; } } }
    int z = 0; double bs = 1e30; for (size_t q = 0; q < W; q++) { double v = (double)f1[W*Q+q]+EN[q]; if (v < bs) { bs = v; z = q; } }
    memset(cnt, 0, sizeof(int)*n); int nxt = -1;
    for (int l = Q; l >= 1 && z >= 0; l--) { int i = z/D; cnt[i]++; int o = p1[W*l+z]; if (l > 1 && o >= 0 && o/D == nxt) o = p2[W*l+z]; nxt = i; z = o; }
    free(f1); free(f2); free(p1); free(p2); free(m1); free(a1); return rcl[Q]; }
