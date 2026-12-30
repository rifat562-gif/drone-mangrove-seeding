/* Minimum time of a planar point mass between two (position, velocity) states, |a|<=1, |v|<=1 (normalised), N acceleration steps.
   For fixed T the problem is convex. s(T) = smallest slack with |a|^2 <= 1+s, |v|^2 <= 1+s, by a barrier Newton method in the
   null space of the end conditions. s(T) is continuous, so narrow feasible windows are found by following its local minima. */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#define N 16
#define M (N-2)
static double Z[N][M], CV[N][M];           /* null-space basis per axis; CV = cumulative sums (velocity) */
static double Q1[N], Q2[N]; static int ready = 0; static double wr[N];
static void init(void) {                   /* rows: sum a = b1 ; sum w a = b2, w_k = N-k-.5 */
    double B[N][N]; for (int k = 0; k < N; k++) wr[k] = N-k-.5;
    double u[N], w[N], n1 = sqrt(N), m = 0; for (int k = 0; k < N; k++) { u[k] = 1/n1; m += wr[k]/n1; }
    double n2 = 0; for (int k = 0; k < N; k++) { w[k] = wr[k] - m*u[k]; n2 += w[k]*w[k]; } n2 = sqrt(n2); for (int k = 0; k < N; k++) w[k] /= n2;
    for (int k = 0; k < N; k++) { Q1[k] = u[k]; Q2[k] = w[k]; B[0][k] = u[k]; B[1][k] = w[k]; }
    int c = 2; for (int e = 0; e < N && c < N; e++) { double v[N] = {0}; v[e] = 1;
        for (int rep = 0; rep < 2; rep++) for (int j = 0; j < c; j++) { double d = 0; for (int k = 0; k < N; k++) d += v[k]*B[j][k]; for (int k = 0; k < N; k++) v[k] -= d*B[j][k]; }
        double nn = 0; for (int k = 0; k < N; k++) nn += v[k]*v[k]; nn = sqrt(nn); if (nn < 1e-3) continue; for (int k = 0; k < N; k++) B[c][k] = v[k]/nn; c++; }
    for (int j = 0; j < M; j++) { double s = 0; for (int k = 0; k < N; k++) { Z[k][j] = B[j+2][k]; s += Z[k][j]; CV[k][j] = s; } }
    ready = 1;
}
#define D (2*M+1)
/* returns s*(T) approx; early exit when clearly <0 or clearly >0 if quick */
static double slack(double T, const double *p, const double *v0, const double *v1, int quick, double *ws, double *acc) {
    double h = T/N, a0[N][2], vb[N][2]; double mm = 0, nn = 0; for (int k = 0; k < N; k++) { mm += wr[k]*Q1[k]; nn += wr[k]*Q2[k]; }
    for (int d = 0; d < 2; d++) { double b1 = (v1[d]-v0[d])/h, b2 = (p[d]-v0[d]*T)/(h*h); double c1 = b1/sqrt(N), c2 = (b2 - c1*mm)/nn, s = 0;
        for (int k = 0; k < N; k++) { a0[k][d] = c1*Q1[k] + c2*Q2[k]; s += a0[k][d]; vb[k][d] = v0[d] + h*s; } }
    double y[D]; memset(y, 0, sizeof y); if (ws) memcpy(y, ws, sizeof(double)*2*M);
    double A[N][2], V[N][2]; double mx = -1;
    #define EVAL(yy) for (int k = 0; k < N; k++) for (int d = 0; d < 2; d++) { double s1 = 0, s2 = 0; const double *q = (yy)+d*M; for (int j = 0; j < M; j++) { s1 += Z[k][j]*q[j]; s2 += CV[k][j]*q[j]; } A[k][d] = a0[k][d]+s1; V[k][d] = vb[k][d]+h*s2; }
    EVAL(y); for (int k = 0; k < N; k++) { double q = A[k][0]*A[k][0]+A[k][1]*A[k][1]-1; if (q > mx) mx = q; if (k < N-1) { q = V[k][0]*V[k][0]+V[k][1]*V[k][1]-1; if (q > mx) mx = q; } }
    y[D-1] = mx + .1*(fabs(mx)+.1); double t = 2.0*(2*N-1)/(fabs(mx)+.1); const double m = 2*N-1;
    for (int outer = 0; outer < 14; outer++) {
        for (int it = 0; it < 25; it++) {
            double H[D][D], g[D]; memset(H, 0, sizeof H); memset(g, 0, sizeof g); g[D-1] = t; double s = y[D-1]; EVAL(y);
            for (int c = 0; c < 2*N-1; c++) { const double *x, *B; double sc;
                if (c < N) { x = A[c]; B = Z[c]; sc = 1; } else { x = V[c-N]; B = CV[c-N]; sc = h; }
                double f = 1 + s - x[0]*x[0] - x[1]*x[1], i1 = 1/f, i2 = i1*i1;   /* -log f */
                double gx = 2*x[0]*sc, gy = 2*x[1]*sc; g[D-1] -= i1; H[D-1][D-1] += i2;
                double xx = 2*sc*sc*i1 + gx*gx*i2, yyv = 2*sc*sc*i1 + gy*gy*i2, xy = gx*gy*i2;
                for (int i = 0; i < M; i++) { double bi = B[i]; g[i] += gx*bi*i1; g[M+i] += gy*bi*i1; H[D-1][i] -= gx*bi*i2; H[D-1][M+i] -= gy*bi*i2;
                    double e1 = xx*bi, e2 = xy*bi, e3 = yyv*bi; for (int j = 0; j <= i; j++) { H[i][j] += e1*B[j]; H[M+i][M+j] += e3*B[j]; } for (int j = 0; j < M; j++) H[M+i][j] += e2*B[j]; } }
            double dx[D]; for (int i = 0; i < D; i++) { for (int j = 0; j <= i; j++) { double q = H[i][j]; for (int k = 0; k < j; k++) q -= H[i][k]*H[j][k]; if (i == j) H[i][i] = sqrt(q > 1e-14 ? q : 1e-14); else H[i][j] = q/H[j][j]; } }
            for (int i = 0; i < D; i++) { double q = -g[i]; for (int k = 0; k < i; k++) q -= H[i][k]*dx[k]; dx[i] = q/H[i][i]; } 
            double dec = 0; for (int i = 0; i < D; i++) dec += dx[i]*dx[i];
            for (int i = D-1; i >= 0; i--) { double q = dx[i]; for (int k = i+1; k < D; k++) q -= H[k][i]*dx[k]; dx[i] = q/H[i][i]; }
            double st = dec > .25 ? 1/(1+sqrt(dec)) : 1, yn[D];
            for (;;) { for (int i = 0; i < D; i++) yn[i] = y[i]+st*dx[i]; EVAL(yn); int ok = 1; for (int k = 0; k < N && ok; k++) { if (1+yn[D-1]-A[k][0]*A[k][0]-A[k][1]*A[k][1] <= 0) ok = 0; if (k < N-1 && 1+yn[D-1]-V[k][0]*V[k][0]-V[k][1]*V[k][1] <= 0) ok = 0; } if (ok) break; st *= .5; if (st < 1e-9) break; }
            memcpy(y, yn, sizeof y); if (dec < 1e-3) break; if (quick && y[D-1] < -1e-4) goto out;
        }
        double gap = m/t; if (quick && y[D-1] - gap*1.05 > 0) goto out; if (gap < (quick ? 2e-5 : 1e-4)) break; t *= 8;
    }
out: if (ws) memcpy(ws, y, sizeof(double)*2*M); if (acc) { EVAL(y); for (int k = 0; k < N; k++) { acc[2*k] = A[k][0]; acc[2*k+1] = A[k][1]; } }
    return y[D-1];
}
double leg_time(const double *p, const double *v0, const double *v1, double tol) {
    if (!ready) init();
    double r = hypot(p[0], p[1]), dv = hypot(v1[0]-v0[0], v1[1]-v0[1]); double lo = r > dv ? r : dv; if (lo < 1e-9) return 0;
    double sx = p[0]-.5*(v0[0]*hypot(v0[0],v0[1])+v1[0]*hypot(v1[0],v1[1])), sy = p[1]-.5*(v0[1]*hypot(v0[0],v0[1])+v1[1]*hypot(v1[0],v1[1])), d = hypot(sx, sy);
    double hi = hypot(v0[0],v0[1])+hypot(v1[0],v1[1])+(d >= 1 ? d+1 : 2*sqrt(d)); if (hi < lo) hi = lo; hi = hi*1.02+.02;
    double w[2*M] = {0}, tp = lo, sp, tpp = lo, spp = 1e9; const double E = 2e-5; sp = slack(lo*(1+1e-6)+1e-9, p, v0, v1, 1, w, 0); if (sp <= E) return lo;
    double t = lo*1.004+.002; sp = slack(tp*(1+1e-6)+1e-9, p, v0, v1, 0, 0, 0);
    double a = 0, b = 0;
    for (;;) {
        double s = slack(t, p, v0, v1, 0, 0, 0);
        if (s <= E) { a = tp; b = t; break; }
        if (s > sp && sp <= spp && sp < .15) {        /* local minimum of s in (tpp, t): narrow window? */
            double x0 = tpp, x3 = t; for (int k = 0; k < 22; k++) { double x1 = x0+.382*(x3-x0), x2 = x0+.618*(x3-x0); double s1 = slack(x1,p,v0,v1,0,0,0); if (s1 <= E) { a = x0; b = x1; goto found; } double s2 = slack(x2,p,v0,v1,0,0,0); if (s2 <= E) { a = x0; b = x2; goto found; } if (s1 < s2) x3 = x2; else x0 = x1; }
        }
        spp = sp; tpp = tp; sp = s; tp = t; if (t > hi) return hi; t = t*1.035+.012;
    }
found:
    while (b-a > tol*(1+a)) { double c = .5*(a+b); memset(w, 0, sizeof w); if (slack(c, p, v0, v1, 1, w, 0) <= E) b = c; else a = c; }
    return b;
}
void legs(int n, const double *P, const double *V0, const double *V1, double tol, double *out) {
    if (!ready) init();
    #pragma omp parallel for schedule(dynamic,16)
    for (int i = 0; i < n; i++) out[i] = leg_time(P+2*i, V0+2*i, V1+2*i, tol);
}
void accel(double T, const double *p, const double *v0, const double *v1, double *acc) { if (!ready) init(); slack(T, p, v0, v1, 0, 0, acc); }
