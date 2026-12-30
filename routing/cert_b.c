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
#define M3 (M+3)
#define D (2*M3+1)
static double T_[N][M3], S_[N][M3];                 /* per axis: accelerations and velocities as linear functions of (y, w0, w1, delta) */
#pragma omp threadprivate(T_, S_)
typedef struct { double rl0, rh0, t0, rl1, rh1, t1, e0[2], e1[2], c0[2], c1[2], kr, ks, eps; } Cell;
/* leg whose end velocities may lie anywhere in two cells; pure displacement = d + kr*(w0-c0) - ks*(w1-c1) + delta, |delta| <= eps */
static double slack(double T, const double *p, const Cell *q, int quick) {
    double h = T/N, mm = 0, nn = 0; for (int k = 0; k < N; k++) { mm += wr[k]*Q1[k]; nn += wr[k]*Q2[k]; }
    double epT = q->eps + T*T/(4*N), K0[2]; for (int d = 0; d < 2; d++) K0[d] = p[d] - q->kr*q->c0[d] + q->ks*q->c1[d];       /* constant part of the displacement */
    double cst[N][2], vcs[N][2]; double iw = 1/(h*h);
    { double s[M3], sc[2] = {0,0}; memset(s, 0, sizeof s);
      for (int k = 0; k < N; k++) { for (int j = 0; j < M; j++) T_[k][j] = Z[k][j];
        double a1[3] = {-1/h, 1/h, 0}, a2[3] = {(q->kr-T)*iw, -q->ks*iw, iw};
        for (int e = 0; e < 3; e++) { double c1 = a1[e]/sqrt(N), c2 = (a2[e]-c1*mm)/nn; T_[k][M+e] = c1*Q1[k]+c2*Q2[k]; }
        for (int j = 0; j < M3; j++) { s[j] += T_[k][j]; S_[k][j] = h*s[j] + (j == M ? 1 : 0); }
        for (int d = 0; d < 2; d++) { cst[k][d] = K0[d]*iw/nn*Q2[k]; sc[d] += cst[k][d]; vcs[k][d] = h*sc[d]; } } }
    double y[D]; memset(y, 0, sizeof y); double rc0 = .5*(q->rl0+q->rh0)*.999, rc1 = .5*(q->rl1+q->rh1)*.999; for (int d = 0; d < 2; d++) { y[d*M3+M] = rc0*q->e0[d]; y[d*M3+M+1] = rc1*q->e1[d]; }
    double A[N][2], V[N][2], mx = -1;
    #define EVAL(yy) for (int k = 0; k < N; k++) for (int d = 0; d < 2; d++) { double s1 = cst[k][d], s2 = vcs[k][d]; const double *z_ = (yy)+d*M3; for (int j = 0; j < M3; j++) { s1 += T_[k][j]*z_[j]; s2 += S_[k][j]*z_[j]; } A[k][d] = s1; V[k][d] = s2; }
    /* side constraints value g>0: 10 linear/quadratic */
    #define SIDE(yy, F) { const double w0x = (yy)[M], w0y = (yy)[M3+M], w1x = (yy)[M+1], w1y = (yy)[M3+M+1], dx_ = (yy)[M+2], dy_ = (yy)[M3+M+2]; \
        double r0 = w0x*q->e0[0]+w0y*q->e0[1], u0 = -w0x*q->e0[1]+w0y*q->e0[0], r1 = w1x*q->e1[0]+w1y*q->e1[1], u1 = -w1x*q->e1[1]+w1y*q->e1[0]; \
        F[0] = r0-q->rl0; F[1] = q->rh0-r0; F[2] = q->t0-u0; F[3] = q->t0+u0; F[4] = r1-q->rl1; F[5] = q->rh1-r1; F[6] = q->t1-u1; F[7] = q->t1+u1; F[8] = epT*epT-dx_*dx_-dy_*dy_; F[9] = 1.0002-w0x*w0x-w0y*w0y; F[10] = 1.0002-w1x*w1x-w1y*w1y; }
    double sd[11]; EVAL(y); for (int k = 0; k < N; k++) { double z = A[k][0]*A[k][0]+A[k][1]*A[k][1]-1; if (z > mx) mx = z; if (k < N-1) { z = V[k][0]*V[k][0]+V[k][1]*V[k][1]-1; if (z > mx) mx = z; } }
    y[D-1] = mx + .1*(fabs(mx)+.1); double t = 2.0*(2*N+10)/(fabs(mx)+.1); const double m = 2*N+10;
    for (int outer = 0; outer < 14; outer++) {
        for (int it = 0; it < 30; it++) {
            double H[D][D], g[D]; memset(H, 0, sizeof H); memset(g, 0, sizeof g); g[D-1] = t; double s = y[D-1]; EVAL(y);
            for (int c = 0; c < 2*N-1; c++) { const double *x, *B; if (c < N) { x = A[c]; B = T_[c]; } else { x = V[c-N]; B = S_[c-N]; }
                double f = 1 + s - x[0]*x[0] - x[1]*x[1], i1 = 1/f, i2 = i1*i1, gx = 2*x[0], gy = 2*x[1]; g[D-1] -= i1; H[D-1][D-1] += i2;
                double xx = 2*i1+gx*gx*i2, yyv = 2*i1+gy*gy*i2, xy = gx*gy*i2;
                for (int i = 0; i < M3; i++) { double bi = B[i]; g[i] += gx*bi*i1; g[M3+i] += gy*bi*i1; H[D-1][i] -= gx*bi*i2; H[D-1][M3+i] -= gy*bi*i2; double e1 = xx*bi, e2 = xy*bi, e3 = yyv*bi; for (int j = 0; j <= i; j++) { H[i][j] += e1*B[j]; H[M3+i][M3+j] += e3*B[j]; } for (int j = 0; j < M3; j++) H[M3+i][j] += e2*B[j]; } }
            SIDE(y, sd); for (int w = 0; w < 2; w++) { const double *e = w ? q->e1 : q->e0; int ix = M+w, iy = M3+M+w; double n_[4][2] = {{e[0],e[1]},{-e[0],-e[1]},{e[1],-e[0]},{-e[1],e[0]}};
                for (int c = 0; c < 4; c++) { double i1 = 1/sd[4*w+c]; g[ix] -= n_[c][0]*i1; g[iy] -= n_[c][1]*i1; H[ix][ix] += n_[c][0]*n_[c][0]*i1*i1; H[iy][iy] += n_[c][1]*n_[c][1]*i1*i1; H[iy][ix] += n_[c][0]*n_[c][1]*i1*i1; }
                double i1 = 1/sd[9+w], gx = 2*y[ix], gy = 2*y[iy]; g[ix] += gx*i1; g[iy] += gy*i1; H[ix][ix] += 2*i1+gx*gx*i1*i1; H[iy][iy] += 2*i1+gy*gy*i1*i1; H[iy][ix] += gx*gy*i1*i1; }
            { int ix = M+2, iy = M3+M+2; double i1 = 1/sd[8], gx = 2*y[ix], gy = 2*y[iy]; g[ix] += gx*i1; g[iy] += gy*i1; H[ix][ix] += 2*i1+gx*gx*i1*i1; H[iy][iy] += 2*i1+gy*gy*i1*i1; H[iy][ix] += gx*gy*i1*i1; }
            double dx[D]; for (int i = 0; i < D; i++) for (int j = 0; j <= i; j++) { double z = H[i][j]; for (int k = 0; k < j; k++) z -= H[i][k]*H[j][k]; if (i == j) H[i][i] = sqrt(z > 1e-14 ? z : 1e-14); else H[i][j] = z/H[j][j]; }
            for (int i = 0; i < D; i++) { double z = -g[i]; for (int k = 0; k < i; k++) z -= H[i][k]*dx[k]; dx[i] = z/H[i][i]; }
            double dec = 0; for (int i = 0; i < D; i++) dec += dx[i]*dx[i]; for (int i = D-1; i >= 0; i--) { double z = dx[i]; for (int k = i+1; k < D; k++) z -= H[k][i]*dx[k]; dx[i] = z/H[i][i]; }
            double st = dec > .25 ? 1/(1+sqrt(dec)) : 1, yn[D];
            for (;;) { for (int i = 0; i < D; i++) yn[i] = y[i]+st*dx[i]; EVAL(yn); SIDE(yn, sd); int ok = 1; for (int c = 0; c < 11; c++) if (sd[c] <= 0) ok = 0; for (int k = 0; k < N && ok; k++) { if (1+yn[D-1]-A[k][0]*A[k][0]-A[k][1]*A[k][1] <= 0) ok = 0; if (k < N-1 && 1+yn[D-1]-V[k][0]*V[k][0]-V[k][1]*V[k][1] <= 0) ok = 0; } if (ok) break; st *= .5; if (st < 1e-9) break; }
            memcpy(y, yn, sizeof y); if (dec < 1e-3) break; if (quick && y[D-1] < -1e-4) return y[D-1];
        }
        double gap = m/t; if (quick && y[D-1]-gap*1.05 > 0) return y[D-1]-gap*1.05; if (gap < 2e-5) break; t *= 8;
    }
    return y[D-1] - (quick ? m/t : 0);
}

/* CERTIFIED lower bound: no leg between the two cells, at any speed/heading in them and with ANY continuous steering, is faster than the returned time.
   T^2/(4N): largest position error of replacing free steering by N averaged pieces. A time interval [T1,T2] is excluded with one test, because a leg of
   time T' in it, slowed down to T2, stays inside the limits; its end speeds shrink by at most T1/T2, which widens the cell and the displacement. */
static int excluded(double T1, double T2, const double *p, const Cell *q) {
    Cell c = *q; double g = 1-T1/T2, a = .5*g*q->kr*q->rh0, b = .5*g*q->ks*q->rh1; c.rl0 = q->rl0 > 0 ? q->rl0*(1-g) : q->rl0; c.rl1 = q->rl1 > 0 ? q->rl1*(1-g) : q->rl1; c.eps = q->eps + 1.26*(a+b);
    double pp[2] = {p[0]+a*q->e0[0]-b*q->e1[0], p[1]+a*q->e0[1]-b*q->e1[1]}; return slack(T2, pp, &c, 1) > 3e-5; }
static double simple(const double *p, const Cell *q) {
    double m0 = fmax(hypot(q->rl0*q->e0[0]-q->c0[0], q->rl0*q->e0[1]-q->c0[1]), hypot(q->rh0*q->e0[0]-q->c0[0], q->rh0*q->e0[1]-q->c0[1])), m1 = fmax(hypot(q->rl1*q->e1[0]-q->c1[0], q->rl1*q->e1[1]-q->c1[1]), hypot(q->rh1*q->e1[0]-q->c1[0], q->rh1*q->e1[1]-q->c1[1]));
    return fmax(0, hypot(p[0], p[1]) - q->eps - q->kr*hypot(m0, q->t0) - q->ks*hypot(m1, q->t1)); }
double leg_cert(const double *p, const Cell *q, double T0, double cap, double res) {
    double T = fmax(T0, simple(p, q)), st = .3; if (T < .005) { Cell c = *q; c.eps += .01; if (slack(.005, p, &c, 1) <= 3e-5) return 0; T = .005; }   /* times up to .005: end speeds differ by <= .005, movement <= .005 */
    while (T < cap) { double T2 = T*(1+st); if (excluded(T, T2, p, q)) { T = T2; st = fmin(st*1.5, .4); } else { if (st <= res*1.01) break; st = fmax(st*.35, res); } } return T; }
void certs(int n, const double *P, const Cell *q, double cap, double res, double *out) { if (!ready) init();
    #pragma omp parallel for schedule(dynamic,8)
    for (int i = 0; i < n; i++) out[i] = leg_cert(P+2*i, q+i, 0, cap, res); }
/* table over boxes of displacement: square [-w,w]^2 cut in n x n boxes, refined from boxes 8 times larger, each child starts from its parent's certified time */
static void rec(double x, double y, double side, double T0, const Cell *q, int ix, int iy, int k, int n, double cap, double res, float *out) {
    Cell c = *q; c.eps = q->eps + side*.70711; double p[2] = {x, y}; double cp = fmin(cap, hypot(x, y) + 1.); double T = leg_cert(p, &c, T0, cp, k > 1 ? .04 : res);
    if (k == 1 || T >= cap)   /* a leg more than 1 (1.67 s) slower than its straight distance is not refined: any smaller number is still a valid bound */ { for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) out[(ix+a)*n+iy+b] = T; return; }
    int m = k/2; for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) rec(x+(a-.5)*side/2, y+(b-.5)*side/2, side/2, T, q, ix+a*m, iy+b*m, m, n, cap, res, out); }
void table(int nc, const Cell *q, int n, double w, double cap, double res, float *out) { if (!ready) init(); double sd = 2*w/n;
    #pragma omp parallel for collapse(3) schedule(dynamic,1)
    for (int c = 0; c < nc; c++) for (int i = 0; i < n/8; i++) for (int j = 0; j < n/8; j++) rec(-w+(i+.5)*8*sd, -w+(j+.5)*8*sd, 8*sd, 0, q+c, i*8, j*8, 8, n, cap, res, out+(size_t)c*n*n); }
