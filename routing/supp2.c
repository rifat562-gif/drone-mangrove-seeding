/* For a fixed flight time T, the displacements that can be reached from one cell of speeds to another form a convex set.
   We compute how far this set extends in ND directions (an outer polygon). A displacement outside the polygon cannot be flown in time T.
   Extent = value of a convex program solved by a barrier method with a Riccati (LQR) step, plus its duality gap, plus the error of N averaged steering pieces. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define N 48
#define NTMAX 200
typedef struct { double rl0, rh0, t0, rl1, rh1, t1, e0[2], e1[2], c0[2], c1[2], kr, ks, eps; } Cell;
/* barrier of a cell (rectangle in polar frame + unit disc): returns 0 if outside; adds gradient g and Hessian H (xx,xy,yy) */
static int cellbar(const double *w, double rl, double rh, double tt, const double *e, double *g, double *H) {
    double r = w[0]*e[0]+w[1]*e[1], u = -w[0]*e[1]+w[1]*e[0], s1 = r-rl, s2 = rh-r, s3 = tt-u, s4 = tt+u, s5 = 1.0004-w[0]*w[0]-w[1]*w[1]; if (s1 <= 0 || s2 <= 0 || s3 <= 0 || s4 <= 0 || s5 <= 0) return 0;
    if (g) { double gr = -1/s1+1/s2, gu = 1/s3-1/s4, hr = 1/(s1*s1)+1/(s2*s2), hu = 1/(s3*s3)+1/(s4*s4), i5 = 1/s5;
        g[0] += gr*e[0]-gu*e[1]+2*w[0]*i5; g[1] += gr*e[1]+gu*e[0]+2*w[1]*i5;
        H[0] += hr*e[0]*e[0]+hu*e[1]*e[1]+2*i5+4*w[0]*w[0]*i5*i5; H[1] += (hr-hu)*e[0]*e[1]+4*w[0]*w[1]*i5*i5; H[2] += hr*e[1]*e[1]+hu*e[0]*e[0]+2*i5+4*w[1]*w[1]*i5*i5; }
    return 1; }
/* strictly inner start: end speeds w0,w1 joined by a straight line in speed space, |w1-w0| < T */
static double support(double T, const double *u, const Cell *q, const double *w0s, const double *w1s) {
    double h = T/N, w0[2] = {w0s[0], w0s[1]}, a[N][2], v[N+1][2]; for (int k = 0; k < N; k++) for (int d = 0; d < 2; d++) a[k][d] = (w1s[d]-w0s[d])/T;
    double t = 50, m = 2*N+9;
    for (int outer = 0; ; outer++) {
        for (int it = 0; it < 40; it++) {
            v[0][0] = w0[0]; v[0][1] = w0[1]; for (int k = 0; k < N; k++) for (int d = 0; d < 2; d++) v[k+1][d] = v[k][d]+h*a[k][d];
            /* minimise -t u.(h sum_{0..N-1} v_k + h^2/2 sum a_k - kr w0 + ks v_N) + barriers */
            double P[3] = {0,0,0}, p[2] = {-t*q->ks*u[0], -t*q->ks*u[1]}; cellbar(v[N], q->rl1, q->rh1, q->t1, q->e1, p, P);
            double Kf[N][2], KK[N][4], dec = 0, da[N][2], gA[N][2], gV[N+1][2]; gV[N][0] = p[0]; gV[N][1] = p[1];
            for (int k = N-1; k >= 0; k--) {
                double s = 1/(1-a[k][0]*a[k][0]-a[k][1]*a[k][1]), R0 = 2*s+4*a[k][0]*a[k][0]*s*s, R1 = 4*a[k][0]*a[k][1]*s*s, R2 = 2*s+4*a[k][1]*a[k][1]*s*s;
                double r0 = -t*u[0]*.5*h*h+2*a[k][0]*s, r1 = -t*u[1]*.5*h*h+2*a[k][1]*s; gA[k][0] = r0; gA[k][1] = r1;
                double H0 = R0+h*h*P[0], H1 = R1+h*h*P[1], H2 = R2+h*h*P[2], dt = 1/(H0*H2-H1*H1), g0 = r0+h*p[0], g1 = r1+h*p[1], i0 = H2*dt, i1 = -H1*dt, i2 = H0*dt;
                Kf[k][0] = -(i0*g0+i1*g1); Kf[k][1] = -(i1*g0+i2*g1);
                double b0 = h*P[0], b1 = h*P[1], b2 = h*P[2]; KK[k][0] = -(i0*b0+i1*b1); KK[k][1] = -(i0*b1+i1*b2); KK[k][2] = -(i1*b0+i2*b1); KK[k][3] = -(i1*b1+i2*b2);
                double P0 = P[0]+b0*KK[k][0]+b1*KK[k][2], P1 = P[1]+b0*KK[k][1]+b1*KK[k][3], P2 = P[2]+b1*KK[k][1]+b2*KK[k][3], p0 = p[0]+b0*Kf[k][0]+b1*Kf[k][1], p1 = p[1]+b1*Kf[k][0]+b2*Kf[k][1];
                double q0 = -t*u[0]*h, q1 = -t*u[1]*h; if (k > 0) { double z = 1/(1.0004-v[k][0]*v[k][0]-v[k][1]*v[k][1]); q0 += 2*v[k][0]*z; q1 += 2*v[k][1]*z; P0 += 2*z+4*v[k][0]*v[k][0]*z*z; P1 += 4*v[k][0]*v[k][1]*z*z; P2 += 2*z+4*v[k][1]*v[k][1]*z*z; }
                gV[k][0] = q0; gV[k][1] = q1; P[0] = P0; P[1] = P1; P[2] = P2; p[0] = p0+q0; p[1] = p1+q1; }
            double g[2] = {t*q->kr*u[0], t*q->kr*u[1]}, G[3] = {0,0,0}; cellbar(w0, q->rl0, q->rh0, q->t0, q->e0, g, G); P[0] += G[0]; P[1] += G[1]; P[2] += G[2]; p[0] += g[0]; p[1] += g[1];
            double dt = 1/(P[0]*P[2]-P[1]*P[1]), dw[2] = {-(P[2]*p[0]-P[1]*p[1])*dt, -(P[0]*p[1]-P[1]*p[0])*dt}, dv[2] = {dw[0], dw[1]};
            dec = -(g[0]*dw[0]+g[1]*dw[1]);
            for (int k = 0; k < N; k++) { dec -= gV[k][0]*dv[0]+gV[k][1]*dv[1]; da[k][0] = Kf[k][0]+KK[k][0]*dv[0]+KK[k][1]*dv[1]; da[k][1] = Kf[k][1]+KK[k][2]*dv[0]+KK[k][3]*dv[1]; dec -= gA[k][0]*da[k][0]+gA[k][1]*da[k][1]; dv[0] += h*da[k][0]; dv[1] += h*da[k][1]; } dec -= gV[N][0]*dv[0]+gV[N][1]*dv[1];
            if (!(dec >= 0)) dec = 0; double st = dec > .25 ? 1/(1+sqrt(dec)) : 1;
            for (;;) { double x[2] = {w0[0]+st*dw[0], w0[1]+st*dw[1]}; int ok = cellbar(x, q->rl0, q->rh0, q->t0, q->e0, 0, 0); for (int k = 0; k < N && ok; k++) { double b0 = a[k][0]+st*da[k][0], b1 = a[k][1]+st*da[k][1]; if (b0*b0+b1*b1 >= 1) ok = 0; x[0] += h*b0; x[1] += h*b1; if (k < N-1 && x[0]*x[0]+x[1]*x[1] >= 1.0004) ok = 0; } if (ok) ok = cellbar(x, q->rl1, q->rh1, q->t1, q->e1, 0, 0); if (ok) break; st *= .6; if (st < 1e-10) { st = 0; break; } }
            w0[0] += st*dw[0]; w0[1] += st*dw[1]; for (int k = 0; k < N; k++) { a[k][0] += st*da[k][0]; a[k][1] += st*da[k][1]; }
            if (dec < 1e-3 || st == 0) break; }
        if (m/t < 6e-4) break; t *= 25; }
    double x[2] = {w0[0], w0[1]}, D[2] = {-q->kr*w0[0], -q->kr*w0[1]}; for (int k = 0; k < N; k++) for (int d = 0; d < 2; d++) { D[d] += h*x[d]+.5*h*h*a[k][d]; x[d] += h*a[k][d]; }
    return u[0]*(D[0]+q->ks*x[0]) + u[1]*(D[1]+q->ks*x[1]) + 1.1*m/t; }
static void proj(double *w, double rl, double rh, double tt, const double *e) { double r = w[0]*e[0]+w[1]*e[1], u = -w[0]*e[1]+w[1]*e[0]; r = r < rl ? rl : r > rh ? rh : r; u = u < -tt ? -tt : u > tt ? tt : u; w[0] = r*e[0]-u*e[1]; w[1] = r*e[1]+u*e[0]; }
/* returns smallest possible |w1-w0|; w0,w1 the nearest pair */
static double nearest(const Cell *q, double *w0, double *w1) { for (int d = 0; d < 2; d++) w0[d] = .5*(q->rl0+q->rh0)*q->e0[d]; for (int k = 0; k < 4000; k++) { double o0 = w0[0], o1 = w0[1]; w1[0] = w0[0]; w1[1] = w0[1]; proj(w1, q->rl1, q->rh1, q->t1, q->e1); w0[0] = w1[0]; w0[1] = w1[1]; proj(w0, q->rl0, q->rh0, q->t0, q->e0); if (fabs(o0-w0[0])+fabs(o1-w0[1]) < 1e-9) break; } return hypot(w0[0]-w1[0], w0[1]-w1[1]); }
static void inner(const Cell *q, double T, const double *n0, const double *n1, double *w0, double *w1) {   /* move from the nearest pair towards the cell centres while |w1-w0| < T */
    double c0 = .5*(q->rl0+q->rh0), c1 = .5*(q->rl1+q->rh1); double th = .9; c0 = fmin(c0, .999); c1 = fmin(c1, .999); for (int k = 0; k < 60; k++) { for (int d = 0; d < 2; d++) { w0[d] = n0[d]+th*(c0*q->e0[d]-n0[d]); w1[d] = n1[d]+th*(c1*q->e1[d]-n1[d]); } if (hypot(w1[0]-w0[0], w1[1]-w0[1]) < T*(1-.02*th) && hypot(w0[0], w0[1]) < 1.0001 && hypot(w1[0], w1[1]) < 1.0001) return; th *= .8; } }
/* one pair of cells -> table of certified times over n x n boxes on [-w,w]^2.  STRICT in time:
   a leg flown in time T' with T1 <= T' <= T2 can be flown slower in exactly T2 (speeds times r = T'/T2, accelerations times r^2), same displacement.
   Its end velocities are then r*w0, r*w1: cells are stretched towards 0 by g = 1-T1/T2, and kr*(1-r)*w0 - ks*(1-r)*w1 is put into the displacement error. */
/* half-length of {s*w : 0<=s<=1, w in the cell} around its middle, as a multiple of rh/2; wide sectors need more than 1 */
static double stretch(double t, double rh) { double z = t/rh; z = z > 1 ? 1 : z; return 2*sqrt(1.25-sqrt(1-z*z))+.01; }
static void pair_(const Cell *q, int ND, double dT, double Tm, int n, double w, float *out) {
    double n0[2], n1[2], dm = nearest(q, n0, n1); (void)dT; int NT = 0; const int MX = 4000; double (*hh)[64] = malloc(sizeof(double)*64*MX), *tb = malloc(sizeof(double)*MX); double ux[64], uy[64]; for (int d = 0; d < ND; d++) { ux[d] = cos(2*M_PI*d/ND); uy[d] = sin(2*M_PI*d/ND); }
    double T1 = dm > .01 ? dm*(1-1e-7) : 0;
    while (T1 < Tm && NT < MX) {
        double T2, g; Cell c = *q; double ex = 0, cx = 0, cy = 0;
        if (T1 == 0) { T2 = fmax(.012, dm*1.01+.004); ex = 2.01*T2; }                 /* any leg this short moves at most T2: distance to a leg of time T2 with the same end velocities is below 2*T2 */
        else { T2 = T1+fmin(fmax(.003*T1, .0012), .006); g = 1-T1/T2; double a = .5*g*q->kr*q->rh0, b = .5*g*q->ks*q->rh1;
            c.rl0 = q->rl0 > 0 ? q->rl0*(1-g) : q->rl0; c.rl1 = q->rl1 > 0 ? q->rl1*(1-g) : q->rl1; ex = a*stretch(q->t0, q->rh0)+b*stretch(q->t1, q->rh1); cx = -a*q->e0[0]+b*q->e1[0]; cy = -a*q->e0[1]+b*q->e1[1]; }
        double m0[2], m1[2], w0[2], w1[2]; nearest(&c, m0, m1); inner(&c, T2, m0, m1, w0, w1); tb[NT] = T1;
        for (int d = 0; d < ND; d++) { double u[2] = {ux[d], uy[d]}; hh[NT][d] = support(T2, u, &c, w0, w1) + u[0]*(q->kr*q->c0[0]-q->ks*q->c1[0]+cx) + u[1]*(q->kr*q->c0[1]-q->ks*q->c1[1]+cy) + q->eps + ex + T2*T2/(4*N) + 1e-6; }
        NT++; T1 = T2; }
    double sd = 2*w/n; float *H = malloc(sizeof(float)*ND*NT); for (int k = 0; k < NT; k++) for (int d = 0; d < ND; d++) H[k*ND+d] = hh[k][d]+1e-6;
    float bx[64]; for (int d = 0; d < ND; d++) bx[d] = .5*sd*(fabs(ux[d])+fabs(uy[d])); float fx[64], fy[64]; for (int d = 0; d < ND; d++) { fx[d] = ux[d]; fy[d] = uy[d]; }
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { float x = -w+(i+.5)*sd, y = -w+(j+.5)*sd, z[64]; for (int d = 0; d < ND; d++) z[d] = fx[d]*x+fy[d]*y-bx[d]; float v = T1; for (int s = 0; s < NT; s++) { const float *h = H+(size_t)s*ND; int in = 1; for (int d = 0; d < ND; d++) in &= z[d] <= h[d]; if (in) { v = tb[s]; break; } } out[i*n+j] = v < Tm ? v : Tm; }
    free(H); free(tb); free(hh); }
void pairs(int nc, const Cell *q, int ND, double dT, double Tm, int n, double w, float *out) {
    #pragma omp parallel for schedule(dynamic,1)
    for (int c = 0; c < nc; c++) pair_(q+c, ND, dT, Tm, n, w, out+(size_t)c*n*n); }
