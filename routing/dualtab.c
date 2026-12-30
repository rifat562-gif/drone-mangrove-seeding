/* Second computation of the table of certified leg times, by weak duality.
   The solver below (barrier method, the same as in supp2.c) is NOT trusted here. It only proposes multipliers.
   Everything that the result rests on is in the functions sup_cell, dual, and pair_.  Units: V = A = 1.

   For a duration T the motions have N pieces of constant acceleration a_k, h = T/N, velocities v_0..v_N, v_{k+1} = v_k + h a_k,
   |a_k| <= 1, |v_k| <= 1, v_0 in cell C0, v_N in cell C1.  We need an upper bound of
        J = u.( h sum_{k<N} v_k + h^2/2 sum_k a_k  -  kr v_0  +  ks v_N ).
   For ANY vectors l_1..l_N (multipliers of v_{k+1} = v_k + h a_k), adding l_{k+1}.(v_k + h a_k - v_{k+1}) = 0 and maximising every
   variable on its own gives
        J <= sum_{k<N} |h^2/2 u + h l_{k+1}|  +  sum_{0<k<N} |h u + l_{k+1} - l_k|  +  S0((h-kr) u + l_1)  +  S1(ks u - l_N),
   where S0, S1 are the support functions of the cells.  This holds whether or not the solver has converged. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define N 48
#define GAP (1.1*(2*N+9)/781250)      /* what supp2.c adds to the value of its motion */
typedef struct { double rl0, rh0, t0, rl1, rh1, t1, e0[2], e1[2], c0[2], c1[2], kr, ks, eps; } Cell;
/* largest value of p.w over  {rl <= w.e <= rh, |w.e'| <= t} and |w| <= 1 : the maximum is at a corner inside the disc, at p/|p|, or where the circle cuts an edge */
static double sup_cell(const double *p, double rl, double rh, double t, const double *e) {
    double pr = p[0]*e[0]+p[1]*e[1], pt = -p[0]*e[1]+p[1]*e[0], best = -1e300, n = hypot(pr, pt); const double R[2] = {rl, rh}, S[2] = {-t, t}; const double tol = 1e-12;
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) if (R[i]*R[i]+S[j]*S[j] <= 1+tol) { double v = pr*R[i]+pt*S[j]; if (v > best) best = v; }
    if (n > 0) { double x = pr/n, y = pt/n; if (x >= rl-tol && x <= rh+tol && fabs(y) <= t+tol && n > best) best = n; }
    for (int i = 0; i < 2; i++) if (fabs(R[i]) <= 1) { double y = sqrt(1-R[i]*R[i]); if (y <= t+tol) for (int s = -1; s < 2; s += 2) { double v = pr*R[i]+pt*s*y; if (v > best) best = v; } }
    if (t <= 1) { double x = sqrt(1-t*t); for (int s = -1; s < 2; s += 2) if (s*x >= rl-tol && s*x <= rh+tol) for (int j = 0; j < 2; j++) { double v = pr*s*x+pt*S[j]; if (v > best) best = v; } }
    return best + 1e-11; }
/* largest value of p.w (or 0) over the points  r (cos f, sin f) in the frame of e with 0 <= r <= rh and |f| <= asin(t/rh), |p| = 1 : contains the cell itself, which is a piece of a ring */
static double sup_sector(const double *p, double rh, double t, const double *e) {
    double pr = p[0]*e[0]+p[1]*e[1], pt = -p[0]*e[1]+p[1]*e[0], W = asin(fmin(1, t/rh))+1e-9, f = fabs(atan2(pt, pr))-W; f = f > 0 ? f : 0; double c = cos(f); return c > 0 ? rh*c+1e-11 : 0; }
static double dual(double T, const double *u, const Cell *q, double l[N+1][2]) {
    double h = T/N, D = 0; for (int k = 0; k < N; k++) D += hypot(.5*h*h*u[0]+h*l[k+1][0], .5*h*h*u[1]+h*l[k+1][1]);
    for (int k = 1; k < N; k++) D += hypot(h*u[0]+l[k+1][0]-l[k][0], h*u[1]+l[k+1][1]-l[k][1]);
    double p0[2] = {(h-q->kr)*u[0]+l[1][0], (h-q->kr)*u[1]+l[1][1]}, p1[2] = {q->ks*u[0]-l[N][0], q->ks*u[1]-l[N][1]};
    return D + sup_cell(p0, q->rl0, q->rh0, q->t0, q->e0) + sup_cell(p1, q->rl1, q->rh1, q->t1, q->e1) + 1e-11; }
/* ---------- untrusted solver (from supp2.c) that proposes the multipliers ---------- */
static int cellbar(const double *w, double rl, double rh, double tt, const double *e, double *g, double *H) {
    double r = w[0]*e[0]+w[1]*e[1], u = -w[0]*e[1]+w[1]*e[0], s1 = r-rl, s2 = rh-r, s3 = tt-u, s4 = tt+u, s5 = 1.0004-w[0]*w[0]-w[1]*w[1]; if (s1 <= 0 || s2 <= 0 || s3 <= 0 || s4 <= 0 || s5 <= 0) return 0;
    if (g) { double gr = -1/s1+1/s2, gu = 1/s3-1/s4, hr = 1/(s1*s1)+1/(s2*s2), hu = 1/(s3*s3)+1/(s4*s4), i5 = 1/s5;
        g[0] += gr*e[0]-gu*e[1]+2*w[0]*i5; g[1] += gr*e[1]+gu*e[0]+2*w[1]*i5;
        H[0] += hr*e[0]*e[0]+hu*e[1]*e[1]+2*i5+4*w[0]*w[0]*i5*i5; H[1] += (hr-hu)*e[0]*e[1]+4*w[0]*w[1]*i5*i5; H[2] += hr*e[1]*e[1]+hu*e[0]*e[0]+2*i5+4*w[1]*w[1]*i5*i5; }
    return 1; }
static double support(double T, const double *u, const Cell *q, const double *w0s, const double *w1s, double *D_, double *W) {     /* W: starting point from the previous duration, W[0] its duration (0: none) */
    double h = T/N, w0[2] = {w0s[0], w0s[1]}, a[N][2], v[N+1][2]; for (int k = 0; k < N; k++) for (int d = 0; d < 2; d++) a[k][d] = (w1s[d]-w0s[d])/T;
    double t = 50, m = 2*N+9;
    if (W[0] > 0) {      /* the same velocities, flown a little slower */
        double x[2] = {W[1], W[2]}, f = W[0]/T; int ok = cellbar(x, q->rl0, q->rh0, q->t0, q->e0, 0, 0); for (int k = 0; k < N && ok; k++) { double b0 = f*W[3+2*k], b1 = f*W[4+2*k]; if (b0*b0+b1*b1 >= 1) ok = 0; x[0] += h*b0; x[1] += h*b1; if (k < N-1 && x[0]*x[0]+x[1]*x[1] >= 1.0004) ok = 0; } if (ok) ok = cellbar(x, q->rl1, q->rh1, q->t1, q->e1, 0, 0);
        if (ok) { w0[0] = W[1]; w0[1] = W[2]; for (int k = 0; k < N; k++) { a[k][0] = f*W[3+2*k]; a[k][1] = f*W[4+2*k]; } t = 31250; } }
    for (int outer = 0; ; outer++) {
        for (int it = 0; it < 40; it++) {
            v[0][0] = w0[0]; v[0][1] = w0[1]; for (int k = 0; k < N; k++) for (int d = 0; d < 2; d++) v[k+1][d] = v[k][d]+h*a[k][d];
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
        if (t == 31250) { W[0] = T; W[1] = w0[0]; W[2] = w0[1]; for (int k = 0; k < N; k++) { W[3+2*k] = a[k][0]; W[4+2*k] = a[k][1]; } }
        if (m/t < 6e-4) break; t *= 25; }
    /* multipliers from the conditions of the barrier problem:  l_N = ks u - grad B1(v_N)/t,  l_k = l_{k+1} + h u - grad B(v_k)/t */
    double l[N+1][2], g1[2] = {0,0}, H1[3] = {0,0,0}; v[0][0] = w0[0]; v[0][1] = w0[1]; for (int k = 0; k < N; k++) for (int d = 0; d < 2; d++) v[k+1][d] = v[k][d]+h*a[k][d];
    cellbar(v[N], q->rl1, q->rh1, q->t1, q->e1, g1, H1); for (int d = 0; d < 2; d++) l[N][d] = q->ks*u[d]-g1[d]/t;
    for (int k = N-1; k >= 1; k--) { double z = 2/(1.0004-v[k][0]*v[k][0]-v[k][1]*v[k][1]); for (int d = 0; d < 2; d++) l[k][d] = l[k+1][d]+h*u[d]-z*v[k][d]/t; }
    *D_ = dual(T, u, q, l);
    double x[2] = {w0[0], w0[1]}, D[2] = {-q->kr*w0[0], -q->kr*w0[1]}; for (int k = 0; k < N; k++) for (int d = 0; d < 2; d++) { D[d] += h*x[d]+.5*h*h*a[k][d]; x[d] += h*a[k][d]; }
    return u[0]*(D[0]+q->ks*x[0]) + u[1]*(D[1]+q->ks*x[1]) + 1.1*m/t; }
static void proj(double *w, double rl, double rh, double tt, const double *e) { double r = w[0]*e[0]+w[1]*e[1], u = -w[0]*e[1]+w[1]*e[0]; r = r < rl ? rl : r > rh ? rh : r; u = u < -tt ? -tt : u > tt ? tt : u; w[0] = r*e[0]-u*e[1]; w[1] = r*e[1]+u*e[0]; }
static double nearest(const Cell *q, double *w0, double *w1) { for (int d = 0; d < 2; d++) w0[d] = .5*(q->rl0+q->rh0)*q->e0[d]; for (int k = 0; k < 4000; k++) { double o0 = w0[0], o1 = w0[1]; w1[0] = w0[0]; w1[1] = w0[1]; proj(w1, q->rl1, q->rh1, q->t1, q->e1); w0[0] = w1[0]; w0[1] = w1[1]; proj(w0, q->rl0, q->rh0, q->t0, q->e0); if (fabs(o0-w0[0])+fabs(o1-w0[1]) < 1e-9) break; } return hypot(w0[0]-w1[0], w0[1]-w1[1]); }
static void inner(const Cell *q, double T, const double *n0, const double *n1, double *w0, double *w1) {
    double c0 = .5*(q->rl0+q->rh0), c1 = .5*(q->rl1+q->rh1); double th = .9; c0 = fmin(c0, .999); c1 = fmin(c1, .999); for (int k = 0; k < 60; k++) { for (int d = 0; d < 2; d++) { w0[d] = n0[d]+th*(c0*q->e0[d]-n0[d]); w1[d] = n1[d]+th*(c1*q->e1[d]-n1[d]); } if (hypot(w1[0]-w0[0], w1[1]-w0[1]) < T*(1-.02*th) && hypot(w0[0], w0[1]) < 1.0001 && hypot(w1[0], w1[1]) < 1.0001) return; th *= .8; } }
/* ---------- table of one pair of cells, from the dual values alone ----------
   stat: 0 number of programs, 1 largest (dual value - value used in the paper), 2 programs in which the dual value is above the value used, 3 largest gap of the first time point against a lower bound of |w1-w0|, 4 smallest (dual value - value of the motion found by the solver); it can be slightly negative, because the solver allows 0.02 % more speed; 5 how often the solver needed a new start */
/* rows of the table: tb[k] start of time interval k, hh[k][d] how far the displacements that can be flown within it reach in direction d, all margins included */
static int rows_(const Cell *q, int ND, double Tm, int MX, double *tb, double (*hh)[64], double *stat) {
    double n0[2], n1[2], dm = nearest(q, n0, n1); int NT = 0; double ux[64], uy[64]; for (int d = 0; d < ND; d++) { ux[d] = cos(2*M_PI*d/ND); uy[d] = sin(2*M_PI*d/ND); }
    double (*WS)[3+2*N] = calloc(64, sizeof(double)*(3+2*N));
    double T1 = dm > .01 ? dm*(1-1e-7) : 0; stat[0] = 0; stat[1] = -1e9; stat[2] = 0; stat[3] = -1e9; stat[4] = 1e9; stat[5] = 0;
    if (T1 > 0) { double z[2] = {(n1[0]-n0[0])/dm, (n1[1]-n0[1])/dm}, y[2] = {-z[0], -z[1]}, lb = -sup_cell(y, q->rl1, q->rh1, q->t1, q->e1) - sup_cell(z, q->rl0, q->rh0, q->t0, q->e0); stat[3] = T1-lb; }   /* |w1-w0| >= z.(w1-w0) */
    while (T1 < Tm && NT < MX) {
        double T2, g; Cell c = *q;
        if (T1 == 0) { T2 = fmax(.012, dm*1.01+.004); g = 0; }
        else { T2 = T1+fmin(fmax(.003*T1, .0012), .006); g = 1-T1/T2; c.rl0 = q->rl0 > 0 ? q->rl0*(1-g) : q->rl0; c.rl1 = q->rl1 > 0 ? q->rl1*(1-g) : q->rl1; }
        double m0[2], m1[2], w0[2], w1[2]; nearest(&c, m0, m1); inner(&c, T2, m0, m1, w0, w1); tb[NT] = T1;
        for (int d = 0; d < ND; d++) { double u[2] = {ux[d], uy[d]}, mu[2] = {-ux[d], -uy[d]}, D, val = support(T2, u, &c, w0, w1, &D, WS[d]);
            if (D > val) { stat[5]++; WS[d][0] = 0; val = support(T2, u, &c, w0, w1, &D, WS[d]); }      /* the solver got stuck after a warm start: once more from the inner point.  The dual value would be valid without this, only larger */
            stat[0]++; if (D-val > stat[1]) stat[1] = D-val; if (D > val) stat[2]++; if (D-(val-GAP) < stat[4]) stat[4] = D-(val-GAP);
            /* slower flight: velocities r w with 1-g <= r <= 1.  The part (1-r)(-kr w0 + ks w1) adds at most g times its largest value, or nothing */
            double ex = T1 == 0 ? 2*T2 : g*(q->kr*sup_sector(mu, q->rh0, q->t0, q->e0) + q->ks*sup_sector(u, q->rh1, q->t1, q->e1));
            hh[NT][d] = D + u[0]*(q->kr*q->c0[0]-q->ks*q->c1[0]) + u[1]*(q->kr*q->c0[1]-q->ks*q->c1[1]) + q->eps + ex + T2*T2/(4*N) + 1e-6; }
        NT++; T1 = T2; }
    tb[NT] = T1; free(WS); return NT; }
static void pair_(const Cell *q, int ND, double Tm, int n, double w, float *out, double *stat) {
    const int MX = 4000; double (*hh)[64] = malloc(sizeof(double)*64*(MX+1)), *tb = malloc(sizeof(double)*(MX+1)); double ux[64], uy[64]; for (int d = 0; d < ND; d++) { ux[d] = cos(2*M_PI*d/ND); uy[d] = sin(2*M_PI*d/ND); }
    int NT = rows_(q, ND, Tm, MX, tb, hh, stat); double T1 = tb[NT];
    double sd = 2*w/n; float *H = malloc(sizeof(float)*ND*NT); for (int k = 0; k < NT; k++) for (int d = 0; d < ND; d++) H[k*ND+d] = hh[k][d]+1e-6;
    float bx[64]; for (int d = 0; d < ND; d++) bx[d] = .5*sd*(fabs(ux[d])+fabs(uy[d])); float fx[64], fy[64]; for (int d = 0; d < ND; d++) { fx[d] = ux[d]; fy[d] = uy[d]; }
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { float x = -w+(i+.5)*sd, y = -w+(j+.5)*sd, z[64]; for (int d = 0; d < ND; d++) z[d] = fx[d]*x+fy[d]*y-bx[d]; float v = T1; for (int s = 0; s < NT; s++) { const float *h = H+(size_t)s*ND; int in = 1; for (int d = 0; d < ND; d++) in &= z[d] <= h[d]; if (in) { v = tb[s]; break; } } out[i*n+j] = v < Tm ? v : Tm; }
    free(H); free(tb); free(hh); }
int rows(const Cell *q, int ND, double Tm, int MX, double *tb, double *hh) { double st[6]; return rows_(q, ND, Tm, MX, tb, (double (*)[64])hh, st); }
void pairs(int nc, const Cell *q, int ND, double Tm, int n, double w, float *out, double *stat) {
    #pragma omp parallel for schedule(dynamic,1)
    for (int c = 0; c < nc; c++) pair_(q+c, ND, Tm, n, w, out+(size_t)c*n*n, stat+6*c); }
/* ---------- legs from and to the base, one displacement p at a time ----------
   Checks the claim "no leg with displacement p is faster than Told" by excluding [0,Told) piece by piece with the dual values.  Returns the time up to which the claim was confirmed. */
static double gap_dir(double T1, double T2, const Cell *q, const double *p, double f, int *n) {      /* > 0: the direction f excludes every time in [T1,T2] */
    double u[2] = {cos(f), sin(f)}, mu[2] = {-u[0], -u[1]}, g = 1-T1/T2; Cell c = *q; c.rl0 = q->rl0 > 0 ? q->rl0*(1-g) : q->rl0; c.rl1 = q->rl1 > 0 ? q->rl1*(1-g) : q->rl1;
    double m0[2], m1[2], w0[2], w1[2], D, W[3+2*N]; W[0] = 0; double dm = nearest(&c, m0, m1); if (dm >= T2*(1-1e-9)) return 1; inner(&c, T2, m0, m1, w0, w1); support(T2, u, &c, w0, w1, &D, W); (*n)++;
    double ex = g*(q->kr*sup_sector(mu, q->rh0, q->t0, q->e0) + q->ks*sup_sector(u, q->rh1, q->t1, q->e1));
    return u[0]*p[0]+u[1]*p[1] - (D + u[0]*(q->kr*q->c0[0]-q->ks*q->c1[0]) + u[1]*(q->kr*q->c0[1]-q->ks*q->c1[1]) + q->eps + ex + T2*T2/(4*N) + 1e-6); }
static int excl(double T1, double T2, const Cell *q, const double *p, double *f, int *n) {
    double b = gap_dir(T1, T2, q, p, *f, n); if (b > 0) return 1; double best = b, bf = *f;
    for (int k = 0; k < 16; k++) { double x = 2*M_PI*k/16, v = gap_dir(T1, T2, q, p, x, n); if (v > 0) { *f = x; return 1; } if (v > best) { best = v; bf = x; } }
    for (double st = .2; st > 2e-4; st *= .5) for (int s = -1; s < 2; s += 2) { double x = bf+s*st, v = gap_dir(T1, T2, q, p, x, n); if (v > 0) { *f = x; return 1; } if (v > best) { best = v; bf = x; } }
    return 0; }
static double confirm(const Cell *q, const double *p, double Told, int *n) {
    /* start: a leg of time T' <= T moves at most T */
    double T = 0; for (int k = 0; k < 360; k++) { double u[2] = {cos(k*M_PI/180), sin(k*M_PI/180)}, mu[2] = {-u[0], -u[1]}; double v = u[0]*p[0]+u[1]*p[1] - q->kr*sup_cell(mu, q->rl0, q->rh0, q->t0, q->e0) - q->ks*sup_cell(u, q->rl1, q->rh1, q->t1, q->e1) - u[0]*(q->kr*q->c0[0]-q->ks*q->c1[0]) - u[1]*(q->kr*q->c0[1]-q->ks*q->c1[1]) - q->eps - 1e-6; if (v > T) T = v; }
    double n0[2], n1[2], dm = nearest(q, n0, n1)*(1-1e-7); if (dm > T) T = dm; if (T >= Told) return Told; if (T < .003) { if (Told <= .0031) return Told; T = T > 0 ? T : 1e-9; }
    double f = atan2(p[1], p[0]), st = .3; while (T < Told) { double T2 = fmin(T*(1+st), Told); if (T2 < .012) T2 = fmin(.012, Told); if (excl(T, T2, q, p, &f, n)) { T = T2; st = fmin(st*1.5, .4); } else { if (st < 6e-4) break; st *= .4; } } return T; }
void confirm_all(int n, const double *P, const Cell *q, const double *Told, double *out, int *cnt) {
    #pragma omp parallel for schedule(dynamic,8)
    for (int i = 0; i < n; i++) { cnt[i] = 0; out[i] = confirm(q+i, P+2*i, Told[i], cnt+i); } }
