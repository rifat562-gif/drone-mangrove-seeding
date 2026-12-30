/* Same certified test as supp2.c, but (1) eight directions are solved at once (AVX-512 or any vector unit through GCC vectors) and
   (2) the extents h_T(nu) are kept per pair of cells, so a displacement is tested exactly and not through a box.  Used for the smaller cells. */
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <immintrin.h>
#define N 48
#define W8 8
typedef double V __attribute__((vector_size(64))); typedef long long L8 __attribute__((vector_size(64)));
struct Cell { double rl0, rh0, t0, rl1, rh1, t1, e0[2], e1[2], c0[2], c1[2], kr, ks, eps; };
static inline V vsqrt(V x) { return (V)_mm512_sqrt_pd((__m512d)x); }
static inline V all(double x) { return (V)_mm512_set1_pd(x); }
static inline bool any(L8 m) { return _mm512_movepi64_mask((__m512i)m) != 0; }
static inline L8 inside(const V *w, double rl, double rh, double tt, const double *e) { V r = w[0]*e[0]+w[1]*e[1], u = w[1]*e[0]-w[0]*e[1]; return (r > rl) & (r < rh) & (u < tt) & (u > -tt) & (w[0]*w[0]+w[1]*w[1] < 1.0004); }
static inline void cellbar(const V *w, double rl, double rh, double tt, const double *e, V *g, V *H) {
    V r = w[0]*e[0]+w[1]*e[1], u = w[1]*e[0]-w[0]*e[1], s1 = 1/(r-rl), s2 = 1/(rh-r), s3 = 1/(tt-u), s4 = 1/(tt+u), i5 = 1/(1.0004-w[0]*w[0]-w[1]*w[1]);
    V gr = s2-s1, gu = s3-s4, hr = s1*s1+s2*s2, hu = s3*s3+s4*s4;
    g[0] += gr*e[0]-gu*e[1]+2*w[0]*i5; g[1] += gr*e[1]+gu*e[0]+2*w[1]*i5;
    H[0] += hr*e[0]*e[0]+hu*e[1]*e[1]+2*i5+4*w[0]*w[0]*i5*i5; H[1] += (hr-hu)*e[0]*e[1]+4*w[0]*w[1]*i5*i5; H[2] += hr*e[1]*e[1]+hu*e[0]*e[0]+2*i5+4*w[1]*w[1]*i5*i5; }
static void support8(double T, const V *u, const Cell *q, const double *w0s, const double *w1s, double *out) {
    double h = T/N, m = 2*N+9, t = 50; V w0[2] = {all(w0s[0]), all(w0s[1])}, a[N][2], v[N+1][2]; for (int k = 0; k < N; k++) for (int d = 0; d < 2; d++) a[k][d] = all((w1s[d]-w0s[d])/T);
    for (;;) {
        L8 done = (L8)_mm512_setzero_si512();
        for (int it = 0; it < 45; it++) {
            v[0][0] = w0[0]; v[0][1] = w0[1]; for (int k = 0; k < N; k++) for (int d = 0; d < 2; d++) v[k+1][d] = v[k][d]+h*a[k][d];
            V P[3] = {all(0), all(0), all(0)}, p[2] = {-t*q->ks*u[0], -t*q->ks*u[1]}; cellbar(v[N], q->rl1, q->rh1, q->t1, q->e1, p, P);
            V Kf[N][2], KK[N][4], da[N][2], gA[N][2], gV[N+1][2]; gV[N][0] = p[0]; gV[N][1] = p[1];
            for (int k = N-1; k >= 0; k--) {
                V s = 1/(1-a[k][0]*a[k][0]-a[k][1]*a[k][1]), R0 = 2*s+4*a[k][0]*a[k][0]*s*s, R1 = 4*a[k][0]*a[k][1]*s*s, R2 = 2*s+4*a[k][1]*a[k][1]*s*s;
                V r0 = -t*u[0]*.5*h*h+2*a[k][0]*s, r1 = -t*u[1]*.5*h*h+2*a[k][1]*s; gA[k][0] = r0; gA[k][1] = r1;
                V H0 = R0+h*h*P[0], H1 = R1+h*h*P[1], H2 = R2+h*h*P[2], dt = 1/(H0*H2-H1*H1), g0 = r0+h*p[0], g1 = r1+h*p[1], i0 = H2*dt, i1 = -H1*dt, i2 = H0*dt;
                Kf[k][0] = -(i0*g0+i1*g1); Kf[k][1] = -(i1*g0+i2*g1);
                V b0 = h*P[0], b1 = h*P[1], b2 = h*P[2]; KK[k][0] = -(i0*b0+i1*b1); KK[k][1] = -(i0*b1+i1*b2); KK[k][2] = -(i1*b0+i2*b1); KK[k][3] = -(i1*b1+i2*b2);
                V P0 = P[0]+b0*KK[k][0]+b1*KK[k][2], P1 = P[1]+b0*KK[k][1]+b1*KK[k][3], P2 = P[2]+b1*KK[k][1]+b2*KK[k][3], p0 = p[0]+b0*Kf[k][0]+b1*Kf[k][1], p1 = p[1]+b1*Kf[k][0]+b2*Kf[k][1];
                V q0 = -t*u[0]*h, q1 = -t*u[1]*h; if (k > 0) { V z = 1/(1.0004-v[k][0]*v[k][0]-v[k][1]*v[k][1]); q0 += 2*v[k][0]*z; q1 += 2*v[k][1]*z; P0 += 2*z+4*v[k][0]*v[k][0]*z*z; P1 += 4*v[k][0]*v[k][1]*z*z; P2 += 2*z+4*v[k][1]*v[k][1]*z*z; }
                gV[k][0] = q0; gV[k][1] = q1; P[0] = P0; P[1] = P1; P[2] = P2; p[0] = p0+q0; p[1] = p1+q1; }
            V g[2] = {t*q->kr*u[0], t*q->kr*u[1]}, G[3] = {all(0), all(0), all(0)}; cellbar(w0, q->rl0, q->rh0, q->t0, q->e0, g, G); P[0] += G[0]; P[1] += G[1]; P[2] += G[2]; p[0] += g[0]; p[1] += g[1];
            V dt = 1/(P[0]*P[2]-P[1]*P[1]), dw[2] = {-(P[2]*p[0]-P[1]*p[1])*dt, -(P[0]*p[1]-P[1]*p[0])*dt}, dv[2] = {dw[0], dw[1]}, dec = -(g[0]*dw[0]+g[1]*dw[1]);
            for (int k = 0; k < N; k++) { dec -= gV[k][0]*dv[0]+gV[k][1]*dv[1]; da[k][0] = Kf[k][0]+KK[k][0]*dv[0]+KK[k][1]*dv[1]; da[k][1] = Kf[k][1]+KK[k][2]*dv[0]+KK[k][3]*dv[1]; dec -= gA[k][0]*da[k][0]+gA[k][1]*da[k][1]; dv[0] += h*da[k][0]; dv[1] += h*da[k][1]; } dec -= gV[N][0]*dv[0]+gV[N][1]*dv[1];
            dec = dec >= 0 ? dec : all(0); V st = dec > .25 ? 1/(1+vsqrt(dec)) : all(1); st = done ? all(0) : st;
            for (;;) { V x[2] = {w0[0]+st*dw[0], w0[1]+st*dw[1]}; L8 ok = inside(x, q->rl0, q->rh0, q->t0, q->e0); for (int k = 0; k < N; k++) { V b0 = a[k][0]+st*da[k][0], b1 = a[k][1]+st*da[k][1]; ok &= b0*b0+b1*b1 < 1; x[0] += h*b0; x[1] += h*b1; if (k < N-1) ok &= x[0]*x[0]+x[1]*x[1] < 1.0004; } ok &= inside(x, q->rl1, q->rh1, q->t1, q->e1); ok |= st == 0; if (!any(~ok)) break; st = ok ? st : st*.6; st = st < 1e-10 ? all(0) : st; }
            w0[0] += st*dw[0]; w0[1] += st*dw[1]; for (int k = 0; k < N; k++) { a[k][0] += st*da[k][0]; a[k][1] += st*da[k][1]; }
            done |= (dec < 1e-3) | (st == 0); if (!any(~done)) break; }
        if (m/t < 6e-4) break; t *= 25; }
    V x[2] = {w0[0], w0[1]}, D[2] = {-q->kr*w0[0], -q->kr*w0[1]}; for (int k = 0; k < N; k++) for (int d = 0; d < 2; d++) { D[d] += h*x[d]+.5*h*h*a[k][d]; x[d] += h*a[k][d]; }
    V r = u[0]*(D[0]+q->ks*x[0]) + u[1]*(D[1]+q->ks*x[1]) + 1.1*m/t; for (int d = 0; d < W8; d++) out[d] = r[d]; }
static void proj(double *w, double rl, double rh, double tt, const double *e) { double r = w[0]*e[0]+w[1]*e[1], u = -w[0]*e[1]+w[1]*e[0]; r = r < rl ? rl : r > rh ? rh : r; u = u < -tt ? -tt : u > tt ? tt : u; w[0] = r*e[0]-u*e[1]; w[1] = r*e[1]+u*e[0]; }
static double nearest(const Cell *q, double *w0, double *w1) { for (int d = 0; d < 2; d++) w0[d] = .5*(q->rl0+q->rh0)*q->e0[d]; for (int k = 0; k < 4000; k++) { double o0 = w0[0], o1 = w0[1]; w1[0] = w0[0]; w1[1] = w0[1]; proj(w1, q->rl1, q->rh1, q->t1, q->e1); w0[0] = w1[0]; w0[1] = w1[1]; proj(w0, q->rl0, q->rh0, q->t0, q->e0); if (fabs(o0-w0[0])+fabs(o1-w0[1]) < 1e-9) break; } return hypot(w0[0]-w1[0], w0[1]-w1[1]); }
static void inner(const Cell *q, double T, const double *n0, const double *n1, double *w0, double *w1) { double c0 = .5*(q->rl0+q->rh0), c1 = .5*(q->rl1+q->rh1); double th = .9; c0 = fmin(c0, .999); c1 = fmin(c1, .999); for (int k = 0; k < 60; k++) { for (int d = 0; d < 2; d++) { w0[d] = n0[d]+th*(c0*q->e0[d]-n0[d]); w1[d] = n1[d]+th*(c1*q->e1[d]-n1[d]); } if (hypot(w1[0]-w0[0], w1[1]-w0[1]) < T*(1-.02*th) && hypot(w0[0], w0[1]) < 1.0001 && hypot(w1[0], w1[1]) < 1.0001) return; th *= .8; } }
static double stretch(double t, double rh) { double z = t/rh; z = z > 1 ? 1 : z; return 2*sqrt(1.25-sqrt(1-z*z))+.01; }
#define ND 48
/* times tb[0..NT] (interval s = [tb[s],tb[s+1]]) and extents H[s][48] of one pair; returns NT */
static int pair_(const Cell *q, double Tm, int MX, double r1, double r2, double r3, float *tb, float *H) {
    double n0[2], n1[2], dm = nearest(q, n0, n1); int NT = 0; double T1 = dm > .01 ? dm*(1-1e-7) : 0;
    while (T1 < Tm && NT < MX-1) {
        double T2, g; Cell c = *q; double ex = 0, cx = 0, cy = 0;
        if (T1 == 0) { T2 = fmax(.012, dm*1.01+.004); ex = 2.01*T2; }
        else { T2 = T1+fmin(fmax(r1*T1, r2), r3); g = 1-T1/T2; double a = .5*g*q->kr*q->rh0, b = .5*g*q->ks*q->rh1;
            c.rl0 = q->rl0 > 0 ? q->rl0*(1-g) : q->rl0; c.rl1 = q->rl1 > 0 ? q->rl1*(1-g) : q->rl1; ex = a*stretch(q->t0, q->rh0)+b*stretch(q->t1, q->rh1); cx = -a*q->e0[0]+b*q->e1[0]; cy = -a*q->e0[1]+b*q->e1[1]; }
        double m0[2], m1[2], w0[2], w1[2]; nearest(&c, m0, m1); inner(&c, T2, m0, m1, w0, w1); tb[NT] = nextafterf((float)T1, -1.f);
        for (int d = 0; d < ND; d += W8) { V u[2]; double o[W8]; for (int e = 0; e < W8; e++) { u[0][e] = cos(2*M_PI*(d+e)/ND); u[1][e] = sin(2*M_PI*(d+e)/ND); } support8(T2, u, &c, w0, w1, o);
            for (int e = 0; e < W8; e++) H[NT*ND+d+e] = (float)(o[e] + u[0][e]*(q->kr*q->c0[0]-q->ks*q->c1[0]+cx) + u[1][e]*(q->kr*q->c0[1]-q->ks*q->c1[1]+cy) + q->eps + ex + T2*T2/(4*N) + 3e-6); }
        NT++; T1 = T2; }
    tb[NT] = nextafterf((float)T1, -1.f); return NT; }
extern "C" void pairs3(int nc, const Cell *q, double Tm, int MX, double r1, double r2, double r3, float *tb, float *H, int *nt) {
    #pragma omp parallel for schedule(dynamic,1)
    for (int c = 0; c < nc; c++) nt[c] = pair_(q+c, Tm, MX, r1, r2, r3, tb+(size_t)c*MX, H+(size_t)c*MX*ND); }
static float UX[ND], UY[ND]; static int init_ = 0;
static void ini() { if (!init_) { for (int d = 0; d < ND; d++) { UX[d] = cos(2*M_PI*d/ND); UY[d] = sin(2*M_PI*d/ND); } init_ = 1; } }
/* first time from P on at which the displacement (x,y) is not excluded */
static inline float scan(const float *tb, const float *H, int NT, float x, float y, float P) {
    int lo = 0, hi = NT; while (hi-lo > 1) { int m = (lo+hi)/2; if (tb[m] <= P) lo = m; else hi = m; }
    __m512 z0 = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(UX), _mm512_set1_ps(x)), _mm512_mul_ps(_mm512_loadu_ps(UY), _mm512_set1_ps(y)));
    __m512 z1 = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(UX+16), _mm512_set1_ps(x)), _mm512_mul_ps(_mm512_loadu_ps(UY+16), _mm512_set1_ps(y)));
    __m512 z2 = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(UX+32), _mm512_set1_ps(x)), _mm512_mul_ps(_mm512_loadu_ps(UY+32), _mm512_set1_ps(y)));
    int s = lo; for (; s < NT; s++) { const float *h = H+(size_t)s*ND; if (!(_mm512_cmp_ps_mask(z0, _mm512_loadu_ps(h), _CMP_GT_OQ) | _mm512_cmp_ps_mask(z1, _mm512_loadu_ps(h+16), _CMP_GT_OQ) | _mm512_cmp_ps_mask(z2, _mm512_loadu_ps(h+32), _CMP_GT_OQ))) break; }
    return tb[s] > P ? tb[s] : P; }
extern "C" void scans(int n, const float *tb, const float *H, const int *NT, int MX, const int *id, const float *x, const float *y, const float *P, float *o) { ini(); for (int k = 0; k < n; k++) { size_t c = id[k]; o[k] = scan(tb+c*MX, H+c*MX*ND, NT[c], x[k], y[k], P[k]); } }
/* fine leg matrix.  par[b] parent cell, Cp parent matrix [n][nb][Dp][Dp] in units QU (service cost included), R,A points of the fine cells, sb speed band, an heading in units of 2pi/HH, idx[sa][sb][k 0..HH/2] pair number or -1 */
#define QU 1e-4
extern "C" void build_fine(int n, int D, int Dp, int nb, int HH, int NBf, const int *nbr, const double *R, const double *A, const int *sb, const int *an, const int *par, const double *add, const double *addp, double Tu, const uint16_t *Cp, const int *idx, const float *tb, const float *H, const int *NT, int MX, uint16_t *Cn, uint16_t *rm) {
    ini();
    #pragma omp parallel for schedule(dynamic,1) collapse(2)
    for (int j = 0; j < n; j++) for (int w = 0; w < nb; w++) { int i = nbr[j*nb+w]; for (int a = 0; a < D; a++) { double t = an[a]*2*M_PI/HH, c = cos(t), s = sin(t); uint16_t m = 65535, *o = Cn+(((size_t)j*nb+w)*D+a)*D; const uint16_t *pp = Cp+(((size_t)j*nb+w)*Dp+par[a])*Dp;
        for (int b = 0; b < D; b++) { double dx = A[(j*D+b)*2]-R[(i*D+a)*2], dy = A[(j*D+b)*2+1]-R[(i*D+a)*2+1], x = c*dx+s*dy, y = -s*dx+c*dy; int k = ((an[b]-an[a])%HH+HH)%HH; if (k > HH/2) { k = HH-k; y = -y; }
            double P = pp[par[b]] == 65535 ? 6.5535 : pp[par[b]]*QU-addp[par[b]]; if (P < 0) P = 0; int id = idx[(sb[a]*NBf+sb[b])*(HH/2+1)+k]; double v = P; if (id >= 0) { double z = scan(tb+(size_t)id*MX, H+(size_t)id*MX*ND, NT[id], x, y, (float)(P/Tu)); z = z*Tu-1e-6; if (z > v) v = z; }
            double q = (v+add[b])/QU; o[b] = q > 65535 ? 65535 : (uint16_t)q; if (o[b] < m) m = o[b]; } rm[((size_t)j*nb+w)*D+a] = m; } } }
