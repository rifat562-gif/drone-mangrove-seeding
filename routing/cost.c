/* cost matrix for personalised pose lists taken from a 5-speed x 24-heading lattice */
#include <math.h>
#include <stdlib.h>
#define H 24
static int nr, np_; static const double *Rg, *Pg; static const float *MV, *RS;
void tabs(int a, int b, const double *r, const double *p, const float *mv, const float *rs) { nr = a; np_ = b; Rg = r; Pg = p; MV = mv; RS = rs; }
static int loc(const double *g, int n, double x) { int a = 0, b = n-1; while (b-a > 1) { int c = (a+b)/2; if (g[c] <= x) a = c; else b = c; } return a; }
static double interp(const float *t, double r, double ph) {
    double rc = r < Rg[nr-1] ? r : Rg[nr-1]; int i = loc(Rg, nr, rc), j = loc(Pg, np_, ph); double dr = Rg[i+1]-Rg[i], dp = Pg[j+1]-Pg[j], w = (rc-Rg[i])/dr, z = (ph-Pg[j])/dp;
    double a = t[i*np_+j], b = t[(i+1)*np_+j], c = t[i*np_+j+1], d = t[(i+1)*np_+j+1], mx = fmax(fmax(a,b),fmax(c,d)), mn = fmin(fmin(a,b),fmin(c,d));
    double v = mx-mn > .15+1.2*(dr+Rg[i+1]*dp) ? mx : a*(1-w)*(1-z)+b*w*(1-z)+c*(1-w)*z+d*w*z; if (r < 1e-6) v = t[0]; return v + (r > Rg[nr-1] ? r-Rg[nr-1] : 0); }
static double mvt(int s0, int s1, double dx, double dy, int h0, int h1) {     /* normalised displacement */
    if (s0 > s1) { int t = s0; s0 = s1; s1 = t; t = h0; h0 = (h1+H/2)%H; h1 = (t+H/2)%H; dx = -dx; dy = -dy; }   /* index 0 = fastest: need fast -> slow */
    double an = h0*2*M_PI/H, c = cos(an), s = sin(an), x = c*dx+s*dy, y = -s*dx+c*dy; int k = ((h1-h0)%H+H)%H; double ph = atan2(y,x); if (ph < 0) { ph = -ph; k = (H-k)%H; }
    return interp(MV + ((size_t)(s0*5+s1)*H+k)*nr*np_, hypot(x,y), ph); }
static double rst(int s1, double dx, double dy, int h1) { double an = h1*2*M_PI/H, c = cos(an), s = sin(an), x = c*dx+s*dy, y = -s*dx+c*dy; return interp(RS+s1*nr*np_, hypot(x,y), fabs(atan2(y,x))); }
/* R,A: [n][D][2] release point, start of run-in; pose = speed*24+heading; add[n][D] arrival extra */
void build(int n, int D, const double *R, const double *A, const int *pose, const double *add, double L, double Tu, const double *p0, const double *p1, float *C, float *ST, float *EN) {
    #pragma omp parallel for schedule(dynamic,2)
    for (int i = 0; i < n; i++) for (int a = 0; a < D; a++) { int p = pose[i*D+a]; const double *r = R+(i*D+a)*2, *q = A+(i*D+a)*2;
        ST[i*D+a] = rst(p/H, (q[0]-p0[0])/L, (q[1]-p0[1])/L, p%H)*Tu + add[i*D+a]; EN[i*D+a] = rst(p/H, (r[0]-p1[0])/L, (r[1]-p1[1])/L, (p%H+H/2)%H)*Tu;
        for (int j = 0; j < n; j++) for (int b = 0; b < D; b++) { const double *z = A+(j*D+b)*2; int o = pose[j*D+b]; C[(((size_t)i*n+j)*D+a)*D+b] = i == j ? 1e6f : mvt(p/H, o/H, (z[0]-r[0])/L, (z[1]-r[1])/L, p%H, o%H)*Tu + add[j*D+b]; } }
}
/* near legs only: Cn[j][u][a][b], predecessor i = nbr[j*nb+u]; cmin[i*n+j] = cheapest leg over all pose pairs (valid for every leg) */
void build_min(int n, int D, const double *R, const double *A, const int *pose, const double *add, double L, double Tu, float *cma, float *cmb) {
    #pragma omp parallel for schedule(dynamic,2)
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { float *ma = cma+((size_t)i*n+j)*D, *mb = cmb+((size_t)i*n+j)*D; for (int a = 0; a < D; a++) ma[a] = mb[a] = 1e6f; if (i == j) continue;
        for (int a = 0; a < D; a++) for (int b = 0; b < D; b++) { const double *r = R+(i*D+a)*2, *z = A+(j*D+b)*2; int p = pose[i*D+a], o = pose[j*D+b];
            double lo = hypot(z[0]-r[0], z[1]-r[1])/L*Tu + add[j*D+b]; if (lo >= ma[a] && lo >= mb[b]) continue; float v = mvt(p/H, o/H, (z[0]-r[0])/L, (z[1]-r[1])/L, p%H, o%H)*Tu + add[j*D+b]; if (v < ma[a]) ma[a] = v; if (v < mb[b]) mb[b] = v; } }
}
void build_near(int n, int D, int nb, const int *nbr, const double *R, const double *A, const int *pose, const double *add, double L, double Tu, float *Cn) {
    #pragma omp parallel for schedule(dynamic,2)
    for (int j = 0; j < n; j++) for (int u = 0; u < nb; u++) { int i = nbr[j*nb+u]; for (int a = 0; a < D; a++) for (int b = 0; b < D; b++) { const double *r = R+(i*D+a)*2, *z = A+(j*D+b)*2; int p = pose[i*D+a], o = pose[j*D+b];
        Cn[(((size_t)j*nb+u)*D+a)*D+b] = mvt(p/H, o/H, (z[0]-r[0])/L, (z[1]-r[1])/L, p%H, o%H)*Tu + add[j*D+b]; } }
}
