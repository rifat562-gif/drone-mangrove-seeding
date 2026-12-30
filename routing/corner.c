// Routes with corner costs.  Leg cost h(d, corner before, corner after) from a table; ruin and recreate (Christiaens and Vanden Berghe 2020)
// with simulated annealing, and reversals (2-opt) inside a route.
// gcc -O3 -march=native -ffast-math -shared -fPIC corner.c -o libcorner.so -lm
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <stdint.h>
enum{ND=18,NA=13,NB=25};                     // knots: distance, corner 0..180, corner -180..180 (15 degrees)
static const float *H,*B; static int n; static const float *U,*D,*TH; static float iV; // n+1 nodes, node n = base; U = knot position of the distance, D = distance, TH = direction (units of 15 degrees)
static inline float wrap(float a){return a>12.f?a-24.f:(a<-12.f?a+24.f:a);}
static inline float turn(int i,int j,int k){return wrap(TH[j*(n+1)+k]-TH[i*(n+1)+j]);}
static inline float h3(int i,int j,float a,float b){
  if(a<0){a=-a;b=-b;} float u=U[i*(n+1)+j]; int x=(int)u; if(x>ND-2)x=ND-2; float fx=u-x; int y=(int)a; if(y>NA-2)y=NA-2; float fy=a-y; b+=12.f; int z=(int)b; if(z>NB-2)z=NB-2; float fz=b-z;
  const float *p=H+(x*NA+y)*NB+z,*q=p+NA*NB; float c0=(p[0]*(1-fz)+p[1]*fz)*(1-fy)+(p[NB]*(1-fz)+p[NB+1]*fz)*fy, c1=(q[0]*(1-fz)+q[1]*fz)*(1-fy)+(q[NB]*(1-fz)+q[NB+1]*fz)*fy;
  return c0*(1-fx)+c1*fx+D[i*(n+1)+j]*iV;}
static inline float h2(int j,float a){a=fabsf(a); float u=U[n*(n+1)+j]; int x=(int)u; if(x>ND-2)x=ND-2; float fx=u-x; int y=(int)a; if(y>NA-2)y=NA-2; float fy=a-y; const float *p=B+x*NA+y; return (p[0]*(1-fy)+p[1]*fy)*(1-fx)+(p[NA]*(1-fy)+p[NA+1]*fy)*fx+D[n*(n+1)+j]*iV;}
// cost of the leg i->j when the route is p,i,j,s (p unused if i is the base, s unused if j is the base)
static inline float lg(int p,int i,int j,int s){ if(i==n) return h2(j,turn(i,j,s)); if(j==n) return h2(i,turn(p,i,j)); return h3(i,j,turn(p,i,j),turn(i,j,s)); }
static inline float leg(const int*q){ return lg(q[0]==n?0:q[-1],q[0],q[1],q[1]==n?0:q[2]); }
static float rcost(const int*q,int m,float*L){float s=0; for(int k=0;k<=m;k++){float x=leg(q+k); if(L)L[k]=x; s+=x;} return s;}        // q[0]=q[m+1]=base; L[k] = leg q[k]->q[k+1]
static uint64_t S0; static inline uint32_t rnd(void){S0^=S0<<13;S0^=S0>>7;S0^=S0<<17;return (uint32_t)(S0>>32);} static inline float rf(void){return (rnd()>>8)*(1.f/16777216.f);}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
double route_cost(int n_,const float*U_,const float*D_,const float*T_,const float*H_,const float*B_,float V,const int*q,int m){n=n_;U=U_;D=D_;TH=T_;H=H_;B=B_;iV=1.f/V; return rcost(q,m,0);}
// routes: K rows of Q+2 entries with the base at both ends (in and out); len[K]; KN nearest neighbours nb[n*KN]; N2 reversals tried per ruin
long corner_ils(int n_,const float*U_,const float*D_,const float*T_,const float*H_,const float*B_,float V,int K,int Q,int*R,int*len,const int*nb,int KN,double tl,uint64_t seed,double T0,double T1,double cbar,int Lmax,int N2,double*cost){
  n=n_;U=U_;D=D_;TH=T_;H=H_;B=B_;iV=1.f/V; S0=seed*2654435761u+88172645463325252ull; for(int i=0;i<20;i++)rnd();
  int W=Q+2; int *pos=malloc(n*4),*rid=malloc(n*4),*best=malloc(K*W*4),*bl=malloc(K*4),*bak=malloc(K*W*4),*bkl=malloc(K*4),*rem=malloc(n*4),*tl_=malloc(K*4); float*rc=malloc(K*4),*brc=malloc(K*4),*lc=malloc(K*W*4),*blc=malloc(K*W*4),*key=malloc(n*4); char*tch=calloc(K,1),*gone=calloc(n,1); unsigned*stp=calloc(n+K,4),st=0;
  double cur=0; for(int r=0;r<K;r++){rc[r]=len[r]?rcost(R+r*W,len[r],lc+r*W):0;cur+=rc[r];for(int k=1;k<=len[r];k++){int c=R[r*W+k];pos[c]=k;rid[c]=r;}}
  double bst=cur; memcpy(best,R,K*W*4); memcpy(bl,len,K*4); double t0=now(),T=T0; long it=0; int dirty=0;
  #define TOUCH(r) if(!tch[r]){tch[r]=1;tl_[nt++]=r;memcpy(bak+(r)*W,R+(r)*W,(len[r]+2)*4);memcpy(blc+(r)*W,lc+(r)*W,(len[r]+1)*4);bkl[r]=len[r];brc[r]=rc[r];}
  #define SAVE if(cur<bst-1e-4){bst=cur;dirty=1;memcpy(best,R,K*W*4);memcpy(bl,len,K*4);}
  for(;;it++){
    if((it&63)==0){double f=(now()-t0)/tl; if(f>=1)break; T=T0*pow(T1/T0,f);}
    // reversals inside a route: a..b becomes q[a] q[b] ... q[a+1] q[b+1]
    for(int e=0;e<N2;e++){ int i=rnd()%n,j=nb[(long)i*KN+(int)(rf()*rf()*KN)],r=rid[i]; if(rid[j]!=r)continue; int*q=R+r*W; int m=len[r],a=pos[i],b=pos[j]; if(a>b){int t=a;a=b;b=t;} if(rnd()&1){a--;b--;} if(b-a<2)continue;   // edges a-a+1 and b-b+1
      const float*l=lc+r*W; float o,w; int A=q[a],A1=q[a+1],Z=q[b],Z1=q[b+1];
      if(b-a>=4){ o=(a>0?l[a-1]:0)+l[a]+l[a+1]+l[b-1]+l[b]+(Z1!=n?l[b+1]:0); w=(a>0?lg(a>1?q[a-2]:0,q[a-1],A,Z):0)+lg(a>0?q[a-1]:0,A,Z,q[b-1])+lg(A,Z,q[b-1],q[b-2])+lg(q[a+3],q[a+2],A1,Z1)+lg(q[a+2],A1,Z1,Z1!=n?q[b+2]:0)+(Z1!=n?lg(A1,Z1,q[b+2],b+3<=m+1?q[b+3]:0):0); }
      else { int s=a>0?a-1:0,f=b+1<=m?b+1:m; o=0; for(int k=s;k<=f;k++)o+=l[k]; int g[12],c=0,s0=s>0?s-1:0; for(int k=s0;k<=f+2&&k<=m+1;k++) g[c++]=(k>a&&k<=b)?q[a+1+b-k]:q[k]; w=0; for(int k=s;k<=f;k++) w+=leg(g+(k-s0)); }
      float d=w-o; if(d<0||d<-T*logf(rf()+1e-12f)){ for(int x=a+1,y=b;x<y;x++,y--){int t=q[x];q[x]=q[y];q[y]=t;} for(int k=a+1;k<=b;k++)pos[q[k]]=k; cur-=rc[r]; rc[r]=rcost(q,m,lc+r*W); cur+=rc[r]; SAVE } }
    int nt=0,nr=0; int sd=rnd()%n; double ks=4*cbar/(1+Lmax)-1; int k=(int)(1+rf()*ks); if(k<1)k=1; const int*ad=nb+(long)sd*KN; int cnt=0;
    for(int a=-1;a<KN&&cnt<k;a++){ int c=a<0?sd:ad[a]; if(gone[c])continue; int r=rid[c],m=len[r]; int L=Lmax<m?Lmax:m; int l=1+(int)(rf()*L); if(l>m)l=m; int p=pos[c]; int lo=p-l+1<1?1:p-l+1,hi=p<m-l+1?p:m-l+1; int s=lo+(int)(rf()*(hi-lo+1)); if(s>hi)s=hi; TOUCH(r); int*q=R+r*W;
      int keep=0; if(l<m&&rf()<.5f){ keep=1; int mx=m-l; while(keep<mx&&rf()>.01f&&keep<Lmax) keep++; if(keep>mx)keep=mx; }           // split string: a middle part of the string stays
      if(keep){ int l2=l+keep; lo=p-l2+1<1?1:p-l2+1; hi=p<m-l2+1?p:m-l2+1; s=lo+(int)(rf()*(hi-lo+1)); if(s>hi)s=hi; int ks_=s+(int)(rf()*(l+1)); int w=s; for(int j=s;j<s+l2;j++){ if(j>=ks_&&j<ks_+keep) q[w++]=q[j]; else {gone[q[j]]=1;rem[nr++]=q[j];} } memmove(q+w,q+s+l2,(m+2-s-l2)*4); }
      else { for(int j=s;j<s+l;j++){gone[q[j]]=1;rem[nr++]=q[j];} memmove(q+s,q+s+l,(m+2-s-l)*4); }
      len[r]=m-l; for(int j=1;j<=len[r];j++)pos[q[j]]=j; if(len[r])rcost(q,len[r],lc+r*W); cnt++; }
    float x=rf()*7; for(int i=0;i<nr;i++) key[i]=x<4?rf():(x<6?-D[n*(n+1)+rem[i]]:D[n*(n+1)+rem[i]]);
    for(int i=1;i<nr;i++){int c=rem[i];float z=key[i];int j=i-1;while(j>=0&&key[j]>z){rem[j+1]=rem[j];key[j+1]=key[j];j--;}rem[j+1]=c;key[j+1]=z;}
    int fail=0;
    for(int i=0;i<nr;i++){ int c=rem[i],br=-1,bk=0; float bd=1e30f; const int*nc=nb+(long)c*KN; st++;
      // c between q[k] and q[k+1]
      #define TRY(r,k) { const int*q=R+(r)*W; const float*l=lc+(r)*W; int m_=len[r],a_=q[k],b_=q[(k)+1]; float o=m_?l[k]:0,w; int pa=(k)>0?q[(k)-1]:0, sb=b_!=n?q[(k)+2]:0; w=lg(pa,a_,c,b_)+lg(a_,c,b_,sb); \
        if((k)>0){o+=l[(k)-1]; w+=lg((k)>1?q[(k)-2]:0,pa,a_,c);} if(b_!=n){o+=l[(k)+1]; w+=lg(c,b_,sb,sb!=n?q[(k)+3]:0);} float d_=w-o; if(d_<bd&&rf()>.01f){bd=d_;br=r;bk=k;} }
      for(int a=0;a<KN;a++){ int j=nc[a]; if(gone[j])continue; int r=rid[j]; if(len[r]>=Q)continue; int p=pos[j]; if(stp[j]!=st){stp[j]=st; TRY(r,p)} int pv=p>1?R[r*W+p-1]:n+r; if(stp[pv]!=st){stp[pv]=st; TRY(r,p-1)} }
      for(int r=0;r<K;r++) if(len[r]<Q){ if(stp[n+r]!=st)TRY(r,0) if(len[r]>0){int z=R[r*W+len[r]]; if(stp[z]!=st)TRY(r,len[r])} }
      if(br<0){ for(int r=0;r<K&&br<0;r++) if(len[r]<Q){br=r;bk=len[r];} if(br<0){fail=1;break;} }
      TOUCH(br); int*q=R+br*W; memmove(q+bk+2,q+bk+1,(len[br]+1-bk)*4); q[bk+1]=c; len[br]++; gone[c]=0; rid[c]=br; for(int j=bk+1;j<=len[br];j++)pos[q[j]]=j; rcost(q,len[br],lc+br*W); }
    double nw=cur; if(!fail) for(int i=0;i<nt;i++){int r=tl_[i]; float s=0; if(len[r])for(int j=0;j<=len[r];j++)s+=lc[r*W+j]; rc[r]=s; nw+=rc[r]-brc[r];}
    if(!fail&&nw<cur-T*log(rf()+1e-12)){ cur=nw; SAVE }
    else for(int i=0;i<nt;i++){int r=tl_[i]; memcpy(R+r*W,bak+r*W,(bkl[r]+2)*4); memcpy(lc+r*W,blc+r*W,(bkl[r]+1)*4); len[r]=bkl[r]; rc[r]=brc[r]; for(int j=1;j<=len[r];j++){int c=R[r*W+j];pos[c]=j;rid[c]=r;gone[c]=0;}}
    for(int i=0;i<nt;i++)tch[tl_[i]]=0;
    if((it&65535)==65535){cur=0;for(int r=0;r<K;r++)cur+=rc[r];}
  }
  (void)dirty; memcpy(R,best,K*W*4); memcpy(len,bl,K*4); *cost=bst; free(pos);free(rid);free(best);free(bl);free(bak);free(bkl);free(rem);free(tl_);free(rc);free(brc);free(lc);free(blc);free(key);free(tch);free(gone);free(stp); return it; }
