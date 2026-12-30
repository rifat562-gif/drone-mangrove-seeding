// best flight for every set of up to K targets, listed velocities (order and velocities exact).  f[S][m][h] only for members m of S.
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
static int n_,K_,D_; static std::vector<int> rk; static std::vector<uint32_t> sets; static float*f_=0;
static inline int pos(uint32_t S,int j){ return __builtin_popcount(S&((1u<<j)-1)); }
extern "C" long long run(int n,int K,int D,const float*C,const float*ST,const float*EN,float*best,uint32_t*lst){ n_=n;K_=K;D_=D; rk.assign((size_t)1<<n,-1); sets.clear();
 for(int k=1;k<=K;k++)for(uint32_t S=1;S<(1u<<n);S++)if(__builtin_popcount(S)==k){rk[S]=(int)sets.size();sets.push_back(S);}
 size_t M=sets.size(); free(f_); f_=(float*)malloc(M*K*D*4); size_t a=0; long long out=0;
 for(int k=1;k<=K;k++){ size_t b=a; while(b<M&&__builtin_popcount(sets[b])==k)b++;
  #pragma omp parallel for schedule(dynamic,64)
  for(size_t s=a;s<b;s++){ uint32_t S=sets[s]; float e=1e30f; for(int j=0;j<n;j++)if(S>>j&1){ float*o=f_+(s*K+pos(S,j))*D; uint32_t P=S&~(1u<<j); if(!P){for(int h=0;h<D;h++)o[h]=ST[j*D+h];}
    else{ for(int h=0;h<D;h++)o[h]=1e30f; const float*g=f_+(size_t)rk[P]*K*D; int m=0; for(int i=0;i<n;i++)if(P>>i&1){ const float*q=g+m*D; m++; const float*c=C+((size_t)i*n+j)*D*D; for(int x=0;x<D;x++){float v=q[x]; const float*r=c+x*D; for(int h=0;h<D;h++){float w=v+r[h]; o[h]=w<o[h]?w:o[h];}} } }
    for(int h=0;h<D;h++){float w=o[h]+EN[j*D+h]; e=w<e?w:e;} } best[s]=e; }
  a=b; }
 memcpy(lst,sets.data(),M*4); return (long long)M; }
extern "C" void path(uint32_t S,const float*C,const float*EN,int*seq,int*hd){ int n=n_,K=K_,D=D_,k=__builtin_popcount(S); int bj=-1,bh=0; float b=1e30f; for(int j=0;j<n;j++)if(S>>j&1){const float*o=f_+((size_t)rk[S]*K+pos(S,j))*D; for(int h=0;h<D;h++)if(o[h]+EN[j*D+h]<b){b=o[h]+EN[j*D+h];bj=j;bh=h;}}
 for(int t=k-1;t>=0;t--){ seq[t]=bj;hd[t]=bh; uint32_t P=S&~(1u<<bj); if(!P)break; int ni=-1,nh=0; float w=1e30f; for(int i=0;i<n;i++)if(P>>i&1){const float*o=f_+((size_t)rk[P]*K+pos(P,i))*D; const float*c=C+((size_t)i*n+bj)*D*D; for(int x=0;x<D;x++)if(o[x]+c[x*D+bh]<w){w=o[x]+c[x*D+bh];ni=i;nh=x;}} bj=ni;bh=nh;S=P; } }
