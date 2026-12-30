/* 20 targets, two flights of ten: the bound with EXACT routes.  No target is repeated and every target is served once, so the only relaxation left is that a vehicle may change its velocity inside a cell.
   Forward programme f[S][j][b] = least certified cost of a flight that has served the set S, the last one j, released in cell b.  Best split of the 20 targets into two sets of ten at the end.
   States of the smaller cells are created only where the coarse programme leaves room below the plan (UB). Integers: units of 1e-4 s, all roundings downwards. */
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <immintrin.h>
#include <omp.h>
typedef uint32_t u32; typedef uint16_t u16;
static int n_=20,K_=10; static std::vector<u32> rk,sets; static size_t lay[13]; static bool built=false;
static inline int pos(u32 S,int j){ return __builtin_popcount(S&((1u<<j)-1)); }
static void build(){ if(built)return; rk.assign(1u<<n_,0); sets.clear(); for(int k=1;k<=K_;k++){ lay[k]=sets.size(); for(u32 S=1;S<(1u<<n_);S++)if(__builtin_popcount(S)==k){rk[S]=(u32)(sets.size()-lay[k]);sets.push_back(S);} } lay[K_+1]=sets.size(); built=true; }
/* o[b] = min over a of f[a]+c[a][b], saturating */
static inline void relax(int D,const u16*f,const u16*c,const u16*rm,u16*o,u16 cut){ u16 w=0; for(int b=0;b<D;b++)w=o[b]>w?o[b]:w;
 for(int a=0;a<D;a++){ if(f[a]>=cut)continue; if((u32)f[a]+rm[a]>=w)continue; const u16*r=c+(size_t)a*D; __m512i F=_mm512_set1_epi16((short)f[a]); int b=0; for(;b+32<=D;b+=32){ __m512i x=_mm512_adds_epu16(F,_mm512_loadu_si512(r+b)); _mm512_storeu_si512(o+b,_mm512_min_epu16(x,_mm512_loadu_si512(o+b))); } for(;b<D;b++){ u32 x=(u32)f[a]+r[b]; if(x<o[b])o[b]=(u16)x; } } }
/* values are stored relative to nothing: a flight lasts < 6.5 s*? -> scaled by q so that UB fits in 16 bits */
extern "C" double coarse(int D,const u16*C,const u16*rm,const u16*st,const u16*en,u16 cut,u16*best,u16**keep){ /* C[i][j][a][b] */
 build(); int n=n_,K=K_; std::vector<u16*> F(K+1,(u16*)0);
 for(int k=1;k<=K;k++){ size_t M=lay[k+1]-lay[k]; F[k]=(u16*)aligned_alloc(64,((M*k*D*2+63)/64)*64); 
  #pragma omp parallel for schedule(dynamic,16)
  for(size_t s=0;s<M;s++){ u32 S=sets[lay[k]+s]; u32 e=65535; for(int j=0,m=0;j<n;j++)if(S>>j&1){ u16*o=F[k]+(s*k+m)*D; m++; if(k==1)memcpy(o,st+j*D,D*2); else{ for(int b=0;b<D;b++)o[b]=65535; u32 P=S&~(1u<<j); const u16*g=F[k-1]+(size_t)rk[P]*(k-1)*D; int q=0; for(int i=0;i<n;i++)if(P>>i&1){ relax(D,g+(size_t)q*D,C+(((size_t)i*n+j)*D)*D,rm+((size_t)i*n+j)*D,o,cut); q++; } }
    if(k==K)for(int b=0;b<D;b++){u32 v=(u32)o[b]+en[j*D+b]; if(v<e)e=v;} }
   if(k==K)best[s]=(u16)(e>65535?65535:e); } }
 if(keep)for(int k=1;k<=K;k++)keep[k]=F[k]; else for(int k=1;k<=K;k++)free(F[k]);
 u32 full=(1u<<n)-1; u32 b=1u<<30; for(size_t s=0;s<lay[K+1]-lay[K];s++){ u32 S=sets[lay[K]+s]; u32 v=(u32)best[s]+best[rk[full^S]]; if(v<b)b=v; } return b; }
/* backward completion values and marks: alive[k][state] bit per coarse cell: f + h < UB. h over the same layers */
extern "C" long long marks(int D,const u16*C,const u16*en,const u16*best,u32 UB,u16**F,uint8_t**mark){ int n=n_,K=K_; u32 full=(1u<<n)-1; u16*H=0; long long cnt=0;
 for(int k=K;k>=1;k--){ size_t M=lay[k+1]-lay[k]; u16*G=(u16*)aligned_alloc(64,((M*k*D*2+63)/64)*64); mark[k]=(uint8_t*)calloc(M*k*D,1); long long c=0;
  #pragma omp parallel for schedule(dynamic,16) reduction(+:c)
  for(size_t s=0;s<M;s++){ u32 S=sets[lay[k]+s]; int m=0; for(int j=0;j<n;j++)if(S>>j&1){ u16*o=G+(s*k+m)*D; const u16*f=F[k]+(s*k+m)*D; uint8_t*mk=mark[k]+(s*k+m)*D; m++; bool any=false; for(int a=0;a<D;a++)o[a]=65535;
    if(k==K){ u32 w=best[rk[full^S]]; for(int a=0;a<D;a++){u32 v=w+en[j*D+a]; o[a]=(u16)(v>65535?65535:v);} }
    else for(int i=0;i<n;i++)if(!(S>>i&1)){ u32 T=S|(1u<<i); const u16*h=H+((size_t)rk[T]*(k+1)+pos(T,i))*D; u16 mn=65535; for(int b=0;b<D;b++)mn=h[b]<mn?h[b]:mn; if(mn>=UB)continue; const u16*c0=C+(((size_t)j*n+i)*D)*D; for(int a=0;a<D;a++){ if((u32)f[a]+mn>=UB)continue; const u16*r=c0+(size_t)a*D; __m512i x=_mm512_set1_epi16(-1); int b=0; for(;b+32<=D;b+=32)x=_mm512_min_epu16(x,_mm512_adds_epu16(_mm512_loadu_si512(r+b),_mm512_loadu_si512(h+b))); u16 t[32]; _mm512_storeu_si512(t,x); u32 v=65535; for(int z=0;z<32;z++)v=t[z]<v?t[z]:v; for(;b<D;b++){u32 y=(u32)r[b]+h[b]; if(y<v)v=y;} if(v<o[a])o[a]=(u16)v; } }
    for(int a=0;a<D;a++)if((u32)f[a]+o[a]<UB){mk[a]=1;c++;} } }
  free(H); H=G; free(F[k]); F[k]=0; cnt+=c; } free(H); return cnt; }
/* fine cells on alive states: four children per coarse cell, ch[coarse][4]. Only alive children are stored (index lists). */
extern "C" double fine(int Dc,int D,const int*ch,const u16*C,const u16*rm,const u16*st,const u16*en,uint8_t**mark,u16*best,long long*stat){ build(); int n=n_,K=K_; struct St{ std::vector<int> id; std::vector<u16> v; }; std::vector<St> prev,cur; long long tot=0; 
 for(int k=1;k<=K;k++){ size_t M=lay[k+1]-lay[k]; cur.assign(M*k,St()); long long c=0;
  #pragma omp parallel reduction(+:c)
  { std::vector<u16> o(D+32);
  #pragma omp for schedule(dynamic,16)
  for(size_t s=0;s<M;s++){ u32 S=sets[lay[k]+s]; int m=0; u32 e=65535; for(int j=0;j<n;j++)if(S>>j&1){ const uint8_t*mk=mark[k]+(s*k+m)*Dc; St&q=cur[s*k+m]; m++; int na=0; for(int a=0;a<Dc;a++)na+=mk[a]; if(!na)continue; 
    if(k==1)memcpy(o.data(),st+j*D,D*2); else{ std::fill(o.begin(),o.end(),65535); u32 P=S&~(1u<<j); int x=0; for(int i=0;i<n;i++)if(P>>i&1){ const St&g=prev[(size_t)rk[P]*(k-1)+x]; x++; const u16*cc=C+(((size_t)i*n+j)*D)*D,*rr=rm+((size_t)i*n+j)*D; 
       for(size_t y=0;y<g.id.size();y++){ int a=g.id[y]; const u16*r=cc+(size_t)a*D; __m512i Fv=_mm512_set1_epi16((short)g.v[y]); int b=0; for(;b+32<=D;b+=32)_mm512_storeu_si512(o.data()+b,_mm512_min_epu16(_mm512_adds_epu16(Fv,_mm512_loadu_si512(r+b)),_mm512_loadu_si512(o.data()+b))); for(;b<D;b++){u32 w=(u32)g.v[y]+r[b]; if(w<o[b])o[b]=(u16)w;} } } }
    for(int a=0;a<Dc;a++)if(mk[a])for(int z=0;z<4;z++){ int b=ch[a*4+z]; if(o[b]<65535){ q.id.push_back(b); q.v.push_back(o[b]); if(k==K){u32 w=(u32)o[b]+en[j*D+b]; if(w<e)e=w;} } } c+=q.id.size(); }
   if(k==K)best[s]=(u16)(e>65535?65535:e); } }
  tot+=c; prev.swap(cur); }
 *stat=tot; u32 full=(1u<<n)-1,b=1u<<30; for(size_t s=0;s<lay[K+1]-lay[K];s++){ u32 S=sets[lay[K]+s]; u32 v=(u32)best[s]+best[rk[full^S]]; if(v<b)b=v; } return b; }
extern "C" void freep(void*p){ free(p); }
