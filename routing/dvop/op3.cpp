// shortest listed time for every subset, states later than Tm dropped
#include <cstdlib>
#include <cstdio>
extern "C" void op3(int n,int D,const float*C,const float*ST,const float*EN,float Tm,float*best,int*seq,int*hd,long long want){ static float*f=0,*mn=0; size_t M=(size_t)1<<n;
 if(want<0){ free(f);free(mn); f=(float*)malloc(M*n*D*4); mn=(float*)malloc(M*n*4); for(size_t i=0;i<M*n;i++)mn[i]=1e30f;
 for(size_t S=1;S<M;S++){ best[S]=1e30f; for(int j=0;j<n;j++)if(S>>j&1){ float*o=f+(S*n+j)*D; size_t P=S^((size_t)1<<j); bool any=false; for(int h=0;h<D;h++)o[h]=1e30f;
   if(!P){for(int h=0;h<D;h++)o[h]=ST[j*D+h]; any=true;}
   else for(int i=0;i<n;i++)if((P>>i&1)&&mn[P*n+i]<Tm){ any=true; const float*a=f+(P*n+i)*D,*c=C+((size_t)i*n+j)*D*D; for(int h=0;h<D;h++){float g=a[h]; if(g>=Tm)continue; const float*r=c+h*D; for(int q=0;q<D;q++){float v=g+r[q];o[q]=v<o[q]?v:o[q];}}}
   if(any){ float m=1e30f,e=1e30f; for(int h=0;h<D;h++){ m=o[h]<m?o[h]:m; float v=o[h]+EN[j*D+h]; e=v<e?v:e; } mn[S*n+j]=m; if(e<best[S])best[S]=e; } } } return; }
 size_t S=want; int bj=-1,bh=0; float b=1e30f; for(int j=0;j<n;j++)if(S>>j&1)for(int h=0;h<D;h++){float v=f[(S*n+j)*D+h]+EN[j*D+h]; if(mn[S*n+j]<1e29f&&v<b){b=v;bj=j;bh=h;}} int k=__builtin_popcountll(S);
 for(int t=k-1;t>=0;t--){ seq[t]=bj;hd[t]=bh; size_t P=S^((size_t)1<<bj); if(!P)break; int ni=-1,nh=0; float w=1e30f; for(int i=0;i<n;i++)if((P>>i&1)&&mn[P*n+i]<Tm)for(int x=0;x<D;x++){float v=f[(P*n+i)*D+x]+C[((size_t)i*n+bj)*D*D+x*D+bh]; if(v<w){w=v;ni=i;nh=x;}} bj=ni;bh=nh;S=P; } }
