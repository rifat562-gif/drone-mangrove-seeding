/* Exact dynamic programme over subsets of targets, order, and grid poses (heading x speed): minimum time for every subset. */
#include <stdlib.h>
#include <string.h>
int op(int n,int D,const float*C,const float*ST,const float*EN,float*best,float*f){ size_t M=(size_t)1<<n;
 #pragma omp parallel for
 for(size_t i=0;i<M*n*D;i++)f[i]=1e30f;
 for(int i=0;i<n;i++)for(int h=0;h<D;h++)f[((((size_t)1<<i)*n)+i)*D+h]=ST[i*D+h];
 for(int pc=1;pc<=n;pc++){
 #pragma omp parallel for schedule(dynamic,256)
 for(size_t S=1;S<M;S++){ if(__builtin_popcountll(S)!=pc)continue; float b=1e30f;
  for(int j=0;j<n;j++)if(S>>j&1){ float*o=&f[(S*n+j)*D]; size_t P=S^((size_t)1<<j);
   if(P)for(int i=0;i<n;i++)if(P>>i&1){const float*a=&f[(P*n+i)*D];const float*c=&C[((size_t)i*n+j)*D*D];
     for(int h=0;h<D;h++){float g=a[h];const float*r=c+h*D;for(int q=0;q<D;q++){float v=g+r[q];o[q]=v<o[q]?v:o[q];}}}
   for(int h=0;h<D;h++){float v=o[h]+EN[j*D+h];b=v<b?v:b;} }
  best[S]=b; }} return 0; }
