/* One row per forward pass; does not combine samples. Input is preprocessed FP32. */
#include <math.h>
#include <string.h>
#include <stdint.h>
static inline void accumulate(float * restrict y,const float * restrict a,float w,int n){
 for(int i=0;i<n;i++)y[i]+=w*a[i];
}
__declspec(dllexport) int run(const float **p, int n,int d,const int *widths,int zero,const float *x,float *out,int *counts){
 for(int j=0;j<6;j++)if(widths[j]<1||widths[j]>192)return -1;
 if(n<1||d<1)return -1;
 float h[64],v[192];
 for(int i=0;i<n;i++){
  memcpy(h,p[1],64*sizeof(float));
  for(int a=0;a<d;a++)accumulate(h,p[0]+a*64,x[i*d+a],64);
  for(int j=0;j<6;j++){
   int k=widths[j],idx=2+j*3,used=0;
   memcpy(v,p[idx+1],sizeof(float)*k);
   for(int a=0;a<64;a++)accumulate(v,p[idx]+a*k,h[a],k);
   for(int a=0;a<k;a++)v[a]=v[a]>0?v[a]:0;
   if(zero){
    for(int a=0;a<k;a++)if(v[a]>0){accumulate(h,p[idx+2]+a*64,v[a],64);used++;}
   }else{
    for(int a=0;a<k;a++)accumulate(h,p[idx+2]+a*64,v[a],64);
    used=k;
   }
   counts[i*6+j]=used;
  }
  memcpy(out+10*i,p[21],10*sizeof(float));
  for(int a=0;a<64;a++)accumulate(out+10*i,p[20]+10*a,h[a],10);
 }
 return 0;
}

