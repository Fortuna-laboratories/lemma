// lemma: size n x 0
// lemma: shape part n/32 16 32 16
// lemma: shape tilex n/32 16 32 16
// lemma: launch cumul grid (n/32)*16 block 512
__global__ void cumul(float* ret, const float* x, int n) {
 __shared__ float part[512];
 __shared__ float tilex[512];
 int h=blockIdx.x/16;
 int c0=blockIdx.x%16;
 int r=threadIdx.x/16;
 int l=threadIdx.x%16;
 int c=c0*16+l;
 float a=0.0f;
 for(int j=0;j<h;j++) a+=x[(j*32+r)*256+c];
 part[r*16+l]=a;
 tilex[r*16+l]=x[(h*32+r)*256+c];
 __syncthreads();
 float s=0.0f;
 for(int k=0;k<32;k++)s+=part[k*16+l];
 for(int k=0;k<r+1;k++)s+=tilex[k*16+l];
 ret[(h*32+r)*256+c]=s;
}