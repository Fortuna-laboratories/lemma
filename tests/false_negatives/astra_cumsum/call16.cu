// lemma: size n x 0
// lemma: shape part (n/32) 32 32 8
// lemma: shape tilex (n/32) 32 32 8
// lemma: launch cumul grid (n/32)*32 block 256
__global__ void cumul(float* ret, const float* x, int n) {
 __shared__ float part[256];
 __shared__ float tilex[256];
 int h=blockIdx.x/32,r=threadIdx.x/8,l=threadIdx.x%8;
 int c=blockIdx.x%32*8+l;
 float a=0.0f;
 for(int j=0;j<h;j++)a+=x[(r*h+j)*256+c];
 part[r*8+l]=a;
 tilex[r*8+l]=x[(h*32+r)*256+c];
 __syncthreads();
 float s=0.0f;
 for(int k=0;k<32;k++)s+=part[k*8+l];
 for(int k=0;k<r+1;k++)s+=tilex[k*8+l];
 ret[(h*32+r)*256+c]=s;
}