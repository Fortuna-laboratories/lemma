// lemma: size n x 0
// lemma: shape chunks 16 32 32 8
// lemma: shape loc 16 32 32 8
// lemma: launch cumul grid 512 block 256
__global__ void cumul(float* ret, const float* x, int n) {
 __shared__ float chunks[256];
 __shared__ float loc[256];
 int b=blockIdx.x/32;
 int h=threadIdx.x/8;
 int l=threadIdx.x%8;
 int c=blockIdx.x%32*8+l;
 float a=0.0f;
 for(int j=0;j<n/32;j++) a+=x[(h*(n/32)+j)*256+c];
 chunks[h*8+l]=a;
 float q=0.0f;
 for(int j=0;j<n/512;j++) q+=x[((b*32+h)*(n/512)+j)*256+c];
 loc[h*8+l]=q;
 __syncthreads();
 float p=0.0f;
 for(int k=0;k<b*2;k++) p+=chunks[k*8+l];
 for(int k=0;k<h;k++) p+=loc[k*8+l];
 float s=p;
 for (int j=0;j<n/512;j++) {
   int t=(b*32+h)*(n/512)+j;
   s += x[t*256+c];
   ret[t*256+c]=s;
 }
}