// lemma: size n x 0
// lemma: shape chunks n/16 256
// lemma: launch parts grid (n/16)*8 block 256
__global__ void parts(float* chunks,const float* x,int n){
 __shared__ float sm[256];
 int h=blockIdx.x/8;
 int r=threadIdx.x/32,l=threadIdx.x%32;
 int c=blockIdx.x%8*32+l;
 float a=0.0f;
 for(int j=0;j<2;j++)a+=x[(h*16+r*2+j)*256+c];
 sm[r*32+l]=a;
 __syncthreads();
 if(threadIdx.x<32){
 float s=0.0f;
 for(int k=0;k<8;k++)s+=sm[k*32+threadIdx.x];
 chunks[h*256+blockIdx.x%8*32+threadIdx.x]=s;
 }
}
// lemma: shape sm n/16 8 8 32
// lemma: shape dat n/16 8 16 32
// lemma: launch cumul grid (n/16)*8 block 512
__global__ void cumul(float* ret, const float* chunks,const float* x,int n){
 __shared__ float dat[512];
 int h=blockIdx.x/8;
 int r=threadIdx.x/32,l=threadIdx.x%32;
 int c=blockIdx.x%8*32+l;
 dat[r*32+l]=x[(h*16+r)*256+c];
 __syncthreads();
 float p=0.0f;
 for(int k=0;k<h;k++)p+=chunks[k*256+c];
 for(int j=0;j<r+1;j++)p+=dat[j*32+l];
 ret[(h*16+r)*256+c]=p;
}