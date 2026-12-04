// lemma: size n x 0
// lemma: shape chunks 64 n/((n+63)/64) 4
// lemma: shape bases 64 ((n+((n+63)/64)-1)/((n+63)/64)) 4
// lemma: launch cumul grid 64 block 256
__global__ void cumul(float *ret,const float *x,int n){
 __shared__ float chunks[256];
 __shared__ float bases[256];
 int h=threadIdx.x/4,l=threadIdx.x%4;
 int c=blockIdx.x*4+l;
 int b=(n+63)/64;
 if(threadIdx.x<n/b*4){
 float s=0.0f;
 for(int j=0;j<b;j++)s+=x[(h*b+j)*256+c];
 chunks[h*4+l]=s;
 }
 __syncthreads();
 if(threadIdx.x<(n+b-1)/b*4){
 float p=0.0f;
 for(int k=0;k<h;k++)p+=chunks[k*4+l];
 bases[h*4+l]=p;
 }
 __syncthreads();
 for(int i=threadIdx.x;i<n*4;i+=256){
 int t=i/4,m=i%4;
 float p=bases[t/b*4+m];
 for(int j=0;j<t%b+1;j++)p+=x[(t/b*b+j)*256+blockIdx.x*4+m];
 ret[t*256+blockIdx.x*4+m]=p;
 }
}