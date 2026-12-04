// lemma: size n x 0
// lemma: shape chunks 64 128 4
// lemma: shape groups 64 16 4
// lemma: launch cumul grid 64 block 512
__global__ void cumul(float *ret,const float *x,int n){
 __shared__ float chunks[512];
 __shared__ float groups[64];
 int h=threadIdx.x/4;
 int l=threadIdx.x%4;
 int c=blockIdx.x*4+l;
 if(n%128==0){
 float a=0.0f;
 for(int j=0;j<n/128;j++)a+=x[(h*(n/128)+j)*256+c];
 chunks[h*4+l]=a;
 }
 __syncthreads();
 if(n%128==0){
 if(threadIdx.x<64){
 float g=0.0f;
 for(int k=0;k<8;k++)g+=chunks[(h*8+k)*4+l];
 groups[h*4+l]=g;
 }
 }
 __syncthreads();
 if(n%128==0){
 float p=0.0f;
 for(int k=0;k<h/8;k++)p+=groups[k*4+l];
 for(int k=0;k<h%8;k++)p+=chunks[(h/8*8+k)*4+l];
 float s=p;
 for(int j=0;j<n/128;j++){
 int t=h*(n/128)+j;
 s+=x[t*256+c];ret[t*256+c]=s;
 }
 }else{
 if(threadIdx.x<4){float s=0.0f;
 for(int t=0;t<n;t++){s+=x[t*256+blockIdx.x*4+threadIdx.x];ret[t*256+blockIdx.x*4+threadIdx.x]=s;}
 }
 }
}