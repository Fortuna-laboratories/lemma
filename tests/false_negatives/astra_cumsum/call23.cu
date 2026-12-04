// lemma: size n x 0
// lemma: shape chunks 8 32 64 8
// lemma: launch cumul grid 256 block 512
__global__ void cumul(float *ret,const float *x,int n){
 __shared__ float chunks[512];
 int tile=blockIdx.x/32,c0=blockIdx.x%32;
 int h=threadIdx.x/8,l=threadIdx.x%8;
 int c=c0*8+l;
 if(n%64==0){
 float a=0.0f;
 for(int j=0;j<n/64;j++)a+=x[(h*(n/64)+j)*256+c];
 chunks[threadIdx.x]=a;
 }
 __syncthreads();
 if(n%64==0){
 if(threadIdx.x<64){
 int u=tile*8+h;
 float p=0.0f;
 for(int k=0;k<u;k++)p+=chunks[k*8+l];
 float s=p;
 for(int j=0;j<n/64;j++){
 int t=u*(n/64)+j;s+=x[t*256+c];ret[t*256+c]=s;
 }
 }
 }else{
 if(blockIdx.x<32){
 if(threadIdx.x<8){float s=0.0f;
 for(int t=0;t<n;t++){s+=x[t*256+c0*8+threadIdx.x];ret[t*256+c0*8+threadIdx.x]=s;}
 }
 }
 }
}