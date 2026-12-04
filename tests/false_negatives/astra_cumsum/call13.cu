// lemma: size n x 0
// lemma: shape chunks 8 32 (n/((n+31)/32)) 8
// lemma: launch cumul grid 256 block 256
__global__ void cumul(float *ret,const float *x,int n){
 __shared__ float chunks[256];
 int tile=blockIdx.x/32,c0=blockIdx.x%32;
 int h=threadIdx.x/8,l=threadIdx.x%8;
 int c=c0*8+l;
 int b=(n+31)/32;
 if(threadIdx.x<n/b*8){
 float s=0.0f;
 for(int j=0;j<b;j++)s+=x[(h*b+j)*256+c];
 chunks[h*8+l]=s;
 }
 __syncthreads();
 if(n%256==0){
 int d=n/256;
 int t0=(tile*32+h)*d;
 float p=0.0f;
 for(int k=0;k<t0/b;k++)p+=chunks[k*8+l];
 for(int j=0;j<t0%b;j++)p+=x[(t0/b*b+j)*256+c];
 float s=p;
 for(int j=0;j<d;j++){
 int t=t0+j;
 s+=x[t*256+c];ret[t*256+c]=s;
 }
 }else{
 if(blockIdx.x<32){
 for(int i=threadIdx.x;i<n*8;i+=256){
 int t=i/8,m=i%8;
 float p=0.0f;
 for(int k=0;k<t/b;k++)p+=chunks[k*8+m];
 for(int j=0;j<t%b+1;j++)p+=x[(t/b*b+j)*256+c0*8+m];
 ret[t*256+c0*8+m]=p;
 }
 }
 }
}