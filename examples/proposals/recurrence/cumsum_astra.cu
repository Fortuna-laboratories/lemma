// lemma: size n x 0
// lemma: shape chunks 64 64 4
// lemma: launch cumul grid 64 block 256
__global__ void cumul(float *ret,const float *x,int n){
 __shared__ float chunks[256];
 unsigned h=threadIdx.x/4;
 int l=threadIdx.x%4;
 int c=blockIdx.x*4+l;
 int sh=0;
 if(n%2==0)sh=1;
 if(n%4==0)sh=2;
 if(n%8==0)sh=3;
 if(n%16==0)sh=4;
 if(n%32==0)sh=5;
 if(n%64==0)sh=6;
 unsigned parts=1u<<sh;
 int b=n>>sh;
 float a=0.0f;
 if(sh>0){
 int t0=(h%parts)*b;
 for(int j=0;j<b;j++)a+=x[(t0+j)*256+c];
 }
 chunks[threadIdx.x]=a;
 __syncthreads();
 if(threadIdx.x<parts*4){
 float p=0.0f;
 for(int k=0;k<h;k++)p+=chunks[k*4+l];
 float s=p;
 for(int j=0;j<b;j++){
 int t=h*b+j;s+=x[t*256+c];ret[t*256+c]=s;
 }
 }
}