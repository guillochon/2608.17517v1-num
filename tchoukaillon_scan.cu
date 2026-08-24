#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unistd.h>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  std::fprintf(stderr,"CUDA error %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); std::exit(1); } } while(0)

struct Stat {
  unsigned long long n, rn;
  double sd, sd2, se, se2, su, sv, su2, sv2, suv;
  double mind, maxd;
  unsigned long long minm, mini, minj, maxm, maxi, maxj;
};

__host__ __device__ static inline Stat zero_stat() {
  Stat s{}; s.mind=INFINITY; s.maxd=-INFINITY; return s;
}

__device__ static inline void add_atomic(Stat &s, double d, double e,
                                         double su,double sv,double su2,double sv2,double suv,
                                         unsigned long long rn) {
  atomicAdd(&s.n,1ULL); atomicAdd(&s.rn,rn);
  atomicAdd(&s.sd,d); atomicAdd(&s.sd2,d*d); atomicAdd(&s.se,e); atomicAdd(&s.se2,e*e);
  atomicAdd(&s.su,su); atomicAdd(&s.sv,sv); atomicAdd(&s.su2,su2); atomicAdd(&s.sv2,sv2); atomicAdd(&s.suv,suv);
}

__device__ static inline void update_extreme(Stat &s, int *lock, unsigned long long m,
                                              unsigned long long i,unsigned long long j,double d) {
  while (atomicCAS(lock,0,1)!=0) {}
  if (d<s.mind || (d==s.mind && (s.minm==0 || m<s.minm))) { s.mind=d; s.minm=m; s.mini=i; s.minj=j; }
  if (d>s.maxd || (d==s.maxd && (s.maxm==0 || m<s.maxm))) { s.maxd=d; s.maxm=m; s.maxi=i; s.maxj=j; }
  __threadfence_block(); atomicExch(lock,0);
}

__global__ void scan_kernel(unsigned long long first, unsigned long long count, int bins, Stat *out,
                            unsigned long long *progress) {
  extern __shared__ unsigned char raw[];
  Stat *sh=reinterpret_cast<Stat*>(raw);
  int *locks=reinterpret_cast<int*>(sh+(bins+1));
  for(int q=threadIdx.x;q<=bins;q+=blockDim.x) { sh[q]=zero_stat(); locks[q]=0; }
  __syncthreads();
  const double pi=3.141592653589793238462643383279502884;
  const double spi=sqrt(pi);
  unsigned long long tid=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
  unsigned long long stride=(unsigned long long)gridDim.x*blockDim.x;
  for(unsigned long long offset=tid; offset<count; ) {
    unsigned long long m=first+offset;
    unsigned long long X=m-1,Y=m,k=1,rn=0;
    double su=0,sv=0,su2=0,sv2=0,suv=0;
    while(Y!=k) {
      ++k;
      double u=(double)(X%k)/(double)k, v=(double)(Y%k)/(double)k;
      su+=u; sv+=v; su2+=u*u; sv2+=v*v; suv+=u*v; ++rn;
      unsigned long long ox=X,oy=Y;
      X=ox-oy/k; Y=oy-ox/k;
    }
    unsigned long long i=X,j=k-X-1,N=k;
    double d=sqrt((double)m)-(0.5*spi*(double)i+((double)j+1.0)/spi);
    double z=pi*(double)i+2.0*(double)j+2.0;
    double e=(double)m-z*z/(4.0*pi);
    int b=(int)(((unsigned long long)bins*i)/N); if(b>=bins) b=bins-1;
    add_atomic(sh[b],d,e,su,sv,su2,sv2,suv,rn);
    add_atomic(sh[bins],d,e,su,sv,su2,sv2,suv,rn);
    update_extreme(sh[b],&locks[b],m,i,j,d);
    update_extreme(sh[bins],&locks[bins],m,i,j,d);
    atomicAdd(&progress[blockIdx.x],1ULL);
    if(threadIdx.x==0 && ((offset/stride)&63ULL)==0ULL) __threadfence_system();
    if (offset > count-1-stride) break;
    offset+=stride;
  }
  __syncthreads();
  for(int q=threadIdx.x;q<=bins;q+=blockDim.x) out[(size_t)blockIdx.x*(bins+1)+q]=sh[q];
}

static void merge(Stat &a,const Stat &b) {
  a.n+=b.n;a.rn+=b.rn;a.sd+=b.sd;a.sd2+=b.sd2;a.se+=b.se;a.se2+=b.se2;
  a.su+=b.su;a.sv+=b.sv;a.su2+=b.su2;a.sv2+=b.sv2;a.suv+=b.suv;
  if(b.minm && (b.mind<a.mind || (b.mind==a.mind && (!a.minm||b.minm<a.minm)))) a.mind=b.mind,a.minm=b.minm,a.mini=b.mini,a.minj=b.minj;
  if(b.maxm && (b.maxd>a.maxd || (b.maxd==a.maxd && (!a.maxm||b.maxm<a.maxm)))) a.maxd=b.maxd,a.maxm=b.maxm,a.maxi=b.maxi,a.maxj=b.maxj;
}

static void trace_host(unsigned long long m,unsigned long long &i,unsigned long long &j) {
  unsigned long long X=m-1,Y=m,k=1;
  while(Y!=k) { ++k; unsigned long long ox=X,oy=Y; X=ox-oy/k; Y=oy-ox/k; }
  i=X;j=k-X-1;
}

static bool self_test() {
  const unsigned long long expected[4][4]={{1,2,4,6},{3,5,8,11},{7,9,14,17},{13,15,21,26}};
  for(unsigned long long i=0;i<4;i++) for(unsigned long long j=0;j<4;j++) {
    unsigned long long a,b; trace_host(expected[i][j],a,b);
    if(a!=i||b!=j) { std::fprintf(stderr,"self-test failed at M=%llu: got (%llu,%llu), expected (%llu,%llu)\n",expected[i][j],a,b,i,j); return false; }
  }
  std::puts("self-test passed: trace recurrence matches the paper's 4x4 corner"); return true;
}

static void emit(FILE *f,const char *label,int bin,const Stat &s) {
  double n=(double)s.n, r=(double)s.rn;
  double md=s.sd/n,rms=sqrt(s.sd2/n),me=s.se/n,erms=sqrt(s.se2/n);
  double eu=r?s.su/r:NAN,ev=r?s.sv/r:NAN,vu=r?s.su2/r-eu*eu:NAN,vv=r?s.sv2/r-ev*ev:NAN;
  double corr=(r&&vu>0&&vv>0)?(s.suv/r-eu*ev)/sqrt(vu*vv):NAN;
  std::fprintf(f,"%s,%d,%llu,%llu,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%llu,%llu,%llu,%.17g,%llu,%llu,%llu\n",label,bin,s.n,s.rn,md,rms,me,erms,s.sd,s.sd2,s.se,s.se2,s.su,s.sv,s.su2,s.sv2,s.suv,corr,s.minm,s.mini,s.minj,s.mind,s.maxm,s.maxi,s.maxj);
}

static void print_progress(unsigned long long done, unsigned long long count, double elapsed) {
  double pct=count?100.0*(double)done/(double)count:100.0;
  double rate=elapsed>0.0?(double)done/elapsed:0.0;
  double eta=(rate>0.0 && done<count)?(double)(count-done)/rate:0.0;
  std::printf("progress: %llu/%llu (%.1f%%)  %.0f targets/s  elapsed=%.0fs  eta=%.0fs\n",
              done,count,pct,rate,elapsed,eta);
  std::fflush(stdout);
}

int main(int argc,char **argv) {
  unsigned long long first=1,last=50000000ULL; int bins=64, requested_blocks=0; const char *name="scan.csv"; bool test=false;
  for(int a=1;a<argc;a++) {
    if(!std::strcmp(argv[a],"--self-test")) test=true;
    else if(!std::strcmp(argv[a],"--start")&&a+1<argc) first=std::strtoull(argv[++a],nullptr,10);
    else if(!std::strcmp(argv[a],"--max")&&a+1<argc) last=std::strtoull(argv[++a],nullptr,10);
    else if(!std::strcmp(argv[a],"--bins")&&a+1<argc) bins=std::atoi(argv[++a]);
    else if(!std::strcmp(argv[a],"--blocks")&&a+1<argc) requested_blocks=std::atoi(argv[++a]);
    else if(!std::strcmp(argv[a],"--output")&&a+1<argc) name=argv[++a];
    else { std::fprintf(stderr,"usage: %s [--self-test] [--start M] [--max M] [--bins 1..128] [--blocks positive] [--output file]\n",argv[0]); return 2; }
  }
  if(test) return self_test()?0:1;
  if(first<1||last<first||bins<1||bins>128||requested_blocks<0) { std::fprintf(stderr,"invalid range, bins, or blocks\n"); return 2; }
  cudaDeviceProp p{}; int dev=0; CUDA_CHECK(cudaGetDevice(&dev)); CUDA_CHECK(cudaGetDeviceProperties(&p,dev));
  if(p.major<6) { std::fprintf(stderr,"compute capability 6.0+ is required\n"); return 2; }
  unsigned long long count=last-first+1; const int threads=256;
  unsigned long long natural=(count+threads-1)/threads;
  size_t rowbytes=(size_t)(bins+1)*sizeof(Stat);
  size_t free_bytes=0,total_bytes=0; CUDA_CHECK(cudaMemGetInfo(&free_bytes,&total_bytes));
  unsigned long long memory_cap=(unsigned long long)((free_bytes/4)/rowbytes);
  if(memory_cap<1) { std::fprintf(stderr,"insufficient free GPU memory for partial statistics\n"); return 1; }
  unsigned long long desired=requested_blocks ? (unsigned long long)requested_blocks : 4096ULL;
  unsigned long long blocks64=natural<desired?natural:desired;
  if(blocks64>memory_cap) blocks64=memory_cap;
  if(blocks64>65535ULL) blocks64=65535ULL;
  if(blocks64<1) blocks64=1;
  int blocks=(int)blocks64;
  size_t slots=(size_t)blocks*(bins+1), bytes=slots*sizeof(Stat);
  Stat *dout=nullptr; CUDA_CHECK(cudaMalloc(&dout,bytes));
  unsigned long long *hprog=nullptr,*dprog=nullptr;
  CUDA_CHECK(cudaHostAlloc(&hprog,(size_t)blocks*sizeof(unsigned long long),cudaHostAllocMapped));
  CUDA_CHECK(cudaHostGetDevicePointer(&dprog,hprog,0));
  std::memset(hprog,0,(size_t)blocks*sizeof(unsigned long long));
  size_t shared=(size_t)(bins+1)*(sizeof(Stat)+sizeof(int));
  cudaStream_t compute; CUDA_CHECK(cudaStreamCreate(&compute));
  cudaEvent_t finished; CUDA_CHECK(cudaEventCreate(&finished));
  scan_kernel<<<blocks,threads,shared,compute>>>(first,count,bins,dout,dprog);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(finished,compute));
  using clock=std::chrono::steady_clock;
  auto t0=clock::now(), last_progress=t0;
  while(true) {
    cudaError_t st=cudaEventQuery(finished);
    if(st==cudaSuccess) break;
    if(st!=cudaErrorNotReady) CUDA_CHECK(st);
    auto now=clock::now();
    if(now-last_progress>=std::chrono::seconds(60)) {
      unsigned long long done_n=0;
      for(int z=0;z<blocks;z++) done_n+=((volatile unsigned long long*)hprog)[z];
      print_progress(done_n,count,std::chrono::duration<double>(now-t0).count());
      last_progress=now;
    }
    sleep(1);
  }
  CUDA_CHECK(cudaEventSynchronize(finished));
  CUDA_CHECK(cudaStreamDestroy(compute)); CUDA_CHECK(cudaEventDestroy(finished));
  CUDA_CHECK(cudaFreeHost(hprog));
  Stat *part=(Stat*)std::malloc(bytes), *tot=(Stat*)std::malloc((bins+1)*sizeof(Stat));
  if(!part||!tot) { std::fprintf(stderr,"host allocation failed\n"); return 1; }
  CUDA_CHECK(cudaMemcpy(part,dout,bytes,cudaMemcpyDeviceToHost)); CUDA_CHECK(cudaFree(dout));
  for(int q=0;q<=bins;q++) tot[q]=zero_stat();
  for(int z=0;z<blocks;z++) for(int q=0;q<=bins;q++) merge(tot[q],part[(size_t)z*(bins+1)+q]);
  if(tot[bins].n!=count) { std::fprintf(stderr,"internal count mismatch\n"); return 1; }
  FILE *f=std::fopen(name,"w"); if(!f) { std::perror(name); return 1; }
  std::fprintf(f,"scope,bin,count,residue_count,mean_deviation,rms_deviation,mean_entry_error,rms_entry_error,sum_deviation,sum_deviation2,sum_entry_error,sum_entry_error2,sum_u,sum_v,sum_u2,sum_v2,sum_uv,residue_correlation,min_m,min_i,min_j,min_deviation,max_m,max_i,max_j\n");
  emit(f,"global",-1,tot[bins]); for(int q=0;q<bins;q++) emit(f,"alpha",q,tot[q]); std::fclose(f);
  std::printf("completed exact scan: %llu targets, M=[%llu,%llu], GPU=%s, blocks=%d, output=%s\n",count,first,last,p.name,blocks,name);
  std::free(part); std::free(tot); return 0;
}
