#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  std::fprintf(stderr,"CUDA error %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); std::exit(1); } } while(0)

__host__ __device__ static inline bool invert_step(unsigned long long &X, unsigned long long &Y,
                                                   unsigned long long k) {
  unsigned long long a0 = Y / (k - 1ULL);
  for (int da = -2; da <= 2; ++da) {
    if ((long long)a0 + da < 0) continue;
    unsigned long long a = (unsigned long long)((long long)a0 + da);
    for (int t = 0; t < 2; ++t) {
      if (a < (unsigned long long)t) continue;
      unsigned long long b = a - (unsigned long long)t;
      unsigned long long Xold = X + a, Yold = Y + b;
      if (Yold / k == a && Xold / k == b) { X = Xold; Y = Yold; return true; }
    }
  }
  return false;
}

__host__ __device__ static inline unsigned long long generate(unsigned long long i, unsigned long long j) {
  unsigned long long N = i + j + 1ULL;
  unsigned long long X = i, Y = N;
  for (unsigned long long k = N; k >= 2ULL; --k) {
    if (!invert_step(X, Y, k)) return 0;
  }
  return Y;
}

static void locate(unsigned long long m, unsigned long long &i, unsigned long long &j) {
  unsigned long long X = m - 1, Y = m, k = 1;
  while (Y != k) { ++k; unsigned long long ox = X, oy = Y; X = ox - oy / k; Y = oy - ox / k; }
  i = X; j = k - X - 1;
}

static bool self_test() {
  const unsigned long long expected[4][4] = {{1,2,4,6},{3,5,8,11},{7,9,14,17},{13,15,21,26}};
  for (unsigned long long i = 0; i < 4; i++) for (unsigned long long j = 0; j < 4; j++) {
    unsigned long long m = generate(i, j), a, b;
    locate(m, a, b);
    if (m != expected[i][j] || a != i || b != j) {
      std::fprintf(stderr, "self-test failed at (%llu,%llu): T=%llu locate=(%llu,%llu)\n", i, j, m, a, b);
      return false;
    }
  }
  for (unsigned long long N = 1; N <= 80; N++) {
    for (unsigned long long i = 0; i < N; i++) {
      unsigned long long j = N - 1 - i, m = generate(i, j), a, b;
      locate(m, a, b);
      if (!m || a != i || b != j) {
        std::fprintf(stderr, "self-test failed N=%llu i=%llu T=%llu locate=(%llu,%llu)\n", N, i, m, a, b);
        return false;
      }
    }
  }
  std::puts("self-test passed: backward generator matches the 4x4 corner and inverts the trace");
  return true;
}

__global__ void sample_kernel(unsigned long long N, unsigned long long nsamp, double *d_out,
                              unsigned long long *fail) {
  unsigned long long s = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= nsamp) return;
  unsigned long long i = (nsamp == N) ? s : ((s + 1ULL) * 0x9E3779B97F4A7C15ULL) % N;
  unsigned long long j = N - 1ULL - i;
  unsigned long long m = generate(i, j);
  if (!m) { atomicAdd(fail, 1ULL); d_out[s] = 0.0; return; }
  const double pi = 3.141592653589793238462643383279502884;
  const double spi = sqrt(pi);
  d_out[s] = sqrt((double)m) - (0.5 * spi * (double)i + ((double)j + 1.0) / spi);
}

static unsigned long long choose_nsamp(unsigned long long N) {
  if (N <= 100000ULL) return N;
  if (N <= 1000000ULL) return 16384ULL;
  if (N <= 10000000ULL) return 32768ULL;
  if (N <= 32000000ULL) return 16384ULL;
  return 8192ULL;
}

struct LadderRow {
  unsigned long long N;
  double claude_var;
};

int main() {
  if (!self_test()) return 1;
  cudaDeviceProp p{}; int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev)); CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  std::printf("GPU=%s  sm_%d%d\n", p.name, p.major, p.minor);

  const LadderRow ladder[] = {
    {1000ULL, 0.0491},
    {10000ULL, 0.0660},
    {100000ULL, 0.0811},
    {1000000ULL, 0.0966},
    {10000000ULL, 0.1082},
    {32000000ULL, 0.1144},
    {100000000ULL, NAN},
  };
  const int nL = (int)(sizeof(ladder) / sizeof(ladder[0]));

  FILE *f = std::fopen("fixedn_ladder.csv", "w");
  if (!f) { std::perror("fixedn_ladder.csv"); return 1; }
  std::fprintf(f, "N,nsamp,mean_d,var_d,rms_d,min_d,max_d,seconds,claude_var\n");

  std::puts("N            nsamp     mean(d)      var(d)    Claude     delta     min        max      sec");
  std::puts("---------------------------------------------------------------------------------------------");

  const int threads = 256;
  for (int t = 0; t < nL; t++) {
    unsigned long long N = ladder[t].N;
    unsigned long long nsamp = choose_nsamp(N);
    int blocks = (int)((nsamp + threads - 1) / threads);
    double *d_out = nullptr; unsigned long long *d_fail = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, nsamp * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_fail, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_fail, 0, sizeof(unsigned long long)));
    std::printf("sampling N=%llu  nsamp=%llu  (%d blocks)...\n", N, nsamp, blocks);
    std::fflush(stdout);
    auto t0 = std::chrono::steady_clock::now();
    sample_kernel<<<blocks, threads>>>(N, nsamp, d_out, d_fail);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    unsigned long long fail = 0;
    CUDA_CHECK(cudaMemcpy(&fail, d_fail, sizeof(fail), cudaMemcpyDeviceToHost));
    if (fail) { std::fprintf(stderr, "generator failed on %llu samples at N=%llu\n", fail, N); return 1; }
    std::vector<double> h(nsamp);
    CUDA_CHECK(cudaMemcpy(h.data(), d_out, nsamp * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_fail));

    double sum = 0, sum2 = 0, mn = h[0], mx = h[0];
    for (double x : h) { sum += x; sum2 += x * x; if (x < mn) mn = x; if (x > mx) mx = x; }
    double mean = sum / (double)nsamp;
    double var = sum2 / (double)nsamp - mean * mean;
    double rms = std::sqrt(sum2 / (double)nsamp);
    double cv = ladder[t].claude_var;
    double delta = std::isnan(cv) ? NAN : var - cv;
    std::printf("%-12llu %-9llu %9.5f %10.5f %10.4f %+8.5f %8.4f %8.4f %8.1f\n",
                N, nsamp, mean, var, cv, delta, mn, mx, sec);
    std::fflush(stdout);
    std::fprintf(f, "%llu,%llu,%.17g,%.17g,%.17g,%.17g,%.17g,%.6f,%.17g\n",
                 N, nsamp, mean, var, rms, mn, mx, sec, cv);
    std::fflush(f);
  }
  std::fclose(f);
  std::puts("wrote fixedn_ladder.csv");
  return 0;
}
