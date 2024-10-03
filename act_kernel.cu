#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <vector>

// for debugging
// #define CUDA_ERROR_CHECK
// #define CUDA_TIMING

#define cudaSafeCall( err ) __cnnCudaSafeCall( err, __FILE__, __LINE__ )

inline void __cnnCudaSafeCall( cudaError_t err, const char *file, const int line )
{
#ifdef CUDA_ERROR_CHECK
  if ( cudaSuccess != err )
  {
    fprintf( stderr, "cudaSafeCall() failed at %s:%i : %s\n", file, line, cudaGetErrorString( err ) );
    exit( -1 );
  }
#endif
  return;
}


#ifdef CUDA_TIMING
class CudaTimer
{
public:
  CudaTimer() 
  {
    cudaEventCreate(&start_);
    cudaEventCreate(&stop_);
  }

  ~CudaTimer() 
  {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }

  void start() 
  {
    cudaEventRecord(start_, 0);
  }

  float elapsed() 
  {
    cudaEventRecord(stop_);
    cudaEventSynchronize(stop_);
    float t = 0;
    cudaEventElapsedTime(&t, start_, stop_);
    return t;
  }

private:
  cudaEvent_t start_;
  cudaEvent_t stop_;
};
#endif

// CUDA kernels
template <typename T>
__global__ void cuda_logsumexp_pot_act_forward_kernel(
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> x,
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> weight,
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> mu,
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> sigma,
  torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> max_exponent,
  torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> f,
  torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> f_prime)
{
  const int ix = blockIdx.x * blockDim.x + threadIdx.x;
  const int ic = blockIdx.y * blockDim.y + threadIdx.y;

  const int C = x.size(0);
  const int N = x.size(1);

  if(ic >= C || ix >= N)
    return;

  const int Nw = weight.size(1);
  const T x_v = x[ic][ix];
  T loc_max_exponent = log(0.);
  for (auto i = 0; i < Nw; ++i)
  {
    const auto d = x_v - mu[ic][i];
    const auto s2 = sigma[ic][i] * sigma[ic][i];
    const auto exponent = -(d * d) / (2 * s2);
    loc_max_exponent = max(loc_max_exponent, exponent);
  }

  T wexp = 0.;
  T wexpd = 0.;
  for (auto i = 0; i < Nw; ++i)
  {
    const auto d = x_v - mu[ic][i];
    const auto s2 = sigma[ic][i] * sigma[ic][i];
    const auto exponent = -(d * d) / (2 * s2);
    static constexpr T sqrt_2pi = 2.5066282746310002;
    const auto w_exp = weight[ic][i] * exp(exponent - loc_max_exponent) / (sqrt_2pi * sigma[ic][i]);
    wexp += w_exp;
    wexpd += w_exp * d / s2;
  }
  f[ic][ix] = -(log(wexp) + loc_max_exponent);
  f_prime[ic][ix] = wexpd / wexp;
  max_exponent[ic][ix] = loc_max_exponent;
}

template <typename T>
__global__ void cuda_categorical_sampler_kernel(
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> x,
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> weight,
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> mu,
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> sigma,
  torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> uniform,
  torch::PackedTensorAccessor32<long,2,torch::RestrictPtrTraits> out)
{
  const int ix = blockIdx.x * blockDim.x + threadIdx.x;
  const int ic = blockIdx.y * blockDim.y + threadIdx.y;

  const int C = x.size(0);
  const int N = x.size(1);

  // Execution guard
  if(ic >= C || ix >= N)
    return;

  // Compute the maximum exponent
  const int Nw = weight.size(1);
  const T x_v = x[ic][ix];
  T loc_max_exponent = log(0.);
  for (auto i = 0; i < Nw; ++i)
  {
    const auto d = x_v - mu[ic][i];
    const auto s2 = sigma[ic][i] * sigma[ic][i];
    const auto exponent = -(d * d) / (2 * s2);
    loc_max_exponent = max(loc_max_exponent, exponent);
  }

  // Compute the accumulator
  T wexp = 0.;
  for (auto i = 0; i < Nw; ++i)
  {
    const auto d = x_v - mu[ic][i];
    const auto s2 = sigma[ic][i] * sigma[ic][i];
    const auto exponent = -(d * d) / (2 * s2);
    static constexpr T sqrt_2pi = 2.5066282746310002;
    const auto w_exp = weight[ic][i] * exp(exponent - loc_max_exponent) / (sqrt_2pi * sigma[ic][i]);
    wexp += w_exp;
  }
  T acc = wexp;

  // Generate sample
  T u = uniform[ic][ix] * acc;
  long idx = 0;
  wexp = 0.;
  for (auto i = 0; i < Nw; ++i)
  {
    const auto d = x_v - mu[ic][i];
    const auto s2 = sigma[ic][i] * sigma[ic][i];
    const auto exponent = -(d * d) / (2 * s2);
    static constexpr T sqrt_2pi = 2.5066282746310002;
    const auto w_exp = weight[ic][i] * exp(exponent - loc_max_exponent) / (sqrt_2pi * sigma[ic][i]);
    wexp += w_exp;

    if (wexp > u)
    {
        idx = i;
        break;
    }
  }

  // Write output
  out[ic][ix] = idx;
}

// Device functions for the gig kernel
template <typename T>
inline __device__ T psi(T x, T alpha, T lam)
{
    return -alpha * (cosh(x) - 1.) - lam * (exp(x) - x - 1.);
}

template <typename T>
inline __device__ T dpsi(T x, T alpha, T lam)
{
    return -alpha * sinh(x) - lam * (exp(x) - 1.);
}

template <typename T>
inline __device__ T g(T x, T sd, T td, T f1, T f2)
{
    if ((x >= -sd) && (x <= td)) return 1.;
    if (x > td) return f1;
    return f2;
}

template <typename T>
__global__ void cuda_gig_sampler_kernel(
  const torch::PackedTensorAccessor32<T,1,torch::RestrictPtrTraits> a_in,
  const torch::PackedTensorAccessor32<T,1,torch::RestrictPtrTraits> b_in,
  const torch::PackedTensorAccessor32<T,1,torch::RestrictPtrTraits> p_in,
  torch::PackedTensorAccessor32<T,1,torch::RestrictPtrTraits> out,
  torch::PackedTensorAccessor32<long,1,torch::RestrictPtrTraits> iters_out,
  curandState *states
  )
{
    // Compute the thread index
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Execution guard
    const int numel = a_in.size(0);

    if (idx != 1) return;

    printf("\nKernel call!");

    /*
    if (idx >= numel)
        return;
    */

    // Extract input arguments for current thread
    T a = a_in[idx];
    T b = b_in[idx];
    T p = p_in[idx];

    #include <cstdio>
    // if (idx == 0)
    {
        printf("\n a = %lf", a);
        printf("\n b = %lf", b);
        printf("\n p = %lf", p);
    }

    // Initialize the random number generator
    curandState *state = states + idx;
    curand_init(1234, idx, 0, state);

    // GIG sampling logic
    // Construct lambda and omega
    T lam = p;
    T omega = sqrt(a * b);

    // if (idx == 0)
    {
        printf("\n");
        printf("\n lam = %lf", lam);
        printf("\n omega = %lf", omega);
    }

    // Swap or not
    bool swap = false;
    // if (lam < 0)
    {
        lam *= -1;
        swap = true;
    }

    // if (idx == 0)
    {
        printf("\n");
        printf("\n lam = %lf", lam);
        printf("\n swap = %d", swap);
    }

    // Compute alpha
    T alpha = sqrt(omega * omega + lam * lam) - lam;

    // if (idx == 0)
    {
        printf("\n");
        printf("\n alpha = %lf", alpha);
    }

    // Find t
    T x = -psi(T(1), alpha, lam);
    T t = 0;

    // if (idx == 0)
    {
        printf("\n");
        printf("\n x = %lf", x);
        printf("\n t = %lf", t);
    }

    if ((x >= 0.5) && (x <= 2.))
    {
        t = 1;
    }
    else if (x > 2.)
    {
        if ((alpha == 0) && (lam == 0)) t = 1;
        else t = sqrt(2. / (alpha + lam));
    }
    else
    {
        if ((alpha == 0) && (lam == 0)) t = 1;
        else t = log(4. / (alpha + 2. * lam));
    }

    // if (idx == 0)
    {
        printf("\n");
        printf("\n t = %lf", t);
    }

    // Find s
    x = -psi(T(-1), alpha, lam);
    T s = 0;

    // if (idx == 0)
    {
        printf("\n");
        printf("\n x = %lf", x);
        printf("\n s = %lf", s);
    }

    if ((x >= 0.5) && (x <= 2.))
    {
        s = 1;
    }
    else if (x > 2.)
    {
        if ((alpha == 0) && (lam == 0)) s = 1;
        else s = sqrt(4. / (alpha * cosh(T(1)) + lam));
    }
    else
    {
        if ((alpha == 0) && (lam == 0)) s = 1;
        else if (alpha == 0) s = 1. / lam;
        else if (lam == 0) s = log(1. + 1. / alpha + sqrt(1. / (alpha * alpha) + 2. / alpha));
        else s = min(1. / lam, log(1. + 1. / alpha + sqrt(1. / (alpha * alpha) + 2. / alpha)));
    }

    // if (idx == 0)
    {
        printf("\n");
        printf("\n s = %lf", s);
    }

    // Find auxiliary parameters
    T eta = -psi(t, alpha, lam);
    T zeta = -dpsi(t, alpha, lam);
    T theta = -psi(-s, alpha, lam);

    printf("\n");
    printf("\n -s = %lf", -s);
    printf("\n alpha = %lf", alpha);
    printf("\n lam = %lf", lam);

    T xi = dpsi(-s, alpha, lam);

    printf("\n");
    printf("\n eta = %lf", eta);
    printf("\n zeta = %lf", zeta);
    printf("\n theta = %lf", theta);
    printf("\n xi = %lf", xi);

    /*
    p = 1. / xi;
    T r = 1. / zeta;

    T td = t - r * eta;
    T sd = s - p * theta;
    T q = td + sd;

    // if (idx == 0)
    {
        printf("\n");
        printf("\n eta = %lf", eta);
        printf("\n zeta = %lf", zeta);
        printf("\n theta = %lf", theta);
        printf("\n xi = %lf", xi);
        printf("\n p = %lf", xi);
        printf("\n r = %lf", r);
        printf("\n td = %lf", td);
        printf("\n sd = %lf", sd);
        printf("\n q = %lf", q);
    }

    // Random variate generation
    T rnd = 0.;
    long iters = 0;
    while(true)
    {
        T U = curand_uniform(state);
        T V = curand_uniform(state);
        T W = curand_uniform(state);

        printf("\n");
        printf("%lf\n", U);
        printf("%lf\n", V);
        printf("%lf\n", W);

        if (U < (q / (p + q + r))) rnd = -sd + q * V;
        else if (U < ((q + r) / (p + q + r))) rnd = td - r * log(V);
        else rnd = -sd + p * log(V);

        T f1 = exp(-eta - zeta * (rnd - t));
        T f2 = exp(-theta + xi * (rnd + s));

        iters++;
        if (W * g(rnd, sd, td, f1, f2) <= exp(psi(rnd, alpha, lam))) break;
    }

    // if (idx == 0)
    {
        printf("\n");
        printf("\n rnd = %lf", rnd);
        printf("\n iters = %ld", iters);
    }
    */

    /*
    // Transform back to the three-parameter version of the gig distribution
    rnd = exp(rnd) * (lam / omega + sqrt(1 + (lam * lam) / (omega * omega)));
    if (swap) rnd = 1. / rnd;
    rnd /= sqrt(a / b);

    // Write output
    iters_out[idx] = iters;
    out[idx] = rnd;
    */
}

template <typename T>
__global__ void cuda_logsumexp_pot_act_backward_kernel(
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> x,
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> weight,
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> grad_out,
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> grad_out_prime,
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> mu,
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> sigma,
  const torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> max_exponent,
  torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> x_grad_out,
  torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> w_grad_out,
  torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> sigma_grad_out,
  torch::PackedTensorAccessor32<T,2,torch::RestrictPtrTraits> mu_grad_out)
{
  const int ix = blockIdx.x * blockDim.x + threadIdx.x;
  const int ic = blockIdx.y * blockDim.y + threadIdx.y;

  const int C = x.size(0);
  const int N = x.size(1);

  if(ic >= C || ix >= N)
    return;

  const auto Nw = weight.size(1);

  const auto x_v = x[ic][ix];
  const auto grad_out_v = grad_out[ic][ix];
  const auto grad_out_prime_v = grad_out_prime[ic][ix];
  const auto max_exponent_v = max_exponent[ic][ix];

  T wexp = 0.;
  T wexpd = 0.;
  T wexpdp = 0.;
  for (auto i = 0; i < Nw; ++i)
  {
    const auto d = x_v - mu[ic][i];
    const auto sigma_v = sigma[ic][i];
    const auto d2 = d * d;
    const auto s2 = sigma_v * sigma_v;
    const auto s3 = s2 * sigma_v;
    const auto exponent = -d2 / (2 * s2);
    static constexpr T sqrt_2pi = 2.5066282746310002;
    const auto w_exp = weight[ic][i] * exp(exponent - max_exponent_v) / (sqrt_2pi * sigma[ic][i]);
    wexp += w_exp;
    wexpd += w_exp * d / s2;
    wexpdp += w_exp * (d2 / s2 / s2 - 1 / s2);

  }
  const T dxf = wexpd / wexp;
  const T dxdxf = dxf * dxf - wexpdp / wexp;
  x_grad_out[ic][ix] = dxf * grad_out_v + dxdxf * grad_out_prime_v;


  // we use dxf here so we cant do these computations in the loop above
  // maybe there is something smarter to do here
  for (auto i = 0; i < Nw; ++i)
  {
    const auto d = x_v - mu[ic][i];
    const auto d2 = d * d;
    const auto sigma_v = sigma[ic][i];
    const auto s2 = sigma_v * sigma_v;
    const auto s3 = s2 * sigma_v;
    const auto ee = exp(-d2 / (2 * s2) - max_exponent_v);
    static constexpr T sqrt_2pi = 2.5066282746310002;
    const auto w_exp = weight[ic][i] * ee / (sqrt_2pi * sigma_v);

    const auto dwf = -ee / wexp / (sqrt_2pi * sigma_v);
    const auto dwdxf = dwf * (dxf - d / s2);
    atomicAdd(&(w_grad_out[ic][i]), dwf * grad_out_v + dwdxf * grad_out_prime_v);

    const auto dmf = -(d * w_exp) / s2 / wexp;
    const auto dmdxf = dxf * dmf + (w_exp * d2 / s2 / s2 - w_exp / s2) / wexp;
    atomicAdd(&(mu_grad_out[ic][i]), dmf * grad_out_v + dmdxf * grad_out_prime_v);

    const auto dsf = -(w_exp * d2 / s2 / s2 - w_exp / s2) / wexp * sigma_v;
    const auto dsdxf = dxf * dsf + sigma_v * w_exp * d * (d2 - 3 * s2) / (s3 * s3 * wexp);
    atomicAdd(&(sigma_grad_out[ic][i]), dsf * grad_out_v + dsdxf * grad_out_prime_v);
  }
}

std::vector<torch::Tensor> cuda_logsumexp_pot_act_forward(
  const torch::Tensor x,
  const torch::Tensor weight,
  const torch::Tensor mu,
  const torch::Tensor sigma)
{
  TORCH_CHECK(x.dim() == 4, "Expected 4d tensor as 1st input");
  TORCH_CHECK(weight.dim() == 2, "Expected 2d tensor as 2nd input");
  TORCH_CHECK(x.size(1) == weight.size(0), "Input channels must match weight channels");

  int B = x.size(0);
  int C = x.size(1);
  int H = x.size(2);
  int W = x.size(3);

#ifdef CUDA_TIMING
  CudaTimer cut;
  cut.start();
#endif

  // transform to channels first
  auto xc = torch::permute(x, {1, 0, 2, 3}).contiguous().reshape({C, B*H*W});

  auto out = torch::empty_like(xc);
  auto out_prime = torch::empty_like(xc);
  auto max_exponent = torch::empty({C, B*H*W}, xc.options());

  const dim3 blockSize(1024, 1, 1);
  const dim3 numBlocks((xc.size(1)+blockSize.x-1) / blockSize.x,
                       (xc.size(0)+blockSize.y-1) / blockSize.y);

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "logsumexp_pot_act_forward", ([&]{
    cuda_logsumexp_pot_act_forward_kernel<scalar_t><<<numBlocks, blockSize>>>(
      xc.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      weight.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      mu.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      sigma.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      max_exponent.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      out.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      out_prime.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>()
      );
  }));
  cudaSafeCall(cudaGetLastError());

#ifdef CUDA_TIMING
  cudaDeviceSynchronize();
  std::cout << "forward time " << cut.elapsed() << "ms" << std::endl;
#endif

  return {
    out.reshape({C, B, H, W}).permute({1, 0, 2, 3}).contiguous(),
    out_prime.reshape({C, B, H, W}).permute({1, 0, 2, 3}).contiguous(),
    max_exponent
  };
}

torch::Tensor cuda_categorical_sampler(
    const torch::Tensor x, const torch::Tensor weight, const torch::Tensor mu,
    const torch::Tensor sigma)
{
  TORCH_CHECK(x.dim() == 4, "Expected 4d tensor as 1st input");
  TORCH_CHECK(weight.dim() == 2, "Expected 2d tensor as 2nd input");
  TORCH_CHECK(x.size(1) == weight.size(0), "Input channels must match weight channels");

  int B = x.size(0);
  int C = x.size(1);
  int H = x.size(2);
  int W = x.size(3);

#ifdef CUDA_TIMING
  CudaTimer cut;
  cut.start();
#endif

  // transform to channels first
  auto xc = torch::permute(x, {1, 0, 2, 3}).contiguous().reshape({C, B*H*W});

  // Generate uniform random numbers for the sampler
  auto uniform = torch::rand_like(xc);

  auto options = torch::TensorOptions().dtype(torch::kInt64).device(xc.device());
  auto out = torch::zeros({C, B*H*W}, options);

  const dim3 blockSize(1024, 1, 1);
  const dim3 numBlocks((xc.size(1)+blockSize.x-1) / blockSize.x,
                       (xc.size(0)+blockSize.y-1) / blockSize.y);

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "logsumexp_cuda_categorical_sampler", ([&]{
    cuda_categorical_sampler_kernel<scalar_t><<<numBlocks, blockSize>>>(
      xc.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      weight.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      mu.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      sigma.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      uniform.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      out.packed_accessor32<long,2,torch::RestrictPtrTraits>()
      );
  }));
  cudaSafeCall(cudaGetLastError());

#ifdef CUDA_TIMING
  cudaDeviceSynchronize();
  std::cout << "forward time " << cut.elapsed() << "ms" << std::endl;
#endif

  return out.reshape({C, B, H, W}).permute({1, 0, 2, 3}).contiguous();
}

std::vector<torch::Tensor> cuda_gig_sampler(
    const torch::Tensor aa, const torch::Tensor bb, const torch::Tensor pp)
{
#ifdef CUDA_TIMING
  CudaTimer cut;
  cut.start();
#endif

    auto ooptions = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCUDA);
    const torch::Tensor a = torch::ones({32, 24, 16, 16}, ooptions);
    const torch::Tensor b = torch::ones({32, 24, 16, 16}, ooptions);
    const torch::Tensor p = 0.5 * torch::ones({32, 24, 16, 16}, ooptions);

    // Flatten the input
    auto a_1d = a.contiguous().reshape(-1);
    auto b_1d = b.contiguous().reshape(-1);
    auto p_1d = p.contiguous().reshape(-1);

    // Compute the number of threads and number of blocks
    const int numel = a_1d.numel();
    // const int block_size = 1024;
    const int block_size = 512;
    const int div = numel / block_size;
    const int num_blocks = numel % block_size == 0 ? div : div + 1;

    // Construct output buffers
    auto out = torch::zeros_like(a_1d);
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(a.device());
    auto iters_out = torch::zeros({numel}, options);

    // Construct the random states for the random number generators
    curandState *states = NULL;
    cudaMalloc((void **)&states, sizeof(curandState) * num_blocks * block_size);

    // Launch the kernel
    #include <iostream>
    std::cout << a_1d.scalar_type() << std::endl;
    std::cout << b_1d.scalar_type() << std::endl;
    std::cout << p_1d.scalar_type() << std::endl;
    std::cout << out.scalar_type() << std::endl;
    AT_DISPATCH_FLOATING_TYPES(a_1d.scalar_type(), "logsumexp_cuda_gig_sampler", ([&]{
        cuda_gig_sampler_kernel<scalar_t><<<num_blocks, block_size>>>(
        a_1d.packed_accessor32<scalar_t,1,torch::RestrictPtrTraits>(),
        b_1d.packed_accessor32<scalar_t,1,torch::RestrictPtrTraits>(),
        p_1d.packed_accessor32<scalar_t,1,torch::RestrictPtrTraits>(),
        out.packed_accessor32<scalar_t,1,torch::RestrictPtrTraits>(),
        iters_out.packed_accessor32<long,1,torch::RestrictPtrTraits>(),
        states);
    }));
    cudaSafeCall(cudaGetLastError());
    cudaDeviceSynchronize();

    // Free the allocated memory for the states
    cudaFree(states);

#ifdef CUDA_TIMING
  cudaDeviceSynchronize();
  std::cout << "forward time " << cut.elapsed() << "ms" << std::endl;
#endif

  return {
    out.reshape(a.sizes()).contiguous(),
    iters_out.reshape(a.sizes()).contiguous()
  };
}

std::vector<torch::Tensor> cuda_logsumexp_pot_act_backward(
  const torch::Tensor x,
  const torch::Tensor weight,
  const torch::Tensor grad_out,
  const torch::Tensor grad_out_prime,
  const torch::Tensor mu,
  const torch::Tensor sigma,
  const torch::Tensor max_exponent)
{
  TORCH_CHECK(x.dim() == 4, "Expected 4d tensor as 1st input");
  TORCH_CHECK(weight.dim() == 2, "Expected 2d tensor as 2nd input");
  TORCH_CHECK(x.size(1) == weight.size(0), "Input channels must match weight channels");

  int B = x.size(0);
  int C = x.size(1);
  int H = x.size(2);
  int W = x.size(3);

#ifdef CUDA_TIMING
  CudaTimer cut;
  cut.start();
#endif

  // transform to channels first
  auto xc = torch::permute(x, {1, 0, 2, 3}).contiguous().reshape({C, B*H*W});
  auto grad_outc = torch::permute(grad_out, {1, 0, 2, 3}).contiguous().reshape({C, B*H*W});
  auto grad_out_primec = torch::permute(
      grad_out_prime, {1, 0, 2, 3}
  ).contiguous().reshape({C, B*H*W});

  auto x_grad_out = torch::zeros_like(xc);
  auto w_grad_out = torch::zeros_like(weight);
  auto sigma_grad_out = torch::zeros_like(sigma);
  auto mu_grad_out = torch::zeros_like(mu);

  const dim3 blockSize(64, 16, 1);
  const dim3 numBlocks((xc.size(1)+blockSize.x-1) / blockSize.x,
                       (xc.size(0)+blockSize.y-1) / blockSize.y);

  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "logsumexp_pot_act_backward", ([&]{
    cuda_logsumexp_pot_act_backward_kernel<scalar_t><<<numBlocks, blockSize>>>(
      xc.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      weight.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      grad_outc.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      grad_out_primec.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      mu.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      sigma.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      max_exponent.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      x_grad_out.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      w_grad_out.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      sigma_grad_out.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>(),
      mu_grad_out.packed_accessor32<scalar_t,2,torch::RestrictPtrTraits>()
      );
  }));
  cudaSafeCall(cudaGetLastError());

#ifdef CUDA_TIMING
  cudaDeviceSynchronize();
  std::cout << "forward time " << cut.elapsed() << "ms" << std::endl;
#endif

  return {
    x_grad_out.reshape({C, B, H, W}).permute({1, 0, 2, 3}).contiguous(),
    w_grad_out,
    mu_grad_out,
    sigma_grad_out
  };
}
