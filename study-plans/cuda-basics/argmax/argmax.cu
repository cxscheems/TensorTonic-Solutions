#include <cuda_runtime.h>
#include <float.h>

__global__ void argmax_kernel(const float* input, float* block_vals, int* block_idxs, int N) {
    int tid=threadIdx.x;
    int gid=blockIdx.x*blockDim.x+tid;
    float val = -FLT_MAX;
    int idx=N;
    if(gid<N){
        val=input[gid];
        idx=gid;
    }
    __shared__ float shared_vals[256];
    __shared__ int shared_idxs[256];
    shared_vals[tid]=val;
    shared_idxs[tid]=idx;
    __syncthreads();
    for(int stride=blockDim.x>>1;stride>0;stride>>=1){
        if(tid<stride){
            float other_val=shared_vals[tid+stride];
            int other_idx=shared_idxs[tid+stride];
            if(other_val > shared_vals[tid]||(other_val==shared_vals[tid]&&other_idx<shared_idxs[tid])){
                shared_vals[tid]=other_val;
                shared_idxs[tid]=other_idx;
            }
        }
        __syncthreads();
    }
    if(tid==0){
        block_vals[blockIdx.x]=shared_vals[0];
        block_idxs[blockIdx.x]=shared_idxs[0];
    }
}
__global__ void argmax_finalize_kernel(const float* block_vals, const int* block_idxs, int* result, int num_blocks) {
      int tid = threadIdx.x;
      float val = -FLT_MAX;
      int idx = num_blocks * blockDim.x;
      for (int b = tid; b < num_blocks; b += blockDim.x) {
          float candidate_val = block_vals[b];
          int candidate_idx = block_idxs[b];
          if (candidate_val > val ||
              (candidate_val == val && candidate_idx < idx)) {
              val = candidate_val;
              idx = candidate_idx;
          }
      }
      __shared__ float shared_vals[256];
      __shared__ int shared_idxs[256];

      shared_vals[tid] = val;
      shared_idxs[tid] = idx;
      __syncthreads();

      for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
          if (tid < stride) {
              float other_val = shared_vals[tid + stride];
              int other_idx = shared_idxs[tid + stride];

              if (other_val > shared_vals[tid] ||
                  (other_val == shared_vals[tid] && other_idx < shared_idxs[tid])) {
                  shared_vals[tid] = other_val;
                  shared_idxs[tid] = other_idx;
              }
          }
          __syncthreads();
      }

      if (tid == 0) {
          result[0] = shared_idxs[0];
      }
  }
extern "C" void solve(const float* input, int* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    float* block_vals = nullptr;
    int* block_idxs = nullptr;
    cudaMalloc(&block_vals, blocks * sizeof(float));
    cudaMalloc(&block_idxs, blocks * sizeof(int));

    argmax_kernel<<<blocks, threads>>>(input, block_vals, block_idxs, N);
    argmax_finalize_kernel<<<1, threads>>>(block_vals, block_idxs, result, blocks);
    cudaDeviceSynchronize();

    cudaFree(block_vals);
    cudaFree(block_idxs);
}
