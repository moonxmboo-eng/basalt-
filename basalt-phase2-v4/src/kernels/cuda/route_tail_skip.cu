// src/kernels/cuda/route_tail_skip.cu - see basalt/kernels/route_lossy.hpp.
#include "basalt/kernels/route_lossy.hpp"

#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

// One block, one thread per window entry.
__global__ void __launch_bounds__(kRouteTailSkipMax) route_tail_skip_kernel(int32_t* __restrict__ ids, float* __restrict__ w,
                                                                           ResidentTabs held, int n, int k, int R,
                                                                           int n_expert, unsigned long long* counts) {
    __shared__ int32_t s_ids[kRouteTailSkipMax];
    __shared__ uint8_t s_tail[kRouteTailSkipMax];   // the entry's weight rank in its token is R or lower
    const int tid = threadIdx.x;
    bool miss = false;
    if (tid < n) {
        const int32_t e = ids[tid];
        s_ids[tid] = e;
        s_tail[tid] = route_weight_rank(w, tid, k) >= R;
        miss = e >= 0 && e < n_expert && !held.held(e);
    }
    __syncthreads();
    const bool drop = tid < n && route_tail_drop(s_ids, s_tail, n, tid, miss);
    const int n_miss = __syncthreads_count(miss), n_drop = __syncthreads_count(drop);
    if (drop) {
        ids[tid] = -1;
        w[tid] = 0.0f;
    }
    if (counts != nullptr && tid == 0) {
        atomicAdd(&counts[0], (unsigned long long) n);
        atomicAdd(&counts[1], (unsigned long long) n_miss);
        atomicAdd(&counts[2], (unsigned long long) n_drop);
    }
}

}  // namespace

void route_tail_skip(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k, int rank, int n_expert,
                     unsigned long long* counts, void* stream) {
    if (rank < 1 || rank >= k || n_entries < 1 || n_entries > kRouteTailSkipMax || k < 1) return;
    route_tail_skip_kernel<<<1, kRouteTailSkipMax, 0, (cudaStream_t) stream>>>(ids, weights, held, n_entries, k, rank,
                                                                               n_expert, counts);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "route_tail_skip: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

namespace {

__global__ void __launch_bounds__(kRouteTailSkipMax) route_ssd_budget_kernel(
    int32_t* __restrict__ ids, float* __restrict__ w, ResidentTabs held,
    const uint8_t* __restrict__ ram_res, int n_tok, int k, int n_expert,
    RouteSsdBudgetCfg cfg, unsigned long long* counts, const int32_t* __restrict__ live_budget) {
    __shared__ int32_t s_ids[kRouteTailSkipMax];
    __shared__ float s_w[kRouteTailSkipMax];
    __shared__ RouteSsdDecision s_dec;
    const int tid = threadIdx.x;
    const int n = n_tok * k;
    if (tid < n) {
        s_ids[tid] = ids[tid];
        s_w[tid] = w[tid];
    }
    __syncthreads();
    if (tid == 0) {
        if (live_budget != nullptr && *live_budget >= 0) cfg.ssd_budget = *live_budget;
        s_dec = RouteSsdDecision{};
        route_ssd_budget_decide(s_ids, s_w, held, ram_res, n_tok, k, n_expert, cfg, s_dec);
        for (int t = 0; t < n_tok; ++t) {
            float orig_sum = 0.0f, rem_sum = 0.0f;
            bool any_dropped = false;
            for (int j = 0; j < k; ++j) {
                const int i = t * k + j;
                if (s_ids[i] >= 0) orig_sum += s_w[i];
                if (s_dec.drop[i]) {
                    s_ids[i] = -1;
                    s_w[i] = 0.0f;
                    any_dropped = true;
                } else if (s_ids[i] >= 0) {
                    rem_sum += s_w[i];
                }
            }
            if (cfg.renorm && any_dropped && orig_sum > 0.0f && rem_sum > 1e-6f) {
                const float scale = orig_sum / rem_sum;
                for (int j = 0; j < k; ++j) {
                    const int i = t * k + j;
                    if (s_ids[i] >= 0) s_w[i] *= scale;
                }
            }
        }
        if (counts != nullptr) {
            atomicAdd(&counts[6], (unsigned long long) s_dec.n_ssd_entries);
            atomicAdd(&counts[7], (unsigned long long) s_dec.n_drop_tail);
            atomicAdd(&counts[8], (unsigned long long) s_dec.n_drop_budget);
            atomicAdd(&counts[9], 1ull);
            atomicAdd(&counts[10], (unsigned long long) s_dec.n_uniq_kept);
            atomicAdd(&counts[11], (unsigned long long) s_dec.n_uniq_dropped);
        }
    }
    __syncthreads();
    if (tid < n) {
        ids[tid] = s_ids[tid];
        w[tid] = s_w[tid];
    }
}

}  // namespace

void route_ssd_budget(int32_t* ids, float* weights, const ResidentTabs& held, const uint8_t* ram_res,
                      int n_tok, int k, int n_expert, const RouteSsdBudgetCfg& cfg,
                      unsigned long long* counts, void* stream, const int32_t* live_budget) {
    if (n_tok < 1 || k < 1 || n_tok * k > kRouteTailSkipMax ||
        (cfg.tail_skip <= 0 && cfg.ssd_budget <= 0 && live_budget == nullptr)) return;
    route_ssd_budget_kernel<<<1, kRouteTailSkipMax, 0, (cudaStream_t) stream>>>(
        ids, weights, held, ram_res, n_tok, k, n_expert, cfg, counts, live_budget);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "route_ssd_budget: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
