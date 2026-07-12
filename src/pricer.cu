// gpu-mc-pricer -- how fast can one GPU price a path-dependent option, and
// what actually limits it?
//
// Three engines walk the SAME model (GBM, 252 daily steps, Philox4x32-10
// counter RNG -- identical random streams everywhere) and price two contracts
// per walk:
//   * European call            -- Black-Scholes closed form exists: the
//                                 correctness anchor every engine must hit
//   * arithmetic Asian call    -- no closed form: the reason Monte Carlo exists
//
// Engines:
//   cpu    -- one host thread, the honest per-core baseline
//   naive  -- GPU, but every path is materialized in DRAM and read back
//            (the shape most numpy/cupy ports have)
//   fused  -- GPU, one thread walks one path entirely in registers; RNG
//            generated in-kernel; block-reduced accumulators
//
// Usage:
//   pricer --check          statistical self-test (4-sigma gates), exit code 0/1
//   pricer                  full benchmark, prints a markdown table
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <cuda_runtime.h>

#define CUDA_OK(call)                                                          \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                   \
                         cudaGetErrorString(err_), __FILE__, __LINE__);        \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// ---- model & contracts (toy parameters, real methodology) -------------------
struct Model {
    float s0 = 100.0f, k = 100.0f, r = 0.05f, sigma = 0.20f, t = 1.0f;
    int steps = 252;
};

// ---- Philox4x32-10 (Salmon et al. 2011), host + device ----------------------
// Counter-based: the stream depends only on (counter, key), so every engine
// draws the *same* numbers for the same path id -- prices differ only by
// accumulation order, never by RNG.
struct U4 { unsigned x, y, z, w; };

__host__ __device__ inline unsigned mulhilo(unsigned a, unsigned b, unsigned* hi) {
#ifdef __CUDA_ARCH__
    *hi = __umulhi(a, b);
    return a * b;
#else
    unsigned long long p = (unsigned long long)a * b;
    *hi = (unsigned)(p >> 32);
    return (unsigned)p;
#endif
}

__host__ __device__ inline U4 philox(U4 c, unsigned k0, unsigned k1) {
    for (int round = 0; round < 10; ++round) {
        unsigned h0, h1;
        const unsigned l0 = mulhilo(0xD2511F53u, c.x, &h0);
        const unsigned l1 = mulhilo(0xCD9E8D57u, c.z, &h1);
        c = U4{h1 ^ c.y ^ k0, l1, h0 ^ c.w ^ k1, l0};
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c;
}

__host__ __device__ inline float u01(unsigned v) {  // (0,1), never 0
    return ((float)v + 0.5f) * 2.3283064365386963e-10f;
}

// 4 uniforms -> 4 standard normals (two Box–Muller pairs)
__host__ __device__ inline void box_muller4(U4 u, float z[4]) {
    const float tau = 6.283185307179586f;
    float r0 = sqrtf(-2.0f * logf(u01(u.x))), a0 = tau * u01(u.y);
    float r1 = sqrtf(-2.0f * logf(u01(u.z))), a1 = tau * u01(u.w);
    z[0] = r0 * cosf(a0);
    z[1] = r0 * sinf(a0);
    z[2] = r1 * cosf(a1);
    z[3] = r1 * sinf(a1);
}

// ---- one path, shared by cpu and fused (single source of truth) -------------
// Walks `steps` GBM increments, returns terminal price and arithmetic average.
__host__ __device__ inline void walk_path(unsigned long long path, const Model m,
                                          unsigned seed, float* s_t, float* s_avg) {
    const float dt = m.t / (float)m.steps;
    const float drift = (m.r - 0.5f * m.sigma * m.sigma) * dt;
    const float vol = m.sigma * sqrtf(dt);
    float s = m.s0, acc = 0.0f;
    float z[4];
    for (int step = 0; step < m.steps; step += 4) {
        const U4 ctr{(unsigned)path, (unsigned)(path >> 32), (unsigned)step, seed};
        box_muller4(philox(ctr, 0xC0FFEEu, seed), z);
        const int n = (m.steps - step < 4) ? (m.steps - step) : 4;
        for (int j = 0; j < n; ++j) {
            s *= expf(drift + vol * z[j]);
            acc += s;
        }
    }
    *s_t = s;
    *s_avg = acc / (float)m.steps;
}

// ---- accumulators: payoff sums for mean and standard error ------------------
struct Acc { double eur, eur2, asi, asi2; };

__host__ __device__ inline void payoffs(float s_t, float s_avg, float k,
                                        float* eur, float* asi) {
    *eur = fmaxf(s_t - k, 0.0f);
    *asi = fmaxf(s_avg - k, 0.0f);
}

// ---- engine 1: cpu, one thread ----------------------------------------------
static Acc price_cpu(unsigned long long paths, const Model m, unsigned seed) {
    Acc a{0, 0, 0, 0};
    for (unsigned long long p = 0; p < paths; ++p) {
        float s_t, s_avg, eur, asi;
        walk_path(p, m, seed, &s_t, &s_avg);
        payoffs(s_t, s_avg, m.k, &eur, &asi);
        a.eur += eur; a.eur2 += (double)eur * eur;
        a.asi += asi; a.asi2 += (double)asi * asi;
    }
    return a;
}

// ---- engine 2: naive gpu -- paths live in DRAM -------------------------------
__global__ void k_write_paths(unsigned long long paths, Model m, unsigned seed,
                              float* __restrict__ out) {
    const unsigned long long p = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (p >= paths) return;
    const float dt = m.t / (float)m.steps;
    const float drift = (m.r - 0.5f * m.sigma * m.sigma) * dt;
    const float vol = m.sigma * sqrtf(dt);
    float s = m.s0, z[4];
    for (int step = 0; step < m.steps; step += 4) {
        const U4 ctr{(unsigned)p, (unsigned)(p >> 32), (unsigned)step, seed};
        box_muller4(philox(ctr, 0xC0FFEEu, seed), z);
        const int n = (m.steps - step < 4) ? (m.steps - step) : 4;
        for (int j = 0; j < n; ++j) {
            s *= expf(drift + vol * z[j]);
            out[p * m.steps + step + j] = s;  // the whole path hits DRAM
        }
    }
}

__global__ void k_read_payoffs(unsigned long long paths, Model m,
                               const float* __restrict__ in, Acc* acc) {
    const unsigned long long p = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (p >= paths) return;
    float sum = 0.0f;
    for (int step = 0; step < m.steps; ++step) sum += in[p * m.steps + step];  // ...and back
    float eur, asi;
    payoffs(in[p * m.steps + m.steps - 1], sum / (float)m.steps, m.k, &eur, &asi);
    atomicAdd(&acc->eur, (double)eur);
    atomicAdd(&acc->eur2, (double)eur * eur);
    atomicAdd(&acc->asi, (double)asi);
    atomicAdd(&acc->asi2, (double)asi * asi);
}

// ---- engine 3: fused gpu -- one thread walks one path in registers -----------
__device__ inline double block_reduce(double v) {
    __shared__ double warp_sums[32];
    __syncthreads();  // consecutive calls share warp_sums -- fence the reuse
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    const int warps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < (unsigned)warps) ? warp_sums[threadIdx.x] : 0.0;
    if (warp == 0)
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__global__ void k_fused(unsigned long long paths, Model m, unsigned seed, Acc* acc) {
    const unsigned long long p = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    float eur = 0.0f, asi = 0.0f;
    if (p < paths) {
        float s_t, s_avg;
        walk_path(p, m, seed, &s_t, &s_avg);
        payoffs(s_t, s_avg, m.k, &eur, &asi);
    }
    const double be = block_reduce((double)eur);
    const double be2 = block_reduce((double)eur * eur);
    const double ba = block_reduce((double)asi);
    const double ba2 = block_reduce((double)asi * asi);
    if (threadIdx.x == 0) {
        atomicAdd(&acc->eur, be);
        atomicAdd(&acc->eur2, be2);
        atomicAdd(&acc->asi, ba);
        atomicAdd(&acc->asi2, ba2);
    }
}

// ---- Black-Scholes closed form (the anchor) ----------------------------------
static double norm_cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }
static double bs_call(const Model& m) {
    const double d1 = (std::log(m.s0 / m.k) + (m.r + 0.5 * m.sigma * m.sigma) * m.t) /
                      (m.sigma * std::sqrt(m.t));
    const double d2 = d1 - m.sigma * std::sqrt(m.t);
    return m.s0 * norm_cdf(d1) - m.k * std::exp(-m.r * m.t) * norm_cdf(d2);
}

// ---- result bookkeeping ------------------------------------------------------
struct Priced {
    double eur, eur_se, asi, asi_se, ms;
    unsigned long long paths;
};

static Priced finish(const Acc& a, unsigned long long n, double ms) {
    const double eur = a.eur / (double)n, asi = a.asi / (double)n;
    const double ve = a.eur2 / (double)n - eur * eur;
    const double va = a.asi2 / (double)n - asi * asi;
    // discount to present value at report time; SE scales identically
    return Priced{eur, std::sqrt(ve / (double)n), asi, std::sqrt(va / (double)n),
                  ms, n};
}

static Priced run_cpu(unsigned long long paths, const Model& m, unsigned seed) {
    const auto t0 = std::chrono::steady_clock::now();
    const Acc a = price_cpu(paths, m, seed);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
            .count();
    return finish(a, paths, ms);
}

static Priced run_gpu(bool fused, unsigned long long paths, const Model& m,
                      unsigned seed) {
    Acc* d_acc = nullptr;
    CUDA_OK(cudaMalloc(&d_acc, sizeof(Acc)));
    CUDA_OK(cudaMemset(d_acc, 0, sizeof(Acc)));
    float* d_paths = nullptr;
    if (!fused)
        CUDA_OK(cudaMalloc(&d_paths, paths * (unsigned long long)m.steps * sizeof(float)));

    const int block = 256;
    const unsigned grid = (unsigned)((paths + block - 1) / block);
    cudaEvent_t e0, e1;
    CUDA_OK(cudaEventCreate(&e0));
    CUDA_OK(cudaEventCreate(&e1));
    CUDA_OK(cudaEventRecord(e0));
    if (fused) {
        k_fused<<<grid, block>>>(paths, m, seed, d_acc);
    } else {
        k_write_paths<<<grid, block>>>(paths, m, seed, d_paths);
        k_read_payoffs<<<grid, block>>>(paths, m, d_paths, d_acc);
    }
    CUDA_OK(cudaEventRecord(e1));
    CUDA_OK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_OK(cudaGetLastError());

    Acc a{};
    CUDA_OK(cudaMemcpy(&a, d_acc, sizeof(Acc), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaFree(d_acc));
    if (d_paths) CUDA_OK(cudaFree(d_paths));
    CUDA_OK(cudaEventDestroy(e0));
    CUDA_OK(cudaEventDestroy(e1));
    return finish(a, paths, ms);
}

// ---- the statistical gate: every engine must hit the BS anchor --------------
static bool gate(const char* name, const Priced& p, double bs_undiscounted) {
    const double dev = std::fabs(p.eur - bs_undiscounted) / p.eur_se;
    const bool ok = dev < 4.0;  // 4-sigma: false-alarm odds ≈ 1e-4
    std::printf("  %-6s european %.4f (BS %.4f, %.1f sigma off)  asian %.4f +/- %.4f  %s\n",
                name, p.eur, bs_undiscounted, dev, p.asi, p.asi_se,
                ok ? "OK" : "FAIL");
    return ok;
}

int main(int argc, char** argv) {
    const bool check = argc > 1 && std::strcmp(argv[1], "--check") == 0;
    const Model m;
    const unsigned seed = 20260712u;
    // BS gives the discounted price; the MC accumulators above hold the
    // UNdiscounted expectation E[max(S_T-K,0)], so compare in that space.
    const double bs_undisc = bs_call(m) * std::exp(m.r * m.t);

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDevice(&dev));
    CUDA_OK(cudaGetDeviceProperties(&prop, dev));

    if (check) {
        std::printf("self-check: 4-sigma gates against Black-Scholes, %d-step paths\n", m.steps);
        bool ok = true;
        ok &= gate("cpu", run_cpu(1u << 17, m, seed), bs_undisc);
        ok &= gate("naive", run_gpu(false, 1u << 20, m, seed), bs_undisc);
        const Priced f = run_gpu(true, 1u << 20, m, seed);
        ok &= gate("fused", f, bs_undisc);
        // naive and fused draw identical Philox streams -> identical paths;
        // their Asian prices must agree to float-accumulation noise
        const Priced n = run_gpu(false, 1u << 20, m, seed);
        const double d = std::fabs(f.asi - n.asi);
        std::printf("  fused vs naive asian delta %.6f (%s)\n", d,
                    d < 1e-3 ? "OK" : "FAIL");
        ok &= d < 1e-3;
        std::printf(ok ? "self-check OK\n" : "self-check FAILED\n");
        return ok ? 0 : 1;
    }

    std::printf("gpu-mc-pricer -- %s, %d SMs, %d-bit bus\n", prop.name,
                prop.multiProcessorCount, prop.memoryBusWidth);
    std::printf("model: GBM S0=%.0f K=%.0f r=%.2f sigma=%.2f T=%.1fy, %d steps; "
                "european anchor BS=%.4f (undiscounted %.4f)\n\n",
                m.s0, m.k, m.r, m.sigma, m.t, m.steps, bs_call(m), bs_undisc);

    std::printf("| engine | paths | time | Mpaths/s | Gsteps/s | DRAM traffic | asian price +/- SE |\n");
    std::printf("|---|---|---|---|---|---|---|\n");
    const auto row = [&](const char* name, const Priced& p, double bytes) {
        std::printf("| %s | %.1fM | %.1f ms | %.1f | %.2f | %s | %.4f +/- %.4f |\n", name,
                    p.paths / 1e6, p.ms, p.paths / p.ms / 1e3,
                    p.paths * (double)m.steps / p.ms / 1e6,
                    bytes > 0 ? (std::to_string((int)(bytes / p.ms / 1e6)) + " GB/s").c_str()
                              : "-",
                    p.asi, p.asi_se);
    };

    const unsigned long long P1 = 1u << 20;         // 1M: every engine
    const Priced c = run_cpu(P1 >> 3, m, seed);      // cpu gets 128k (patience)
    row("cpu x1 thread", c, 0);
    const Priced n1 = run_gpu(false, P1, m, seed);
    row("gpu naive", n1, 2.0 * P1 * m.steps * sizeof(float));  // write + read
    const Priced f1 = run_gpu(true, P1, m, seed);
    row("gpu fused", f1, 0);
    // scale test: fused holds nothing in DRAM, so it simply keeps going —
    // the naive engine at this size would need 64 GB it doesn't have
    const Priced f2 = run_gpu(true, 1ull << 26, m, seed);
    row("gpu fused", f2, 0);

    const double cpu_mps = (c.paths / c.ms), fused_mps = (f2.paths / f2.ms);
    std::printf("\nspeedup, fused GPU vs one CPU thread: %.0fx\n", fused_mps / cpu_mps);
    std::printf("naive-vs-fused gap at 1M paths: %.1fx -- that is the price of a DRAM round-trip\n",
                n1.ms / f1.ms);
    return 0;
}
