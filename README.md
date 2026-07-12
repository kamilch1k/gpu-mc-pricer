# gpu-mc-pricer

A GPU prices a path-dependent option **2,775× faster than a CPU thread**. The
interesting part is *what limits it* — and it isn't flops.

Three engines walk the same 252-step GBM paths with the same counter-based RNG
and price the same two contracts per walk. Measured on an RTX 4080 Laptop
(58 SMs, 192-bit bus, ~432 GB/s peak DRAM):

| engine | paths | time | Mpaths/s | Gsteps/s | DRAM traffic | asian price ± SE |
|---|---|---|---|---|---|---|
| cpu ×1 thread | 0.1M | 456.8 ms | 0.3 | 0.07 | — | 6.0745 ± 0.0233 |
| gpu naive | 1.0M | 23.8 ms | 44.1 | 11.1 | 88 GB/s | 6.0708 ± 0.0082 |
| gpu fused | 1.0M | 1.3 ms | 777.5 | 195.9 | — | 6.0708 ± 0.0082 |
| gpu fused | 67.1M | 84.3 ms | 796.2 | 200.7 | — | 6.0785 ± 0.0010 |

67 million full paths — the arithmetic-Asian price pinned to ±$0.001 — in 84 ms.

## What it prices

- **European call** — Black–Scholes closed form exists, so it is the
  *correctness anchor*: every engine must land within 4σ of the analytic value
  or the build's self-test fails.
- **Arithmetic-average Asian call** — no closed form; the running average makes
  every step of the path matter. This is the contract Monte Carlo exists for.

Model: GBM, S₀=100, K=100, r=5%, σ=20%, T=1y, 252 daily steps. Toy parameters,
real methodology.

## The three engines

**`cpu`** — one host thread walking paths with the same code the GPU runs
(literally: `walk_path()` is a single `__host__ __device__` function). The
honest per-core unit; multiply by your core count for a fair CPU estimate.

**`naive`** — one GPU thread per path, but every path is **materialized in
DRAM** and read back by a second kernel. This is the shape most numpy/CuPy
ports have (`paths = cumprod(...); payoff(paths)`), and it loses 17.6× to the
fused engine for two stacked reasons:

1. it moves **2.1 GB that never needed to exist** (write 1M×252 floats, read
   them back), and
2. it moves them **badly**: the path-major layout means thread *p* writes
   stride-252 apart, so a warp's 32 stores touch 32 different cache lines —
   uncoalesced traffic runs at 88 GB/s against a ~432 GB/s ceiling.

Even with a perfectly coalesced (step-major) layout, the 2.1 GB round-trip has
a ~5 ms bandwidth floor — still ~4× slower than not doing it at all.

**`fused`** — one thread walks one path **entirely in registers**: RNG
generated in-kernel, running average accumulated in-place, one block-reduced
`atomicAdd` per block at the end. Zero per-path DRAM traffic, and throughput
holds flat from 1M to 67M paths (777 → 796 Mpaths/s) because there is nothing
to run out of except arithmetic.

## So what *is* the limit?

Count what one step actually issues: one `expf` plus (amortized over the 4
normals per Philox call) a quarter of a `logf`/`sqrtf` and half a
`sinf`/`cosf` — call it **≈2 special-function (MUFU) ops per step**. At the
measured 200 Gsteps/s that is ≈400 G MUFU ops/s, against an Ada ceiling of
roughly 4 MUFU/SM/clk × 58 SMs × ~2.2 GHz ≈ **510 G/s — the fused kernel runs
at ~78% of the special-function unit's peak**.

Not memory-bound. Not FMA-bound. **SFU-bound** — the roofline that binds is
the one for the ops you actually issue. (Sibling experiment from the other
side of the roofline: [membound](https://github.com/kamilch1k/membound), where
the same GPU's kernels are pinned to the DRAM ceiling instead.)

## Correctness by construction

- **Philox4x32-10** (Salmon et al. 2011), counter-based: the random stream
  depends only on `(path, step, seed)`, so *every engine draws identical
  numbers for identical paths*. The self-check exploits this: naive-vs-fused
  Asian prices agree to `0.000000` — same paths, different plumbing.
- **Statistical gates, not eyeballs**: each engine's European price must sit
  within 4σ of Black–Scholes (false-alarm odds ≈ 1e-4). `ctest` runs it;
  `pricer --check` exits non-zero on failure.
- Floats walk the paths, doubles accumulate the sums — the gate is the proof
  that this precision split is adequate for these contracts.

## Build

```
# Windows (VS 2022 + CUDA toolkit installed):
powershell -ExecutionPolicy Bypass -File build.ps1

# anywhere:
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build && build/pricer --check   # self-test
build/pricer                                   # benchmark table
```

Default `CMAKE_CUDA_ARCHITECTURES=89` (Ada) — pass your own for other cards.

MIT. Toy contracts, no market data, nothing here is financial advice — the
finance is the excuse, the roofline is the point.
