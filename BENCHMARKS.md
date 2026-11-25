# Benchmarks & Coverage

Measured on **Apple M3 Pro** (`arm64`, 11 cores, 18 GiB RAM, macOS) with `rustc 1.100.0` (`--release`) vs. `Python 3.15.2` (same host) and upstream `Cornell-RelaxML/qtip`.

## 1. Code Coverage (`cargo llvm-cov --workspace --summary-only`)

| File | Region Coverage | Function Coverage | Line Coverage |
| :--- | ---: | ---: | ---: |
| `qtip-core/src/hadamard.rs` | 91.26% | 100.00% | 92.31% |
| `qtip-core/src/trellis.rs` | 90.23% | 87.50% | 88.12% |
| `qtip-core/src/linalg.rs` | 75.86% | 87.50% | 69.23% |
| `qtip-core/src/bitshift.rs` | 65.91% | 75.00% | 65.49% |
| **Workspace Total** *(incl. CLI)* | **72.70%** | **79.49%** | **71.11%** |

## 2. Footprint, Startup & Microbenchmarks

| Metric / Operation | `qtip-rs` (Rust) | Upstream `qtip` (Python / PyTorch / CUDA) | Comparison |
| :--- | ---: | ---: | :--- |
| **Standalone Binary Size** | **1.01 MiB** | PyTorch + `qtip-kernels` CUDA extension | Zero Python/CUDA runtime |
| **Cold Startup (5-run median)** | **5.20 ms** | **23.61 ms** (`python3 -c ""` bare stdlib) | **4.54× faster** cold start |
| `decode_3inst` throughput | **9.3916 ms / 1M weights** | **11.6975 ms / 100k** (Python loop) | **12.5× faster** per weight |
| `decode_1mad + 2mad` | **6.3555 ms / 1M weights** | — | ~157M weights/sec |
| `viterbi(len=16, L=10)` | **0.0522 ms** | Requires `torch.compile` | Native DP search |
| `trellis_ldlq(16x32)` | **2.7506 ms** | Requires PyTorch + CUDA | Pure-Rust trellis LDLQ |

Reproduce locally:
```bash
cargo run --release -p qtip-core --example bench
cargo llvm-cov --workspace --summary-only
```
