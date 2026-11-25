# qtip-rs

Pure-Rust port of [Cornell-RelaxML/qtip](https://github.com/Cornell-RelaxML/qtip) — extreme 2-bit LLM quantization via Trellis-Coded Quantization (QTIP), Randomized Hadamard Transform (RHT) incoherence, and bitshift/Viterbi decoding.

Zero Python or CUDA runtime required.

## Workspace Crates

| Crate | Purpose |
| :--- | :--- |
| `qtip-core` | `decode_1mad`, `decode_2mad`, `decode_3inst`, `BitshiftCodebook` with Viterbi DP encoder, FWHT/RHT, Cholesky/LDL, `trellis_ldlq`, and `TrellisQuantizedLinear` |
| `qtip-cli` | `qtip` CLI (`demo`, `decode-bench`) |

## Quickstart

```bash
cargo test --workspace
cargo run -p qtip-cli -- demo --rows 16 --cols 32
cargo run -p qtip-cli -- decode-bench
```
