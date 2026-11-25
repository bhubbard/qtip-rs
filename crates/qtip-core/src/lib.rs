//! Pure-Rust port of Cornell RelaxML's QTIP trellis-coded LLM quantization.
//!
//! Implements bitshift trellis codebooks (`1mad`, `2mad`, `3inst`, `lut`,
//! `quantlut`), Viterbi dynamic programming encoding, Randomized Hadamard
//! Transform (RHT) incoherence processing, and trellis-aware LDLQ.

pub mod bitshift;
pub mod error;
pub mod hadamard;
pub mod linalg;
pub mod trellis;

pub use bitshift::{
    decode_1mad, decode_2mad, decode_3inst, BitshiftCodebook, BitshiftConfig, DecodeMode,
};
pub use error::QtipError;
pub use linalg::Matrix;
pub use trellis::{trellis_ldlq, QtipConfig, TrellisQuantizedLinear};
