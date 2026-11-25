//! Error types for `qtip-core`.

use thiserror::Error;

/// Errors returned by QTIP trellis coding, Hadamard transforms, and LDLQ.
#[derive(Debug, Error)]
pub enum QtipError {
    /// Incompatible tensor/matrix dimensions or invalid trellis parameters.
    #[error("dimension or parameter error: {0}")]
    Dimension(String),

    /// Non-positive-definite Hessian encountered during Cholesky factorization.
    #[error("non-positive-definite Hessian at pivot {index} (diag={diag})")]
    NotPositiveDefinite {
        /// Diagonal pivot index.
        index: usize,
        /// Pivot value.
        diag: f64,
    },
}
