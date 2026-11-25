//! Dense matrix, Cholesky, and LDL decomposition for QTIP.

use crate::QtipError;

/// Row-major dense `f64` matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    /// Number of rows.
    pub rows: usize,
    /// Number of columns.
    pub cols: usize,
    /// Row-major data buffer (`rows * cols`).
    pub data: Vec<f64>,
}

impl Matrix {
    /// Creates a zero-initialized `rows x cols` matrix.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Creates an `n x n` identity matrix.
    #[must_use]
    pub fn eye(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i, 1.0);
        }
        m
    }

    /// Returns element `(r, c)`.
    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    /// Sets element `(r, c)`.
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    /// Returns a mutable slice of row `r`.
    pub fn row_mut(&mut self, r: usize) -> &mut [f64] {
        let start = r * self.cols;
        &mut self.data[start..start + self.cols]
    }

    /// Returns the transpose of `self`.
    #[must_use]
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.set(c, r, self.get(r, c));
            }
        }
        out
    }

    /// Matrix multiplication `self @ rhs`.
    ///
    /// # Errors
    /// Returns [`QtipError::Dimension`] if `self.cols != rhs.rows`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self, QtipError> {
        if self.cols != rhs.rows {
            return Err(QtipError::Dimension(format!(
                "cannot multiply {}x{} by {}x{}",
                self.rows, self.cols, rhs.rows, rhs.cols
            )));
        }
        let mut out = Self::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.get(i, k);
                for j in 0..rhs.cols {
                    let cur = out.get(i, j);
                    out.set(i, j, cur + a * rhs.get(k, j));
                }
            }
        }
        Ok(out)
    }

    /// Computes unit-lower-triangular `L` and diagonal `D` such that `L * diag(D) * L^T = self`.
    ///
    /// # Errors
    /// Returns [`QtipError`] if not square or not positive-definite.
    pub fn ldl(&self) -> Result<(Self, Vec<f64>), QtipError> {
        if self.rows != self.cols {
            return Err(QtipError::Dimension(format!(
                "LDL requires square matrix, got {}x{}",
                self.rows, self.cols
            )));
        }
        let n = self.rows;
        let mut chol = Self::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let mut sum = self.get(i, j);
                for k in 0..j {
                    sum -= chol.get(i, k) * chol.get(j, k);
                }
                if i == j {
                    if sum <= 0.0 || !sum.is_finite() {
                        return Err(QtipError::NotPositiveDefinite {
                            index: i,
                            diag: sum,
                        });
                    }
                    chol.set(i, j, sum.sqrt());
                } else {
                    chol.set(i, j, sum / chol.get(j, j));
                }
            }
        }
        let mut l = Self::eye(n);
        let mut d = vec![0.0; n];
        for (j, d_slot) in d.iter_mut().enumerate() {
            let diag = chol.get(j, j);
            *d_slot = diag * diag;
            for i in (j + 1)..n {
                l.set(i, j, chol.get(i, j) / diag);
            }
        }
        Ok((l, d))
    }
}
