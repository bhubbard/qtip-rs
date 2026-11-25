//! Fast Walsh-Hadamard Transform (FWHT) and Randomized Hadamard Transform (RHT).

use crate::{Matrix, QtipError};

/// Direction of a Randomized Hadamard Transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RhtDirection {
    /// Forward incoherence transform.
    Forward,
    /// Inverse transform back to weight space.
    Inverse,
}

/// Applies an in-place unitary FWHT (`H_n / sqrt(n)`) to a power-of-two slice.
///
/// # Errors
/// Returns [`QtipError::Dimension`] if `buf.len()` is not a power of two.
pub fn fwht_unitary_inplace(buf: &mut [f64]) -> Result<(), QtipError> {
    let n = buf.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(QtipError::Dimension(format!(
            "FWHT length must be a power of two, got {n}"
        )));
    }
    let mut h = 1;
    while h < n {
        for chunk in buf.chunks_exact_mut(h * 2) {
            let (left, right) = chunk.split_at_mut(h);
            for i in 0..h {
                let x = left[i];
                let y = right[i];
                left[i] = x + y;
                right[i] = x - y;
            }
        }
        h *= 2;
    }
    let scale = 1.0 / (n as f64).sqrt();
    for v in buf {
        *v *= scale;
    }
    Ok(())
}

/// Generates a deterministic Rademacher sign vector (`+1.0` or `-1.0`).
#[must_use]
pub fn rademacher_signs(len: usize, seed: u64) -> Vec<f64> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if state & 1 == 0 {
                1.0
            } else {
                -1.0
            }
        })
        .collect()
}

/// Applies RHT to symmetric Hessian `H`.
///
/// # Errors
/// Returns [`QtipError::Dimension`] on shape mismatch.
pub fn rht_hessian(h: &Matrix, su: &[f64]) -> Result<Matrix, QtipError> {
    if h.rows != h.cols || h.rows != su.len() {
        return Err(QtipError::Dimension(
            "rht_hessian dimension mismatch".into(),
        ));
    }
    let mut out = h.clone();
    for r in 0..out.rows {
        let row = out.row_mut(r);
        for (c, v) in row.iter_mut().enumerate() {
            *v *= su[c];
        }
        fwht_unitary_inplace(row)?;
    }
    let mut trans = out.transpose();
    for r in 0..trans.rows {
        let row = trans.row_mut(r);
        for (c, v) in row.iter_mut().enumerate() {
            *v *= su[c];
        }
        fwht_unitary_inplace(row)?;
    }
    Ok(trans.transpose())
}

/// Applies RHT to weight matrix `W`.
///
/// # Errors
/// Returns [`QtipError::Dimension`] on shape mismatch.
pub fn rht_weight(
    w: &Matrix,
    su: &[f64],
    sv: &[f64],
    direction: RhtDirection,
) -> Result<Matrix, QtipError> {
    if w.cols != su.len() || w.rows != sv.len() {
        return Err(QtipError::Dimension("rht_weight dimension mismatch".into()));
    }
    match direction {
        RhtDirection::Forward => {
            let mut out = w.clone();
            for r in 0..out.rows {
                let row = out.row_mut(r);
                for (c, v) in row.iter_mut().enumerate() {
                    *v *= su[c];
                }
                fwht_unitary_inplace(row)?;
            }
            let mut trans = out.transpose();
            for r in 0..trans.rows {
                let row = trans.row_mut(r);
                for (c, v) in row.iter_mut().enumerate() {
                    *v *= sv[c];
                }
                fwht_unitary_inplace(row)?;
            }
            Ok(trans.transpose())
        }
        RhtDirection::Inverse => {
            let mut out = w.clone();
            for r in 0..out.rows {
                let row = out.row_mut(r);
                fwht_unitary_inplace(row)?;
                for (c, v) in row.iter_mut().enumerate() {
                    *v *= su[c];
                }
            }
            let mut trans = out.transpose();
            for r in 0..trans.rows {
                let row = trans.row_mut(r);
                fwht_unitary_inplace(row)?;
                for (c, v) in row.iter_mut().enumerate() {
                    *v *= sv[c];
                }
            }
            Ok(trans.transpose())
        }
    }
}
