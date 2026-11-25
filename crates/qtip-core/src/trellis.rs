//! QTIP trellis-aware LDLQ quantization and `TrellisQuantizedLinear`.

use crate::bitshift::BitshiftCodebook;
use crate::hadamard::{rademacher_signs, rht_hessian, rht_weight, RhtDirection};
use crate::{Matrix, QtipError};

/// Configuration for QTIP trellis LDLQ quantization.
#[derive(Debug, Clone, Copy)]
pub struct QtipConfig {
    /// Hessian diagonal regularization factor.
    pub sigma_reg: f64,
    /// Trellis tile size (`td_x * td_y`, typically 16 * 16 = 256).
    pub trellis_len: usize,
    /// Deterministic PRNG seed for RHT signs.
    pub seed: u64,
}

impl Default for QtipConfig {
    fn default() -> Self {
        Self {
            sigma_reg: 1e-2,
            trellis_len: 16,
            seed: 2026,
        }
    }
}

/// Trellis-quantized linear layer (`out_features x in_features`).
#[derive(Debug, Clone)]
pub struct TrellisQuantizedLinear {
    /// Output dimension (`m`).
    pub out_features: usize,
    /// Input dimension (`n`).
    pub in_features: usize,
    /// Encoded trellis states (`m * n`).
    pub states: Vec<u16>,
    /// Rademacher signs `SU` (length `n`).
    pub su: Vec<f64>,
    /// Rademacher signs `SV` (length `m`).
    pub sv: Vec<f64>,
    /// Global RMS scale factor.
    pub scale: f64,
}

impl TrellisQuantizedLinear {
    /// Dequantizes the trellis states back into a float matrix via inverse RHT.
    ///
    /// # Errors
    /// Returns [`QtipError`] if dimensions are invalid.
    pub fn dequantize(&self, codebook: &BitshiftCodebook) -> Result<Matrix, QtipError> {
        let mut rot_w = Matrix::zeros(self.out_features, self.in_features);
        let decoded = codebook.reconstruct(&self.states);
        for (dst, src) in rot_w.data.iter_mut().zip(decoded.iter()) {
            *dst = *src * self.scale;
        }
        rht_weight(&rot_w, &self.su, &self.sv, RhtDirection::Inverse)
    }

    /// Computes `y = x @ W^T`.
    ///
    /// # Errors
    /// Returns [`QtipError::Dimension`] if `x.cols != self.in_features`.
    pub fn forward(&self, x: &Matrix, codebook: &BitshiftCodebook) -> Result<Matrix, QtipError> {
        let w = self.dequantize(codebook)?;
        x.matmul(&w.transpose())
    }
}

/// Quantizes `W` (`m x n`) using RHT incoherence + Hessian-aware LDLQ + Viterbi
/// trellis quantization.
///
/// # Errors
/// Returns [`QtipError`] if `m` or `n` are not powers of two or `n` is not
/// divisible by `config.trellis_len`.
pub fn trellis_ldlq(
    w: &Matrix,
    hessian: &Matrix,
    codebook: &BitshiftCodebook,
    config: QtipConfig,
) -> Result<TrellisQuantizedLinear, QtipError> {
    if !w.rows.is_power_of_two() || !w.cols.is_power_of_two() {
        return Err(QtipError::Dimension(format!(
            "trellis_ldlq requires power-of-two dimensions, got {}x{}",
            w.rows, w.cols
        )));
    }
    if config.trellis_len == 0 || !w.cols.is_multiple_of(config.trellis_len) {
        return Err(QtipError::Dimension(format!(
            "in_features ({}) must be divisible by trellis_len ({})",
            w.cols, config.trellis_len
        )));
    }

    let m = w.rows;
    let n = w.cols;
    let su = rademacher_signs(n, config.seed);
    let sv = rademacher_signs(m, config.seed.wrapping_add(1));

    let mut h_reg = hessian.clone();
    let mean_diag = (0..n).map(|i| h_reg.get(i, i)).sum::<f64>() / (n as f64);
    let reg = mean_diag.max(1e-6) * config.sigma_reg;
    for i in 0..n {
        h_reg.set(i, i, h_reg.get(i, i) + reg);
    }

    let hr = rht_hessian(&h_reg, &su)?;
    let wr = rht_weight(w, &su, &sv, RhtDirection::Forward)?;

    let rms = (wr.data.iter().map(|v| v * v).sum::<f64>() / (wr.data.len() as f64)).sqrt();
    let scale = rms.max(1e-8);

    let (l, _d) = hr.ldl()?;
    let mut hat_wr = Matrix::zeros(m, n);
    let mut states = vec![0u16; m * n];
    let num_blocks = n / config.trellis_len;

    for b in (0..num_blocks).rev() {
        let c0 = b * config.trellis_len;
        for r in 0..m {
            let mut target = vec![0.0; config.trellis_len];
            for (k, slot) in target.iter_mut().enumerate() {
                let col = c0 + k;
                let mut feedback = 0.0;
                for j in (col + 1)..n {
                    feedback += l.get(j, col) * (wr.get(r, j) - hat_wr.get(r, j));
                }
                *slot = (wr.get(r, col) + feedback) / scale;
            }
            let block_states = codebook.viterbi(&target)?;
            let decoded = codebook.reconstruct(&block_states);
            for k in 0..config.trellis_len {
                states[r * n + c0 + k] = block_states[k];
                hat_wr.set(r, c0 + k, decoded[k] * scale);
            }
        }
    }

    Ok(TrellisQuantizedLinear {
        out_features: m,
        in_features: n,
        states,
        su,
        sv,
        scale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitshift::{BitshiftConfig, DecodeMode};

    #[test]
    fn trellis_ldlq_reconstructs_accurately() {
        let cb = BitshiftCodebook::new(BitshiftConfig {
            state_bits: 10,
            rate_bits: 2,
            vec_dim: 1,
            decode_mode: DecodeMode::Inst3,
        })
        .expect("codebook");
        let mut w = Matrix::zeros(8, 16);
        for (i, v) in w.data.iter_mut().enumerate() {
            *v = (i as f64 * 0.53).sin() * 0.25;
        }
        let h = Matrix::eye(16);
        let q = trellis_ldlq(&w, &h, &cb, QtipConfig::default()).expect("trellis_ldlq");
        let w_hat = q.dequantize(&cb).expect("dequantize");
        let mse = w
            .data
            .iter()
            .zip(w_hat.data.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / (w.data.len() as f64);
        assert!(mse.sqrt() < 0.12, "RMSE too high: {}", mse.sqrt());
    }
}
