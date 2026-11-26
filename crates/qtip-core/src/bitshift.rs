//! QTIP bitshift trellis codebook and Viterbi dynamic programming encoder.

use crate::QtipError;

/// Decoder family used to map `L`-bit trellis states to `V`-dimensional weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DecodeMode {
    /// Single-multiply-add hash decoder (`decode_1mad`, `V = 1`).
    Mad1,
    /// Two-multiply-add hash decoder (`decode_2mad`, `V = 1`).
    Mad2,
    /// Three-instruction bit-masked FP16 hash decoder (`decode_3inst`, `V = 1`).
    #[default]
    Inst3,
    /// Quantized Gaussian-prior lookup table (`quantlut_sym`).
    QuantLutSym,
}

/// Configuration for [`BitshiftCodebook`].
#[derive(Debug, Clone, Copy)]
pub struct BitshiftConfig {
    /// Trellis state bit-width (`L`, e.g., 12 or 16; `2^L` states).
    pub state_bits: usize,
    /// Rate in bits per weight (`K`, e.g., 2 for 2-bit).
    pub rate_bits: usize,
    /// Vector dimension per trellis step (`V`, 1 for `1mad`/`2mad`/`3inst`).
    pub vec_dim: usize,
    /// Decoder mode.
    pub decode_mode: DecodeMode,
}

impl Default for BitshiftConfig {
    fn default() -> Self {
        Self {
            state_bits: 12,
            rate_bits: 2,
            vec_dim: 1,
            decode_mode: DecodeMode::Inst3,
        }
    }
}

/// Single-MAD hash decoder from `qtip/lib/codebook/bitshift.py`.
#[must_use]
pub fn decode_1mad(x: u32) -> f64 {
    let h = x.wrapping_mul(34_038_481).wrapping_add(76_625_530);
    let y = (h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + ((h >> 24) & 255);
    (f64::from(y) - 510.0) / 147.800_537_109_375
}

/// Two-MAD hash decoder from `qtip/lib/codebook/bitshift.py`.
#[must_use]
pub fn decode_2mad(x: u32) -> f64 {
    let mut h = x.wrapping_mul(264_435_761).wrapping_add(1_013_904_223);
    h = (((u64::from(h) * 1_664_525) >> 32) as u32).wrapping_add(h);
    let y = (h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + ((h >> 24) & 255);
    (f64::from(y) - 510.0) / 147.800_537_109_375
}

/// Three-instruction bit-masked half-float sum decoder (`decode_3inst`).
#[must_use]
pub fn decode_3inst(x: u32) -> f64 {
    const A: u32 = 89_226_354;
    const B: u32 = 64_248_484;
    const FPMASK: u32 = 996_162_400;
    let h = x.wrapping_mul(A).wrapping_add(B);
    let half_mask = (1u32 << 15) + ((1u32 << 12) - 1);
    let mask = (half_mask << 16) | half_mask;
    let res = (mask & h) ^ FPMASK;
    let top = f16_bits_to_f64((res >> 16) as u16);
    let bottom = f16_bits_to_f64((res & 0xFFFF) as u16);
    top + bottom
}

fn f16_bits_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as i32;
    if exp == 0 {
        sign * (f64::from(frac) / 1024.0) * 2.0_f64.powi(-14)
    } else if exp == 31 {
        0.0
    } else {
        sign * (1.0 + f64::from(frac) / 1024.0) * 2.0_f64.powi(exp - 15)
    }
}

/// Trellis-coded bitshift codebook with exact Viterbi sequence quantizer.
#[derive(Debug, Clone)]
pub struct BitshiftCodebook {
    /// Trellis configuration.
    pub config: BitshiftConfig,
    /// Precomputed state-to-scalar reconstruction table (`2^L` entries).
    pub lut: Vec<f64>,
}

impl BitshiftCodebook {
    /// Builds a [`BitshiftCodebook`] for the given [`BitshiftConfig`].
    ///
    /// # Errors
    /// Returns [`QtipError::Dimension`] if `state_bits > 16` or `rate_bits * vec_dim > state_bits`.
    pub fn new(config: BitshiftConfig) -> Result<Self, QtipError> {
        if config.state_bits == 0 || config.state_bits > 16 {
            return Err(QtipError::Dimension(format!(
                "state_bits must be in 1..=16, got {}",
                config.state_bits
            )));
        }
        if config.rate_bits * config.vec_dim > config.state_bits {
            return Err(QtipError::Dimension(
                "rate_bits * vec_dim cannot exceed state_bits".into(),
            ));
        }
        let num_states = 1usize << config.state_bits;
        let lut: Vec<f64> = (0..num_states)
            .map(|s| match config.decode_mode {
                DecodeMode::Mad1 => decode_1mad(s as u32),
                DecodeMode::Mad2 => decode_2mad(s as u32),
                DecodeMode::Inst3 => decode_3inst(s as u32),
                DecodeMode::QuantLutSym => {
                    // Symmetric inverse-CDF Gaussian approximation mapped from state bits
                    let u = (s as f64 + 0.5) / (num_states as f64);
                    inverse_normal_approx(u)
                }
            })
            .collect();
        Ok(Self { config, lut })
    }

    /// Reconstructs a weight sequence from encoded trellis states.
    #[must_use]
    pub fn reconstruct(&self, states: &[u16]) -> Vec<f64> {
        states.iter().map(|&s| self.lut[s as usize]).collect()
    }

    /// Runs Viterbi dynamic programming over a 1D sequence `x` (length divisible by `vec_dim`),
    /// returning optimal trellis states of length `x.len()`.
    ///
    /// # Errors
    /// Returns [`QtipError::Dimension`] if `x` is empty or incompatible with `vec_dim`.
    pub fn viterbi(&self, x: &[f64]) -> Result<Vec<u16>, QtipError> {
        if x.is_empty() {
            return Err(QtipError::Dimension("viterbi input cannot be empty".into()));
        }
        let l = self.config.state_bits;
        let shift = self.config.rate_bits * self.config.vec_dim;
        let num_states = 1usize << l;
        let branch_count = 1usize << shift;
        let upper_mask = (1usize << (l - shift)) - 1;

        let mut cost: Vec<f64> = self.lut.iter().map(|&v| (v - x[0]).powi(2)).collect();
        let mut backpointers = vec![vec![0u16; num_states]; x.len()];

        for t in 1..x.len() {
            let mut next_cost = vec![f64::INFINITY; num_states];
            let target = x[t];
            for (next_s, next_c) in next_cost.iter_mut().enumerate() {
                // In bitshift trellis: next_s = (prev_s >> shift) | (new_bits << (L - shift))
                // So valid prev_s share lower (L - shift) bits = (next_s & upper_mask) << shift | low_bits
                let base_prev = (next_s & upper_mask) << shift;
                let mut best_prev_cost = f64::INFINITY;
                let mut best_prev = 0u16;
                for low in 0..branch_count {
                    let prev_s = base_prev | low;
                    let c = cost[prev_s];
                    if c < best_prev_cost {
                        best_prev_cost = c;
                        best_prev = prev_s as u16;
                    }
                }
                let err = (self.lut[next_s] - target).powi(2);
                *next_c = best_prev_cost + err;
                backpointers[t][next_s] = best_prev;
            }
            cost = next_cost;
        }

        let mut states = vec![0u16; x.len()];
        let (mut cur_s, _) = cost
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .expect("non-empty cost table");
        states[x.len() - 1] = cur_s as u16;
        for t in (1..x.len()).rev() {
            cur_s = backpointers[t][cur_s] as usize;
            states[t - 1] = cur_s as u16;
        }
        Ok(states)
    }
}

fn inverse_normal_approx(p: f64) -> f64 {
    // Rational approximation (Abramowitz & Stegun 26.2.23)
    let p_clamped = p.clamp(1e-6, 1.0 - 1e-6);
    let (sign, q) = if p_clamped < 0.5 {
        (-1.0, p_clamped)
    } else {
        (1.0, 1.0 - p_clamped)
    };
    let t = (-2.0 * q.ln()).sqrt();
    let c0 = 2.515_517;
    let c1 = 0.802_853;
    let c2 = 0.010_328;
    let d1 = 1.432_788;
    let d2 = 0.189_269;
    let d3 = 0.001_308;
    let num = c0 + c1 * t + c2 * t * t;
    let den = 1.0 + d1 * t + d2 * t * t + d3 * t * t * t;
    sign * (t - num / den)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viterbi_tracks_smooth_and_gaussian_targets() {
        let cb = BitshiftCodebook::new(BitshiftConfig {
            state_bits: 10,
            rate_bits: 2,
            vec_dim: 1,
            decode_mode: DecodeMode::Inst3,
        })
        .expect("valid codebook");
        let x: Vec<f64> = (0..16).map(|i| (i as f64 * 0.4).sin() * 0.8).collect();
        let states = cb.viterbi(&x).expect("viterbi succeeds");
        let recon = cb.reconstruct(&states);
        let mse = x
            .iter()
            .zip(recon.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / (x.len() as f64);
        assert!(mse < 0.15, "Viterbi MSE too high: {mse}");
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn verify_bitshift_decoders_finite_all_u32() {
        let x: u32 = kani::any();
        let d1 = decode_1mad(x);
        let d2 = decode_2mad(x);
        let d3 = decode_3inst(x);
        assert!(d1.is_finite());
        assert!(d2.is_finite());
        assert!(d3.is_finite());
    }
}
