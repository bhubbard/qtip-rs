//! CLI for QTIP trellis-coded quantization and bitshift decode benchmarks.

use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand};
use qtip_core::{
    decode_1mad, decode_2mad, decode_3inst, trellis_ldlq, BitshiftCodebook, BitshiftConfig,
    DecodeMode, Matrix, QtipConfig,
};

#[derive(Parser)]
#[command(name = "qtip", about = "Pure-Rust QTIP trellis-coded quantization CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run a trellis LDLQ + Viterbi quantization demo.
    Demo {
        #[arg(long, default_value_t = 16)]
        rows: usize,
        #[arg(long, default_value_t = 32)]
        cols: usize,
    },
    /// Benchmark 1mad, 2mad, and 3inst bitshift decoders.
    DecodeBench {
        #[arg(long, default_value_t = 1_000_000)]
        iters: u32,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Demo { rows, cols } => {
            let cb = BitshiftCodebook::new(BitshiftConfig {
                state_bits: 10,
                rate_bits: 2,
                vec_dim: 1,
                decode_mode: DecodeMode::Inst3,
            })?;
            let mut w = Matrix::zeros(rows, cols);
            for (i, v) in w.data.iter_mut().enumerate() {
                *v = (i as f64 * 0.41).cos() * 0.2;
            }
            let h = Matrix::eye(cols);
            let t0 = Instant::now();
            let q = trellis_ldlq(&w, &h, &cb, QtipConfig::default())?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let w_hat = q.dequantize(&cb)?;
            let mse = w
                .data
                .iter()
                .zip(w_hat.data.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                / (w.data.len() as f64);
            println!(
                "QTIP trellis-quantized {rows}x{cols} in {elapsed_ms:.2} ms | RMSE={:.5}",
                mse.sqrt()
            );
        }
        Commands::DecodeBench { iters } => {
            let t1 = Instant::now();
            let mut acc = 0.0;
            for i in 0..iters {
                acc += decode_1mad(i);
                acc += decode_2mad(i);
                acc += decode_3inst(i);
            }
            std::hint::black_box(acc);
            println!(
                "Decoded {iters} x 3 bitshift weights in {:.2} ms",
                t1.elapsed().as_secs_f64() * 1000.0
            );
        }
    }
    Ok(())
}
