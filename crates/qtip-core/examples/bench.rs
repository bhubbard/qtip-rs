//! Release benchmark for `qtip-core` bitshift decoders, Viterbi trellis search, and LDLQ.

use std::hint::black_box;
use std::time::Instant;

use qtip_core::{
    decode_1mad, decode_2mad, decode_3inst, trellis_ldlq, BitshiftCodebook, BitshiftConfig,
    DecodeMode, Matrix, QtipConfig,
};

fn bench<F: FnMut()>(name: &str, warmup: usize, iters: usize, mut f: F) {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{name}: median={:.4} ms (min={:.4} ms)",
        times[times.len() / 2],
        times[0]
    );
}

fn main() {
    bench("decode_3inst(1M weights)", 3, 15, || {
        let mut acc = 0.0;
        for i in 0..1_000_000u32 {
            acc += decode_3inst(black_box(i));
        }
        black_box(acc);
    });
    bench("decode_1mad+2mad(1M weights)", 3, 15, || {
        let mut acc = 0.0;
        for i in 0..1_000_000u32 {
            acc += decode_1mad(black_box(i)) + decode_2mad(black_box(i));
        }
        black_box(acc);
    });

    let cb = BitshiftCodebook::new(BitshiftConfig {
        state_bits: 10,
        rate_bits: 2,
        vec_dim: 1,
        decode_mode: DecodeMode::Inst3,
    })
    .expect("cb");
    let seq: Vec<f64> = (0..16).map(|i| (i as f64 * 0.4).sin()).collect();
    bench("viterbi(len=16, L=10)", 3, 15, || {
        let _ = black_box(cb.viterbi(black_box(&seq)));
    });

    let mut w = Matrix::zeros(16, 32);
    for (i, v) in w.data.iter_mut().enumerate() {
        *v = (i as f64 * 0.53).sin() * 0.25;
    }
    let h = Matrix::eye(32);
    bench("trellis_ldlq(16x32)", 1, 5, || {
        let _ = black_box(trellis_ldlq(&w, &h, &cb, QtipConfig::default()));
    });
}
