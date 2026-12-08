//! The gated residual stream of a Qwen4 MoE model
//! ([`Behavior::gated_residual`](super::arch::Behavior)).
//!
//! The residual stream is `S` copies of the hidden state per token
//! (row-major `[S][D]`; it starts as `S` copies of the token embedding). Every
//! sub-block reads one mix of the copies through a *site* and writes its
//! output back into each copy with a weight of its own:
//!
//! 1. `xn_s = rms(x_s) * norm_s` for each stream (the mean over one stream's
//!    `D` values), flattened to `xn[S * D]`;
//! 2. `lo = silu(down . xn / S)` (`R` values, `R` the low rank) and
//!    `gate = up . lo` (`S * D` values);
//! 3. the block input `mixed[d] = (1 / S) * sum_s sigmoid(gate_s[d]) * xn_s[d]`;
//! 4. the write-back weights `w_s = 2 * sigmoid(inject_s . xn / S)`;
//! 5. after the block, `x_s += w_s * block_out`.
//!
//! The head's site has no `inject` rows: its `mixed` is the final hidden row,
//! the only output norm of the model. There is no `attn_norm`, `ffn_norm` or
//! `output_norm`; every norm gamma in the file is already `1 + w`.

use super::arch::Arch;
use super::meta_err;
use super::params::Keys;
use crate::error::CucaError;

/// The stream count and the rank of the sites' low-rank gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GatedSpec {
    /// Copies of the hidden state per token (`hyper_connection.count`).
    pub(crate) streams: usize,
    /// Rows of each site's `down` projection (`hyper_connection.low_rank`).
    pub(crate) rank: usize,
}

/// `hyper_connection.count` (2 to 8) and `hyper_connection.low_rank` (non-zero).
pub(crate) fn read_gated(k: &Keys<'_>, arch: Arch) -> Result<GatedSpec, CucaError> {
    let streams = k.usize("hyper_connection.count")?;
    if !(2..=8).contains(&streams) {
        return Err(meta_err(
            &format!("{}.hyper_connection.count", arch.name()),
            format!("{streams} streams are not supported (2 to 8)"),
        ));
    }
    let rank = k.usize("hyper_connection.low_rank")?;
    if rank == 0 {
        return Err(meta_err(
            &format!("{}.hyper_connection.low_rank", arch.name()),
            "must be non-zero",
        ));
    }
    Ok(GatedSpec { streams, rank })
}

#[cfg(test)]
mod tests {
    use super::super::params::md;
    use super::*;
    use crate::provider::local::gguf::Value;

    fn read(entries: &[(&str, Value)]) -> Result<GatedSpec, CucaError> {
        let m = md(entries);
        read_gated(&Keys::new(&m, "qwen4exp"), Arch::Qwen4Exp)
    }

    #[test]
    fn streams_and_rank_are_read_and_checked() {
        let spec = read(&[
            ("qwen4exp.hyper_connection.count", Value::U32(4)),
            ("qwen4exp.hyper_connection.low_rank", Value::U32(256)),
        ])
        .unwrap();
        assert_eq!(
            spec,
            GatedSpec {
                streams: 4,
                rank: 256
            }
        );
        for (count, rank, key) in [
            (1, 256, "hyper_connection.count"),
            (9, 256, "hyper_connection.count"),
            (4, 0, "hyper_connection.low_rank"),
        ] {
            let msg = read(&[
                ("qwen4exp.hyper_connection.count", Value::U32(count)),
                ("qwen4exp.hyper_connection.low_rank", Value::U32(rank)),
            ])
            .unwrap_err()
            .to_string();
            assert!(msg.contains(key), "{msg}");
        }
    }
}
