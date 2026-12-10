//! The hashed n-gram embedding of a Qwen4 MoE model
//! ([`Behavior::ngram_embd`](super::arch::Behavior), llama.cpp's "PLE").
//!
//! One recurrent layer adds, before its block, a term built from rows of the
//! table `per_layer_token_embd`. For each position the token and its
//! `ngram - 1` predecessors form a window `c[0..ngram]` (`c[s]` is the token
//! `s` positions back); a missing predecessor or one equal to
//! `ple.eos_token_id` makes it and every older one the EOS id (`c[0]` is never
//! replaced). For every order `m` in `2..=ngram` the window is hashed to
//! `mixed = c[0] * mult[0] ^ ... ^ c[m - 1] * mult[m - 1]` (wrapping `u64`)
//! and head `g` of the order reads row
//! `mixed % head_vocab_sizes[i] + head_offsets[i]`, `i = (m - 2) * heads + g`.
//! The `cols()` rows of a position, concatenated, project to a key (one per
//! residual stream) and a value; the gated value and a dilated causal
//! convolution over its normed copy (dilation `ngram`, kernel `kernel`, the
//! sequence's earlier rows in a recurrent history) are added to the stream.
//!
//! `NgramCell` keeps a sequence's convolution history with the lifecycle of
//! a delta-net cell (zero, snapshot, load, record, restore a prefix); its
//! snapshot is a `DeltaState` with only the convolution part.

use super::arch::Arch;
use super::csa::{u64_array, usize_array};
#[cfg(any(test, feature = "provider-local-qwen4"))]
use super::delta::DeltaState;
#[cfg(any(test, feature = "provider-local-qwen4"))]
use super::err;
use super::meta_err;
use super::params::{Keys, Metadata};
use crate::error::CucaError;

/// The n-gram embedding of the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NgramSpec {
    /// The layer that adds the term (`ple.layers`, 0-based).
    pub(crate) layer: usize,
    /// The longest n-gram (`ple.ngram_size`), also the convolution's dilation.
    pub(crate) ngram: usize,
    /// Hash heads per n-gram order (`ple.heads_per_ngram`).
    pub(crate) heads: usize,
    /// Width of one table row (`embedding_length_per_layer_input`).
    pub(crate) row_dim: usize,
    /// Taps of the convolution (`ple.conv_kernel`).
    pub(crate) kernel: usize,
    /// The token id that cuts the window (`ple.eos_token_id`).
    pub(crate) eos: u32,
    /// Hash multipliers, `ngram` of them.
    pub(crate) multipliers: Vec<u64>,
    /// Bucket count of every head, `cols()` of them.
    pub(crate) head_sizes: Vec<u64>,
    /// First table row of every head, `cols()` of them.
    pub(crate) head_offsets: Vec<u64>,
}

impl NgramSpec {
    /// Table rows per position.
    pub(crate) fn cols(&self) -> usize {
        (self.ngram - 1) * self.heads
    }

    /// Floats of the concatenated rows of one position.
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) fn width(&self) -> usize {
        self.cols() * self.row_dim
    }

    /// Rows of convolution input a sequence keeps: `(kernel - 1) * ngram`.
    #[cfg(any(test, feature = "provider-local-qwen4"))]
    pub(crate) fn history(&self) -> usize {
        (self.kernel - 1) * self.ngram
    }

    /// Rows the table must hold: the end of the furthest head range.
    pub(crate) fn rows_needed(&self) -> u64 {
        self.head_offsets
            .iter()
            .zip(&self.head_sizes)
            .map(|(o, s)| o + s)
            .max()
            .unwrap_or(0)
    }
}

/// `ple.*`: `None` when `ple.layers` is absent or empty. `recurrent` marks the
/// delta-net blocks.
pub(crate) fn read_ngram(
    md: &Metadata,
    arch: Arch,
    k: &Keys<'_>,
    n_layer: usize,
    recurrent: &[bool],
) -> Result<Option<NgramSpec>, CucaError> {
    let name = |key: &str| format!("{}.{key}", arch.name());
    let layers = usize_array(k, arch, "ple.layers")?.unwrap_or_default();
    let layer = match layers[..] {
        [] => return Ok(None),
        [l] => l,
        _ => {
            return Err(meta_err(
                &name("ple.layers"),
                format!(
                    "{} layers, only one n-gram layer is supported",
                    layers.len()
                ),
            ));
        }
    };
    if layer >= n_layer {
        return Err(meta_err(
            &name("ple.layers"),
            format!("layer {layer} is outside the {n_layer} layers"),
        ));
    }
    if !recurrent.get(layer).copied().unwrap_or(false) {
        return Err(meta_err(
            &name("ple.layers"),
            format!("PLE layer {layer} is not a recurrent layer"),
        ));
    }
    let ngram = k.usize("ple.ngram_size")?;
    if !(2..=super::engram::MAX_NGRAM).contains(&ngram) {
        return Err(meta_err(
            &name("ple.ngram_size"),
            format!("{ngram} is outside 2..={}", super::engram::MAX_NGRAM),
        ));
    }
    let at_least_one = |key: &str| -> Result<usize, CucaError> {
        match k.usize(key)? {
            0 => Err(meta_err(&name(key), "must be non-zero")),
            n => Ok(n),
        }
    };
    let heads = at_least_one("ple.heads_per_ngram")?;
    let kernel = at_least_one("ple.conv_kernel")?;
    let row_dim = at_least_one("embedding_length_per_layer_input")?;
    let eos = u32::try_from(k.usize("ple.eos_token_id")?)
        .map_err(|_| meta_err(&name("ple.eos_token_id"), "not a token id"))?;
    let cols = (ngram - 1) * heads;
    let array = |key: &str, at_least: usize| -> Result<Vec<u64>, CucaError> {
        let mut v = u64_array(md, &name(key))?.ok_or_else(|| meta_err(&name(key), "missing"))?;
        if v.len() < at_least {
            return Err(meta_err(
                &name(key),
                format!("{} values, at least {at_least} needed", v.len()),
            ));
        }
        v.truncate(at_least);
        Ok(v)
    };
    let multipliers = array("ple.layer_multipliers", ngram)?;
    let head_offsets = array("ple.head_offsets", cols)?;
    let head_sizes = array("ple.head_vocab_sizes", cols)?;
    if head_sizes.contains(&0) {
        return Err(meta_err(
            &name("ple.head_vocab_sizes"),
            "a bucket count of 0",
        ));
    }
    Ok(Some(NgramSpec {
        layer,
        ngram,
        heads,
        row_dim,
        kernel,
        eos,
        multipliers,
        head_sizes,
        head_offsets,
    }))
}

/// The `spec.cols()` table rows of each of `tokens` (one sequence) into
/// `out`: the windows end at each token and reach back into `history`, the
/// tokens before the first one (its last entries; fewer than `ngram - 1` is
/// the sequence start).
pub(crate) fn sequence_row_ids(spec: &NgramSpec, tokens: &[u32], history: &[u32], out: &mut [u64]) {
    let cols = spec.cols();
    let mut window = [0u32; super::engram::MAX_NGRAM];
    for (i, ids) in out.chunks_exact_mut(cols).enumerate().take(tokens.len()) {
        window[0] = tokens[i];
        let mut cut = false;
        for back in 1..spec.ngram {
            let token = if i >= back {
                Some(tokens[i - back])
            } else {
                history.len().checked_sub(back - i).map(|at| history[at])
            };
            cut = cut || token.is_none_or(|t| t == spec.eos);
            window[back] = if cut {
                spec.eos
            } else {
                token.unwrap_or(spec.eos)
            };
        }
        let mut mixed = 0u64;
        for order in 0..spec.ngram {
            mixed ^= u64::from(window[order]).wrapping_mul(spec.multipliers[order]);
            if order == 0 {
                continue;
            }
            for head in 0..spec.heads {
                let at = (order - 1) * spec.heads + head;
                ids[at] = mixed % spec.head_sizes[at] + spec.head_offsets[at];
            }
        }
    }
}

/// The convolution history of one sequence with a verify record: `history()`
/// rows of `width` floats, oldest first.
#[derive(Debug)]
#[cfg(any(test, feature = "provider-local-qwen4"))]
pub(crate) struct NgramCell {
    live: Vec<f32>,
    /// The history before the recorded call.
    pre: Vec<f32>,
    /// The rows of the recorded call.
    log: Vec<f32>,
    width: usize,
}

#[cfg(any(test, feature = "provider-local-qwen4"))]
impl NgramCell {
    /// The zero history of a sequence start; `width` is the stream width.
    pub(crate) fn new(spec: &NgramSpec, width: usize) -> Self {
        Self {
            live: vec![0.0; spec.history() * width],
            pre: Vec::new(),
            log: Vec::new(),
            width,
        }
    }

    /// Back to the sequence start.
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) fn reset(&mut self) {
        self.live.fill(0.0);
    }

    /// A copy of the live history (a prefix-store snapshot).
    pub(crate) fn snapshot(&self) -> DeltaState {
        DeltaState::from_conv(self.live.clone())
    }

    /// Make `state` (a [`NgramCell::snapshot`]) the live history.
    pub(crate) fn load(&mut self, state: &DeltaState) {
        self.live.clear();
        self.live.extend_from_slice(state.conv());
    }

    /// Floats of the live history.
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) fn len(&self) -> usize {
        self.live.len()
    }

    /// Record a call: the history before it; [`conv`] with `record` appends
    /// its rows.
    pub(crate) fn begin_record(&mut self) {
        self.pre.clear();
        self.pre.extend_from_slice(&self.live);
        self.log.clear();
    }

    /// The history after the first `n` rows of the recorded call.
    ///
    /// # Errors
    ///
    /// When the record holds fewer than `n` rows.
    pub(crate) fn restore_prefix(&mut self, n: usize) -> Result<(), CucaError> {
        let w = self.width;
        if n * w > self.log.len() {
            return Err(err(format!(
                "the n-gram record holds {} rows, {n} asked",
                self.log.len() / w.max(1)
            )));
        }
        let keep = self.live.len();
        let mut all = Vec::with_capacity(self.pre.len() + n * w);
        all.extend_from_slice(&self.pre);
        all.extend_from_slice(&self.log[..n * w]);
        self.live.clear();
        self.live.extend_from_slice(&all[all.len() - keep..]);
        Ok(())
    }
}

/// `out[p][c] = silu(sum_k weights[c][k] * row(p - (kernel - 1 - k) * ngram)[c])`
/// over the cell's history followed by `rows` (`t` rows of the cell's width,
/// taps summed in ascending `k`), then the cell keeps the last `history()`
/// rows; with `record` the rows are appended to the cell's log. `weights` is
/// `[width][kernel]`.
#[cfg(any(test, feature = "provider-local-qwen4"))]
pub(crate) fn conv(
    spec: &NgramSpec,
    weights: &[f32],
    cell: &mut NgramCell,
    rows: &[f32],
    record: bool,
    out: &mut [f32],
) {
    let w = cell.width;
    let hist = spec.history();
    let t = rows.len() / w;
    let mut padded = Vec::with_capacity((hist + t) * w);
    padded.extend_from_slice(&cell.live);
    padded.extend_from_slice(rows);
    for p in 0..t {
        let o = &mut out[p * w..(p + 1) * w];
        for (c, oc) in o.iter_mut().enumerate() {
            let taps = &weights[c * spec.kernel..(c + 1) * spec.kernel];
            let mut acc = 0.0f32;
            for (k, tap) in taps.iter().enumerate() {
                let back = (spec.kernel - 1 - k) * spec.ngram;
                acc += tap * padded[(hist + p - back) * w + c];
            }
            *oc = acc / (1.0 + (-acc).exp());
        }
    }
    cell.live.clear();
    cell.live.extend_from_slice(&padded[t * w..]);
    if record {
        cell.log.extend_from_slice(rows);
    }
}

#[cfg(test)]
mod tests {
    use super::super::params::md;
    use super::*;
    use crate::provider::local::gguf::Value;

    pub(crate) fn spec() -> NgramSpec {
        NgramSpec {
            layer: 1,
            ngram: 3,
            heads: 2,
            row_dim: 2,
            kernel: 2,
            eos: 1,
            multipliers: vec![3, 5, 7],
            head_sizes: vec![11, 13, 17, 19],
            head_offsets: vec![0, 11, 24, 41],
        }
    }

    fn u64s(v: &[u64]) -> Value {
        Value::Array(v.iter().map(|&x| Value::U64(x)).collect())
    }

    fn entries() -> Vec<(&'static str, Value)> {
        vec![
            ("qwen4exp.ple.layers", Value::Array(vec![Value::U32(1)])),
            ("qwen4exp.ple.ngram_size", Value::U32(3)),
            ("qwen4exp.ple.heads_per_ngram", Value::U32(2)),
            ("qwen4exp.ple.conv_kernel", Value::U32(2)),
            ("qwen4exp.ple.eos_token_id", Value::U32(1)),
            ("qwen4exp.embedding_length_per_layer_input", Value::U32(2)),
            ("qwen4exp.ple.layer_multipliers", u64s(&[3, 5, 7, 9])),
            ("qwen4exp.ple.head_offsets", u64s(&[0, 11, 24, 41])),
            ("qwen4exp.ple.head_vocab_sizes", u64s(&[11, 13, 17, 19])),
        ]
    }

    fn read(e: &[(&str, Value)], recurrent: &[bool]) -> Result<Option<NgramSpec>, CucaError> {
        let m = md(e);
        read_ngram(&m, Arch::Qwen4Exp, &Keys::new(&m, "qwen4exp"), 3, recurrent)
    }

    #[test]
    fn the_ngram_keys_are_read_and_checked() {
        let rec = [true, true, false];
        assert_eq!(read(&entries(), &rec).unwrap(), Some(spec()));
        assert_eq!(spec().rows_needed(), 60);
        assert_eq!(read(&[], &rec).unwrap(), None);
        let mut e = entries();
        e[0].1 = Value::Array(vec![Value::U32(2)]);
        assert!(
            read(&e, &rec)
                .unwrap_err()
                .to_string()
                .contains("not a recurrent layer")
        );
        e[0].1 = Value::Array(vec![Value::U32(0), Value::U32(1)]);
        assert!(read(&e, &rec).unwrap_err().to_string().contains("only one"));
        let mut e = entries();
        e[1].1 = Value::U32(1);
        assert!(
            read(&e, &rec)
                .unwrap_err()
                .to_string()
                .contains("ngram_size")
        );
        let mut e = entries();
        e[7].1 = u64s(&[0, 11, 24]);
        assert!(
            read(&e, &rec)
                .unwrap_err()
                .to_string()
                .contains("at least 4")
        );
        let mut e = entries();
        e[8].1 = u64s(&[11, 0, 17, 19]);
        assert!(
            read(&e, &rec)
                .unwrap_err()
                .to_string()
                .contains("bucket count")
        );
        let mut e = entries();
        e.remove(4);
        assert!(
            read(&e, &rec)
                .unwrap_err()
                .to_string()
                .contains("eos_token_id")
        );
    }

    fn expected(s: &NgramSpec, c: [u32; 3]) -> Vec<u64> {
        let m = |j: usize| u64::from(c[j]).wrapping_mul(s.multipliers[j]);
        let two = m(0) ^ m(1);
        let three = two ^ m(2);
        (0..4)
            .map(|i| {
                let mixed = if i < 2 { two } else { three };
                mixed % s.head_sizes[i] + s.head_offsets[i]
            })
            .collect()
    }

    #[test]
    fn windows_stop_at_the_start_and_at_eos() {
        let s = spec();
        let mut out = vec![0; 4 * 4];
        sequence_row_ids(&s, &[7, 1, 8, 9], &[], &mut out);
        assert_eq!(out[0..4], expected(&s, [7, 1, 1])[..]);
        // The token itself may be EOS.
        assert_eq!(out[4..8], expected(&s, [1, 7, 1])[..]);
        // EOS one back cuts everything older.
        assert_eq!(out[8..12], expected(&s, [8, 1, 1])[..]);
        assert_eq!(out[12..16], expected(&s, [9, 8, 1])[..]);
        // History continues a sequence exactly.
        let mut tail = vec![0; 2 * 4];
        sequence_row_ids(&s, &[8, 9], &[7, 1], &mut tail);
        assert_eq!(tail, out[8..]);
    }

    #[test]
    fn the_conv_continues_across_calls_and_restores_a_prefix() {
        let s = spec();
        let width = 2;
        let weights = [0.5, 2.0, -1.0, 0.25];
        let rows: Vec<f32> = (0..12).map(|i| i as f32 * 0.1).collect();
        let mut whole = NgramCell::new(&s, width);
        let mut all = vec![0.0; 12];
        conv(&s, &weights, &mut whole, &rows, false, &mut all);
        // Direct definition at row 4, channel 1: taps at rows 1 and 4.
        let raw = weights[2] * rows[3] + weights[3] * rows[2 * 4 + 1];
        assert!((all[2 * 4 + 1] - raw / (1.0 + (-raw).exp())).abs() < 1e-6);
        let mut cell = NgramCell::new(&s, width);
        let mut part = vec![0.0; 12];
        conv(&s, &weights, &mut cell, &rows[..4], false, &mut part[..4]);
        cell.begin_record();
        let snap = cell.snapshot();
        conv(&s, &weights, &mut cell, &rows[4..], true, &mut part[4..]);
        assert_eq!(part, all);
        assert_eq!(cell.snapshot().conv(), whole.snapshot().conv());
        cell.restore_prefix(2).unwrap();
        let mut again = NgramCell::new(&s, width);
        again.load(&snap);
        conv(&s, &weights, &mut again, &rows[4..8], false, &mut [0.0; 4]);
        assert_eq!(cell.snapshot().conv(), again.snapshot().conv());
        assert!(cell.restore_prefix(5).is_err());
    }
}
