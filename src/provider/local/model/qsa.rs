//! Block-sparse attention with a pooled-key indexer (QSA, Qwen4 MoE's full
//! attention layers, [`Behavior::sparse_attention`](super::arch::Behavior)).
//!
//! The positions of a sequence fall into groups of `ratio` (group `g` is
//! positions `[ratio * g, ratio * g + ratio)`). Every position caches a raw
//! indexer key (`indexer.k_proj . h`, no norm, no rotation). When the last
//! member of a group is written, the group's pooled key is the mean of its
//! members' raw keys, normed by `indexer.k_norm` and rotated at the first
//! member's position. A query at rank `r` sees the `(r + 1) / ratio` complete
//! groups ending at or before it, scores each with
//! `sum_h relu(iq_h . pooled) / sqrt(dim)` (its indexer query heads normed and
//! rotated at its own position) and attends to every position of the
//! `blocks = top_k / ratio` best groups plus the tail of its own incomplete
//! group, itself included. While a query sees at most `blocks` groups that is
//! every position before it: dense causal attention.
//!
//! The cache holds per position one row of `2 * dim` floats,
//! `[raw key | pooled key]`; the pooled half of position `p` is written when
//! `(p + 1) % ratio == 0` and holds the pooled key of group `p / ratio`. The
//! ratio divides the 16-position cache block, so a block depends on its token
//! prefix alone.
//!
//! The arithmetic here is per row and in `f32` with a fixed summation order,
//! so a selection never depends on the batch, the chunking or the engine that
//! asks for it.

use super::arch::Arch;
#[cfg(any(test, feature = "provider-local-qwen4"))]
use super::cpu::rowops::dot;
use super::csa::usize_array;
use super::meta_err;
use super::params::Keys;
use crate::error::CucaError;

/// The sparse-attention geometry of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QsaSpec {
    /// Positions per group (`attention.compress_ratios`).
    pub(crate) ratio: usize,
    /// Indexer query heads (`attention.indexer.head_count`).
    pub(crate) heads: usize,
    /// Width of an indexer key and of each query head
    /// (`attention.indexer.key_length`).
    pub(crate) dim: usize,
    /// Groups a query attends to besides its tail
    /// (`attention.indexer.top_k / ratio`).
    pub(crate) blocks: usize,
}

impl QsaSpec {
    /// Floats of one cached position: the raw key and the pooled key.
    pub(crate) fn row_width(&self) -> usize {
        2 * self.dim
    }

    /// Complete groups a query at `rank` sees.
    #[cfg(any(test, feature = "provider-local-qwen4"))]
    pub(crate) fn visible(&self, rank: usize) -> usize {
        (rank + 1) / self.ratio
    }

    /// Whether a query at `rank` attends to every position before it.
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) fn dense(&self, rank: usize) -> bool {
        self.visible(rank) <= self.blocks
    }
}

/// The sparse-attention spec of every block of the file (`n_block` of
/// them): `None` where the ratio is 0 or the file has no
/// `attention.compress_ratios`. `recurrent` marks the delta-net blocks and
/// `rope_dims` is the rotary width the indexer keys must hold.
pub(crate) fn read_qsa(
    k: &Keys<'_>,
    arch: Arch,
    n_block: usize,
    recurrent: &[bool],
    rope_dims: usize,
) -> Result<Vec<Option<QsaSpec>>, CucaError> {
    let name = |key: &str| format!("{}.{key}", arch.name());
    let Some(ratios) = usize_array(k, arch, "attention.compress_ratios")? else {
        return Ok(vec![None; n_block]);
    };
    if ratios.len() != n_block {
        return Err(meta_err(
            &name("attention.compress_ratios"),
            format!("expected {n_block} entries, found {}", ratios.len()),
        ));
    }
    let mut ratio = 0;
    for (il, &r) in ratios.iter().enumerate().filter(|(_, r)| **r != 0) {
        if ![2, 4, 8, 16].contains(&r) {
            return Err(meta_err(
                &name("attention.compress_ratios"),
                format!(
                    "a compress ratio of {r} is not supported (2, 4, 8 or 16: it must divide the 16-position cache block)"
                ),
            ));
        }
        if ratio != 0 && r != ratio {
            return Err(meta_err(
                &name("attention.compress_ratios"),
                format!("the sparse layers must share one ratio, found {ratio} and {r}"),
            ));
        }
        if recurrent.get(il).copied().unwrap_or(false) {
            return Err(meta_err(
                &name("attention.compress_ratios"),
                format!("block {il} is a recurrent layer and cannot attend sparsely"),
            ));
        }
        ratio = r;
    }
    if ratio == 0 {
        return Ok(vec![None; n_block]);
    }
    let nonzero = |key: &str| -> Result<usize, CucaError> {
        match k.usize(key)? {
            0 => Err(meta_err(&name(key), "must be non-zero")),
            n => Ok(n),
        }
    };
    let heads = nonzero("attention.indexer.head_count")?;
    let dim = nonzero("attention.indexer.key_length")?;
    let top_k = nonzero("attention.indexer.top_k")?;
    if !top_k.is_multiple_of(ratio) {
        return Err(meta_err(
            &name("attention.indexer.top_k"),
            format!("{top_k} is not a multiple of the compress ratio {ratio}"),
        ));
    }
    if dim < rope_dims {
        return Err(meta_err(
            &name("attention.indexer.key_length"),
            format!("{dim} is below the {rope_dims} rotary dimensions"),
        ));
    }
    let spec = QsaSpec {
        ratio,
        heads,
        dim,
        blocks: top_k / ratio,
    };
    Ok(ratios.iter().map(|&r| (r != 0).then_some(spec)).collect())
}

/// The score of one group for one query: `(sum over heads h of
/// max(0, iq_h . key)) / sqrt(dim)`, heads in ascending order.
#[cfg(any(test, feature = "provider-local-qwen4"))]
pub(crate) fn score(spec: &QsaSpec, iq: &[f32], key: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for head in iq.chunks_exact(spec.dim).take(spec.heads) {
        sum += dot(head, key).max(0.0);
    }
    sum * (spec.dim as f32).sqrt().recip()
}

/// In place `rms(v) * norm` of one vector.
#[cfg(any(test, feature = "provider-local-qwen4"))]
pub(crate) fn norm_row(v: &mut [f32], norm: &[f32], eps: f32) {
    let inv = ((dot(v, v) / v.len() as f32) + eps).sqrt().recip();
    for (x, w) in v.iter_mut().zip(norm) {
        *x = *x * inv * w;
    }
}

/// The pooled key of one group: the mean of the `ratio` member rows of
/// `members` (`ratio * dim` floats, ascending rank, summed in that order and
/// multiplied by `1 / ratio`), then `rms * norm`. The caller rotates it.
#[cfg(any(test, feature = "provider-local-qwen4"))]
pub(crate) fn pool(spec: &QsaSpec, members: &[f32], norm: &[f32], eps: f32, out: &mut [f32]) {
    out.fill(0.0);
    for row in members.chunks_exact(spec.dim).take(spec.ratio) {
        for (o, x) in out.iter_mut().zip(row) {
            *o += x;
        }
    }
    let inv = (spec.ratio as f32).recip();
    for o in out.iter_mut() {
        *o *= inv;
    }
    norm_row(out, norm, eps);
}

/// NEOX rotation of the first `2 * cos.len()` values of `v`: the pair
/// `(v[i], v[i + half])` becomes `(a cos - b sin, a sin + b cos)`.
#[cfg(any(test, feature = "provider-local-qwen4"))]
pub(crate) fn rotate(v: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for i in 0..half {
        let (a, b) = (v[i], v[i + half]);
        v[i] = a * cos[i] - b * sin[i];
        v[i + half] = a * sin[i] + b * cos[i];
    }
}

/// The rank runs `[lo, hi)` the query at `rank` attends to, ascending,
/// disjoint, adjacent runs merged, into `out` (cleared first). `scores` holds
/// the score of every visible group (`spec.visible(rank)` of them). While the
/// query is dense the single run is `(0, rank + 1)`; past that it is every
/// member of the `blocks` best groups (score descending, ties to the lower
/// group) plus the tail `[ratio * visible, rank + 1)`.
#[cfg(any(test, feature = "provider-local-qwen4"))]
pub(crate) fn runs(spec: &QsaSpec, rank: usize, scores: &[f32], out: &mut Vec<(usize, usize)>) {
    out.clear();
    let visible = spec.visible(rank);
    debug_assert_eq!(scores.len(), visible);
    if visible <= spec.blocks {
        out.push((0, rank + 1));
        return;
    }
    let mut groups: Vec<usize> = (0..visible).collect();
    let order = |a: &usize, b: &usize| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b));
    groups.select_nth_unstable_by(spec.blocks - 1, order);
    groups.truncate(spec.blocks);
    groups.sort_unstable();
    let mut push = |lo: usize, hi: usize| match out.last_mut() {
        Some(last) if last.1 == lo => last.1 = hi,
        _ => out.push((lo, hi)),
    };
    for g in groups {
        push(spec.ratio * g, spec.ratio * g + spec.ratio);
    }
    if spec.ratio * visible < rank + 1 {
        push(spec.ratio * visible, rank + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::super::params::md;
    use super::*;
    use crate::provider::local::gguf::Value;

    const SPEC: QsaSpec = QsaSpec {
        ratio: 4,
        heads: 2,
        dim: 4,
        blocks: 2,
    };

    fn read(
        entries: &[(&str, Value)],
        recurrent: &[bool],
    ) -> Result<Vec<Option<QsaSpec>>, CucaError> {
        let m = md(entries);
        read_qsa(
            &Keys::new(&m, "qwen4exp"),
            Arch::Qwen4Exp,
            recurrent.len(),
            recurrent,
            2,
        )
    }

    fn ratios(r: &[i32]) -> (&'static str, Value) {
        (
            "qwen4exp.attention.compress_ratios",
            Value::Array(r.iter().map(|&x| Value::I32(x)).collect()),
        )
    }

    fn indexer(top_k: u32) -> [(&'static str, Value); 3] {
        [
            ("qwen4exp.attention.indexer.head_count", Value::U32(2)),
            ("qwen4exp.attention.indexer.key_length", Value::U32(4)),
            ("qwen4exp.attention.indexer.top_k", Value::U32(top_k)),
        ]
    }

    #[test]
    fn ratios_and_the_indexer_are_read_per_block() {
        let rec = [true, false, true, false];
        assert_eq!(read(&[], &rec).unwrap(), vec![None; 4]);
        let mut e = vec![ratios(&[0, 4, 0, 4])];
        e.extend(indexer(8));
        let specs = read(&e, &rec).unwrap();
        assert_eq!(specs, vec![None, Some(SPEC), None, Some(SPEC)]);
    }

    #[test]
    fn bad_ratios_and_indexers_are_refused() {
        let rec = [true, false, true, false];
        for (r, top_k, rec, needle) in [
            (vec![0, 3, 0, 3], 9, &rec[..], "not supported"),
            (vec![0, 4, 0, 8], 8, &rec[..], "share one ratio"),
            (vec![4, 4, 0, 4], 8, &rec[..], "recurrent"),
            (vec![0, 4, 0], 8, &rec[..], "expected 4 entries"),
            (vec![0, 4, 0, 4], 6, &rec[..], "not a multiple"),
        ] {
            let mut e = vec![ratios(&r)];
            e.extend(indexer(top_k));
            let msg = read(&e, rec).map(|_| ()).unwrap_err().to_string();
            assert!(msg.contains(needle), "{needle}: {msg}");
        }
        let mut e = vec![ratios(&[0, 4, 0, 4])];
        e.extend(indexer(8));
        e[3].1 = Value::U32(0);
        let msg = read(&e, &rec).unwrap_err().to_string();
        assert!(msg.contains("top_k"), "{msg}");
        e[3].1 = Value::U32(8);
        e[2].1 = Value::U32(1);
        let m = md(&e);
        let msg = read_qsa(&Keys::new(&m, "qwen4exp"), Arch::Qwen4Exp, 4, &rec, 2)
            .unwrap_err()
            .to_string();
        assert!(msg.contains("rotary"), "{msg}");
    }

    /// `qwen4_selects_the_best_blocks_and_the_tail`.
    #[test]
    fn qwen4_selects_the_best_blocks_and_the_tail() {
        let mut out = Vec::new();
        // Fewer visible groups than `blocks`: dense.
        runs(&SPEC, 7, &[0.0, 1.0], &mut out);
        assert_eq!(out, [(0, 8)]);
        runs(&SPEC, 2, &[], &mut out);
        assert_eq!(out, [(0, 3)]);
        // Three groups, tail of 3: the two best, ties to the lower group.
        runs(&SPEC, 14, &[1.0, 2.0, 1.0], &mut out);
        assert_eq!(out, [(0, 8), (12, 15)]);
        runs(&SPEC, 14, &[1.0, 0.5, 2.0], &mut out);
        assert_eq!(out, [(0, 4), (8, 15)]);
        // Tail of 0: the query closes its own group.
        runs(&SPEC, 15, &[3.0, 0.0, 0.0, 2.0], &mut out);
        assert_eq!(out, [(0, 4), (12, 16)]);
        // Adjacent picks merge, the tail joins the last pick.
        runs(&SPEC, 17, &[0.0, 0.0, 5.0, 5.0], &mut out);
        assert_eq!(out, [(8, 18)]);
    }

    #[test]
    fn score_pool_and_rotate_follow_the_definition() {
        let iq = [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0];
        assert_eq!(score(&SPEC, &iq, &[2.0, 1.0, 1.0, 1.0]), 2.0 / 2.0);
        let members: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let mut out = [0.0; 4];
        pool(&SPEC, &members, &[1.0; 4], 0.0, &mut out);
        let mean = [6.0f32, 7.0, 8.0, 9.0];
        let rms = (mean.iter().map(|x| x * x).sum::<f32>() / 4.0).sqrt();
        for (o, m) in out.iter().zip(mean) {
            assert!((o - m / rms).abs() < 1e-6);
        }
        let mut v = [1.0, 0.0, 2.0, 3.0];
        rotate(&mut v, &[0.0], &[1.0]);
        assert_eq!(v, [-0.0, 1.0, 2.0, 3.0]);
    }
}
