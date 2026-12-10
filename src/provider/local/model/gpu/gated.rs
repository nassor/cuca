//! The Qwen4 MoE extras on the GPU: gated residual sites, the hashed n-gram
//! term and block-sparse attention. [`cpu::gated`](super::super::cpu),
//! [`cpu::ngram`](super::super::cpu) and [`cpu::qsa`](super::super::cpu) are
//! the specification of the arithmetic; this module runs it with burn
//! operations and the existing kernels.
//!
//! - Sites ([`GSite`]): the grouped norm, the low-rank gate and the
//!   write-back weights of [`gated`](super::super::gated), over the stream
//!   `[t, S * D]`: the norm of [`gated_kernel`](super::super::gated_kernel),
//!   then, in a decode step, the two matrix-vector products with the site's
//!   elementwise steps as their epilogues ([`fused::grouped_gemv`]), else
//!   the two matmuls and the site kernels. A block's write-back is added by
//!   the next block's first site norm ([`Pending`]).
//! - The n-gram term ([`GNgram`]): the table rows of the pass's positions
//!   (read on the host and uploaded once per pass), the key, value and gate,
//!   and the dilated causal convolution over each sequence's history, kept
//!   in its state slot ([`DeltaSlot::ngram`]).
//! - Sparse attention ([`GIndexer`], [`IndexPool`]): per position the raw
//!   indexer key, and per completed group its pooled key, live in two pools
//!   `[blocks * 16, dim]` addressed through the sequence's table of the
//!   layer's index group. While every row of a pass is dense the layer runs
//!   the engine's attention unchanged; past the bound the group scores are
//!   computed on the device, read back, selected on the host with
//!   [`qsa::runs`] and attended through a gathered view and an additive mask.

use burn::tensor::{Int, Tensor, TensorData, activation};

use super::super::gated::GatedSpec;
use super::super::gated_kernel::{self as gk, SiteCall};
use super::super::layout::{LayerLayout, name};
use super::super::moe_kernel::fused;
use super::super::ngram::{self, NgramSpec};
use super::super::paged::{BLOCK_SIZE, KvLayout, NO_BLOCK};
use super::super::params::Hparams;
use super::super::qsa::{self, QsaSpec};
use super::super::{csa_kernel, topk_kernel};
use super::{
    DeltaSlot, GEMV_ROWS, KvLayers, LayerWeights, Mixer, Pass, RopeRows, Seg, Weight, WeightReader,
    Weights, attend, err, gather_view, linear, read_f32, rms, rope, row_range, take_pool,
};
use crate::error::CucaError;

// ---- weights --------------------------------------------------------------

/// Two projections of one input: one merged `[a | b]` matrix (with the first
/// part's output rows) or the two matrices.
pub(super) enum GPair {
    Merged(Weight, usize),
    Split(Weight, Weight),
}

impl GPair {
    /// Both outputs over `x [t, in]`, split along the last dimension.
    pub(super) fn forward(&self, x: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        match self {
            GPair::Merged(w, first) => {
                let y = linear(x, w);
                let [_, n] = y.dims();
                (
                    y.clone().narrow(1, 0, *first),
                    y.narrow(1, *first, n - first),
                )
            }
            GPair::Split(a, b) => (linear(x.clone(), a), linear(x, b)),
        }
    }
}

/// The pair `names` (full tensor names: the merged one, then the halves)
/// with `rows` output rows per part over `cols` inputs.
pub(super) fn load_pair(
    reader: &mut WeightReader<'_>,
    merged: bool,
    names: [&str; 3],
    rows: [usize; 2],
    cols: usize,
) -> Result<GPair, CucaError> {
    if merged {
        Ok(GPair::Merged(
            reader.matrix(names[0], rows[0] + rows[1], cols)?,
            rows[0],
        ))
    } else {
        Ok(GPair::Split(
            reader.matrix(names[1], rows[0], cols)?,
            reader.matrix(names[2], rows[1], cols)?,
        ))
    }
}

/// The down projection of a site: a block site's also yields the
/// write-back weights.
enum GDown {
    Block(GPair),
    Head(Weight),
}

/// One gated site: the grouped norm, the low-rank gate and, at a block site,
/// the write-back weights.
pub(super) struct GSite {
    /// `[1, S * D]`.
    norm: Tensor<2>,
    down: GDown,
    /// `[S * D, R]`.
    up: Weight,
}

/// The two sites of a layer.
pub(super) struct GLayer {
    attn: GSite,
    ffn: GSite,
}

impl GLayer {
    /// The attention site's block input of the stream `x [t, S * D]`: what
    /// a prediction head projects its K/V rows from.
    pub(super) fn attn_input(&self, x: Tensor<2>, spec: GatedSpec, eps: f64) -> Tensor<2> {
        self.attn.mix(x, spec, eps).0
    }
}

/// The kernel call of `x [t, S * D]` at the site's rank.
fn site_call(x: &Tensor<2>, spec: GatedSpec, eps: f64) -> SiteCall {
    let [t, width] = x.dims();
    SiteCall {
        tokens: t,
        streams: spec.streams,
        dim: width / spec.streams,
        rank: spec.rank,
        eps: eps as f32,
    }
}

impl GSite {
    /// The gamma as one row `[S * D]`.
    fn gamma(&self) -> Tensor<1> {
        let [_, width] = self.norm.dims();
        self.norm.clone().reshape([width])
    }

    /// The stream `x [t, S * D]` to the block input `[t, D]` and, at a block
    /// site, the write-back weights `[t, S]`.
    pub(super) fn mix(
        &self,
        x: Tensor<2>,
        spec: GatedSpec,
        eps: f64,
    ) -> (Tensor<2>, Option<Tensor<2>>) {
        let call = site_call(&x, spec, eps);
        let xn = gk::site_norm(x, self.gamma(), call);
        self.mix_normed(xn, spec, call)
    }

    /// The write-back of `y` with `w` into `x`, then the site over the new
    /// stream: the new stream, the block input and the weights.
    pub(super) fn combine_mix(
        &self,
        x: Tensor<2>,
        y: Tensor<2>,
        w: Tensor<2>,
        spec: GatedSpec,
        eps: f64,
    ) -> (Tensor<2>, Tensor<2>, Option<Tensor<2>>) {
        let call = site_call(&x, spec, eps);
        let (x, xn) = gk::combine_norm(x, y, w, self.gamma(), call);
        let (mixed, w) = self.mix_normed(xn, spec, call);
        (x, mixed, w)
    }

    /// The site past its norm: `xn [t, S * D]` to the block input and
    /// weights. With one packed part per weight and at most [`GEMV_ROWS`]
    /// rows, the down projection and `silu(lo / S)` (and the write-back
    /// weights) are one launch and the up projection and the stream mix
    /// another ([`fused::grouped_gemv`]); otherwise the matmuls and the site
    /// kernels run apart.
    fn mix_normed(
        &self,
        xn: Tensor<2>,
        spec: GatedSpec,
        call: SiteCall,
    ) -> (Tensor<2>, Option<Tensor<2>>) {
        let inv = 1.0 / spec.streams as f32;
        let down = match &self.down {
            GDown::Block(GPair::Merged(w, rank)) => w.single_packed().map(|p| (p, *rank)),
            GDown::Head(w) => w.single_packed().map(|p| (p, p.layout.rows)),
            GDown::Block(GPair::Split(..)) => None,
        };
        if let (Some((down, rank)), Some(up), true) =
            (down, self.up.single_packed(), call.tokens <= GEMV_ROWS)
        {
            let (lo, w) = fused::grouped_gemv(
                xn.clone(),
                down.pool.clone(),
                (*down.tables).clone(),
                xn.clone(),
                &fused::GroupedCall {
                    layout: down.layout,
                    tokens: call.tokens,
                    g: 1,
                    mode: fused::GroupedMode::SiteLo {
                        split: rank,
                        scale: inv,
                    },
                },
            );
            let (mixed, _) = fused::grouped_gemv(
                lo,
                up.pool.clone(),
                (*up.tables).clone(),
                xn,
                &fused::GroupedCall {
                    layout: up.layout,
                    tokens: call.tokens,
                    g: spec.streams,
                    mode: fused::GroupedMode::Mix { scale: inv },
                },
            );
            let w = matches!(self.down, GDown::Block(_)).then_some(w);
            return (mixed, w);
        }
        let (lo, w) = match &self.down {
            GDown::Block(pair) => {
                let (lo, inject) = pair.forward(xn.clone());
                let (lo, w) = gk::site_lo(lo, inject, call);
                (lo, Some(w))
            }
            GDown::Head(w) => (
                activation::silu(linear(xn.clone(), w).mul_scalar(1.0 / spec.streams as f64)),
                None,
            ),
        };
        let gate = linear(lo, &self.up);
        (gk::site_mix(gate, xn, call), w)
    }
}

/// A block's FFN output `[t, D]` and write-back weights `[t, S]`, not yet
/// added to the stream.
pub(super) type Pending = (Tensor<2>, Tensor<2>);

/// `x_s + w_s * y` for every stream: `x [t, S * D]`, `y [t, D]`, `w [t, S]`.
pub(super) fn combine(x: Tensor<2>, y: Tensor<2>, w: Tensor<2>, spec: GatedSpec) -> Tensor<2> {
    let call = site_call(&x, spec, 0.0);
    gk::combine(x, y, w, call)
}

/// The gated spec of `hp`, or the error of a model without one.
fn gated_spec(hp: &Hparams) -> Result<GatedSpec, CucaError> {
    hp.gated
        .ok_or_else(|| err("gated sites without a gated residual spec"))
}

fn site(
    reader: &mut WeightReader<'_>,
    hp: &Hparams,
    norm: &str,
    down: GDown,
    up: &str,
) -> Result<GSite, CucaError> {
    let spec = gated_spec(hp)?;
    let width = spec.streams * hp.n_embd;
    Ok(GSite {
        norm: reader.vector(norm, width)?.reshape([1, width]),
        down,
        up: reader.matrix(up, width, spec.rank)?,
    })
}

/// The attention and FFN sites of layer `il`.
pub(super) fn load_layer_sites(
    reader: &mut WeightReader<'_>,
    hp: &Hparams,
    il: usize,
    layout: &LayerLayout,
) -> Result<GLayer, CucaError> {
    let spec = gated_spec(hp)?;
    let width = spec.streams * hp.n_embd;
    let blk = |part: &str| name::blk(il, part);
    let mut one = |merged: bool, parts: [&str; 5]| -> Result<GSite, CucaError> {
        let [norm, down_inject, down, inject, up] = parts.map(blk);
        let pair = load_pair(
            reader,
            merged,
            [&down_inject, &down, &inject],
            [spec.rank, spec.streams],
            width,
        )?;
        site(reader, hp, &norm, GDown::Block(pair), &up)
    };
    Ok(GLayer {
        attn: one(
            layout.hc_attn_merged,
            [
                name::HC_ATTN_NORM,
                name::HC_ATTN_DOWN_INJECT,
                name::HC_ATTN_DOWN,
                name::HC_ATTN_INJECT,
                name::HC_ATTN_UP,
            ],
        )?,
        ffn: one(
            layout.hc_ffn_merged,
            [
                name::HC_FFN_NORM,
                name::HC_FFN_DOWN_INJECT,
                name::HC_FFN_DOWN,
                name::HC_FFN_INJECT,
                name::HC_FFN_UP,
            ],
        )?,
    })
}

/// A head site (no write-back weights) from its `norm`, `down` and `up`
/// tensor names.
pub(super) fn load_head_site(
    reader: &mut WeightReader<'_>,
    hp: &Hparams,
    names: [&str; 3],
) -> Result<GSite, CucaError> {
    let spec = gated_spec(hp)?;
    let down = reader.matrix(names[1], spec.rank, spec.streams * hp.n_embd)?;
    site(reader, hp, names[0], GDown::Head(down), names[2])
}

/// The weights of the n-gram layer.
pub(super) struct GNgram {
    /// `[S * D, width]`: one key per stream.
    key: Weight,
    /// `[D, width]`.
    value: Weight,
    /// `[1, S, D]` each.
    norm_key: Tensor<3>,
    norm_query: Tensor<3>,
    norm_conv: Tensor<3>,
    /// The taps `[kernel, S * D]`, one contiguous row per tap.
    conv: Tensor<2>,
    spec: NgramSpec,
}

/// The n-gram weights of layer `il`.
pub(super) fn load_ngram(
    reader: &mut WeightReader<'_>,
    hp: &Hparams,
    il: usize,
) -> Result<GNgram, CucaError> {
    let spec = hp
        .ngram
        .clone()
        .ok_or_else(|| err("an n-gram layer without its spec"))?;
    let (s, d) = (gated_spec(hp)?.streams, hp.n_embd);
    let width = s * d;
    let blk = |part: &str| name::blk(il, part);
    let mut norm = |part: &str| -> Result<Tensor<3>, CucaError> {
        Ok(reader.vector(&blk(part), width)?.reshape([1, s, d]))
    };
    let (norm_key, norm_query, norm_conv) = (
        norm(name::PLE_NORM_KEY)?,
        norm(name::PLE_NORM_QUERY)?,
        norm(name::PLE_NORM_CONV)?,
    );
    // Stored `[S * D][kernel]`.
    let k = spec.kernel;
    let stored = reader.host_floats(&blk(name::PLE_CONV1D), &[width, k])?;
    let mut conv = vec![0f32; k * width];
    for c in 0..width {
        for i in 0..k {
            conv[i * width + c] = stored[c * k + i];
        }
    }
    Ok(GNgram {
        key: reader.float_dense(&blk(name::PLE_KEY), width, spec.width())?,
        value: reader.float_dense(&blk(name::PLE_VALUE), d, spec.width())?,
        norm_key,
        norm_query,
        norm_conv,
        conv: Tensor::from_data(TensorData::new(conv, [k, width]), reader.device),
        spec,
    })
}

/// The indexer of one sparse-attention layer.
pub(super) struct GIndexer {
    /// `[heads * dim, n_embd]`.
    q_proj: Weight,
    /// `[dim, n_embd]`.
    k_proj: Weight,
    q_norm: Tensor<1>,
    k_norm: Tensor<1>,
    spec: QsaSpec,
}

/// The indexer of layer `il`.
pub(super) fn load_indexer(
    reader: &mut WeightReader<'_>,
    hp: &Hparams,
    il: usize,
    spec: QsaSpec,
) -> Result<GIndexer, CucaError> {
    let blk = |part: &str| name::blk(il, part);
    Ok(GIndexer {
        q_proj: reader.float_dense(&blk(name::INDEXER_Q_PROJ), spec.heads * spec.dim, hp.n_embd)?,
        k_proj: reader.float_dense(&blk(name::INDEXER_K_PROJ), spec.dim, hp.n_embd)?,
        q_norm: reader.vector(&blk(name::INDEXER_Q_NORM), spec.dim)?,
        k_norm: reader.vector(&blk(name::INDEXER_K_NORM), spec.dim)?,
        spec,
    })
}

/// The index rows of one sparse-attention layer: per position the raw key
/// and, at the last member of a group, the group's pooled key, each
/// `[blocks * 16, dim]` (zeros at load), addressed like the K/V pools
/// through the sequence's table of the layer's index group.
pub(super) struct IndexPool {
    raw: Tensor<2>,
    pooled: Tensor<2>,
}

impl IndexPool {
    pub(super) fn zeros(blocks: usize, dim: usize, device: &burn::tensor::Device) -> Self {
        Self {
            raw: Tensor::zeros([blocks * BLOCK_SIZE, dim], device),
            pooled: Tensor::zeros([blocks * BLOCK_SIZE, dim], device),
        }
    }
}

// ---- pass -----------------------------------------------------------------

/// The pool row of position `p` through `table` (the sequence's table of a
/// group of `n_blocks` blocks).
fn pool_row(table: &[u32], p: usize, n_blocks: usize) -> Result<usize, CucaError> {
    match table.get(p / BLOCK_SIZE) {
        Some(&b) if b != NO_BLOCK && (b as usize) < n_blocks => {
            Ok(b as usize * BLOCK_SIZE + p % BLOCK_SIZE)
        }
        _ => Err(err(format!(
            "position {p} has no block in the sequence's table"
        ))),
    }
}

/// Pool rows as an index tensor (rows are below the pool size, which fits an
/// i32).
fn index_tensor(rows: &[usize], device: &burn::tensor::Device) -> Tensor<1, Int> {
    let ids: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
    let n = ids.len();
    Tensor::from_data(TensorData::new(ids, [n]), device)
}

impl Weights {
    /// The table rows of the n-gram layer for every row of the pass
    /// `[t, width()]`, when this load holds the layer.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a sequence that does not pass the tokens
    /// before its first position, a model without its table, or a failed
    /// read.
    pub(super) fn ngram_rows(&self, segs: &[Seg<'_>]) -> Result<Option<Tensor<2>>, CucaError> {
        let Some(spec) = self
            .hp
            .ngram
            .as_ref()
            .filter(|ng| (self.first..self.end).contains(&ng.layer))
        else {
            return Ok(None);
        };
        let cols = spec.cols();
        let t: usize = segs.iter().map(|s| s.t).sum();
        let mut ids = vec![0u64; t * cols];
        for seg in segs {
            if seg.start > 0 && seg.history.len() != seg.start {
                return Err(err(format!(
                    "the n-gram embedding needs the {} tokens before position {} (got {})",
                    seg.start,
                    seg.start,
                    seg.history.len()
                )));
            }
            let at = seg.offset * cols;
            ngram::sequence_row_ids(
                spec,
                seg.tokens,
                seg.history,
                &mut ids[at..at + seg.t * cols],
            );
        }
        let table = self
            .table
            .as_deref()
            .ok_or_else(|| err("the n-gram layer needs its table"))?;
        let mut rows = vec![0f32; t * spec.width()];
        table.rows(&ids, &mut rows)?;
        Ok(Some(Tensor::from_data(
            TensorData::new(rows, [t, spec.width()]),
            &self.device,
        )))
    }

    /// The block `lw` of a gated-residual model over the stream `x [t, S *
    /// D]`: the n-gram term when the layer has one, then the mixer and the
    /// FFN, each between its site's mix and write-back. `pending` is the
    /// previous block's FFN output and write-back weights, not yet added:
    /// the attention site adds them in the launch of its norm
    /// ([`GSite::combine_mix`]). Returns the stream, this block's own
    /// pending write-back, which the next block (or [`combine`]) adds, and
    /// with `tap` the block input `[t, D]` the mixer read (its attention
    /// site's mixed rows).
    ///
    /// # Errors
    ///
    /// As the mixers and the FFN.
    #[expect(
        clippy::too_many_arguments,
        reason = "the layer, its weights, the stream and the pass's state are independent inputs"
    )]
    pub(super) fn gated_layer(
        &self,
        il: usize,
        lw: &LayerWeights,
        g: &GLayer,
        x: Tensor<2>,
        pending: Option<Pending>,
        pass: &Pass,
        kv: &mut KvLayers,
        slots: &mut [DeltaSlot],
        tap: bool,
    ) -> Result<(Tensor<2>, Pending, Option<Tensor<2>>), CucaError> {
        let hp = &self.hp;
        let spec = gated_spec(hp)?;
        let (x, pending) = match (&lw.ngram, pending) {
            (Some(ng), pending) => {
                let x = match pending {
                    Some((y, w)) => combine(x, y, w, spec),
                    None => x,
                };
                (self.ngram_term(ng, x, pass, slots)?, None)
            }
            (None, pending) => (x, pending),
        };
        let (x, h, w) = match pending {
            Some((y, w)) => g.attn.combine_mix(x, y, w, spec, hp.eps),
            None => {
                let (h, w) = g.attn.mix(x.clone(), spec, hp.eps);
                (x, h, w)
            }
        };
        let w = w.ok_or_else(|| err("a block site without weights"))?;
        let tapped = tap.then(|| h.clone());
        let y = match &lw.mixer {
            Mixer::Delta(dw) => self.delta(il, h, dw, pass, slots)?,
            Mixer::Attention(aw) => {
                let y = self.attention(il, h, aw, pass, kv, None)?;
                match &aw.wo.bias {
                    Some(b) => y + b.clone().unsqueeze::<2>(),
                    None => y,
                }
            }
            Mixer::Mla(_) | Mixer::Csa(_) => {
                return Err(err(format!(
                    "layer {il}: a gated-residual layer has a delta-net or attention mixer"
                )));
            }
        };
        let (x, f, w_f) = g.ffn.combine_mix(x, y, w, spec, hp.eps);
        let w_f = w_f.ok_or_else(|| err("a block site without weights"))?;
        let f = lw.ffn.forward(f, hp.act(), &self.device)?;
        Ok((x, (f, w_f), tapped))
    }

    /// The stream `x` with `pending` written back, when there is one.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a model without a gated residual spec.
    pub(super) fn settle_gated(
        &self,
        x: Tensor<2>,
        pending: Option<Pending>,
    ) -> Result<Tensor<2>, CucaError> {
        Ok(match pending {
            Some((y, w)) => combine(x, y, w, gated_spec(&self.hp)?),
            None => x,
        })
    }

    /// The stream `x [t, S * D]` with the n-gram term added: `x + gv +
    /// silu(conv(gn))`, the convolution of each sequence continuing the
    /// history of its slot, which then moves to the end of its rows.
    fn ngram_term(
        &self,
        ng: &GNgram,
        x: Tensor<2>,
        pass: &Pass,
        slots: &mut [DeltaSlot],
    ) -> Result<Tensor<2>, CucaError> {
        let hp = &self.hp;
        let eps = hp.eps;
        let spec = &ng.spec;
        let rows = pass
            .ngram
            .clone()
            .ok_or_else(|| err("the n-gram layer needs its table rows"))?;
        let [t, width] = x.dims();
        let d = hp.n_embd;
        let s = width / d;
        let key = linear(rows.clone(), &ng.key).reshape([t, s, d]);
        let value = linear(rows, &ng.value).reshape([t, 1, d]);
        let kn = rms(key, None, eps) * ng.norm_key.clone();
        let qn = rms(x.clone().reshape([t, s, d]), None, eps) * ng.norm_query.clone();
        let a = (kn * qn).sum_dim(2).mul_scalar(1.0 / (d as f64).sqrt());
        let gate = activation::sigmoid(a.clone().sign() * a.abs().clamp_min(1e-6).sqrt());
        let gv = value * gate;
        let gn = (rms(gv.clone(), None, eps) * ng.norm_conv.clone()).reshape([t, width]);
        let gv = gv.reshape([t, width]);

        // `padded` is the history then the new rows: the tap `k` of row `p`
        // reads `padded[p + k * ngram]`.
        let hist = spec.history();
        let mut convs = Vec::with_capacity(pass.seqs.len());
        for seq in &pass.seqs {
            let slot = slots
                .get_mut(seq.slot)
                .ok_or_else(|| err(format!("state slot {} is out of range", seq.slot)))?;
            let history = slot.ngram.clone().ok_or_else(|| {
                err(format!(
                    "the n-gram layer has no history in slot {}",
                    seq.slot
                ))
            })?;
            let rows = row_range(gn.clone(), &(seq.off..seq.off + seq.t), t);
            if let Some(rec) = slot.verify.as_mut() {
                rec.ngram = Some((history.clone(), rows.clone()));
            }
            let padded = Tensor::cat(vec![history, rows], 0);
            let tap = |k: usize| {
                padded.clone().narrow(0, k * spec.ngram, seq.t) * ng.conv.clone().narrow(0, k, 1)
            };
            let mut conv = tap(0);
            for k in 1..spec.kernel {
                conv = conv + tap(k);
            }
            slot.ngram = Some(padded.narrow(0, seq.t, hist));
            convs.push(conv);
        }
        let conv = if convs.len() == 1 {
            convs.swap_remove(0)
        } else {
            Tensor::cat(convs, 0)
        };
        Ok(x + gv + activation::silu(conv))
    }

    /// The layout the sparse-attention layers of a pass read their tables
    /// through.
    fn qsa_layout(pass: &Pass) -> Result<&KvLayout, CucaError> {
        pass.qsa_layout
            .as_ref()
            .ok_or_else(|| err("a sparse-attention layer needs the sequences' block tables"))
    }

    /// Write the raw indexer keys of the pass's rows of layer `il` (`h` is
    /// the layer's input) and the pooled keys of the groups they complete
    /// into the layer's index pool.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a sequence without blocks for its index
    /// rows or a layer without an index pool; nothing is written then.
    pub(super) fn index_rows(
        &self,
        il: usize,
        ix: &GIndexer,
        h: Tensor<2>,
        pass: &Pass,
        kv: &mut KvLayers,
    ) -> Result<(), CucaError> {
        let hp = &self.hp;
        let spec = ix.spec;
        let (dim, ratio) = (spec.dim, spec.ratio);
        let layout = Self::qsa_layout(pass)?;
        let g =
            layout.csa_group[il].ok_or_else(|| err(format!("layer {il} has no index group")))?;
        let n_blocks = layout.blocks[g];
        let r = hp.layers[il].rope.ok_or_else(|| {
            err(format!(
                "layer {il}: sparse attention needs rotary embeddings"
            ))
        })?;
        // Destinations of the raw keys; members, first positions and
        // destination of every completed group.
        let mut dest = Vec::with_capacity(pass.t);
        let (mut members, mut first, mut done) = (Vec::new(), Vec::new(), Vec::new());
        for seq in &pass.seqs {
            let table = seq
                .tables
                .get(g)
                .ok_or_else(|| err(format!("the sequence has no block table for group {g}")))?;
            for p in seq.start..seq.start + seq.t {
                dest.push(pool_row(table, p, n_blocks)?);
                if (p + 1).is_multiple_of(ratio) {
                    let lo = p + 1 - ratio;
                    for m in lo..=p {
                        members.push(pool_row(table, m, n_blocks)?);
                    }
                    first.push(seq.rope_pos(lo));
                    done.push(pool_row(table, p, n_blocks)?);
                }
            }
        }
        if kv
            .get(il)
            .and_then(Option::as_ref)
            .is_none_or(|p| p.index.is_none())
        {
            return Err(err(format!("layer {il} has no index pool")));
        }
        let device = &self.device;
        let raw = linear(h, &ix.k_proj);
        let mut pool = take_pool(kv, il)?;
        let Some(mut index) = pool.index.take() else {
            kv[il] = Some(pool);
            return Err(err(format!("layer {il} has no index pool")));
        };
        index.raw = csa_kernel::scatter_rows(index.raw, raw, index_tensor(&dest, device));
        if !done.is_empty() {
            let n = done.len();
            let mean = index
                .raw
                .clone()
                .select(0, index_tensor(&members, device))
                .reshape([n, ratio, dim])
                .mean_dim(1)
                .reshape([n, dim]);
            let normed = rms(mean, Some(&ix.k_norm), hp.eps);
            let at = index_tensor(&first, device);
            let table = &self.ropes[r];
            let [_, half] = table.cos.dims();
            let rows = RopeRows {
                cos: table
                    .cos
                    .clone()
                    .select(0, at.clone())
                    .reshape([1, 1, n, half]),
                sin: table.sin.clone().select(0, at).reshape([1, 1, n, half]),
            };
            let pooled =
                rope(normed.reshape([1, 1, n, dim]), &rows, &hp.ropes[r]).reshape([n, dim]);
            index.pooled =
                csa_kernel::scatter_rows(index.pooled, pooled, index_tensor(&done, device));
        }
        pool.index = Some(index);
        kv[il] = Some(pool);
        Ok(())
    }

    /// The attention `[t, n_head, d]` of the pass's queries `q [t, n_head,
    /// d]` of layer `il` over the selected positions of each sequence, or
    /// `None` when every row of the pass is dense (the caller runs the
    /// engine's attention). `h` is the layer's input; `pool_k` and `pool_v`
    /// the layer's K/V pools, `kv` holds its index pool (written for this
    /// pass already).
    ///
    /// A sequence of more than [`GEMV_ROWS`] rows whose context is at most
    /// [`DEVICE_SELECT_SPAN`] times `top_k` positions selects its groups on
    /// the device ([`topk_kernel::select_topk`], [`topk_kernel::group_mask`])
    /// and attends over every block of its context so far; any other reads
    /// the group scores back, selects on the host ([`qsa::runs`]) and gathers
    /// only the blocks its rows select. Both open the same positions.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a sequence without blocks for its rows or
    /// a failed readback of the scores.
    #[expect(
        clippy::too_many_arguments,
        reason = "the queries, the input, both pools and the pass are independent inputs"
    )]
    pub(super) fn sparse_attend(
        &self,
        il: usize,
        ix: &GIndexer,
        h: Tensor<2>,
        q: &Tensor<3>,
        pool_k: &Tensor<4>,
        pool_v: &Tensor<4>,
        pass: &Pass,
        kv: &KvLayers,
    ) -> Result<Option<Tensor<3>>, CucaError> {
        let spec = ix.spec;
        if pass
            .seqs
            .iter()
            .all(|s| (s.start..s.start + s.t).all(|p| spec.dense(p)))
        {
            return Ok(None);
        }
        let hp = &self.hp;
        let lspec = &hp.layers[il];
        let (nh, d) = (lspec.n_head, lspec.head_dim);
        // The query heads `[1, n_head, t, d]` the gathered attention reads.
        let q = q.clone().reshape([1, pass.t, nh, d]).swap_dims(1, 2);
        let (heads, dim, ratio) = (spec.heads, spec.dim, spec.ratio);
        let layout = Self::qsa_layout(pass)?;
        let ig =
            layout.csa_group[il].ok_or_else(|| err(format!("layer {il} has no index group")))?;
        let kg = layout.layer_group[lspec.kv_source]
            .ok_or_else(|| err(format!("layer {il} belongs to no K/V group")))?;
        let r = lspec.rope.ok_or_else(|| {
            err(format!(
                "layer {il}: sparse attention needs rotary embeddings"
            ))
        })?;
        let pooled = &kv
            .get(il)
            .and_then(Option::as_ref)
            .and_then(|p| p.index.as_ref())
            .ok_or_else(|| err(format!("layer {il} has no index pool")))?
            .pooled;
        let device = &self.device;
        let iq_all = linear(h, &ix.q_proj);
        let scale = 1.0 / (dim as f64).sqrt();
        let mut outs = Vec::with_capacity(pass.seqs.len());
        for seq in &pass.seqs {
            let (start, t) = (seq.start, seq.t);
            let end = start + t;
            let itable = seq
                .tables
                .get(ig)
                .ok_or_else(|| err(format!("the sequence has no block table for group {ig}")))?;
            let ktable = seq
                .tables
                .get(kg)
                .ok_or_else(|| err(format!("the sequence has no block table for group {kg}")))?;
            // The K/V blocks the rows read, ascending, and the mask that opens
            // each row's positions in the view gathered from them.
            let (blocks, mask) = if (start..end).all(|p| spec.dense(p)) {
                let runs: Vec<_> = (start..end).map(|p| vec![(0, p + 1)]).collect();
                runs_mask(&runs, device)?
            } else {
                // The indexer queries `[1, heads, t, dim]`, normed and rotated
                // at the rows' positions, against the pooled keys of every
                // group the last row sees.
                let n_g = spec.visible(end - 1);
                let iq = row_range(iq_all.clone(), &(seq.off..seq.off + t), pass.t)
                    .reshape([1, t, heads, dim]);
                let iq = rms(iq, Some(&ix.q_norm), hp.eps).swap_dims(1, 2);
                let rows = RopeRows {
                    cos: pass.ropes[r].cos.clone().narrow(2, seq.off, t),
                    sin: pass.ropes[r].sin.clone().narrow(2, seq.off, t),
                };
                let iq = rope(iq, &rows, &hp.ropes[r]);
                let keys = (0..n_g)
                    .map(|g| pool_row(itable, ratio * g + ratio - 1, layout.blocks[ig]))
                    .collect::<Result<Vec<_>, _>>()?;
                let kp = pooled.clone().select(0, index_tensor(&keys, device));
                let scores = activation::relu(iq.reshape([heads * t, dim]).matmul(kp.transpose()))
                    .reshape([heads, t, n_g])
                    .sum_dim(0)
                    .reshape([t, n_g])
                    .mul_scalar(scale);
                if t > GEMV_ROWS && end <= DEVICE_SELECT_SPAN * spec.blocks * ratio {
                    // A prefill chunk of a short context selects on the
                    // device (no readback) and attends over every block of
                    // the context so far, its mask closing what a row does
                    // not select.
                    let visible: Vec<i32> = (start..end).map(|p| spec.visible(p) as i32).collect();
                    let visible =
                        Tensor::<2, Int>::from_data(TensorData::new(visible, [t, 1]), device)
                            .expand([t, n_g]);
                    let groups = Tensor::<1, Int>::arange(0..n_g as i64, device)
                        .reshape([1, n_g])
                        .expand([t, n_g]);
                    let sel = topk_kernel::select_topk(
                        scores.mask_fill(groups.greater_equal(visible), f32::NEG_INFINITY),
                        spec.blocks,
                    );
                    let blocks: Vec<usize> = (0..end.div_ceil(BLOCK_SIZE)).collect();
                    let len = blocks.len() * BLOCK_SIZE;
                    let mask =
                        topk_kernel::group_mask(sel, start, len, ratio).reshape([1, 1, t, len]);
                    (blocks, mask)
                } else {
                    let scores = read_f32(scores, "the sparse-attention scores")?;
                    let runs: Vec<_> = (start..end)
                        .enumerate()
                        .map(|(i, p)| {
                            let mut out = Vec::new();
                            qsa::runs(
                                &spec,
                                p,
                                &scores[i * n_g..i * n_g + spec.visible(p)],
                                &mut out,
                            );
                            out
                        })
                        .collect();
                    runs_mask(&runs, device)?
                }
            };
            let ids = blocks
                .iter()
                .map(|&b| {
                    pool_row(ktable, b * BLOCK_SIZE, layout.blocks[kg]).map(|r| r / BLOCK_SIZE)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let len = blocks.len() * BLOCK_SIZE;
            let idx = index_tensor(&ids, device);
            let qs = if pass.seqs.len() == 1 {
                q.clone()
            } else {
                q.clone().narrow(2, seq.off, t)
            };
            outs.push(
                attend(
                    qs,
                    gather_view(pool_k, &idx, 0, len),
                    gather_view(pool_v, &idx, 0, len),
                    Some(mask),
                    lspec.scale,
                )
                .swap_dims(1, 2)
                .reshape([t, nh, d]),
            );
        }
        Ok(Some(if outs.len() == 1 {
            outs.swap_remove(0)
        } else {
            Tensor::cat(outs, 0)
        }))
    }
}

/// Prefill chunks of a sparse-attention layer select on the device while the
/// context so far is at most this many times the positions one row selects
/// (`top_k`): they attend over every block of the context, where the host
/// selection gathers the union of the rows' blocks after reading the scores
/// back.
const DEVICE_SELECT_SPAN: usize = 4;

/// The K/V blocks (ascending) the rows with the position runs `runs` read,
/// and the mask `[1, 1, rows, len]` that opens each row's runs in the view
/// gathered from those blocks.
fn runs_mask(
    runs: &[Vec<(usize, usize)>],
    device: &burn::tensor::Device,
) -> Result<(Vec<usize>, Tensor<4>), CucaError> {
    let mut blocks: Vec<usize> = runs
        .iter()
        .flatten()
        .flat_map(|&(lo, hi)| lo / BLOCK_SIZE..=(hi - 1) / BLOCK_SIZE)
        .collect();
    blocks.sort_unstable();
    blocks.dedup();
    let (t, len) = (runs.len(), blocks.len() * BLOCK_SIZE);
    let mut mask = vec![f32::NEG_INFINITY; t * len];
    for (i, row) in runs.iter().enumerate() {
        for &(lo, hi) in row {
            for p in lo..hi {
                let col = blocks
                    .binary_search(&(p / BLOCK_SIZE))
                    .map_err(|_| err("a selected position lies outside the gathered blocks"))?
                    * BLOCK_SIZE
                    + p % BLOCK_SIZE;
                mask[i * len + col] = 0.0;
            }
        }
    }
    let mask = Tensor::<4>::from_data(TensorData::new(mask, [1, 1, t, len]), device);
    Ok((blocks, mask))
}
