//! The DFlash 2 block drafter on the GPU ([`GpuDflash`]): the arithmetic of
//! the CPU drafter ([`DflashNet`], see [`dflash2`](super::super::dflash2) for
//! the convolutions and the selector) on the engine's own kernels, for a
//! target that runs whole on this device.
//!
//! # Context ring
//!
//! A committed position's K/V depends only on its feature rows (the target
//! layers' rows, [`Hidden::Layers`]), so [`GpuTransformer::dflash_observe`]
//! projects them as they arrive: `fc`, the encoder norm, then each layer's
//! stacked Q/K/V projection and [`paged_kernel::attn_prep`] (the K norm, the
//! RoPE and the writes, one launch). The ring of a layer is a pair of paged
//! pools `[cap / 16, n_kv_head, 16, head_dim]`, position `p` in slot `p %
//! cap`; it holds the positions `lo..hi` as on the CPU, and `cap` is the
//! widest window plus a block, rounded up to whole blocks (2,064 for Qwen4's
//! drafter), so that a draft's own rows never overwrite a position a window
//! still reads.
//!
//! # A draft
//!
//! [`GpuTransformer::dflash_draft`] runs one block of `block_size` rows
//! whatever the number of drafts wanted (one shape, one set of compiled
//! kernels; a causal block's rows past the drafts change none before them):
//! the pending token's embedding, then the mask token's (kept on the
//! device). A layer is a handful of launches: the norms, the convolutions and
//! the MLP's gate ([`dflash_kernel`](super::super::dflash_kernel)), the
//! stacked projections, [`paged_kernel::attn_prep`], which also writes the
//! block's K/V into the ring past the held positions, and the paged decode
//! kernel, every row reading its window and the block rows up to itself
//! through a block table built on the host. The draft rows' final norm goes
//! through the rows [`DraftScorer`] ranks; the best `top_k` of each row are
//! selected on the device ([`select_topk`]) and read back with their logits
//! and the selector rows in one transfer, and the selector walks them on the
//! host. The GPU drafter runs causal drafters only (DFlash 2 is).
//!
//! # Memory
//!
//! The drafter's weights in the file's types (Qwen4's: about 285 MB at
//! `Q8_0` for its five layers, `fc` and the selector's projection), the draft
//! rows [`DraftScorer`] holds, and the selector's codebooks in host memory
//! (two `[vocab, rank]` tables, 135 MB at `Q8_0`). Per fork (one per state
//! slot): the ring, `2 * 4 * layers * n_kv_head * head_dim * cap` bytes (21
//! MB for Qwen4's drafter), and for a list its context rows.

use std::sync::{Arc, Mutex, PoisonError};

use burn::tensor::{Int, Tensor, TensorData};

use super::super::cpu::LayerSet;
use super::super::cpu::dflash::{ENC_NORM, FC, Geometry, check_target, read_geometry};
use super::super::dflash_kernel as dk;
use super::super::dflash2::{SELECTOR_PROJ, Selector, SelectorInputs, conv_base_name, conv_name};
use super::super::layout::name;
use super::super::paged::BLOCK_SIZE;
use super::super::paged_kernel::{self, AttnPrep, PagedCall};
use super::super::rope::{RopeKind, RopeSpec};
use super::super::topk_kernel::select_topk;
use super::draft_rows::{DraftScorer, DraftState};
use super::{GpuTransformer, RopeRows, Weight, WeightReader, err, finish_upload, linear, read_f32};
use crate::error::CucaError;
use crate::provider::local::DraftVocab;
use crate::provider::local::gguf;

#[cfg(doc)]
use super::super::cpu::{Hidden, dflash::DflashNet};

/// A window's block tables `[rows, blocks]` and attended ranges `[rows * 2]`
/// for [`paged_kernel::decode`].
type BlockTables = (Tensor<2, Int>, Tensor<1, Int>);

/// One two-tap grouped dynamic convolution of a layer.
struct Conv {
    /// `[4 * groups, n_embd]`.
    proj: Weight,
    /// `[4, n_embd]`: the prepare half's taps on the row and the row before,
    /// then the finish half's.
    base: Tensor<2>,
}

/// One drafter layer on the device.
struct Layer {
    attn_norm: Tensor<1>,
    /// The Q, K and V rows, one after the other.
    qkv: Weight,
    q_norm: Tensor<1>,
    k_norm: Tensor<1>,
    o: Weight,
    ffn_norm: Tensor<1>,
    /// The gate rows, then the up rows.
    gate_up: Weight,
    down: Weight,
    window: Option<usize>,
    /// Around the attention, then around the MLP.
    conv: [Conv; 2],
}

/// The weights of a GPU DFlash 2 drafter, shared by every fork of it.
struct Weights {
    geo: Geometry,
    layers_set: LayerSet,
    /// Floats of one feature row: `features.len() * target n_embd`.
    feature_width: usize,
    fc: Weight,
    enc_norm: Tensor<1>,
    out_norm: Tensor<1>,
    layers: Vec<Layer>,
    conv_group: usize,
    sel_proj: Weight,
    selector: Selector,
    top_k: usize,
    scorer: DraftScorer,
    /// The mask token's embedding, the block's rows after the first:
    /// `[block_size - 1, n_embd]`.
    mask_rows: Tensor<2>,
    /// Token ids the target never emits (never a candidate), sorted.
    suppressed: Vec<u32>,
    rope: RopeSpec,
    /// RoPE cos and sin, `half` values per position up to the context
    /// length plus a block (the CPU drafter's tables).
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// Ring slots, whole blocks.
    cap: usize,
    /// Target vocabulary.
    vocab: usize,
}

/// One layer's ring: the K and V pools `[cap / 16, n_kv_head, 16,
/// head_dim]`.
type Ring = (Tensor<4>, Tensor<4>);

/// What one sequence's drafts rank, and the vocabulary-wide row the
/// selector hands to `pick` (`-inf` between steps).
struct Ranking {
    draft: DraftState,
    buf: Vec<f32>,
}

/// A DFlash 2 drafter on the GPU and its context ring; see the [module
/// docs](self).
pub(crate) struct GpuDflash {
    w: Arc<Weights>,
    /// Per layer; a draft writes its block's rows past the held positions,
    /// so it takes the pools out (one handle, written in place).
    rings: Mutex<Vec<Option<Ring>>>,
    /// The held positions are `lo..hi`.
    lo: usize,
    hi: usize,
    ranking: Mutex<Ranking>,
}

impl GpuDflash {
    /// The target layers whose rows the drafter reads, as the set to ask a
    /// forward pass for.
    pub(crate) fn features(&self) -> LayerSet {
        self.w.layers_set
    }

    /// Floats of one feature row.
    pub(crate) fn feature_width(&self) -> usize {
        self.w.feature_width
    }

    /// The positions the ring holds, as `lo..hi`.
    #[cfg(test)]
    pub(crate) fn held(&self) -> (usize, usize) {
        (self.lo, self.hi)
    }

    /// Keep the positions below `shared` and forget the rest;
    /// `truncate(0)` forgets everything, a list's context rows included.
    pub(crate) fn truncate(&mut self, shared: usize) {
        self.hi = self.hi.min(shared);
        self.lo = self.lo.min(self.hi);
        if shared == 0 {
            DraftScorer::reset(
                &mut self
                    .ranking
                    .get_mut()
                    .unwrap_or_else(PoisonError::into_inner)
                    .draft,
            );
        }
    }

    /// A drafter over the same weights with an empty ring of its own.
    pub(crate) fn fork(&self) -> Result<Self, CucaError> {
        Ok(Self::fresh(Arc::clone(&self.w), &self.w.mask_rows.device()))
    }

    /// An empty ring over `w`.
    fn fresh(w: Arc<Weights>, device: &burn::tensor::Device) -> Self {
        let g = &w.geo;
        let pool = || {
            Tensor::zeros(
                [w.cap / BLOCK_SIZE, g.n_kv_head, BLOCK_SIZE, g.head_dim],
                device,
            )
        };
        let rings = (0..w.layers.len())
            .map(|_| Some((pool(), pool())))
            .collect();
        Self {
            rings: Mutex::new(rings),
            lo: 0,
            hi: 0,
            ranking: Mutex::new(Ranking {
                draft: w.scorer.state(),
                buf: vec![f32::NEG_INFINITY; w.vocab],
            }),
            w,
        }
    }
}

impl Weights {
    /// The RoPE rows of the positions `start..start + t`.
    fn rope_rows(&self, start: usize, t: usize, device: &burn::tensor::Device) -> RopeRows {
        let half = self.rope.n_dims / 2;
        let range = start * half..(start + t) * half;
        let rows = |v: &[f32]| {
            Tensor::from_data(
                TensorData::new(v[range.clone()].to_vec(), [1, 1, t, half]),
                device,
            )
        };
        RopeRows {
            cos: rows(&self.cos),
            sin: rows(&self.sin),
        }
    }

    /// The ring slots `[t]` of the positions `start..start + t`.
    fn slots(&self, start: usize, t: usize, device: &burn::tensor::Device) -> Tensor<1, Int> {
        // Slots are below the ring's size, which fits an i32.
        let slots: Vec<i32> = (start..start + t).map(|p| (p % self.cap) as i32).collect();
        Tensor::from_data(TensorData::new(slots, [t]), device)
    }

    /// [`attn_prep`](paged_kernel::attn_prep) of the stacked projection rows
    /// `y [t, (n_head + 2 n_kv) head_dim]` of layer `il` at the RoPE rows
    /// `rope_rows`, its K/V written into `ring` at `dest`: the query heads
    /// `[t, n_head, head_dim]` and the ring.
    fn prep(
        &self,
        il: usize,
        y: Tensor<2>,
        rope_rows: &RopeRows,
        ring: Ring,
        dest: Tensor<1, Int>,
    ) -> (Tensor<3>, Ring) {
        let g = &self.geo;
        let l = &self.layers[il];
        let d = g.head_dim;
        let call = AttnPrep {
            rows: y.dims()[0],
            n_head: g.n_head,
            n_kv: g.n_kv_head,
            d,
            q_stride: d,
            k_at: g.n_head * d,
            v_at: (g.n_head + g.n_kv_head) * d,
            eps: g.eps,
            q_norm: true,
            k_norm: true,
            rotate: true,
            n_dims: self.rope.n_dims,
            neox: true,
        };
        let (q, k, v) = paged_kernel::attn_prep(
            y,
            l.q_norm.clone(),
            l.k_norm.clone(),
            rope_rows.cos.clone(),
            rope_rows.sin.clone(),
            ring.0,
            ring.1,
            dest,
            &call,
        );
        (q, (k, v))
    }

    /// The block tables `[rows, blocks]` and ranges `[rows * 2]` of a block
    /// of `rows` rows at positions `len..` in a layer of window `window`, the
    /// ring holding `lo..len` and the block's own rows: row `i` reads the
    /// positions from `max(lo, len + i - window + 1)` to itself, through the
    /// ring's blocks from the one that holds the first.
    fn block_tables(
        &self,
        lo: usize,
        len: usize,
        rows: usize,
        window: Option<usize>,
        device: &burn::tensor::Device,
    ) -> BlockTables {
        let spans: Vec<(usize, usize)> = (0..rows)
            .map(|i| {
                let q = len + i;
                let from = window.map_or(lo, |w| lo.max((q + 1).saturating_sub(w)));
                (from, q + 1)
            })
            .collect();
        let blocks =
            |(from, to): (usize, usize)| (to - from + from % BLOCK_SIZE).div_ceil(BLOCK_SIZE);
        let width = spans.iter().map(|&s| blocks(s)).max().unwrap_or(1);
        let n_blocks = self.cap / BLOCK_SIZE;
        let mut table = vec![0i32; rows * width];
        let mut range = Vec::with_capacity(rows * 2);
        for (i, &(from, to)) in spans.iter().enumerate() {
            let start = from - from % BLOCK_SIZE;
            for (m, id) in table[i * width..i * width + blocks((from, to))]
                .iter_mut()
                .enumerate()
            {
                // Block ids are below the ring's size, which fits an i32.
                *id = ((start / BLOCK_SIZE + m) % n_blocks) as i32;
            }
            range.extend([(from - start) as i32, (to - start) as i32]);
        }
        (
            Tensor::from_data(TensorData::new(table, [rows, width]), device),
            Tensor::from_data(TensorData::new(range, [rows * 2]), device),
        )
    }
}

impl GpuTransformer {
    /// Load the DFlash 2 drafter in the file `content` for this model, whose
    /// own file is `trunk` (the LM head rows a draft ranks, `vocab`) and
    /// whose positions go up to `context_length`.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] for a plain DFlash drafter or a non-causal one
    /// (they run on the CPU only), a model split across devices or stages,
    /// or a draft vocabulary list that does not fit; [`CucaError::Provider`]
    /// for a drafter that does not fit this model or a missing tensor.
    pub(crate) fn load_dflash(
        &self,
        content: &gguf::Content,
        trunk: &gguf::Content,
        context_length: usize,
        vocab: &DraftVocab,
    ) -> Result<GpuDflash, CucaError> {
        let geo = read_geometry(&content.metadata)?;
        let Some(spec) = geo.dflash2 else {
            return Err(CucaError::Config(
                "the DFlash and DSpine drafters run on the CPU only: on a GPU only DFlash 2 runs"
                    .into(),
            ));
        };
        if (0..geo.windows.len()).any(|il| !geo.causal(il)) {
            return Err(CucaError::Config(
                "a DFlash 2 drafter whose block attends both ways runs on the CPU only".into(),
            ));
        }
        let w0 = &self.weights[0];
        let hp = &w0.hp;
        if self.weights.len() > 1 || self.range.first != 0 || self.range.end != hp.n_layer {
            return Err(CucaError::Config(
                "the DFlash 2 drafter needs the whole model on one device".into(),
            ));
        }
        check_target(&geo, hp.n_embd, hp.n_layer, self.vocab, hp.gated.is_some())?;
        if geo.head_dim > paged_kernel::MAX_PREP_DIM {
            return Err(err(format!(
                "the DFlash 2 drafter's heads of {} exceed the GPU's {}",
                geo.head_dim,
                paged_kernel::MAX_PREP_DIM
            )));
        }
        let layers_set = LayerSet::new(geo.features.iter().copied())
            .ok_or_else(|| err("the DFlash drafter reads a layer beyond the 128th"))?;
        let device = w0.device.clone();
        let scorer = {
            let mut reader = WeightReader::open(trunk, &device, None);
            self.draft_scorer(&mut reader, trunk, vocab)?
        };
        let suppressed =
            crate::provider::local::tokenizer::suppressed_from_gguf(&trunk.metadata, self.vocab)?;

        let mut reader = WeightReader::open(content, &device, None);
        let n = geo.n_embd;
        let feature_width = geo.features.len() * hp.n_embd;
        let (qd, kd, ff) = (
            geo.n_head * geo.head_dim,
            geo.n_kv_head * geo.head_dim,
            geo.n_ff,
        );
        // Matrices of one input as one weight (one launch); they must share a
        // dtype.
        let stacked = |reader: &mut WeightReader<'_>,
                       parts: &[(&str, usize)]|
         -> Result<Weight, CucaError> {
            reader.stacked(parts, n)?.ok_or_else(|| {
                err(format!(
                    "the drafter's {} are stored in different types: the GPU drafter reads them as one matrix",
                    parts.iter().map(|p| p.0).collect::<Vec<_>>().join(", ")
                ))
            })
        };
        let mut layers = Vec::with_capacity(geo.windows.len());
        for (il, &window) in geo.windows.iter().enumerate() {
            let w = |part: &str| name::blk(il, part);
            let conv = |reader: &mut WeightReader<'_>, ffn: bool| -> Result<Conv, CucaError> {
                Ok(Conv {
                    proj: reader.matrix(&conv_name(il, ffn), 4 * n / spec.conv_group, n)?,
                    base: reader
                        .vector(&conv_base_name(il, ffn), 4 * n)?
                        .reshape([4, n]),
                })
            };
            let conv = [conv(&mut reader, false)?, conv(&mut reader, true)?];
            layers.push(Layer {
                attn_norm: reader.vector(&w(name::ATTN_NORM), n)?,
                qkv: stacked(
                    &mut reader,
                    &[
                        (&w(name::ATTN_Q), qd),
                        (&w(name::ATTN_K), kd),
                        (&w(name::ATTN_V), kd),
                    ],
                )?,
                q_norm: reader.vector(&w(name::ATTN_Q_NORM), geo.head_dim)?,
                k_norm: reader.vector(&w(name::ATTN_K_NORM), geo.head_dim)?,
                o: reader.matrix(&w(name::ATTN_OUTPUT), n, qd)?,
                ffn_norm: reader.vector(&w(name::FFN_NORM), n)?,
                gate_up: stacked(
                    &mut reader,
                    &[(&w(name::FFN_GATE), ff), (&w(name::FFN_UP), ff)],
                )?,
                down: reader.matrix(&w(name::FFN_DOWN), n, ff)?,
                window,
                conv,
            });
        }
        let fc = reader.matrix(FC, n, feature_width)?;
        let enc_norm = reader.vector(ENC_NORM, n)?;
        let out_norm = reader.vector(name::OUTPUT_NORM, n)?;
        let sel_proj = reader.matrix(SELECTOR_PROJ, spec.rank, n)?;
        let selector = Selector::open(content, &spec, self.vocab)?;
        let masks = vec![geo.mask_token; geo.block_size - 1];
        let mask_rows = Tensor::from_data(
            TensorData::new(self.embedding_rows(&masks)?, [masks.len(), n]),
            &device,
        );
        let rope = RopeSpec::plain(RopeKind::Neox, geo.rope_dims, geo.rope_base);
        let table = rope.tables(None, context_length + geo.block_size);
        // The widest window and a block, in whole blocks.
        let reach = geo
            .windows
            .iter()
            .map(|w| w.unwrap_or(context_length))
            .max()
            .unwrap_or(1)
            .min(context_length);
        let cap = (reach + geo.block_size).next_multiple_of(BLOCK_SIZE);
        let w = Arc::new(Weights {
            layers_set,
            feature_width,
            fc,
            enc_norm,
            out_norm,
            layers,
            conv_group: spec.conv_group,
            sel_proj,
            selector,
            top_k: spec.top_k,
            scorer,
            mask_rows,
            suppressed,
            rope,
            cos: table.cos,
            sin: table.sin,
            cap,
            vocab: self.vocab,
            geo,
        });
        let net = GpuDflash::fresh(w, &device);
        finish_upload([&device])?;
        Ok(net)
    }

    /// Cache the context of the positions `pos..`: `feats` holds one
    /// feature row per position, the tokens being `tokens` (a list's context
    /// rows take the ones it lacks). Rows that would leave the ring at once
    /// are not projected; the held range follows the CPU drafter's rules.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a length that is not whole rows,
    /// positions beyond the context or a failed row read.
    pub(crate) fn dflash_observe(
        &self,
        net: &mut GpuDflash,
        pos: usize,
        tokens: &[u32],
        feats: &[f32],
    ) -> Result<(), CucaError> {
        let w = Arc::clone(&net.w);
        let g = &w.geo;
        let width = w.feature_width;
        if feats.is_empty() || !feats.len().is_multiple_of(width) {
            return Err(err(format!(
                "DFlash observe: {} floats are not whole rows of {width}",
                feats.len()
            )));
        }
        let rows = feats.len() / width;
        let half = w.rope.n_dims / 2;
        if pos + rows + g.block_size > w.cos.len() / half {
            return Err(err(format!(
                "DFlash observe: positions up to {} exceed the context",
                pos + rows
            )));
        }
        let skip = rows.saturating_sub(w.cap - g.block_size);
        let first = pos + skip;
        let m = rows - skip;
        let device = &self.weights[0].device;
        let x = self.upload(&feats[skip * width..], [m, width]);
        let c = dk::rms(linear(x, &w.fc), &w.enc_norm, g.eps);
        let rope_rows = w.rope_rows(first, m, device);
        let dest = w.slots(first, m, device);
        let rings = net.rings.get_mut().unwrap_or_else(PoisonError::into_inner);
        for (il, (l, ring)) in w.layers.iter().zip(rings.iter_mut()).enumerate() {
            let pools = ring
                .take()
                .ok_or_else(|| err("a DFlash ring lost its pools"))?;
            let (_, pools) = w.prep(
                il,
                linear(c.clone(), &l.qkv),
                &rope_rows,
                pools,
                dest.clone(),
            );
            *ring = Some(pools);
        }
        if pos < net.hi {
            net.hi = pos;
            net.lo = net.lo.min(pos);
        } else if pos > net.hi || net.hi == net.lo {
            net.lo = pos;
            net.hi = pos;
        }
        net.hi = pos + rows;
        net.lo = net.lo.max(net.hi.saturating_sub(w.cap - g.block_size));
        let ranking = net
            .ranking
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        w.scorer.note(&mut ranking.draft, tokens)
    }

    /// Propose at most `k` tokens after the pending token `first` of a
    /// sequence with `len` cached positions: one block pass, the draft rows'
    /// candidates, and the selector's walk, which hands each row's
    /// candidate scores to `pick` (see the [module docs](self)). Empty when
    /// the ring does not hold every position below `len` or `k` is zero.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a failed pass or row read.
    pub(crate) fn dflash_draft(
        &self,
        net: &GpuDflash,
        first: u32,
        len: usize,
        k: usize,
        pick: &mut dyn FnMut(&mut [f32]) -> Option<u32>,
    ) -> Result<Vec<u32>, CucaError> {
        let Some(normed) = self.dflash_block(net, first, len, k)? else {
            return Ok(Vec::new());
        };
        let w = &net.w;
        let mut ranking = net.ranking.lock().unwrap_or_else(PoisonError::into_inner);
        let Ranking { draft, buf } = &mut *ranking;
        let (cands, hs) = self.dflash_candidates(w, draft, normed)?;
        w.selector.walk(first, &cands, &hs, buf, pick)
    }

    /// [`GpuTransformer::dflash_candidates`] of a draft of `k` tokens after
    /// `first` (tests: compared with the CPU drafter's).
    #[cfg(test)]
    pub(crate) fn dflash_inputs(
        &self,
        net: &GpuDflash,
        first: u32,
        len: usize,
        k: usize,
    ) -> Result<SelectorInputs, CucaError> {
        let normed = self
            .dflash_block(net, first, len, k)?
            .ok_or_else(|| err("nothing to draft from"))?;
        let mut ranking = net.ranking.lock().unwrap_or_else(PoisonError::into_inner);
        self.dflash_candidates(&net.w, &mut ranking.draft, normed)
    }

    /// The final-norm rows `[k, n_embd]` of the draft rows of a block after
    /// `first` at positions `len..` (`k` capped at the block's drafts);
    /// `None` when there is nothing to draft (see
    /// [`GpuTransformer::dflash_draft`]).
    fn dflash_block(
        &self,
        net: &GpuDflash,
        first: u32,
        len: usize,
        k: usize,
    ) -> Result<Option<Tensor<2>>, CucaError> {
        let w = &net.w;
        let g = &w.geo;
        let k = k.min(g.block_size - 1);
        if k == 0 || len == 0 || net.hi != len || net.lo >= net.hi {
            return Ok(None);
        }
        let rows = g.block_size;
        let device = &self.weights[0].device;
        let (eps, group) = (g.eps, w.conv_group);
        let first_row = self.upload(&self.embedding_rows(&[first])?, [1, g.n_embd]);
        let mut x = Tensor::cat(vec![first_row, w.mask_rows.clone()], 0);
        let rope_rows = w.rope_rows(len, rows, device);
        let dest = w.slots(len, rows, device);
        let call = PagedCall {
            scale: 1.0 / (g.head_dim as f32).sqrt(),
            v_width: None,
        };
        // The block tables of each window, built once.
        let mut tables: Vec<(Option<usize>, BlockTables)> = Vec::new();
        let mut rings = net.rings.lock().unwrap_or_else(PoisonError::into_inner);
        for (il, (l, ring)) in w.layers.iter().zip(rings.iter_mut()).enumerate() {
            let (table, range) = match tables.iter().find(|(win, _)| *win == l.window) {
                Some((_, t)) => t.clone(),
                None => {
                    let t = w.block_tables(net.lo, len, rows, l.window, device);
                    tables.push((l.window, t.clone()));
                    t
                }
            };
            let [ca, cf] = &l.conv;
            let h = dk::rms(x.clone(), &l.attn_norm, eps);
            let da = linear(h.clone(), &ca.proj);
            let a = dk::conv(h, &da, &ca.base, None, group, 0);
            let pools = ring
                .take()
                .ok_or_else(|| err("a DFlash ring lost its pools"))?;
            let (q, pools) = w.prep(il, linear(a, &l.qkv), &rope_rows, pools, dest.clone());
            let attn =
                paged_kernel::decode(q, pools.0.clone(), pools.1.clone(), table, range, &call)
                    .reshape([rows, g.n_head * g.head_dim]);
            *ring = Some(pools);
            x = dk::conv(linear(attn, &l.o), &da, &ca.base, Some(x), group, 1);
            let h = dk::rms(x.clone(), &l.ffn_norm, eps);
            let df = linear(h.clone(), &cf.proj);
            let a = dk::conv(h, &df, &cf.base, None, group, 0);
            let mlp = dk::glu(linear(a, &l.gate_up));
            x = dk::conv(linear(mlp, &l.down), &df, &cf.base, Some(x), group, 1);
        }
        Ok(Some(dk::rms(x.narrow(0, 1, k), &w.out_norm, eps)))
    }

    /// The candidates of the draft rows `normed [k, n_embd]` (each row's best
    /// `top_k` ranked tokens with their logits) and their selector rows `[k,
    /// rank]`, read back in one transfer.
    fn dflash_candidates(
        &self,
        w: &Weights,
        draft: &mut DraftState,
        normed: Tensor<2>,
    ) -> Result<SelectorInputs, CucaError> {
        let k = normed.dims()[0];
        let added = DraftScorer::take_round(draft);
        let (logits, ids) = w.scorer.logits(self, draft, normed.clone(), added)?;
        let [_, ranked] = logits.dims();
        // A suppressed token is dropped from the selection, which takes as
        // many more as could be dropped.
        let want = (w.top_k + w.suppressed.len()).min(ranked);
        let sel = select_topk(logits.clone(), want);
        let vals = logits.gather(1, sel.clone().clamp_min(0));
        let h = linear(normed, &w.sel_proj);
        let rank = h.dims()[1];
        let out = read_f32(
            Tensor::cat(vec![sel.float(), vals, h], 1),
            "DFlash 2 candidates",
        )?;
        let stride = 2 * want + rank;
        let mut cands = Vec::with_capacity(k);
        let mut hs = Vec::with_capacity(k * rank);
        for row in out.chunks_exact(stride) {
            let mut c: Vec<(u32, f32)> = row[..want]
                .iter()
                .zip(&row[want..2 * want])
                .filter(|&(&i, _)| i >= 0.0)
                .map(|(&i, &v)| {
                    // An index below the vocabulary is exact in an f32.
                    let i = i as usize;
                    (ids.as_ref().map_or(i as u32, |ids| ids[i]), v)
                })
                .filter(|(id, _)| w.suppressed.binary_search(id).is_err())
                .collect();
            c.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            c.truncate(w.top_k);
            cands.push(c);
            hs.extend_from_slice(&row[2 * want..]);
        }
        Ok((cands, hs))
    }
}
