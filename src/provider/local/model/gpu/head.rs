//! The multi-token-prediction head of a gated-residual trunk (`qwen4exp`) on
//! the GPU: the arithmetic of the CPU head ([`NextnHead`], whose module docs
//! describe the pairs, the cache and the draft chain) on the engine's own
//! kernels.
//!
//! The head block runs as a model of one layer ([`Weights`] over the head's
//! hyperparameters, its block owning its K/V as layer 0): the gated sites,
//! the attention (the projections, norms, RoPE and K/V writes, the decode
//! kernel, the sparse selection over its index rows) and the experts are the
//! trunk's code. Its cache is a paged pool of its own, K/V and index rows,
//! over an identity block table of `capacity` slots (the context length):
//! slot `s` holds the pair `pairs[s]` at RoPE position `pairs[s] + 1`
//! ([`PassSeq::rope`]), and a sparse layer ranks the slots, as the CPU head
//! does. Committing a chunk of trunk rows ([`GpuTransformer::head_observe`])
//! runs the input projection, the attention site and the K/V and index
//! projections only (a single layer's entry depends on its own input), in
//! pieces small enough for the matrix-vector kernel. A draft step
//! ([`GpuTransformer::head_draft`]) runs the whole block on one row, then
//! the head site and the draft rows of the LM head; the residual stream it
//! hands to the next step stays on the device, so a step reads back its
//! logits only.
//!
//! # Draft rows
//!
//! What a step ranks follows [`DraftVocab`] ([`draft_rows`](super::draft_rows)):
//! the first 65,536 token ids (the default, as on the CPU), every id, or a
//! list's rows and the conversation's own tokens it lacks. A list step's
//! logits go to `pick` in a vocabulary-wide buffer, `-inf` outside the
//! ranked rows, so an index is a token id.
//!
//! # Memory
//!
//! The block's weights as the trunk holds a layer's (its experts in one
//! pool), the projections and the head site, and the draft rows in the
//! dense kernels' layout: 65,536 rows of the LM head by default (151 MB for
//! Qwen4-35B-A3B's Q8_0 head), none for the whole vocabulary, or the list's
//! rows (244 MB for the 106,056 ids of the shipped Qwen 4 list). Per fork
//! (one per state slot): the K/V and index pools of `capacity` slots, one
//! RoPE position per slot, and for a list the context rows (`4 * 512 *
//! n_embd` bytes) and the vocabulary-wide logits buffer.

use std::sync::{Arc, Mutex, PoisonError};

use burn::tensor::{Tensor, TensorData};

use super::super::cpu::pairs::PairLog;
use super::super::layout::{LayerLayout, name};
use super::super::paged::{BlockTable, KvLayout};
use super::super::split::LayerRange;
use super::super::tp::Tp;
use super::draft_rows::{DraftScorer, DraftState};
use super::gated::GSite;
use super::{
    GEMV_ROWS, GpuTransformer, KvLayers, Mixer, PassKv, PassSeq, Weight, WeightReader, Weights,
    alloc_pools, err, finish_upload, linear, load_layer, read_f32, rms,
};
use crate::error::CucaError;
use crate::provider::local::DraftVocab;
use crate::provider::local::gguf;

#[cfg(doc)]
use super::super::cpu::NextnHead;

/// The weights of a head, shared by every fork of it.
struct HeadWeights {
    /// The head block as a model of one layer.
    model: Weights,
    /// `nextn.eh_proj`: the embedding and one stream to that stream.
    eh_proj: Weight,
    enorm: Tensor<1>,
    /// Over the whole residual row.
    hnorm: Tensor<1>,
    /// `nextn.hc_head_*`: the stream to the row the LM head reads.
    site: GSite,
    /// The head's cache: its K/V group and its index group.
    layout: KvLayout,
    /// The identity block table of every group.
    tables: Vec<BlockTable>,
    /// The rows a draft step ranks.
    scorer: DraftScorer,
    /// Floats of the residual row a pair carries.
    width: usize,
    capacity: usize,
}

/// The state of one fork that a draft writes through a shared reference.
struct HeadCache {
    kv: KvLayers,
    /// The RoPE position of every slot: its pair index plus one.
    pos: Vec<u32>,
    /// A list's context rows.
    draft: DraftState,
    /// The logits a list step hands to `pick`, one per token id, `-inf`
    /// outside the ranked rows (restored after every step).
    buf: Vec<f32>,
}

/// A multi-token-prediction head on the GPU and its cache; see the [module
/// docs](self).
pub(crate) struct GpuNextnHead {
    w: Arc<HeadWeights>,
    cache: Mutex<HeadCache>,
    log: PairLog,
}

impl GpuNextnHead {
    /// Number of committed pairs (K/V slots in use).
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.log.pairs.len()
    }

    /// See [`PairLog::truncate`]; `truncate(0)` also forgets a list's
    /// context rows (a new conversation).
    pub(crate) fn truncate(&mut self, shared: usize) {
        self.log.truncate(shared);
        if shared == 0 {
            DraftScorer::reset(&mut self.cache_mut().draft);
        }
    }

    /// A head over the same weights with an empty cache of its own: what a
    /// second sequence needs when it is drafted for beside this one.
    pub(crate) fn fork(&self) -> Result<Self, CucaError> {
        Ok(Self {
            w: Arc::clone(&self.w),
            cache: Mutex::new(HeadCache::new(&self.w)?),
            log: PairLog::new(self.w.capacity),
        })
    }

    fn cache_mut(&mut self) -> &mut HeadCache {
        self.cache.get_mut().unwrap_or_else(PoisonError::into_inner)
    }
}

impl HeadCache {
    /// Zeroed pools and no context rows.
    fn new(w: &HeadWeights) -> Result<Self, CucaError> {
        let m = &w.model;
        let kv = alloc_pools(
            &m.hp,
            &w.layout,
            &m.device,
            LayerRange { first: 0, end: 1 },
            &[],
        )?;
        Ok(Self {
            kv,
            pos: vec![0; w.capacity],
            draft: w.scorer.state(),
            buf: w.scorer.pick_buffer(),
        })
    }
}

impl GpuTransformer {
    /// Load the multi-token-prediction head of this model from its GGUF file
    /// (index `content`): the first prediction block, block `n_layer`, with
    /// the draft rows `vocab` selects.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when the file declares no prediction block or
    /// lacks one of its tensors, or the block is not an attention block;
    /// [`CucaError::Config`] for a head that is not a gated-residual one (the
    /// Qwen 3.5 heads run on the CPU), a model split across devices or
    /// stages, or a draft vocabulary list that does not fit the model;
    /// [`CucaError::Io`] for a list file that cannot be read.
    pub(crate) fn load_head(
        &self,
        content: &gguf::Content,
        vocab: &DraftVocab,
    ) -> Result<GpuNextnHead, CucaError> {
        let w0 = &self.weights[0];
        let hp = &w0.hp;
        let Some(spec) = &hp.nextn else {
            return Err(err(format!(
                "this `{arch}` file has no in-trunk multi-token-prediction head (`{arch}.nextn_predict_layers` is {n}, or the architecture embeds none); use a separate drafter file instead",
                arch = hp.arch.name(),
                n = hp.nextn_predict_layers
            )));
        };
        if !hp.behavior.gated_residual || hp.moe_ext.is_some() {
            return Err(CucaError::Config(format!(
                "the in-trunk head of `{}` runs on the CPU only: on a GPU only the gated-residual head of `qwen4exp` runs",
                hp.arch.name()
            )));
        }
        if self.weights.len() > 1 || self.range.first != 0 || self.range.end != hp.n_layer {
            return Err(CucaError::Config(
                "the in-trunk head needs the whole model on one device".into(),
            ));
        }
        let gs = hp
            .gated
            .ok_or_else(|| err("gated sites without a gated residual spec"))?;
        let il = hp.n_layer;
        let n_embd = hp.n_embd;
        let width = gs.streams * n_embd;
        let device = w0.device.clone();
        let layout = LayerLayout::read(hp, il, spec, content)?;
        let mut reader = WeightReader::open(content, &device, None);
        let block = load_layer(&mut reader, hp, Tp::SOLO, il, spec, &layout, None)?;
        if !matches!(block.mixer, Mixer::Attention(_)) || block.gated.is_none() {
            return Err(err(
                "the multi-token-prediction block must be a gated attention block",
            ));
        }
        let blk = |part: &str| name::blk(il, part);
        let eh_proj = reader.matrix(&blk(name::NEXTN_EH_PROJ), n_embd, 2 * n_embd)?;
        let enorm = reader.vector(&blk(name::NEXTN_ENORM), n_embd)?;
        let hnorm = reader.vector(&blk(name::NEXTN_HNORM), width)?;
        let site = super::gated::load_head_site(
            &mut reader,
            hp,
            [
                &blk(name::NEXTN_HC_HEAD_NORM),
                &blk(name::NEXTN_HC_HEAD_DOWN),
                &blk(name::NEXTN_HC_HEAD_UP),
            ],
        )?;

        let scorer = self.draft_scorer(&mut reader, content, vocab)?;

        // The block as a model of one layer that owns its K/V.
        let mut hhp = hp.clone();
        let mut lspec = spec.clone();
        lspec.kv_source = 0;
        hhp.layers = vec![lspec];
        hhp.n_layer = 1;
        hhp.ngram = None;
        hhp.nextn = None;
        let capacity = self.context_length;
        let kv_layout = KvLayout::new(&hhp, capacity, 1, capacity, capacity);
        let tables = kv_layout
            .blocks
            .iter()
            // Block ids are below the pool size, which fits a u32.
            .map(|&n| (0..n as u32).collect())
            .collect();
        let w = Arc::new(HeadWeights {
            model: Weights {
                hp: hhp,
                device: device.clone(),
                ple: None,
                layers: vec![block],
                first: 0,
                end: 1,
                head: None,
                ropes: w0.ropes.clone(),
                hyper: None,
                table: None,
            },
            eh_proj,
            enorm,
            hnorm,
            site,
            layout: kv_layout,
            tables,
            scorer,
            width,
            capacity,
        });
        let cache = HeadCache::new(&w)?;
        finish_upload([&device])?;
        Ok(GpuNextnHead {
            cache: Mutex::new(cache),
            log: PairLog::new(capacity),
            w,
        })
    }

    /// Commit the trunk rows `tokens[i]` at positions `pos + i`, whose
    /// residual rows (the stream entering the head site, [`Hidden::Residual`](super::super::cpu::Hidden))
    /// are `hidden`: every row is paired with its successor token, the tail
    /// with `tokens[0]` when it sits at `pos - 1`, and the last row becomes
    /// the tail; pairs with an index at or above the first new one are
    /// replaced. A list's context rows take the tokens it lacks.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for mismatched lengths, a full cache or a
    /// failed projection or file read.
    pub(crate) fn head_observe(
        &self,
        head: &mut GpuNextnHead,
        pos: usize,
        tokens: &[u32],
        hidden: &[f32],
    ) -> Result<(), CucaError> {
        let w = Arc::clone(&head.w);
        let (first, rows, ids) = head.log.begin("head", w.width, pos, tokens, hidden)?;
        let slot = head.log.pairs.len();
        let cache = head.cache.get_mut().unwrap_or_else(PoisonError::into_inner);
        for (i, at) in cache.pos[slot..slot + ids.len()].iter_mut().enumerate() {
            // Positions are below the context length, which fits a u32.
            *at = (first + 1 + i) as u32;
        }
        // In chunks whose projections stay on the matrix-vector kernel (a
        // pair is one row per stream there): a longer call would expand the
        // weights for a matmul, and a matmul of a new shape autotunes.
        let chunk = (GEMV_ROWS * w.model.hp.n_embd / w.width).max(1);
        for (c, part) in ids.chunks(chunk).enumerate() {
            let (at, m) = (c * chunk, part.len());
            let emb = self.embedding_rows(part)?;
            let h = &rows[at * w.width..(at + m) * w.width];
            let x = self.head_input(&w, emb, self.upload(h, [m, w.width]))?;
            self.head_store(&w, cache, x, slot + at)?;
        }
        w.scorer.note(&mut cache.draft, tokens)?;
        head.log.finish(first, ids.len(), w.width, pos, hidden);
        Ok(())
    }

    /// Draft at most `k` tokens after the pending token `first`: `hidden` is
    /// the trunk's residual row at its last cached position and `len` the
    /// number of cached positions (`first` sits at position `len`, not
    /// cached). Each step's logits go to `pick`, which chooses the token or
    /// ends the chain with `None`; the returned drafts are the tokens `pick`
    /// accepted. The steps write their K/V into the slots past the committed
    /// ones, which the next observe overwrites.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a bad `hidden` row, a full cache or a
    /// failed forward step.
    pub(crate) fn head_draft(
        &self,
        head: &GpuNextnHead,
        hidden: &[f32],
        first: u32,
        len: usize,
        k: usize,
        pick: &mut dyn FnMut(&mut [f32]) -> Option<u32>,
    ) -> Result<Vec<u32>, CucaError> {
        let w = &head.w;
        if len == 0 || hidden.len() != w.width {
            return Err(err(
                "head draft: needs the residual row of the last position",
            ));
        }
        let slot = head.log.reserve("head", k)?;
        let mut cache = head.cache.lock().unwrap_or_else(PoisonError::into_inner);
        let added = DraftScorer::take_round(&mut cache.draft);
        let m = &w.model;
        let lw = &m.layers[0];
        let g = lw
            .gated
            .as_deref()
            .ok_or_else(|| err("the head block has no gated sites"))?;
        let gs =
            m.hp.gated
                .ok_or_else(|| err("gated sites without a gated residual spec"))?;
        let mut h = self.upload(hidden, [1, w.width]);
        let mut token = first;
        let mut drafts = Vec::with_capacity(k);
        for step in 0..k {
            let at = slot + step;
            // Pair index `len - 1 + step`, at RoPE position one past it.
            cache.pos[at] = (len + step) as u32;
            let emb = self.embedding_rows(&[token])?;
            let x = self.head_input(w, emb, h)?;
            let pass = m.pass(
                None,
                &[PassSeq {
                    start: at,
                    t: 1,
                    slot: 0,
                    kv: PassKv::Trunk {
                        layout: &w.layout,
                        tables: &w.tables,
                    },
                    rope: Some(&cache.pos),
                }],
            )?;
            let (y, pending, _) =
                m.gated_layer(0, lw, g, x, None, &pass, &mut cache.kv, &mut [], false)?;
            // The next step reads the block's residual stream.
            let y = m.settle_gated(y, Some(pending))?;
            let normed = w.site.mix(y.clone(), gs, m.hp.eps).0;
            let Some(next) = self.score_draft(w, &mut cache, normed, added, pick)? else {
                break;
            };
            token = next;
            drafts.push(next);
            h = y;
        }
        Ok(drafts)
    }

    /// The head inputs `eh_proj(cat(enorm(emb), hnorm(h)))` of `m` pairs:
    /// `emb` holds the `m` embedding rows and `h` the `m` residual rows
    /// `[m, S * n_embd]`; `hnorm` runs over the whole row, then `eh_proj`
    /// maps the embedding and each stream to that stream: `[m, S * n_embd]`.
    fn head_input(
        &self,
        w: &HeadWeights,
        emb: Vec<f32>,
        h: Tensor<2>,
    ) -> Result<Tensor<2>, CucaError> {
        let hp = &w.model.hp;
        let d = hp.n_embd;
        let m = emb.len() / d;
        let s = w.width / d;
        let e = rms(self.upload(&emb, [m, d]), Some(&w.enorm), hp.eps);
        let h = rms(h, Some(&w.hnorm), hp.eps);
        let rows = Tensor::cat(
            vec![e.reshape([m, 1, d]).repeat_dim(1, s), h.reshape([m, s, d])],
            2,
        )
        .reshape([m * s, 2 * d]);
        Ok(linear(rows, &w.eh_proj).reshape([m, w.width]))
    }

    /// The K/V and index rows of the pairs whose head inputs are `x` into
    /// the slots from `slot`: the attention site, then the projections of
    /// [`Weights::attn_qkv`] (the queries are dropped).
    fn head_store(
        &self,
        w: &HeadWeights,
        cache: &mut HeadCache,
        x: Tensor<2>,
        slot: usize,
    ) -> Result<(), CucaError> {
        let m = &w.model;
        let lw = &m.layers[0];
        let (Mixer::Attention(aw), Some(g)) = (&lw.mixer, lw.gated.as_deref()) else {
            return Err(err("the head block is not a gated attention block"));
        };
        let gs =
            m.hp.gated
                .ok_or_else(|| err("gated sites without a gated residual spec"))?;
        let t = x.dims()[0];
        let h = g.attn_input(x, gs, m.hp.eps);
        let pass = m.pass(
            None,
            &[PassSeq {
                start: slot,
                t,
                slot: 0,
                kv: PassKv::Trunk {
                    layout: &w.layout,
                    tables: &w.tables,
                },
                rope: Some(&cache.pos),
            }],
        )?;
        m.attn_qkv(0, h, aw, &pass, &mut cache.kv, None)?;
        Ok(())
    }

    /// The draft rows' logits of the head site's output `normed [1,
    /// n_embd]`, handed to `pick` with one entry per token id (see the
    /// [module docs](self)); `added` ranks a list's added tier too.
    fn score_draft(
        &self,
        w: &HeadWeights,
        cache: &mut HeadCache,
        normed: Tensor<2>,
        added: bool,
        pick: &mut dyn FnMut(&mut [f32]) -> Option<u32>,
    ) -> Result<Option<u32>, CucaError> {
        let (logits, ids) = w.scorer.logits(self, &cache.draft, normed, added)?;
        let mut values = read_f32(logits, "draft logits")?;
        let Some(ids) = ids else {
            return Ok(pick(&mut values));
        };
        let buf = &mut cache.buf;
        for (&id, &v) in ids.iter().zip(&values) {
            buf[id as usize] = v;
        }
        let picked = pick(buf);
        for &id in &ids {
            buf[id as usize] = f32::NEG_INFINITY;
        }
        Ok(picked)
    }

    /// `values` as a `shape` tensor on the head's device.
    pub(super) fn upload(&self, values: &[f32], shape: [usize; 2]) -> Tensor<2> {
        Tensor::from_data(
            TensorData::new(values.to_vec(), shape),
            &self.weights[0].device,
        )
    }
}
