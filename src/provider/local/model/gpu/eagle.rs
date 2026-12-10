//! The EAGLE drafter of Mistral Small 4 (`mistral4-eagle`) on the GPU of
//! its target: the arithmetic of the CPU drafter
//! ([`EagleHead`](super::super::cpu::EagleHead), whose module docs describe
//! the pairs, the cache and the draft chain) on the engine's own kernels.
//!
//! The drafter's layers run as a model of their own ([`Weights`] over the
//! drafter's hyperparameters, each latent-attention layer owning its
//! cache): the latent attention ([`Weights::mla`]), the dense FFN and the
//! residual launches are the target's code. Its input is `eh_proj(cat(
//! embedding, hidden))` (the target's embedding row, no norm on either
//! half); its output goes through the drafter's `output_norm` and the
//! target's whole LM head, and the normed row is the next step's hidden
//! row, kept on the device, so a step reads back its logits only.
//!
//! The cache is a paged pool per layer over an identity block table of
//! `capacity` slots (the context length): slot `s` holds pair `pairs[s]` at
//! RoPE position `pairs[s]` ([`PassSeq::rope`]). Committing a chunk of
//! target rows ([`GpuTransformer::eagle_observe`]) runs every layer but the
//! last in full and only the last one's latent cache write
//! ([`Weights::mla_write`]), in pieces small enough for the matrix-vector
//! kernel. Per fork (one per state slot): the pools of `capacity` slots
//! and one RoPE position per slot.

use super::super::mtp::DraftPick;
use std::sync::{Arc, Mutex, PoisonError};

use burn::tensor::Tensor;

use super::super::arch::Arch;
use super::super::cpu::eagle_compat;
use super::super::cpu::pairs::PairLog;
use super::super::layout::{LayerLayout, name};
use super::super::paged::{BlockTable, KvLayout};
use super::super::read_hparams;
use super::super::split::LayerRange;
use super::super::tp::Tp;
use super::draft_rows::{DraftScorer, DraftState};
use super::{
    FfnWeights, GEMV_ROWS, GpuTransformer, KvLayers, Mixer, PassKv, PassSeq, Weight, WeightReader,
    Weights, alloc_pools, err, finish_upload, linear, load_layer, rms,
};
use crate::error::CucaError;
use crate::provider::local::DraftVocab;
use crate::provider::local::gguf;

/// The weights of an EAGLE drafter on the GPU, shared by every fork.
struct EagleWeights {
    /// The drafter's layers as a model whose layers own their caches.
    model: Weights,
    /// `nextn.eh_proj`: `[embedding | hidden]` to the first layer's input.
    eh_proj: Weight,
    /// `output_norm`: the drafter's own final norm.
    norm: Tensor<1>,
    /// The caches' layout and the identity block table of every group.
    layout: KvLayout,
    tables: Vec<BlockTable>,
    /// The whole vocabulary through the target's LM head.
    scorer: DraftScorer,
    capacity: usize,
}

/// The state of one fork that a draft writes through a shared reference.
struct EagleCache {
    kv: KvLayers,
    /// The RoPE position of every slot: its pair index.
    pos: Vec<u32>,
    draft: DraftState,
}

impl EagleCache {
    fn new(w: &EagleWeights) -> Result<Self, CucaError> {
        let m = &w.model;
        let kv = alloc_pools(
            &m.hp,
            &w.layout,
            &m.device,
            LayerRange {
                first: 0,
                end: m.hp.n_layer,
            },
            &[],
        )?;
        Ok(Self {
            kv,
            pos: vec![0; w.capacity],
            draft: w.scorer.state(),
        })
    }
}

/// An EAGLE drafter on the GPU and its cache; see the [module docs](self).
pub(crate) struct GpuEagle {
    w: Arc<EagleWeights>,
    cache: Mutex<EagleCache>,
    log: PairLog,
}

impl GpuEagle {
    /// Number of committed pairs (K/V slots in use).
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.log.pairs.len()
    }

    /// See [`PairLog::truncate`].
    pub(crate) fn truncate(&mut self, shared: usize) {
        self.log.truncate(shared);
    }

    /// A drafter over the same weights with an empty cache of its own: what
    /// a second sequence needs when it is drafted for beside this one.
    pub(crate) fn fork(&self) -> Result<Self, CucaError> {
        Ok(Self {
            w: Arc::clone(&self.w),
            cache: Mutex::new(EagleCache::new(&self.w)?),
            log: PairLog::new(self.w.capacity),
        })
    }
}

impl GpuTransformer {
    /// Load the EAGLE drafter in the GGUF file indexed by `content` for this
    /// model, with a cache for its context length.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when the file is not a `mistral4-eagle`
    /// drafter, lacks a tensor or was trained for another model (see
    /// [`Transformer::load_eagle`](super::super::cpu::Transformer::load_eagle)),
    /// or a layer is not latent attention with a dense FFN;
    /// [`CucaError::Config`] for a model split across devices or stages.
    pub(crate) fn load_eagle(&self, content: &gguf::Content) -> Result<GpuEagle, CucaError> {
        let w0 = &self.weights[0];
        let hp = read_hparams(content)?;
        if hp.arch != Arch::Mistral4Eagle {
            return Err(err(format!(
                "`{}` is not an EAGLE drafter (`general.architecture` is not `{}`)",
                hp.arch.name(),
                Arch::Mistral4Eagle.name()
            )));
        }
        if self.weights.len() > 1 || self.range.first != 0 || self.range.end != w0.hp.n_layer {
            return Err(CucaError::Config(
                "the EAGLE drafter needs the whole model on one device".into(),
            ));
        }
        let n_vocab = w0.head_parts()?.lm_head.rows();
        eagle_compat(&w0.hp, n_vocab, &hp, content)?;
        let n = hp.n_embd;
        let device = w0.device.clone();
        let mut reader = WeightReader::open(content, &device, None);
        let eh_proj = reader.matrix(name::EAGLE_EH_PROJ, n, 2 * n)?;
        let norm = reader.vector(name::OUTPUT_NORM, n)?;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for (il, spec) in hp.layers.iter().enumerate() {
            let layout = LayerLayout::read(&hp, il, spec, content)?;
            let layer = load_layer(&mut reader, &hp, Tp::SOLO, il, spec, &layout, None)?;
            if !matches!(layer.mixer, Mixer::Mla(_))
                || !matches!(layer.ffn, FfnWeights::Dense { .. })
            {
                return Err(err(format!(
                    "EAGLE layer {il} must be latent attention with a dense FFN"
                )));
            }
            layers.push(layer);
        }
        let scorer = w0.draft_scorer(&mut reader, content, &DraftVocab::Full)?;
        let capacity = self.context_length;
        let layout = KvLayout::new(&hp, capacity, 1, capacity, capacity);
        let tables = layout
            .blocks
            .iter()
            // Block ids are below the pool size, which fits a u32.
            .map(|&b| (0..b as u32).collect())
            .collect();
        let w = Arc::new(EagleWeights {
            model: Weights {
                end: hp.n_layer,
                hp,
                device: device.clone(),
                ple: None,
                layers,
                first: 0,
                head: None,
                ropes: w0.ropes.clone(),
                #[cfg(feature = "provider-local-deepseek41")]
                hyper: None,
                table: None,
            },
            eh_proj,
            norm,
            layout,
            tables,
            scorer,
            capacity,
        });
        let cache = EagleCache::new(&w)?;
        finish_upload([&device])?;
        Ok(GpuEagle {
            cache: Mutex::new(cache),
            log: PairLog::new(capacity),
            w,
        })
    }

    /// Commit the target rows `tokens[i]` at positions `pos + i`, whose
    /// final-norm rows are `hidden`: every row is paired with its successor
    /// token, the tail with `tokens[0]` when it sits at `pos - 1`, and the
    /// last row becomes the tail; pairs at or above the first new one are
    /// replaced.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for mismatched lengths, a full cache or a
    /// failed forward pass.
    pub(crate) fn eagle_observe(
        &self,
        eagle: &mut GpuEagle,
        pos: usize,
        tokens: &[u32],
        hidden: &[f32],
    ) -> Result<(), CucaError> {
        let w = Arc::clone(&eagle.w);
        let d = w.model.hp.n_embd;
        let (first, rows, ids) = eagle.log.begin("EAGLE", d, pos, tokens, hidden)?;
        let slot = eagle.log.pairs.len();
        let cache = eagle
            .cache
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        for (i, at) in cache.pos[slot..slot + ids.len()].iter_mut().enumerate() {
            // Positions are below the context length, which fits a u32.
            *at = (first + i) as u32;
        }
        // In chunks that stay on the matrix-vector kernel.
        for (c, part) in ids.chunks(GEMV_ROWS).enumerate() {
            let (at, m) = (c * GEMV_ROWS, part.len());
            let emb = self.embedding_rows(part)?;
            let h = &rows[at * d..(at + m) * d];
            let x = self.eagle_input(&w, emb, self.upload(h, [m, d]));
            self.eagle_store(&w, cache, x, slot + at)?;
        }
        eagle.log.finish(first, ids.len(), d, pos, hidden);
        Ok(())
    }

    /// Draft at most `k` tokens after the pending token `first`: `hidden` is
    /// the target's final-norm row at its last cached position and `len` the
    /// number of cached positions. Each step's logits go to `pick`, which
    /// chooses the token or ends the chain with `None`; the steps write their
    /// cache rows into the slots past the committed ones, which the next
    /// observe overwrites.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a bad `hidden` row, a full cache or a
    /// failed forward step.
    pub(crate) fn eagle_draft(
        &self,
        eagle: &GpuEagle,
        hidden: &[f32],
        first: u32,
        len: usize,
        k: usize,
        pick: &mut dyn DraftPick,
    ) -> Result<Vec<u32>, CucaError> {
        let w = &eagle.w;
        let m = &w.model;
        let d = m.hp.n_embd;
        if len == 0 || hidden.len() != d {
            return Err(err(
                "EAGLE draft: needs the hidden row of the last position",
            ));
        }
        let slot = eagle.log.reserve("EAGLE", k)?;
        let mut cache = eagle.cache.lock().unwrap_or_else(PoisonError::into_inner);
        let cache = &mut *cache;
        let mut h = self.upload(hidden, [1, d]);
        let mut token = first;
        let mut drafts = Vec::with_capacity(k);
        for step in 0..k {
            // A draft the engine would drop whatever it is is not run.
            if step > 0 && !pick.more() {
                break;
            }
            let at = slot + step;
            // Pair index `len - 1 + step`, at its own RoPE position.
            cache.pos[at] = (len - 1 + step) as u32;
            let emb = self.embedding_rows(&[token])?;
            let mut x = self.eagle_input(w, emb, h.clone());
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
            let mut normed_in = None;
            for il in 0..m.hp.n_layer {
                let (next, nh) = m.layer(il, x, normed_in, &pass, &mut cache.kv, &mut [], None)?;
                x = next;
                normed_in = nh;
            }
            let normed = rms(x, Some(&w.norm), m.hp.eps);
            let Some(next) = w.scorer.pick(
                &self.weights[0],
                &mut cache.draft,
                normed.clone(),
                false,
                pick,
            )?
            else {
                break;
            };
            token = next;
            drafts.push(next);
            h = normed;
        }
        Ok(drafts)
    }

    /// The drafter inputs `eh_proj(cat(emb, h))` of `m` pairs: `emb` holds
    /// the `m` embedding rows and `h` the `m` hidden rows, `[m, n_embd]`.
    fn eagle_input(&self, w: &EagleWeights, emb: Vec<f32>, h: Tensor<2>) -> Tensor<2> {
        let d = w.model.hp.n_embd;
        let m = emb.len() / d;
        let rows = Tensor::cat(vec![self.upload(&emb, [m, d]), h], 1);
        linear(rows, &w.eh_proj)
    }

    /// The cache rows of the pairs whose inputs are `x` into the slots from
    /// `slot`: every layer but the last in full (the next one's input is its
    /// output), then the last one's latent rows alone.
    fn eagle_store(
        &self,
        w: &EagleWeights,
        cache: &mut EagleCache,
        mut x: Tensor<2>,
        slot: usize,
    ) -> Result<(), CucaError> {
        let m = &w.model;
        let t = x.dims()[0];
        let last =
            m.hp.n_layer
                .checked_sub(1)
                .ok_or_else(|| err("an EAGLE drafter has no layers"))?;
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
        let mut normed_in = None;
        for il in 0..last {
            let (next, nh) = m.layer(il, x, normed_in, &pass, &mut cache.kv, &mut [], None)?;
            x = next;
            normed_in = nh;
        }
        let Mixer::Mla(mw) = &m.layers[last].mixer else {
            return Err(err("an EAGLE layer is latent attention"));
        };
        let h = normed_in.unwrap_or_else(|| m.attn_input(last, &x));
        let call = m.mla_call(last, &pass)?;
        m.mla_write(last, h, mw, &pass, &mut cache.kv, &call)?;
        Ok(())
    }
}
