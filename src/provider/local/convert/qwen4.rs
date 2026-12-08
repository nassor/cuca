//! What the Qwen4 MoE checkpoint (`Qwen4MoeForCausalLM`,
//! `Qwen4MoeForConditionalGeneration`; `Qwen/Qwen4-35B-A3B`) adds over Qwen
//! 3.5, ported from llama.cpp's `Qwen4ExpTextModel` (`conversion/qwen4exp.py`):
//!
//! - [`ple_kv`]: the `ple.*` keys of the hashed n-gram layer, its hash
//!   constants read exactly from the checkpoint's `I64` tensors;
//! - the tensor rules [`Planner::plan_qwen4_global`] and
//!   [`Planner::plan_qwen4_layer`], which [`super::tensors`] consults before its
//!   generic Qwen 3.5 rules (delta-net, attention, experts, MTP norms):
//!
//! | checkpoint | GGUF | transform |
//! |---|---|---|
//! | `model.hyper_connection_mixer.{hc_norm, input_mix_weight_down, input_mix_weight_up}` | `output_hc_{norm, down, up}` | norm `+1` |
//! | `layers.N.{attn, mlp}_hyper_connection.{hc_norm, input_mix_weight_down, input_mix_weight_up, block_inject_weight}` | `blk.N.hc_{attn, ffn}_{norm, down, up, inject}` | norm `+1` |
//! | `layers.N.self_attn.indexer.index_qk_proj` `[(H + 1) * I, D]` | `blk.N.indexer.{q_proj, k_proj}` (rows `0..H * I`, the rest) | |
//! | `layers.N.self_attn.indexer.{q, k}_layernorm` | `blk.N.indexer.{q, k}_norm` | `+1` |
//! | `layers.N.ple.{key, value}_proj` | `blk.N.ple_{key, value}` | |
//! | `layers.N.ple.norm_{key, query, conv}` | `blk.N.ple_norm_{key, query, conv}` | `+1` |
//! | `layers.N.ple.conv1d` `[C, 1, K]` | `blk.N.ple_conv1d` `[C, K]` | |
//! | `layers.N.ple.ple_embedding.ngram_embedding.shard_{i}` | `per_layer_token_embd`, rows of the parts by index | |
//! | `layers.N.ple.ple_embedding.{layer_multipliers, ngram_heads_offsets, ngram_heads_vocab_sizes}` | metadata ([`ple_kv`]) | |
//! | `mtp.hyper_connection_mixer.*` | `blk.{n_layer}.nextn.hc_head_{norm, down, up}` | norm `+1` |
//! | `mtp.fc_embedding` + `mtp.fc_hidden` (`[D, D]` each) | `blk.{n_layer}.nextn.eh_proj` `[D, 2D]` | side by side, embedding first |
//!
//! The pairs llama.cpp merges (`hc_*_down` with `hc_*_inject`, `attn_qkv` with
//! `attn_gate`, `ssm_beta` with `ssm_alpha`) are written split; the engine reads
//! either form.

use serde_json::Value as Json;

use super::arch::ConvArch;
use super::cfg_err;
use super::config::{Hp, Kv};
use super::safetensors::{Shards, StDtype};
use super::tensors::{Body, Op, Planner, Slice};
use crate::error::CucaError;
use crate::provider::local::gguf::Value;
use crate::provider::local::model::layout::name as gguf;

/// The GGUF tensor names of the Qwen4 mechanisms (the engine's
/// [`layout::name`](crate::provider::local::model::layout::name)) and the
/// block parts among them.
pub(super) mod name {
    pub(crate) use crate::provider::local::model::layout::name::*;

    /// The `blk.N.<part>.weight` parts above.
    pub(crate) const WEIGHTS: &[&str] = &[
        HC_ATTN_NORM,
        HC_ATTN_DOWN,
        HC_ATTN_UP,
        HC_ATTN_INJECT,
        HC_FFN_NORM,
        HC_FFN_DOWN,
        HC_FFN_UP,
        HC_FFN_INJECT,
        INDEXER_Q_PROJ,
        INDEXER_K_PROJ,
        INDEXER_Q_NORM,
        super::gguf::INDEXER_K_NORM,
        PLE_KEY,
        PLE_VALUE,
        PLE_NORM_KEY,
        PLE_NORM_QUERY,
        PLE_NORM_CONV,
        PLE_CONV1D,
        NEXTN_HC_HEAD_NORM,
        NEXTN_HC_HEAD_DOWN,
        NEXTN_HC_HEAD_UP,
    ];
}

/// The checkpoint tensors of the n-gram table, named after this prefix.
const TABLE: &str = ".ple.ple_embedding.ngram_embedding.";

/// The Gemma-style `1 + w` of a zero-centred norm gamma.
fn plus_one() -> Vec<Op> {
    vec![Op::Add(1.0)]
}

/// The `ple.*` keys of the n-gram layer (`set_gguf_parameters`), empty when
/// `ple_layer_ids` is absent or empty.
///
/// `ple_layer_ids` is 1-based in the config and must name one layer. The hash
/// constants (`ple.layer_multipliers`, `ple.head_offsets`,
/// `ple.head_vocab_sizes`) are read exactly from the checkpoint's `I64`
/// tensors, and `embedding_length_per_layer_input` is the table's row width.
///
/// # Errors
///
/// [`CucaError::Config`] for several layers, a missing hyperparameter,
/// `eos_token_id` or hash tensor, a negative hash constant, or a missing table.
pub(super) fn ple_kv(hp: &Hp, shards: &Shards) -> Result<Vec<(String, Value)>, CucaError> {
    let ids = match hp.get("ple_layer_ids") {
        None => return Ok(Vec::new()),
        Some(Json::Array(ids)) => ids
            .iter()
            .map(Json::as_u64)
            .collect::<Option<Vec<u64>>>()
            .ok_or_else(|| cfg_err("ple_layer_ids holds a value that is not a layer id"))?,
        Some(other) => {
            return Err(cfg_err(format!(
                "ple_layer_ids is not a list of layer ids: {other}"
            )));
        }
    };
    let id = match ids[..] {
        [] => return Ok(Vec::new()),
        [id] => id,
        _ => {
            return Err(cfg_err(format!(
                "ple_layer_ids names {} layers; the engine reads one n-gram layer",
                ids.len()
            )));
        }
    };
    let layer = id
        .checked_sub(1)
        .and_then(|l| u32::try_from(l).ok())
        .ok_or_else(|| cfg_err(format!("ple_layer_ids holds {id}; the ids start at 1")))?;
    let mut kv = Kv::new(ConvArch::Qwen4Exp.gguf_name());
    kv.array("ple.layers", [Value::U32(layer)]);
    kv.u32("ple.ngram_size", hp.req_uint(&["ngram_size"])?)?;
    kv.u32("ple.heads_per_ngram", hp.req_uint(&["heads_per_ngram"])?)?;
    kv.u32("ple.conv_kernel", hp.req_uint(&["ple_conv_kernel_size"])?)?;
    // The n-gram hash resets on the primary end of sequence, the last of a list.
    let eos = match hp.get("eos_token_id") {
        Some(Json::Array(list)) => list.last().and_then(Json::as_u64),
        Some(v) => v.as_u64(),
        None => None,
    }
    .ok_or_else(|| cfg_err("eos_token_id is required: the n-gram hash resets on it"))?;
    kv.u32("ple.eos_token_id", eos as usize)?;
    if let Some(image) = hp.uint(&["image_token_id"]) {
        kv.u32("ple.image_token_id", image)?;
    }
    let parts = table_parts(hp, shards)?;
    let first = parts
        .first()
        .ok_or_else(|| cfg_err("the checkpoint names an n-gram layer but holds no table"))?;
    let row_dim = shards.tensor(first).map_or(0, |m| m.row_len());
    kv.u32("embedding_length_per_layer_input", row_dim)?;
    for (suffix, key) in [
        ("layer_multipliers", "ple.layer_multipliers"),
        ("ngram_heads_offsets", "ple.head_offsets"),
        ("ngram_heads_vocab_sizes", "ple.head_vocab_sizes"),
    ] {
        let values = hash_constants(shards, suffix)?;
        kv.array(key, values.into_iter().map(Value::U64));
    }
    Ok(kv.items)
}

/// The `I64` tensor `*.ple.ple_embedding.<suffix>`, every value non-negative.
fn hash_constants(shards: &Shards, suffix: &str) -> Result<Vec<u64>, CucaError> {
    let full = format!(".ple.ple_embedding.{suffix}");
    let name = shards
        .names()
        .into_iter()
        .find(|n| n.ends_with(&full))
        .ok_or_else(|| cfg_err(format!("the checkpoint has no `*{full}` tensor")))?;
    let meta = shards
        .tensor(name)
        .ok_or_else(|| cfg_err(format!("checkpoint has no tensor `{name}`")))?;
    if meta.dtype != StDtype::I64 {
        return Err(cfg_err(format!(
            "`{name}` is {}, expected I64",
            meta.dtype.name()
        )));
    }
    let mut bytes = vec![0u8; meta.elems() * 8];
    shards.read_bytes(name, 0, &mut bytes)?;
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| {
            let v = i64::from_le_bytes(*b);
            u64::try_from(v).map_err(|_| cfg_err(format!("`{name}` holds the negative value {v}")))
        })
        .collect()
}

/// The checkpoint tensors of the n-gram table in row order: the parts
/// `ngram_embedding.shard_{i}.weight` by index (as many as `split_ngram_parts`
/// when the config names it), or one `ngram_embedding.weight`; empty when the
/// checkpoint has no table. Every part is a float matrix of one row width.
fn table_parts(hp: &Hp, shards: &Shards) -> Result<Vec<String>, CucaError> {
    let mut whole = Vec::new();
    let mut parts = Vec::new();
    for n in shards.names() {
        let Some((_, rest)) = n.split_once(TABLE) else {
            continue;
        };
        if rest == "weight" {
            whole.push(n);
            continue;
        }
        let index = rest
            .strip_prefix("shard_")
            .and_then(|r| r.strip_suffix(".weight"))
            .and_then(|i| i.parse::<usize>().ok())
            .ok_or_else(|| cfg_err(format!("`{n}` is no n-gram table part")))?;
        parts.push((index, n));
    }
    parts.sort_unstable();
    let names: Vec<&str> = match (whole.as_slice(), parts.is_empty()) {
        ([], _) => {
            if let Some(i) = parts.iter().enumerate().position(|(k, (i, _))| k != *i) {
                return Err(cfg_err(format!(
                    "the n-gram table has no part {i}: its parts must be numbered from 0"
                )));
            }
            if let Some(want) = hp.uint(&["split_ngram_parts"])
                && want != parts.len()
            {
                return Err(cfg_err(format!(
                    "the checkpoint holds {} n-gram table parts, split_ngram_parts is {want}",
                    parts.len()
                )));
            }
            parts.into_iter().map(|(_, n)| n).collect()
        }
        ([one], true) => vec![*one],
        _ => {
            return Err(cfg_err(
                "the checkpoint holds the n-gram table both whole and in parts",
            ));
        }
    };
    let mut row_dim = None;
    for n in &names {
        let meta = shards
            .tensor(n)
            .ok_or_else(|| cfg_err(format!("checkpoint has no tensor `{n}`")))?;
        if !meta.dtype.is_float() {
            return Err(cfg_err(format!(
                "the n-gram table part `{n}` is {}; only float tables convert",
                meta.dtype.name()
            )));
        }
        if meta.shape.len() != 2 || *row_dim.get_or_insert(meta.shape[1]) != meta.shape[1] {
            return Err(cfg_err(format!(
                "the n-gram table part `{n}` has shape {:?}, expected rows of {}",
                meta.shape,
                row_dim.unwrap_or(0)
            )));
        }
    }
    Ok(names.into_iter().map(str::to_string).collect())
}

impl Planner<'_> {
    /// A Qwen4 tensor outside the trunk's layers, `canon` being its name after
    /// the wrapper and MTP renames: the head site and the MTP block's head site
    /// and input projection. Whether it was one.
    pub(super) fn plan_qwen4_global(&mut self, hf: &str, canon: &str) -> Result<bool, CucaError> {
        let canon = canon
            .strip_prefix("model.")
            .filter(|c| c.starts_with("mtp."))
            .unwrap_or(canon);
        let nextn = |part: &str| gguf::blk(self.n_layer, part);
        let (out, ops) = match canon {
            "model.hyper_connection_mixer.hc_norm.weight" => {
                (name::OUTPUT_HC_NORM.to_string(), plus_one())
            }
            "model.hyper_connection_mixer.input_mix_weight_down.weight" => {
                (name::OUTPUT_HC_DOWN.to_string(), Vec::new())
            }
            "model.hyper_connection_mixer.input_mix_weight_up.weight" => {
                (name::OUTPUT_HC_UP.to_string(), Vec::new())
            }
            "mtp.hyper_connection_mixer.hc_norm.weight" => {
                (nextn(name::NEXTN_HC_HEAD_NORM), plus_one())
            }
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight" => {
                (nextn(name::NEXTN_HC_HEAD_DOWN), Vec::new())
            }
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight" => {
                (nextn(name::NEXTN_HC_HEAD_UP), Vec::new())
            }
            "mtp.fc_embedding.weight" => {
                let hidden = hf.replacen("fc_embedding", "fc_hidden", 1);
                self.plan_eh_proj(hf, &hidden)?;
                return Ok(true);
            }
            "mtp.fc_hidden.weight" => {
                // Planned with its embedding half.
                let embedding = hf.replacen("fc_hidden", "fc_embedding", 1);
                if self.shards.tensor(&embedding).is_none() {
                    return Err(cfg_err(format!(
                        "the MTP projection `{hf}` has no `{embedding}` half"
                    )));
                }
                return Ok(true);
            }
            _ => return Ok(false),
        };
        self.direct(hf, out, ops)?;
        Ok(true)
    }

    /// `nextn.eh_proj` of the MTP block: `fc_embedding` and `fc_hidden` side
    /// by side, so `eh_proj · [e ; h] = fc_embedding · e + fc_hidden · h`.
    fn plan_eh_proj(&mut self, embedding: &str, hidden: &str) -> Result<(), CucaError> {
        if self.shards.tensor(hidden).is_none() {
            return Err(cfg_err(format!(
                "the MTP projection `{embedding}` has no `{hidden}` half"
            )));
        }
        let (e, h) = (
            self.meta(embedding)?.shape.clone(),
            self.meta(hidden)?.shape.clone(),
        );
        if e.len() != 2 || h.len() != 2 || e[0] != h[0] {
            return Err(cfg_err(format!(
                "the MTP projections `{embedding}` {e:?} and `{hidden}` {h:?} do not share their rows"
            )));
        }
        let body = Body::Columns(vec![embedding.to_string(), hidden.to_string()]);
        self.push(
            gguf::blk(self.n_layer, gguf::NEXTN_EH_PROJ),
            vec![e[0], e[1] + h[1]],
            body,
            Vec::new(),
        )
    }

    /// A tensor of layer `il` (trunk or MTP block) with a Qwen4 rule: the
    /// gated residual sites, the indexer and the n-gram layer. Whether it was
    /// one.
    pub(super) fn plan_qwen4_layer(
        &mut self,
        hf: &str,
        il: usize,
        rest: &str,
    ) -> Result<bool, CucaError> {
        let blk = |part: &str| gguf::blk(il, part);
        if rest.starts_with("ple.ple_embedding.ngram_embedding.") {
            self.plan_table()?;
            return Ok(true);
        }
        let (part, ops) = match rest {
            "attn_hyper_connection.hc_norm.weight" => (name::HC_ATTN_NORM, plus_one()),
            "attn_hyper_connection.input_mix_weight_down.weight" => {
                (name::HC_ATTN_DOWN, Vec::new())
            }
            "attn_hyper_connection.input_mix_weight_up.weight" => (name::HC_ATTN_UP, Vec::new()),
            "attn_hyper_connection.block_inject_weight.weight" => {
                (name::HC_ATTN_INJECT, Vec::new())
            }
            "mlp_hyper_connection.hc_norm.weight" => (name::HC_FFN_NORM, plus_one()),
            "mlp_hyper_connection.input_mix_weight_down.weight" => (name::HC_FFN_DOWN, Vec::new()),
            "mlp_hyper_connection.input_mix_weight_up.weight" => (name::HC_FFN_UP, Vec::new()),
            "mlp_hyper_connection.block_inject_weight.weight" => (name::HC_FFN_INJECT, Vec::new()),
            "self_attn.indexer.q_layernorm.weight" => (name::INDEXER_Q_NORM, plus_one()),
            "self_attn.indexer.k_layernorm.weight" => (gguf::INDEXER_K_NORM, plus_one()),
            "ple.key_proj.weight" => (name::PLE_KEY, Vec::new()),
            "ple.value_proj.weight" => (name::PLE_VALUE, Vec::new()),
            "ple.norm_key.weight" => (name::PLE_NORM_KEY, plus_one()),
            "ple.norm_query.weight" => (name::PLE_NORM_QUERY, plus_one()),
            "ple.norm_conv.weight" => (name::PLE_NORM_CONV, plus_one()),
            "ple.conv1d.weight" => {
                // `[C, 1, K]` squeezed to `[C, K]`.
                let shape = &self.meta(hf)?.shape;
                let dims = vec![shape[0], shape[1..].iter().product()];
                self.direct_dims(hf, blk(name::PLE_CONV1D), dims, Vec::new())?;
                return Ok(true);
            }
            "self_attn.indexer.index_qk_proj.weight" => {
                self.plan_index_qk(hf, il)?;
                return Ok(true);
            }
            // Metadata, read by `ple_kv`.
            "ple.ple_embedding.layer_multipliers"
            | "ple.ple_embedding.ngram_heads_offsets"
            | "ple.ple_embedding.ngram_heads_vocab_sizes" => return Ok(true),
            _ => return Ok(false),
        };
        self.direct(hf, blk(part), ops)?;
        Ok(true)
    }

    /// `index_qk_proj` `[(H + 1) * I, D]`: the `H` query heads' rows become
    /// `indexer.q_proj`, the single key head's `indexer.k_proj`.
    fn plan_index_qk(&mut self, hf: &str, il: usize) -> Result<(), CucaError> {
        let heads = self.hp.req_uint(&["indexer_n_heads"])?;
        let dim = self.hp.req_uint(&["indexer_head_dim"])?;
        let rows = self.rows_of(hf)?;
        if rows != (heads + 1) * dim {
            return Err(cfg_err(format!(
                "`{hf}` has {rows} rows, expected {heads} query heads and one key head of {dim}"
            )));
        }
        let q = heads * dim;
        self.rows(hf, 0, q, gguf::blk(il, name::INDEXER_Q_PROJ), Vec::new())?;
        self.rows(hf, q, dim, gguf::blk(il, name::INDEXER_K_PROJ), Vec::new())
    }

    /// `per_layer_token_embd.weight`: every part of the n-gram table, rows
    /// concatenated in part order. Planned once, at the first part seen.
    fn plan_table(&mut self) -> Result<(), CucaError> {
        if self
            .plans
            .iter()
            .any(|p| p.name == gguf::PER_LAYER_TOKEN_EMBD)
        {
            return Ok(());
        }
        let parts = table_parts(self.hp, self.shards)?;
        let mut slices = Vec::with_capacity(parts.len());
        let mut row_dim = 0;
        for tensor in parts {
            let meta = self.meta(&tensor)?;
            row_dim = meta.row_len();
            let rows = meta.rows();
            slices.push(Slice {
                tensor,
                row_start: 0,
                rows,
            });
        }
        let rows = slices.iter().map(|s| s.rows).sum();
        self.push(
            gguf::PER_LAYER_TOKEN_EMBD.to_string(),
            vec![rows, row_dim],
            Body::Slices(slices),
            Vec::new(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::config::Hp;
    use super::super::gguf_writer::Dtype;
    use super::super::safetensors::tests::{f32_bytes, temp_dir, write_file};
    use super::super::tensors::{Plan, plan};
    use super::*;

    /// One tensor of a test checkpoint: name, dtype, shape and raw bytes.
    type Tensor = (String, &'static str, Vec<usize>, Vec<u8>);

    /// An F32 tensor whose values are `base + i`.
    fn f32s(name: &str, shape: &[usize], base: f32) -> Tensor {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|i| base + i as f32).collect();
        (name.to_string(), "F32", shape.to_vec(), f32_bytes(&v))
    }

    fn i64s(name: &str, v: &[i64]) -> Tensor {
        let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        (name.to_string(), "I64", vec![v.len()], bytes)
    }

    fn open(tag: &str, tensors: &[Tensor]) -> (Shards, std::path::PathBuf) {
        let dir = temp_dir(tag);
        let refs: Vec<(&str, &str, &[usize], Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.clone()))
            .collect();
        let path = dir.join("model.safetensors");
        write_file(&path, &refs);
        (Shards::open(&[path]).unwrap(), dir)
    }

    fn values(shards: &Shards, p: &Plan) -> Vec<f32> {
        let mut out = Vec::new();
        p.write(shards, Dtype::F32, &mut |b| {
            out.extend(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)));
            Ok(())
        })
        .unwrap();
        out
    }

    fn by_name<'a>(plans: &'a [Plan], name: &str) -> &'a Plan {
        plans
            .iter()
            .find(|p| p.name == name)
            .unwrap_or_else(|| panic!("no `{name}`"))
    }

    /// A two-layer checkpoint (one delta-net layer with the n-gram table, one
    /// attention layer with the indexer) and its MTP block, every Qwen4 tensor
    /// in miniature: 4 wide, 2 streams, rank 2, 2 indexer heads of 2.
    fn tiny() -> Vec<Tensor> {
        let l = |i: usize, rest: &str| format!("model.language_model.layers.{i}.{rest}");
        let mut t = vec![
            f32s("model.language_model.embed_tokens.weight", &[8, 4], 0.0),
            f32s("lm_head.weight", &[8, 4], 0.0),
            f32s(
                "model.language_model.hyper_connection_mixer.hc_norm.weight",
                &[8],
                0.0,
            ),
            f32s(
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                &[2, 8],
                0.0,
            ),
            f32s(
                "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                &[8, 2],
                0.0,
            ),
            f32s("model.visual.blocks.0.attn.qkv.weight", &[2, 2], 0.0),
            f32s(
                &l(1, "self_attn.indexer.index_qk_proj.weight"),
                &[6, 4],
                0.0,
            ),
            f32s(&l(1, "self_attn.indexer.q_layernorm.weight"), &[2], 0.0),
            f32s(&l(1, "self_attn.indexer.k_layernorm.weight"), &[2], 0.0),
            f32s(&l(0, "ple.key_proj.weight"), &[8, 4], 0.0),
            f32s(&l(0, "ple.value_proj.weight"), &[4, 4], 0.0),
            f32s(&l(0, "ple.norm_key.weight"), &[8], 0.0),
            f32s(&l(0, "ple.norm_query.weight"), &[8], 0.0),
            f32s(&l(0, "ple.norm_conv.weight"), &[8], 0.0),
            f32s(&l(0, "ple.conv1d.weight"), &[8, 1, 3], 0.0),
            i64s(
                &l(0, "ple.ple_embedding.layer_multipliers"),
                &[23703573157769, 20109073645365, 8052911324071],
            ),
            i64s(
                &l(0, "ple.ple_embedding.ngram_heads_offsets"),
                &[0, 11, 24, 41],
            ),
            i64s(
                &l(0, "ple.ple_embedding.ngram_heads_vocab_sizes"),
                &[11, 13, 17, 19],
            ),
            f32s("mtp.fc_embedding.weight", &[4, 4], 100.0),
            f32s("mtp.fc_hidden.weight", &[4, 4], 200.0),
            f32s("mtp.hyper_connection_mixer.hc_norm.weight", &[8], 0.0),
            f32s(
                "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                &[2, 8],
                0.0,
            ),
            f32s(
                "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
                &[8, 2],
                0.0,
            ),
            f32s("mtp.pre_fc_norm_hidden.weight", &[8], 0.0),
        ];
        for (layer, prefix) in [
            (0, "model.language_model.layers.0"),
            (1, "model.language_model.layers.1"),
            (2, "mtp.layers.0"),
        ] {
            for site in ["attn", "mlp"] {
                let s = |w: &str| format!("{prefix}.{site}_hyper_connection.{w}.weight");
                let base = (layer * 10) as f32;
                t.push(f32s(&s("hc_norm"), &[8], base));
                t.push(f32s(&s("input_mix_weight_down"), &[2, 8], base));
                t.push(f32s(&s("input_mix_weight_up"), &[8, 2], base));
                t.push(f32s(&s("block_inject_weight"), &[2, 8], base));
            }
        }
        // Eleven table parts (part 10 sorts before part 2 by name), part 3
        // twice as long; part `i` holds values from `10 * i`.
        for i in 0..11 {
            let rows = if i == 3 { 2 } else { 1 };
            let name = l(
                0,
                &format!("ple.ple_embedding.ngram_embedding.shard_{i}.weight"),
            );
            t.push(f32s(&name, &[rows, 2], 10.0 * i as f32));
        }
        t
    }

    fn hp() -> Hp {
        Hp::new(&serde_json::json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "image_token_id": 9,
            "text_config": {
                "num_hidden_layers": 2, "hidden_size": 4, "num_attention_heads": 2,
                "num_experts": 4, "indexer_n_heads": 2, "indexer_head_dim": 2,
                "split_ngram_parts": 11, "ple_layer_ids": [1], "ngram_size": 3,
                "heads_per_ngram": 2, "ple_conv_kernel_size": 3, "eos_token_id": [5, 7]
            }
        }))
        .unwrap()
    }

    #[test]
    fn qwen4_tensors_take_the_engine_names_and_layouts() {
        let (s, dir) = open("qwen4-plan", &tiny());
        let plans = plan(ConvArch::Qwen4Exp, &hp(), &s, Vec::new(), None).unwrap();
        let mut names: Vec<&str> = plans.iter().map(|p| p.name.as_str()).collect();
        names.sort_unstable();
        let mut want = vec![
            "token_embd.weight".to_string(),
            "output.weight".into(),
            "output_hc_norm.weight".into(),
            "output_hc_down.weight".into(),
            "output_hc_up.weight".into(),
            "per_layer_token_embd.weight".into(),
            "blk.1.indexer.q_proj.weight".into(),
            "blk.1.indexer.k_proj.weight".into(),
            "blk.1.indexer.q_norm.weight".into(),
            "blk.1.indexer.k_norm.weight".into(),
            "blk.0.ple_key.weight".into(),
            "blk.0.ple_value.weight".into(),
            "blk.0.ple_norm_key.weight".into(),
            "blk.0.ple_norm_query.weight".into(),
            "blk.0.ple_norm_conv.weight".into(),
            "blk.0.ple_conv1d.weight".into(),
            "blk.2.nextn.eh_proj.weight".into(),
            "blk.2.nextn.hnorm.weight".into(),
            "blk.2.nextn.hc_head_norm.weight".into(),
            "blk.2.nextn.hc_head_down.weight".into(),
            "blk.2.nextn.hc_head_up.weight".into(),
        ];
        for il in 0..3 {
            for site in ["attn", "ffn"] {
                for part in ["norm", "down", "up", "inject"] {
                    want.push(format!("blk.{il}.hc_{site}_{part}.weight"));
                }
            }
        }
        want.sort_unstable();
        assert_eq!(
            names, want,
            "vision and hash-constant tensors are not written"
        );

        // Every norm gamma is stored as `1 + w`, the matrices as they are.
        let plus = |n: usize, base: f32| (0..n).map(|i| base + i as f32 + 1.0).collect::<Vec<_>>();
        assert_eq!(
            values(&s, by_name(&plans, "output_hc_norm.weight")),
            plus(8, 0.0)
        );
        assert_eq!(
            values(&s, by_name(&plans, "blk.2.hc_ffn_norm.weight")),
            plus(8, 20.0)
        );
        assert_eq!(
            values(&s, by_name(&plans, "blk.2.nextn.hc_head_norm.weight")),
            plus(8, 0.0)
        );
        assert_eq!(
            values(&s, by_name(&plans, "blk.2.nextn.hnorm.weight")),
            plus(8, 0.0)
        );
        assert_eq!(
            values(&s, by_name(&plans, "blk.1.indexer.k_norm.weight")),
            plus(2, 0.0)
        );
        assert_eq!(
            values(&s, by_name(&plans, "blk.0.ple_norm_conv.weight")),
            plus(8, 0.0)
        );
        let inject = by_name(&plans, "blk.1.hc_attn_inject.weight");
        assert_eq!(inject.dims, [2, 8]);
        assert_eq!(values(&s, inject)[0], 10.0, "no shift on a matrix");

        // The indexer projection splits into 2 query heads and one key head.
        let q = by_name(&plans, "blk.1.indexer.q_proj.weight");
        let k = by_name(&plans, "blk.1.indexer.k_proj.weight");
        assert_eq!(
            (q.dims.as_slice(), k.dims.as_slice()),
            ([4, 4].as_slice(), [2, 4].as_slice())
        );
        assert_eq!(
            values(&s, k),
            (16..24).map(|i| i as f32).collect::<Vec<_>>()
        );

        assert_eq!(by_name(&plans, "blk.0.ple_conv1d.weight").dims, [8, 3]);

        // The table: parts in index order, not name order.
        let table = by_name(&plans, "per_layer_token_embd.weight");
        assert_eq!(table.dims, [12, 2]);
        let mut want = Vec::new();
        for i in 0..11 {
            let n = if i == 3 { 4 } else { 2 };
            want.extend((0..n).map(|j| 10.0 * i as f32 + j as f32));
        }
        assert_eq!(values(&s, table), want);

        // `eh_proj`: each row is the embedding row, then the hidden row.
        let eh = by_name(&plans, "blk.2.nextn.eh_proj.weight");
        assert_eq!(eh.dims, [4, 8]);
        let got = values(&s, eh);
        for r in 0..4 {
            let e: Vec<f32> = (0..4).map(|c| 100.0 + (r * 4 + c) as f32).collect();
            let h: Vec<f32> = (0..4).map(|c| 200.0 + (r * 4 + c) as f32).collect();
            assert_eq!(got[r * 8..r * 8 + 4], e[..], "row {r}");
            assert_eq!(got[r * 8 + 4..r * 8 + 8], h[..], "row {r}");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn qwen4_refuses_a_half_mtp_projection_and_a_short_table() {
        let without =
            |drop: &str| -> Vec<Tensor> { tiny().into_iter().filter(|t| t.0 != drop).collect() };
        let (s, dir) = open("qwen4-half", &without("mtp.fc_hidden.weight"));
        let err = plan(ConvArch::Qwen4Exp, &hp(), &s, Vec::new(), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("mtp.fc_hidden.weight"), "{err}");
        let _ = std::fs::remove_dir_all(dir);

        let part = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_4.weight";
        let (s, dir) = open("qwen4-short", &without(part));
        let err = plan(ConvArch::Qwen4Exp, &hp(), &s, Vec::new(), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no part 4"), "{err}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn ple_keys_come_from_the_config_and_the_exact_hash_tensors() {
        let (s, dir) = open("qwen4-ple", &tiny());
        let kv = ple_kv(&hp(), &s).unwrap();
        let get = |key: &str| {
            kv.iter()
                .find(|(k, _)| k == &format!("qwen4exp.{key}"))
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| panic!("no {key}"))
        };
        let u64s = |key: &str| match get(key) {
            Value::Array(a) => a
                .iter()
                .map(|v| match v {
                    Value::U64(x) => *x,
                    other => panic!("{key}: {other:?}"),
                })
                .collect::<Vec<_>>(),
            other => panic!("{key}: {other:?}"),
        };
        assert!(matches!(&get("ple.layers"), Value::Array(a) if matches!(a[..], [Value::U32(0)])));
        for (key, want) in [
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 2),
            ("ple.conv_kernel", 3),
            ("ple.eos_token_id", 7),
            ("ple.image_token_id", 9),
            ("embedding_length_per_layer_input", 2),
        ] {
            assert!(matches!(get(key), Value::U32(v) if v == want), "{key}");
        }
        assert_eq!(
            u64s("ple.layer_multipliers"),
            [23703573157769, 20109073645365, 8052911324071]
        );
        assert_eq!(u64s("ple.head_offsets"), [0, 11, 24, 41]);
        assert_eq!(u64s("ple.head_vocab_sizes"), [11, 13, 17, 19]);
        let _ = std::fs::remove_dir_all(dir);

        // No n-gram layer: no keys.
        let none = Hp::new(&serde_json::json!({"ple_layer_ids": []})).unwrap();
        let (s, dir) = open("qwen4-ple-none", &[]);
        assert!(ple_kv(&none, &s).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(dir);

        // Two layers, a 0 id and a negative hash constant are refused.
        let mut t = tiny();
        let two = Hp::new(&serde_json::json!({"ple_layer_ids": [1, 2]})).unwrap();
        let zero = Hp::new(&serde_json::json!({"ple_layer_ids": [0]})).unwrap();
        let (s, dir) = open("qwen4-ple-bad", &t);
        assert!(
            ple_kv(&two, &s)
                .unwrap_err()
                .to_string()
                .contains("one n-gram layer")
        );
        assert!(
            ple_kv(&zero, &s)
                .unwrap_err()
                .to_string()
                .contains("start at 1")
        );
        let _ = std::fs::remove_dir_all(dir);
        let offsets = "model.language_model.layers.0.ple.ple_embedding.ngram_heads_offsets";
        t.retain(|x| x.0 != offsets);
        t.push(i64s(offsets, &[0, -1, 24, 41]));
        let (s, dir) = open("qwen4-ple-neg", &t);
        let err = ple_kv(&hp(), &s).unwrap_err().to_string();
        assert!(err.contains("negative value -1"), "{err}");
        let _ = std::fs::remove_dir_all(dir);
    }
}
