//! GGUF tensor names and the per-layer tensor layout.
//!
//! [`LayerLayout::read`] inspects the tensor index (names and shapes, no
//! data) and records what the layer has: fused or separate QKV and gate/up
//! projections, biases, QK-norms, the FFN width or the experts. Both loaders
//! build their weights from it, so optional tensors are handled the same on
//! the CPU and on a GPU.

use crate::provider::local::gguf;

use super::err;
use super::params::{Hparams, LayerSpec};
use crate::error::CucaError;

/// GGUF tensor names: the one table of the naming scheme. Per-layer names are
/// `blk.{layer}.{part}.weight` (or `.bias`).
pub(crate) mod name {
    pub(crate) const TOKEN_EMBD: &str = "token_embd.weight";
    pub(crate) const OUTPUT: &str = "output.weight";
    pub(crate) const OUTPUT_NORM: &str = "output_norm.weight";
    pub(crate) const ROPE_FREQS: &str = "rope_freqs.weight";
    pub(crate) const ROPE_FACTORS_LONG: &str = "rope_factors_long.weight";
    pub(crate) const ROPE_FACTORS_SHORT: &str = "rope_factors_short.weight";
    pub(crate) const PER_LAYER_TOKEN_EMBD: &str = "per_layer_token_embd.weight";
    pub(crate) const PER_LAYER_MODEL_PROJ: &str = "per_layer_model_proj.weight";
    pub(crate) const PER_LAYER_PROJ_NORM: &str = "per_layer_proj_norm.weight";

    pub(crate) const ATTN_NORM: &str = "attn_norm";
    pub(crate) const ATTN_Q: &str = "attn_q";
    pub(crate) const ATTN_Q_NORM: &str = "attn_q_norm";
    pub(crate) const ATTN_K: &str = "attn_k";
    pub(crate) const ATTN_K_NORM: &str = "attn_k_norm";
    pub(crate) const ATTN_V: &str = "attn_v";
    pub(crate) const ATTN_QKV: &str = "attn_qkv";
    pub(crate) const ATTN_OUTPUT: &str = "attn_output";
    pub(crate) const POST_ATTENTION_NORM: &str = "post_attention_norm";
    // Multi-head latent attention (Mistral Small 4): low-rank Q and KV
    // projections, the compressed KV's norm, and the per-head `k_b`
    // `[heads, kv_lora, nope]` (transposed) and `v_b` `[heads, v_dim, kv_lora]`
    // up-projections.
    pub(crate) const ATTN_Q_A: &str = "attn_q_a";
    pub(crate) const ATTN_Q_A_NORM: &str = "attn_q_a_norm";
    pub(crate) const ATTN_Q_B: &str = "attn_q_b";
    pub(crate) const ATTN_KV_A_MQA: &str = "attn_kv_a_mqa";
    pub(crate) const ATTN_KV_A_NORM: &str = "attn_kv_a_norm";
    pub(crate) const ATTN_K_B: &str = "attn_k_b";
    pub(crate) const ATTN_V_B: &str = "attn_v_b";
    // Latent multi-query attention with compressed sparse attention
    // (DeepSeek V4.1): the single shared K/V projection, the grouped
    // low-rank output projection (`a` per group, `b` over the groups), the
    // per-head sinks, the compressor of the cache owners and the indexer.
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const ATTN_KV: &str = "attn_kv";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const ATTN_OUTPUT_A: &str = "attn_output_a";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const ATTN_OUTPUT_B: &str = "attn_output_b";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const ATTN_SINKS: &str = "attn_sinks";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const ATTN_COMPRESSOR_KV: &str = "attn_compressor_kv";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const ATTN_COMPRESSOR_GATE: &str = "attn_compressor_gate";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const ATTN_COMPRESSOR_NORM: &str = "attn_compressor_norm";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const INDEXER_ATTN_K: &str = "indexer.attn_k";
    #[cfg(any(
        feature = "provider-local-deepseek41",
        feature = "provider-local-qwen4"
    ))]
    pub(crate) const INDEXER_K_NORM: &str = "indexer.k_norm";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const INDEXER_ATTN_Q_B: &str = "indexer.attn_q_b";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const INDEXER_PROJ: &str = "indexer.proj";
    // Hyper-connection coefficient sites of the attention and the FFN.
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const HC_ATTN_FN: &str = "hc_attn_fn";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const HC_ATTN_BASE: &str = "hc_attn_base";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const HC_ATTN_SCALE: &str = "hc_attn_scale";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const HC_FFN_FN: &str = "hc_ffn_fn";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const HC_FFN_BASE: &str = "hc_ffn_base";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const HC_FFN_SCALE: &str = "hc_ffn_scale";
    // The router's selection-only bias (`blk.N.exp_probs_b.bias`).
    pub(crate) const EXP_PROBS_B: &str = "exp_probs_b";
    // Hashed table lookup of an engram layer: the projection of the fetched
    // rows to the stream keys and the value, and the gate's weights.
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const ENGRAM_KV: &str = "engram_kv";
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) const ENGRAM_GATE: &str = "engram_gate";
    pub(crate) const FFN_NORM: &str = "ffn_norm";
    pub(crate) const FFN_GATE: &str = "ffn_gate";
    pub(crate) const FFN_UP: &str = "ffn_up";
    pub(crate) const FFN_DOWN: &str = "ffn_down";
    pub(crate) const FFN_GATE_INP: &str = "ffn_gate_inp";
    pub(crate) const FFN_GATE_EXPS: &str = "ffn_gate_exps";
    pub(crate) const FFN_UP_EXPS: &str = "ffn_up_exps";
    pub(crate) const FFN_DOWN_EXPS: &str = "ffn_down_exps";
    // Fused gate and up experts `[E, 2 * ff, hidden]` (gate rows first), as
    // an alternative to the separate stacks.
    pub(crate) const FFN_GATE_UP_EXPS: &str = "ffn_gate_up_exps";
    // Shared expert of Qwen 3.5 MoE: a dense gated FFN every token runs,
    // scaled by `sigmoid(ffn_gate_inp_shexp . x)` (a vector of `n_embd`).
    pub(crate) const FFN_GATE_SHEXP: &str = "ffn_gate_shexp";
    pub(crate) const FFN_UP_SHEXP: &str = "ffn_up_shexp";
    pub(crate) const FFN_DOWN_SHEXP: &str = "ffn_down_shexp";
    pub(crate) const FFN_GATE_INP_SHEXP: &str = "ffn_gate_inp_shexp";
    pub(crate) const POST_FFW_NORM: &str = "post_ffw_norm";
    // Gemma 4 mixture of experts: the norm in front of the routed branch and
    // the norms behind the dense and the routed branch
    // ([`Behavior::dual_branch_moe`](super::super::arch::Behavior)). The
    // router's input scale is `ffn_gate_inp.scale` and the per-expert output
    // scale `ffn_down_exps.scale` (both without `.weight`).
    pub(crate) const PRE_FFW_NORM_2: &str = "pre_ffw_norm_2";
    pub(crate) const POST_FFW_NORM_1: &str = "post_ffw_norm_1";
    pub(crate) const POST_FFW_NORM_2: &str = "post_ffw_norm_2";
    pub(crate) const INP_GATE: &str = "inp_gate";
    pub(crate) const PROJ: &str = "proj";
    pub(crate) const POST_NORM: &str = "post_norm";
    pub(crate) const LAYER_OUTPUT_SCALE: &str = "layer_output_scale";

    // Gated delta-net layers (Qwen 3.5). `ssm_a` carries no `.weight` suffix
    // and the time-step bias is `ssm_dt.bias`.
    pub(crate) const ATTN_GATE: &str = "attn_gate";
    pub(crate) const SSM_A: &str = "ssm_a";
    pub(crate) const SSM_ALPHA: &str = "ssm_alpha";
    pub(crate) const SSM_BETA: &str = "ssm_beta";
    pub(crate) const SSM_CONV1D: &str = "ssm_conv1d";
    pub(crate) const SSM_DT: &str = "ssm_dt";
    pub(crate) const SSM_NORM: &str = "ssm_norm";
    pub(crate) const SSM_OUT: &str = "ssm_out";

    // Qwen4 (`qwen4exp`): merged projection pairs, the gated residual sites,
    // the sparse-attention indexer and the n-gram layer. A merged pair is
    // `[a | b]` along the output rows; a file may hold the two halves under
    // their own names instead (`attn_qkv` + `attn_gate`, `ssm_beta` +
    // `ssm_alpha`, `hc_*_down` + `hc_*_inject`).
    pub(crate) const ATTN_QKV_GATE: &str = "attn_qkv_gate";
    pub(crate) const SSM_BETA_ALPHA: &str = "ssm_beta_alpha";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const OUTPUT_HC_NORM: &str = "output_hc_norm.weight";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const OUTPUT_HC_DOWN: &str = "output_hc_down.weight";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const OUTPUT_HC_UP: &str = "output_hc_up.weight";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const HC_ATTN_NORM: &str = "hc_attn_norm";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const HC_ATTN_DOWN: &str = "hc_attn_down";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const HC_ATTN_UP: &str = "hc_attn_up";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const HC_ATTN_INJECT: &str = "hc_attn_inject";
    pub(crate) const HC_ATTN_DOWN_INJECT: &str = "hc_attn_down_inject";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const HC_FFN_NORM: &str = "hc_ffn_norm";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const HC_FFN_DOWN: &str = "hc_ffn_down";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const HC_FFN_UP: &str = "hc_ffn_up";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const HC_FFN_INJECT: &str = "hc_ffn_inject";
    pub(crate) const HC_FFN_DOWN_INJECT: &str = "hc_ffn_down_inject";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const INDEXER_Q_PROJ: &str = "indexer.q_proj";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const INDEXER_K_PROJ: &str = "indexer.k_proj";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const INDEXER_Q_NORM: &str = "indexer.q_norm";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const PLE_KEY: &str = "ple_key";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const PLE_VALUE: &str = "ple_value";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const PLE_NORM_KEY: &str = "ple_norm_key";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const PLE_NORM_QUERY: &str = "ple_norm_query";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const PLE_NORM_CONV: &str = "ple_norm_conv";
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) const PLE_CONV1D: &str = "ple_conv1d";
    #[cfg(all(
        feature = "provider-local-qwen4",
        any(
            feature = "provider-local-drafters",
            feature = "provider-local-convert"
        )
    ))]
    pub(crate) const NEXTN_HC_HEAD_NORM: &str = "nextn.hc_head_norm";
    #[cfg(all(
        feature = "provider-local-qwen4",
        any(
            feature = "provider-local-drafters",
            feature = "provider-local-convert"
        )
    ))]
    pub(crate) const NEXTN_HC_HEAD_DOWN: &str = "nextn.hc_head_down";
    #[cfg(all(
        feature = "provider-local-qwen4",
        any(
            feature = "provider-local-drafters",
            feature = "provider-local-convert"
        )
    ))]
    pub(crate) const NEXTN_HC_HEAD_UP: &str = "nextn.hc_head_up";

    // The multi-token-prediction block that trails the trunk
    // (`blk.{n_layer}.nextn.*`, next to that block's own attention and FFN
    // tensors). The trunk loaders never read them; the in-trunk head does.
    #[cfg(any(
        feature = "provider-local-drafters",
        feature = "provider-local-convert"
    ))]
    pub(crate) const NEXTN_EH_PROJ: &str = "nextn.eh_proj";
    #[cfg(any(
        feature = "provider-local-drafters",
        feature = "provider-local-convert"
    ))]
    pub(crate) const NEXTN_ENORM: &str = "nextn.enorm";
    #[cfg(any(
        feature = "provider-local-drafters",
        feature = "provider-local-convert"
    ))]
    pub(crate) const NEXTN_HNORM: &str = "nextn.hnorm";
    #[cfg(any(
        feature = "provider-local-drafters",
        feature = "provider-local-convert"
    ))]
    pub(crate) const NEXTN_SHARED_HEAD_NORM: &str = "nextn.shared_head_norm";
    /// The EAGLE drafter's fusion projection `[n_embd, 2 * n_embd]` over the
    /// concatenation `[token embedding | target hidden state]` (Qwen 3.5's
    /// `nextn.eh_proj` in a file of its own: a drafter has no blocks to hold
    /// it).
    #[cfg(any(
        feature = "provider-local-drafters",
        feature = "provider-local-convert"
    ))]
    pub(crate) const EAGLE_EH_PROJ: &str = "nextn.eh_proj.weight";

    /// Full tensor name of the weight `part` in block `layer`.
    pub(crate) fn blk(layer: usize, part: &str) -> String {
        format!("blk.{layer}.{part}.weight")
    }

    /// Full tensor name of the bias of `part` in block `layer`.
    pub(crate) fn blk_bias(layer: usize, part: &str) -> String {
        format!("blk.{layer}.{part}.bias")
    }

    /// Full tensor name of the scale vector of `part` in block `layer`
    /// (`ffn_gate_inp.scale`).
    pub(crate) fn blk_scale(layer: usize, part: &str) -> String {
        format!("blk.{layer}.{part}.scale")
    }

    /// Full tensor name of `part` in block `layer` when it has no suffix
    /// (`ssm_a`).
    pub(crate) fn blk_bare(layer: usize, part: &str) -> String {
        format!("blk.{layer}.{part}")
    }
}

/// The part name of the tensor that norms the input of a layer's FFN:
/// `ffn_norm`, or `post_attention_norm` for architectures that name it so
/// ([`Behavior::ffn_norm_is_post_attention`](super::arch::Behavior)).
pub(crate) fn ffn_norm_part(post_attention_is_ffn_norm: bool) -> &'static str {
    if post_attention_is_ffn_norm {
        name::POST_ATTENTION_NORM
    } else {
        name::FFN_NORM
    }
}

/// The index entry of `tensor_name`, without reading its data.
pub(crate) fn tensor_info<'a>(
    content: &'a gguf::Content,
    tensor_name: &str,
) -> Result<&'a gguf::TensorInfo, CucaError> {
    content.tensor_infos.get(tensor_name).ok_or_else(|| {
        err(format!(
            "tensor `{tensor_name}`: missing from the GGUF file"
        ))
    })
}

/// How a layer's query, key and value projections are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Qkv {
    /// One `attn_qkv` tensor: query, key, value rows concatenated.
    Fused,
    /// Separate `attn_q`, and `attn_k` / `attn_v` on K/V-owning layers.
    Split,
}

/// The FFN of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ffn {
    /// Gated dense FFN of width `ff`; `fused` when `ffn_up` holds the gate
    /// rows followed by the up rows.
    Dense { ff: usize, fused: bool },
    /// Mixture of experts, each of width `ff`, plus a shared expert of width
    /// `shared_ff` when the layer has one (for
    /// [`Behavior::dual_branch_moe`](super::arch::Behavior) the layer's dense
    /// FFN, in the plain `ffn_*` tensors). `fused` when `ffn_gate_up_exps`
    /// holds every expert's gate and up rows in one tensor instead of
    /// `ffn_gate_exps` and `ffn_up_exps`.
    Moe {
        ff: usize,
        shared_ff: Option<usize>,
        fused: bool,
    },
}

/// Optional tensors of the attention block that this layer has.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct AttnBiases {
    pub(crate) q: bool,
    pub(crate) k: bool,
    pub(crate) v: bool,
    pub(crate) o: bool,
}

/// What one layer's tensors look like.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LayerLayout {
    pub(crate) qkv: Qkv,
    pub(crate) biases: AttnBiases,
    pub(crate) q_norm: bool,
    /// K-norm; only layers that own K/V have one.
    pub(crate) k_norm: bool,
    pub(crate) post_attn_norm: bool,
    pub(crate) post_ffw_norm: bool,
    /// A separate `attn_gate` projection multiplies the attention output
    /// ([`Behavior::attn_gate_tensor`](super::arch::Behavior)).
    pub(crate) attn_gate: bool,
    /// Latent attention: the `attn_q_a` ... `attn_v_b` tensors replace the
    /// query/key/value projections.
    pub(crate) mla: bool,
    /// The layer owns K/V but has no `attn_v`: its values are the key
    /// projection's output (the full-attention layers of the Gemma 4
    /// mixture-of-experts models, `attention_k_eq_v` in the checkpoint).
    pub(crate) v_from_k: bool,
    /// `attn_qkv_gate` holds a delta-net layer's `attn_qkv` and `attn_gate`
    /// rows (Qwen4 files), instead of the two tensors.
    pub(crate) qkv_gate_merged: bool,
    /// `ssm_beta_alpha` holds the beta and alpha rows.
    pub(crate) beta_alpha_merged: bool,
    /// `hc_attn_down_inject` holds the attention site's down and inject rows.
    pub(crate) hc_attn_merged: bool,
    /// `hc_ffn_down_inject` holds the FFN site's down and inject rows.
    pub(crate) hc_ffn_merged: bool,
    pub(crate) ffn: Ffn,
}

fn dims<'a>(content: &'a gguf::Content, tensor: &str) -> Result<&'a [usize], CucaError> {
    tensor_info(content, tensor).map(|i| i.shape.dims())
}

impl LayerLayout {
    /// Read the layout of layer `il`.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when a tensor the architecture requires is
    /// missing or has an unexpected rank.
    pub(crate) fn read(
        hp: &Hparams,
        il: usize,
        spec: &LayerSpec,
        content: &gguf::Content,
    ) -> Result<Self, CucaError> {
        let has = |tensor: &str| content.tensor_infos.contains_key(tensor);
        let has_part = |part: &str| has(&name::blk(il, part));
        let owns = spec.owns_kv(il);

        // A delta-net layer's `attn_qkv` is its own convolution input, not a
        // fused attention projection.
        let qkv = if spec.delta().is_none() && has_part(name::ATTN_QKV) {
            Qkv::Fused
        } else {
            Qkv::Split
        };
        let biases = AttnBiases {
            q: has(&name::blk_bias(il, name::ATTN_Q)) || has(&name::blk_bias(il, name::ATTN_QKV)),
            k: owns && has(&name::blk_bias(il, name::ATTN_K)),
            v: owns && has(&name::blk_bias(il, name::ATTN_V)),
            o: has(&name::blk_bias(il, name::ATTN_OUTPUT)),
        };

        let ffn = if hp.moe.is_some() && il >= hp.leading_dense {
            let fused = has_part(name::FFN_GATE_UP_EXPS);
            let gate = name::blk(
                il,
                if fused {
                    name::FFN_GATE_UP_EXPS
                } else {
                    name::FFN_GATE_EXPS
                },
            );
            let d = dims(content, &gate)?;
            let [_, rows, _] = d else {
                return Err(err(format!(
                    "tensor `{gate}`: expected a rank-3 expert tensor, found {d:?}"
                )));
            };
            if fused && !rows.is_multiple_of(2) {
                return Err(err(format!(
                    "tensor `{gate}`: {rows} rows cannot hold a gate and an up matrix"
                )));
            }
            let ff = if fused { rows / 2 } else { *rows };
            // The shared expert of a dual-branch layer is its dense FFN and
            // keeps the plain `ffn_*` names.
            let shared_ff = if hp.behavior.shared_expert || hp.behavior.dual_branch_moe {
                let shared = name::blk(
                    il,
                    if hp.behavior.dual_branch_moe {
                        name::FFN_DOWN
                    } else {
                        name::FFN_DOWN_SHEXP
                    },
                );
                let d = dims(content, &shared)?;
                let [_, sff] = d else {
                    return Err(err(format!(
                        "tensor `{shared}`: expected a matrix, found {d:?}"
                    )));
                };
                Some(*sff)
            } else {
                None
            };
            Ffn::Moe {
                ff,
                shared_ff,
                fused,
            }
        } else {
            let down = name::blk(il, name::FFN_DOWN);
            let d = dims(content, &down)?;
            let [_, ff] = d else {
                return Err(err(format!(
                    "tensor `{down}`: expected a matrix, found {d:?}"
                )));
            };
            Ffn::Dense {
                ff: *ff,
                fused: !has_part(name::FFN_GATE),
            }
        };

        let post_attn_norm = hp.behavior.post_norms;
        let post_ffw_norm = hp.behavior.post_norms;
        if post_attn_norm {
            for part in [name::POST_ATTENTION_NORM, name::POST_FFW_NORM] {
                tensor_info(content, &name::blk(il, part))?;
            }
        }
        let mla = spec.mla.is_some();
        if mla {
            for part in [
                name::ATTN_Q_A,
                name::ATTN_Q_B,
                name::ATTN_KV_A_MQA,
                name::ATTN_K_B,
                name::ATTN_V_B,
                name::ATTN_OUTPUT,
            ] {
                tensor_info(content, &name::blk(il, part))?;
            }
            for part in [name::ATTN_Q_A_NORM, name::ATTN_KV_A_NORM] {
                tensor_info(content, &name::blk(il, part))?;
            }
        }
        let attn_gate = hp.behavior.attn_gate_tensor && spec.delta().is_none();
        if attn_gate {
            tensor_info(content, &name::blk(il, name::ATTN_GATE))?;
        }
        // A K/V owner without `attn_v` reads its values from the key
        // projection (llama.cpp: "if v_proj is not present, use k_proj").
        let v_from_k =
            owns && hp.behavior.gemma4_extras && qkv == Qkv::Split && !has_part(name::ATTN_V);
        Ok(Self {
            qkv,
            biases,
            q_norm: has_part(name::ATTN_Q_NORM),
            k_norm: owns && has_part(name::ATTN_K_NORM),
            post_attn_norm,
            post_ffw_norm,
            attn_gate,
            mla,
            v_from_k,
            qkv_gate_merged: has_part(name::ATTN_QKV_GATE),
            beta_alpha_merged: has_part(name::SSM_BETA_ALPHA),
            hc_attn_merged: has_part(name::HC_ATTN_DOWN_INJECT),
            hc_ffn_merged: has_part(name::HC_FFN_DOWN_INJECT),
            ffn,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_follow_the_gguf_scheme() {
        assert_eq!(name::blk(3, name::ATTN_Q), "blk.3.attn_q.weight");
        assert_eq!(name::blk_bias(0, name::ATTN_K), "blk.0.attn_k.bias");
        assert_eq!(name::blk_bare(2, name::SSM_A), "blk.2.ssm_a");
        assert_eq!(name::blk_bias(2, name::SSM_DT), "blk.2.ssm_dt.bias");
        #[cfg(any(
            feature = "provider-local-drafters",
            feature = "provider-local-convert"
        ))]
        assert_eq!(
            name::blk(24, name::NEXTN_EH_PROJ),
            "blk.24.nextn.eh_proj.weight"
        );
    }

    #[test]
    fn ffn_norm_part_follows_the_architecture_flag() {
        assert_eq!(ffn_norm_part(false), "ffn_norm");
        assert_eq!(ffn_norm_part(true), "post_attention_norm");
    }
}
