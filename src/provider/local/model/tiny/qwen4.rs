//! A tiny `qwen4exp` model: four gated residual streams, gated delta-net
//! layers with a sigmoid output gate, gated attention with block-sparse
//! selection, an n-gram embedding on layer 1, a softmax-routed MoE with a
//! shared expert, and a trailing multi-token-prediction block.
//!
//! Five trunk layers (recurrent 0, 1, 2 and 4, attention 3) over the usual
//! tiny width (64). The indexer keeps 8 positions in groups of 4, so a query
//! past position 11 sees more than two groups and attends sparsely; the
//! context is 96. The n-gram layer hashes orders 2 and 3 with two heads each
//! into a 64-row table of 16-wide rows.

use super::{
    GgmlDType, Lcg, N_EMBD, TinyModel, VOCAB, Value, f32_tensor, kv, norm, overlay, quantize,
    quantized, temp_path, u, write_retyped,
};
use candle_core::quantized::QTensor;

pub(crate) const Q4_STREAMS: usize = 4;
pub(crate) const Q4_RANK: usize = 32;
pub(crate) const Q4_N_HEAD: usize = 4;
pub(crate) const Q4_N_KV: usize = 2;
pub(crate) const Q4_HEAD: usize = 16;
pub(crate) const Q4_ROPE_DIMS: usize = 8;
pub(crate) const Q4_NK: usize = 2;
pub(crate) const Q4_NV: usize = 4;
pub(crate) const Q4_DK: usize = 8;
pub(crate) const Q4_DV: usize = 16;
pub(crate) const Q4_CONV: usize = 4;
pub(crate) const Q4_EXPERTS: usize = 8;
pub(crate) const Q4_USED: usize = 2;
pub(crate) const Q4_FF: usize = 32;
pub(crate) const Q4_SHARED_FF: usize = 32;
pub(crate) const Q4_INDEX_HEADS: usize = 2;
pub(crate) const Q4_INDEX_DIM: usize = 16;
pub(crate) const Q4_RATIO: usize = 4;
pub(crate) const Q4_NGRAM: usize = 3;
pub(crate) const Q4_NGRAM_HEADS: usize = 2;
pub(crate) const Q4_ROW_DIM: usize = 16;
pub(crate) const Q4_PLE_KERNEL: usize = 4;
pub(crate) const Q4_PLE_LAYER: usize = 1;
pub(crate) const Q4_EOS: u32 = 1;
pub(crate) const Q4_SIZES: [u64; 4] = [11, 13, 17, 19];
pub(crate) const Q4_OFFSETS: [u64; 4] = [0, 11, 24, 41];
pub(crate) const Q4_MULT: [u64; 3] = [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F, 1_442_695_041];
pub(crate) const Q4_TABLE_ROWS: usize = 64;
pub(crate) const Q4_CONTEXT: usize = 96;
pub(crate) const Q4_EPS: f32 = 1e-6;

/// A tiny `qwen4exp` model.
#[derive(Clone)]
pub(crate) struct TinyQwen4 {
    /// Trunk layers: every fourth is attention, the rest recurrent.
    pub(crate) trunk_layers: usize,
    /// Trailing prediction blocks.
    pub(crate) nextn_layers: usize,
    /// Write the merged pairs (`attn_qkv_gate`, `ssm_beta_alpha`,
    /// `hc_*_down_inject`) instead of their halves; the values are the same.
    pub(crate) merged: bool,
    /// `attention.indexer.top_k`.
    pub(crate) top_k: usize,
    /// The matmul weights' type.
    pub(crate) dtype: GgmlDType,
    /// Metadata keys (relative to `qwen4exp.`) written over the defaults.
    pub(crate) meta: Vec<(String, Value)>,
}

impl Default for TinyQwen4 {
    fn default() -> Self {
        Self {
            trunk_layers: 5,
            nextn_layers: 1,
            merged: true,
            top_k: 8,
            dtype: GgmlDType::Q8_0,
            meta: Vec::new(),
        }
    }
}

impl TinyQwen4 {
    /// Whether block `il` is a delta-net layer.
    pub(crate) fn is_recurrent(&self, il: usize) -> bool {
        il < self.trunk_layers && !(il + 1).is_multiple_of(4)
    }
}

/// The delta-net convolution width: query, key and value.
pub(crate) const fn q4_conv_dim() -> usize {
    2 * Q4_NK * Q4_DK + Q4_NV * Q4_DV
}

/// Write the model `s` describes.
pub(crate) fn write_qwen4(s: &TinyQwen4) -> TinyModel {
    let p = "qwen4exp";
    let path = temp_path(p);
    let mut rng = Lcg(4);
    let dt = s.dtype;
    let (sw, r) = (Q4_STREAMS * N_EMBD, Q4_RANK);
    let (conv_dim, value_dim) = (q4_conv_dim(), Q4_NV * Q4_DV);
    let q_width = Q4_N_HEAD * Q4_HEAD;
    let kv_width = Q4_N_KV * Q4_HEAD;
    let ple_width = (Q4_NGRAM - 1) * Q4_NGRAM_HEADS * Q4_ROW_DIM;
    let mut tensors: Vec<(String, QTensor)> = Vec::new();
    let mut add = |n: String, t: QTensor| tensors.push((n, t));
    // A pair of matrices over one input: merged as one tensor, or its rows
    // split under the two names; the values are drawn once.
    let pair = |rng: &mut Lcg,
                add: &mut dyn FnMut(String, QTensor),
                names: [String; 3],
                rows: [usize; 2],
                cols: usize,
                scale: f32| {
        let values = rng.values((rows[0] + rows[1]) * cols, scale);
        if s.merged {
            add(
                names[0].clone(),
                quantize(values, &[rows[0] + rows[1], cols], dt),
            );
        } else {
            let (a, b) = values.split_at(rows[0] * cols);
            add(names[1].clone(), quantize(a.to_vec(), &[rows[0], cols], dt));
            add(names[2].clone(), quantize(b.to_vec(), &[rows[1], cols], dt));
        }
    };

    add(
        "token_embd.weight".into(),
        quantized(&mut rng, &[VOCAB, N_EMBD], GgmlDType::Q8_0, 0.5),
    );
    add(
        "output.weight".into(),
        quantized(&mut rng, &[VOCAB, N_EMBD], GgmlDType::Q8_0, 0.5),
    );
    add("output_hc_norm.weight".into(), norm(&mut rng, sw));
    add(
        "output_hc_down.weight".into(),
        quantized(&mut rng, &[r, sw], dt, 0.3),
    );
    add(
        "output_hc_up.weight".into(),
        quantized(&mut rng, &[sw, r], dt, 0.3),
    );
    add(
        "per_layer_token_embd.weight".into(),
        quantized(&mut rng, &[Q4_TABLE_ROWS, Q4_ROW_DIM], GgmlDType::F16, 0.5),
    );
    for il in 0..s.trunk_layers + s.nextn_layers {
        let b = |part: &str| format!("blk.{il}.{part}.weight");
        for site in ["attn", "ffn"] {
            add(b(&format!("hc_{site}_norm")), norm(&mut rng, sw));
            pair(
                &mut rng,
                &mut add,
                [
                    b(&format!("hc_{site}_down_inject")),
                    b(&format!("hc_{site}_down")),
                    b(&format!("hc_{site}_inject")),
                ],
                [r, Q4_STREAMS],
                sw,
                0.3,
            );
            add(
                b(&format!("hc_{site}_up")),
                quantized(&mut rng, &[sw, r], dt, 0.3),
            );
        }
        if s.is_recurrent(il) {
            pair(
                &mut rng,
                &mut add,
                [b("attn_qkv_gate"), b("attn_qkv"), b("attn_gate")],
                [conv_dim, value_dim],
                N_EMBD,
                0.3,
            );
            pair(
                &mut rng,
                &mut add,
                [b("ssm_beta_alpha"), b("ssm_beta"), b("ssm_alpha")],
                [Q4_NV, Q4_NV],
                N_EMBD,
                0.5,
            );
            add(
                b("ssm_out"),
                quantized(&mut rng, &[N_EMBD, value_dim], dt, 0.3),
            );
            add(
                b("ssm_conv1d"),
                quantized(&mut rng, &[conv_dim, Q4_CONV], GgmlDType::F32, 0.6),
            );
            add(b("ssm_norm"), norm(&mut rng, Q4_DV));
            let a: Vec<f32> = rng
                .values(Q4_NV, 1.0)
                .iter()
                .map(|x| -(0.2 + 1.5 * x.abs()))
                .collect();
            add(format!("blk.{il}.ssm_a"), f32_tensor(a));
            add(
                format!("blk.{il}.ssm_dt.bias"),
                f32_tensor(rng.values(Q4_NV, 1.0)),
            );
        } else {
            add(
                b("attn_q"),
                quantized(&mut rng, &[2 * q_width, N_EMBD], dt, 0.3),
            );
            add(
                b("attn_k"),
                quantized(&mut rng, &[kv_width, N_EMBD], dt, 0.3),
            );
            add(
                b("attn_v"),
                quantized(&mut rng, &[kv_width, N_EMBD], dt, 0.3),
            );
            add(b("attn_q_norm"), norm(&mut rng, Q4_HEAD));
            add(b("attn_k_norm"), norm(&mut rng, Q4_HEAD));
            add(
                b("attn_output"),
                quantized(&mut rng, &[N_EMBD, q_width], dt, 0.3),
            );
            add(
                b("indexer.q_proj"),
                quantized(&mut rng, &[Q4_INDEX_HEADS * Q4_INDEX_DIM, N_EMBD], dt, 0.5),
            );
            add(
                b("indexer.k_proj"),
                quantized(&mut rng, &[Q4_INDEX_DIM, N_EMBD], dt, 0.5),
            );
            add(b("indexer.q_norm"), norm(&mut rng, Q4_INDEX_DIM));
            add(b("indexer.k_norm"), norm(&mut rng, Q4_INDEX_DIM));
        }
        if il == Q4_PLE_LAYER {
            add(b("ple_key"), quantized(&mut rng, &[sw, ple_width], dt, 0.3));
            add(
                b("ple_value"),
                quantized(&mut rng, &[N_EMBD, ple_width], dt, 0.3),
            );
            for part in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                add(b(part), norm(&mut rng, sw));
            }
            add(
                b("ple_conv1d"),
                quantized(&mut rng, &[sw, Q4_PLE_KERNEL], GgmlDType::F16, 0.6),
            );
        }
        add(
            b("ffn_gate_inp"),
            quantized(&mut rng, &[Q4_EXPERTS, N_EMBD], GgmlDType::F32, 0.8),
        );
        for part in ["ffn_gate_exps", "ffn_up_exps"] {
            add(
                b(part),
                quantized(&mut rng, &[Q4_EXPERTS, Q4_FF, N_EMBD], GgmlDType::Q4_0, 0.3),
            );
        }
        add(
            b("ffn_down_exps"),
            quantized(&mut rng, &[Q4_EXPERTS, N_EMBD, Q4_FF], GgmlDType::Q4_0, 0.3),
        );
        for part in ["ffn_gate_shexp", "ffn_up_shexp"] {
            add(
                b(part),
                quantized(&mut rng, &[Q4_SHARED_FF, N_EMBD], dt, 0.3),
            );
        }
        add(
            b("ffn_down_shexp"),
            quantized(&mut rng, &[N_EMBD, Q4_SHARED_FF], dt, 0.3),
        );
        add(
            b("ffn_gate_inp_shexp"),
            quantized(&mut rng, &[N_EMBD], GgmlDType::F32, 0.8),
        );
        if il >= s.trunk_layers {
            add(
                b("nextn.eh_proj"),
                quantized(&mut rng, &[N_EMBD, 2 * N_EMBD], dt, 0.3),
            );
            add(b("nextn.enorm"), norm(&mut rng, N_EMBD));
            add(b("nextn.hnorm"), norm(&mut rng, sw));
            add(b("nextn.hc_head_norm"), norm(&mut rng, sw));
            add(
                b("nextn.hc_head_down"),
                quantized(&mut rng, &[r, sw], dt, 0.3),
            );
            add(
                b("nextn.hc_head_up"),
                quantized(&mut rng, &[sw, r], dt, 0.3),
            );
        }
    }

    let n_block = s.trunk_layers + s.nextn_layers;
    let u64s = |v: &[u64]| Value::Array(v.iter().map(|&x| Value::U64(x)).collect());
    let mut meta = vec![
        kv("general.architecture", Value::String(p.into())),
        kv(&format!("{p}.block_count"), u(n_block)),
        kv(&format!("{p}.context_length"), u(Q4_CONTEXT)),
        kv(&format!("{p}.embedding_length"), u(N_EMBD)),
        kv(&format!("{p}.attention.head_count"), u(Q4_N_HEAD)),
        kv(&format!("{p}.attention.head_count_kv"), u(Q4_N_KV)),
        kv(&format!("{p}.attention.key_length"), u(Q4_HEAD)),
        kv(&format!("{p}.attention.value_length"), u(Q4_HEAD)),
        kv(
            &format!("{p}.attention.layer_norm_rms_epsilon"),
            Value::F32(Q4_EPS),
        ),
        kv(
            &format!("{p}.rope.dimension_sections"),
            Value::Array(vec![u(2), u(1), u(1), u(0)]),
        ),
        kv(&format!("{p}.rope.freq_base"), Value::F32(1e7)),
        kv(&format!("{p}.rope.dimension_count"), u(Q4_ROPE_DIMS)),
        kv(&format!("{p}.expert_count"), u(Q4_EXPERTS)),
        kv(&format!("{p}.expert_used_count"), u(Q4_USED)),
        kv(&format!("{p}.expert_feed_forward_length"), u(Q4_FF)),
        kv(
            &format!("{p}.expert_shared_feed_forward_length"),
            u(Q4_SHARED_FF),
        ),
        kv(&format!("{p}.ssm.conv_kernel"), u(Q4_CONV)),
        kv(&format!("{p}.ssm.state_size"), u(Q4_DK)),
        kv(&format!("{p}.ssm.group_count"), u(Q4_NK)),
        kv(&format!("{p}.ssm.time_step_rank"), u(Q4_NV)),
        kv(&format!("{p}.ssm.inner_size"), u(value_dim)),
        kv(&format!("{p}.full_attention_interval"), u(4)),
        kv(
            &format!("{p}.attention.recurrent_layers"),
            Value::Array(
                (0..n_block)
                    .map(|il| Value::Bool(s.is_recurrent(il)))
                    .collect(),
            ),
        ),
        kv(&format!("{p}.nextn_predict_layers"), u(s.nextn_layers)),
        kv(&format!("{p}.hyper_connection.count"), u(Q4_STREAMS)),
        kv(&format!("{p}.hyper_connection.low_rank"), u(Q4_RANK)),
        kv(
            &format!("{p}.attention.indexer.head_count"),
            u(Q4_INDEX_HEADS),
        ),
        kv(
            &format!("{p}.attention.indexer.key_length"),
            u(Q4_INDEX_DIM),
        ),
        kv(&format!("{p}.attention.indexer.top_k"), u(s.top_k)),
        kv(
            &format!("{p}.attention.compress_ratios"),
            Value::Array(
                (0..n_block)
                    .map(|il| {
                        Value::I32(if s.is_recurrent(il) {
                            0
                        } else {
                            Q4_RATIO as i32
                        })
                    })
                    .collect(),
            ),
        ),
        kv(
            &format!("{p}.ple.layers"),
            Value::Array(vec![u(Q4_PLE_LAYER)]),
        ),
        kv(&format!("{p}.ple.ngram_size"), u(Q4_NGRAM)),
        kv(&format!("{p}.ple.heads_per_ngram"), u(Q4_NGRAM_HEADS)),
        kv(&format!("{p}.ple.conv_kernel"), u(Q4_PLE_KERNEL)),
        kv(&format!("{p}.ple.eos_token_id"), u(Q4_EOS as usize)),
        kv(
            &format!("{p}.embedding_length_per_layer_input"),
            u(Q4_ROW_DIM),
        ),
        kv(&format!("{p}.ple.layer_multipliers"), u64s(&Q4_MULT)),
        kv(&format!("{p}.ple.head_offsets"), u64s(&Q4_OFFSETS)),
        kv(&format!("{p}.ple.head_vocab_sizes"), u64s(&Q4_SIZES)),
    ];
    overlay(&mut meta, p, &s.meta);
    write_retyped(&path, &meta, &tensors, &Vec::new());
    TinyModel { path }
}
