//! Qwen4 MoE (`qwen4exp`) on the CPU engine: the tiny model against itself
//! (storage forms, chunking, batching, rollback, snapshots, tiers) and
//! against a direct f64 computation of the architecture's definition.

use crate::provider::local::gguf::Content;

use super::super::paged::KvPools;
use super::super::tiny::qwen4::*;
use super::super::tiny::{Q4_EOS, TinyModel, TinyQwen4, load_sized, write_qwen4};
use super::super::{SeqRows, StateSlot};
use super::*;

const CTX: usize = Q4_CONTEXT;
const V: usize = VOCAB_SIZE;
const VOCAB_SIZE: usize = super::super::tiny::VOCAB;

fn engine(model: &TinyModel) -> Transformer {
    let content = Content::open(&model.path).unwrap();
    Transformer::load(&content, CTX).unwrap()
}

/// A prompt over the tiny vocabulary that holds the EOS id (1) twice.
fn prompt(n: usize) -> Vec<u32> {
    let mut p: Vec<u32> = (0..n as u32).map(|i| (i * 7 + 3 + i / 5) % 16).collect();
    for t in &mut p {
        if *t == Q4_EOS {
            *t = 2;
        }
    }
    for at in [5, 23] {
        if at < n {
            p[at] = Q4_EOS;
        }
    }
    p
}

fn all_logits(e: &mut Transformer, tokens: &[u32], start: usize) -> Vec<f32> {
    e.forward_ext(tokens, start, Want::All, Hidden::None, true)
        .unwrap()
        .logits
        .unwrap()
}

fn chunked(e: &mut Transformer, tokens: &[u32], size: usize) -> Vec<f32> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < tokens.len() {
        let end = (at + size).min(tokens.len());
        out.extend(all_logits(e, &tokens[at..end], at));
        at = end;
    }
    out
}

#[test]
fn qwen4_tiny_model_runs_and_attends_sparsely() {
    let model = write_qwen4(&TinyQwen4::default());
    let mut e = engine(&model);
    let p = prompt(40);
    let logits = all_logits(&mut e, &p, 0);
    assert_eq!(logits.len(), 40 * V);
    assert!(logits.iter().all(|v| v.is_finite()));
    // A budget that keeps every group changes nothing before the first
    // query that sees more groups than the default budget (two), and changes
    // that one.
    let dense = write_qwen4(&TinyQwen4 {
        top_k: 64,
        ..TinyQwen4::default()
    });
    let d = all_logits(&mut engine(&dense), &p, 0);
    let first = logits.iter().zip(&d).position(|(a, b)| a != b);
    // Position 11 is the first to see three groups.
    assert_eq!(first.map(|i| i / V), Some(11), "dense up to position 10");
}

#[test]
fn qwen4_loads_merged_and_split_files_alike() {
    let merged = write_qwen4(&TinyQwen4::default());
    let split = write_qwen4(&TinyQwen4 {
        merged: false,
        ..TinyQwen4::default()
    });
    let p = prompt(40);
    assert_eq!(
        all_logits(&mut engine(&merged), &p, 0),
        all_logits(&mut engine(&split), &p, 0)
    );
}

#[test]
fn qwen4_chunking_never_changes_a_bit() {
    let model = write_qwen4(&TinyQwen4::default());
    let p = prompt(40);
    let want = all_logits(&mut engine(&model), &p, 0);
    for size in [16, 7, 1] {
        assert_eq!(
            chunked(&mut engine(&model), &p, size),
            want,
            "chunks of {size}"
        );
    }
}

#[test]
fn qwen4_batched_rows_equal_solo_rows() {
    let model = write_qwen4(&TinyQwen4::default());
    let seqs_tokens: [Vec<u32>; 3] = [prompt(50), prompt(61)[11..].to_vec(), prompt(37)];
    let steps: &[&[(usize, usize)]] = &[
        &[(0, 21), (1, 9), (2, 30)],
        &[(0, 1), (1, 1), (2, 1)],
        &[(0, 4), (2, 3)],
        &[(1, 17), (2, 1)],
        &[(0, 24), (1, 20)],
    ];
    let sizing = Sizing {
        max_sequences: 3,
        kv_tokens: 192,
        max_rows: 32,
    };
    let mut batched = load_sized(&model, CTX, &sizing);
    let mut pools = KvPools::new(batched.kv_layout());
    let mut seqs: Vec<_> = (0..3).map(|_| pools.seq()).collect();
    let mut solo: Vec<Transformer> = (0..3).map(|_| engine(&model)).collect();
    let mut lens = [0usize; 3];
    for (n, step) in steps.iter().enumerate() {
        for &(i, rows) in *step {
            pools.reserve(&mut seqs[i], lens[i] + rows).unwrap();
        }
        let batch = Batch {
            rows: step
                .iter()
                .map(|&(i, rows)| SeqRows {
                    tokens: &seqs_tokens[i][lens[i]..lens[i] + rows],
                    start_pos: lens[i],
                    history: &seqs_tokens[i][..lens[i]],
                    tables: &seqs[i].tables,
                    state: StateSlot(i),
                    want: Want::All,
                    hidden: Hidden::Residual,
                    greedy: false,
                })
                .collect(),
            exact: true,
        };
        let outs = batched.forward_batch(&batch).unwrap();
        for (&(i, rows), out) in step.iter().zip(&outs) {
            let alone = solo[i]
                .forward_ext(
                    &seqs_tokens[i][lens[i]..lens[i] + rows],
                    lens[i],
                    Want::All,
                    Hidden::Residual,
                    true,
                )
                .unwrap();
            assert_eq!(out.logits, alone.logits, "step {n}, sequence {i}");
            assert_eq!(out.hidden, alone.hidden, "step {n}, sequence {i}");
            assert_eq!(
                out.hidden.as_ref().map(Vec::len),
                Some(rows * Q4_STREAMS * super::super::tiny::N_EMBD)
            );
            lens[i] += rows;
        }
    }
}

#[test]
fn qwen4_rolls_back_into_the_last_call() {
    let model = write_qwen4(&TinyQwen4::default());
    let p = prompt(40);
    let want = all_logits(&mut engine(&model), &p, 0);
    for keep in [31, 32, 33, 34] {
        let mut e = engine(&model);
        all_logits(&mut e, &p[..16], 0);
        all_logits(&mut e, &p[16..30], 16);
        all_logits(&mut e, &p[30..35], 30);
        let kept = e.truncate_cache(keep);
        assert_eq!(kept, keep, "a position inside the last call is kept");
        let got = all_logits(&mut e, &p[kept..], kept);
        assert_eq!(got, want[kept * V..], "rolled back to {keep}");
    }
}

#[test]
fn qwen4_snapshot_restores_at_a_block() {
    let model = write_qwen4(&TinyQwen4::default());
    let sizing = Sizing {
        max_sequences: 2,
        kv_tokens: 192,
        max_rows: 32,
    };
    let mut m = load_sized(&model, CTX, &sizing);
    let mut pools = KvPools::new(m.kv_layout());
    let p = prompt(48);
    let mut a = pools.seq();
    let mut snapshot = None;
    let mut at = 0;
    while at < p.len() {
        let end = (at + 16).min(p.len());
        pools.reserve(&mut a, end).unwrap();
        let batch = Batch {
            rows: vec![SeqRows {
                tokens: &p[at..end],
                start_pos: at,
                history: &p[..at],
                tables: &a.tables,
                state: StateSlot(0),
                want: Want::None,
                hidden: Hidden::None,
                greedy: false,
            }],
            exact: true,
        };
        m.forward_batch(&batch).unwrap();
        a.len = end;
        pools.publish(&mut a, &p);
        if end == 32 {
            snapshot = m.snapshot(0);
        }
        at = end;
    }
    pools.finish(&mut a, &p);
    let mut q = p[..40].to_vec();
    q.extend_from_slice(&[4, 1, 6, 9, 2, 3]);
    let hit = pools.lookup(&q);
    assert_eq!(hit.len, 32, "the prefix store holds the first two blocks");
    let mut b = hit.into_seq();
    pools.reserve(&mut b, q.len()).unwrap();
    m.restore(1, &snapshot.unwrap(), 32).unwrap();
    let batch = Batch {
        rows: vec![SeqRows {
            tokens: &q[32..],
            start_pos: 32,
            history: &q[..32],
            tables: &b.tables,
            state: StateSlot(1),
            want: Want::All,
            hidden: Hidden::None,
            greedy: false,
        }],
        exact: true,
    };
    let warm = m.forward_batch(&batch).unwrap().remove(0).logits.unwrap();
    let cold = all_logits(&mut engine(&model), &q, 0);
    assert_eq!(warm, cold[32 * V..]);
}

#[test]
fn qwen4_tiered_experts_match_resident() {
    use crate::provider::local::{ExpertPlacement, ExpertTiers};
    let model = write_qwen4(&TinyQwen4::default());
    let p = prompt(40);
    let want = chunked(&mut engine(&model), &p, 16);
    let content = Content::open(&model.path).unwrap();
    let tiers = ExpertTiers {
        ram_bytes: 64 * 1024,
        loader_threads: 2,
        ..ExpertTiers::default()
    };
    let mut tiered = Transformer::load_placed(
        &content,
        CTX,
        &ExpertPlacement::Tiered(tiers),
        &Sizing::single(CTX),
        &crate::provider::local::EngramCache::default(),
    )
    .unwrap();
    assert_eq!(chunked(&mut tiered, &p, 16), want);
}

// ---- the f64 reference ------------------------------------------------------

/// The tiny model's tensors as f64, row-major in candle order.
struct Weights(Content);

impl Weights {
    fn get(&self, name: &str) -> Vec<f64> {
        let info = &self.0.tensor_infos[name];
        let bytes = self.0.reader().bytes(name).unwrap();
        dequantize_bytes(info.dtype, &bytes, info.shape.dims())
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect()
    }

    fn blk(&self, il: usize, part: &str) -> Vec<f64> {
        self.get(&format!("blk.{il}.{part}.weight"))
    }
}

const EPS: f64 = 1e-6;

fn matvec(w: &[f64], x: &[f64]) -> Vec<f64> {
    w.chunks_exact(x.len())
        .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn dot64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn rmsn(x: &[f64], w: &[f64]) -> Vec<f64> {
    let inv = 1.0 / (dot64(x, x) / x.len() as f64 + EPS).sqrt();
    x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
}

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sig(x)
}

/// NEOX rotation of the first `Q4_ROPE_DIMS` values at `pos` (base 1e7).
fn rope(v: &mut [f64], pos: usize) {
    let half = Q4_ROPE_DIMS / 2;
    for i in 0..half {
        let theta = pos as f64 * 1e7f64.powf(-((2 * i) as f64) / Q4_ROPE_DIMS as f64);
        let (c, s) = (theta.cos(), theta.sin());
        let (a, b) = (v[i], v[i + half]);
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}

/// A gated site over one stream row: the block input and the write-back
/// weights (empty at a head site).
fn site(x: &[f64], norm: &[f64], down: &[f64], up: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (s, d) = (Q4_STREAMS, x.len() / Q4_STREAMS);
    let xn: Vec<f64> = (0..s)
        .flat_map(|st| rmsn(&x[st * d..(st + 1) * d], &norm[st * d..(st + 1) * d]))
        .collect();
    let z: Vec<f64> = matvec(down, &xn).iter().map(|v| v / s as f64).collect();
    let lo: Vec<f64> = z[..Q4_RANK].iter().map(|&v| silu(v)).collect();
    let gate = matvec(up, &lo);
    let mixed = (0..d)
        .map(|i| {
            (0..s)
                .map(|st| sig(gate[st * d + i]) * xn[st * d + i])
                .sum::<f64>()
                / s as f64
        })
        .collect();
    let w = z[Q4_RANK..].iter().map(|&v| 2.0 * sig(v)).collect();
    (mixed, w)
}

fn combine(x: &mut [f64], y: &[f64], w: &[f64]) {
    let d = y.len();
    for (st, ws) in w.iter().enumerate() {
        for i in 0..d {
            x[st * d + i] += ws * y[i];
        }
    }
}

/// The MoE FFN with its shared expert over one row.
fn moe(wt: &Weights, il: usize, f: &[f64]) -> Vec<f64> {
    let (e_n, ff, d) = (Q4_EXPERTS, Q4_FF, f.len());
    let logits = matvec(&wt.blk(il, "ffn_gate_inp"), f);
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = logits.iter().map(|l| (l - max).exp()).collect();
    let sum: f64 = ex.iter().sum();
    let mut order: Vec<usize> = (0..e_n).collect();
    order.sort_by(|a, b| ex[*b].total_cmp(&ex[*a]).then(a.cmp(b)));
    let picked = &order[..Q4_USED];
    let norm: f64 = picked.iter().map(|&e| ex[e] / sum).sum();
    let (gates, ups, downs) = (
        wt.blk(il, "ffn_gate_exps"),
        wt.blk(il, "ffn_up_exps"),
        wt.blk(il, "ffn_down_exps"),
    );
    let mut out = vec![0.0; d];
    for &e in picked {
        let weight = ex[e] / sum / norm;
        let g = matvec(&gates[e * ff * d..(e + 1) * ff * d], f);
        let u = matvec(&ups[e * ff * d..(e + 1) * ff * d], f);
        let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
        let y = matvec(&downs[e * d * ff..(e + 1) * d * ff], &a);
        for (o, v) in out.iter_mut().zip(y) {
            *o += weight * v;
        }
    }
    let g = matvec(&wt.blk(il, "ffn_gate_shexp"), f);
    let u = matvec(&wt.blk(il, "ffn_up_shexp"), f);
    let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
    let shared = matvec(&wt.blk(il, "ffn_down_shexp"), &a);
    let gate = sig(dot64(&wt.blk(il, "ffn_gate_inp_shexp"), f));
    out.iter().zip(shared).map(|(o, s)| o + gate * s).collect()
}

/// The gated delta-net over every position of one sequence.
fn delta(wt: &Weights, il: usize, h: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (nk, nv, dk, dv, kk) = (Q4_NK, Q4_NV, Q4_DK, Q4_DV, Q4_CONV);
    let (cd, vd, kd) = (q4_conv_dim(), nv * dv, nk * dk);
    let qkvz = wt.blk(il, "attn_qkv_gate");
    let ba = wt.blk(il, "ssm_beta_alpha");
    let conv = wt.blk(il, "ssm_conv1d");
    let norm = wt.blk(il, "ssm_norm");
    let a = wt.get(&format!("blk.{il}.ssm_a"));
    let dt = wt.get(&format!("blk.{il}.ssm_dt.bias"));
    let out_w = wt.blk(il, "ssm_out");
    let rows: Vec<Vec<f64>> = h.iter().map(|x| matvec(&qkvz, x)).collect();
    let gates: Vec<Vec<f64>> = h.iter().map(|x| matvec(&ba, x)).collect();
    let mut state = vec![0f64; nv * dk * dv];
    let l2 = |v: &[f64]| -> Vec<f64> {
        let inv = 1.0 / (dot64(v, v) + 1e-6).sqrt();
        v.iter().map(|x| x * inv).collect()
    };
    let mut outs = Vec::new();
    for t in 0..h.len() {
        let x: Vec<f64> = (0..cd)
            .map(|c| {
                let sum: f64 = (0..kk)
                    .map(|i| {
                        let ti = t as isize - (kk as isize - 1) + i as isize;
                        if ti < 0 {
                            0.0
                        } else {
                            conv[c * kk + i] * rows[ti as usize][c]
                        }
                    })
                    .sum();
                silu(sum)
            })
            .collect();
        let z = &rows[t][cd..cd + vd];
        let mut o_all = vec![0f64; vd];
        for hh in 0..nv {
            let hk = hh % nk;
            let q: Vec<f64> = l2(&x[hk * dk..(hk + 1) * dk])
                .iter()
                .map(|v| v / (dk as f64).sqrt())
                .collect();
            let k = l2(&x[kd + hk * dk..kd + (hk + 1) * dk]);
            let v = &x[2 * kd + hh * dv..2 * kd + (hh + 1) * dv];
            let beta = sig(gates[t][hh]);
            let pre = gates[t][nv + hh] + dt[hh];
            let decay = (a[hh] * if pre > 20.0 { pre } else { pre.exp().ln_1p() }).exp();
            let m = &mut state[hh * dk * dv..(hh + 1) * dk * dv];
            m.iter_mut().for_each(|e| *e *= decay);
            let mem: Vec<f64> = (0..dv)
                .map(|j| (0..dk).map(|r| m[r * dv + j] * k[r]).sum())
                .collect();
            let dl: Vec<f64> = (0..dv).map(|j| (v[j] - mem[j]) * beta).collect();
            for r in 0..dk {
                for j in 0..dv {
                    m[r * dv + j] += k[r] * dl[j];
                }
            }
            let o: Vec<f64> = (0..dv)
                .map(|j| (0..dk).map(|r| m[r * dv + j] * q[r]).sum())
                .collect();
            let normed = rmsn(&o, &norm);
            for j in 0..dv {
                o_all[hh * dv + j] = normed[j] * sig(z[hh * dv + j]);
            }
        }
        outs.push(matvec(&out_w, &o_all));
    }
    outs
}

/// Gated attention with the block-sparse selection over every position;
/// slot `p` sits at RoPE position `p + offset` (the prediction head's slots
/// are pairs, one position past their trunk row).
fn attention(
    wt: &Weights,
    il: usize,
    h: &[Vec<f64>],
    top_k: usize,
    offset: usize,
) -> Vec<Vec<f64>> {
    let (nh, nkv, d) = (Q4_N_HEAD, Q4_N_KV, Q4_HEAD);
    let (ih, idim, g) = (Q4_INDEX_HEADS, Q4_INDEX_DIM, Q4_RATIO);
    let blocks = top_k / g;
    let (wq, wk, wv, wo) = (
        wt.blk(il, "attn_q"),
        wt.blk(il, "attn_k"),
        wt.blk(il, "attn_v"),
        wt.blk(il, "attn_output"),
    );
    let (qn, kn) = (wt.blk(il, "attn_q_norm"), wt.blk(il, "attn_k_norm"));
    let (iqw, ikw) = (wt.blk(il, "indexer.q_proj"), wt.blk(il, "indexer.k_proj"));
    let (iqn, ikn) = (wt.blk(il, "indexer.q_norm"), wt.blk(il, "indexer.k_norm"));
    let mut keys: Vec<Vec<f64>> = Vec::new();
    let mut values: Vec<Vec<f64>> = Vec::new();
    let mut raw: Vec<Vec<f64>> = Vec::new();
    let mut pooled: Vec<Vec<f64>> = Vec::new();
    let mut outs = Vec::new();
    for (p, x) in h.iter().enumerate() {
        let kf = matvec(&wk, x);
        let mut k = Vec::new();
        for kh in 0..nkv {
            let mut v = rmsn(&kf[kh * d..(kh + 1) * d], &kn);
            rope(&mut v, p + offset);
            k.extend(v);
        }
        keys.push(k);
        values.push(matvec(&wv, x));
        raw.push(matvec(&ikw, x));
        if (p + 1) % g == 0 {
            let mut mean = vec![0f64; idim];
            for r in &raw[p + 1 - g..=p] {
                for (m, v) in mean.iter_mut().zip(r) {
                    *m += v / g as f64;
                }
            }
            let mut key = rmsn(&mean, &ikn);
            rope(&mut key, p + 1 - g + offset);
            pooled.push(key);
        }
        let visible = (p + 1) / g;
        let selected: Vec<usize> = if visible <= blocks {
            (0..=p).collect()
        } else {
            let iqf = matvec(&iqw, x);
            let iq: Vec<Vec<f64>> = (0..ih)
                .map(|hh| {
                    let mut v = rmsn(&iqf[hh * idim..(hh + 1) * idim], &iqn);
                    rope(&mut v, p + offset);
                    v
                })
                .collect();
            let scores: Vec<f64> = pooled[..visible]
                .iter()
                .map(|kp| {
                    iq.iter().map(|q| dot64(q, kp).max(0.0)).sum::<f64>() / (idim as f64).sqrt()
                })
                .collect();
            let mut order: Vec<usize> = (0..visible).collect();
            order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
            let mut picked: Vec<usize> = order[..blocks]
                .iter()
                .flat_map(|&gi| gi * g..gi * g + g)
                .collect();
            picked.extend(g * visible..=p);
            picked.sort_unstable();
            picked
        };
        let qf = matvec(&wq, x);
        let mut attn = Vec::new();
        for hh in 0..nh {
            let mut q = rmsn(&qf[hh * 2 * d..hh * 2 * d + d], &qn);
            rope(&mut q, p + offset);
            let gate = &qf[hh * 2 * d + d..(hh + 1) * 2 * d];
            let kh = hh / (nh / nkv);
            let s: Vec<f64> = selected
                .iter()
                .map(|&j| dot64(&q, &keys[j][kh * d..(kh + 1) * d]) / (d as f64).sqrt())
                .collect();
            let max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = s.iter().map(|v| (v - max).exp()).collect();
            let sum: f64 = e.iter().sum();
            for i in 0..d {
                let o: f64 = selected
                    .iter()
                    .zip(&e)
                    .map(|(&j, w)| w / sum * values[j][kh * d + i])
                    .sum();
                attn.push(o * sig(gate[i]));
            }
        }
        outs.push(matvec(&wo, &attn));
    }
    outs
}

/// The n-gram term added to every stream row of layer `il`.
fn ngram_term(wt: &Weights, il: usize, x: &mut [Vec<f64>], tokens: &[u32]) {
    let (sd, d) = (x[0].len(), super::super::tiny::N_EMBD);
    let (n, per, kern) = (Q4_NGRAM, Q4_NGRAM_HEADS, Q4_PLE_KERNEL);
    let table = wt.get("per_layer_token_embd.weight");
    let (key_w, val_w) = (wt.blk(il, "ple_key"), wt.blk(il, "ple_value"));
    let (nk, nq, nc) = (
        wt.blk(il, "ple_norm_key"),
        wt.blk(il, "ple_norm_query"),
        wt.blk(il, "ple_norm_conv"),
    );
    let conv = wt.blk(il, "ple_conv1d");
    let mut gv_all = Vec::new();
    let mut gn_all = Vec::new();
    for (p, row) in x.iter().enumerate() {
        let mut ctx = vec![u64::from(tokens[p])];
        let mut cut = false;
        for s in 1..n {
            let t = if p >= s { Some(tokens[p - s]) } else { None };
            cut = cut || t.is_none_or(|t| t == Q4_EOS);
            ctx.push(u64::from(if cut { Q4_EOS } else { t.unwrap() }));
        }
        let mut e = Vec::new();
        for m in 2..=n {
            let mut mixed = 0u64;
            for (j, c) in ctx.iter().enumerate().take(m) {
                mixed ^= c.wrapping_mul(Q4_MULT[j]);
            }
            for gi in 0..per {
                let i = (m - 2) * per + gi;
                let r = (mixed % Q4_SIZES[i] + Q4_OFFSETS[i]) as usize;
                e.extend_from_slice(&table[r * Q4_ROW_DIM..(r + 1) * Q4_ROW_DIM]);
            }
        }
        let key = matvec(&key_w, &e);
        let value = matvec(&val_w, &e);
        let mut gv = vec![0f64; sd];
        let mut gn = vec![0f64; sd];
        for st in 0..sd / d {
            let w = st * d..(st + 1) * d;
            let kn = rmsn(&key[w.clone()], &nk[w.clone()]);
            let qn = rmsn(&row[w.clone()], &nq[w.clone()]);
            let a = dot64(&kn, &qn) / (d as f64).sqrt();
            let gate = sig(a.signum() * a.abs().max(1e-6).sqrt());
            for i in 0..d {
                gv[st * d + i] = gate * value[i];
            }
            let normed = rmsn(&gv[w.clone()], &nc[w.clone()]);
            gn[w].copy_from_slice(&normed);
        }
        gv_all.push(gv);
        gn_all.push(gn);
    }
    for (p, row) in x.iter_mut().enumerate() {
        for c in 0..sd {
            let mut acc = 0.0;
            for k in 0..kern {
                let back = (kern - 1 - k) * n;
                if p >= back {
                    acc += conv[c * kern + k] * gn_all[p - back][c];
                }
            }
            row[c] += gv_all[p][c] + silu(acc);
        }
    }
}

/// The logits of every position of `tokens` by the definition, in f64.
fn reference_logits(model: &TinyModel, s: &TinyQwen4, tokens: &[u32]) -> Vec<f64> {
    let wt = Weights(Content::open(&model.path).unwrap());
    let d = super::super::tiny::N_EMBD;
    let emb = wt.get("token_embd.weight");
    let mut x: Vec<Vec<f64>> = tokens
        .iter()
        .map(|&t| {
            let row = &emb[t as usize * d..(t as usize + 1) * d];
            (0..Q4_STREAMS).flat_map(|_| row.iter().copied()).collect()
        })
        .collect();
    for il in 0..s.trunk_layers {
        if il == Q4_PLE_LAYER {
            ngram_term(&wt, il, &mut x, tokens);
        }
        let (norm, down, up) = (
            wt.blk(il, "hc_attn_norm"),
            wt.blk(il, "hc_attn_down_inject"),
            wt.blk(il, "hc_attn_up"),
        );
        let mixed: Vec<(Vec<f64>, Vec<f64>)> =
            x.iter().map(|r| site(r, &norm, &down, &up)).collect();
        let h: Vec<Vec<f64>> = mixed.iter().map(|m| m.0.clone()).collect();
        let y = if s.is_recurrent(il) {
            delta(&wt, il, &h)
        } else {
            attention(&wt, il, &h, s.top_k, 0)
        };
        for ((row, (_, w)), y) in x.iter_mut().zip(&mixed).zip(&y) {
            combine(row, y, w);
        }
        let (norm, down, up) = (
            wt.blk(il, "hc_ffn_norm"),
            wt.blk(il, "hc_ffn_down_inject"),
            wt.blk(il, "hc_ffn_up"),
        );
        for row in &mut x {
            let (f, w) = site(row, &norm, &down, &up);
            let y = moe(&wt, il, &f);
            combine(row, &y, &w);
        }
    }
    let (norm, down, up) = (
        wt.get("output_hc_norm.weight"),
        wt.get("output_hc_down.weight"),
        wt.get("output_hc_up.weight"),
    );
    let out = wt.get("output.weight");
    x.iter()
        .flat_map(|r| matvec(&out, &site(r, &norm, &down, &up).0))
        .collect()
}

#[test]
fn qwen4_matches_the_scalar_reference() {
    let spec = TinyQwen4::default();
    let model = write_qwen4(&spec);
    let p = prompt(40);
    let want = reference_logits(&model, &spec, &p);
    let content = Content::open(&model.path).unwrap();
    let mut e = Transformer::load_dequantized(&content, CTX).unwrap();
    let got = all_logits(&mut e, &p, 0);
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let err = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (f64::from(*g) - w).abs())
        .fold(0f64, f64::max);
    assert!(
        err / scale < 1e-4,
        "max error {err} against a largest logit of {scale}"
    );
}

/// One draft step of the in-trunk head after 29 committed pairs equals the
/// definition (`graph_mtp`): `eh_proj` over the embedding and each stream of
/// the whole-row-normed trunk residual, the block's sites, sparse attention
/// over the head's own slots, the experts, and the head site.
#[test]
#[cfg(feature = "provider-local-drafters")]
fn qwen4_head_step_matches_the_scalar_reference() {
    let spec = TinyQwen4::default();
    let model = write_qwen4(&spec);
    let content = Content::open(&model.path).unwrap();
    let mut trunk = Transformer::load_dequantized(&content, CTX).unwrap();
    let mut head = trunk.load_head_with(&content, true).unwrap();
    let p = prompt(30);
    let residual = trunk
        .forward_ext(&p, 0, Want::All, Hidden::Residual, true)
        .unwrap()
        .hidden
        .unwrap();
    let width = Q4_STREAMS * super::super::tiny::N_EMBD;
    assert_eq!(residual.len(), 30 * width);
    trunk.head_observe(&mut head, 0, &p, &residual).unwrap();
    let first = 7u32;
    let mut seen = Vec::new();
    trunk
        .head_draft(
            &head,
            &residual[29 * width..],
            first,
            30,
            1,
            &mut |l: &mut [f32]| {
                seen.push(l.to_vec());
                None
            },
        )
        .unwrap();

    let wt = Weights(Content::open(&model.path).unwrap());
    let il = spec.trunk_layers;
    let d = super::super::tiny::N_EMBD;
    let emb = wt.get("token_embd.weight");
    let (enorm, hnorm, eh) = (
        wt.blk(il, "nextn.enorm"),
        wt.blk(il, "nextn.hnorm"),
        wt.blk(il, "nextn.eh_proj"),
    );
    // Pair j: trunk row j with token j + 1 (the last one with `first`).
    let mut x: Vec<Vec<f64>> = (0..30)
        .map(|j| {
            let t = if j < 29 { p[j + 1] } else { first } as usize;
            let en = rmsn(&emb[t * d..(t + 1) * d], &enorm);
            let row: Vec<f64> = residual[j * width..(j + 1) * width]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let hn = rmsn(&row, &hnorm);
            (0..Q4_STREAMS)
                .flat_map(|s| {
                    let mut input = en.clone();
                    input.extend_from_slice(&hn[s * d..(s + 1) * d]);
                    matvec(&eh, &input)
                })
                .collect()
        })
        .collect();
    let (norm, down, up) = (
        wt.blk(il, "hc_attn_norm"),
        wt.blk(il, "hc_attn_down_inject"),
        wt.blk(il, "hc_attn_up"),
    );
    let mixed: Vec<(Vec<f64>, Vec<f64>)> = x.iter().map(|r| site(r, &norm, &down, &up)).collect();
    let h: Vec<Vec<f64>> = mixed.iter().map(|m| m.0.clone()).collect();
    let y = attention(&wt, il, &h, spec.top_k, 1);
    let last = &mut x[29];
    combine(last, &y[29], &mixed[29].1);
    let (norm, down, up) = (
        wt.blk(il, "hc_ffn_norm"),
        wt.blk(il, "hc_ffn_down_inject"),
        wt.blk(il, "hc_ffn_up"),
    );
    let (f, w) = site(last, &norm, &down, &up);
    combine(last, &moe(&wt, il, &f), &w);
    let (norm, down, up) = (
        wt.blk(il, "nextn.hc_head_norm"),
        wt.blk(il, "nextn.hc_head_down"),
        wt.blk(il, "nextn.hc_head_up"),
    );
    let want = matvec(&wt.get("output.weight"), &site(last, &norm, &down, &up).0);
    let got = &seen[0];
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let err = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (f64::from(*g) - w).abs())
        .fold(0f64, f64::max);
    assert!(
        err / scale < 1e-4,
        "max error {err} against a largest logit of {scale}"
    );
}
