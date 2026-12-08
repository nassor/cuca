//! The real Qwen4-35B-A3B against llama.cpp on the same file, gated by
//! `oracle { qwen4 { real "<part 1 of the GGUF>"; real_ref "<json>" } }` in
//! `cuca-test.kdl`. The reference holds, for a few prompts given as token
//! ids, llama.cpp's top-20 log-probabilities after the prompt and its greedy
//! continuation (`{"logits": [{"prompt_ids", "top": [{"id", "logprob"}]}],
//! "greedy": [{"prompt_ids", "tokens"}]}`).

use std::path::{Path, PathBuf};

use crate::provider::local::gguf::Content;
use crate::provider::local::tokenizer::golden::skip;

use super::*;

fn json(path: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = x.iter().map(|&v| f64::from(v - max).exp()).sum();
    x.iter().map(|&v| f64::from(v - max) - sum.ln()).collect()
}

fn argmax(x: &[f32]) -> u32 {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

fn real_files() -> Option<(PathBuf, PathBuf)> {
    let o = &crate::test_config::get().oracle.qwen4;
    match (o.real.clone(), o.real_ref.clone()) {
        (Some(m), Some(r)) if m.is_file() && r.is_file() => Some((m, r)),
        _ => {
            skip(
                "set `oracle { qwen4 { real \"...\"; real_ref \"...\" } }` in cuca-test.kdl (part 1 of a Qwen4-35B-A3B GGUF and its llama.cpp reference)",
            );
            None
        }
    }
}

/// llama.cpp's top-1 after each prompt is the engine's, or a near-tie in
/// llama.cpp's own ranking; the probabilities of llama.cpp's top 20 agree
/// within 0.25; the greedy continuations agree up to a near-tie.
///
/// The bounds are loose because the model is: activations go through 8-bit
/// quantization before every quantized matmul in both engines, a rounding
/// that flips on a 1e-4 change of its input moves a hyper-connection gate by
/// 1e-2, and 40 layers of four gated streams amplify that. llama.cpp against
/// itself with an f16 instead of an f32 K/V cache moves the probability of
/// the 3,954-token prompt's top-1 by 0.13 and tail log-probabilities by up to
/// 3.8; the engine stays within the same distance.
#[test]
fn qwen4_real_model_matches_llama_cpp() {
    let Some((model, reference)) = real_files() else {
        return;
    };
    let reference = json(&reference);
    let content = Content::open(&model).unwrap();
    let started = std::time::Instant::now();
    let mut m = Transformer::load(&content, 4096).unwrap();
    eprintln!("QWEN4|real|load {:.1} s", started.elapsed().as_secs_f64());

    let mut failures = Vec::new();
    for (i, entry) in reference["logits"].as_array().unwrap().iter().enumerate() {
        let prompt = ids(&entry["prompt_ids"]);
        m.truncate_cache(0);
        let started = std::time::Instant::now();
        let logits = m.forward(&prompt, 0, Want::Last).unwrap().unwrap();
        let secs = started.elapsed().as_secs_f64();
        let lp = log_softmax(&logits);
        let top = entry["top"].as_array().unwrap();
        let want_top1 = top[0]["id"].as_u64().unwrap() as u32;
        let mut worst = 0f64;
        let mut pairs = Vec::new();
        for (rank, t) in top.iter().enumerate() {
            let id = t["id"].as_u64().unwrap() as usize;
            let theirs = t["logprob"].as_f64().unwrap();
            if rank < 5 {
                pairs.push(format!("{id}: {:.3}/{theirs:.3}", lp[id]));
            }
            worst = worst.max((lp[id].exp() - theirs.exp()).abs());
        }
        let ours = argmax(&logits);
        eprintln!(
            "QWEN4|real|prompt {i}: {} tokens in {secs:.2} s, top-1 {ours} (llama.cpp {want_top1}), max |dp| over its top 20: {worst:.4} (log-probabilities engine/llama.cpp: {})",
            prompt.len(),
            pairs.join(", "),
        );
        if ours != want_top1 {
            let pick = top
                .iter()
                .find(|t| t["id"].as_u64() == Some(u64::from(ours)))
                .unwrap_or_else(|| {
                    panic!("prompt {i}: the engine's pick {ours} is not in llama.cpp's top 20")
                });
            let gap = top[0]["logprob"].as_f64().unwrap() - pick["logprob"].as_f64().unwrap();
            assert!(
                gap < 0.5,
                "prompt {i}: the pick is {gap} below llama.cpp's top-1"
            );
        }
        if worst >= 0.25 {
            failures.push(format!("prompt {i}: |dp| {worst}"));
        }
    }

    for (i, entry) in reference["greedy"].as_array().unwrap().iter().enumerate() {
        let prompt = ids(&entry["prompt_ids"]);
        let want = ids(&entry["tokens"]);
        m.truncate_cache(0);
        let mut logits = m.forward(&prompt, 0, Want::Last).unwrap().unwrap();
        let mut at = prompt.len();
        let mut got: Vec<u32> = Vec::new();
        let mut split: Option<(usize, u32, u32, f64)> = None;
        let started = std::time::Instant::now();
        while got.len() < want.len() {
            let next = argmax(&logits);
            let theirs = want[got.len()];
            if split.is_none() && next != theirs {
                let lp = log_softmax(&logits);
                split = Some((
                    got.len(),
                    next,
                    theirs,
                    lp[next as usize] - lp[theirs as usize],
                ));
            }
            got.push(next);
            if got.len() == want.len() {
                break;
            }
            logits = m.forward(&[next], at, Want::Last).unwrap().unwrap();
            at += 1;
        }
        let equal = split.map_or(want.len(), |s| s.0);
        eprintln!(
            "QWEN4|real|greedy {i}: {equal} of {} tokens equal llama.cpp's, {:.1} tokens/s decode",
            want.len(),
            (got.len().max(2) - 1) as f64 / started.elapsed().as_secs_f64()
        );
        if let Some((index, ours, theirs, lead)) = split {
            eprintln!(
                "QWEN4|real|greedy {i}: first difference at token {index}: engine {ours}, llama.cpp {theirs}, the engine's lead {lead:.4}"
            );
            if lead >= 0.5 {
                failures.push(format!("greedy {i}: diverged over a lead of {lead}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
