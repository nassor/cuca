//! The Qwen4 MoE converter and engine against the transformers oracle
//! (`.omp/local-models/ref/qwen4/make_ref.py --out <dir>`): a seeded random
//! `Qwen4MoeForCausalLM` written as a checkpoint (`target/`) and the f32
//! logits of every position of three prompts from one `use_cache=False` pass
//! (`expected.json`: `{"prompts": [{"ids": [...], "logits": [[...], ...]}]}`).
//!
//! `oracle { qwen4 { oracle_dir "..." } }` in cuca-test.kdl names the
//! directory; without it the test prints `SKIP:` and passes (`require_live
//! #true` makes it fail). The checkpoint converts at `quant = f16` with a
//! bf16 n-gram table and loads with every matmul weight dequantized, so the
//! only differences left are f16 weights and the order of f32 sums.

use std::path::PathBuf;

use super::convert_set;
use super::deepseek41::plan::Role;
use super::hf::CheckpointDir;
use super::safetensors::tests::temp_dir;
use crate::provider::local::gguf::Content;
use crate::provider::local::model::Want;
use crate::provider::local::model::cpu::{Hidden, Transformer};
use crate::provider::local::tokenizer::golden::skip;
use crate::provider::local::{ConvertConfig, EngramQuant, WeightQuant};

/// The oracle directory, or `None` after a `SKIP:` line.
fn reference() -> Option<PathBuf> {
    let Some(dir) = crate::test_config::get().oracle.qwen4.oracle_dir.clone() else {
        skip(
            "set `oracle { qwen4 { oracle_dir \"...\" } }` in cuca-test.kdl to the qwen4 oracle directory",
        );
        return None;
    };
    if !dir.join("target").is_dir() || !dir.join("expected.json").is_file() {
        skip(&format!(
            "`{}` has no target/ and expected.json (run make_ref.py)",
            dir.display()
        ));
        return None;
    }
    Some(dir)
}

fn logits_of(e: &mut Transformer, ids: &[u32], chunk: usize) -> Vec<f32> {
    e.truncate_cache(0);
    let mut out = Vec::new();
    let mut at = 0;
    while at < ids.len() {
        let end = (at + chunk).min(ids.len());
        out.extend(
            e.forward_ext(&ids[at..end], at, Want::All, Hidden::None, true)
                .unwrap()
                .logits
                .unwrap(),
        );
        at = end;
    }
    out
}

#[test]
fn qwen4_converts_and_matches_the_transformers_oracle() {
    let Some(root) = reference() else {
        return;
    };
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("expected.json")).unwrap())
            .unwrap();
    let ck = CheckpointDir::open(&root.join("target")).expect("the oracle checkpoint opens");
    let dir = temp_dir("qwen4-oracle");
    let out = dir.join("model-f16.gguf");
    let config = ConvertConfig {
        quant: WeightQuant::F16,
        engram_quant: EngramQuant::Bf16,
    };
    let path = convert_set(&ck, &out, config, Role::Main, None).expect("the checkpoint converts");
    let content = Content::open(&path).expect("the converted file opens");
    let mut e = Transformer::load_dequantized(&content, 128).expect("the converted file loads");
    let prompts = expected["prompts"].as_array().unwrap();
    for (pi, prompt) in prompts.iter().enumerate() {
        let ids: Vec<u32> = prompt["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let want: Vec<Vec<f32>> = prompt["logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect()
            })
            .collect();
        let vocab = want[0].len();
        for chunk in [ids.len(), 16] {
            let got = logits_of(&mut e, &ids, chunk);
            assert_eq!(got.len(), ids.len() * vocab, "prompt {pi}");
            let mut worst = 0f32;
            let mut first_off: Option<usize> = None;
            for (p, row) in want.iter().enumerate() {
                let ours = &got[p * vocab..(p + 1) * vocab];
                let here = ours
                    .iter()
                    .zip(row)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                if here > 5e-3 && first_off.is_none() {
                    first_off = Some(p);
                }
                worst = worst.max(here);
            }
            eprintln!(
                "QWEN4|oracle|prompt {pi}, chunk {chunk}: max |dlogit| {worst:.3e}, first position off {first_off:?}"
            );
            assert!(
                worst <= 5e-3,
                "prompt {pi}, chunk {chunk}: max |dlogit| {worst} (first position off {first_off:?})"
            );
            for (p, row) in want.iter().enumerate() {
                let argmax = |r: &[f32]| {
                    r.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, _)| i)
                };
                assert_eq!(
                    argmax(&got[p * vocab..(p + 1) * vocab]),
                    argmax(row),
                    "prompt {pi}, position {p}, chunk {chunk}: top-1"
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
