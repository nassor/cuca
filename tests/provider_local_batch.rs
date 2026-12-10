//! Live test of the in-process engine's continuous batching: several clients
//! on one [`LocalModel`] at once.
//!
//! The model comes from `cuca-test.kdl` like `provider_local.rs`
//! (`local { model { source ... } }` or `local { download_default #true }`;
//! `device` and `shards`, which split the model over several devices;
//! `require_live #true` turns a skip into a failure), and `batching` in
//! `local { model { ... } }` sets `LocalModelConfig::batching` (e.g.
//! `batching max_sequences=4 kv_tokens=16384`; 4 sequences when unset, so the
//! 8 clients below queue behind 4 slots).
//!
//! ```sh
//! # cuca-test.kdl: require_live #true; local { model { source "qwen3-0.6b-q8_0"; }; }
//! RUSTFLAGS="-C target-cpu=native" cargo test --release --features provider-local-full --test provider_local_batch -- --test-threads=1 --nocapture
//! ```
//!
//! Every request is greedy. The scenarios:
//!
//! 1. `shared_prefix_clients`: four prompts that share a long preamble run
//!    serially (the reference), then as 8 concurrent clients (each prompt
//!    twice). On the CPU every reply must equal the serial one bit for bit
//!    (a row does not depend on its neighbours); on a GPU the rows agree only
//!    up to float rounding, so a flipped near-tie is reported, not failed.
//!    Some forward step must have carried several rows
//!    (`ServingStats::batched_rows > steps`).
//! 2. The same 8 clients again: every prompt now starts from the prefix
//!    store (`read_tokens >= 16 * floor((prompt - 1) / 16)` for an
//!    attention-only model, more than zero for a hybrid one, which resumes
//!    from its snapshot).
//! 3. `aggregate_throughput`: four distinct prompts one after the other and
//!    then concurrently, printed as `BATCH|<scenario>|<tokens per second>`.

#![cfg(feature = "provider-local-full")]

mod local_env;

use std::time::Instant;

use cuca::{LocalModel, LocalModelConfig, ModelSource, UnifiedRequest};
use tokio::sync::OnceCell;

static MODEL: OnceCell<Option<(LocalModel, String)>> = OnceCell::const_new();

/// The shared model and a label for it, loaded on first use.
async fn loaded() -> Option<(LocalModel, String)> {
    MODEL
        .get_or_init(|| async {
            let source = local_env::model_source(true)?;
            let label = match &source {
                ModelSource::File(path) => path.display().to_string(),
                ModelSource::HuggingFace { repo, file, .. } => format!("{repo}:{file}"),
                other => format!("{other:?}"),
            };
            let mut config = LocalModelConfig {
                source,
                on_download_progress: Some(local_env::download_progress()),
                batching: local_env::batching().unwrap_or_default(),
                chat_template: local_env::chat_template(),
                gpu_layers: local_env::gpu_layers(),
                engram: local_env::engram(),
                cache_dir: local_env::cache_dir(),
                hf_token: local_env::hf_token(),
                ..Default::default()
            };
            local_env::set_devices(&mut config);
            let model = LocalModel::load(config)
                .await
                .unwrap_or_else(|e| panic!("local model must load: {e}"));
            Some((model, label))
        })
        .await
        .clone()
}

/// What one request reported.
#[derive(Debug, Clone, PartialEq)]
struct Reply {
    /// Reasoning and text, in order.
    output: String,
    prompt_tokens: u32,
    completion_tokens: u32,
    read_tokens: u32,
}

/// One greedy request: `question` after `preamble`, at most `max_tokens`.
async fn ask(model: &LocalModel, preamble: &str, question: &str, max_tokens: u32) -> Reply {
    let request = UnifiedRequest::new("local")
        .add_user_message(if preamble.is_empty() {
            question.to_string()
        } else {
            format!("{preamble}\n\n{question}")
        })
        .set_max_tokens(max_tokens)
        .set_temperature(0.0);
    let (blocks, response) = local_env::drain(model, request).await;
    let usage = response.usage.expect("usage");
    Reply {
        output: local_env::written(&blocks),
        prompt_tokens: usage.prompt_tokens,
        completion_tokens: usage.completion_tokens,
        read_tokens: response
            .prompt_cache_usage
            .expect("prompt-cache usage")
            .read_tokens,
    }
}

/// Run every request at once; the replies in request order.
async fn ask_all(model: &LocalModel, requests: &[(String, String)], max_tokens: u32) -> Vec<Reply> {
    let mut set = tokio::task::JoinSet::new();
    for (i, (preamble, question)) in requests.iter().cloned().enumerate() {
        let model = model.clone();
        set.spawn(async move { (i, ask(&model, &preamble, &question, max_tokens).await) });
    }
    let mut replies = vec![None; requests.len()];
    while let Some(done) = set.join_next().await {
        let (i, reply) = done.expect("client task");
        replies[i] = Some(reply);
    }
    replies.into_iter().map(|r| r.expect("reply")).collect()
}

/// A preamble of some 200 tokens that every prompt of a scenario shares.
fn preamble(nonce: &str) -> String {
    format!(
        "Session {nonce}. You are a careful geography assistant. Answer with a single short \
         sentence and never add explanations. The user may ask about the capital city of a \
         country, about a famous river, or about a mountain range. Keep your answers factual, \
         neutral and brief. If you do not know the answer, say so plainly. Remember that \
         capital cities are not always the largest city of their country: Canberra is not \
         Sydney, Ottawa is not Toronto, Brasilia is not Rio de Janeiro, Bern is not Zurich. \
         Rivers flow to the sea: the Danube flows to the Black Sea, the Rhine to the North \
         Sea, the Nile to the Mediterranean Sea. Mountain ranges form natural borders: the \
         Pyrenees between France and Spain, the Alps across several countries. Use plain \
         words. Do not use lists. Do not use markdown. Do not repeat the question."
    )
}

const QUESTIONS: [&str; 4] = [
    "What is the capital of France?",
    "What is the capital of Japan?",
    "Which sea does the Danube flow to?",
    "Which mountains lie between France and Spain?",
];

/// Whether the device computes rows independently of their batch (the CPU).
fn rows_are_exact() -> bool {
    local_env::device_list().is_none_or(|d| d.eq_ignore_ascii_case("cpu"))
}

#[tokio::test]
async fn shared_prefix_clients() {
    let Some((model, label)) = loaded().await else {
        local_env::skip_no_model();
        return;
    };
    let lower = label.to_lowercase();
    let hybrid = lower.contains("qwen3.5") || lower.contains("qwen35");
    let shared = preamble("alpha");
    let max_tokens = 24;
    // A warm-up request compiles kernels and touches the weights.
    ask(&model, "warm-up", "Say hi.", 4).await;

    // The serial reference.
    let mut serial = Vec::new();
    for q in QUESTIONS {
        serial.push(ask(&model, &shared, q, max_tokens).await);
    }

    // Eight concurrent clients: every prompt twice.
    let before = model.serving_stats();
    let requests: Vec<(String, String)> = (0..8)
        .map(|i| (shared.clone(), QUESTIONS[i % 4].to_string()))
        .collect();
    let start = Instant::now();
    let replies = ask_all(&model, &requests, max_tokens).await;
    let wall = start.elapsed().as_secs_f64();
    let after = model.serving_stats();
    let rows = after.batched_rows - before.batched_rows;
    let steps = after.steps - before.steps;
    println!(
        "BATCH|shared_prefix_clients|steps {steps} rows {rows} preemptions {} wall {wall:.2}s",
        after.preemptions - before.preemptions
    );
    assert!(
        rows > steps,
        "steps carried several rows: {rows} rows in {steps} steps ({after:?})"
    );

    let mut flipped = 0;
    for (i, reply) in replies.iter().enumerate() {
        let reference = &serial[i % 4];
        if reply.output != reference.output {
            flipped += 1;
            assert!(
                !rows_are_exact(),
                "client {i}: the batched reply differs from the serial one\n  batched: {:?}\n  serial:  {:?}",
                reply.output,
                reference.output
            );
        }
        assert_eq!(reply.prompt_tokens, reference.prompt_tokens, "client {i}");
    }
    for i in 0..4 {
        assert!(
            replies[i].output == replies[i + 4].output || !rows_are_exact(),
            "the pair {i} of identical prompts differs"
        );
    }
    println!(
        "BATCH|shared_prefix_equal|{}/8 equal to serial",
        8 - flipped
    );

    // The second round starts from the prefix store.
    let again = ask_all(&model, &requests, max_tokens).await;
    for (i, reply) in again.iter().enumerate() {
        let whole_blocks = 16 * ((reply.prompt_tokens - 1) / 16);
        if hybrid {
            assert!(reply.read_tokens > 0, "client {i}: {reply:?}");
        } else {
            assert!(
                reply.read_tokens >= whole_blocks,
                "client {i}: read {} of {} prompt tokens, expected at least {whole_blocks}",
                reply.read_tokens,
                reply.prompt_tokens
            );
        }
        if rows_are_exact() {
            assert_eq!(reply.output, replies[i].output, "client {i}");
        }
    }
    println!(
        "BATCH|prefix_hits|{}",
        again
            .iter()
            .map(|r| format!("{}/{}", r.read_tokens, r.prompt_tokens))
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!("BATCH|stats|{:?}", model.serving_stats());
}

#[tokio::test]
async fn aggregate_throughput() {
    let Some((model, _)) = loaded().await else {
        local_env::skip_no_model();
        return;
    };
    // Short prompts and long replies, so decode (not prefill) dominates.
    let max_tokens = 96;
    ask(&model, "", "Say hi.", 4).await;
    let questions: Vec<String> = [3, 41, 77, 120]
        .iter()
        .map(|n| {
            format!("Count upward from {n} in steps of one, separated by commas, without stopping.")
        })
        .collect();

    // Four distinct prompts, one after the other.
    let start = Instant::now();
    let mut serial_tokens = 0;
    for q in &questions {
        serial_tokens += ask(&model, "", q, max_tokens).await.completion_tokens;
    }
    let serial_rate = f64::from(serial_tokens) / start.elapsed().as_secs_f64();

    // The same four at once.
    let requests: Vec<(String, String)> = questions
        .iter()
        .map(|q| (String::new(), q.clone()))
        .collect();
    let before = model.serving_stats();
    let start = Instant::now();
    let replies = ask_all(&model, &requests, max_tokens).await;
    let tokens: u32 = replies.iter().map(|r| r.completion_tokens).sum();
    let rate = f64::from(tokens) / start.elapsed().as_secs_f64();
    let after = model.serving_stats();
    println!("BATCH|single_sequence|{serial_rate:.2} tok/s ({serial_tokens} tokens)");
    println!(
        "BATCH|aggregate_4|{rate:.2} tok/s ({tokens} tokens, {} rows in {} steps)",
        after.batched_rows - before.batched_rows,
        after.steps - before.steps
    );
    println!("BATCH|speedup|{:.2}x", rate / serial_rate);
}
