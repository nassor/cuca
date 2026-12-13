//! The step scheduler: continuous batching over one shared K/V block pool.
//!
//! The engine thread keeps three lists of [`Sequence`]s: `waiting` (requests
//! not admitted yet, FIFO; a preempted one goes back to the front), `running`
//! (admitted, in admission order: the first is the oldest) and `draining`
//! (finished; only their output is still being delivered). One
//! [`Engine::turn`] is:
//!
//! 1. **Cancel** the sequences whose stream was dropped; their work stays in
//!    the prefix store.
//! 2. **Deliver** every sequence's pending output with `try_send`. A consumer
//!    that cannot keep up stalls its own sequence (it is skipped while its
//!    output is pending), never the others.
//! 3. **Admit** waiting requests while fewer than `max_sequences` run and the
//!    full-attention pool can hold their prompts next to what the running
//!    prompts still have to prefill. A prompt starts from the longest prefix
//!    the store holds ([`Engine::prefix_for`]) and takes the free state slot
//!    whose drafter cache shares the longest prefix with it
//!    ([`Engine::pick_slot`]).
//! 4. **Step**, in three parts:
//!    1. *Plan*: one forward pass over a row budget of `max_step_tokens`.
//!       Each decoding sequence with no output pending, oldest first, samples
//!       its next token from the logits the last pass left (or takes the one a
//!       rejected draft resampled), runs it through the sequence's output
//!       parser and stop matcher into its pending output, and takes one row;
//!       a reply that ends with the token leaves the plan. Then each of those
//!       sequences, oldest first, may add drafted tokens to its row within
//!       the rows left (see `Engine::draft`; nothing drafts in a step where
//!       a sequence prefills). Then the prefilling sequences, in admission
//!       order, take chunks of their prompts with the rows left.
//!    2. **Deliver** again, before the forward pass: the tokens sampled while
//!       planning reach their streams while the pass runs, not after it.
//!    3. *Forward and apply*: run the pass over every planned row, then
//!       record its results per sequence (prefill progress, accepted draft
//!       tokens, the logits the next plan samples from) and retire the
//!       sequences that ended.
//! 5. **Deliver** a last time, so what the step produced goes out now, not
//!    after the next turn's cancel and deliver.
//!
//! A decoding sequence that needs a new block when none is left makes room by
//! preempting the youngest running sequence: its blocks go back to the
//! prefix store, it re-enters the queue with everything it had cached as its
//! prompt, and prefills again (mostly from the blocks it just released). The
//! oldest running sequence is never preempted, so it always finishes.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::Ordering;
use std::time::Instant;

use tokio::sync::mpsc::{self, error::TrySendError};

#[cfg(feature = "provider-local-drafters")]
use super::{CostModel, spec_class, take_block_draft, take_draft};
use super::{Engine, Job, Msg, local_err, saturating_u32, saturating_u64};
use crate::client::ResponseMetadataHandle;
use crate::error::CucaError;
use crate::provider::local::model::cpu::{Forward, Hidden};
#[cfg(feature = "provider-local-drafters")]
use crate::provider::local::model::mtp::{DraftPick, Drafter, Proposal};
use crate::provider::local::model::paged::{BLOCK_SIZE, BlockKey, SeqBlocks, block_keys};
use crate::provider::local::model::{Batch, RecurrentSnapshot, SeqRows, StateSlot, StepHint, Want};
use crate::provider::local::output::OutputParser;
#[cfg(feature = "provider-local-drafters")]
use crate::provider::local::sampler::{Dist, greedy, greedy_with_prob};
use crate::provider::local::sampler::{Scratch, SplitMix64, sample};
use crate::provider::local::tokenizer::{Tokenizer, mask_suppressed};
use crate::request::{PromptCacheUsage, TokenUsage};
use crate::types::MessageContentBlock;

#[cfg(feature = "provider-local-distributed")]
mod transfer;
#[cfg(feature = "provider-local-distributed")]
pub(crate) use transfer::{Export, ExportReady, Import};

/// One output item of a stream.
pub(super) type Item = Result<MessageContentBlock, CucaError>;

/// Where a sequence is in its life.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Queued, holding no blocks and no state slot.
    Waiting,
    /// Its prompt is being fed to the model in chunks.
    Prefill,
    /// Its prompt is cached and `logits` hold the distribution of the next
    /// token.
    Decode,
    /// Finished this step (successfully or not); it leaves `running` at the
    /// end of the step.
    Ended { failed: bool },
}

/// Cuts a reply's text at the request's stop strings.
struct Stopper {
    stop: super::stop::StopMatcher,
    /// A stop string has matched: nothing follows it.
    stopped: bool,
}

impl Stopper {
    /// Move `items` (parser output) to `out` in order. Text goes through the
    /// stop matcher; any other block first releases the text held back (it
    /// came earlier) and then passes through. Items after a stop match are
    /// dropped.
    fn push(&mut self, items: &mut Vec<Item>, out: &mut VecDeque<Item>) {
        for item in items.drain(..) {
            if self.stopped {
                continue;
            }
            if self.stop.is_passthrough() {
                out.push_back(item);
                continue;
            }
            match item {
                Ok(MessageContentBlock::Text(text)) => {
                    let cut = self.stop.push(&text);
                    if !cut.emit.is_empty() {
                        out.push_back(Ok(MessageContentBlock::Text(cut.emit)));
                    }
                    self.stopped = cut.done;
                }
                other => {
                    self.finish(out);
                    out.push_back(other);
                }
            }
        }
    }

    /// Release the text still held back at an end that is not a stop match.
    fn finish(&mut self, out: &mut VecDeque<Item>) {
        let held = self.stop.flush();
        if !held.is_empty() {
            out.push_back(Ok(MessageContentBlock::Text(held)));
        }
    }
}

/// A fresh tool-call id.
fn call_id(rng: &mut SplitMix64) -> String {
    format!("call_{:016x}", rng.next_u64())
}

/// `acc += more`, group by group (`acc` empty: a copy of `more`).
fn add_owed(acc: &mut Vec<usize>, more: &[usize]) {
    if acc.is_empty() {
        acc.extend_from_slice(more);
    } else {
        for (a, n) in acc.iter_mut().zip(more) {
            *a += n;
        }
    }
}

/// One request being served: its tokens, K/V blocks, sampling state and
/// output.
pub(super) struct Sequence {
    events: mpsc::Sender<Item>,
    metadata: ResponseMetadataHandle,
    phase: Phase,
    /// The tokens to prefill: the request's prompt, or, after a preemption,
    /// everything the sequence had cached.
    prompt: Vec<u32>,
    /// Length of the request's prompt (the usage it reports).
    prompt_len: usize,
    /// The tokens whose K/V the blocks hold, at positions `0..`: the prefix
    /// of `prompt` prefilled so far while prefilling.
    ids: Vec<u32>,
    blocks: SeqBlocks,
    /// The model's recurrent-state slot while running.
    slot: Option<usize>,
    /// A hybrid model's snapshot position (a block boundary) the prefill
    /// takes.
    snapshot_at: Option<usize>,
    /// Whether the prompt-cache usage was reported (once, at the first
    /// admission).
    usage_reported: bool,
    /// When the request was dispatched; the first admission measures its wait.
    enqueued: Instant,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    /// A request or load-time seed: this sequence draws from its own
    /// generator.
    seeded: Option<SplitMix64>,
    scratch: Scratch,
    parser: OutputParser,
    stopper: Stopper,
    enable_thinking: bool,
    /// Tokens generated so far, and the most this request may generate.
    completion: usize,
    budget: usize,
    /// The distribution of the next token (decode), and the final-norm hidden
    /// row it came from (a drafter's start).
    logits: Vec<f32>,
    hidden: Option<Vec<f32>>,
    /// The next token when it is already chosen, taken instead of sampling
    /// `logits`: the greedy pick the model computed in place of the logits
    /// ([`Forward::picks`]), or the token a rejected speculative draft was
    /// resampled to.
    forced: Option<u32>,
    /// Output the consumer has not taken yet.
    pending: VecDeque<Item>,
    /// The export this sequence carries, when it is not a request.
    #[cfg(feature = "provider-local-distributed")]
    export: Option<transfer::ExportTicket>,
}

impl Sequence {
    pub(super) fn new(engine: &Engine, job: Job) -> Self {
        let Job {
            prompt_ids,
            start_in_thinking,
            enable_thinking,
            temperature,
            max_tokens,
            top_p,
            top_k,
            seed,
            stop,
            events,
            metadata,
            queued_at,
        } = job;
        let prompt_len = prompt_ids.len();
        let sampling = &engine.sampling;
        // A request seed wins over the load-time one; either restarts the
        // generator for this request alone.
        let seed = seed.or(sampling.seed);
        Self {
            events,
            metadata,
            phase: Phase::Waiting,
            prompt: prompt_ids,
            prompt_len,
            ids: Vec::new(),
            blocks: engine.pools.seq(),
            slot: None,
            snapshot_at: None,
            usage_reported: false,
            enqueued: queued_at,
            temperature: temperature.unwrap_or(sampling.temperature),
            top_k: top_k.map_or(sampling.top_k, |k| k as usize),
            top_p: top_p.unwrap_or(sampling.top_p),
            seeded: seed.map(SplitMix64),
            scratch: Scratch::default(),
            parser: OutputParser::new(&engine.format, start_in_thinking),
            stopper: Stopper {
                stop: super::stop::StopMatcher::new(&stop),
                stopped: false,
            },
            enable_thinking,
            completion: 0,
            budget: max_tokens
                .map_or(usize::MAX, |n| n as usize)
                .min(engine.context_length.saturating_sub(prompt_len)),
            logits: Vec::new(),
            hidden: None,
            forced: None,
            pending: VecDeque::new(),
            #[cfg(feature = "provider-local-distributed")]
            export: None,
        }
    }

    /// Whether nobody waits for the sequence any more: its stream was
    /// dropped, or the peer of its export went away.
    pub(super) fn closed(&self) -> bool {
        #[cfg(feature = "provider-local-distributed")]
        let peer_gone = self.export.as_ref().is_some_and(|t| t.alive.is_closed());
        #[cfg(not(feature = "provider-local-distributed"))]
        let peer_gone = false;
        self.events.is_closed() || peer_gone
    }

    /// Whether the request draws reproducible tokens (sampling with a fixed
    /// seed).
    #[cfg(feature = "provider-local-drafters")]
    fn reproducible(&self) -> bool {
        self.temperature > 0.0 && self.seeded.is_some()
    }

    /// Count `id` as generated and move what the output parser and the stop
    /// matcher make of it to the pending output. `items` is scratch: empty
    /// before and after.
    fn emit(
        &mut self,
        id: u32,
        tokenizer: &Tokenizer,
        id_rng: &mut SplitMix64,
        items: &mut Vec<Item>,
    ) {
        self.completion += 1;
        self.parser
            .push(id, tokenizer, &mut || call_id(id_rng), items);
        self.stopper.push(items, &mut self.pending);
    }

    /// Release what the output parser and the stop matcher still hold, unless
    /// a stop string already ended the reply. `items` is scratch.
    fn flush_output(&mut self, id_rng: &mut SplitMix64, items: &mut Vec<Item>) {
        if self.stopper.stopped {
            return;
        }
        self.parser.finish(&mut || call_id(id_rng), items);
        self.stopper.push(items, &mut self.pending);
        self.stopper.finish(&mut self.pending);
    }
}

/// The hybrid-model prefix snapshots the engine keeps: the recurrent state
/// after a block-aligned prefix, named by the key of the prefix's last block
/// (which names the whole prefix). Bounded; the least recently used goes
/// first.
pub(super) struct SnapshotStore {
    entries: Vec<(BlockKey, RecurrentSnapshot, u64)>,
    cap: usize,
    clock: u64,
}

impl SnapshotStore {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            entries: Vec::new(),
            cap: cap.max(1),
            clock: 0,
        }
    }

    pub(super) fn contains(&self, key: &BlockKey) -> bool {
        self.entries.iter().any(|(k, _, _)| k == key)
    }

    fn get(&mut self, key: &BlockKey) -> Option<&RecurrentSnapshot> {
        self.clock += 1;
        let clock = self.clock;
        self.entries
            .iter_mut()
            .find(|(k, _, _)| k == key)
            .map(|(_, s, stamp)| {
                *stamp = clock;
                &*s
            })
    }

    fn insert(&mut self, key: BlockKey, snapshot: RecurrentSnapshot) {
        self.clock += 1;
        if let Some(entry) = self.entries.iter_mut().find(|(k, _, _)| *k == key) {
            *entry = (key, snapshot, self.clock);
            return;
        }
        if self.entries.len() >= self.cap
            && let Some(oldest) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, _, stamp))| *stamp)
                .map(|(i, _)| i)
        {
            self.entries.swap_remove(oldest);
        }
        self.entries.push((key, snapshot, self.clock));
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    /// Bytes the snapshots hold.
    pub(super) fn bytes(&self) -> usize {
        self.entries.iter().map(|(_, s, _)| s.bytes()).sum()
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }
}

/// What planning a step decided for one sequence.
struct Plan {
    /// Index into `running`.
    seq: usize,
    start: usize,
    tokens: Vec<u32>,
    want: Want,
    hidden: Hidden,
    /// The sequence decodes greedily: the pass may return the greedy pick of
    /// each logits row instead of the row ([`SeqRows::greedy`]).
    greedy: bool,
    kind: Kind,
}

enum Kind {
    /// A prompt chunk; `last` ends the prompt.
    Prefill { last: bool },
    /// The pending token (first of `tokens`) and the drafts after it.
    Decode {
        #[cfg(feature = "provider-local-drafters")]
        round: Round,
    },
}

/// The speculative round of a decoding sequence: its drafts and what the
/// cost model needs to learn from it.
#[cfg(feature = "provider-local-drafters")]
struct Round {
    q_dists: Vec<Dist>,
    /// Drafter passes the round cost: one per step for a chained drafter,
    /// one for the whole block of a block drafter (zero when it did not run).
    draft_passes: usize,
    draft_secs: f64,
    predicted: f64,
}

/// What the decoding sequences of one step share: the concurrency class the
/// governor and cost model are kept for, the governor's one answer, and what
/// the step measured for them.
#[cfg(feature = "provider-local-drafters")]
struct StepCtx {
    /// The [`spec_class`] of the step's decoding sequences.
    class: usize,
    /// A sequence prefills in the step: its rows are certain work, so
    /// nothing drafts and the cost model learns nothing from the step.
    prefilling: bool,
    /// Whether the governor wants the step to draft, asked once, at the first
    /// sequence that does not draw reproducible tokens.
    spec: Option<bool>,
    /// Some sequence was told to draft.
    spec_round: bool,
    /// When the step began; the drafters' catch-up moves it forward, so the
    /// governor times the round without that cost of switching.
    started: Instant,
    /// Tokens the step advanced, over its decoding sequences.
    tokens: usize,
    /// Some sequence verified drafts.
    drafted: bool,
    /// Seconds the step's forward pass took and the rows it ran, which
    /// split the pass among the sequences ([`StepCtx::share`]); set once the
    /// pass is over.
    forward_secs: f64,
    rows: usize,
}

#[cfg(feature = "provider-local-drafters")]
impl StepCtx {
    fn new(class: usize, prefilling: bool, started: Instant) -> Self {
        Self {
            class,
            prefilling,
            spec: None,
            spec_round: false,
            started,
            tokens: 0,
            drafted: false,
            forward_secs: 0.0,
            rows: 1,
        }
    }

    /// The part of the forward pass `rows` of its rows cost.
    fn share(&self, rows: usize) -> f64 {
        self.forward_secs * rows as f64 / self.rows.max(1) as f64
    }
}

/// Buffers the scheduler refills every step instead of allocating anew.
#[derive(Default)]
pub(super) struct StepBufs {
    /// The step's planned rows.
    plans: Vec<Plan>,
    /// The decoding sequences that took a token this step, as `(index into
    /// running, token)`.
    taken: Vec<(usize, u32)>,
    /// What planning left for applying the step: see [`StepCtx`].
    #[cfg(feature = "provider-local-drafters")]
    step: Option<StepCtx>,
    /// Token buffers of applied plans, spare for the next step's (at most
    /// one per running sequence).
    tokens: Vec<Vec<u32>>,
    /// What the output parser made of one token, on its way to the stop
    /// matcher: empty between tokens.
    items: Vec<Item>,
}

impl StepBufs {
    /// An empty token buffer: a spare one when there is one.
    fn take_tokens(&mut self) -> Vec<u32> {
        let mut tokens = self.tokens.pop().unwrap_or_default();
        tokens.clear();
        tokens
    }
}

impl Engine {
    /// Queue a request. A prompt the context cannot hold fails at once.
    pub(super) fn submit(&mut self, job: Job) {
        let prompt_len = job.prompt_ids.len();
        if prompt_len == 0 || prompt_len >= self.context_length {
            let _ = job.events.try_send(Err(local_err(format!(
                "prompt has {prompt_len} tokens; context_length is {}",
                self.context_length
            ))));
            return;
        }
        let seq = Sequence::new(self, job);
        self.waiting.push_back(seq);
    }

    /// Whether nothing is queued, running or still being delivered.
    pub(super) fn idle(&self) -> bool {
        #[cfg(feature = "provider-local-distributed")]
        let transfers = self.exports.is_empty() && self.imports.is_empty();
        #[cfg(not(feature = "provider-local-distributed"))]
        let transfers = true;
        self.running.is_empty() && self.waiting.is_empty() && self.draining.is_empty() && transfers
    }

    /// Requests waiting for a slot.
    pub(super) fn queued(&self) -> usize {
        self.waiting.len()
    }

    /// Whether the drafters take the trunk's rows of every position
    /// ([`Drafter::observes`]): each state slot then has a drafter of its
    /// own.
    #[cfg(feature = "provider-local-drafters")]
    fn observes(&self) -> bool {
        self.drafters.first().is_some_and(Drafter::observes)
    }

    /// The drafter serving state slot `slot`: the one shared assistant, or
    /// the slot's own.
    #[cfg(feature = "provider-local-drafters")]
    fn drafter_index(&self, slot: usize) -> usize {
        if self.drafters.len() == 1 { 0 } else { slot }
    }

    /// One turn of the scheduler (see the module docs): returns whether
    /// anything happened. A panic inside is caught: every running sequence
    /// gets a provider error and the pools are reset, so later requests
    /// still work.
    pub(super) fn turn(&mut self) -> bool {
        let progressed = match catch_unwind(AssertUnwindSafe(|| self.turn_inner())) {
            Ok(progressed) => progressed,
            Err(_) => {
                self.fail_running(&local_err("local engine panicked; KV cache reset"));
                true
            }
        };
        self.publish_gauges();
        progressed
    }

    fn turn_inner(&mut self) -> bool {
        let mut progressed = self.cancel_closed();
        progressed |= self.deliver();
        progressed |= self.admit();
        progressed |= self.step();
        // What the step produced goes out now, not after the next step.
        progressed |= self.deliver();
        progressed
    }

    /// Run one request to completion (alone, or with whatever else is
    /// queued).
    #[cfg(test)]
    pub(super) fn run(&mut self, job: Job) {
        self.submit(job);
        self.run_until_idle();
    }

    /// Turn until nothing is left.
    #[cfg(test)]
    pub(super) fn run_until_idle(&mut self) {
        while !self.idle() {
            if !self.turn() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }

    /// The engine thread's loop: take requests and calls from `jobs` and turn
    /// the scheduler until the channel is closed and every request is done.
    pub(crate) fn run_loop(&mut self, jobs: &mut mpsc::Receiver<Msg>) {
        let mut open = true;
        loop {
            if self.stopping {
                self.abandon();
                return;
            }
            if self.idle() {
                if !open {
                    return;
                }
                match jobs.blocking_recv() {
                    Some(msg) => {
                        self.receive(msg);
                        continue;
                    }
                    None => return,
                }
            }
            // The channel's bound is the queue's bound: take no more while
            // enough wait.
            while open && self.queued() < super::super::JOB_QUEUE {
                match jobs.try_recv() {
                    Ok(msg) => self.receive(msg),
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => open = false,
                }
            }
            if !self.turn() && !self.idle() {
                // Everything left waits for a consumer to take its output,
                // or for a peer to finish reading an export.
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }

    /// End the engine loop at its next turn (a server shutting down, whatever
    /// clones of the model are left): the running requests end with an error,
    /// the waiting ones just end, and the thread returns and drops the engine.
    #[cfg(any(feature = "server", all(test, feature = "provider-local-distributed")))]
    pub(crate) fn stop(&mut self) {
        self.stopping = true;
    }

    /// What `Engine::stop` does: deliver an error to the running requests
    /// and drop every sequence, which ends their streams.
    fn abandon(&mut self) {
        self.fail_running(&local_err("the local engine is shutting down"));
        self.deliver();
        self.waiting.clear();
        self.draining.clear();
    }

    /// Act on a message of the engine's channel. A call runs peer input
    /// through the model (imported rows): a panic in it fails the running
    /// sequences and resets the pools, as one in a step does, and leaves the
    /// engine thread alive; the caller's reply channel just closes.
    pub(super) fn receive(&mut self, msg: Msg) {
        match msg {
            Msg::Job(job) => self.submit(job),
            #[cfg(any(feature = "provider-local-distributed", test))]
            Msg::Call(call) => {
                if catch_unwind(AssertUnwindSafe(|| call(self))).is_err() {
                    self.fail_running(&local_err("local engine panicked; KV cache reset"));
                }
            }
        }
    }

    pub(super) fn publish_gauges(&self) {
        let s = &self.serving;
        let pool = self.pools.full_stats();
        s.running.store(self.running.len(), Ordering::Relaxed);
        s.waiting.store(self.waiting.len(), Ordering::Relaxed);
        s.free_blocks.store(pool.free, Ordering::Relaxed);
        s.cached_blocks.store(pool.cached, Ordering::Relaxed);
        s.used_blocks.store(pool.used, Ordering::Relaxed);
        s.total_blocks
            .store(pool.free + pool.cached + pool.used, Ordering::Relaxed);
        s.snapshot_bytes
            .store(self.snapshots.bytes() as u64, Ordering::Relaxed);
    }

    /// Where a hybrid model snapshots its recurrent state while prefilling
    /// `prompt`, so a later request can restart from its shared prefix.
    ///
    /// The next request of a conversation repeats this prompt only up to the
    /// end of its last complete message: what follows is the generation
    /// prompt (an assistant header, maybe an empty reasoning block), which
    /// templates rewrite once the answer is part of the history. A snapshot
    /// at the very end of the prompt would sit past the shared prefix and
    /// restore nothing. The end of the last message is the position after the
    /// last end-of-turn token; a prompt without one (a raw completion) is
    /// expected to be extended, so its end serves. The position rounds down
    /// to a block boundary (the prefix store shares whole blocks) and stays
    /// below the last prompt token (its logits start generation).
    pub(super) fn snapshot_position(&self, prompt: &[u32]) -> usize {
        let at = prompt
            .iter()
            .rposition(|&id| self.format.is_eog(id))
            .map_or(prompt.len(), |i| i + 1);
        at.min(prompt.len().saturating_sub(1)) / BLOCK_SIZE * BLOCK_SIZE
    }

    // ---- cancellation and delivery ----

    /// Drop every sequence whose consumer has gone away. A running one files
    /// its blocks in the prefix store first: its work is reusable.
    fn cancel_closed(&mut self) -> bool {
        let before = self.running.len() + self.waiting.len() + self.draining.len();
        self.waiting.retain(|s| !s.closed());
        self.draining.retain(|s| !s.events.is_closed());
        let mut i = 0;
        while i < self.running.len() {
            if self.running[i].closed() {
                let mut seq = self.running.remove(i);
                self.release_seq(&mut seq, true);
            } else {
                i += 1;
            }
        }
        #[cfg(feature = "provider-local-distributed")]
        let transfers = self.collect_transfers();
        #[cfg(not(feature = "provider-local-distributed"))]
        let transfers = false;
        transfers || before != self.running.len() + self.waiting.len() + self.draining.len()
    }

    /// Hand every sequence's pending output to its stream without waiting.
    /// A sequence whose stream is full keeps the rest for the next turn; a
    /// drained finished sequence is dropped, which ends its stream.
    fn deliver(&mut self) -> bool {
        fn flush(seq: &mut Sequence) -> bool {
            // An export's outcome goes to its requester, not to a stream.
            #[cfg(feature = "provider-local-distributed")]
            if seq.export.is_some() {
                return false;
            }
            let mut sent = false;
            while let Some(item) = seq.pending.pop_front() {
                match seq.events.try_send(item) {
                    Ok(()) => sent = true,
                    Err(TrySendError::Full(item)) => {
                        seq.pending.push_front(item);
                        break;
                    }
                    Err(TrySendError::Closed(_)) => {
                        seq.pending.clear();
                        break;
                    }
                }
            }
            sent
        }
        let mut progressed = false;
        for seq in self.running.iter_mut().chain(self.draining.iter_mut()) {
            progressed |= flush(seq);
        }
        let before = self.draining.len();
        self.draining.retain(|s| !s.pending.is_empty());
        progressed || before != self.draining.len()
    }

    // ---- admission ----

    /// Blocks each window-less pool still owes the prompts being prefilled
    /// ([`KvPools::owed`]), per group.
    fn committed(&self) -> Vec<usize> {
        let mut sum = Vec::new();
        for s in self.running.iter().filter(|s| s.phase == Phase::Prefill) {
            add_owed(&mut sum, &self.pools.owed(&s.blocks, s.prompt.len() + 1));
        }
        sum
    }

    /// How many leading ids of `prompt` the drafter of state slot `slot`
    /// still holds pairs for: the ids the last sequence of the slot left
    /// behind, `drafter_ids[slot]`.
    #[cfg(feature = "provider-local-drafters")]
    fn drafter_shared(&self, prompt: &[u32], slot: usize) -> usize {
        self.drafter_ids[slot]
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count()
    }

    /// The free state slot a prompt takes: without an observing drafter the
    /// last one, with one the slot whose drafter cache shares the longest
    /// prefix with `prompt` (the latest free one among equals). `None` when
    /// no slot is free.
    fn pick_slot(&self, prompt: &[u32]) -> Option<usize> {
        #[cfg(not(feature = "provider-local-drafters"))]
        let _ = prompt;
        #[cfg(feature = "provider-local-drafters")]
        if self.observes() {
            return self
                .free_slots
                .iter()
                .copied()
                .max_by_key(|&slot| self.drafter_shared(prompt, slot));
        }
        self.free_slots.last().copied()
    }

    /// The longest prefix of `prompt` the store can resume from, with a
    /// reference to its blocks: whole blocks of the full-attention pool (and
    /// the sliding windows before its end); a hybrid model also needs the
    /// recurrent-state snapshot taken at exactly that position, so the prefix
    /// shortens to the nearest block boundary that has one; an observing
    /// drafter's cache (the one of state slot `slot`) must hold the same
    /// tokens, which bounds it by what the drafter last saw.
    fn prefix_for(&mut self, prompt: &[u32], slot: usize) -> SeqBlocks {
        #[cfg(not(feature = "provider-local-drafters"))]
        let _ = slot;
        if !self.batching.prefix_cache {
            return self.pools.seq();
        }
        let mut blocks = self.pools.lookup(prompt).into_seq();
        #[cfg(feature = "provider-local-drafters")]
        if self.observes() {
            let shared = self.drafter_shared(prompt, slot);
            self.pools
                .truncate(&mut blocks, shared / BLOCK_SIZE * BLOCK_SIZE);
        }
        self.snapshot_cut(prompt, &mut blocks);
        blocks
    }

    /// A hybrid model resumes only from a position it holds a
    /// recurrent-state snapshot of: shorten `blocks`, the hit of `prompt`, to
    /// the nearest block boundary that has one (or to nothing).
    fn snapshot_cut(&mut self, prompt: &[u32], blocks: &mut SeqBlocks) {
        if self.model.is_hybrid() {
            let keys = block_keys(prompt, blocks.len / BLOCK_SIZE);
            let at = (1..=keys.len())
                .rev()
                .find(|&n| self.snapshots.contains(&keys[n - 1]))
                .unwrap_or(0);
            self.pools.truncate(blocks, at * BLOCK_SIZE);
            if blocks.len != at * BLOCK_SIZE {
                self.pools.truncate(blocks, 0);
            }
        }
    }

    /// Start waiting requests while there is a slot and room for their
    /// prompts (FIFO: a request that does not fit yet holds the ones behind
    /// it).
    fn admit(&mut self) -> bool {
        let mut admitted = false;
        while self.running.len() < self.batching.max_sequences
            && let Some(prompt_len) = self.waiting.front().map(|s| s.prompt.len())
        {
            let prompt = std::mem::take(&mut self.waiting[0].prompt);
            let Some(slot) = self.pick_slot(&prompt) else {
                self.waiting[0].prompt = prompt;
                break;
            };
            let mut blocks = self.prefix_for(&prompt, slot);
            let mut owed = self.committed();
            add_owed(&mut owed, &self.pools.owed(&blocks, prompt_len + 1));
            if !self.pools.can_give(&owed) {
                self.pools.release(&mut blocks);
                self.waiting[0].prompt = prompt;
                break;
            }
            let Some(mut seq) = self.waiting.pop_front() else {
                self.pools.release(&mut blocks);
                break;
            };
            self.free_slots.retain(|&s| s != slot);
            let reuse = blocks.len;
            // A hybrid model resumes from the snapshot of exactly `reuse`.
            let restored = if reuse == 0 {
                self.model.restore(StateSlot(slot), None, 0)
            } else if self.model.is_hybrid() {
                let snapshot = block_keys(&prompt, reuse / BLOCK_SIZE)
                    .pop()
                    .and_then(|k| self.snapshots.get(&k));
                match snapshot {
                    Some(snapshot) => self.model.restore(StateSlot(slot), Some(snapshot), reuse),
                    None => Err(local_err("the prefix has no recurrent-state snapshot")),
                }
            } else {
                Ok(())
            };
            if let Err(e) = restored {
                self.free_slots.push(slot);
                self.pools.release(&mut blocks);
                seq.pending.push_back(Err(e));
                seq.phase = Phase::Ended { failed: true };
                self.draining.push(seq);
                admitted = true;
                continue;
            }
            // An observing drafter keeps the pairs the shared tokens still
            // determine, `reuse` and more; the replayed rows replace the
            // rest.
            #[cfg(feature = "provider-local-drafters")]
            if self.observes() {
                let shared = self.drafter_shared(&prompt, slot);
                let at = self.drafter_index(slot);
                self.drafters[at].truncate(shared);
            }
            self.serving
                .prefix_hit_tokens
                .fetch_add(reuse as u64, Ordering::Relaxed);
            if !seq.usage_reported {
                seq.usage_reported = true;
                let waited = seq.enqueued.elapsed();
                self.serving.admissions.fetch_add(1, Ordering::Relaxed);
                self.serving
                    .queue_wait_ns
                    .fetch_add(saturating_u64(waited.as_nanos()), Ordering::Relaxed);
                seq.metadata.set_queue_secs(waited.as_secs_f64());
                seq.metadata.set_prompt_cache_usage(PromptCacheUsage {
                    read_tokens: saturating_u32(reuse),
                    write_tokens: saturating_u32(prompt_len - reuse),
                });
            }
            seq.snapshot_at = (self.model.is_hybrid() && self.batching.prefix_cache)
                .then(|| self.snapshot_position(&prompt))
                .filter(|&at| at > reuse);
            seq.ids = prompt[..reuse].to_vec();
            seq.prompt = prompt;
            seq.blocks = blocks;
            seq.slot = Some(slot);
            seq.phase = Phase::Prefill;
            self.running.push(seq);
            admitted = true;
        }
        admitted
    }

    // ---- ending a sequence ----

    /// Give back what `seq` holds: its blocks (filed in the prefix store when
    /// `share`) and its state slot. A drafter that observes every position
    /// keeps the pairs of the ids the sequence left in the slot's cache,
    /// which the next prompt may share (`Engine::drafter_shared`).
    fn release_seq(&mut self, seq: &mut Sequence, share: bool) {
        if share && self.batching.prefix_cache {
            self.pools.finish(&mut seq.blocks, &seq.ids);
        } else {
            self.pools.release(&mut seq.blocks);
        }
        if let Some(slot) = seq.slot.take() {
            self.free_slots.push(slot);
            #[cfg(feature = "provider-local-drafters")]
            if self.observes() {
                self.drafter_ids[slot].clone_from(&seq.ids);
            }
        }
    }

    /// Send the end of `seq`'s reply: what the parser and the stop matcher
    /// still hold, unless a stop string ended it, and the usage.
    fn finish_reply(&mut self, seq: &mut Sequence) {
        seq.flush_output(&mut self.id_rng, &mut self.bufs.items);
        seq.metadata.set_token_usage(TokenUsage {
            prompt_tokens: saturating_u32(seq.prompt_len),
            completion_tokens: saturating_u32(seq.completion),
            reasoning_tokens: seq.enable_thinking.then(|| seq.parser.reasoning_tokens()),
        });
        // A stop string, or the end-of-generation token, is a natural stop;
        // running out of the token budget (`max_tokens` or the context) is not.
        let length = !seq.stopper.stopped && seq.completion >= seq.budget;
        seq.metadata
            .set_finish_reason(if length { "length" } else { "stop" });
    }

    /// Move the sequences that ended this step from `running` to
    /// `draining`.
    fn retire_ended(&mut self) {
        let mut i = 0;
        while i < self.running.len() {
            let Phase::Ended { failed } = self.running[i].phase else {
                i += 1;
                continue;
            };
            let mut seq = self.running.remove(i);
            #[cfg(feature = "provider-local-distributed")]
            if seq.export.is_some() {
                self.retire_export(seq, failed);
                continue;
            }
            #[cfg(test)]
            {
                self.last_ids = if failed { Vec::new() } else { seq.ids.clone() };
            }
            if !failed {
                self.finish_reply(&mut seq);
            }
            self.release_seq(&mut seq, !failed);
            self.draining.push(seq);
        }
    }

    /// End `seq` with `error` as the last item of its stream.
    fn fail(&mut self, i: usize, error: CucaError) {
        let seq = &mut self.running[i];
        seq.pending.push_back(Err(error));
        seq.phase = Phase::Ended { failed: true };
    }

    /// Every running sequence ends with `error`, and the pools, the
    /// snapshots and the drafter forget everything: after a failed pass the
    /// K/V of the running sequences is not trusted.
    fn fail_running(&mut self, error: &CucaError) {
        for seq in &mut self.running {
            seq.pending.push_back(Err(error.clone()));
            seq.phase = Phase::Ended { failed: true };
        }
        self.retire_ended();
        // Waiting sequences hold no blocks; a failed pass can leave anything
        // in the pools.
        self.pools.reset();
        self.snapshots.clear();
        #[cfg(feature = "provider-local-drafters")]
        self.drafter_ids.iter_mut().for_each(Vec::clear);
        #[cfg(feature = "provider-local-distributed")]
        self.forget_transfers();
        self.bufs.items.clear();
        #[cfg(feature = "provider-local-drafters")]
        for drafter in &mut self.drafters {
            drafter.reset();
        }
    }

    /// Put the running sequence `i` back at the front of the queue and give
    /// its blocks back to the prefix store.
    fn preempt(&mut self, i: usize) {
        let mut seq = self.running.remove(i);
        self.release_seq(&mut seq, true);
        if seq.phase == Phase::Decode {
            // Everything it cached is the prompt now; its logits come back
            // with the last chunk.
            seq.prompt.clone_from(&seq.ids);
        }
        seq.ids.clear();
        seq.logits = Vec::new();
        seq.hidden = None;
        seq.phase = Phase::Waiting;
        self.serving.preemptions.fetch_add(1, Ordering::Relaxed);
        self.waiting.push_front(seq);
    }

    /// Make sure running sequence `i` has the block its next row goes in,
    /// preempting younger sequences for it, or itself when it is the
    /// youngest. `Ok(false)`: it was preempted. `Err`: nothing can be freed.
    fn ensure_block(&mut self, i: usize) -> Result<bool, CucaError> {
        loop {
            let seq = &mut self.running[i];
            let upto = seq.ids.len() + 1;
            if self.pools.reserve(&mut seq.blocks, upto).is_ok() {
                return Ok(true);
            }
            let youngest = self.running.len() - 1;
            if youngest > i {
                self.preempt(youngest);
            } else if i > 0 {
                self.preempt(i);
                return Ok(false);
            } else {
                return Err(local_err(
                    "the K/V block pool is exhausted by a single sequence",
                ));
            }
        }
    }

    // ---- one step ----

    /// Plan, run and apply one forward step; returns whether work was done.
    fn step(&mut self) -> bool {
        let mut plans = std::mem::take(&mut self.bufs.plans);
        let mut progressed = self.plan_step(&mut plans);
        if plans.is_empty() {
            self.retire_ended();
        } else {
            self.run_step(&mut plans);
            progressed = true;
        }
        plans.clear();
        self.bufs.plans = plans;
        progressed
    }

    /// Plan the rows of one step into `plans`: the decoding sequences' tokens
    /// first, oldest first, then the drafts each may verify in the rows
    /// left, then chunks of the prefilling sequences' prompts in what is
    /// left of those. Returns whether a sequence ended, failed or was
    /// preempted on the way.
    fn plan_step(&mut self, plans: &mut Vec<Plan>) -> bool {
        #[cfg(feature = "provider-local-drafters")]
        let started = Instant::now();
        let mut progressed = false;
        let budget = self.batching.max_step_tokens;
        let mut used = 0usize;

        // Pass 1, the decoding sequences, oldest first: each takes its next
        // token and one row. A sequence preempted for a block is always
        // younger than the ones that already took their token, so their
        // indexes stay valid.
        let mut taken = std::mem::take(&mut self.bufs.taken);
        taken.clear();
        let mut i = 0;
        while i < self.running.len() {
            if self.running[i].phase != Phase::Decode
                || !self.running[i].pending.is_empty()
                || used >= budget
            {
                i += 1;
                continue;
            }
            match self.ensure_block(i) {
                Ok(true) => {}
                Ok(false) => {
                    progressed = true;
                    continue;
                }
                Err(e) => {
                    self.fail(i, e);
                    progressed = true;
                    i += 1;
                    continue;
                }
            }
            if let Some(id) = self.take_token(i) {
                taken.push((i, id));
                used += 1;
            } else {
                progressed = true;
            }
            i += 1;
        }

        // Pass 2: the rows of those sequences, which may carry drafts in the
        // rows the budget has left over their one row each.
        #[cfg(feature = "provider-local-drafters")]
        let prefilling = self.running.iter().any(|s| s.phase == Phase::Prefill);
        #[cfg(feature = "provider-local-drafters")]
        let mut ctx = StepCtx::new(spec_class(taken.len()), prefilling, started);
        for &(i, id) in &taken {
            #[cfg(feature = "provider-local-drafters")]
            let plan = self.plan_decode(i, id, budget - used, &mut ctx);
            #[cfg(not(feature = "provider-local-drafters"))]
            let plan = self.plan_decode(i, id, budget - used);
            if let Some(plan) = plan {
                used += plan.tokens.len() - 1;
                plans.push(plan);
            } else {
                progressed = true;
            }
        }
        self.bufs.taken = taken;
        #[cfg(feature = "provider-local-drafters")]
        {
            self.bufs.step = Some(ctx);
        }

        // Prefilling sequences, in admission order, share what is left.
        for i in 0..self.running.len() {
            if self.running[i].phase != Phase::Prefill {
                continue;
            }
            let room = budget.saturating_sub(used);
            if room == 0 {
                break;
            }
            if let Some(plan) = self.plan_prefill(i, room) {
                used += plan.tokens.len();
                plans.push(plan);
            } else {
                progressed = true;
            }
        }
        progressed
    }

    /// Run the forward pass over `plans` and apply what it computed; a failed
    /// pass ends every running sequence.
    fn run_step(&mut self, plans: &mut Vec<Plan>) {
        #[cfg(feature = "provider-local-drafters")]
        let mut ctx = self
            .bufs
            .step
            .take()
            .unwrap_or_else(|| StepCtx::new(spec_class(1), true, Instant::now()));
        // The tokens planned above go out before the forward pass that
        // computes the next ones, as a sequence's first token would with a
        // blocking send: a step costs tens of milliseconds.
        self.deliver();
        let started = Instant::now();
        let outs = {
            let batch = Batch {
                rows: plans
                    .iter()
                    .map(|p| {
                        let seq = &self.running[p.seq];
                        SeqRows {
                            tokens: &p.tokens,
                            start_pos: p.start,
                            history: &seq.ids[..p.start.min(seq.ids.len())],
                            tables: &seq.blocks.tables,
                            state: StateSlot(seq.slot.unwrap_or(0)),
                            want: p.want,
                            hidden: p.hidden,
                            greedy: p.greedy,
                        }
                    })
                    .collect(),
                exact: true,
            };
            // What the model can use around the pass: the next prompt chunk
            // of a sequence still being prefilled (a model with an Engram
            // table starts reading its rows once the pass is done, behind
            // the reads this step needed, while the scheduler applies the
            // step and plans the next one) and the snapshot a hybrid
            // model's sequence takes at the end of this chunk.
            let hints: Vec<StepHint<'_>> = plans
                .iter()
                .filter_map(|p| {
                    let Kind::Prefill { last } = &p.kind else {
                        return None;
                    };
                    let seq = &self.running[p.seq];
                    #[cfg(feature = "provider-local-distributed")]
                    let slot = seq.slot?;
                    #[cfg(not(feature = "provider-local-distributed"))]
                    seq.slot?;
                    let end = p.start + p.tokens.len();
                    #[cfg(feature = "provider-local-distributed")]
                    let exporting = seq.export.is_some();
                    #[cfg(not(feature = "provider-local-distributed"))]
                    let exporting = false;
                    let next: &[u32] = if *last || exporting {
                        &[]
                    } else {
                        let n = (seq.prompt.len() - end).min(self.batching.prefill_chunk);
                        &seq.prompt[end..end + n]
                    };
                    #[cfg(feature = "provider-local-distributed")]
                    let snapshot = seq.snapshot_at == Some(end);
                    #[cfg(not(feature = "provider-local-distributed"))]
                    let snapshot = false;
                    (!next.is_empty() || snapshot).then(|| StepHint {
                        #[cfg(feature = "provider-local-distributed")]
                        slot: StateSlot(slot),
                        history: &seq.prompt[..end],
                        next,
                        #[cfg(feature = "provider-local-distributed")]
                        snapshot,
                    })
                })
                .collect();
            self.model.forward_batch_hinting(&batch, &hints)
        };
        let outs = match outs {
            Ok(outs) => outs,
            Err(e) => {
                self.fail_running(&e);
                return;
            }
        };
        let forward = started.elapsed();
        let step_ns = saturating_u64(forward.as_nanos());
        let rows: usize = plans.iter().map(|p| p.tokens.len()).sum();
        #[cfg(feature = "provider-local-drafters")]
        {
            ctx.forward_secs = forward.as_secs_f64();
            ctx.rows = rows;
        }
        let prefill_rows: usize = plans
            .iter()
            .filter(|p| matches!(p.kind, Kind::Prefill { .. }))
            .map(|p| p.tokens.len())
            .sum();
        let s = &self.serving;
        s.steps.fetch_add(1, Ordering::Relaxed);
        s.batched_rows.fetch_add(rows as u64, Ordering::Relaxed);
        s.prefill_rows
            .fetch_add(prefill_rows as u64, Ordering::Relaxed);
        s.step_ns.fetch_add(step_ns, Ordering::Relaxed);
        s.last_step_ns.store(step_ns, Ordering::Relaxed);
        s.last_step_rows.store(rows, Ordering::Relaxed);

        for (plan, out) in plans.drain(..).zip(outs) {
            let Plan {
                seq,
                start,
                tokens,
                kind,
                ..
            } = plan;
            match kind {
                Kind::Prefill { last } => self.apply_prefill(seq, start, &tokens, last, out),
                #[cfg(feature = "provider-local-drafters")]
                Kind::Decode { round } => {
                    self.apply_decode(seq, start, &tokens, round, out, &mut ctx);
                }
                #[cfg(not(feature = "provider-local-drafters"))]
                Kind::Decode {} => self.apply_decode(seq, start, &tokens, out),
            }
            self.bufs.tokens.push(tokens);
        }
        // What the step advanced per second, by concurrency class: a round
        // that drafted, or a plain one.
        #[cfg(feature = "provider-local-drafters")]
        if !self.drafters.is_empty()
            && !ctx.prefilling
            && ctx.tokens > 0
            && (ctx.drafted || !ctx.spec_round)
        {
            self.governor[ctx.class].record(
                ctx.drafted,
                ctx.tokens,
                ctx.started.elapsed().as_secs_f64(),
            );
        }
        self.retire_ended();
    }

    /// Plan the next chunk of the prompt of prefilling sequence `i`, at most
    /// `room` rows. `None` when its blocks cannot be reserved (the sequence
    /// is marked failed).
    fn plan_prefill(&mut self, i: usize, room: usize) -> Option<Plan> {
        // An export whose prefix was cached in full needs no pass.
        #[cfg(feature = "provider-local-distributed")]
        if let Some(to) = self.running[i].export.as_ref().map(|t| t.to)
            && self.running[i].ids.len() >= to
        {
            self.running[i].phase = Phase::Ended { failed: false };
            return None;
        }
        let chunk = self.batching.prefill_chunk;
        let (pos, end, last) = {
            let seq = &self.running[i];
            let pos = seq.ids.len();
            let mut n = (seq.prompt.len() - pos).min(chunk).min(room);
            // An export stops at the end of its prefix.
            #[cfg(feature = "provider-local-distributed")]
            if let Some(t) = &seq.export {
                n = n.min(t.to - pos);
            }
            // A chunk ends where the snapshot goes.
            if let Some(at) = seq.snapshot_at.filter(|&at| pos < at && at < pos + n) {
                n = at - pos;
            }
            (pos, pos + n, pos + n == seq.prompt.len())
        };
        if let Err(e) = self.pools.reserve(&mut self.running[i].blocks, end) {
            self.fail(i, e);
            return None;
        }
        let mut tokens = self.bufs.take_tokens();
        tokens.extend_from_slice(&self.running[i].prompt[pos..end]);
        #[cfg(feature = "provider-local-drafters")]
        let hidden = if let Some(rows) = self.drafters.first().and_then(Drafter::feature_rows) {
            rows
        } else if self.observes() {
            Hidden::PostNormAll
        } else if last && !self.drafters.is_empty() {
            Hidden::PostNorm
        } else {
            Hidden::None
        };
        #[cfg(not(feature = "provider-local-drafters"))]
        let hidden = Hidden::None;
        Some(Plan {
            seq: i,
            start: pos,
            tokens,
            want: if last { Want::Last } else { Want::None },
            greedy: self.running[i].temperature <= 0.0,
            hidden,
            kind: Kind::Prefill { last },
        })
    }

    /// Take the next token of decoding sequence `i` (sampled, or the one a
    /// rejected draft resampled) and emit it. `None` when the reply ended
    /// with the token (the sequence is marked ended).
    fn take_token(&mut self, i: usize) -> Option<u32> {
        let ctx = self.context_length;
        let seq = &mut self.running[i];
        let shared_rng = &mut self.rng;
        let rng = seq.seeded.as_mut().unwrap_or(shared_rng);
        let id = match seq.forced.take() {
            Some(id) => id,
            None => sample(
                &mut seq.logits,
                seq.temperature,
                seq.top_k,
                seq.top_p,
                rng,
                &mut seq.scratch,
            ),
        };
        if self.format.is_eog(id) {
            seq.phase = Phase::Ended { failed: false };
            return None;
        }
        seq.emit(id, &self.tokenizer, &mut self.id_rng, &mut self.bufs.items);
        self.serving
            .generated_tokens
            .fetch_add(1, Ordering::Relaxed);
        if seq.stopper.stopped || seq.completion == seq.budget || seq.ids.len() == ctx {
            seq.phase = Phase::Ended { failed: false };
            return None;
        }
        Some(id)
    }

    /// Plan the row of decoding sequence `i`, whose next token `id` the first
    /// pass took: the token and the tokens the drafter proposes after it, at
    /// most `spare` of them. `None` when the round failed (the sequence is
    /// marked ended).
    fn plan_decode(
        &mut self,
        i: usize,
        id: u32,
        spare: usize,
        #[cfg(feature = "provider-local-drafters")] ctx: &mut StepCtx,
    ) -> Option<Plan> {
        #[cfg(not(feature = "provider-local-drafters"))]
        let _ = spare;
        #[cfg(feature = "provider-local-drafters")]
        let tap = !self.drafters.is_empty();
        #[cfg(feature = "provider-local-drafters")]
        let features = self.drafters.first().and_then(Drafter::feature_rows);
        let mut tokens = self.bufs.take_tokens();
        tokens.push(id);
        #[cfg(feature = "provider-local-drafters")]
        let mut round = Round {
            q_dists: Vec::new(),
            draft_passes: 0,
            draft_secs: 0.0,
            predicted: 0.0,
        };

        // Draft: `id` sits at position `ids.len()` and is not cached. Draft
        // only while the governor measures speculation as faster than plain
        // decoding (one answer per step), and a seeded sampling run must
        // reproduce its tokens: a timing dependent on/off decision or draft
        // length would change how many random numbers are drawn, so it
        // always drafts the full cap. No step drafts while a sequence
        // prefills: its rows are certain work, and the cost model learns
        // from pure decode steps only.
        #[cfg(feature = "provider-local-drafters")]
        if tap && !ctx.prefilling {
            let class = ctx.class;
            let seq = &self.running[i];
            let reproducible = seq.reproducible();
            let spec = reproducible
                || *ctx
                    .spec
                    .get_or_insert_with(|| self.governor[class].want_spec());
            ctx.spec_round |= spec;
            let room = self.context_length - seq.ids.len() - 1;
            // A hybrid model can roll back only the rows of one bounded
            // verification call (`Model::rollback_rows`).
            let mut k = if spec {
                self.draft_tokens
                    .min(seq.budget - seq.completion)
                    .min(room)
                    .min(self.model.rollback_rows().saturating_sub(1))
                    .min(spare)
            } else {
                0
            };
            // A draft never preempts or fails a sequence: it takes only
            // blocks the pools have left after every sequence's own row.
            while k > 0 && !self.pools.fits(&seq.blocks, seq.ids.len() + 1 + k) {
                k -= 1;
            }
            if k > 0
                && let Err(e) = self.draft(i, id, k, &mut tokens, &mut round, ctx)
            {
                self.fail(i, e);
                return None;
            }
        }

        let start = self.running[i].ids.len();
        if let Err(e) = self
            .pools
            .reserve(&mut self.running[i].blocks, start + tokens.len())
        {
            self.fail(i, e);
            return None;
        }
        #[cfg(feature = "provider-local-drafters")]
        let hidden = if let Some(rows) = features {
            rows
        } else if tap {
            Hidden::PostNorm
        } else {
            Hidden::None
        };
        #[cfg(not(feature = "provider-local-drafters"))]
        let hidden = Hidden::None;
        Some(Plan {
            seq: i,
            start,
            want: if tokens.len() > 1 {
                Want::All
            } else {
                Want::Last
            },
            greedy: self.running[i].temperature <= 0.0,
            hidden,
            tokens,
            kind: Kind::Decode {
                #[cfg(feature = "provider-local-drafters")]
                round,
            },
        })
    }

    /// Draft up to `k` tokens after `id`, the pending token of sequence `i`,
    /// onto `tokens`; what the cost model learns from the proposals goes into
    /// `round`. Nothing is drafted for a sequence with no hidden row to start
    /// from.
    #[cfg(feature = "provider-local-drafters")]
    fn draft(
        &mut self,
        i: usize,
        id: u32,
        k: usize,
        tokens: &mut Vec<u32>,
        round: &mut Round,
        ctx: &mut StepCtx,
    ) -> Result<(), CucaError> {
        let at = self.drafter_index(self.running[i].slot.unwrap_or(0));
        let seq = &mut self.running[i];
        let (Some(drafter), Some(h)) = (self.drafters.get_mut(at), seq.hidden.as_deref()) else {
            return Ok(());
        };
        // A drafter that skipped the upkeep of plain rounds takes the rows it
        // missed now, in one batched pass. The time is a cost of switching,
        // not of either mode: the round the governor times starts after it.
        let caught_up = Instant::now();
        drafter.catch_up(&self.model)?;
        let spent = caught_up.elapsed();
        ctx.started = ctx.started.checked_add(spent).unwrap_or(ctx.started);
        let reproducible = seq.reproducible();
        let (temperature, top_k, top_p) = (seq.temperature, seq.top_k, seq.top_p);
        let shared_rng = &mut self.rng;
        let rng = seq.seeded.as_mut().unwrap_or(shared_rng);
        // Draft `j` is kept while its predicted acceptance (the drafter's
        // chained confidence, calibrated) makes the round's expected tokens
        // per second rise (`take_draft`); `k` is the cap.
        let cost = &self.cost[ctx.class];
        let Round {
            q_dists, predicted, ..
        } = &mut *round;
        let mut chooser = Chooser {
            greedy: seq.temperature <= 0.0,
            adaptive: !reproducible,
            block: drafter.block(),
            cost,
            kappa: cost.calibration(),
            step_secs: cost.draft_secs(),
            chained: 1.0,
            expected: 1.0,
            steps: 0,
            q_dists,
            predicted,
            scratch: &mut seq.scratch,
            suppressed: self.tokenizer.suppressed_tokens(),
            temperature,
            top_k,
            top_p,
            rng,
        };
        let draft_start = Instant::now();
        let drafted = drafter.draft(
            &self.model,
            &seq.blocks.tables,
            h,
            id,
            seq.ids.len(),
            k,
            &mut chooser,
        )?;
        let (block, draft_steps) = (chooser.block, chooser.steps);
        tokens.extend_from_slice(&drafted);
        round.draft_secs = draft_start.elapsed().as_secs_f64();
        // A block drafter runs one pass however many drafts `pick` took, and
        // none when it had nothing to condition on.
        round.draft_passes = if block {
            usize::from(draft_steps > 0)
        } else {
            draft_steps
        };
        Ok(())
    }

    /// Record what a prefill chunk computed.
    fn apply_prefill(&mut self, i: usize, pos: usize, tokens: &[u32], last: bool, out: Forward) {
        let Forward {
            logits,
            hidden,
            picks,
        } = out;
        #[cfg(feature = "provider-local-drafters")]
        let observes = self.observes();
        let share = self.batching.prefix_cache;
        let end = pos + tokens.len();
        #[cfg(feature = "provider-local-drafters")]
        let at = self.drafter_index(self.running[i].slot.unwrap_or(0));
        #[cfg(feature = "provider-local-drafters")]
        if observes
            && let (Some(drafter), Some(rows)) = (self.drafters.get_mut(at), hidden.as_deref())
            && let Err(e) = drafter.observe(&self.model, pos, tokens, rows)
        {
            self.fail(i, e);
            return;
        }
        let seq = &mut self.running[i];
        seq.ids.extend_from_slice(tokens);
        seq.blocks.len = end;
        // Sliding groups give back what left the window, filing it in the
        // store on the way; every full block is named from now on, so a
        // prompt that arrives while this one still runs can share them.
        let ids = share.then_some(seq.ids.as_slice());
        self.pools.release_window(&mut seq.blocks, end, ids);
        if share {
            self.pools.publish(&mut seq.blocks, &seq.ids);
        }
        if seq.snapshot_at == Some(end)
            && let Some(slot) = seq.slot
            && let Some(snapshot) = self.model.snapshot(StateSlot(slot))
            && let Some(key) = block_keys(&seq.ids, end / BLOCK_SIZE).pop()
        {
            self.snapshots.insert(key, snapshot);
        }
        // An export is done at the end of its prefix: its blocks are leased
        // when the sequence retires.
        #[cfg(feature = "provider-local-distributed")]
        if seq.export.as_ref().is_some_and(|t| end >= t.to) {
            seq.phase = Phase::Ended { failed: false };
            return;
        }
        if !last {
            return;
        }
        let seq = &mut self.running[i];
        // The greedy pick the model chose on the device, or the logits row
        // the next plan samples from.
        match (picks.as_deref(), logits) {
            (Some(&[pick]), _) => {
                seq.forced = Some(pick);
                seq.logits = Vec::new();
            }
            (None, Some(mut logits)) => {
                mask_suppressed(&mut logits, self.tokenizer.suppressed_tokens());
                seq.logits = logits;
            }
            _ => {
                self.fail(i, local_err("prefill produced no logits"));
                return;
            }
        }
        let seq = &mut self.running[i];
        // Only the last row seeds the first draft.
        #[cfg(feature = "provider-local-drafters")]
        {
            seq.hidden = hidden.map(|h| {
                if observes {
                    last_row(h, tokens.len())
                } else {
                    h
                }
            });
        }
        #[cfg(not(feature = "provider-local-drafters"))]
        {
            seq.hidden = hidden;
        }
        seq.phase = if seq.budget == 0 {
            Phase::Ended { failed: false }
        } else {
            Phase::Decode
        };
    }

    /// Accept what the verification pass of a decode round computed.
    fn apply_decode(
        &mut self,
        i: usize,
        start: usize,
        batch: &[u32],
        #[cfg(feature = "provider-local-drafters")] round: Round,
        out: Forward,
        #[cfg(feature = "provider-local-drafters")] ctx: &mut StepCtx,
    ) {
        #[cfg(feature = "provider-local-drafters")]
        let applying = Instant::now();
        let Forward {
            logits,
            hidden,
            picks,
        } = out;
        #[cfg(feature = "provider-local-drafters")]
        let observes = self.observes();
        let share = self.batching.prefix_cache;
        let greedy_mode = self.running[i].temperature <= 0.0;
        // The greedy picks the model chose on the device (one per batch
        // token), or the logits rows: `Want::Last` returned one row,
        // `Want::All` one per batch token.
        let mut rows = logits.unwrap_or_default();
        let vocab = rows.len() / batch.len();
        let answered = match &picks {
            Some(p) => greedy_mode && p.len() == batch.len(),
            None => vocab > 0 && rows.len() == vocab * batch.len(),
        };
        if !answered {
            self.fail(i, local_err("decode step produced no logits"));
            return;
        }
        let drafts = &batch[1..];
        let suppressed = self.tokenizer.suppressed_tokens();
        if picks.is_none() && !suppressed.is_empty() {
            for row in rows.chunks_exact_mut(vocab) {
                mask_suppressed(row, suppressed);
            }
        }
        let seq = &mut self.running[i];

        // Accept the longest agreeing prefix of the drafts.
        #[cfg(feature = "provider-local-drafters")]
        let mut accepted = 0usize;
        #[cfg(feature = "provider-local-drafters")]
        {
            let (temperature, top_k, top_p) = (seq.temperature, seq.top_k, seq.top_p);
            let shared_rng = &mut self.rng;
            let rng = seq.seeded.as_mut().unwrap_or(shared_rng);
            for (j, &d) in drafts.iter().enumerate() {
                let agrees = if greedy_mode {
                    match &picks {
                        Some(p) => p[j] == d,
                        None => greedy(&rows[j * vocab..(j + 1) * vocab]) == d,
                    }
                } else {
                    let row = &mut rows[j * vocab..(j + 1) * vocab];
                    let p = Dist::warp(row, temperature, top_k, top_p, &mut seq.scratch);
                    let q = &round.q_dists[j];
                    let ratio = p.prob(d) / q.prob(d);
                    if rng.next_f32() < ratio.min(1.0) {
                        true
                    } else {
                        seq.forced = Some(match p.residual(q) {
                            Some(r) => r.draw(rng),
                            None => p.draw(rng),
                        });
                        false
                    }
                };
                if !agrees {
                    break;
                }
                accepted += 1;
            }
        }
        // Without drafters a round verifies no drafts.
        #[cfg(not(feature = "provider-local-drafters"))]
        let accepted = 0usize;
        if !drafts.is_empty() {
            let stats = &self.stats;
            stats.rounds.fetch_add(1, Ordering::Relaxed);
            stats
                .drafted
                .fetch_add(drafts.len() as u64, Ordering::Relaxed);
            stats.accepted.fetch_add(accepted as u64, Ordering::Relaxed);
        }

        // Emit the accepted drafts like sampled tokens. A draft that ends the
        // reply (end of generation, a stop string, the token budget) ends it
        // here and is not cached: plain decoding samples that id and stops
        // without forwarding it, so the cached ids, the K/V rows and the
        // published prefix blocks end before it.
        let mut cached = accepted;
        let mut ended = false;
        for (j, &d) in drafts[..accepted].iter().enumerate() {
            if self.format.is_eog(d) {
                ended = true;
                cached = j;
                break;
            }
            seq.emit(d, &self.tokenizer, &mut self.id_rng, &mut self.bufs.items);
            self.serving
                .generated_tokens
                .fetch_add(1, Ordering::Relaxed);
            if seq.stopper.stopped || seq.completion == seq.budget {
                ended = true;
                cached = j;
                break;
            }
        }

        // Cache the pending token and the accepted drafts that did not end
        // the reply; the state for the next round is the verified row after
        // the last of them. The rows of the rejected drafts leave with their
        // tail blocks.
        let keep = start + 1 + cached;
        seq.blocks.len = start + batch.len();
        let slot = StateSlot(seq.slot.unwrap_or(0));
        if self.model.rewind(slot, keep) != keep
            || self.pools.truncate(&mut seq.blocks, keep) != keep
        {
            self.fail(
                i,
                local_err(format!(
                    "the model cannot roll its cache back to {keep} positions"
                )),
            );
            return;
        }
        let seq = &mut self.running[i];
        seq.ids.push(batch[0]);
        seq.ids.extend_from_slice(&drafts[..cached]);
        let len = seq.blocks.len;
        let ids = share.then_some(seq.ids.as_slice());
        self.pools.release_window(&mut seq.blocks, len, ids);
        // The drafter takes the hidden rows of the tokens kept (the pending
        // token and the accepted drafts; rejected drafts' rows are dropped
        // with them). A round that drafted nothing only hands them over
        // (`Drafter::defer`): a drafter with a per-token upkeep takes the
        // rows it missed in one batched pass when a round drafts again
        // (`plan_decode`), so plain decoding does not pay for it.
        #[cfg(feature = "provider-local-drafters")]
        let at = self.drafter_index(self.running[i].slot.unwrap_or(0));
        #[cfg(feature = "provider-local-drafters")]
        if observes && let (Some(drafter), Some(h)) = (self.drafters.get_mut(at), hidden.as_deref())
        {
            let n = h.len() / batch.len();
            let (tokens, rows) = (&batch[..=cached], &h[..(cached + 1) * n]);
            let seen = if drafts.is_empty() {
                drafter.defer(&self.model, start, tokens, rows)
            } else {
                drafter.observe(&self.model, start, tokens, rows)
            };
            if let Err(e) = seen {
                self.fail(i, e);
                return;
            }
        }
        let seq = &mut self.running[i];
        // The verified row after the last kept token seeds the next round:
        // its greedy pick, or the row moved to the front of its buffer, not
        // copied into a new one.
        match &picks {
            Some(p) => {
                seq.forced = Some(p[cached]);
                seq.logits = Vec::new();
            }
            None => {
                rows.copy_within(cached * vocab..(cached + 1) * vocab, 0);
                rows.truncate(vocab);
                seq.logits = rows;
            }
        }
        seq.hidden = hidden.map(|mut h| {
            let n = h.len() / batch.len();
            h.copy_within(cached * n..(cached + 1) * n, 0);
            h.truncate(n);
            h
        });

        // The measured round includes the cache rollback and the drafter's
        // upkeep, and the round's share of the step's pass: what speculation
        // really costs per round. A step that prefilled tells nothing about
        // it.
        #[cfg(feature = "provider-local-drafters")]
        {
            if !self.drafters.is_empty() && !ctx.prefilling {
                let verify_secs = ctx.share(batch.len()) + applying.elapsed().as_secs_f64();
                self.cost[ctx.class].record_round(
                    batch.len(),
                    verify_secs,
                    round.draft_passes,
                    round.draft_secs,
                    round.predicted,
                    accepted,
                );
            }
            ctx.tokens += 1 + accepted;
            ctx.drafted |= !drafts.is_empty();
        }
        if ended {
            self.running[i].phase = Phase::Ended { failed: false };
        }
    }
}

/// The engine's choice over one draft chain ([`DraftPick`]): each step's
/// token (greedy, or drawn from the warped distribution whose `q` the
/// verification needs), and whether a draft is worth verifying: draft `j` is
/// kept while its predicted acceptance raises the round's expected tokens
/// per second ([`take_draft`], [`take_block_draft`] for a block drafter),
/// the first always (the governor already decided that the round drafts,
/// and its acceptance keeps the calibration live).
#[cfg(feature = "provider-local-drafters")]
struct Chooser<'a> {
    /// The request decodes greedily: a step may hand over its greedy
    /// choice ([`Proposal::Greedy`]).
    greedy: bool,
    /// The draft length follows the cost model (not a seeded run, which
    /// drafts the cap so it draws the same random numbers).
    adaptive: bool,
    block: bool,
    cost: &'a CostModel,
    kappa: f64,
    step_secs: f64,
    /// The product of the kept drafts' probabilities, and the round's
    /// expected tokens with them (`1 + a_1 + ...`).
    chained: f64,
    expected: f64,
    /// Steps the drafter ran (a dropped last one included).
    steps: usize,
    q_dists: &'a mut Vec<Dist>,
    predicted: &'a mut f64,
    scratch: &'a mut Scratch,
    suppressed: &'a [u32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &'a mut SplitMix64,
}

#[cfg(feature = "provider-local-drafters")]
impl Chooser<'_> {
    /// The predicted acceptance of draft `j` after drafts of chained
    /// probability `chained`.
    fn acceptance(&self, j: usize, chained: f64) -> f64 {
        if self.block {
            self.cost.block_acceptance(j)
        } else {
            (self.kappa * chained).min(1.0)
        }
    }

    /// Whether draft `j` of predicted acceptance `a` is worth its row.
    fn keeps(&self, j: usize, a: f64) -> bool {
        let (t_j, t_next) = (self.cost.verify_secs(j), self.cost.verify_secs(j + 1));
        if self.block {
            take_block_draft(a, self.expected, t_j, t_next, self.step_secs)
        } else {
            take_draft(a, self.expected, j, t_j, t_next, self.step_secs)
        }
    }
}

#[cfg(feature = "provider-local-drafters")]
impl DraftPick for Chooser<'_> {
    fn greedy(&self) -> bool {
        self.greedy
    }

    fn suppressed(&self) -> &[u32] {
        self.suppressed
    }

    fn pick(&mut self, proposal: Proposal<'_>) -> Option<u32> {
        self.steps += 1;
        let j = self.steps;
        let (d, q) = match proposal {
            Proposal::Greedy { id, prob } => (id, prob),
            Proposal::Logits(l) => {
                mask_suppressed(l, self.suppressed);
                if self.greedy {
                    greedy_with_prob(l)
                } else {
                    let dist =
                        Dist::warp(l, self.temperature, self.top_k, self.top_p, self.scratch);
                    let d = dist.draw(self.rng);
                    let q = dist.prob(d);
                    self.q_dists.push(dist);
                    (d, q)
                }
            }
        };
        let chained = self.chained * f64::from(q);
        if self.adaptive {
            let a = self.acceptance(j, chained);
            if j > 1 && !self.keeps(j, a) {
                return None;
            }
            self.expected += a;
        }
        self.chained = chained;
        *self.predicted += chained;
        Some(d)
    }

    /// The next draft's acceptance is at most what it would be with
    /// probability 1 (`take_draft` grows with it), so a draft that this
    /// bound would not keep is not drafted.
    fn more(&self) -> bool {
        let j = self.steps + 1;
        !self.adaptive || self.keeps(j, self.acceptance(j, self.chained))
    }
}

/// The last of the `rows` equal-width rows held in `h`, kept in the same
/// buffer.
#[cfg(feature = "provider-local-drafters")]
fn last_row(mut h: Vec<f32>, rows: usize) -> Vec<f32> {
    if rows > 1 {
        let width = h.len() / rows;
        h.drain(..h.len() - width);
    }
    h
}

#[cfg(test)]
mod tests {
    #[cfg(all(
        feature = "provider-local-drafters",
        feature = "provider-local-deepseek41"
    ))]
    use super::super::testing::engine_with_dspark;
    #[cfg(feature = "provider-local-drafters")]
    use super::super::testing::{
        engine_in_trunk, engine_with_dflash, engine_with_drafter, engine_with_eagle,
    };
    use super::super::testing::{engine_sized, engine_with, job};
    use super::*;
    #[cfg(feature = "provider-local-drafters")]
    use crate::provider::local::gguf;
    #[cfg(all(
        feature = "provider-local-drafters",
        feature = "provider-local-deepseek41"
    ))]
    use crate::provider::local::model::tiny::{
        TinyDeepseek41, TinyDspark, write_deepseek41, write_tiny_dspark,
    };
    #[cfg(feature = "provider-local-drafters")]
    use crate::provider::local::model::tiny::{
        TinyDflash, TinyEagle, TinyMistral4, write_mistral4, write_tiny_dflash, write_tiny_drafter,
        write_tiny_eagle, write_tiny_model,
    };
    use crate::provider::local::model::tiny::{
        TinyModel, TinyQwen35, TinySpec, write_qwen35, write_spec,
    };

    /// `n` token ids of the tiny vocabulary, none of them an end-of-turn id.
    fn prompt(n: usize, salt: usize) -> Vec<u32> {
        (0..n).map(|i| 9 + ((i + salt) * 3 % 7) as u32).collect()
    }

    /// `more()` stops a per-step drafter before it runs a step, so it must
    /// say no only when that step's draft would be dropped whatever its
    /// probability: whenever `!more()`, a greedy draft of probability 1 is
    /// not kept, over trained cost models (verification slopes, drafter-step
    /// costs, calibrations, block acceptances), chains of proposals and both
    /// acceptance rules.
    #[test]
    #[cfg(feature = "provider-local-drafters")]
    fn chooser_more_never_stops_a_draft_pick_would_keep() {
        use crate::provider::local::MAX_DRAFT_TOKENS;
        // Verification `0.01 + slope (rows - 1)` s, drafter steps `draft` s
        // each, `accepted` of the drafts accepted against `predicted`.
        let trained = |slope: f64, draft: f64, predicted: f64, accepted: usize| {
            let mut c = CostModel::default();
            for _ in 0..3 {
                for rows in 1..=MAX_DRAFT_TOKENS + 1 {
                    let drafts = rows - 1;
                    c.record_round(
                        rows,
                        0.01 + slope * drafts as f64,
                        drafts,
                        draft * drafts as f64,
                        predicted,
                        accepted.min(drafts),
                    );
                }
            }
            c
        };
        let models = [
            CostModel::default(),
            trained(0.0005, 0.0002, 2.0, 1),
            trained(0.002, 0.001, 1.0, 1),
            trained(0.004, 0.004, 1.0, 3),
            trained(0.01, 0.0, 3.0, 0),
            trained(0.0, 0.003, 0.5, 2),
        ];
        let chains: [&[f32]; 4] = [
            &[1.0; MAX_DRAFT_TOKENS],
            &[0.9, 0.95, 0.8, 0.99, 0.7, 0.9, 0.85, 0.6],
            &[0.5, 0.3, 0.9, 0.2, 0.8],
            &[0.99, 0.05, 1.0, 1.0, 0.4],
        ];
        // Logits whose greedy choice (id 0) has probability `q`: `n` other
        // ids share the rest, each below `q`.
        let logits = |q: f32| -> Vec<f32> {
            let n = ((1.0 - q) / q).ceil() as usize;
            let rest = if n == 0 {
                f32::NEG_INFINITY
            } else {
                ((1.0 - q) / (n as f32 * q)).ln()
            };
            std::iter::once(0.0)
                .chain(std::iter::repeat_n(rest, n))
                .collect()
        };
        let (mut stops, mut continues) = (0, 0);
        for cost in &models {
            for block in [false, true] {
                for chain in chains {
                    let (mut q_dists, mut predicted) = (Vec::new(), 0.0);
                    let (mut scratch, mut rng) = (Scratch::default(), SplitMix64(7));
                    let mut chooser = Chooser {
                        greedy: true,
                        adaptive: true,
                        block,
                        cost,
                        kappa: cost.calibration(),
                        step_secs: cost.draft_secs(),
                        chained: 1.0,
                        expected: 1.0,
                        steps: 0,
                        q_dists: &mut q_dists,
                        predicted: &mut predicted,
                        scratch: &mut scratch,
                        suppressed: &[],
                        temperature: 0.0,
                        top_k: 0,
                        top_p: 1.0,
                        rng: &mut rng,
                    };
                    let mut probs = chain.iter().copied().cycle();
                    let mut l = logits(probs.next().unwrap());
                    assert!(chooser.pick(Proposal::Logits(&mut l)).is_some());
                    for j in 2..=MAX_DRAFT_TOKENS {
                        if !chooser.more() {
                            stops += 1;
                            let kept = chooser.pick(Proposal::Logits(&mut logits(1.0)));
                            assert!(
                                kept.is_none(),
                                "draft {j} dropped by more() would be kept: block {block}, chain {chain:?}, cost {cost:?}"
                            );
                            break;
                        }
                        continues += 1;
                        let mut l = logits(probs.next().unwrap());
                        if chooser.pick(Proposal::Logits(&mut l)).is_none() {
                            break;
                        }
                    }
                }
            }
        }
        assert!(
            stops > 0 && continues > 0,
            "{stops} stops, {continues} continues"
        );
    }

    /// One request of a test: the stream, and what the engine reported.
    struct Client {
        rx: mpsc::Receiver<Item>,
        metadata: ResponseMetadataHandle,
        items: Vec<Item>,
    }

    impl Client {
        /// Take what the stream holds now; whether it has ended.
        fn poll(&mut self) -> bool {
            loop {
                match self.rx.try_recv() {
                    Ok(item) => self.items.push(item),
                    Err(mpsc::error::TryRecvError::Empty) => return false,
                    Err(mpsc::error::TryRecvError::Disconnected) => return true,
                }
            }
        }

        fn text(&self) -> String {
            self.items
                .iter()
                .filter_map(|i| match i {
                    Ok(MessageContentBlock::Text(t)) => Some(t.as_str()),
                    _ => None,
                })
                .collect()
        }

        /// (prompt tokens, completion tokens) of the finished request.
        fn usage(&self) -> (u32, u32) {
            let u = self.metadata.take().token_usage.expect("usage reported");
            (u.prompt_tokens, u.completion_tokens)
        }
    }

    fn submit(e: &mut Engine, prompt: &[u32], max_tokens: u32, capacity: usize) -> Client {
        let (tx, rx) = mpsc::channel(capacity);
        let metadata = ResponseMetadataHandle::empty();
        e.submit(job(prompt, Some(max_tokens), tx, metadata.clone()));
        Client {
            rx,
            metadata,
            items: Vec::new(),
        }
    }

    /// Turn until nothing is left, then take every stream.
    fn finish(e: &mut Engine, clients: &mut [Client]) {
        e.run_until_idle();
        for c in clients {
            assert!(c.poll(), "the stream ended");
        }
    }

    /// What one request produces alone on a fresh engine.
    fn alone(model: &TinyModel, ctx: usize, prompt: &[u32], max_tokens: u32) -> (String, u32) {
        let mut e = engine_sized(model, ctx, 0.0, None, 1, None);
        let mut c = [submit(&mut e, prompt, max_tokens, 1024)];
        finish(&mut e, &mut c);
        (c[0].text(), c[0].usage().1)
    }

    /// `n` prompts of 20 tokens whose greedy reply fills `tokens` tokens (the
    /// random weights often end a reply early).
    fn long_runners(model: &TinyModel, n: usize, tokens: u32) -> Vec<Vec<u32>> {
        let found: Vec<Vec<u32>> = (0..40)
            .map(|salt| prompt(20, salt))
            .filter(|p| alone(model, 96, p, tokens).1 == tokens)
            .take(n)
            .collect();
        assert_eq!(found.len(), n, "prompts whose replies fill {tokens} tokens");
        found
    }

    /// The `n` prompts, of 8 to 16 tokens, whose greedy replies on `model`
    /// (a context of `ctx`) are the longest, up to `tokens` tokens: the
    /// random weights often end a reply early.
    #[cfg(feature = "provider-local-drafters")]
    fn longest(model: &TinyModel, ctx: usize, n: usize, tokens: u32) -> Vec<Vec<u32>> {
        let mut all: Vec<(u32, Vec<u32>)> = (8..=16)
            .step_by(2)
            .flat_map(|len| (0..7).map(move |salt| prompt(len, salt)))
            .map(|p| (alone(model, ctx, &p, tokens).1, p))
            .collect();
        all.sort_by_key(|(completion, _)| std::cmp::Reverse(*completion));
        all.truncate(n);
        assert!(
            all.iter().all(|(completion, _)| *completion >= 3),
            "replies of at least 3 tokens: {:?}",
            all.iter()
                .map(|(completion, _)| completion)
                .collect::<Vec<_>>()
        );
        all.into_iter().map(|(_, p)| p).collect()
    }

    fn llama96() -> TinyModel {
        write_spec(&TinySpec {
            context: 96,
            ..TinySpec::llama()
        })
    }

    #[test]
    fn two_sequences_decode_in_one_step() {
        let model = llama96();
        let prompts = [prompt(20, 0), prompt(26, 3)];
        let mut e = engine_sized(&model, 96, 0.0, None, 2, None);
        let mut clients: Vec<Client> = prompts
            .iter()
            .map(|p| submit(&mut e, p, 12, 1024))
            .collect();
        finish(&mut e, &mut clients);
        for (c, p) in clients.iter().zip(&prompts) {
            let (text, completion) = alone(&model, 96, p, 12);
            assert_eq!(c.text(), text, "greedy output does not depend on the batch");
            assert_eq!(c.usage().1, completion);
        }
        let stats = e.serving.snapshot();
        assert!(
            stats.batched_rows > stats.steps,
            "steps carried several rows: {stats:?}"
        );
        assert_eq!((stats.running, stats.waiting), (0, 0));
    }

    #[test]
    fn prefill_chunks_interleave_with_decode() {
        let model = llama96();
        let short = prompt(5, 1);
        let long = prompt(60, 2);
        // A step of 8 rows: the long prompt prefills over many steps next
        // to the short request's decode rows.
        let mut e = engine_with(&model, 96, 0.0, None, 2, None, Some(8));
        let mut clients = [
            submit(&mut e, &short, 30, 1024),
            submit(&mut e, &long, 6, 1024),
        ];
        let mut mixed = false;
        while !e.idle() {
            e.turn();
            let phases: Vec<_> = e.running.iter().map(|s| (s.phase, s.ids.len())).collect();
            mixed |= matches!(
                phases.as_slice(),
                [(Phase::Decode, _), (Phase::Prefill, n)] if *n > 0 && *n < 60
            );
        }
        assert!(
            mixed,
            "a decoding and a half-prefilled sequence ran together"
        );
        for c in &mut clients {
            assert!(c.poll());
        }
        assert_eq!(clients[0].text(), alone(&model, 96, &short, 30).0);
        assert_eq!(clients[1].text(), alone(&model, 96, &long, 6).0);
        // No step exceeded its row budget.
        let stats = e.serving.snapshot();
        assert!(stats.batched_rows <= 8 * stats.steps, "{stats:?}");
    }

    #[test]
    fn slow_consumer_does_not_stall_others() {
        let model = llama96();
        let runners = long_runners(&model, 2, 40);
        let (slow_prompt, fast_prompt) = (&runners[0], &runners[1]);
        let mut e = engine_sized(&model, 96, 0.0, None, 2, None);
        // The slow stream holds one block and nobody reads it.
        let mut slow = submit(&mut e, slow_prompt, 40, 1);
        let mut fast = submit(&mut e, fast_prompt, 10, 1024);
        let mut fast_done = false;
        for _ in 0..500 {
            e.turn();
            fast_done = fast.poll();
            if fast_done {
                break;
            }
        }
        assert!(fast_done, "the other request finished");
        assert_eq!(fast.text(), alone(&model, 96, fast_prompt, 10).0);
        assert!(
            !e.idle(),
            "the stalled request is still waiting for its consumer"
        );
        assert!(e.running.len() + e.draining.len() > 0);
        // The consumer wakes up: everything it missed is delivered.
        let mut done = false;
        for _ in 0..5000 {
            e.turn();
            done = slow.poll();
            if done {
                break;
            }
        }
        assert!(done);
        assert_eq!(slow.text(), alone(&model, 96, slow_prompt, 40).0);
    }

    #[test]
    fn cancel_releases_blocks() {
        let model = llama96();
        let mut e = engine_sized(&model, 96, 0.0, None, 2, None);
        let runners = long_runners(&model, 2, 40);
        let a = submit(&mut e, &runners[0], 40, 1);
        let mut b = submit(&mut e, &runners[1], 40, 1024);
        // Let both start, then the first consumer goes away.
        for _ in 0..4 {
            e.turn();
        }
        assert_eq!(e.running.len(), 2);
        drop(a);
        e.turn();
        assert_eq!(e.running.len(), 1, "the cancelled sequence left");
        e.run_until_idle();
        assert!(b.poll());
        assert_eq!(e.pools.stats().iter().map(|s| s.used).sum::<usize>(), 0);
        // A request that is cancelled before it was admitted never runs.
        let waiting = submit(&mut e, &prompt(30, 1), 4, 4);
        drop(waiting);
        e.turn();
        assert!(e.idle());
    }

    /// Two sequences need more blocks than the pool has: the younger one is
    /// preempted, and both still produce what they produce alone.
    #[test]
    fn preemption_recovers_through_prefix_store() {
        let model = llama96();
        // A pool of 7 blocks (112 positions) against two sequences that
        // each grow to 80 positions.
        let long = long_runners(&model, 2, 60);
        let mut e = engine_sized(&model, 96, 0.0, None, 2, Some(112));
        let mut clients: Vec<Client> = long.iter().map(|p| submit(&mut e, p, 60, 1024)).collect();
        finish(&mut e, &mut clients);
        for (c, p) in clients.iter().zip(&long) {
            assert_eq!(
                c.text(),
                alone(&model, 96, p, 60).0,
                "preemption is invisible"
            );
            assert_eq!(c.usage(), (20, 60));
        }
        let stats = e.serving.snapshot();
        assert!(stats.preemptions >= 1, "{stats:?}");
        assert_eq!(e.pools.stats().iter().map(|s| s.used).sum::<usize>(), 0);
        assert!(
            stats.prefix_hit_tokens > 0,
            "the preempted sequence resumed from its own blocks: {stats:?}"
        );
    }

    /// The queue test on a model with compressed (strided) K/V pools: every
    /// window-less pool is gated, a prompt waits until its blocks are free,
    /// and the replies are what they are alone.
    #[test]
    #[cfg(feature = "provider-local-deepseek41")]
    fn requests_queue_on_a_model_with_compressed_pools() {
        use crate::provider::local::model::tiny::{TinyDeepseek41, write_deepseek41};
        let model = write_deepseek41(&TinyDeepseek41::default());
        // The pools of 112 positions hold one 60-token prompt (4 blocks) and
        // not a second one (8 blocks).
        let prompts = [prompt(60, 0), prompt(60, 2), prompt(10, 5)];
        let mut e = engine_sized(&model, 96, 0.0, None, 3, Some(112));
        let mut clients: Vec<Client> = prompts.iter().map(|p| submit(&mut e, p, 4, 1024)).collect();
        e.turn();
        assert_eq!(e.running.len(), 1, "the second prompt does not fit yet");
        assert_eq!(e.waiting.len(), 2);
        finish(&mut e, &mut clients);
        for (c, p) in clients.iter().zip(&prompts) {
            assert_eq!(c.text(), alone(&model, 96, p, 4).0, "queueing is invisible");
        }
        assert_eq!(e.pools.stats().iter().map(|s| s.used).sum::<usize>(), 0);
    }

    #[test]
    fn requests_queue_when_the_pool_is_full_and_run_in_order() {
        let model = llama96();
        // 7 blocks hold one 60-token prompt (4 blocks) and not a second.
        let prompts = [prompt(60, 0), prompt(60, 2), prompt(10, 5)];
        let mut e = engine_sized(&model, 96, 0.0, None, 3, Some(112));
        let mut clients: Vec<Client> = prompts.iter().map(|p| submit(&mut e, p, 4, 1024)).collect();
        e.turn();
        assert_eq!(e.running.len(), 1, "the second prompt does not fit yet");
        assert_eq!(e.waiting.len(), 2);
        finish(&mut e, &mut clients);
        for (c, p) in clients.iter().zip(&prompts) {
            assert_eq!(c.text(), alone(&model, 96, p, 4).0);
        }
    }

    /// Every architecture serves three concurrent requests exactly as it
    /// serves each alone (the CPU rows are bit-identical).
    #[test]
    fn batched_equals_solo_for_every_architecture() {
        let mut models: Vec<(&str, TinyModel)> = TinySpec::all()
            .into_iter()
            .map(|s| (s.arch, write_spec(&TinySpec { context: 96, ..s })))
            .collect();
        models.push((
            "qwen35",
            write_qwen35(&TinyQwen35 {
                meta: vec![(
                    "context_length".into(),
                    crate::provider::local::gguf::Value::U32(96),
                )],
                ..TinyQwen35::default()
            }),
        ));
        #[cfg(feature = "provider-local-qwen4")]
        models.push((
            "qwen4exp",
            crate::provider::local::model::tiny::write_qwen4(
                &crate::provider::local::model::tiny::TinyQwen4::default(),
            ),
        ));
        for (name, model) in &models {
            let prompts = [prompt(18, 0), prompt(35, 2), prompt(9, 4)];
            let mut e = engine_sized(model, 96, 0.0, None, 3, None);
            let mut clients: Vec<Client> =
                prompts.iter().map(|p| submit(&mut e, p, 8, 1024)).collect();
            finish(&mut e, &mut clients);
            for (c, p) in clients.iter().zip(&prompts) {
                assert_eq!(c.text(), alone(model, 96, p, 8).0, "{name}");
            }
            let stats = e.serving.snapshot();
            assert!(stats.batched_rows > stats.steps, "{name}: {stats:?}");
        }
    }

    /// A hybrid model serves requests that share a prefix: the first
    /// prefills, the others resume from its blocks and its snapshot.
    #[test]
    fn concurrent_hybrid_requests_share_a_prefix() {
        let model = write_qwen35(&TinyQwen35 {
            meta: vec![(
                "context_length".into(),
                crate::provider::local::gguf::Value::U32(96),
            )],
            ..TinyQwen35::default()
        });
        let mut base = prompt(40, 0);
        base[19] = 3;
        let mut second = base[..35].to_vec();
        second.extend([14, 15, 13, 12, 11]);
        let mut e = engine_sized(&model, 96, 0.0, None, 2, None);
        let mut first = submit(&mut e, &base, 5, 1024);
        // The first request prefills its prompt (publishing its blocks and
        // the snapshot) before the second arrives.
        while e.running.first().is_none_or(|s| s.phase != Phase::Decode) {
            e.turn();
        }
        let mut next = submit(&mut e, &second, 5, 1024);
        e.run_until_idle();
        assert!(first.poll() && next.poll());
        let hit = next.metadata.take().prompt_cache_usage.unwrap();
        assert_eq!(hit.read_tokens, 16, "the snapshot sits at the end of turn");
        assert_eq!(next.text(), alone(&model, 96, &second, 5).0);
    }

    /// The concurrency classes group the decoding sequences by powers of two
    /// and keep the largest for everything above.
    #[test]
    #[cfg(feature = "provider-local-drafters")]
    fn concurrency_classes_group_decoding_sequences_by_powers_of_two() {
        let classes: Vec<usize> = [0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64]
            .into_iter()
            .map(spec_class)
            .collect();
        assert_eq!(classes, [0, 0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]);
    }

    /// Every drafter speculates for several running sequences: three
    /// concurrent greedy requests reply exactly what each replies alone
    /// without a drafter, and the engine drafted in the shared steps.
    #[test]
    #[cfg(feature = "provider-local-drafters")]
    fn speculation_with_several_sequences_equals_plain() {
        let context = |n: u32| vec![("context_length".to_string(), gguf::Value::U32(n))];
        let gemma = write_tiny_model();
        let assistant = write_tiny_drafter();
        let qwen = write_qwen35(&TinyQwen35 {
            meta: context(96),
            ..TinyQwen35::default()
        });
        let mistral = write_mistral4(&TinyMistral4 {
            dense_layers: 1,
            meta: context(96),
            ..TinyMistral4::default()
        });
        let eagle = write_tiny_eagle(&TinyEagle::default());
        let muse = write_spec(&TinySpec {
            context: 96,
            ..TinySpec::muse_glimmer()
        });
        let dflash = write_tiny_dflash(&TinyDflash::default());
        #[cfg(feature = "provider-local-deepseek41")]
        let ds41 = write_deepseek41(&TinyDeepseek41 {
            mxfp4: true,
            ..TinyDeepseek41::default()
        });
        #[cfg(feature = "provider-local-deepseek41")]
        let dspark = write_tiny_dspark(&TinyDspark::default());
        type Make<'a> = Box<dyn Fn() -> Engine + 'a>;
        #[cfg_attr(
            not(feature = "provider-local-deepseek41"),
            expect(unused_mut, reason = "only the DSpark case is pushed")
        )]
        let mut cases: Vec<(&str, &TinyModel, usize, Make<'_>)> = vec![
            (
                "gemma4 assistant",
                &gemma,
                32,
                Box::new(|| engine_with_drafter(&gemma, &assistant, 32, 0.0, None, 4, 3)),
            ),
            (
                "qwen35 in-trunk head",
                &qwen,
                96,
                Box::new(|| engine_in_trunk(&qwen, 96, 0.0, None, 4, 3)),
            ),
            (
                "mistral4 EAGLE",
                &mistral,
                96,
                Box::new(|| engine_with_eagle(&mistral, &eagle, 96, 0.0, None, 4, 3)),
            ),
            (
                "muse DFlash",
                &muse,
                96,
                Box::new(|| engine_with_dflash(&muse, &dflash, 96, 0.0, None, 4, 3)),
            ),
        ];
        #[cfg(feature = "provider-local-deepseek41")]
        cases.push((
            "deepseek41 DSpark",
            &ds41,
            96,
            Box::new(|| engine_with_dspark(&ds41, &dspark, 96, 0.0, None, 4, 3)),
        ));
        for (name, model, ctx, make) in &cases {
            let prompts = longest(model, *ctx, 3, 12);
            let mut e = make();
            e.force_speculation();
            let mut clients: Vec<Client> = prompts
                .iter()
                .map(|p| submit(&mut e, p, 12, 1024))
                .collect();
            // Turn by turn, counting the steps in which two sequences
            // verified drafts together.
            let mut together = 0;
            while !e.idle() {
                let rounds = e.stats.snapshot().rounds;
                if !e.turn() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                together += usize::from(e.stats.snapshot().rounds - rounds >= 2);
            }
            for c in &mut clients {
                assert!(c.poll(), "{name}: the stream ended");
            }
            for (c, p) in clients.iter().zip(&prompts) {
                let (text, completion) = alone(model, *ctx, p, 12);
                assert_eq!(c.text(), text, "{name}: {p:?}");
                assert_eq!(c.usage().1, completion, "{name}: {p:?}");
            }
            let drafted = e.stats.snapshot();
            assert!(drafted.drafted > 0, "{name} drafted: {drafted:?}");
            assert!(
                together > 0,
                "{name}: two sequences never drafted in the same step: {drafted:?}"
            );
            assert_eq!(used_blocks(&e), 0, "{name}");
        }
    }

    /// Blocks some sequence still references, over every pool.
    #[cfg(feature = "provider-local-drafters")]
    fn used_blocks(e: &Engine) -> usize {
        e.pools.stats().iter().map(|s| s.used).sum()
    }

    /// With the pool at its minimum a draft takes only the blocks left after
    /// every sequence's own row: it never preempts a sequence or fails one,
    /// and the replies and the preemptions are those of plain decoding.
    #[test]
    #[cfg(feature = "provider-local-drafters")]
    fn a_draft_never_preempts_a_sequence_when_the_pool_is_tight() {
        let gemma = write_tiny_model();
        let assistant = write_tiny_drafter();
        // 3 blocks, the least a 32-position context takes. The first
        // sequence (15 tokens, a reply of 3) ends in two blocks and leaves,
        // and the second (12 tokens, a reply of 12) grows into a second
        // block only after it left: the plain run needs three blocks at
        // most. Beside it the second sequence's draft of four tokens wants
        // that second block while the first still holds it.
        let kv_tokens = Some(48);
        let find = |len: usize, tokens: u32| {
            (0..400)
                .map(|salt| prompt(len, salt))
                .find(|p| alone(&gemma, 32, p, tokens).1 == tokens)
                .expect("a prompt whose reply fills the tokens")
        };
        let requests = [(find(15, 3), 3), (find(12, 12), 12)];
        let run_pair = |e: &mut Engine| {
            let mut clients: Vec<Client> = requests
                .iter()
                .map(|(p, max_tokens)| submit(e, p, *max_tokens, 1024))
                .collect();
            finish(e, &mut clients);
            let replies: Vec<(String, u32)> = clients
                .iter()
                .map(|c| {
                    let failed = c.items.iter().find_map(|i| i.as_ref().err());
                    assert!(failed.is_none(), "a sequence failed: {failed:?}");
                    (c.text(), c.usage().1)
                })
                .collect();
            (replies, e.serving.snapshot().preemptions)
        };
        let mut plain = engine_sized(&gemma, 32, 0.0, None, 2, kv_tokens);
        let (plain_replies, plain_preemptions) = run_pair(&mut plain);

        let mut spec = engine_sized(&gemma, 32, 0.0, None, 2, kv_tokens);
        let content = gguf::Content::open(&assistant.path).unwrap();
        spec.set_drafter(
            Drafter::open(
                &content,
                &spec.model,
                32,
                &crate::provider::local::DraftVocab::Prefix,
            )
            .unwrap(),
        );
        spec.draft_tokens = 4;
        spec.force_speculation();
        let (spec_replies, spec_preemptions) = run_pair(&mut spec);

        assert_eq!(spec_replies, plain_replies);
        assert_eq!(spec_preemptions, plain_preemptions);
        assert_eq!(plain_preemptions, 0, "the plain run fits the pool");
        assert!(spec.stats.snapshot().drafted > 0);
        assert_eq!(used_blocks(&spec), 0);
    }

    /// An observing drafter keeps a cache per state slot, and a prompt takes
    /// the slot whose cache shares its prefix: the second turn of each of
    /// two concurrent conversations resumes from its own first turn.
    #[test]
    #[cfg(feature = "provider-local-drafters")]
    fn an_observing_drafter_keeps_one_cache_per_conversation() {
        let model = write_qwen35(&TinyQwen35 {
            meta: vec![("context_length".into(), gguf::Value::U32(96))],
            ..TinyQwen35::default()
        });
        let mut e = engine_in_trunk(&model, 96, 0.0, None, 3, 2);
        assert_eq!(e.drafters.len(), 2, "one drafter per state slot");
        // A conversation: 40 tokens whose first message ends at 19 (the
        // snapshot sits at the block boundary 16), then, as a second turn,
        // the first 35 tokens and a new message.
        let turn = |salt: usize| {
            let mut first = prompt(40, salt);
            first[19] = 3;
            let mut second = first[..35].to_vec();
            second.extend([14, 15, 13, 12, 11]);
            (first, second)
        };
        let ((a1, a2), (b1, b2)) = (turn(0), turn(1));
        let mut first = [submit(&mut e, &a1, 6, 1024), submit(&mut e, &b1, 6, 1024)];
        e.turn();
        let slots: Vec<usize> = e.running.iter().filter_map(|s| s.slot).collect();
        assert_eq!(slots.len(), 2, "both conversations run");
        finish(&mut e, &mut first);
        for c in &first {
            let usage = c.metadata.take().prompt_cache_usage.unwrap();
            assert_eq!(usage.read_tokens, 0, "a first turn reads nothing");
        }
        // The conversation whose slot was not freed last comes back first:
        // taking the slot free last would give it another one's cache.
        let last_free = e.free_slots.last().copied();
        let mut turns = [(&a2, slots[0]), (&b2, slots[1])];
        if Some(slots[0]) == last_free {
            turns.reverse();
        }
        let mut second: Vec<Client> = turns
            .iter()
            .map(|(p, _)| submit(&mut e, p, 6, 1024))
            .collect();
        finish(&mut e, &mut second);
        for (c, (p, slot)) in second.iter().zip(turns) {
            let usage = c.metadata.take().prompt_cache_usage.unwrap();
            assert!(usage.read_tokens > 0, "a second turn resumed: {usage:?}");
            assert!(
                e.drafter_ids[slot].starts_with(&p[..35]),
                "the conversation went back to its own slot {slot}"
            );
            assert_eq!(c.text(), alone(&model, 96, p, 6).0);
        }
    }
}
