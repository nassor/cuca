//! The generic transformer forward pass on a GPU through burn (CubeCL),
//! loaded from the same GGUF file as the CPU engine.
//!
//! [`GpuTransformer`] mirrors [`cpu::Transformer`](super::cpu::Transformer)
//! operation for operation: the same hyperparameters ([`Hparams`]) and
//! per-layer tensor layouts ([`LayerLayout`]), the same RoPE tables
//! ([`build_rope_tables`]), masks ([`attention_mask`]), prefill chunking,
//! K/V sharing and MoE routing ([`mk::route`]). Every architecture of the
//! [`arch`](super::arch) table runs through it: separate or fused
//! `attn_qkv`, Q/K/V/O biases, QK-norm, post-norms, sliding windows,
//! adjacent-pair (`NORM`) and half-split (`NEOX`) RoPE with partial rotary
//! dimensions and NoPE layers, a score scale,
//! dense gated FFNs (fused or separate gate/up, SiLU or GELU) and top-k
//! mixtures of experts, embedding / residual / logit scales, a final logit
//! soft-cap, tied or separate output head, and the Gemma 4 extras (shared
//! K/V layers, per-layer embeddings, weightless value norm, per-layer output
//! scale, and the mixture of experts with a dense FFN beside the routed
//! experts, [`GpuDual`], whose full-attention layers read their keys as
//! their values). GELU is the tanh approximation, as in candle. A Gemma 4
//! layer's per-layer input gate `gelu(inp_gate . x) * ple` is one launch
//! ([`fused::GroupedMode::Mul`]).
//!
//! # Weights
//!
//! - Q4_0, Q4_1, Q8_0, IQ4_NL, MXFP4, the K-quants (Q2_K to Q6_K, Q8_K), the
//!   I-quants (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS),
//!   TQ1_0, TQ2_0 and NVFP4 matmul weights are repacked once at load into the
//!   `u32` words of the dense kernels of [`mk`] ([`mk::DenseLayout`]: the
//!   legacy formats as block values then f16 scales, and minimums for Q4_1;
//!   the block formats as the file's own blocks padded to whole words, in
//!   word-major order; all in block-major order so that the threads of a
//!   launch, one per output row, read consecutive blocks) and stay quantized
//!   on the device, one copy per weight, at the file's bits per weight (the
//!   word padding adds at most 3 bytes per 256-value block). Up to
//!   [`GEMV_ROWS`] input rows (decode, batched decode, verification) the
//!   matrix-vector kernel of [`mk::dense_gemv`] dots the blocks with the
//!   input in f32 (each block read once for up to `GEMV_TOKENS` (4) rows);
//!   more rows (prefill) multiply on the device's matrix cores ([`mk::mma`]:
//!   the blocks decoded into shared-memory tiles, f16 operands, f32 sums)
//!   when the kernel decodes the format ([`mk::mma::supports`]: Q4_0, Q4_1,
//!   Q5_0, Q5_1, Q8_0, IQ4_NL, MXFP4, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K and
//!   IQ4_XS), else dequantize slices of the weight to f32
//!   ([`mk::dense_dequant`]) for burn's float matmul. burn's
//!   own quantized matmul is not used by any weight (see [`linear`]). The
//!   lookup tables of the I-quants are one device tensor per reader
//!   ([`mk::tables_tensor`]) shared by every weight and expert bank of the
//!   load.
//! - F32, F16 and BF16 matmul weights are dequantized on the host row by row
//!   ([`dequant_row`]) and uploaded as f32 for burn's float matmul, exactly.
//!   They cost 4 bytes per element on the device whatever their size in the
//!   file (an F16 or BF16 weight doubles). A MoE router and the small float
//!   projections of `qwen4exp` (the indexer's and the n-gram term's) are the
//!   same f32 values in the dense kernels' layout ([`mk::DenseLayout::f32`]),
//!   so a decode step multiplies them with the matrix-vector kernel; a
//!   router carries its layer's shared-expert gate vector as one more row.
//! - Projections of one input are stacked into one device weight at load,
//!   the rows of one after the other's: a split attention's `q`, `k`, `v`
//!   and `attn_gate` ([`QkvWeights::Stacked`], the `[q | k | v]` biases as
//!   one row), a latent-attention layer's `q_a` and `kv_a`
//!   ([`MlaWeights::qkv_a`]), a compressed-attention layer's projections of
//!   its normed input (`deepseek41`), a delta-net layer's `[q | k | v | z |
//!   beta | alpha]` ([`DeltaWeights::input`]) and a shared expert's gate and
//!   up. A decode step runs one matrix-vector launch for them and splits the
//!   output columns with views. A dense FFN's gate and up rows (two tensors, or Phi 3's merged
//!   `ffn_up`) are interleaved instead, gate row `i` at row `2 i` and up row
//!   `i` at `2 i + 1` ([`GateUp::Interleaved`]): up to [`GEMV_ROWS`] rows
//!   take one launch for both products and `act(gate) * up`
//!   ([`fused::glu_gemv`]), whose threads read one run of rows each, as the
//!   dense kernel's do. Tensors of different dtypes stack too, a part per
//!   dtype, where the product of up to four parts is one launch
//!   ([`mk::dense_gemv_parts`]): a llama.cpp K-quant mix's `[q | k | v]`
//!   with a Q6_K `v`, a delta-net layer's `[q | k | v | z]` and `[beta |
//!   alpha]` (f32 words for a float one).
//! - Q8_1 and I8, the dtypes the kernels do not read, are
//!   dequantized on the host row by row and requantized to Q8_0
//!   ([`quantize_q8_0`]), then packed like a native Q8_0 weight, so they cost
//!   about 1.06 bytes per element on the device instead of 4. The price is a
//!   rounding error: each element moves by at most half a Q8_0 step, that
//!   is `block_max / 254` (plus the f16 rounding of the scale, below 0.1% of
//!   the block maximum); logits differ from a host-dequantized reference by
//!   more than float rounding. (Q5_0 and Q5_1 are native, 6 bits per value
//!   with the word padding.)
//! - Norm vectors, biases and scalars are f32 whatever their stored dtype.
//!
//! # Memory
//!
//! - Device memory holds the matmul weights as above. The token embedding is
//!   uploaded only when it doubles as the LM head (no `output.weight`), once,
//!   as the head weight. A weight over 256 MiB on the device is split into row
//!   chunks (a large tied head becomes several `[rows_i, n_embd]` weights);
//!   [`linear`] multiplies by each chunk and concatenates the outputs, which
//!   is exact, so no single weight buffer exceeds [`MAX_WEIGHT_CHUNK_BYTES`]
//!   (and no buffer at all exceeds [`MAX_PART_BYTES`]).
//! - Embedding lookups never touch the device copy: the host reads each
//!   token's row of `token_embd` (and, for Gemma 4, of `per_layer_token_embd`)
//!   from the GGUF file ([`RowTable`]) and uploads the dequantized rows. The
//!   per-layer table is never uploaded.
//! - Resident experts (the default) are read, converted to the MoE kernels'
//!   words ([`mk`], not burn's quantized layout) and uploaded as one pool per
//!   layer, expert `e` in slot `e`: the host buffer is one layer's pool and the
//!   device memory is the file's bytes (plus the word padding of the block
//!   formats) for every format the kernels read.
//!   `ExpertPlacement::Tiered` reads no expert at load: see "Tiered experts"
//!   below.
//! - The K/V cache lives on the device as a paged cache (see the
//!   [`paged`](super::paged) module docs): per K/V-owning layer one pool of
//!   `k` and `v` tensors `[n_blocks, n_kv_head, 16, head_dim]` (f32, zeroed
//!   once at load, `n_blocks` from [`KvLayout::sized`] for the load's
//!   [`Sizing`]), and each sequence's block tables, one per group of layers
//!   with one window, map a position to its block and row. A pass writes
//!   its rows block by block with `slice_assign` into the pool, after taking
//!   the layer's tensors out of the cache so the write is in place, and
//!   attention views are dropped before the next write, so no write copies a
//!   pool. When every sequence of a pass has at most
//!   [`MAX_VERIFY_ROWS`](super::cpu::MAX_VERIFY_ROWS) rows (a decode step,
//!   batched or not, or a verification call), a layer writes their key and
//!   value rows in the launch that also adds the Q/K/V biases, norms
//!   (per head, or over the whole projection for `olmo2`/`olmoe`) and
//!   rotates their query and key heads, norms the value heads (Gemma 4) and
//!   scales the queries (Llama 4 scaling) ([`paged_kernel::attn_prep`],
//!   [`Weights::prep_qkv`]), in place as well, whether its projections are
//!   stacked, fused in the file or separate weights of different dtypes; a
//!   layer that writes no K/V (a shared-K/V layer, a drafter's) readies its
//!   query heads the same way for any rows ([`paged_kernel::query_prep`]).
//!   Such rows (a decode step, a verification call, every drafter layer)
//!   read the blocks in place with the CubeCL kernel of [`paged_kernel`] (an
//!   online softmax over the visible keys), each row as a decode step at its
//!   position would, and a step whose sequences are all single rows does it
//!   for all of them in one launch per layer; more rows (prefill) gather the
//!   visible blocks of the table into one contiguous view and run burn's
//!   matmul attention with the mask.
//!   The engine owns the allocation of blocks and the tables; this module
//!   only checks that every block a pass touches is present.
//! - A hybrid model keeps one recurrent state per sequence slot
//!   (`Sizing::max_sequences` of them): per delta-net layer a conv history
//!   and the delta-rule matrix (and, for `qwen4exp`, the n-gram layer's
//!   `history() x S * D` convolution rows), immutable device tensors, so
//!   [`GpuTransformer::snapshot`] and [`GpuTransformer::restore`] only move
//!   handles. After a verification call a slot also keeps its verify record
//!   ([`VerifyRecord`]) until its next call: handles to the state before the
//!   call and to the call's projected rows, `4 * (conv_dim + value_dim + 2 *
//!   n_v_heads)` bytes per row per delta-net layer (49 KB for Qwen4-35B-A3B,
//!   25 MB over its 30 delta-net layers at 17 rows), and the n-gram rows of
//!   the call.
//! - A block-sparse attention layer (`qwen4exp`, see [`gated`]) keeps beside
//!   its K/V pool two index pools `[blocks * 16, dim]` (raw and pooled
//!   indexer keys) in the blocks of its index group. Its model's K/V
//!   transfer, layer stages and `gpu_layers` splits run on the CPU only.
//! - RoPE cos/sin tables for `context_length` positions, one pair per distinct
//!   rotary embedding, live on the device.
//! - During load the host holds the read buffer of the whole tensor (its file
//!   size), the converted copy of one chunk (f32, Q8_0 or the kernels' words, at most 1 GiB of
//!   device bytes) and the repacked copy of that chunk; per forward pass it
//!   holds the embedding rows, the attention masks and, per MoE layer, the
//!   router logits (`tokens * n_expert` f32).
//! - Dropping a [`GpuTransformer`] or [`GpuDrafter`] waits for the device
//!   and returns the freed pages to the driver (`Device::memory_cleanup`);
//!   burn otherwise keeps freed pages in its pools, which starves a model
//!   loaded later in the same process.
//! - On ROCm and CUDA every 32nd pass first empties the runtime's cache of
//!   launch info buffers, which lives among the tensors and slows every
//!   allocation as it fills (see [`LaunchInfo`]).
//!
//! # Batched steps
//!
//! [`GpuTransformer::forward_batch`] runs the rows of several sequences in
//! one pass. Everything dense (embeddings, projections, norms, FFN or MoE,
//! the LM head over the rows the sequences want) sees the concatenated rows,
//! so each weight is read once per step; RoPE positions, K/V block writes,
//! sliding windows and attention are per sequence, and a delta-net layer
//! runs its convolution and recurrence per sequence over its row range from
//! the sequence's own slot. A sequence's rows equal what a pass over that
//! sequence alone computes up to float rounding (the matmul kernels differ
//! by row count).
//!
//! # Residual stream
//!
//! A plain layer (one without gated residual sites or hyper-connection
//! streams) adds a sub-block's output to the residual stream and norms the
//! result for the next sub-block in one launch ([`nk::add_norm`]): the
//! output projection's bias, the post-norm and the residual scale of the
//! branch, the layer's output scale, then the pre-FFN norm or, after the
//! FFN, the next layer's pre-attention norm when that layer runs on this
//! device ([`Weights::attn_tail`], [`Weights::ffn_tail`]). A layer whose
//! input no earlier launch normed (the first of a load) norms it with the
//! same kernel ([`Weights::attn_input`]), so a stream normed either way is
//! the same bits, and a row's result does not depend on the batch.
//!
//! # MoE
//!
//! A MoE layer is the router's matrix-vector product, then the kernels of
//! [`mk`]: softmax and top-`n_used` of the logits on the device, `act(gate .
//! x) * (up . x)` for every (token, expert) pair, and, for a resident bank,
//! the routing-weighted down projections summed over each token's experts in
//! expert order, plus the shared expert's down projection times its sigmoid
//! gate, in one launch ([`fused::moe_down_sum`]); a tiered bank writes the
//! down projections into a scratch that a last kernel sums. A resident
//! pass of more than [`GEMV_ROWS`] rows whose expert formats the
//! matrix-core kernels decode groups its pairs by expert instead and runs
//! each expert's gate/up and down products for its pairs on the matrix
//! cores ([`mk::mma::experts`]), reading an expert's weights once per tile of
//! its pairs, and multiplies the shared expert apart ([`linear`]). The kernels
//! read the weights from the layer's pool, a `u32` tensor of expert slots,
//! indexed by the router's own output, so a resident layer needs no host
//! readback and a whole token of resident MoE layers queues without a wait.
//! Routing weights are applied inside the kernel. A decode step's shared
//! expert is one launch for its stacked gate and up projections and their
//! activation ([`fused::grouped_gemv`]) besides the down projection above.
//!
//! The kernels exist because burn's quantized matmuls cannot gather a
//! data-dependent subset of experts (`q_select` dequantizes) and because a
//! per-expert matmul triple is host-bound by the per-operation launch cost.
//! The dense weights use the same layout and dot-row arithmetic through
//! [`mk::dense_gemv`].
//!
//! # Tiered experts
//!
//! With `ExpertPlacement::Tiered` everything above stays resident except the
//! experts, which stay in the GGUF file and reach the device on demand (the
//! tiers, the heat and the eviction policy are described in the
//! [`tier`](super::tier) module docs). Placement only decides speed: an
//! expert's words are built by the same conversion ([`mk::pack_expert`]) as a
//! resident one, and the kernels' result does not depend on how a pass groups
//! its experts, so tiered placements agree bit for bit. A resident load never
//! reads the router output back and a tiered one does at every layer, which
//! splits burn's fused elementwise kernels at other places: they agree to
//! float rounding.
//!
//! - Device tier: per MoE layer a pool of `device_slots` slots
//!   ([`GpuExpertBank::Tiered`]), with `device_slots = min(n_expert,
//!   device_bytes / per_expert)` where `per_expert` is the size of one
//!   expert of every MoE layer in the kernels' layout (the file's bytes for
//!   every format the kernels read). A budget below `n_used` experts per layer fails
//!   the load with `CucaError::Config` naming the minimum. The pool is
//!   allocated at load.
//! - RAM tier (`ram_bytes > 0`): the packed host copies of experts
//!   ([`PackedExpert`]: the words of one expert, shared with the uploads). They
//!   are converted on the loader threads, never on the engine thread.
//!   `ram_bytes == 0` disables the tier.
//! - Disk: a pool of loader threads reads the three matrices of a missing
//!   expert with positional reads and converts them.
//!
//! Per MoE layer pass the kernels' routing is read back (ids and weights, a
//! few hundred floats; the one host wait of a tiered layer) and gives the
//! ascending experts to compute. The device hits are counted first; the
//! experts missing on the device walk through the lower tiers in the same
//! ascending order (reads in flight count against the RAM slots). Experts are
//! computed in groups of at most `device_slots`: the pool's hits first, then
//! misses written into a free slot or the slot of the table's victim (the
//! resident expert outside the group with the lowest `(heat, last use)`) by
//! a one-slot kernel on the engine thread (burn's device streams are per
//! thread). A single-token pass is one group. Every group writes its
//! (token, expert) results into one scratch that the last kernel sums in
//! expert order.
//!
//! A warm start (`ExpertTiers::warm_from`) writes the hottest experts of
//! each layer's device tier at load and waits for the device after every
//! layer, so at most one layer's uploads are queued at a time.
//!
//! # Host experts
//!
//! With `ExpertPlacement::Host` the experts of the hosted MoE layers are read
//! into RAM at load ([`cpu::HostExperts`](super::cpu::HostExperts), the CPU
//! engine's resident experts) and [`GpuExpertBank::Host`] runs them: the
//! router and [`mk::route`] run on the device, one readback brings the layer's
//! normed rows and the routing to the host, the CPU computes every selected
//! expert over its own tokens and sums them in ascending expert order, and one
//! upload returns `[t, n_embd]`. Resident layers beyond `layers` keep their
//! experts on the device.
//!
//! # Latent attention
//!
//! A `mistral4` layer ([`Weights::mla`]) caches one `[latent | rotary key]`
//! row per position in a pool `[blocks, 1, 16, kv_lora + rot]` with no value
//! pool. One product computes `[q_a | kv_a]`; one launch norms the `q_a`
//! rows and writes each new position's cached row (latent normed, key
//! rotated) into its pool row ([`mla_kernel::mla_prep`], a row tensor for
//! the block writes of a prefill); after the `q_b` product one launch
//! absorbs `k_b` into each query head and rotates its rotary part
//! ([`mla_kernel::mla_query`]); the paged decode kernel (key width 320,
//! value width 256, the pool passed as both) or the gather path attends;
//! and one launch applies each head's `v_b` to its attended latent
//! ([`mla_kernel::mla_out`]). The EAGLE drafter's layers run the same code
//! ([`GpuEagle`], see [`eagle`]).
//!
//! # Layer offload
//!
//! [`GpuTransformer::load_range`] loads the layers `first..end` of a model
//! ([`StagePart`]): the first layers embed, the last hold the final norm and the
//! head, and [`GpuTransformer::forward_stage`] takes the previous stage's
//! [`Carry`] (the residual stream and the rows of the K/V sources it holds,
//! [`MirrorRows`](super::split::MirrorRows)) and returns the next one, or the
//! logits from the last; see [`split`](super::split).
//!
//! # Speculative drafting
//!
//! [`GpuTransformer::forward_ext`] returns the final-norm hidden rows next to
//! the logits, and [`GpuDrafter`] drafts tokens from a Gemma 4
//! multi-token-prediction drafter as the CPU `mtp::Drafter` does: the
//! drafter's layers attend to the target's K/V cache, which they reach through
//! clones of its tensor handles taken for the length of one `draft` call (a
//! handle held across a target forward would turn its in-place cache writes
//! into whole-cache copies). A step's input row (the drafted token's
//! embedding, dequantized on the device from a tied LM head) and the hidden
//! row it hands to the next step stay on the device, and its logits come
//! from the drafter's own head ([`draft_rows`]: every row, or a
//! `draft_vocab` list's), so a step reads back those logits only.
//!
//! The in-trunk head of a Qwen 3.5 file (`qwen35`, `qwen35moe`) or a
//! gated-residual model (`qwen4exp`) runs here too ([`GpuNextnHead`], see
//! [`head`]): it reads the final-norm rows, or for `qwen4exp`
//! [`Hidden::Residual`], the stream entering the head site, for every row of
//! a call; it keeps a cache of its own, and a hybrid model rolls a rejected
//! draft back through the verify record of the call
//! ([`GpuTransformer::rewind`]), so [`GpuTransformer::rollback_rows`] is
//! [`MAX_VERIFY_ROWS`](super::cpu::MAX_VERIFY_ROWS) as on the CPU. So do
//! the DFlash block drafters, plain and DFlash 2 ([`GpuDflash`], see
//! [`dflash`]), from [`Hidden::Layers`], and the EAGLE drafter of a
//! `mistral4` model ([`GpuEagle`]), from the final-norm rows. The DSpine
//! and DSpark block drafters run on the CPU only.
//!
//! The GPU does not keep every batched pass bit-equal to single-token steps
//! (`exact` is ignored). The rows of a verification call (up to
//! `MAX_VERIFY_ROWS` of one sequence) take the decode step's kernels where
//! they shape the result most: the matrix-vector products, the norms and
//! residual adds, the gated sites, the recurrence, the experts, the K/V
//! writes and the attention compute each row as its decode step would.
//! Burn operations whose reduction follows the call's shape remain (the
//! n-gram term's norms, a sparse layer's pooled keys and selected
//! attention), so a speculative greedy run can still differ from plain
//! greedy where two logits are within float rounding.
//!
//! # Tensor parallelism
//!
//! [`GpuTransformer::load_placed`] takes `shards`, the devices after its
//! `device`: one model split across `world = 1 + shards.len()` devices, each
//! layer's attention and FFN sliced across them with two all-reduces per
//! layer. A device may repeat (`vulkan:0+vulkan:0`: two shards on one GPU are
//! still split and reduced, which tests the path without a second GPU but
//! saves nothing). The split itself (which heads, rows and columns a shard
//! owns, the rules a model must meet, the all-reduce) is described in
//! [`tp`]; the rules are checked before any weight is read and fail with
//! `CucaError::Config("tensor parallelism: <rule> (<numbers>)")`. Hybrid
//! (delta-net) models, latent attention, a drafter and tiered or host experts
//! are not supported with shards. What this module does for it:
//!
//! - Weights per shard: one [`Weights`] per device, built with the
//!   shard's own hyperparameters (its head counts) from sliced reads
//!   ([`WeightReader::matrix_cut`]: a shard reads only its rows from the
//!   file and copies its columns' bytes out of whole rows; a column cut that
//!   splits a block of the file's dtype (a 256-value super-block of a
//!   K-quant or I-quant `ffn_down`; cuts on block bounds are byte copies)
//!   is cut from the dequantized rows and held as Q8_0). Only shard 0 holds
//!   the LM head and the final norm; norms, per-head Q/K norms, the router,
//!   the shared expert's gate, the per-layer-embedding weights, the layer
//!   output scales and the RoPE tables are replicated, and so is the
//!   `attn_output` bias, added once after the reduction. Q/K/V biases are
//!   cut with their rows.
//! - Experts: every shard holds every expert, each cut to `ff / world`
//!   units (gate and up rows, down columns, before [`mk::pack_expert`]
//!   converts them), and the shared expert is cut the same way. The router
//!   is replicated, so the kernels keep indexing experts by id, and the
//!   weighted sum over experts is linear in the down projection, so the
//!   shards' partial outputs add up exactly.
//! - K/V pools: one set per shard with the shard's own KV heads and the
//!   same blocks and block tables ([`GpuTransformer::kv_pool_bytes`] sums
//!   them: a KV head that is replicated, because the model has fewer KV
//!   heads than shards, is stored on every shard that serves it).
//! - A layer: every shard runs [`Weights::mixer`] (the projections of its
//!   heads over the normed input, RoPE, K/V writes, paged attention and the
//!   output projection's matmul, no bias), the partial `[t, n_embd]`
//!   outputs are summed ([`tp::Collective::all_reduce_sum`]), every shard
//!   runs [`Weights::attn_tail`] (bias, post-norm, residual add, pre-FFN
//!   norm) and [`Weights::ffn_half`] (its slice of the FFN or MoE), a second
//!   reduction, and [`Weights::ffn_tail`] (post-norm, residual add, the
//!   per-layer-embedding block, the output scale, the next layer's
//!   pre-norm). On one device [`Weights::layer`] runs the same functions in
//!   the same order and nothing is reduced. The residual stream is
//!   replicated: the embedding rows go to every shard, and the final norm
//!   and the LM head run on shard 0's copy.
//! - The sum is host-staged (every part read back, added in f32 in shard
//!   order, uploaded to every device) except for distinct CUDA devices on
//!   Linux, which use NCCL through burn's `all_reduce`. Two sharded loads
//!   agree bit for bit on the host path; a sharded and a single-device run
//!   agree to float rounding (the reduction order differs). The host path
//!   costs two device-to-host round trips per layer: it is for correctness
//!   and for GPUs without a collective, not for speed.
//! - Memory: each device holds about `1 / world` of the attention,
//!   FFN and expert weights plus the replicated tensors (and shard 0 the
//!   LM head), its own K/V pools and, during a forward pass, the whole
//!   `[t, n_embd]` residual stream. The host reads each shard's tensors in
//!   turn with the buffer of one whole tensor (a row cut reads only its
//!   rows), so the load's host footprint does not grow with `world`.
//!
//! # Why burn's quantized matmul is not used
//!
//! On burn 0.22 a quantized weight on the right of a matmul loses the Vulkan
//! device in some autotune candidates, a single-row product with the weight
//! on the left returns wrong values, the `vecmat` autotune entry is shared
//! by every shape of a power-of-two bucket (a candidate tuned for one shape
//! fails to launch for another), and the autotune key holds the shapes, the
//! element types and the strides but not the quantization scheme, so a
//! candidate tuned for a Q8_0 weight is replayed on a Q4_0 one. The own kernels
//! ([`mk::dense_gemv`], [`mk::mma`], [`mk::dense_dequant`]) have none of
//! these limits.
//! Only the f32 weights (the float dtypes) go through burn's matmul, and
//! they follow the workarounds of [`linear`].

#[cfg(not(target_endian = "little"))]
compile_error!(
    "provider-local-gpu copies GGUF little-endian f16 scales into burn's native-endian layout"
);

#[cfg(feature = "provider-local-drafters")]
use super::mtp::DraftPick;
use std::collections::HashMap;
use std::f64::consts::FRAC_1_SQRT_2;
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::provider::local::gguf::{self, GgufType};
use burn::tensor::{
    AllocationProperty, Bytes, DType, Device, Int, Shape, Tensor, TensorData, activation,
};
use burn_cubecl::{ops::numeric::empty_device_contiguous_dtype, tensor::CubeTensor};
use candle_core::quantized::GgmlDType;

use super::arch::Act;
#[cfg(any(
    feature = "provider-local-drafters",
    all(
        feature = "provider-local-distributed",
        feature = "provider-local-qwen4"
    )
))]
use super::arch::Arch;
use super::cpu::{CpuExpert, Forward, Hidden, HostExperts, open_expert_store};
use super::csa::Gating;
use super::delta_kernel;
use super::engram::{self, RowSource};
use super::greedy_kernel;
use super::layout::{Ffn, LayerLayout, Qkv, ffn_norm_part, name, tensor_info};
use super::mla_kernel;
use super::moe::Routing;
use super::moe_kernel::{self as mk, MoeCall, SlotLayout, fused};
use super::norm_kernel as nk;
#[cfg(test)]
use super::paged::Solo;
use super::paged::{BLOCK_SIZE, BlockTable, KvLayout, NO_BLOCK, Sizing};
use super::paged_kernel::{self, PagedCall};
use super::params::{DeltaSpec, Hparams, LayerSpec, MlaSpec, MoeSpec};
use super::quant::{RowTable, dequant_row};
use super::rope::{RopeKind, RopeSpec};
use super::split::{Carry, LayerRange, MirrorRows, Part as StagePart, StageOut, passes};
use super::tier::{
    BuildFn, ExpertSlice, ExpertStore, LayerExperts, SlotTable, TierShared, add, sub, tier_slots,
};
use super::tp::{self, Collective, Cut, Tp};
#[cfg(feature = "provider-local-distributed")]
use super::transfer::{DeltaRows, MISMATCH, PoolRows, entries, group_rows};
use super::{Batch, Want, attention_mask, build_rope_tables, check_context, err, read_hparams};
use crate::error::CucaError;
#[cfg(feature = "provider-local-drafters")]
use crate::provider::local::DraftVocab;
use crate::provider::local::{
    EngramCache, ExpertHeat, ExpertPlacement, ExpertTiers, GpuInfo, LocalDevice, device_unavailable,
};

#[cfg(feature = "provider-local-drafters")]
mod dflash;
#[cfg(feature = "provider-local-drafters")]
mod draft_rows;
#[cfg(feature = "provider-local-drafters")]
mod eagle;
#[cfg(feature = "provider-local-qwen4")]
mod gated;
#[cfg(feature = "provider-local-drafters")]
mod head;
#[cfg(feature = "provider-local-deepseek41")]
mod hyper;
mod merged;

#[cfg(feature = "provider-local-drafters")]
pub(crate) use dflash::GpuDflash;
#[cfg(feature = "provider-local-drafters")]
use draft_rows::{DraftScorer, DraftState};
#[cfg(feature = "provider-local-drafters")]
pub(crate) use eagle::GpuEagle;
#[cfg(feature = "provider-local-drafters")]
pub(crate) use head::GpuNextnHead;

/// The burn device for `device`, opened now so that a missing adapter or
/// driver is an error here rather than a panic at the first tensor. Logs at
/// info level which adapter it resolved to ([`log_adapter`]).
pub(super) fn open_device(device: LocalDevice) -> Result<Device, CucaError> {
    let opened: Device = match device {
        #[cfg(feature = "provider-local-vulkan")]
        LocalDevice::Vulkan(adapter) => open_wgpu(
            device,
            adapter,
            burn::tensor::wgpu::WgpuBackend::Vulkan,
            Device::vulkan,
        ),
        #[cfg(feature = "provider-local-metal")]
        LocalDevice::Metal(adapter) => open_wgpu(
            device,
            adapter,
            burn::tensor::wgpu::WgpuBackend::Metal,
            Device::metal,
        ),
        #[cfg(feature = "provider-local-cuda")]
        LocalDevice::Cuda(index) => {
            require_index(device, burn::tensor::DeviceType::Cuda, index)?;
            Ok(Device::cuda(index))
        }
        #[cfg(feature = "provider-local-rocm")]
        LocalDevice::Rocm(index) => {
            require_index(device, burn::tensor::DeviceType::Rocm, index)?;
            Ok(Device::rocm(index))
        }
        other => Err(device_unavailable(other).unwrap_or_else(|| {
            CucaError::Config(format!("device {other:?} does not run the GPU engine"))
        })),
    }?;
    log_adapter(device, &opened);
    Ok(opened)
}

/// What the backend reports of the adapter behind `device`: the name the
/// driver gives it (the wgpu adapter's name, the CUDA or HIP device's), and
/// whether no card stands behind it (a CPU adapter or software rasterizer).
/// The graphics APIs report an adapter's type to wgpu only, which CubeCL does
/// not hand on: [`GpuInfo::selection`] knows it from the configured
/// [`GpuAdapter`](crate::provider::local::GpuAdapter) where the index names one.
fn adapter_of(device: &Device) -> super::Adapter {
    match device.identity() {
        Some(identity) => super::Adapter {
            name: identity.name,
            software: identity.physical.is_none(),
        },
        None => super::Adapter {
            name: String::new(),
            software: false,
        },
    }
}

/// Log at info level the adapter `opened` is for `device`: the backend, the
/// adapter's name and what the device's index selected (`vulkan:0 = discrete
/// #0: AMD Radeon AI PRO R9700`). A load that fails after the device opened
/// (most often out of memory) still says which adapter it was on.
fn log_adapter(device: LocalDevice, opened: &Device) {
    let adapter = adapter_of(opened);
    let info = GpuInfo {
        device,
        name: adapter.name,
        software: adapter.software,
    };
    tracing::info!(
        backend = info.backend(),
        device = %info.device,
        selection = %info.selection(),
        adapter = %info.name,
        "gpu adapter: {info}"
    );
}

/// Initialize a wgpu-backed device. A second model on the same adapter finds
/// its runtime registered already and shares it through the lazy
/// constructor `shared`.
#[cfg(any(feature = "provider-local-vulkan", feature = "provider-local-metal"))]
fn open_wgpu(
    device: LocalDevice,
    adapter: crate::provider::local::GpuAdapter,
    api: burn::tensor::wgpu::WgpuBackend,
    shared: fn(burn::tensor::DeviceKind) -> Device,
) -> Result<Device, CucaError> {
    use burn::tensor::DeviceKind;
    use burn::tensor::wgpu::WgpuInitError;

    use crate::provider::local::GpuAdapter;

    let kind = || match adapter {
        GpuAdapter::Default => DeviceKind::DefaultDevice,
        GpuAdapter::Discrete(n) => DeviceKind::DiscreteGpu(n),
        GpuAdapter::Integrated(n) => DeviceKind::IntegratedGpu(n),
    };
    match Device::wgpu_options()
        .device_kind(kind())
        .graphics_api(api)
        .init()
    {
        Ok(opened) => Ok(opened),
        Err(WgpuInitError::Registration { .. }) => Ok(shared(kind())),
        Err(e) => Err(err(format!("device {device:?}: {e}"))),
    }
}

/// Fail unless the backend reports a device at `index`.
#[cfg(any(feature = "provider-local-cuda", feature = "provider-local-rocm"))]
fn require_index(
    device: LocalDevice,
    kind: burn::tensor::DeviceType,
    index: usize,
) -> Result<(), CucaError> {
    let found = Device::enumerate(kind).into_vec().len();
    if index >= found {
        let hint = if cfg!(feature = "provider-local-rocm") && device == LocalDevice::Rocm(index) {
            "; ROCm loads amdhip64 and hiprtc at run time (ROCM_PATH or HIP_PATH, and the HIP bin directory on PATH on Windows) and needs the device libraries (HIP_DEVICE_LIB_PATH, the directory with ocml.bc)"
        } else {
            ""
        };
        return Err(err(format!(
            "device {device:?}: {found} such device(s) found (missing driver or GPU?){hint}"
        )));
    }
    Ok(())
}

/// Largest device buffer one part of a weight may occupy. wgpu bounds one
/// storage buffer by `min(max_storage_buffer_binding_size, max_buffer_size)`
/// of the adapter, which burn does not expose, so a conservative 1 GiB is
/// assumed everywhere.
const MAX_PART_BYTES: usize = 1 << 30;

/// Device bytes of one row chunk of a dense weight. burn's default memory
/// pool carves its allocations from pages as large as the largest allocation
/// it has served, so one 1 GiB weight chunk makes every page 1 GiB and a
/// nearly full card cannot place the next one. Chunks of 256 MiB keep the
/// pages that size.
const MAX_WEIGHT_CHUNK_BYTES: usize = 256 << 20;

/// A `[rows, cols]` matmul weight on the device as one or more row chunks
/// (one unless the weight would exceed [`MAX_WEIGHT_CHUNK_BYTES`], as a large
/// tied LM head or FFN matrix does); [`linear`] concatenates the chunks' outputs, which is exact.
struct Weight {
    parts: Vec<Part>,
}

/// A weight held in the dense kernels' own layout on the device
/// ([`mk::DenseLayout`]): one `u32` pool, plus the device's lookup tables
/// ([`mk::tables_tensor`]) that the I-quant formats read.
#[derive(Clone)]
struct Packed {
    pool: Tensor<1, Int>,
    /// Boxed so that a `Part::Packed` stays about the size of a `Part::Float`.
    tables: Box<Tensor<1, Int>>,
    layout: mk::DenseLayout,
}

/// One chunk of a [`Weight`].
#[derive(Clone)]
enum Part {
    /// f32, row-major `[rows, cols]` (the float dtypes).
    Float(Tensor<2>),
    /// Quantized blocks in the dense kernels' layout.
    Packed(Packed),
}

impl Part {
    /// Rows of the chunk.
    fn rows(&self) -> usize {
        match self {
            Part::Float(t) => t.dims()[0],
            Part::Packed(p) => p.layout.rows,
        }
    }
}

/// Quantize `values` (a whole number of 32-element blocks) to the GGUF Q8_0
/// layout, appended to `out`: per block an f16 scale `amax / 127` and 32
/// signed bytes. The values are rounded against the f16-rounded scale, so a
/// dequantized element is within half a scale step of the input.
pub(super) fn quantize_q8_0(values: &[f32], out: &mut Vec<u8>) {
    let (blocks, _) = values.as_chunks::<32>();
    for block in blocks {
        let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = half::f16::from_f32(amax / 127.0);
        let step = scale.to_f32();
        let inverse = if step > 0.0 { 1.0 / step } else { 0.0 };
        out.extend_from_slice(&scale.to_bits().to_le_bytes());
        out.extend(
            block
                .iter()
                .map(|v| (v * inverse).round().clamp(-127.0, 127.0) as i8 as u8),
        );
    }
}

/// The `[rows, cols]` weight whose GGUF bytes are `raw`, on the device, with
/// parts of at most [`MAX_WEIGHT_CHUNK_BYTES`]; see [`upload_matrix_with`].
#[cfg(test)]
fn upload_matrix(
    tensor_name: &str,
    dtype: impl Into<GgufType>,
    raw: &[u8],
    rows: usize,
    cols: usize,
    device: &Device,
) -> Result<Weight, CucaError> {
    upload_matrix_with(
        tensor_name,
        dtype,
        raw,
        rows,
        cols,
        device,
        &mk::tables_tensor(device),
        MAX_WEIGHT_CHUNK_BYTES,
    )
}

/// The bytes of the columns `cols` of every row of `raw` (rows `row_len`
/// wide, GGUF dtype `dtype`) appended to `out` as `held` ([`tp::column_dtype`]
/// says which): the sub-slice of every row when `held` is `dtype` and the
/// cut lies on block bounds, else the rows dequantized, cut and quantized to
/// Q8_0.
///
/// # Errors
///
/// [`CucaError::Provider`] for rows that are not whole blocks of `dtype`, a
/// cut past the row, a `held` other than `dtype` or Q8_0, or a Q8_0 cut
/// that is not whole 32-element blocks.
fn append_columns(
    dtype: impl Into<GgufType>,
    raw: &[u8],
    row_len: usize,
    cols: &Range<usize>,
    held: impl Into<GgufType>,
    out: &mut Vec<u8>,
) -> Result<(), CucaError> {
    let (dtype, held) = (dtype.into(), held.into());
    if held == dtype
        && let Some(bytes) = tp::copy_columns(dtype, raw, row_len, cols)
    {
        out.extend_from_slice(&bytes);
        return Ok(());
    }
    let (Some(block), Some(size)) = (dtype.block_size(), dtype.type_size()) else {
        return Err(err(format!("a cut of {}", dtype.name())));
    };
    let row_bytes = row_len / block * size;
    if row_bytes == 0
        || !row_len.is_multiple_of(block)
        || !raw.len().is_multiple_of(row_bytes)
        || cols.end > row_len
        || held != GgufType::Ggml(GgmlDType::Q8_0)
        || !cols.len().is_multiple_of(32)
    {
        return Err(err(format!(
            "{} bytes of {dtype:?} do not hold whole rows of {row_len} cut at columns {cols:?} as {held:?}",
            raw.len()
        )));
    }
    let mut values = vec![0f32; row_len];
    for row in raw.chunks_exact(row_bytes) {
        dequant_row(dtype, row, 1.0, &mut values)?;
        quantize_q8_0(&values[cols.clone()], out);
    }
    Ok(())
}

/// How a `[rows, cols]` weight of GGUF dtype `dtype` reaches the device: the
/// layout it takes there and the row chunks it is split into.
struct PackPlan<'a> {
    tensor_name: &'a str,
    dtype: GgufType,
    rows: usize,
    cols: usize,
    /// Quantized in the kernels' layout; `false` for f32 (the float dtypes).
    quantized: bool,
    /// File bytes per row.
    row_bytes: usize,
    /// Rows of every chunk but the last, which may be shorter.
    chunk: usize,
}

impl<'a> PackPlan<'a> {
    /// Plan the `[rows, cols]` weight `tensor_name` whose file bytes are
    /// `raw_len` long, in chunks of at most `limit` device bytes.
    fn new(
        tensor_name: &'a str,
        dtype: GgufType,
        raw_len: usize,
        rows: usize,
        cols: usize,
        limit: usize,
    ) -> Result<Self, CucaError> {
        let (Some(block), Some(type_size)) = (dtype.block_size(), dtype.type_size()) else {
            return Err(err(format!(
                "tensor `{tensor_name}` has type {}, which this engine cannot run",
                dtype.name()
            )));
        };
        if !cols.is_multiple_of(block) {
            return Err(err(format!(
                "tensor `{tensor_name}`: row length {cols} is not a multiple of the {dtype:?} block size {block}"
            )));
        }
        let row_bytes = cols / block * type_size;
        if raw_len != rows * row_bytes {
            return Err(err(format!(
                "tensor `{tensor_name}`: {raw_len} bytes do not hold a [{rows}, {cols}] {dtype:?} tensor"
            )));
        }
        let quantized = !matches!(
            dtype,
            GgufType::Ggml(GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16)
        );
        let device_row_bytes = if quantized {
            mk::DenseLayout::new(dtype, 1, cols)
                .map_err(|e| err(format!("tensor `{tensor_name}`: {e}")))?
                .bytes()
        } else {
            cols * 4
        };
        let chunk = (limit / device_row_bytes.max(1)).clamp(1, rows.max(1));
        Ok(Self {
            tensor_name,
            dtype,
            rows,
            cols,
            quantized,
            row_bytes,
            chunk,
        })
    }

    /// The row ranges of the chunks.
    fn chunks(&self) -> impl Iterator<Item = Range<usize>> + use<> {
        let (rows, chunk) = (self.rows, self.chunk);
        (0..rows)
            .step_by(chunk)
            .map(move |start| start..(start + chunk).min(rows))
    }

    /// Convert the rows `rows` of the weight, whose file bytes are `raw`, and
    /// upload them as one part.
    fn upload(
        &self,
        raw: &[u8],
        rows: Range<usize>,
        device: &Device,
        tables: &Tensor<1, Int>,
    ) -> Result<Part, CucaError> {
        let context = |e: CucaError| err(format!("tensor `{}`: {e}", self.tensor_name));
        let (dtype, cols, row_bytes) = (self.dtype, self.cols, self.row_bytes);
        let n = rows.len();
        let src = &raw[rows.start * row_bytes..rows.end * row_bytes];
        if self.quantized {
            let layout = mk::DenseLayout::new(dtype, n, cols).map_err(context)?;
            let words = mk::pack_dense(&layout, dtype, src).map_err(context)?;
            // The words travel as the bits of an i32 tensor.
            let words: Vec<i32> = words.into_iter().map(|w| w as i32).collect();
            let len = words.len();
            Ok(Part::Packed(Packed {
                pool: Tensor::from_data(TensorData::new(words, [len]), device),
                tables: Box::new(tables.clone()),
                layout,
            }))
        } else {
            let mut floats = vec![0f32; n * cols];
            for (row, dst) in src
                .chunks_exact(row_bytes.max(1))
                .zip(floats.chunks_exact_mut(cols.max(1)))
            {
                dequant_row(dtype, row, 1.0, dst).map_err(context)?;
            }
            Ok(Part::Float(Tensor::from_data(
                TensorData::new(floats, [n, cols]),
                device,
            )))
        }
    }
}

/// The `[rows, cols]` weight whose GGUF bytes are `raw`, on the device, in
/// row chunks of at most `limit` device bytes:
///
/// - every quantized dtype the kernels read (Q4_0, Q4_1, Q8_0, IQ4_NL, MXFP4,
///   the K-quants, I-quants, ternary types and NVFP4) is repacked into the
///   dense kernels' block-major words ([`mk::pack_dense`]) and stays
///   quantized, at the file's bits per weight;
/// - F32, F16 and BF16 are dequantized on the host row by row to f32
///   (exact);
/// - every other quantized dtype (Q8_1, I8) is dequantized row by
///   row and requantized to Q8_0 ([`quantize_q8_0`]), at a rounding error of
///   at most half a Q8_0 step per element.
///
/// Chunks are converted and uploaded one at a time (the host holds one
/// converted chunk, not the whole weight).
#[allow(clippy::too_many_arguments)]
fn upload_matrix_with(
    tensor_name: &str,
    dtype: impl Into<GgufType>,
    raw: &[u8],
    rows: usize,
    cols: usize,
    device: &Device,
    tables: &Tensor<1, Int>,
    limit: usize,
) -> Result<Weight, CucaError> {
    let plan = PackPlan::new(tensor_name, dtype.into(), raw.len(), rows, cols, limit)?;
    let parts = plan
        .chunks()
        .map(|range| plan.upload(raw, range, device, tables))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Weight { parts })
}

/// Values and bytes per block of `dtype`, or the error naming the tensor of a
/// type this engine does not know.
fn block_geometry(dtype: GgufType, tensor_name: &str) -> Result<(usize, usize), CucaError> {
    match (dtype.block_size(), dtype.type_size()) {
        (Some(block), Some(size)) => Ok((block, size)),
        _ => Err(err(format!(
            "tensor `{tensor_name}` has type {}, which this engine cannot run",
            dtype.name()
        ))),
    }
}

/// Reads tensors from the GGUF file into one reused buffer and uploads them.
struct WeightReader<'a> {
    content: &'a gguf::Content,
    reader: gguf::TensorReader<'a>,
    buf: Vec<u8>,
    device: &'a Device,
    /// The lookup tables of the quantized formats on `device`, shared by
    /// every weight this reader uploads; made on the first upload, so a
    /// reader that only reads the file never opens the device.
    tables: std::cell::OnceCell<Tensor<1, Int>>,
    /// `ExpertPlacement::Host`: which layers keep their experts in host RAM.
    host: Option<HostPlan>,
}

impl<'a> WeightReader<'a> {
    /// A reader of the files of `content` that uploads to `device`.
    fn open(content: &'a gguf::Content, device: &'a Device, host: Option<HostPlan>) -> Self {
        Self {
            content,
            reader: content.reader(),
            buf: Vec::new(),
            device,
            tables: std::cell::OnceCell::new(),
            host,
        }
    }

    /// The format lookup tables on the reader's device.
    fn tables(&self) -> &Tensor<1, Int> {
        self.tables.get_or_init(|| mk::tables_tensor(self.device))
    }
}

/// The MoE layers `lead..lead + n` keep their experts in host RAM
/// (`ExpertPlacement::Host`; `n` is unbounded for all of them).
#[derive(Clone)]
struct HostPlan {
    lead: usize,
    n: usize,
    hp: Hparams,
    /// Hold the hosted experts as f32 (the exact reference of the tests).
    dequantize: bool,
    /// The experts stay in the file behind this RAM tier and the CPU
    /// computes them (`ExpertPlacement::Tiered` without a device tier).
    tiered: Option<Arc<ExpertStore<CpuExpert>>>,
}

impl WeightReader<'_> {
    /// Read `len` bytes at `offset` bytes into the data of `tensor_name` into
    /// `buf`.
    fn read_at(&mut self, tensor_name: &str, offset: usize, len: usize) -> Result<(), CucaError> {
        let info = tensor_info(self.content, tensor_name)?;
        self.buf.resize(len, 0);
        let at = self.content.location(info).1 + offset as u64;
        self.reader
            .read_at(info.file, at, &mut self.buf)
            .map_err(|e| err(format!("tensor `{tensor_name}`: {e} (truncated GGUF?)")))
    }

    /// Read `tensor_name` into `buf` after checking its shape; returns its
    /// dtype.
    fn read(&mut self, tensor_name: &str, shape: &[usize]) -> Result<GgufType, CucaError> {
        let info = tensor_info(self.content, tensor_name)?;
        let dims = info.shape.dims();
        if dims != shape {
            return Err(err(format!(
                "tensor `{tensor_name}`: expected shape {shape:?}, found {dims:?}"
            )));
        }
        let dtype = info.dtype;
        let (block, size) = block_geometry(dtype, tensor_name)?;
        let elements: usize = shape.iter().product();
        if !elements.is_multiple_of(block) {
            return Err(err(format!(
                "tensor `{tensor_name}`: {elements} elements are not whole {dtype:?} blocks"
            )));
        }
        self.read_at(tensor_name, 0, elements / block * size)?;
        Ok(dtype)
    }

    /// A `[rows, cols]` matmul weight on the device; see [`upload_matrix`].
    fn matrix(&mut self, tensor_name: &str, rows: usize, cols: usize) -> Result<Weight, CucaError> {
        let dtype = self.read(tensor_name, &[rows, cols])?;
        upload_matrix_with(
            tensor_name,
            dtype,
            &self.buf,
            rows,
            cols,
            self.device,
            self.tables(),
            MAX_WEIGHT_CHUNK_BYTES,
        )
    }

    /// [`WeightReader::matrix`], with a float matrix (F32, F16, BF16)
    /// quantized to Q8_0 on the host ([`quantize_q8_0`]): what a drafter,
    /// which only proposes, holds its float LM head as, a quarter of the f32
    /// bytes, as the CPU drafter does. `cols` must be whole 32-element
    /// blocks for a float matrix.
    #[cfg(feature = "provider-local-drafters")]
    fn matrix_q8_0(
        &mut self,
        tensor_name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Weight, CucaError> {
        let dtype = self.read(tensor_name, &[rows, cols])?;
        if !matches!(
            dtype,
            GgufType::Ggml(GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16)
        ) || !cols.is_multiple_of(32)
        {
            return upload_matrix_with(
                tensor_name,
                dtype,
                &self.buf,
                rows,
                cols,
                self.device,
                self.tables(),
                MAX_WEIGHT_CHUNK_BYTES,
            );
        }
        let row_bytes = self.buf.len() / rows.max(1);
        let mut values = vec![0f32; cols];
        let mut q8 = Vec::with_capacity(rows * cols / 32 * 34);
        for row in self.buf.chunks_exact(row_bytes.max(1)) {
            dequant_row(dtype, row, 1.0, &mut values)?;
            quantize_q8_0(&values, &mut q8);
        }
        upload_matrix_with(
            tensor_name,
            GgmlDType::Q8_0,
            &q8,
            rows,
            cols,
            self.device,
            self.tables(),
            MAX_WEIGHT_CHUNK_BYTES,
        )
    }

    /// The rows `ids` of the `[rows, cols]` matmul weight `tensor_name`, in
    /// that order, as one weight in the file's dtype (a draft head's rows of
    /// the LM head). Rows `0..n` are read alone; any other set reads the
    /// whole tensor once and copies the rows' bytes out.
    #[cfg(feature = "provider-local-drafters")]
    fn row_weight(
        &mut self,
        tensor_name: &str,
        (rows, cols): (usize, usize),
        ids: &[u32],
    ) -> Result<Weight, CucaError> {
        let info = tensor_info(self.content, tensor_name)?;
        let dims = info.shape.dims();
        if dims != [rows, cols] {
            return Err(err(format!(
                "tensor `{tensor_name}`: expected shape {:?}, found {dims:?}",
                [rows, cols]
            )));
        }
        let dtype = info.dtype;
        let (block, size) = block_geometry(dtype, tensor_name)?;
        if !cols.is_multiple_of(block) {
            return Err(err(format!(
                "tensor `{tensor_name}`: row length {cols} is not a multiple of the {dtype:?} block size {block}"
            )));
        }
        if let Some(id) = ids.iter().find(|&&id| id as usize >= rows) {
            return Err(err(format!(
                "tensor `{tensor_name}`: row {id} lies outside its {rows} rows"
            )));
        }
        let row_bytes = cols / block * size;
        let bytes = if ids.iter().enumerate().all(|(i, &id)| id as usize == i) {
            self.read_at(tensor_name, 0, ids.len() * row_bytes)?;
            std::mem::take(&mut self.buf)
        } else {
            self.read_at(tensor_name, 0, rows * row_bytes)?;
            let mut out = Vec::with_capacity(ids.len() * row_bytes);
            for &id in ids {
                let at = id as usize * row_bytes;
                out.extend_from_slice(&self.buf[at..at + row_bytes]);
            }
            self.buf = Vec::new();
            out
        };
        upload_matrix_with(
            tensor_name,
            dtype,
            &bytes,
            ids.len(),
            cols,
            self.device,
            self.tables(),
            MAX_WEIGHT_CHUNK_BYTES,
        )
    }

    /// The bytes of the `[rows_i, cols]` matrices `parts` (tensor name,
    /// rows), their rows one after the other, when they share one dtype
    /// (`None` otherwise).
    fn stacked_bytes(
        &mut self,
        parts: &[(&str, usize)],
        cols: usize,
    ) -> Result<Option<(GgufType, Vec<u8>)>, CucaError> {
        let mut dtype = None;
        for (tensor_name, _) in parts {
            let found = tensor_info(self.content, tensor_name)?.dtype;
            if dtype.is_some_and(|d| d != found) {
                return Ok(None);
            }
            dtype = Some(found);
        }
        let Some(dtype) = dtype else {
            return Ok(None);
        };
        let mut bytes = Vec::new();
        for (tensor_name, rows) in parts {
            self.read(tensor_name, &[*rows, cols])?;
            bytes.extend_from_slice(&self.buf);
        }
        Ok(Some((dtype, bytes)))
    }

    /// The `[rows_i, cols]` matrices `parts` (tensor name, rows) as one
    /// weight, their rows one after the other, when they share one dtype
    /// (`None` otherwise): one matrix-vector launch where there were one per
    /// matrix. A caller splits the output columns back with `narrow`.
    fn stacked(
        &mut self,
        parts: &[(&str, usize)],
        cols: usize,
    ) -> Result<Option<Weight>, CucaError> {
        let Some((dtype, bytes)) = self.stacked_bytes(parts, cols)? else {
            return Ok(None);
        };
        let rows = parts.iter().map(|(_, rows)| rows).sum();
        let names: Vec<&str> = parts.iter().map(|(n, _)| *n).collect();
        upload_matrix_with(
            &names.join("+"),
            dtype,
            &bytes,
            rows,
            cols,
            self.device,
            self.tables(),
            MAX_WEIGHT_CHUNK_BYTES,
        )
        .map(Some)
    }

    /// A dense FFN's gate and up projections, `[ff, cols]` each (`parts`:
    /// the two tensors, or one `[2 ff, cols]` tensor of the gate rows then
    /// the up rows), as one weight whose rows alternate, gate row `i` at row
    /// `2 i` and up row `i` at `2 i + 1` ([`fused::glu_gemv`]: the threads of
    /// a wavefront read one run of rows), when they share one dtype (`None`
    /// otherwise).
    fn interleaved(
        &mut self,
        parts: &[(&str, usize)],
        ff: usize,
        cols: usize,
    ) -> Result<Option<Weight>, CucaError> {
        let Some((dtype, bytes)) = self.stacked_bytes(parts, cols)? else {
            return Ok(None);
        };
        let names: Vec<&str> = parts.iter().map(|(n, _)| *n).collect();
        let name = names.join("+");
        let (block, size) = block_geometry(dtype, &name)?;
        let row = cols / block * size;
        if bytes.len() != 2 * ff * row {
            return Err(err(format!(
                "tensor `{name}`: {} bytes do not hold two [{ff}, {cols}] {dtype:?} matrices",
                bytes.len()
            )));
        }
        let (gate, up) = bytes.split_at(ff * row);
        let mut paired = Vec::with_capacity(bytes.len());
        for (g, u) in gate
            .chunks_exact(row.max(1))
            .zip(up.chunks_exact(row.max(1)))
        {
            paired.extend_from_slice(g);
            paired.extend_from_slice(u);
        }
        upload_matrix_with(
            &name,
            dtype,
            &paired,
            2 * ff,
            cols,
            self.device,
            self.tables(),
            MAX_WEIGHT_CHUNK_BYTES,
        )
        .map(Some)
    }

    /// The router `[n_expert, n_embd]` of MoE layer `il` and how its shared
    /// expert is gated (`gate_inp`: the gate vector, `None` when ungated or
    /// without a shared expert). A float router is held as f32 words for the
    /// matrix-vector kernel ([`mk::DenseLayout::f32`]), with the gate vector
    /// as one more row ([`SharedGate::RouterRow`]): one launch for both dot
    /// products. A quantized router keeps its blocks and the gate stays a
    /// vector.
    fn router(
        &mut self,
        il: usize,
        n_expert: usize,
        n_embd: usize,
        gate_inp: Option<Vec<f32>>,
    ) -> Result<(Weight, SharedGate), CucaError> {
        let tensor = name::blk(il, name::FFN_GATE_INP);
        let float = matches!(
            tensor_info(self.content, &tensor)?.dtype,
            GgufType::Ggml(GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16)
        );
        let rows = n_expert + usize::from(gate_inp.is_some());
        if !float || rows * n_embd * 4 > MAX_WEIGHT_CHUNK_BYTES || !n_embd.is_multiple_of(mk::BLOCK)
        {
            let router = self.matrix(&tensor, n_expert, n_embd)?;
            let gate = match gate_inp {
                Some(v) => SharedGate::Vector(Box::new(Tensor::from_data(
                    TensorData::new(v, [1, n_embd]),
                    self.device,
                ))),
                None => SharedGate::None,
            };
            return Ok((router, gate));
        }
        let mut values = self.host_floats(&tensor, &[n_expert, n_embd])?;
        let gate = match gate_inp {
            Some(v) => {
                values.extend(v);
                SharedGate::RouterRow
            }
            None => SharedGate::None,
        };
        Ok((self.packed_f32(&tensor, &values, rows, n_embd)?, gate))
    }

    /// The `[rows, cols]` float weight `tensor_name` held as f32 words for
    /// the matrix-vector kernel ([`mk::DenseLayout::f32`]) when it fits one
    /// part and its rows are whole 32-value blocks: a decode step's product
    /// is one launch of the dense kernel instead of burn's float matmul (a
    /// prefill expands it back to f32 for the matmul). Any other weight is
    /// [`WeightReader::matrix`].
    #[cfg(feature = "provider-local-qwen4")]
    fn float_dense(
        &mut self,
        tensor_name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Weight, CucaError> {
        let float = matches!(
            tensor_info(self.content, tensor_name)?.dtype,
            GgufType::Ggml(GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16)
        );
        if !float || rows * cols * 4 > MAX_WEIGHT_CHUNK_BYTES || !cols.is_multiple_of(mk::BLOCK) {
            return self.matrix(tensor_name, rows, cols);
        }
        let values = self.host_floats(tensor_name, &[rows, cols])?;
        self.packed_f32(tensor_name, &values, rows, cols)
    }

    /// `values`, a row-major `[rows, cols]` weight (`cols` whole 32-value
    /// blocks), as one f32 part in the dense kernels' block-major layout.
    fn packed_f32(
        &self,
        tensor_name: &str,
        values: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<Weight, CucaError> {
        let layout = mk::DenseLayout::f32(rows, cols)?;
        let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let words: Vec<i32> = mk::pack_dense(&layout, GgmlDType::F32, &raw)
            .map_err(|e| err(format!("tensor `{tensor_name}`: {e}")))?
            .into_iter()
            .map(|w| w as i32)
            .collect();
        let len = words.len();
        let part = Part::Packed(Packed {
            pool: Tensor::from_data(TensorData::new(words, [len]), self.device),
            tables: Box::new(self.tables().clone()),
            layout,
        });
        Ok(Weight { parts: vec![part] })
    }

    /// The bytes the part `cut` keeps of the `[rows, cols]` weight
    /// `tensor_name`, and the dtype they are in: the cut's row ranges are
    /// read from the file at their byte offsets (a shard reads only its
    /// rows), its columns are a per-row byte sub-slice of the file's dtype
    /// when the bounds lie on block boundaries and otherwise cut from the
    /// dequantized rows ([`tp::column_dtype`]). Touches no device.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a tensor that is missing, of another
    /// shape, truncated or cut outside its matrix.
    fn cut_bytes(
        &mut self,
        tensor_name: &str,
        (rows, cols): (usize, usize),
        cut: &Cut,
    ) -> Result<(GgufType, Vec<u8>), CucaError> {
        let info = tensor_info(self.content, tensor_name)?;
        let dims = info.shape.dims();
        if dims != [rows, cols] {
            return Err(err(format!(
                "tensor `{tensor_name}`: expected shape {:?}, found {dims:?}",
                [rows, cols]
            )));
        }
        let dtype = info.dtype;
        let (block, size) = block_geometry(dtype, tensor_name)?;
        if !cols.is_multiple_of(block) {
            return Err(err(format!(
                "tensor `{tensor_name}`: row length {cols} is not a multiple of the {dtype:?} block size {block}"
            )));
        }
        if cut.cols.end > cols || cut.rows.iter().any(|r| r.end > rows) {
            return Err(err(format!(
                "tensor `{tensor_name}`: the cut {cut:?} lies outside the [{rows}, {cols}] matrix"
            )));
        }
        let row_bytes = cols / block * size;
        if cut.cols == (0..cols)
            && let [r] = cut.rows.as_slice()
        {
            self.read_at(tensor_name, r.start * row_bytes, r.len() * row_bytes)?;
            return Ok((dtype, std::mem::take(&mut self.buf)));
        }
        let held = tp::column_dtype(dtype, cols, &cut.cols);
        let mut out = Vec::new();
        for r in &cut.rows {
            self.read_at(tensor_name, r.start * row_bytes, r.len() * row_bytes)?;
            append_columns(dtype, &self.buf, cols, &cut.cols, held, &mut out)
                .map_err(|e| err(format!("tensor `{tensor_name}`: {e}")))?;
        }
        Ok((held, out))
    }

    /// The part `cut` keeps of the `[rows, cols]` matmul weight `tensor_name`
    /// on the device (a tensor-parallel shard's slice, see [`tp`] and
    /// [`WeightReader::cut_bytes`]), uploaded under the rules of
    /// [`upload_matrix_with`]. The whole matrix is [`WeightReader::matrix`].
    fn matrix_cut(
        &mut self,
        tensor_name: &str,
        (rows, cols): (usize, usize),
        cut: &Cut,
    ) -> Result<Weight, CucaError> {
        if cut.is_whole(rows, cols) {
            return self.matrix(tensor_name, rows, cols);
        }
        let (held, bytes) = self.cut_bytes(tensor_name, (rows, cols), cut)?;
        upload_matrix_with(
            tensor_name,
            held,
            &bytes,
            cut.n_rows(),
            cut.cols.len(),
            self.device,
            self.tables(),
            MAX_WEIGHT_CHUNK_BYTES,
        )
    }

    /// The elements `rows` (ranges, one after the other) of the `[len]`
    /// vector `tensor_name` as a device tensor: the bias rows that follow a
    /// cut weight's rows.
    fn vector_cut(
        &mut self,
        tensor_name: &str,
        len: usize,
        rows: &[Range<usize>],
    ) -> Result<Tensor<1>, CucaError> {
        if let [r] = rows
            && *r == (0..len)
        {
            return self.vector(tensor_name, len);
        }
        let values = self.host_floats(tensor_name, &[len])?;
        let mut kept: Vec<f32> = Vec::new();
        for r in rows {
            let part = values.get(r.clone()).ok_or_else(|| {
                err(format!(
                    "tensor `{tensor_name}`: rows {r:?} lie outside its {len} elements"
                ))
            })?;
            kept.extend_from_slice(part);
        }
        let n = kept.len();
        Ok(Tensor::from_data(TensorData::new(kept, [n]), self.device))
    }

    /// A matrix weight, cut to `cut`, plus, when `bias` is set, its `[rows]`
    /// bias cut to the same rows.
    fn proj(
        &mut self,
        il: usize,
        part: &str,
        shape: [usize; 2],
        bias: bool,
        cut: &Cut,
    ) -> Result<Proj, CucaError> {
        Ok(Proj {
            w: self.matrix_cut(&name::blk(il, part), (shape[0], shape[1]), cut)?,
            bias: if bias {
                Some(self.vector_cut(&name::blk_bias(il, part), shape[0], &cut.rows)?)
            } else {
                None
            },
        })
    }

    /// The rows `rows` of the matrix of expert `e` of the stacked expert
    /// tensor `tensor_name` (`slice` describes it).
    fn expert_rows(
        &mut self,
        tensor_name: &str,
        slice: &ExpertSlice,
        e: usize,
        rows: &Range<usize>,
    ) -> Result<Vec<u8>, CucaError> {
        let row_bytes = slice.dtype.byte_len(slice.cols).ok_or_else(|| {
            err(format!(
                "tensor `{tensor_name}`: row length {} is not a whole number of {} blocks",
                slice.cols,
                slice.dtype.name()
            ))
        })?;
        // The up half of a fused gate/up tensor starts inside the expert's
        // record, which `slice` knows as an absolute file offset.
        let tensor_start = self
            .content
            .location(tensor_info(self.content, tensor_name)?)
            .1;
        let within = (slice.offset(e) - tensor_start) as usize;
        self.read_at(
            tensor_name,
            within + rows.start * row_bytes,
            rows.len() * row_bytes,
        )?;
        Ok(std::mem::take(&mut self.buf))
    }

    /// The experts of MoE layer `il` (FFN width `ff`; `fused` when gate and
    /// up share one `ffn_gate_up_exps` tensor): every expert read,
    /// converted and uploaded now, or, with `tiers`, left in the file for
    /// the tiers to load into an empty pool. Shard `tp` of a split model
    /// holds every expert cut to its `ff / world` units (gate and up rows,
    /// down columns).
    #[allow(clippy::too_many_arguments)]
    fn expert_bank(
        &mut self,
        il: usize,
        n_expert: usize,
        ff: usize,
        n_embd: usize,
        fused: bool,
        tiers: Option<&TierPlan>,
        tp: Tp,
    ) -> Result<GpuExpertBank, CucaError> {
        let (layer, layout) = layer_experts(self.content, il, n_expert, ff, n_embd, fused)?;
        if let Some(h) = &self.host
            && il >= h.lead
            && il - h.lead < h.n
        {
            let experts = match &h.tiered {
                Some(store) => HostExperts::tiered(&h.hp, il, Arc::clone(store)),
                None => HostExperts::load(self.content, &h.hp, il, h.dequantize)?,
            };
            return Ok(GpuExpertBank::Host { experts, layout });
        }
        let no_list = Tensor::<1, Int>::zeros([2], self.device);
        if let Some(plan) = tiers {
            // One buffer holds at most MAX_PART_BYTES.
            let device_slots = plan
                .device_slots
                .min(MAX_PART_BYTES / layout.bytes().max(1))
                .max(1);
            let pool = Tensor::<1, Int>::zeros([device_slots * layout.words], self.device);
            return Ok(GpuExpertBank::Tiered(TieredBank {
                il,
                tables: self.tables().clone(),
                layout,
                device_slots,
                store: Arc::clone(&plan.store),
                state: Mutex::new(TierState {
                    pool: Some(pool),
                    table: SlotTable::new(device_slots),
                    free: (0..device_slots).rev().collect(),
                }),
            }));
        }
        // The units of the FFN width this shard computes, and the dtype of
        // the down matrix once its columns are cut.
        let part = tp.part(ff);
        let whole = part == (0..ff);
        let down_dtype = if whole {
            layer.down.dtype
        } else {
            tp::column_dtype(layer.down.dtype, ff, &part)
        };
        let dtypes = [layer.gate.dtype, layer.up.dtype, down_dtype];
        let layout = SlotLayout::new(n_embd, part.len(), dtypes)?;
        if n_expert * layout.bytes() > MAX_PART_BYTES {
            return Err(CucaError::Config(format!(
                "layer {il}: {n_expert} experts of {} bytes do not fit one device buffer of {MAX_PART_BYTES} bytes; use tiered experts",
                layout.bytes()
            )));
        }
        // The same conversion the tiers apply to an expert they load, so a
        // resident and a tiered expert are the same words.
        let blk = |tensor: &str| name::blk(il, tensor);
        let (gate_name, up_name) = if fused {
            (blk(name::FFN_GATE_UP_EXPS), blk(name::FFN_GATE_UP_EXPS))
        } else {
            (blk(name::FFN_GATE_EXPS), blk(name::FFN_UP_EXPS))
        };
        let mut words: Vec<i32> = Vec::with_capacity(n_expert * layout.words);
        for e in 0..n_expert {
            let gate = self.expert_rows(&gate_name, &layer.gate, e, &part)?;
            let up = self.expert_rows(&up_name, &layer.up, e, &part)?;
            let down = self.expert_rows(&blk(name::FFN_DOWN_EXPS), &layer.down, e, &(0..n_embd))?;
            let down = if whole {
                down
            } else {
                let mut cut = Vec::new();
                append_columns(layer.down.dtype, &down, ff, &part, down_dtype, &mut cut)
                    .map_err(|e| err(format!("layer {il} experts: {e}")))?;
                cut
            };
            let packed = mk::pack_expert(&layout, dtypes, &gate, &up, &down)?;
            words.extend(packed.iter().map(|w| *w as i32));
        }
        let n = words.len();
        let pool = Tensor::<1, Int>::from_data(TensorData::new(words, [n]), self.device);
        Ok(GpuExpertBank::Resident {
            pool,
            tables: self.tables().clone(),
            no_list,
            layout,
        })
    }

    /// The values of the (float or quantized) tensor `tensor_name`, whose
    /// shape must be `shape`, as row-major f32.
    fn host_floats(&mut self, tensor_name: &str, shape: &[usize]) -> Result<Vec<f32>, CucaError> {
        let dtype = self.read(tensor_name, shape)?;
        let mut out = vec![0f32; shape.iter().product()];
        dequant_row(dtype, &self.buf, 1.0, &mut out)
            .map_err(|e| err(format!("tensor `{tensor_name}`: {e}")))?;
        Ok(out)
    }

    /// A 1-D f32 tensor on the device.
    fn vector(&mut self, tensor_name: &str, len: usize) -> Result<Tensor<1>, CucaError> {
        let values = self.host_floats(tensor_name, &[len])?;
        Ok(Tensor::from_data(
            TensorData::new(values, [len]),
            self.device,
        ))
    }

    /// `vector` of `tensor_name` when `present`.
    fn opt_vector(
        &mut self,
        present: bool,
        tensor_name: &str,
        len: usize,
    ) -> Result<Option<Tensor<1>>, CucaError> {
        present.then(|| self.vector(tensor_name, len)).transpose()
    }

    /// A one-element tensor as a host scalar.
    fn scalar(&mut self, tensor_name: &str) -> Result<f64, CucaError> {
        let values = self.host_floats(tensor_name, &[1])?;
        values
            .first()
            .map(|&v| f64::from(v))
            .ok_or_else(|| err(format!("tensor `{tensor_name}`: empty")))
    }
}

/// A matrix weight `[out, in]` with its optional bias `[out]`.
struct Proj {
    w: Weight,
    bias: Option<Tensor<1>>,
}

impl Proj {
    /// `x [t, in]` through the weight, plus the bias: `[t, out]`.
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let y = linear(x, &self.w);
        match &self.bias {
            Some(b) => y + b.clone().unsqueeze::<2>(),
            None => y,
        }
    }
}

/// Query, key and value projections of one layer.
// One value per layer, built at load and only read afterwards: the size gap
// between the variants costs nothing worth an indirection in every forward
// pass.
#[allow(clippy::large_enum_variant)]
enum QkvWeights {
    /// One matmul whose output is `[q | k | v]`.
    Fused(Proj),
    /// The projections of a split layer that owns K/V, stacked into one
    /// weight at load: `[q | k | v]`, `q_rows` and `kv_rows` wide, then the
    /// `attn_gate` rows (`gate_rows`, 0 without one), with the `[q | k | v]`
    /// biases as one row when they have any. One part when the tensors
    /// share a dtype, else a part per tensor (at most [`mk::GEMV_PARTS`]):
    /// one matrix-vector launch either way.
    Stacked {
        w: Weight,
        bias: Option<Tensor<1>>,
        q_rows: usize,
        kv_rows: usize,
        gate_rows: usize,
    },
    /// Separate projections; K/V exist only on layers that own K/V. `bias`
    /// is the projections' biases as one `[q | k | v]` row (zeros where a
    /// projection has none) for [`paged_kernel::attn_prep`], when any has
    /// one.
    Split {
        q: Proj,
        kv: Option<(Proj, Proj)>,
        bias: Option<Tensor<1>>,
    },
}

/// The key and value projections `[t, nkv * d]` of a layer that owns K/V.
type KvProj = (Tensor<2>, Tensor<2>);

/// Attention weights of one layer.
struct AttnWeights {
    qkv: QkvWeights,
    q_norm: Option<Tensor<1>>,
    k_norm: Option<Tensor<1>>,
    /// Whether the layer applies the weightless value norm.
    v_norm: bool,
    /// `attn_gate`: the sigmoid gate of the attention output, computed from
    /// the normed layer input ([`Behavior::attn_gate_tensor`](super::arch::Behavior)).
    /// Its rows follow the shard's heads like the query's.
    gate: Option<Proj>,
    wo: Proj,
    /// The indexer of a block-sparse attention layer
    /// ([`Behavior::sparse_attention`](super::arch::Behavior)).
    #[cfg(feature = "provider-local-qwen4")]
    indexer: Option<Box<gated::GIndexer>>,
}

/// Gate and up projections of a dense FFN or a shared expert.
enum GateUp {
    Split {
        gate: Weight,
        up: Weight,
    },
    /// `up` yields `[gate | up]`, `ff` wide each: the file's merged
    /// `ffn_up` of a tensor-parallel shard, or a shared expert's two
    /// projections stacked at load when they share a dtype.
    Fused {
        up: Weight,
        ff: usize,
    },
    /// A dense FFN's gate and up projections in one weight whose rows
    /// alternate (`[gate_0, up_0, gate_1, ...]`, see
    /// [`WeightReader::interleaved`]), `ff` pairs.
    Interleaved {
        w: Weight,
        ff: usize,
    },
}

impl GateUp {
    /// `act(gate . f) * (up . f)` `[t, ff]`, the gate from above and the up
    /// branch to `[-clamp, clamp]` first (no clamp when it is 0): one launch
    /// for a stacked or interleaved gate/up weight of one packed part and at
    /// most [`GEMV_ROWS`] rows ([`fused::GroupedMode::Glu`],
    /// [`fused::glu_gemv`]).
    fn hidden(&self, f: Tensor<2>, act: Act, clamp: f32) -> Tensor<2> {
        let t = f.dims()[0];
        let code = match act {
            Act::Silu => 0,
            Act::Gelu => 1,
        };
        match self {
            GateUp::Fused { up, ff } if let Some(p) = up.gemv_part(t) => {
                let call = fused::GroupedCall {
                    layout: p.layout,
                    tokens: t,
                    g: 2,
                    mode: fused::GroupedMode::Glu { act: code, clamp },
                };
                debug_assert_eq!(p.layout.rows, 2 * ff);
                return fused::grouped_gemv(
                    f.clone(),
                    p.pool.clone(),
                    (*p.tables).clone(),
                    f,
                    &call,
                )
                .0;
            }
            GateUp::Interleaved { w, .. } if let Some(p) = w.gemv_part(t) => {
                let call = fused::GluCall {
                    layout: p.layout,
                    tokens: t,
                    act: code,
                    clamp,
                };
                return fused::glu_gemv(f, p.pool.clone(), (*p.tables).clone(), &call);
            }
            _ => {}
        }
        match self {
            GateUp::Split { gate, up } => glu(linear(f.clone(), gate), linear(f, up), act, clamp),
            GateUp::Fused { up, ff } => {
                let y = linear(f, up);
                glu(
                    y.clone().narrow(1, 0, *ff),
                    y.narrow(1, *ff, *ff),
                    act,
                    clamp,
                )
            }
            GateUp::Interleaved { w, ff } => {
                // On the `[t, ff, 2]` views, so that the elementwise launch
                // reads the pairs in place and writes a contiguous result.
                let y = linear(f, w).reshape([t, *ff, 2]);
                glu(y.clone().narrow(2, 0, 1), y.narrow(2, 1, 1), act, clamp).reshape([t, *ff])
            }
        }
    }
}

/// `act(min(gate, clamp)) * clamp(up, -clamp, clamp)` (no clamp when it is
/// 0) with tensor operations.
fn glu<const D: usize>(mut gate: Tensor<D>, mut up: Tensor<D>, act: Act, clamp: f32) -> Tensor<D> {
    if clamp > 0.0 {
        let limit = f64::from(clamp);
        gate = gate.clamp_max(limit);
        up = up.clamp(-limit, limit);
    }
    activate(gate, act) * up
}

// One value per layer, built at load and only read afterwards.
#[allow(clippy::large_enum_variant)]
enum FfnWeights {
    Dense {
        gate_up: GateUp,
        down: Weight,
    },
    Moe {
        spec: MoeSpec,
        /// `[n_expert, n_embd]`, plus the shared expert's gate as one more
        /// row when it is [`SharedGate::RouterRow`].
        router: Weight,
        experts: GpuExpertBank,
        shared: Option<GpuShared>,
        /// The router's scoring function and selection bias and the SwiGLU
        /// clamps ([`Behavior::moe_ext`](super::arch::Behavior)).
        ext: Option<Box<GpuRouterExt>>,
    },
}

/// What a mixture-of-experts layer adds to a softmax top-k router.
struct GpuRouterExt {
    scoring: mk::Scoring,
    /// Per-expert selection bias (`exp_probs_b`), `[n_expert]`.
    bias: Option<Tensor<1>>,
    /// SwiGLU clamp of the routed experts and of the shared expert (0: none).
    clamp: f32,
    clamp_shared: f32,
}

/// The shared expert of a Qwen 3.5 MoE layer: a dense gated FFN every token
/// runs, scaled per token by `sigmoid(gate_inp . x)`.
struct GpuShared {
    /// The gate and up projections, stacked into one weight when they share
    /// a dtype ([`GateUp::Fused`]).
    gate_up: GateUp,
    down: Weight,
    gate: SharedGate,
}

/// How the shared expert's output is scaled per token.
enum SharedGate {
    /// Not at all (Mistral Small 4): the output is added as it is.
    None,
    /// `sigmoid(gate_inp . x)`, `ffn_gate_inp_shexp` held as `[1, n_embd]`.
    Vector(Box<Tensor<2>>),
    /// `sigmoid` of the router's last output column: `ffn_gate_inp_shexp` is
    /// one more row of an f32 router weight, so the router's launch computes
    /// the gate's dot product too.
    RouterRow,
}

/// The shared expert of one MoE pass: its weights, the router's output
/// `[t, n_expert (+ 1)]` (the gate of [`SharedGate::RouterRow`]), the
/// activation and its clamp (0: none).
struct SharedPass<'a> {
    sh: &'a GpuShared,
    logits: &'a Tensor<2>,
    n_expert: usize,
    act: Act,
    clamp: f32,
}

impl SharedPass<'_> {
    /// `act(gate . f) * (up . f)` `[t, ff]` ([`GateUp::hidden`] with the
    /// shared expert's clamp).
    fn hidden(&self, f: Tensor<2>) -> Tensor<2> {
        self.sh.gate_up.hidden(f, self.act, self.clamp)
    }

    /// The rows that hold the gate's logit and its column, or `None` for an
    /// ungated shared expert. The dot product of a [`SharedGate::Vector`] is
    /// an elementwise product and a row sum, not a matmul.
    fn gate(&self, f: Tensor<2>) -> Option<(Tensor<2>, usize)> {
        match &self.sh.gate {
            SharedGate::None => None,
            SharedGate::Vector(v) => Some(((f * (**v).clone()).sum_dim(1), 0)),
            SharedGate::RouterRow => Some((self.logits.clone(), self.n_expert)),
        }
    }

    /// The shared expert's output `[t, n_embd]`, gated.
    fn output(&self, f: Tensor<2>) -> Tensor<2> {
        let y = linear(self.hidden(f.clone()), &self.sh.down);
        match self.gate(f) {
            Some((rows, col)) => y * activation::sigmoid(rows.narrow(1, col, 1)),
            None => y,
        }
    }
}

/// Gated delta-net weights of one layer (see [`super::delta`] for the
/// algorithm; this is its device form).
struct DeltaWeights {
    spec: DeltaSpec,
    /// The input projections, stacked: `[q | k | v]` (the convolution
    /// inputs), the output gate `z` and `[beta | alpha]`. One part when the
    /// file's tensors share a dtype; else the `[q | k | v | z]` part (or
    /// parts) in the file's dtypes and `[beta | alpha]` in its own (f32
    /// words in the dense kernels' layout for a float dtype), still one
    /// matrix-vector launch per step ([`linear`]).
    input: Weight,
    /// `ssm_out`.
    out: Weight,
    /// The convolution taps, `[conv_kernel, conv_dim]`.
    conv: Tensor<2>,
    /// `ssm_norm`, `[head_v_dim]`.
    norm: Tensor<1>,
    /// `ssm_a`, `[1, n_v_heads]`.
    a: Tensor<2>,
    /// `ssm_dt.bias`, `[1, n_v_heads]`.
    dt_bias: Tensor<2>,
}

/// The recurrent state of one delta-net layer on the device. Device tensors
/// are immutable values, so a pass builds the next state and a snapshot is
/// just another handle to an earlier one.
#[derive(Clone)]
struct DeltaState {
    /// The last `conv_kernel - 1` convolution inputs, `[conv_kernel - 1,
    /// conv_dim]`.
    conv: Tensor<2>,
    /// One `[head_k_dim, head_v_dim]` matrix per value head, as `[n_v_heads
    /// / n_k_heads, n_k_heads, head_k_dim, head_v_dim]`: value head
    /// `r * n_k_heads + j` is `[r, j]` and reads key head `j`.
    s: Tensor<4>,
}

impl DeltaState {
    fn zeros(spec: &DeltaSpec, device: &Device) -> Self {
        Self {
            conv: Tensor::zeros([spec.conv_kernel - 1, spec.conv_dim()], device),
            s: Tensor::zeros(
                [
                    spec.n_v_heads / spec.n_k_heads,
                    spec.n_k_heads,
                    spec.head_k_dim,
                    spec.head_v_dim,
                ],
                device,
            ),
        }
    }
}

/// Multi-head latent attention weights of one layer (Mistral Small 4, see
/// [`Weights::mla`]). The per-head up-projections are f32 on the device,
/// already transposed into the right operands of the two batched products
/// the layer runs around the attention.
struct MlaWeights {
    /// `attn_q_a` and `attn_kv_a_mqa` stacked, `[q_lora + kv_lora + rot,
    /// n_embd]`: both read the layer's normed input, one matrix-vector
    /// launch per step (one part, or a part per dtype).
    qkv_a: Weight,
    q_a_norm: Tensor<1>,
    q_b: Weight,
    kv_a_norm: Tensor<1>,
    /// `attn_k_b` as `[n_head, nope, kv_lora]`: `q_nope [n_head, t, nope] .
    /// k_b` is the query absorbed into the latent space.
    k_b: Tensor<3>,
    /// `attn_v_b` as `[n_head, kv_lora, v_head]`: the attended latent
    /// `[n_head, t, kv_lora] . v_b` is the head's value.
    v_b: Tensor<3>,
    wo: Proj,
}

/// What mixes the tokens of one layer.
// One value per layer, built at load and only read afterwards.
#[allow(clippy::large_enum_variant)]
enum Mixer {
    Attention(AttnWeights),
    Delta(Box<DeltaWeights>),
    Mla(Box<MlaWeights>),
    /// Latent attention with compressed rows (hyper-connection models).
    #[cfg(feature = "provider-local-deepseek41")]
    Csa(Box<hyper::GCsa>),
}

/// One routed expert converted on the host to the words of the MoE kernels
/// ([`mk::pack_expert`]): the item of the RAM tier, built on the loader
/// threads. The bytes are shared, so an upload of an expert the RAM tier
/// keeps copies nothing.
struct PackedExpert {
    words: bytes::Bytes,
}

impl PackedExpert {
    fn new(words: &[u32]) -> Self {
        Self {
            words: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    /// The words as a device tensor.
    fn upload(&self, device: &Device) -> Tensor<1, Int> {
        let n = self.words.len() / 4;
        Tensor::from_data(
            TensorData::from_bytes(
                Bytes::from_shared(self.words.clone(), AllocationProperty::Other),
                [n],
                DType::I32,
            ),
            device,
        )
    }
}

/// Lock `mutex`, ignoring poisoning: the tables stay consistent between
/// operations, so a panic elsewhere does not invalidate them.
fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The routing of a layer from the router output `[ids | weights]` read back
/// to the host (`tokens * n_used` of each, see [`mk::route`]): per expert,
/// the tokens it computes and their weights.
fn routing_of(route: &[f32], tokens: usize, n_used: usize, n_expert: usize) -> Routing {
    let (ids, weights) = route
        .split_at_checked(tokens * n_used)
        .unwrap_or((route, &[]));
    let mut per_expert: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_expert];
    for (pair, (&id, &weight)) in ids.iter().zip(weights).enumerate() {
        if let Some(picks) = per_expert.get_mut(id as usize) {
            picks.push(((pair / n_used) as u32, weight));
        }
    }
    Routing { per_expert }
}

/// The experts of one MoE layer, as slots of one `u32` tensor (the *pool*)
/// that the MoE kernels index.
enum GpuExpertBank {
    /// Every expert on the device, expert `e` in slot `e`.
    Resident {
        pool: Tensor<1, Int>,
        /// The lookup tables of the quantized formats ([`mk::tables_tensor`]).
        tables: Tensor<1, Int>,
        /// An unused pair list (the kernels take the pairs from the router
        /// output).
        no_list: Tensor<1, Int>,
        layout: SlotLayout,
    },
    /// The experts stay in the file; the pool holds at most `device_slots`
    /// of them, the rest come through the `store`'s tiers.
    Tiered(TieredBank),
    /// The experts are in host RAM and the CPU computes them
    /// (`ExpertPlacement::Host`); `layout` only sizes the kernels' calls.
    Host {
        experts: HostExperts,
        layout: SlotLayout,
    },
}

struct TieredBank {
    il: usize,
    tables: Tensor<1, Int>,
    layout: SlotLayout,
    device_slots: usize,
    store: Arc<ExpertStore<PackedExpert>>,
    state: Mutex<TierState>,
}

/// The device tier of one layer: which expert sits in which slot.
struct TierState {
    /// `None` only while a slot write owns it.
    pool: Option<Tensor<1, Int>>,
    /// Expert -> slot.
    table: SlotTable<usize>,
    /// Slots no expert holds.
    free: Vec<usize>,
}

/// The tiers of a tiered load: the expert store (RAM tier and disk) and the
/// device tier's slots per layer.
struct TierPlan {
    store: Arc<ExpertStore<PackedExpert>>,
    device_slots: usize,
}

impl TierPlan {
    /// Seed the heat from `heat` and load the hottest experts: the device
    /// tier of every layer first, then the RAM tier with the next ones.
    fn warm(&self, weights: &Weights, heat: &ExpertHeat) -> Result<(), CucaError> {
        self.store.shared().seed(heat);
        for layer in &weights.layers {
            if let FfnWeights::Moe { experts, .. } = &layer.ffn {
                experts.warm(heat, &weights.device)?;
            }
        }
        self.store
            .warm(heat, self.device_slots, self.store.ram_slots())
    }
}

impl GpuExpertBank {
    fn layout(&self) -> &SlotLayout {
        match self {
            Self::Resident { layout, .. } | Self::Host { layout, .. } => layout,
            Self::Tiered(bank) => &bank.layout,
        }
    }

    /// The experts' output `[t, n_embd]` for the normed input `f` and the
    /// router output `route` (see [`mk::route`]) plus the output of the
    /// layer's `shared` expert; `call(pairs, use_list)` describes a kernel
    /// call.
    ///
    /// A resident bank queues the kernels and returns: the router output
    /// never leaves the device. A pass of more than [`GEMV_ROWS`] rows whose
    /// expert formats the matrix-core kernels decode groups its pairs by
    /// expert and multiplies them there ([`mk::mma::experts`]). Otherwise
    /// the down projections, their routing weights and sum and the shared
    /// expert's down projection and gate are one launch
    /// ([`fused::moe_down_sum`]) when the shared expert's down weight is one
    /// packed part and the pass has at most [`GEMV_ROWS`] rows (more rows
    /// multiply the shared expert through [`linear`]). A tiered bank reads the router output back to
    /// find the experts the pool lacks. A host bank reads the layer's normed
    /// rows and routing back in one buffer, queues `shared` while the CPU
    /// computes the experts and uploads their sum in one transfer. (burn
    /// submits the queued work lazily, and no `Device::flush` forces a
    /// submit before the CPU experts: it slows decode on Vulkan.)
    fn run(
        &self,
        f: Tensor<2>,
        route: Tensor<1>,
        call: &dyn Fn(usize, bool) -> MoeCall,
        device: &Device,
        clamp: f32,
        shared: Option<SharedPass<'_>>,
    ) -> Result<Tensor<2>, CucaError> {
        let c = call(0, false);
        let (t, k, n_embd) = (c.tokens, c.n_used, c.slot.down.rows);
        let (routed, extra) = match self {
            Self::Resident {
                pool,
                tables,
                layout,
                ..
            } if t > GEMV_ROWS
                && [layout.gate, layout.up, layout.down]
                    .iter()
                    .all(|m| mk::mma::supports(m.format)) =>
            {
                let c = call(t * k, false);
                (
                    mk::mma::experts(f.clone(), route, pool.clone(), tables.clone(), &c, clamp),
                    shared.map(|s| s.output(f)),
                )
            }
            Self::Resident {
                pool,
                tables,
                no_list,
                layout,
            } => {
                let c = call(t * k, false);
                let hidden = mk::up_clamped(
                    f.clone(),
                    route.clone(),
                    no_list.clone(),
                    pool.clone(),
                    tables.clone(),
                    &c,
                    clamp,
                );
                let down = |shared_hidden, shared_pool, gate, shared, gate_at| {
                    fused::moe_down_sum(
                        hidden,
                        route,
                        pool.clone(),
                        tables.clone(),
                        shared_hidden,
                        shared_pool,
                        gate,
                        &fused::DownCall {
                            tokens: t,
                            n_used: k,
                            slot: *layout,
                            shared,
                            gate: gate_at,
                        },
                    )
                };
                match shared {
                    Some(s)
                        if let Some(p) = s.sh.down.single_packed()
                            && t <= GEMV_ROWS =>
                    {
                        let (gate, gate_at) = match s.gate(f.clone()) {
                            Some((rows, col)) => {
                                let width = rows.dims()[1];
                                (rows, Some((width, col)))
                            }
                            None => (f.clone(), None),
                        };
                        let out = down(s.hidden(f), p.pool.clone(), gate, Some(p.layout), gate_at);
                        (out, None)
                    }
                    shared => (
                        down(f.clone(), pool.clone(), f.clone(), None, None),
                        shared.map(|s| s.output(f)),
                    ),
                }
            }
            Self::Tiered(bank) => (
                bank.run(f.clone(), route, call, device, clamp)?,
                shared.map(|s| s.output(f)),
            ),
            Self::Host { experts, .. } => {
                let rows = t * n_embd;
                let mut host = read_f32(
                    Tensor::cat(vec![f.clone().reshape([rows]), route], 0),
                    "the rows of host experts",
                )?;
                let routing = routing_of(&host.split_off(rows), t, k, c.n_expert);
                let extra = shared.map(|s| s.output(f));
                let act = if c.act == 0 { Act::Silu } else { Act::Gelu };
                let out = experts.forward(&host, t, n_embd, &routing, act)?;
                (
                    Tensor::from_data(TensorData::new(out, [t, n_embd]), device),
                    extra,
                )
            }
        };
        Ok(match extra {
            Some(extra) => routed + extra,
            None => routed,
        })
    }

    /// Fill the pool of a tiered bank with the hottest experts of `heat`
    /// (at most its slots), read through the loader pool and uploaded here,
    /// then wait for the uploads: a warm start queues one layer's uploads at
    /// a time instead of the whole device tier at once. A resident bank has
    /// nothing to load.
    fn warm(&self, heat: &ExpertHeat, device: &Device) -> Result<(), CucaError> {
        let Self::Tiered(bank) = self else {
            return Ok(());
        };
        let ids: Vec<u32> = heat
            .ranked(bank.il)
            .into_iter()
            .take(bank.device_slots)
            .collect();
        let built = bank.store.fetch(bank.il, &ids)?;
        {
            let mut state = locked(&bank.state);
            for (e, packed) in ids.into_iter().zip(built) {
                let slot = bank.take_slot(&mut state, &[], &mut None)?;
                bank.write(&mut state, slot, &packed, device);
                state.table.insert(e, Arc::new(slot));
                add(
                    &bank.store.shared().device_resident_bytes,
                    bank.layout.bytes() as u64,
                );
            }
        }
        device
            .sync()
            .map_err(|e| err(format!("layer {}: uploading warm experts: {e}", bank.il)))
    }
}

impl TieredBank {
    /// A slot for a new expert: a free one, else the one of the table's
    /// victim (never an expert in `keep`, the ascending experts the current
    /// pass computes), which leaves the table.
    fn take_slot(
        &self,
        state: &mut TierState,
        keep: &[u32],
        heat: &mut Option<Vec<u32>>,
    ) -> Result<usize, CucaError> {
        if let Some(slot) = state.free.pop() {
            return Ok(slot);
        }
        let shared = self.store.shared();
        let heat = heat.get_or_insert_with(|| shared.heat_snapshot(self.il));
        match state.table.victim(heat, keep) {
            Some(victim) if keep.binary_search(&victim).is_err() => {
                let slot = state
                    .table
                    .remove(victim)
                    .ok_or_else(|| err("the device tier lost its victim"))?;
                sub(&shared.device_resident_bytes, self.layout.bytes() as u64);
                Ok(*slot)
            }
            _ => Err(err(format!(
                "layer {}: no device slot free for a new expert",
                self.il
            ))),
        }
    }

    /// Write `packed` into `slot` of the pool.
    fn write(&self, state: &mut TierState, slot: usize, packed: &PackedExpert, device: &Device) {
        if let Some(pool) = state.pool.take() {
            state.pool = Some(mk::write_slot(
                pool,
                packed.upload(device),
                slot * self.layout.words,
            ));
        }
    }

    /// The experts' output of one pass; see [`GpuExpertBank::run`].
    ///
    /// The pass computes the experts the router picked in groups of at most
    /// `device_slots` experts (one group unless a long prompt needs more
    /// experts than the pool holds): the pool's hits first, then misses
    /// loaded in ascending order into free slots or the victims' slots. The
    /// kernels write every (token, expert) result into one scratch and sum it
    /// at the end in expert order, so the grouping does not change a bit.
    fn run(
        &self,
        f: Tensor<2>,
        route: Tensor<1>,
        call: &dyn Fn(usize, bool) -> MoeCall,
        device: &Device,
        clamp: f32,
    ) -> Result<Tensor<2>, CucaError> {
        let c = call(0, false);
        let (t, k, n_embd, n_expert) = (c.tokens, c.n_used, c.slot.down.rows, c.n_expert);
        let route_host = read_f32(route.clone(), "routing")?;
        let routing = routing_of(&route_host, t, k, n_expert);
        let expert_of: Vec<usize> = route_host.iter().take(t * k).map(|&e| e as usize).collect();
        let shared = self.store.shared();
        shared.record(self.il, &routing, t);
        let needed: Vec<u32> = routing
            .per_expert
            .iter()
            .enumerate()
            .filter(|(_, picks)| !picks.is_empty())
            .map(|(e, _)| e as u32)
            .collect();
        add(&shared.lookups, needed.len() as u64);

        let mut state = locked(&self.state);
        let missing: Vec<u32> = needed
            .iter()
            .copied()
            .filter(|&e| !state.table.contains(e))
            .collect();
        add(&shared.device_hits, (needed.len() - missing.len()) as u64);
        let mut lower = self.store.pass(self.il, &missing);
        let mut heat: Option<Vec<u32>> = None;
        let mut pending = needed;
        let mut scratch = Tensor::<2>::empty([t * k, n_embd], device);
        while !pending.is_empty() {
            let mut group: Vec<u32> = pending
                .iter()
                .copied()
                .filter(|&e| state.table.contains(e))
                .collect();
            let room = self.device_slots - group.len();
            let new: Vec<u32> = pending
                .iter()
                .copied()
                .filter(|&e| !state.table.contains(e))
                .take(room)
                .collect();
            group.extend(&new);
            group.sort_unstable();
            for e in new {
                let packed = lower.next(e)?;
                let slot = self.take_slot(&mut state, &group, &mut heat)?;
                self.write(&mut state, slot, &packed, device);
                state.table.insert(e, Arc::new(slot));
                add(&shared.device_resident_bytes, self.layout.bytes() as u64);
            }
            // The pairs of the group, with their slots.
            let mut slots = HashMap::with_capacity(group.len());
            for &e in &group {
                if let Some(slot) = state.table.get(e) {
                    slots.insert(e as usize, *slot);
                }
            }
            let mut list: Vec<i32> = Vec::new();
            for (pair, e) in expert_of.iter().enumerate() {
                if let Some(&slot) = slots.get(e) {
                    list.push(pair as i32);
                    list.push(slot as i32);
                }
            }
            let pairs = list.len() / 2;
            let list = Tensor::<1, Int>::from_data(TensorData::new(list, [2 * pairs]), device);
            let pool = state
                .pool
                .clone()
                .ok_or_else(|| err("the expert pool is being written"))?;
            let c = call(pairs, true);
            let hidden = mk::up_clamped(
                f.clone(),
                route.clone(),
                list.clone(),
                pool.clone(),
                self.tables.clone(),
                &c,
                clamp,
            );
            scratch = mk::down(
                hidden,
                route.clone(),
                list,
                pool,
                self.tables.clone(),
                scratch,
                &c,
            );
            pending.retain(|e| group.binary_search(e).is_err());
        }
        Ok(mk::sum(scratch, &call(t * k, false)))
    }
}

/// Per-layer-embedding block of one layer (Gemma 4).
struct PleLayer {
    inp_gate: Weight,
    proj: Weight,
    post_norm: Tensor<1>,
}

/// Weights of one transformer block.
struct LayerWeights {
    /// The pre-attention norm; `None` when the architecture has no pre-norms.
    attn_norm: Option<Tensor<1>>,
    mixer: Mixer,
    post_attn_norm: Option<Tensor<1>>,
    ffn_norm: Option<Tensor<1>>,
    ffn: FfnWeights,
    post_ffw_norm: Option<Tensor<1>>,
    ple: Option<PleLayer>,
    out_scale: Option<f64>,
    /// The layer's hyper-connection sites.
    #[cfg(feature = "provider-local-deepseek41")]
    hc: Option<Box<hyper::GHc>>,
    /// The layer's gated residual sites
    /// ([`Behavior::gated_residual`](super::arch::Behavior)).
    #[cfg(feature = "provider-local-qwen4")]
    gated: Option<Box<gated::GLayer>>,
    /// The hashed n-gram term of the one layer that has it.
    #[cfg(feature = "provider-local-qwen4")]
    ngram: Option<Box<gated::GNgram>>,
    /// The dense FFN and the norms around both branches of a dual-branch
    /// mixture-of-experts layer ([`Behavior::dual_branch_moe`](super::arch::Behavior),
    /// Gemma 4 26B-A4B).
    dual: Option<Box<GpuDual>>,
}

/// What a [`Behavior::dual_branch_moe`](super::arch::Behavior) layer adds
/// around its routed experts ([`FfnWeights::Moe`], without a shared
/// expert): the dense FFN beside them, read from the layer's pre-FFN norm,
/// and the norms and scales of both branches (the CPU `DualFfn`).
struct GpuDual {
    gate_up: GateUp,
    down: Weight,
    /// `pre_ffw_norm_2`: in front of the routed experts.
    pre_moe: Tensor<1>,
    /// `post_ffw_norm_1`: behind the dense branch.
    post_dense: Tensor<1>,
    /// `post_ffw_norm_2`: behind the routed branch.
    post_moe: Tensor<1>,
    /// `ffn_gate_inp.scale / sqrt(n_embd)`: the weight of the router input's
    /// RMS norm.
    router_norm: Tensor<1>,
    /// `ffn_down_exps.scale`, `[n_expert]`: each expert's multiplier on its
    /// routing weight.
    expert_scale: Tensor<1>,
}

/// Model-level per-layer-embedding weights (Gemma 4).
struct PleWeights {
    proj: Weight,
    proj_norm: Tensor<1>,
}

/// RoPE cos/sin tables of shape `[positions, n_dims / 2]` on the device.
#[derive(Clone)]
struct RopeTable {
    cos: Tensor<2>,
    sin: Tensor<2>,
}

/// One K/V-owning layer's pool on the device: `[n_blocks, n_kv_head,
/// BLOCK_SIZE, head_dim]` keys and values, block `b` holding the positions of
/// the sequences' tables that name it (see [`paged`](super::paged)).
struct KvPool {
    k: Tensor<4>,
    /// `None` for a latent-attention layer, whose value is the leading
    /// columns of its key row: the pool holds one row per position.
    v: Option<Tensor<4>>,
    /// The index rows of a block-sparse attention layer.
    #[cfg(feature = "provider-local-qwen4")]
    index: Option<gated::IndexPool>,
}

/// The pool of every layer (`None` for layers that share another layer's
/// pool and layers without attention).
type KvLayers = Vec<Option<KvPool>>;

impl KvPool {
    /// The pool with new rows written: each of `writes` puts rows `base +
    /// w.off ..` of `k` (and of `v`, for a pool that holds values), both
    /// `[1, n_kv, rows, width]`, into rows `w.r0..w.r1` of block `w.block`.
    /// It takes the pool by value so that the assignments own the only
    /// handle to its tensors and write in place.
    fn write(
        mut self,
        writes: &[BlockWrite],
        base: usize,
        k: &Tensor<4>,
        v: Option<&Tensor<4>>,
    ) -> Self {
        let [_, n_kv, _, width] = self.k.dims();
        let mut values = self.v.take();
        for w in writes {
            let at = [w.block..w.block + 1, 0..n_kv, w.r0..w.r1, 0..width];
            let (from, rows) = (base + w.off, w.r1 - w.r0);
            self.k = self
                .k
                .slice_assign(at.clone(), k.clone().narrow(2, from, rows));
            values = match (values, v) {
                (Some(pool), Some(v)) => {
                    Some(pool.slice_assign(at, v.clone().narrow(2, from, rows)))
                }
                (pool, _) => pool,
            };
        }
        self.v = values;
        self
    }

    /// The rows `writes` name, the inverse of [`KvPool::write`] for one
    /// sequence: keys and values (none for a pool that holds no values) as
    /// `[1, n_kv, rows, width]`, the rows of the blocks one after the other.
    fn read(&self, writes: &[BlockWrite]) -> (Tensor<4>, Option<Tensor<4>>) {
        let rows = |pool: &Tensor<4>| {
            let mut parts: Vec<Tensor<4>> = writes
                .iter()
                .map(|w| {
                    pool.clone()
                        .narrow(0, w.block, 1)
                        .narrow(2, w.r0, w.r1 - w.r0)
                })
                .collect();
            if parts.len() == 1 {
                parts.swap_remove(0)
            } else {
                Tensor::cat(parts, 2)
            }
        };
        (rows(&self.k), self.v.as_ref().map(rows))
    }
}

/// Take the pool of layer `il` out of `kv`; put it back after [`KvPool::write`].
fn take_pool(kv: &mut KvLayers, il: usize) -> Result<KvPool, CucaError> {
    kv.get_mut(il)
        .and_then(Option::take)
        .ok_or_else(|| err(format!("layer {il} owns no K/V cache")))
}

/// What a pass over the layers of one load produced.
enum Ran {
    /// The last layer of the model ran: the logits and hidden rows.
    Done(Vec<Forward>),
    /// The layers after the range run elsewhere: what the next stage starts
    /// from.
    Rows {
        /// The residual stream `[rows, width]`.
        hidden: Vec<f32>,
        /// The pre weights `[rows, streams]` (hyper-connection models).
        pre: Option<Vec<f32>>,
        /// The per-layer inputs, when this stage computed them.
        per_layer: Option<Vec<f32>>,
        /// The new rows of the layers a later stage reads.
        kv: Vec<MirrorRows>,
    },
}

/// The RoPE rows of the new positions: `[1, 1, t, n_dims / 2]`.
struct RopeRows {
    cos: Tensor<4>,
    sin: Tensor<4>,
}

/// Rows `r0..r1` of one block a pass writes, the new rows `off..off + (r1 -
/// r0)` of the call.
struct BlockWrite {
    block: usize,
    r0: usize,
    r1: usize,
    off: usize,
}

/// How a pass reads the visible positions of one window group.
enum BlockRead {
    /// A single query row: the decode kernel reads the blocks in place.
    /// `table` is `[1, n]` ids of the blocks from the one holding the first
    /// visible position, `range` the visible `lo`, `hi` relative to it.
    Decode {
        table: Box<Tensor<2, Int>>,
        range: Box<Tensor<1, Int>>,
    },
    /// Several rows: `idx` the same ids gathered into one contiguous view,
    /// of which rows `skip..skip + len` are visible.
    Gather {
        idx: Box<Tensor<1, Int>>,
        skip: usize,
        len: usize,
    },
    /// A single query row of a decode step whose sequences all read in one
    /// launch (see [`StackedDecode`]): the block ids of `Decode` and its
    /// `range`, still on the host.
    Rows { ids: Vec<i32>, range: [i32; 2] },
}

/// What a pass does with the blocks of one window group, shared by its
/// layers.
struct GroupBlocks {
    writes: Vec<BlockWrite>,
    read: BlockRead,
    /// The pool row (`block * 16 + row`) of every row the pass writes, when
    /// it writes at most [`MAX_VERIFY_ROWS`](super::cpu::MAX_VERIFY_ROWS)
    /// rows: where [`paged_kernel::attn_prep`] puts their keys and values
    /// (the pass uploads every sequence's at once, [`Pass::dests`]).
    dest: Option<Vec<i32>>,
}

/// The positions and blocks one pass touches in one window group.
struct BlockRows<'a> {
    /// The sequence's block table of the group.
    table: &'a [u32],
    /// Blocks of the group's pools.
    n_blocks: usize,
    /// First new position and number of new rows.
    start: usize,
    t: usize,
    /// Visible positions `lo..hi`.
    lo: usize,
    hi: usize,
    /// The window of the group's layers: a row sees the `window` positions
    /// up to its own.
    window: Option<usize>,
    /// Whether the pass writes its rows (a drafter's does not).
    write: bool,
    /// Keep a single row's blocks as host ids ([`BlockRead::Rows`]) for a
    /// stacked decode launch instead of uploading them.
    stack: bool,
}

impl BlockRows<'_> {
    /// The block writes and the read of the pass.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when the table does not reach the visible
    /// positions or holds no block (a released or out-of-pool id) for one of
    /// them.
    fn view(&self, device: &Device) -> Result<GroupBlocks, CucaError> {
        let Self {
            table,
            n_blocks,
            start,
            t,
            lo,
            hi,
            window,
            write,
            stack,
        } = *self;
        let first = lo / BLOCK_SIZE;
        let last = (hi - 1) / BLOCK_SIZE;
        let ids = table.get(first..=last).ok_or_else(|| {
            err(format!(
                "the block table holds {} blocks but positions {lo}..{hi} need block {last}",
                table.len()
            ))
        })?;
        if let Some(at) = ids
            .iter()
            .position(|&b| b == NO_BLOCK || b as usize >= n_blocks)
        {
            return Err(err(format!(
                "position {} of the block table has no block (entry {}, pool of {n_blocks})",
                (first + at) * BLOCK_SIZE,
                ids[at]
            )));
        }
        let mut writes = Vec::new();
        if write {
            for bi in start / BLOCK_SIZE..=(start + t - 1) / BLOCK_SIZE {
                let from = start.max(bi * BLOCK_SIZE);
                let to = (start + t).min((bi + 1) * BLOCK_SIZE);
                writes.push(BlockWrite {
                    block: ids[bi - first] as usize,
                    r0: from - bi * BLOCK_SIZE,
                    r1: to - bi * BLOCK_SIZE,
                    off: from - start,
                });
            }
        }
        // The pool row of every written row of a short call.
        let dest = (write && t <= super::cpu::MAX_VERIFY_ROWS).then(|| {
            // Pool rows are below the pool size, which fits an i32.
            writes
                .iter()
                .flat_map(|w| (w.r0..w.r1).map(move |r| (w.block * BLOCK_SIZE + r) as i32))
                .collect()
        });
        // Block ids are below the pool size, which fits an i32.
        let ids: Vec<i32> = ids.iter().map(|&b| b as i32).collect();
        let n = ids.len();
        let skip = lo - first * BLOCK_SIZE;
        let read = if t == 1 && stack {
            BlockRead::Rows {
                ids,
                range: [skip as i32, (hi - first * BLOCK_SIZE) as i32],
            }
        } else if t <= super::cpu::MAX_VERIFY_ROWS {
            // A decode row, or the rows of a verification call: each attends
            // through the decode kernel over the positions up to its own,
            // exactly as a decode step at its position would.
            let base = first * BLOCK_SIZE;
            let mut table = Vec::with_capacity(t * n);
            let mut range = Vec::with_capacity(2 * t);
            for p in hi - t..hi {
                let row_lo = window.map_or(lo, |w| p.saturating_sub(w - 1).max(lo));
                table.extend_from_slice(&ids);
                range.extend([(row_lo - base) as i32, (p + 1 - base) as i32]);
            }
            BlockRead::Decode {
                table: Box::new(Tensor::from_data(TensorData::new(table, [t, n]), device)),
                range: Box::new(Tensor::from_data(TensorData::new(range, [2 * t]), device)),
            }
        } else {
            BlockRead::Gather {
                idx: Box::new(Tensor::from_data(TensorData::new(ids, [n]), device)),
                skip,
                len: hi - lo,
            }
        };
        Ok(GroupBlocks { writes, read, dest })
    }
}

/// The visible range, mask and blocks of the layers with one window.
struct MaskInput {
    window: Option<usize>,
    /// `[1, 1, t, hi - lo]`; `None` for a single query, which sees every key.
    mask: Option<Tensor<4>>,
    /// `None` when no K/V group has this window (a layer without
    /// attention).
    blocks: Option<GroupBlocks>,
}

/// Where a pass finds its blocks.
enum PassKv<'a> {
    /// The target's own pass: the sequence's tables, one per group of the
    /// layout.
    Trunk {
        layout: &'a KvLayout,
        tables: &'a [BlockTable],
    },
    /// A drafter's: the target's pools, read-only.
    #[cfg(feature = "provider-local-drafters")]
    Drafter(&'a GpuExtKv),
}

/// One sequence of a pass as [`Weights::pass`] takes it: `t` rows at
/// positions `start..`, advancing recurrent-state slot `slot`.
struct PassSeq<'a> {
    start: usize,
    t: usize,
    slot: usize,
    kv: PassKv<'a>,
    /// The RoPE position of every cache position up to the rows' end, when
    /// it is not the position itself: the slots of a prediction head's own
    /// cache, which hold pairs whose indices may skip.
    rope: Option<&'a [u32]>,
}

/// What a pass knows about one of its sequences.
struct SeqPass {
    /// First row among the pass's rows, and the row count.
    off: usize,
    t: usize,
    /// Position of the first row.
    #[cfg(feature = "provider-local-qwen4")]
    start: usize,
    /// The RoPE positions of the cache positions `from..start + t`, when
    /// they are not the positions themselves ([`PassSeq::rope`]): `from`
    /// reaches back to the first member of a sparse-attention group the rows
    /// complete.
    #[cfg(feature = "provider-local-qwen4")]
    rope: Option<(usize, Vec<u32>)>,
    /// The recurrent-state slot (hybrid models).
    slot: usize,
    /// One entry per distinct layer window.
    masks: Vec<MaskInput>,
    /// The sequence's block tables, one per group of the layout; empty
    /// unless a layer attends sparsely.
    #[cfg(feature = "provider-local-qwen4")]
    tables: Vec<BlockTable>,
}

impl SeqPass {
    /// The RoPE position of cache position `p` (at least the `from` of
    /// [`SeqPass::rope`]).
    #[cfg(feature = "provider-local-qwen4")]
    fn rope_pos(&self, p: usize) -> usize {
        match &self.rope {
            Some((from, at)) => at[p - from] as usize,
            None => p,
        }
    }

    /// The mask and the block view of the layers of `window`.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when no K/V group has this window.
    fn visible(
        &self,
        il: usize,
        window: Option<usize>,
    ) -> Result<(&MaskInput, &GroupBlocks), CucaError> {
        let visible = self
            .masks
            .iter()
            .find(|m| m.window == window)
            .ok_or_else(|| err(format!("layer {il}: no attention mask for its window")))?;
        let blocks = visible.blocks.as_ref().ok_or_else(|| {
            err(format!(
                "layer {il}: the sequence has no block table for its window"
            ))
        })?;
        Ok((visible, blocks))
    }
}

/// The blocks of every sequence of a decode step for one window, ready for
/// one launch of the decode kernel: `table` `[sequences, width]` block ids
/// (a row per sequence, padded) and `range` `[sequences * 2]` visible `lo`,
/// `hi`.
struct StackedDecode {
    window: Option<usize>,
    table: Tensor<2, Int>,
    range: Tensor<1, Int>,
}

/// What one forward pass shares between its layers.
struct Pass {
    /// New rows, all sequences'.
    t: usize,
    /// Per-layer inputs of the Gemma 4 per-layer embeddings,
    /// `[t, n_layer, ple_dim]`.
    ple: Option<Tensor<3>>,
    /// One entry per [`Hparams::ropes`] entry, the rows of every sequence
    /// one after the other.
    ropes: Vec<RopeRows>,
    /// Per-row query scale, when a row is past the scaling length.
    q_scale: Option<Tensor<4>>,
    /// The sequences, in row order.
    seqs: Vec<SeqPass>,
    /// Empty unless every sequence is one query row (and there are several):
    /// then one entry per window with K/V blocks, replacing the sequences'
    /// own reads.
    stacked: Vec<StackedDecode>,
    /// Per window with K/V blocks whose sequences all write at most
    /// [`MAX_VERIFY_ROWS`](super::cpu::MAX_VERIFY_ROWS) rows: the pool row
    /// of every row of the pass, in row order (`[t]`, see
    /// [`GroupBlocks::dest`]).
    dests: Vec<(Option<usize>, Tensor<1, Int>)>,
    /// The n-gram table rows of every row, `[t, width]`, when the load holds
    /// the n-gram layer.
    #[cfg(feature = "provider-local-qwen4")]
    ngram: Option<Tensor<2>>,
    /// The block layout the sequences' tables follow, when a layer attends
    /// sparsely.
    #[cfg(feature = "provider-local-qwen4")]
    qsa_layout: Option<KvLayout>,
    /// Each sequence's first row and row count, `[2 * seqs]`, when the
    /// model has delta-net layers and the pass has several sequences of at
    /// most [`delta_kernel::SCAN_ROWS`] rows: their recurrences then run as
    /// one launch ([`DeltaWeights::step_seqs`]).
    delta_rows: Option<Tensor<1, Int>>,
}

impl Pass {
    /// The pool rows of the pass's rows in the window group `window`
    /// ([`Pass::dests`]).
    fn dest(&self, window: Option<usize>) -> Option<Tensor<1, Int>> {
        self.dests
            .iter()
            .find(|(w, _)| *w == window)
            .map(|(_, dest)| dest.clone())
    }
}

/// The final norm of a model: an RMSNorm, or the head site of a
/// gated-residual model.
enum GFinalNorm {
    Rms(Tensor<1>),
    #[cfg(feature = "provider-local-qwen4")]
    Gated(gated::GSite),
}

/// The final norm and the LM head, held by the first shard only.
struct Head {
    norm: GFinalNorm,
    lm_head: Weight,
    /// Whether `lm_head` is the token embedding (no `output.weight`).
    #[cfg(feature = "provider-local-drafters")]
    tied: bool,
    /// The ids `tokenizer.ggml.suppress_tokens` names, as the words of the
    /// device greedy pick's mask ([`greedy_kernel::mask_words`]); `None`
    /// when there are none ([`GpuTransformer::set_suppressed`]).
    suppress: Option<Tensor<1, Int>>,
    /// Any int tensor: what a greedy pick without a mask or an id list reads.
    none: Tensor<1, Int>,
}

/// Everything read-only during a forward pass: the weights of one device (one
/// shard of a tensor-parallel model, see [`tp`]; the whole model on one
/// device), with the hyperparameters as that shard sees them (its own head
/// counts).
struct Weights {
    hp: Hparams,
    device: Device,
    ple: Option<PleWeights>,
    /// The layers `first..end`: a model offloaded in part to the CPU or to
    /// other machines (see [`split`](super::split)) holds some layers only.
    layers: Vec<LayerWeights>,
    /// Index of the first layer in `layers` (0 unless the first layers run
    /// elsewhere).
    first: usize,
    /// One past the last layer this device runs (`hp.n_layer` unless the
    /// last layers run elsewhere).
    end: usize,
    /// `None` on every shard but the first.
    head: Option<Head>,
    ropes: Vec<RopeTable>,
    /// The hyper-connection path's model-level weights.
    #[cfg(feature = "provider-local-deepseek41")]
    hyper: Option<hyper::HyperWeights>,
    /// The n-gram table, when this load holds the n-gram layer.
    table: Option<Arc<dyn RowSource>>,
}

/// One sequence's recurrent state: every delta-net layer's state (`None` for
/// attention layers), the n-gram layer's convolution history and the
/// position it sits at (where the sequence's next forward call must start).
/// Device tensors are immutable values, so a pass builds the next state and
/// a [`GpuSnapshot`] is just more handles to the current one.
struct DeltaSlot {
    len: usize,
    layers: Vec<Option<DeltaState>>,
    /// The last `history()` normed n-gram rows `[history, S * D]`, when the
    /// model has an n-gram layer.
    ngram: Option<Tensor<2>>,
    /// The verify record of the slot's last forward call, when that call
    /// was a verification (`Want::All` over `2..=MAX_VERIFY_ROWS` rows).
    verify: Option<VerifyRecord>,
}

/// What a verification call leaves so that [`GpuTransformer::rewind`] can
/// return its slot to any position inside it: the call's first position and
/// row count, per delta-net layer the state before the call and the call's
/// projected inputs ([`DeltaInputs`]), and the n-gram history before the
/// call with the call's new normed rows. Every entry is a handle to a tensor
/// the call computed anyway, so recording costs no copy; the record lives
/// until the slot's next forward call.
struct VerifyRecord {
    first: usize,
    rows: usize,
    layers: Vec<Option<DeltaInputs>>,
    ngram: Option<(Tensor<2>, Tensor<2>)>,
}

impl VerifyRecord {
    /// An empty record of a call of `rows` rows at `first` over `n_layer`
    /// layers; the layers fill it as they run.
    fn new(first: usize, rows: usize, n_layer: usize) -> Self {
        Self {
            first,
            rows,
            layers: (0..n_layer).map(|_| None).collect(),
            ngram: None,
        }
    }
}

/// One delta-net layer's share of a [`VerifyRecord`]: the state before the
/// call and the call's `[q | k | v]`, `z` and `[beta | alpha]` rows
/// ([`DeltaWeights::project`]), which [`DeltaWeights::step`] runs again over
/// the first rows on a rollback.
struct DeltaInputs {
    before: DeltaState,
    mixed: Tensor<2>,
    z: Tensor<2>,
    ba: Tensor<2>,
}

/// The recurrent state of a hybrid model at one position: a handle to every
/// delta-net layer's state tensors (`None` for attention layers) and to the
/// n-gram history, taken by [`GpuTransformer::snapshot`] and put back by
/// [`GpuTransformer::restore`]. Free to take (the tensors are immutable) and
/// sized by the state alone.
pub(crate) struct GpuSnapshot {
    layers: Vec<Option<DeltaState>>,
    ngram: Option<Tensor<2>>,
}

impl GpuSnapshot {
    /// Bytes of f32 state the snapshot keeps alive on the device.
    pub(crate) fn bytes(&self) -> usize {
        let delta: usize = self
            .layers
            .iter()
            .flatten()
            .map(|d| (d.conv.shape().num_elements() + d.s.shape().num_elements()) * 4)
            .sum();
        delta
            + self
                .ngram
                .as_ref()
                .map_or(0, |n| n.shape().num_elements() * 4)
    }
}

/// A loaded model on a GPU with its K/V cache; see the module docs.
pub(crate) struct GpuTransformer {
    /// The weights of every shard, shard 0 (the `device` of the load, which
    /// also holds the LM head) first; never empty.
    weights: Vec<Weights>,
    /// The sum of the shards' partial layer outputs.
    collective: Collective,
    context_length: usize,
    vocab: usize,
    /// Behind a lock because a drafter reads embedding rows through a shared
    /// reference to the target while the table seeks in its file.
    embed: Mutex<RowTable>,
    ple_table: Option<RowTable>,
    /// The K/V pool of every K/V-owning layer, per shard.
    kv: Vec<KvLayers>,
    /// The groups of the pools and their sizes.
    layout: KvLayout,
    /// The implicit sequence of the unit tests.
    #[cfg(test)]
    solo: Solo,
    /// The tokens of the implicit sequence (engram history).
    #[cfg(test)]
    solo_ids: Vec<u32>,
    /// The recurrent state of every sequence slot of a hybrid model
    /// (`Sizing::max_sequences` of them; none for an attention-only model).
    slots: Vec<DeltaSlot>,
    /// The zero state of every delta-net layer, shared by every empty slot.
    zero: Vec<Option<DeltaState>>,
    /// The zero n-gram history, shared by every empty slot.
    zero_ngram: Option<Tensor<2>>,
    /// The model has delta-net layers.
    hybrid: bool,
    /// The pools and compressor state of a hyper-connection model.
    #[cfg(feature = "provider-local-deepseek41")]
    hyper: Option<hyper::HyperState>,
    /// The layers this load runs.
    range: LayerRange,
    /// The K/V-owning layers of the range that a later stage reads
    /// ([`StagePart::export`]).
    export: Vec<usize>,
    /// The layers before the range whose pools this load mirrors
    /// ([`StagePart::mirror`]).
    mirror: Vec<usize>,
    /// Counters and heat of the expert tiers, with `ExpertPlacement::Tiered`.
    tiers: Option<Arc<TierShared>>,
    /// The launch-info trim of the load's HIP and CUDA devices.
    launch_info: LaunchInfo,
}

/// Wait for `device`'s queued work, then hand the pages no live tensor uses
/// back to the driver. burn keeps freed pages in its pools for reuse, so a
/// dropped model's device memory stays reserved by the process unless it is
/// returned here.
fn return_device_memory(device: &Device) {
    // Best effort: a lost device fails the wait, and dropping must not fail.
    let _ = device.sync();
    device.memory_cleanup();
}

/// Passes between two trims of [`LaunchInfo`]. With 32, Gemma 4 E2B Q4_0 on a
/// Radeon AI PRO R9700 (ROCm) decodes requests of shuffled prompt lengths at
/// a flat 176-181 tokens/s (about 176 with 64, 172 with 128); the trims cost
/// about 1.5% when every request repeats one prompt (183 instead of 186).
const LAUNCH_INFO_PASSES: u32 = 32;

/// Empties the launch-info cache of the devices whose runtime keeps it among
/// the tensors, every [`LAUNCH_INFO_PASSES`] passes.
///
/// CubeCL 0.11's HIP and CUDA runtimes keep the info buffer (shapes, strides,
/// scalars) of every distinct launch for reuse, up to 4,096 per stream,
/// evicted least recently used, in the pool that also serves every
/// allocation of at most 64 KiB, so every decode activation. Every new prompt
/// length and every new position adds entries, and each reservation in that
/// pool coalesces and scans all the slices of its page: with a page full of
/// cached entries the host spends more time there than the device computes.
/// On ROCm, Gemma 4 E2B decoding fell from about 180 to 27 tokens/s
/// within 30 requests of distinct prompt lengths; at 43 tokens/s a 23 ms
/// step held 4.9 ms of device work. `Device::memory_cleanup` empties the
/// cache and returns the pages no tensor uses. wgpu (Vulkan, Metal) keeps
/// launch info in a memory of its own, at most 512 entries, and is left
/// alone. CubeCL's main branch moves the info out of the tensor pools
/// (tracel-ai/cubecl#2420), which makes this unnecessary.
struct LaunchInfo {
    /// The HIP and CUDA devices of the load, each once.
    devices: Vec<Device>,
    /// Passes since the last trim.
    passes: u32,
}

impl LaunchInfo {
    /// The trim of the devices of `locals` (opened as `devices`, in the same
    /// order) that run on HIP or CUDA.
    fn new(locals: &[LocalDevice], devices: &[Device]) -> Self {
        let mut trimmed: Vec<Device> = Vec::new();
        for (local, device) in locals.iter().zip(devices) {
            if matches!(local, LocalDevice::Rocm(_) | LocalDevice::Cuda(_))
                && !trimmed.contains(device)
            {
                trimmed.push(device.clone());
            }
        }
        Self {
            devices: trimmed,
            passes: 0,
        }
    }

    /// Count a pass, emptying the caches at every [`LAUNCH_INFO_PASSES`]th.
    /// Called before the pass enqueues its work, so the cleanup's wait for
    /// the stream finds at most the previous pass's tail.
    fn pass(&mut self) {
        if self.devices.is_empty() || !count_pass(&mut self.passes) {
            return;
        }
        for device in &self.devices {
            device.memory_cleanup();
        }
    }
}

/// Count a pass in `passes`: true, with the count back at 0, at every
/// [`LAUNCH_INFO_PASSES`]th.
fn count_pass(passes: &mut u32) -> bool {
    *passes += 1;
    if *passes < LAUNCH_INFO_PASSES {
        return false;
    }
    *passes = 0;
    true
}

impl Drop for GpuTransformer {
    fn drop(&mut self) {
        // The communication server first: it holds the devices' streams.
        self.collective.close();
        for kv in &mut self.kv {
            kv.clear();
        }
        self.slots.clear();
        self.zero.clear();
        for weights in &mut self.weights {
            weights.release();
        }
        // Every distinct device once: shards may share one.
        let mut returned: Vec<&Device> = Vec::with_capacity(self.weights.len());
        for weights in &self.weights {
            if !returned.contains(&&weights.device) {
                return_device_memory(&weights.device);
                returned.push(&weights.device);
            }
        }
    }
}

impl Weights {
    /// Drop the device tensors, so that [`return_device_memory`] finds their
    /// pages free.
    fn release(&mut self) {
        self.layers.clear();
        self.ple = None;
        self.head = None;
        self.ropes.clear();
    }

    /// The final norm (or the head site) over the residual rows `x`.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] on a shard that holds no LM head.
    fn final_norm(&self, x: Tensor<2>) -> Result<Tensor<2>, CucaError> {
        Ok(match &self.head_parts()?.norm {
            GFinalNorm::Rms(w) => rms(x, Some(w), self.hp.eps),
            #[cfg(feature = "provider-local-qwen4")]
            GFinalNorm::Gated(site) => {
                let spec = self
                    .hp
                    .gated
                    .ok_or_else(|| err("a head site without a gated residual spec"))?;
                site.mix(x, spec, self.hp.eps).0
            }
        })
    }

    /// The final norm and the LM head.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] on a shard that holds none.
    fn head_parts(&self) -> Result<&Head, CucaError> {
        self.head
            .as_ref()
            .ok_or_else(|| err("this tensor-parallel shard holds no LM head"))
    }

    /// Read the weights of the model `hp` describes (as it is in the file)
    /// that shard `tp` holds through `reader` (onto the reader's device):
    /// the layers (each cut to the shard's slice, see [`tp`]), on the first
    /// shard the final norm and the LM head (`output.weight`, else the token
    /// embedding), the per-layer-embedding projection and the RoPE tables.
    /// The result's `hp` is the shard's (its own head counts). The K/V pools
    /// and the recurrent states are the caller's ([`alloc_pools`]): a
    /// drafter has none, it reads the target's.
    /// With `tiers`, the experts of the MoE layers stay in the file (their
    /// banks hold the tiers) instead of being read.
    fn load(
        reader: &mut WeightReader<'_>,
        hp: &Hparams,
        tp: Tp,
        context_length: usize,
        tiers: Option<&TierPlan>,
        range: LayerRange,
        engram: Option<Arc<dyn RowSource>>,
    ) -> Result<Self, CucaError> {
        let content = reader.content;
        let device = reader.device.clone();
        let n_embd = hp.n_embd;
        let head = if tp.shard == 0 && range.end == hp.n_layer {
            let vocab = *tensor_info(content, name::TOKEN_EMBD)?
                .shape
                .dims()
                .first()
                .ok_or_else(|| err(format!("tensor `{}`: scalar", name::TOKEN_EMBD)))?;
            let head = if content.tensor_infos.contains_key(name::OUTPUT) {
                name::OUTPUT
            } else {
                name::TOKEN_EMBD
            };
            Some(Head {
                lm_head: reader.matrix(head, vocab, n_embd)?,
                #[cfg(feature = "provider-local-drafters")]
                tied: head == name::TOKEN_EMBD,
                #[cfg(feature = "provider-local-qwen4")]
                norm: if hp.behavior.gated_residual {
                    GFinalNorm::Gated(gated::load_head_site(
                        reader,
                        hp,
                        [
                            name::OUTPUT_HC_NORM,
                            name::OUTPUT_HC_DOWN,
                            name::OUTPUT_HC_UP,
                        ],
                    )?)
                } else {
                    GFinalNorm::Rms(reader.vector(name::OUTPUT_NORM, n_embd)?)
                },
                #[cfg(not(feature = "provider-local-qwen4"))]
                norm: GFinalNorm::Rms(reader.vector(name::OUTPUT_NORM, n_embd)?),
                suppress: None,
                none: Tensor::<1, Int>::zeros([1], &device),
            })
        } else {
            None
        };
        let ple = match hp.ple_dim.filter(|_| range.first == 0) {
            Some(dim) => {
                let row_len = hp.n_layer * dim;
                Some(PleWeights {
                    proj: reader.matrix(name::PER_LAYER_MODEL_PROJ, row_len, n_embd)?,
                    proj_norm: reader.vector(name::PER_LAYER_PROJ_NORM, dim)?,
                })
            }
            None => None,
        };

        let ropes = build_rope_tables(content, hp, context_length)?
            .into_iter()
            .map(|t| {
                let shape = [context_length, t.half];
                RopeTable {
                    cos: Tensor::from_data(TensorData::new(t.cos, shape), &device),
                    sin: Tensor::from_data(TensorData::new(t.sin, shape), &device),
                }
            })
            .collect();

        let mut layers = Vec::with_capacity(range.len());
        for il in range.first..range.end {
            let spec = &hp.layers[il];
            let layout = LayerLayout::read(hp, il, spec, content)?;
            layers.push(load_layer(reader, hp, tp, il, spec, &layout, tiers)?);
        }
        Ok(Self {
            hp: tp.local_hparams(hp),
            device,
            ple,
            layers,
            first: range.first,
            end: range.end,
            head,
            ropes,
            #[cfg(feature = "provider-local-deepseek41")]
            hyper: hp
                .hyper
                .map(|spec| hyper::HyperWeights::new(hp, spec, engram.clone())),
            table: engram.filter(|_| hp.ngram.as_ref().is_some_and(|ng| range.contains(ng.layer))),
        })
    }
}

/// Run `load`, whose device allocations (weights and K/V pools, which live as
/// long as the model) are served by burn's persistent pool: exact-fit slices.
/// The default pool carves every allocation from pages sized to the largest
/// one it has served, so a layer-by-layer upload of expert pools of unequal
/// sizes strands the tail of each page (0.7 GB of a 10 GB model) and a
/// nearly full card fails on the last layers.
fn persistent<I: Send, T: Send>(device: &Device, input: I, load: impl Fn(I) -> T + Send) -> T {
    device.memory_persistent_allocations(input, load)
}

/// Wait for `devices`' queued uploads and fail if one did not land. Uploads
/// queue: a failed one (out of device memory) would otherwise surface at the
/// first read of a forward pass, long after the load reported success.
fn finish_upload<'a>(devices: impl IntoIterator<Item = &'a Device>) -> Result<(), CucaError> {
    for device in devices {
        device.sync().map_err(|e| {
            err(format!(
                "the device failed while the model loaded (most likely out of memory: lower `context_length` or `batching.kv_tokens`): {e}"
            ))
        })?;
    }
    Ok(())
}

/// The K/V pool of every K/V-owning layer of `hp`, zeroed on `device`, `[n_blocks,
/// n_kv_head, BLOCK_SIZE, head_dim]` with the block count of the layer's group
/// in `layout`; `None` for the layers that share another layer's pool or have
/// no attention.
///
/// # Errors
///
/// [`CucaError::Provider`] when an owning layer belongs to no group of
/// `layout`.
fn alloc_pools(
    hp: &Hparams,
    layout: &KvLayout,
    device: &Device,
    range: LayerRange,
    mirror: &[usize],
) -> Result<KvLayers, CucaError> {
    let mut kv: KvLayers = Vec::with_capacity(hp.n_layer);
    for (il, spec) in hp.layers.iter().enumerate() {
        // A hyper-connection model keeps its pools in `hyper::HyperState`.
        if hp.behavior.compressed_attention {
            kv.push(None);
            continue;
        }
        // A layer before `first` runs elsewhere; only the pools of those
        // whose K/V a later layer reads exist here (see [`StagePart::mirror`]).
        if (!range.contains(il) && !mirror.contains(&il)) || !spec.owns_kv(il) {
            kv.push(None);
            continue;
        }
        let blocks = layout.layer_group[il]
            .map(|g| layout.blocks[g])
            .ok_or_else(|| err(format!("layer {il} owns K/V but belongs to no block group")))?;
        let shape = [blocks, spec.n_kv_head, BLOCK_SIZE, spec.head_dim];
        #[cfg(feature = "provider-local-qwen4")]
        let index = match spec.qsa {
            Some(q) => {
                let g = layout.csa_group[il].ok_or_else(|| {
                    err(format!(
                        "layer {il} attends sparsely but has no index group"
                    ))
                })?;
                Some(gated::IndexPool::zeros(layout.blocks[g], q.dim, device))
            }
            None => None,
        };
        kv.push(Some(KvPool {
            k: Tensor::zeros(shape, device),
            v: spec.mla.is_none().then(|| Tensor::zeros(shape, device)),
            #[cfg(feature = "provider-local-qwen4")]
            index,
        }));
    }
    Ok(kv)
}

/// Where every MoE layer's experts live in the file and what one occupies in
/// the RAM and device tiers (its kernel words, see [`SlotLayout`]).
///
/// # Errors
///
/// The loader's errors for missing or malformed expert tensors.
fn tier_layout(
    content: &gguf::Content,
    hp: &Hparams,
    spec: MoeSpec,
    range: LayerRange,
) -> Result<Vec<LayerExperts>, CucaError> {
    let mut layers = Vec::new();
    for (il, layer_spec) in hp
        .layers
        .iter()
        .enumerate()
        .skip(range.first)
        .take(range.len())
    {
        let Ffn::Moe { ff, fused, .. } = LayerLayout::read(hp, il, layer_spec, content)?.ffn else {
            continue;
        };
        layers.push(layer_experts(content, il, spec.n_expert, ff, hp.n_embd, fused)?.0);
    }
    Ok(layers)
}

/// Where the `n_expert` experts of MoE layer `il` (FFN width `ff`, `n_embd`
/// inputs) live in the file, and the slot layout of one on the device;
/// `fused` when the gate and up matrices share one `ffn_gate_up_exps` tensor
/// (per expert, the gate rows then the up rows).
///
/// # Errors
///
/// The loader's errors for missing or malformed expert tensors,
/// [`CucaError::Config`] for rows that are not whole blocks.
fn layer_experts(
    content: &gguf::Content,
    il: usize,
    n_expert: usize,
    ff: usize,
    n_embd: usize,
    fused: bool,
) -> Result<(LayerExperts, SlotLayout), CucaError> {
    let slice = |part: &str, rows, cols| {
        ExpertSlice::read(content, &name::blk(il, part), n_expert, rows, cols)
    };
    let (gate, up) = if fused {
        ExpertSlice::read_fused(
            content,
            &name::blk(il, name::FFN_GATE_UP_EXPS),
            n_expert,
            ff,
            n_embd,
        )?
    } else {
        (
            slice(name::FFN_GATE_EXPS, ff, n_embd)?,
            slice(name::FFN_UP_EXPS, ff, n_embd)?,
        )
    };
    let down = slice(name::FFN_DOWN_EXPS, n_embd, ff)?;
    let layout = SlotLayout::new(n_embd, ff, [gate.dtype, up.dtype, down.dtype])?;
    let layer = LayerExperts {
        il,
        gate,
        up,
        down,
        stored_bytes: layout.bytes(),
    };
    Ok((layer, layout))
}

/// Convert one expert of `layer` from its three matrices' file bytes to the
/// kernels' words, as the resident loader converts it.
fn build_packed_expert(
    layer: &LayerExperts,
    gate: &[u8],
    up: &[u8],
    down: &[u8],
) -> Result<PackedExpert, CucaError> {
    let dtypes = [layer.gate.dtype, layer.up.dtype, layer.down.dtype];
    let layout = SlotLayout::new(layer.gate.cols, layer.gate.rows, dtypes)?;
    let words = mk::pack_expert(&layout, dtypes, gate, up, down)?;
    debug_assert_eq!(words.len(), layout.words);
    Ok(PackedExpert::new(&words))
}

/// The tiers of a tiered model (`ExpertPlacement::Tiered`): the experts of
/// every MoE layer from `first` on located in the file, the device tier's
/// slots and the RAM tier behind it sized by `tiers`; `shared` takes the
/// counters of another store of the same model (the CPU half of an offloaded
/// one).
///
/// # Errors
///
/// [`CucaError::Config`] for a model without experts, a device or RAM budget
/// below `n_used` experts per layer or heat of another shape; the loader's
/// errors for unreadable expert tensors.
fn open_tiers(
    content: &gguf::Content,
    hp: &Hparams,
    tiers: &ExpertTiers,
    range: LayerRange,
    shared: Option<Arc<TierShared>>,
) -> Result<TierPlan, CucaError> {
    let spec = hp.moe.ok_or_else(|| {
        CucaError::Config(format!(
            "expert tiers need a mixture-of-experts model; `{}` has no experts",
            hp.arch.name()
        ))
    })?;
    let layers = tier_layout(content, hp, spec, range)?;
    let per_expert: usize = layers.iter().map(|l| l.stored_bytes).sum();
    let device_slots = tier_slots(
        "device",
        tiers.device_bytes,
        per_expert,
        spec.n_expert,
        spec.n_used,
    )?;
    let shared = shared.unwrap_or_else(|| Arc::new(TierShared::new(hp.n_layer, spec.n_expert)));
    if let Some(heat) = &tiers.warm_from {
        shared.check(heat)?;
    }
    let build: Arc<BuildFn<PackedExpert>> = Arc::new(build_packed_expert);
    let files: Vec<&std::path::Path> = content.files().iter().map(|f| f.path.as_path()).collect();
    let store = ExpertStore::open(
        &files,
        hp.n_layer,
        layers,
        spec.n_expert,
        spec.n_used,
        tiers.ram_bytes,
        true,
        tiers.loader_threads,
        build,
        shared,
    )?;
    Ok(TierPlan {
        store: Arc::new(store),
        device_slots,
    })
}

impl GpuTransformer {
    /// [`GpuTransformer::load_placed`] with every expert resident, one
    /// device and room for one sequence (tests).
    #[cfg(test)]
    pub(crate) fn load(
        content: &gguf::Content,
        context_length: usize,
        device: LocalDevice,
    ) -> Result<Self, CucaError> {
        Self::load_placed(
            content,
            context_length,
            device,
            &[],
            &ExpertPlacement::Resident,
            &Sizing::single(context_length),
            &EngramCache::default(),
        )
    }

    /// Load the model from the GGUF file at `path`, whose index `content`
    /// was read already, onto `device` and, for tensor parallelism (see
    /// [`tp`]), the `shards` after it: with K/V pools and recurrent-state
    /// slots for `sizing` (`context_length` positions per sequence), its
    /// experts placed as `experts` says (`Tiered`: left in the file, see the
    /// module docs). With no `shards` the model runs on `device` alone. A
    /// device may appear several times (`device` and a shard, or two
    /// shards): the model is still split and reduced across them, which
    /// saves no time but exercises the same code.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] when `context_length` is zero or above the
    /// checkpoint maximum, a device is not a GPU compiled into this build,
    /// the `experts` budgets do not fit the model (no experts, a device or
    /// RAM tier below `n_used` experts per layer, heat of another shape) or
    /// the model cannot be split across `1 + shards.len()` devices (checked
    /// before any weight is read, see [`tp::validate`]);
    /// [`CucaError::Provider`] for unsupported or malformed checkpoints and
    /// a device that fails to open; [`CucaError::Io`] when the file cannot
    /// be read.
    pub(crate) fn load_placed(
        content: &gguf::Content,
        context_length: usize,
        device: LocalDevice,
        shards: &[LocalDevice],
        experts: &ExpertPlacement,
        sizing: &Sizing,
        engram: &EngramCache,
    ) -> Result<Self, CucaError> {
        Self::load_part(
            content,
            context_length,
            device,
            shards,
            experts,
            sizing,
            None,
            false,
            engram,
        )
    }

    /// Load the layers `part.range` of the model onto `device`, for layer
    /// offload or a stage of a model spread over machines (see
    /// [`split`](super::split)): `first == 0` embeds the tokens, the layers
    /// before `first` run elsewhere and hand their output to
    /// [`GpuTransformer::forward_stage`], and `end == n_layer` holds the final
    /// norm and the LM head. The K/V pools, recurrent states and expert tiers
    /// cover those layers (and the mirror pools of `part.mirror`) only.
    ///
    /// # Errors
    ///
    /// As [`GpuTransformer::load_placed`]; [`CucaError::Config`] for a range
    /// that is empty or past the model's layers.
    pub(crate) fn load_range(
        content: &gguf::Content,
        context_length: usize,
        device: LocalDevice,
        experts: &ExpertPlacement,
        sizing: &Sizing,
        part: &StagePart,
    ) -> Result<Self, CucaError> {
        Self::load_part(
            content,
            context_length,
            device,
            &[],
            experts,
            sizing,
            Some(part),
            false,
            // A model with an Engram table gets it from `part`.
            &EngramCache::default(),
        )
    }

    /// [`GpuTransformer::load_placed`] with the hosted experts held as f32
    /// (tests): candle's quantized matmul rounds activations to Q8_0, which
    /// the device kernels do not, so the exact reference of the host path.
    #[cfg(test)]
    pub(crate) fn load_host_exact(
        content: &gguf::Content,
        context_length: usize,
        device: LocalDevice,
        experts: &ExpertPlacement,
        sizing: &Sizing,
    ) -> Result<Self, CucaError> {
        Self::load_part(
            content,
            context_length,
            device,
            &[],
            experts,
            sizing,
            None,
            true,
            &EngramCache::default(),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the file, the placement and the part of the model are independent inputs"
    )]
    fn load_part(
        content: &gguf::Content,
        context_length: usize,
        device: LocalDevice,
        shards: &[LocalDevice],
        experts: &ExpertPlacement,
        sizing: &Sizing,
        part: Option<&StagePart>,
        host_exact: bool,
        engram: &EngramCache,
    ) -> Result<Self, CucaError> {
        let hp = read_hparams(content)?;
        if hp.arch.is_drafter() {
            return Err(err(format!(
                "`{}` is a multi-token-prediction drafter, not a standalone model: pass it as the `drafter` of the model it was trained for",
                hp.arch.name()
            )));
        }
        if hp.behavior.dual_branch_moe && hp.moe.is_some() && !shards.is_empty() {
            return Err(CucaError::Config(format!(
                "`{}` checkpoints with experts (the Gemma 4 mixture of experts) do not split across `shards`: run them on one GPU",
                hp.arch.name()
            )));
        }
        if part.is_some() && hp.behavior.gated_residual {
            return Err(CucaError::Config(format!(
                "layer stages of `{}` run on the CPU: set `device \"cpu\"` on this node",
                hp.arch.name()
            )));
        }
        let hybrid = hp.behavior.hybrid_delta_net;
        check_context(&hp, context_length)?;
        let world = 1 + shards.len();
        tp::validate(content, &hp, world, experts)?;
        let locals: Vec<LocalDevice> = std::iter::once(device)
            .chain(shards.iter().copied())
            .collect();
        let devices = locals
            .iter()
            .map(|d| open_device(*d))
            .collect::<Result<Vec<_>, _>>()?;

        // Every shard cuts equal shapes, so one plan serves all.
        let range = part.map_or_else(|| LayerRange::whole(&hp), |p| p.range);
        if range.first >= range.end || range.end > hp.n_layer {
            return Err(CucaError::Config(format!(
                "the layers {}..{} are not part of the {} layers of `{}`",
                range.first,
                range.end,
                hp.n_layer,
                hp.arch.name()
            )));
        }
        let mirror: &[usize] = part.map_or(&[][..], |p| &p.mirror);
        // Tiers without a device tier: the experts stay behind the RAM tier
        // and the CPU computes them.
        let host_tiers = match experts {
            ExpertPlacement::Tiered(t) if t.device_bytes == 0 => {
                if range != LayerRange::whole(&hp) {
                    return Err(CucaError::Config(
                        "experts.device_bytes must be greater than 0 with gpu_layers: host-tiered experts serve a model that runs on one device".into(),
                    ));
                }
                Some(open_expert_store(
                    content,
                    &hp,
                    t,
                    range.first..range.end,
                    None,
                )?)
            }
            _ => None,
        };
        let host = match experts {
            ExpertPlacement::Tiered(_) if host_tiers.is_some() => Some(HostPlan {
                lead: hp.leading_dense,
                n: usize::MAX,
                hp: hp.clone(),
                dequantize: false,
                tiered: host_tiers.clone(),
            }),
            ExpertPlacement::Host { layers } => {
                if hp.moe.is_none() {
                    return Err(CucaError::Config(format!(
                        "host experts need a mixture-of-experts model; `{}` has no experts",
                        hp.arch.name()
                    )));
                }
                Some(HostPlan {
                    lead: hp.leading_dense,
                    n: layers.unwrap_or(usize::MAX),
                    hp: hp.clone(),
                    dequantize: host_exact,
                    tiered: None,
                })
            }
            _ => None,
        };
        let tiers = match experts {
            ExpertPlacement::Resident | ExpertPlacement::Host { .. } => None,
            ExpertPlacement::Tiered(_) if host_tiers.is_some() => None,
            ExpertPlacement::Tiered(t) => Some((
                t,
                open_tiers(content, &hp, t, range, part.and_then(|p| p.shared.clone()))?,
            )),
        };

        let embed = RowTable::open(content, name::TOKEN_EMBD, "embedding table", hp.n_embd)?;
        let vocab = embed.rows;
        let ple_table = match hp.ple_dim.filter(|_| range.first == 0) {
            Some(dim) => Some(RowTable::open(
                content,
                name::PER_LAYER_TOKEN_EMBD,
                "per-layer embedding table",
                hp.n_layer * dim,
            )?),
            None => None,
        };

        let engram_rows = match part.and_then(|p| p.engram.clone()) {
            Some(shared) => Some(shared),
            None => engram::open_table(content, &hp, engram)?,
        };
        let plan = tiers.as_ref().map(|(_, plan)| plan);
        let mut weights: Vec<Weights> = Vec::with_capacity(world);
        for (shard, device) in devices.iter().enumerate() {
            let mut reader = WeightReader::open(content, device, host.clone());
            let tp = Tp { world, shard };
            let loaded = persistent(device, &mut reader, |reader| {
                Weights::load(
                    reader,
                    &hp,
                    tp,
                    context_length,
                    plan,
                    range,
                    engram_rows.clone(),
                )
            });
            weights.push(loaded?);
        }
        if let Some((tiers, plan)) = &tiers
            && let Some(heat) = &tiers.warm_from
        {
            plan.warm(&weights[0], heat)?;
        }

        // The pool layout depends on the layers' windows and K/V sources,
        // which every shard shares; each shard's pools hold its own heads.
        let layout = KvLayout::sized(&weights[0].hp, context_length, sizing);
        let kv = weights
            .iter()
            .map(|w| {
                persistent(&w.device, (), |()| {
                    alloc_pools(&w.hp, &layout, &w.device, range, mirror)
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        #[cfg(test)]
        let solo = Solo::new(&layout);
        #[cfg(feature = "provider-local-deepseek41")]
        let hyper = match &weights[0].hyper {
            Some(_) => Some(hyper::HyperState::new(
                &weights[0].hp,
                &layout,
                &weights[0].device,
                sizing.max_sequences,
                range,
            )?),
            None => None,
        };
        // One zero state per delta-net layer of the range, shared by every
        // empty slot (the states are immutable).
        let zero: Vec<Option<DeltaState>> = weights[0]
            .hp
            .layers
            .iter()
            .enumerate()
            .map(|(il, spec)| {
                spec.delta()
                    .filter(|_| range.contains(il))
                    .map(|d| DeltaState::zeros(d, &weights[0].device))
            })
            .collect();
        // The zero n-gram history, when the range holds the n-gram layer.
        #[cfg(feature = "provider-local-qwen4")]
        let zero_ngram = match (&weights[0].hp.ngram, weights[0].hp.gated) {
            (Some(ng), Some(g)) if range.contains(ng.layer) => Some(Tensor::<2>::zeros(
                [ng.history(), g.streams * weights[0].hp.n_embd],
                &weights[0].device,
            )),
            _ => None,
        };
        #[cfg(not(feature = "provider-local-qwen4"))]
        let zero_ngram = None;
        let slots = if hybrid {
            (0..sizing.max_sequences)
                .map(|_| DeltaSlot {
                    len: 0,
                    layers: zero.clone(),
                    ngram: zero_ngram.clone(),
                    verify: None,
                })
                .collect()
        } else {
            Vec::new()
        };
        finish_upload(weights.iter().map(|w| &w.device))?;
        Ok(Self {
            weights,
            collective: Collective::new(&locals, &devices),
            context_length,
            vocab,
            embed: Mutex::new(embed),
            ple_table,
            kv,
            layout,
            #[cfg(test)]
            solo,
            #[cfg(test)]
            solo_ids: Vec::new(),
            slots,
            zero,
            zero_ngram,
            hybrid,
            #[cfg(feature = "provider-local-deepseek41")]
            hyper,
            range,
            export: part.map_or_else(Vec::new, |p| p.export.clone()),
            mirror: mirror.to_vec(),
            tiers: match &host_tiers {
                Some(store) => Some(Arc::clone(store.shared())),
                None => tiers.map(|(_, plan)| Arc::clone(plan.store.shared())),
            },
            launch_info: LaunchInfo::new(&locals, &devices),
        })
    }

    /// The devices the model is split across (1 when it is not).
    #[cfg(any(feature = "provider-local-drafters", test))]
    pub(crate) fn world(&self) -> usize {
        self.weights.len()
    }

    /// Counters and heat of the expert tiers; `None` unless loaded with
    /// `ExpertPlacement::Tiered`.
    pub(crate) fn expert_tiers(&self) -> Option<Arc<TierShared>> {
        self.tiers.clone()
    }

    /// Run the rows of several sequences through the model in one pass (a
    /// forward step): `batch.rows[i].tokens` at positions `start_pos..`,
    /// their K/V written into the blocks of its `tables` (one table per group
    /// of [`GpuTransformer::kv_layout`], every block the call writes already
    /// allocated) and the positions before them read from there. Returns, per
    /// sequence, the logits `want` selects and the final-norm hidden rows
    /// `hidden` selects.
    ///
    /// Every dense operation (embedding, projections, FFN or MoE, norms, the
    /// LM head) runs once over the concatenated rows of all sequences, so
    /// each weight is read once per step; attention reads each sequence's own
    /// blocks (one launch of the decode kernel for all sequences when every
    /// sequence is a single row, else one launch group per sequence) and the
    /// recurrent layers advance each sequence's own state slot.
    ///
    /// A hybrid model's recurrent state sits at one position per state slot
    /// (the end of the slot's last call): `start_pos` must equal it, and a
    /// slot appears at most once per step.
    ///
    /// `batch.exact` is ignored: a batched pass on the GPU equals
    /// single-token steps only up to float rounding where an operation's
    /// arithmetic follows the call's shape (a prefill's matmuls; in a
    /// verification call only the operations the module docs list under
    /// *Speculative drafting*), so a speculative greedy run can pick a
    /// different token than plain decoding where two logits are within that
    /// rounding. A sequence that wants [`Hidden::Residual`] gets every one
    /// of its rows of the stream entering the final norm (or the head
    /// site).
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for an empty batch or a sequence without
    /// tokens, a hybrid model's `start_pos` other than its slot's position, a
    /// state slot out of range or used twice, more positions than the context
    /// length, a table that lacks a block the pass reads or writes or a
    /// failed device operation (the slots of every sequence of the step are
    /// then reset); [`CucaError::Io`] when an embedding row cannot be read.
    pub(crate) fn forward_batch(&mut self, batch: &Batch<'_>) -> Result<Vec<Forward>, CucaError> {
        match self.forward_stage(batch, None)? {
            StageOut::Done(outs) => Ok(outs),
            StageOut::Carry(_) => Err(err(
                "this load runs part of the model, so a pass returns the carry of its last layer, not logits: use forward_stage",
            )),
        }
    }

    /// [`GpuTransformer::forward_batch`] for a load of the layers
    /// `first..end` ([`GpuTransformer::load_range`]). The first stage
    /// (`first == 0`) takes no `input` and embeds the tokens; a later one
    /// takes the [`Carry`] of the stage before it: the residual stream
    /// `[rows, n_embd]` (the hyper-connection streams and their pre weights
    /// for a model that has them), Gemma 4's per-layer inputs `[rows,
    /// n_layer, ple_dim]` and the rows of the K/V sources the stage reads
    /// from before its range, which it writes into its mirror pools. The
    /// hidden state crosses to the device once per call. The last stage
    /// (`end == n_layer`) returns the logits and hidden rows; any other
    /// returns its own carry: the residual stream, the per-layer inputs, the
    /// new rows of the layers a later stage reads ([`StagePart::export`]) and the
    /// incoming rows that stage reads too.
    ///
    /// # Errors
    ///
    /// As [`GpuTransformer::forward_batch`]; [`CucaError::Provider`] for an
    /// input the stage does not take, or a `hidden` that does not hold one
    /// row per token of the batch.
    pub(crate) fn forward_stage(
        &mut self,
        batch: &Batch<'_>,
        input: Option<Carry>,
    ) -> Result<StageOut, CucaError> {
        self.launch_info.pass();
        let (tokens, segs) = self.plan_batch(batch)?;
        let ran = match (self.range.first, input) {
            (0, None) => {
                let hp = &self.weights[0].hp;
                let mut embeddings = self
                    .embed
                    .get_mut()
                    .map_err(|_| err("the embedding table lock is poisoned"))?
                    .rows(&tokens, hp.embd_scale)?;
                hp.norm_embeddings(&mut embeddings);
                let per_layer = match (&mut self.ple_table, hp.ple_dim) {
                    (Some(table), Some(dim)) => Some(table.rows(&tokens, (dim as f32).sqrt())?),
                    _ => None,
                };
                let outs = self.forward_layers(embeddings, per_layer, &segs);
                self.settle(&segs, outs)?
            }
            (0, Some(_)) => {
                return Err(err("the first stage embeds the tokens and takes no carry"));
            }
            (_, None) => {
                return Err(err(
                    "a stage after the first needs the carry of the stage before it",
                ));
            }
            (_, Some(carry)) => {
                // A hyper-connection model hands over its residual streams.
                let n_embd = self.weights[0].hp.n_embd;
                #[cfg(feature = "provider-local-deepseek41")]
                let width = self.weights[0]
                    .hyper
                    .as_ref()
                    .map_or(n_embd, |h| h.spec.streams * n_embd);
                #[cfg(not(feature = "provider-local-deepseek41"))]
                let width = n_embd;
                if carry.hidden.len() != tokens.len() * width {
                    return Err(err(format!(
                        "the hidden state holds {} values for {} rows of {width}",
                        carry.hidden.len(),
                        tokens.len()
                    )));
                }
                let outs = self.carried_layers(carry, &segs);
                self.settle(&segs, outs)?
            }
        };
        Ok(match ran {
            Ran::Done(outs) => StageOut::Done(outs),
            Ran::Rows {
                hidden,
                pre,
                per_layer,
                kv,
            } => StageOut::Carry(Carry {
                hidden,
                per_layer,
                pre,
                kv,
            }),
        })
    }

    /// Check the batch and describe its sequences: the concatenated tokens
    /// and one [`Seg`] per sequence.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for an empty batch or a sequence without
    /// tokens, more positions than the context length, a hybrid model's
    /// `start_pos` other than its slot's position or a state slot out of
    /// range or used twice.
    fn plan_batch<'a>(&self, batch: &'a Batch<'_>) -> Result<(Vec<u32>, Vec<Seg<'a>>), CucaError> {
        if batch.rows.is_empty() {
            return Err(err("a forward step requires at least one sequence"));
        }
        let mut tokens: Vec<u32> = Vec::new();
        let mut segs = Vec::with_capacity(batch.rows.len());
        for (i, r) in batch.rows.iter().enumerate() {
            if r.tokens.is_empty() {
                return Err(err("forward requires at least one token"));
            }
            let hi = r.start_pos + r.tokens.len();
            if hi > self.context_length {
                return Err(err(format!(
                    "{hi} positions exceed the context length {}",
                    self.context_length
                )));
            }
            if self.hybrid {
                let Some(state) = self.slots.get(r.state.0) else {
                    return Err(err(format!(
                        "state slot {} is out of range (the model has {})",
                        r.state.0,
                        self.slots.len()
                    )));
                };
                if r.start_pos != state.len {
                    return Err(err(format!(
                        "forward start {} does not match the recurrent state's position {}",
                        r.start_pos, state.len
                    )));
                }
                if batch.rows[..i].iter().any(|o| o.state == r.state) {
                    return Err(err(format!(
                        "state slot {} appears twice in one step",
                        r.state.0
                    )));
                }
            }
            segs.push(Seg {
                start: r.start_pos,
                offset: tokens.len(),
                t: r.tokens.len(),
                tables: r.tables,
                slot: r.state.0,
                want: r.want,
                hidden: r.hidden,
                greedy: r.greedy,
                tokens: r.tokens,
                history: r.history,
            });
            tokens.extend_from_slice(r.tokens);
        }
        Ok((tokens, segs))
    }

    /// The end of a forward step: a failed pass empties the recurrent state
    /// of every sequence of the step (a half-advanced state cannot be
    /// repaired; the CPU engine does the same), a finished one moves it to
    /// the end of the sequence's rows.
    fn settle<T>(&mut self, segs: &[Seg<'_>], outs: Result<T, CucaError>) -> Result<T, CucaError> {
        let outs = match outs {
            Ok(outs) => outs,
            Err(e) => {
                for seg in segs {
                    self.reset_slot(seg.slot);
                }
                return Err(e);
            }
        };
        if self.hybrid {
            for seg in segs {
                if let Some(state) = self.slots.get_mut(seg.slot) {
                    state.len = seg.start + seg.t;
                }
            }
        }
        Ok(outs)
    }

    /// The layers this load holds over the carry of the stage before: its
    /// residual stream (uploaded once), Gemma 4's per-layer inputs and the
    /// rows of the K/V sources before the range, which go into the mirror
    /// pools. The carried rows that a layer after the range reads go on
    /// unchanged, and so do the per-layer inputs.
    fn carried_layers(&mut self, carry: Carry, segs: &[Seg<'_>]) -> Result<Ran, CucaError> {
        let Carry {
            hidden,
            per_layer,
            pre,
            kv: rows,
        } = carry;
        #[cfg(not(feature = "provider-local-deepseek41"))]
        let _ = pre;
        let n_layer = self.weights[0].hp.n_layer;
        let ahead = passes(&self.weights[0].hp, self.range);
        // Every layer this stage reads or forwards needs its rows: a pool
        // that was never written would give wrong logits, not an error.
        for il in self.mirror.iter().chain(&ahead) {
            if !rows.iter().any(|m| m.layer == *il) {
                return Err(err(format!(
                    "the carry holds no K/V rows for layer {il}, which this stage reads or forwards"
                )));
            }
        }
        let (mut write, mut forward) = (Vec::new(), Vec::new());
        for m in rows {
            let on = ahead.contains(&m.layer);
            if self.mirror.contains(&m.layer) || !on {
                if on {
                    forward.push(MirrorRows {
                        layer: m.layer,
                        seqs: m.seqs.clone(),
                    });
                }
                write.push(m);
            } else {
                forward.push(m);
            }
        }
        let keep = if self.range.end < n_layer {
            per_layer.clone()
        } else {
            None
        };
        #[cfg(feature = "provider-local-deepseek41")]
        let mut ran = if let (Some(state), [weights]) = (&mut self.hyper, self.weights.as_slice()) {
            let pre = pre.ok_or_else(|| err("a hyper-connection stage needs the pre weights"))?;
            weights.run_hyper_offloaded(state, &self.layout, hidden, pre, segs)?
        } else {
            self.carried_rows(hidden, per_layer, &write, segs)?
        };
        #[cfg(not(feature = "provider-local-deepseek41"))]
        let mut ran = self.carried_rows(hidden, per_layer, &write, segs)?;
        if let Ran::Rows { per_layer, kv, .. } = &mut ran {
            kv.extend(forward);
            *per_layer = keep;
        }
        Ok(ran)
    }

    /// The layers of [`GpuTransformer::carried_layers`] over the residual
    /// stream `hidden` and Gemma 4's per-layer inputs, with the mirrored rows
    /// `write` written into their pools first.
    fn carried_rows(
        &mut self,
        hidden: Vec<f32>,
        per_layer: Option<Vec<f32>>,
        write: &[MirrorRows],
        segs: &[Seg<'_>],
    ) -> Result<Ran, CucaError> {
        let ([weights], [kv]) = (self.weights.as_slice(), self.kv.as_mut_slice()) else {
            return Err(err(
                "layer offload cannot be combined with tensor parallelism",
            ));
        };
        let hp = &weights.hp;
        let t = hidden.len() / hp.n_embd;
        let x = Tensor::<2>::from_data(TensorData::new(hidden, [t, hp.n_embd]), &weights.device);
        let ple = match (per_layer, hp.ple_dim) {
            (Some(rows), Some(dim)) => Some(Tensor::<3>::from_data(
                TensorData::new(rows, [t, hp.n_layer, dim]),
                &weights.device,
            )),
            _ => None,
        };
        weights.run_layers(
            x,
            ple,
            write,
            &self.export,
            kv,
            &self.layout,
            &mut self.slots,
            segs,
        )
    }

    /// The layers over the concatenated rows `embeddings` of the sequences
    /// `segs` describe, then the final norm and the LM head over the rows
    /// they want ([`Weights::forward_layers`] on one device).
    ///
    /// A split model runs every layer on every shard: each shard's attention
    /// half, an all-reduce of the partial outputs, each shard's residual
    /// tail, each shard's FFN half, a second all-reduce and each shard's
    /// residual tail. Every shard holds the whole residual stream, so the
    /// final norm and the LM head run on shard 0's copy.
    ///
    /// # Errors
    ///
    /// As [`Weights::forward_layers`]; [`CucaError::Provider`] for a failed
    /// all-reduce.
    fn forward_layers(
        &mut self,
        embeddings: Vec<f32>,
        per_layer: Option<Vec<f32>>,
        segs: &[Seg<'_>],
    ) -> Result<Ran, CucaError> {
        #[cfg(feature = "provider-local-deepseek41")]
        if let (Some(state), [weights]) = (&mut self.hyper, self.weights.as_slice()) {
            return weights.run_hyper(state, &self.layout, embeddings, segs);
        }
        if let ([weights], [kv]) = (self.weights.as_slice(), self.kv.as_mut_slice()) {
            return weights.forward_layers(
                kv,
                &self.layout,
                &mut self.slots,
                &self.export,
                embeddings,
                per_layer,
                segs,
            );
        }
        let (mut embeddings, mut per_layer) = (embeddings, per_layer);
        let n = self.weights.len();
        let mut xs: Vec<Tensor<2>> = Vec::with_capacity(n);
        let mut ples: Vec<Option<Tensor<3>>> = Vec::with_capacity(n);
        for (s, weights) in self.weights.iter().enumerate() {
            let (e, p) = if s + 1 == n {
                (std::mem::take(&mut embeddings), per_layer.take())
            } else {
                (embeddings.clone(), per_layer.clone())
            };
            let (x, ple) = weights.embed_input(e, p);
            xs.push(x);
            ples.push(ple);
        }
        let seqs = trunk_seqs(&self.layout, segs);
        let passes = self
            .weights
            .iter()
            .zip(ples)
            .map(|(weights, ple)| weights.pass(ple, &seqs))
            .collect::<Result<Vec<_>, _>>()?;
        // Each shard's normed input of the next layer, when the last
        // layer's tail computed it.
        let mut hs: Vec<Option<Tensor<2>>> = vec![None; n];
        for il in 0..self.weights[0].hp.n_layer {
            // Attention: each shard's heads, then the sum of their outputs.
            let mut parts = Vec::with_capacity(n);
            for ((((weights, x), h), pass), kv) in self
                .weights
                .iter()
                .zip(&xs)
                .zip(&mut hs)
                .zip(&passes)
                .zip(self.kv.iter_mut())
            {
                let h = h.take().unwrap_or_else(|| weights.attn_input(il, x));
                parts.push(weights.mixer(il, h, pass, kv, &mut [], None)?);
            }
            let sums = self.collective.all_reduce_sum(parts)?;
            let (next, fs): (Vec<_>, Vec<_>) = self
                .weights
                .iter()
                .zip(xs)
                .zip(sums)
                .map(|((weights, x), sum)| weights.attn_tail(il, x, sum))
                .unzip();
            xs = next;
            // The FFN: each shard's slice of it, then the sum.
            let mut parts = Vec::with_capacity(n);
            for (weights, f) in self.weights.iter().zip(fs) {
                parts.push(weights.ffn_half(il, f)?);
            }
            let sums = self.collective.all_reduce_sum(parts)?;
            (xs, hs) = self
                .weights
                .iter()
                .zip(xs)
                .zip(sums)
                .zip(&passes)
                .map(|(((weights, x), sum), pass)| weights.ffn_tail(il, x, sum, pass))
                .unzip();
        }
        let Some(x) = xs.into_iter().next() else {
            return Err(err("a model without devices"));
        };
        Ok(Ran::Done(self.weights[0].finish(x, segs)?))
    }

    /// The ids `tokenizer.ggml.suppress_tokens` names, which the greedy
    /// picks of [`GpuTransformer::forward_batch`] exclude
    /// ([`SeqRows::greedy`](super::SeqRows::greedy)); ids outside the
    /// vocabulary are ignored, as the host's mask ignores them.
    pub(crate) fn set_suppressed(&mut self, ids: &[u32]) {
        let vocab = self.vocab;
        if let Some(head) = self.weights.first_mut().and_then(|w| {
            let device = w.device.clone();
            w.head.as_mut().map(|h| (h, device))
        }) {
            let (head, device) = head;
            head.suppress = ids.iter().any(|&id| (id as usize) < vocab).then(|| {
                let words = greedy_kernel::mask_words(ids, vocab);
                let n = words.len();
                Tensor::<1, Int>::from_data(TensorData::new(words, [n]), &device)
            });
        }
    }

    /// Vocabulary size.
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn vocab(&self) -> usize {
        self.vocab
    }

    /// Width of the hidden state (and of an embedding row).
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn n_embd(&self) -> usize {
        self.weights[0].hp.n_embd
    }

    /// The architecture.
    #[cfg(any(
        feature = "provider-local-drafters",
        all(
            feature = "provider-local-distributed",
            feature = "provider-local-qwen4"
        )
    ))]
    pub(crate) fn arch(&self) -> Arch {
        self.weights[0].hp.arch
    }

    /// Positions the model runs over.
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn context_length(&self) -> usize {
        self.context_length
    }

    /// The embedding rows of `tokens`, one after the other, scaled as the
    /// first layer sees them.
    ///
    /// # Errors
    ///
    /// [`CucaError::Io`] when a row cannot be read from the file.
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn embedding_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, CucaError> {
        self.embed
            .lock()
            .map_err(|_| err("the embedding table lock is poisoned"))?
            .rows(tokens, self.weights[0].hp.embd_scale)
    }

    /// The embedding row of `token` `[1, n_embd]` on the device, scaled as
    /// the first layer sees it: decoded on the device from the LM head when
    /// that is the tied token embedding, else read from the file
    /// ([`GpuTransformer::embedding_rows`]) and uploaded.
    ///
    /// # Errors
    ///
    /// As [`GpuTransformer::embedding_rows`], and a token outside the head.
    #[cfg(feature = "provider-local-drafters")]
    fn embedding_tensor(&self, token: u32) -> Result<Tensor<2>, CucaError> {
        let w0 = &self.weights[0];
        match &w0.head {
            Some(head) if head.tied => {
                let row = head.lm_head.row(token as usize)?;
                let scale = w0.hp.embd_scale;
                Ok(if scale == 1.0 {
                    row
                } else {
                    row.mul_scalar(scale)
                })
            }
            _ => Ok(self.upload(&self.embedding_rows(&[token])?, [1, w0.hp.n_embd])),
        }
    }

    /// The target's paged K/V a drafter reads, for the sequence whose block
    /// tables are `tables`: the pools of the last sliding-window layer's
    /// source and of the last full-attention layer's source (the layers
    /// Gemma 4's shared-K/V layers read), `len` positions of them. The
    /// handles are clones: hold them only for the length of one drafting
    /// call, since a K/V write while another handle to a pool exists copies
    /// the whole pool instead of writing in place.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when the model has no sliding or no
    /// full-attention K/V-owning layer to share, or `tables` has no table
    /// for its group.
    #[cfg(feature = "provider-local-drafters")]
    fn ext_kv(&self, tables: &[BlockTable], len: usize) -> Result<GpuExtKv, CucaError> {
        let source = |sliding: bool| -> Result<ExtGroup, CucaError> {
            let layer = self.weights[0]
                .hp
                .layers
                .iter()
                .rev()
                .find(|l| l.window.is_some() == sliding)
                .ok_or_else(|| {
                    err(format!(
                        "the drafter needs a target with {} attention layers",
                        if sliding { "sliding-window" } else { "full" }
                    ))
                })?;
            let pool = self.kv[0]
                .get(layer.kv_source)
                .and_then(Option::as_ref)
                .ok_or_else(|| err(format!("layer {} owns no K/V cache", layer.kv_source)))?;
            let table = self.layout.layer_group[layer.kv_source]
                .and_then(|g| tables.get(g))
                .ok_or_else(|| err("the sequence has no block table for the drafter's layer"))?;
            Ok(ExtGroup {
                k: pool.k.clone(),
                v: pool.v.clone().ok_or_else(|| {
                    err("the drafter reads a target with a latent K/V cache, which has no value pool")
                })?,
                table: table.clone(),
            })
        };
        Ok(GpuExtKv {
            sliding: source(true)?,
            full: source(false)?,
            len,
        })
    }

    /// Start reading, in the background, the engram (or n-gram) table rows
    /// of the next `tokens` of a sequence whose earlier tokens are `history`.
    /// A hint: a model without such a table does nothing.
    pub(crate) fn engram_prefetch(&self, history: &[u32], tokens: &[u32]) {
        let Some(w) = self.weights.first() else {
            return;
        };
        match (w.hp.ngram.as_ref(), w.table.as_deref()) {
            (Some(ng), Some(table)) => {
                let mut ids = vec![0u64; tokens.len() * ng.cols()];
                super::ngram::sequence_row_ids(ng, tokens, history, &mut ids);
                table.prefetch(&ids);
            }
            #[cfg(feature = "provider-local-deepseek41")]
            _ => w.engram_prefetch(history, tokens),
            #[cfg(not(feature = "provider-local-deepseek41"))]
            _ => {}
        }
    }

    /// The counters of the engram (or n-gram) table this device reads, when
    /// it has one.
    pub(crate) fn engram_counters(
        &self,
    ) -> Option<std::sync::Arc<super::engram_io::EngramCounters>> {
        let w = self.weights.first()?;
        match w.table.as_deref() {
            Some(table) => table.counters(),
            #[cfg(feature = "provider-local-deepseek41")]
            None => w.engram_counters(),
            #[cfg(not(feature = "provider-local-deepseek41"))]
            None => None,
        }
    }

    /// The block pools' layout: groups and blocks per group.
    pub(crate) fn kv_layout(&self) -> &KvLayout {
        &self.layout
    }

    /// Bytes of K/V data the pools of every shard hold: with KV-head
    /// replication a shard keeps whole heads that other shards keep too, so
    /// a split model holds more than the same model on one device.
    pub(crate) fn kv_pool_bytes(&self) -> u64 {
        self.weights
            .iter()
            .map(|w| self.layout.pool_bytes(&w.hp))
            .sum()
    }

    /// The adapter behind the device of every shard, shard 0 first.
    pub(crate) fn adapters(&self) -> Vec<super::Adapter> {
        self.weights.iter().map(|w| adapter_of(&w.device)).collect()
    }

    /// Take the recurrent state of `slot` back to at most `len` positions
    /// and return the position it now sits at: the next forward call of a
    /// hybrid model for the slot must start there. K/V rows are positional
    /// and live in the sequence's blocks, so an attention-only model has no
    /// state to move and returns `len`; the caller truncates its block tables
    /// to what it gets back. A hybrid model's state summarises everything
    /// before the slot's current end and cannot be undone, so it retains only
    /// positions it holds a state for:
    ///
    /// - the slot's current end (`len >=` the slot's position returns the
    ///   position) and the zero state (`len == 0`);
    /// - every position `first..first + rows` of the slot's last forward call
    ///   when it was a verification (`Want::All` over `2..=`
    ///   [`MAX_VERIFY_ROWS`](super::cpu::MAX_VERIFY_ROWS) rows), until the
    ///   slot's next forward call: each delta-net layer runs the first rows
    ///   of the call again from its recorded state ([`VerifyRecord`]), which
    ///   the kernel computes bit for bit as the call did, and the n-gram
    ///   history is cut from the recorded rows.
    ///
    /// Any other length resets the slot and returns `0`, so the caller
    /// recomputes from the start or [`GpuTransformer::restore`]s a snapshot.
    pub(crate) fn rewind(&mut self, slot: usize, len: usize) -> usize {
        #[cfg(feature = "provider-local-deepseek41")]
        if let Some(state) = &mut self.hyper {
            return state.rewind(slot, len);
        }
        if !self.hybrid {
            return len;
        }
        let Some(state) = self.slots.get(slot) else {
            return 0;
        };
        if len != 0 && len >= state.len {
            return state.len;
        }
        match self.replay(slot, len) {
            Some((layers, ngram)) => {
                let state = &mut self.slots[slot];
                state.layers = layers;
                state.ngram = ngram;
                state.len = len;
                len
            }
            None => {
                self.reset_slot(slot);
                0
            }
        }
    }

    /// The state of `slot` at position `len` inside its recorded
    /// verification call ([`GpuTransformer::rewind`]): every delta-net
    /// layer's state and the n-gram history. `None` when the slot has no
    /// record covering `len` (or `len` is 0).
    fn replay(
        &self,
        slot: usize,
        len: usize,
    ) -> Option<(Vec<Option<DeltaState>>, Option<Tensor<2>>)> {
        let state = self.slots.get(slot)?;
        let rec = state
            .verify
            .as_ref()
            .filter(|r| len != 0 && len >= r.first && len < r.first + r.rows)?;
        let j = len - rec.first;
        let w = &self.weights[0];
        let mut layers = Vec::with_capacity(state.layers.len());
        for (il, (live, entry)) in state.layers.iter().zip(&rec.layers).enumerate() {
            layers.push(match (live, entry) {
                (None, _) => None,
                (Some(_), None) => return None,
                (Some(_), Some(_)) if j == 0 => entry.as_ref().map(|e| e.before.clone()),
                (Some(_), Some(e)) => {
                    let Mixer::Delta(dw) = &w.layers.get(il.checked_sub(w.first)?)?.mixer else {
                        return None;
                    };
                    let rows = |m: &Tensor<2>| m.clone().narrow(0, 0, j);
                    Some(
                        dw.step(rows(&e.mixed), rows(&e.z), rows(&e.ba), &e.before, w.hp.eps)
                            .1,
                    )
                }
            });
        }
        let ngram = match (&state.ngram, &rec.ngram) {
            (None, _) => None,
            (Some(_), None) => return None,
            (Some(_), Some((before, _))) if j == 0 => Some(before.clone()),
            (Some(_), Some((before, rows))) => {
                let hist = before.dims()[0];
                Some(
                    Tensor::cat(vec![before.clone(), rows.clone().narrow(0, 0, j)], 0)
                        .narrow(0, j, hist),
                )
            }
        };
        Some((layers, ngram))
    }

    /// The zero state at position 0 for `slot` (a sequence start, or after a
    /// failed pass). A no-op for an attention-only model and a slot out of
    /// range. Free: the zero tensors are shared handles.
    pub(crate) fn reset_slot(&mut self, slot: usize) {
        #[cfg(feature = "provider-local-deepseek41")]
        if let Some(state) = &mut self.hyper {
            state.reset(slot);
        }
        if let Some(state) = self.slots.get_mut(slot) {
            state.layers.clone_from(&self.zero);
            state.ngram.clone_from(&self.zero_ngram);
            state.verify = None;
            state.len = 0;
        }
    }

    /// Handles to the recurrent state of every delta-net layer (and the
    /// n-gram history) for `slot` (after its last forward call): `None` for
    /// an attention-only model or a slot out of range. Free: the states are
    /// immutable device tensors.
    pub(crate) fn snapshot(&self, slot: usize) -> Option<GpuSnapshot> {
        self.slots.get(slot).map(|state| GpuSnapshot {
            layers: state.layers.clone(),
            ngram: state.ngram.clone(),
        })
    }

    /// Make `snapshot` (taken from this model) the state of `slot`, which
    /// then sits at position `len`.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a slot out of range (every slot of an
    /// attention-only model) or a snapshot of another model (a different
    /// layer count or mix of recurrent layers).
    pub(crate) fn restore(
        &mut self,
        slot: usize,
        snapshot: &GpuSnapshot,
        len: usize,
    ) -> Result<(), CucaError> {
        let fits = self.snapshot_fits(snapshot);
        let state = self
            .slots
            .get_mut(slot)
            .filter(|_| fits)
            .ok_or_else(|| err(SNAPSHOT_MISMATCH))?;
        state.layers.clone_from(&snapshot.layers);
        state.ngram.clone_from(&snapshot.ngram);
        state.verify = None;
        state.len = len;
        Ok(())
    }

    /// Whether the model has recurrent layers.
    pub(crate) fn is_hybrid(&self) -> bool {
        self.hybrid
    }

    /// Most rows of one forward call whose every intermediate position can
    /// be returned to: unbounded for an attention-only model,
    /// [`MAX_VERIFY_ROWS`](super::cpu::MAX_VERIFY_ROWS) for a hybrid one (its
    /// verify record, see [`GpuTransformer::rewind`]).
    #[cfg(any(
        feature = "provider-local-drafters",
        feature = "provider-local-distributed",
        all(test, feature = "provider-local-qwen4")
    ))]
    pub(crate) fn rollback_rows(&self) -> usize {
        #[cfg(feature = "provider-local-deepseek41")]
        let recurrent = self.hyper.is_some() || self.hybrid;
        #[cfg(not(feature = "provider-local-deepseek41"))]
        let recurrent = self.hybrid;
        if recurrent {
            super::cpu::MAX_VERIFY_ROWS
        } else {
            usize::MAX
        }
    }

    /// Whether `snapshot` has this model's recurrent layers.
    fn snapshot_fits(&self, snapshot: &GpuSnapshot) -> bool {
        snapshot.layers.len() == self.zero.len()
            && snapshot
                .layers
                .iter()
                .zip(&self.zero)
                .all(|(a, b)| a.is_some() == b.is_some())
            && snapshot.ngram.is_some() == self.zero_ngram.is_some()
    }
}

// ---- K/V transfer ----------------------------------------------------------

/// One entry of a K/V transfer ([`transfer`](super::transfer)) as this
/// device holds it.
#[cfg(feature = "provider-local-distributed")]
struct TransferEntry {
    /// Position among the layout's entries, and so in the rows of a
    /// transfer.
    entry: usize,
    layer: usize,
    compressed: bool,
    /// K/V heads and floats per row of the pool: one head of the row width
    /// for the pools of a hyper-connection model.
    n_kv: usize,
    width: usize,
    /// The entry carries values next to its keys.
    values: bool,
    /// The whole blocks of the entry's rows, in order; none when the group
    /// carries no rows in this chunk.
    runs: Vec<BlockWrite>,
}

#[cfg(feature = "provider-local-distributed")]
impl TransferEntry {
    /// Floats of the entry's `k` (and of its `v`, with `values`).
    fn floats(&self) -> usize {
        self.n_kv * self.runs.len() * BLOCK_SIZE * self.width
    }
}

/// The blocks of the group rows `rows` in `table`, as whole-block writes
/// numbered in order.
///
/// # Errors
///
/// [`CucaError::Provider`] for rows off the block boundaries or a table
/// without a block (a released or out-of-pool id) for one of them.
#[cfg(feature = "provider-local-distributed")]
fn block_runs(
    table: &[u32],
    rows: &Range<usize>,
    n_blocks: usize,
) -> Result<Vec<BlockWrite>, CucaError> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    if !rows.start.is_multiple_of(BLOCK_SIZE) || !rows.end.is_multiple_of(BLOCK_SIZE) {
        return Err(err(format!(
            "K/V rows {}..{} are not whole blocks",
            rows.start, rows.end
        )));
    }
    (rows.start / BLOCK_SIZE..rows.end / BLOCK_SIZE)
        .enumerate()
        .map(|(j, bi)| match table.get(bi) {
            Some(&block) if block != NO_BLOCK && (block as usize) < n_blocks => Ok(BlockWrite {
                block: block as usize,
                r0: 0,
                r1: BLOCK_SIZE,
                off: j * BLOCK_SIZE,
            }),
            _ => Err(err(format!(
                "the block table holds no block {bi} of the K/V rows {}..{}",
                rows.start, rows.end
            ))),
        })
        .collect()
}

/// Why a snapshot or its rows do not belong to a model.
const SNAPSHOT_MISMATCH: &str = "the snapshot does not fit this model's recurrent state";

/// K/V rows and recurrent state in transit, see
/// [`transfer`](super::transfer): the pool rows of a block-aligned range of a
/// sequence, read out of and written into the device pools in the canonical
/// layout.
///
/// The device pools hold the rows the CPU engine's do, in the same order and
/// with the same contents: `[n_blocks, n_kv_head, BLOCK_SIZE, head_dim]`
/// attention pools (the CPU pool is the same `[block][head][row][dim]`
/// array, and a split model already moves such rows from the CPU half to
/// the mirror pools), latent rows `[c | k_rot]`, and the hyper-connection
/// window and compressed pools of one head (`[blocks * BLOCK_SIZE, width]`,
/// compressed rows `[latent | index key]`). No device pool holds a separate
/// value for a `kv_is_value` layer: only the hyper-connection layers set it,
/// and their window pool is one tensor whose row is the key and the value.
#[cfg(feature = "provider-local-distributed")]
impl GpuTransformer {
    /// Whether the rows of the pools can move between nodes: not with tensor
    /// parallelism or sparse-attention index pools.
    pub(crate) fn transfers_kv(&self) -> bool {
        self.weights.len() == 1 && !self.indexed()
    }

    /// Whether a pool holds sparse-attention index rows.
    fn indexed(&self) -> bool {
        #[cfg(feature = "provider-local-qwen4")]
        let indexed = self
            .kv
            .iter()
            .flatten()
            .flatten()
            .any(|p| p.index.is_some());
        #[cfg(not(feature = "provider-local-qwen4"))]
        let indexed = false;
        indexed
    }

    /// The weights of the one device the model runs on.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] with tensor parallelism.
    fn transfer_weights(&self) -> Result<&Weights, CucaError> {
        match self.weights.as_slice() {
            [only] => Ok(only),
            _ => Err(err("K/V transfer is not available with tensor parallelism")),
        }
    }

    /// The entries of a transfer of `from..to` of a prefix ending at `end`
    /// whose layer this device holds a pool for, from layer `min_layer` on.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a table that lacks a block of the rows.
    fn transfer_entries(
        &self,
        tables: &[BlockTable],
        (from, to, end): (usize, usize, usize),
        min_layer: usize,
    ) -> Result<Vec<TransferEntry>, CucaError> {
        let layout = &self.layout;
        let mut out = Vec::new();
        for (entry, (gi, il)) in entries(layout).enumerate() {
            if il < min_layer {
                continue;
            }
            let g = &layout.groups[gi];
            #[cfg(feature = "provider-local-deepseek41")]
            let hyper_width = self.hyper.as_ref().map(|hy| hy.row_width(il, g.compressed));
            #[cfg(not(feature = "provider-local-deepseek41"))]
            let hyper_width: Option<Option<usize>> = None;
            let (n_kv, width, values) = match hyper_width {
                Some(Some(width)) => (1, width, false),
                Some(None) => continue,
                None => {
                    let Some(pool) = self
                        .kv
                        .first()
                        .and_then(|kv| kv.get(il))
                        .and_then(Option::as_ref)
                    else {
                        continue;
                    };
                    let [_, n_kv, _, width] = pool.k.dims();
                    let value_is_key = self
                        .weights
                        .first()
                        .and_then(|w| w.hp.layers.get(il))
                        .is_some_and(|spec| spec.kv_is_value);
                    (n_kv, width, pool.v.is_some() && !value_is_key)
                }
            };
            let table = tables
                .get(gi)
                .ok_or_else(|| err(format!("no block table for K/V group {gi}")))?;
            let rows = group_rows(g, from, to, end);
            out.push(TransferEntry {
                entry,
                layer: il,
                compressed: g.compressed,
                n_kv,
                width,
                values,
                runs: block_runs(table, &rows, layout.blocks[gi])?,
            });
        }
        Ok(out)
    }

    /// See [`Model::export_rows`](super::Model::export_rows): the entries of
    /// the layers this device owns a pool for, in layout order. The mirror
    /// pools of a split model (layers before the first this device runs)
    /// copy the CPU half's, which exports its own.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a table that lacks a block of the rows,
    /// tensor parallelism or a failed device read.
    pub(crate) fn export_rows(
        &self,
        tables: &[BlockTable],
        from: usize,
        to: usize,
        end: usize,
    ) -> Result<Vec<PoolRows>, CucaError> {
        #[cfg(feature = "provider-local-qwen4")]
        self.refuse_transfer()?;
        let w = self.transfer_weights()?;
        let mut out = Vec::new();
        for e in self.transfer_entries(tables, (from, to, end), w.first)? {
            #[cfg(feature = "provider-local-deepseek41")]
            let (k, v) = match &self.hyper {
                Some(hy) => (
                    hy.read_rows(e.layer, e.compressed, &e.runs, &w.device)?,
                    Vec::new(),
                ),
                None => self.read_blocks(&e, &w.device)?,
            };
            #[cfg(not(feature = "provider-local-deepseek41"))]
            let (k, v) = self.read_blocks(&e, &w.device)?;
            out.push(PoolRows {
                layer: e.layer,
                compressed: e.compressed,
                k,
                v,
            });
        }
        Ok(out)
    }

    /// The keys and values of the blocks of `e` in its attention pool,
    /// `[n_kv_head][rows][head_dim]` each (no values when the entry has
    /// none).
    fn read_blocks(
        &self,
        e: &TransferEntry,
        device: &Device,
    ) -> Result<(Vec<f32>, Vec<f32>), CucaError> {
        if e.runs.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let pool = self
            .kv
            .first()
            .and_then(|kv| kv.get(e.layer))
            .and_then(Option::as_ref)
            .ok_or_else(|| err(format!("layer {} holds no K/V pool", e.layer)))?;
        let n = e.runs.len();
        // Block ids are below the pool size, which fits an i32.
        let ids: Vec<i32> = e.runs.iter().map(|r| r.block as i32).collect();
        let idx = Tensor::<1, Int>::from_data(TensorData::new(ids, [n]), device);
        let read = |pool: &Tensor<4>, what: &str| {
            read_f32(
                pool.clone()
                    .select(0, idx.clone())
                    .swap_dims(0, 1)
                    .reshape([e.n_kv, n * BLOCK_SIZE, e.width]),
                what,
            )
        };
        let k = read(&pool.k, "keys")?;
        let v = match (&pool.v, e.values) {
            (Some(v), true) => read(v, "values")?,
            _ => Vec::new(),
        };
        Ok((k, v))
    }

    /// See [`Model::import_rows`](super::Model::import_rows): writes the
    /// entries of `rows` (one per entry of the layout) whose layer this
    /// device holds a pool for, mirror pools included, and returns their
    /// indexes in `rows`. An entry without rows (a window group before its
    /// window) is written when its layer has a pool, with nothing to do. A
    /// layer whose value is its key writes no values.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for entries whose lengths do not fit the
    /// pools, a table that lacks a block of the rows or tensor parallelism;
    /// every entry is checked before the first write.
    pub(crate) fn import_rows(
        &mut self,
        tables: &[BlockTable],
        from: usize,
        to: usize,
        end: usize,
        rows: &[PoolRows],
    ) -> Result<Vec<usize>, CucaError> {
        #[cfg(feature = "provider-local-qwen4")]
        self.refuse_transfer()?;
        let device = self.transfer_weights()?.device.clone();
        let plan = self.transfer_entries(tables, (from, to, end), 0)?;
        for e in &plan {
            let row = rows.get(e.entry).ok_or_else(|| err(MISMATCH))?;
            if row.k.len() != e.floats() || row.v.len() != if e.values { e.floats() } else { 0 } {
                return Err(err(MISMATCH));
            }
        }
        let mut written = Vec::with_capacity(plan.len());
        for e in plan {
            if !e.runs.is_empty() {
                let row = rows.get(e.entry).ok_or_else(|| err(MISMATCH))?;
                self.write_entry(&e, row, &device)?;
            }
            written.push(e.entry);
        }
        Ok(written)
    }

    /// Write the rows of `row` into the blocks of `e` of its pool.
    fn write_entry(
        &mut self,
        e: &TransferEntry,
        row: &PoolRows,
        device: &Device,
    ) -> Result<(), CucaError> {
        #[cfg(feature = "provider-local-deepseek41")]
        if let Some(hy) = &mut self.hyper {
            return hy.write_rows(e.layer, e.compressed, &e.runs, &row.k, device);
        }
        let shape = [1, e.n_kv, e.runs.len() * BLOCK_SIZE, e.width];
        let upload =
            |rows: &[f32]| Tensor::<4>::from_data(TensorData::new(rows.to_vec(), shape), device);
        let k = upload(&row.k);
        let v = e.values.then(|| upload(&row.v));
        let kv = self
            .kv
            .first_mut()
            .ok_or_else(|| err("the model holds no K/V pools"))?;
        let pool = take_pool(kv, e.layer)?.write(&e.runs, 0, &k, v.as_ref());
        if let Some(slot) = kv.get_mut(e.layer) {
            *slot = Some(pool);
        }
        Ok(())
    }

    /// K/V transfer of a model with sparse-attention index pools is the CPU
    /// engine's only.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] for such a model.
    #[cfg(feature = "provider-local-qwen4")]
    fn refuse_transfer(&self) -> Result<(), CucaError> {
        if self.indexed() {
            return Err(CucaError::Config(format!(
                "K/V transfer of `{}` is available on the CPU only",
                self.arch().name()
            )));
        }
        Ok(())
    }

    /// The layer of the n-gram history, when the model keeps one.
    fn ngram_layer(&self) -> Option<usize> {
        self.zero_ngram.as_ref()?;
        self.weights.first()?.hp.ngram.as_ref().map(|ng| ng.layer)
    }

    /// The delta-net layers before the first layer this device runs: the CPU
    /// half's, on a split model.
    pub(crate) fn delta_layers_before_first(&self) -> usize {
        self.weights.first().map_or(0, |w| {
            w.hp.layers
                .iter()
                .take(w.first)
                .filter(|spec| spec.delta().is_some())
                .count()
        })
    }

    /// The state of every recurrent cell of `snapshot` in the CPU engine's
    /// order, read off the device: per layer ascending, the n-gram history
    /// `[history, S * D]` (with an empty `s`) before the layer's delta-net
    /// state, the convolution window `[conv_kernel - 1, conv_dim]` and the
    /// matrices of the value heads, flat, as the CPU engine lays them out.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a snapshot of another model or a failed
    /// device read.
    pub(crate) fn snapshot_export(
        &self,
        snapshot: &GpuSnapshot,
    ) -> Result<Vec<DeltaRows>, CucaError> {
        if !self.snapshot_fits(snapshot) {
            return Err(err(SNAPSHOT_MISMATCH));
        }
        let ngram_layer = self.ngram_layer();
        let mut out = Vec::new();
        for (il, state) in snapshot.layers.iter().enumerate() {
            if ngram_layer == Some(il)
                && let Some(history) = &snapshot.ngram
            {
                out.push(DeltaRows {
                    conv: read_f32(history.clone(), "the n-gram history")?,
                    s: Vec::new(),
                });
            }
            if let Some(state) = state {
                out.push(DeltaRows {
                    conv: read_f32(state.conv.clone(), "the convolution state")?,
                    s: read_f32(state.s.clone(), "the recurrent state")?,
                });
            }
        }
        Ok(out)
    }

    /// A snapshot holding `rows`, one per recurrent cell in the order of
    /// [`GpuTransformer::snapshot_export`], uploaded with the dimensions of
    /// the zero states.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when the count or a length does not fit the
    /// model's recurrent layers, or an upload fails.
    pub(crate) fn snapshot_import(&self, rows: Vec<DeltaRows>) -> Result<GpuSnapshot, CucaError> {
        let device = &self
            .weights
            .first()
            .ok_or_else(|| err("the model holds no weights"))?
            .device;
        let ngram_layer = self.ngram_layer();
        let mut rows = rows.into_iter();
        let mut layers = Vec::with_capacity(self.zero.len());
        let mut ngram = None;
        for (il, zero) in self.zero.iter().enumerate() {
            if ngram_layer == Some(il)
                && let Some(zero) = &self.zero_ngram
            {
                let row = rows.next().ok_or_else(|| err(SNAPSHOT_MISMATCH))?;
                let dims = zero.dims();
                if row.conv.len() != dims.iter().product::<usize>() || !row.s.is_empty() {
                    return Err(err(SNAPSHOT_MISMATCH));
                }
                ngram = Some(Tensor::from_data(TensorData::new(row.conv, dims), device));
            }
            let Some(zero) = zero else {
                layers.push(None);
                continue;
            };
            let row = rows.next().ok_or_else(|| err(SNAPSHOT_MISMATCH))?;
            let (conv_dims, s_dims) = (zero.conv.dims(), zero.s.dims());
            if row.conv.len() != conv_dims.iter().product::<usize>()
                || row.s.len() != s_dims.iter().product::<usize>()
            {
                return Err(err(SNAPSHOT_MISMATCH));
            }
            layers.push(Some(DeltaState {
                conv: Tensor::from_data(TensorData::new(row.conv, conv_dims), device),
                s: Tensor::from_data(TensorData::new(row.s, s_dims), device),
            }));
        }
        if rows.next().is_some() {
            return Err(err(SNAPSHOT_MISMATCH));
        }
        Ok(GpuSnapshot { layers, ngram })
    }
}

/// The single-sequence calls the unit tests use: one implicit sequence over
/// the model's own pools ([`Solo`]). The engine passes its sequences' block
/// tables explicitly.
#[cfg(test)]
impl GpuTransformer {
    /// [`GpuTransformer::forward_ext`] logits only, not exact.
    pub(crate) fn forward(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        want: Want,
    ) -> Result<Option<Vec<f32>>, CucaError> {
        Ok(self
            .forward_ext(tokens, start_pos, want, Hidden::None, false)?
            .logits)
    }

    /// [`GpuTransformer::forward_batch`] over the implicit sequence, in
    /// state slot 0: its blocks are allocated here; `start_pos` must equal
    /// its length.
    pub(crate) fn forward_ext(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        want: Want,
        hidden: Hidden,
        exact: bool,
    ) -> Result<Forward, CucaError> {
        let seq = self.solo.begin(start_pos, tokens.len())?;
        let history = self.solo_ids[..start_pos.min(self.solo_ids.len())].to_vec();
        let batch = Batch::single(
            tokens,
            start_pos,
            &history,
            &seq.tables,
            want,
            hidden,
            exact,
        );
        let out = self.forward_batch(&batch).and_then(|mut outs| {
            if outs.len() == 1 {
                Ok(outs.swap_remove(0))
            } else {
                Err(err("a single-sequence step returned several results"))
            }
        });
        self.solo
            .finish(seq, out.is_ok().then_some(start_pos + tokens.len()));
        if out.is_ok() {
            self.solo_ids.truncate(start_pos);
            self.solo_ids.extend_from_slice(tokens);
        }
        out
    }

    /// Drop the positions from `len` on of the implicit sequence and return
    /// how many it retains (see [`GpuTransformer::rewind`] and
    /// [`KvPools::truncate`](super::paged::KvPools::truncate)).
    pub(crate) fn truncate_cache(&mut self, len: usize) -> usize {
        let state = self.rewind(0, len).min(self.solo.len());
        let kept = self.solo.truncate(state);
        if kept != state {
            self.rewind(0, kept);
        }
        self.solo_ids.truncate(kept);
        kept
    }

    /// Positions of the implicit sequence.
    pub(crate) fn cache_len(&self) -> usize {
        self.solo.len()
    }

    /// The implicit sequence's block tables, for a drafter's `draft`.
    pub(crate) fn solo_tables(&self) -> &[BlockTable] {
        self.solo.tables()
    }
}

/// The pools and block table of one window group of the target a drafter
/// reads.
struct ExtGroup {
    k: Tensor<4>,
    v: Tensor<4>,
    #[cfg_attr(
        not(feature = "provider-local-drafters"),
        expect(dead_code, reason = "only a drafter's pass reads it")
    )]
    table: BlockTable,
}

/// The target's paged K/V a drafter attends to; see
/// `GpuTransformer::ext_kv`.
struct GpuExtKv {
    sliding: ExtGroup,
    full: ExtGroup,
    /// Positions of the target's cache the drafter reads.
    #[cfg_attr(
        not(feature = "provider-local-drafters"),
        expect(dead_code, reason = "only a drafter's pass reads it")
    )]
    len: usize,
}

impl Weight {
    /// Rows of the whole weight (the output width of [`linear`]).
    fn rows(&self) -> usize {
        self.parts.iter().map(Part::rows).sum()
    }

    /// The weight's one part when it is held in the dense kernels' layout
    /// (the fused kernels read one packed buffer).
    fn single_packed(&self) -> Option<&Packed> {
        match self.parts.as_slice() {
            [Part::Packed(p)] => Some(p),
            _ => None,
        }
    }

    /// [`Weight::single_packed`] when a call of `t` rows takes the
    /// matrix-vector kernels (at most [`GEMV_ROWS`]).
    fn gemv_part(&self, t: usize) -> Option<&Packed> {
        self.single_packed().filter(|_| t <= GEMV_ROWS)
    }

    /// Row `r` of the weight as f32 `[1, cols]` on its device: a float
    /// part's row, or a packed part's row decoded by the dense kernels.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a row past the weight's.
    #[cfg(feature = "provider-local-drafters")]
    fn row(&self, r: usize) -> Result<Tensor<2>, CucaError> {
        let mut at = r;
        for part in &self.parts {
            let rows = part.rows();
            if at >= rows {
                at -= rows;
                continue;
            }
            return Ok(match part {
                Part::Float(t) => t.clone().narrow(0, at, 1),
                Part::Packed(p) => mk::dense_dequant(
                    Tensor::zeros([1], &p.pool.device()),
                    p.pool.clone(),
                    (*p.tables).clone(),
                    &mk::DenseCall {
                        layout: p.layout,
                        tokens: 1,
                        row0: at,
                        count: 1,
                    },
                ),
            });
        }
        Err(err(format!(
            "row {r} lies outside a weight of {} rows",
            self.rows()
        )))
    }
}

/// A Gemma 4 multi-token-prediction drafter (`gemma4-assistant`) on the GPU,
/// mirroring the CPU [`Drafter`](super::mtp::Drafter): a four-layer,
/// query-only decoder whose layers attend to the K/V cache of the target
/// ([`GpuTransformer`]) it drafts for, so it owns no cache and adds none.
///
/// Its weights follow the rules of the module docs, but for the F16 token
/// embedding that serves as its LM head (`262144 x 256` for the E2B
/// drafter): the drafter only proposes, so it is held as Q8_0, 71 MB, as on
/// the CPU. A step ranks the whole head, or a list's rows when
/// `draft_vocab` names one ([`draft_rows`]).
#[cfg(feature = "provider-local-drafters")]
pub(crate) struct GpuDrafter {
    net: Weights,
    /// `nextn.pre_projection`: `2 * n_embd_out` to the drafter width.
    pre: Weight,
    /// `nextn.post_projection`: the drafter width to `n_embd_out`.
    post: Weight,
    /// The rows of the drafter's head a step ranks.
    scorer: DraftScorer,
    /// What the steps rank, shared by the sequences the drafter serves (a
    /// list's rows only: the drafter observes no conversation).
    ranking: Mutex<DraftState>,
    context_length: usize,
}

#[cfg(feature = "provider-local-drafters")]
impl Drop for GpuDrafter {
    fn drop(&mut self) {
        self.pre.parts.clear();
        self.post.parts.clear();
        self.net.release();
        return_device_memory(&self.net.device);
    }
}

#[cfg(feature = "provider-local-drafters")]
impl GpuDrafter {
    /// Load the drafter at `path` (index `content`) onto the device of
    /// `target`, with RoPE tables for `context_length` positions, its steps
    /// ranking the rows of its head a list `vocab` names, or every row (the
    /// default [`DraftVocab::Prefix`] too).
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when `target` is not a Gemma 4 model, the file
    /// is not a drafter, the hidden widths, vocabularies or K/V geometry
    /// differ, or a weight cannot be read; [`CucaError::Config`] for a draft
    /// vocabulary list that does not fit, [`CucaError::Io`] for one that
    /// cannot be read.
    pub(crate) fn open(
        content: &gguf::Content,
        target: &GpuTransformer,
        context_length: usize,
        vocab: &DraftVocab,
    ) -> Result<Self, CucaError> {
        if target.world() > 1 {
            return Err(CucaError::Config(format!(
                "tensor parallelism: a drafter cannot pair with a model split across {} devices",
                target.world()
            )));
        }
        if target.arch() != Arch::Gemma4 {
            return Err(err(format!(
                "the `gemma4-assistant` drafter pairs with a `gemma4` model, not `{}`",
                target.arch().name()
            )));
        }
        let hp = read_hparams(content)?;
        if !hp.arch.is_drafter() {
            return Err(err(format!(
                "`{}` is not a drafter architecture",
                hp.arch.name()
            )));
        }
        check_context(&hp, context_length)?;
        if hp.n_embd_out != target.n_embd() {
            return Err(err(format!(
                "drafter hidden width {} differs from the target's {}: it was trained for another model size",
                hp.n_embd_out,
                target.n_embd()
            )));
        }
        let target_layers = &target.weights[0].hp.layers;
        for (il, spec) in hp.layers.iter().enumerate() {
            let sliding = spec.window.is_some();
            let source = target_layers
                .iter()
                .rev()
                .find(|l| l.window.is_some() == sliding)
                .and_then(|l| target_layers.get(l.kv_source));
            if !source.is_some_and(|s| s.n_kv_head == spec.n_kv_head && s.head_dim == spec.head_dim)
            {
                return Err(err(format!(
                    "drafter layer {il} ({} attention) expects {} K/V heads of width {}, which the target's cache does not have",
                    if sliding { "sliding-window" } else { "full" },
                    spec.n_kv_head,
                    spec.head_dim
                )));
            }
        }
        let (n_embd, n_embd_out) = (hp.n_embd, hp.n_embd_out);
        let mut reader = WeightReader::open(content, &target.weights[0].device, None);
        let (pre, post, mut net) = persistent(&target.weights[0].device, &mut reader, |reader| {
            Ok::<_, CucaError>((
                reader.matrix("nextn.pre_projection.weight", n_embd, 2 * n_embd_out)?,
                reader.matrix("nextn.post_projection.weight", n_embd_out, n_embd)?,
                Weights::load(
                    reader,
                    &hp,
                    Tp::SOLO,
                    context_length,
                    None,
                    LayerRange::whole(&hp),
                    None,
                )?,
            ))
        })?;
        let n_vocab = net.head_parts()?.lm_head.rows();
        if n_vocab != target.vocab() {
            return Err(err(format!(
                "drafter vocabulary {n_vocab} differs from the target's {}",
                target.vocab()
            )));
        }
        // The drafter only proposes: its float LM head (the tied embedding)
        // is held as Q8_0, as on the CPU, a quarter of the bytes a step
        // reads.
        let lm = if content.tensor_infos.contains_key(name::OUTPUT) {
            name::OUTPUT
        } else {
            name::TOKEN_EMBD
        };
        if let Some(head) = net.head.as_mut() {
            head.lm_head.parts.clear();
            head.lm_head = persistent(&target.weights[0].device, &mut reader, |reader| {
                reader.matrix_q8_0(lm, n_vocab, n_embd)
            })?;
        }
        // Gemma's vocabulary is not numbered by frequency: the default prefix
        // halves the drafts accepted (Gemma 4 E2B: 75 % to 45 %), so the
        // default ranks every row, and a list ranks its own.
        let ranks = match vocab {
            DraftVocab::Prefix => &DraftVocab::Full,
            other => other,
        };
        let scorer = net.draft_scorer(&mut reader, content, ranks)?;
        finish_upload([&target.weights[0].device])?;
        Ok(Self {
            ranking: Mutex::new(scorer.state()),
            scorer,
            net,
            pre,
            post,
            context_length,
        })
    }

    /// Draft at most `k` tokens after the pending token `first` of the
    /// sequence whose block tables (one per K/V group of the target) are
    /// `tables`, as the CPU drafter.
    ///
    /// `hidden` is the target's final-norm hidden state at its last cached
    /// position (`Hidden::PostNorm` of its last forward pass), `len` the
    /// number of cached positions (`first` sits at position `len` and is not
    /// cached). Each step's logits go to `pick`, which chooses the token or
    /// ends the chain with `None`; the returned drafts are the tokens `pick`
    /// accepted. Every step uses the position `len`.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when `hidden` has the wrong width, `len` is
    /// zero, beyond the context length or the blocks `tables` holds, a
    /// block it reads is released, or a device operation fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "one drafting call's inputs; a struct would only rename them"
    )]
    pub(crate) fn draft(
        &self,
        target: &GpuTransformer,
        tables: &[BlockTable],
        hidden: &[f32],
        first: u32,
        len: usize,
        k: usize,
        pick: &mut dyn DraftPick,
    ) -> Result<Vec<u32>, CucaError> {
        let hp = &self.net.hp;
        if hidden.len() != hp.n_embd_out {
            return Err(err(format!(
                "drafter hidden state has {} floats, expected {}",
                hidden.len(),
                hp.n_embd_out
            )));
        }
        if len == 0 || len >= self.context_length {
            return Err(err(format!(
                "cannot draft at position {len}: the drafter's context is {}",
                self.context_length
            )));
        }
        // Handles to the target's pools live for this call only.
        let ext = target.ext_kv(tables, len)?;
        let pass = self.net.pass(
            None,
            &[PassSeq {
                start: len,
                t: 1,
                slot: 0,
                kv: PassKv::Drafter(&ext),
                rope: None,
            }],
        )?;
        let mut no_cache: KvLayers = Vec::new();
        let mut ranking = self.ranking.lock().unwrap_or_else(PoisonError::into_inner);
        let added = DraftScorer::take_round(&mut ranking);
        let mut drafts = Vec::with_capacity(k);
        let mut hidden = Tensor::<2>::from_data(
            TensorData::new(hidden.to_vec(), [1, hp.n_embd_out]),
            &self.net.device,
        );
        let mut token = first;
        for step in 0..k {
            // A draft the engine would drop whatever it is is not run.
            if step > 0 && !pick.more() {
                break;
            }
            let input = Tensor::cat(vec![target.embedding_tensor(token)?, hidden], 1);
            let mut x = linear(input, &self.pre);
            let mut h = None;
            for il in 0..hp.n_layer {
                (x, h) =
                    self.net
                        .layer(il, x, h.take(), &pass, &mut no_cache, &mut [], Some(&ext))?;
            }
            let normed = self.net.final_norm(x)?;
            hidden = linear(normed.clone(), &self.post);
            let Some(next_token) =
                self.scorer
                    .pick(&self.net, &mut ranking, normed, added, pick)?
            else {
                break;
            };
            token = next_token;
            drafts.push(token);
        }
        Ok(drafts)
    }
}

/// Read the attention weights of layer `il` (a gated attention packs
/// `[query | gate]` per head into its query projection, twice the width),
/// cut to the heads shard `tp` computes. `hp` and `spec` describe the layer
/// as it is in the file.
fn load_attention(
    reader: &mut WeightReader<'_>,
    hp: &Hparams,
    tp: Tp,
    il: usize,
    spec: &LayerSpec,
    layout: &LayerLayout,
) -> Result<AttnWeights, CucaError> {
    let n_embd = hp.n_embd;
    let (nh, nkv, d) = (spec.n_head, spec.n_kv_head, spec.head_dim);
    let q_width = nh * d;
    let q_rows = if hp.behavior.gated_attention {
        2 * q_width
    } else {
        q_width
    };
    let kv_width = nkv * d;
    let blk = |part: &str| name::blk(il, part);
    let owns = spec.owns_kv(il);
    let proj = |reader: &mut WeightReader<'_>, part: &str, shape: [usize; 2], bias: bool| {
        let cut = tp::part_cut(hp, layout, il, part, (shape[0], shape[1]), tp);
        reader.proj(il, part, shape, bias, &cut)
    };
    // A layer whose values are its keys ([`LayerLayout::v_from_k`], the
    // Gemma 4 mixture of experts' full-attention layers) reads the key
    // projection again as its value projection.
    let (v_part, v_bias) = if layout.v_from_k {
        (name::ATTN_K, layout.biases.k)
    } else {
        (name::ATTN_V, layout.biases.v)
    };

    let qkv = match layout.qkv {
        Qkv::Fused => {
            if !owns {
                return Err(err(format!(
                    "layer {il}: a fused attn_qkv layer cannot share another layer's K/V"
                )));
            }
            QkvWeights::Fused(proj(
                reader,
                name::ATTN_QKV,
                [q_width + 2 * kv_width, n_embd],
                layout.biases.q,
            )?)
        }
        Qkv::Split => {
            // One device weight for the three projections when they share a
            // dtype: one matrix-vector launch per step.
            // The `attn_gate` rows go after `[q | k | v]` when the layer
            // has them.
            let gate_rows = if layout.attn_gate { q_width } else { 0 };
            let stacked = if owns && tp.world == 1 {
                let (q, k, v, g) = (
                    blk(name::ATTN_Q),
                    blk(name::ATTN_K),
                    blk(v_part),
                    blk(name::ATTN_GATE),
                );
                let mut parts = vec![
                    (q.as_str(), q_rows),
                    (k.as_str(), kv_width),
                    (v.as_str(), kv_width),
                ];
                if gate_rows > 0 {
                    parts.push((g.as_str(), gate_rows));
                }
                match reader.stacked(&parts, n_embd)? {
                    Some(w) => Some(w),
                    // Several dtypes: a part per tensor, when they fit one
                    // launch.
                    None => {
                        let mut all = Vec::new();
                        for (name, rows) in &parts {
                            all.extend(reader.matrix(name, *rows, n_embd)?.parts);
                        }
                        (all.len() <= mk::GEMV_PARTS
                            && all.iter().all(|p| matches!(p, Part::Packed(_))))
                        .then_some(Weight { parts: all })
                    }
                }
            } else {
                None
            };
            match stacked {
                Some(w) => {
                    let biases = [
                        (name::ATTN_Q, q_rows, layout.biases.q),
                        (name::ATTN_K, kv_width, layout.biases.k),
                        (v_part, kv_width, v_bias),
                    ];
                    let bias = if biases.iter().any(|b| b.2) {
                        let mut parts = Vec::with_capacity(3);
                        for (part, rows, has) in biases {
                            parts.push(if has {
                                reader.vector(&name::blk_bias(il, part), rows)?
                            } else {
                                Tensor::zeros([rows], reader.device)
                            });
                        }
                        Some(Tensor::cat(parts, 0))
                    } else {
                        None
                    };
                    QkvWeights::Stacked {
                        w,
                        bias,
                        q_rows,
                        kv_rows: kv_width,
                        gate_rows,
                    }
                }
                None => {
                    let q = proj(reader, name::ATTN_Q, [q_rows, n_embd], layout.biases.q)?;
                    let kv = if owns {
                        Some((
                            proj(reader, name::ATTN_K, [kv_width, n_embd], layout.biases.k)?,
                            proj(reader, v_part, [kv_width, n_embd], v_bias)?,
                        ))
                    } else {
                        None
                    };
                    let projs: Vec<&Proj> = std::iter::once(&q)
                        .chain(kv.iter().flat_map(|(k, v)| [k, v]))
                        .collect();
                    let bias = projs.iter().any(|p| p.bias.is_some()).then(|| {
                        let parts = projs
                            .iter()
                            .map(|p| {
                                p.bias
                                    .clone()
                                    .unwrap_or_else(|| Tensor::zeros([p.w.rows()], reader.device))
                            })
                            .collect();
                        Tensor::cat(parts, 0)
                    });
                    QkvWeights::Split { q, kv, bias }
                }
            }
        }
    };
    let gate = if layout.attn_gate && !matches!(qkv, QkvWeights::Stacked { .. }) {
        Some(proj(reader, name::ATTN_GATE, [q_width, n_embd], false)?)
    } else {
        None
    };
    Ok(AttnWeights {
        qkv,
        q_norm: reader.opt_vector(
            layout.q_norm,
            &blk(name::ATTN_Q_NORM),
            if hp.behavior.qk_norm_full { q_width } else { d },
        )?,
        k_norm: reader.opt_vector(
            layout.k_norm,
            &blk(name::ATTN_K_NORM),
            if hp.behavior.qk_norm_full {
                kv_width
            } else {
                d
            },
        )?,
        v_norm: hp.behavior.gemma4_extras && owns,
        gate,
        // Its columns follow the shard's heads; its bias (whole) is added
        // once after the shards' outputs are summed.
        wo: proj(
            reader,
            name::ATTN_OUTPUT,
            [n_embd, q_width],
            layout.biases.o,
        )?,
        #[cfg(feature = "provider-local-qwen4")]
        indexer: match spec.qsa {
            Some(q) => Some(Box::new(gated::load_indexer(reader, hp, il, q)?)),
            None => None,
        },
    })
}

/// Transpose each of the `heads` row-major `[rows, cols]` matrices of
/// `values` to `[cols, rows]`.
fn transpose_heads(values: &[f32], heads: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; values.len()];
    for h in 0..heads {
        for r in 0..rows {
            for c in 0..cols {
                out[(h * cols + c) * rows + r] = values[(h * rows + r) * cols + c];
            }
        }
    }
    out
}

/// Read the latent-attention weights of layer `il`: the low-rank query, the
/// latent projection and the per-head up-projections (dequantized on the
/// host, held as f32: two small batched products use them).
fn load_mla(
    reader: &mut WeightReader<'_>,
    hp: &Hparams,
    il: usize,
    spec: &LayerSpec,
    mla: &MlaSpec,
) -> Result<MlaWeights, CucaError> {
    let n_embd = hp.n_embd;
    let nh = spec.n_head;
    let blk = |part: &str| name::blk(il, part);
    // Stored `[n_head, kv_lora, nope]` and `[n_head, v_head, kv_lora]`.
    let k_b = reader.host_floats(&blk(name::ATTN_K_B), &[nh, mla.kv_lora, mla.nope])?;
    let v_b = reader.host_floats(&blk(name::ATTN_V_B), &[nh, mla.v_head, mla.kv_lora])?;
    let k_b = transpose_heads(&k_b, nh, mla.kv_lora, mla.nope);
    let v_b = transpose_heads(&v_b, nh, mla.v_head, mla.kv_lora);
    let (q_a, kv_a) = (blk(name::ATTN_Q_A), blk(name::ATTN_KV_A_MQA));
    let qkv_a = match reader.stacked(&[(&q_a, mla.q_lora), (&kv_a, mla.latent_width())], n_embd)? {
        Some(w) => w,
        None => {
            let mut parts = reader.matrix(&q_a, mla.q_lora, n_embd)?.parts;
            parts.extend(reader.matrix(&kv_a, mla.latent_width(), n_embd)?.parts);
            Weight { parts }
        }
    };
    Ok(MlaWeights {
        qkv_a,
        q_a_norm: reader.vector(&blk(name::ATTN_Q_A_NORM), mla.q_lora)?,
        q_b: reader.matrix(&blk(name::ATTN_Q_B), nh * mla.q_head(), mla.q_lora)?,
        kv_a_norm: reader.vector(&blk(name::ATTN_KV_A_NORM), mla.kv_lora)?,
        k_b: Tensor::from_data(
            TensorData::new(k_b, [nh, mla.nope, mla.kv_lora]),
            reader.device,
        ),
        v_b: Tensor::from_data(
            TensorData::new(v_b, [nh, mla.kv_lora, mla.v_head]),
            reader.device,
        ),
        wo: Proj {
            w: reader.matrix(&blk(name::ATTN_OUTPUT), n_embd, nh * mla.v_head)?,
            bias: None,
        },
    })
}

/// Read the gated delta-net weights of layer `il` (`layout` says whether its
/// pairs are merged).
fn load_delta(
    reader: &mut WeightReader<'_>,
    hp: &Hparams,
    il: usize,
    spec: &DeltaSpec,
    layout: &LayerLayout,
) -> Result<DeltaWeights, CucaError> {
    let n_embd = hp.n_embd;
    let (cd, taps, nv) = (spec.conv_dim(), spec.conv_kernel, spec.n_v_heads);
    let blk = |part: &str| name::blk(il, part);
    // Stored `[conv_dim][conv_kernel]`; the taps go to the device as
    // `[conv_kernel, conv_dim]` so one tap is a contiguous row.
    let stored = reader.host_floats(&blk(name::SSM_CONV1D), &[cd, taps])?;
    let mut conv = vec![0f32; taps * cd];
    for c in 0..cd {
        for i in 0..taps {
            conv[i * cd + c] = stored[c * taps + i];
        }
    }
    let qkv_gate: &[(String, usize)] = &if layout.qkv_gate_merged {
        vec![(blk(name::ATTN_QKV_GATE), cd + spec.value_dim())]
    } else {
        vec![
            (blk(name::ATTN_QKV), cd),
            (blk(name::ATTN_GATE), spec.value_dim()),
        ]
    };
    let beta_alpha: &[(String, usize)] = &if layout.beta_alpha_merged {
        vec![(blk(name::SSM_BETA_ALPHA), 2 * nv)]
    } else {
        vec![(blk(name::SSM_BETA), nv), (blk(name::SSM_ALPHA), nv)]
    };
    let parts: Vec<(&str, usize)> = qkv_gate
        .iter()
        .chain(beta_alpha)
        .map(|(n, rows)| (n.as_str(), *rows))
        .collect();
    let input = match reader.stacked(&parts, n_embd)? {
        Some(w) => w,
        None => {
            // `[q | k | v | z]` in the file's dtypes, then `[beta | alpha]`
            // packed in its own (or as f32 words): the parts of one weight.
            let mut parts = match merged::load_pair(
                reader,
                layout.qkv_gate_merged,
                [
                    &blk(name::ATTN_QKV_GATE),
                    &blk(name::ATTN_QKV),
                    &blk(name::ATTN_GATE),
                ],
                [cd, spec.value_dim()],
                n_embd,
            )? {
                merged::GPair::Merged(w, _) => w.parts,
                merged::GPair::Split(a, b) => a.parts.into_iter().chain(b.parts).collect(),
            };
            let ba_name = blk(if layout.beta_alpha_merged {
                name::SSM_BETA_ALPHA
            } else {
                name::SSM_BETA
            });
            // Quantized `beta` and `alpha` of one dtype stay in it; float
            // ones (or two dtypes) become f32 words.
            let mut quantized = true;
            for (tensor, _) in beta_alpha {
                quantized &= !matches!(
                    tensor_info(reader.content, tensor)?.dtype,
                    GgufType::Ggml(GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16)
                );
            }
            let ba_parts: Vec<(&str, usize)> = beta_alpha
                .iter()
                .map(|(n, rows)| (n.as_str(), *rows))
                .collect();
            let stacked = if quantized {
                reader.stacked(&ba_parts, n_embd)?
            } else {
                None
            };
            let ba = match stacked {
                Some(w) if w.parts.iter().all(|p| matches!(p, Part::Packed(_))) => w,
                _ => {
                    let mut values = Vec::with_capacity(2 * nv * n_embd);
                    for (tensor, rows) in beta_alpha {
                        values.extend(reader.host_floats(tensor, &[*rows, n_embd])?);
                    }
                    reader.packed_f32(&ba_name, &values, 2 * nv, n_embd)?
                }
            };
            parts.extend(ba.parts);
            Weight { parts }
        }
    };
    let mut head_row = |tensor: String| -> Result<Tensor<2>, CucaError> {
        let values = reader.host_floats(&tensor, &[nv])?;
        Ok(Tensor::from_data(
            TensorData::new(values, [1, nv]),
            reader.device,
        ))
    };
    let a = head_row(name::blk_bare(il, name::SSM_A))?;
    let dt_bias = head_row(name::blk_bias(il, name::SSM_DT))?;
    Ok(DeltaWeights {
        spec: *spec,
        input,
        out: reader.matrix(&blk(name::SSM_OUT), n_embd, spec.value_dim())?,
        conv: Tensor::from_data(TensorData::new(conv, [taps, cd]), reader.device),
        norm: reader.vector(&blk(name::SSM_NORM), spec.head_v_dim)?,
        a,
        dt_bias,
    })
}

/// Read every weight of layer `il` that shard `tp` holds; with `tiers`, the
/// layer's experts stay in the file. `hp` and `spec` describe the layer as
/// it is in the file.
fn load_layer(
    reader: &mut WeightReader<'_>,
    hp: &Hparams,
    tp: Tp,
    il: usize,
    spec: &LayerSpec,
    layout: &LayerLayout,
    tiers: Option<&TierPlan>,
) -> Result<LayerWeights, CucaError> {
    let n_embd = hp.n_embd;
    let blk = |part: &str| name::blk(il, part);
    let matrix = |reader: &mut WeightReader<'_>, part: &str, rows: usize, cols: usize| {
        let cut = tp::part_cut(hp, layout, il, part, (rows, cols), tp);
        reader.matrix_cut(&blk(part), (rows, cols), &cut)
    };

    let mixer = match (spec.delta(), spec.mla) {
        (Some(delta), _) => Mixer::Delta(Box::new(load_delta(reader, hp, il, delta, layout)?)),
        (None, Some(mla)) => Mixer::Mla(Box::new(load_mla(reader, hp, il, spec, &mla)?)),
        #[cfg(feature = "provider-local-deepseek41")]
        (None, None) if hp.behavior.compressed_attention => {
            Mixer::Csa(Box::new(hyper::load_csa(reader, hp, il, spec)?))
        }
        (None, None) => Mixer::Attention(load_attention(reader, hp, tp, il, spec, layout)?),
    };

    let ffn = match (layout.ffn, hp.moe) {
        (Ffn::Dense { ff, fused }, _) => {
            // One device weight whose rows alternate gate and up when they
            // share a dtype: one matrix-vector launch with the activation
            // per step ([`fused::glu_gemv`]).
            let (up, gate) = (blk(name::FFN_UP), blk(name::FFN_GATE));
            let parts: &[(&str, usize)] = if fused {
                &[(&up, 2 * ff)]
            } else {
                &[(&gate, ff), (&up, ff)]
            };
            let interleaved = if tp.world == 1 {
                reader.interleaved(parts, ff, n_embd)?
            } else {
                None
            };
            FfnWeights::Dense {
                gate_up: match interleaved {
                    Some(w) => GateUp::Interleaved { w, ff },
                    None if fused => GateUp::Fused {
                        up: matrix(reader, name::FFN_UP, 2 * ff, n_embd)?,
                        ff: ff / tp.world,
                    },
                    None => GateUp::Split {
                        gate: matrix(reader, name::FFN_GATE, ff, n_embd)?,
                        up: matrix(reader, name::FFN_UP, ff, n_embd)?,
                    },
                },
                down: matrix(reader, name::FFN_DOWN, n_embd, ff)?,
            }
        }
        (
            Ffn::Moe {
                ff,
                shared_ff,
                fused,
            },
            Some(spec),
        ) => {
            let gate_inp = match shared_ff {
                Some(_) if !hp.behavior.shared_expert_ungated && !hp.behavior.dual_branch_moe => {
                    Some(reader.host_floats(&blk(name::FFN_GATE_INP_SHEXP), &[n_embd])?)
                }
                _ => None,
            };
            let (router, gate) = reader.router(il, spec.n_expert, n_embd, gate_inp)?;
            FfnWeights::Moe {
                spec,
                ext: match &hp.moe_ext {
                    Some(ext) => Some(Box::new(GpuRouterExt {
                        scoring: match ext.gating {
                            Gating::SqrtSoftplus => mk::Scoring::SqrtSoftplus,
                            Gating::Softmax => mk::Scoring::Softmax,
                            Gating::Sigmoid => {
                                return Err(err("the sigmoid router is not supported on the GPU"));
                            }
                        },
                        bias: if reader
                            .content
                            .tensor_infos
                            .contains_key(&name::blk_bias(il, name::EXP_PROBS_B))
                        {
                            Some(
                                reader.vector(
                                    &name::blk_bias(il, name::EXP_PROBS_B),
                                    spec.n_expert,
                                )?,
                            )
                        } else {
                            None
                        },
                        clamp: ext.clamp[il],
                        clamp_shared: ext.clamp_shared[il],
                    })),
                    None => None,
                },
                router,
                experts: reader.expert_bank(il, spec.n_expert, ff, n_embd, fused, tiers, tp)?,
                shared: match shared_ff {
                    // A dual-branch layer's dense FFN is not a shared
                    // expert: [`GpuDual`] holds it.
                    Some(_) if hp.behavior.dual_branch_moe => None,
                    Some(sff) => Some(GpuShared {
                        gate_up: match (tp.world == 1)
                            .then(|| {
                                reader.stacked(
                                    &[
                                        (&blk(name::FFN_GATE_SHEXP), sff),
                                        (&blk(name::FFN_UP_SHEXP), sff),
                                    ],
                                    n_embd,
                                )
                            })
                            .transpose()?
                            .flatten()
                        {
                            Some(up) => GateUp::Fused { up, ff: sff },
                            None => GateUp::Split {
                                gate: matrix(reader, name::FFN_GATE_SHEXP, sff, n_embd)?,
                                up: matrix(reader, name::FFN_UP_SHEXP, sff, n_embd)?,
                            },
                        },
                        down: matrix(reader, name::FFN_DOWN_SHEXP, n_embd, sff)?,
                        gate,
                    }),
                    None => None,
                },
            }
        }
        (Ffn::Moe { .. }, None) => return Err(err("expert tensors without an expert count")),
    };

    let dual = match (hp.moe, layout.ffn) {
        (
            Some(spec),
            Ffn::Moe {
                shared_ff: Some(ff),
                ..
            },
        ) if hp.behavior.dual_branch_moe => {
            let (up, gate) = (blk(name::FFN_UP), blk(name::FFN_GATE));
            let gate_up = match reader.interleaved(&[(&gate, ff), (&up, ff)], ff, n_embd)? {
                Some(w) => GateUp::Interleaved { w, ff },
                None => GateUp::Split {
                    gate: reader.matrix(&gate, ff, n_embd)?,
                    up: reader.matrix(&up, ff, n_embd)?,
                },
            };
            let inv = (n_embd as f32).sqrt().recip();
            let router_norm: Vec<f32> = reader
                .host_floats(&name::blk_scale(il, name::FFN_GATE_INP), &[n_embd])?
                .into_iter()
                .map(|v| v * inv)
                .collect();
            Some(Box::new(GpuDual {
                gate_up,
                down: reader.matrix(&blk(name::FFN_DOWN), n_embd, ff)?,
                pre_moe: reader.vector(&blk(name::PRE_FFW_NORM_2), n_embd)?,
                post_dense: reader.vector(&blk(name::POST_FFW_NORM_1), n_embd)?,
                post_moe: reader.vector(&blk(name::POST_FFW_NORM_2), n_embd)?,
                router_norm: Tensor::from_data(
                    TensorData::new(router_norm, [n_embd]),
                    reader.device,
                ),
                expert_scale: reader
                    .vector(&name::blk_scale(il, name::FFN_DOWN_EXPS), spec.n_expert)?,
            }))
        }
        _ => None,
    };

    let (ple, out_scale) = if hp.behavior.gemma4_extras {
        let ple = match hp.ple_dim {
            Some(dim) => Some(PleLayer {
                inp_gate: reader.matrix(&blk(name::INP_GATE), dim, n_embd)?,
                proj: reader.matrix(&blk(name::PROJ), n_embd, dim)?,
                post_norm: reader.vector(&blk(name::POST_NORM), n_embd)?,
            }),
            None => None,
        };
        (ple, Some(reader.scalar(&blk(name::LAYER_OUTPUT_SCALE))?))
    } else {
        (None, None)
    };

    Ok(LayerWeights {
        attn_norm: reader.opt_vector(hp.behavior.pre_norms, &blk(name::ATTN_NORM), n_embd)?,
        mixer,
        post_attn_norm: reader.opt_vector(
            layout.post_attn_norm,
            &blk(name::POST_ATTENTION_NORM),
            n_embd,
        )?,
        ffn_norm: reader.opt_vector(
            hp.behavior.pre_norms,
            &blk(ffn_norm_part(hp.behavior.ffn_norm_is_post_attention)),
            n_embd,
        )?,
        ffn,
        post_ffw_norm: reader.opt_vector(
            layout.post_ffw_norm,
            &blk(name::POST_FFW_NORM),
            n_embd,
        )?,
        ple,
        out_scale,
        #[cfg(feature = "provider-local-deepseek41")]
        hc: if hp.behavior.hyper_connections {
            Some(Box::new(hyper::load_hc(reader, hp, il)?))
        } else {
            None
        },
        #[cfg(feature = "provider-local-qwen4")]
        gated: if hp.behavior.gated_residual {
            Some(Box::new(gated::load_layer_sites(reader, hp, il, layout)?))
        } else {
            None
        },
        #[cfg(feature = "provider-local-qwen4")]
        ngram: match &hp.ngram {
            Some(ng) if ng.layer == il => Some(Box::new(gated::load_ngram(reader, hp, il)?)),
            _ => None,
        },
        dual,
    })
}

/// One sequence of a forward step, as [`Weights::forward_layers`] hands it
/// to the K/V and recurrent-state code.
struct Seg<'a> {
    /// Position of its first row.
    start: usize,
    /// First row among the step's concatenated rows, and the row count.
    offset: usize,
    t: usize,
    tables: &'a [BlockTable],
    /// The recurrent-state slot (hybrid models).
    slot: usize,
    want: Want,
    hidden: Hidden,
    /// Only the greedy pick of each logits row is read
    /// ([`SeqRows::greedy`](super::SeqRows::greedy)).
    greedy: bool,
    /// The tokens of the rows.
    #[cfg_attr(
        not(any(
            feature = "provider-local-deepseek41",
            feature = "provider-local-qwen4"
        )),
        expect(dead_code, reason = "read only by the Engram and n-gram lookups")
    )]
    tokens: &'a [u32],
    /// The sequence's tokens before `start`.
    #[cfg_attr(
        not(any(
            feature = "provider-local-deepseek41",
            feature = "provider-local-qwen4"
        )),
        expect(dead_code, reason = "read only by the Engram and n-gram lookups")
    )]
    history: &'a [u32],
}

/// Host-side row ranges, coalescing a range that continues the last one.
pub(super) fn push_rows(ranges: &mut Vec<Range<usize>>, rows: Range<usize>) {
    match ranges.last_mut() {
        Some(last) if last.end == rows.start => last.end = rows.end,
        _ => ranges.push(rows),
    }
}

/// The rows `ranges` (ascending, not empty) of `x`, one after the other.
fn take_rows(x: Tensor<2>, ranges: &[Range<usize>]) -> Tensor<2> {
    let [total, _] = x.dims();
    match ranges {
        [rows] => row_range(x, rows, total),
        _ => Tensor::cat(
            ranges
                .iter()
                .map(|r| x.clone().narrow(0, r.start, r.len()))
                .collect(),
            0,
        ),
    }
}

/// The pass inputs of the sequences `segs`, over the target's own blocks.
fn trunk_seqs<'a>(layout: &'a KvLayout, segs: &[Seg<'a>]) -> Vec<PassSeq<'a>> {
    segs.iter()
        .map(|s| PassSeq {
            start: s.start,
            t: s.t,
            slot: s.slot,
            rope: None,
            kv: PassKv::Trunk {
                layout,
                tables: s.tables,
            },
        })
        .collect()
}

impl Weights {
    /// The residual stream `[t, n_embd]` the layers start from, for the
    /// concatenated rows `embeddings`, and the Gemma 4 per-layer inputs
    /// `(ctx + tok) / sqrt(2)`: the projected embeddings merged with the
    /// token-identity rows `per_layer`.
    fn embed_input(
        &self,
        embeddings: Vec<f32>,
        per_layer: Option<Vec<f32>>,
    ) -> (Tensor<2>, Option<Tensor<3>>) {
        let hp = &self.hp;
        let dev = &self.device;
        let eps = hp.eps;
        let t = embeddings.len() / hp.n_embd;
        let x = Tensor::<2>::from_data(TensorData::new(embeddings, [t, hp.n_embd]), dev);
        let ple = match (&self.ple, hp.ple_dim, per_layer) {
            (Some(ple), Some(dim), Some(tokens)) => {
                let tokens =
                    Tensor::<3>::from_data(TensorData::new(tokens, [t, hp.n_layer, dim]), dev);
                let ctx = linear(x.clone(), &ple.proj)
                    .mul_scalar(1.0 / (hp.n_embd as f64).sqrt())
                    .reshape([t, hp.n_layer, dim]);
                let ctx = rms(ctx, Some(&ple.proj_norm), eps);
                Some((ctx + tokens).mul_scalar(FRAC_1_SQRT_2))
            }
            _ => None,
        };
        // A gated-residual stream starts as copies of the embedding.
        let x = match hp.gated {
            Some(g) => Tensor::cat(vec![x; g.streams], 1),
            None => x,
        };
        (x, ple)
    }

    /// The layers over the concatenated rows `embeddings` of the sequences
    /// `segs` describe, then the final norm and the LM head over the rows
    /// the sequences want (the whole model on this one device), or the
    /// stage's carry (`export` lists the layers whose new rows it returns).
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when a block table lacks a block the pass
    /// reads or writes, a slot has no state or a device readback fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pools, the layout, the slots, the exported layers and the inputs are independent"
    )]
    fn forward_layers(
        &self,
        kv: &mut KvLayers,
        layout: &KvLayout,
        slots: &mut [DeltaSlot],
        export: &[usize],
        embeddings: Vec<f32>,
        per_layer: Option<Vec<f32>>,
        segs: &[Seg<'_>],
    ) -> Result<Ran, CucaError> {
        let (x, ple) = self.embed_input(embeddings, per_layer);
        self.run_layers(x, ple, &[], export, kv, layout, slots, segs)
    }

    /// Write the rows another stage cached for the K/V sources it holds into
    /// the mirror pools of this device ([`StagePart::mirror`]), through the blocks
    /// each sequence's pass already resolved.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for rows of a layer without a mirror pool or
    /// of the wrong size, or a sequence without blocks for the layer.
    fn write_mirror(
        &self,
        pass: &Pass,
        kv: &mut KvLayers,
        mirror: &[MirrorRows],
    ) -> Result<(), CucaError> {
        // Everything that can fail is checked before any pool is taken out of
        // `kv`, so that a rejected call leaves every pool in place.
        let mut plan = Vec::with_capacity(mirror.len());
        for m in mirror {
            let spec = self
                .hp
                .layers
                .get(m.layer)
                .ok_or_else(|| err(format!("layer {} does not exist", m.layer)))?;
            let (nkv, d) = (spec.n_kv_head, spec.head_dim);
            if m.seqs.len() != pass.seqs.len() {
                return Err(err(format!(
                    "layer {}: rows for {} sequences in a step of {}",
                    m.layer,
                    m.seqs.len(),
                    pass.seqs.len()
                )));
            }
            if kv.get(m.layer).is_none_or(Option::is_none) {
                return Err(err(format!("layer {} has no mirrored K/V pool", m.layer)));
            }
            let mut writes = Vec::with_capacity(pass.seqs.len());
            for (seq, (k, v)) in pass.seqs.iter().zip(&m.seqs) {
                let want = nkv * seq.t * d;
                if k.len() != want || v.len() != want {
                    return Err(err(format!(
                        "layer {}: {} key and {} value values for {want} expected",
                        m.layer,
                        k.len(),
                        v.len()
                    )));
                }
                writes.push(&seq.visible(m.layer, spec.window)?.1.writes);
            }
            plan.push((m, nkv, d, writes));
        }
        for (m, nkv, d, writes) in plan {
            let Some(mut pool) = kv[m.layer].take() else {
                return Err(err(format!("layer {} has no mirrored K/V pool", m.layer)));
            };
            for ((seq, (k, v)), writes) in pass.seqs.iter().zip(&m.seqs).zip(writes) {
                let upload = |rows: &[f32]| {
                    Tensor::<4>::from_data(
                        TensorData::new(rows.to_vec(), [1, nkv, seq.t, d]),
                        &self.device,
                    )
                };
                pool = pool.write(writes, 0, &upload(k), Some(&upload(v)));
            }
            kv[m.layer] = Some(pool);
        }
        Ok(())
    }

    /// The new rows of the layers `export` in the pools `kv`, per sequence of
    /// the pass: what a later stage mirrors ([`MirrorRows`]).
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a layer without a pool or a sequence
    /// without blocks for it, or a failed device read.
    fn read_export(
        &self,
        pass: &Pass,
        kv: &KvLayers,
        export: &[usize],
    ) -> Result<Vec<MirrorRows>, CucaError> {
        export
            .iter()
            .map(|&il| {
                let spec = self
                    .hp
                    .layers
                    .get(il)
                    .ok_or_else(|| err(format!("layer {il} does not exist")))?;
                let pool = kv
                    .get(il)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| err(format!("layer {il} has no K/V pool to export")))?;
                let mut seqs = Vec::with_capacity(pass.seqs.len());
                for seq in &pass.seqs {
                    let (k, v) = pool.read(&seq.visible(il, spec.window)?.1.writes);
                    let v = match v {
                        Some(v) => read_f32(v, "exported values")?,
                        None => Vec::new(),
                    };
                    seqs.push((read_f32(k, "exported keys")?, v));
                }
                Ok(MirrorRows { layer: il, seqs })
            })
            .collect()
    }

    /// The layers `first..end` over the residual stream `x` of the sequences
    /// `segs` describe (`ple` Gemma 4's per-layer inputs), then, from the
    /// last layer of the model, the final norm and the LM head over the rows
    /// they want, or else the stream and the new rows of the layers `export`
    /// for the next stage.
    ///
    /// # Errors
    ///
    /// As [`Weights::forward_layers`].
    #[expect(
        clippy::too_many_arguments,
        reason = "the residual stream, the mirrored and exported K/V and the pass's state are independent inputs"
    )]
    fn run_layers(
        &self,
        mut x: Tensor<2>,
        ple: Option<Tensor<3>>,
        mirror: &[MirrorRows],
        export: &[usize],
        kv: &mut KvLayers,
        layout: &KvLayout,
        slots: &mut [DeltaSlot],
        segs: &[Seg<'_>],
    ) -> Result<Ran, CucaError> {
        let more = self.end < self.hp.n_layer;
        // The first stage computed the per-layer inputs: the later ones get
        // them from its carry.
        let per_layer = match (&ple, more && self.first == 0) {
            (Some(ple), true) => Some(read_f32(ple.clone(), "per-layer inputs")?),
            _ => None,
        };
        let seqs = trunk_seqs(layout, segs);
        #[cfg(feature = "provider-local-qwen4")]
        let mut pass = self.pass(ple, &seqs)?;
        #[cfg(not(feature = "provider-local-qwen4"))]
        let pass = self.pass(ple, &seqs)?;
        #[cfg(feature = "provider-local-qwen4")]
        {
            pass.ngram = self.ngram_rows(segs)?;
        }
        // A verification call records what a rollback into it replays; any
        // other call drops the slot's last record.
        for seg in segs {
            if let Some(slot) = slots.get_mut(seg.slot) {
                slot.verify = (seg.want == Want::All
                    && (2..=super::cpu::MAX_VERIFY_ROWS).contains(&seg.t))
                .then(|| VerifyRecord::new(seg.start, seg.t, slot.layers.len()));
            }
        }
        self.write_mirror(&pass, kv, mirror)?;
        // `Hidden::Layers`: the rows of every layer a sequence's set names,
        // as the CPU engine reads them (a gated stack reads layer `il - 1`'s
        // as layer `il`'s block input).
        let gated = self.hp.gated.is_some();
        let wants = |l: usize| {
            segs.iter()
                .any(|s| matches!(s.hidden, Hidden::Layers(set) if set.contains(l)))
        };
        let mut taps: Vec<(usize, Tensor<2>)> = Vec::new();
        // A gated block leaves its write-back to the next block's site norm,
        // a plain block its next block's normed input to its last launch.
        #[cfg(feature = "provider-local-qwen4")]
        let mut pending = None;
        let mut normed = None;
        for il in self.first..self.end {
            #[cfg(feature = "provider-local-qwen4")]
            if let Some(g) = &self.layers[il - self.first].gated {
                let lw = &self.layers[il - self.first];
                let tap = il > 0 && wants(il - 1);
                let (next, p, mixed) =
                    self.gated_layer(il, lw, g, x, pending.take(), &pass, kv, slots, tap)?;
                taps.extend(mixed.map(|m| (il - 1, m)));
                pending = Some(p);
                x = next;
                continue;
            }
            let (y, next) = self.layer(il, x, normed.take(), &pass, kv, slots, None)?;
            normed = next;
            if !gated && wants(il) {
                taps.push((il, y.clone()));
            }
            x = y;
        }
        #[cfg(feature = "provider-local-qwen4")]
        {
            x = self.settle_gated(x, pending)?;
        }
        if !more {
            let mut outs = self.finish(x, segs)?;
            give_layers(&mut outs, segs, &taps)?;
            return Ok(Ran::Done(outs));
        }
        let rows = self.read_export(&pass, kv, export)?;
        Ok(Ran::Rows {
            hidden: read_f32(x, "the residual stream")?,
            pre: None,
            per_layer,
            kv: rows,
        })
    }

    /// The final norm and the LM head over the rows of `x` (one row per
    /// token of the step) the sequences `segs` want.
    ///
    /// The final norm runs over every row of a sequence that wants all
    /// logits or every position's hidden row, else over its last row only
    /// (it is row-independent). The selected rows of all sequences share
    /// one norm and one LM head matmul, so the head weight is read once. A
    /// sequence that wants [`Hidden::Residual`] gets every one of its rows of
    /// `x` itself, the stream entering the final norm (or the head site).
    fn finish(&self, x: Tensor<2>, segs: &[Seg<'_>]) -> Result<Vec<Forward>, CucaError> {
        let n_embd = self.hp.n_embd;
        let normed_rows =
            |seg: &Seg<'_>| matches!(seg.hidden, Hidden::PostNorm | Hidden::PostNormAll);
        let mut residual_ranges: Vec<Range<usize>> = Vec::new();
        for seg in segs.iter().filter(|s| s.hidden == Hidden::Residual) {
            push_rows(&mut residual_ranges, seg.offset..seg.offset + seg.t);
        }
        let residual =
            (!residual_ranges.is_empty()).then(|| take_rows(x.clone(), &residual_ranges));
        let mut outs: Vec<Forward> = segs.iter().map(|_| Forward::default()).collect();
        let mut ranges: Vec<Range<usize>> = Vec::new();
        // Per sequence: first row among the normed rows, row count, whether
        // those are all of its rows.
        let mut plan = Vec::with_capacity(segs.len());
        let mut at = 0;
        for seg in segs {
            let all_hidden = seg.hidden == Hidden::PostNormAll;
            if seg.want == Want::None && !all_hidden {
                plan.push(None);
                continue;
            }
            let all_rows = all_hidden || seg.want == Want::All;
            let (from, n) = if all_rows {
                (seg.offset, seg.t)
            } else {
                (seg.offset + seg.t - 1, 1)
            };
            push_rows(&mut ranges, from..from + n);
            plan.push(Some((at, n, all_rows)));
            at += n;
        }
        if ranges.is_empty() {
            give_residual(&mut outs, segs, residual)?;
            return Ok(outs);
        }
        let normed = self.final_norm(take_rows(x, &ranges))?;

        // The logits rows among the normed rows, per sequence: first row
        // among the head's rows and row count.
        let mut logit_ranges: Vec<Range<usize>> = Vec::new();
        let mut spans = Vec::with_capacity(segs.len());
        let mut lat = 0;
        for (seg, p) in segs.iter().zip(&plan) {
            let Some((at, n, all_rows)) = *p else {
                spans.push(None);
                continue;
            };
            let (from, rows) = match seg.want {
                Want::None => {
                    spans.push(None);
                    continue;
                }
                Want::Last if all_rows => (at + n - 1, 1),
                Want::Last | Want::All => (at, n),
            };
            push_rows(&mut logit_ranges, from..from + rows);
            spans.push(Some((lat, rows)));
            lat += rows;
        }
        let wants_hidden = segs
            .iter()
            .zip(&plan)
            .any(|(seg, p)| p.is_some() && normed_rows(seg));
        // The head is queued before the hidden-state readback so the device
        // keeps working through it instead of idling at that sync point.
        // When every sequence that wants logits decodes greedily, the device
        // picks each row's token too and only the picks come back.
        let greedy = segs
            .iter()
            .zip(&spans)
            .all(|(seg, span)| span.is_none() || seg.greedy);
        let logits = if logit_ranges.is_empty() {
            None
        } else {
            let logits = self.head(take_rows(normed.clone(), &logit_ranges))?;
            Some(if greedy {
                let head = self.head_parts()?;
                greedy_kernel::greedy(logits, head.suppress.as_ref(), None, &head.none, false)
            } else {
                logits
            })
        };
        if wants_hidden {
            let flat = read_f32(normed, "hidden states")?;
            if let ([seg], [Some(_)]) = (segs, plan.as_slice()) {
                if normed_rows(seg) {
                    outs[0].hidden = Some(flat);
                }
            } else {
                for ((out, seg), p) in outs.iter_mut().zip(segs).zip(&plan) {
                    if let (Some((at, n, _)), true) = (*p, normed_rows(seg)) {
                        out.hidden = Some(flat[at * n_embd..(at + n) * n_embd].to_vec());
                    }
                }
            }
        }
        give_residual(&mut outs, segs, residual)?;
        if let Some(logits) = logits {
            let flat = read_f32(logits, "logits")?;
            if greedy {
                let picks: Vec<u32> = greedy_kernel::picks(&flat).map(|(id, _)| id).collect();
                for (out, span) in outs.iter_mut().zip(&spans) {
                    if let Some((at, n)) = *span {
                        out.picks = Some(picks[at..at + n].to_vec());
                    }
                }
            } else if let [Some(_)] = spans.as_slice() {
                outs[0].logits = Some(flat);
            } else {
                let vocab = flat.len() / lat;
                for (out, span) in outs.iter_mut().zip(&spans) {
                    if let Some((at, n)) = *span {
                        out.logits = Some(flat[at * vocab..(at + n) * vocab].to_vec());
                    }
                }
            }
        }
        Ok(outs)
    }

    /// LM head over final-norm output rows: matmul, logit scale, soft-cap.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] on a shard that holds no LM head.
    fn head(&self, normed: Tensor<2>) -> Result<Tensor<2>, CucaError> {
        Ok(self.cap_logits(linear(normed, &self.head_parts()?.lm_head)))
    }

    /// The logit scale and soft-cap of the LM head's output `logits` (the
    /// rows of a draft head too).
    fn cap_logits(&self, mut logits: Tensor<2>) -> Tensor<2> {
        let hp = &self.hp;
        if hp.logit_scale != 1.0 {
            logits = logits.div_scalar(f64::from(hp.logit_scale));
        }
        if hp.logit_mult != 1.0 {
            logits = logits.mul_scalar(f64::from(hp.logit_mult));
        }
        if let Some(cap) = hp.logit_softcap {
            logits = logits.div_scalar(cap).tanh().mul_scalar(cap);
        }
        logits
    }

    /// The RoPE rows, visible ranges, masks and block views shared by the
    /// layers of one forward pass over the sequences `seqs` (their rows one
    /// after the other), reading the blocks each names.
    ///
    /// When every sequence is a single query row (a decode step), the
    /// blocks the layers read are stacked into one launch of the decode
    /// kernel ([`Pass::stacked`]).
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when a block table lacks a block the pass
    /// reads or writes.
    fn pass(&self, ple: Option<Tensor<3>>, seqs: &[PassSeq<'_>]) -> Result<Pass, CucaError> {
        let total: usize = seqs.iter().map(|s| s.t).sum();
        // The RoPE position of every row.
        let rope_of = |s: &PassSeq<'_>, p: usize| s.rope.map_or(p, |at| at[p] as usize);
        let at: Vec<usize> = seqs
            .iter()
            .flat_map(|s| (s.start..s.start + s.t).map(move |p| rope_of(s, p)))
            .collect();
        // A select of the rows, when they are not one contiguous range of
        // the tables.
        let positions = (at.windows(2).any(|w| w[1] != w[0] + 1)).then(|| {
            // Positions are below the context length, which fits an i32.
            let ids: Vec<i32> = at.iter().map(|&p| p as i32).collect();
            Tensor::<1, Int>::from_data(TensorData::new(ids, [total]), &self.device)
        });
        let ropes = self
            .ropes
            .iter()
            .map(|table| {
                let [_, half] = table.cos.dims();
                let rows = |m: &Tensor<2>| {
                    let picked = match (&positions, at.first()) {
                        (Some(ids), _) => m.clone().select(0, ids.clone()),
                        (None, Some(&first)) => m.clone().narrow(0, first, total),
                        (None, None) => m.clone(),
                    };
                    picked.reshape([1, 1, total, half])
                };
                RopeRows {
                    cos: rows(&table.cos),
                    sin: rows(&table.sin),
                }
            })
            .collect();

        // The Llama 4 query scaling of each row (`mistral3`), `[1, 1, t, 1]`;
        // none while every position is below its length.
        let q_scale = self.hp.attn_temp.and_then(|temp| {
            let scales: Vec<f32> = at.iter().map(|&p| temp.at(p)).collect();
            scales.iter().any(|&s| s != 1.0).then(|| {
                Tensor::<4>::from_data(TensorData::new(scales, [1, 1, total, 1]), &self.device)
            })
        });
        let stack = seqs.len() > 1
            && seqs
                .iter()
                .all(|s| s.t == 1 && matches!(s.kv, PassKv::Trunk { .. }));
        // A sparse-attention layer finds its index rows and its selected
        // blocks through the sequences' tables.
        #[cfg(feature = "provider-local-qwen4")]
        let sparse = self.hp.layers.iter().any(|l| l.qsa.is_some());
        #[cfg(feature = "provider-local-qwen4")]
        let mut qsa_layout = None;
        let mut passes = Vec::with_capacity(seqs.len());
        let mut off = 0;
        for seq in seqs {
            #[cfg(feature = "provider-local-qwen4")]
            let tables = match &seq.kv {
                PassKv::Trunk { layout, tables } if sparse => {
                    qsa_layout.get_or_insert_with(|| (*layout).clone());
                    tables.to_vec()
                }
                _ => Vec::new(),
            };
            // A sparse layer rotates a pooled key at its group's first
            // member, which may lie before the rows.
            #[cfg(feature = "provider-local-qwen4")]
            let reach = self
                .hp
                .layers
                .iter()
                .filter_map(|l| l.qsa.map(|q| q.ratio))
                .max()
                .unwrap_or(1);
            #[cfg(feature = "provider-local-qwen4")]
            let rope = seq.rope.map(|at| {
                let from = (seq.start + 1).saturating_sub(reach);
                (from, at[from..seq.start + seq.t].to_vec())
            });
            passes.push(SeqPass {
                off,
                t: seq.t,
                #[cfg(feature = "provider-local-qwen4")]
                start: seq.start,
                #[cfg(feature = "provider-local-qwen4")]
                rope,
                slot: seq.slot,
                masks: self.masks(seq, stack)?,
                #[cfg(feature = "provider-local-qwen4")]
                tables,
            });
            off += seq.t;
        }
        let stacked = if stack {
            self.stack_decode(&passes)?
        } else {
            Vec::new()
        };
        // The pool rows of every sequence's rows, one upload per window.
        let dests = match passes.first() {
            Some(first) => first
                .masks
                .iter()
                .enumerate()
                .filter_map(|(mi, m)| {
                    let mut rows = Vec::with_capacity(total);
                    for seq in &passes {
                        rows.extend_from_slice(seq.masks.get(mi)?.blocks.as_ref()?.dest.as_ref()?);
                    }
                    Some((
                        m.window,
                        Tensor::from_data(TensorData::new(rows, [total]), &self.device),
                    ))
                })
                .collect(),
            None => Vec::new(),
        };
        let delta_rows = (passes.len() > 1
            && passes.iter().all(|s| s.t <= delta_kernel::SCAN_ROWS)
            && self.hp.layers.iter().any(|l| l.delta().is_some()))
        .then(|| {
            let rows: Vec<i32> = passes
                .iter()
                .flat_map(|s| [s.off as i32, s.t as i32])
                .collect();
            let n = rows.len();
            Tensor::from_data(TensorData::new(rows, [n]), &self.device)
        });
        Ok(Pass {
            t: total,
            ple,
            ropes,
            q_scale,
            seqs: passes,
            stacked,
            dests,
            #[cfg(feature = "provider-local-qwen4")]
            ngram: None,
            #[cfg(feature = "provider-local-qwen4")]
            qsa_layout,
            delta_rows,
        })
    }

    /// The visible range, mask and block view of every distinct layer
    /// window for one sequence of a pass; `stack` keeps a single row's
    /// blocks as host ids for [`Weights::stack_decode`].
    fn masks(&self, seq: &PassSeq<'_>, stack: bool) -> Result<Vec<MaskInput>, CucaError> {
        let (start, t) = (seq.start, seq.t);
        let mut masks: Vec<MaskInput> = Vec::new();
        for spec in &self.hp.layers {
            if masks.iter().any(|m| m.window == spec.window) {
                continue;
            }
            // A drafter's query is not cached: it sees the `len` cached
            // positions, the sliding layers the window before it.
            let (lo, hi) = match &seq.kv {
                PassKv::Trunk { .. } => (
                    spec.window.map_or(0, |w| start.saturating_sub(w - 1)),
                    start + t,
                ),
                #[cfg(feature = "provider-local-drafters")]
                PassKv::Drafter(ext) => (
                    spec.window.map_or(0, |w| {
                        start.saturating_sub(w - 1).min(ext.len.saturating_sub(1))
                    }),
                    ext.len,
                ),
            };
            // A call of more rows than a verification gathers its blocks and
            // masks them; a shorter one reads them in place, row by row.
            let mask = (t > super::cpu::MAX_VERIFY_ROWS).then(|| {
                let values = attention_mask(start, t, lo, hi, spec.window);
                Tensor::from_data(TensorData::new(values, [1, 1, t, hi - lo]), &self.device)
            });
            let blocks = match &seq.kv {
                PassKv::Trunk { layout, tables } => {
                    match layout
                        .groups
                        .iter()
                        .position(|g| g.window == spec.window && !g.compressed)
                    {
                        Some(g) => {
                            let table = tables.get(g).ok_or_else(|| {
                                err(format!("the sequence has no block table for group {g}"))
                            })?;
                            let rows = BlockRows {
                                table,
                                n_blocks: layout.blocks[g],
                                start,
                                t,
                                lo,
                                hi,
                                window: spec.window,
                                write: true,
                                stack,
                            };
                            Some(rows.view(&self.device)?)
                        }
                        None => None,
                    }
                }
                #[cfg(feature = "provider-local-drafters")]
                PassKv::Drafter(ext) => {
                    let group = if spec.window.is_some() {
                        &ext.sliding
                    } else {
                        &ext.full
                    };
                    let rows = BlockRows {
                        table: &group.table,
                        n_blocks: group.k.dims()[0],
                        start,
                        t,
                        lo,
                        hi,
                        window: spec.window,
                        write: false,
                        stack: false,
                    };
                    Some(rows.view(&self.device)?)
                }
            };
            masks.push(MaskInput {
                window: spec.window,
                mask,
                blocks,
            });
        }
        Ok(masks)
    }

    /// The blocks of a decode step's sequences, one row each, as the tables
    /// and ranges of one launch of the decode kernel per window: a table
    /// row per sequence, padded with block 0 (never read: a range stays
    /// inside the sequence's own blocks).
    fn stack_decode(&self, seqs: &[SeqPass]) -> Result<Vec<StackedDecode>, CucaError> {
        let Some(first) = seqs.first() else {
            return Ok(Vec::new());
        };
        let mut stacked = Vec::new();
        for (mi, m) in first.masks.iter().enumerate() {
            if m.blocks.is_none() {
                continue;
            }
            let mut rows = Vec::with_capacity(seqs.len());
            for seq in seqs {
                match seq
                    .masks
                    .get(mi)
                    .and_then(|m| m.blocks.as_ref())
                    .map(|b| &b.read)
                {
                    Some(BlockRead::Rows { ids, range }) => rows.push((ids, range)),
                    _ => return Err(err("a decode step's sequences disagree on their blocks")),
                }
            }
            let width = rows.iter().map(|(ids, _)| ids.len()).max().unwrap_or(0);
            let mut table: Vec<i32> = Vec::with_capacity(rows.len() * width);
            let mut range: Vec<i32> = Vec::with_capacity(rows.len() * 2);
            for (i, (ids, r)) in rows.iter().enumerate() {
                table.extend_from_slice(ids);
                table.resize((i + 1) * width, 0);
                range.extend_from_slice(*r);
            }
            let n = rows.len();
            stacked.push(StackedDecode {
                window: m.window,
                table: Tensor::from_data(TensorData::new(table, [n, width]), &self.device),
                range: Tensor::from_data(TensorData::new(range, [n * 2]), &self.device),
            });
        }
        Ok(stacked)
    }

    /// One transformer block over the `pass.t` rows of the step's
    /// sequences (the whole block on this device). The projections, norms
    /// and FFN run over all rows (each weight is read once); the K/V writes,
    /// the attention and the recurrent layers run per sequence.
    ///
    /// `h` is the block's normed input when the previous block's last
    /// launch computed it ([`Weights::ffn_tail`]); the block returns the
    /// new stream and, when the next block on this device is a plain one
    /// with a pre-norm, that block's normed input.
    #[expect(
        clippy::too_many_arguments,
        reason = "the layer, the stream, its normed rows and the pass's state are independent inputs"
    )]
    fn layer(
        &self,
        il: usize,
        x: Tensor<2>,
        h: Option<Tensor<2>>,
        pass: &Pass,
        kv: &mut KvLayers,
        slots: &mut [DeltaSlot],
        ext: Option<&GpuExtKv>,
    ) -> Result<(Tensor<2>, Option<Tensor<2>>), CucaError> {
        let lw = &self.layers[il - self.first];
        #[cfg(feature = "provider-local-qwen4")]
        if let Some(g) = &lw.gated {
            let (x, pending, _) = self.gated_layer(il, lw, g, x, None, pass, kv, slots, false)?;
            return Ok((self.settle_gated(x, Some(pending))?, None));
        }
        let h = h.unwrap_or_else(|| self.attn_input(il, &x));
        let attn = self.mixer(il, h, pass, kv, slots, ext)?;
        let (x, f) = self.attn_tail(il, x, attn);
        let f = match &lw.dual {
            Some(dual) => self.dual_ffn(il, dual, &x, f)?,
            None => self.ffn_half(il, f)?,
        };
        Ok(self.ffn_tail(il, x, f, pass))
    }

    /// The input of layer `il`'s mixer when no earlier launch computed it:
    /// the residual stream `x` through the pre-attention norm (one launch,
    /// the arithmetic of [`Weights::ffn_tail`]'s), or `x` itself.
    fn attn_input(&self, il: usize, x: &Tensor<2>) -> Tensor<2> {
        match &self.layers[il - self.first].attn_norm {
            Some(w) => nk::rms_norm(x.clone(), w.clone(), self.hp.eps as f32),
            None => x.clone(),
        }
    }

    /// The first half of layer `il` over its normed input `h` (see
    /// [`Weights::attn_input`]): the attention (or recurrent) mixer, up to
    /// and including the output projection's matmul and no further. On a
    /// split model it is this shard's heads' share of the projection, a
    /// partial sum of the layer's output.
    fn mixer(
        &self,
        il: usize,
        h: Tensor<2>,
        pass: &Pass,
        kv: &mut KvLayers,
        slots: &mut [DeltaSlot],
        ext: Option<&GpuExtKv>,
    ) -> Result<Tensor<2>, CucaError> {
        let lw = &self.layers[il - self.first];
        match &lw.mixer {
            Mixer::Mla(mw) => self.mla(il, h, mw, pass, kv),
            Mixer::Delta(dw) => self.delta(il, h, dw, pass, slots),
            Mixer::Attention(aw) => self.attention(il, h, aw, pass, kv, ext),
            #[cfg(feature = "provider-local-deepseek41")]
            Mixer::Csa(_) => Err(err(
                "a hyper-connection layer runs through the hyper-connection pass",
            )),
        }
    }

    /// The gated delta-net mixer of layer `il` over the normed rows `h`: each
    /// sequence's convolution and recurrence run from its slot's state, which
    /// then moves to the end of its rows. A slot that records a verification
    /// call ([`VerifyRecord`]) keeps the state before the rows and their
    /// projected inputs. The projections and the output matmul run over all
    /// rows at once (each weight is read once per step).
    fn delta(
        &self,
        il: usize,
        h: Tensor<2>,
        dw: &DeltaWeights,
        pass: &Pass,
        slots: &mut [DeltaSlot],
    ) -> Result<Tensor<2>, CucaError> {
        let (mixed, z, ba) = dw.project(h);
        if let Some(rows) = &pass.delta_rows {
            return self.delta_seqs(il, (mixed, z, ba), rows.clone(), dw, pass, slots);
        }
        let mut outs = Vec::with_capacity(pass.seqs.len());
        for seq in &pass.seqs {
            let slot = slots
                .get_mut(seq.slot)
                .ok_or_else(|| err(format!("state slot {} is out of range", seq.slot)))?;
            let state = slot.layers.get(il).and_then(Option::clone).ok_or_else(|| {
                err(format!(
                    "layer {il} has no recurrent state in slot {}",
                    seq.slot
                ))
            })?;
            let rows = seq.off..seq.off + seq.t;
            let (m, zr, b) = (
                row_range(mixed.clone(), &rows, pass.t),
                row_range(z.clone(), &rows, pass.t),
                row_range(ba.clone(), &rows, pass.t),
            );
            if let Some(entry) = slot.verify.as_mut().and_then(|v| v.layers.get_mut(il)) {
                *entry = Some(DeltaInputs {
                    before: state.clone(),
                    mixed: m.clone(),
                    z: zr.clone(),
                    ba: b.clone(),
                });
            }
            let (y, next) = dw.step(m, zr, b, &state, self.hp.eps);
            slot.layers[il] = Some(next);
            outs.push(y);
        }
        let y = if outs.len() == 1 {
            outs.swap_remove(0)
        } else {
            Tensor::cat(outs, 0)
        };
        Ok(linear(y, &dw.out))
    }

    /// [`Weights::delta`] of a pass whose sequences' recurrences run as one
    /// launch ([`Pass::delta_rows`]): their states are stacked in row order
    /// and each slot takes its own back out of the result.
    fn delta_seqs(
        &self,
        il: usize,
        (mixed, z, ba): (Tensor<2>, Tensor<2>, Tensor<2>),
        rows: Tensor<1, Int>,
        dw: &DeltaWeights,
        pass: &Pass,
        slots: &mut [DeltaSlot],
    ) -> Result<Tensor<2>, CucaError> {
        let mut states = Vec::with_capacity(pass.seqs.len());
        for seq in &pass.seqs {
            let slot = slots
                .get_mut(seq.slot)
                .ok_or_else(|| err(format!("state slot {} is out of range", seq.slot)))?;
            let state = slot.layers.get(il).and_then(Option::clone).ok_or_else(|| {
                err(format!(
                    "layer {il} has no recurrent state in slot {}",
                    seq.slot
                ))
            })?;
            if let Some(entry) = slot.verify.as_mut().and_then(|v| v.layers.get_mut(il)) {
                let r = seq.off..seq.off + seq.t;
                *entry = Some(DeltaInputs {
                    before: state.clone(),
                    mixed: row_range(mixed.clone(), &r, pass.t),
                    z: row_range(z.clone(), &r, pass.t),
                    ba: row_range(ba.clone(), &r, pass.t),
                });
            }
            states.push(state);
        }
        let (y, next) = dw.step_seqs(mixed, z, ba, &states, rows, self.hp.eps);
        for (seq, state) in pass.seqs.iter().zip(next) {
            slots[seq.slot].layers[il] = Some(state);
        }
        Ok(linear(y, &dw.out))
    }

    /// The queries `[t, n_head, d]` of layer `il` over the normed rows
    /// `h` (projected, normed and rotated), the output gate when the layer
    /// has one and, for a sparse-attention layer, `h` again for its indexer
    /// queries; on the way the K/V rows of a layer that owns K/V go into its
    /// pools and a sparse layer's index rows into its index pool. A
    /// prediction head commits its pairs with this alone.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a sequence without blocks for the layer's
    /// window, a layer without its pools or a latent cache.
    fn attn_qkv(
        &self,
        il: usize,
        h: Tensor<2>,
        aw: &AttnWeights,
        pass: &Pass,
        kv: &mut KvLayers,
    ) -> Result<(Tensor<3>, Option<Tensor<2>>, Option<Tensor<2>>), CucaError> {
        let hp = &self.hp;
        let spec = &hp.layers[il];
        let eps = hp.eps;
        let (nh, nkv, d) = (spec.n_head, spec.n_kv_head, spec.head_dim);
        let t = pass.t;
        let rotate = |m: Tensor<4>| match spec.rope {
            Some(r) => rope(m, &pass.ropes[r], &hp.ropes[r]),
            None => m,
        };

        // A gate projection of its own reads the same normed input; a gate
        // stacked with the projections is the columns after `[q | k | v]`.
        let stacked = match &aw.qkv {
            QkvWeights::Stacked {
                w,
                q_rows,
                kv_rows,
                gate_rows,
                ..
            } if *gate_rows > 0 => {
                let y = linear(h.clone(), w);
                Some((y.clone().narrow(1, q_rows + 2 * kv_rows, *gate_rows), y))
            }
            _ => None,
        };
        let (own_gate, rows) = match (stacked, &aw.gate) {
            (Some((gate, y)), _) => (Some(gate), Some(y)),
            (None, Some(g)) => (Some(g.forward(h.clone())), None),
            (None, None) => (None, None),
        };
        // A sparse-attention layer's indexer reads the same input.
        #[cfg(feature = "provider-local-qwen4")]
        let index_h = aw.indexer.as_ref().map(|_| h.clone());
        #[cfg(not(feature = "provider-local-qwen4"))]
        let index_h = None;
        let full_qk = hp.behavior.qk_norm_full;
        // Every sequence must have its window's blocks, also on the layers
        // that only read.
        for seq in &pass.seqs {
            seq.visible(il, spec.window)?;
        }
        let (q, gate) =
            if let Some((q, gate)) = self.prep_qkv(il, &h, rows.clone(), aw, pass, kv)? {
                (q, own_gate.or(gate))
            } else {
                let (q, kv_proj) = aw.project(h, rows, nh, nkv, d);
                let q = match &aw.q_norm {
                    Some(w) if full_qk => rms(q, Some(w), eps),
                    _ => q,
                };
                // A gated attention packs `[query | gate]` per head into the query
                // projection (each head's `2 * d` values contiguous).
                let (q, gate) = if hp.behavior.gated_attention {
                    let packed = q.reshape([t, nh, 2 * d]);
                    (
                        packed.clone().narrow(2, 0, d).reshape([1, t, nh, d]),
                        Some(packed.narrow(2, d, d).reshape([t, nh * d])),
                    )
                } else {
                    (q.reshape([1, t, nh, d]), None)
                };
                let gate = own_gate.or(gate);
                let q = match &aw.q_norm {
                    Some(w) if !full_qk => rms(q, Some(w), eps),
                    _ => q,
                };
                let q = rotate(q.swap_dims(1, 2));
                let q = match (&pass.q_scale, spec.rope) {
                    (Some(s), Some(_)) => q * s.clone(),
                    _ => q,
                };
                // The heads back in the rows' order, as the prep launch
                // leaves them.
                let q = q.swap_dims(1, 2).reshape([t, nh, d]);
                if let Some((k, v)) = kv_proj {
                    let k = match &aw.k_norm {
                        Some(w) if full_qk => rms(k, Some(w), eps),
                        _ => k,
                    };
                    let k = k.reshape([1, t, nkv, d]);
                    let k = match &aw.k_norm {
                        Some(w) if !full_qk => rms(k, Some(w), eps),
                        _ => k,
                    };
                    let k = rotate(k.swap_dims(1, 2));
                    let v = v.reshape([1, t, nkv, d]);
                    let v = if aw.v_norm { rms(v, None, eps) } else { v };
                    let v = v.swap_dims(1, 2);
                    let mut pool = take_pool(kv, il)?;
                    for seq in &pass.seqs {
                        let (_, blocks) = seq.visible(il, spec.window)?;
                        pool = pool.write(&blocks.writes, seq.off, &k, Some(&v));
                    }
                    kv[il] = Some(pool);
                }
                (q, gate)
            };
        #[cfg(feature = "provider-local-qwen4")]
        if let (Some(ix), Some(h)) = (aw.indexer.as_deref(), &index_h) {
            self.index_rows(il, ix, h.clone(), pass, kv)?;
        }
        Ok((q, gate, index_h))
    }

    /// The queries `[t, n_head, d]` of layer `il` and the output gate
    /// packed with them, through one launch for the bias, the norms, the
    /// rotation, the query scale and the K/V writes
    /// ([`paged_kernel::attn_prep`]), after the projections (one stacked
    /// launch, or one per projection when their dtypes differ). A layer
    /// that writes no K/V readies its queries alone
    /// ([`paged_kernel::query_prep`]), whatever the rows; one that does
    /// needs the rows of a decode step or of short calls (every sequence of
    /// the pass at most [`MAX_VERIFY_ROWS`](super::cpu::MAX_VERIFY_ROWS)
    /// rows, [`Pass::dests`]). `None`: the caller takes the tensor
    /// operations (a prefill, a head wider than the kernel, a gated
    /// attention with biases or full-width Q/K norms).
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a layer without its pools or with a
    /// latent cache.
    fn prep_qkv(
        &self,
        il: usize,
        h: &Tensor<2>,
        rows: Option<Tensor<2>>,
        aw: &AttnWeights,
        pass: &Pass,
        kv: &mut KvLayers,
    ) -> Result<Option<(Tensor<3>, Option<Tensor<2>>)>, CucaError> {
        let hp = &self.hp;
        let spec = &hp.layers[il];
        let (nh, nkv, d) = (spec.n_head, spec.n_kv_head, spec.head_dim);
        let t = pass.t;
        let gated = hp.behavior.gated_attention;
        let full = hp.behavior.qk_norm_full;
        let rope_at = spec.rope.map(|r| (&pass.ropes[r], &hp.ropes[r]));
        let bias = match &aw.qkv {
            QkvWeights::Fused(p) => p.bias.as_ref(),
            QkvWeights::Stacked { bias, .. } | QkvWeights::Split { bias, .. } => bias.as_ref(),
        };
        if d > paged_kernel::MAX_PREP_DIM
            || rope_at.is_some_and(|(_, r)| r.n_dims > d)
            || t > u16::MAX as usize
            || (gated && (full || bias.is_some()))
        {
            return Ok(None);
        }
        let owns = !matches!(aw.qkv, QkvWeights::Split { kv: None, .. });
        let dest = match (owns, pass.dest(spec.window)) {
            (true, None) => return Ok(None),
            (_, dest) => dest.filter(|_| owns),
        };
        let q_stride = if gated { 2 * d } else { d };
        let q_cols = nh * q_stride;
        // The projected rows: the query rows, and the key and value rows
        // with the columns their heads start at.
        let (q_src, kv_src) = match &aw.qkv {
            QkvWeights::Fused(p) => {
                let y = linear(h.clone(), &p.w);
                (y.clone(), Some((y.clone(), y, q_cols, q_cols + nkv * d)))
            }
            QkvWeights::Stacked {
                w, q_rows, kv_rows, ..
            } => {
                let y = rows.unwrap_or_else(|| linear(h.clone(), w));
                (y.clone(), Some((y.clone(), y, *q_rows, q_rows + kv_rows)))
            }
            QkvWeights::Split { q, kv, .. } => (
                linear(h.clone(), &q.w),
                kv.as_ref()
                    .map(|(k, v)| (linear(h.clone(), &k.w), linear(h.clone(), &v.w), 0, 0)),
            ),
        };
        let gate = gated.then(|| {
            q_src
                .clone()
                .narrow(1, 0, q_cols)
                .reshape([t, nh, 2 * d])
                .narrow(2, d, d)
                .reshape([t, nh * d])
        });
        let call = paged_kernel::AttnPrep {
            rows: t,
            n_head: nh,
            n_kv: nkv,
            d,
            q_stride,
            q_at: 0,
            k_at: kv_src.as_ref().map_or(0, |s| s.2),
            v_at: kv_src.as_ref().map_or(0, |s| s.3),
            eps: hp.eps as f32,
            full_norm: full,
            v_norm: aw.v_norm,
            n_dims: rope_at.map_or(0, |(_, r)| r.n_dims),
            neox: rope_at.is_some_and(|(_, r)| r.kind == RopeKind::Neox),
        };
        let extras = paged_kernel::PrepExtras {
            bias: bias.cloned(),
            q_norm: aw.q_norm.clone(),
            k_norm: aw.k_norm.clone(),
            rope: rope_at.map(|(rows, _)| (rows.cos.clone(), rows.sin.clone())),
            q_scale: pass
                .q_scale
                .as_ref()
                .filter(|_| spec.rope.is_some())
                .map(|s| s.clone().reshape([t])),
        };
        let q = match (dest, kv_src) {
            (Some(dest), Some((k, v, _, _))) => {
                let mut pool = take_pool(kv, il)?;
                let Some(pool_v) = pool.v.take() else {
                    kv[il] = Some(pool);
                    return Err(err(format!(
                        "layer {il} has a latent K/V cache, which holds no value pool"
                    )));
                };
                let rows = paged_kernel::PrepInputs { q: q_src, k, v };
                let (q, pool_k, pool_v) =
                    paged_kernel::attn_prep(rows, extras, pool.k, pool_v, dest, &call);
                pool.k = pool_k;
                pool.v = Some(pool_v);
                kv[il] = Some(pool);
                q
            }
            _ => paged_kernel::query_prep(q_src, extras, &call),
        };
        Ok(Some((q, gate)))
    }

    /// The attention mixer of layer `il` over the normed rows `h`: the
    /// projections, norms and RoPE, the K/V writes of a layer that owns K/V
    /// ([`Weights::attn_qkv`]), the paged attention over the layer's source
    /// pools ([`attend_pass`]), the output gate and the output projection.
    fn attention(
        &self,
        il: usize,
        h: Tensor<2>,
        aw: &AttnWeights,
        pass: &Pass,
        kv: &mut KvLayers,
        ext: Option<&GpuExtKv>,
    ) -> Result<Tensor<2>, CucaError> {
        let spec = &self.hp.layers[il];
        let (nh, d) = (spec.n_head, spec.head_dim);
        let t = pass.t;
        let (q, gate, index_h) = self.attn_qkv(il, h, aw, pass, kv)?;

        let src = spec.kv_source;
        let (pool_k, pool_v) = if src == usize::MAX {
            // A drafter layer reads the target's pools.
            let ext = ext.ok_or_else(|| {
                err(format!(
                    "layer {il}: a drafter layer needs the target's K/V"
                ))
            })?;
            let group = if spec.window.is_some() {
                &ext.sliding
            } else {
                &ext.full
            };
            (&group.k, &group.v)
        } else {
            let pool = kv
                .get(src)
                .and_then(Option::as_ref)
                .ok_or_else(|| err(format!("layer {src} owns no K/V cache")))?;
            let v = pool.v.as_ref().ok_or_else(|| {
                err(format!(
                    "layer {src} has a latent K/V cache, which holds no value pool"
                ))
            })?;
            (&pool.k, v)
        };

        let call = PagedCall {
            scale: spec.scale,
            v_width: None,
        };
        #[cfg(feature = "provider-local-qwen4")]
        let sparse = match (aw.indexer.as_deref(), index_h) {
            (Some(ix), Some(h)) => self.sparse_attend(il, ix, h, &q, pool_k, pool_v, pass, kv)?,
            _ => None,
        };
        // No layer attends sparsely without `provider-local-qwen4`: `index_h`
        // is always `None` there.
        #[cfg(not(feature = "provider-local-qwen4"))]
        let sparse = {
            let _ = index_h;
            None
        };
        let attn = match sparse {
            Some(attn) => attn,
            None => attend_pass(pass, il, spec.window, &q, pool_k, pool_v, &call)?,
        }
        .reshape([t, nh * d]);
        let attn = match gate {
            Some(gate) => attn * activation::sigmoid(gate),
            None => attn,
        };
        // The output projection's product only: its bias is added after the
        // shards' products are summed ([`Weights::attn_tail`]).
        Ok(linear(attn, &aw.wo.w))
    }

    /// The latent attention of layer `il` (Mistral Small 4) over the normed
    /// rows `h [t, n_embd]` of the pass, up to and including the output
    /// projection, as the CPU `mla_in` computes it.
    ///
    /// The query is low rank (`q_b(norm(q_a(h)))`, `n_head` heads of `nope +
    /// rot` values). `kv_a(h)` yields a latent `c` (`kv_lora` values, normed)
    /// and a rotary key `k_rot` (`rot` values, rotated), both shared by every
    /// head, and the layer's cache is the single row `[c | k_rot]` per
    /// position in the paged pool `[n_blocks, 1, 16, kv_lora + rot]` (written
    /// block by block as a normal layer's keys are). The key up-projection
    /// is absorbed into the query, `q_abs = q_nope . k_b` (one batched
    /// product), so the score of head `h` is `[q_abs | q_rot] . [c | k_rot]`
    /// against the shared row, and the attended latent, the softmax-weighted
    /// sum of the rows' first `kv_lora` columns, goes through `v_b` per head
    /// afterwards: no per-head key or value exists. A single query row
    /// reads the pool in place ([`paged_kernel::decode`] with the pool as
    /// both keys and values, values being the row's prefix); several rows
    /// gather the visible rows and use [`attend`]. Each query row is scaled
    /// by the Llama 4 factor of its position ([`Pass::q_scale`]).
    fn mla(
        &self,
        il: usize,
        h: Tensor<2>,
        mw: &MlaWeights,
        pass: &Pass,
        kv: &mut KvLayers,
    ) -> Result<Tensor<2>, CucaError> {
        let spec = &self.hp.layers[il];
        let call = self.mla_call(il, pass)?;
        let (t, nh, rot, kvl) = (pass.t, spec.n_head, call.rot, call.kv_lora);
        let rows = spec.rope.map(|r| &pass.ropes[r]).ok_or_else(|| {
            err(format!(
                "layer {il}: latent attention needs rotary embeddings"
            ))
        })?;
        let rope_rows = (rows.cos.clone(), rows.sin.clone());
        let cq = self.mla_write(il, h, mw, pass, kv, &call)?;
        let pool_k = kv
            .get(il)
            .and_then(Option::as_ref)
            .map(|p| &p.k)
            .ok_or_else(|| err(format!("layer {il} owns no K/V cache")))?;

        // The query rows `[q_nope . k_b | rope(q_rot)]` per head, scaled by
        // position, `[t, n_head, kv_lora + rot]`.
        let q_scale = match &pass.q_scale {
            Some(s) => s.clone().reshape([t]),
            None => Tensor::<1>::zeros([1], &self.device),
        };
        let q = mla_kernel::mla_query(
            linear(cq, &mw.q_b),
            mw.k_b.clone(),
            rope_rows,
            q_scale,
            &call,
        );
        let q_full = q.reshape([t, nh, kvl + rot]);

        // The attended latent `[t, n_head, kv_lora]` through each head's
        // `v_b`.
        let paged = PagedCall {
            scale: spec.scale,
            v_width: Some(kvl),
        };
        let attended = attend_pass(pass, il, spec.window, &q_full, pool_k, pool_k, &paged)?;
        let out = mla_kernel::mla_out(attended, mw.v_b.clone(), &call);
        Ok(linear(out, &mw.wo.w))
    }

    /// The shape of latent-attention layer `il`'s kernel calls over the rows
    /// of `pass`.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a layer that is not latent attention, has
    /// no RoPE over exactly its rotary width, or has a width the kernels
    /// do not take.
    fn mla_call(&self, il: usize, pass: &Pass) -> Result<mla_kernel::MlaCall, CucaError> {
        let hp = &self.hp;
        let spec = &hp.layers[il];
        let mla = spec
            .mla
            .ok_or_else(|| err(format!("layer {il} is not a latent attention layer")))?;
        let rope = spec.rope.map(|r| &hp.ropes[r]).ok_or_else(|| {
            err(format!(
                "layer {il}: latent attention needs rotary embeddings"
            ))
        })?;
        let call = mla_kernel::MlaCall {
            rows: pass.t,
            n_head: spec.n_head,
            q_lora: mla.q_lora,
            kv_lora: mla.kv_lora,
            nope: mla.nope,
            rot: mla.rot,
            v_head: mla.v_head,
            eps: hp.eps as f32,
            neox: matches!(rope.kind, RopeKind::Neox),
            to_pool: false,
            q_scale: pass.q_scale.is_some(),
        };
        if rope.n_dims != mla.rot || !call.fits() {
            return Err(err(format!(
                "layer {il}: latent attention of rotary width {} (RoPE over {} dims) and these widths do not fit the GPU kernels",
                mla.rot, rope.n_dims
            )));
        }
        Ok(call)
    }

    /// The cache side of [`Weights::mla`] for layer `il` over the normed
    /// rows `h`: `[q_a | kv_a]` in one product, then the normed `q_a` rows
    /// (returned) and the cached row `[c | k_rot]` of every new position in
    /// one launch, into the pool rows when the pass has them. A drafter
    /// layer whose output feeds nothing runs this alone.
    fn mla_write(
        &self,
        il: usize,
        h: Tensor<2>,
        mw: &MlaWeights,
        pass: &Pass,
        kv: &mut KvLayers,
        call: &mla_kernel::MlaCall,
    ) -> Result<Tensor<2>, CucaError> {
        let spec = &self.hp.layers[il];
        let rows = spec.rope.map(|r| &pass.ropes[r]).ok_or_else(|| {
            err(format!(
                "layer {il}: latent attention needs rotary embeddings"
            ))
        })?;
        let rope_rows = (rows.cos.clone(), rows.sin.clone());
        let (t, kvl, rot) = (call.rows, call.kv_lora, call.rot);
        let y = linear(h, &mw.qkv_a);
        let mut pool = take_pool(kv, il)?;
        let cq = match pass.dest(spec.window) {
            Some(dest) => {
                let call = mla_kernel::MlaCall {
                    to_pool: true,
                    ..*call
                };
                let (cq, k) = mla_kernel::mla_prep(
                    y,
                    mw.q_a_norm.clone(),
                    mw.kv_a_norm.clone(),
                    rope_rows,
                    pool.k,
                    dest,
                    &call,
                );
                pool.k = k;
                cq
            }
            None => {
                let none = Tensor::<1, Int>::zeros([1], &self.device);
                let (cq, row) = mla_kernel::mla_prep(
                    y,
                    mw.q_a_norm.clone(),
                    mw.kv_a_norm.clone(),
                    rope_rows,
                    Tensor::<2>::zeros([1, 1], &self.device),
                    none,
                    call,
                );
                let row = row.reshape([1, 1, t, kvl + rot]);
                for seq in &pass.seqs {
                    let (_, blocks) = seq.visible(il, spec.window)?;
                    pool = pool.write(&blocks.writes, seq.off, &row, None);
                }
                cq
            }
        };
        kv[il] = Some(pool);
        Ok(cq)
    }

    /// The post-norm `w` of a sub-block's output as the add-norm kernel
    /// takes it (with the post-norm epsilon).
    fn post_norm(&self, w: Option<&Tensor<1>>) -> Option<(Tensor<1>, f32)> {
        w.map(|w| (w.clone(), self.hp.post_eps as f32))
    }

    /// What follows the mixer in layer `il`: the output projection's bias,
    /// the post-attention norm and the residual add, then the pre-FFN norm,
    /// in one launch ([`nk::add_norm`]): the new stream and the FFN's input
    /// (the stream itself without a pre-FFN norm). `attn` is
    /// [`Weights::mixer`]'s output (on a split model, summed over the
    /// shards: the bias belongs to the sum, so it is added once, here).
    fn attn_tail(&self, il: usize, x: Tensor<2>, attn: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let lw = &self.layers[il - self.first];
        let bias = match &lw.mixer {
            Mixer::Attention(aw) => aw.wo.bias.clone(),
            _ => None,
        };
        let branch = nk::Branch {
            y: attn,
            bias,
            post: self.post_norm(lw.post_attn_norm.as_ref()),
            scale: self.hp.residual_scale,
            out: 1.0,
        };
        let norm = lw
            .ffn_norm
            .as_ref()
            .map(|w| (w.clone(), self.hp.eps as f32));
        match nk::add_norm(x, Some(branch), norm) {
            (x, Some(f)) => (x, f),
            (x, None) => (x.clone(), x),
        }
    }

    /// The FFN of layer `il` over its normed input `f` (see
    /// [`Weights::attn_tail`]): the dense FFN or MoE (on a split model, this
    /// shard's slice of it: a partial sum of the layer's output).
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when an expert tier fails to load an expert.
    fn ffn_half(&self, il: usize, f: Tensor<2>) -> Result<Tensor<2>, CucaError> {
        self.layers[il - self.first]
            .ffn
            .forward(f, self.hp.act(), &self.device)
    }

    /// The FFN of a dual-branch layer `il` (Gemma 4 26B-A4B) over the stream
    /// `x` and its pre-FFN norm `f`, before the layer's post-FFN norm, as the
    /// CPU `dual_ffn` computes it: the dense FFN of `f` behind
    /// `post_ffw_norm_1`, plus the routed experts of `pre_ffw_norm_2(x)`
    /// behind `post_ffw_norm_2`. The router reads `rmsnorm(x) * scale /
    /// sqrt(n_embd)`, softmaxes over all experts, keeps the top `n_used`,
    /// renormalises, and each kept weight is multiplied by its expert's
    /// output scale; the experts run in the MoE kernels of any bank.
    fn dual_ffn(
        &self,
        il: usize,
        dual: &GpuDual,
        x: &Tensor<2>,
        f: Tensor<2>,
    ) -> Result<Tensor<2>, CucaError> {
        let hp = &self.hp;
        let (eps, post_eps) = (hp.eps, hp.post_eps);
        let FfnWeights::Moe {
            spec,
            router,
            experts,
            ..
        } = &self.layers[il - self.first].ffn
        else {
            return Err(err(format!(
                "layer {il}: a dual-branch layer needs routed experts"
            )));
        };
        let dense = rms(
            linear(dual.gate_up.hidden(f, hp.act(), 0.0), &dual.down),
            Some(&dual.post_dense),
            post_eps,
        );
        let [t, _] = x.dims();
        let call = |pairs: usize, use_list: bool| MoeCall {
            tokens: t,
            n_used: spec.n_used,
            n_expert: spec.n_expert,
            pairs,
            use_list,
            act: match hp.act() {
                Act::Silu => 0,
                Act::Gelu => 1,
            },
            scale: spec.scale,
            slot: *experts.layout(),
        };
        let logits = linear(rms(x.clone(), Some(&dual.router_norm), eps), router);
        let route = mk::route(logits, &call(t * spec.n_used, false), spec.norm_weights);
        // Each kept weight times its expert's output scale.
        let tk = t * spec.n_used;
        let ids = route.clone().narrow(0, 0, tk);
        let scale = dual.expert_scale.clone().select(0, ids.clone().int());
        let route = Tensor::cat(vec![ids, route.narrow(0, tk, tk) * scale], 0);
        let routed_in = rms(x.clone(), Some(&dual.pre_moe), eps);
        let routed = experts.run(routed_in, route, &call, &self.device, 0.0, None)?;
        Ok(dense + rms(routed, Some(&dual.post_moe), post_eps))
    }

    /// The pre-attention norm of layer `il + 1` when that layer runs on this
    /// device as a plain block with a pre-norm: [`Weights::ffn_tail`] of
    /// layer `il` computes its input.
    fn next_norm(&self, il: usize) -> Option<(Tensor<1>, f32)> {
        let next = self.layers.get(il + 1 - self.first)?;
        #[cfg(feature = "provider-local-deepseek41")]
        let hc = next.hc.is_some();
        #[cfg(not(feature = "provider-local-deepseek41"))]
        let hc = false;
        #[cfg(feature = "provider-local-qwen4")]
        let gated = next.gated.is_some();
        #[cfg(not(feature = "provider-local-qwen4"))]
        let gated = false;
        if gated || hc {
            return None;
        }
        next.attn_norm
            .as_ref()
            .map(|w| (w.clone(), self.hp.eps as f32))
    }

    /// What follows the FFN in layer `il`: the post-FFN norm, the residual
    /// add of `f` ([`Weights::ffn_half`]'s output, summed over the shards of
    /// a split model), the Gemma 4 per-layer-embedding block and the layer's
    /// output scale, then the next layer's pre-attention norm
    /// ([`Weights::next_norm`]) in the same launch: the new stream and,
    /// when there is one, the next layer's normed input.
    fn ffn_tail(
        &self,
        il: usize,
        x: Tensor<2>,
        f: Tensor<2>,
        pass: &Pass,
    ) -> (Tensor<2>, Option<Tensor<2>>) {
        let hp = &self.hp;
        let lw = &self.layers[il - self.first];
        let out = lw.out_scale.map_or(1.0, |s| s as f32);
        let branch = |y, post, scale, out| nk::Branch {
            y,
            bias: None,
            post,
            scale,
            out,
        };
        let post = self.post_norm(lw.post_ffw_norm.as_ref());
        match (&lw.ple, &pass.ple, hp.ple_dim) {
            (Some(layer), Some(ple), Some(dim)) => {
                let (x, _) = nk::add_norm(x, Some(branch(f, post, hp.residual_scale, 1.0)), None);
                let t = pass.t;
                // `gelu(inp_gate . x) * ple[.., il]` in the product's launch
                // when the gate is one packed part.
                let g = match layer.inp_gate.gemv_part(t) {
                    Some(p) => {
                        let [_, n_layer, _] = ple.dims();
                        let call = fused::GroupedCall {
                            layout: p.layout,
                            tokens: t,
                            g: 1,
                            mode: fused::GroupedMode::Mul {
                                act: 1,
                                at: il * dim,
                                stride: n_layer * dim,
                            },
                        };
                        fused::grouped_gemv(
                            x.clone(),
                            p.pool.clone(),
                            (*p.tables).clone(),
                            ple.clone().reshape([t, n_layer * dim]),
                            &call,
                        )
                        .0
                    }
                    None => {
                        let slice = ple.clone().narrow(1, il, 1).reshape([t, dim]);
                        gelu(linear(x.clone(), &layer.inp_gate)) * slice
                    }
                };
                let post = Some((layer.post_norm.clone(), hp.eps as f32));
                nk::add_norm(
                    x,
                    Some(branch(linear(g, &layer.proj), post, 1.0, out)),
                    self.next_norm(il),
                )
            }
            _ => nk::add_norm(
                x,
                Some(branch(f, post, hp.residual_scale, out)),
                self.next_norm(il),
            ),
        }
    }
}

impl AttnWeights {
    /// Query `[t, nh * d]` and, on K/V-owning layers, key and value
    /// `[t, nkv * d]` projections of `h`.
    fn project(
        &self,
        h: Tensor<2>,
        rows: Option<Tensor<2>>,
        nh: usize,
        nkv: usize,
        d: usize,
    ) -> (Tensor<2>, Option<KvProj>) {
        match &self.qkv {
            QkvWeights::Fused(w) => {
                let y = w.forward(h);
                let (q, k) = (nh * d, nkv * d);
                (
                    y.clone().narrow(1, 0, q),
                    Some((y.clone().narrow(1, q, k), y.narrow(1, q + k, k))),
                )
            }
            QkvWeights::Stacked {
                w,
                bias,
                q_rows,
                kv_rows,
                ..
            } => {
                let y = rows.unwrap_or_else(|| linear(h, w));
                let y = match bias {
                    Some(b) => y.narrow(1, 0, q_rows + 2 * kv_rows) + b.clone().unsqueeze::<2>(),
                    None => y,
                };
                let (q, k) = (*q_rows, *kv_rows);
                (
                    y.clone().narrow(1, 0, q),
                    Some((y.clone().narrow(1, q, k), y.narrow(1, q + k, k))),
                )
            }
            QkvWeights::Split { q, kv, .. } => {
                let query = q.forward(h.clone());
                let kv = kv
                    .as_ref()
                    .map(|(k, v)| (k.forward(h.clone()), v.forward(h)));
                (query, kv)
            }
        }
    }
}

impl FfnWeights {
    /// The FFN over `f [t, n_embd]`.
    fn forward(&self, f: Tensor<2>, act: Act, device: &Device) -> Result<Tensor<2>, CucaError> {
        match self {
            FfnWeights::Dense { gate_up, down } => Ok(linear(gate_up.hidden(f, act, 0.0), down)),
            FfnWeights::Moe {
                spec,
                router,
                experts,
                shared,
                ext,
            } => {
                let [t, _] = f.dims();
                let act_code = match act {
                    Act::Silu => 0,
                    Act::Gelu => 1,
                };
                // Routing and the experts run in the MoE kernels (see
                // [`mk`]); a resident bank never reads the router output
                // back.
                let layout = *experts.layout();
                let call = |pairs: usize, use_list: bool| MoeCall {
                    tokens: t,
                    n_used: spec.n_used,
                    n_expert: spec.n_expert,
                    pairs,
                    use_list,
                    act: act_code,
                    scale: spec.scale,
                    slot: layout,
                };
                let logits = linear(f.clone(), router);
                let (clamp, clamp_shared) = ext
                    .as_ref()
                    .map_or((0.0, 0.0), |e| (e.clamp, e.clamp_shared));
                let route = match ext.as_deref() {
                    None => mk::route(
                        logits.clone(),
                        &call(t * spec.n_used, false),
                        spec.norm_weights,
                    ),
                    Some(e) => mk::route_scored(
                        logits.clone(),
                        e.bias.clone(),
                        &call(t * spec.n_used, false),
                        e.scoring,
                        spec.norm_weights,
                    ),
                };
                let shared = shared.as_ref().map(|sh| SharedPass {
                    sh,
                    logits: &logits,
                    n_expert: spec.n_expert,
                    act,
                    clamp: clamp_shared,
                });
                experts.run(f, route, &call, device, clamp, shared)
            }
        }
    }
}

/// Rows `rows` of the `total` rows of `m` (the tensor itself when they are
/// all of them: no operation to queue).
fn row_range<const D: usize>(m: Tensor<D>, rows: &Range<usize>, total: usize) -> Tensor<D> {
    if rows.len() == total {
        m
    } else {
        m.narrow(0, rows.start, rows.len())
    }
}

impl DeltaWeights {
    /// The projections of the normed rows `h [T, n_embd]` the recurrence
    /// reads: the `[q | k | v]` rows before the convolution, the output gate
    /// `z` and the `[beta | alpha]` rows, each `[T, ..]` (views of one
    /// product when the layer's input projections are stacked).
    fn project(&self, h: Tensor<2>) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
        let d = &self.spec;
        let y = linear(h, &self.input);
        let (cd, vd) = (d.conv_dim(), d.value_dim());
        (
            y.clone().narrow(1, 0, cd),
            y.clone().narrow(1, cd, vd),
            y.narrow(1, cd + vd, 2 * d.n_v_heads),
        )
    }

    /// The convolution, the recurrence and the gated norm of one sequence's
    /// projected rows (see [`DeltaWeights::project`]) from `state` (one
    /// launch of [`delta_kernel::delta_step`]): the gated output `[t,
    /// value_dim]`, before the output projection, and the state after the
    /// rows. The kernel runs the rows in order with the same arithmetic per
    /// row, so the state after the first `j` rows of a call equals what a
    /// call over those `j` rows alone leaves, bit for bit.
    fn step(
        &self,
        mixed: Tensor<2>,
        z: Tensor<2>,
        ba: Tensor<2>,
        state: &DeltaState,
        eps: f64,
    ) -> (Tensor<2>, DeltaState) {
        let d = &self.spec;
        let (nk, nv, dk, dv) = (d.n_k_heads, d.n_v_heads, d.head_k_dim, d.head_v_dim);
        let call = delta_kernel::DeltaCall {
            tokens: mixed.dims()[0],
            seqs: 1,
            n_k_heads: nk,
            n_v_heads: nv,
            head_k_dim: dk,
            head_v_dim: dv,
            conv_kernel: d.conv_kernel,
            eps: eps as f32,
            sigmoid_gate: d.sigmoid_gate,
        };
        let (y, s, conv) = delta_kernel::delta_step(
            mixed,
            z,
            ba,
            state.conv.clone(),
            self.conv.clone(),
            state.s.clone().reshape([nv, dk, dv]),
            self.a.clone().reshape([nv]),
            self.dt_bias.clone().reshape([nv]),
            self.norm.clone(),
            call,
        );
        (
            y,
            DeltaState {
                conv,
                s: s.reshape([nv / nk, nk, dk, dv]),
            },
        )
    }

    /// [`DeltaWeights::step`] of several sequences in one launch
    /// ([`delta_kernel::delta_step_seqs`]): `rows` holds each one's first
    /// row among `mixed`, `z`, `ba` and its row count, `states` their
    /// states in the same order. Returns the outputs of every row and each
    /// sequence's next state, bit for bit what [`DeltaWeights::step`] gives
    /// it alone.
    fn step_seqs(
        &self,
        mixed: Tensor<2>,
        z: Tensor<2>,
        ba: Tensor<2>,
        states: &[DeltaState],
        rows: Tensor<1, Int>,
        eps: f64,
    ) -> (Tensor<2>, Vec<DeltaState>) {
        let d = &self.spec;
        let (nk, nv, dk, dv) = (d.n_k_heads, d.n_v_heads, d.head_k_dim, d.head_v_dim);
        let n = states.len();
        let hist = d.conv_kernel - 1;
        let call = delta_kernel::DeltaCall {
            tokens: mixed.dims()[0],
            seqs: n,
            n_k_heads: nk,
            n_v_heads: nv,
            head_k_dim: dk,
            head_v_dim: dv,
            conv_kernel: d.conv_kernel,
            eps: eps as f32,
            sigmoid_gate: d.sigmoid_gate,
        };
        let conv = Tensor::cat(states.iter().map(|s| s.conv.clone()).collect(), 0);
        let s_in = Tensor::cat(
            states
                .iter()
                .map(|s| s.s.clone().reshape([nv, dk, dv]))
                .collect(),
            0,
        );
        let (y, s, conv) = delta_kernel::delta_step_seqs(
            mixed,
            z,
            ba,
            conv,
            self.conv.clone(),
            s_in,
            self.a.clone().reshape([nv]),
            self.dt_bias.clone().reshape([nv]),
            self.norm.clone(),
            rows,
            call,
        );
        let next = (0..n)
            .map(|i| DeltaState {
                conv: conv.clone().narrow(0, i * hist, hist),
                s: s.clone()
                    .narrow(0, i * nv, nv)
                    .reshape([nv / nk, nk, dk, dv]),
            })
            .collect();
        (y, next)
    }
}

/// Hand the residual rows `rows` (the rows of every sequence of `segs` that
/// wants [`Hidden::Residual`], one after the other) to those sequences.
///
/// # Errors
///
/// [`CucaError::Provider`] for a failed readback.
fn give_residual(
    outs: &mut [Forward],
    segs: &[Seg<'_>],
    rows: Option<Tensor<2>>,
) -> Result<(), CucaError> {
    let Some(rows) = rows else {
        return Ok(());
    };
    let width = rows.dims()[1];
    let flat = read_f32(rows, "residual rows")?;
    if let [out] = outs {
        out.hidden = Some(flat);
        return Ok(());
    }
    let mut at = 0;
    for (out, seg) in outs.iter_mut().zip(segs) {
        if seg.hidden == Hidden::Residual {
            out.hidden = Some(flat[at * width..(at + seg.t) * width].to_vec());
            at += seg.t;
        }
    }
    Ok(())
}

/// Hand every sequence of `segs` that wants [`Hidden::Layers`] the rows of
/// its set's layers among `taps` (`(layer, rows of the call)`, ascending by
/// layer), side by side in each row.
///
/// # Errors
///
/// [`CucaError::Provider`] for a layer of a set that no tap holds, or a
/// failed readback.
fn give_layers(
    outs: &mut [Forward],
    segs: &[Seg<'_>],
    taps: &[(usize, Tensor<2>)],
) -> Result<(), CucaError> {
    for (out, seg) in outs.iter_mut().zip(segs) {
        let Hidden::Layers(set) = seg.hidden else {
            continue;
        };
        let parts: Vec<Tensor<2>> = taps
            .iter()
            .filter(|(l, _)| set.contains(*l))
            .map(|(_, rows)| {
                let total = rows.dims()[0];
                row_range(rows.clone(), &(seg.offset..seg.offset + seg.t), total)
            })
            .collect();
        if parts.len() != set.len() {
            return Err(err(format!(
                "the call read {} of the {} layers whose rows a drafter asked for",
                parts.len(),
                set.len()
            )));
        }
        out.hidden = Some(read_f32(Tensor::cat(parts, 1), "layer rows")?);
    }
    Ok(())
}

/// Read a device tensor back to the host as f32 values, row-major.
pub(super) fn read_f32<const D: usize>(
    tensor: Tensor<D>,
    what: &str,
) -> Result<Vec<f32>, CucaError> {
    let data = tensor
        .try_into_data()
        .map_err(|e| err(format!("reading {what} from the device: {e}")))?;
    data.try_into_vec::<f32>()
        .map_err(|e| err(format!("reading {what} from the device: {e:?}")))
}

/// An uninitialised contiguous f32 tensor of `shape` on the device of `like`.
pub(super) fn f32_tensor(like: &CubeTensor, shape: Shape) -> CubeTensor {
    empty_device_contiguous_dtype(like.client.clone(), like.device.clone(), shape, DType::F32)
}

/// The widest GPU subgroup ("plane") burn's matmul kernels may be built for:
/// wgpu reports up to 64 lanes on AMD, 32 elsewhere.
const MAX_PLANE: usize = 64;

/// Whether burn's `vecmat` kernel can launch `x · wᵀ` for a single row `x`
/// and the f32 `[out, in]` weight part `w`: it needs `in` to be a multiple of
/// the plane width and `out` of the plane width, the widest plane
/// ([`MAX_PLANE`]) assumed.
fn vecmat_fits(w: &Tensor<2>) -> bool {
    let [out, inn] = w.dims();
    out.is_multiple_of(MAX_PLANE) && inn.is_multiple_of(MAX_PLANE)
}

/// Input rows up to which a quantized weight runs the matrix-vector kernel
/// ([`mk::dense_gemv`]): a decode step, the rows of a batched decode step or
/// of a verification call, the tail of a prompt. More rows (a 256-row
/// prefill chunk) run the matrix-core kernels ([`mk::mma`]) or, for a format
/// they do not decode, expand the weight to f32 in slices for burn's matmul.
const GEMV_ROWS: usize = 64;

/// f32 bytes of one dequantized slice of a quantized weight in a prefill.
const DEQUANT_SLICE_BYTES: usize = 64 << 20;

/// `x [t, in]` times the `[out, in]` weight `w`, transposed: `[t, out]`.
/// A weight in several row chunks runs one product per chunk and
/// concatenates the outputs, except a weight of two to [`mk::GEMV_PARTS`] (4)
/// packed chunks (formats may differ: a delta-net layer's projections of
/// several dtypes)
/// with at most [`GEMV_ROWS`] input rows, which is one launch of
/// [`mk::dense_gemv_parts`], each chunk's columns the same bits as its own
/// launch.
///
/// - A quantized chunk (a format the kernels read, in the layout of
///   [`mk::DenseLayout`]) with at most [`GEMV_ROWS`] input rows runs the
///   matrix-vector kernel of this crate (f32 accumulation straight from the
///   blocks, one thread per row and token; with several input rows a thread
///   decodes a block once for up to 4 of them). More rows run the matrix-core
///   product of [`mk::mma::dense_mm`] (f16 operands, f32 sums) for the
///   formats it decodes ([`mk::mma::supports`]), else dequantize slices of
///   the weight to f32 ([`mk::dense_dequant`]) and use burn's float matmul.
///   burn's own quantized matmul is not used (see the module docs).
/// - An f32 chunk follows burn 0.22's rules on Vulkan: `t > 1` runs
///   `(w · xᵀ)ᵀ`; `t == 1` runs `x · wᵀ` ([`vecmat_fits`]) or, for other
///   shapes, a product of the token duplicated into two rows (the `vecmat`
///   autotune entry is shared by every shape of its power-of-two bucket).
fn linear(x: Tensor<2>, w: &Weight) -> Tensor<2> {
    let t = x.dims()[0];
    match w.parts.as_slice() {
        [part] => linear_part(x, part),
        parts
            if t <= GEMV_ROWS
                && parts.len() <= mk::GEMV_PARTS
                && parts.iter().all(|p| matches!(p, Part::Packed(_))) =>
        {
            let packed: Vec<&Packed> = parts
                .iter()
                .filter_map(|p| match p {
                    Part::Packed(p) => Some(p),
                    Part::Float(_) => None,
                })
                .collect();
            let call = mk::PartsCall {
                layouts: packed.iter().map(|p| p.layout).collect(),
                tokens: t,
            };
            let pools: Vec<Tensor<1, Int>> = packed.iter().map(|p| p.pool.clone()).collect();
            mk::dense_gemv_parts(x, &pools, (*packed[0].tables).clone(), &call)
        }
        parts => Tensor::cat(
            parts
                .iter()
                .map(|part| linear_part(x.clone(), part))
                .collect(),
            1,
        ),
    }
}

/// [`linear`] for one chunk of a weight.
fn linear_part(x: Tensor<2>, part: &Part) -> Tensor<2> {
    let t = x.dims()[0];
    match part {
        Part::Float(w) => {
            if t > 1 {
                w.clone().matmul(x.transpose()).transpose()
            } else if vecmat_fits(w) {
                x.matmul(w.clone().transpose())
            } else {
                let pair = Tensor::cat(vec![x.clone(), x], 0);
                w.clone()
                    .matmul(pair.transpose())
                    .transpose()
                    .narrow(0, 0, 1)
            }
        }
        Part::Packed(p) => {
            let layout = p.layout;
            let call = |row0, count| mk::DenseCall {
                layout,
                tokens: t,
                row0,
                count,
            };
            if t <= GEMV_ROWS {
                return mk::dense_gemv(x, p.pool.clone(), (*p.tables).clone(), &call(0, 0));
            }
            if mk::mma::supports(layout.format) {
                return mk::mma::dense_mm(x, p.pool.clone(), (*p.tables).clone(), &call(0, 0));
            }
            let like = Tensor::<1>::zeros([1], &x.device());
            let slice = (DEQUANT_SLICE_BYTES / (layout.cols * 4)).clamp(1, layout.rows);
            let mut outs = Vec::with_capacity(layout.rows.div_ceil(slice));
            for row0 in (0..layout.rows).step_by(slice) {
                let count = slice.min(layout.rows - row0);
                let w = mk::dense_dequant(
                    like.clone(),
                    p.pool.clone(),
                    (*p.tables).clone(),
                    &call(row0, count),
                );
                outs.push(w.matmul(x.clone().transpose()).transpose());
            }
            if outs.len() == 1 {
                outs.swap_remove(0)
            } else {
                Tensor::cat(outs, 1)
            }
        }
    }
}

/// RMSNorm over the last dimension, multiplied by `weight` (no `1 + w`);
/// `None` is the weightless norm.
fn rms<const D: usize>(x: Tensor<D>, weight: Option<&Tensor<1>>, eps: f64) -> Tensor<D> {
    let inv = x
        .clone()
        .square()
        .mean_dim(D - 1)
        .add_scalar(eps)
        .sqrt()
        .recip();
    let y = x * inv;
    match weight {
        Some(w) => y * w.clone().unsqueeze::<D>(),
        None => y,
    }
}

/// The gate activation.
fn activate<const D: usize>(x: Tensor<D>, act: Act) -> Tensor<D> {
    match act {
        Act::Silu => activation::silu(x),
        Act::Gelu => gelu(x),
    }
}

/// GELU, tanh approximation (candle's `Tensor::gelu`). The cube is written
/// as `x * x * x`: a GPU `pow` with a negative base is undefined.
fn gelu<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
    let cube = x.clone() * x.clone() * x.clone();
    let inner = (x.clone() + cube.mul_scalar(0.044_715)).mul_scalar(SQRT_2_OVER_PI);
    (x * inner.tanh().add_scalar(1.0)).mul_scalar(0.5)
}

/// Rotate the first `spec.n_dims` values of every head of `x`
/// `[1, heads, t, d]` under `spec.kind`; the remaining `d - n_dims` values
/// pass through. `rows` hold `n_dims / 2` cos/sin entries per position.
///
/// - `NEOX` pairs element `i` with `i + n_dims / 2`.
/// - `NORM` pairs `2i` with `2i + 1`: the head is viewed as `[.., n_dims / 2,
///   2]` and the even and odd columns are rotated and concatenated back.
fn rope(x: Tensor<4>, rows: &RopeRows, spec: &RopeSpec) -> Tensor<4> {
    let [_, heads, t, d] = x.dims();
    let n = spec.n_dims;
    let half = n / 2;
    let (head, rest) = if n == d {
        (x, None)
    } else {
        (x.clone().narrow(3, 0, n), Some(x.narrow(3, n, d - n)))
    };
    let rotated = match spec.kind {
        RopeKind::Neox => {
            let x1 = head.clone().narrow(3, 0, half);
            let x2 = head.narrow(3, half, half);
            Tensor::cat(
                vec![
                    x1.clone() * rows.cos.clone() - x2.clone() * rows.sin.clone(),
                    x1 * rows.sin.clone() + x2 * rows.cos.clone(),
                ],
                3,
            )
        }
        RopeKind::Norm => {
            let pairs = head.reshape([1, heads, t, half, 2]);
            let even = pairs.clone().narrow(4, 0, 1);
            let odd = pairs.narrow(4, 1, 1);
            let cos = rows.cos.clone().reshape([1, 1, t, half, 1]);
            let sin = rows.sin.clone().reshape([1, 1, t, half, 1]);
            Tensor::cat(
                vec![
                    even.clone() * cos.clone() - odd.clone() * sin.clone(),
                    even * sin + odd * cos,
                ],
                4,
            )
            .reshape([1, heads, t, n])
        }
    };
    match rest {
        Some(rest) => Tensor::cat(vec![rotated, rest], 3),
        None => rotated,
    }
}

/// Rows `skip..skip + len` of the blocks `idx` of `pool` `[n_blocks, n_kv,
/// BLOCK_SIZE, d]`, laid end to end as one `[1, n_kv, len, d]` tensor.
fn gather_view(pool: &Tensor<4>, idx: &Tensor<1, Int>, skip: usize, len: usize) -> Tensor<4> {
    let [n_blocks] = idx.dims();
    let [_, n_kv, _, d] = pool.dims();
    pool.clone()
        .select(0, idx.clone())
        .swap_dims(0, 1)
        .reshape([1, n_kv, n_blocks * BLOCK_SIZE, d])
        .narrow(2, skip, len)
}

/// Attention of the pass's query rows `q [t, n_head, key_width]` over the
/// K/V blocks of the layers with window `window`: `[t, n_head, value_width]`,
/// the rows of the sequences one after the other.
///
/// A decode step of several sequences is one launch of the decode kernel
/// (`pass.stacked`); else each sequence reads its own blocks: one query row in
/// place with the decode kernel, several rows as the visible blocks gathered
/// into one contiguous `[1, n_kv, len, d]` view and [`attend`]ed. `call.v_width`
/// selects latent attention, where the values are the leading columns of the
/// key rows (the caller passes the key pool as `pool_v` too).
///
/// # Errors
///
/// [`CucaError::Provider`] for a sequence without blocks for `window`.
fn attend_pass(
    pass: &Pass,
    il: usize,
    window: Option<usize>,
    q: &Tensor<3>,
    pool_k: &Tensor<4>,
    pool_v: &Tensor<4>,
    call: &PagedCall,
) -> Result<Tensor<3>, CucaError> {
    let [_, nh, key_width] = q.dims();
    let value_width = call.v_width.unwrap_or(key_width);
    if let Some(st) = pass.stacked.iter().find(|s| s.window == window) {
        return Ok(paged_kernel::decode(
            q.clone(),
            pool_k.clone(),
            pool_v.clone(),
            st.table.clone(),
            st.range.clone(),
            call,
        ));
    }
    let mut outs = Vec::with_capacity(pass.seqs.len());
    for seq in &pass.seqs {
        let (visible, blocks) = seq.visible(il, window)?;
        let qs = if pass.seqs.len() == 1 {
            q.clone()
        } else {
            q.clone().narrow(0, seq.off, seq.t)
        };
        outs.push(match &blocks.read {
            BlockRead::Decode { table, range } => paged_kernel::decode(
                qs,
                pool_k.clone(),
                pool_v.clone(),
                Tensor::clone(table),
                Tensor::clone(range),
                call,
            ),
            BlockRead::Gather { idx, skip, len } => {
                let keys = gather_view(pool_k, idx, *skip, *len);
                let values = match call.v_width {
                    Some(width) => keys.clone().narrow(3, 0, width),
                    None => gather_view(pool_v, idx, *skip, *len),
                };
                let qs = qs.reshape([1, seq.t, nh, key_width]).swap_dims(1, 2);
                attend(qs, keys, values, visible.mask.clone(), call.scale)
                    .swap_dims(1, 2)
                    .reshape([seq.t, nh, value_width])
            }
            BlockRead::Rows { .. } => {
                return Err(err(format!(
                    "layer {il}: the step's blocks were stacked for one launch"
                )));
            }
        });
    }
    Ok(if outs.len() == 1 {
        outs.swap_remove(0)
    } else {
        Tensor::cat(outs, 0)
    })
}

/// Grouped-query attention, as the CPU `attend`: `q` is `[1, n_head, t, d]`,
/// `k` and `v` are `[1, n_kv, l, d]`, `mask` the additive `[1, 1, t, l]`
/// mask. The scores are scaled by `scale` before the mask. The `n_head / n_kv`
/// query heads of one KV head are stacked into the rows of one matmul.
/// Returns `[1, n_head, t, d]`.
fn attend(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    mask: Option<Tensor<4>>,
    scale: f32,
) -> Tensor<4> {
    let [_, n_head, t, d] = q.dims();
    let [_, n_kv, l, _] = k.dims();
    let [_, _, _, dv] = v.dims();
    let rows = n_head / n_kv * t;
    let mut scores = q.reshape([1, n_kv, rows, d]).matmul(k.transpose());
    if scale != 1.0 {
        scores = scores.mul_scalar(f64::from(scale));
    }
    let scores = match mask {
        Some(mask) => (scores.reshape([1, n_head, t, l]) + mask).reshape([1, n_kv, rows, l]),
        None => scores,
    };
    activation::softmax(scores, 3)
        .matmul(v)
        .reshape([1, n_head, t, dv])
}

/// The opened GPU device the kernel unit tests of the sibling modules run on:
/// `None` (a `SKIP:` line) unless `local { model { device ... } }` in cuca-test.kdl names a GPU.
#[cfg(test)]
pub(super) fn kernel_test_device() -> Option<Device> {
    tests::test_device().map(|d| open_device(d).expect("the test device opens"))
}

#[cfg(test)]
mod tests {

    #[cfg(feature = "provider-local-distributed")]
    use super::super::Model;
    use super::super::cpu::Transformer;
    use super::super::paged::{KvPools, SeqBlocks};
    use super::super::split::SplitModel;
    #[cfg(any(feature = "provider-local-qwen4", feature = "provider-local-drafters"))]
    use super::super::tiny::Q4_EOS;
    #[cfg(feature = "provider-local-qwen4")]
    use super::super::tiny::qwen4::Q4_CONTEXT;
    use super::super::tiny::{
        Lcg, PROMPT, TinyGemma4Moe, TinyMistral4, TinyModel, TinyMoe, TinyOptions, TinyQwen35,
        TinySpec, VOCAB, write_gemma4_moe, write_mistral4, write_qwen35, write_spec,
        write_tiny_model_with,
    };
    #[cfg(feature = "provider-local-deepseek41")]
    use super::super::tiny::{TinyDeepseek41, write_deepseek41};
    #[cfg(feature = "provider-local-qwen4")]
    use super::super::tiny::{TinyQwen4, write_qwen4};
    use super::super::{SeqRows, StateSlot};
    use super::*;
    #[cfg(feature = "provider-local-drafters")]
    use crate::provider::local::DraftVocab;

    fn f16_bytes(v: f32) -> [u8; 2] {
        half::f16::from_f32(v).to_bits().to_le_bytes()
    }

    /// The GPU devices under test, from `local { model { device ...; shards ... } }`
    /// in cuca-test.kdl: the device then every shard; empty (skip) when no
    /// `device` is written or when the first is `cpu`.
    fn test_devices() -> Vec<LocalDevice> {
        let devices = crate::test_config::get()
            .local_devices()
            .unwrap_or_default();
        if devices.first().is_none_or(|d| *d == LocalDevice::Cpu) {
            Vec::new()
        } else {
            devices
        }
    }

    /// The GPU device under test, the first of [`test_devices`]; `None`
    /// (skip) when unset or `cpu`.
    pub(super) fn test_device() -> Option<LocalDevice> {
        let device = test_devices().first().copied();
        if device.is_none() {
            println!(
                "SKIP: set `local {{ model {{ device ... }} }}` in cuca-test.kdl to a GPU device"
            );
        }
        device
    }

    fn content_of(model: &TinyModel) -> gguf::Content {
        gguf::Content::open(&model.path).unwrap()
    }

    fn load_both(model: &TinyModel, device: LocalDevice) -> (Transformer, GpuTransformer) {
        let content = content_of(model);
        (
            Transformer::load_dequantized(&content, 32).unwrap(),
            GpuTransformer::load(&content, 32, device).unwrap(),
        )
    }

    /// The absolute and relative tolerance of the GPU-versus-CPU compares
    /// on engines that agree to float rounding plus the Q8_0 requantization
    /// some weight types go through.
    const LOOSE: (f32, f32) = (1e-3, 1e-2);

    fn assert_matches_cpu(cpu: &[f32], gpu: &[f32], (abs, rel): (f32, f32), what: &str) {
        assert_eq!(cpu.len(), gpu.len(), "{what}");
        for (i, (c, g)) in cpu.iter().zip(gpu).enumerate() {
            assert!(
                (g - c).abs() <= abs + rel * c.abs(),
                "{what}: logit {i}: gpu {g} vs cpu {c}"
            );
        }
    }

    /// Run the same forward call on both engines and compare every returned
    /// logit.
    fn compare(
        cpu: &mut Transformer,
        gpu: &mut GpuTransformer,
        tokens: &[u32],
        start: usize,
        want: Want,
        what: &str,
    ) {
        compare_within(cpu, gpu, tokens, start, want, LOOSE, what);
    }

    /// [`compare`] to the tolerance `tol` (absolute, relative).
    fn compare_within(
        cpu: &mut Transformer,
        gpu: &mut GpuTransformer,
        tokens: &[u32],
        start: usize,
        want: Want,
        tol: (f32, f32),
        what: &str,
    ) {
        let c = cpu.forward(tokens, start, want).unwrap().unwrap();
        let g = gpu.forward(tokens, start, want).unwrap().unwrap();
        assert_matches_cpu(&c, &g, tol, what);
    }

    /// The GPU engine must reproduce the CPU engine on one tiny model:
    /// single-shot prefill, decode, every-position logits, chunked prefill
    /// and truncate-and-replay. The reference holds its weights dequantized:
    /// candle's quantized matmul rounds the activations to Q8_0, which the
    /// GPU kernels (f32 activations) do not, and over several random-weight
    /// layers that alone moves logits by several percent.
    fn check_model(model: &TinyModel, device: LocalDevice, label: &str) {
        check_model_within(model, device, label, LOOSE);
    }

    /// [`check_model`] to the tolerance `tol` (absolute, relative).
    fn check_model_within(model: &TinyModel, device: LocalDevice, label: &str, tol: (f32, f32)) {
        let n = PROMPT.len();

        // (a) single-shot prefill, then (c) one decode step.
        let (mut cpu, mut gpu) = load_both(model, device);
        compare_within(
            &mut cpu,
            &mut gpu,
            &PROMPT,
            0,
            Want::Last,
            tol,
            &format!("{label} prefill"),
        );
        compare_within(
            &mut cpu,
            &mut gpu,
            &[7],
            n,
            Want::Last,
            tol,
            &format!("{label} decode"),
        );

        // (e) every-position logits, with a prefix already cached.
        let (mut cpu, mut gpu) = load_both(model, device);
        assert!(gpu.forward(&PROMPT[..4], 0, Want::None).unwrap().is_none());
        assert!(cpu.forward(&PROMPT[..4], 0, Want::None).unwrap().is_none());
        compare_within(
            &mut cpu,
            &mut gpu,
            &PROMPT[4..],
            4,
            Want::All,
            tol,
            &format!("{label} all"),
        );

        // (b) chunked prefill in chunks of 3, crossing every window.
        let (mut cpu, mut gpu) = load_both(model, device);
        let mut start = 0;
        while start + 3 < n {
            let chunk = &PROMPT[start..start + 3];
            assert!(gpu.forward(chunk, start, Want::None).unwrap().is_none());
            cpu.forward(chunk, start, Want::None).unwrap();
            start += 3;
        }
        compare_within(
            &mut cpu,
            &mut gpu,
            &PROMPT[start..],
            start,
            Want::Last,
            tol,
            &format!("{label} chunked"),
        );
        assert_eq!(gpu.cache_len(), n);

        // (d) truncate and replay a different suffix.
        cpu.truncate_cache(5);
        gpu.truncate_cache(5);
        assert!(
            gpu.forward(&PROMPT[6..], 6, Want::Last).is_err(),
            "{label}: gap after truncate"
        );
        compare_within(
            &mut cpu,
            &mut gpu,
            &[11, 13, 15, 14, 13, 12],
            5,
            Want::Last,
            tol,
            &format!("{label} replay"),
        );
    }

    #[test]
    fn gpu_matches_cpu_on_the_tiny_gemma4() {
        let Some(device) = test_device() else {
            return;
        };
        for (label, options) in [
            ("gemma4 mqa", TinyOptions::default()),
            (
                "gemma4 gqa",
                TinyOptions {
                    n_head: 4,
                    n_kv_head: 2,
                    ..TinyOptions::default()
                },
            ),
        ] {
            check_model(&write_tiny_model_with(options), device, label);
        }
        // The mixture of experts: a dense FFN beside the routed experts.
        check_model(
            &write_gemma4_moe(&TinyGemma4Moe::default()),
            device,
            "gemma4 moe",
        );
    }

    #[test]
    fn gpu_matches_cpu_on_every_architecture() {
        let Some(device) = test_device() else {
            return;
        };
        for spec in TinySpec::all() {
            check_model(&write_spec(&spec), device, spec.arch);
        }
        // Latent attention (and fused gate/up experts, an ungated shared
        // expert, a routing scale, YaRN and per-position query scaling)
        // against the dequantized CPU reference at 1e-4.
        for (label, spec) in mistral4_variants() {
            check_model_within(&write_mistral4(&spec), device, label, (1e-4, 1e-4));
        }
        for (label, spec) in [("qwen35", tiny_qwen35()), ("qwen35moe", tiny_qwen35moe())] {
            check_hybrid_model(&write_qwen35(&spec), device, label);
        }
        #[cfg(feature = "provider-local-qwen4")]
        for (label, spec) in qwen4_variants() {
            check_hybrid_model(&write_qwen4(&spec), device, label);
        }
        #[cfg(feature = "provider-local-deepseek41")]
        for (label, spec) in hyper_variants() {
            check_hyper_model(&write_deepseek41(&spec), device, label);
        }
    }

    /// `f` with the simulated quantization of hyper-connection models off on
    /// this thread (no other model simulates it, so without
    /// `provider-local-deepseek41` this is `f()`).
    fn without_qdq<R>(f: impl FnOnce() -> R) -> R {
        #[cfg(feature = "provider-local-deepseek41")]
        let f = || hyper::without_qdq(f);
        f()
    }

    /// The tiny DeepSeek-V4.1 models of the GPU tests: Q8_0 experts, MXFP4
    /// experts and an indexer without candidate blocks.
    #[cfg(feature = "provider-local-deepseek41")]
    fn hyper_variants() -> Vec<(&'static str, TinyDeepseek41)> {
        vec![
            ("deepseek41", TinyDeepseek41::default()),
            (
                "deepseek41 mxfp4",
                TinyDeepseek41 {
                    mxfp4: true,
                    ..TinyDeepseek41::default()
                },
            ),
            (
                "deepseek41 no candidates",
                TinyDeepseek41 {
                    candidates: None,
                    ..TinyDeepseek41::default()
                },
            ),
        ]
    }

    /// The tokens of the hyper-connection tests.
    #[cfg(feature = "provider-local-deepseek41")]
    fn hyper_prompt(n: usize) -> Vec<u32> {
        (0..n as u32)
            .map(|i| (i * 5 + 3 + i / 7) % VOCAB as u32)
            .collect()
    }

    /// Context of the tiny DeepSeek-V4.1 models.
    #[cfg(feature = "provider-local-deepseek41")]
    const HYPER_CTX: usize = 96;

    /// Both engines over one tiny hyper-connection model, the simulated
    /// quantization off on both (its rounding decisions are chaotic: a one
    /// ulp difference flips them).
    #[cfg(feature = "provider-local-deepseek41")]
    fn load_hyper(content: &gguf::Content, device: LocalDevice) -> (Transformer, GpuTransformer) {
        (
            super::super::cpu::without_qdq(|| {
                Transformer::load_dequantized(content, HYPER_CTX).unwrap()
            }),
            hyper::without_qdq(|| GpuTransformer::load(content, HYPER_CTX, device).unwrap()),
        )
    }

    /// The GPU engine must reproduce the CPU engine on a hyper-connection
    /// model: whole prefill, chunked prefill across the window, the
    /// compressor's pairs and the candidate blocks, decode, every-position
    /// logits and truncate-and-replay.
    #[cfg(feature = "provider-local-deepseek41")]
    fn check_hyper_model(model: &TinyModel, device: LocalDevice, label: &str) {
        let content = content_of(model);
        let p = hyper_prompt(60);
        let (mut cpu, mut gpu) = load_hyper(&content, device);
        compare(
            &mut cpu,
            &mut gpu,
            &p,
            0,
            Want::All,
            &format!("{label} prefill"),
        );
        compare(
            &mut cpu,
            &mut gpu,
            &[7],
            p.len(),
            Want::Last,
            &format!("{label} decode"),
        );

        let (mut cpu, mut gpu) = load_hyper(&content, device);
        let mut start = 0;
        for size in [5usize, 1, 14, 3, 17, 1, 7] {
            let chunk = &p[start..start + size];
            compare(
                &mut cpu,
                &mut gpu,
                chunk,
                start,
                Want::All,
                &format!("{label} chunk at {start}"),
            );
            start += size;
        }
        compare(
            &mut cpu,
            &mut gpu,
            &p[start..],
            start,
            Want::Last,
            &format!("{label} chunked"),
        );

        // Roll back into the last call (an odd position holds a half-pooled
        // pair) and replay.
        let (mut cpu, mut gpu) = load_hyper(&content, device);
        cpu.forward(&p[..40], 0, Want::None).unwrap();
        gpu.forward(&p[..40], 0, Want::None).unwrap();
        cpu.forward(&p[40..], 40, Want::None).unwrap();
        gpu.forward(&p[40..], 40, Want::None).unwrap();
        assert_eq!(cpu.truncate_cache(53), 53, "{label}");
        assert_eq!(gpu.truncate_cache(53), 53, "{label}");
        compare(
            &mut cpu,
            &mut gpu,
            &[4, 5, 6, 7],
            53,
            Want::All,
            &format!("{label} replay"),
        );
    }

    /// The converted real DeepSeek-V4.1-Flash on the GPU (dense weights and
    /// attention on the device, the experts host-tiered) against the
    /// streaming oracle of the CPU test (`cpu::real_tests`, same gates:
    /// `oracle { ds41 { real_dir } }`, `cache_dir`, `oracle { ds41 { real_ram_gib } }`
    /// GiB of expert RAM, default 85). Without them it prints `SKIP:`.
    #[cfg(all(
        feature = "provider-local-convert",
        feature = "provider-local-deepseek41"
    ))]
    fn real_model_on_the_gpu(mode: &str, qdq: bool) -> Option<f64> {
        use super::super::cpu::real_tests::{prompt_ids, score, setup};
        let device = test_device()?;
        let (dir, model) = setup()?;
        let ids = prompt_ids(&dir);
        let gib: u64 = crate::test_config::get()
            .oracle
            .ds41
            .real_ram_gib
            .unwrap_or(85);
        // `oracle { ds41 { real_gpu_layers n } }` runs the last `n` layers on the
        // GPU and the rest on the CPU (layer offload), with a 3 GiB device
        // tier for the GPU half's experts; otherwise every layer is on the
        // GPU and the experts are host-tiered.
        let split: Option<usize> = crate::test_config::get().oracle.ds41.real_gpu_layers;
        let experts = ExpertPlacement::Tiered(ExpertTiers {
            ram_bytes: gib << 30,
            device_bytes: if split.is_some() { 3 << 30 } else { 0 },
            ..ExpertTiers::default()
        });
        let started = std::time::Instant::now();
        let content = gguf::Content::open(&model).unwrap();
        let (logits, loaded, pass, tiers, label) = if let Some(gpu_layers) = split {
            let n_layer = read_hparams(&content).unwrap().n_layer;
            let load = || {
                SplitModel::load(
                    &content,
                    64,
                    device,
                    &experts,
                    &Sizing::single(64),
                    n_layer - gpu_layers,
                    &EngramCache::default(),
                )
                .unwrap()
            };
            let mut m = if qdq {
                load()
            } else {
                super::super::cpu::without_qdq(|| hyper::without_qdq(load))
            };
            let loaded = started.elapsed().as_secs_f64();
            let mut pools = KvPools::new(m.kv_layout());
            let mut seq = pools.seq();
            pools.reserve(&mut seq, ids.len()).unwrap();
            let started = std::time::Instant::now();
            let rows = vec![SeqRows {
                tokens: &ids,
                start_pos: 0,
                history: &[],
                tables: &seq.tables,
                state: StateSlot(0),
                want: Want::All,
                hidden: Hidden::None,
                greedy: false,
            }];
            let logits = m
                .forward_batch(&Batch { rows, exact: true })
                .unwrap()
                .remove(0)
                .logits
                .unwrap();
            let tiers = m.expert_tiers().map(|t| t.stats());
            (
                logits,
                loaded,
                started.elapsed().as_secs_f64(),
                tiers,
                format!("gpu {gpu_layers} layers"),
            )
        } else {
            let load = || {
                GpuTransformer::load_placed(
                    &content,
                    64,
                    device,
                    &[],
                    &experts,
                    &Sizing::single(64),
                    &EngramCache::default(),
                )
                .unwrap()
            };
            let mut m = if qdq {
                load()
            } else {
                hyper::without_qdq(load)
            };
            let loaded = started.elapsed().as_secs_f64();
            let started = std::time::Instant::now();
            let logits = m
                .forward_ext(&ids, 0, Want::All, Hidden::None, true)
                .unwrap()
                .logits
                .unwrap();
            let tiers = m.expert_tiers().map(|t| t.stats());
            (
                logits,
                loaded,
                started.elapsed().as_secs_f64(),
                tiers,
                "gpu".to_string(),
            )
        };
        let v = logits.len() / ids.len();
        Some(score(
            &dir,
            mode,
            &ids,
            &logits,
            v,
            &format!("{label}|load {loaded:.0}s|pass {pass:.0}s"),
            &format!("{tiers:?}"),
            qdq,
        ))
    }

    #[test]
    #[cfg(all(
        feature = "provider-local-convert",
        feature = "provider-local-deepseek41"
    ))]
    fn real_model_on_the_gpu_matches_the_streaming_oracle_with_quantization_off() {
        if let Some(kl) = real_model_on_the_gpu("off", false) {
            assert!(kl < 5e-3, "KL {kl:.3e}");
        }
    }

    #[test]
    #[cfg(all(
        feature = "provider-local-convert",
        feature = "provider-local-deepseek41"
    ))]
    fn real_model_on_the_gpu_matches_the_streaming_oracle_with_quantization_on() {
        if let Some(kl) = real_model_on_the_gpu("on", true) {
            assert!(kl < 5e-2, "KL {kl:.3e}");
        }
    }

    /// The real model through the paths the engine takes instead of the
    /// oracle's one exact pass (`oracle { ds41 { real_paths #true } }`, same gates as
    /// above): one inexact prefill, then a shorter prefill and the rest one
    /// token per step (the decode kernels), the exact pass again as the
    /// control, and the last position's logits alone, the prompt whole and in
    /// chunks of 4 rows. Each path's every-position logits are scored against
    /// the oracle's dumps; it fails when one disagrees. Quantization is off
    /// unless `oracle { ds41 { real_qdq #true } }` is set; `real_ctx`
    /// (default 64), `real_seqs` (1) and `real_rows` (the context's call rows) size
    /// the pools like the engine's.
    #[test]
    #[cfg(all(
        feature = "provider-local-convert",
        feature = "provider-local-deepseek41"
    ))]
    fn real_model_on_the_gpu_production_paths_match_the_oracle() {
        use super::super::cpu::real_tests::{prompt_ids, score, setup};
        let real = &crate::test_config::get().oracle.ds41;
        if !real.real_paths {
            return;
        }
        let (Some(device), Some((dir, model))) = (test_device(), setup()) else {
            return;
        };
        let ids = prompt_ids(&dir);
        let ctx = real.real_ctx.unwrap_or(64);
        let qdq = real.real_qdq;
        let mode = if qdq { "on" } else { "off" };
        let sizing = Sizing {
            max_sequences: real.real_seqs.unwrap_or(1),
            max_rows: real
                .real_rows
                .unwrap_or_else(|| Sizing::single(ctx).max_rows),
            ..Sizing::single(ctx)
        };
        let experts = ExpertPlacement::Tiered(ExpertTiers {
            ram_bytes: 85 << 30,
            device_bytes: 0,
            ..ExpertTiers::default()
        });
        let content = gguf::Content::open(&model).unwrap();
        let load = || {
            GpuTransformer::load_placed(
                &content,
                ctx,
                device,
                &[],
                &experts,
                &sizing,
                &EngramCache::default(),
            )
            .unwrap()
        };
        let mut m = if qdq {
            load()
        } else {
            hyper::without_qdq(load)
        };
        let split = ids.len() - 6;
        let mut failed = Vec::new();
        let mut baseline = Vec::new();
        for path in ["inexact", "decode", "exact"] {
            m.truncate_cache(0);
            let started = std::time::Instant::now();
            let logits = match path {
                "decode" => {
                    let mut all = m
                        .forward_ext(&ids[..split], 0, Want::All, Hidden::None, false)
                        .unwrap()
                        .logits
                        .unwrap();
                    for at in split..ids.len() {
                        let step = m
                            .forward_ext(&ids[at..=at], at, Want::All, Hidden::None, false)
                            .unwrap()
                            .logits
                            .unwrap();
                        all.extend_from_slice(&step);
                    }
                    all
                }
                _ => m
                    .forward_ext(&ids, 0, Want::All, Hidden::None, path == "exact")
                    .unwrap()
                    .logits
                    .unwrap(),
            };
            let secs = started.elapsed().as_secs_f64();
            let v = logits.len() / ids.len();
            let scored = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                score(
                    &dir,
                    mode,
                    &ids,
                    &logits,
                    v,
                    &format!("gpu {path} ctx {ctx}|{secs:.0}s"),
                    "",
                    qdq,
                )
            }));
            if path == "exact" {
                baseline = logits[(ids.len() - 1) * v..].to_vec();
            }
            if scored.is_err() {
                failed.push(path);
            }
        }
        // The engine's own calls: only the last position's logits, the prompt
        // whole and in chunks of 4 rows.
        let top = |row: &[f32]| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i)
        };
        for (path, chunk, exact) in [
            ("last", ids.len(), false),
            ("chunks of 4", 4, false),
            ("last, exact", ids.len(), true),
            ("last, exact again", ids.len(), true),
        ] {
            m.truncate_cache(0);
            let started = std::time::Instant::now();
            let mut row = Vec::new();
            for (n, part) in ids.chunks(chunk).enumerate() {
                row = m
                    .forward_ext(part, n * chunk, Want::Last, Hidden::None, exact)
                    .unwrap()
                    .logits
                    .unwrap();
            }
            let worst = row
                .iter()
                .zip(&baseline)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            let ok = top(&row) == top(&baseline) && (qdq || worst < 2.0);
            eprintln!(
                "REAL|{mode}|gpu {path} ctx {ctx}|{:.0}s|top-1 {} against {}|last logits max|diff| {worst:.3}|{}",
                started.elapsed().as_secs_f64(),
                top(&row),
                top(&baseline),
                if ok { "ok" } else { "WRONG" }
            );
            if !ok {
                failed.push(path);
            }
        }
        assert!(
            failed.is_empty(),
            "paths that disagree with the oracle: {failed:?}"
        );
    }

    /// Speed of the real model on the GPU with its experts in the RAM tier
    /// (`oracle { ds41 { real_speed #true } }`, same gates as above): the prompt cold
    /// (every expert read from the file) and again warm, then one decode step
    /// repeated at the same position, which finds its experts in RAM. It
    /// prints `REAL|speed|...` and asserts nothing about the numbers.
    #[test]
    #[cfg(all(
        feature = "provider-local-convert",
        feature = "provider-local-deepseek41"
    ))]
    fn real_model_on_the_gpu_speed() {
        use super::super::cpu::real_tests::{prompt_ids, setup};
        if !crate::test_config::get().oracle.ds41.real_speed {
            return;
        }
        let (Some(device), Some((dir, model))) = (test_device(), setup()) else {
            return;
        };
        let ids = prompt_ids(&dir);
        let experts = ExpertPlacement::Tiered(ExpertTiers {
            ram_bytes: 85 << 30,
            device_bytes: 0,
            ..ExpertTiers::default()
        });
        let content = gguf::Content::open(&model).unwrap();
        let mut m = GpuTransformer::load_placed(
            &content,
            64,
            device,
            &[],
            &experts,
            &Sizing::single(64),
            &EngramCache::default(),
        )
        .unwrap();
        let time = |m: &mut GpuTransformer, tokens: &[u32], at: usize| {
            let started = std::time::Instant::now();
            m.forward(tokens, at, Want::Last).unwrap().unwrap();
            started.elapsed().as_secs_f64()
        };
        let cold = time(&mut m, &ids, 0);
        m.truncate_cache(0);
        let warm = time(&mut m, &ids, 0);
        let first = time(&mut m, &[51119], ids.len());
        let mut steps = Vec::new();
        for _ in 0..6 {
            m.truncate_cache(ids.len());
            steps.push(time(&mut m, &[51119], ids.len()));
        }
        steps.sort_by(f64::total_cmp);
        eprintln!(
            "REAL|speed|gpu|prompt of {} tokens cold {cold:.1} s, warm {warm:.2} s ({:.1} tok/s)|first decode step {first:.2} s|warm decode step median {:.3} s best {:.3} s ({:.2} tok/s)|{:?}",
            ids.len(),
            ids.len() as f64 / warm,
            steps[steps.len() / 2],
            steps[0],
            1.0 / steps[steps.len() / 2],
            m.expert_tiers().map(|t| t.stats())
        );
    }

    /// The engine on every tiny DeepSeek-V4.1 variant (Q8_0 experts, MXFP4
    /// experts, an indexer without candidate blocks) against the CPU engine.
    #[test]
    #[cfg(feature = "provider-local-deepseek41")]
    fn gpu_matches_cpu_on_every_deepseek41_variant() {
        let Some(device) = test_device() else {
            return;
        };
        for (label, spec) in hyper_variants() {
            check_hyper_model(&write_deepseek41(&spec), device, label);
        }
    }

    /// Three hyper-connection sequences run as batched steps (joint prefill,
    /// decode rows at both parities of the compressor's pairs, a sequence
    /// sitting one step out, a chunk next to decode rows, every-position
    /// logits and hidden rows) equal each sequence run alone, and a prompt
    /// that finds a 64-token prefix in the block store (a whole compressed
    /// block) equals a cold prefill of the same prompt.
    #[test]
    #[cfg(feature = "provider-local-deepseek41")]
    fn gpu_hyper_batched_and_prefix_reuse_match_solo() {
        let Some(device) = test_device() else {
            return;
        };
        for (label, spec) in hyper_variants() {
            let model = write_deepseek41(&spec);
            let content = content_of(&model);
            let sizing = Sizing {
                max_sequences: 3,
                kv_tokens: 192,
                max_rows: 32,
            };
            let mut batched = hyper::without_qdq(|| {
                GpuTransformer::load_placed(
                    &content,
                    HYPER_CTX,
                    device,
                    &[],
                    &ExpertPlacement::Resident,
                    &sizing,
                    &EngramCache::default(),
                )
                .unwrap()
            });
            let mut solo =
                hyper::without_qdq(|| GpuTransformer::load(&content, HYPER_CTX, device).unwrap());
            let (last, all, none) = (Want::Last, Want::All, Want::None);
            let (plain, post, post_all) = (Hidden::None, Hidden::PostNorm, Hidden::PostNormAll);
            // 30, 41 and 10 tokens per sequence in total.
            let steps = [
                vec![
                    step(0, 5, last, plain),
                    step(1, 9, last, post),
                    step(2, 3, last, plain),
                ],
                vec![
                    step(0, 1, last, post),
                    step(1, 1, last, plain),
                    step(2, 1, last, post),
                ],
                vec![
                    step(0, 1, last, plain),
                    step(1, 1, last, plain),
                    step(2, 1, last, plain),
                ],
                // Sequence 0 sits this step out.
                vec![step(1, 1, last, plain), step(2, 1, last, plain)],
                // Sequence 0 prefills a chunk next to two decoding ones.
                vec![
                    step(0, 20, last, plain),
                    step(1, 1, last, post),
                    step(2, 1, last, plain),
                ],
                // Hidden rows only, every logits row, one logits row.
                vec![
                    step(0, 2, none, post_all),
                    step(1, 3, all, post),
                    step(2, 1, last, plain),
                ],
                vec![
                    step(0, 1, last, plain),
                    step(1, 1, last, plain),
                    step(2, 2, last, post_all),
                ],
                vec![step(1, 24, all, plain)],
            ];
            let tokens: Vec<Vec<u32>> = (0..3)
                .map(|s| hyper_prompt(90)[s * 9..s * 9 + 45].to_vec())
                .collect();
            let mut pools = KvPools::new(batched.kv_layout());
            let mut seqs: Vec<SeqBlocks> = (0..3).map(|_| pools.seq()).collect();
            let mut at = [0usize; 3];
            let mut got: Vec<Vec<Forward>> = (0..3).map(|_| Vec::new()).collect();
            for (si, rows_of_step) in steps.iter().enumerate() {
                for st in rows_of_step {
                    pools.reserve(&mut seqs[st.seq], at[st.seq] + st.n).unwrap();
                }
                let rows: Vec<SeqRows<'_>> = rows_of_step
                    .iter()
                    .map(|st| SeqRows {
                        history: &tokens[st.seq][..at[st.seq]],
                        tokens: &tokens[st.seq][at[st.seq]..at[st.seq] + st.n],
                        start_pos: at[st.seq],
                        tables: &seqs[st.seq].tables,
                        state: StateSlot(st.seq),
                        want: st.want,
                        hidden: st.hidden,
                        greedy: false,
                    })
                    .collect();
                let outs = batched
                    .forward_batch(&Batch { rows, exact: false })
                    .unwrap();
                assert_eq!(outs.len(), rows_of_step.len(), "{label} step {si}");
                for (st, out) in rows_of_step.iter().zip(outs) {
                    got[st.seq].push(out);
                    at[st.seq] += st.n;
                }
            }
            assert_eq!(at, [30, 41, 10], "{label}");
            for (s, got) in got.iter().enumerate() {
                assert_eq!(solo.truncate_cache(0), 0, "{label}");
                let (mut pos, mut k) = (0, 0);
                for st in steps.iter().flatten().filter(|st| st.seq == s) {
                    let alone = solo
                        .forward_ext(&tokens[s][pos..pos + st.n], pos, st.want, st.hidden, false)
                        .unwrap();
                    assert_forward_within(
                        &got[k],
                        &alone,
                        1e-3,
                        &format!("{label} seq {s} call {k}"),
                    );
                    pos += st.n;
                    k += 1;
                }
            }

            // Prefix reuse: the first prompt fills the store, 16 rows at a
            // time as the engine does.
            let mut pools = KvPools::new(batched.kv_layout());
            let p = hyper_prompt(75);
            let mut a = pools.seq();
            let mut from = 0;
            while from < p.len() {
                let end = (from + 16).min(p.len());
                pools.reserve(&mut a, end).unwrap();
                let rows = vec![SeqRows {
                    tokens: &p[from..end],
                    start_pos: from,
                    history: &p[..from],
                    tables: &a.tables,
                    state: StateSlot(0),
                    want: Want::None,
                    hidden: Hidden::None,
                    greedy: false,
                }];
                batched
                    .forward_batch(&Batch { rows, exact: false })
                    .unwrap();
                a.len = end;
                pools.release_window(&mut a, end, Some(&p));
                pools.publish(&mut a, &p);
                from = end;
            }
            pools.finish(&mut a, &p);
            // Another prompt with the same first 70 tokens finds the prefix:
            // a multiple of 32 (the compressed blocks span 32 tokens).
            let mut q = p[..70].to_vec();
            q.extend_from_slice(&[1, 2, 3, 4, 5]);
            let hit = pools.lookup(&q);
            assert_eq!(
                hit.len, 64,
                "{label}: the prefix is a whole compressed block"
            );
            let mut b = hit.into_seq();
            pools.reserve(&mut b, q.len()).unwrap();
            let rows = vec![SeqRows {
                tokens: &q[64..],
                start_pos: 64,
                history: &q[..64],
                tables: &b.tables,
                state: StateSlot(1),
                want: Want::All,
                hidden: Hidden::None,
                greedy: false,
            }];
            let warm = batched
                .forward_batch(&Batch { rows, exact: false })
                .unwrap()
                .remove(0)
                .logits
                .unwrap();
            // The cold prefill runs in the fill's chunks too (a call of more
            // than GEMV_ROWS rows would round its products to f16).
            assert_eq!(solo.truncate_cache(0), 0, "{label}");
            let mut cold = Vec::new();
            for from in (0..q.len()).step_by(16) {
                let end = (from + 16).min(q.len());
                cold.extend(
                    solo.forward(&q[from..end], from, Want::All)
                        .unwrap()
                        .unwrap(),
                );
            }
            assert_rows_within(
                &warm,
                &cold[64 * VOCAB..],
                1e-3,
                &format!("{label} prefix hit"),
            );
        }
    }

    /// The engram rows of the next chunk are requested while a chunk runs:
    /// no row is read twice (a pass asks for rows the prefetch already
    /// holds or is reading) and no output bit changes.
    #[test]
    #[cfg(feature = "provider-local-deepseek41")]
    fn gpu_engram_prefetch_reads_each_row_once_and_changes_no_bit() {
        let Some(device) = test_device() else {
            return;
        };
        let model = write_deepseek41(&TinyDeepseek41::default());
        let content = content_of(&model);
        let p = hyper_prompt(50);
        let run = |prefetch: bool| {
            let mut m =
                hyper::without_qdq(|| GpuTransformer::load(&content, HYPER_CTX, device).unwrap());
            let counters = m.engram_counters().expect("the model has an engram table");
            let mut out = Vec::new();
            for (i, chunk) in p.chunks(16).enumerate() {
                let end = (i + 1) * 16;
                if prefetch && end < p.len() {
                    m.engram_prefetch(&p[..end], &p[end..(end + 16).min(p.len())]);
                }
                out.push(m.forward(chunk, i * 16, Want::Last).unwrap().unwrap());
            }
            (out, counters.snapshot())
        };
        let (want, plain) = run(false);
        let (got, hinted) = run(true);
        assert_eq!(got, want, "a prefetch changes no bit");
        assert!(plain.disk_reads > 0, "{plain:?}");
        assert_eq!(
            hinted.disk_reads, plain.disk_reads,
            "{hinted:?} vs {plain:?}"
        );
        assert_eq!(hinted.lookups, plain.lookups);
    }

    /// Layer offload of a hyper-connection model: the cuts that keep every
    /// source with the layers that read it (see [`split::legal_cut`]) give
    /// the logits of the GPU-only load, with the compressor's pairs and the
    /// engram history crossing the boundary in both halves, rolled back into
    /// the last call; every other cut is rejected naming the legal ones. One
    /// engram table serves both halves.
    #[test]
    #[cfg(feature = "provider-local-deepseek41")]
    fn gpu_offload_of_a_hyper_model_matches_single_device_at_every_legal_cut() {
        let Some(device) = test_device() else {
            return;
        };
        for (label, spec) in hyper_variants().into_iter().take(1) {
            let model = write_deepseek41(&spec);
            let content = content_of(&model);
            let hp = read_hparams(&content).unwrap();
            let n_layer = hp.n_layer;
            let legal = super::super::split::legal_gpu_layers(&hp);
            // The tiny model has two cache sources, layers 1 and 3.
            assert_eq!(legal, vec![0, 3, 5, n_layer], "{label}");
            let sizing = Sizing {
                max_sequences: 2,
                kv_tokens: 192,
                max_rows: 32,
            };
            let steps: Vec<Vec<Step>> = vec![
                vec![step(0, 21, Want::Last, Hidden::None)],
                vec![step(0, 1, Want::Last, Hidden::PostNorm)],
                vec![step(1, 30, Want::All, Hidden::PostNormAll)],
                vec![
                    step(0, 1, Want::Last, Hidden::None),
                    step(1, 1, Want::Last, Hidden::None),
                ],
                vec![
                    step(0, 14, Want::All, Hidden::None),
                    step(1, 3, Want::Last, Hidden::None),
                ],
                vec![
                    step(0, 1, Want::Last, Hidden::None),
                    step(1, 1, Want::Last, Hidden::None),
                ],
            ];
            let tokens: Vec<Vec<u32>> = vec![hyper_prompt(40), hyper_prompt(50)[10..].to_vec()];
            let mut reference = hyper::without_qdq(|| {
                GpuTransformer::load_placed(
                    &content,
                    HYPER_CTX,
                    device,
                    &[],
                    &ExpertPlacement::Resident,
                    &sizing,
                    &EngramCache::default(),
                )
                .unwrap()
            });
            let want = run_steps(&mut reference, &steps, &tokens);
            let want_reads = reference.engram_counters().unwrap().snapshot();
            drop(reference);
            for gpu_layers in 1..n_layer {
                if !legal.contains(&gpu_layers) {
                    let e = super::super::split::plan(&hp, gpu_layers).unwrap_err();
                    assert!(
                        matches!(&e, CucaError::Config(m) if m.contains(&format!("gpu_layers {gpu_layers} cuts")) && m.contains("legal values: 0, 3, 5, 6")),
                        "{label}: {e:?}"
                    );
                    continue;
                }
                let first = n_layer - gpu_layers;
                let mut split = super::super::cpu::without_qdq(|| {
                    hyper::without_qdq(|| {
                        SplitModel::load_with(
                            &content,
                            HYPER_CTX,
                            device,
                            &ExpertPlacement::Resident,
                            &sizing,
                            first,
                            true,
                            &EngramCache::default(),
                        )
                        .unwrap()
                    })
                });
                let got = run_steps(&mut split, &steps, &tokens);
                // One table serves both halves: the counters cover every
                // lookup and every row is read once, as on one device.
                let reads = split.engram_counters().unwrap().snapshot();
                assert_eq!(reads.lookups, want_reads.lookups, "{label}: {gpu_layers}");
                assert_eq!(
                    reads.disk_reads, want_reads.disk_reads,
                    "{label}: {gpu_layers}"
                );
                for (call, (g, w)) in got.iter().zip(&want).enumerate() {
                    let at = format!(
                        "{label}: {gpu_layers} of {n_layer} layers on the GPU, call {call}"
                    );
                    assert_forward_within(g, w, 1e-3, &at);
                }
            }
        }
    }

    /// The tiny `mistral4` models of the GPU tests: fused and split gate/up
    /// experts, a dense leading layer, float dense weights.
    fn mistral4_variants() -> Vec<(&'static str, TinyMistral4)> {
        vec![
            ("mistral4 fused", TinyMistral4::default()),
            (
                "mistral4 split",
                TinyMistral4 {
                    fused: false,
                    ..TinyMistral4::default()
                },
            ),
            (
                "mistral4 dense first layer",
                TinyMistral4 {
                    dense_layers: 1,
                    ..TinyMistral4::default()
                },
            ),
            (
                "mistral4 F32",
                TinyMistral4 {
                    dtype: GgmlDType::F32,
                    ..TinyMistral4::default()
                },
            ),
        ]
    }

    fn tiny_qwen35() -> TinyQwen35 {
        TinyQwen35::default()
    }

    /// The tiny Qwen4 MoE models of the GPU tests: merged pairs and split
    /// ones.
    #[cfg(feature = "provider-local-qwen4")]
    fn qwen4_variants() -> Vec<(&'static str, TinyQwen4)> {
        vec![
            ("qwen4exp", TinyQwen4::default()),
            (
                "qwen4exp split",
                TinyQwen4 {
                    merged: false,
                    ..TinyQwen4::default()
                },
            ),
        ]
    }

    /// A prompt over the tiny vocabulary that holds the EOS id twice (the
    /// n-gram windows cut there).
    #[cfg(any(feature = "provider-local-qwen4", feature = "provider-local-drafters"))]
    fn qwen4_prompt(n: usize) -> Vec<u32> {
        let mut p: Vec<u32> = (0..n as u32)
            .map(|i| {
                let t = (i * 7 + 3 + i / 5) % VOCAB as u32;
                if t == Q4_EOS { 2 } else { t }
            })
            .collect();
        for at in [5, 23] {
            if at < n {
                p[at] = Q4_EOS;
            }
        }
        p
    }

    /// Past twelve positions the tiny Qwen4's attention layer selects groups
    /// (two of up to nine) plus its tail: the GPU's every-position logits of
    /// a 40-token prompt equal the CPU's in one call, in chunks of 16 (the
    /// groups and the n-gram history straddle the chunks) and token by token.
    #[test]
    #[cfg(feature = "provider-local-qwen4")]
    fn gpu_qwen4_sparse_attention_matches_cpu() {
        let Some(device) = test_device() else {
            return;
        };
        let model = write_qwen4(&TinyQwen4::default());
        let content = content_of(&model);
        let p = qwen4_prompt(40);
        let cpu = Transformer::load_dequantized(&content, Q4_CONTEXT)
            .unwrap()
            .forward(&p, 0, Want::All)
            .unwrap()
            .unwrap();
        let vocab = cpu.len() / p.len();
        let load = || GpuTransformer::load(&content, Q4_CONTEXT, device).unwrap();

        let whole = load().forward(&p, 0, Want::All).unwrap().unwrap();
        assert_matches_cpu(&cpu, &whole, LOOSE, "qwen4exp one call");

        let mut gpu = load();
        let mut chunked = Vec::new();
        for start in (0..p.len()).step_by(16) {
            let end = (start + 16).min(p.len());
            chunked.extend(
                gpu.forward(&p[start..end], start, Want::All)
                    .unwrap()
                    .unwrap(),
            );
        }
        assert_matches_cpu(&cpu, &chunked, LOOSE, "qwen4exp chunks of 16");

        let mut gpu = load();
        for (i, &token) in p.iter().enumerate() {
            let row = gpu.forward(&[token], i, Want::Last).unwrap().unwrap();
            assert_matches_cpu(
                &cpu[i * vocab..(i + 1) * vocab],
                &row,
                LOOSE,
                &format!("qwen4exp token {i}"),
            );
        }
    }

    /// A prefill call of more than [`GEMV_ROWS`] rows (matrix-core products,
    /// the delta rule's prefill launches, the sparse selection on the
    /// device) gives the CPU's every-position logits: a 90-token prompt
    /// whose rows past 35 select 8 of their groups.
    #[test]
    #[cfg(feature = "provider-local-qwen4")]
    fn gpu_qwen4_long_prefill_matches_cpu() {
        let Some(device) = test_device() else {
            return;
        };
        let model = write_qwen4(&TinyQwen4 {
            top_k: 32,
            ..TinyQwen4::default()
        });
        let content = content_of(&model);
        let p = qwen4_prompt(90);
        let cpu = Transformer::load_dequantized(&content, Q4_CONTEXT)
            .unwrap()
            .forward(&p, 0, Want::All)
            .unwrap()
            .unwrap();
        let gpu = GpuTransformer::load(&content, Q4_CONTEXT, device)
            .unwrap()
            .forward(&p, 0, Want::All)
            .unwrap()
            .unwrap();
        // The matrix-core products round their operands to f16, which the
        // tiny model's random weights amplify over its layers (to about 5 %
        // of the largest logit); a wrong row or position moves a logit by
        // about its own size.
        let largest = cpu.iter().fold(0f32, |m, c| m.max(c.abs()));
        assert_matches_cpu(
            &cpu,
            &gpu,
            (0.1 * largest, 0.0),
            "qwen4exp 90 rows in one call",
        );
    }

    /// The DFlash 2 drafter on the GPU proposes as the CPU's does: the GPU
    /// trunk hands it the gated layers' block inputs the CPU trunk does, and
    /// from the same feature rows (a prompt, then a later call that rewrites
    /// its tail and wraps around the ring) both drafters give every draft
    /// row the same candidates with the same logits, the same selector rows,
    /// and the same greedy path through them.
    #[test]
    #[cfg(all(feature = "provider-local-drafters", feature = "provider-local-qwen4"))]
    fn gpu_dflash2_matches_the_cpu_drafter() {
        use super::super::cpu::dflash::DflashNet;
        use super::super::tiny::{TinyDflash, TinyDflash2, write_tiny_dflash};
        let Some(device) = test_device() else {
            return;
        };
        let model = write_qwen4(&TinyQwen4::default());
        let content = content_of(&model);
        let drafter = write_tiny_dflash(&TinyDflash {
            block_causal: true,
            window: Some(6),
            dflash2: Some(TinyDflash2::for_vocab(VOCAB)),
            ..TinyDflash::default()
        });
        let dc = content_of(&drafter);
        let ctx = 48;
        let mut cpu = Transformer::load_dequantized(&content, ctx).unwrap();
        let mut gpu = GpuTransformer::load(&content, ctx, device).unwrap();
        let mut a = DflashNet::open_dequantized(&dc, &cpu, ctx).unwrap();
        let mut b = gpu
            .load_dflash(&dc, &content, ctx, &DraftVocab::Prefix)
            .unwrap();
        let set = a.features();
        let prompt = qwen4_prompt(20);
        let feats = |cpu: &mut Transformer, tokens: &[u32], at: usize| {
            cpu.forward_ext(tokens, at, Want::None, Hidden::Layers(set), true)
                .unwrap()
                .hidden
                .unwrap()
        };
        let rows = feats(&mut cpu, &prompt, 0);
        let on_gpu = gpu
            .forward_ext(&prompt, 0, Want::None, Hidden::Layers(set), false)
            .unwrap()
            .hidden
            .unwrap();
        assert_matches_cpu(&rows, &on_gpu, LOOSE, "the gated layers' block inputs");
        let compare =
            |cpu: &Transformer, a: &DflashNet, gpu: &GpuTransformer, b: &GpuDflash, len: usize| {
                for (first, k) in [(3u32, 7usize), (11, 4), (9, 1)] {
                    let (ca, ha) = a.selector_inputs(cpu, first, len, k).unwrap();
                    let (cb, hb) = gpu.dflash_inputs(b, first, len, k).unwrap();
                    let what = format!("first {first} k {k} at {len}");
                    assert_eq!(ca.len(), k, "{what}");
                    let by_id = |r: &[(u32, f32)]| {
                        let mut r = r.to_vec();
                        r.sort_by_key(|c| c.0);
                        r
                    };
                    for (ra, rb) in ca.iter().zip(&cb) {
                        let (ra, rb) = (by_id(ra), by_id(rb));
                        assert_eq!(
                            ra.iter().map(|c| c.0).collect::<Vec<_>>(),
                            rb.iter().map(|c| c.0).collect::<Vec<_>>(),
                            "{what}"
                        );
                        let la: Vec<f32> = ra.iter().map(|c| c.1).collect();
                        let lb: Vec<f32> = rb.iter().map(|c| c.1).collect();
                        assert_matches_cpu(&la, &lb, LOOSE, &what);
                    }
                    assert_matches_cpu(&ha, &hb, LOOSE, &what);
                    let greedy = |l: &mut [f32]| Some(crate::provider::local::sampler::greedy(l));
                    assert_eq!(
                        a.draft(cpu, first, len, k, &mut greedy.clone()).unwrap(),
                        gpu.dflash_draft(b, first, len, k, &mut greedy.clone())
                            .unwrap(),
                        "{what}"
                    );
                }
            };
        a.observe(0, &rows).unwrap();
        gpu.dflash_observe(&mut b, 0, &prompt, &rows).unwrap();
        assert_eq!(b.held().1, a.held().1);
        compare(&cpu, &a, &gpu, &b, prompt.len());
        // A later call rewrites the last two positions (a rejected draft)
        // and runs past the ring's end (a position's rows do not depend on
        // the call that computes them).
        let longer = qwen4_prompt(30);
        let more = longer[18..].to_vec();
        assert_eq!(cpu.truncate_cache(0), 0);
        let rows = feats(&mut cpu, &longer, 0)[18 * a.feature_width()..].to_vec();
        a.observe(18, &rows).unwrap();
        gpu.dflash_observe(&mut b, 18, &more, &rows).unwrap();
        assert_eq!(b.held().1, a.held().1);
        compare(&cpu, &a, &gpu, &b, 18 + more.len());
    }

    /// A plain DFlash drafter on the GPU (no convolutions, no selector, the
    /// whole vocabulary ranked through the target's capped head) drafts as
    /// the CPU's does, for a block that attends both ways over a window, over
    /// the whole context, causally (`dflash.block_causal`), and with a causal
    /// sliding layer beside a bidirectional full one (`dflash.swa_causal`):
    /// from the same feature rows (a prompt, then a later call that rewrites
    /// its tail) every draft row's logits agree to float rounding and the
    /// greedy drafts are the same. The GPU trunk hands it the CPU's feature
    /// rows too.
    #[test]
    #[cfg(feature = "provider-local-drafters")]
    fn gpu_dflash_matches_the_cpu_drafter() {
        use super::super::cpu::dflash::DflashNet;
        use super::super::tiny::{TinyDflash, write_tiny_dflash};
        let Some(device) = test_device() else {
            return;
        };
        let ctx = 48;
        let model = write_spec(&TinySpec {
            context: ctx,
            ..TinySpec::muse_glimmer()
        });
        let content = content_of(&model);
        let swa = vec![
            ("dflash.swa_causal".to_string(), gguf::Value::Bool(true)),
            (
                "dflash.attention.sliding_window_pattern".to_string(),
                gguf::Value::Array(vec![gguf::Value::Bool(true), gguf::Value::Bool(false)]),
            ),
        ];
        let specs = [
            TinyDflash::default(),
            TinyDflash {
                block: 5,
                window: None,
                ..TinyDflash::default()
            },
            TinyDflash {
                block_causal: true,
                window: Some(4),
                ..TinyDflash::default()
            },
            TinyDflash {
                meta: swa,
                ..TinyDflash::default()
            },
        ];
        for spec in specs {
            let label = format!(
                "block {} window {:?} block_causal {} swa_causal {}",
                spec.block,
                spec.window,
                spec.block_causal,
                !spec.meta.is_empty()
            );
            let drafter = write_tiny_dflash(&spec);
            let dc = content_of(&drafter);
            let mut cpu = Transformer::load_dequantized(&content, ctx).unwrap();
            let mut gpu = GpuTransformer::load(&content, ctx, device).unwrap();
            let mut a = DflashNet::open_dequantized(&dc, &cpu, ctx).unwrap();
            let mut b = gpu
                .load_dflash(&dc, &content, ctx, &DraftVocab::Prefix)
                .unwrap();
            let set = a.features();
            let feats = |cpu: &mut Transformer, tokens: &[u32]| {
                cpu.forward_ext(tokens, 0, Want::None, Hidden::Layers(set), true)
                    .unwrap()
                    .hidden
                    .unwrap()
            };
            let prompt = qwen4_prompt(20);
            let rows = feats(&mut cpu, &prompt);
            let on_gpu = gpu
                .forward_ext(&prompt, 0, Want::None, Hidden::Layers(set), false)
                .unwrap()
                .hidden
                .unwrap();
            assert_matches_cpu(&rows, &on_gpu, LOOSE, &format!("{label}: feature rows"));
            let forced = [5u32, 9, 2, 7, 4, 8, 6];
            let compare = |cpu: &Transformer, a: &DflashNet, b: &GpuDflash, len: usize| {
                for (first, k) in [(3u32, 7usize), (11, 4), (9, 1)] {
                    let k = k.min(spec.block - 1);
                    let what = format!("{label}: first {first} k {k} at {len}");
                    let c = forced_chain(&forced, |pick| {
                        a.draft(cpu, first, len, k, pick).unwrap();
                    });
                    let g = forced_chain(&forced, |pick| {
                        gpu.dflash_draft(b, first, len, k, pick).unwrap();
                    });
                    assert_eq!((c.len(), g.len()), (k, k), "{what}");
                    for (i, (c, g)) in c.iter().zip(&g).enumerate() {
                        assert_matches_cpu(c, g, LOOSE, &format!("{what} row {i}"));
                    }
                    let greedy = |l: &mut [f32]| Some(crate::provider::local::sampler::greedy(l));
                    assert_eq!(
                        a.draft(cpu, first, len, k, &mut greedy.clone()).unwrap(),
                        gpu.dflash_draft(b, first, len, k, &mut greedy.clone())
                            .unwrap(),
                        "{what}"
                    );
                }
            };
            a.observe(0, &rows).unwrap();
            gpu.dflash_observe(&mut b, 0, &prompt, &rows).unwrap();
            assert_eq!(b.held().1, a.held().1, "{label}");
            compare(&cpu, &a, &b, prompt.len());
            // A later call rewrites the last two positions (a rejected
            // draft).
            let longer = qwen4_prompt(30);
            assert_eq!(cpu.truncate_cache(0), 0);
            let rows = feats(&mut cpu, &longer)[18 * a.feature_width()..].to_vec();
            a.observe(18, &rows).unwrap();
            gpu.dflash_observe(&mut b, 18, &longer[18..], &rows)
                .unwrap();
            assert_eq!(b.held().1, a.held().1, "{label}");
            compare(&cpu, &a, &b, longer.len());
        }
    }

    /// The recurrent state of the tiny Qwen4 (the n-gram history before each
    /// layer's delta-net state) exported by one engine and imported by the
    /// other continues as that engine's own state does: GPU to CPU and CPU
    /// to GPU. A state in another order is rejected.
    #[test]
    #[cfg(all(
        feature = "provider-local-distributed",
        feature = "provider-local-qwen4"
    ))]
    fn gpu_qwen4_snapshot_moves_to_the_cpu_and_back() {
        let Some(device) = test_device() else {
            return;
        };
        let model = write_qwen4(&TinyQwen4::default());
        let content = content_of(&model);
        let p = qwen4_prompt(30);
        let (head, rest) = p.split_at(20);
        let cpu_engine = || {
            let mut cpu = Transformer::load_dequantized(&content, Q4_CONTEXT).unwrap();
            cpu.forward(head, 0, Want::None).unwrap();
            cpu
        };
        let (mut cpu, mut cpu_import) = (cpu_engine(), cpu_engine());
        let mut gpu = GpuTransformer::load(&content, Q4_CONTEXT, device).unwrap();
        assert!(gpu.forward(head, 0, Want::None).unwrap().is_none());

        let from_gpu = gpu.snapshot_export(&gpu.snapshot(0).unwrap()).unwrap();
        let from_cpu = cpu.snapshot_export(&cpu.snapshot(0).unwrap()).unwrap();
        assert_eq!(
            from_gpu.len(),
            from_cpu.len(),
            "one entry per recurrent cell"
        );
        for (i, (g, c)) in from_gpu.iter().zip(&from_cpu).enumerate() {
            assert_matches_cpu(&c.conv, &g.conv, LOOSE, &format!("cell {i} conv"));
            assert_matches_cpu(&c.s, &g.s, LOOSE, &format!("cell {i} state"));
        }
        let mut swapped = from_gpu.clone();
        swapped.swap(0, 1);
        assert!(gpu.snapshot_import(swapped).is_err(), "cells out of order");

        let cpu_next = cpu.forward(rest, 20, Want::All).unwrap().unwrap();
        let gpu_next = gpu.forward(rest, 20, Want::All).unwrap().unwrap();
        assert_matches_cpu(&cpu_next, &gpu_next, LOOSE, "own states");

        // GPU state into the CPU.
        let states = cpu_import.snapshot_import(from_gpu).unwrap();
        cpu_import.restore(0, &states, 20).unwrap();
        let moved = cpu_import.forward(rest, 20, Want::All).unwrap().unwrap();
        assert_matches_cpu(&cpu_next, &moved, LOOSE, "the GPU state on the CPU");

        // CPU state into the GPU, over its own K/V rows of the prefix.
        assert_eq!(gpu.solo.truncate(20), 20);
        let snapshot = gpu.snapshot_import(from_cpu).unwrap();
        gpu.restore(0, &snapshot, 20).unwrap();
        let moved = gpu.forward(rest, 20, Want::All).unwrap().unwrap();
        assert_matches_cpu(&cpu_next, &moved, LOOSE, "the CPU state on the GPU");
    }

    /// A verification call (`Want::All` over 2 to 17 rows) leaves a record
    /// the slot rolls back from: after a call of five rows the tiny Qwen4
    /// returns to every position inside it (the delta-net states replayed,
    /// the n-gram history cut), and the continuation equals the CPU's, which
    /// rolls back the same way. A call of more rows, or one that wants the
    /// last row only, keeps no record: inside it the slot falls back to the
    /// zero state.
    #[test]
    #[cfg(feature = "provider-local-qwen4")]
    fn gpu_qwen4_rolls_back_inside_a_verification_call() {
        let Some(device) = test_device() else {
            return;
        };
        let model = write_qwen4(&TinyQwen4::default());
        let content = content_of(&model);
        let p = qwen4_prompt(40);
        let mut cpu = Transformer::load_dequantized(&content, Q4_CONTEXT).unwrap();
        let mut gpu = GpuTransformer::load(&content, Q4_CONTEXT, device).unwrap();
        assert_eq!(gpu.rollback_rows(), super::super::cpu::MAX_VERIFY_ROWS);
        for keep in [20, 21, 23, 24] {
            let c = cpu.forward(&p[..20], 0, Want::Last).unwrap();
            let g = gpu.forward(&p[..20], 0, Want::Last).unwrap();
            assert_matches_cpu(&c.unwrap(), &g.unwrap(), LOOSE, "prefix");
            // A call of five drafts' rows at 20, rolled back to `keep`.
            cpu.forward(&p[20..25], 20, Want::All).unwrap();
            gpu.forward(&p[20..25], 20, Want::All).unwrap();
            assert_eq!(cpu.truncate_cache(keep), keep, "cpu keep {keep}");
            assert_eq!(gpu.truncate_cache(keep), keep, "gpu keep {keep}");
            compare(
                &mut cpu,
                &mut gpu,
                &p[keep..keep + 6],
                keep,
                Want::All,
                &format!("rolled back to {keep}"),
            );
            assert_eq!(gpu.truncate_cache(0), 0);
            assert_eq!(cpu.truncate_cache(0), 0);
        }
        // The rolled-back run continues as the uninterrupted one does.
        let straight = GpuTransformer::load(&content, Q4_CONTEXT, device)
            .unwrap()
            .forward(&p[..30], 0, Want::All)
            .unwrap()
            .unwrap();
        gpu.forward(&p[..20], 0, Want::None).unwrap();
        gpu.forward(&[p[20], p[21], 5, 6, 7], 20, Want::All)
            .unwrap();
        assert_eq!(gpu.truncate_cache(22), 22);
        let resumed = gpu.forward(&p[22..30], 22, Want::All).unwrap().unwrap();
        let vocab = straight.len() / 30;
        assert_close_logits(
            &[resumed],
            &[straight[22 * vocab..].to_vec()],
            "resumed after a rollback",
        );
        // No record: a call of the last row only, and one of 18 rows.
        assert_eq!(gpu.truncate_cache(0), 0);
        gpu.forward(&p[..20], 0, Want::None).unwrap();
        gpu.forward(&p[20..25], 20, Want::Last).unwrap();
        assert_eq!(gpu.truncate_cache(22), 0, "no record of a Want::Last call");
        gpu.forward(&p[..18], 0, Want::All).unwrap();
        assert_eq!(gpu.truncate_cache(9), 0, "no record of 18 rows");
    }

    /// A draft step's choice: the logits in, the token out.
    #[cfg(feature = "provider-local-drafters")]
    type Pick<'a> = dyn DraftPick + 'a;

    /// The logits of every step of the draft chain `draft` runs, whose steps
    /// pick `tokens` in turn.
    #[cfg(feature = "provider-local-drafters")]
    fn forced_chain(tokens: &[u32], draft: impl FnOnce(&mut Pick<'_>)) -> Vec<Vec<f32>> {
        let mut seen = Vec::new();
        let mut next = tokens.iter().copied();
        draft(&mut |l: &mut [f32]| {
            seen.push(l.to_vec());
            next.next()
        });
        seen
    }

    /// The in-trunk head of the tiny Qwen4 on the GPU drafts as the CPU head
    /// does: the same pairs committed from the same residual rows (in chunks,
    /// so a chunk's first pair takes the previous chunk's tail), then a chain
    /// of draft steps over chosen tokens whose cache is past the head's dense
    /// bound; every step's logits agree to float rounding, with the default
    /// proposals and with a draft vocabulary list, whose steps rank the
    /// same ids (`-inf` elsewhere) on both. The GPU residual rows equal the
    /// CPU's too.
    #[test]
    #[cfg(all(feature = "provider-local-drafters", feature = "provider-local-qwen4"))]
    fn gpu_qwen4_head_matches_the_cpu_head() {
        let Some(device) = test_device() else {
            return;
        };
        let model = write_qwen4(&TinyQwen4::default());
        head_matches_the_cpu_head(&model, device, Q4_CONTEXT, 30, Hidden::Residual);
    }

    /// The Qwen 3.5 head (a plain gated-attention block after
    /// `nextn.shared_head_norm`, reading the final-norm rows) drafts on the
    /// GPU as on the CPU, as [`gpu_qwen4_head_matches_the_cpu_head`] checks:
    /// the chain hands each step's normed output to the next.
    #[test]
    #[cfg(feature = "provider-local-drafters")]
    fn gpu_qwen35_head_matches_the_cpu_head() {
        let Some(device) = test_device() else {
            return;
        };
        let model = write_qwen35(&TinyQwen35::default());
        head_matches_the_cpu_head(&model, device, 32, 24, Hidden::PostNormAll);
    }

    /// The checks of [`gpu_qwen4_head_matches_the_cpu_head`] on `model` with
    /// a context of `ctx`, `n` committed positions and the trunk rows
    /// `hidden` the head reads.
    #[cfg(feature = "provider-local-drafters")]
    fn head_matches_the_cpu_head(
        model: &TinyModel,
        device: LocalDevice,
        ctx: usize,
        n: usize,
        hidden: Hidden,
    ) {
        let content = content_of(model);
        let p = qwen4_prompt(n + 4);
        let mut cpu = Transformer::load_dequantized(&content, ctx).unwrap();
        let mut gpu = GpuTransformer::load(&content, ctx, device).unwrap();
        let rows = |f: Forward| f.hidden.unwrap();
        let residual = rows(
            cpu.forward_ext(&p[..n], 0, Want::All, hidden, true)
                .unwrap(),
        );
        let gpu_residual = rows(
            gpu.forward_ext(&p[..n], 0, Want::None, hidden, false)
                .unwrap(),
        );
        assert_matches_cpu(&residual, &gpu_residual, LOOSE, "trunk rows");
        let width = residual.len() / n;

        // One list per call: the tests that share this helper run in
        // parallel in one process.
        static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "cuca-gpu-draft-vocab-{}-{call}.txt",
            std::process::id()
        ));
        std::fs::write(&path, format!("# n_vocab={VOCAB}\n2 6 7 8 11 12\n9 14\n")).unwrap();
        for vocab in [DraftVocab::Prefix, DraftVocab::File(path.clone())] {
            let mut ch = cpu.load_head_ranking(&content, true, &vocab).unwrap();
            let mut gh = gpu.load_head(&content, &vocab).unwrap();
            for start in (0..n).step_by(7) {
                let end = (start + 7).min(n);
                let (t, h) = (&p[start..end], &residual[start * width..end * width]);
                cpu.head_observe(&mut ch, start, t, h).unwrap();
                gpu.head_observe(&mut gh, start, t, h).unwrap();
            }
            assert_eq!(gh.len(), n - 1);
            let last = &residual[(n - 1) * width..];
            let forced = &p[n + 1..n + 4];
            let c = forced_chain(forced, |pick| {
                cpu.head_draft(&ch, last, p[n], n, 3, pick).unwrap();
            });
            let g = forced_chain(forced, |pick| {
                gpu.head_draft(&gh, last, p[n], n, 3, pick).unwrap();
            });
            assert_eq!(c.len(), 3);
            assert_eq!(g.len(), 3);
            for (i, (c, g)) in c.iter().zip(&g).enumerate() {
                assert_eq!(
                    c.iter().map(|v| v.is_finite()).collect::<Vec<_>>(),
                    g.iter().map(|v| v.is_finite()).collect::<Vec<_>>(),
                    "{vocab:?} step {i}: the ranked ids"
                );
                let keep = |v: &[f32]| {
                    v.iter()
                        .copied()
                        .filter(|x| x.is_finite())
                        .collect::<Vec<_>>()
                };
                assert_matches_cpu(&keep(c), &keep(g), LOOSE, &format!("{vocab:?} step {i}"));
            }
            // A truncated head forgets the pairs past the shared prefix.
            gh.truncate(10);
            assert_eq!(gh.len(), 9);
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// The EAGLE drafter on the GPU computes the CPU drafter's proposals:
    /// observed in chunks (the last layer writes its cache rows only), a
    /// draft chain's logits match the dequantized CPU reference step by
    /// step, and a truncated drafter forgets the pairs past the prefix.
    #[test]
    #[cfg(feature = "provider-local-drafters")]
    fn gpu_eagle_matches_the_cpu_drafter() {
        use super::super::tiny::{TinyEagle, write_tiny_eagle};
        let Some(device) = test_device() else {
            return;
        };
        let (ctx, n) = (32, 20);
        let model = write_mistral4(&TinyMistral4 {
            dense_layers: 1,
            ..TinyMistral4::default()
        });
        let content = content_of(&model);
        let eagle = write_tiny_eagle(&TinyEagle::default());
        let ec = content_of(&eagle);
        let p = qwen4_prompt(n + 4);
        let mut cpu = Transformer::load_dequantized(&content, ctx).unwrap();
        let gpu = GpuTransformer::load(&content, ctx, device).unwrap();
        let rows = cpu
            .forward_ext(&p[..n], 0, Want::All, Hidden::PostNormAll, true)
            .unwrap()
            .hidden
            .unwrap();
        let mut ch = cpu.load_eagle_with(&ec, true).unwrap();
        let mut gh = gpu.load_eagle(&ec).unwrap();
        let d = rows.len() / n;
        for start in (0..n).step_by(7) {
            let end = (start + 7).min(n);
            let (t, h) = (&p[start..end], &rows[start * d..end * d]);
            cpu.eagle_observe(&mut ch, start, t, h).unwrap();
            gpu.eagle_observe(&mut gh, start, t, h).unwrap();
        }
        assert_eq!(gh.len(), n - 1);
        let last = &rows[(n - 1) * d..];
        let forced = &p[n + 1..n + 4];
        let c = forced_chain(forced, |pick| {
            cpu.eagle_draft(&ch, last, p[n], n, 3, pick).unwrap();
        });
        let g = forced_chain(forced, |pick| {
            gpu.eagle_draft(&gh, last, p[n], n, 3, pick).unwrap();
        });
        assert_eq!((c.len(), g.len()), (3, 3));
        for (i, (c, g)) in c.iter().zip(&g).enumerate() {
            assert_matches_cpu(c, g, LOOSE, &format!("EAGLE step {i}"));
        }
        gh.truncate(10);
        assert_eq!(gh.len(), 9);
    }

    fn tiny_qwen35moe() -> TinyQwen35 {
        TinyQwen35 {
            moe: Some(TinyMoe {
                n_expert: 8,
                n_used: 2,
                ff: 64,
                shared_ff: 32,
            }),
            ..TinyQwen35::default()
        }
    }

    /// A hybrid model (delta-net + gated attention, with a shared-expert MoE
    /// FFN for `qwen35moe`): the GPU engine reproduces the CPU engine
    /// through prefill, decode, chunked prefill and the rule of `rewind` (the
    /// slot's live state is kept, any length inside the cache falls back to
    /// the zero state), and a snapshot restored into the slot continues as
    /// the uninterrupted run did.
    fn check_hybrid_model(model: &TinyModel, device: LocalDevice, label: &str) {
        let n = PROMPT.len();
        let (mut cpu, mut gpu) = load_both(model, device);
        assert!(gpu.is_hybrid() && cpu.is_hybrid(), "{label}");
        compare(&mut cpu, &mut gpu, &PROMPT, 0, Want::Last, label);
        compare(&mut cpu, &mut gpu, &[7], n, Want::Last, label);
        compare(&mut cpu, &mut gpu, &[9, 2], n + 1, Want::All, label);

        // Chunked prefill, with a snapshot of the state after the first
        // chunks (handles to the slot's immutable state tensors).
        let (mut cpu, mut gpu) = load_both(model, device);
        for (start, chunk) in [(0, &PROMPT[..3]), (3, &PROMPT[3..6])] {
            assert!(gpu.forward(chunk, start, Want::None).unwrap().is_none());
            cpu.forward(chunk, start, Want::None).unwrap();
        }
        let snapshot = gpu.snapshot(0).unwrap();
        assert!(snapshot.bytes() > 0, "{label}: the snapshot holds state");
        assert!(gpu.snapshot(1).is_none(), "{label}: one slot");
        let continued = gpu.forward(&PROMPT[6..], 6, Want::Last).unwrap().unwrap();
        let reference = cpu.forward(&PROMPT[6..], 6, Want::Last).unwrap().unwrap();
        assert_matches_cpu(&reference, &continued, LOOSE, &format!("{label} chunked"));
        assert_eq!(gpu.cache_len(), n);

        // The K/V blocks go back to position 6 (nothing there is named) and
        // the snapshot becomes the slot's state: the continuation is the
        // uninterrupted run's.
        assert_eq!(gpu.solo.truncate(6), 6, "{label}");
        gpu.restore(0, &snapshot, 6).unwrap();
        assert!(
            gpu.restore(1, &snapshot, 6).is_err(),
            "{label}: slot out of range"
        );
        let again = gpu.forward(&PROMPT[6..], 6, Want::Last).unwrap().unwrap();
        assert_close_logits(&[again], &[continued], &format!("{label} restored"));
        assert_eq!(gpu.cache_len(), n);
        assert!(
            gpu.forward(&PROMPT[8..], 8, Want::Last).is_err(),
            "{label}: gap after the restored run"
        );

        // The end of the cache is retained as is; any length inside it has
        // no state (the GPU keeps no checkpoint, and the last call was no
        // verification, so it left no verify record), so both engines fall
        // back to the zero state.
        assert_eq!(gpu.truncate_cache(99), cpu.truncate_cache(99), "{label}");
        assert_eq!(gpu.cache_len(), n, "{label}: the end of the cache");
        assert_eq!(gpu.truncate_cache(9), cpu.truncate_cache(9), "{label}");
        assert_eq!(gpu.cache_len(), 0, "{label}: no state at 9");
        compare(
            &mut cpu,
            &mut gpu,
            &PROMPT,
            0,
            Want::Last,
            &format!("{label} from the zero state"),
        );
        assert_eq!(gpu.truncate_cache(0), 0);
    }

    /// One sequence's rows of a step of [`check_batched`].
    #[derive(Clone, Copy)]
    struct Step {
        seq: usize,
        n: usize,
        want: Want,
        hidden: Hidden,
    }

    fn step(seq: usize, n: usize, want: Want, hidden: Hidden) -> Step {
        Step {
            seq,
            n,
            want,
            hidden,
        }
    }

    /// `len` tokens of test sequence `seq`: different streams per sequence.
    fn stream(seq: usize, len: usize) -> Vec<u32> {
        (0..len)
            .map(|i| ((i * 7 + seq * 5 + 1) % VOCAB) as u32)
            .collect()
    }

    /// The logits and hidden rows of two runs of one sequence's call agree to
    /// `tol` of their scale (and are present in both or neither). Batched and
    /// solo steps run different matmul shapes (and, in a mixture of experts,
    /// group different rows per expert), so they agree up to float rounding
    /// of the vector's scale.
    fn assert_forward_within(got: &Forward, want: &Forward, tol: f32, what: &str) {
        for (name, g, w) in [
            ("logits", &got.logits, &want.logits),
            ("hidden", &got.hidden, &want.hidden),
        ] {
            match (g, w) {
                (Some(g), Some(w)) => assert_rows_within(g, w, tol, &format!("{what} {name}")),
                (None, None) => {}
                _ => panic!("{what}: {name} is present in only one of the runs"),
            }
        }
    }

    /// Three sequences run as batched steps (prefill together, decode
    /// together, one absent from a step, one prefilling a chunk next to
    /// decoding ones, `Want::All` and every-position hidden rows) equal each
    /// sequence run alone through the solo API of another GPU load. A hybrid
    /// model also forks sequence 1 from a snapshot of its state in a spare
    /// slot and the fork's continuation equals the original's.
    fn check_batched(model: &TinyModel, device: LocalDevice, label: &str) {
        const CTX: usize = 32;
        let content = content_of(model);
        // Three sequences and a spare state slot for the fork.
        let sizing = Sizing {
            max_sequences: 4,
            kv_tokens: 2 * CTX,
            max_rows: 16,
        };
        let mut batched = GpuTransformer::load_placed(
            &content,
            CTX,
            device,
            &[],
            &ExpertPlacement::Resident,
            &sizing,
            &EngramCache::default(),
        )
        .unwrap();
        let mut solo = GpuTransformer::load(&content, CTX, device).unwrap();
        let hybrid = batched.is_hybrid();
        assert_eq!(solo.is_hybrid(), hybrid, "{label}");

        let (last, all, none) = (Want::Last, Want::All, Want::None);
        let (plain, post, post_all) = (Hidden::None, Hidden::PostNorm, Hidden::PostNormAll);
        // 14, 17 and 10 tokens per sequence in total.
        let steps = [
            vec![
                step(0, 5, last, plain),
                step(1, 9, last, post),
                step(2, 3, last, plain),
            ],
            vec![
                step(0, 1, last, post),
                step(1, 1, last, plain),
                step(2, 1, last, post),
            ],
            vec![
                step(0, 1, last, plain),
                step(1, 1, last, plain),
                step(2, 1, last, plain),
            ],
            // Sequence 0 sits this step out.
            vec![step(1, 1, last, plain), step(2, 1, last, plain)],
            // Sequence 0 prefills a chunk next to two decoding ones.
            vec![
                step(0, 4, last, plain),
                step(1, 1, last, post),
                step(2, 1, last, plain),
            ],
            // Hidden rows only, every logits row, one logits row.
            vec![
                step(0, 2, none, post_all),
                step(1, 3, all, post),
                step(2, 1, last, plain),
            ],
            vec![
                step(0, 1, last, plain),
                step(1, 1, last, plain),
                step(2, 2, last, post_all),
            ],
        ];
        let tokens: Vec<Vec<u32>> = (0..3).map(|s| stream(s, 20)).collect();

        let mut pools = KvPools::new(batched.kv_layout());
        let mut seqs: Vec<SeqBlocks> = (0..3).map(|_| pools.seq()).collect();
        let mut at = [0usize; 3];
        let mut got: Vec<Vec<Forward>> = (0..3).map(|_| Vec::new()).collect();
        let mut snapshot = None;
        for (si, rows_of_step) in steps.iter().enumerate() {
            for st in rows_of_step {
                pools.reserve(&mut seqs[st.seq], at[st.seq] + st.n).unwrap();
            }
            let rows: Vec<SeqRows<'_>> = rows_of_step
                .iter()
                .map(|st| SeqRows {
                    history: &tokens[st.seq][..at[st.seq]],
                    tokens: &tokens[st.seq][at[st.seq]..at[st.seq] + st.n],
                    start_pos: at[st.seq],
                    tables: &seqs[st.seq].tables,
                    state: StateSlot(st.seq),
                    want: st.want,
                    hidden: st.hidden,
                    greedy: false,
                })
                .collect();
            let outs = batched
                .forward_batch(&Batch { rows, exact: false })
                .unwrap();
            assert_eq!(outs.len(), rows_of_step.len(), "{label} step {si}");
            for (st, out) in rows_of_step.iter().zip(outs) {
                got[st.seq].push(out);
                at[st.seq] += st.n;
            }
            if si == 2 {
                // Sequence 1 sits at position 11.
                snapshot = batched.snapshot(1);
            }
        }
        assert_eq!(at, [14, 17, 10], "{label}");
        assert_eq!(
            snapshot.is_some(),
            hybrid,
            "{label}: a snapshot of a hybrid"
        );

        // Each sequence alone.
        for s in 0..3 {
            assert_eq!(solo.truncate_cache(0), 0, "{label}");
            let (mut pos, mut k) = (0, 0);
            for st in steps.iter().flatten().filter(|st| st.seq == s) {
                let alone = solo
                    .forward_ext(&tokens[s][pos..pos + st.n], pos, st.want, st.hidden, false)
                    .unwrap();
                assert_forward_within(
                    &got[s][k],
                    &alone,
                    1e-3,
                    &format!("{label} seq {s} call {k}"),
                );
                pos += st.n;
                k += 1;
            }
        }

        let bad = |slot: usize, start_pos: usize, tables: &'static [Vec<u32>]| SeqRows {
            history: &[],
            tokens: &[1],
            start_pos,
            tables,
            state: StateSlot(slot),
            want: Want::Last,
            hidden: Hidden::None,
            greedy: false,
        };
        assert!(
            batched
                .forward_batch(&Batch {
                    rows: Vec::new(),
                    exact: false
                })
                .is_err(),
            "{label}: empty batch"
        );
        // A table without blocks fails the step (and empties its slot).
        let failed = batched.forward_batch(&Batch {
            rows: vec![bad(3, 0, &[])],
            exact: false,
        });
        assert!(failed.is_err(), "{label}: no block table");

        if !hybrid {
            assert!(batched.snapshot(0).is_none(), "{label}");
            assert_eq!(batched.rewind(0, 7), 7, "{label}: K/V only");
            return;
        }
        let snapshot = snapshot.unwrap();
        assert!(snapshot.bytes() > 0, "{label}");
        // Slot 3 continues sequence 1 from the snapshot of its state at
        // position 11, over sequence 1's blocks (the rows from position 11
        // are written again with the same values).
        let mut pos = 11;
        batched.restore(3, &snapshot, pos).unwrap();
        for (k, st) in (3..).zip(steps[3..].iter().flatten().filter(|st| st.seq == 1)) {
            let rows = vec![SeqRows {
                history: &tokens[1][..pos],
                tokens: &tokens[1][pos..pos + st.n],
                start_pos: pos,
                tables: &seqs[1].tables,
                state: StateSlot(3),
                want: st.want,
                hidden: st.hidden,
                greedy: false,
            }];
            let mut outs = batched
                .forward_batch(&Batch { rows, exact: false })
                .unwrap();
            assert_forward_within(
                &outs.swap_remove(0),
                &got[1][k],
                1e-3,
                &format!("{label} fork {k}"),
            );
            pos += st.n;
        }
        assert_eq!(pos, 17, "{label}");

        // The rule of `rewind`: the end is retained, anything inside the
        // cache falls back to the zero state, a missing slot has none.
        assert_eq!(batched.rewind(3, 99), 17, "{label}");
        assert_eq!(batched.rewind(3, 5), 0, "{label}");
        assert_eq!(batched.rewind(3, 99), 0, "{label}: reset");
        assert_eq!(batched.rewind(9, 4), 0, "{label}: no such slot");
        assert!(batched.restore(9, &snapshot, 4).is_err(), "{label}");
        assert_eq!(batched.rewind(1, 99), 17, "{label}: slot 1 untouched");

        // A failed step resets the slot it names.
        batched.restore(3, &snapshot, 11).unwrap();
        assert!(
            batched
                .forward_batch(&Batch {
                    rows: vec![bad(3, 11, &[])],
                    exact: false,
                })
                .is_err(),
            "{label}"
        );
        assert_eq!(batched.rewind(3, 99), 0, "{label}: emptied by the failure");

        // The same slot twice in a step and a start other than the slot's
        // position are rejected before anything runs.
        let twice = Batch {
            rows: vec![
                SeqRows {
                    history: &[],
                    tokens: &tokens[1][17..18],
                    start_pos: 17,
                    tables: &seqs[1].tables,
                    state: StateSlot(1),
                    want: Want::Last,
                    hidden: Hidden::None,
                    greedy: false,
                },
                SeqRows {
                    history: &[],
                    tokens: &tokens[1][17..18],
                    start_pos: 17,
                    tables: &seqs[1].tables,
                    state: StateSlot(1),
                    want: Want::Last,
                    hidden: Hidden::None,
                    greedy: false,
                },
            ],
            exact: false,
        };
        assert!(
            batched.forward_batch(&twice).is_err(),
            "{label}: slot twice"
        );
        let off = Batch {
            rows: vec![SeqRows {
                history: &[],
                tokens: &tokens[0][..1],
                start_pos: 3,
                tables: &seqs[0].tables,
                state: StateSlot(0),
                want: Want::Last,
                hidden: Hidden::None,
                greedy: false,
            }],
            exact: false,
        };
        assert!(batched.forward_batch(&off).is_err(), "{label}: wrong start");
        assert_eq!(batched.rewind(0, 99), 14, "{label}: slot 0 untouched");
    }

    #[test]
    fn gpu_batched_matches_gpu_solo_on_every_architecture() {
        let Some(device) = test_device() else {
            return;
        };
        check_batched(
            &write_tiny_model_with(TinyOptions::default()),
            device,
            "gemma4",
        );
        check_batched(
            &write_gemma4_moe(&TinyGemma4Moe::default()),
            device,
            "gemma4 moe",
        );
        for spec in TinySpec::all() {
            check_batched(&write_spec(&spec), device, spec.arch);
        }
        for (label, spec) in [("qwen35", tiny_qwen35()), ("qwen35moe", tiny_qwen35moe())] {
            check_batched(&write_qwen35(&spec), device, label);
        }
        #[cfg(feature = "provider-local-qwen4")]
        for (label, spec) in qwen4_variants() {
            check_batched(&write_qwen4(&spec), device, label);
        }
        for (label, spec) in mistral4_variants() {
            check_batched(&write_mistral4(&spec), device, label);
        }
    }

    /// The prefix of a prompt as one engine ships it ([`prefill_and_export`]).
    #[cfg(feature = "provider-local-distributed")]
    struct Shipped {
        /// `(from, to, entries)` of every chunk of the prefix.
        chunks: Vec<(usize, usize, Vec<PoolRows>)>,
        /// The recurrent state at the end of the prefix (hybrid models).
        snapshot: Option<Vec<DeltaRows>>,
        /// The logits of the row after the prefix, from this engine's own
        /// prefill.
        next: Vec<f32>,
    }

    /// Run `ids[from..to]` as the rows of the one sequence `seq` of `m`
    /// (state slot 0), releasing the blocks that left the windows: the last
    /// row's logits with `want`.
    #[cfg(feature = "provider-local-distributed")]
    fn run_rows(
        m: &mut Model,
        pools: &mut KvPools,
        seq: &mut SeqBlocks,
        ids: &[u32],
        (from, to): (usize, usize),
        want: Want,
    ) -> Option<Vec<f32>> {
        pools.reserve(seq, to).unwrap();
        let rows = vec![SeqRows {
            history: &ids[..from],
            tokens: &ids[from..to],
            start_pos: from,
            tables: &seq.tables,
            state: StateSlot(0),
            want,
            hidden: Hidden::None,
            greedy: false,
        }];
        let logits = m
            .forward_batch(&Batch { rows, exact: false })
            .unwrap()
            .swap_remove(0)
            .logits;
        seq.len = to;
        pools.release_window(seq, to, None);
        logits
    }

    /// Prefill `ids[..end]` on `m` in chunks of `unit` positions, read the
    /// rows of every chunk out of its pools (and, of a hybrid model, the
    /// recurrent state), then run the rest of the prompt for the logits of
    /// the row after the prefix.
    #[cfg(feature = "provider-local-distributed")]
    fn prefill_and_export(m: &mut Model, ids: &[u32], end: usize, unit: usize) -> Shipped {
        let mut pools = KvPools::new(m.kv_layout());
        let mut seq = pools.seq();
        for from in (0..end).step_by(unit) {
            run_rows(
                m,
                &mut pools,
                &mut seq,
                ids,
                (from, from + unit),
                Want::None,
            );
        }
        let layout = m.kv_layout().clone();
        let chunks: Vec<_> = (0..end)
            .step_by(unit)
            .map(|from| {
                let rows = m.export_rows(&seq.tables, from, from + unit, end).unwrap();
                assert_eq!(
                    rows.len(),
                    entries(&layout).count(),
                    "one entry per K/V-owning layer"
                );
                (from, from + unit, rows)
            })
            .collect();
        assert!(
            chunks.iter().flat_map(|c| &c.2).any(|r| !r.k.is_empty()),
            "the prefix carries rows"
        );
        let snapshot = m
            .snapshot(StateSlot(0))
            .map(|s| m.snapshot_export(&s).unwrap());
        assert_eq!(snapshot.is_some(), m.is_hybrid());
        let next = run_rows(m, &mut pools, &mut seq, ids, (end, ids.len()), Want::Last).unwrap();
        Shipped {
            chunks,
            snapshot,
            next,
        }
    }

    /// File the shipped prefix in fresh pools of `m`, as the engine's import
    /// does (blocks for `ids[..end]` from the store, the rows of every chunk
    /// written, the recurrent state restored), then run the rest of the
    /// prompt: the logits of the row after the prefix.
    #[cfg(feature = "provider-local-distributed")]
    fn import_and_run(
        m: &mut Model,
        ids: &[u32],
        end: usize,
        shipped: &Shipped,
        what: &str,
    ) -> Vec<f32> {
        let mut pools = KvPools::new(m.kv_layout());
        let mut seq = pools.adopt(ids, 0, end).unwrap();
        // Rows of the wrong size are rejected.
        let bad = shipped.chunks.iter().find_map(|(from, to, rows)| {
            let at = rows.iter().position(|r| !r.k.is_empty())?;
            let mut bad = rows.clone();
            bad[at].k.push(0.0);
            Some((*from, *to, bad))
        });
        if let Some((from, to, bad)) = bad {
            assert!(
                m.import_rows(&seq.tables, from, to, end, &bad).is_err(),
                "{what}: rows of the wrong size are rejected"
            );
        }
        for (from, to, rows) in &shipped.chunks {
            m.import_rows(&seq.tables, *from, *to, end, rows).unwrap();
        }
        seq.len = end;
        if let Some(rows) = &shipped.snapshot {
            let snapshot = m.snapshot_import(rows.clone()).unwrap();
            m.restore(StateSlot(0), Some(&snapshot), end).unwrap();
            // The state reads back as it was shipped.
            let back = m.snapshot(StateSlot(0)).unwrap();
            assert_eq!(&m.snapshot_export(&back).unwrap(), rows, "{what}: snapshot");
            let mut bad = rows.clone();
            bad[0].s.pop();
            assert!(
                m.snapshot_import(bad).is_err(),
                "{what}: a state of the wrong size is rejected"
            );
            assert!(
                m.snapshot_import(Vec::new()).is_err(),
                "{what}: too few layers are rejected"
            );
        }
        run_rows(m, &mut pools, &mut seq, ids, (end, ids.len()), Want::Last).unwrap()
    }

    /// The rows of the prefix of `ids` that one engine prefilled, imported
    /// into another's pools, give the logits of a local prefill: CPU rows
    /// into the GPU engine, GPU rows into the CPU engine, and both ways with
    /// the model split over the CPU and the GPU at its legal cuts.
    #[cfg(feature = "provider-local-distributed")]
    fn check_transfer(
        model: &TinyModel,
        device: LocalDevice,
        label: &str,
        ctx: usize,
        ids: &[u32],
    ) {
        let content = content_of(model);
        let hp = read_hparams(&content).unwrap();
        let cpu = || {
            Model::Cpu(super::super::cpu::without_qdq(|| {
                Transformer::load_dequantized(&content, ctx).unwrap()
            }))
        };
        let gpu = || without_qdq(|| GpuTransformer::load(&content, ctx, device)).map(Model::Gpu);
        let split = |first: usize| {
            Model::Split(super::super::cpu::without_qdq(|| {
                without_qdq(|| {
                    SplitModel::load_with(
                        &content,
                        ctx,
                        device,
                        &ExpertPlacement::Resident,
                        &Sizing::single(ctx),
                        first,
                        true,
                        &EngramCache::default(),
                    )
                    .unwrap()
                })
            }))
        };
        let mut gpu_src = gpu().unwrap();
        let mut cpu_src = cpu();
        let layout = cpu_src.kv_layout().clone();
        assert_eq!(
            gpu_src.kv_layout().groups,
            layout.groups,
            "{label}: both engines group the pools alike"
        );
        let unit = BLOCK_SIZE * layout.step();
        let end = (ids.len() - 1) / unit * unit;
        assert!(end >= unit, "{label}: a prefix to ship");

        let from_cpu = prefill_and_export(&mut cpu_src, ids, end, unit);
        let from_gpu = prefill_and_export(&mut gpu_src, ids, end, unit);
        drop((cpu_src, gpu_src));
        let got = import_and_run(&mut gpu().unwrap(), ids, end, &from_cpu, label);
        assert_rows_within(
            &got,
            &from_gpu.next,
            1e-3,
            &format!("{label}: CPU rows on the GPU"),
        );
        let got = import_and_run(&mut cpu(), ids, end, &from_gpu, label);
        assert_rows_within(
            &got,
            &from_cpu.next,
            1e-3,
            &format!("{label}: GPU rows on the CPU"),
        );

        // A split model keeps some layers' pools on each device (and the
        // mirror pools of the CPU layers the GPU layers read): every legal
        // cut of the Gemma 4 model (whose shared K/V layers cross it), the
        // middle one of the others.
        let inner: Vec<usize> = super::super::split::legal_gpu_layers(&hp)
            .into_iter()
            .filter(|&g| 0 < g && g < hp.n_layer)
            .collect();
        let cuts: Vec<usize> = if label.starts_with("gemma4") {
            inner
        } else {
            inner.get(inner.len() / 2).copied().into_iter().collect()
        };
        for gpu_layers in cuts {
            let first = hp.n_layer - gpu_layers;
            let at = format!("{label}, {gpu_layers} of {} layers on the GPU", hp.n_layer);
            let mut split_src = split(first);
            let from_split = prefill_and_export(&mut split_src, ids, end, unit);
            drop(split_src);
            let got = import_and_run(&mut split(first), ids, end, &from_cpu, &at);
            assert_rows_within(
                &got,
                &from_split.next,
                1e-3,
                &format!("{at}: CPU rows on the split model"),
            );
            let got = import_and_run(&mut cpu(), ids, end, &from_split, &at);
            assert_rows_within(
                &got,
                &from_cpu.next,
                1e-3,
                &format!("{at}: split rows on the CPU"),
            );
        }
    }

    /// K/V rows and recurrent state exported from one engine import into
    /// the pools of another: the dense, windowed, MoE, Gemma 4, delta-net,
    /// latent-attention and hyper-connection models (window, compressed and
    /// latent pools), CPU to GPU and back, each against its engine's own
    /// prefill of the same prompt.
    #[test]
    #[cfg(feature = "provider-local-distributed")]
    fn gpu_exported_rows_import_on_the_cpu_and_back() {
        let Some(device) = test_device() else {
            return;
        };
        // The tiny models run 32 positions unless the file says more.
        let context = |n: usize| ("context_length".to_string(), gguf::Value::U32(n as u32));
        let long = stream(3, 100);
        for spec in TinySpec::all() {
            let label = spec.arch;
            let wide = TinySpec {
                context: 160,
                ..spec
            };
            check_transfer(&write_spec(&wide), device, label, 160, &long);
        }
        check_transfer(
            &write_tiny_model_with(TinyOptions::default()),
            device,
            "gemma4",
            32,
            &stream(3, 30),
        );
        for (label, spec) in [("qwen35", tiny_qwen35()), ("qwen35moe", tiny_qwen35moe())] {
            let wide = TinyQwen35 {
                meta: vec![context(160)],
                ..spec
            };
            check_transfer(&write_qwen35(&wide), device, label, 160, &long);
        }
        let latent = TinyMistral4 {
            meta: vec![context(160)],
            ..TinyMistral4::default()
        };
        check_transfer(&write_mistral4(&latent), device, "mistral4", 160, &long);
        #[cfg(feature = "provider-local-deepseek41")]
        for (label, spec) in hyper_variants() {
            check_transfer(
                &write_deepseek41(&spec),
                device,
                label,
                HYPER_CTX,
                &hyper_prompt(90),
            );
        }

        // Tensor parallelism has no K/V transfer.
        if let Some(devices) = two_test_devices() {
            // An FFN width that splits into multiples of 32 per shard.
            let llama = TinySpec::llama();
            let model = write_spec(&TinySpec {
                ff: llama.ff.div_ceil(64) * 64,
                ..llama
            });
            let mut sharded = GpuTransformer::load_placed(
                &content_of(&model),
                32,
                devices[0],
                &devices[1..2],
                &ExpertPlacement::Resident,
                &Sizing::single(32),
                &EngramCache::default(),
            )
            .unwrap();
            assert!(!sharded.transfers_kv());
            let tables = vec![vec![0u32]; sharded.kv_layout().groups.len()];
            let e = sharded.export_rows(&tables, 0, 16, 16).unwrap_err();
            assert!(e.to_string().contains("tensor parallelism"), "{e}");
            let e = sharded.import_rows(&tables, 0, 16, 16, &[]).unwrap_err();
            assert!(e.to_string().contains("tensor parallelism"), "{e}");
        }
    }

    /// A `qwen4exp` model on a GPU refuses what only the CPU engine serves
    /// with [`CucaError::Config`]: `kv_export` at open and a layer stage at
    /// load, and its engine takes no imported K/V (a decode node never
    /// pulls rows its pools cannot hold), while the CPU engine of the same
    /// file does.
    #[test]
    #[cfg(all(
        feature = "provider-local-qwen4",
        feature = "provider-local-distributed"
    ))]
    fn gpu_qwen4_refuses_stages_and_kv_transfer() {
        use crate::provider::local::engine::{Engine, testing};
        use crate::provider::local::{KvExportConfig, LocalModelConfig};
        let Some(device) = test_device() else {
            return;
        };
        let model = write_qwen4(&TinyQwen4::default());
        let config = LocalModelConfig {
            context_length: Some(Q4_CONTEXT),
            device,
            kv_export: Some(KvExportConfig::default()),
            ..LocalModelConfig::default()
        };
        match Engine::open(&model.path, None, Arc::default(), &config, None) {
            Err(CucaError::Config(m)) => assert!(
                m.contains("K/V transfer of `qwen4exp` is available on the CPU only"),
                "{m}"
            ),
            Err(e) => panic!("kv_export: not a configuration error: {e}"),
            Ok(_) => panic!("kv_export: opened on {device:?}"),
        }

        let content = content_of(&model);
        let sizing = Sizing::single(Q4_CONTEXT);
        let stage = Model::load_stage(
            &content,
            Q4_CONTEXT,
            device,
            &ExpertPlacement::Resident,
            &sizing,
            &EngramCache::default(),
            LayerRange { first: 0, end: 1 },
        );
        match stage {
            Err(CucaError::Config(m)) => {
                assert!(
                    m.contains("layer stages of `qwen4exp` run on the CPU"),
                    "{m}"
                )
            }
            Err(e) => panic!("stage: not a configuration error: {e}"),
            Ok(_) => panic!("stage: loaded on {device:?}"),
        }

        let engine =
            |model: Model| testing::engine_over(model, Q4_CONTEXT, 0.0, None, sizing, Q4_CONTEXT);
        let gpu = GpuTransformer::load(&content, Q4_CONTEXT, device).unwrap();
        assert!(!gpu.transfers_kv());
        assert!(!engine(Model::Gpu(gpu)).imports_kv());
        let cpu = Transformer::load_dequantized(&content, Q4_CONTEXT).unwrap();
        assert!(engine(Model::Cpu(cpu)).imports_kv());
    }

    /// The launch-info trim fires on the [`LAUNCH_INFO_PASSES`]th pass and
    /// every one after, and on no other.
    #[test]
    fn launch_info_trims_every_launch_info_passes() {
        let mut passes = 0;
        let fired: Vec<u32> = (1..=3 * LAUNCH_INFO_PASSES)
            .filter(|_| count_pass(&mut passes))
            .collect();
        assert_eq!(
            fired,
            vec![
                LAUNCH_INFO_PASSES,
                2 * LAUNCH_INFO_PASSES,
                3 * LAUNCH_INFO_PASSES
            ]
        );
        assert_eq!(passes, 0);
    }

    /// On a device whose runtime caches launch info among the tensors (HIP,
    /// CUDA), more than [`LAUNCH_INFO_PASSES`] passes of distinct prompt
    /// lengths, so trims in between, give the logits of a fresh load.
    #[test]
    fn launch_info_trims_leave_the_logits_unchanged() {
        let Some(device) = test_device() else {
            return;
        };
        if !matches!(device, LocalDevice::Rocm(_) | LocalDevice::Cuda(_)) {
            println!("SKIP: {device:?} keeps no launch info among the tensors");
            return;
        }
        let model = write_spec(&TinySpec {
            context: 64,
            ..TinySpec::llama()
        });
        let content = content_of(&model);
        let ids = stream(0, 64);
        let lengths = 1..=LAUNCH_INFO_PASSES as usize + 8;
        let mut gpu = GpuTransformer::load(&content, 64, device).unwrap();
        assert_eq!(gpu.launch_info.devices.len(), 1, "the device is trimmed");
        let trimmed: Vec<Vec<f32>> = lengths
            .clone()
            .map(|n| {
                gpu.truncate_cache(0);
                gpu.forward(&ids[..n], 0, Want::Last).unwrap().unwrap()
            })
            .collect();
        drop(gpu);
        for (n, got) in lengths.zip(&trimmed).skip(LAUNCH_INFO_PASSES as usize - 2) {
            let fresh = GpuTransformer::load(&content, 64, device)
                .unwrap()
                .forward(&ids[..n], 0, Want::Last)
                .unwrap()
                .unwrap();
            assert_eq!(got, &fresh, "{n} tokens");
        }
    }

    /// Device bytes of one expert summed over the MoE layers of `model`, as
    /// the loader counts them.
    fn expert_device_bytes(model: &TinyModel) -> usize {
        let content = content_of(model);
        let hp = read_hparams(&content).unwrap();
        let layers = tier_layout(&content, &hp, hp.moe.unwrap(), LayerRange::whole(&hp)).unwrap();
        layers.iter().map(|l| l.stored_bytes).sum()
    }

    fn load_placed_gpu(
        model: &TinyModel,
        device: LocalDevice,
        experts: &ExpertPlacement,
    ) -> Result<GpuTransformer, CucaError> {
        let content = content_of(model);
        GpuTransformer::load_placed(
            &content,
            32,
            device,
            &[],
            experts,
            &Sizing::single(32),
            &EngramCache::default(),
        )
    }

    /// A 24-token prompt in chunks of 16 then 8 greedy steps: the logits of
    /// every call.
    fn greedy_run(m: &mut GpuTransformer) -> Vec<Vec<f32>> {
        let prompt: Vec<u32> = (0..24u32).map(|i| (i * 5 + 3) % VOCAB as u32).collect();
        let mut out: Vec<Vec<f32>> = Vec::new();
        let mut at = 0;
        for chunk in prompt.chunks(16) {
            out.push(m.forward(chunk, at, Want::Last).unwrap().unwrap());
            at += chunk.len();
        }
        for _ in 0..8 {
            let last = out.last().unwrap();
            let next = (0..last.len())
                .max_by(|&a, &b| last[a].total_cmp(&last[b]))
                .unwrap() as u32;
            out.push(m.forward(&[next], at, Want::Last).unwrap().unwrap());
            at += 1;
        }
        out
    }

    /// Logits of two runs that differ only in where the experts live: the
    /// resident run never reads the router output back, a tiered run does
    /// at every layer, which splits burn's fused elementwise kernels at
    /// different places, so they agree to float rounding (tiered placements
    /// among themselves agree bit for bit). The bound is `3e-4` relative to
    /// `1 + |logit|`: the tiny hybrid MoE model has one sensitive step (the
    /// second of the greedy run) where the order of float accumulation, not
    /// the routing, moves the logits by far more than at the other steps.
    fn assert_close_logits(got: &[Vec<f32>], want: &[Vec<f32>], what: &str) {
        assert_close_logits_within(got, want, 3e-4, what);
    }

    /// [`assert_close_logits`] to the relative bound `tol` (of `1 + |logit|`).
    fn assert_close_logits_within(got: &[Vec<f32>], want: &[Vec<f32>], tol: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (step, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(g.len(), w.len(), "{what}");
            for (i, (a, b)) in g.iter().zip(w).enumerate() {
                assert!(
                    (a - b).abs() <= tol * (1.0 + b.abs()),
                    "{what}: step {step} logit {i}: {a} vs {b}"
                );
            }
            let top = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|p| p.0)
            };
            assert_eq!(top(g), top(w), "{what}: step {step} argmax");
        }
    }

    /// Placement only decides speed: with the smallest device budget (two of
    /// eight experts per layer, so nearly every routing evicts), with and
    /// without a RAM tier, and warm-started from the heat of a run, the
    /// logits equal the resident GPU load's to float rounding, for every MoE
    /// architecture (same kernels, same packed words; the kernels' results
    /// do not depend on how a pass groups its experts). All loads share one
    /// process, so burn's autotune picks are shared.
    #[test]
    fn gpu_tiered_experts_match_gpu_resident() {
        let Some(device) = test_device() else {
            return;
        };
        let qwen35moe = write_qwen35(&tiny_qwen35moe());
        #[cfg(feature = "provider-local-deepseek41")]
        let hyper = hyper_variants()
            .into_iter()
            .map(|(label, spec)| (label, write_deepseek41(&spec)));
        #[cfg(not(feature = "provider-local-deepseek41"))]
        let hyper = std::iter::empty();
        let models: Vec<(&str, TinyModel)> = [TinySpec::qwen3moe(), TinySpec::olmoe()]
            .into_iter()
            .map(|spec| {
                let arch = spec.arch;
                let model = write_spec(&TinySpec {
                    moe: Some((8, 2)),
                    n_layer: 4,
                    ..spec
                });
                (arch, model)
            })
            .chain(hyper)
            .chain([
                ("qwen35moe", qwen35moe),
                (
                    "mistral4",
                    write_mistral4(&TinyMistral4 {
                        layers: 4,
                        ..TinyMistral4::default()
                    }),
                ),
                (
                    "mistral4 dense first layer",
                    write_mistral4(&TinyMistral4 {
                        layers: 4,
                        dense_layers: 1,
                        ..TinyMistral4::default()
                    }),
                ),
                ("gemma4 moe", write_gemma4_moe(&TinyGemma4Moe::default())),
            ])
            .collect();
        for (arch, model) in &models {
            // The smallest budget holds `n_used` experts per layer (two for
            // most of the tiny models). The simulated quantization of a
            // hyper-connection model is off: its rounding decisions are
            // chaotic and tiers regroup the experts' rows.
            let n_used = read_hparams(&content_of(model))
                .unwrap()
                .moe
                .unwrap()
                .n_used;
            let min = n_used as u64 * expert_device_bytes(model) as u64;
            let load = |placement: &ExpertPlacement| {
                without_qdq(|| load_placed_gpu(model, device, placement))
            };
            let want = greedy_run(&mut load(&ExpertPlacement::Resident).unwrap());
            let tiers = |ram_bytes, warm_from| {
                ExpertPlacement::Tiered(ExpertTiers {
                    ram_bytes,
                    device_bytes: min,
                    loader_threads: 2,
                    warm_from,
                })
            };
            let mut heat = None;
            for ram_bytes in [0, min] {
                let mut tiered = load(&tiers(ram_bytes, None)).unwrap();
                let got = greedy_run(&mut tiered);
                assert_close_logits(&got, &want, &format!("{arch} ram={ram_bytes}"));
                let stats = tiered.expert_tiers().unwrap().stats();
                assert!(stats.disk_reads > 0, "{arch}: {stats:?}");
                assert!(stats.device_resident_bytes <= min, "{arch}: {stats:?}");
                assert!(stats.ram_resident_bytes <= ram_bytes, "{arch}: {stats:?}");
                assert_eq!(
                    stats.lookups,
                    stats.device_hits + stats.ram_hits + stats.disk_reads,
                    "{arch}: {stats:?}"
                );
                heat = Some(tiered.expert_tiers().unwrap().heat());
            }
            // The warm start fills the device tier at load and changes no
            // logit.
            let mut warm = load(&tiers(min, heat)).unwrap();
            let loaded = warm.expert_tiers().unwrap().stats();
            assert!(loaded.device_resident_bytes > 0, "{arch}: {loaded:?}");
            assert!(loaded.device_resident_bytes <= min, "{arch}: {loaded:?}");
            let got = greedy_run(&mut warm);
            assert_close_logits(&got, &want, &format!("{arch} warm"));
            let stats = warm.expert_tiers().unwrap().stats();
            assert!(stats.device_resident_bytes <= min, "{arch}: {stats:?}");
            assert!(stats.device_hits > 0, "{arch}: {stats:?}");

            // A budget below `n_used` experts per layer names the minimum.
            let below = ExpertPlacement::Tiered(ExpertTiers {
                device_bytes: min - 1,
                loader_threads: 2,
                ..ExpertTiers::default()
            });
            let e = load(&below).err().unwrap();
            assert!(
                matches!(&e, CucaError::Config(m) if m.contains(&format!("at least {n_used} ({min} bytes)"))),
                "{arch}: {e:?}"
            );
        }
        let dense = write_spec(&TinySpec::llama());
        let placement = ExpertPlacement::Tiered(ExpertTiers {
            device_bytes: 1 << 30,
            loader_threads: 2,
            ..ExpertTiers::default()
        });
        let e = load_placed_gpu(&dense, device, &placement).err().unwrap();
        assert!(
            matches!(&e, CucaError::Config(m) if m.contains("`llama` has no experts")),
            "{e:?}"
        );
    }

    /// The relative bound of [`gpu_host_experts_match_gpu_resident`]. The
    /// tiny hybrid MoE model (`qwen35moe`) has one sensitive logit vector,
    /// the one after the last prompt token (the second step of the greedy
    /// run): the order of float accumulation, not the routing, moves it
    /// about thirty times more than any decode step (below 6.5e-5 in every
    /// comparison measured), and by how much depends on how the prompt is
    /// chunked and on which matmul kernels burn's autotune picks. Host
    /// against resident there: 1.6e-4 to 2.2e-4 on Windows Vulkan; on Linux
    /// RADV (Mesa 26.0.8, Radeon AI PRO R9700) 1.5e-4 to 3.9e-4 over six
    /// chunkings of the 24-token prompt (24; 16+8 gives 3.5e-4, the failure
    /// of the old `3e-4` bound; 8+16 gives 3.9e-4) and 1.5e-4 to 3.0e-4 over
    /// `CUBECL_AUTOTUNE_LEVEL=minimal` and `extensive`; on ROCm 0.9e-4 to
    /// 2.0e-4. Against the dequantized CPU engine every GPU variant is 0.2e-4
    /// to 4.8e-4 off there (the resident run alone reaches 4.8e-4 on ROCm
    /// and 1.6e-4 on RADV, the host run 3.2e-4 and 3.0e-4), so neither side
    /// is the outlier and the host handoff loses nothing the resident kernels
    /// keep. The other comparisons of this module keep `3e-4`.
    const HOST_LOGIT_TOL: f32 = 5e-4;

    /// Host experts (`ExpertPlacement::Host`: the CPU computes the routed
    /// experts from RAM, the GPU everything else) give the resident GPU
    /// logits to float rounding ([`HOST_LOGIT_TOL`]) for every MoE
    /// architecture, hosting every MoE layer or only the first one (the
    /// others stay on the device), and a model without experts is rejected.
    #[test]
    fn gpu_host_experts_match_gpu_resident() {
        let Some(device) = test_device() else {
            return;
        };
        let mut models: Vec<(String, TinyModel)> = [TinySpec::qwen3moe(), TinySpec::olmoe()]
            .into_iter()
            .map(|spec| {
                let arch = spec.arch.to_string();
                let model = write_spec(&TinySpec {
                    moe: Some((8, 2)),
                    n_layer: 4,
                    ..spec
                });
                (arch, model)
            })
            .collect();
        models.push(("qwen35moe".into(), write_qwen35(&tiny_qwen35moe())));
        models.push((
            "gemma4 moe".into(),
            write_gemma4_moe(&TinyGemma4Moe::default()),
        ));
        for (label, spec) in mistral4_variants() {
            models.push((label.to_string(), write_mistral4(&spec)));
        }
        // The simulated quantization is off on the GPU side (see
        // `load_hyper`): the host path computes the dequantized f32 matrices
        // on the CPU where the resident kernel accumulates the blocks, and
        // that rounding difference flips a quantizer decision downstream.
        #[cfg(feature = "provider-local-deepseek41")]
        for (label, spec) in hyper_variants() {
            models.push((label.to_string(), write_deepseek41(&spec)));
        }
        // The CPU half holds the hosted experts as f32 (see
        // [`GpuTransformer::load_host_exact`]).
        for (label, model) in &models {
            let want = greedy_run(&mut without_qdq(|| {
                load_placed_gpu(model, device, &ExpertPlacement::Resident).unwrap()
            }));
            let content = content_of(model);
            for layers in [None, Some(1)] {
                let mut host = without_qdq(|| {
                    GpuTransformer::load_host_exact(
                        &content,
                        32,
                        device,
                        &ExpertPlacement::Host { layers },
                        &Sizing::single(32),
                    )
                    .unwrap()
                });
                let got = greedy_run(&mut host);
                assert_close_logits_within(
                    &got,
                    &want,
                    HOST_LOGIT_TOL,
                    &format!("{label} host {layers:?}"),
                );
            }
        }
        let dense = write_spec(&TinySpec::llama());
        let e = load_placed_gpu(&dense, device, &ExpertPlacement::Host { layers: None })
            .err()
            .unwrap();
        assert!(
            matches!(&e, CucaError::Config(m) if m.contains("host experts need a mixture-of-experts model")),
            "{e:?}"
        );
    }

    /// Host-tiered experts (`ExpertPlacement::Tiered` with no device tier: the
    /// experts stay in the file behind a RAM tier and the CPU computes the
    /// ones a pass needs) give the logits of host experts held in RAM: the
    /// GPU half and the CPU arithmetic are the same, only where the experts
    /// come from differs. The combination with `gpu_layers` is rejected.
    #[test]
    #[cfg(feature = "provider-local-deepseek41")]
    fn gpu_host_tiered_experts_match_gpu_host_experts() {
        let Some(device) = test_device() else {
            return;
        };
        for (label, spec) in hyper_variants() {
            let model = write_deepseek41(&spec);
            let content = content_of(&model);
            let hp = read_hparams(&content).unwrap();
            let n_used = hp.moe.unwrap().n_used;
            let per_expert = expert_device_bytes(&model) as u64;
            let load = |placement: &ExpertPlacement| {
                hyper::without_qdq(|| load_placed_gpu(&model, device, placement))
            };
            let want = greedy_run(&mut load(&ExpertPlacement::Host { layers: None }).unwrap());
            for ram_bytes in [n_used as u64 * per_expert, 8 * per_expert] {
                let tiered = ExpertPlacement::Tiered(ExpertTiers {
                    ram_bytes,
                    device_bytes: 0,
                    loader_threads: 2,
                    warm_from: None,
                });
                let mut m = load(&tiered).unwrap();
                let got = greedy_run(&mut m);
                assert_close_logits(&got, &want, &format!("{label} ram={ram_bytes}"));
                let stats = m.expert_tiers().unwrap().stats();
                assert!(stats.disk_reads > 0, "{label}: {stats:?}");
                assert_eq!(stats.device_resident_bytes, 0, "{label}: {stats:?}");
                assert!(stats.ram_resident_bytes <= ram_bytes, "{label}: {stats:?}");
            }
        }
    }

    /// Past a sliding window (the tiny Gemma 3 at 1400 positions, window 4,
    /// whose blocks behind the window are released) the blocks it holds, the
    /// gathered reads and the decode kernel agree with the CPU engine's, also
    /// after a rollback inside the live window.
    #[test]
    fn gpu_matches_cpu_on_a_bounded_sliding_cache() {
        let Some(device) = test_device() else {
            return;
        };
        let model = write_spec(&TinySpec {
            context: 1400,
            ..TinySpec::gemma3()
        });
        let content = content_of(&model);
        let mut cpu = Transformer::load_dequantized(&content, 1400).unwrap();
        let mut gpu = GpuTransformer::load(&content, 1400, device).unwrap();
        // Chunks of the rows the f32 kernels run (more would round to f16).
        let tokens: Vec<u32> = (0..1350u32).map(|i| (i * 7 + i / 5) % 16).collect();
        for (i, chunk) in tokens.chunks(GEMV_ROWS).enumerate() {
            let at = i * GEMV_ROWS;
            compare(
                &mut cpu,
                &mut gpu,
                chunk,
                at,
                Want::Last,
                &format!("chunk at {at}"),
            );
        }
        let sliding = gpu
            .kv_layout()
            .groups
            .iter()
            .position(|g| g.window.is_some())
            .unwrap();
        let live = gpu.solo_tables()[sliding]
            .iter()
            .filter(|&&b| b != NO_BLOCK)
            .count();
        assert!(
            live <= 4,
            "the sliding group released its old blocks: {live}"
        );
        for (j, token) in [3u32, 9, 1, 14, 6].into_iter().enumerate() {
            let at = 1350 + j;
            compare(
                &mut cpu,
                &mut gpu,
                &[token],
                at,
                Want::Last,
                &format!("step at {at}"),
            );
        }
        // A rollback inside the rows a verification round keeps.
        assert_eq!(gpu.truncate_cache(1350), 1350);
        assert_eq!(cpu.truncate_cache(1350), 1350);
        compare(
            &mut cpu,
            &mut gpu,
            &[4, 8],
            1350,
            Want::All,
            "after rollback",
        );
        assert_eq!(
            gpu.truncate_cache(100),
            0,
            "the window before 100 was released: emptied"
        );
        assert_eq!(cpu.truncate_cache(100), 0);
        compare(&mut cpu, &mut gpu, &tokens[..40], 0, Want::Last, "refilled");
    }

    /// One decode-kernel call: the query row `q` (`n_head * d` values) over
    /// the positions `lo..hi` of the sequence whose block table is `table`,
    /// launched the way a pass launches it (the table from the first block
    /// the range touches, the range relative to it).
    fn decode_row(
        device: &Device,
        pools: (&Tensor<4>, &Tensor<4>),
        table: &[u32],
        (lo, hi): (usize, usize),
        q: &[f32],
        (nh, d): (usize, usize),
        call: &PagedCall,
    ) -> Vec<f32> {
        let first = lo / BLOCK_SIZE;
        let last = (hi - 1) / BLOCK_SIZE;
        let ids: Vec<i32> = table[first..=last].iter().map(|&b| b as i32).collect();
        let n = ids.len();
        let table = Tensor::<2, Int>::from_data(TensorData::new(ids, [1, n]), device);
        let base = first * BLOCK_SIZE;
        let range = vec![(lo - base) as i32, (hi - base) as i32];
        let range = Tensor::<1, Int>::from_data(TensorData::new(range, [2]), device);
        let q = Tensor::<3>::from_data(TensorData::new(q.to_vec(), [1, nh, d]), device);
        let out = paged_kernel::decode(q, pools.0.clone(), pools.1.clone(), table, range, call);
        read_f32(out, "decode").unwrap()
    }

    /// The decode kernel reads scrambled blocks like the CPU's paged
    /// attention does: lengths around block boundaries, with and without a
    /// soft-cap and a window floor, grouped query heads.
    #[test]
    fn gpu_paged_decode_kernel_matches_cpu() {
        use super::super::cpu::paged_attn::{PoolShape, attend_paged_row};

        let Some(device) = test_device() else {
            return;
        };
        let device = open_device(device).unwrap();
        let mut rand = Lcg(7);
        let n_blocks = 12;
        // Blocks of the sequence, in no particular order.
        let scrambled: [u32; 6] = [7, 2, 11, 0, 9, 4];
        for (nh, nkv, d) in [(4usize, 2usize, 16usize), (6, 2, 8), (2, 2, 32)] {
            let pool_len = n_blocks * nkv * BLOCK_SIZE * d;
            let host_k = rand.values(pool_len, 1.0);
            let host_v = rand.values(pool_len, 1.0);
            let shape = [n_blocks, nkv, BLOCK_SIZE, d];
            let pool_k = Tensor::<4>::from_data(TensorData::new(host_k.clone(), shape), &device);
            let pool_v = Tensor::<4>::from_data(TensorData::new(host_v.clone(), shape), &device);
            let scale = 1.0 / (d as f32).sqrt();
            for hi in [1usize, 2, 15, 16, 17, 31, 32, 33, 70] {
                // The whole prefix, a short window and (past one block)
                // a floor at a block boundary.
                let mut los = vec![0, hi.saturating_sub(5)];
                if hi > BLOCK_SIZE + 1 {
                    los.push(BLOCK_SIZE);
                }
                los.dedup();
                for lo in los {
                    // Blocks before the range may be released.
                    let mut table = scrambled.to_vec();
                    table[..lo / BLOCK_SIZE].fill(NO_BLOCK);
                    let q = rand.values(nh * d, 4.0);
                    let want = attend_paged_row(
                        &q,
                        &table,
                        lo,
                        hi,
                        &host_k,
                        &host_v,
                        PoolShape {
                            n_head: nh,
                            n_kv_head: nkv,
                            head_dim: d,
                        },
                        scale,
                    )
                    .unwrap();
                    let call = PagedCall {
                        scale,
                        v_width: None,
                    };
                    let got = decode_row(
                        &device,
                        (&pool_k, &pool_v),
                        &table,
                        (lo, hi),
                        &q,
                        (nh, d),
                        &call,
                    );
                    assert_eq!(got.len(), want.len());
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (g - w).abs() <= 1e-4,
                            "heads {nh}/{nkv} d {d} {lo}..{hi}: value {i}: gpu {g} vs cpu {w}"
                        );
                    }
                }
            }
        }
    }

    /// The latent decode kernel (one shared `[latent | rotary]` row per
    /// position, the value its first `kv_lora` columns, every query head
    /// reading it) equals the CPU's latent attention over scrambled blocks,
    /// at lengths around block boundaries, with and without a range floor,
    /// for the key/value widths of the tiny model and of Mistral Small 4
    /// (320 and 256 with 32 heads).
    #[test]
    fn gpu_paged_latent_decode_kernel_matches_cpu() {
        use super::super::cpu::paged_attn::{PoolShape, attend_latent_rows};

        let Some(device) = test_device() else {
            return;
        };
        let device = open_device(device).unwrap();
        let mut rand = Lcg(13);
        let n_blocks = 12;
        let scrambled: [u32; 6] = [7, 2, 11, 0, 9, 4];
        for (nh, width, v_width) in [(4usize, 24usize, 16usize), (32, 320, 256)] {
            let pool_len = n_blocks * BLOCK_SIZE * width;
            let host = rand.values(pool_len, 1.0);
            let shape = [n_blocks, 1, BLOCK_SIZE, width];
            let pool = Tensor::<4>::from_data(TensorData::new(host.clone(), shape), &device);
            let scale = 1.0 / (width as f32).sqrt();
            for hi in [1usize, 2, 15, 16, 17, 33, 70] {
                let mut los = vec![0];
                if hi > BLOCK_SIZE + 1 {
                    los.push(BLOCK_SIZE);
                }
                for lo in los {
                    let mut table = scrambled.to_vec();
                    table[..lo / BLOCK_SIZE].fill(NO_BLOCK);
                    let q = rand.values(nh * width, 4.0);
                    let want = attend_latent_rows(
                        &q,
                        1,
                        |_| (lo, hi),
                        &table,
                        &host,
                        PoolShape {
                            n_head: nh,
                            n_kv_head: 1,
                            head_dim: width,
                        },
                        v_width,
                        scale,
                    )
                    .unwrap();
                    let call = PagedCall {
                        scale,
                        v_width: Some(v_width),
                    };
                    let got = decode_row(
                        &device,
                        (&pool, &pool),
                        &table,
                        (lo, hi),
                        &q,
                        (nh, width),
                        &call,
                    );
                    assert_eq!(got.len(), nh * v_width);
                    assert_eq!(want.len(), nh * v_width);
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (g - w).abs() <= 1e-4,
                            "heads {nh} width {width}/{v_width} {lo}..{hi}: value {i}: gpu {g} vs cpu {w}"
                        );
                    }
                }
            }
        }
    }

    /// The gather path of a prefill call (the visible blocks as one tensor,
    /// burn's matmul attention with the mask) equals the decode kernel row by
    /// row, each row over its own visible range.
    #[test]
    fn gpu_prefill_gather_matches_decode_rows() {
        let Some(device) = test_device() else {
            return;
        };
        let device = open_device(device).unwrap();
        let mut rand = Lcg(11);
        let (nh, nkv, d, n_blocks) = (4usize, 2usize, 16usize, 12usize);
        let pool_len = n_blocks * nkv * BLOCK_SIZE * d;
        let shape = [n_blocks, nkv, BLOCK_SIZE, d];
        let host_k = rand.values(pool_len, 1.0);
        let host_v = rand.values(pool_len, 1.0);
        let pool_k = Tensor::<4>::from_data(TensorData::new(host_k, shape), &device);
        let pool_v = Tensor::<4>::from_data(TensorData::new(host_v, shape), &device);
        let table: Vec<u32> = vec![7, 2, 11, 0, 9, 4];
        let scale = 1.0 / (d as f32).sqrt();
        // Twenty rows from the middle of the second block into the third.
        let (start, t) = (21usize, 20usize);
        let hi = start + t;
        let q = rand.values(nh * t * d, 4.0);
        for window in [None, Some(8usize)] {
            let lo = window.map_or(0, |w| start.saturating_sub(w - 1));
            let rows = BlockRows {
                table: &table,
                n_blocks,
                start,
                t,
                lo,
                hi,
                window,
                write: false,
                stack: false,
            };
            let BlockRead::Gather { idx, skip, len } = rows.view(&device).unwrap().read else {
                panic!("several rows gather");
            };
            let mask = Tensor::<4>::from_data(
                TensorData::new(attention_mask(start, t, lo, hi, window), [1, 1, t, hi - lo]),
                &device,
            );
            let qt = Tensor::<4>::from_data(TensorData::new(q.clone(), [1, nh, t, d]), &device);
            let out = attend(
                qt,
                gather_view(&pool_k, &idx, skip, len),
                gather_view(&pool_v, &idx, skip, len),
                Some(mask),
                scale,
            );
            let gathered = read_f32(out, "gathered attention").unwrap();
            let call = PagedCall {
                scale,
                v_width: None,
            };
            for r in 0..t {
                let pos = start + r;
                let row_lo = window.map_or(0, |w| lo.max((pos + 1).saturating_sub(w)));
                let q_row: Vec<f32> = (0..nh)
                    .flat_map(|h| q[(h * t + r) * d..][..d].iter().copied())
                    .collect();
                let row = decode_row(
                    &device,
                    (&pool_k, &pool_v),
                    &table,
                    (row_lo, pos + 1),
                    &q_row,
                    (nh, d),
                    &call,
                );
                for h in 0..nh {
                    for i in 0..d {
                        let (g, k) = (gathered[(h * t + r) * d + i], row[h * d + i]);
                        assert!(
                            (g - k).abs() <= 1e-4,
                            "window {window:?} row {r} head {h}[{i}]: gather {g} vs kernel {k}"
                        );
                    }
                }
            }
        }
    }

    /// A model whose matmul weights are float, Q4_0, Q4_1, Q5_0, Q5_1 or Q8_0
    /// matches the dequantized CPU reference as closely as a Q4_0 one: no
    /// requantization happens.
    #[test]
    fn gpu_matches_cpu_on_other_weight_dtypes() {
        let Some(device) = test_device() else {
            return;
        };
        for dtype in [
            GgmlDType::F16,
            GgmlDType::F32,
            GgmlDType::Q8_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
        ] {
            let spec = TinySpec {
                weight_dtype: dtype,
                embd_dtype: GgmlDType::Q5_0,
                ..TinySpec::llama()
            };
            let model = write_spec(&spec);
            let (mut cpu, mut gpu) = load_both(&model, device);
            for (tokens, start, what) in [
                (&PROMPT[..], 0, "prefill"),
                (&[7][..], PROMPT.len(), "decode"),
            ] {
                let c = cpu.forward(tokens, start, Want::Last).unwrap().unwrap();
                let g = gpu.forward(tokens, start, Want::Last).unwrap().unwrap();
                assert_matches_cpu(&c, &g, LOOSE, &format!("{dtype:?} {what}"));
            }
        }
    }

    /// Models whose weights mix the legacy formats with K-quants (the FFN down
    /// projections and expert matrices, whose rows are whole 256-value blocks
    /// at `ff = 256`; a Q4_K_M file's layout) match the dequantized CPU
    /// reference. Every weight of the rotation (the legacy formats including
    /// Q5_0 and Q5_1, and the K-quants) runs natively on the device, and the
    /// MoE model's experts mix a legacy gate and up with a K-quant down, so
    /// the bound is the one of the exact dtypes.
    #[test]
    fn gpu_matches_cpu_on_mixed_k_quant_models() {
        let Some(device) = test_device() else {
            return;
        };
        for (name, spec) in [
            (
                "llama",
                TinySpec {
                    ff: 256,
                    mixed: true,
                    ..TinySpec::llama()
                },
            ),
            (
                "qwen3moe",
                TinySpec {
                    ff: 256,
                    mixed: true,
                    ..TinySpec::qwen3moe()
                },
            ),
        ] {
            let model = write_spec(&spec);
            let (mut cpu, mut gpu) = load_both(&model, device);
            for (tokens, start, what) in [
                (&PROMPT[..], 0, "prefill"),
                (&[7][..], PROMPT.len(), "decode"),
            ] {
                let c = cpu.forward(tokens, start, Want::Last).unwrap().unwrap();
                let g = gpu.forward(tokens, start, Want::Last).unwrap().unwrap();
                println!("{name} {what}");
                assert_matches_cpu(&c, &g, LOOSE, &format!("{name} {what}"));
            }
        }
    }

    /// `linear` against a host matmul of the dequantized weight, over shapes
    /// that stress burn's Vulkan matmul and `vecmat` paths. The order replays cached
    /// autotune entries across shapes of one power-of-two bucket (`out = 96`
    /// then `128`) and mixes one-row inputs with weights the `vecmat` kernel
    /// can launch (`512 x 1024`) and cannot (`96 x 64`), and small odd row
    /// counts.
    #[test]
    fn linear_matches_host_across_shapes() {
        let Some(device) = test_device() else {
            return;
        };
        let device = open_device(device).unwrap();
        let shapes = [
            (96, 64),
            (128, 64),
            (64, 96),
            (64, 128),
            (4, 64),
            (16, 64),
            (512, 1024),
            (1024, 512),
            (768, 256),
            (256, 768),
        ];
        for (out, inn) in shapes {
            for dtype in [GgmlDType::Q4_0, GgmlDType::Q8_0, GgmlDType::F32] {
                let mut raw = Vec::new();
                if dtype == GgmlDType::F32 {
                    for i in 0..out * inn {
                        raw.extend((((i * 13 + 1) % 17) as f32 * 0.02 - 0.15).to_le_bytes());
                    }
                } else {
                    for b in 0..out * inn / 32 {
                        raw.extend(f16_bytes(0.05 + (b % 7) as f32 * 0.01));
                        raw.extend(
                            (0..dtype.type_size() - 2).map(|j| ((b * 31 + j * 17 + 5) % 251) as u8),
                        );
                    }
                }
                let w = upload_matrix("w", dtype, &raw, out, inn, &device).unwrap();
                let mut host = vec![0f32; out * inn];
                let row_bytes = inn / dtype.block_size() * dtype.type_size();
                for (src, dst) in raw.chunks_exact(row_bytes).zip(host.chunks_exact_mut(inn)) {
                    dequant_row(dtype, src, 1.0, dst).unwrap();
                }
                for t in [1usize, 2, 3, 1, 7, 17, 40] {
                    let x: Vec<f32> = (0..t * inn)
                        .map(|i| ((i * 7 + 3) % 13) as f32 * 0.1 - 0.6)
                        .collect();
                    let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [t, inn]), &device);
                    let got = read_f32(linear(xt, &w), "linear").unwrap();
                    for r in 0..t {
                        for o in 0..out {
                            let e: f32 = (0..inn).map(|i| host[o * inn + i] * x[r * inn + i]).sum();
                            let g = got[r * out + o];
                            assert!(
                                (g - e).abs() <= 1e-3 * (1.0 + e.abs()),
                                "{dtype:?} [{out}, {inn}] t={t}: row {r} col {o}: gpu {g} vs host {e}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// The `[rows, cols]` values a one-part weight holds on the device: a
    /// packed part expanded by the dequantizing kernel, an f32 part as it
    /// is.
    fn read_weight(w: &Weight, rows: usize, cols: usize, device: &Device) -> Vec<f32> {
        let values = match w.parts.as_slice() {
            [Part::Packed(p)] => mk::dense_dequant(
                Tensor::<1>::zeros([1], device),
                p.pool.clone(),
                (*p.tables).clone(),
                &mk::DenseCall {
                    layout: p.layout,
                    tokens: 1,
                    row0: 0,
                    count: rows,
                },
            ),
            [Part::Float(t)] => t.clone(),
            _ => panic!("a weight of one part"),
        };
        assert_eq!(values.dims(), [rows, cols]);
        read_f32(values, "w").unwrap()
    }

    /// Deterministic `[rows, cols]` values in `[-1, 1]` with a different
    /// magnitude per 32-element block.
    fn test_values(rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| {
                let block = (i / 32) % 5 + 1;
                (((i * 37 + i / 7) % 101) as f32 - 50.0) * 0.02 * block as f32 * 0.2
            })
            .collect()
    }

    /// The float dtypes (F32, F16, BF16) upload exactly: no requantization.
    #[test]
    fn float_dtypes_upload_exactly() {
        let Some(device) = test_device() else {
            return;
        };
        let device = open_device(device).unwrap();
        let (rows, cols) = (6usize, 64usize);
        let values = test_values(rows, cols);
        for dtype in [GgmlDType::F32, GgmlDType::F16, GgmlDType::BF16] {
            let (raw, expected): (Vec<u8>, Vec<f32>) = match dtype {
                GgmlDType::F32 => (
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    values.clone(),
                ),
                GgmlDType::F16 => (
                    values
                        .iter()
                        .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
                        .collect(),
                    values
                        .iter()
                        .map(|&v| half::f16::from_f32(v).to_f32())
                        .collect(),
                ),
                _ => (
                    values
                        .iter()
                        .flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes())
                        .collect(),
                    values
                        .iter()
                        .map(|&v| half::bf16::from_f32(v).to_f32())
                        .collect(),
                ),
            };
            let w = upload_matrix("w", dtype, &raw, rows, cols, &device).unwrap();
            assert!(matches!(w.parts[0], Part::Float(_)), "{dtype:?}");
            let got = read_weight(&w, rows, cols, &device);
            for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
                assert!((g - e).abs() <= 1e-6, "{dtype:?} element {i}: {g} vs {e}");
            }
        }
    }

    /// Q8_0 quantization is within half a step of the input, per block, plus
    /// the f16 rounding of the scale.
    #[test]
    fn quantize_q8_0_stays_within_half_a_step() {
        let values = test_values(4, 128);
        let mut bytes = Vec::new();
        quantize_q8_0(&values, &mut bytes);
        assert_eq!(bytes.len(), values.len() / 32 * 34);
        let mut back = vec![0f32; values.len()];
        let row_bytes = 34 * 4;
        for (src, dst) in bytes
            .chunks_exact(row_bytes)
            .zip(back.chunks_exact_mut(values.len() / 4))
        {
            dequant_row(GgmlDType::Q8_0, src, 1.0, dst).unwrap();
        }
        for (block, (x, y)) in values.chunks(32).zip(back.chunks(32)).enumerate() {
            let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            let bound = amax * (0.5 / 127.0 + 1.0 / 1024.0);
            for (a, b) in x.iter().zip(y) {
                assert!((a - b).abs() <= bound, "block {block}: {a} vs {b}");
            }
        }
        // An all-zero block stays zero.
        let mut zeros = Vec::new();
        quantize_q8_0(&[0.0; 32], &mut zeros);
        let mut back = [1f32; 32];
        dequant_row(GgmlDType::Q8_0, &zeros, 1.0, &mut back).unwrap();
        assert!(back.iter().all(|v| *v == 0.0));
    }

    /// Every dtype in the loop (Q4_1, Q5_0, Q5_1 and the K-quants Q2_K to
    /// Q6_K and Q8_K) stays in its own format on the device and decodes to
    /// candle's dequantization up to the rounding of the kernel's
    /// arithmetic.
    #[test]
    fn upload_matches_host_dequantization() {
        use candle_core::quantized::QTensor;

        let Some(device) = test_device() else {
            return;
        };
        let device = open_device(device).unwrap();
        let (rows, cols) = (6usize, 512usize);
        let source = candle_core::Tensor::from_vec(
            test_values(rows, cols),
            (rows, cols),
            &candle_core::Device::Cpu,
        )
        .unwrap();
        for dtype in [
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q8K,
        ] {
            let qt = QTensor::quantize(&source, dtype).unwrap();
            let expected = qt
                .dequantize(&candle_core::Device::Cpu)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let w = upload_matrix("k", dtype, &qt.data().unwrap(), rows, cols, &device).unwrap();
            let want = mk::ExpertFormat::of(dtype);
            assert!(
                matches!(&w.parts[0], Part::Packed(p) if p.layout.format == want),
                "{dtype:?} is held as {want:?}"
            );
            let got = read_weight(&w, rows, cols, &device);
            assert_eq!(got.len(), expected.len(), "{dtype:?}");
            for (b, (g, e)) in got.chunks(32).zip(expected.chunks(32)).enumerate() {
                let amax = e.iter().fold(0f32, |m, v| m.max(v.abs()));
                let bound = amax * 1e-5 + 1e-6;
                for (x, y) in g.iter().zip(e) {
                    assert!((x - y).abs() <= bound, "{dtype:?} block {b}: {x} vs {y}");
                }
            }
        }
    }

    /// The dense kernels against a host product of candle's dequantization,
    /// for every dtype a weight can be stored as (Q4_0, Q4_1, Q8_0 as they
    /// are, a K-quant requantized to Q8_0) at odd row counts (not a multiple
    /// of a thread group or of 512), Muse's 256-wide K/V projection, a real
    /// 6144-wide model dimension and a 320-wide one, with one to forty input
    /// rows: the matrix-vector kernel up to [`GEMV_ROWS`] and the
    /// dequantizing prefill path beyond it. The bound is the requantization
    /// error of a Q8_0 step per element plus f32 accumulation noise.
    #[test]
    fn dense_kernels_match_the_host_reference() {
        use candle_core::quantized::QTensor;

        let Some(device) = test_device() else {
            return;
        };
        let device = open_device(device).unwrap();
        let cases: [(GgmlDType, &[(usize, usize)]); 4] = [
            (
                GgmlDType::Q4_0,
                &[(1, 32), (97, 64), (130, 96), (256, 6144), (1030, 320)],
            ),
            (
                GgmlDType::Q4_1,
                &[(1, 32), (97, 64), (130, 96), (256, 6144), (1030, 320)],
            ),
            (
                GgmlDType::Q8_0,
                &[(1, 32), (97, 64), (130, 96), (256, 6144), (1030, 320)],
            ),
            (GgmlDType::Q6K, &[(97, 256), (600, 512), (256, 6144)]),
        ];
        for (dtype, shapes) in cases {
            for &(rows, cols) in shapes {
                let source = candle_core::Tensor::from_vec(
                    test_values(rows, cols),
                    (rows, cols),
                    &candle_core::Device::Cpu,
                )
                .unwrap();
                let qt = QTensor::quantize(&source, dtype).unwrap();
                let host = qt
                    .dequantize(&candle_core::Device::Cpu)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let w =
                    upload_matrix("w", dtype, &qt.data().unwrap(), rows, cols, &device).unwrap();
                assert!(matches!(w.parts[0], Part::Packed(_)), "{dtype:?}");
                for t in [1usize, 2, 16, 17, 40] {
                    let x: Vec<f32> = (0..t * cols)
                        .map(|i| ((i * 7 + 3) % 13) as f32 * 0.1 - 0.6)
                        .collect();
                    let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [t, cols]), &device);
                    let got = read_f32(linear(xt, &w), "linear").unwrap();
                    assert_eq!(got.len(), t * rows, "{dtype:?} [{rows}, {cols}] t={t}");
                    // A row's sum is the same bits whatever the rows beside it.
                    for r in [0, t - 1] {
                        let one = Tensor::<2>::from_data(
                            TensorData::new(x[r * cols..(r + 1) * cols].to_vec(), [1, cols]),
                            &device,
                        );
                        let solo = read_f32(linear(one, &w), "linear").unwrap();
                        assert_eq!(
                            solo,
                            got[r * rows..(r + 1) * rows],
                            "{dtype:?} [{rows}, {cols}] t={t}: row {r} alone"
                        );
                    }
                    for r in 0..t {
                        for o in 0..rows {
                            let (mut e, mut bound) = (0f32, 1e-3f32);
                            for (hw, xv) in host[o * cols..(o + 1) * cols]
                                .chunks(32)
                                .zip(x[r * cols..(r + 1) * cols].chunks(32))
                            {
                                let amax = hw.iter().fold(0f32, |m, v| m.max(v.abs()));
                                for (a, c) in hw.iter().zip(xv) {
                                    e += a * c;
                                    bound += c.abs() * amax * (0.5 / 127.0 + 1.0 / 1024.0);
                                }
                            }
                            bound += 1e-3 * e.abs();
                            let g = got[r * rows + o];
                            assert!(
                                (g - e).abs() <= bound,
                                "{dtype:?} [{rows}, {cols}] t={t}: row {r} col {o}: gpu {g} vs host {e} (bound {bound})"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A weight split into row chunks multiplies like the whole weight, for
    /// every storage class and for a last chunk that is narrow.
    #[test]
    fn chunked_weight_matches_whole_weight() {
        use candle_core::quantized::QTensor;

        let Some(device) = test_device() else {
            return;
        };
        let device = open_device(device).unwrap();
        let (rows, cols) = (200usize, 256usize);
        let source = candle_core::Tensor::from_vec(
            test_values(rows, cols),
            (rows, cols),
            &candle_core::Device::Cpu,
        )
        .unwrap();
        for dtype in [
            GgmlDType::Q4_0,
            GgmlDType::Q8_0,
            GgmlDType::F32,
            GgmlDType::Q6K,
        ] {
            let raw = QTensor::quantize(&source, dtype)
                .unwrap()
                .data()
                .unwrap()
                .to_vec();
            let whole = upload_matrix("w", dtype, &raw, rows, cols, &device).unwrap();
            assert_eq!(whole.parts.len(), 1, "{dtype:?}");
            // A limit of 64 rows of the stored layout: 64, 64, 64 and 8.
            let row_bytes = match dtype {
                GgmlDType::F32 => cols * 4,
                _ => mk::DenseLayout::new(dtype, 1, cols).unwrap().bytes(),
            };
            let limit = 64 * row_bytes;
            let tables = mk::tables_tensor(&device);
            let split =
                upload_matrix_with("w", dtype, &raw, rows, cols, &device, &tables, limit).unwrap();
            let sizes: Vec<usize> = split.parts.iter().map(Part::rows).collect();
            assert_eq!(sizes, [64, 64, 64, 8], "{dtype:?}");
            for t in [1usize, 3] {
                let x: Vec<f32> = (0..t * cols)
                    .map(|i| ((i * 7 + 3) % 13) as f32 * 0.1 - 0.6)
                    .collect();
                let xt =
                    |d: &Device| Tensor::<2>::from_data(TensorData::new(x.clone(), [t, cols]), d);
                let a = read_f32(linear(xt(&device), &whole), "whole").unwrap();
                let b = read_f32(linear(xt(&device), &split), "split").unwrap();
                assert_eq!(a.len(), t * rows);
                assert_eq!(b.len(), t * rows);
                for (i, (p, q)) in a.iter().zip(&b).enumerate() {
                    assert!(
                        (p - q).abs() <= 1e-4 * (1.0 + p.abs()),
                        "{dtype:?} t={t} element {i}: whole {p} vs split {q}"
                    );
                }
            }
        }
    }

    /// The MoE kernels against a host evaluation of the same experts, on tiny
    /// shapes: identity slots (the resident form) and permuted slots in two
    /// passes through a pair list (the tiered form, which must agree bit for
    /// bit).
    #[test]
    fn moe_kernels_match_host_reference() {
        use super::super::moe::{Routing, route as host_route};
        use super::super::moe_kernel::{self as mk, MoeCall, SlotLayout};
        use candle_core::quantized::QTensor;

        let Some(device) = test_device() else {
            return;
        };
        let device = open_device(device).unwrap();
        let (n_embd, ff, n_expert, n_used) = (64usize, 64usize, 6usize, 2usize);
        let mut state = 12345u64;
        let mut rand = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let formats = [
            [GgmlDType::Q4_0, GgmlDType::Q4_0, GgmlDType::Q8_0],
            [GgmlDType::Q4_1, GgmlDType::Q4_1, GgmlDType::Q4_1],
            [GgmlDType::Q8_0, GgmlDType::Q8_0, GgmlDType::F32],
            [GgmlDType::Q5_0, GgmlDType::F16, GgmlDType::Q4_0],
            [GgmlDType::Q5_1, GgmlDType::Q5_0, GgmlDType::Q5_1],
        ];
        for dtypes in formats {
            let layout = SlotLayout::new(n_embd, ff, dtypes).unwrap();
            // Raw file bytes and host dequantization of every matrix.
            let make =
                |dtype: GgmlDType, rows: usize, cols: usize, rand: &mut dyn FnMut() -> f32| {
                    let values: Vec<f32> = (0..rows * cols).map(|_| rand()).collect();
                    let raw: Vec<u8> = match dtype {
                        GgmlDType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                        GgmlDType::F16 => values
                            .iter()
                            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                            .collect(),
                        _ => {
                            let t = candle_core::Tensor::from_vec(
                                values,
                                (rows, cols),
                                &candle_core::Device::Cpu,
                            )
                            .unwrap();
                            QTensor::quantize(&t, dtype)
                                .unwrap()
                                .data()
                                .unwrap()
                                .to_vec()
                        }
                    };
                    let row_bytes = cols / dtype.block_size() * dtype.type_size();
                    let mut host = vec![0f32; rows * cols];
                    for (r, row) in raw.chunks_exact(row_bytes).enumerate() {
                        dequant_row(dtype, row, 1.0, &mut host[r * cols..(r + 1) * cols]).unwrap();
                    }
                    (raw, host)
                };
            let mut experts = Vec::new();
            let mut words: Vec<Vec<u32>> = Vec::new();
            for _ in 0..n_expert {
                let g = make(dtypes[0], ff, n_embd, &mut rand);
                let u = make(dtypes[1], ff, n_embd, &mut rand);
                let d = make(dtypes[2], n_embd, ff, &mut rand);
                words.push(
                    mk::pack_expert(&layout, dtypes, &g.0, &u.0, &d.0)
                        .unwrap()
                        .to_vec(),
                );
                experts.push((g.1, u.1, d.1));
            }
            let upload = |slots: &[usize]| -> Tensor<1, Int> {
                let mut all: Vec<i32> = Vec::new();
                for &e in slots {
                    all.extend(words[e].iter().map(|w| *w as i32));
                }
                let n = all.len();
                Tensor::<1, Int>::from_data(TensorData::new(all, [n]), &device)
            };
            for (norm, scale) in [(true, 1.0f32), (false, 1.0), (true, 1.5), (false, 1.5)] {
                for t in [1usize, 3, 5] {
                    let logits: Vec<f32> = (0..t * n_expert).map(|_| rand() * 6.0).collect();
                    let x: Vec<f32> = (0..t * n_embd).map(|_| rand()).collect();
                    let spec = MoeSpec {
                        n_expert,
                        n_used,
                        norm_weights: norm,
                        scale,
                    };
                    let routing: Routing = host_route(&logits, t, &spec);
                    // Host reference.
                    let mut want = vec![0f32; t * n_embd];
                    for (e, picks) in routing.per_expert.iter().enumerate() {
                        for &(tok, w) in picks {
                            let xr = &x[tok as usize * n_embd..(tok as usize + 1) * n_embd];
                            let dot =
                                |m: &[f32], rows: usize, cols: usize, v: &[f32]| -> Vec<f32> {
                                    (0..rows)
                                        .map(|r| (0..cols).map(|c| m[r * cols + c] * v[c]).sum())
                                        .collect()
                                };
                            let g = dot(&experts[e].0, ff, n_embd, xr);
                            let u = dot(&experts[e].1, ff, n_embd, xr);
                            let h: Vec<f32> = g
                                .iter()
                                .zip(&u)
                                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                                .collect();
                            let y = dot(&experts[e].2, n_embd, ff, &h);
                            for (o, y) in want[tok as usize * n_embd..(tok as usize + 1) * n_embd]
                                .iter_mut()
                                .zip(&y)
                            {
                                *o += w * y;
                            }
                        }
                    }
                    let call = |pairs: usize, use_list: bool| MoeCall {
                        tokens: t,
                        n_used,
                        n_expert,
                        pairs,
                        use_list,
                        act: 0,
                        scale: spec.scale,
                        slot: layout,
                    };
                    let xt =
                        || Tensor::<2>::from_data(TensorData::new(x.clone(), [t, n_embd]), &device);
                    let logits_t = Tensor::<2>::from_data(
                        TensorData::new(logits.clone(), [t, n_expert]),
                        &device,
                    );
                    let dummy = Tensor::<1, Int>::zeros([2], &device);
                    let tables = mk::tables_tensor(&device);
                    let route = mk::route(logits_t, &call(t * n_used, false), norm);
                    let route_host = read_f32(route.clone(), "route").unwrap();
                    // Routing: every token's experts and weights.
                    for tok in 0..t {
                        let mut got: Vec<(usize, f32)> = (0..n_used)
                            .map(|j| {
                                (
                                    route_host[tok * n_used + j] as usize,
                                    route_host[t * n_used + tok * n_used + j],
                                )
                            })
                            .collect();
                        got.sort_by_key(|p| p.0);
                        let mut exp: Vec<(usize, f32)> = routing
                            .per_expert
                            .iter()
                            .enumerate()
                            .flat_map(|(e, p)| {
                                p.iter()
                                    .filter(|q| q.0 as usize == tok)
                                    .map(move |q| (e, q.1))
                            })
                            .collect();
                        exp.sort_by_key(|p| p.0);
                        assert_eq!(got.len(), exp.len());
                        for (g, e) in got.iter().zip(&exp) {
                            assert_eq!(g.0, e.0, "{dtypes:?} t={t} token {tok} experts");
                            assert!((g.1 - e.1).abs() <= 1e-5, "weight {} vs {}", g.1, e.1);
                        }
                    }
                    // Resident form.
                    let pool = upload(&(0..n_expert).collect::<Vec<_>>());
                    let c = call(t * n_used, false);
                    let hidden = mk::up(
                        xt(),
                        route.clone(),
                        dummy.clone(),
                        pool.clone(),
                        tables.clone(),
                        &c,
                    );
                    let scratch = Tensor::<2>::zeros([t * n_used, n_embd], &device);
                    let scratch = mk::down(
                        hidden,
                        route.clone(),
                        dummy.clone(),
                        pool,
                        tables.clone(),
                        scratch,
                        &c,
                    );
                    let resident = read_f32(mk::sum(scratch, &c), "out").unwrap();
                    let tol = 2e-3;
                    for (i, (g, e)) in resident.iter().zip(&want).enumerate() {
                        assert!(
                            (g - e).abs() <= tol * (1.0 + e.abs()),
                            "{dtypes:?} norm={norm} t={t} element {i}: gpu {g} vs host {e}"
                        );
                    }
                    // Tiered form: permuted slots, two passes over a pair list.
                    let perm: Vec<usize> = (0..n_expert).rev().collect();
                    let pool = upload(&perm);
                    let slot_of = |e: usize| perm.iter().position(|&p| p == e).unwrap();
                    let mut scratch = Tensor::<2>::zeros([t * n_used, n_embd], &device);
                    for half in 0..2usize {
                        let mut list: Vec<i32> = Vec::new();
                        for (pair, expert) in route_host[..t * n_used].iter().enumerate() {
                            if pair % 2 == half {
                                list.push(pair as i32);
                                list.push(slot_of(*expert as usize) as i32);
                            }
                        }
                        let p = list.len() / 2;
                        if p == 0 {
                            continue;
                        }
                        let list =
                            Tensor::<1, Int>::from_data(TensorData::new(list, [2 * p]), &device);
                        let c = call(p, true);
                        let hidden = mk::up(
                            xt(),
                            route.clone(),
                            list.clone(),
                            pool.clone(),
                            tables.clone(),
                            &c,
                        );
                        scratch = mk::down(
                            hidden,
                            route.clone(),
                            list,
                            pool.clone(),
                            tables.clone(),
                            scratch,
                            &c,
                        );
                    }
                    let tiered =
                        read_f32(mk::sum(scratch, &call(t * n_used, false)), "out").unwrap();
                    assert_eq!(
                        tiered, resident,
                        "{dtypes:?} norm={norm} t={t}: passes differ"
                    );
                }
            }
        }
    }

    /// The hidden rows `forward_ext` returns (the final-norm output the head
    /// reads) match the CPU's, for the last row and for every row.
    #[test]
    #[cfg(feature = "provider-local-drafters")]
    fn forward_ext_hidden_rows_match_cpu() {
        let Some(device) = test_device() else {
            return;
        };
        let model = write_tiny_model_with(TinyOptions::default());
        let (mut cpu, mut gpu) = load_both(&model, device);
        let n = gpu.n_embd();
        for (tokens, start, want, rows) in [
            (&PROMPT[..4], 0, Want::Last, 1),
            (&PROMPT[4..9], 4, Want::All, 5),
            (&PROMPT[9..], 9, Want::Last, 1),
        ] {
            let c = cpu
                .forward_ext(tokens, start, want, Hidden::PostNorm, false)
                .unwrap();
            let g = gpu
                .forward_ext(tokens, start, want, Hidden::PostNorm, false)
                .unwrap();
            let (ch, gh) = (c.hidden.unwrap(), g.hidden.unwrap());
            assert_eq!(gh.len(), rows * n);
            assert_matches_cpu(&ch, &gh, LOOSE, "hidden rows");
            assert_matches_cpu(&c.logits.unwrap(), &g.logits.unwrap(), LOOSE, "logits");
        }
        let none = gpu
            .forward_ext(&[7], PROMPT.len(), Want::None, Hidden::PostNorm, false)
            .unwrap();
        assert!(none.logits.is_none() && none.hidden.is_none());
        assert_eq!(gpu.vocab(), cpu.vocab());
        assert_eq!(gpu.arch(), cpu.arch());
        assert_eq!(gpu.n_embd(), cpu.n_embd());
        let (c, g) = (
            cpu.embedding_row(5).unwrap(),
            gpu.embedding_rows(&[5]).unwrap(),
        );
        assert_eq!(
            c, g,
            "embedding rows are read from the same file the same way"
        );
        // A drafter's input row, decoded on the device from the tied head.
        assert!(gpu.weights[0].head.as_ref().unwrap().tied);
        let on_device = read_f32(gpu.embedding_tensor(5).unwrap(), "embedding row").unwrap();
        assert_matches_cpu(&c, &on_device, LOOSE, "the embedding row on the device");
    }

    /// The GPU drafter's logits match the CPU drafter's step by step, at
    /// cache lengths shorter and longer than the sliding window, with the
    /// chosen tokens fixed so the two chains cannot diverge. The CPU drafter
    /// holds its weights as Q8_0 and multiplies them by Q8_0-rounded
    /// activations, so the comparison is within a few percent of the largest
    /// logit; a drafter at the wrong position is measurably further away.
    #[test]
    #[cfg(feature = "provider-local-drafters")]
    fn gpu_drafter_matches_cpu_drafter() {
        use super::super::mtp::Drafter;
        use super::super::tiny::write_tiny_drafter;

        let Some(device) = test_device() else {
            return;
        };
        let model = write_tiny_model_with(TinyOptions::default());
        let drafter = write_tiny_drafter();
        let content = content_of(&drafter);
        let schedule = [5u32, 9, 2, 7];
        let k = schedule.len();

        // A `pick` that records every step's logits and answers from
        // `schedule`.
        fn recorder<'a>(
            picked: &'a mut Vec<Vec<f32>>,
            schedule: &'a [u32],
        ) -> impl FnMut(&mut [f32]) -> Option<u32> + 'a {
            move |logits| {
                picked.push(logits.to_vec());
                Some(schedule.get(picked.len() - 1).copied().unwrap_or(0))
            }
        }

        // The largest logit error of the GPU drafter at `at` against the CPU
        // drafter at `len`, relative to the largest logit.
        let worst = |c: &[Vec<f32>], g: &[Vec<f32>]| -> f32 {
            let scale = c.iter().flatten().fold(1f32, |m, v| m.max(v.abs()));
            c.iter()
                .zip(g)
                .flat_map(|(a, b)| a.iter().zip(b))
                .fold(0f32, |m, (x, y)| m.max((x - y).abs()))
                / scale
        };
        for len in [3usize, PROMPT.len()] {
            let (mut cpu, mut gpu) = load_both(&model, device);
            let c = cpu
                .forward_ext(&PROMPT[..len], 0, Want::Last, Hidden::PostNorm, false)
                .unwrap();
            let g = gpu
                .forward_ext(&PROMPT[..len], 0, Want::Last, Hidden::PostNorm, false)
                .unwrap();
            let (c_hidden, g_hidden) = (c.hidden.unwrap(), g.hidden.unwrap());
            let c_tables = cpu.solo_tables().to_vec();
            let cpu = super::super::Model::Cpu(cpu);
            let cpu_drafter = Drafter::open(&content, &cpu, 32, &DraftVocab::Prefix).unwrap();
            let gpu_drafter = GpuDrafter::open(&content, &gpu, 32, &DraftVocab::Prefix).unwrap();

            let mut c_logits = Vec::new();
            let c_tokens = cpu_drafter
                .draft(
                    &cpu,
                    &c_tables,
                    &c_hidden,
                    6,
                    len,
                    k,
                    &mut recorder(&mut c_logits, &schedule),
                )
                .unwrap();
            let mut g_logits = Vec::new();
            let g_tokens = gpu_drafter
                .draft(
                    &gpu,
                    gpu.solo_tables(),
                    &g_hidden,
                    6,
                    len,
                    k,
                    &mut recorder(&mut g_logits, &schedule),
                )
                .unwrap();
            assert_eq!(c_tokens, schedule);
            assert_eq!(g_tokens, schedule);
            assert_eq!(g_logits.len(), k);
            let right = worst(&c_logits, &g_logits);
            println!("drafter at len {len}: max error {right:.4} of the largest logit");
            assert!(right <= 0.06, "len {len}: {right}");

            // The same chain one position earlier is a different function.
            let mut early = Vec::new();
            gpu_drafter
                .draft(
                    &gpu,
                    gpu.solo_tables(),
                    &g_hidden,
                    6,
                    len - 1,
                    k,
                    &mut recorder(&mut early, &schedule),
                )
                .unwrap();
            let wrong = worst(&c_logits, &early);
            println!("drafter at len {}: max error {wrong:.4}", len - 1);
            assert!(wrong > 2.0 * right, "len {len}: {wrong} vs {right}");
        }
    }

    /// A drafter must pair with a Gemma 4 target of its own width and
    /// refuses a model that is not a drafter, a drafter used as a model and
    /// a position the target has not cached.
    #[test]
    #[cfg(feature = "provider-local-drafters")]
    fn gpu_drafter_validates_its_inputs() {
        use super::super::tiny::write_tiny_drafter;

        let Some(device) = test_device() else {
            return;
        };
        let model = write_tiny_model_with(TinyOptions::default());
        let drafter = write_tiny_drafter();
        let (_, mut gpu) = load_both(&model, device);
        let (model_content, drafter_content) = (content_of(&model), content_of(&drafter));

        let e = GpuDrafter::open(&model_content, &gpu, 32, &DraftVocab::Prefix)
            .err()
            .unwrap();
        assert!(e.to_string().contains("not a drafter"), "{e}");
        let e = GpuTransformer::load(&drafter_content, 32, device)
            .err()
            .unwrap();
        assert!(e.to_string().contains("drafter"), "{e}");

        let net = GpuDrafter::open(&drafter_content, &gpu, 32, &DraftVocab::Prefix).unwrap();
        let mut pick = |_: &mut [f32]| Some(0u32);
        let hidden = vec![0.1f32; gpu.n_embd()];
        gpu.forward(&PROMPT[..5], 0, Want::None).unwrap();
        let tables = gpu.solo_tables();
        // The table holds one block: position 17 needs a second.
        assert!(
            net.draft(&gpu, tables, &hidden, 1, 17, 2, &mut pick)
                .is_err(),
            "beyond the table"
        );
        assert!(
            net.draft(&gpu, tables, &hidden, 1, 0, 2, &mut pick)
                .is_err(),
            "empty cache"
        );
        assert!(
            net.draft(&gpu, &[], &hidden, 1, 5, 2, &mut pick).is_err(),
            "no block tables"
        );
        assert!(
            net.draft(&gpu, tables, &hidden[1..], 1, 5, 2, &mut pick)
                .is_err(),
            "hidden width"
        );
        assert_eq!(
            net.draft(&gpu, tables, &hidden, 1, 5, 2, &mut pick)
                .unwrap()
                .len(),
            2
        );
    }

    /// A Qwen3-30B-A3B-shaped MoE layer (128 experts, top 8, Q4_0 gate and
    /// up `[768, 2048]`, Q8_0 down `[2048, 768]`) over a pass whose experts
    /// each get one row, after longer and single-token passes have tuned the
    /// kernels: every row equals the same row's single-token pass. Gathering
    /// the one row and scaling it by a `[1, 1]` device tensor loses the
    /// device on this sequence. The router rows are scaled apart: rows of
    /// equal logits would let the last bit of a matmul, which a four-row and
    /// a one-row product (and the kernel an autotune picks) round differently,
    /// choose a different expert for the last slot, and the test would
    /// compare two routes.
    #[test]
    fn gpu_moe_one_row_experts_match_single_tokens() {
        let Some(device) = test_device() else {
            return;
        };
        let device = open_device(device).unwrap();
        let raw_of = |dtype: GgmlDType, out: usize, inn: usize, seed: usize| {
            let mut raw = Vec::new();
            if dtype == GgmlDType::F32 {
                for i in 0..out * inn {
                    let v = (((i + seed) * 13 + 1) % 17) as f32 * 0.002 - 0.015;
                    let scale = 1.0 + (i / inn) as f32 * 0.01;
                    raw.extend((v * scale).to_le_bytes());
                }
            } else {
                for b in 0..out * inn / 32 {
                    raw.extend(f16_bytes(0.005 + ((b + seed) % 7) as f32 * 0.001));
                    raw.extend(
                        (0..dtype.type_size() - 2)
                            .map(|j| (((b + seed) * 31 + j * 17 + 5) % 251) as u8),
                    );
                }
            }
            raw
        };
        let upload = |dtype, out, inn, seed| {
            upload_matrix(
                "w",
                dtype,
                &raw_of(dtype, out, inn, seed),
                out,
                inn,
                &device,
            )
            .unwrap()
        };
        let (n_embd, ff, n_expert) = (2048usize, 768usize, 128usize);
        let dtypes = [GgmlDType::Q4_0, GgmlDType::Q4_0, GgmlDType::Q8_0];
        let layout = SlotLayout::new(n_embd, ff, dtypes).unwrap();
        let sets: Vec<Vec<i32>> = (0..8)
            .map(|s| {
                let words = mk::pack_expert(
                    &layout,
                    dtypes,
                    &raw_of(dtypes[0], ff, n_embd, s),
                    &raw_of(dtypes[1], ff, n_embd, s + 50),
                    &raw_of(dtypes[2], n_embd, ff, s + 90),
                )
                .unwrap();
                words.iter().map(|w| *w as i32).collect()
            })
            .collect();
        let spec = MoeSpec {
            n_expert,
            n_used: 8,
            norm_weights: true,
            scale: 1.0,
        };
        let router = upload(GgmlDType::F32, n_expert, n_embd, 3);
        let router_parts = router.parts.clone();
        let all: Vec<i32> = (0..n_expert)
            .flat_map(|e| sets[e % sets.len()].iter().copied())
            .collect();
        let n = all.len();
        let layer = FfnWeights::Moe {
            spec,
            router,
            experts: GpuExpertBank::Resident {
                pool: Tensor::<1, Int>::from_data(TensorData::new(all, [n]), &device),
                tables: mk::tables_tensor(&device),
                no_list: Tensor::<1, Int>::zeros([2], &device),
                layout,
            },
            shared: None,
            ext: None,
        };
        let input = |t: usize, step: usize| -> Vec<f32> {
            (0..t * n_embd)
                .map(|i| (((i + step * 11) * 7 + 3) % 13) as f32 * 0.1 - 0.6)
                .collect()
        };
        let run = |x: &[f32], t: usize| -> Vec<f32> {
            let x = Tensor::<2>::from_data(TensorData::new(x.to_vec(), [t, n_embd]), &device);
            read_f32(layer.forward(x, Act::Silu, &device).unwrap(), "ffn").unwrap()
        };
        // A longer pass and two single-token passes tune the kernels first.
        for (step, t) in [(0, 30), (1, 1), (2, 1)] {
            assert!(run(&input(t, step), t).iter().all(|v| v.is_finite()));
        }
        let x = input(4, 3);
        let xt = Tensor::<2>::from_data(TensorData::new(x.clone(), [4, n_embd]), &device);
        let logits = read_f32(
            linear(
                xt,
                &Weight {
                    parts: router_parts,
                },
            ),
            "router",
        )
        .unwrap();
        assert!(
            super::super::moe::route(&logits, 4, &spec)
                .per_expert
                .iter()
                .any(|p| p.len() == 1),
            "the pass must route single rows to experts"
        );
        let rows = run(&x, 4);
        for (r, (got, x)) in rows
            .chunks_exact(n_embd)
            .zip(x.chunks_exact(n_embd))
            .enumerate()
        {
            let want = run(x, 1);
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() <= 1e-4 * (1.0 + w.abs()),
                    "row {r}: {g} vs {w}"
                );
            }
        }
    }

    // ------------------------------------------------------------------
    // Tensor parallelism (see `tp`)
    // ------------------------------------------------------------------

    /// A `rows x cols` matrix of test values encoded as `dtype` (Q8_0, F32 or
    /// F16): its GGUF bytes and the values they decode to.
    fn encoded_matrix(dtype: GgmlDType, rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
        let values = test_values(rows, cols);
        let mut raw = Vec::new();
        match dtype {
            GgmlDType::Q8_0 => quantize_q8_0(&values, &mut raw),
            GgmlDType::F32 => raw.extend(values.iter().flat_map(|v| v.to_le_bytes())),
            GgmlDType::F16 => raw.extend(values.iter().flat_map(|v| f16_bytes(*v))),
            other => panic!("{other:?}"),
        }
        let decoded = decode_rows(dtype, &raw, cols);
        (raw, decoded)
    }

    /// The values of `raw`, rows of `width` elements stored as `dtype`.
    fn decode_rows(dtype: impl Into<GgufType>, raw: &[u8], width: usize) -> Vec<f32> {
        let dtype = dtype.into();
        let row_bytes = dtype.byte_len(width).unwrap();
        let mut out = vec![0f32; raw.len() / row_bytes * width];
        for (src, dst) in raw.chunks_exact(row_bytes).zip(out.chunks_exact_mut(width)) {
            dequant_row(dtype, src, 1.0, dst).unwrap();
        }
        out
    }

    /// The columns `cols` of every row of the row-major `values`.
    fn host_columns(values: &[f32], width: usize, cols: &Range<usize>) -> Vec<f32> {
        values
            .chunks(width)
            .flat_map(|row| row[cols.clone()].iter().copied())
            .collect()
    }

    /// A column cut at block bounds is a byte copy of the rows' sub-slices and
    /// decodes to the same columns of the whole matrix (Q8_0, F32, F16), a
    /// float cut may start anywhere, and a cut inside a Q8_0 block is not a
    /// byte copy. Host only.
    #[test]
    fn column_cuts_match_the_host_reference() {
        let (rows, width) = (5usize, 128usize);
        for dtype in [GgmlDType::Q8_0, GgmlDType::F32, GgmlDType::F16] {
            let (raw, whole) = encoded_matrix(dtype, rows, width);
            for cols in [0..128, 0..64, 64..128, 32..96, 96..128, 0..32] {
                let held = tp::column_dtype(dtype, width, &cols);
                assert_eq!(
                    held,
                    GgufType::Ggml(dtype),
                    "{dtype:?} {cols:?} is a byte copy"
                );
                let mut out = Vec::new();
                append_columns(dtype, &raw, width, &cols, held, &mut out).unwrap();
                assert_eq!(
                    decode_rows(held, &out, cols.len()),
                    host_columns(&whole, width, &cols),
                    "{dtype:?} {cols:?}"
                );
            }
        }
        for dtype in [GgmlDType::F32, GgmlDType::F16] {
            let (raw, whole) = encoded_matrix(dtype, rows, width);
            let cols = 5..77;
            assert_eq!(tp::column_dtype(dtype, width, &cols), GgufType::Ggml(dtype));
            let mut out = Vec::new();
            append_columns(dtype, &raw, width, &cols, dtype, &mut out).unwrap();
            assert_eq!(
                decode_rows(dtype, &out, cols.len()),
                host_columns(&whole, width, &cols)
            );
        }
        // Inside a Q8_0 block the cut is requantized (never a byte copy).
        let (raw, whole) = encoded_matrix(GgmlDType::Q8_0, rows, width);
        let cols = 16..80;
        assert!(tp::copy_columns(GgmlDType::Q8_0, &raw, width, &cols).is_none());
        let mut out = Vec::new();
        append_columns(
            GgmlDType::Q8_0,
            &raw,
            width,
            &cols,
            GgmlDType::Q8_0,
            &mut out,
        )
        .unwrap();
        let kept = host_columns(&whole, width, &cols);
        for (g, w) in decode_rows(GgmlDType::Q8_0, &out, cols.len())
            .chunks(32)
            .zip(kept.chunks(32))
        {
            let amax = w.iter().fold(0f32, |m, v| m.max(v.abs()));
            let bound = amax * (0.5 / 127.0 + 1.0 / 1024.0) + 1e-6;
            assert!(g.iter().zip(w).all(|(a, b)| (a - b).abs() <= bound));
        }
        // A cut that runs past the row, or bytes that are not whole rows.
        assert!(
            append_columns(
                GgmlDType::Q8_0,
                &raw,
                width,
                &(64..160),
                GgmlDType::Q8_0,
                &mut out
            )
            .is_err()
        );
        assert!(
            append_columns(
                GgmlDType::Q8_0,
                &raw[..35],
                width,
                &(0..64),
                GgmlDType::Q8_0,
                &mut out
            )
            .is_err()
        );
    }

    /// A column cut that splits a 256-element K-quant block dequantizes the
    /// rows and cuts the values, as Q8_0; a cut on block bounds stays a byte
    /// copy. Host only.
    #[test]
    fn column_cuts_inside_a_k_quant_block_requantize() {
        use candle_core::quantized::QTensor;

        let (rows, width) = (3usize, 512usize);
        let source = candle_core::Tensor::from_vec(
            test_values(rows, width),
            (rows, width),
            &candle_core::Device::Cpu,
        )
        .unwrap();
        let qt = QTensor::quantize(&source, GgmlDType::Q6K).unwrap();
        let raw = qt.data().unwrap();
        let whole = decode_rows(GgmlDType::Q6K, &raw, width);

        let aligned = 256..512;
        assert_eq!(
            tp::column_dtype(GgmlDType::Q6K, width, &aligned),
            GgufType::Ggml(GgmlDType::Q6K)
        );
        let mut copy = Vec::new();
        append_columns(
            GgmlDType::Q6K,
            &raw,
            width,
            &aligned,
            GgmlDType::Q6K,
            &mut copy,
        )
        .unwrap();
        assert_eq!(
            decode_rows(GgmlDType::Q6K, &copy, aligned.len()),
            host_columns(&whole, width, &aligned)
        );

        let cols = 32..288;
        assert_eq!(
            tp::column_dtype(GgmlDType::Q6K, width, &cols),
            GgufType::Ggml(GgmlDType::Q8_0)
        );
        let kept = host_columns(&whole, width, &cols);
        let mut q8 = Vec::new();
        append_columns(GgmlDType::Q6K, &raw, width, &cols, GgmlDType::Q8_0, &mut q8).unwrap();
        let mut want = Vec::new();
        quantize_q8_0(&kept, &mut want);
        assert_eq!(q8, want);
    }

    /// The same for the I-quants, the ternary types, NVFP4 and the other
    /// K-quants: a cut on the file's block bounds is a byte copy that decodes
    /// to the host's columns, a cut inside a block is requantized to Q8_0.
    /// Host only.
    #[test]
    fn column_cuts_of_native_block_formats() {
        use super::super::moe_kernel::tests::random_blocks_seeded;

        let (rows, width) = (3usize, 1024usize);
        for dtype in [
            GgufType::Ggml(GgmlDType::Q2K),
            GgufType::Ggml(GgmlDType::Q4K),
            GgufType::Iq4Xs,
            GgufType::Iq2Xxs,
            GgufType::Iq2S,
            GgufType::Iq3S,
            GgufType::Iq1M,
            GgufType::Tq1_0,
            GgufType::Nvfp4,
        ] {
            let raw = random_blocks_seeded(dtype, rows * width, 5);
            let whole = decode_rows(dtype, &raw, width);
            let aligned = 256..768;
            let held = tp::column_dtype(dtype, width, &aligned);
            assert_eq!(held, dtype, "{dtype:?}");
            let mut copy = Vec::new();
            append_columns(dtype, &raw, width, &aligned, held, &mut copy).unwrap();
            assert_eq!(
                decode_rows(dtype, &copy, aligned.len()),
                host_columns(&whole, width, &aligned),
                "{dtype:?}"
            );

            let cols = 32..800;
            let held = tp::column_dtype(dtype, width, &cols);
            assert_eq!(held, GgufType::Ggml(GgmlDType::Q8_0), "{dtype:?}");
            let mut q8 = Vec::new();
            append_columns(dtype, &raw, width, &cols, held, &mut q8).unwrap();
            let mut want = Vec::new();
            quantize_q8_0(&host_columns(&whole, width, &cols), &mut want);
            assert_eq!(q8, want, "{dtype:?}");
        }
    }

    /// The GPU devices under test, as `test_devices` plus a repeat of the
    /// first when the list names one only (two shards on one device are
    /// still split and reduced).
    fn two_test_devices() -> Option<Vec<LocalDevice>> {
        let mut devices = test_devices();
        let first = *devices.first()?;
        if devices.len() < 2 {
            devices.push(first);
        }
        Some(devices)
    }

    /// `got` agrees with `want` to `tol` of the vector's scale
    /// (`max(1, max |want|)`).
    fn assert_rows_within(got: &[f32], want: &[f32], tol: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert!(
                (a - b).abs() <= tol * scale,
                "{what}: value {i}: {a} vs {b} (scale {scale}, tolerance {tol})"
            );
        }
    }

    /// A model the step runners drive: the GPU engine or an offloaded one.
    trait Stepped {
        fn layout(&self) -> &KvLayout;
        fn forward(&mut self, batch: &Batch<'_>) -> Vec<Forward>;
    }

    impl Stepped for GpuTransformer {
        fn layout(&self) -> &KvLayout {
            self.kv_layout()
        }

        fn forward(&mut self, batch: &Batch<'_>) -> Vec<Forward> {
            self.forward_batch(batch).unwrap()
        }
    }

    impl Stepped for SplitModel {
        fn layout(&self) -> &KvLayout {
            self.kv_layout()
        }

        fn forward(&mut self, batch: &Batch<'_>) -> Vec<Forward> {
            self.forward_batch(batch).unwrap()
        }
    }

    /// Run `steps` (the rows of each step, over `tokens` per sequence)
    /// through the batched API of `m` over fresh block pools: the output of
    /// every sequence's call, in order.
    fn run_steps(m: &mut impl Stepped, steps: &[Vec<Step>], tokens: &[Vec<u32>]) -> Vec<Forward> {
        let mut pools = KvPools::new(m.layout());
        let mut seqs: Vec<SeqBlocks> = tokens.iter().map(|_| pools.seq()).collect();
        let mut at = vec![0usize; tokens.len()];
        let mut out = Vec::new();
        for rows_of_step in steps {
            for st in rows_of_step {
                pools.reserve(&mut seqs[st.seq], at[st.seq] + st.n).unwrap();
            }
            let rows: Vec<SeqRows<'_>> = rows_of_step
                .iter()
                .map(|st| SeqRows {
                    history: &tokens[st.seq][..at[st.seq]],
                    tokens: &tokens[st.seq][at[st.seq]..at[st.seq] + st.n],
                    start_pos: at[st.seq],
                    tables: &seqs[st.seq].tables,
                    state: StateSlot(st.seq),
                    want: st.want,
                    hidden: st.hidden,
                    greedy: false,
                })
                .collect();
            let outs = m.forward(&Batch { rows, exact: false });
            assert_eq!(outs.len(), rows_of_step.len());
            for (st, o) in rows_of_step.iter().zip(outs) {
                out.push(o);
                at[st.seq] += st.n;
            }
        }
        out
    }

    /// Layer offload: every split point of `model` (`n` layers on the GPU,
    /// the rest on the CPU, held dequantized so that the two halves compute
    /// the same values) gives the logits and hidden rows of the GPU-only
    /// load to 1e-4 of their scale, through prefill, chunked prefill,
    /// single-row decode, stacked decode, every-position logits and hidden
    /// rows, two sequences at once.
    fn check_offload(model: &TinyModel, device: LocalDevice, label: &str) {
        const CTX: usize = 32;
        let content = content_of(model);
        let sizing = Sizing {
            max_sequences: 2,
            kv_tokens: 2 * CTX,
            max_rows: 16,
        };
        let steps = sharded_steps();
        let tokens: Vec<Vec<u32>> = (0..2).map(|s| stream(s, 24)).collect();
        let mut reference = GpuTransformer::load_placed(
            &content,
            CTX,
            device,
            &[],
            &ExpertPlacement::Resident,
            &sizing,
            &EngramCache::default(),
        )
        .unwrap();
        let want = run_steps(&mut reference, &steps, &tokens);
        let n_layer = read_hparams(&content).unwrap().n_layer;
        assert!(n_layer >= 2, "{label}: a model with several layers");
        for gpu_layers in 1..n_layer {
            let first = n_layer - gpu_layers;
            let mut split = SplitModel::load_with(
                &content,
                CTX,
                device,
                &ExpertPlacement::Resident,
                &sizing,
                first,
                true,
                &EngramCache::default(),
            )
            .unwrap();
            assert_eq!(split.gpu_layers(), gpu_layers, "{label}");
            let got = run_steps(&mut split, &steps, &tokens);
            assert_eq!(got.len(), want.len(), "{label}");
            for (call, (g, w)) in got.iter().zip(&want).enumerate() {
                let at =
                    format!("{label}: {gpu_layers} of {n_layer} layers on the GPU, call {call}");
                assert_forward_within(g, w, 1e-4, &at);
            }
        }
    }

    /// The steps of a sharded run: one sequence alone (a prefill, a chunk
    /// with every logits row and every hidden row, decode steps), a second
    /// prefilling alone, both decoding together (the stacked decode launch),
    /// a prefill chunk next to a decoding sequence, hidden rows only, one
    /// logits row.
    fn sharded_steps() -> Vec<Vec<Step>> {
        let (last, all, none) = (Want::Last, Want::All, Want::None);
        let (plain, post, post_all) = (Hidden::None, Hidden::PostNorm, Hidden::PostNormAll);
        vec![
            vec![step(0, 5, last, plain)],
            vec![step(0, 3, all, post_all)],
            vec![step(0, 1, last, post)],
            vec![step(0, 1, last, plain)],
            vec![step(1, 9, last, plain)],
            vec![step(0, 1, last, post), step(1, 1, last, plain)],
            vec![step(0, 1, last, plain), step(1, 1, last, plain)],
            vec![step(0, 4, none, post_all), step(1, 1, last, plain)],
            vec![step(0, 1, last, plain), step(1, 2, all, post)],
        ]
    }

    /// Layer offload gives the single-device logits at every split point of
    /// every architecture of the table: the dense, windowed, MoE, Gemma 4
    /// (its shared-K/V layers read a cache the CPU half computes, at the
    /// split points that cross it), delta-net and latent-attention models.
    #[test]
    fn gpu_offload_matches_single_device_at_every_split() {
        let Some(device) = test_device() else {
            return;
        };
        for spec in TinySpec::all() {
            check_offload(&write_spec(&spec), device, spec.arch);
        }
        check_offload(
            &write_tiny_model_with(TinyOptions::default()),
            device,
            "gemma4",
        );
        for (label, spec) in [("qwen35", tiny_qwen35()), ("qwen35moe", tiny_qwen35moe())] {
            check_offload(&write_qwen35(&spec), device, label);
        }
        for (label, spec) in mistral4_variants() {
            check_offload(&write_mistral4(&spec), device, label);
        }
    }

    /// A mirror write the GPU half rejects (rows of the wrong size) fails the
    /// call and leaves every pool in place: the next call, with the right
    /// rows, serves and equals the single-device logits.
    #[test]
    fn gpu_offload_serves_again_after_a_rejected_mirror_write() {
        use super::super::split::{exports, mirrored, mirrors};

        let Some(device) = test_device() else {
            return;
        };
        const CTX: usize = 32;
        let model = write_tiny_model_with(TinyOptions::default());
        let content = content_of(&model);
        let hp = read_hparams(&content).unwrap();
        let first = (1..hp.n_layer)
            .find(|&f| !mirrored(&hp, f).is_empty())
            .expect("a split crossing a shared cache");
        let sizing = Sizing::single(CTX);
        let carry = |out: StageOut| match out {
            StageOut::Carry(carry) => carry,
            StageOut::Done(_) => panic!("a stage before the last returns its carry"),
        };
        let before = LayerRange {
            first: 0,
            end: first,
        };
        let after = LayerRange {
            first,
            end: hp.n_layer,
        };
        let mut front = Transformer::load_range(
            &content,
            CTX,
            &ExpertPlacement::Resident,
            &sizing,
            &StagePart {
                range: before,
                shared: None,
                export: exports(&hp, before),
                mirror: Vec::new(),
                engram: None,
            },
            true,
        )
        .unwrap();
        let mut back = GpuTransformer::load_range(
            &content,
            CTX,
            device,
            &ExpertPlacement::Resident,
            &sizing,
            &StagePart {
                range: after,
                shared: None,
                export: Vec::new(),
                mirror: mirrors(&hp, after),
                engram: None,
            },
        )
        .unwrap();
        let mut reference = GpuTransformer::load(&content, CTX, device).unwrap();
        let want = reference
            .forward(&PROMPT[..6], 0, Want::Last)
            .unwrap()
            .unwrap();

        let mut pools = KvPools::new(back.kv_layout());
        let mut seq = pools.seq();
        pools.reserve(&mut seq, 6).unwrap();
        let batch = Batch {
            rows: vec![SeqRows {
                history: &[],
                tokens: &PROMPT[..6],
                start_pos: 0,
                tables: &seq.tables,
                state: StateSlot(0),
                want: Want::Last,
                hidden: Hidden::None,
                greedy: false,
            }],
            exact: false,
        };
        let mut out = carry(front.forward_stage(&batch, None).unwrap());
        out.kv[0].seqs[0].0.pop();
        let failed = back.forward_stage(&batch, Some(out));
        assert!(failed.is_err(), "rows of the wrong size are rejected");
        let out = carry(front.forward_stage(&batch, None).unwrap());
        let StageOut::Done(mut served) = back.forward_stage(&batch, Some(out)).unwrap() else {
            panic!("the last stage returns the logits");
        };
        let got = served.swap_remove(0).logits.unwrap();
        assert_rows_within(&got, &want, 1e-4, "after a rejected mirror write");
    }

    /// One engine of a chain of stages in the tests (one per stage, so the
    /// size gap costs nothing).
    #[allow(clippy::large_enum_variant)]
    enum Engine {
        Cpu(Transformer),
        Gpu(GpuTransformer),
    }

    impl Engine {
        fn layout(&self) -> &KvLayout {
            match self {
                Engine::Cpu(m) => m.kv_layout(),
                Engine::Gpu(m) => m.kv_layout(),
            }
        }

        fn stage(&mut self, batch: &Batch<'_>, input: Option<Carry>) -> StageOut {
            match self {
                Engine::Cpu(m) => m.forward_stage(batch, input),
                Engine::Gpu(m) => m.forward_stage(batch, input),
            }
            .unwrap()
        }
    }

    /// What the stage that runs `range` of the model `hp` holds and hands on.
    fn stage_part(hp: &Hparams, range: LayerRange) -> StagePart {
        StagePart {
            range,
            shared: None,
            export: super::super::split::exports(hp, range),
            mirror: super::super::split::mirrors(hp, range),
            engram: None,
        }
    }

    /// Run `steps` (the rows of each step, over `tokens` per sequence)
    /// through the chain `stages`, each over fresh block pools of its own,
    /// every stage's carry feeding the next: the output of every sequence's
    /// call, from the last stage, in order.
    fn run_chain(stages: &mut [Engine], steps: &[Vec<Step>], tokens: &[Vec<u32>]) -> Vec<Forward> {
        let mut pools: Vec<KvPools> = stages.iter().map(|s| KvPools::new(s.layout())).collect();
        let mut seqs: Vec<Vec<SeqBlocks>> = pools
            .iter()
            .map(|p| tokens.iter().map(|_| p.seq()).collect())
            .collect();
        let mut at = vec![0usize; tokens.len()];
        let mut out = Vec::new();
        for rows_of_step in steps {
            let mut carry = None;
            let mut done = None;
            for (si, stage) in stages.iter_mut().enumerate() {
                for st in rows_of_step {
                    pools[si]
                        .reserve(&mut seqs[si][st.seq], at[st.seq] + st.n)
                        .unwrap();
                }
                let rows: Vec<SeqRows<'_>> = rows_of_step
                    .iter()
                    .map(|st| SeqRows {
                        history: &tokens[st.seq][..at[st.seq]],
                        tokens: &tokens[st.seq][at[st.seq]..at[st.seq] + st.n],
                        start_pos: at[st.seq],
                        tables: &seqs[si][st.seq].tables,
                        state: StateSlot(st.seq),
                        want: st.want,
                        hidden: st.hidden,
                        greedy: false,
                    })
                    .collect();
                match stage.stage(&Batch { rows, exact: false }, carry.take()) {
                    StageOut::Carry(c) => carry = Some(c),
                    StageOut::Done(o) => done = Some(o),
                }
            }
            let outs = done.expect("the last stage returns the logits");
            assert_eq!(outs.len(), rows_of_step.len());
            for (st, o) in rows_of_step.iter().zip(outs) {
                out.push(o);
                at[st.seq] += st.n;
            }
        }
        out
    }

    /// The steps of the hyper-connection stage test: a prefill, decode steps
    /// and a second sequence prefilling next to decoding ones.
    #[cfg(feature = "provider-local-deepseek41")]
    fn hyper_steps() -> Vec<Vec<Step>> {
        let (last, all) = (Want::Last, Want::All);
        let (plain, post, post_all) = (Hidden::None, Hidden::PostNorm, Hidden::PostNormAll);
        vec![
            vec![step(0, 21, last, plain)],
            vec![step(0, 1, last, post)],
            vec![step(1, 30, all, post_all)],
            vec![step(0, 1, last, plain), step(1, 1, last, plain)],
            vec![step(0, 14, all, plain), step(1, 3, last, plain)],
            vec![step(0, 1, last, plain), step(1, 1, last, plain)],
        ]
    }

    /// Chains of stages equal the model on one device: the GPU stage then
    /// a CPU stage at the legal cuts (the first, the middle and the last
    /// for the Gemma 4 model, whose shared K/V layers cross them), and a CPU
    /// stage, a GPU stage and a CPU stage at a pair of cuts, over `steps`
    /// (prefill, decode, every logits and hidden row), within `tol` of the
    /// logits' scale. The CPU stages hold their weights dequantized so that
    /// all of them compute the same values.
    fn check_stages(
        model: &TinyModel,
        device: LocalDevice,
        label: &str,
        (ctx, tol): (usize, f32),
        (steps, tokens): (&[Vec<Step>], &[Vec<u32>]),
    ) {
        let content = content_of(model);
        let hp = read_hparams(&content).unwrap();
        let sizing = Sizing {
            max_sequences: 2,
            kv_tokens: 2 * ctx,
            max_rows: 32,
        };
        let cpu = |range: LayerRange| {
            Engine::Cpu(super::super::cpu::without_qdq(|| {
                Transformer::load_range(
                    &content,
                    ctx,
                    &ExpertPlacement::Resident,
                    &sizing,
                    &stage_part(&hp, range),
                    true,
                )
                .unwrap()
            }))
        };
        let gpu = |range: LayerRange| {
            Engine::Gpu(without_qdq(|| {
                GpuTransformer::load_range(
                    &content,
                    ctx,
                    device,
                    &ExpertPlacement::Resident,
                    &sizing,
                    &stage_part(&hp, range),
                )
                .unwrap()
            }))
        };
        let n = hp.n_layer;
        let range = |first: usize, end: usize| LayerRange { first, end };
        let want = run_chain(&mut [gpu(LayerRange::whole(&hp))], steps, tokens);
        let check = |chain: &mut [Engine], what: String| {
            let got = run_chain(chain, steps, tokens);
            assert_eq!(got.len(), want.len(), "{label}: {what}");
            for (call, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_forward_within(g, w, tol, &format!("{label}: {what}, call {call}"));
            }
        };

        let cuts = super::super::split::legal_cuts(&hp);
        let (Some(&low), Some(&high)) = (cuts.first(), cuts.last()) else {
            return;
        };
        let heads: Vec<usize> = if label.starts_with("gemma4") {
            cuts.clone()
        } else {
            vec![cuts[cuts.len() / 2]]
        };
        for a in heads {
            check(
                &mut [gpu(range(0, a)), cpu(range(a, n))],
                format!("GPU 0..{a} then CPU {a}..{n}"),
            );
        }
        let pairs: Vec<(usize, usize)> = if label.starts_with("gemma4") {
            cuts.iter()
                .flat_map(|&a| cuts.iter().filter(move |&&b| a < b).map(move |&b| (a, b)))
                .collect()
        } else if low < high {
            vec![(low, high)]
        } else {
            Vec::new()
        };
        for (a, b) in pairs {
            check(
                &mut [cpu(range(0, a)), gpu(range(a, b)), cpu(range(b, n))],
                format!("CPU 0..{a}, GPU {a}..{b}, CPU {b}..{n}"),
            );
        }
    }

    /// A model cut into stages that run on the CPU and the GPU gives the
    /// logits of the model on one GPU, through the carry of each stage
    /// (the residual stream, Gemma 4's per-layer inputs, the K/V rows of the
    /// shared layers, the hyper-connection streams): dense, windowed, MoE,
    /// Gemma 4 (dense and mixture of experts), delta-net, latent-attention
    /// and hyper-connection models.
    #[test]
    fn gpu_stages_match_single_device() {
        let Some(device) = test_device() else {
            return;
        };
        let steps = sharded_steps();
        let tokens: Vec<Vec<u32>> = (0..2).map(|s| stream(s, 24)).collect();
        let input = (steps.as_slice(), tokens.as_slice());
        for spec in TinySpec::all() {
            check_stages(&write_spec(&spec), device, spec.arch, (32, 1e-4), input);
        }
        check_stages(
            &write_tiny_model_with(TinyOptions::default()),
            device,
            "gemma4",
            (32, 1e-4),
            input,
        );
        check_stages(
            &write_gemma4_moe(&TinyGemma4Moe::default()),
            device,
            "gemma4 moe",
            (32, 1e-4),
            input,
        );
        for (label, spec) in [("qwen35", tiny_qwen35()), ("qwen35moe", tiny_qwen35moe())] {
            check_stages(&write_qwen35(&spec), device, label, (32, 1e-4), input);
        }
        for (label, spec) in mistral4_variants() {
            check_stages(&write_mistral4(&spec), device, label, (32, 1e-4), input);
        }
        #[cfg(feature = "provider-local-deepseek41")]
        {
            let hyper_tokens: Vec<Vec<u32>> =
                vec![hyper_prompt(40), hyper_prompt(50)[10..].to_vec()];
            let hyper_steps = hyper_steps();
            for (label, spec) in hyper_variants().into_iter().take(1) {
                check_stages(
                    &write_deepseek41(&spec),
                    device,
                    label,
                    (HYPER_CTX, 1e-3),
                    (hyper_steps.as_slice(), hyper_tokens.as_slice()),
                );
            }
        }
    }

    /// `model` split across `devices[0]` and `devices[1]` equals the same
    /// model on `devices[0]` alone (to `tol` of the logits' scale: the
    /// shards sum two half-width partial products where the single device's
    /// matmul sums the whole inner dimension, so only the reduction order
    /// differs) and two sharded loads agree bit for bit (the host
    /// reduction adds in a fixed shard order). Also: the shards' pools are at
    /// least the single device's, and the split model reports its world.
    fn check_sharded(model: &TinyModel, devices: &[LocalDevice], tol: f32, label: &str) {
        const CTX: usize = 32;
        let content = content_of(model);
        let sizing = Sizing {
            max_sequences: 2,
            kv_tokens: 2 * CTX,
            max_rows: 16,
        };
        let load = |shards: &[LocalDevice]| {
            GpuTransformer::load_placed(
                &content,
                CTX,
                devices[0],
                shards,
                &ExpertPlacement::Resident,
                &sizing,
                &EngramCache::default(),
            )
            .unwrap()
        };
        let steps = sharded_steps();
        let tokens: Vec<Vec<u32>> = (0..2).map(|s| stream(s, 20)).collect();

        let mut single = load(&[]);
        assert_eq!(single.world(), 1, "{label}");
        let want = run_steps(&mut single, &steps, &tokens);
        let single_bytes = single.kv_pool_bytes();
        let layout = single.kv_layout().clone();
        drop(single);

        let mut split = load(&devices[1..2]);
        assert_eq!(split.world(), 2, "{label}");
        assert_eq!(split.kv_layout(), &layout, "{label}: same block layout");
        assert!(
            split.kv_pool_bytes() >= single_bytes,
            "{label}: the shards' pools hold at least the single device's"
        );
        let got = run_steps(&mut split, &steps, &tokens);
        drop(split);
        assert_eq!(got.len(), want.len(), "{label}");
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_forward_within(g, w, tol, &format!("{label} call {i}"));
        }

        // Determinism: the first sharded load tuned burn's kernels, so the
        // next two run the same kernels on the same data.
        let a = run_steps(&mut load(&devices[1..2]), &steps, &tokens);
        let b = run_steps(&mut load(&devices[1..2]), &steps, &tokens);
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert!(
                x.logits == y.logits && x.hidden == y.hidden,
                "{label}: call {i} differs between two sharded loads"
            );
        }
    }

    /// A model split across two devices equals the model on one: the tiny
    /// Gemma 4 (per-layer embeddings, shared K/V, sliding windows; its
    /// single KV head is replicated on both shards, the GQA variant divides
    /// its two) and every `TinySpec` the split rules allow (OLMo 2 and OLMoE
    /// have full-width Q/K norms, which a shard cannot compute alone). The
    /// dense specs' FFN width 96 is widened to 128, since a shard's FFN
    /// slice must be a multiple of 32 (a property of the tiny dimensions,
    /// not of the rule); the MoE specs' experts (64 wide) split as they are.
    /// With one device in `local { model { device ... } }`, both shards live on it.
    #[test]
    fn gpu_sharded_matches_single_device() {
        let Some(devices) = two_test_devices() else {
            println!(
                "SKIP: set `local {{ model {{ device ...; shards ... }} }}` in cuca-test.kdl to a GPU device (`shards` for the second)"
            );
            return;
        };
        for (label, options) in [
            ("gemma4 mqa", TinyOptions::default()),
            (
                "gemma4 gqa",
                TinyOptions {
                    n_head: 4,
                    n_kv_head: 2,
                    ..TinyOptions::default()
                },
            ),
        ] {
            check_sharded(&write_tiny_model_with(options), &devices, 1e-4, label);
        }
        let mut ran = Vec::new();
        for spec in TinySpec::all() {
            let arch = spec.arch;
            if spec.qk_norm_full {
                println!("SKIP {arch}: tensor parallelism rejects a full-width Q/K norm");
                continue;
            }
            let moe = spec.moe.is_some();
            let ff = if moe {
                spec.ff
            } else {
                spec.ff.div_ceil(64) * 64
            };
            let model = write_spec(&TinySpec { ff, ..spec });
            // Routing near-ties and the weighted expert sums add rounding
            // steps the dense models do not have.
            check_sharded(&model, &devices, if moe { 1e-3 } else { 1e-4 }, arch);
            ran.push(arch);
        }
        for must in ["llama", "qwen2", "qwen3", "phi3", "gemma3", "qwen3moe"] {
            assert!(ran.contains(&must), "{must} did not run: {ran:?}");
        }
    }

    /// Load a split of `model` that must fail with a tensor-parallelism
    /// configuration error naming `rule`. The rules are checked before any
    /// device is opened or weight read, so a missing GPU does not matter.
    fn assert_split_rejected(
        model: &TinyModel,
        shards: usize,
        experts: &ExpertPlacement,
        rule: &str,
    ) {
        use crate::provider::local::GpuAdapter;

        let device = test_devices()
            .first()
            .copied()
            .unwrap_or(LocalDevice::Vulkan(GpuAdapter::Default));
        let content = content_of(model);
        let e = GpuTransformer::load_placed(
            &content,
            32,
            device,
            &vec![device; shards],
            experts,
            &Sizing::single(32),
            &EngramCache::default(),
        )
        .err()
        .unwrap_or_else(|| panic!("a split with {shards} shards must be rejected ({rule})"));
        match &e {
            CucaError::Config(message) => assert!(
                message.starts_with("tensor parallelism: ") && message.contains(rule),
                "{message}"
            ),
            other => panic!("{rule}: expected a Config error, got {other:?}"),
        }
    }

    /// Each rule of the split fails the load with a `CucaError::Config` that
    /// names it (and the numbers it failed on).
    #[test]
    fn gpu_sharded_rejects_unsplittable_heads() {
        let resident = ExpertPlacement::Resident;
        let llama = TinySpec {
            ff: 128,
            ..TinySpec::llama()
        };
        // Heads that do not divide.
        // (F32 weights: three heads of 16 are 48 columns, not a Q4_0 block
        // multiple, which the tiny writer cannot quantize.)
        let heads = write_spec(&TinySpec {
            n_head: 3,
            n_kv_head: 1,
            weight_dtype: GgmlDType::F32,
            ..llama.clone()
        });
        assert_split_rejected(&heads, 1, &resident, "attention heads do not divide");
        // Three shards of four heads.
        assert_split_rejected(&write_spec(&llama), 2, &resident, "4 heads, 3 shards");
        // KV heads that neither divide nor replicate.
        let kv = write_spec(&TinySpec {
            n_head: 6,
            n_kv_head: 3,
            ..llama.clone()
        });
        assert_split_rejected(&kv, 1, &resident, "key/value heads");
        // A shard's query width off the 32-element blocks (1 head of 16).
        let narrow = write_spec(&TinySpec {
            n_head: 2,
            n_kv_head: 2,
            ..llama.clone()
        });
        assert_split_rejected(&narrow, 1, &resident, "query width");
        // The tiny llama's FFN width 96 leaves 48 per shard.
        assert_split_rejected(
            &write_spec(&TinySpec::llama()),
            1,
            &resident,
            "dense FFN width",
        );
        // Full-width Q/K norms.
        assert_split_rejected(
            &write_spec(&TinySpec::olmo2()),
            1,
            &resident,
            "full-width Q/K norm",
        );
        // Recurrent layers.
        assert_split_rejected(&write_qwen35(&tiny_qwen35()), 1, &resident, "delta-net");
        // Latent attention.
        assert_split_rejected(
            &write_mistral4(&TinyMistral4::default()),
            1,
            &resident,
            "multi-head latent attention",
        );
        // Hyper-connections, compressed sparse attention and engram.
        #[cfg(feature = "provider-local-deepseek41")]
        assert_split_rejected(
            &write_deepseek41(&TinyDeepseek41::default()),
            1,
            &resident,
            "hyper-connection residual streams",
        );
        // Tiered experts.
        let tiered = ExpertPlacement::Tiered(ExpertTiers {
            ram_bytes: 0,
            device_bytes: 1 << 20,
            loader_threads: 1,
            warm_from: None,
        });
        assert_split_rejected(
            &write_spec(&TinySpec::qwen3moe()),
            1,
            &tiered,
            "tiered experts",
        );
    }

    /// The sum over shards is added in shard order on the host and comes
    /// back on every shard's device (with NCCL, in any order).
    #[test]
    fn gpu_all_reduce_adds_in_shard_order() {
        let Some(mut locals) = two_test_devices() else {
            println!(
                "SKIP: set `local {{ model {{ device ... }} }}` in cuca-test.kdl to a GPU device"
            );
            return;
        };
        let first = locals[0];
        locals.resize(3, first);
        let devices: Vec<Device> = locals.iter().map(|d| open_device(*d).unwrap()).collect();
        let collective = Collective::new(&locals, &devices);
        // (2^24 + 1) + 1 = 2^24 in f32, 2^24 + (1 + 1) = 2^24 + 2.
        let parts: Vec<Tensor<2>> = [16_777_216.0f32, 1.0, 1.0]
            .iter()
            .zip(&devices)
            .map(|(v, device)| Tensor::from_data(TensorData::new(vec![*v; 6], [2, 3]), device))
            .collect();
        let sums = collective.all_reduce_sum(parts).unwrap();
        assert_eq!(sums.len(), 3);
        for (s, (sum, device)) in sums.into_iter().zip(&devices).enumerate() {
            assert!(
                sum.device() == *device,
                "shard {s}: the sum is on its device"
            );
            let values = read_f32(sum, "the sum").unwrap();
            assert_eq!(values.len(), 6);
            for v in values {
                if collective.uses_nccl() {
                    assert!(v == 16_777_216.0 || v == 16_777_218.0, "{v}");
                } else {
                    assert_eq!(v, 16_777_216.0, "shard {s}");
                }
            }
        }
    }

    /// What a shard reads of every per-layer matrix of a tiny `phi3` model (fused
    /// QKV and gate-up, several row ranges per cut), Llama (separate
    /// projections) and Gemma 3 (one KV head, replicated) equals the rows
    /// and columns of the whole tensor read the plain way, at world 2 for
    /// both shards. The cut reads touch the file and the host only: the
    /// reader's device is never used.
    #[test]
    fn cut_reads_match_the_whole_tensor() {
        for spec in [
            TinySpec {
                ff: 128,
                ..TinySpec::phi3()
            },
            TinySpec {
                ff: 128,
                ..TinySpec::llama()
            },
            TinySpec {
                ff: 128,
                ..TinySpec::gemma3()
            },
        ] {
            let model = write_spec(&spec);
            let content = content_of(&model);
            let hp = read_hparams(&content).unwrap();
            let device = Device::default();
            let mut reader = WeightReader::open(&content, &device, None);
            let matrices: Vec<(String, usize, usize)> = content
                .tensor_infos
                .iter()
                .filter_map(|(name, info)| match info.shape.dims() {
                    [rows, cols] => Some((name.clone(), *rows, *cols)),
                    _ => None,
                })
                .collect();
            let mut cut_weights = 0;
            for shard in 0..2 {
                let tp = Tp { world: 2, shard };
                for (tensor, rows, cols) in &matrices {
                    let (rows, cols) = (*rows, *cols);
                    let Some((il, part)) = tp::block_part(tensor) else {
                        continue;
                    };
                    let layout = LayerLayout::read(&hp, il, &hp.layers[il], &content).unwrap();
                    let cut = tp::part_cut(&hp, &layout, il, part, (rows, cols), tp);
                    let dtype = reader.read(tensor, &[rows, cols]).unwrap();
                    let whole = decode_rows(dtype, &reader.buf, cols);
                    let (held, bytes) = reader.cut_bytes(tensor, (rows, cols), &cut).unwrap();
                    assert_eq!(held, dtype, "{} {tensor}", spec.arch);
                    let want: Vec<f32> = cut
                        .rows
                        .iter()
                        .flat_map(|r| r.clone())
                        .flat_map(|row| {
                            whole[row * cols..(row + 1) * cols][cut.cols.clone()].to_vec()
                        })
                        .collect();
                    assert_eq!(want.len(), cut.n_rows() * cut.cols.len());
                    assert_eq!(
                        decode_rows(held, &bytes, cut.cols.len()),
                        want,
                        "{} shard {shard} {tensor} {cut:?}",
                        spec.arch
                    );
                    if !cut.is_whole(rows, cols) {
                        cut_weights += 1;
                    }
                }
            }
            assert!(cut_weights > 0, "{}: nothing was cut", spec.arch);
            // A cut outside the matrix is an error, not a panic.
            let outside = Cut::rows_only(0..1000, 64);
            assert!(
                reader
                    .cut_bytes("blk.0.attn_output.weight", (64, 128), &outside)
                    .is_err()
            );
        }
    }
}
