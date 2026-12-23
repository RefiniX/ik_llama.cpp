# CPU performance patches for ik_llama.cpp

36 CPU-side patches on top of ik_llama.cpp `4b410dc1` (2026-12-22). My own patches are free to take, rewrite or submit under your own name, no attribution needed. One is other people's work under MIT; please credit it: the qwen35 pre-tokenizer split (Kabir Potdar, ggml-org/llama.cpp#22110). I will not maintain this branch or turn it into PRs.

**AI disclosure:** the investigation, patches and benchmarks were done by an AI agent (Claude Code) on my machines, under my direction. I run these patches daily but have not re-derived the analysis myself. Test on your own hardware.

## Branch and older versions

- `cpu-perf-4b410dc1`: this branch. For machines with one NUMA node. It builds and runs on multi-node machines, where patches 12 and 26 switch themselves off.
- NUMA mirroring is gone. ik_llama.cpp now has its own `--numa shard` (#3134, #3194, #3216); use that on two-socket machines. My last mirror version is the tag `archive/numa-mirror-c9643aeb`.
- Older versions are the `archive/*` tags listed under [History](#history); their branches are deleted.

Two machines; numbers are per patch (A/B or isolated benchmark), most of them measured on an older base:
- **Xeon**: 2x Xeon Gold 5220 (18 cores each, AVX-512 VNNI, 6x DDR4-2666 per socket), `-t 32`, most with the NUMA mirror this branch no longer has.
- **EPYC**: 1x EPYC 9555 (Zen 5, 64 cores, 8 CCDs, 6x DDR5-6400, one NUMA node), `-t 64`, `OMP_PROC_BIND=close OMP_PLACES=cores`.

## This branch against plain `4b410dc1`

Qwen4-35B-A3B UD-IQ4_XS on one socket of the Xeon (`numactl --cpunodebind=0`, `-t 16 -rtr`, KV q8_0), two loads each in the order old, new, new, old; the two loads agreed within 1%:

| | `4b410dc1` | this branch | |
|---|---|---|---|
| generation, no MTP | 26.7 t/s | 29.2 t/s | x1.09 |
| generation, MTP n1 | 30.0 t/s | 34.0 t/s | x1.13 |
| 16k prompt | 181 t/s | 212 t/s | x1.17 |
| generation after the 16k prompt, MTP n1 | 22.9 t/s | 29.1 t/s | x1.27 |
| encoding one 724 px image | 35.2 s | 8.5 s | x4.1 |

Output, temperature 0:
- Text without MTP, short and 16k prompts: identical, including the top-5 probabilities.
- With MTP the text can differ, by about as much as plain upstream differs from itself with MTP on and off (28 corrects the first draft).
- Images: the answer can differ because of 2 alone; without 2 it is identical to upstream on a fresh server. Plain upstream also answers the same image differently after another request; 36 fixes that.

The EPYC was not measured with this version.

## Patches

`#` is the position on this branch, `id` my running number across all versions (0001-0056; a letter marks a part split off later). ~~Struck~~ = upstream now does the same or better; the notes say since when (merge date) and by which PR. Rows with `-` as `#` are not on this branch.

| # | id | commit | what | measured | notes |
|---|---|---|---|---|---|
| 1 | 0001 | `llama : bound per-sequence KV cell scans to the used range` | `seq_*` functions stop at the used part of the cache instead of scanning all `-c` cells | Xeon, Qwen3.6 MTP, `-c 262144`: 30.3 -> 35.4 t/s | |
| - | 0002 | ~~`llama : multi-threaded per-step recurrent state restore on CPU`~~ | SSM state restore after a rejected draft on several threads | Xeon: restore 18.3 -> 2.1 ms | **superseded** 2026-11-26 by [#3006](https://github.com/ikawrakow/ik_llama.cpp/pull/3006) |
| - | 0003 | ~~`iqk : split KV across threads for small-batch CPU flash attention`~~ | 2-16 query rows no longer read the whole KV per head | Xeon: attention at 32k, batch of 5: x0.45 time | **superseded** 2026-11-26 by [#3005](https://github.com/ikawrakow/ik_llama.cpp/pull/3005) |
| - | 0004 | ~~`sampling : apply repetition penalties only to penalized tokens`~~ | one lookup per window token instead of per vocab entry | Xeon, presence 1.5: 38.8 -> 46.7 t/s | **superseded** 2026-11-27 by [#3001](https://github.com/ikawrakow/ik_llama.cpp/pull/3001) |
| 2 | 0005 | `ggml : flush denormals to zero in CPU compute threads on x86` | FTZ/DAZ in compute threads | Xeon: image encoding x1.8-3.5, prompt +8% | values below 1.2e-38 become 0, as on GPUs; image answers can change |
| - | 0006 | ~~`sampling : skip the full vocab sort when nothing truncates the candidates`~~ | no full sort when `top_k <= 0` | Xeon, gpt-oss top_k 0: 14.5 -> 17.0 t/s | **superseded** 2026-12-22 by [#3277](https://github.com/ikawrakow/ik_llama.cpp/pull/3277) |
| 3 | 0007 | `ggml : quantize few src1 rows on one thread` | fewer rows than threads: one thread quantizes, no cache-line ping-pong | Xeon, Qwen3.6 x1.04 (MTP x1.08) | |
| 4 | 0008 | `unicode : port the Qwen3.5 pre-tokenizer split from mainline` | no `std::regex` compile per tokenization | sampler init per MTP round 0.93 ms -> 16 us | mainline #22110 |
| 5 | 0009 | `server : create interval context checkpoints during speculative decoding` | checkpoints during MTP generation too | divergence near the end reprocesses ~50 instead of ~1590 tokens | |
| 6 | 0010 | `ggml : restore the caller's MXCSR after a graph is computed` | fix for 2 | - | |
| 7 | 0011 | `iqk : run the indexer top-k of several query rows on separate threads` | QSA top-k per row on its own thread | Xeon, Qwen3.8, with 8, MTP: 64k 13.5 -> 16.8 t/s | ungrouped scores only; grouped ones: 34 |
| 8 | 0012 | `iqk : spread the per-row calls of the indexed flash attention over the threads` | indexed sparse FA split over all threads | see 7 | |
| 9 | 0013 | `llama : copy large state tensors on a few threads when saving or restoring into memory` | checkpoint / prompt-cache copies on several threads | Xeon, Qwen3.8 checkpoint save 32 -> 6 ms | with 29 |
| 10 | 0014 | `server : reuse an evicted checkpoint's buffer and do not zero new ones` | no zero-fill before overwrite | with 9: creation 97 -> 20 ms | adapted to the `lcp` eviction of #3215 |
| 11 | 0028 | `server : share checkpoint data between a slot and its prompt-cache copies` | prompt cache shares checkpoint data instead of copying | Xeon, Qwen3.8 cache save 96-150 -> 50 ms (worst 3047 -> 671) | mainline #30137's approach |
| - | 0015 | ~~`numa : NUMA weight/KV mirroring (Mike Chambers' implementation)`~~ | one weight copy per node, threads pinned per node | Xeon, Qwen3.6-class: +30-60% vs interleave | **superseded** 2026-12-16 by [#3134](https://github.com/ikawrakow/ik_llama.cpp/pull/3134) and [#3194](https://github.com/ikawrakow/ik_llama.cpp/pull/3194), 2026-12-22 [#3216](https://github.com/ikawrakow/ik_llama.cpp/pull/3216) (`--numa shard`) |
| - | 0016 | ~~`numa : add --numa-mirror dense for models that do not fit twice`~~ | mirror only tensors every token reads in full | Xeon, Qwen3.8 x1.17, gpt-oss x1.23 | as 0015 |
| - | 0017 | ~~`numa : mirror the output projection of tied-embedding models with --numa-mirror dense`~~ | include Gemma's tied output | Xeon, Gemma 4 dense x1.04 | as 0015 |
| - | 0018 | ~~`numa : place routed expert rows on the node whose threads compute them (experimental)`~~ | one expert copy, rows placed where they are computed | Xeon, with 0016: Qwen3.8 x1.32, gpt-oss x1.46 | as 0015 |
| - | 0019 | ~~`numa : select expert row placement with --numa-mirror rows / shard instead of an env var`~~ | `rows`, `shard` = `dense,rows` | Xeon, gpt-oss dense -> shard x1.27 | as 0015 |
| 12 | 0020, 0037, 0038 | `ggml : dissemination barrier on a machine with a single NUMA node` | log2(nth)-round barrier, 2.2 -> 1.2 us with 64 threads | EPYC, Qwen3.8 generation x1.09 | rewritten without the mirror code; not on Windows; `GGML_DISSEM_BARRIER=0` disables, `GGML_BARRIER_GROUP=8` syncs each 8-core CCD first (x1.01, needs pinned threads) |
| 13 | 0021 | `ggml : fuse small token-generation nodes (...)` | idle threads compute small matrices; two element-wise fusions | Xeon x1.03 together | |
| 14 | 0022 | `ggml : quantize a large few-row src1 on the first 4 threads` | big few-row inputs quantized by 4 threads | Xeon, batches of 6: -4.5% time | |
| 15 | 0023 | `iqk : split the fused MoE up/gate evenly, rotate it per expert, masked SiLU tail` | even split, no idle threads | Xeon, one token: -3.9% time | SiLU tail values differ from upstream in the last bits |
| - | 0024 | `iqk : avoid the integer division in DataInfo::src1_row` | no `idiv` per src1 column in MoE products | - | not on this branch: open PR [#2873](https://github.com/ikawrakow/ik_llama.cpp/pull/2873) by moroznah |
| - | 0025 | ~~`ggml : real bilinear upscale on CPU`~~ | was nearest-neighbour; Qwen-VL position embeddings | - | **superseded** 2026-12-01 by [#3028](https://github.com/ikawrakow/ik_llama.cpp/pull/3028); was [#2654](https://github.com/ikawrakow/ik_llama.cpp/pull/2654) by WestWaters, still open |
| - | 0026 | `kv cache : causal mask for M-RoPE images by (t, y, x)` | image tokens that share a position no longer see later ones | - | not on this branch: open PR [#2655](https://github.com/ikawrakow/ik_llama.cpp/pull/2655) by WestWaters |
| 16 | 0027 | `ggml : keep the barrier counters on their own cache lines` | as mainline #9598 | within noise | |
| - | 0029 | `kv cache : keep the (t, y, x) image mask in the fast KQ mask fill` | my fix for 0026 on top of #2924 | - | not on this branch: only needed with 0026 |
| 17 | 0030 | `iqk : AVX-512 IQ4_XS_R8 x Q8_K kernel that keeps the AVX2 results` | single-token kernels went to AVX2 | Xeon, with 18: Qwen3.8 x1.07, Qwen3.6 x1.04, Gemma 4 x1.05 | bit-identical |
| 18 | 0031 | `iqk : AVX-512 single-row kernels for Q4_K/Q5_K/Q6_K R4, Q4_0/MXFP4/Q8_0 R8 that keep the AVX2 results` | same, other repacked types | see 17 (gpt-oss x1.01) | bit-identical |
| 19 | 0032 | `ggml : split single-row element-wise ops across threads, results unchanged` | ADD, MULTI_ADD, FMA, SOFTCAP etc. no longer on thread 0 only | Xeon, Gemma 4, Qwen3.8 (no MTP) x1.015 | bit-identical |
| 20 | 0033 | `iqk : AVX-512 Q2_K_R4 x Q8_K kernel that keeps the AVX2 results` | same as 17, Q2_K | kernel x1.2-1.4, not visible in the server | bit-identical |
| 21 | 0034 | `iqk : AVX-512 kernel for Q6_K that is not repacked x Q8_2_X4, same results as AVX2` | same as 17, plain Q6_K | as 20 | bit-identical |
| 22 | 0035 | `common : take top_k straight from the logits when nothing before it needs the full vocabulary` | no copy of the whole vocab into a candidate array per token | Xeon, Qwen3.6 / Gemma 4 x1.04, Qwen3.8 x1.02 | bit-identical |
| 23 | 0036 | `iqk : AVX-512 activation quantization (Q8_K, Q8_K32, Q8_2_X4, Q8_1_X4) with the AVX2 results` | activation quantization before matmuls in AVX-512 | Xeon, Qwen3.8 x1.014 | bit-identical |
| 24 | 0039 | `iqk : split small mat-vecs of non-repacked types evenly over the threads` | small matrices no longer leave most threads idle | EPYC, Qwen3.8 x1.02 | bit-identical |
| 25 | 0040 | `ggml : one-token MoE, split the rows of all selected experts evenly` | concatenated rows of the selected experts split evenly instead of per expert | EPYC x1.04 | `GGML_MOE_FLAT=0` disables |
| 26 | 0041 | `ggml : prefetch the next weights while waiting at the barrier` | a waiting thread prefetches its rows of the next matrix (batches of up to 3 tokens) | EPYC, Qwen3.8 generation x1.09, MTP n6 +2% | needs 12; `GGML_PF=0` disables |
| 27 | 0042 | `iqk : larger row tiles for small matrices with many tokens` | larger prompt tiles that still give each thread two | EPYC, prompt x1.02-1.027 | bit-identical |
| - | 0043 | ~~`iqk : fused indexer top-k, select the cells of a query row on all threads`~~ | Qwen3.8 QSA cell selection split over all threads | EPYC, Qwen3.8 at 32k: 34.6 -> 42.1 t/s | **superseded** 2026-12-12 by [#3128](https://github.com/ikawrakow/ik_llama.cpp/pull/3128); 34 is a small addition to it |
| 28 | 0044 | `server : flag only the sampled prompt row when the MTP target keeps every hidden row` | with MTP, prompt processing asks for one logits row; also fixes the first draft reading the wrong hidden row | 16k prompt: Xeon Qwen3.6 x1.16, EPYC Qwen3.8 x1.10 | output differs from upstream only through the corrected first draft |
| 29 | 0044a | `llama : run the state-copy batch with ggml_parallel_host_copy` | 9 on upstream's helper instead of its own threads | - | |
| - | 0044b | ~~`numa : pass the team size to set_numa_thread_affinity in ggml_parallel_host_copy`~~ | fix for 0015 | - | as 0015 |
| - | 0045 | ~~`glm5next: keep pooled DSA indexer keys in the cache and pool only what changed`~~ | sparse decode cost no longer grows with the whole cache | EPYC VM, GLM-5.3, MTP n2: 16k x1.13, 64k x1.51 | **superseded** 2026-12-11 by [#3131](https://github.com/ikawrakow/ik_llama.cpp/pull/3131); never published here |
| - | 0046 | `mtmd: add GLM-5.3-Flash vision (glm5v)` | image input for GLM-5.3-Flash | - | not on this branch: a port of [mainline #27773](https://github.com/ggml-org/llama.cpp/pull/27773), not a speed patch |
| 30 | 0047 | `iqk FA: use the 2..7 token split-K path for MLA (one KV head) as well` | MTP verification of MLA models uses all threads | EPYC, GLM-5.3, context < 2048: verification 90.8 -> 83.5 ms | |
| 31 | 0048 | `ggml: rms_norm of a few wide rows: vectorized block sums over all threads` | wide single rows no longer on thread 0 only | EPYC, GLM-5.3 x1.03 | |
| 32 | 0049 | `qwen4exp: one matmul for weight pairs stored as one tensor` | one product instead of two for pairs stored together | EPYC VM, Qwen4-35B-A3B 55.7 -> 60.4 t/s (MTP 68.3 -> 71.8) | #3109 (in this base) covers part of it |
| - | 0050 | ~~`mtmd: zero-pad odd head sizes for CPU flash attention in the vision tower`~~ | 72-dim heads (Qwen-VL) no longer fall back to scalar code | Xeon, 2025 image tokens: 93 -> 13.9 s | **superseded** 2026-12-17 by [#3208](https://github.com/ikawrakow/ik_llama.cpp/pull/3208), 2026-12-21 [#3230](https://github.com/ikawrakow/ik_llama.cpp/pull/3230); never published here |
| - | 0051 | `common/peg: handle invalid utf-8 sequences in the AST` | a broken multi-byte character no longer leaks the reasoning into the answer | - | not on this branch: a port of [mainline #29161](https://github.com/ggml-org/llama.cpp/pull/29161), not a speed patch |
| 33 | 0052 | `server: save the slot when a new prompt would discard many of its tokens` | new option `-crsd N`: keeps both branches when an agent alternates between conversations with a shared prefix | switching back re-reads 205 instead of 5056 tokens | off by default |
| 34 | 0053 | `iqk: run the grouped indexer selection of each row on its own thread` | row r of a small batch is selected by thread r | EPYC VM, Qwen4 MTP: 32k x1.05, 150k x1.07 | same indices |
| 35 | 0054 | `llama, ggml-backend: cut host-side work between MTP decodes` | logits rows copied by several threads; the scheduler clears only used hash slots | Xeon, Qwen4 MTP x1.02 | bit-identical |
| 36 | 0055 | `llama: keep the PLE n-gram history in step with the cache` | **bug fix:** Qwen4 / Qwen3.8 could see n-grams of the previous request after an image or a cache restore | - | |
| - | 0056 | `ggml: give the float input of a small matrix product a single writer` | threads stop invalidating each other's copy of a shared input | Xeon, both sockets, Qwen4 MTP x1.045; EPYC no change | not on this branch: only helps with two sockets, nothing upstream replaces it |

## History

Each version is one commit per patch, rebased onto a newer ik_llama.cpp. The links open the PATCHES.md of that version, with the full description and measurements of its patches.

| ik_llama.cpp base | cpu-perf | NUMA mirror | what changed |
|---|---|---|---|
| `41d123e9` (2026-11-11) | [first version](https://github.com/RefiniX/ik_llama.cpp/blob/archive/cpu-perf-41d123e9/PATCHES.md) | [+NUMA](https://github.com/RefiniX/ik_llama.cpp/blob/archive/numa-mirror-41d123e9/PATCHES.md) | KV scans, denormals, sampling, state restore, checkpoints |
| `8d50c6ff` (2026-11-18) | [second](https://github.com/RefiniX/ik_llama.cpp/blob/archive/cpu-perf-8d50c6ff/PATCHES.md) | [+NUMA](https://github.com/RefiniX/ik_llama.cpp/blob/archive/numa-mirror-8d50c6ff/PATCHES.md) | indexer top-k, indexed flash attention, state copies; expert row placement, faster barrier |
| `06a141f3` (2026-11-19) | [third](https://github.com/RefiniX/ik_llama.cpp/blob/archive/cpu-perf-06a141f3/PATCHES.md) | [+NUMA](https://github.com/RefiniX/ik_llama.cpp/blob/archive/numa-mirror-06a141f3/PATCHES.md) | AVX-512 kernels, shared checkpoint data, top_k from the logits |
| `c9643aeb` (2026-11-27) | [fourth](https://github.com/RefiniX/ik_llama.cpp/blob/archive/cpu-perf-c9643aeb/PATCHES.md) | [+NUMA](https://github.com/RefiniX/ik_llama.cpp/blob/archive/numa-mirror-c9643aeb/PATCHES.md) | small-matrix splits, fused indexer top-k, MTP prompt logits; single-node barrier, prefetch |
| `4b410dc1` (2026-12-22) | this file | dropped | mirror removed, single-node parts moved here (12-15, 19, 25, 26), new 29-36 |

## Build

`cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_IQK_FA_ALL_QUANTS=ON`

On the EPYC I run with `OMP_PROC_BIND=close OMP_PLACES=cores GGML_BARRIER_GROUP=8` and `-rtr`.
