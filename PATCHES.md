# CPU performance patches for ik_llama.cpp

CPU-side patches on top of ik_llama.cpp `c9643aeb` (2026-11-27). My own patches are free to take, rewrite or submit under your own name, no attribution needed. Two are other people's work under MIT; please credit them: NUMA weight/KV mirroring (mikechambers84, rebased by sultanqasim) and the qwen35 pre-tokenizer split (Kabir Potdar, ggml-org/llama.cpp#22110). I will not maintain these branches or turn them into PRs.

**AI disclosure:** the investigation, patches and benchmarks were done by an AI agent (Claude Code) on my machines, under my direction. I run these builds daily but have not re-derived the analysis myself. Test on your own hardware.

## Branches

- `cpu-perf-c9643aeb`: 23 patches, none NUMA-specific; each is useful on its own.
- `numa-mirror-c9643aeb`: `cpu-perf-c9643aeb` + NUMA mirroring, expert row placement and the token-generation patches built on the mirror's barrier and MoE split (14 commits). 34-37 also help single-socket machines but need 29 and 32.
- Older snapshots (`*-8d50c6ff`, `*-41d123e9`, `*-06a141f3`) are kept as `archive/*` tags. Snapshots are never rebased.

Marks: **rewrite** = my own review found a simpler form I have not done; **fix** = a small known bug. Full text for patches 1-14 and the NUMA ones is in [PATCHES.md at archive/numa-mirror-8d50c6ff](https://github.com/RefiniX/ik_llama.cpp/blob/archive/numa-mirror-8d50c6ff/PATCHES.md), for the newer ones in the commit messages.

Output check: the source of `numa-mirror-c9643aeb` is identical to my daily build minus the three PRs listed at the end (and my fix on top of one of them). On the EPYC box the daily build's Qwen3.8 output is byte-identical to plain `c9643aeb`; on the Xeon box KL < 0.0001 against plain `c9643aeb` (plain upstream changes its own rounding with `GGML_EXPERT_CHUNKING`). `cpu-perf-c9643aeb` is a subset; it builds, but was not run separately.

Two machines; numbers are per patch (A/B or isolated benchmark):
- **Xeon**: 2x Xeon Gold 5220 (18 cores each, AVX-512 VNNI, 6x DDR4-2666 per socket), `-t 32`, most with the NUMA mirror.
- **EPYC**: 1x EPYC 9555 (Zen 5, 64 cores, 8 CCDs, 6x DDR5-6400, one NUMA node), `-t 64`, `OMP_PROC_BIND=close OMP_PLACES=cores`.

## cpu-perf-c9643aeb

| # | commit | what | measured | notes |
|---|---|---|---|---|
| 1 | `llama : bound per-sequence KV cell scans to the used range` | `seq_rm` / `seq_pos_max` etc. stop at the cache's `used_max` (#2964) instead of scanning all `-c` cells | Xeon, Qwen3.6 MTP, `-c 262144`: 30.3 -> 35.4 t/s | now uses upstream's mark instead of its own |
| 2 | `ggml : flush denormals to zero in CPU compute threads on x86` | FTZ/DAZ in compute threads | Xeon: image encoding x1.8-3.5, prompt +8% | **rewrite:** merge with 7 into one save/set/restore |
| 3 | `sampling : skip the full vocab sort when nothing truncates the candidates` | no full sort when `top_k <= 0` | Xeon, gpt-oss top_k 0: 14.5 -> 17.0 t/s | mainline's `do_sort` flag is simpler |
| 4 | `ggml : quantize few src1 rows on one thread` | fewer rows than threads: one thread quantizes, no cache-line ping-pong | Xeon, Qwen3.6 x1.04 (MTP x1.08) | **rewrite:** one-line split change |
| 5 | `unicode : port the Qwen3.5 pre-tokenizer split from mainline` | no `std::regex` compile per tokenization | sampler init per MTP round 0.93 ms -> 16 us | port of mainline #22110 |
| 6 | `server : create interval context checkpoints during speculative decoding` | checkpoints during MTP generation too | divergence near the end reprocesses ~50 instead of ~1590 tokens | **fix:** move the alignment check after the early return |
| 7 | `ggml : restore the caller's MXCSR after a graph is computed` | fix for 2 | - | **rewrite:** see 2 |
| 8 | `iqk : run the indexer top-k of several query rows on separate threads` | Qwen3.8 QSA top-k per row on its own thread | Xeon, with 9, MTP: 64k 13.5 -> 16.8 t/s | |
| 9 | `iqk : spread the per-row calls of the indexed flash attention over the threads` | indexed sparse FA split over all threads | see 8 | **fix:** chunk only for 8/12 heads |
| 10 | `llama : copy large state tensors on several threads when saving or restoring into memory` | checkpoint / prompt-cache copies through `ggml_parallel_host_copy` (#3006) | Xeon, Qwen3.8 checkpoint save 32 -> 6 ms | was its own thread pool before #3006 |
| 11 | `server : reuse an evicted checkpoint's buffer and do not zero new ones` | no zero-fill before overwrite | with 10: creation 97 -> 20 ms | **rewrite:** use ik's `no_init<T>` |
| 12 | `ggml : keep the barrier counters on their own cache lines` | as mainline #9598 | within noise | |
| 13 | `server : share checkpoint data between a slot and its prompt-cache copies` | prompt cache shares checkpoint data instead of copying (mainline #30137's approach) | Xeon, Qwen3.8 cache save 96-150 -> 50 ms (worst 3047 -> 671) | |
| 14 | `iqk : AVX-512 IQ4_XS_R8 x Q8_K kernel that keeps the AVX2 results` | single-token kernels went to AVX2 (tuned on Zen) | Xeon, with 15: Qwen3.8 x1.07, Qwen3.6 x1.04, Gemma 4 x1.05 | bit-identical |
| 15 | `iqk : AVX-512 single-row kernels for Q4_K/Q5_K/Q6_K R4, Q4_0/MXFP4/Q8_0 R8 that keep the AVX2 results` | same, other repacked types | see 14 (gpt-oss x1.01) | bit-identical |
| 16 | `iqk : AVX-512 Q2_K_R4 x Q8_K kernel that keeps the AVX2 results` | same, Q2_K | kernel x1.2-1.4, not visible in the server | bit-identical |
| 17 | `iqk : AVX-512 kernel for Q6_K that is not repacked x Q8_2_X4, same results as AVX2` | same, plain Q6_K | as 16 | bit-identical |
| 18 | `common : take top_k straight from the logits when nothing before it needs the full vocabulary` | no copy of the whole vocab into a candidate array per token | Xeon, Qwen3.6 / Gemma 4 x1.04, Qwen3.8 x1.02 | #3001 (in this base) does the same for the greedy pick; this covers top_k > 1; bit-identical |
| 19 | `iqk : AVX-512 activation quantization (Q8_K, Q8_K32, Q8_2_X4, Q8_1_X4) with the AVX2 results` | activation quantization before matmuls in AVX-512 | Xeon, Qwen3.8 x1.014 | bit-identical; Q8_2_X4 only x1.1 (scalar per-32 scales) |
| 20 | `iqk : split small mat-vecs of non-repacked types evenly over the threads` | `Nx/nth < 32` no longer leaves most threads idle | EPYC, Qwen3.8 x1.02 (one 64-row matrix: 20 -> 64 threads) | bit-identical |
| 21 | `iqk : larger row tiles for small matrices with many tokens` | prompt tiles: the largest of 64 / 32 rows that still gives each thread two tiles | EPYC, prompt x1.02-1.027 | bit-identical |
| 22 | `iqk : fused indexer top-k, select the cells of a query row on all threads` | Qwen3.8 QSA cell selection split over all threads; default mode refines the boundary bucket, ties pick the larger index | EPYC, Qwen3.8 32k generation 34.6 -> 42.1 t/s, MTP 35.7 -> 40.5 | output differs (tie rule); KL against full attention unchanged (0.0734 vs 0.0735); `IQK_INDEXER_TOPK=0` restores the old path |
| 23 | `server : flag only the sampled prompt row when the MTP target keeps every hidden row` | with MTP, prompt processing asks for one logits row; new `llama_model_mtp_hidden_all_rows` (QWEN35 / QWEN35MOE / QWEN4EXP); also fixes the first draft reading the wrong hidden row | 16k prompt: Xeon Qwen3.6 x1.16, EPYC Qwen3.8 x1.10 | output differs from upstream only through the corrected first draft |

## numa-mirror-c9643aeb (adds)

| # | commit | what | measured | notes |
|---|---|---|---|---|
| 24 | `numa : NUMA weight/KV mirroring (Mike Chambers' implementation)` | one weight copy per node, threads pinned per node | Xeon, Qwen3.6-class: +30-60% vs interleave | use `--numa mirror --numa-mirror weights`; includes the team size for `ggml_parallel_host_copy` (#3006); **rewrite:** drop KV mirroring, ~250-line weights-only version |
| 25 | `numa : add --numa-mirror dense for models that do not fit twice` | mirror only tensors every token reads in full | Xeon, Qwen3.8 x1.17, gpt-oss x1.23 | **rewrite:** select by graph use, not name |
| 26 | `numa : mirror the output projection of tied-embedding models with --numa-mirror dense` | include Gemma's tied output | Xeon, Gemma 4 dense x1.04 | compatible with #2976 (in this base); unneeded after 25's rewrite |
| 27 | `numa : place routed expert rows on the node whose threads compute them (experimental)` | one expert copy, rows placed where they are computed | Xeon, with dense: Qwen3.8 x1.32, gpt-oss x1.46 | `MPOL_BIND`, assumes `-t == -tb`, 2 nodes only |
| 28 | `numa : select expert row placement with --numa-mirror rows / shard instead of an env var` | `rows`, `shard` = `dense,rows` | Xeon, gpt-oss dense -> shard x1.27 | should become its own flag |
| 29 | `ggml : dissemination barrier for the NUMA-pinned token generation path` | log2(nth)-round barrier, 2.8 -> 1.1 us | Xeon, Qwen3.8 x1.07 | **does not build on Windows**; **rewrite:** general barrier |
| 30 | `ggml : fuse small token-generation nodes (...)` | idle threads compute small matrices; two element-wise fusions | x1.03 together | MULTI_ADD+SCALE partly superseded by #2957 (in this base) for Qwen3.8's hc mix; still used by its QSA pooling |
| 31 | `ggml : quantize a large few-row src1 on the first 4 threads` | big few-row inputs quantized by 4 threads | B=6 -4.5% time | **rewrite:** fold into 4 |
| 32 | `iqk : split the fused MoE up/gate evenly, rotate it per expert, masked SiLU tail` | even split, no idle threads | B=1 -3.9% time | uses mirror functions |
| 33 | `ggml : split single-row element-wise ops across threads, results unchanged` | ADD, MULTI_ADD, FMA, SOFTCAP etc. no longer on thread 0 only | Gemma 4, Qwen3.8 (no MTP) x1.015 | needs 30 |
| 34 | `ggml : dissemination barrier on a machine with a single NUMA node` | 29's barrier without `--numa mirror`; spins 100k times, then yields | EPYC, Qwen3.8 generation x1.09 | `GGML_NUMA_BARRIER=off` disables |
| 35 | `ggml : optional two-level dissemination barrier per last-level-cache group` | `GGML_BARRIER_GROUP=G`: G threads sharing an L3 sync first | EPYC, G=8 x1.01 | off by default; needs pinned threads |
| 36 | `ggml : one-token MoE, split the rows of all selected experts evenly` | concatenated rows of the selected experts split evenly instead of per expert | EPYC x1.04 | tells 37 which rows each thread will read |
| 37 | `ggml : prefetch the next weights while waiting at the barrier` | a waiting thread prefetches its rows of the next matrix (n_batch <= 3) | EPYC, Qwen3.8 generation x1.09, MTP n6 +2% | `GGML_PF=0` disables; not measured on the Xeon box |

29-33 together in the server: Qwen3.8 x1.14 (MTP x1.16), Qwen3.6 x1.08, Gemma 4 x1.13, gpt-oss x1.03 (Xeon). 34-37 were measured only on the EPYC box; on multi-node mirror 34 and 36 do not change behaviour and 37 reads the node-local copy.

## Dropped since 06a141f3 (upstream now has it)

| old patch | upstream |
|---|---|
| `llama : multi-threaded per-step recurrent state restore on CPU` | #3006 (parallel recurrent-state restore) |
| `iqk : split KV across threads for small-batch CPU flash attention` | #3005 (GQA split-K for 2..7 query tokens) |
| `sampling : apply repetition penalties only to penalized tokens` | #3001 (penalties on the window only) |
| own high-water mark in 1 | #2964 (`used_max`) |
| own thread pool in 10 | #3006 (`ggml_parallel_host_copy`) |

Old descriptions are under the `archive/*` tags.

## Not included: other people's open PRs in my daily build

- ikawrakow/ik_llama.cpp#2873: avoid the integer division in `DataInfo::src1_row`
- ikawrakow/ik_llama.cpp#2654: real bilinear upscale on CPU (Qwen-VL position embedding)
- ikawrakow/ik_llama.cpp#2655: causal mask for M-RoPE images by (t, y, x). With #2924's fast KQ-mask fill (in this base) images become non-causal again in prompt batches; my build adds a fix that compares (y, x) in the fast fill.

Build:
- Xeon: `cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_IQK_FA_ALL_QUANTS=ON -DGGML_EXPERT_CHUNKING=OFF -DGGML_USE_I32GATHER=ON`, run with `numactl --interleave=all ... --numa mirror --numa-mirror weights` (or `shard` for models that do not fit twice).
- EPYC: the same with `-DGGML_EXPERT_CHUNKING=ON -DGGML_USE_I32GATHER=OFF`, run with `OMP_PROC_BIND=close OMP_PLACES=cores GGML_BARRIER_GROUP=8` and `-rtr`.
