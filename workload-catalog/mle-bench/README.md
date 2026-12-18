# MLE Bench & RSI Bench Workloads

This catalog entry benchmarks LLM serving infrastructure under **autonomous Machine Learning Engineering (`MLE Bench`)** and **Recursive Self-Improvement AI R&D (`RSI Bench`)** agent workloads. Unlike interactive coding assistants with short turns and rapid human replies, ML engineering and AI R&D agents interleave **multi-hundred-to-multi-thousand-token script/kernel synthesis**, **large stdout/cross-validation/profiler observations**, **tree-search or parallel-hypothesis branching**, **occasional visual loss-curve/EDA inspection**, and **heavy-tail offline GPU execution pauses (4–60 s)** where active KV-cache blocks sit idle while competing sessions churn HBM.

## 1. Benchmark Suite Overview

| Profile | Path | Default Model | Mode | Primary Characteristics |
| :--- | :--- | :--- | :--- | :--- |
| **Mixed MLE + RSI (Default)** | [`inference-perf.yaml`](./inference-perf.yaml) | `Qwen/Qwen2.5-VL-72B-Instruct` (128k VLM) | `synthetic_agentic` (`ml_engineering_experiment` 55% + `ai_rd_self_improvement` 45%) | Balanced competition & AI R&D traffic; theme-scoped system head (`2,400` tok), depth-1 AIDE fan-out (`0.35`), occasional 720p plots (`image_probability: 0.30`, `max_retained_images: 3`, root-only), heavy-tail waits (`4–60 s`), mid-loop + cross-round compaction (`56k → 16k`), 3 × 15 min stages. |
| **MLE Bench** | [`profiles/mle-bench.yaml`](./profiles/mle-bench.yaml) | `Qwen/Qwen2.5-VL-72B-Instruct` (128k VLM) | `synthetic_agentic` (`ml_engineering_experiment`) | Kaggle-style ML competitions: depth-1 AIDE tree-search fan-out (`fanout_probability: 0.45`, `2–3` branch sub-agents), heavy script/EDA/ensemble tool payloads (`600–1,100` words) + synthesis decode, CV/stdout logs (`tool_result_tokens` mean `1,800`), occasional 720p EDA & loss-curve PNGs (`image_probability: 0.30`, `max_retained_images: 3`, root-only), waits (`4–60 s`), compaction (`56k → 16k`), 4 × 15 min stages. |
| **RSI Bench** | [`profiles/rsi-bench.yaml`](./profiles/rsi-bench.yaml) | `Qwen/Qwen3-Coder-30B-A3B-Instruct` (262k text) | `synthetic_agentic` (`ai_rd_self_improvement`) | Text-only autonomous AI R&D across data curation, model architecture, and GPU kernel optimization: `attempts_per_session: 3` parallel hypotheses sharing the byte-identical baseline repo prefix at $t = 0$ with `isolate_branch_failures: true`, heavy architecture/kernel tool payloads (`650–1,200` words) + reasoning decode (up to `10,000` tok), profiler/eval logs (`tool_result_tokens` mean `2,200`), waits (`4–60 s`), compaction (`64k → 18k`), 3 × 15 min stages. |
| **Real Trajectory Replay** | [`profiles/mle-bench-replay.yaml`](./profiles/mle-bench-replay.yaml) | `Qwen/Qwen2.5-VL-72B-Instruct` (128k VLM) | `agent_trajectory_replay` (`format: auto`) | Replays recorded Harbor ATIF v1.x or OpenAI/OpenHands/Inspect trajectories from `./traces/mle_bench` with `max_wait_ms: 60000`, `default_step_wait_ms: 15000`, `image_retention_window: 3`, deterministic fallback image synthesis (`synthesize_missing_images: true`), and `max_stage_duration: 1800` per stage. |

### Realized Workload Statistics (16-Session Offline Simulation)

All `config.json` metrics are derived from realized per-request graphs built over 16 sessions per synthetic profile (whitespace-tokenized prompt text + serialized tool catalog + retained 720p visual token estimates at `784` px/token = `1,176` tokens per image):

| Profile | Requests (16 sess) | Prompt Mean / Peak (wire + visual) | Output Mean (All / Tool / Text) | Prefill : Decode | Events / Session (Mean / Max) | Event-Cap Hits (`256`) | Compaction Firing |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `inference-perf.yaml` | 946 | 28,088 / 55,988 | 766 / 692 / 1,198 | 36.66× | 59.1 / 103 | 0 / 16 | 16 / 16 (33 events) |
| `profiles/mle-bench.yaml` | 1,079 | 27,415 / 57,368 | 682 / 610 / 1,110 | 40.22× | 67.4 / 134 | 0 / 16 | 16 / 16 (30 events) |
| `profiles/rsi-bench.yaml` | 1,330 | 36,642 / 64,588 | 1,046 / 845 / 2,701 | 35.04× | 83.1 / 122 | 0 / 16 | 16 / 16 (88 events) |

## 2. Workload Mechanics & Design Rationale

### AIDE-Style Tree-Search Sub-Agent Fan-Out (`MLE Bench`)
Autonomous ML competition agents such as AIDE explore solution trees rather than strictly linear chat threads: a root orchestrator establishes a leakage-free cross-validation baseline, branches 2–3 independent experimental paths (e.g., GBDT feature engineering vs. neural backbone fine-tuning vs. ensembling), awaits child completion reports, and synthesizes the strongest out-of-fold models.

- Modeled via `fanout_probability: 0.45` (`0.35` in `inference-perf.yaml`), `sub_agents_per_spawn: {type: uniform, min: 2, max: 3}`, `max_depth: 1`, and `max_events_per_session: 256` (avoiding artificial event-cap truncation while preserving deep per-branch loops).
- Each spawn emits parallel `dispatch_agent` calls and injects asynchronous child completion notifications back into the root transcript.
- **Disjoint sub-agent contexts & identities**: Every spawned sub-agent starts with a **fresh worker context** (disjoint from the parent orchestrator's accumulated EDA/training prefix; it shares only the theme-scoped worker system head and tool catalog) and receives its own `::sa:d1:sub<c>` suffix on `request_session_id`. Sub-agents remain text-only (`include_subagents: false`) so visual plot inspection stays concentrated on the root orchestrator.

### Parallel R&D Hypothesis Attempts (`RSI Bench`)
Autonomous AI R&D harnesses frequently launch $K$ parallel candidate hypotheses against an identical baseline repository snapshot, profiler report, and evaluation rubric — exploring orthogonal algorithmic or kernel ideas simultaneously before comparing ablation results.

- Modeled via `attempts_per_session: 3` in [`profiles/rsi-bench.yaml`](./profiles/rsi-bench.yaml).
- At $t = 0$, all 3 parallel root events emit **byte-identical** system prompts (`2,800` tokens, `system_head_scope: theme`) and baseline repo/profiler context, creating an authentic 3-way shared-prefix burst before each branch diverges along its own seeded tool loop.
- Setting `attempts_per_session > 1` automatically enables `isolate_branch_failures: true` on the `ReplayGraph`, ensuring a runtime failure in one hypothesis attempt cancels only its own causal descendants while sibling attempts finish cleanly.

### Session Affinity Headers (`session_token_header_key` vs `session_id_header_key`)
Every profile configures `api.session_token_header_key: x-session-token` alongside `system_head_scope: theme` (cross-session shared system head and tool catalog per theme):

- **`api.session_token_header_key` (`x-session-token`)**: Captures a **server-assigned** session token returned by the router (e.g., an EPP session-affinity plugin) in the `x-session-token` response header, stores it in a per-worker client map keyed locally by `request_session_id` (`<session_id>`, `<session_id>::sa:d1:sub<c>`, or `<session_id>::attempt:<idx>`), and echoes that server-assigned token back in `x-session-token` on subsequent requests of the same `request_session_id`. The `::attempt:<idx>` and `::sa:...` suffixes are **not** appended to the wire `x-session-token` value — they partition the client-side token table so sibling attempts and sub-agents each keep independent affinity tokens without conflating divergent KV suffixes.
- **`api.session_id_header_key` (optional)**: If your router expects a client-generated session key on the very first request at $t = 0$, pass `--api.session_id_header_key x-session-id` (or your gateway's header name) to transmit `request_session_id` (including `::attempt:<idx>` / `::sa:...`) directly on every request from $t = 0$.

### Heavy-Tail GPU Training & Evaluation Waits (Time-Horizon Compression)
Real ML engineering and AI R&D runs mix fast metadata/file checks (a few seconds) with multi-minute GPU training jobs and validation suites. Replaying multi-hour waits verbatim leaves inference clusters idle, while zeroing waits hides KV-cache eviction and TTL expiration.

- **Time-horizon compression** preserves full token-space fidelity while drawing `tool_call_latency_sec` from a clipped right-skewed lognormal over **4–60 seconds** (mean `10 s`, P90 `~20–22 s`, P99 `~46–49 s`, `max_wait_ms: 60000`).
- During each pause, `LoadType.TRACE_SESSION_REPLAY` awaits the causal dependency asynchronously and releases the worker semaphore permit so GPUs keep serving competing sessions, forcing real HBM KV-cache LRU eviction and testing CPU/NVMe/remote KV offloading.

### Heavy Code-Script Decode & Large Observation Growth
- **Authoring-heavy decode (OSL)**: Script, architecture, and kernel authoring tools carry `x-payload-tokens` sizes of **600–1,200 words** (`run_eda`, `write_training_script`, `ensemble_submissions`, `curate_training_data`, `edit_model_architecture`, `optimize_inference_kernel`, `submit_candidate`) so forced tool-call turns genuinely model full ML training scripts, diffs, and Triton/CUDA kernels rather than 200-token stubs. Combined with plain-text synthesis turns (`output_tokens_per_turn` up to `6,000–10,000` tokens), realized output averages `682–1,046` tokens across all requests (`610–845` tokens on tool calls alone).
- **Observation-driven KV growth (`tool_result_tokens`)**: Training epoch logs, 5-fold cross-validation tables, feature-importance dumps, PyTorch/Triton roofline profiler traces, and held-out validation reports drive steady prompt growth (`tool_result_tokens` mean `1,800–2,200`, max `5,500–7,000`).

### Occasional Multimodal EDA & Loss-Curve Inspection
In [`inference-perf.yaml`](./inference-perf.yaml) and [`profiles/mle-bench.yaml`](./profiles/mle-bench.yaml), the root orchestrator inspects `720p` (`1280×720`) PNG diagnostic plots (target histograms, fold calibration curves, training/validation loss curves) with:

- `image_probability: 0.30` (plots appear on roughly a quarter to a third of root steps rather than every shell/training step), `pin_resolution_per_session: true`, `include_subagents: false`, and `attachment: user_followup`.
- Runtime sliding-window retention via `max_retained_images: 3`: graph segments remain append-only so live assistant outputs are preserved intact across turns, and at replay time (`apply_image_retention`) images older than the newest 3 are replaced in-place with `[Earlier screenshot omitted from context window.]`, faithfully modeling both VLM vision-encoder prefill and wire-level KV-prefix invalidation.
- Because these configs emit images (and `profiles/mle-bench-replay.yaml` sets `image_retention_window: 3` with `synthesize_missing_images: true`), all three default to **`Qwen/Qwen2.5-VL-72B-Instruct`** (128k native VLM). Text-only `profiles/rsi-bench.yaml` defaults to **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** (262k native).

### Mid-Loop & Cross-Round Sawtooth Context Compaction
Long-horizon ML experiments cannot grow transcripts unboundedly across deep tool loops. `context_compaction` is evaluated **both mid-loop and at round boundaries** against accumulated prompt tokens (message text + serialized tool catalog + retained visual token estimates capped to `max_retained_images`):

- `inference-perf.yaml` and `profiles/mle-bench.yaml`: **`56k → 16k`** (realized peak `~56k–60k` tokens, well inside the 128k VLM window).
- `profiles/rsi-bench.yaml`: **`64k → 18k`** (realized peak `~65k–68k` tokens, well inside the 262k window).

This creates the characteristic **sawtooth KV-cache memory profile** of autonomous agents: sustained monotonic growth followed by an abrupt prefix reset and KV release.

### Real Trajectory Replay
[`profiles/mle-bench-replay.yaml`](./profiles/mle-bench-replay.yaml) replays recorded trajectories from `./traces/mle_bench` via `data.type: agent_trajectory_replay` (`format: auto`):

- Accepts **Harbor ATIF v1.x** (`trajectory.json`, including tool definitions, multimodal parts, and nested sub-agent trajectories) and **OpenAI / OpenHands / Inspect** JSON/JSONL chat message exports.
- Sets `max_wait_ms: 60000`, `default_step_wait_ms: 15000`, `image_retention_window: 3`, and `synthesize_missing_images: true` (requiring a VLM server such as `Qwen/Qwen2.5-VL-72B-Instruct`), with `max_stage_duration: 1800` guarding each count-bounded stage.
- For deterministic KV-cache / routing A/B parity tests, add `disable_output_substitution: true` under `data.agent_trajectory_replay` and `ignore_eos: true` under `server`.

## 3. Concurrency, KV-Pressure Sizing & `llm-d` Stress Vectors

### KV-Cache Pressure Sizing (`1.5–3×` Replica HBM KV Capacity)
To separate prefix-aware routing and tiered KV offloading from baseline serving without immediately OOM-thrashing at stage 0, size the highest concurrency stage so that total live + idle-waiting KV tokens reach roughly **`1.5–3×` a single replica's HBM KV-cache capacity**:

- **Working-set tokens per root session**:
  - `inference-perf.yaml` / `mle-bench.yaml`: ~28k mean / ~56k peak tokens on the root chain, plus 2–3× short-lived depth-1 sub-agent streams during fan-out windows (`~35k–80k` active tokens per session when branching).
  - `rsi-bench.yaml`: 3 parallel attempts per session (`attempts_per_session: 3`), each averaging ~37k / peaking ~65k tokens → **`~110k–195k` live KV tokens per root session** (`concurrent_sessions: 4 → 16` drives **12 → 48** concurrent hypothesis streams, or **~1.3M–2.5M** active KV tokens at peak concurrency).
- Adjust `load.stages[].concurrent_sessions` up or down relative to your replica HBM KV budget (for example, `concurrent_sessions: 4 → 8 → 16` typically lands in the `1.5–3×` single-replica KV-pressure band on an 8×H100/B200 72B VLM deployment or a 4×GPU 30B MoE deployment).

### Primary `llm-d` Serving Stress Vectors
1. **KV-Cache Offloading & TTL Survival**: Heavy-tail 4–60 s offline GPU training/eval pauses push 28k–65k-token prefixes out of HBM LRU pools unless tiered CPU/disk/remote KV offloading (e.g., LMCache / tiered KV transfer) restores them faster than full prefill recompute.
2. **Prefix-Aware & Session-Affinity Routing (EPP)**: Theme-scoped system heads (`system_head_scope: theme`) enable cross-session prefix reuse, while `rsi-bench.yaml`'s 3 parallel attempts share a byte-identical baseline repo prefix at $t = 0$ before diverging under independent `::attempt:<idx>` client token slots — directly testing whether EPP prefix-cache scoring and session affinity balance hot-prefix reuse against decode load spreading.
3. **Prefill/Decode (P/D) Disaggregation & Chunked Prefill**: Combining 28k–65k context prefills (plus 720p VLM vision encoding in `inference-perf.yaml` and `mle-bench.yaml`) with 680–10,000 token continuous decode bursts causes prefill-decode interference on monolithic replicas, making this suite ideal for tuning P/D pool ratios and chunked-prefill budgets.
4. **Tail ITL & Multi-Branch Straggler Mitigation**: Both depth-1 AIDE fan-out merges and parallel RSI hypothesis waves are gated by the slowest decode branch; keeping P99 ITL under `100 ms` directly governs end-to-end step completion time.

## 4. Expected Stage Duration & Quick Start

### Expected Runtime Budget
- **Synthetic profiles** use time-bounded stages (`duration: 900`, i.e., **15 minutes per stage** plus up to 120 s teardown grace) so concurrency stays steady without multi-hour straggler tails:
  - `inference-perf.yaml` (3 stages: `4 → 8 → 16`): **~45 minutes** total.
  - `profiles/mle-bench.yaml` (4 stages: `4 → 8 → 16 → 20`): **~60 minutes** total.
  - `profiles/rsi-bench.yaml` (3 stages: `4 → 8 → 16`, `12 → 48` streams): **~45 minutes** total.
- **Real trajectory replay** (`profiles/mle-bench-replay.yaml`) runs 3 count-bounded stages (`8 → 16 → 32` sessions at concurrency `4 → 8 → 16`), each bounded by `max_stage_duration: 1800` (30-minute ceiling per stage).

### Standard Benchmark Commands
```bash
# Run the default mixed MLE + RSI multimodal benchmark (~45 min)
inference-perf --config_file workload-catalog/mle-bench/inference-perf.yaml

# Run the MLE Bench AIDE tree-search + multimodal profile (~60 min, requires a VLM endpoint)
inference-perf --config_file workload-catalog/mle-bench/profiles/mle-bench.yaml

# Run the RSI Bench text-only 3-way parallel hypothesis AI R&D profile (~45 min)
inference-perf --config_file workload-catalog/mle-bench/profiles/rsi-bench.yaml

# Replay recorded MLE Bench traces from ./traces/mle_bench (requires a VLM endpoint)
inference-perf --config_file workload-catalog/mle-bench/profiles/mle-bench-replay.yaml
```

### Quick Smoke Override (~2 Minutes)
Override `load.stages` on the CLI to validate endpoint connectivity, VLM image ingestion, tool-call parsing, and report generation in ~2 minutes before launching a full sweep:

```bash
inference-perf --config_file workload-catalog/mle-bench/inference-perf.yaml \
  --load.stages '[{"concurrent_sessions": 2, "session_rate": 1.0, "duration": 120}]' \
  --data.synthetic_agentic.num_sessions 4
```

## 5. Provenance & Attribution

- These synthetic workload profiles (`inference-perf.yaml`, `profiles/mle-bench.yaml`, `profiles/rsi-bench.yaml`) and bundled themes (`ml_engineering_experiment`, `ai_rd_self_improvement`) are **modeled on** the execution structure and serving characteristics of autonomous ML engineering and AI R&D agent evaluations — including **[MLE-bench](https://github.com/openai/mle-bench)**, AIDE-style tree-search competition agents, and **Harbor ATIF v1.x** trajectory schemas — and are **not affiliated with, endorsed by, or derived from** those benchmark organizations or datasets. No proprietary competition data, test splits, or recorded evaluation traces are bundled in this repository.
- Users wishing to replay real recorded trajectories should supply their own local Harbor ATIF v1.x or OpenAI/OpenHands/Inspect exports under `./traces/mle_bench` (or pass `--data.agent_trajectory_replay.trace_directory`) when running `profiles/mle-bench-replay.yaml`.
