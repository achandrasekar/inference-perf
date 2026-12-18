# Agentic Coding Benchmark Suite

This workload catalog entry provides an engine-agnostic, reproducible benchmark suite covering frontier **agentic software engineering, on-call root-cause analysis (RCA), and RTL hardware design** workloads. Every profile runs natively on `inference-perf`'s `ReplayGraph` session runtime (`load.type: trace_session_replay`) so multi-turn causal dependencies, tool-execution wait pauses, sub-agent fan-out bursts, mid-loop sawtooth context compaction, cross-session theme prefix sharing, multimodal visual verification, and `llm-d` router session affinity are faithfully reproduced across vLLM, SGLang, TGI, and any OpenAI-compatible serving stack.

## 1. Benchmark Matrix (8 Suites, 10 Runnable Configs)

| Benchmark / Suite | Modeled Evaluation Characteristics | Multi-Turn, Tool Loops, Fan-Out & Compaction | Concurrency & Arrival Pattern | Primary `llm-d` Stress Vector | Config Path |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Mixed Agentic Coding Sweep** *(default)* | Combined fleet mix: 60% SWE (`code_change_task`), 20% SRE RCA (`rca_incident_investigation`), 20% RTL (`rtl_chip_design`) | 1–8 turns, 4–24 tool steps, `fanout_probability: 0.3`, `tool_result_tokens` mean 1,500, `system_head_scope: theme`, mid-loop compaction 64k→16k | Ramp-limited closed-loop: `concurrent_sessions: 8→48`, `session_rate: 0.5→3.0/s`, `num_sessions = 4×` concurrency | Multi-theme prefix-aware EPP routing, mixed prefill/decode pools, KV offloading | [`inference-perf.yaml`](./inference-perf.yaml) |
| **CursorBench 4.1** | Interactive IDE developer-agent sessions with multi-file edits, repository maps, and human follow-ups | 3–8 user turns (`user_think_time_sec`: lognormal mean 18s), 2–6 tool steps/turn, `tool_result_tokens` mean 1,200, `system_head_scope: theme`, compaction 48k→12k | Ramp-limited closed-loop: `concurrent_sessions: 8→64`, `session_rate: 0.5→2.0/s`, `num_sessions = 4×` concurrency | Tight interactive TTFT (<2s), cross-session theme prefix caching, and KV retention across human think pauses | [`profiles/cursorbench.yaml`](./profiles/cursorbench.yaml) |
| **Terminal-Bench 4.1** *(cheating-adjusted)* | Autonomous Docker CLI sandbox tasks with zero code hints and iterative bash/test loops | 1 autonomous turn, deep tool loop (12–40 steps), `tool_result_tokens` mean 1,400, sub-second to 15s CLI waits, `system_head_scope: theme`, mid-loop compaction 32k→10k | Closed-loop sweep: `concurrent_sessions: 8→48`, `num_sessions = 4×` concurrency | Long monotonic KV growth + mid-loop compaction reset + variable CLI wait gaps | [`profiles/terminal-bench.yaml`](./profiles/terminal-bench.yaml), [`profiles/harbor-atif-replay.yaml`](./profiles/harbor-atif-replay.yaml) |
| **FrontierCode 2.0** | Maintainer-mergeable PR engineering: strict style, multi-file refactor, full test coverage | 2–4 review/fix turns, 6–15 tool steps, high final-turn decode OSL (mean 1,400, max 6,000), large file reads (`tool_result_tokens` mean 2,200), `system_head_scope: theme`, compaction 80k→20k | Closed-loop sweep: `concurrent_sessions: 4→32`, `num_sessions = 4×` concurrency | Mixed prefill-heavy file reads + decode-heavy patch synthesis (P/D disaggregation) | [`profiles/frontiercode.yaml`](./profiles/frontiercode.yaml) |
| **SWE-sweep** *(sub-agent fan-out & mini-swe vision harness)* | Multi-bug repository sweeps with parallel sub-agent delegation and occasional visual UI/render verification | `fanout_probability: 0.65`, `sub_agents_per_spawn: 2–4`, `max_depth: 2`, 4–12 tool steps, `system_head_scope: theme`, **720p JPEG screenshots** (`image_probability: 0.3`, `pin_resolution_per_session: true`, runtime `max_retained_images: 4`), compaction 48k→14k | Closed-loop fan-out amplification: `concurrent_sessions: 4→24` (expands 2–4× during spawns), `num_sessions = 4×` concurrency | Sub-agent burst concurrency (`::sa:` suffixes) + heterogeneous root/sub-agent prefixes + vision prefill & sliding-window eviction | [`profiles/swe-sweep.yaml`](./profiles/swe-sweep.yaml) |
| **SWE-bench** *(real trace replay)* | Real GitHub issue trajectories (`SWE-bench/SWE-smith-trajectories`, `split: tool`) | Verbatim multi-turn trajectories via `agent_trajectory_replay` (`format: openai_messages`), optional `disable_output_substitution: true` parity mode | Closed-loop sweep: `concurrent_sessions: 4→32`, `num_sessions = 4–5×` concurrency | Real prefix-tree sharing and KV eviction policy comparison | [`profiles/swe-bench-replay.yaml`](./profiles/swe-bench-replay.yaml) |
| **orca-bench** | On-call Root Cause Analysis across Prometheus, Jaeger, OpenSearch, Kubernetes, and source code | 1–2 turns, 8–20 steps, 1–3 parallel read-heavy tool calls/step, `tool_result_tokens` mean 1,800, short decode OSL, `system_head_scope: theme`, compaction 80k→20k | Ramp-limited closed-loop: `concurrent_sessions: 8→32`, `session_rate: 1.0/s`, `num_sessions = 4×` concurrency | Extreme prefill/decode ratio (>200:1) from telemetry dumps; chunked prefill + cross-session prefix caching | [`profiles/orca-bench.yaml`](./profiles/orca-bench.yaml) |
| **chipagents-firebench** *(firebench)* | End-to-end RTL/Verilog chip design, Verilator lint, simulation, waveform inspection, synthesis, and STA | 1–3 turns, 10–28 tool steps, `shared_system_prompt_len: 3000`, `system_head_scope: theme`, `tool_result_tokens` mean 2,500, **long EDA waits** (lognormal mean 18s, max 60s), compaction 96k→24k | Closed-loop sweep: `concurrent_sessions: 4→24`, `num_sessions = 4×` concurrency | KV-cache retention/offloading across 18–60s EDA compile/sim gaps + large RTL prefill | [`profiles/chipagents-firebench.yaml`](./profiles/chipagents-firebench.yaml) |
| **swe-serve** | Serving-focused coding goodput ladder measuring max sustainable sessions/replica under SLOs | Multi-stage concurrency ladder (`4 → 8 → 16 → 32 → 64`) mixing `code_change_task` (85%) + `rca_incident_investigation` (15%), `system_head_scope: theme`, compaction 48k→14k | Ramp-limited duration & SLO ladder: `session_rate: 0.2→2.0/s`, stage 0 `duration: 900`, stages 1–4 `stop_condition` (`t >= 900`, warmup `t >= 120`, `hold: 30`) | End-to-end `llm-d` goodput/chip scaling under realistic SWE latency bounds | [`profiles/swe-serve.yaml`](./profiles/swe-serve.yaml) |

## 2. Quick Start

All text-only coding profiles default to `Qwen/Qwen3-Coder-30B-A3B-Instruct` (262k native context window) with matching `tokenizer` blocks and standardized `worker_max_concurrency: 512`. Run the primary mixed sweep against a serving endpoint on `http://localhost:8000`:

```bash
inference-perf --config_file workload-catalog/agentic-coding/inference-perf.yaml
```

Run any individual benchmark profile (overriding model name, tokenizer, or URL as needed):

```bash
inference-perf \
  --config_file workload-catalog/agentic-coding/profiles/cursorbench.yaml \
  --server.base_url http://my-llmd-gateway:8000 \
  --server.model_name Qwen/Qwen3-Coder-30B-A3B-Instruct \
  --tokenizer.pretrained_model_name_or_path Qwen/Qwen3-Coder-30B-A3B-Instruct
```

For multimodal visual verification (`swe-sweep.yaml`), the profile defaults to `Qwen/Qwen2.5-VL-72B-Instruct` (128k native context window VLM):

```bash
inference-perf \
  --config_file workload-catalog/agentic-coding/profiles/swe-sweep.yaml \
  --server.base_url http://my-vlm-gateway:8000
```

For real Harbor ATIF v1.x trajectories exported by Terminal-Bench, SWE-sweep, or orca-bench:

```bash
inference-perf \
  --config_file workload-catalog/agentic-coding/profiles/harbor-atif-replay.yaml \
  --data.agent_trajectory_replay.trace_directory /path/to/harbor_atif_traces
```

## 3. Core Workload Mechanics

### Multi-Turn Causal Execution & Tool Loops
Every profile compiles sessions into a `ReplayGraph` DAG executed by `ReplayGraphSessionGeneratorBase` under `load.type: trace_session_replay`:
- Turn $t+1$ blocks on its predecessor's completion, then waits offline for `tool_call_latency_sec` (using expression-backed sub-second lower bounds such as `Min(Max(LogNormal(...), 0.2), 15)` for fast CLI/API calls and lognormal 2–60s waits for EDA jobs) or `user_think_time_sec` (developer review pause) while releasing the worker concurrency permit so the serving cluster stays saturated by other active sessions.
- `tool_result_tokens` pads `role: "tool"` observation messages with domain-authentic filler (source snippets, stack traces, Prometheus/Jaeger/OpenSearch telemetry rows, Verilator/STA reports), modeling the 80–95% of prompt KV-cache growth caused by tool outputs in real coding harnesses.
- `bad_tool_call_handling: use_recorded` protects multi-turn sweeps from premature HTTP 400 session aborts if a serving model's tool-call parser emits malformed JSON arguments.

### Cross-Session Prefix Sharing (`system_head_scope: theme`)
All synthetic coding profiles configure `system_head_scope: theme`, seeding the system prompt head and advertised tool catalog deterministically per theme rather than per session. Every session sharing a theme opens with a byte-identical system prompt and tool schema block, enabling authentic cross-session prefix-tree caching across replicas and exercising `llm-d`'s prefix-aware routing scorers.

### Sub-Agent Fan-Out & Vision Harness (`SWE-sweep`)
`profiles/swe-sweep.yaml` models repository-scale multi-bug sweeps with the mini-swe vision harness:
- **Sub-agent fan-out**: `fanout_probability: 0.65`, `sub_agents_per_spawn: uniform(2, 4)`, and `max_depth: 2` dispatch asynchronous child agents via `dispatch_agent`. Each spawned sub-agent runs an independent tool loop concurrently with an isolated `::sa:d{depth}:sub{c}` session-ID suffix before returning an `<async_report>` notification to the orchestrator, creating authentic burst concurrency amplification and distinct root vs. sub-agent prefixes.
- **Occasional visual verification & runtime sliding-window eviction**: `multimodal` attaches deterministic 720p (`1280x720`) JPEG screenshots on root `user_followup` steps with `image_probability: 0.3`, `pin_resolution_per_session: true`, and `max_retained_images: 4`. Image retention is enforced at runtime after live output substitution so live assistant replies stay intact while pruning images older than the 4-image window invalidates the wire prefix at the pruned slot. Note that synthetic solid-color JPEG frames match real 720p ViT patch budgets (`ceil(1280*720/784) = 1,176` visual tokens/image) and vision-encoder compute, though compressed HTTP wire bytes are smaller than real-world UI screenshots.

### Mid-Loop Context Compaction (Sawtooth KV Lifecycle)
All synthetic profiles configure `context_compaction` (`trigger_tokens` in 32k–96k, compacting back to `target_tokens` in 10k–24k), evaluated both at round boundaries and mid-loop inside deep tool loops using unbounded token counting plus resolution-derived visual token estimates:
- When accumulated input crosses `trigger_tokens`, the next step resets to a fresh, domain-specific compaction summary block sized to `target_tokens` while preserving the causal predecessor edge and wait delay.
- This produces the realistic **sawtooth KV-cache footprint** (monotonic growth → sharp prefill drop + prefix reset → renewed growth) and caps peak realized prompt lengths cleanly below `128,000` tokens across every profile (keeping even `Qwen2.5-VL-72B-Instruct` at 128k native context safe from context overflow).
- `data.synthetic_agentic.max_model_len` is intentionally omitted on compacting profiles because `validate_max_model_len` validates the uncompacted worst-case product of distribution maxima rather than the compacted ceiling.

### Arrival Patterns, Steady-State Sizing & SLO Goodput Sweeps
- **Ramp-limited closed-loop arrivals**: Profiles that pair `concurrent_sessions` with `session_rate` (`inference-perf.yaml`, `cursorbench.yaml`, `orca-bench.yaml`, `swe-serve.yaml`) are **ramp-limited closed-loop**, not open-loop. Because `session_rate × E[session_duration]` exceeds `concurrent_sessions`, `session_rate` smoothly staggers initial session arrivals (preventing artificial $t=0$ thundering-herd spikes) until the concurrency ceiling fills, after which new sessions enter as active sessions finish.
- **Steady-state count-bounded sweeps**: Every count-bounded stage schedules `num_sessions >= 4× concurrent_sessions` (with a `max_stage_duration` wall-clock safety net) so each concurrency level completes at least 4 full session waves and reaches steady state.
- **Duration & SLO-guarded goodput ladder (`swe-serve.yaml`)**:
  - Every stage ramps initial sessions via `session_rate` (`0.2 → 2.0/s`, spreading cohort startup over 20–32s).
  - Stage 0 sustains `concurrent_sessions: 4` for `duration: 900` seconds (>2.2× p90 session duration so complete sessions finish cleanly without widespread truncation); stages 1–4 ramp `8 → 16 → 32 → 64` with a `stop_condition` embedding a 900s ceiling (`t >= 900`), a `t >= 120` warm-up guard (ensuring the 60s sliding window `[60s, 120s]` excludes the initial ramp), `hold: 30` consecutive evaluations (preventing sub-second false trips at 64 sessions), and live SLO thresholds (`quantile_over_time(0.95, ttft[60s]) > 5` or `quantile_over_time(0.99, tpot[60s]) > 0.1`).
  - **SLO proxy alignment (`tpot` vs `itl_p99_ms`)**: `inference-perf` re-derives per-token inter-token latency (ITL) post-run from raw streamed chunks and does not expose an `itl` runtime series; live `tpot` (`time_per_output_token`) serves as the runtime proxy for `config.json`'s `itl_p99_ms: 100` target.
  - **Interpreting stage completion**: Because `TraceSessionReplayLoadStage` marks both time-bound expiry (`t >= 900`) and SLO-triggered early stops as `COMPLETED`, inspect each stage's observed `stage_duration` in the report: **`stage_duration < 900` indicates an SLO breach**, whereas `stage_duration >= 900` means that concurrency level sustained the SLO across the full window.

### Real Trajectory Replay & Deterministic Parity Mode
- **`profiles/swe-bench-replay.yaml`** streams `SWE-bench/SWE-smith-trajectories` (`split: tool`, `data.type: agent_trajectory_replay`, `format: openai_messages`, 252 total sessions drawn from `num_dataset_entries: 256`). To sweep higher concurrencies than 32, raise `num_dataset_entries` or set `duplicate_sessions_target` (with `disable_output_substitution: false`). For OpenTelemetry-captured SWE-bench traces (`Exgentic/agent-llm-traces-v2`), see [`../agentic-trace-replay/`](../agentic-trace-replay/).
- **`profiles/harbor-atif-replay.yaml`** replays local Harbor ATIF v1.x `trajectory.json` directories (`format: atif`) preserving tool definitions, timestamps, inline `observation.results`, linked `subagent_trajectory_ref` chains, and multimodal steps (defaulting observation images to `user_followup` for OpenAI/vLLM/SGLang compatibility).
- **Deterministic KV-cache / routing parity**: Set `disable_output_substitution: true` alongside `server.ignore_eos: true` on count-bounded replay configs to send byte-identical recorded prompts and exact decode lengths across A/B `llm-d` experiments.

## 4. `llm-d` Stress Vectors, Routing Headers & KV-Pressure Sizing

### Routing Header Semantics (`session_token_header_key` vs `session_id_header_key`)
Every config sets `api.session_token_header_key: x-session-token`:
- **`api.session_token_header_key`** (`x-session-token`): echoes a **server/router-assigned** session token returned in response headers across subsequent turns of the same session (no header is sent on turn 0 before the router issues a token). Use this with `llm-d` Endpoint Picker (EPP) session-token affinity plugins.
- **`api.session_id_header_key`**: sends a **client-generated** deterministic session identifier (including `::sa:` sub-agent suffixes) starting from turn 0. Swap to `--api.session_id_header_key x-session-id` when benchmarking routers or proxies that hash or route on a client-supplied session ID header.

### KV-Pressure Sizing Rule
KV-cache eviction in vLLM Automatic Prefix Caching (APC) and LMCache is driven by **concurrent KV memory pressure**, not idle wall-clock time alone. Even with 18–60s EDA pauses (`chipagents-firebench`) or 18s think pauses (`cursorbench`), an under-utilized replica will retain idle blocks indefinitely unless concurrent active sessions exceed HBM KV capacity. Size `concurrent_sessions` for your target hardware so that:

$$\sum \text{live KV tokens} \ge 1.5\text{–}3\times \text{replica KV-cache capacity}$$

For example, `chipagents-firebench` averages ~49k live prompt tokens per session (~96k peak before compaction): 16–24 concurrent sessions hold ~0.8M–1.2M live KV tokens per replica, forcing genuine HBM LRU eviction and exposing the benefit of host/NVMe KV offloading tiers. When scaling to larger multi-GPU tensor-parallel pools with multi-million-token KV budgets, increase `concurrent_sessions` and `num_sessions` proportionally (keeping `num_sessions >= 4× concurrent_sessions`).

### Key Stress Vectors
- **Prefix-aware routing & session affinity**: `cursorbench`, `swe-sweep`, `swe-bench-replay`, and `inference-perf.yaml` exercise cross-session theme prefix sharing (`system_head_scope: theme`) alongside sticky multi-turn context growth.
- **KV-cache offloading & idle-gap survival**: `chipagents-firebench` (18–60s EDA pauses) and `cursorbench` (18s developer think pauses) measure HBM eviction penalties and host/NVMe offloading gains under KV pressure.
- **Prefill/Decode (P/D) disaggregation & chunked prefill**: `orca-bench` (>200:1 prefill/decode ratio from parallel telemetry dumps) vs. `frontiercode` (decode-heavy up to 6k OSL PR synthesis turns) stress P/D pool sizing and chunked-prefill head-of-line blocking protection.
- **Vision-encoder prefill & sliding-window cache cliffs**: `swe-sweep` exercises concurrent VLM image encoding (`image_probability: 0.3`, 720p JPEG) alongside runtime sliding-window image eviction (`max_retained_images: 4`).

## 5. Synthetic Themes

This suite uses three built-in JSON themes in `inference_perf/assets/synthetic_themes/`:
- **`code_change_task`** *(existing)*: Software-engineering repo exploration, diff inspection, pytest runs, and file edits (`cursorbench`, `terminal-bench`, `frontiercode`, `swe-sweep`, `swe-serve`).
- **`rca_incident_investigation`** *(new)*: On-call microservice RCA across Prometheus metrics/alerts, Jaeger traces, OpenSearch log search/aggregation, Kubernetes workload status, recent deployments, source inspection, and structured RCA reporting (`orca-bench`).
- **`rtl_chip_design`** *(new)*: SystemVerilog/Verilog RTL editing, Verilator lint, cycle-accurate testbench simulation, VCD/FST waveform inspection, logic synthesis, static timing analysis (WNS/TNS), and formal equivalence verification (`chipagents-firebench`).

## 6. Statistical Profile & SLOs (`config.json`)

[`config.json`](./config.json) is generated from simulated per-request graph statistics of the mixed default profile ([`inference-perf.yaml`](./inference-perf.yaml)):
- **`input_sequence_length`**: mean 26,245 tokens (std 16,010; min 3,431; max 63,943 under 64k mid-loop compaction).
- **`output_sequence_length`**: mean 221 tokens (std 278; min 48; max 4,096 — reflecting frequent structured tool-call JSON turns mixed with longer plain-text answers).
- **`prefill_decode_ratio`**: `118.51`.
- **`ttft_p95_ms: 5000`**: Balances interactive IDE expectations (<2s) with 32k–96k prefill turns across autonomous coding, RCA telemetry, and RTL synthesis sessions.
- **`itl_p99_ms: 100`**: Bounds decode stall at P99 across multi-file patch synthesis and tool-call JSON generation (proxied by live `tpot` in `swe-serve.yaml` stop conditions).

## 7. Provenance & Disclaimer

> **Modeled on, not affiliated with:** All synthetic profiles in this directory are independent serving-infrastructure workload models inspired by the public benchmark families and trajectory schemas listed below. They are **not** official implementations of, endorsed by, or affiliated with the respective benchmark authors, and do not measure task-solving accuracy.

| Profile | Reference Benchmark / Dataset | Modeled Serving Properties |
| :--- | :--- | :--- |
| `cursorbench.yaml` | CursorBench (IDE coding-agent benchmark family) | Interactive multi-turn developer follow-ups, think pauses, repository-map/file-read tool loops |
| `terminal-bench.yaml` | Terminal-Bench (Harbor / CLI sandbox benchmark family) | Single-turn deep autonomous shell/test loops, variable command latency, mid-loop compaction |
| `frontiercode.yaml` | FrontierCode (production PR engineering benchmark family) | Multi-turn review/fix cycles, large file reads, long final-turn patch/test synthesis decode |
| `swe-sweep.yaml` | SWE-sweep / mini-swe vision harness | Parallel sub-agent delegation (`dispatch_agent`), occasional 720p visual verification, sliding-window image eviction |
| `swe-bench-replay.yaml` | `SWE-bench/SWE-smith-trajectories` (`split: tool`, Hugging Face) | Direct replay of recorded OpenAI-format SWE trajectories |
| `harbor-atif-replay.yaml` | Harbor ATIF v1.x specification | Direct replay of local ATIF `trajectory.json` exports with inline observations and sub-agent refs |
| `orca-bench.yaml` | orca-bench (on-call SRE RCA benchmark family) | Parallel read-heavy Prometheus/Jaeger/OpenSearch/Kubernetes telemetry dumps with high P/D ratio |
| `chipagents-firebench.yaml` | chipagents-firebench (RTL/EDA agent benchmark family) | Large SystemVerilog/STA contexts, 18–60s EDA compile/simulation/synthesis waits |
| `swe-serve.yaml` | SWE serving goodput ladder methodology | Ramp-limited multi-stage concurrency sweep with live TTFT/TPOT SLO stop conditions |
