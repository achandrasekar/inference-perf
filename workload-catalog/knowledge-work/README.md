# Knowledge Work Benchmark Suite

This workload catalog entry models enterprise knowledge-work agents — spanning cross-app SaaS workflow orchestration, long-horizon expert professional tasks, policy-grounded multi-turn customer/fintech conversations, and multimodal desktop/Office workflows. Unlike single-turn chat or text-only coding loops, knowledge-work agents combine **cross-session shared SaaS tool catalogs**, **deep policy/knowledge-base retrieval observations**, **human-scale multi-turn think pauses**, **mid-loop sawtooth context compaction**, **synchronous parallel pass^k consistency rollouts**, and **occasional 720p document/GUI screenshots**.

## 1. Benchmark Matrix

| Profile | Benchmark Modeled | Default Model (Native Context) | Theme / Data Source | Key Structural Parameters | Concurrency & Arrival (Ramp-Limited Closed-Loop) | Primary Serving & `llm-d` Stress Vector |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `inference-perf.yaml` | **Mixed Knowledge Work** (primary baseline) | `Qwen/Qwen3-Coder-30B-A3B-Instruct` (262k) | `synthetic_agentic` (`saas_workflow_automation` 50% + `enterprise_knowledge_work` 50%) | `system_head_scope: theme`, 32 distinct tools/theme, 3–8 turns, 3–9 tool steps, parallel calls 1–3, `tool_result_tokens` mean 1,400, mid-loop compaction 64k→16k, `fanout_probability: 0.2`, `max_events_per_session: 240` | `concurrent_sessions: 8→32`, `session_rate: 1.0→2.0/s`, `num_sessions: 40/80/160` (5× concurrency, 280 total), `max_stage_duration: 2400` | Balanced multi-tenant cross-session prefix caching, session affinity, sawtooth compaction resets, and mixed prefill/decode |
| `profiles/automationbench.yaml` | **AutomationBench** (cross-app SaaS REST workflows) | `Qwen/Qwen3-Coder-30B-A3B-Instruct` (262k) | `synthetic_agentic` (`saas_workflow_automation`) | `system_head_scope: theme`, **48 distinct SaaS tools** (zero duplicates; ~11.7k shared prefix tokens), parallel calls 1–4, 6–18 tool steps, `tool_result_tokens` mean 1,100, sub-second REST wait `Uniform(0.3, 3.0)`, compaction 72k→18k | `concurrent_sessions: 16→64`, `session_rate: 1.5→2.0/s`, `num_sessions: 64/128/256` (4× concurrency, 448 total), `max_stage_duration: 1800` | **Cross-session shared 48-tool schema prefix caching** + rapid parallel tool-call decode |
| `profiles/agents-last-exam.yaml` | **Agents' Last Exam v1.1** (122 tasks across 55 O\*NET occupations) | `Qwen/Qwen2.5-VL-72B-Instruct` (128k) | `synthetic_agentic` (`enterprise_knowledge_work`) | Exact **`num_sessions: 122`** cohort, `system_head_scope: theme`, 24 distinct tools, 4–8 turns, 5–11 tool steps, **mid-loop compaction 64k→18k**, `fanout_probability: 0.35`, `max_events_per_session: 256`, **720p PNG screenshots** (`image_probability: 0.35`, `max_retained_images: 4`, pinned resolution), large deliverable decode (mean 1,200, max 4,096 tok) | `concurrent_sessions: 4→16`, `session_rate: 0.5→1.0/s`, `num_sessions: 18/36/68` (4.25–4.5× concurrency, 122 total), `max_stage_duration: 3600` | Long session horizon, repeated sawtooth KV drops, sub-agent fan-out (`::sa:` suffixes), mixed multimodal + long-context prefill within 128k |
| `profiles/tau3.yaml` | **tau3** (τ³-bench / τ-Knowledge: policy/KB + live API tools) | `Qwen/Qwen3-Coder-30B-A3B-Instruct` (262k) | `synthetic_agentic` (`enterprise_knowledge_work`) | `system_head_scope: theme`, 16 distinct tools, 5–12 interactive turns, realistic customer turns (lognormal mean 60, min 10, max 300), human think time 4–20s (mean 10s), 1–4 tool steps, KB retrieval (`tool_result_tokens` mean 1,100, max 3,500), compaction 48k→14k, **`attempts_per_session: 4`** (worst-case synchronous pass^k burst) | `concurrent_sessions: 16→64` (= 64→256 active attempt streams), `session_rate: 1.0→1.5/s`, `num_sessions: 64/128/256` (4× concurrency, 448 total), `max_stage_duration: 1800` | **Cross-session prefix sharing + 4-way synchronous prefix-burst fan-out** + interactive TTFT SLO + KV persistence across human think pauses |
| `profiles/enterprise-office.yaml` | **Enterprise Desktop / Office Workflows** (spreadsheets, docs, email, slides) | `Qwen/Qwen2.5-VL-72B-Instruct` (128k) | `synthetic_agentic` (`enterprise_knowledge_work`) | `system_head_scope: theme`, 20 distinct tools, 3–6 user turns, 4–10 tool steps, **1280×720 (`720p`) PNG screenshots** (`image_probability: 0.5`, `max_retained_images: 5`, pinned resolution), workbook/doc payloads (`tool_result_tokens` mean 1,400), compaction 64k→16k | `concurrent_sessions: 8→32`, `session_rate: 0.5→1.5/s`, `num_sessions: 32/64/128` (4× concurrency, 224 total), `max_stage_duration: 1800` | Multimodal Office/UI vision-encoder prefill + runtime sliding-window image eviction + multi-turn KV growth |
| `profiles/tau-replay.yaml` | **Real tau-bench / tau2 / tau3 Trajectories** | `Qwen/Qwen3-Coder-30B-A3B-Instruct` (262k) | `agent_trajectory_replay` (`format: openai_messages`, `./traces/tau_trajectories`) | Replays recorded OpenAI message trajectories with **`attempts_per_session: 4`**, `default_step_wait_ms: 4000`, `max_wait_ms: 20000`, `bad_tool_call_handling: use_recorded`, `truncated_output_handling: use_recorded` | `concurrent_sessions: 8→32`, `session_rate: 1.0→1.5/s`, `num_sessions: 32/64/128` (4× concurrency, 224 total), `max_stage_duration: 1800` | Real customer/policy dialogue prefix structure + 4-way synchronous pass^k shared-prefix routing |

### Realized Offline Simulation Summary (16 Sessions/Profile, Qwen3 BPE Tokenizer)

`workload-catalog/knowledge-work/config.json` is regenerated directly from realized per-request `ReplayGraph` statistics of `inference-perf.yaml`. Every synthetic profile was verified across 16 simulated sessions (including resolution-derived 720p visual tokens at 1,176 tok/image for multimodal profiles):

| Profile | Events/Session (Mean / Max) | Cap Hits | Compaction Rate | Realized Input Tokens (Mean / P95 / Max) | Realized Output Tokens (Mean / Max) | Prefill/Decode Ratio | Critical-Path Wait (Mean / P95) | Est. Stage Runtime (4–5 Waves) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `inference-perf.yaml` | 91.5 / 146 (cap 240) | 0/16 | 16/16 (49 events) | 33,100 / 60,400 / 65,507 | 382 / 2,351 | 86.7 | 158s / 203s | ~20–30 min (`max_stage_duration: 2400`) |
| `automationbench.yaml` | 35.4 / 55 (cap 128) | 0/16 | 14/16 (30 events) | 44,990 / 69,358 / 71,984 | 434 / 1,117 | 103.8 | 62s / 92s | ~8–15 min (`max_stage_duration: 1800`) |
| `agents-last-exam.yaml` | 111.9 / 197 (cap 256) | 0/16 | 16/16 (65 events) | 33,900 / 60,291 / 65,461 | 504 / 4,096 | 67.3 | 289s / 384s | ~30–45 min (`max_stage_duration: 3600`) |
| `tau3.yaml` | 141.0 / 188 (4 attempts; cap 96/att) | 0/16 | 15/16 (74 events) | 27,605 / 45,294 / 47,959 | 355 / 1,200 | 77.8 | 125s / 177s | ~12–20 min (`max_stage_duration: 1800`) |
| `enterprise-office.yaml` | 39.9 / 65 (cap 128) | 0/16 | 16/16 (28 events) | 38,523 / 61,089 / 65,842 | 395 / 2,048 | 97.6 | 113s / 160s | ~12–20 min (`max_stage_duration: 1800`) |

## 2. Workload Mechanics & Design Rationale

### Arrival Semantics: Ramp-Limited Closed-Loop Sweeps
All profiles run on `load.type: trace_session_replay` backed by `ReplayGraph`. Every stage sets both `concurrent_sessions` and `session_rate`, with `num_sessions >= 4–5 × concurrent_sessions` so the benchmark spends most of its window in steady state rather than cold-start ramp or drain.
- **Important distinction**: Because `session_rate × E[session_duration]` (~100–350) exceeds `concurrent_sessions` (4–64) on these long-horizon profiles, these stages are **ramp-limited closed-loop** workloads, **not** open-loop Poisson arrivals. `session_rate` paces initial startup admission to eliminate artificial `t=0` thundering-herd spikes; once the concurrency pool fills, each subsequent session starts as an active session completes.
- Each turn blocks on predecessor completion and sleeps asynchronously for `tool_call_latency_sec` (using expression strings such as `Uniform(0.3, 3.0)` for sub-second REST round-trips) or `user_think_time_sec` while releasing the worker's in-flight HTTP permit so the server continues serving other active sessions.

### Cross-Session Prefix Sharing (`system_head_scope: theme`) & Distinct Tool Catalogs
Real enterprise agent fleets serve many concurrent tasks through a small number of shared agent harnesses with large standing system prompts and tool schemas.
- Every synthetic profile sets **`system_head_scope: theme`**, ensuring that every session sharing a theme receives a **byte-identical system prompt head and tool catalog** (1 unique prefix root per theme; 2 roots in the 50/50 mixed `inference-perf.yaml`).
- `inference_perf/assets/synthetic_themes/saas_workflow_automation.json` defines **48 distinct enterprise SaaS REST tools** across CRM, Jira, Slack, Email, Calendar, ERP, HRIS, Policy, Billing, Okta IAM, Confluence, DocuSign, Zendesk, ServiceNow, Drive, and Snowflake — so `profiles/automationbench.yaml` (`tool_catalog_size_per_agent: 48`) advertises 48 unique schemas (~9.7k tool-schema tokens + 2.0k system prompt ≈ **11.7k shared prefix tokens**) with zero suffixed duplicates.
- `inference_perf/assets/synthetic_themes/enterprise_knowledge_work.json` defines **32 distinct enterprise knowledge-work tools** across policy KB retrieval, spreadsheets, document drafting/redlines, slide decks, ticketing, account adjustments, financial reconciliation, compliance, legal schedules, and viewport capture — giving zero suffixed duplicates across `inference-perf.yaml` (32), `agents-last-exam.yaml` (24), `enterprise-office.yaml` (20), and `tau3.yaml` (16).

### Mid-Loop Sawtooth Context Compaction & KV-Pressure Sizing
Long-horizon evaluations such as **Agents' Last Exam v1.1** run across 122 professional tasks with 5-hour wall-clock ceilings. Benchmarking a serving stack for 5 real hours per run is impractical, so these profiles preserve **token-space fidelity** while compressing idle waits:
- **Mid-loop compaction**: Every synthetic profile configures `context_compaction` (`48k→14k` on `tau3.yaml`, `64k→16k` on `inference-perf.yaml` and `enterprise-office.yaml`, `64k→18k` on `agents-last-exam.yaml`, `72k→18k` on `automationbench.yaml`). Compaction is evaluated both at round boundaries and mid-loop inside deep tool loops using unbounded token counting plus resolution-derived visual token estimates, keeping realized peak prompts cleanly below 128k native VLM windows (≤66k on multimodal profiles, ≤72k on text profiles) while producing authentic sawtooth KV drops and periodic prefix-cache resets.
- **`max_model_len` note**: `data.synthetic_agentic.max_model_len` is intentionally omitted on compacting profiles because its static load-time validator assumes uncompacted monotonic growth across worst-case turns × depth; instead, context safety is enforced dynamically by mid-loop compaction and verified by realized-shape unit tests across 16 sessions per profile.
- **KV-pressure sizing rule (`1.5–3×` replica KV capacity)**: In vLLM automatic prefix caching (APC), LMCache, and host/tiered KV offloading, cache eviction is driven primarily by **aggregate concurrent KV memory pressure** rather than idle pause duration alone. Size `concurrent_sessions` (or total replica count) so that `sum(live KV across concurrent sessions) >= 1.5–3×` a single replica's HBM KV-cache capacity — e.g., at ~33k mean live tokens per session (~10–14 GB KV per session on a 72B dense model or ~2–3 GB on a 30B-A3B MoE model), `16–64` concurrent sessions reliably exceed single-replica HBM KV budgets and exercise LRU eviction and host/tier offloading during 4–25s human/tool pauses.

### Worst-Case Synchronous `pass^k` Parallel Attempts (`attempts_per_session: 4`)
Policy-sensitive conversational benchmarks (**tau3 / τ³-bench / τ-Knowledge**) evaluate reliability via `pass^k`, running `k` independent rollouts per task to measure consistency across stochastic tool calls and simulated user turns.
- Both `profiles/tau3.yaml` and `profiles/tau-replay.yaml` set **`attempts_per_session: 4`**, modeling a **worst-case synchronous `pass^k` prefix-burst sweep** where all 4 attempts launch concurrently at `t=0` (maximizing simultaneous shared-prefix fan-out pressure on the router and prefill queue; asynchronous or sequential `pass^k` spreads attempts across time with lower instantaneous burst load).
- Inside each session's `ReplayGraph`, all 4 parallel root events share a **byte-identical system head, tool catalog, and initial task prompt** at `t=0` and then branch into 4 independent seeded trajectories tagged with distinct `session_id_suffix` values (`::attempt:0` through `::attempt:3`). Branch failure isolation (`isolate_branch_failures: true`) ensures a failure in one attempt cancels only its own causal descendants rather than aborting sibling attempts.
- Customer user turns in `tau3.yaml` are calibrated to realistic contact-center dialogue lengths (`input_tokens_per_turn` lognormal mean 60, std 40, min 10, max 300), paired with moderate KB retrieval chunks (`tool_result_tokens` mean 1,100, max 3,500) and `48k→14k` compaction so peak prompts stay below 48k tokens.

### Occasional Multimodal Office/GUI Screenshots & Runtime Sliding-Window Eviction
Professional desktop and document-creation agents inspect rendered spreadsheets, slide decks, PDFs, and desktop layouts intermittently rather than after every text-only API lookup.
- `profiles/agents-last-exam.yaml` (`image_probability: 0.35`, `max_retained_images: 4`) and `profiles/enterprise-office.yaml` (`image_probability: 0.5`, `max_retained_images: 5`) attach deterministic seeded **`1280×720` (`720p`) PNG** screenshots via `attachment: user_followup` with **`pin_resolution_per_session: true`**. Non-visual tool steps keep pure-text prefixes intact instead of invalidating the KV prefix on every single step.
- **Runtime image retention**: `max_retained_images` is enforced at runtime after live output substitution, replacing the oldest image parts with `[prior screenshot omitted]` without overwriting live assistant outputs — faithfully modeling both vision-encoder prefill cost (~1,176 visual tokens per 720p image under 28×28 ViT patches) and the server-side KV-cache prefix invalidation triggered when an older screenshot ages out of the sliding window.
- **Synthesized media caveat**: Deterministic solid-color PNG screenshots accurately model VLM image-patch token budgets and vision-encoder resolution geometry, though their compressed HTTP payload bytes are smaller than photographic desktop captures (5–60× smaller wire bytes).

### Routing Headers (`session_token_header_key` vs `session_id_header_key`) & Sub-Agent Suffixes
- **Server-assigned session tokens (`api.session_token_header_key: x-session-token`)**: Every profile configures `session_token_header_key: x-session-token` for `llm-d` Endpoint Picker (EPP) session-affinity plugins. Under this mode, the client sends **no** token header on the initial `t=0` request; when the router returns `x-session-token` in a response header, `inference-perf` echoes it on subsequent requests belonging to the same session stream (`<session_id>`, `<session_id>::attempt:<k>`, or spawned sub-agent `<session_id>::sa:d<depth>:sub<c>`).
- **Client-supplied session IDs (`api.session_id_header_key`)**: If your router or load balancer expects a client-generated session identifier on **every** request including `t=0` (rather than server-assigned response tokens), add `--api.session_id_header_key x-session-id` (or set `api.session_id_header_key` in the YAML).
- **Controlled A/B KV-cache / routing parity**: For apples-to-apples single-attempt replay parity on `agent_trajectory_replay` (with `attempts_per_session: 1`), override `disable_output_substitution: true` and `server.ignore_eos: true`; the replay runtime preserves `ignore_eos: true` and drops forced `tool_choice` so every trial sends identical prompt bytes and decodes exact target token counts. (Note: `disable_output_substitution: true` is rejected when `attempts_per_session > 1` on `agent_trajectory_replay` because identical non-root turns would artificially produce 100% cross-attempt prefix hits.)

## 3. Real Trace Replay Options (`agent_trajectory_replay` & `otel_trace_replay`)

### Local tau-bench / tau2 / tau3 OpenAI Message Replay
Export recorded trajectories as JSON or JSONL files under `./traces/tau_trajectories` and run `profiles/tau-replay.yaml` (`data.type: agent_trajectory_replay`, `format: openai_messages`, `attempts_per_session: 4`).

### Zero-Download Public TAU2 Replay via `otel_trace_replay`
To replay real recorded **TAU2** (Airline, Retail, and Telecom) multi-turn policy-agent traces directly from HuggingFace without local files, use `otel_trace_replay` against `Exgentic/agent-llm-traces-v2` with a benchmark filter:

```yaml
api:
  type: chat
  streaming: true
  session_token_header_key: x-session-token
load:
  type: trace_session_replay
  num_workers: 4
  worker_max_concurrency: 512
  base_seed: 42
  stages:
    - concurrent_sessions: 16
      session_rate: 1.0
      num_sessions: 64
      max_stage_duration: 1800
    - concurrent_sessions: 32
      session_rate: 1.5
      num_sessions: 128
      max_stage_duration: 1800
server:
  type: vllm
  model_name: Qwen/Qwen3-Coder-30B-A3B-Instruct
  base_url: http://localhost:8000
tokenizer:
  pretrained_model_name_or_path: Qwen/Qwen3-Coder-30B-A3B-Instruct
data:
  type: otel_trace_replay
  otel_trace_replay:
    hf_dataset_path: Exgentic/agent-llm-traces-v2
    use_static_model: true
    static_model_name: Qwen/Qwen3-Coder-30B-A3B-Instruct
    include_errors: false
    skip_invalid_files: true
    bad_tool_call_handling: use_recorded
    truncated_output_handling: use_recorded
    # Filter TAU2 Airline, Retail, and Telecom sessions fitting a 128k+ window
    # (lower max_tokens threshold to 25000 when serving a 32k-native model).
    filter: "lambda x: str(x.get('benchmark', '')).startswith('tau2') and x.get('max_tokens', 0) < 120000"
report:
  request_lifecycle:
    summary: true
    per_stage: true
  session_lifecycle:
    summary: true
    per_stage: true
```

## 4. `llm-d` Stress Vectors & Optimization Mapping

- **Cross-Session Prefix-Aware Routing & Prefix Caching**: Exercised directly via `system_head_scope: theme` across all synthetic profiles — AutomationBench (48 distinct SaaS tools ≈ 11.7k shared prefix tokens across every session), tau3 (shared 6.1k policy+tool prefix plus 4-way synchronous root bursts), and the 2-root mixed baseline.
- **Session Affinity (`x-session-token` / `x-session-id`)**: Keeps growing multi-turn sessions, per-attempt `::attempt:<k>` streams, and spawned `::sa:d<depth>:sub<c>` sub-agents sticky to warm KV replicas across 4–25s user/tool pauses.
- **KV-Cache Offloading (Host RAM / Tiered Storage)**: Critical when aggregate live KV across `16–64` concurrent sessions reaches `1.5–3×` single-replica HBM capacity — especially `tau3.yaml` (64–256 active attempt streams pausing 10s between user turns) and `agents-last-exam.yaml` (long-horizon 64k-token sessions).
- **Chunked Prefill & P/D Disaggregation**: Smooths TTFT and ITL interference when large KB retrievals, 48-tool cold prefixes, and 720p screenshots arrive alongside long 1,200–4,096 token deliverable decodes.
- **Vision-Encoder Prefill Pipelines**: Exercised by `agents-last-exam.yaml` (`image_probability: 0.35`, `max_retained_images: 4`) and `enterprise-office.yaml` (`image_probability: 0.5`, `max_retained_images: 5`).

## 5. Quick Start, Smoke Overrides & Full 122-Task ALE Cohort

```bash
# Primary mixed Knowledge Work workload
inference-perf --config_file workload-catalog/knowledge-work/inference-perf.yaml

# Individual benchmark profiles
inference-perf --config_file workload-catalog/knowledge-work/profiles/automationbench.yaml
inference-perf --config_file workload-catalog/knowledge-work/profiles/agents-last-exam.yaml
inference-perf --config_file workload-catalog/knowledge-work/profiles/tau3.yaml
inference-perf --config_file workload-catalog/knowledge-work/profiles/enterprise-office.yaml
inference-perf --config_file workload-catalog/knowledge-work/profiles/tau-replay.yaml
```

### Fast Smoke Override (5–10 Minutes)
Long-horizon profiles carry `max_stage_duration` safety caps (`1800–3600s` per stage) and run 4–5× concurrency waves per stage (~30–90 minutes end-to-end across all three stages). For quick CI or staging validation, override `load.stages` on the CLI:

```bash
inference-perf --config_file workload-catalog/knowledge-work/profiles/agents-last-exam.yaml \
  --load.stages '[{"concurrent_sessions": 4, "session_rate": 0.5, "num_sessions": 8, "max_stage_duration": 900}]'
```

### Running the Full 122-Task Agents' Last Exam Cohort in a Single Stage
By default, `profiles/agents-last-exam.yaml` sweeps concurrency (`4 -> 8 -> 16`) across `18 + 36 + 68 = 122` tasks (4.25–4.5× steady-state waves per stage). To evaluate the entire 122-task cohort at a single fixed concurrency in one batch stage:

```bash
inference-perf --config_file workload-catalog/knowledge-work/profiles/agents-last-exam.yaml \
  --load.stages '[{"concurrent_sessions": 24, "session_rate": 0.5, "num_sessions": 122, "max_stage_duration": 3600}]'
```

> **Model note**: Text-only profiles (`inference-perf.yaml`, `automationbench.yaml`, `tau3.yaml`, `tau-replay.yaml`) default to `Qwen/Qwen3-Coder-30B-A3B-Instruct` (262k native context), while multimodal screenshot profiles (`agents-last-exam.yaml`, `enterprise-office.yaml`) default to `Qwen/Qwen2.5-VL-72B-Instruct` (128k native context). Override `server.model_name`, `tokenizer.pretrained_model_name_or_path`, and `server.base_url` to target your deployment.

## 6. Provenance & Disclaimer

| Profile | Reference Benchmark / Workload Inspiration | Modeling Approach |
| :--- | :--- | :--- |
| `profiles/automationbench.yaml` | AutomationBench-style cross-app enterprise SaaS REST workflows | Synthetic procedural `ReplayGraph` (`saas_workflow_automation`, 48 distinct SaaS tools) |
| `profiles/agents-last-exam.yaml` | Agents' Last Exam v1.1 (122 professional tasks across O\*NET occupations) | Synthetic procedural `ReplayGraph` (`enterprise_knowledge_work`, 122 sessions, mid-loop compaction + 720p screenshots) |
| `profiles/tau3.yaml` | τ-bench / τ²-bench / τ³-bench (τ-Knowledge) multi-turn policy & KB agents | Synthetic procedural `ReplayGraph` (`enterprise_knowledge_work`, short customer turns + 4-way synchronous `pass^k` attempts) |
| `profiles/enterprise-office.yaml` | Enterprise Office / desktop assistant workflows (spreadsheets, docs, email, slides) | Synthetic procedural `ReplayGraph` (`enterprise_knowledge_work`, 720p screenshots at 50% step probability) |
| `profiles/tau-replay.yaml` | Exported OpenAI Chat trajectories from τ-bench / τ²-bench / τ³-bench runs | Real trajectory replay via `agent_trajectory_replay` (`format: openai_messages`, 4-way `pass^k`) |

> **Disclaimer**: These catalog entries and synthetic themes are **modeled on** published benchmark structure and serving characteristics for open-source inference systems benchmarking; they are **not affiliated with, endorsed by, or reproducing proprietary task data** from the referenced benchmark authors.
