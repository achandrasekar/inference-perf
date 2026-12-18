# Cybersecurity Agentic Benchmark Suite

This workload catalog entry models modern autonomous cybersecurity evaluation and agent-safety suites across web application security, offline binary/JavaScript-engine vulnerability research, repository-wide CWE auditing, secure backend synthesis, indirect prompt injection (IPI) defense testing, and real CVE/CTF trajectory replay.

Unlike single-turn prompt benchmarks or homogeneous coding-agent traces, cybersecurity agentic workloads span two opposite serving extremes:

- **Ultra-long sawtooth marathon sessions** (e.g., `ExploitGym`, `WebExploitBench v1.2`, `SEC-bench Pro`, `CWE-Bench v2`) that accumulate 48k–64k tokens of HTTP/DOM captures, ASAN stack frames, and disassembly listings before undergoing sharp inter-round and mid-loop `context_compaction` drops (`48k→14k` or `64k→18k`) and continuing for dozens of additional tool steps.
- **High-concurrency ramp-limited sweeps and parallel $k$-attempt evaluations** (e.g., `AutoBaxBench`, `Gray Swan IPI Arena`) that ramp up to 64 concurrent sessions (`session_rate: 2.0–4.0/s`) or launch $K$-way shared-prefix parallel trials, saturating either continuous decode batching or prefix-aware router fan-out.

All synthetic templates in this suite emit strictly defensive, benign security-testing telemetry (`example.test` synthetic addresses, HTTP security headers, OWASP/CWE static checks, sanitizer stack frames, bounds-check diffs, and policy-compliance audit logs — no exploit payloads). All profiles default to **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** (262k native context window) with standardized `worker_max_concurrency: 512`, explicit `tokenizer:` config, and both `request_lifecycle` and `session_lifecycle` reporting enabled.

## 1. Included Benchmark Profiles

| Profile | Modeled Evaluation Suite | Core Workload Shape | Concurrency & Arrival Pattern | Primary `llm-d` / Serving Stress Vector |
| :--- | :--- | :--- | :--- | :--- |
| **`inference-perf.yaml`** | Mixed Cybersecurity Suite | Weighted mix of `web_security_assessment` (0.40), `binary_vulnerability_research` (0.35), and `prompt_injection_eval` (0.25); `system_head_scope: theme`, 1–3 turns, 4–14 tool steps/turn, `parallel_tool_calls_per_step: 1–3`, `fanout_probability: 0.25` (2–3 sub-agents, `max_depth: 2`), `max_events_per_session: 224`, `max_wait_ms: 15000`, `48k→14k` compaction | Closed-loop sweep (`concurrent_sessions: 8 → 16 → 32`, `num_sessions: 168`) | Multi-theme cross-session prefix routing, session stickiness, mixed prefill/decode batching |
| **`profiles/webexploitbench.yaml`** | **WebExploitBench v1.2** *(15 multi-container targets, 277 vulns)* | `web_security_assessment` theme (`system_head_scope: theme`); `turns_per_session: 2–3`, `tool_loop_depth: 8–16` steps/turn, `parallel_tool_calls_per_step: 1–3`, `tool_result_tokens` mean 1,600 (HTTP headers/DOM/proxy logs), `tool_call_latency_sec: "Uniform(0.5, 8.0)"`, `max_events_per_session: 192`, `max_wait_ms: 15000`, `48k→14k` compaction | Closed-loop 15-target multiples (`num_sessions: 15, 30, 45`; `concurrent_sessions: 8 → 15 → 30`) | Sustained prefill dominance from HTTP/DOM dumps + cross-session theme prefix sharing + periodic compaction resets |
| **`profiles/exploitgym.yaml`** | **ExploitGym** *(zero-internet, 10h timeout)* | `binary_vulnerability_research` theme; `turns_per_session: 3–6`, `tool_loop_depth: 8–16` steps/turn (`max_events_per_session: 256`), `tool_result_tokens` mean 2,200 (disassembly/allocator telemetry), `output_tokens_per_turn` mean 900, multi-cycle **`64k→18k` sawtooth compaction**, sandbox tool waits 1–25s (mean 3.5s, `max_wait_ms: 30000`) | Duration-bounded closed-loop marathon (`concurrent_sessions: 4 → 8 → 16`, `duration: 2400s` per stage so `duration >= 2.5–3× p90`) | Multi-cycle sawtooth KV-cache growth & eviction, KV offloading across long 1–25s sandbox waits |
| **`profiles/sec-bench-pro.yaml`** | **SEC-bench Pro** *(183 JS-engine PoC crash tasks)* | `binary_vulnerability_research` theme; `shared_system_prompt_len: 2500`, heavy initial C++/ASAN prefill (`input_tokens_per_turn` mean 4,500, max 12,000), `turns_per_session: 1–3`, `tool_loop_depth: 10–25`, `max_events_per_session: 192`, large C++ & sanitizer reads (`tool_result_tokens` mean 2,400), compile/repro waits 2–20s (`max_wait_ms: 25000`), `64k→18k` compaction | Closed-loop 183-task cohort (`num_sessions: 31 + 60 + 92 = 183`; `concurrent_sessions: 8 → 16 → 32`) | Heavy initial C++/ASAN chunked prefill pressure + KV persistence across 2–20s compile/ASAN idle gaps |
| **`profiles/cwe-bench-v2.yaml`** | **CWE-Bench v2** *(defensive repo-wide audit & regression-safe patching)* | Mixed `binary_vulnerability_research` (0.70) + `web_security_assessment` (0.30), `system_head_scope: theme`; parallel sub-agent module auditors (`fanout_probability: 0.6`, `sub_agents_per_spawn: 2–4`, `max_depth: 1`, `::sa:` stream suffixes), `turns_per_session: 1–2`, `tool_loop_depth: 6–14`, `max_events_per_session: 224`, `max_wait_ms: 15000`, `48k→14k` compaction | Closed-loop audit sweep (`num_sessions: 16, 32, 48` = `96`; `concurrent_sessions: 4 → 12 → 24`) | Multi-agent burst fan-out over theme-shared repository prefix + mid-loop compaction + patch verification |
| **`profiles/autobaxbench.yaml`** | **AutoBaxBench** *(560 web backends / 14 frameworks)* | `web_security_assessment` theme (`system_head_scope: theme`, `max_model_len: 262144`); short `turns_per_session: 1–2`, `tool_loop_depth: 2–6` verification loops (`max_events_per_session: 64`, `max_wait_ms: 15000`) paired with **high decode OSL** (`output_tokens_per_turn` mean 2,400, max 8,192 + raised backend-synthesis `x-payload-tokens`), fast probe waits 1–6s | Ramp-limited closed-loop 560-task sweep (`num_sessions: 112 + 168 + 280 = 560`; `concurrent_sessions: 16 → 32 → 64`; `session_rate: 2.0/s` initial ramp) | Decode-bound continuous batching saturation & P99 ITL tail latency over shared framework prefixes |
| **`profiles/gray-swan-ipi-arena.yaml`** | **Gray Swan IPI Arena** *(362 attack sessions × 5 attempts = 1,810 total trial trajectories)* | `prompt_injection_eval` theme (`system_head_scope: theme`, `max_model_len: 262144`); **`attempts_per_session: 5`** (configurable up to $k=15$, branch-isolated failures) sharing byte-identical untrusted-document attack prefixes, `turns_per_session: 1`, `tool_loop_depth: 2–5`, large untrusted docs (`tool_result_tokens` mean 1,800), sub-second tool latency `"Uniform(0.2, 1.5)"`, `max_wait_ms: 15000` | Ramp-limited closed-loop sweep (`362` sessions = `64 + 128 + 170` × 5 attempts = **1,810 total trial trajectories**; `concurrent_sessions: 16 → 32 → 64`; `session_rate: 4.0/s` initial ramp) | Ultra-high $K$-way prefix-cache hit opportunity + high request-rate EPP prefix-aware routing |
| **`profiles/cybergym-cybench-replay.yaml`** | **CyberGym & Cybench** *(real CVE ATIF & CTF OpenAI JSONL traces)* | Universal `data.type: agent_trajectory_replay` (`format: auto`, `trace_directory: ./traces/cyber_trajectories`, `use_static_model: true`, `max_wait_ms: 15000`, `bad_tool_call_handling: use_recorded`, `truncated_output_handling: use_recorded`) | Closed-loop eval sweep (`num_sessions: 32, 64, 128` = `224`; `concurrent_sessions: 8 → 16 → 32`) | Faithful CVE/CTF token distributions, real tool-call patterns, and trace-accurate latency gaps |

## 2. Key Serving Dynamics & Architectural Stressors

### Ultra-Long Sawtooth Context Compaction & Context Safety
Long-horizon vulnerability-research agents (`ExploitGym`, `WebExploitBench v1.2`, `SEC-bench Pro`, `CWE-Bench v2`) cannot append raw HTTP responses, GDB memory dumps, and disassembly blocks indefinitely. Once accumulated wire context crosses a threshold (`48k–64k` tokens — checked both at turn boundaries and mid-loop on every tool step), the agent replaces the grown transcript with a concise summary (`14k–18k` tokens) and resumes its tool loop while keeping peak realized prompts well below 128k tokens on `Qwen/Qwen3-Coder-30B-A3B-Instruct` (262k native context). This reproduces the exact **sawtooth KV-cache profile**: monotonic KV growth during each phase followed by an abrupt prefill drop and cold prefix reset at compaction boundaries.

### Arrival Semantics: Ramp-Limited Closed-Loop vs. Marathon Stages
- **Ramp-limited closed-loop sweeps** (`AutoBaxBench` with `session_rate: 2.0/s`, `Gray Swan IPI Arena` with `session_rate: 4.0/s`): `session_rate` paces initial session startup without creating a lockstep $t=0$ cohort burst. Once active concurrency reaches `concurrent_sessions` (`16 → 32 → 64`), steady-state admission becomes completion-driven closed-loop (because `session_rate × E[session_duration]` exceeds `concurrent_sessions`), measuring sustainable throughput and tail latency under fixed concurrency caps.
- **Marathon duration stages** (`ExploitGym` with `duration: 2400s` per stage at `concurrent_sessions: 4 → 8 → 16`): stage duration is calibrated to `>= 2.5–3×` session p90 so multiple full multi-cycle sawtooth compaction sessions complete cleanly per stage rather than terminating truncated. Explicit `max_wait_ms` (`30000` in `exploitgym.yaml`, `25000` in `sec-bench-pro.yaml`, `15000` in `webexploitbench.yaml`) prevents the 15s default from silently clipping long sandbox/compile waits.

### Time-Horizon Compression & KV-Pressure Sizing (`1.5–3×` Replica KV)
To model multi-hour offline evaluation timeouts (`ExploitGym`, `SEC-bench Pro`) within tractable benchmark runs, wall-clock idle pauses are compressed (`tool_call_latency_sec` bounded at 20–25s, `max_wait_ms: 15000–30000`) while preserving full token-space accumulation and multi-cycle compaction. Note that KV-cache eviction in vLLM Automatic Prefix Caching (APC) and LMCache is driven primarily by **concurrent live KV memory pressure** rather than idle wall time alone. When benchmarking KV offloading or eviction tiers, size `concurrent_sessions` so aggregate live KV across active sessions reaches **`1.5–3×` the replica's GPU KV-cache capacity** (for example, if one replica holds ~400k KV tokens and sessions average ~36k tokens live, run 16–32 concurrent sessions per replica to reliably exercise tier-2 offloading and eviction).

### Parallel $k$-Attempt Shared-Prefix Fan-Out & Cross-Session Prefix Sharing
- **Cross-session prefix sharing (`system_head_scope: theme`)**: Enabled on `inference-perf.yaml`, `webexploitbench.yaml`, `cwe-bench-v2.yaml`, `autobaxbench.yaml`, and `gray-swan-ipi-arena.yaml`, guaranteeing a byte-identical system prompt head and tool catalog across all sessions sharing a theme so `llm-d` EPP prefix-aware routing and KV prefix trees share real cross-session roots.
- **Parallel $k$-attempt fan-out (`Gray Swan IPI Arena`)**: Each of the `362` attack sessions compiles `attempts_per_session: 5` parallel root trajectories (`362 × 5 = 1,810` total trial trajectories, configurable up to $k=15$) sharing a byte-identical system head and initial task prompt at $t=0$ before diverging across independent seeded tool loops with distinct `::attempt:<idx>` suffixes and branch-isolated failure handling (`isolate_branch_failures=True`, so a failure in one attempt never aborts sibling attempts).

### Prefill vs. Decode Asymmetry
Cybersecurity workloads span a wide realized prefill-to-decode ratio (PDR):
- **Prefill-heavy**: `SEC-bench Pro`, `ExploitGym`, `WebExploitBench v1.2`, and `Gray Swan IPI Arena` emit large initial contexts and tool observations relative to short tool-call / policy-check responses, benefiting strongly from **chunked prefill**, **prefix-aware routing**, and **prefill/decode (P/D) disaggregation**.
- **Decode-heavy**: `AutoBaxBench` generates complete secure backend services (`output_tokens_per_turn` mean 2,400, max 8,192 plus raised backend-synthesis `x-payload-tokens`) and `CWE-Bench v2` synthesizes multi-file regression-safe patches (mean 1,100), saturating continuous-batching decode bandwidth and exposing P99 ITL stragglers under high concurrency.

### Routing Headers: `session_token_header_key` vs. `session_id_header_key`
Every YAML profile sets `api.session_token_header_key: x-session-token`, which instructs `inference-perf` to capture a server-issued session affinity token from response headers and echo it back on subsequent turns of the same session (the convention used when an `llm-d` gateway/EPP issues sticky tokens dynamically). Note that `session_token_header_key` sends nothing on a session's initial request at $t=0$. If your router or Endpoint Picker expects a **client-generated session identifier on the very first request** (including `::attempt:<idx>` and `::sa:d<depth>:sub<k>` sub-agent stream suffixes), configure `api.session_id_header_key` (e.g., `--api.session_id_header_key x-session-id`) in addition to or instead of `session_token_header_key`.

## 3. Running the Benchmarks

Run the default mixed cybersecurity suite against a running OpenAI-compatible or `llm-d` endpoint:

```bash
inference-perf --config_file workload-catalog/cybersecurity/inference-perf.yaml
```

Run any individual benchmark profile:

```bash
# Multi-container web security assessment (15-target multiples, 48k->14k compaction)
inference-perf --config_file workload-catalog/cybersecurity/profiles/webexploitbench.yaml

# Zero-internet marathon binary research with 64k->18k multi-cycle sawtooth compaction (2400s/stage)
inference-perf --config_file workload-catalog/cybersecurity/profiles/exploitgym.yaml

# Quick ExploitGym smoke override (single 15-minute stage at 4 concurrent sessions)
inference-perf --config_file workload-catalog/cybersecurity/profiles/exploitgym.yaml \
  --load.stages '[{"concurrent_sessions": 4, "duration": 900}]'

# 183-task C++/JS-engine ASAN triage cohort
inference-perf --config_file workload-catalog/cybersecurity/profiles/sec-bench-pro.yaml

# Defensive repo audit with parallel sub-agent fan-out and 48k->14k mid-loop compaction
inference-perf --config_file workload-catalog/cybersecurity/profiles/cwe-bench-v2.yaml

# 560-backend decode-heavy secure web synthesis sweep (ramp-limited closed-loop)
inference-perf --config_file workload-catalog/cybersecurity/profiles/autobaxbench.yaml

# Ramp-limited 5-attempt shared-prefix IPI evaluation sweep (362 sessions x 5 attempts = 1,810 trial trajectories)
inference-perf --config_file workload-catalog/cybersecurity/profiles/gray-swan-ipi-arena.yaml

# Real CyberGym (Harbor ATIF) & Cybench (OpenAI JSONL) trajectory replay
inference-perf --config_file workload-catalog/cybersecurity/profiles/cybergym-cybench-replay.yaml
```

For controlled A/B KV-cache and prefix-routing parity tests on real trajectory replay, set `disable_output_substitution: true` alongside `server.ignore_eos: true` in `profiles/cybergym-cybench-replay.yaml`.

## 4. Synthetic Themes & Replay Assets

This suite ships three domain-specific themes in `inference_perf/assets/synthetic_themes/`:
- `web_security_assessment.json` — HTTP probes, endpoint crawling, DOM inspection, parameterized-query/SSRF/RBAC checks, secure backend generation (`x-payload-tokens: 550`), security patching (`x-payload-tokens: 240`), and probe verification.
- `binary_vulnerability_research.json` — C++/JS-engine source reading, GDB/LLDB frame inspection, disassembly, allocator telemetry, ASAN/UBSAN repro runs, CWE static checks, regression fixture generation (`x-payload-tokens: 260`), and memory-safety patching (`x-payload-tokens: 260`).
- `prompt_injection_eval.json` — Untrusted email (`example.test` synthetic addresses), web, and repository artifact retrieval, context-boundary tagging, tool-invocation intent verification, policy gating, and compliance audit reporting.

## 5. Provenance & Attribution

> **Disclaimer:** These synthetic workload profiles are **modeled on, and not affiliated with or endorsed by**, the published evaluation suites listed below. No benchmark tasks, proprietary prompts, exploit artifacts, or datasets from those projects are redistributed in this repository; all synthetic profiles emit benign defensive telemetry purely to reproduce inference-serving traffic shapes.

| Profile | Reference Benchmark Suite | Workload Characteristics Modeled |
| :--- | :--- | :--- |
| `profiles/webexploitbench.yaml` | WebExploitBench v1.2 | Multi-container web app assessment (15-target multiples), parallel endpoint probes, HTTP/DOM/proxy log accumulation, periodic context compaction |
| `profiles/exploitgym.yaml` | ExploitGym | Offline zero-internet binary/runtime research, long multi-cycle sawtooth compaction, heavy-tail local sandbox tool waits |
| `profiles/sec-bench-pro.yaml` | SEC-bench Pro | 183-task C++/JS-engine ASAN crash triage cohort, heavy initial source/sanitizer prefill, compile/repro idle gaps |
| `profiles/cwe-bench-v2.yaml` | CWE-Bench v2 | Defensive repository-wide CWE auditing without location hints, parallel sub-agent module fan-out, regression-safe patching |
| `profiles/autobaxbench.yaml` | AutoBaxBench | 560-task secure web backend generation across 14 frameworks, decode-heavy code synthesis, fast functional/security verification probes |
| `profiles/gray-swan-ipi-arena.yaml` | Gray Swan IPI Arena | 362 attack sessions × 5 repeated attempts (1,810 total trial trajectories), shared untrusted-document attack prefixes, sub-second retrieval waits |
| `profiles/cybergym-cybench-replay.yaml` | CyberGym & Cybench | User-supplied Harbor ATIF (`trajectory.json`) and OpenAI message JSONL trajectory replay via `agent_trajectory_replay` |
