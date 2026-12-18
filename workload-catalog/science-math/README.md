# Science & Math Agentic Benchmark Suite

This workload catalog entry models frontier **Science & Math** agentic and multimodal evaluation suites: sandboxed scientific computing with plot inspection (**Terminal-Bench-Science 0.1**), frontier research mathematics (**RiemannBench**), reinforcement-learning GPU kernel authoring (**CUDA / Triton Kernel RL**), and multi-agent **Scientific & Robotics Simulations**.

Unlike single-turn reasoning benchmarks (`workload-catalog/reasoning/`) or pure coding traces (`workload-catalog/agentic-trace-replay/`), Science & Math agents combine four distinct serving stress patterns in one domain:

1. **Parallel rollout / Best-of-N shared-prefix bursts** (`attempts_per_session: 5` and `8`) where $K$ independent trajectories launch simultaneously from a byte-identical problem prefix, with branch-scoped failure isolation (`isolate_branch_failures`) so an error in one rollout does not abort its siblings.
2. **Heavy decode output sequence lengths (OSL)** in research mathematics (`output_tokens_per_turn` mean 4,500, tail up to 16,384 tokens; SymPy/Lean 4/derivation tool-call payloads of 700–1,200 words) and GPU kernel authoring (`output_tokens_per_turn` mean 1,400; Triton/CUDA kernel tool-call payloads of 600–850 words).
3. **Bimodal sandbox, compiler, and simulator idle gaps** (2–20 s SymPy/Lean checks, bimodal 1–3 s syntax/AST vs. 9–30 s `nvcc`/Triton/NCU compile+profile runs, and 5–60 s MuJoCo/Isaac/CFD rollouts) that test KV-cache survival across inter-turn pauses.
4. **Occasional multimodal scientific figure & rendered-frame inspection** (`1024x768` diagnostic plots and `1280x720` simulation frames at `image_probability: 0.35`, root-only, pinned per session) with runtime sliding-window visual retention (`max_retained_images: 3–4`) and mid-loop sawtooth context compaction.

---

## 1. Benchmark Matrix

All text profiles default to `Qwen/Qwen3-Coder-30B-A3B-Instruct` (262k native context) and all multimodal profiles default to `Qwen/Qwen2.5-VL-72B-Instruct` (128k native context), with standardized `worker_max_concurrency: 512`, explicit `tokenizer:` and `report:` blocks, and `5×` steady-state `num_sessions / concurrent_sessions` ratios across every stage.

| Profile | Mode, Model & Prefix Scope | Multi-Turn, Fan-Out & Visual History | Decode & Tool-Wait Shape | Concurrency & Arrival Pattern | Primary `llm-d` Stress Vector |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`inference-perf.yaml`** *(Primary Mixed Suite)* | `synthetic_agentic`, `Qwen3-Coder-30B-A3B-Instruct`, `system_head_scope: theme` (`scientific_research_cli: 0.40`, `research_mathematics: 0.30`, `gpu_kernel_optimization: 0.30`) | 1–3 turns, 6–16 tool steps, `tool_result_tokens` mean 1,200, mid-loop compaction 48k→14k | Mixed OSL (realized mean 590, max 7,928; final answers mean 1,800, max 12,000); tool wait 2–45 s (mean 12 s) | Closed-loop cohort ladder: `concurrent_sessions: 4 → 8 → 16 → 24` (`num_sessions: 20 → 40 → 80 → 120`) | Multi-theme EPP prefix routing, mixed P/D load, KV retention under variable waits |
| **`profiles/terminal-bench-science.yaml`** *(Terminal-Bench-Science 0.1)* | `synthetic_agentic`, `Qwen2.5-VL-72B-Instruct`, `system_head_scope: theme` (`scientific_research_cli`) | **`attempts_per_session: 5`** (5-way shared-prefix burst), 8–22 tool steps, occasional **`1024x768` PNG plots** (`image_probability: 0.35`, `max_retained_images: 4`), mid-loop compaction 48k→14k | OSL mean 480 (max 2,400); `tool_result_tokens` mean 1,100; sandbox wait 1–15 s | Closed-loop cohort sweep: `concurrent_sessions: 4 → 8 → 16` (`num_sessions: 20 → 40 → 80`; **20 → 40 → 80** live attempt streams) | **5-way shared-prefix burst routing**, cross-session theme prefix caching, vision-encoder prefill, runtime sliding-window prefix invalidation |
| **`profiles/riemannbench.yaml`** *(RiemannBench)* | `synthetic_agentic`, `Qwen3-Coder-30B-A3B-Instruct` (`research_mathematics`) | 1–3 turns, 4–12 tool steps (SymPy, Lean 4, counterexample search), mid-loop compaction 28k→10k | **Extreme OSL**: final answers mean 4,500 (max 16,384) + 700–1,200-word proof/CAS tool payloads (realized mean 875, P/D 18.2); CAS/Lean wait 2–20 s | Closed-loop cohort ladder: `concurrent_sessions: 4 → 8 → 16 → 24` (`num_sessions: 20 → 40 → 80 → 120`) | **Decode-bound continuous batching**, KV memory growth during 10k+ token proofs, P/D decode-pool saturation |
| **`profiles/cuda-triton-kernel-rl.yaml`** *(CUDA / Triton Kernel RL)* | `synthetic_agentic`, `Qwen3-Coder-30B-A3B-Instruct`, `system_head_scope: theme` (`gpu_kernel_optimization`) | **`attempts_per_session: 8`** (8-way GRPO rollout group), 1 autonomous turn, 4–10 tool steps, `max_model_len: 131072` | High code OSL (final answers mean 1,400, max 4,800 + 600–850-word kernel tool payloads; realized mean 444); **bimodal waits**: 1–3 s fast syntax/AST (55%) vs. 9–30 s `nvcc`+NCU compile/profile (45%), `max_wait_ms: 35000` | Closed-loop RL rollout waves: `concurrent_sessions: 4 → 8 → 16` (`num_sessions: 20 → 40 → 80`; **32 → 64 → 128** active rollouts) | **8-way shared-prefix rollout fan-out**, KV offloading over GPU-verifier waits, decode straggler tail latency |
| **`profiles/scientific-robotics-sim.yaml`** *(Scientific & Robotics Simulations)* | `synthetic_agentic`, `Qwen2.5-VL-72B-Instruct` (`scientific_research_cli`) | **`fanout_probability: 0.5`**, `sub_agents_per_spawn: 2–4`, `max_depth: 2`, `max_events_per_session: 512`, occasional **`720p` PNG frames** (`image_probability: 0.35`, root-only, `max_retained_images: 3`), mid-loop compaction 36k→10k | OSL mean 550 (max 2,400); **long simulator waits** 5–60 s (mean 25 s) | **Ramp-limited closed-loop** sweeps: `concurrent_sessions: 4 → 10 → 20` (`session_rate: 0.5 → 1.0 → 1.5/s`, `num_sessions: 20 → 50 → 100`, `max_stage_duration: 1800`) | **KV-cache idle-gap survival** under 5–60 s simulation pauses + async sub-agent fan-out bursts (`::sa:` affinity) |
| **`profiles/terminal-bench-science-replay.yaml`** *(Harbor ATIF Replay)* | `agent_trajectory_replay` (`format: atif`), `Qwen2.5-VL-72B-Instruct` | **`attempts_per_session: 5`**, `image_retention_window: 4`, `synthesize_missing_images: true` (`1024x768`) | Recorded step timings (fallback 2 s, cap 15 s) and verbatim tool observations | Closed-loop cohort sweep: `concurrent_sessions: 4 → 8 → 16` (`num_sessions: 20 → 40 → 80`; **20 → 40 → 80** live attempt streams) | Faithful real-trace prefix sharing, Harbor ATIF observation/sub-agent & multimodal replay |

### Realized Offline Simulation Summary (16 Sessions / Profile)

Measured offline using `SyntheticAgenticDataGenerator` with whitespace token counting plus ViT patch visual token estimation (`ceil(w * h / 784)`), matching `workload-catalog/science-math/config.json` (generated from `inference-perf.yaml`):

| Profile | Realized Prompt Mean / Max (incl. Visual Tokens) | Realized OSL Mean / Max | Prefill / Decode Ratio | Sessions Compacted | Event-Cap Hits |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`inference-perf.yaml`** | 26,883 / 48,750 | 590 / 7,928 | 45.6 | 13 / 16 | 0 / 16 |
| **`profiles/terminal-bench-science.yaml`** | 26,759 / 48,622 *(up to 4,016 vis)* | 140 / 1,935 | 191.1 | 13 / 16 | 0 / 16 *(0 / 80 attempts)* |
| **`profiles/riemannbench.yaml`** | 15,923 / 27,893 | 875 / 16,223 | 18.2 | 12 / 16 | 0 / 16 |
| **`profiles/cuda-triton-kernel-rl.yaml`** | 10,216 / 24,328 | 444 / 4,617 | 23.0 | n/a *(uncompacted)* | 0 / 16 *(0 / 128 attempts)* |
| **`profiles/scientific-robotics-sim.yaml`** | 10,921 / 37,005 *(up to 3,528 vis)* | 156 / 2,400 | 69.8 | 8 / 16 | 0 / 16 |

---

## 2. Detailed Benchmark Characteristics

### 2.1 Terminal-Bench-Science 0.1 (`mini-swe` Vision Harness, 5 Attempts/Task)

Terminal-Bench-Science evaluates autonomous agents on containerized scientific workflows — data reduction, dark/flat calibration, FFT signal reconstruction, and diagnostic figure verification — running **5 parallel attempts per task** with a vision-enabled CLI harness:

- **5-Way Shared-Prefix Fan-Out & Cross-Session Theme Prefix**: Setting `attempts_per_session: 5` and `system_head_scope: theme` produces a byte-identical system prompt and tool catalog across all sessions plus 5 concurrent root trajectories per session sharing the exact task manifest at $t=0$. Each attempt diverges along its own seeded tool loop (`tool_loop_depth: 8–22`) carrying a unique `::attempt:<idx>` suffix, with `isolate_branch_failures` preventing a single failed attempt from aborting its 4 siblings.
- **Occasional Plot Inspection & Runtime Sliding-Window Retention**: Steps attach deterministic `1024x768` PNG figures probabilistically (`image_probability: 0.35`, `pin_resolution_per_session: true`, `include_subagents: false`, `attachment: user_followup`), modeling occasional diagnostic figure inspection rather than invalidating the prefix on every CLI command. `max_retained_images: 4` is enforced at **runtime** after live output substitution: once a trajectory exceeds 4 plots, the oldest image part is replaced by a short text placeholder while preserving live assistant answers and invalidating the wire prefix at the pruned slot. Mid-loop `context_compaction` (`48k → 14k`) keeps peak prompts (including up to ~4,016 visual tokens) well within 128k.
- **Real Trace Replay Companion**: `profiles/terminal-bench-science-replay.yaml` replays recorded Harbor ATIF v1.x trajectories (`./traces/terminal_bench_science`) with identical `attempts_per_session: 5` and `image_retention_window: 4` semantics, synthesizing deterministic `1024x768` PNGs whenever lightweight trace logs omit bundled plot files.

### 2.2 RiemannBench (Frontier Research Mathematics)

RiemannBench stresses long-horizon mathematical derivation and formal proof synthesis interleaved with symbolic algebra (`sympy_eval`), Lean 4 kernel checking (`lean4_check_proof`), theorem lookup, and bounded counterexample search:

- **Heavy Proof & Derivation Decode OSL**: Final answers follow a heavy-tailed lognormal distribution (`min: 800`, `mean: 4,500`, `max: 16,384`, `std_dev: 3,200`) and authoring tool calls (`sympy_eval`, `lean4_check_proof`, `write_derivation`) emit 700–1,200-word payloads via `x-payload-tokens`, producing an empirically decode-heavier realized profile (`prefill_decode_ratio: 18.2`, realized mean OSL 875, tail up to 16,223 tokens).
- **CAS / Lean Verification Pauses & Compaction**: `tool_call_latency_sec` spans `2–20 s` (`mean: 7 s`, `max_wait_ms: 20000`), and mid-loop `context_compaction` (`28k → 10k`) models periodic lemma consolidation on multi-turn proof chains so peak prompt + 16k decode remains well within context limits.

### 2.3 CUDA / Triton Kernel RL (KernelBench-Style Rollouts)

Kernel optimization RL training and evaluation (GRPO / Best-of-N) evaluates parallel groups of candidate CUDA C++ and Triton kernels against a shared PyTorch reference operator, compiling with `nvcc`/Triton, checking numerical parity, and profiling with Nsight Compute (`ncu`):

- **8-Way GRPO Shared-Prefix Rollout Group**: Setting `attempts_per_session: 8` and `system_head_scope: theme` fans each session into 8 concurrent rollouts sharing the identical kernel specification and reference-operator prompt at $t=0$ (and a shared theme head across sessions). At `concurrent_sessions: 16`, the serving stack sustains **128 active rollouts** concurrently, with `max_model_len: 131072` validated at load time.
- **Heavy Kernel Code Decode + Bimodal Compile/Profile Waits**: Kernel-authoring tool calls (`write_triton_kernel`, `write_cuda_kernel`, `submit_best_kernel`) emit 600–850-word payloads alongside `output_tokens_per_turn` (mean 1,400, max 4,800). Tool waits use a true bimodal mixture expression (`"Uniform(1.0, 3.0) + Binomial(1, 0.45) * Uniform(8.0, 27.0)"`, `max_wait_ms: 35000`) separating fast syntax/AST checks (**1–3 s**, ~55% of steps) from slow `nvcc`/Triton compile + `ncu` roofline profiling (**9–30 s**, ~45% of steps). Because RL rollout batches synchronize on the slowest trajectory in the group, tail ITL and decode stragglers directly cap RL step throughput.

### 2.4 Scientific & Robotics Simulations

Multi-step physics, CFD, and robotics control sweeps (MuJoCo, Isaac Physics, OpenFOAM, stiff ODE/MD solvers) combine hierarchical parameter-sweep orchestration with long offline simulation waits and rendered trajectory frames:

- **Async Sub-Agent Parameter Sweeps**: `fanout_probability: 0.5` with `sub_agents_per_spawn: 2–4` (`max_depth: 2`, `max_events_per_session: 512`) spawns parallel worker agents exploring parameter combinations concurrently while the orchestrator awaits async child completion reports. Spawned sub-agents carry `::sa:d<depth>:sub<c>` session-ID suffixes so sticky routers isolate sub-agent streams from the parent orchestrator.
- **Long Simulator Waits & KV-Pressure Survival**: `tool_call_latency_sec` models long simulator rollouts (`min: 5 s`, `mean: 25 s`, `max: 60 s`, `max_wait_ms: 60000`) paired with occasional root-only `720p` (`1280x720`) PNG simulation frames (`image_probability: 0.35`, `max_retained_images: 3`, `include_subagents: false`) and mid-loop `context_compaction` (`36k → 10k`).

---

## 3. Synthetic Domain Themes

Three domain-specific JSON themes in `inference_perf/assets/synthetic_themes/` back the procedural configs above:

- **`scientific_research_cli`**: Bash/Python scientific sandbox analysis, HDF5/FITS/Parquet inspection, calibration, FFT/Wiener signal reconstruction, diagnostic plot rendering, MuJoCo/Isaac/OpenFOAM simulation launches, and numerical assertion checks.
- **`research_mathematics`**: SymPy symbolic evaluation (`x-payload-tokens: 700`), Lean 4 proof type-checking (`x-payload-tokens: 950`), Mathlib/monograph theorem lookup, counterexample search, arbitrary-precision interval bounds, axiom audits, and formal derivation writeups (`x-payload-tokens: 1200`).
- **`gpu_kernel_optimization`**: Reference PyTorch operator inspection, Triton (`x-payload-tokens: 750`) and CUDA C++ (`x-payload-tokens: 850`) kernel authoring, `nvcc`/Triton compilation, numerical parity verification, Nsight Compute (`ncu`) roofline profiling, PTX/SASS register-spill inspection, CUDA Graph latency benchmarking, and submission reports (`x-payload-tokens: 600`).

---

## 4. Concurrency, Arrival Semantics, Session Affinity & KV-Pressure Sizing

### Arrival Patterns (Closed-Loop vs. Ramp-Limited Closed-Loop)

All six YAML configs run on `load.type: trace_session_replay` with count-bounded stages sized at **`num_sessions = 5 × concurrent_sessions`** so each stage reaches steady state rather than measuring only cold-start transients:

- **`inference-perf.yaml`, `terminal-bench-science.yaml`, `riemannbench.yaml`, `cuda-triton-kernel-rl.yaml`, `terminal-bench-science-replay.yaml`**: **Closed-loop cohort ladders** (`concurrent_sessions: 4 → 16/24`). As soon as a session completes, the next session is admitted up to `num_sessions`.
- **`scientific-robotics-sim.yaml`**: **Ramp-limited closed-loop sweeps** (`concurrent_sessions: 4 → 10 → 20` with `session_rate: 0.5 → 1.0 → 1.5/s`). Because `session_rate × E[session_duration]` (~590–1,770) far exceeds `concurrent_sessions` (4–20), `session_rate` paces only the initial launch ramp (preventing a lockstep `t=0` cold cohort) before dispatch becomes completion-driven closed-loop. It is **not** an open-loop arrival profile.

### Session Affinity Headers (`session_token_header_key` vs. `session_id_header_key`)

- **`api.session_token_header_key: x-session-token`** *(configured default)*: Echoes an opaque token **returned by the server/router** in response headers back onto subsequent turns of the same session. Because the server assigns the token on the first response, no `x-session-token` header is sent on the initial `t=0` request.
- **`api.session_id_header_key`** *(client-generated session ID)*: If your router or `llm-d` EPP scorer expects a client-supplied session identifier on **every** turn (including `t=0` and distinct `::attempt:<idx>` / `::sa:d<depth>:sub<c>` streams for parallel rollouts and spawned sub-agents), pass `--api.session_id_header_key x-session-id` (or your router's configured header name).

### KV-Cache Eviction & Offloading Sizing Rule

In vLLM APC, LMCache, and `llm-d` tiered KV-cache offloading, prefix eviction during idle tool/compiler/simulator waits is driven by **concurrent KV memory pressure** rather than idle wall time alone:

- To exercise real HBM KV-cache eviction and measure host-RAM / NVMe offloading gains (especially on `scientific-robotics-sim.yaml` and `cuda-triton-kernel-rl.yaml`), size `concurrent_sessions` and the replica's KV-cache budget so that **aggregate live KV across concurrent sessions reaches `1.5–3×` single-replica HBM KV capacity** (for example, adjusting `--gpu-memory-utilization` on vLLM or scaling `concurrent_sessions` across replicas). If total live KV stays below `1×` replica HBM capacity, blocks will remain resident in HBM even across 60 s waits.

### Multimodal Synthetic Image Caveat

`mediagen` synthesizes deterministic solid-color PNG payloads at exact target resolutions (`1024x768`, `1280x720`), faithfully reproducing VLM ViT patch counts and vision-encoder prefill compute (~1,004 visual tokens per `1024x768` plot, ~1,176 per `720p` frame at 28×28 patches). However, solid-color PNGs compress 5–60× smaller on the wire than real high-entropy plots or rendered physics frames; use `profiles/terminal-bench-science-replay.yaml` with real Harbor ATIF image attachments when benchmarking network/base64 ingress bandwidth.

---

## 5. Running the Benchmarks, Expected Runtime & Smoke Overrides

Point `server.base_url` and `server.model_name` (plus `tokenizer.pretrained_model_name_or_path` if changing model family) at your inference endpoint:

```bash
# Primary mixed Science & Math suite
inference-perf --config_file workload-catalog/science-math/inference-perf.yaml \
  --server.base_url http://localhost:8000

# Terminal-Bench-Science 0.1 (5 parallel attempts + occasional 1024x768 plot screenshots)
inference-perf --config_file workload-catalog/science-math/profiles/terminal-bench-science.yaml \
  --server.base_url http://localhost:8000

# RiemannBench (heavy proof/derivation decode OSL research math)
inference-perf --config_file workload-catalog/science-math/profiles/riemannbench.yaml \
  --server.base_url http://localhost:8000

# CUDA / Triton Kernel RL (8-way GRPO rollouts + bimodal compile/NCU waits)
inference-perf --config_file workload-catalog/science-math/profiles/cuda-triton-kernel-rl.yaml \
  --server.base_url http://localhost:8000

# Scientific & Robotics Simulations (sub-agent fan-out + 5-60s waits + occasional 720p frames)
inference-perf --config_file workload-catalog/science-math/profiles/scientific-robotics-sim.yaml \
  --server.base_url http://localhost:8000

# Real Harbor ATIF trajectory replay for Terminal-Bench-Science
inference-perf --config_file workload-catalog/science-math/profiles/terminal-bench-science-replay.yaml \
  --data.agent_trajectory_replay.trace_directory /path/to/terminal_bench_science_atif \
  --server.base_url http://localhost:8000
```

### Expected Wall-Clock Runtime & Smoke-Test Overrides

Because agent steps include realistic multi-second tool/compiler/simulator waits, full `5×` steady-state ladders run for tens of minutes per stage (approximate lower bounds assuming ~50 tok/s per-stream decode; higher cluster saturation extends runtime):

| Profile | Simulated Mean Session Critical Path | Approximate Full-Sweep Runtime | Notes |
| :--- | :--- | :--- | :--- |
| **`cuda-triton-kernel-rl.yaml`** | ~3.5 min *(~2.0 min pure wait)* | ~50–60 min *(3 stages)* | Shortest full sweep; 8 parallel rollouts/session |
| **`terminal-bench-science.yaml`** | ~5.8 min *(~3.3 min pure wait)* | ~85–100 min *(3 stages)* | 5 parallel attempts/session + vision encoding |
| **`riemannbench.yaml`** | ~10.3 min *(~2.8 min pure wait)* | ~3.0–3.5 hr *(4 stages)* | Decode-time dominated (up to 16k output tokens) |
| **`inference-perf.yaml`** | ~12.8 min *(~6.0 min pure wait)* | ~4.0–4.5 hr *(4 stages)* | Mixed 4-stage ladder across all 3 themes |
| **`scientific-robotics-sim.yaml`** | ~19.7 min *(~16.6 min pure wait)* | Capped at **<= 90 min** *(3 × 30 min `max_stage_duration: 1800`)* | Uncapped `5×` sweep would take ~4.5–5 hr; raise `max_stage_duration` (e.g. `7200`) for uncapped steady-state completion |

For fast smoke validation or CI checks (~2–5 minutes), override `--load.stages` on the CLI:

```bash
# Quick smoke override (single small stage, e.g. for scientific-robotics-sim or any profile)
inference-perf --config_file workload-catalog/science-math/profiles/scientific-robotics-sim.yaml \
  --server.base_url http://localhost:8000 \
  --load.stages '[{"concurrent_sessions": 2, "session_rate": 0.5, "num_sessions": 4, "max_stage_duration": 900}]'
```

> **Model context window & multimodal flags**: Compacting profiles (`inference-perf.yaml`, `terminal-bench-science.yaml`, `riemannbench.yaml`, `scientific-robotics-sim.yaml`) intentionally omit `max_model_len` because `SyntheticAgenticConfig.validate_max_model_len` projects worst-case uncompacted growth; mid-loop `context_compaction` bounds all realized prompts well below `128k` (measured peaks 27.9k–48.8k tokens including visual tokens). Serve at least `128k` context and enable multimodal input (e.g., `--limit-mm-per-prompt image=4`) for the vision profiles.

---

## 6. Provenance & Attribution

> **Disclaimer**: These synthetic benchmark profiles and domain themes are **modeled on** the publicly described workload shapes (turn structure, tool-wait regimes, rollout fan-out, and modality patterns) of the evaluation suites below for LLM serving performance benchmarking. They are **not affiliated with, endorsed by, or reproducing proprietary task prompts or datasets** from those benchmark authors.

| Profile | Modeled Benchmark / Workload Family | Source of Parameters | Real-Trace Option |
| :--- | :--- | :--- | :--- |
| `profiles/terminal-bench-science.yaml` | Terminal-Bench-Science 0.1 (`mini-swe` vision harness, 5 attempts/task) | Public harness characteristics (5-attempt fan-out, sandbox CLI + occasional diagnostic plot inspection) | `profiles/terminal-bench-science-replay.yaml` (Harbor ATIF v1.x) |
| `profiles/riemannbench.yaml` | Frontier research mathematics & formal proof agents (RiemannBench-style SymPy/Lean 4 workflows) | Public long-decode proof synthesis + CAS/formal-checker wait patterns | Synthetic (`research_mathematics` theme) |
| `profiles/cuda-triton-kernel-rl.yaml` | GPU kernel optimization RL rollouts (KernelBench / GRPO 8-way rollout style) | Public 8-way rollout fan-out + bimodal syntax-check vs. `nvcc`/NCU compile-profile cadence | Synthetic (`gpu_kernel_optimization` theme) |
| `profiles/scientific-robotics-sim.yaml` | Multi-agent physics/CFD/robotics simulation sweeps (MuJoCo / Isaac / OpenFOAM style) | Public hierarchical sweep fan-out + 5–60 s rollout wait + occasional rendered frame inspection | Synthetic (`scientific_research_cli` theme) |
| `inference-perf.yaml` & `config.json` | Combined Science & Math serving mix | Weighted mix (`0.40 / 0.30 / 0.30`); `config.json` statistics regenerated from 16-session offline simulation of `inference-perf.yaml`; SLOs anchored to MLPerf Server targets | Synthetic mix |
