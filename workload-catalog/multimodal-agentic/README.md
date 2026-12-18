# Multimodal Agentic Benchmarks (Visual Document Research & Vision GUI Agents)

This catalog entry benchmarks **multimodal agentic workloads** where a Vision-Language Model (VLM) alternates between visual perception (high-resolution document pages, cropped charts, browser/desktop screenshots) and structured tool execution inside causally dependent multi-turn sessions.

It models two complementary workload families:

1. **Multimodal Knowledge Agent (MKA / Climb WSR)**: Multi-turn web-search and visual-document reasoning agents inspecting PDF reports, multi-series charts, and spreadsheets via page rendering, bounding-box crop-and-zoom, layout-aware OCR, table extraction, and arithmetic verification.
2. **Vision-Driven Browser & GUI Agents (OSWorld, VisualWebArena, WebArena)**: Observe-Reason-Act computer-use agents (CUAs) running multi-round visual control loops over live desktop and browser viewports, combining screenshots with pruned DOM/accessibility trees and emitting short structured UI actions (`click`, `type_text`, `scroll`, `open_url`, `read_dom`, `switch_tab`).

---

## 1. Controlled A/B Visual History Policies: Sliding Window vs. Append-Only + Compaction

A defining systems trade-off in multimodal agent harnesses is **how older screenshots are managed across a multi-step trajectory**. This suite ships a **strictly controlled A/B pair** (`profiles/vision-browser-gui-sliding.yaml` vs. `profiles/vision-browser-gui-compacting.yaml`) so serving stacks such as **llm-d** can be evaluated directly under both policies without confounding variables.

Both configs share **100% identical** loop geometry (`turns_per_session: Uniform(3, 6)`, `tool_loop_depth: Uniform(4, 8)`), token distributions (`tool_result_tokens` mean `1,000`, `input_tokens_per_turn` mean `350`, `output_tokens_per_turn` mean `120`), timing (`tool_call_latency_sec` and `user_think_time_sec` both `Uniform(0.5, 2.5)`), image spec (`720p` 60% / `1080p` 40% JPEG, `pin_resolution_per_session: true`), cross-session prefix scope (`system_head_scope: theme`), `load.stages`, and `seed: 202`. They differ **only** in memory policy:

| Policy | Config Profile | Visual Context Mechanism | Prefix-Cache Behavior | Required vLLM Flag | Primary Resource Pressure |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Sliding-Window Visual Retention** | `profiles/vision-browser-gui-sliding.yaml` | `max_retained_images: 3`, `context_compaction: null`. Keeps only the 3 newest screenshots per request and replaces older `image_url` parts at runtime with `[Earlier screenshot omitted from context window.]`. | **Prefix-cache invalidation on eviction**: once a session passes 3 images, mutating the earliest image slot invalidates the wire prefix at that exact message position on every subsequent step, forcing KV recomputation of the trailing suffix. | `--limit-mm-per-prompt image=8` | Vision-encoder compute + repeated suffix prefill recomputation (high prefill:decode). |
| **Append-Only + Periodic Compaction** | `profiles/vision-browser-gui-compacting.yaml` | `max_retained_images: null`, `context_compaction: 36,000 → 10,000` (evaluated at both round boundaries and mid-loop using text + resolution-derived visual tokens). | **High prefix-cache reuse between compactions**: every step within a compaction window strictly appends to a byte-identical prefix (preserving up to ~16 images before reset), maximizing prefix-cache hits and prefix-aware router affinity until the sawtooth reset. | `--limit-mm-per-prompt image=32` | Peak multimodal KV-cache memory footprint + periodic sawtooth compaction resets. |

### How Runtime Sliding-Window Retention Works

In `inference-perf`, `ReplayGraph` keeps compile-time `input_segments` cleanly **append-only** (`shared` + `output` + `unique`) and sets `GraphCall.max_retained_images` on each event. At replay time, `SessionChatCompletionAPIData` runs `_apply_runtime_image_retention()` at the end of `wait_for_predecessors_and_substitute()` — **after** live predecessor assistant outputs and tool calls have been substituted into the prompt. Older `image_url` parts are replaced in place with `[Earlier screenshot omitted from context window.]`, which:

- **Preserves live assistant outputs and tool calls** (earlier turns are never reverted to compile-time placeholders).
- **Preserves message counts and segment cursors** across subsequent turns.
- **Invalidates the wire prefix at the exact evicted image slot**, reproducing authentic server-side KV-cache eviction/recomputation behavior on vLLM/SGLang.

---

## 2. Profile Matrix & Realized Simulation Stats

All profiles standardize on `server.model_name: Qwen/Qwen2.5-VL-72B-Instruct`, an explicit matching `tokenizer:` block, `load.worker_max_concurrency: 512`, `report.request_lifecycle: {summary: true, per_stage: true}`, `system_head_scope: theme` (cross-session system-head and tool-catalog prefix sharing per theme), and `pin_resolution_per_session: true` (a session stays on one device/viewport resolution instead of flipping mid-session).

| Profile | Generator & Theme | Resolution & Encoding | Memory Policy | Loop Shape & Timing | Concurrency & Stages |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `inference-perf.yaml` *(default mix)* | `synthetic_agentic` (`multimodal_knowledge_agent`: 0.45, `vision_browser_gui_agent`: 0.55) | Pinned per session: `720p` (55%), `1080p` (35%), `1440x1024` (10%) JPEG, 1 img/step | `max_retained_images: 4` | 1–3 turns, 6–14 steps, `tool_result_tokens` mean 950, `max_wait_ms: 20000` | `concurrent_sessions: 4 → 12 → 24`, `session_rate: 1.0 → 2.0/s`, `300s`/stage |
| `profiles/mka-climb-wsr.yaml` | `synthetic_agentic` (`multimodal_knowledge_agent`) | Pinned per session: `1080p` (45%), `1440x1024` (35%), `720p` (20%) PNG, 1–2 imgs/step | `max_retained_images: 6` + `context_compaction: 64k → 16k` | 2–4 turns, 4–10 steps, 1–2 parallel calls, `user_think_time_sec: 5–20s`, `max_wait_ms: 25000` | `concurrent_sessions: 4 → 12 → 24`, `session_rate: 1.0/s`, `360s`/stage |
| `profiles/vision-browser-gui-sliding.yaml` | `synthetic_agentic` (`vision_browser_gui_agent`) | Pinned per session: `720p` (60%), `1080p` (40%) JPEG, 1 img/step | `max_retained_images: 3`, no compaction (`seed: 202`) | 3–6 turns, 4–8 steps/turn, `tool_result_tokens` mean 1,000, tight `0.5–2.5s` waits | `concurrent_sessions: 4 → 16 → 32` (closed-loop), `300s`/stage |
| `profiles/vision-browser-gui-compacting.yaml` | `synthetic_agentic` (`vision_browser_gui_agent`) | Pinned per session: `720p` (60%), `1080p` (40%) JPEG, 1 img/step | Append-only + `context_compaction: 36k → 10k` (`seed: 202`) | 3–6 turns, 4–8 steps/turn, `tool_result_tokens` mean 1,000, tight `0.5–2.5s` waits | `concurrent_sessions: 4 → 16 → 32` (closed-loop), `300s`/stage |
| `profiles/osworld-replay.yaml` | `agent_trajectory_replay` (`format: multimodal_gui`) | Recorded screenshots (or synthetic `1920x1080` PNG fallback) | `image_retention_window: 3` | Recorded OSWorld / VisualWebArena trajectories (`num_dataset_entries: 112`, `max_wait_ms: 10000`) | `concurrent_sessions: 4 → 16 → 32`, `num_sessions: 16 / 32 / 64` (sum = 112) |

### Offline 16-Session Realized Shape Summary

Measured offline across 16 sessions per `synthetic_agentic` profile (whitespace tokenizer + resolution-based visual token estimate $\lceil W \times H / 784 \rceil$ matching 28×28 spatial-merge ViT patches, i.e. `1,176` tok for 720p, `1,881` tok for 1440×1024, `2,645` tok for 1080p):

| Profile | Events / Session (mean / max) | Total Input Tokens: Text + Visual (mean / p95 / max) | Output Tokens (mean) | Prefill : Decode | Retained Images / Call (mean / max) | Compaction Firing | Pure Wait / Session (p50 / p90) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `inference-perf.yaml` | 30.7 / 45 (0/16 cap) | 26,270 / 45,494 / 50,789 | 109.7 | 239.5:1 | 3.80 / 4 | 0/16 (off) | 63.0s / 79.0s |
| `mka-climb-wsr.yaml` | 30.3 / 44 (0/16 cap) | 38,399 / 60,318 / 63,992 | 191.4 | 200.6:1 | 5.57 / 6 | 12/16 (13 resets) | 94.2s / 120.0s |
| `vision-browser-gui-sliding.yaml` | 32.2 / 48 (0/16 cap) | 23,849 / 43,160 / 50,225 | 84.7 | 281.6:1 | 2.91 / 3 | 0/16 (off) | 46.4s / 66.0s |
| `vision-browser-gui-compacting.yaml` | 32.2 / 48 (0/16 cap) | 22,168 / 34,245 / 35,976 | 84.7 | 261.8:1 | 5.44 / 16 | 16/16 (43 resets) | 46.4s / 66.0s |

Notice that `vision-browser-gui-sliding.yaml` and `vision-browser-gui-compacting.yaml` match identically on events/session (`32.2`), output tokens (`84.7`), and inter-step wait distributions (`46.4s` p50 / `66.0s` p90), while maintaining comparable mean total prompt size (`23.8k` vs. `22.2k` tokens) — isolating prefix-invalidation vs. append-only compaction cleanly.

---

## 3. Important Caveat: `mediagen` Solid-Color Wire Size vs. Real Screenshots

`synthetic_agentic` synthesizes deterministic solid-color PNG and JPEG images via `inference_perf.mediagen.synthesis`. This produces valid image headers (IHDR/SOF) at the exact configured dimensions, so VLM vision encoders process authentic patch counts and visual token counts (`1,176` / `1,881` / `2,645` tokens).

However, **solid-color frames compress 5–60× smaller on the wire than real desktop or document screenshots**, and solid-color PNG compresses slightly smaller than solid-color JPEG (inverting real-world ordering):

| Resolution | ViT Visual Tokens (`784` px/tok) | `mediagen` Solid PNG | `mediagen` Solid JPEG | Typical Real Screenshot (PNG / JPEG) |
| :--- | :---: | :---: | :---: | :---: |
| `1280×720` (720p) | 1,176 | 13.4 KiB | 14.7 KiB | ~200–700 KiB / ~60–180 KiB |
| `1440×1024` | 1,881 | 21.4 KiB | 23.1 KiB | ~350–1,200 KiB / ~100–280 KiB |
| `1920×1080` (1080p) | 2,645 | 29.4 KiB | 32.5 KiB | ~500–2,000 KiB / ~150–400 KiB |

**Guidance**:
- Use the `synthetic_agentic` profiles to benchmark **vision-encoder GPU compute, multimodal KV-cache memory, prefix-cache invalidation vs. compaction, and P/D scheduling**.
- Use **`profiles/osworld-replay.yaml` with real recorded screenshots** on disk (or in a HuggingFace dataset) whenever you need to benchmark **HTTP ingress network bandwidth, base64 encoding/decoding overhead, or CPU image-decode pipelines**.

---

## 4. Real Trajectory Replay (`agent_trajectory_replay`)

`profiles/osworld-replay.yaml` replays recorded desktop and browser trajectories (such as OSWorld, VisualWebArena, or WebArena exports) using `data.type: agent_trajectory_replay` with `format: multimodal_gui`.

Place `.json`, `.jsonl`, `.json.gz`, or `.jsonl.gz` trajectory files under `./traces/osworld` following the multimodal GUI step schema:

```json
{
  "session_id": "osworld-libreoffice-001",
  "instruction": "Export the filtered Q3 invoice table to CSV and save.",
  "trajectory": [
    {
      "step": 0,
      "screenshot_path": "screenshots/step_00.png",
      "image_width": 1920,
      "image_height": 1080,
      "accessibility_tree": "[12] button 'Export CSV' bbox=(180,220,295,256)",
      "agent_thought": "The Export CSV button is visible in the toolbar.",
      "action": "click(x=238, y=238)",
      "execution_time_ms": 1150
    }
  ]
}
```

When real screenshot files are present at `screenshot_path`, they are sent verbatim (preserving realistic wire bytes and decode load). When lightweight trajectory logs omit bundled screenshot files, `synthesize_missing_images: true` deterministically synthesizes PNG payloads matching each step's `(image_width, image_height)` (defaulting to `1920x1080`). For byte-identical KV-cache and routing parity studies, set `disable_output_substitution: true` alongside `server.ignore_eos: true` on count-bounded (`num_sessions`) stages.

---

## 5. `llm-d` & VLM Serving Stress Vectors

- **Session Affinity Headers (`session_token_header_key` vs. `session_id_header_key`)**: Every profile configures `api.session_token_header_key: x-session-token`, which captures a server/router-assigned affinity token from the response header of turn 0 and replays it on subsequent turns of the same session (matching the `llm-d` Endpoint Picker session-affinity plugin; no token is sent on turn 0). If your router instead expects a client-generated session ID on every request starting at turn 0, set `api.session_id_header_key` (e.g., `x-session-id`) in `api:`. In addition, `system_head_scope: theme` keeps the system head and tool catalog byte-identical across sessions of the same theme for cross-session prefix-tree caching.
- **Vision-Encoder & Prefill Saturation**: High-resolution document PNGs (`1080p`, `1440x1024`) and rapid `0.5–2.5s` GUI screenshot cadences create realized prefill-to-decode ratios exceeding `200:1`. Launch vLLM with `--limit-mm-per-prompt image=8` for sliding-window / MKA / default profiles and `--limit-mm-per-prompt image=32` for `vision-browser-gui-compacting.yaml`.
- **Prefill/Decode (P/D) Disaggregation & Chunked Prefill**: Short structured tool calls and GUI actions (mean `85–191` tokens) are sensitive to head-of-line blocking when interleaved with multi-image vision prefills on co-located replicas; P/D disaggregation and chunked prefill directly protect ITL P99 (`100 ms` SLO).
- **KV-Cache Pressure & Offloading**: KV-cache eviction in vLLM Automatic Prefix Caching (APC) and LMCache is governed by **concurrent live KV memory pressure relative to replica HBM capacity** ($\sum \text{live KV} \ge 1.5\text{–}3\times$ replica KV capacity), not idle tool-wait wall time alone. Size `concurrent_sessions` (or replica KV cache capacity) so concurrent active multimodal KV exceeds single-replica HBM when evaluating KV offloading across the `0.5–20s` MKA retrieval/think gaps.

---

## 6. Running the Benchmarks

Start your OpenAI-compatible VLM server (for example `Qwen/Qwen2.5-VL-72B-Instruct` on vLLM or `llm-d`) with the appropriate `--limit-mm-per-prompt` setting (`image=8` for sliding/default/MKA, `image=32` for compacting), then run:

```bash
# Default mixed multimodal agentic suite (MKA + Vision GUI)
inference-perf --config_file workload-catalog/multimodal-agentic/inference-perf.yaml

# High-resolution document & chart visual research agent (MKA / Climb WSR)
inference-perf --config_file workload-catalog/multimodal-agentic/profiles/mka-climb-wsr.yaml

# Controlled A/B comparison: sliding-window retention vs. append-only + compaction
# (use --limit-mm-per-prompt image=8 for sliding, image=32 for compacting)
inference-perf --config_file workload-catalog/multimodal-agentic/profiles/vision-browser-gui-sliding.yaml
inference-perf --config_file workload-catalog/multimodal-agentic/profiles/vision-browser-gui-compacting.yaml

# Real OSWorld / VisualWebArena trajectory replay
inference-perf --config_file workload-catalog/multimodal-agentic/profiles/osworld-replay.yaml
```

---

## 7. Provenance & Attribution

| Catalog Profile | Modeled Workload Family | Reference Literature / Ecosystem |
| :--- | :--- | :--- |
| `profiles/mka-climb-wsr.yaml` | Multimodal Knowledge Agent / Web-Search & Visual Document Research | Climb WSR / multimodal document & chart QA agent workflows (multi-page PDF rendering, crop-and-zoom, OCR, table extraction). |
| `profiles/vision-browser-gui-sliding.yaml` & `profiles/vision-browser-gui-compacting.yaml` | Desktop & Browser Computer-Use Agents (CUAs) | OSWorld (Xie et al., 2024), VisualWebArena (Koh et al., 2024), and WebArena (Zhou et al., 2024) observe-reason-act GUI loops. |
| `profiles/osworld-replay.yaml` | Recorded Multimodal GUI Trajectory Replay | OSWorld / VisualWebArena step-trajectory exports replayed via `agent_trajectory_replay` (`format: multimodal_gui`). |

> **Disclaimer**: These synthetic profiles, themes, and replay templates are independently modeled on published workload characteristics for inference-serving benchmarking and are **not affiliated with, endorsed by, or official evaluation harnesses of** OSWorld, VisualWebArena, WebArena, or Climb WSR.
