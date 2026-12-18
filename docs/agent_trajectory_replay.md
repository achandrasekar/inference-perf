# Agent Trajectory Replay

`agent_trajectory_replay` replays real multi-turn agent evaluation trajectories natively through `inference-perf`'s `ReplayGraph` session runtime (`load.type: trace_session_replay`), extending trace replay beyond OpenTelemetry captures to cover emerging frontier evaluation datasets across coding, knowledge work, science, cybersecurity, multimodal GUI, MLE, and mobile domains.

## Supported Formats

Set `data.agent_trajectory_replay.format` to `auto` (default) or an explicit format:

- **`atif`**: Harbor Agent Trajectory Interchange Format (`trajectory.json`, ATIF v1.x) used by Terminal-Bench, Terminal-Bench-Science, SWE-sweep, orca-bench, CyberGym, and Harbor-hosted suites. Reads `agent.model_name` (or `agent.model`), `agent.tool_definitions`, `steps[]` with `source: "agent"` (or `role: "agent"`), `tool_calls`, inline `observation.results` (`source_call_id`, `content`, and file-referenced `subagent_trajectory_ref.trajectory_path`), timestamps/latencies, multimodal image parts, plus backward-compatible standalone `role: "observation"` (`observation_results`) and inline `subagent_trajectories`.
- **`openai_messages`**: Multi-turn OpenAI Chat message lists (`messages` / `trajectory`) or ShareGPT/ToolACE `conversations` exported by SWE-bench/SWE-smith, mini-swe-agent, tau-bench, Cybench, SEC-bench, CWE-Bench, AutoBaxBench, Gray Swan IPI, and MLE-bench.
- **`multimodal_gui`**: Step-based Observe-Reason-Act trajectories from OSWorld, AndroidWorld, WebArena/VisualWebArena, and Multimodal Knowledge Agent benchmarks (`{instruction, trajectory: [{step, screenshot_path/image_base64/image, accessibility_tree/dom, agent_thought, action, execution_time_ms}]}`). Supports local paths, base64/data URLs, HuggingFace `PIL.Image` objects, and raw `{"bytes": ...}` image columns; step `t`'s `execution_time_ms` becomes the environment wait before step `t+1`.

## Key Features

- **Lazy session indexing & corpus cycling**: Sessions are indexed lazily (`initialize_sessions_lazy`) using lightweight disk locators (with O(1) byte-offset seeks for uncompressed `.jsonl` files) and compiled on demand in `_build_session`, keeping worker pickle payloads small and enabling corpus cycling on duration-bounded stages.
- **Runtime sliding-window visual retention (`image_retention_window`)**: Keeps compile-time history and `shared`/`output`/`unique` segments strictly append-only and sets `GraphCall.max_retained_images`, pruning older image parts at dispatch time after live output substitution so live assistant outputs remain intact while still modeling server-side KV-cache invalidation at the pruned image slot.
- **ATIF tool-image compatibility (`tool_image_attachment`)**: Defaults to `user_followup`, keeping text content inside `role: "tool"` and emitting any image parts in an immediately following `role: "user"` message so strict OpenAI/vLLM/SGLang chat templates never reject multimodal tool outputs. Set `tool_image_attachment: tool` to keep image parts inline in `role: "tool"`.
- **Deterministic fallback screenshot synthesis (`synthesize_missing_images`)**: Generates deterministic PNG payloads matching step metadata dimensions via `mediagen.synthesis` when lightweight trajectory logs omit bundled image files.
- **Parallel multi-attempt / pass@k / RL rollout fan-out (`attempts_per_session`)**: Compiles `K` concurrent parallel branches sharing the byte-identical root task prefix, tagged with `::attempt:<idx>` and `isolate_branch_failures=True` so a failure in one branch does not abort its `K - 1` siblings. Filters run on the base trajectory before `K`-way expansion. Cannot be combined with `disable_output_substitution: true` (without live output substitution, all `K` branches would replay byte-identical non-root turns and produce artificial 100% prefix-cache hits after turn 0).
- **Deterministic parity mode (`disable_output_substitution`, `min_output_tokens`, `max_output_tokens`)**: Replays recorded assistant messages verbatim with clamped `max_tokens` for controlled KV-cache eviction and routing comparisons.

## Example Configuration

<!-- checked-example -->
```yaml
data:
  type: agent_trajectory_replay
  agent_trajectory_replay:
    trace_directory: ./traces/harbor_atif/
    format: auto
    num_dataset_entries: 100
    use_static_model: true
    static_model_name: Qwen/Qwen2.5-72B-Instruct
    image_retention_window: 4
    tool_image_attachment: user_followup
    synthesize_missing_images: true
    attempts_per_session: 1
    default_step_wait_ms: 1500
    max_wait_ms: 15000
    bad_tool_call_handling: use_recorded
```
