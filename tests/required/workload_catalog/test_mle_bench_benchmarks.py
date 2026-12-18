# Copyright 2026 The Kubernetes Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the MLE Bench and RSI Bench workload-catalog suite and themes."""

import json
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Set

import numpy as np
import pytest

from inference_perf.apis.image_parts import apply_image_retention, is_image_part
from inference_perf.config import DataGenType, LoadType, read_config
from inference_perf.config.datagen.replay import AgentTrajectoryFormat, SystemHeadScope
from inference_perf.config.loadgen import TraceSessionReplayLoadStage
from inference_perf.datagen.replay.replay_graph_types import GraphEvent, ReplayGraph
from inference_perf.datagen.synthetic_agentic.synthetic_agentic_datagen import (
    _accumulated_wire_tokens,
    build_graph_for_session,
    child_rng,
    session_seed,
)
from inference_perf.datagen.synthetic_agentic.synthetic_themes import Theme, load_theme
from inference_perf.utils.custom_tokenizer import CustomTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
MLE_CATALOG_DIR = REPO_ROOT / "workload-catalog" / "mle-bench"

ALL_MLE_YAML_PATHS: List[Path] = [
    MLE_CATALOG_DIR / "inference-perf.yaml",
    MLE_CATALOG_DIR / "profiles" / "mle-bench.yaml",
    MLE_CATALOG_DIR / "profiles" / "rsi-bench.yaml",
    MLE_CATALOG_DIR / "profiles" / "mle-bench-replay.yaml",
]

SYNTHETIC_MLE_YAML_PATHS: List[Path] = [
    MLE_CATALOG_DIR / "inference-perf.yaml",
    MLE_CATALOG_DIR / "profiles" / "mle-bench.yaml",
    MLE_CATALOG_DIR / "profiles" / "rsi-bench.yaml",
]

MULTIMODAL_SYNTHETIC_MLE_YAML_PATHS: List[Path] = [
    MLE_CATALOG_DIR / "inference-perf.yaml",
    MLE_CATALOG_DIR / "profiles" / "mle-bench.yaml",
]


class _FakeCustomTokenizer(CustomTokenizer):
    """Minimal whitespace CustomTokenizer subclass avoiding network access."""

    # Initialize without loading a remote HuggingFace tokenizer.
    # Input: none. Expected: lightweight offline tokenizer stub.
    def __init__(self) -> None:
        pass

    # Count whitespace-separated tokens in text.
    # Input: text string and optional add_special_tokens flag. Expected: non-negative word count.
    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())


# Create an offline whitespace CustomTokenizer stub for graph-building tests.
# Input: none. Expected: CustomTokenizer-compatible instance.
def _fake_tokenizer() -> CustomTokenizer:
    return _FakeCustomTokenizer()


# Pick a session's theme using the same deterministic weighted RNG path as SyntheticAgenticDataGenerator.
# Input: theme weights dict, loaded themes dict, base seed, and session index. Expected: deterministically chosen Theme.
def _pick_session_theme(
    theme_weights: Mapping[str, float],
    themes: Mapping[str, Theme],
    base_seed: int,
    session_index: int,
) -> Theme:
    names = list(theme_weights.keys())
    weights = np.array([theme_weights[name] for name in names], dtype=np.float64)
    weights = weights / weights.sum()
    rng = child_rng(session_seed(base_seed, session_index), 999)
    return themes[names[int(rng.choice(len(names), p=weights))]]


# Count image_url content parts across all messages in one GraphEvent.
# Input: sequence of message mappings. Expected: integer count of image parts.
def _count_event_images(messages: Sequence[Mapping[str, object]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            total += sum(1 for part in content if is_image_part(part))
    return total


# Collect all image_url data URLs across every event in a ReplayGraph.
# Input: ReplayGraph. Expected: list of image data URL strings present in event messages.
def _collect_image_urls(graph: ReplayGraph) -> List[str]:
    urls: List[str] = []
    for ev in graph.events.values():
        for msg in ev.call.messages:
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "image_url":
                    continue
                img_obj = part.get("image_url")
                if isinstance(img_obj, dict):
                    url = img_obj.get("url")
                    if isinstance(url, str):
                        urls.append(url)
    return urls


# Return True when a GraphEvent starts a compacted transcript (predecessors present, empty segments, compaction recap).
# Input: GraphEvent. Expected: True if the event carries a compaction summary, False otherwise.
def _is_compacted_event(ev: GraphEvent) -> bool:
    if not ev.predecessor_event_ids or ev.call.input_segments:
        return False
    for msg in ev.call.messages:
        content = msg.get("content")
        if isinstance(content, str) and "Summary of prior context:" in content:
            return True
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and "Summary of prior context:" in str(part.get("text") or ""):
                    return True
    return False


# Verify input_segments cursor alignment for every segmented event in a ReplayGraph.
# Input: ReplayGraph. Expected: sum(seg.message_count) == len(event.call.messages) for every segmented event.
def _assert_segment_alignment(graph: ReplayGraph) -> None:
    assert graph.events, "ReplayGraph must contain at least one event"
    assert graph.root_event_ids, "ReplayGraph must declare at least one root event"
    for eid, ev in graph.events.items():
        if ev.call.input_segments:
            seg_total = sum(seg.message_count for seg in ev.call.input_segments)
            assert seg_total == len(ev.call.messages), (
                f"{eid}: input_segments count {seg_total} != message count {len(ev.call.messages)}"
            )


# Verify both MLE Bench and RSI Bench synthetic themes load cleanly with realistic authoring payload sizes.
# Input: theme names "ml_engineering_experiment" and "ai_rd_self_improvement" with expected tools and authoring payload keys.
# Expected: both load via load_theme with required tools, templates, and >= 600-token authoring tool x-payload-tokens.
@pytest.mark.parametrize(
    ("theme_name", "expected_tools", "authoring_payload_args"),
    [
        (
            "ml_engineering_experiment",
            [
                "inspect_dataset",
                "run_eda",
                "write_training_script",
                "launch_training_job",
                "evaluate_cv_score",
                "inspect_loss_plot",
                "ensemble_submissions",
            ],
            {
                "run_eda": "code",
                "write_training_script": "code",
                "ensemble_submissions": "code",
            },
        ),
        (
            "ai_rd_self_improvement",
            [
                "inspect_baseline_repo",
                "curate_training_data",
                "edit_model_architecture",
                "optimize_inference_kernel",
                "run_validation_harness",
                "profile_throughput",
                "submit_candidate",
            ],
            {
                "curate_training_data": "code",
                "edit_model_architecture": "patch",
                "optimize_inference_kernel": "code",
                "submit_candidate": "body",
            },
        ),
    ],
)
def test_mle_and_rsi_themes_load_with_required_tools(
    theme_name: str,
    expected_tools: List[str],
    authoring_payload_args: Dict[str, str],
) -> None:
    theme = load_theme(theme_name)
    assert theme.name == theme_name
    assert theme.system_prompt
    for tool_name in expected_tools:
        assert tool_name in theme.tool_names
        assert tool_name in theme.tool_descriptions
        assert tool_name in theme.tool_parameters
        assert tool_name in theme.result_templates
    for tool_name, arg_name in authoring_payload_args.items():
        schema = theme.tool_parameters[tool_name]
        props = schema.get("properties")
        assert isinstance(props, dict)
        prop_spec = props.get(arg_name)
        assert isinstance(prop_spec, dict)
        payload_tokens = prop_spec.get("x-payload-tokens")
        assert isinstance(payload_tokens, int) and 600 <= payload_tokens <= 1200
        required = schema.get("required")
        assert isinstance(required, list) and arg_name in required
    assert "default" in theme.result_templates
    assert theme.entities
    assert theme.intro_doc_templates
    assert theme.filler_templates
    assert theme.payload_templates
    assert theme.compaction_summary_template


# Verify workload-catalog/mle-bench/config.json parses with realized distributions, accurate ratio, and P95/P99 SLOs.
# Input: workload-catalog/mle-bench/config.json.
# Expected: valid JSON with realized ISL/OSL ratio matching metadata.prefill_decode_ratio, ttft_p95_ms, and itl_p99_ms.
def test_mle_bench_catalog_config_json_schema() -> None:
    config_path = MLE_CATALOG_DIR / "config.json"
    raw: object = json.loads(config_path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)

    required_dist_keys = (
        "input_sequence_length",
        "output_sequence_length",
        "number_of_turns",
        "time_between_turns",
        "system_prompt",
        "input_sequence_length_per_turn",
    )
    for key in required_dist_keys:
        dist = raw.get(key)
        assert isinstance(dist, dict), f"Missing distribution block: {key}"
        for field in ("min", "max", "mean", "standard_deviation", "distribution_type"):
            assert field in dist, f"{key} missing {field}"

    assert raw.get("multi_turn") is True
    metadata = raw.get("metadata")
    assert isinstance(metadata, dict)

    optimizations = metadata.get("suitable_optimizations")
    assert isinstance(optimizations, list) and len(optimizations) >= 2
    assert "KV cache offloading" in optimizations
    assert "Prefix aware routing" in optimizations

    isl_dist = raw["input_sequence_length"]
    osl_dist = raw["output_sequence_length"]
    assert isinstance(isl_dist, dict) and isinstance(osl_dist, dict)
    isl_mean = isl_dist["mean"]
    osl_mean = osl_dist["mean"]
    assert isinstance(isl_mean, (int, float)) and isinstance(osl_mean, (int, float)) and osl_mean > 0

    ratio = metadata.get("prefill_decode_ratio")
    assert isinstance(ratio, (int, float)) and ratio > 1.0
    assert abs(float(ratio) - (float(isl_mean) / float(osl_mean))) < 0.5

    slos = metadata.get("slos")
    assert isinstance(slos, dict)
    ttft_val = slos.get("ttft_p95_ms")
    itl_val = slos.get("itl_p99_ms")
    assert isinstance(ttft_val, (int, float)) and ttft_val > 0
    assert isinstance(itl_val, (int, float)) and itl_val > 0
    assert isinstance(slos.get("ttft_p95_ms_justification"), str)
    assert isinstance(slos.get("itl_p99_ms_justification"), str)


# Verify every YAML config under workload-catalog/mle-bench/ validates with standardized concurrency, tokenizer, report, and stage bounds.
# Input: all 4 YAML files under workload-catalog/mle-bench/.
# Expected: read_config succeeds, worker_max_concurrency==512, tokenizer matches server model, report blocks set, stages time-bounded.
@pytest.mark.parametrize("yaml_path", ALL_MLE_YAML_PATHS, ids=lambda p: p.name)
def test_all_mle_bench_yamls_validate_via_read_config(yaml_path: Path) -> None:
    cfg = read_config(str(yaml_path))
    assert cfg.load.type == LoadType.TRACE_SESSION_REPLAY
    assert cfg.load.worker_max_concurrency == 512
    assert cfg.api.session_token_header_key == "x-session-token"
    assert cfg.server is not None
    assert cfg.tokenizer is not None
    assert cfg.tokenizer.pretrained_model_name_or_path == cfg.server.model_name
    assert cfg.report.request_lifecycle.summary is True
    assert cfg.report.session_lifecycle.summary is True
    assert cfg.load.stages
    for stage in cfg.load.stages:
        assert isinstance(stage, TraceSessionReplayLoadStage)
        assert stage.duration is not None or stage.max_stage_duration is not None, (
            f"{yaml_path.name} has an unbounded stage without duration or max_stage_duration"
        )


# Verify profiles/mle-bench-replay.yaml wires agent_trajectory_replay with a VLM model, image retention, and bounded stages.
# Input: workload-catalog/mle-bench/profiles/mle-bench-replay.yaml.
# Expected: DataGenType.AgentTrajectoryReplay, VLM model Qwen2.5-VL-72B-Instruct, auto format, 60s wait cap, 1800s max_stage_duration.
def test_mle_bench_replay_profile_settings() -> None:
    cfg = read_config(str(MLE_CATALOG_DIR / "profiles" / "mle-bench-replay.yaml"))
    assert cfg.data.type == DataGenType.AgentTrajectoryReplay
    assert cfg.server is not None
    assert cfg.server.model_name is not None
    assert "VL" in cfg.server.model_name
    assert cfg.server.model_name == "Qwen/Qwen2.5-VL-72B-Instruct"

    replay_cfg = cfg.data.agent_trajectory_replay
    assert replay_cfg is not None
    assert replay_cfg.use_static_model is True
    assert replay_cfg.static_model_name == cfg.server.model_name
    assert replay_cfg.format == AgentTrajectoryFormat.AUTO
    assert replay_cfg.trace_directory == "./traces/mle_bench"
    assert replay_cfg.max_wait_ms == 60000
    assert replay_cfg.default_step_wait_ms == 15000
    assert replay_cfg.image_retention_window == 3
    assert replay_cfg.synthesize_missing_images is True
    for stage in cfg.load.stages:
        assert isinstance(stage, TraceSessionReplayLoadStage)
        assert stage.max_stage_duration == 1800


# Verify every synthetic_agentic YAML uses the right model family, omits static model override, and builds deterministic aligned graphs.
# Input: inference-perf.yaml, profiles/mle-bench.yaml, and profiles/rsi-bench.yaml.
# Expected: VLM on multimodal configs, Qwen3-Coder on text-only RSI, theme-scoped head, and byte-identical deterministic rebuild.
@pytest.mark.parametrize("yaml_path", SYNTHETIC_MLE_YAML_PATHS, ids=lambda p: p.name)
def test_synthetic_mle_yamls_build_deterministic_aligned_graphs(yaml_path: Path) -> None:
    cfg = read_config(str(yaml_path))
    assert cfg.data.type == DataGenType.SyntheticAgentic
    assert cfg.server is not None
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None
    assert synth_cfg.use_static_model is False
    assert synth_cfg.static_model_name == ""
    assert synth_cfg.system_head_scope == SystemHeadScope.THEME
    assert synth_cfg.max_model_len is None
    assert synth_cfg.context_compaction is not None

    assert cfg.server.model_name is not None
    if synth_cfg.multimodal is not None:
        assert "VL" in cfg.server.model_name
        assert cfg.server.model_name == "Qwen/Qwen2.5-VL-72B-Instruct"
    else:
        assert cfg.server.model_name == "Qwen/Qwen3-Coder-30B-A3B-Instruct"

    first_theme_name = next(iter(synth_cfg.theme_mix))
    theme = load_theme(first_theme_name)
    tok = _fake_tokenizer()

    graph_a = build_graph_for_session(synth_cfg, theme, tok, session_index=0)
    graph_b = build_graph_for_session(synth_cfg, theme, tok, session_index=0)

    _assert_segment_alignment(graph_a)
    assert list(graph_a.events.keys()) == list(graph_b.events.keys())
    assert graph_a.root_event_ids == graph_b.root_event_ids
    for eid, ev_a in graph_a.events.items():
        ev_b = graph_b.events[eid]
        assert ev_a.call.messages == ev_b.call.messages
        assert ev_a.wait_ms == ev_b.wait_ms
        assert ev_a.call.session_id_suffix == ev_b.call.session_id_suffix


# Verify profiles/rsi-bench.yaml produces 3 parallel root attempts with shared initial prompts and branch failure isolation.
# Input: workload-catalog/mle-bench/profiles/rsi-bench.yaml.
# Expected: isolate_branch_failures=True, 3 roots with identical initial prompts, and isolated ::attempt:{0..2} subgraphs.
def test_rsi_bench_produces_three_parallel_shared_prefix_attempts() -> None:
    cfg = read_config(str(MLE_CATALOG_DIR / "profiles" / "rsi-bench.yaml"))
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None
    assert synth_cfg.attempts_per_session == 3
    assert synth_cfg.multimodal is None

    theme = load_theme("ai_rd_self_improvement")
    graph = build_graph_for_session(synth_cfg, theme, _fake_tokenizer(), session_index=0)
    _assert_segment_alignment(graph)

    assert graph.isolate_branch_failures is True
    assert len(graph.root_event_ids) == 3
    root_messages = [graph.events[rid].call.messages for rid in graph.root_event_ids]
    assert all(msgs == root_messages[0] for msgs in root_messages[1:])

    root_suffixes = [graph.events[rid].call.session_id_suffix for rid in graph.root_event_ids]
    assert root_suffixes == ["::attempt:0", "::attempt:1", "::attempt:2"]

    events_by_attempt: Dict[str, List[str]] = {}
    for eid, ev in graph.events.items():
        suffix = ev.call.session_id_suffix
        assert suffix is not None and suffix.startswith("::attempt:")
        events_by_attempt.setdefault(suffix, []).append(eid)
        for pred_id in ev.predecessor_event_ids:
            assert graph.events[pred_id].call.session_id_suffix == suffix
    assert len(events_by_attempt) == 3


# Verify multimodal synthetic profiles emit occasional 720p PNG plots, enforce runtime retention <= 3, and keep sub-agents image-free.
# Input: inference-perf.yaml and profiles/mle-bench.yaml.
# Expected: image_probability < 1.0, include_subagents=False, PNG data URLs present, wire images <= 3 after retention, 0 sub-agent images.
@pytest.mark.parametrize("yaml_path", MULTIMODAL_SYNTHETIC_MLE_YAML_PATHS, ids=lambda p: p.name)
def test_multimodal_mle_profiles_emit_root_only_plots_with_runtime_retention(yaml_path: Path) -> None:
    cfg = read_config(str(yaml_path))
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None
    mm_cfg = synth_cfg.multimodal
    assert mm_cfg is not None
    assert mm_cfg.max_retained_images == 3
    assert 0.0 < mm_cfg.image_probability < 1.0
    assert mm_cfg.pin_resolution_per_session is True
    assert mm_cfg.include_subagents is False

    theme = load_theme("ml_engineering_experiment")
    graph = build_graph_for_session(synth_cfg, theme, _fake_tokenizer(), session_index=0)
    _assert_segment_alignment(graph)

    urls = _collect_image_urls(graph)
    assert urls, f"Expected {yaml_path.name} graph to emit multimodal EDA/loss-curve images"
    assert all(url.startswith("data:image/png;base64,") for url in urls)

    max_wire_images = 0
    for ev in graph.events.values():
        assert ev.call.max_retained_images == 3
        pruned_msgs = apply_image_retention(ev.call.messages, ev.call.max_retained_images)
        wire_imgs = _count_event_images(pruned_msgs)
        max_wire_images = max(max_wire_images, wire_imgs)
        if "::sa:" in (ev.call.session_id_suffix or ""):
            assert _count_event_images(ev.call.messages) == 0, (
                f"{yaml_path.name}: sub-agent event {ev.event_id} unexpectedly carried images"
            )
    assert 1 <= max_wire_images <= 3


# Verify realized 16-session workload shapes across all synthetic MLE/RSI profiles against fidelity bounds.
# Input: 16 simulated sessions per synthetic_agentic profile (inference-perf.yaml, mle-bench.yaml, rsi-bench.yaml).
# Expected: peak prompt incl. image tokens <= 128k, compaction fires, event-cap hits <= 1/16, RSI isolates failures, sub-agents image-free.
@pytest.mark.parametrize("yaml_path", SYNTHETIC_MLE_YAML_PATHS, ids=lambda p: p.name)
def test_synthetic_mle_profiles_realized_shape_over_16_sessions(yaml_path: Path) -> None:
    cfg = read_config(str(yaml_path))
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None
    assert synth_cfg.context_compaction is not None

    tok = _fake_tokenizer()
    theme_weights = synth_cfg.theme_weights()
    themes: Dict[str, Theme] = {name: load_theme(name) for name in theme_weights}

    n_sessions = 16
    peak_prompt_tokens = 0
    compaction_sessions = 0
    cap_hit_sessions = 0
    subagent_images_total = 0
    max_wire_images = 0
    tool_call_outputs: List[int] = []
    system_heads_by_theme: Dict[str, Set[str]] = {}

    for session_index in range(n_sessions):
        theme = _pick_session_theme(theme_weights, themes, synth_cfg.seed, session_index)
        graph = build_graph_for_session(synth_cfg, theme, tok, session_index=session_index)
        _assert_segment_alignment(graph)

        if yaml_path.name == "rsi-bench.yaml":
            assert graph.isolate_branch_failures is True

        if synth_cfg.attempts_per_session > 1:
            per_attempt: Dict[str, int] = {}
            for ev in graph.events.values():
                base_suffix = (ev.call.session_id_suffix or "").split("::sa:")[0]
                per_attempt[base_suffix] = per_attempt.get(base_suffix, 0) + 1
            if any(count >= synth_cfg.max_events_per_session for count in per_attempt.values()):
                cap_hit_sessions += 1
        elif len(graph.events) >= synth_cfg.max_events_per_session:
            cap_hit_sessions += 1

        session_compacted = False
        for eid, ev in graph.events.items():
            prompt_tokens = _accumulated_wire_tokens(
                tok,
                ev.call.messages,
                ev.call.tool_definitions or [],
                multimodal_cfg=synth_cfg.multimodal,
            )
            peak_prompt_tokens = max(peak_prompt_tokens, prompt_tokens)

            if ev.call.expected_output_is_tool_call:
                tool_call_outputs.append(ev.call.expected_output_tokens)

            if _is_compacted_event(ev):
                session_compacted = True

            if eid in graph.root_event_ids and ev.call.messages and ev.call.messages[0].get("role") == "system":
                sys_content = str(ev.call.messages[0].get("content") or "")
                system_heads_by_theme.setdefault(theme.name, set()).add(sys_content)

            pruned_msgs = apply_image_retention(ev.call.messages, ev.call.max_retained_images)
            max_wire_images = max(max_wire_images, _count_event_images(pruned_msgs))
            if "::sa:" in (ev.call.session_id_suffix or ""):
                subagent_images_total += _count_event_images(ev.call.messages)

        if session_compacted:
            compaction_sessions += 1

    assert peak_prompt_tokens <= 128_000, f"{yaml_path.name}: peak prompt {peak_prompt_tokens} exceeded 128k"
    assert compaction_sessions >= 1, f"{yaml_path.name}: compaction never fired across {n_sessions} sessions"
    assert cap_hit_sessions <= 1, f"{yaml_path.name}: {cap_hit_sessions}/{n_sessions} sessions hit max_events_per_session"
    assert subagent_images_total == 0, f"{yaml_path.name}: sub-agents carried {subagent_images_total} unexpected images"
    assert tool_call_outputs and (sum(tool_call_outputs) / len(tool_call_outputs)) >= 500, (
        f"{yaml_path.name}: tool-call mean OSL too small ({sum(tool_call_outputs) / max(1, len(tool_call_outputs)):.1f})"
    )
    for theme_name, heads in system_heads_by_theme.items():
        assert len(heads) == 1, f"{yaml_path.name}: expected 1 shared system head for theme {theme_name}, got {len(heads)}"

    if synth_cfg.multimodal is not None:
        assert synth_cfg.multimodal.image_probability < 1.0
        assert 1 <= max_wire_images <= 3
    else:
        assert max_wire_images == 0
