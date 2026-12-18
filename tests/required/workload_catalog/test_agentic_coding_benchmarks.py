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
"""Unit tests for the Agentic Coding workload-catalog benchmark suite and synthetic themes."""

import json
import re
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pytest

from inference_perf.apis.image_parts import is_image_part
from inference_perf.config import DataGenType, Distribution, read_config
from inference_perf.config.datagen.replay import (
    DEFAULT_IMAGE_PATCH_PIXELS,
    AgentTrajectoryFormat,
    SyntheticAgenticConfig,
    SystemHeadScope,
    estimate_image_tokens,
)
from inference_perf.config.loadgen import StopConditionConfig, TraceSessionReplayLoadStage
from inference_perf.datagen.replay.replay_graph_types import ReplayGraph
from inference_perf.datagen.synthetic_agentic.synthetic_agentic_datagen import (
    _image_dimensions_from_part,
    _message_text_and_images,
    build_graph_for_session,
    child_rng,
    session_seed,
)
from inference_perf.datagen.synthetic_agentic.synthetic_themes import GENERIC_THEME, Theme, load_theme
from inference_perf.utils.custom_tokenizer import CustomTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
AGENTIC_CODING_DIR = REPO_ROOT / "workload-catalog" / "agentic-coding"
PROFILES_DIR = AGENTIC_CODING_DIR / "profiles"

TEXT_DEFAULT_MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
VLM_DEFAULT_MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"

EXPECTED_YAML_RELPATHS: tuple[str, ...] = (
    "inference-perf.yaml",
    "profiles/cursorbench.yaml",
    "profiles/terminal-bench.yaml",
    "profiles/frontiercode.yaml",
    "profiles/swe-sweep.yaml",
    "profiles/swe-bench-replay.yaml",
    "profiles/harbor-atif-replay.yaml",
    "profiles/orca-bench.yaml",
    "profiles/chipagents-firebench.yaml",
    "profiles/swe-serve.yaml",
)

SYNTHETIC_YAML_RELPATHS: tuple[str, ...] = (
    "inference-perf.yaml",
    "profiles/cursorbench.yaml",
    "profiles/terminal-bench.yaml",
    "profiles/frontiercode.yaml",
    "profiles/swe-sweep.yaml",
    "profiles/orca-bench.yaml",
    "profiles/chipagents-firebench.yaml",
    "profiles/swe-serve.yaml",
)

THEME_SCOPED_YAML_RELPATHS: tuple[str, ...] = (
    "inference-perf.yaml",
    "profiles/cursorbench.yaml",
    "profiles/swe-sweep.yaml",
    "profiles/orca-bench.yaml",
    "profiles/chipagents-firebench.yaml",
)

SIMULATION_SESSIONS = 16
MAX_REALIZED_PROMPT_TOKENS = 128_000


class _FakeCustomTokenizer(CustomTokenizer):
    """Minimal whitespace CustomTokenizer subclass avoiding HuggingFace network access."""

    # Skip base HuggingFace initialization so tests remain completely offline.
    # Input: none. Expected: initialized whitespace tokenizer stub.
    def __init__(self) -> None:
        pass

    # Count whitespace-separated words as a deterministic token-count stand-in.
    # Input: text string and optional add_special_tokens flag. Expected: integer word count.
    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())

    # Mirror unbounded token counting without truncation for mid-loop compaction checks.
    # Input: text string and optional add_special_tokens flag. Expected: integer word count.
    def count_tokens_unbounded(self, text: str, add_special_tokens: bool = False) -> int:
        return len(text.split())


# Create a lightweight whitespace tokenizer stub without touching HuggingFace Hub.
# Input: none. Expected: CustomTokenizer-compatible instance returning word counts.
def _fake_tokenizer() -> CustomTokenizer:
    return _FakeCustomTokenizer()


# Resolve a synthetic theme by name via the theme asset loader.
# Input: theme name string. Expected: validated Theme object.
def _resolve_theme(name: str) -> Theme:
    return GENERIC_THEME if name == "generic" else load_theme(name)


# Pick a session's theme using the same deterministic weighted draw as SyntheticAgenticDataGenerator.
# Input: SyntheticAgenticConfig, preloaded theme map, and session_index. Expected: selected Theme.
def _pick_session_theme(cfg: SyntheticAgenticConfig, themes: Mapping[str, Theme], session_index: int) -> Theme:
    theme_weights = cfg.theme_weights()
    names = list(theme_weights.keys())
    weights = np.array([theme_weights[n] for n in names], dtype=np.float64)
    weights = weights / weights.sum()
    rng = child_rng(session_seed(cfg.seed, session_index), 999)
    return themes[names[int(rng.choice(len(names), p=weights))]]


# Count total image_url content parts across a sequence of chat messages.
# Input: sequence of message dicts. Expected: total count of OpenAI image_url parts.
def _count_event_images(messages: Sequence[Mapping[str, object]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            total += sum(1 for part in content if is_image_part(part))
    return total


# Detect whether a message carries a compaction summary block emitted by context_compaction.
# Input: chat message mapping. Expected: True when the compaction summary marker appears in text.
def _msg_has_compaction_summary(msg: Mapping[str, object]) -> bool:
    content = msg.get("content")
    if isinstance(content, str):
        return "Summary of prior context:" in content
    if isinstance(content, list):
        return any(isinstance(part, Mapping) and "Summary of prior context:" in str(part.get("text", "")) for part in content)
    return False


# Compute total wire prompt tokens (text + tool catalog + retained resolution-derived visual tokens) for one event.
# Input: event messages, tool defs, SyntheticAgenticConfig, and shared caches. Expected: integer token count.
def _event_wire_tokens(
    messages: Sequence[Mapping[str, object]],
    tool_defs: Sequence[Mapping[str, object]],
    cfg: SyntheticAgenticConfig,
    text_cache: Dict[str, int],
    image_dims: Dict[str, Tuple[int, int]],
) -> int:
    total_text_tokens = 0
    img_parts: List[Mapping[str, object]] = []
    for msg in messages:
        text, imgs = _message_text_and_images(msg)
        if text:
            cached = text_cache.get(text)
            if cached is None:
                cached = len(text.split())
                text_cache[text] = cached
            total_text_tokens += cached
        img_parts.extend(imgs)

    mm_cfg = cfg.multimodal
    if mm_cfg is not None and mm_cfg.max_retained_images is not None:
        img_parts = img_parts[-mm_cfg.max_retained_images :]
    pixels_per_token = mm_cfg.tokens_per_image_patch_pixels if mm_cfg is not None else DEFAULT_IMAGE_PATCH_PIXELS
    visual_tokens = 0
    for part in img_parts:
        image_url = part.get("image_url")
        url = image_url.get("url") if isinstance(image_url, Mapping) else image_url
        if isinstance(url, str):
            dims = image_dims.get(url)
            if dims is None:
                dims = _image_dimensions_from_part(part)
                image_dims[url] = dims
        else:
            dims = _image_dimensions_from_part(part)
        visual_tokens += estimate_image_tokens(dims[0], dims[1], pixels_per_token)

    catalog_tokens = 0
    if tool_defs:
        catalog_key = json.dumps(tool_defs)
        cached_cat = text_cache.get(catalog_key)
        if cached_cat is None:
            cached_cat = len(catalog_key.split())
            text_cache[catalog_key] = cached_cat
        catalog_tokens = cached_cat

    return total_text_tokens + catalog_tokens + visual_tokens


# Verify cursor segment math on every event in a ReplayGraph that declares input_segments.
# Input: ReplayGraph. Expected: sum(seg.message_count) == len(ev.call.messages) for every segmented event.
def _assert_segment_alignment(graph: ReplayGraph) -> None:
    assert graph.events, "generated ReplayGraph must contain at least one event"
    for eid, ev in graph.events.items():
        if ev.call.input_segments:
            seg_total = sum(seg.message_count for seg in ev.call.input_segments)
            assert seg_total == len(ev.call.messages), f"{eid}: seg_total={seg_total} != msgs={len(ev.call.messages)}"


# Verify both new domain themes load via load_theme, carry complete schemas, and render without leaks.
# Input: theme names rca_incident_investigation and rtl_chip_design.
# Expected: valid Theme objects with JSON-Schema tool_parameters, valid JSON tool args, and zero placeholder leaks.
@pytest.mark.parametrize(
    ("theme_name", "expected_tools"),
    [
        (
            "rca_incident_investigation",
            {
                "query_prometheus",
                "search_jaeger_traces",
                "search_opensearch_logs",
                "read_source_file",
                "write_rca_report",
            },
        ),
        (
            "rtl_chip_design",
            {
                "read_rtl",
                "edit_rtl",
                "run_verilator_lint",
                "run_rtl_sim",
                "inspect_waveform",
                "run_synthesis",
                "read_timing_report",
            },
        ),
    ],
)
def test_new_agentic_coding_themes_load_and_render_cleanly(theme_name: str, expected_tools: set[str]) -> None:
    theme = load_theme(theme_name)
    assert isinstance(theme, Theme)
    assert theme.name == theme_name
    assert theme.system_prompt
    assert theme.verbs
    assert theme.entities
    assert expected_tools <= set(theme.tool_names)
    assert "default" in theme.result_templates
    assert theme.intro_doc_templates
    assert theme.filler_templates
    assert theme.payload_templates
    assert theme.compaction_summary_template

    for tool_name in theme.tool_names:
        assert tool_name in theme.tool_descriptions
        assert tool_name in theme.tool_parameters
        assert tool_name in theme.result_templates
        spec = theme.tool_parameters[tool_name]
        assert spec.get("type") == "object"
        props = spec.get("properties")
        assert isinstance(props, dict)
        required = spec.get("required", [])
        assert isinstance(required, list)
        for req_key in required:
            assert req_key in props, f"{theme_name}.{tool_name}: required key {req_key!r} missing from properties"

    cfg = SyntheticAgenticConfig(
        num_sessions=2,
        theme_mix={theme_name: 1.0},
        turns_per_session=Distribution(type="fixed", min=2, max=2, mean=2, std_dev=0),
        tool_loop_depth=Distribution(type="fixed", min=6, max=6, mean=6, std_dev=0),
        tool_catalog_size_per_agent=Distribution(
            type="fixed",
            min=len(theme.tool_names),
            max=len(theme.tool_names),
            mean=len(theme.tool_names),
            std_dev=0,
        ),
        input_tokens_per_turn=Distribution(type="fixed", min=80, max=80, mean=80, std_dev=0),
        output_tokens_per_turn=Distribution(type="fixed", min=40, max=40, mean=40, std_dev=0),
        tool_result_tokens=Distribution(type="fixed", min=160, max=160, mean=160, std_dev=0),
    )
    graph = build_graph_for_session(cfg, theme, _fake_tokenizer(), session_index=0)
    _assert_segment_alignment(graph)

    placeholder_re = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
    saw_call = False
    saw_result = False
    for ev in graph.events.values():
        for msg in ev.call.messages:
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        fn = tc.get("function")
                        if isinstance(fn, dict):
                            saw_call = True
                            args_obj = json.loads(str(fn.get("arguments", "")))
                            assert isinstance(args_obj, dict)
                            for arg_val in args_obj.values():
                                if isinstance(arg_val, str):
                                    assert not placeholder_re.search(arg_val), f"placeholder leak in arg: {arg_val!r}"
            if msg.get("role") == "tool":
                saw_result = True
                content = str(msg.get("content", ""))
                assert not placeholder_re.search(content), f"placeholder leak in tool result: {content[:120]!r}"
    assert saw_call and saw_result


# Verify workload-catalog/agentic-coding/config.json parses with required distribution keys and SLOs.
# Input: workload-catalog/agentic-coding/config.json.
# Expected: valid JSON containing distributions, multi_turn=True, suitable_optimizations, ttft_p95_ms, and itl_p99_ms.
def test_agentic_coding_config_json_schema_and_slos() -> None:
    cfg_path = AGENTIC_CODING_DIR / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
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
        dist = raw[key]
        assert isinstance(dist, dict), f"missing distribution dict for {key}"
        for bound_key in ("min", "max", "mean", "standard_deviation", "distribution_type"):
            assert bound_key in dist, f"{key} missing {bound_key}"
        assert dist["min"] <= dist["mean"] <= dist["max"], f"{key} violates min <= mean <= max"

    assert raw["multi_turn"] is True
    metadata = raw["metadata"]
    assert isinstance(metadata, dict)
    suitable = metadata["suitable_optimizations"]
    assert isinstance(suitable, list) and len(suitable) >= 3
    slos = metadata["slos"]
    assert isinstance(slos, dict)
    assert isinstance(slos["ttft_p95_ms"], (int, float)) and slos["ttft_p95_ms"] > 0
    assert isinstance(slos["itl_p99_ms"], (int, float)) and slos["itl_p99_ms"] > 0
    assert slos.get("ttft_p95_ms_justification")
    assert slos.get("itl_p99_ms_justification")


# Verify every YAML config validates via read_config with standardized models, tokenizer, concurrency, and steady stages.
# Input: all *.yaml files under workload-catalog/agentic-coding/.
# Expected: exact tracked list, worker_max_concurrency=512, matching tokenizer/model, x-session-token, and >=4x count stages.
def test_all_agentic_coding_yamls_validate_via_read_config() -> None:
    discovered = sorted(str(p.relative_to(AGENTIC_CODING_DIR)) for p in AGENTIC_CODING_DIR.rglob("*.yaml"))
    assert set(discovered) == set(EXPECTED_YAML_RELPATHS)

    for rel_path in EXPECTED_YAML_RELPATHS:
        cfg = read_config(str(AGENTIC_CODING_DIR / rel_path))
        assert cfg.api.session_token_header_key == "x-session-token", f"{rel_path}: missing session_token_header_key"
        assert cfg.load.worker_max_concurrency == 512, f"{rel_path}: expected worker_max_concurrency=512"
        assert cfg.load.stages, f"{rel_path}: load.stages must be non-empty"
        assert cfg.server is not None, f"{rel_path}: server block must be set"
        expected_model = VLM_DEFAULT_MODEL if rel_path == "profiles/swe-sweep.yaml" else TEXT_DEFAULT_MODEL
        assert cfg.server.model_name == expected_model, f"{rel_path}: unexpected model_name {cfg.server.model_name}"
        assert cfg.tokenizer is not None, f"{rel_path}: explicit tokenizer block required"
        assert cfg.tokenizer.pretrained_model_name_or_path == expected_model
        assert cfg.report.request_lifecycle.summary is True
        assert cfg.report.request_lifecycle.per_stage is True
        assert cfg.report.session_lifecycle.summary is True
        assert cfg.report.session_lifecycle.per_stage is True

        for stage in cfg.load.stages:
            assert isinstance(stage, TraceSessionReplayLoadStage)
            if stage.num_sessions is not None and stage.concurrent_sessions > 0:
                assert stage.num_sessions >= 4 * stage.concurrent_sessions, (
                    f"{rel_path}: count stage lacks steady state "
                    f"(num_sessions={stage.num_sessions} < 4 * concurrent_sessions={stage.concurrent_sessions})"
                )


# Verify replay benchmark YAMLs configure split='tool' on SWE-smith-trajectories and ATIF replay on harbor-atif.
# Input: profiles/swe-bench-replay.yaml and profiles/harbor-atif-replay.yaml.
# Expected: openai_messages + SWE-bench/SWE-smith-trajectories (split='tool') and atif + ./traces/harbor_atif.
def test_replay_profiles_schema_and_sources() -> None:
    swe_cfg = read_config(str(PROFILES_DIR / "swe-bench-replay.yaml"))
    assert swe_cfg.data.type == DataGenType.AgentTrajectoryReplay
    assert swe_cfg.data.agent_trajectory_replay is not None
    assert swe_cfg.data.agent_trajectory_replay.format == AgentTrajectoryFormat.OPENAI_MESSAGES
    assert swe_cfg.data.agent_trajectory_replay.hf_dataset_path == {
        "path": "SWE-bench/SWE-smith-trajectories",
        "split": "tool",
        "streaming": True,
    }
    assert swe_cfg.data.agent_trajectory_replay.static_model_name == TEXT_DEFAULT_MODEL

    atif_cfg = read_config(str(PROFILES_DIR / "harbor-atif-replay.yaml"))
    assert atif_cfg.data.type == DataGenType.AgentTrajectoryReplay
    assert atif_cfg.data.agent_trajectory_replay is not None
    assert atif_cfg.data.agent_trajectory_replay.format == AgentTrajectoryFormat.ATIF
    assert atif_cfg.data.agent_trajectory_replay.trace_directory == "./traces/harbor_atif"
    assert atif_cfg.data.agent_trajectory_replay.static_model_name == TEXT_DEFAULT_MODEL


# Verify swe-serve.yaml configures ramped stages, 900s window, t>=120 warmup guard, and hold=30 debounce.
# Input: profiles/swe-serve.yaml.
# Expected: 5 stages with session_rate ramps, stage 0 duration=900, stages 1..4 stop_condition with t>=900, t>=120, hold=30.
def test_swe_serve_duration_and_stop_condition_stages() -> None:
    cfg = read_config(str(PROFILES_DIR / "swe-serve.yaml"))
    stages = [s for s in cfg.load.stages if isinstance(s, TraceSessionReplayLoadStage)]
    assert len(stages) == 5
    assert stages[0].duration == 900
    assert stages[0].stop_condition is None
    assert stages[0].session_rate is not None and stages[0].session_rate > 0
    for stage in stages[1:]:
        assert stage.duration is None
        assert stage.session_rate is not None and stage.session_rate > 0
        assert isinstance(stage.stop_condition, StopConditionConfig)
        assert stage.stop_condition.hold == 30
        assert "t >= 900" in stage.stop_condition.condition
        assert "t >= 120" in stage.stop_condition.condition
    concurrencies = [s.concurrent_sessions for s in stages]
    assert concurrencies == sorted(concurrencies) and concurrencies[0] < concurrencies[-1]


# Verify every synthetic_agentic YAML builds a deterministic ReplayGraph with exact segment alignment.
# Input: each synthetic_agentic YAML under workload-catalog/agentic-coding/.
# Expected: identical graphs across repeated calls and exact input_segments alignment.
@pytest.mark.parametrize("rel_path", SYNTHETIC_YAML_RELPATHS)
def test_synthetic_agentic_yamls_build_deterministic_aligned_graphs(rel_path: str) -> None:
    cfg = read_config(str(AGENTIC_CODING_DIR / rel_path))
    assert cfg.data.type == DataGenType.SyntheticAgentic
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None

    first_theme_name = next(iter(synth_cfg.theme_mix))
    theme = _resolve_theme(first_theme_name)
    tok = _fake_tokenizer()

    graph_a = build_graph_for_session(synth_cfg, theme, tok, session_index=0)
    graph_b = build_graph_for_session(synth_cfg, theme, tok, session_index=0)
    _assert_segment_alignment(graph_a)

    assert list(graph_a.events.keys()) == list(graph_b.events.keys())
    for eid in graph_a.events:
        assert graph_a.events[eid].call.messages == graph_b.events[eid].call.messages
        assert graph_a.events[eid].call.expected_output == graph_b.events[eid].call.expected_output


# Verify theme-scoped prefix profiles share byte-identical root system heads and tool catalogs across sessions.
# Input: inference-perf, cursorbench, swe-sweep, orca-bench, and chipagents-firebench YAMLs built at sessions 0 and 1.
# Expected: system_head_scope == THEME and byte-identical root system prompt + tool_definitions across distinct sessions.
@pytest.mark.parametrize("rel_path", THEME_SCOPED_YAML_RELPATHS)
def test_theme_scoped_profiles_share_cross_session_system_head(rel_path: str) -> None:
    cfg = read_config(str(AGENTIC_CODING_DIR / rel_path))
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None
    assert synth_cfg.system_head_scope == SystemHeadScope.THEME

    theme_name = next(iter(synth_cfg.theme_mix))
    theme = _resolve_theme(theme_name)
    tok = _fake_tokenizer()

    graph_0 = build_graph_for_session(synth_cfg, theme, tok, session_index=0)
    graph_1 = build_graph_for_session(synth_cfg, theme, tok, session_index=1)
    root_0 = graph_0.events[graph_0.root_event_ids[0]]
    root_1 = graph_1.events[graph_1.root_event_ids[0]]

    assert root_0.call.messages[0]["role"] == "system"
    assert root_0.call.messages[0] == root_1.call.messages[0]
    assert root_0.call.tool_definitions == root_1.call.tool_definitions


# Verify swe-sweep.yaml enables probabilistic 720p screenshots, session resolution pinning, runtime retention, and fan-out.
# Input: profiles/swe-sweep.yaml built across sessions 0..3.
# Expected: image_probability=0.3, pin_resolution_per_session=True, max_retained_images=4 on every call, sparse root images.
def test_swe_sweep_multimodal_probability_and_runtime_retention() -> None:
    cfg = read_config(str(PROFILES_DIR / "swe-sweep.yaml"))
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None
    assert synth_cfg.fanout_probability == pytest.approx(0.65)
    assert synth_cfg.multimodal is not None
    assert synth_cfg.multimodal.max_retained_images == 4
    assert synth_cfg.multimodal.image_probability == pytest.approx(0.3)
    assert synth_cfg.multimodal.pin_resolution_per_session is True

    theme = load_theme("code_change_task")
    tok = _fake_tokenizer()
    root_steps_total = 0
    root_steps_with_new_img = 0
    max_raw_imgs = 0
    saw_subagent_suffix = False

    for idx in range(4):
        graph = build_graph_for_session(synth_cfg, theme, tok, session_index=idx)
        _assert_segment_alignment(graph)
        for ev in graph.events.values():
            assert ev.call.max_retained_images == 4
            if ev.call.session_id_suffix and "::sa:" in ev.call.session_id_suffix:
                saw_subagent_suffix = True
            else:
                root_steps_total += 1
                if ev.call.messages:
                    last_content = ev.call.messages[-1].get("content")
                    if isinstance(last_content, list) and any(is_image_part(p) for p in last_content):
                        root_steps_with_new_img += 1
                max_raw_imgs = max(max_raw_imgs, _count_event_images(ev.call.messages))

    assert saw_subagent_suffix, "swe-sweep.yaml must emit ::sa: sub-agent session suffixes"
    assert max_raw_imgs > 0, "swe-sweep.yaml must emit multimodal screenshot observations"
    assert 0 < root_steps_with_new_img < root_steps_total, (
        f"image_probability=0.3 should attach screenshots on a strict subset of root steps "
        f"(observed {root_steps_with_new_img}/{root_steps_total})"
    )


# Verify realized shapes over 16 simulated sessions per synthetic_agentic profile: peak<=128k, compaction fires, cap<=1/16.
# Input: each synthetic_agentic YAML under workload-catalog/agentic-coding/, simulated for 16 sessions.
# Expected: peak prompt (text + retained visual tokens) <= 128_000, compaction triggers >=1 session, capped sessions <= 1/16.
@pytest.mark.parametrize("rel_path", SYNTHETIC_YAML_RELPATHS)
def test_synthetic_agentic_realized_shapes_over_16_sessions(rel_path: str) -> None:
    cfg = read_config(str(AGENTIC_CODING_DIR / rel_path))
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None

    themes = {name: _resolve_theme(name) for name in synth_cfg.theme_mix}
    tok = _fake_tokenizer()
    text_cache: Dict[str, int] = {}
    image_dims: Dict[str, Tuple[int, int]] = {}

    peak_prompt = 0
    compacted_sessions = 0
    capped_sessions = 0

    for idx in range(SIMULATION_SESSIONS):
        theme = _pick_session_theme(synth_cfg, themes, idx)
        graph = build_graph_for_session(synth_cfg, theme, tok, session_index=idx)
        _assert_segment_alignment(graph)

        if len(graph.events) >= synth_cfg.max_events_per_session:
            capped_sessions += 1

        session_compacted = False
        for ev in graph.events.values():
            wire_tokens = _event_wire_tokens(
                ev.call.messages,
                ev.call.tool_definitions or [],
                synth_cfg,
                text_cache,
                image_dims,
            )
            if wire_tokens > peak_prompt:
                peak_prompt = wire_tokens
            if (
                ev.predecessor_event_ids
                and not ev.call.input_segments
                and any(_msg_has_compaction_summary(m) for m in ev.call.messages)
            ):
                session_compacted = True
        if session_compacted:
            compacted_sessions += 1

    assert peak_prompt <= MAX_REALIZED_PROMPT_TOKENS, (
        f"{rel_path}: realized peak prompt {peak_prompt} exceeded {MAX_REALIZED_PROMPT_TOKENS}"
    )
    if synth_cfg.context_compaction is not None:
        assert compacted_sessions > 0, (
            f"{rel_path}: context_compaction configured but triggered in 0/{SIMULATION_SESSIONS} sessions"
        )
    assert capped_sessions <= 1, (
        f"{rel_path}: event-cap censoring {capped_sessions}/{SIMULATION_SESSIONS} exceeded 1/{SIMULATION_SESSIONS}"
    )


# Verify chipagents-firebench.yaml uses the rtl_chip_design theme and orca-bench.yaml uses rca_incident_investigation.
# Input: profiles/chipagents-firebench.yaml and profiles/orca-bench.yaml.
# Expected: matching theme_mix keys and generated tool definitions drawn from each respective domain theme.
def test_domain_specific_profiles_bind_expected_themes() -> None:
    expected_bindings: Dict[str, str] = {
        "chipagents-firebench.yaml": "rtl_chip_design",
        "orca-bench.yaml": "rca_incident_investigation",
    }
    tok = _fake_tokenizer()
    for filename, theme_name in expected_bindings.items():
        cfg = read_config(str(PROFILES_DIR / filename))
        synth_cfg = cfg.data.synthetic_agentic
        assert synth_cfg is not None
        assert list(synth_cfg.theme_weights().keys()) == [theme_name]

        theme = load_theme(theme_name)
        graph = build_graph_for_session(synth_cfg, theme, tok, session_index=0)
        _assert_segment_alignment(graph)

        first_event = graph.events[graph.root_event_ids[0]]
        advertised_names = {
            str(td.get("name", "")) for td in (first_event.call.tool_definitions or []) if isinstance(td, dict)
        }
        assert set(theme.tool_names) <= advertised_names
