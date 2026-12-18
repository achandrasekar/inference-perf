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
"""Unit and realized-shape regression tests for the Science & Math benchmark suite."""

from functools import lru_cache
import json
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pytest

from inference_perf.apis.image_parts import apply_image_retention, is_image_part
from inference_perf.config import DataGenType, LoadType, read_config
from inference_perf.config.datagen.replay import (
    DEFAULT_IMAGE_PATCH_PIXELS,
    AgentTrajectoryFormat,
    SyntheticAgenticConfig,
    SystemHeadScope,
    estimate_image_tokens,
)
from inference_perf.config.loadgen.config import TraceSessionReplayLoadStage
from inference_perf.datagen.replay.replay_graph_types import ReplayGraph
from inference_perf.datagen.synthetic_agentic.synthetic_agentic_datagen import (
    SyntheticAgenticDataGenerator,
    _image_dimensions_from_part,
    _message_text_and_images,
    _render_compaction_summary,
    _render_followup,
    _render_objective,
    _render_theme_template,
    _render_tool_arguments,
    _tool_definitions,
    build_graph_for_session,
    session_seed,
    theme_payload_words,
)
from inference_perf.datagen.synthetic_agentic.synthetic_themes import Theme, load_theme
from inference_perf.utils.custom_tokenizer import CustomTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
SCIENCE_MATH_DIR = REPO_ROOT / "workload-catalog" / "science-math"
TEXT_DEFAULT_MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
MULTIMODAL_DEFAULT_MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"
REALIZED_SIM_SESSIONS = 16
MAX_REALIZED_CONTEXT_TOKENS = 128_000

NEW_THEMES: Tuple[str, ...] = (
    "scientific_research_cli",
    "research_mathematics",
    "gpu_kernel_optimization",
)
EXPECTED_YAML_REL_PATHS: Tuple[str, ...] = (
    "inference-perf.yaml",
    "profiles/terminal-bench-science.yaml",
    "profiles/riemannbench.yaml",
    "profiles/cuda-triton-kernel-rl.yaml",
    "profiles/scientific-robotics-sim.yaml",
    "profiles/terminal-bench-science-replay.yaml",
)
SYNTHETIC_AGENTIC_YAML_REL_PATHS: Tuple[str, ...] = (
    "inference-perf.yaml",
    "profiles/terminal-bench-science.yaml",
    "profiles/riemannbench.yaml",
    "profiles/cuda-triton-kernel-rl.yaml",
    "profiles/scientific-robotics-sim.yaml",
)
EXPECTED_MODELS_BY_YAML: Dict[str, str] = {
    "inference-perf.yaml": TEXT_DEFAULT_MODEL,
    "profiles/riemannbench.yaml": TEXT_DEFAULT_MODEL,
    "profiles/cuda-triton-kernel-rl.yaml": TEXT_DEFAULT_MODEL,
    "profiles/terminal-bench-science.yaml": MULTIMODAL_DEFAULT_MODEL,
    "profiles/scientific-robotics-sim.yaml": MULTIMODAL_DEFAULT_MODEL,
    "profiles/terminal-bench-science-replay.yaml": MULTIMODAL_DEFAULT_MODEL,
}
THEME_SCOPED_HEAD_PROFILES: Tuple[str, ...] = (
    "inference-perf.yaml",
    "profiles/terminal-bench-science.yaml",
    "profiles/cuda-triton-kernel-rl.yaml",
)


class _FakeCustomTokenizer(CustomTokenizer):
    """Minimal offline whitespace tokenizer avoiding HuggingFace Hub downloads."""

    # Initialize the offline stub without touching external tokenizer artifacts.
    # Input: none. Expected: lightweight CustomTokenizer subclass instance.
    def __init__(self) -> None:
        pass

    # Count whitespace-delimited words as a fast deterministic token proxy.
    # Input: text string and optional special-token flag. Expected: non-negative word count.
    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())

    # Count whitespace-delimited words without model_max_length clipping.
    # Input: text string and optional special-token flag. Expected: non-negative word count.
    def count_tokens_unbounded(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())


# Create a lightweight offline CustomTokenizer instance for deterministic graph tests.
# Input: none. Expected: _FakeCustomTokenizer instance.
def _fake_tokenizer() -> CustomTokenizer:
    return _FakeCustomTokenizer()


# Count total image_url parts across all messages in one GraphEvent.
# Input: sequence of chat message mappings. Expected: total count of image_url content blocks.
def _count_event_images(messages: Sequence[Mapping[str, object]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            total += sum(1 for part in content if is_image_part(part))
    return total


# Detect whether a compiled event starts from a context-compaction summary block.
# Input: sequence of chat message mappings. Expected: True when any user message carries the compaction prefix.
def _has_compaction_summary(messages: Sequence[Mapping[str, object]]) -> bool:
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str) and "Summary of prior context:" in content:
            return True
        if isinstance(content, list):
            for part in content:
                if isinstance(part, Mapping) and "Summary of prior context:" in str(part.get("text", "")):
                    return True
    return False


# Estimate realized wire prompt tokens (text + advertised tool catalog + retained visual tokens) for one event.
# Input: event messages, tool definitions, runtime image retention window, patch pixel budget, and tokenizer.
# Expected: total integer prompt token estimate after runtime image retention.
def _realized_event_prompt_tokens(
    messages: Sequence[Mapping[str, object]],
    tool_definitions: Sequence[Mapping[str, object]],
    max_retained_images: int | None,
    pixels_per_token: int,
    tokenizer: CustomTokenizer,
) -> int:
    pruned = apply_image_retention(messages, max_retained_images)
    text_parts: List[str] = []
    img_parts: List[Mapping[str, object]] = []
    for msg in pruned:
        text, imgs = _message_text_and_images(msg)
        if text:
            text_parts.append(text)
        img_parts.extend(imgs)
    visual_tokens = sum(estimate_image_tokens(*_image_dimensions_from_part(part), pixels_per_token) for part in img_parts)
    catalog_tokens = tokenizer.count_tokens_unbounded(json.dumps(tool_definitions)) if tool_definitions else 0
    text_tokens = tokenizer.count_tokens_unbounded("\n".join(text_parts)) if text_parts else 0
    return text_tokens + catalog_tokens + visual_tokens


# Build and cache the first REALIZED_SIM_SESSIONS ReplayGraphs (plus picked theme names) for one YAML profile.
# Input: catalog-relative YAML path. Expected: tuple of (theme_name, ReplayGraph) pairs of length REALIZED_SIM_SESSIONS.
@lru_cache(maxsize=8)
def _build_cached_profile_graphs(rel_path: str) -> Tuple[Tuple[str, ReplayGraph], ...]:
    cfg = read_config(str(SCIENCE_MATH_DIR / rel_path))
    assert cfg.data.type == DataGenType.SyntheticAgentic
    tok = _fake_tokenizer()
    gen = SyntheticAgenticDataGenerator(cfg.api, cfg.data, tok)
    out: List[Tuple[str, ReplayGraph]] = []
    for idx in range(REALIZED_SIM_SESSIONS):
        sess = gen._build_session(idx)
        assert sess is not None, f"{rel_path}: session {idx} failed to build"
        out.append((gen._pick_theme(idx).name, sess.graph))
    return tuple(out)


# Verify cursor math on every event in a ReplayGraph that declares input_segments.
# Input: ReplayGraph. Expected: sum(seg.message_count) == len(event.call.messages) for every segmented event.
def _assert_segment_invariants(graph: ReplayGraph) -> None:
    assert graph.events, "ReplayGraph must contain at least one event"
    assert graph.root_event_ids, "ReplayGraph must contain at least one root event"
    for eid, ev in graph.events.items():
        if ev.call.input_segments:
            seg_total = sum(seg.message_count for seg in ev.call.input_segments)
            assert seg_total == len(ev.call.messages), f"{eid}: seg_total={seg_total} != msgs={len(ev.call.messages)}"


# Verify tool-call arguments parse as JSON and tool results contain no brace leaks in a ReplayGraph.
# Input: ReplayGraph. Expected: every emitted tool_call argument is valid JSON and tool messages have no '{' or '}'.
def _assert_graph_messages_clean(graph: ReplayGraph) -> None:
    for eid, ev in graph.events.items():
        for msg in ev.call.messages:
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    assert isinstance(tc, dict), f"{eid}: tool_call is not a dict"
                    fn = tc.get("function")
                    assert isinstance(fn, dict), f"{eid}: tool_call missing function dict"
                    raw_args = fn.get("arguments")
                    assert isinstance(raw_args, str), f"{eid}: tool_call arguments must be str"
                    json.loads(raw_args)
            if msg.get("role") == "tool":
                content = msg.get("content")
                if isinstance(content, str):
                    assert "{" not in content and "}" not in content, f"{eid}: brace leak in tool result: {content!r}"


# Narrow an arbitrary JSON-decoded value into a str-keyed dict for strict typing.
# Input: decoded JSON object and label for assertions. Expected: dict[str, object].
def _require_mapping(value: object, label: str) -> Dict[str, object]:
    assert isinstance(value, dict), f"{label} must be a JSON object"
    out: Dict[str, object] = {}
    for k, v in value.items():
        assert isinstance(k, str), f"{label} key {k!r} must be str"
        out[k] = v
    return out


# Resolve the primary Theme for a SyntheticAgenticConfig (first configured theme in theme_mix).
# Input: SyntheticAgenticConfig. Expected: loaded Theme instance.
def _first_theme(cfg: SyntheticAgenticConfig) -> Theme:
    first_name = next(iter(cfg.theme_mix))
    return load_theme(first_name)


# All three new Science & Math synthetic themes load via load_theme and satisfy schema & template invariants.
# Input: each theme name in NEW_THEMES. Expected: valid Theme with complete tool schemas and zero brace leaks.
@pytest.mark.parametrize("theme_name", NEW_THEMES)
def test_science_math_themes_load_and_render_cleanly(theme_name: str) -> None:
    theme = load_theme(theme_name)
    assert isinstance(theme, Theme)
    assert theme.name == theme_name
    assert theme.system_prompt
    assert theme.verbs
    assert theme.entities
    assert len(theme.tool_names) >= 8
    assert "default" in theme.result_templates
    assert theme.intro_doc_templates
    assert theme.filler_templates
    assert theme.payload_templates
    assert theme.compaction_summary_template

    for tool_name in theme.tool_names:
        assert tool_name in theme.tool_descriptions, f"{theme_name}: missing description for {tool_name}"
        assert tool_name in theme.result_templates, f"{theme_name}: missing result template for {tool_name}"
        spec = theme.tool_parameters[tool_name]
        assert spec.get("type") == "object"
        props = _require_mapping(spec.get("properties"), f"{theme_name}.{tool_name}.properties")
        required = spec.get("required")
        assert isinstance(required, list) and len(required) >= 1
        for req_key in required:
            assert isinstance(req_key, str) and req_key in props

    seed = session_seed(42, 0)
    for idx, (key, tpl) in enumerate(theme.result_templates.items()):
        out = _render_theme_template(theme, tpl, seed, (0, idx))
        assert "{" not in out and "}" not in out, f"{theme_name}.result_templates[{key}] brace leak: {out!r}"
    for idx, tpl in enumerate(theme.intro_doc_templates):
        out = _render_theme_template(theme, tpl, seed, (1, idx))
        assert "{" not in out and "}" not in out, f"{theme_name}.intro_doc_templates[{idx}] brace leak: {out!r}"
    for idx, tpl in enumerate(theme.filler_templates):
        out = _render_theme_template(theme, tpl, seed, (2, idx))
        assert "{" not in out and "}" not in out, f"{theme_name}.filler_templates[{idx}] brace leak: {out!r}"
    for idx, tpl in enumerate(theme.payload_templates):
        out = _render_theme_template(theme, tpl, seed, (3, idx))
        assert "{" not in out and "}" not in out, f"{theme_name}.payload_templates[{idx}] brace leak: {out!r}"

    rng = np.random.default_rng(42)
    obj = _render_objective(theme, rng)
    assert obj and "{" not in obj and "}" not in obj
    followup = _render_followup(theme, obj, rng)
    assert followup and "{" not in followup and "}" not in followup
    tool_defs = _tool_definitions(theme, len(theme.tool_names))
    compaction = _render_compaction_summary(theme, tool_defs, rng)
    assert compaction and "{" not in compaction and "}" not in compaction

    payload_pool = theme_payload_words(theme, seed, (68,))
    assert payload_pool is not None and len(payload_pool) >= 40
    for idx, tool_name in enumerate(theme.tool_names):
        args = _render_tool_arguments(
            theme.tool_parameters[tool_name],
            theme,
            seed,
            (4, idx),
            pinned={},
            word_pool=None,
            payload_pool=payload_pool,
        )
        assert args, f"{theme_name}.{tool_name}: rendered empty arguments"
        serialized = json.dumps(args)
        assert "{" in serialized and json.loads(serialized) == args


# Kernel-authoring tools in gpu_kernel_optimization and proof tools in research_mathematics declare realistic x-payload-tokens.
# Input: gpu_kernel_optimization and research_mathematics themes. Expected: 600-900 words for kernels, 700-1200 for proofs.
def test_theme_payload_token_hints_reflect_heavy_kernel_and_proof_generation() -> None:
    gpu_theme = load_theme("gpu_kernel_optimization")
    for tool_name, arg_name in (
        ("write_triton_kernel", "code"),
        ("write_cuda_kernel", "code"),
        ("submit_best_kernel", "body"),
    ):
        props = _require_mapping(gpu_theme.tool_parameters[tool_name].get("properties"), f"gpu.{tool_name}.properties")
        arg_spec = _require_mapping(props.get(arg_name), f"gpu.{tool_name}.{arg_name}")
        hint = arg_spec.get("x-payload-tokens")
        assert isinstance(hint, int) and 600 <= hint <= 900, f"gpu.{tool_name}.{arg_name} hint={hint}"

    math_theme = load_theme("research_mathematics")
    for tool_name, arg_name in (
        ("sympy_eval", "code"),
        ("lean4_check_proof", "code"),
        ("write_derivation", "body"),
    ):
        props = _require_mapping(math_theme.tool_parameters[tool_name].get("properties"), f"math.{tool_name}.properties")
        arg_spec = _require_mapping(props.get(arg_name), f"math.{tool_name}.{arg_name}")
        hint = arg_spec.get("x-payload-tokens")
        assert isinstance(hint, int) and 700 <= hint <= 1200, f"math.{tool_name}.{arg_name} hint={hint}"


# workload-catalog/science-math/config.json parses cleanly, defines SLOs, and matches realized 16-session mixed-suite stats.
# Input: config.json and 16 simulated sessions of inference-perf.yaml. Expected: valid schema and accurate realized stats.
def test_science_math_config_json_schema_slos_and_realized_consistency() -> None:
    config_path = SCIENCE_MATH_DIR / "config.json"
    assert config_path.exists()
    data = _require_mapping(json.loads(config_path.read_text()), "config.json")

    required_dist_keys = (
        "input_sequence_length",
        "output_sequence_length",
        "number_of_turns",
        "time_between_turns",
        "system_prompt",
        "input_sequence_length_per_turn",
    )
    for key in required_dist_keys:
        dist = _require_mapping(data.get(key), f"config.json.{key}")
        for field in ("min", "max", "mean", "standard_deviation", "distribution_type"):
            assert field in dist, f"config.json.{key} missing {field}"
        min_v = dist["min"]
        mean_v = dist["mean"]
        max_v = dist["max"]
        assert isinstance(min_v, (int, float)) and isinstance(mean_v, (int, float)) and isinstance(max_v, (int, float))
        assert min_v <= mean_v <= max_v

    assert data.get("multi_turn") is True
    metadata = _require_mapping(data.get("metadata"), "config.json.metadata")
    opts = metadata.get("suitable_optimizations")
    assert isinstance(opts, list) and len(opts) >= 3
    assert "Prefix aware routing" in opts
    assert "P/D disaggregation" in opts
    assert "KV cache offloading" in opts

    ratio = metadata.get("prefill_decode_ratio")
    assert isinstance(ratio, (int, float)) and ratio > 0

    slos = _require_mapping(metadata.get("slos"), "config.json.metadata.slos")
    assert slos.get("ttft_p95_ms") == 6000
    assert slos.get("itl_p99_ms") == 100
    assert any(k.endswith("_justification") for k in slos)

    # Cross-check realized 16-session statistics from inference-perf.yaml against config.json.
    tok = _fake_tokenizer()
    graphs = _build_cached_profile_graphs("inference-perf.yaml")
    realized_in: List[int] = []
    realized_out: List[int] = []
    for _, graph in graphs:
        for ev in graph.events.values():
            realized_in.append(
                _realized_event_prompt_tokens(
                    ev.call.messages,
                    ev.call.tool_definitions or (),
                    ev.call.max_retained_images,
                    DEFAULT_IMAGE_PATCH_PIXELS,
                    tok,
                )
            )
            realized_out.append(int(ev.call.expected_output_tokens))

    mean_in = float(np.mean(realized_in))
    mean_out = float(np.mean(realized_out))
    realized_ratio = mean_in / mean_out

    isl_block = _require_mapping(data.get("input_sequence_length"), "config.json.input_sequence_length")
    osl_block = _require_mapping(data.get("output_sequence_length"), "config.json.output_sequence_length")
    assert isinstance(isl_block["mean"], (int, float))
    assert isinstance(osl_block["mean"], (int, float))
    assert abs(float(isl_block["mean"]) - mean_in) / mean_in < 0.02
    assert abs(float(osl_block["mean"]) - mean_out) / mean_out < 0.02
    assert abs(float(ratio) - realized_ratio) / realized_ratio < 0.02


# Every YAML under workload-catalog/science-math/ validates via read_config with standardized models, tokenizer, report, and stages.
# Input: all discovered YAML files under workload-catalog/science-math/.
# Expected: exact model defaults, worker_max_concurrency=512, tokenizer/report blocks, and >= 5x steady-state stage ratios.
def test_all_science_math_yamls_validate_via_read_config() -> None:
    discovered = tuple(sorted(str(p.relative_to(SCIENCE_MATH_DIR)) for p in SCIENCE_MATH_DIR.rglob("*.yaml")))
    assert set(discovered) == set(EXPECTED_YAML_REL_PATHS)

    for rel_path in EXPECTED_YAML_REL_PATHS:
        cfg = read_config(str(SCIENCE_MATH_DIR / rel_path))
        assert cfg.load.type == LoadType.TRACE_SESSION_REPLAY
        assert cfg.load.worker_max_concurrency == 512, f"{rel_path}: worker_max_concurrency must be 512"
        assert cfg.api.session_token_header_key == "x-session-token"
        assert cfg.server is not None and cfg.server.model_name == EXPECTED_MODELS_BY_YAML[rel_path]
        assert cfg.tokenizer is not None
        assert cfg.tokenizer.pretrained_model_name_or_path == EXPECTED_MODELS_BY_YAML[rel_path]
        assert cfg.report.request_lifecycle.summary is True
        assert cfg.report.request_lifecycle.per_stage is True
        assert cfg.report.session_lifecycle.summary is True
        assert cfg.report.session_lifecycle.per_stage is True
        assert cfg.load.stages, f"{rel_path}: must declare at least one load stage"

        for stage in cfg.load.stages:
            assert isinstance(stage, TraceSessionReplayLoadStage)
            assert stage.num_sessions is not None and stage.concurrent_sessions > 0
            assert stage.num_sessions >= 5 * stage.concurrent_sessions, (
                f"{rel_path}: stage ratio {stage.num_sessions}/{stage.concurrent_sessions} < 5x steady-state"
            )
            if rel_path == "profiles/scientific-robotics-sim.yaml":
                assert stage.max_stage_duration == 1800


# terminal-bench-science-replay.yaml configures Harbor ATIF replay with 5 parallel attempts and 4-image retention.
# Input: profiles/terminal-bench-science-replay.yaml. Expected: AgentTrajectoryReplayConfig matching Science & Math spec.
def test_terminal_bench_science_replay_yaml_fields() -> None:
    cfg = read_config(str(SCIENCE_MATH_DIR / "profiles/terminal-bench-science-replay.yaml"))
    assert cfg.data.type == DataGenType.AgentTrajectoryReplay
    atr = cfg.data.agent_trajectory_replay
    assert atr is not None
    assert atr.format == AgentTrajectoryFormat.ATIF
    assert atr.use_static_model is True
    assert atr.static_model_name == MULTIMODAL_DEFAULT_MODEL
    assert atr.attempts_per_session == 5
    assert atr.image_retention_window == 4
    assert atr.synthesize_missing_images is True
    assert atr.trace_directory == "./traces/terminal_bench_science"
    assert atr.default_synthetic_image_width == 1024
    assert atr.default_synthetic_image_height == 768


# Every synthetic_agentic YAML builds a deterministic ReplayGraph with exact input_segments alignment.
# Input: each synthetic_agentic YAML under workload-catalog/science-math/.
# Expected: identical graphs across repeated builds, exact segment sums, valid JSON tool args, brace-clean results.
@pytest.mark.parametrize("rel_path", SYNTHETIC_AGENTIC_YAML_REL_PATHS)
def test_synthetic_agentic_yamls_build_deterministic_aligned_graphs(rel_path: str) -> None:
    cfg = read_config(str(SCIENCE_MATH_DIR / rel_path))
    assert cfg.data.type == DataGenType.SyntheticAgentic
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None

    tok = _fake_tokenizer()
    theme = _first_theme(synth_cfg)
    graph_a = build_graph_for_session(synth_cfg, theme, tok, session_index=0)
    graph_b = build_graph_for_session(synth_cfg, theme, tok, session_index=0)

    _assert_segment_invariants(graph_a)
    _assert_graph_messages_clean(graph_a)

    assert graph_a.root_event_ids == graph_b.root_event_ids
    assert list(graph_a.events.keys()) == list(graph_b.events.keys())
    for eid in graph_a.events:
        assert graph_a.events[eid].call.messages == graph_b.events[eid].call.messages


# Realized-shape regression check across 16 sessions for every synthetic_agentic profile.
# Input: each synthetic_agentic YAML simulated across 16 sessions.
# Expected: peak prompt (text + catalog + retained visual tokens) <= 128_000, compaction fires where configured,
# event-cap hits <= 1/16, isolate_branch_failures matches attempts_per_session > 1, and sub-agents carry ::sa: suffixes.
@pytest.mark.parametrize("rel_path", SYNTHETIC_AGENTIC_YAML_REL_PATHS)
def test_realized_shape_regression_16_sessions(rel_path: str) -> None:
    cfg = read_config(str(SCIENCE_MATH_DIR / rel_path))
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None

    tok = _fake_tokenizer()
    pixels_per_token = (
        synth_cfg.multimodal.tokens_per_image_patch_pixels if synth_cfg.multimodal is not None else DEFAULT_IMAGE_PATCH_PIXELS
    )
    graphs = _build_cached_profile_graphs(rel_path)

    peak_prompt_tokens = 0
    sessions_compacted = 0
    event_cap_hits = 0

    for _, graph in graphs:
        _assert_segment_invariants(graph)
        assert graph.isolate_branch_failures is (synth_cfg.attempts_per_session > 1)

        if synth_cfg.attempts_per_session > 1:
            by_attempt: Dict[str, int] = {}
            for ev in graph.events.values():
                suffix = ev.call.session_id_suffix or ""
                base_attempt = suffix.split("::sa:")[0]
                by_attempt[base_attempt] = by_attempt.get(base_attempt, 0) + 1
            if any(cnt >= synth_cfg.max_events_per_session for cnt in by_attempt.values()):
                event_cap_hits += 1
        elif len(graph.events) >= synth_cfg.max_events_per_session:
            event_cap_hits += 1

        saw_compaction = False
        for eid, ev in graph.events.items():
            if ":sub" in eid:
                assert ev.call.session_id_suffix is not None and "::sa:" in ev.call.session_id_suffix
            if not ev.call.input_segments and _has_compaction_summary(ev.call.messages):
                saw_compaction = True
            prompt_tokens = _realized_event_prompt_tokens(
                ev.call.messages,
                ev.call.tool_definitions or (),
                ev.call.max_retained_images,
                pixels_per_token,
                tok,
            )
            peak_prompt_tokens = max(peak_prompt_tokens, prompt_tokens)
        if saw_compaction:
            sessions_compacted += 1

    assert peak_prompt_tokens <= MAX_REALIZED_CONTEXT_TOKENS, (
        f"{rel_path}: peak realized prompt {peak_prompt_tokens} > {MAX_REALIZED_CONTEXT_TOKENS}"
    )
    assert event_cap_hits <= 1, f"{rel_path}: event-cap hits {event_cap_hits}/{REALIZED_SIM_SESSIONS} > 1/16"
    if synth_cfg.context_compaction is not None:
        assert sessions_compacted >= 1, (
            f"{rel_path}: context_compaction configured but 0/{REALIZED_SIM_SESSIONS} sessions compacted"
        )


# Profiles configured with system_head_scope: theme emit a single byte-identical system head across sessions of the same theme.
# Input: each profile in THEME_SCOPED_HEAD_PROFILES over 16 sessions. Expected: SystemHeadScope.THEME and 1 unique head per theme.
@pytest.mark.parametrize("rel_path", THEME_SCOPED_HEAD_PROFILES)
def test_theme_scoped_profiles_share_identical_system_head_across_sessions(rel_path: str) -> None:
    cfg = read_config(str(SCIENCE_MATH_DIR / rel_path))
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None
    assert synth_cfg.system_head_scope == SystemHeadScope.THEME

    heads_by_theme: Dict[str, set[str]] = {}
    for theme_name, graph in _build_cached_profile_graphs(rel_path):
        for rid in graph.root_event_ids:
            msgs = graph.events[rid].call.messages
            assert msgs and msgs[0].get("role") == "system"
            heads_by_theme.setdefault(theme_name, set()).add(str(msgs[0].get("content", "")))

    assert heads_by_theme
    for theme_name, heads in heads_by_theme.items():
        assert len(heads) == 1, f"{rel_path} theme {theme_name} emitted {len(heads)} distinct system heads"


# Primary inference-perf.yaml mixes all three new Science & Math themes and materializes lazy sessions end to end.
# Input: workload-catalog/science-math/inference-perf.yaml. Expected: all 3 themes present and generator builds valid sessions.
def test_primary_mixed_suite_uses_all_three_new_themes() -> None:
    cfg = read_config(str(SCIENCE_MATH_DIR / "inference-perf.yaml"))
    assert cfg.data.synthetic_agentic is not None
    assert set(cfg.data.synthetic_agentic.theme_mix.keys()) == set(NEW_THEMES)

    tok = _fake_tokenizer()
    gen = SyntheticAgenticDataGenerator(cfg.api, cfg.data, tok)
    assert gen.get_session_count() == cfg.data.synthetic_agentic.num_sessions
    lazy_events = list(gen.get_session_events(0))
    assert len(lazy_events) >= 2


# terminal-bench-science.yaml emits 5 parallel root attempts with occasional 1024x768 plots and runtime 4-image retention.
# Input: profiles/terminal-bench-science.yaml over 16 cached sessions.
# Expected: 5 identical root attempts, isolate_branch_failures=True, image_probability=0.35, runtime retention <= 4 (reaches 4).
def test_terminal_bench_science_emits_five_parallel_attempts_with_screenshots() -> None:
    cfg = read_config(str(SCIENCE_MATH_DIR / "profiles/terminal-bench-science.yaml"))
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None
    assert synth_cfg.attempts_per_session == 5
    assert synth_cfg.multimodal is not None
    assert synth_cfg.multimodal.max_retained_images == 4
    assert synth_cfg.multimodal.image_probability == pytest.approx(0.35)
    assert synth_cfg.multimodal.pin_resolution_per_session is True
    assert synth_cfg.multimodal.include_subagents is False

    graphs = _build_cached_profile_graphs("profiles/terminal-bench-science.yaml")
    max_pruned_images = 0
    max_raw_images = 0
    roots_with_images = 0

    for _, graph in graphs:
        assert graph.isolate_branch_failures is True
        assert len(graph.root_event_ids) == 5
        root_messages = [graph.events[rid].call.messages for rid in graph.root_event_ids]
        assert all(msgs == root_messages[0] for msgs in root_messages[1:])
        if _count_event_images(root_messages[0]) >= 1:
            roots_with_images += 1
        root_suffixes = [graph.events[rid].call.session_id_suffix for rid in graph.root_event_ids]
        assert root_suffixes == [f"::attempt:{i}" for i in range(5)]

        for ev in graph.events.values():
            assert ev.call.max_retained_images == 4
            raw_count = _count_event_images(ev.call.messages)
            pruned_count = _count_event_images(apply_image_retention(ev.call.messages, ev.call.max_retained_images))
            assert pruned_count <= 4
            max_raw_images = max(max_raw_images, raw_count)
            max_pruned_images = max(max_pruned_images, pruned_count)

    assert 1 <= roots_with_images < REALIZED_SIM_SESSIONS
    assert max_raw_images > 4
    assert max_pruned_images == 4


# cuda-triton-kernel-rl.yaml emits 8 isolated rollout attempts with true bimodal fast vs slow compile/NCU tool waits.
# Input: profiles/cuda-triton-kernel-rl.yaml over 16 cached sessions.
# Expected: 8 identical root attempts, isolate_branch_failures=True, fast mode <= 3.5s, slow mode >= 8.5s, empty gap, max <= 35s.
def test_cuda_triton_kernel_rl_eight_rollouts_and_bimodal_latency() -> None:
    cfg = read_config(str(SCIENCE_MATH_DIR / "profiles/cuda-triton-kernel-rl.yaml"))
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None
    assert synth_cfg.attempts_per_session == 8
    assert synth_cfg.max_wait_ms == 35000
    assert synth_cfg.max_model_len == 131072
    assert isinstance(synth_cfg.tool_call_latency_sec, str)

    graphs = _build_cached_profile_graphs("profiles/cuda-triton-kernel-rl.yaml")
    first_graph = graphs[0][1]
    assert first_graph.isolate_branch_failures is True
    assert len(first_graph.root_event_ids) == 8
    root_messages = [first_graph.events[rid].call.messages for rid in first_graph.root_event_ids]
    assert all(msgs == root_messages[0] for msgs in root_messages[1:])

    root_suffixes = [first_graph.events[rid].call.session_id_suffix for rid in first_graph.root_event_ids]
    assert root_suffixes == [f"::attempt:{i}" for i in range(8)]

    by_attempt: Dict[str, List[str]] = {}
    for eid, ev in first_graph.events.items():
        suffix = ev.call.session_id_suffix
        assert suffix is not None and suffix.startswith("::attempt:")
        by_attempt.setdefault(suffix, []).append(eid)
        for pred in ev.predecessor_event_ids:
            assert first_graph.events[pred].call.session_id_suffix == suffix
    assert len(by_attempt) == 8

    waits_sec = [ev.wait_ms / 1000.0 for _, g in graphs for ev in g.events.values() if ev.wait_ms > 0]
    assert len(waits_sec) >= 200
    fast_frac = sum(1 for w in waits_sec if w <= 3.5) / len(waits_sec)
    gap_count = sum(1 for w in waits_sec if 3.5 < w < 8.5)
    slow_frac = sum(1 for w in waits_sec if w >= 8.5) / len(waits_sec)
    assert fast_frac >= 0.35, f"expected fast syntax/lint mode >= 35%, got {fast_frac:.3f}"
    assert slow_frac >= 0.25, f"expected slow compile/NCU mode >= 25%, got {slow_frac:.3f}"
    assert gap_count == 0, f"expected clean bimodal gap in (3.5s, 8.5s), got {gap_count} events"
    assert max(waits_sec) <= 35.0


# scientific-robotics-sim.yaml enforces root-only occasional 720p frames, runtime 3-image retention, and sub-agent fan-out.
# Input: profiles/scientific-robotics-sim.yaml over 16 cached sessions.
# Expected: <= 3 retained images/event, 0 images on sub-agents, sub-agent fan-out with ::sa: suffixes, and compaction fires.
def test_scientific_robotics_sim_multimodal_retention_and_fanout() -> None:
    cfg = read_config(str(SCIENCE_MATH_DIR / "profiles/scientific-robotics-sim.yaml"))
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None
    assert synth_cfg.fanout_probability == 0.5
    assert synth_cfg.multimodal is not None
    assert synth_cfg.multimodal.max_retained_images == 3
    assert synth_cfg.multimodal.image_probability == pytest.approx(0.35)
    assert synth_cfg.multimodal.pin_resolution_per_session is True
    assert synth_cfg.multimodal.include_subagents is False

    graphs = _build_cached_profile_graphs("profiles/scientific-robotics-sim.yaml")
    saw_subagent = False
    max_pruned_images = 0

    for _, graph in graphs:
        for eid, ev in graph.events.items():
            assert ev.call.max_retained_images == 3
            pruned_count = _count_event_images(apply_image_retention(ev.call.messages, ev.call.max_retained_images))
            assert pruned_count <= 3
            max_pruned_images = max(max_pruned_images, pruned_count)
            if ":sub" in eid:
                saw_subagent = True
                assert _count_event_images(ev.call.messages) == 0, f"sub-agent {eid} should remain text-only"
                assert ev.call.session_id_suffix is not None and "::sa:" in ev.call.session_id_suffix

    assert saw_subagent, "Expected at least one session in 0..15 to trigger sub-agent fan-out"
    assert max_pruned_images == 3
