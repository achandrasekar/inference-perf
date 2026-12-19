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
"""Unit tests for the Knowledge Work benchmark suite, themes, and catalog configs."""

import json
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Set, Tuple

import numpy as np
import pytest

from inference_perf.apis.image_parts import is_image_part
from inference_perf.config import DataGenType, LoadType, read_config
from inference_perf.config.common import Distribution
from inference_perf.config.datagen.replay import AgentTrajectoryFormat, SystemHeadScope
from inference_perf.config.loadgen import TraceSessionReplayLoadStage
from inference_perf.datagen.replay.replay_graph_types import GraphEvent, ReplayGraph
from inference_perf.datagen.synthetic_agentic.synthetic_agentic_datagen import (
    _accumulated_wire_tokens,
    _image_dimensions_from_part,
    _render_compaction_summary,
    _render_theme_template,
    _tool_definitions,
    build_graph_for_session,
    child_rng,
    session_seed,
)
from inference_perf.datagen.synthetic_agentic.synthetic_themes import Theme, load_theme
from inference_perf.utils.custom_tokenizer import CustomTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
CATALOG_DIR = REPO_ROOT / "workload-catalog" / "knowledge-work"

TEXT_MODEL_NAME = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
MULTIMODAL_MODEL_NAME = "Qwen/Qwen2.5-VL-72B-Instruct"

TEXT_YAML_PATHS = (
    "inference-perf.yaml",
    "profiles/automationbench.yaml",
    "profiles/tau3.yaml",
    "profiles/tau-replay.yaml",
)

MULTIMODAL_YAML_PATHS = (
    "profiles/agents-last-exam.yaml",
    "profiles/enterprise-office.yaml",
)

SYNTHETIC_AGENTIC_YAML_PATHS = (
    "inference-perf.yaml",
    "profiles/automationbench.yaml",
    "profiles/agents-last-exam.yaml",
    "profiles/tau3.yaml",
    "profiles/enterprise-office.yaml",
)

ALL_KNOWLEDGE_WORK_YAML_PATHS = (
    *SYNTHETIC_AGENTIC_YAML_PATHS,
    "profiles/tau-replay.yaml",
)


class _FakeCustomTokenizer(CustomTokenizer):
    """Minimal whitespace CustomTokenizer subclass avoiding HuggingFace Hub access."""

    # Initialize the offline tokenizer stub without downloading tokenizer files.
    # Input: none. Expected: ready-to-use stub instance.
    def __init__(self) -> None:
        pass

    # Count tokens by whitespace splitting so graph construction stays offline and fast.
    # Input: text string and optional add_special_tokens flag. Expected: integer word count.
    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())

    # Count tokens without truncation for compaction and realized-shape checks.
    # Input: text string and optional add_special_tokens flag. Expected: integer word count.
    def count_tokens_unbounded(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())


# Create an offline whitespace CustomTokenizer for deterministic graph tests.
# Input: none. Expected: CustomTokenizer-compatible instance.
def _fake_tokenizer() -> CustomTokenizer:
    return _FakeCustomTokenizer()


# Collect all image_url data URLs present across a sequence of messages.
# Input: sequence of message mappings. Expected: list of URL strings.
def _collect_image_urls(messages: Sequence[Mapping[str, object]]) -> List[str]:
    urls: List[str] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            image_obj = part.get("image_url")
            if isinstance(image_obj, dict) and isinstance(image_obj.get("url"), str):
                urls.append(image_obj["url"])
    return urls


# Collect distinct (width, height) dimensions across all image_url parts in a message list.
# Input: sequence of message mappings. Expected: set of (width, height) tuples.
def _collect_image_resolutions(messages: Sequence[Mapping[str, object]]) -> Set[Tuple[int, int]]:
    dims: Set[Tuple[int, int]] = set()
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, Mapping) and is_image_part(part):
                dims.add(_image_dimensions_from_part(part))
    return dims


# Check whether a GraphEvent is a compacted reset event emitted after context compaction.
# Input: GraphEvent. Expected: True when event has predecessors, empty input_segments, and compaction summary text.
def _is_compacted_event(ev: GraphEvent) -> bool:
    if not ev.predecessor_event_ids or ev.call.input_segments:
        return False
    for msg in ev.call.messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str) and "Summary of prior context:" in content:
            return True
        if isinstance(content, list):
            for part in content:
                if (
                    isinstance(part, dict)
                    and part.get("type") == "text"
                    and "Summary of prior context:" in str(part.get("text", ""))
                ):
                    return True
    return False


# Assert cursor-segment alignment on every segmented event in a ReplayGraph.
# Input: ReplayGraph. Expected: sum(seg.message_count) == len(event.call.messages) for every segmented event.
def _assert_segment_alignment(graph: ReplayGraph) -> None:
    for eid, ev in graph.events.items():
        if ev.call.input_segments:
            seg_total = sum(seg.message_count for seg in ev.call.input_segments)
            assert seg_total == len(ev.call.messages), f"{eid}: seg_total={seg_total} != msgs={len(ev.call.messages)}"


# Load both Knowledge Work synthetic themes and verify schema completeness, distinct tools, and brace-free rendering.
# Input: theme name, expected distinct tool count, and set of JSON-formatted result keys across seeds 0..2.
# Expected: Theme loads cleanly with exact unique tool count, every tool renders cleanly, and JSON templates parse.
@pytest.mark.parametrize(
    ("theme_name", "expected_tool_count", "json_result_keys"),
    [
        (
            "saas_workflow_automation",
            48,
            {
                "crm_get_account",
                "erp_get_invoices",
                "erp_get_vendor_ledger",
                "hr_get_employee_profile",
                "policy_evaluate_rule",
                "billing_get_subscription",
                "billing_calculate_proration",
                "okta_get_user_groups",
                "docusign_get_envelope_status",
                "servicenow_get_change_request",
                "drive_get_file_permissions",
                "snowflake_query_usage_metrics",
                "snowflake_get_account_spend_summary",
            },
        ),
        (
            "enterprise_knowledge_work",
            32,
            {
                "account_get_profile",
                "account_check_entitlements",
                "compliance_check_clause",
                "compliance_check_retention_rule",
            },
        ),
    ],
)
def test_knowledge_work_themes_load_and_render_cleanly(
    theme_name: str, expected_tool_count: int, json_result_keys: Set[str]
) -> None:
    theme = load_theme(theme_name)
    assert isinstance(theme, Theme)
    assert theme.name == theme_name
    assert theme.system_prompt
    assert theme.verbs and theme.entities and theme.tool_names
    assert len(theme.tool_names) == expected_tool_count
    assert len(set(theme.tool_names)) == expected_tool_count
    assert theme.intro_doc_templates and theme.filler_templates and theme.payload_templates
    assert theme.compaction_summary_template

    for tool_name in theme.tool_names:
        assert tool_name in theme.tool_descriptions, f"missing description for {tool_name}"
        assert tool_name in theme.tool_parameters, f"missing parameters for {tool_name}"
        assert tool_name in theme.result_templates, f"missing result template for {tool_name}"

    tool_defs = _tool_definitions(theme, len(theme.tool_names))
    assert [td["name"] for td in tool_defs] == theme.tool_names
    for seed_idx in range(3):
        seed = session_seed(42, seed_idx)
        for i, (key, tpl) in enumerate(theme.result_templates.items()):
            rendered = _render_theme_template(theme, tpl, seed, (0, i))
            if key in json_result_keys:
                parsed = json.loads(rendered)
                assert isinstance(parsed, dict)
            else:
                assert "{" not in rendered and "}" not in rendered, f"{theme_name} result[{key}] brace leak: {rendered!r}"
        for i, tpl in enumerate(theme.intro_doc_templates):
            rendered = _render_theme_template(theme, tpl, seed, (1, i))
            assert "{" not in rendered and "}" not in rendered, f"{theme_name} intro[{i}] brace leak: {rendered!r}"
        for i, tpl in enumerate(theme.filler_templates):
            rendered = _render_theme_template(theme, tpl, seed, (2, i))
            assert "{" not in rendered and "}" not in rendered, f"{theme_name} filler[{i}] brace leak: {rendered!r}"
        for i, tpl in enumerate(theme.payload_templates):
            rendered = _render_theme_template(theme, tpl, seed, (3, i))
            assert "{" not in rendered and "}" not in rendered, f"{theme_name} payload[{i}] brace leak: {rendered!r}"
        recap = _render_compaction_summary(theme, tool_defs, np.random.default_rng(seed))
        assert recap and "{" not in recap and "}" not in recap


# Validate workload-catalog/knowledge-work/config.json structure, distribution bounds, and SLO metadata.
# Input: config.json file on disk. Expected: all standard catalog keys, valid distribution ranges, and SLO targets present.
def test_knowledge_work_config_json_schema_and_slos() -> None:
    raw = json.loads((CATALOG_DIR / "config.json").read_text(encoding="utf-8"))
    assert isinstance(raw, dict)

    dist_keys = (
        "input_sequence_length",
        "output_sequence_length",
        "number_of_turns",
        "time_between_turns",
        "system_prompt",
        "input_sequence_length_per_turn",
    )
    for key in dist_keys:
        entry = raw.get(key)
        assert isinstance(entry, dict), f"missing distribution dict {key}"
        for field in ("min", "max", "mean", "standard_deviation", "distribution_type"):
            assert field in entry, f"{key} missing {field}"
        min_v = entry["min"]
        mean_v = entry["mean"]
        max_v = entry["max"]
        assert isinstance(min_v, (int, float)) and isinstance(mean_v, (int, float)) and isinstance(max_v, (int, float))
        assert min_v <= mean_v <= max_v, f"{key} invalid bounds: {min_v} <= {mean_v} <= {max_v}"

    assert raw.get("multi_turn") is True
    metadata = raw.get("metadata")
    assert isinstance(metadata, dict)
    optimizations = metadata.get("suitable_optimizations")
    assert isinstance(optimizations, list) and len(optimizations) >= 2
    assert all(isinstance(opt, str) and opt for opt in optimizations)
    ratio = metadata.get("prefill_decode_ratio")
    assert isinstance(ratio, (int, float)) and ratio > 0

    slos = metadata.get("slos")
    assert isinstance(slos, dict)
    assert isinstance(slos.get("ttft_p95_ms"), (int, float)) and slos["ttft_p95_ms"] > 0
    assert isinstance(slos.get("ttft_p95_ms_justification"), str) and slos["ttft_p95_ms_justification"]
    assert isinstance(slos.get("itl_p99_ms"), (int, float)) and slos["itl_p99_ms"] > 0
    assert isinstance(slos.get("itl_p99_ms_justification"), str) and slos["itl_p99_ms_justification"]


# Verify every YAML config under workload-catalog/knowledge-work/ validates with standardized models, concurrency, and stages.
# Input: all *.yaml files under workload-catalog/knowledge-work/.
# Expected: exact set of 6 YAML files with context-safe default models, explicit tokenizer/report, worker_max_concurrency=512, and steady-state stages.
def test_all_knowledge_work_yamls_validate() -> None:
    discovered = sorted(str(p.relative_to(CATALOG_DIR)) for p in CATALOG_DIR.rglob("*.yaml"))
    assert discovered == sorted(ALL_KNOWLEDGE_WORK_YAML_PATHS)

    for rel_path in discovered:
        cfg = read_config(str(CATALOG_DIR / rel_path))
        assert cfg.load.type == LoadType.TRACE_SESSION_REPLAY
        assert cfg.load.worker_max_concurrency == 512
        assert cfg.api.session_token_header_key == "x-session-token"
        assert cfg.server is not None
        assert cfg.tokenizer is not None
        expected_model = MULTIMODAL_MODEL_NAME if rel_path in MULTIMODAL_YAML_PATHS else TEXT_MODEL_NAME
        assert cfg.server.model_name == expected_model
        assert cfg.tokenizer.pretrained_model_name_or_path == expected_model
        assert cfg.report.request_lifecycle.summary is True
        assert cfg.report.request_lifecycle.per_stage is True
        assert cfg.report.session_lifecycle.summary is True
        assert cfg.report.session_lifecycle.per_stage is True
        assert cfg.load.stages
        for stage in cfg.load.stages:
            assert isinstance(stage, TraceSessionReplayLoadStage)
            assert stage.num_sessions is not None
            assert stage.num_sessions >= 4 * stage.concurrent_sessions
            assert stage.max_stage_duration is not None and stage.max_stage_duration > 0


# Every synthetic_agentic YAML builds a deterministic ReplayGraph with exact segment alignment.
# Input: each synthetic_agentic YAML path under workload-catalog/knowledge-work/.
# Expected: identical ReplayGraph across repeated builds, non-empty events, and valid input_segments cursor sums.
@pytest.mark.parametrize("rel_path", SYNTHETIC_AGENTIC_YAML_PATHS)
def test_synthetic_agentic_yamls_build_deterministic_graphs(rel_path: str) -> None:
    cfg = read_config(str(CATALOG_DIR / rel_path))
    assert cfg.data.type == DataGenType.SyntheticAgentic
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None
    assert synth_cfg.system_head_scope == SystemHeadScope.THEME

    first_theme_name = next(iter(synth_cfg.theme_mix))
    theme = load_theme(first_theme_name)
    tok = _fake_tokenizer()

    graph_a = build_graph_for_session(synth_cfg, theme, tok, session_index=0)
    graph_b = build_graph_for_session(synth_cfg, theme, tok, session_index=0)

    assert graph_a.events
    assert graph_a.root_event_ids
    _assert_segment_alignment(graph_a)

    assert list(graph_a.events.keys()) == list(graph_b.events.keys())
    for eid in graph_a.events:
        assert graph_a.events[eid].call.messages == graph_b.events[eid].call.messages


# tau3.yaml produces 4 parallel root attempts sharing identical root prefixes, realistic contact-center turns, and compaction.
# Input: workload-catalog/knowledge-work/profiles/tau3.yaml, session_index=0.
# Expected: 4 root_event_ids with identical messages, suffixes ::attempt:0..3, branch failure isolation, and 48k->14k compaction.
def test_tau3_profile_parallel_attempts_share_identical_root_prefix() -> None:
    cfg = read_config(str(CATALOG_DIR / "profiles" / "tau3.yaml"))
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None
    assert synth_cfg.attempts_per_session == 4
    assert synth_cfg.system_head_scope == SystemHeadScope.THEME
    assert isinstance(synth_cfg.input_tokens_per_turn, Distribution)
    assert synth_cfg.input_tokens_per_turn.mean == 60
    assert synth_cfg.input_tokens_per_turn.max == 300
    assert isinstance(synth_cfg.tool_result_tokens, Distribution)
    assert synth_cfg.tool_result_tokens.mean == 1100
    assert synth_cfg.tool_result_tokens.max == 3500
    assert synth_cfg.context_compaction is not None
    assert isinstance(synth_cfg.context_compaction.trigger_tokens, Distribution)
    assert isinstance(synth_cfg.context_compaction.target_tokens, Distribution)
    assert synth_cfg.context_compaction.trigger_tokens.mean == 48000
    assert synth_cfg.context_compaction.target_tokens.mean == 14000

    theme = load_theme("enterprise_knowledge_work")
    graph = build_graph_for_session(synth_cfg, theme, _fake_tokenizer(), session_index=0)
    _assert_segment_alignment(graph)
    assert graph.isolate_branch_failures is True

    assert len(graph.root_event_ids) == 4
    root_msgs = [graph.events[rid].call.messages for rid in graph.root_event_ids]
    assert all(msgs == root_msgs[0] for msgs in root_msgs[1:])

    suffixes = [graph.events[rid].call.session_id_suffix for rid in graph.root_event_ids]
    assert suffixes == ["::attempt:0", "::attempt:1", "::attempt:2", "::attempt:3"]

    by_attempt: Dict[str, List[str]] = {}
    for eid, ev in graph.events.items():
        suffix = ev.call.session_id_suffix
        assert suffix is not None and suffix.startswith("::attempt:")
        by_attempt.setdefault(suffix, []).append(eid)
        for pred in ev.predecessor_event_ids:
            assert graph.events[pred].call.session_id_suffix == suffix
    assert len(by_attempt) == 4


# agents-last-exam.yaml emits occasional 720p PNG screenshots with runtime max_retained_images=4 and 64k->18k compaction.
# Input: workload-catalog/knowledge-work/profiles/agents-last-exam.yaml, session_index=0.
# Expected: num_sessions=122, fanout=0.35, compaction 64k->18k, image_probability=0.35, pinned resolution, and runtime cap=4.
def test_agents_last_exam_profile_emits_multimodal_screenshots() -> None:
    cfg = read_config(str(CATALOG_DIR / "profiles" / "agents-last-exam.yaml"))
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None
    assert synth_cfg.num_sessions == 122
    assert synth_cfg.fanout_probability == 0.35
    assert synth_cfg.max_model_len is None
    assert synth_cfg.context_compaction is not None
    assert isinstance(synth_cfg.context_compaction.trigger_tokens, Distribution)
    assert isinstance(synth_cfg.context_compaction.target_tokens, Distribution)
    assert synth_cfg.context_compaction.trigger_tokens.mean == 64000
    assert synth_cfg.context_compaction.target_tokens.mean == 18000
    assert synth_cfg.multimodal is not None
    assert synth_cfg.multimodal.max_retained_images == 4
    assert synth_cfg.multimodal.image_probability == 0.35
    assert synth_cfg.multimodal.pin_resolution_per_session is True

    theme = load_theme("enterprise_knowledge_work")
    graph = build_graph_for_session(synth_cfg, theme, _fake_tokenizer(), session_index=0)
    _assert_segment_alignment(graph)

    found_png_urls: List[str] = []
    for ev in graph.events.values():
        assert ev.call.max_retained_images == 4
        found_png_urls.extend(_collect_image_urls(ev.call.messages))

    assert found_png_urls
    assert all(url.startswith("data:image/png;base64,") for url in found_png_urls)


# Verify profile-specific contracts for automationbench.yaml, enterprise-office.yaml, and tau-replay.yaml.
# Input: profiles/automationbench.yaml, profiles/enterprise-office.yaml, profiles/tau-replay.yaml.
# Expected: 48 unique tools and sub-second wait expr for automationbench, runtime cap=5 and prob=0.5 for office, openai_messages+4 attempts for tau-replay.
def test_automationbench_office_and_tau_replay_profile_contracts() -> None:
    auto_cfg = read_config(str(CATALOG_DIR / "profiles" / "automationbench.yaml"))
    assert auto_cfg.data.synthetic_agentic is not None
    assert isinstance(auto_cfg.data.synthetic_agentic.tool_call_latency_sec, str)
    auto_theme = load_theme("saas_workflow_automation")
    auto_graph = build_graph_for_session(auto_cfg.data.synthetic_agentic, auto_theme, _fake_tokenizer(), session_index=0)
    _assert_segment_alignment(auto_graph)
    first_auto_ev = auto_graph.events[auto_graph.root_event_ids[0]]
    assert first_auto_ev.call.tool_definitions is not None
    assert len(first_auto_ev.call.tool_definitions) == 48
    assert [td["name"] for td in first_auto_ev.call.tool_definitions] == auto_theme.tool_names

    office_cfg = read_config(str(CATALOG_DIR / "profiles" / "enterprise-office.yaml"))
    assert office_cfg.data.synthetic_agentic is not None
    assert office_cfg.data.synthetic_agentic.multimodal is not None
    assert office_cfg.data.synthetic_agentic.multimodal.max_retained_images == 5
    assert office_cfg.data.synthetic_agentic.multimodal.image_probability == 0.5
    assert office_cfg.data.synthetic_agentic.multimodal.pin_resolution_per_session is True
    office_graph = build_graph_for_session(
        office_cfg.data.synthetic_agentic, load_theme("enterprise_knowledge_work"), _fake_tokenizer(), session_index=0
    )
    _assert_segment_alignment(office_graph)
    office_urls: List[str] = []
    for ev in office_graph.events.values():
        assert ev.call.max_retained_images == 5
        office_urls.extend(_collect_image_urls(ev.call.messages))
    assert office_urls
    assert all(url.startswith("data:image/png;base64,") for url in office_urls)

    replay_cfg = read_config(str(CATALOG_DIR / "profiles" / "tau-replay.yaml"))
    assert replay_cfg.data.type == DataGenType.AgentTrajectoryReplay
    replay = replay_cfg.data.agent_trajectory_replay
    assert replay is not None
    assert replay.format == AgentTrajectoryFormat.OPENAI_MESSAGES
    assert replay.trace_directory == "./traces/tau_trajectories"
    assert replay.attempts_per_session == 4
    assert replay.use_static_model is True
    assert replay.static_model_name == TEXT_MODEL_NAME


# Simulate 16 sessions per synthetic Knowledge Work profile and verify realized context bounds, compaction, caps, and prefix sharing.
# Input: each synthetic_agentic YAML path and its peak prompt ceiling (115k ALE, 96k tau3, 128k others) across sessions 0..15.
# Expected: peak prompt (including visual tokens) <= ceiling, compaction fires where configured, cap hits <= 1/16, identical system head/catalog per theme, and zero suffixed tool duplicates.
@pytest.mark.parametrize(
    ("rel_path", "peak_prompt_ceiling"),
    [
        ("inference-perf.yaml", 128_000),
        ("profiles/automationbench.yaml", 128_000),
        ("profiles/agents-last-exam.yaml", 115_000),
        ("profiles/tau3.yaml", 96_000),
        ("profiles/enterprise-office.yaml", 128_000),
    ],
)
def test_knowledge_work_profiles_realized_shape_regression(rel_path: str, peak_prompt_ceiling: int) -> None:
    cfg = read_config(str(CATALOG_DIR / rel_path))
    synth_cfg = cfg.data.synthetic_agentic
    assert synth_cfg is not None
    assert synth_cfg.system_head_scope == SystemHeadScope.THEME

    tok = _fake_tokenizer()
    themes: Dict[str, Theme] = {name: load_theme(name) for name in synth_cfg.theme_mix}
    weights_dict = synth_cfg.theme_weights()
    theme_names = list(weights_dict.keys())
    probs = np.array([weights_dict[name] for name in theme_names], dtype=np.float64)
    probs = probs / probs.sum()

    n_sessions = 16
    cap_hits = 0
    compacted_sessions = 0
    peak_prompt_tokens = 0
    heads_by_theme: Dict[str, Set[str]] = {}
    catalogs_by_theme: Dict[str, Set[str]] = {}

    for session_idx in range(n_sessions):
        rng_theme = child_rng(session_seed(synth_cfg.seed, session_idx), 999)
        theme = themes[theme_names[int(rng_theme.choice(len(theme_names), p=probs))]]
        graph = build_graph_for_session(synth_cfg, theme, tok, session_index=session_idx)
        _assert_segment_alignment(graph)

        if synth_cfg.attempts_per_session <= 1:
            if len(graph.events) >= synth_cfg.max_events_per_session:
                cap_hits += 1
        else:
            by_attempt: Dict[str, int] = {}
            for ev in graph.events.values():
                suffix = ev.call.session_id_suffix or ""
                attempt_key = suffix.split("::sa:")[0]
                by_attempt[attempt_key] = by_attempt.get(attempt_key, 0) + 1
            if any(cnt >= synth_cfg.max_events_per_session for cnt in by_attempt.values()):
                cap_hits += 1

        root_ev = graph.events[graph.root_event_ids[0]]
        assert root_ev.call.messages and root_ev.call.messages[0].get("role") == "system"
        heads_by_theme.setdefault(theme.name, set()).add(str(root_ev.call.messages[0].get("content") or ""))
        assert root_ev.call.tool_definitions
        catalogs_by_theme.setdefault(theme.name, set()).add(json.dumps(root_ev.call.tool_definitions, sort_keys=True))
        for td in root_ev.call.tool_definitions:
            assert td["name"] in theme.tool_names, f"{rel_path}: unexpected suffixed duplicate tool {td['name']!r}"

        session_compacted = False
        session_resolutions: Set[Tuple[int, int]] = set()
        for ev in graph.events.values():
            wire_tokens = _accumulated_wire_tokens(
                tok,
                ev.call.messages,
                ev.call.tool_definitions or [],
                multimodal_cfg=synth_cfg.multimodal,
            )
            if wire_tokens > peak_prompt_tokens:
                peak_prompt_tokens = wire_tokens
            if _is_compacted_event(ev):
                session_compacted = True
            if synth_cfg.multimodal is not None:
                assert ev.call.max_retained_images == synth_cfg.multimodal.max_retained_images
                session_resolutions.update(_collect_image_resolutions(ev.call.messages))

        if synth_cfg.multimodal is not None:
            assert len(session_resolutions) <= 1, f"{rel_path} session {session_idx} mixed resolutions: {session_resolutions}"
        if session_compacted:
            compacted_sessions += 1

    assert peak_prompt_tokens <= peak_prompt_ceiling, (
        f"{rel_path}: realized peak prompt {peak_prompt_tokens} exceeded ceiling {peak_prompt_ceiling}"
    )
    assert cap_hits <= 1, f"{rel_path}: event cap hit in {cap_hits}/{n_sessions} sessions (expected <= 1/16)"
    if synth_cfg.context_compaction is not None:
        assert compacted_sessions >= 12, f"{rel_path}: compaction fired in only {compacted_sessions}/{n_sessions} sessions"
    for theme_name, heads in heads_by_theme.items():
        assert len(heads) == 1, f"{rel_path}: theme {theme_name!r} had {len(heads)} distinct system heads under scope=theme"
    for theme_name, catalogs in catalogs_by_theme.items():
        assert len(catalogs) == 1, (
            f"{rel_path}: theme {theme_name!r} had {len(catalogs)} distinct tool catalogs under scope=theme"
        )
