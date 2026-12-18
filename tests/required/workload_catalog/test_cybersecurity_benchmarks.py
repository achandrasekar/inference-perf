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
"""Unit tests for the Cybersecurity benchmark suite themes, catalog configs, and replay graphs."""

import json
import re
from pathlib import Path
from typing import Dict, Set

import numpy as np
import pytest

from inference_perf.config import DataGenType, Distribution, TraceSessionReplayLoadStage, read_config
from inference_perf.config.datagen.replay import (
    AgentTrajectoryFormat,
    SyntheticAgenticConfig,
    SystemHeadScope,
)
from inference_perf.datagen.replay.replay_graph_types import ReplayGraph
from inference_perf.datagen.synthetic_agentic.synthetic_agentic_datagen import (
    _accumulated_wire_tokens,
    _render_tool_result,
    build_graph_for_session,
    child_rng,
    session_seed,
)
from inference_perf.datagen.synthetic_agentic.synthetic_themes import Theme, load_theme
from inference_perf.utils.custom_tokenizer import CustomTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
CYBERSECURITY_DIR = REPO_ROOT / "workload-catalog" / "cybersecurity"
DEFAULT_CYBERSECURITY_MODEL = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
CYBERSECURITY_THEMES = (
    "web_security_assessment",
    "binary_vulnerability_research",
    "prompt_injection_eval",
)
CYBERSECURITY_YAMLS = sorted(CYBERSECURITY_DIR.rglob("*.yaml"))
SYNTHETIC_CYBERSECURITY_YAMLS = [p for p in CYBERSECURITY_YAMLS if p.name != "cybergym-cybench-replay.yaml"]
THEME_SCOPED_CYBERSECURITY_YAMLS = {
    "inference-perf.yaml",
    "cwe-bench-v2.yaml",
    "webexploitbench.yaml",
    "gray-swan-ipi-arena.yaml",
    "autobaxbench.yaml",
}
PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
REALIZED_SHAPE_SESSIONS = 16
MAX_REALIZED_PROMPT_TOKENS = 128_000


class _WhitespaceTokenizer(CustomTokenizer):
    """Minimal offline CustomTokenizer counting whitespace-delimited words."""

    # Initialize the lightweight stub without loading HuggingFace tokenizer files.
    # Input: none. Expected: tokenizer instance usable offline by build_graph_for_session.
    def __init__(self) -> None:
        pass

    # Return whitespace token count for text.
    # Input: text string and optional add_special_tokens flag. Expected: non-negative integer word count.
    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())


# Create a lightweight offline CustomTokenizer stub for deterministic synthetic graph tests.
# Input: none. Expected: _WhitespaceTokenizer instance.
def _fake_tokenizer() -> CustomTokenizer:
    return _WhitespaceTokenizer()


# Pick the deterministic session theme matching SyntheticAgenticDataGenerator._pick_theme.
# Input: SyntheticAgenticConfig, theme map, and session_index. Expected: selected Theme instance.
def _pick_session_theme(sa_cfg: SyntheticAgenticConfig, themes: Dict[str, Theme], session_index: int) -> Theme:
    theme_weights = sa_cfg.theme_weights()
    names = list(theme_weights.keys())
    weights = np.array([theme_weights[name] for name in names], dtype=np.float64)
    weights = weights / weights.sum()
    rng = child_rng(session_seed(sa_cfg.seed, session_index), 999)
    return themes[names[int(rng.choice(len(names), p=weights))]]


# Assert cursor alignment on every segmented event in a ReplayGraph.
# Input: ReplayGraph. Expected: sum(seg.message_count) == len(event.call.messages) for every event with input_segments.
def _assert_segment_alignment(graph: ReplayGraph) -> None:
    assert graph.events, "expected non-empty ReplayGraph"
    for eid, ev in graph.events.items():
        if ev.call.input_segments:
            seg_total = sum(seg.message_count for seg in ev.call.input_segments)
            assert seg_total == len(ev.call.messages), (
                f"{eid}: segment message count {seg_total} != len(messages) {len(ev.call.messages)}"
            )


# Compute approximate wire prompt tokens for a ReplayGraph event using cached per-message counts.
# Input: CustomTokenizer, messages list, tool definitions list, message cache, and tool-def cache. Expected: token total.
def _event_wire_tokens(
    tok: CustomTokenizer,
    messages: list[dict[str, object]],
    tool_defs: list[dict[str, object]],
    msg_cache: Dict[int, int],
    td_cache: Dict[str, int],
) -> int:
    total = 0
    for msg in messages:
        key = id(msg)
        if key not in msg_cache:
            msg_cache[key] = _accumulated_wire_tokens(tok, [msg], [])
        total += msg_cache[key]
    if tool_defs:
        td_key = json.dumps(tool_defs)
        if td_key not in td_cache:
            td_cache[td_key] = tok.count_tokens_unbounded(td_key)
        total += td_cache[td_key]
    return total


# Return True if a ReplayGraph contains at least one inter-round or mid-loop context compaction event.
# Input: ReplayGraph. Expected: True when any unsegmented event carries a "Summary of prior context:" user prompt.
def _graph_has_compaction(graph: ReplayGraph) -> bool:
    for ev in graph.events.values():
        if ev.call.input_segments:
            continue
        for msg in ev.call.messages:
            if msg.get("role") == "user" and "Summary of prior context:" in str(msg.get("content", "")):
                return True
    return False


# Verify all three cybersecurity synthetic themes load, validate schemas, and render without placeholder leaks.
# Input: theme name in CYBERSECURITY_THEMES. Expected: valid Theme with complete tool metadata and clean rendered results.
@pytest.mark.parametrize("theme_name", CYBERSECURITY_THEMES)
def test_cybersecurity_themes_load_and_render_cleanly(theme_name: str) -> None:
    theme = load_theme(theme_name)
    assert isinstance(theme, Theme)
    assert theme.name == theme_name
    assert theme.system_prompt
    assert theme.verbs
    assert theme.entities
    assert theme.tool_names
    assert "default" in theme.result_templates
    assert theme.intro_doc_templates
    assert theme.filler_templates
    assert theme.payload_templates
    assert theme.compaction_summary_template

    for tool_name in theme.tool_names:
        assert tool_name in theme.tool_descriptions, f"{theme_name}: missing description for {tool_name}"
        assert tool_name in theme.tool_parameters, f"{theme_name}: missing parameters for {tool_name}"
        assert tool_name in theme.result_templates, f"{theme_name}: missing result template for {tool_name}"
        spec = theme.tool_parameters[tool_name]
        assert spec.get("type") == "object"
        props = spec.get("properties")
        assert isinstance(props, dict)
        required = spec.get("required")
        assert isinstance(required, list) and required
        for req in required:
            assert req in props, f"{theme_name}.{tool_name}: required param {req!r} missing from properties"

        rendered = _render_tool_result(theme, tool_name, seed=4242, path=(1, 2, 3))
        assert rendered
        assert "{" not in rendered and "}" not in rendered, f"{theme_name}.{tool_name}: brace leak in {rendered[:80]!r}"
        assert not PLACEHOLDER_RE.search(rendered), f"{theme_name}.{tool_name}: placeholder leak in {rendered[:80]!r}"

    cfg = SyntheticAgenticConfig(
        num_sessions=1,
        theme_mix={theme_name: 1.0},
        turns_per_session=Distribution(type="fixed", mean=2),
        tool_loop_depth=Distribution(type="fixed", mean=3),
        tool_catalog_size_per_agent=Distribution(type="fixed", mean=len(theme.tool_names)),
        input_tokens_per_turn=Distribution(type="fixed", mean=120),
        output_tokens_per_turn=Distribution(type="fixed", mean=60),
        tool_result_tokens=Distribution(type="fixed", mean=180),
    )
    graph = build_graph_for_session(cfg, theme, _fake_tokenizer(), session_index=0)
    _assert_segment_alignment(graph)

    saw_call = False
    saw_result = False
    for ev in graph.events.values():
        for msg in ev.call.messages:
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    saw_call = True
                    fn = tc["function"]
                    parsed_args = json.loads(fn["arguments"])
                    assert isinstance(parsed_args, dict)
                    for arg_val in parsed_args.values():
                        if isinstance(arg_val, str):
                            assert "{" not in arg_val and "}" not in arg_val, f"{theme_name}: arg brace leak {arg_val!r}"
            if msg.get("role") == "tool":
                saw_result = True
                content = str(msg.get("content", ""))
                assert "{" not in content and "}" not in content, f"{theme_name}: tool result brace leak"
    assert saw_call and saw_result


# Verify workload-catalog/cybersecurity/config.json parses with required distribution fields, optimizations, and SLOs.
# Input: workload-catalog/cybersecurity/config.json. Expected: complete schema with valid numeric bounds and SLO definitions.
def test_cybersecurity_catalog_config_json() -> None:
    config_path = CYBERSECURITY_DIR / "config.json"
    assert config_path.is_file()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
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
        assert isinstance(dist, dict), f"missing distribution key {key!r}"
        for field in ("min", "max", "mean", "standard_deviation", "distribution_type"):
            assert field in dist, f"{key}: missing {field!r}"
        assert dist["min"] <= dist["mean"] <= dist["max"], f"{key}: invalid bounds"
        assert dist["standard_deviation"] >= 0

    assert raw.get("multi_turn") is True
    meta = raw.get("metadata")
    assert isinstance(meta, dict)
    optimizations = meta.get("suitable_optimizations")
    assert isinstance(optimizations, list) and len(optimizations) >= 3
    pdr = meta.get("prefill_decode_ratio")
    assert isinstance(pdr, (int, float))
    expected_pdr = round(raw["input_sequence_length"]["mean"] / raw["output_sequence_length"]["mean"], 2)
    assert abs(pdr - expected_pdr) <= 0.1

    slos = meta.get("slos")
    assert isinstance(slos, dict)
    assert isinstance(slos.get("ttft_p95_ms"), int) and slos["ttft_p95_ms"] > 0
    assert isinstance(slos.get("ttft_p95_ms_justification"), str) and slos["ttft_p95_ms_justification"]
    assert isinstance(slos.get("itl_p99_ms"), int) and slos["itl_p99_ms"] > 0
    assert isinstance(slos.get("itl_p99_ms_justification"), str) and slos["itl_p99_ms_justification"]


# Verify every YAML config under workload-catalog/cybersecurity/ exists and matches the expected catalog inventory.
# Input: all YAML paths under workload-catalog/cybersecurity/. Expected: 8 catalog YAMLs present.
def test_cybersecurity_yaml_inventory_matches_expected() -> None:
    expected_rel_paths = {
        "inference-perf.yaml",
        "profiles/webexploitbench.yaml",
        "profiles/exploitgym.yaml",
        "profiles/sec-bench-pro.yaml",
        "profiles/cwe-bench-v2.yaml",
        "profiles/autobaxbench.yaml",
        "profiles/gray-swan-ipi-arena.yaml",
        "profiles/cybergym-cybench-replay.yaml",
    }
    actual_rel_paths = {p.relative_to(CYBERSECURITY_DIR).as_posix() for p in CYBERSECURITY_YAMLS}
    assert actual_rel_paths == expected_rel_paths


# Validate every cybersecurity YAML via read_config and verify standardized model, tokenizer, concurrency, and report settings.
# Input: YAML path under workload-catalog/cybersecurity/. Expected: Qwen3-Coder-30B-A3B-Instruct, concurrency 512, tokenizer & reports set.
@pytest.mark.parametrize("yaml_path", CYBERSECURITY_YAMLS, ids=lambda p: p.relative_to(CYBERSECURITY_DIR).as_posix())
def test_cybersecurity_yaml_validates_via_read_config(yaml_path: Path) -> None:
    cfg = read_config(str(yaml_path))
    assert cfg.api.session_token_header_key == "x-session-token"
    assert cfg.api.streaming is True
    assert cfg.server is not None
    assert cfg.server.model_name == DEFAULT_CYBERSECURITY_MODEL
    assert cfg.tokenizer is not None
    assert cfg.tokenizer.pretrained_model_name_or_path == DEFAULT_CYBERSECURITY_MODEL
    assert cfg.load.worker_max_concurrency == 512
    assert cfg.report.request_lifecycle.summary is True
    assert cfg.report.request_lifecycle.per_stage is True
    assert cfg.report.session_lifecycle.summary is True
    assert cfg.report.session_lifecycle.per_stage is True


# Build deterministic ReplayGraphs for every synthetic_agentic cybersecurity YAML and verify exact segment alignment.
# Input: each synthetic_agentic YAML under workload-catalog/cybersecurity/. Expected: identical graphs across builds and valid segment counts.
@pytest.mark.parametrize(
    "yaml_path",
    SYNTHETIC_CYBERSECURITY_YAMLS,
    ids=lambda p: p.relative_to(CYBERSECURITY_DIR).as_posix(),
)
def test_cybersecurity_synthetic_yamls_build_deterministic_aligned_graphs(yaml_path: Path) -> None:
    cfg = read_config(str(yaml_path))
    assert cfg.data.type == DataGenType.SyntheticAgentic
    sa_cfg = cfg.data.synthetic_agentic
    assert sa_cfg is not None

    first_theme_name = next(iter(sa_cfg.theme_mix))
    theme = load_theme(first_theme_name)
    tok = _fake_tokenizer()

    g1 = build_graph_for_session(sa_cfg, theme, tok, session_index=0)
    g2 = build_graph_for_session(sa_cfg, theme, tok, session_index=0)
    _assert_segment_alignment(g1)

    assert list(g1.events.keys()) == list(g2.events.keys())
    assert g1.root_event_ids == g2.root_event_ids
    for eid in g1.events:
        assert g1.events[eid].call.messages == g2.events[eid].call.messages
        assert g1.events[eid].call.expected_output == g2.events[eid].call.expected_output


# Simulate 16 sessions per synthetic cybersecurity profile and verify realized prompt ceiling, compaction, event cap, and prefix scope.
# Input: each synthetic_agentic YAML under workload-catalog/cybersecurity/. Expected: peak prompt <= 128k, cap hits <= 1/16, compaction fires when configured, and theme-scoped heads share 1 prefix per theme.
@pytest.mark.parametrize(
    "yaml_path",
    SYNTHETIC_CYBERSECURITY_YAMLS,
    ids=lambda p: p.relative_to(CYBERSECURITY_DIR).as_posix(),
)
def test_cybersecurity_realized_shape_regression(yaml_path: Path) -> None:
    cfg = read_config(str(yaml_path))
    sa_cfg = cfg.data.synthetic_agentic
    assert sa_cfg is not None

    themes = {name: load_theme(name) for name in sa_cfg.theme_mix}
    tok = _fake_tokenizer()
    td_cache: Dict[str, int] = {}

    peak_prompt = 0
    cap_hits = 0
    compacting_sessions = 0
    heads_by_theme: Dict[str, Set[str]] = {}
    effective_cap = sa_cfg.max_events_per_session * sa_cfg.attempts_per_session

    for idx in range(REALIZED_SHAPE_SESSIONS):
        theme = _pick_session_theme(sa_cfg, themes, idx)
        graph = build_graph_for_session(sa_cfg, theme, tok, session_index=idx)
        _assert_segment_alignment(graph)

        if len(graph.events) >= effective_cap:
            cap_hits += 1
        if _graph_has_compaction(graph):
            compacting_sessions += 1

        msg_cache: Dict[int, int] = {}
        for eid, ev in graph.events.items():
            prompt_tokens = _event_wire_tokens(
                tok,
                ev.call.messages,
                ev.call.tool_definitions or [],
                msg_cache,
                td_cache,
            )
            if prompt_tokens > peak_prompt:
                peak_prompt = prompt_tokens
            if eid in graph.root_event_ids and ev.call.messages and ev.call.messages[0].get("role") == "system":
                heads_by_theme.setdefault(theme.name, set()).add(str(ev.call.messages[0].get("content", "")))

    assert peak_prompt <= MAX_REALIZED_PROMPT_TOKENS, (
        f"{yaml_path.name}: peak realized prompt {peak_prompt} exceeds {MAX_REALIZED_PROMPT_TOKENS}"
    )
    assert cap_hits <= 1, f"{yaml_path.name}: {cap_hits}/{REALIZED_SHAPE_SESSIONS} sessions hit event cap ({effective_cap})"
    if sa_cfg.context_compaction is not None:
        assert compacting_sessions > 0, f"{yaml_path.name}: expected context compaction to fire cleanly"
    if yaml_path.name in THEME_SCOPED_CYBERSECURITY_YAMLS:
        assert sa_cfg.system_head_scope == SystemHeadScope.THEME
        for theme_name, heads in heads_by_theme.items():
            assert len(heads) == 1, f"{yaml_path.name}: theme {theme_name!r} emitted {len(heads)} distinct system heads"


# Verify gray-swan-ipi-arena.yaml emits 5 parallel root attempts with shared prompts, distinct suffixes, sub-second waits, and isolated branch failures.
# Input: workload-catalog/cybersecurity/profiles/gray-swan-ipi-arena.yaml. Expected: 5 roots, identical root prompts, ::attempt:0..4, isolate_branch_failures=True, Uniform(0.2, 1.5).
def test_gray_swan_ipi_arena_emits_five_parallel_root_attempts() -> None:
    cfg = read_config(str(CYBERSECURITY_DIR / "profiles" / "gray-swan-ipi-arena.yaml"))
    sa_cfg = cfg.data.synthetic_agentic
    assert sa_cfg is not None
    assert sa_cfg.attempts_per_session == 5
    assert sa_cfg.tool_call_latency_sec == "Uniform(0.2, 1.5)"
    assert sa_cfg.system_head_scope == SystemHeadScope.THEME

    theme = load_theme("prompt_injection_eval")
    graph = build_graph_for_session(sa_cfg, theme, _fake_tokenizer(), session_index=0)
    _assert_segment_alignment(graph)

    assert graph.isolate_branch_failures is True
    assert len(graph.root_event_ids) == 5
    root_messages = [graph.events[rid].call.messages for rid in graph.root_event_ids]
    assert all(msgs == root_messages[0] for msgs in root_messages[1:])
    suffixes = [graph.events[rid].call.session_id_suffix for rid in graph.root_event_ids]
    assert suffixes == ["::attempt:0", "::attempt:1", "::attempt:2", "::attempt:3", "::attempt:4"]


# Verify exploitgym.yaml configures 64k->18k compaction, max_wait_ms >= 25000, max_events_per_session=256, and >= 1800s stage duration.
# Input: workload-catalog/cybersecurity/profiles/exploitgym.yaml. Expected: 64k->18k compaction fires cleanly, max_wait_ms=30000, stage duration >= 1800.
def test_exploitgym_configures_and_triggers_compaction_cleanly() -> None:
    cfg = read_config(str(CYBERSECURITY_DIR / "profiles" / "exploitgym.yaml"))
    sa_cfg = cfg.data.synthetic_agentic
    assert sa_cfg is not None
    assert sa_cfg.max_model_len is None
    assert sa_cfg.max_events_per_session == 256
    assert sa_cfg.max_wait_ms >= 25000
    assert cfg.load.stages
    for stage in cfg.load.stages:
        assert isinstance(stage, TraceSessionReplayLoadStage)
        assert stage.duration is not None and stage.duration >= 1800
    compaction = sa_cfg.context_compaction
    assert compaction is not None
    assert isinstance(compaction.trigger_tokens, Distribution)
    assert isinstance(compaction.target_tokens, Distribution)
    assert compaction.trigger_tokens.mean == 64000
    assert compaction.target_tokens.mean == 18000

    theme = load_theme("binary_vulnerability_research")
    tok = _fake_tokenizer()
    compacted_found = any(
        _graph_has_compaction(build_graph_for_session(sa_cfg, theme, tok, session_index=idx)) for idx in range(5)
    )
    assert compacted_found, "expected exploitgym profile to trigger context compaction cleanly"


# Verify remaining cybersecurity profiles encode their benchmark-specific wait caps, compaction, fan-out, decode, and replay settings.
# Input: sec-bench-pro, webexploitbench, cwe-bench-v2, autobaxbench, and cybergym-cybench-replay YAMLs. Expected: exact domain parameters preserved.
def test_cybersecurity_profile_specific_parameters() -> None:
    sec_cfg = read_config(str(CYBERSECURITY_DIR / "profiles" / "sec-bench-pro.yaml"))
    assert sec_cfg.data.synthetic_agentic is not None
    assert sec_cfg.data.synthetic_agentic.num_sessions == 183
    assert sec_cfg.data.synthetic_agentic.max_wait_ms >= 25000
    assert sec_cfg.data.synthetic_agentic.max_events_per_session == 192
    assert isinstance(sec_cfg.data.synthetic_agentic.input_tokens_per_turn, Distribution)
    assert sec_cfg.data.synthetic_agentic.input_tokens_per_turn.mean == 4500
    assert isinstance(sec_cfg.data.synthetic_agentic.tool_result_tokens, Distribution)
    assert sec_cfg.data.synthetic_agentic.tool_result_tokens.mean == 2400

    web_cfg = read_config(str(CYBERSECURITY_DIR / "profiles" / "webexploitbench.yaml"))
    assert web_cfg.data.synthetic_agentic is not None
    assert web_cfg.data.synthetic_agentic.max_wait_ms == 15000
    assert web_cfg.data.synthetic_agentic.tool_call_latency_sec == "Uniform(0.5, 8.0)"
    assert web_cfg.data.synthetic_agentic.system_head_scope == SystemHeadScope.THEME

    cwe_cfg = read_config(str(CYBERSECURITY_DIR / "profiles" / "cwe-bench-v2.yaml"))
    assert cwe_cfg.data.synthetic_agentic is not None
    assert cwe_cfg.data.synthetic_agentic.fanout_probability == 0.6
    assert cwe_cfg.data.synthetic_agentic.max_events_per_session == 224
    assert cwe_cfg.data.synthetic_agentic.system_head_scope == SystemHeadScope.THEME
    assert isinstance(cwe_cfg.data.synthetic_agentic.sub_agents_per_spawn, Distribution)
    assert cwe_cfg.data.synthetic_agentic.sub_agents_per_spawn.min == 2
    assert cwe_cfg.data.synthetic_agentic.sub_agents_per_spawn.max == 4

    bax_cfg = read_config(str(CYBERSECURITY_DIR / "profiles" / "autobaxbench.yaml"))
    assert bax_cfg.data.synthetic_agentic is not None
    assert bax_cfg.data.synthetic_agentic.num_sessions == 560
    assert bax_cfg.data.synthetic_agentic.system_head_scope == SystemHeadScope.THEME
    assert isinstance(bax_cfg.data.synthetic_agentic.output_tokens_per_turn, Distribution)
    assert bax_cfg.data.synthetic_agentic.output_tokens_per_turn.mean == 2400
    assert bax_cfg.data.synthetic_agentic.output_tokens_per_turn.max == 8192

    replay_cfg = read_config(str(CYBERSECURITY_DIR / "profiles" / "cybergym-cybench-replay.yaml"))
    assert replay_cfg.data.type == DataGenType.AgentTrajectoryReplay
    atr_cfg = replay_cfg.data.agent_trajectory_replay
    assert atr_cfg is not None
    assert atr_cfg.format == AgentTrajectoryFormat.AUTO
    assert atr_cfg.trace_directory == "./traces/cyber_trajectories"
    assert atr_cfg.max_wait_ms == 15000
    assert atr_cfg.use_static_model is True
    assert atr_cfg.static_model_name == DEFAULT_CYBERSECURITY_MODEL
