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
"""Unit tests for the cross-os-mobile workload-catalog benchmark suite."""

import base64
import json
import struct
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Set, Tuple

import numpy as np
import pytest

from inference_perf.apis.image_parts import (
    DEFAULT_OMITTED_IMAGE_PLACEHOLDER,
    apply_image_retention,
    is_image_part,
)
from inference_perf.config import AgentTrajectoryFormat, DataGenType, LoadType, read_config
from inference_perf.config.common import Distribution
from inference_perf.config.datagen.multimodal import Resolution
from inference_perf.config.datagen.replay import SyntheticAgenticConfig, SystemHeadScope
from inference_perf.config.loadgen import TraceSessionReplayLoadStage
from inference_perf.datagen.multimodal_sampling import sample_image_resolution
from inference_perf.datagen.replay.replay_graph_types import ReplayGraph
from inference_perf.datagen.synthetic_agentic.synthetic_agentic_datagen import (
    _accumulated_wire_tokens,
    build_graph_for_session,
    child_rng,
    session_seed,
)
from inference_perf.datagen.synthetic_agentic.synthetic_themes import GENERIC_THEME, Theme, load_theme
from inference_perf.payloads import ImageRepresentation
from inference_perf.utils.custom_tokenizer import CustomTokenizer
from inference_perf.utils.numeric.distribution import sample_values

REPO_ROOT = Path(__file__).resolve().parents[3]
CATALOG_DIR = REPO_ROOT / "workload-catalog" / "cross-os-mobile"
EXPECTED_MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"

EXPECTED_THEMES = (
    "windows_desktop_ops",
    "macos_desktop_ops",
    "android_mobile_gui",
    "ios_simulator_qa",
)
SYNTHETIC_YAMLS = (
    CATALOG_DIR / "inference-perf.yaml",
    CATALOG_DIR / "profiles" / "cross-os-fleet-migration.yaml",
    CATALOG_DIR / "profiles" / "androidworld.yaml",
    CATALOG_DIR / "profiles" / "ios-simulator-qa.yaml",
)
EXPECTED_YAMLS = (
    *SYNTHETIC_YAMLS,
    CATALOG_DIR / "profiles" / "androidworld-replay.yaml",
)


class _WhitespaceTokenizer(CustomTokenizer):
    """Minimal offline whitespace CustomTokenizer stub for unit tests."""

    # Initialize without loading a HuggingFace model.
    # Input: none. Expected: ready stub tokenizer.
    def __init__(self) -> None:
        pass

    # Count whitespace-delimited words in text.
    # Input: text string and unused add_special_tokens flag. Expected: integer word count.
    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())

    # Count whitespace-delimited words without truncation for unbounded token accounting.
    # Input: text string and unused add_special_tokens flag. Expected: integer word count.
    def count_tokens_unbounded(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())


# Extract all image_url data URLs from one event's message list.
# Input: sequence of chat message mappings. Expected: list of base64 data URL strings.
def _extract_image_urls(messages: Sequence[Mapping[str, object]]) -> List[str]:
    urls: List[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and is_image_part(part):
                    image_url = part.get("image_url")
                    if isinstance(image_url, dict) and isinstance(image_url.get("url"), str):
                        urls.append(str(image_url["url"]))
    return urls


# Decode (width, height) from a base64 PNG or JPEG data URL using standard-library header parsing.
# Input: data:image/{png,jpeg};base64,... string. Expected: (width, height) tuple in pixels.
def _decode_image_dimensions(data_url: str) -> Tuple[int, int]:
    header, encoded = data_url.split(",", 1)
    raw = base64.b64decode(encoded)
    if header.startswith("data:image/png;"):
        width, height = struct.unpack(">II", raw[16:24])
        return int(width), int(height)
    if header.startswith("data:image/jpeg;"):
        idx = 2
        while idx + 4 < len(raw):
            while idx < len(raw) and raw[idx] == 0xFF:
                idx += 1
            marker = raw[idx]
            idx += 1
            if marker in (0xC0, 0xC1, 0xC2):
                height, width = struct.unpack(">HH", raw[idx + 3 : idx + 7])
                return int(width), int(height)
            seg_len = struct.unpack(">H", raw[idx : idx + 2])[0]
            idx += seg_len
    raise AssertionError(f"Unsupported or unreadable image data URL header: {header}")


# Assert append-only segment cursor alignment on every segmented event in a ReplayGraph.
# Input: ReplayGraph. Expected: sum(seg.message_count) == len(event.call.messages) and full predecessor shared prefix.
def _assert_append_only_segments(graph: ReplayGraph) -> None:
    for eid, ev in graph.events.items():
        if ev.call.input_segments:
            seg_total = sum(seg.message_count for seg in ev.call.input_segments)
            assert seg_total == len(ev.call.messages), f"{eid}: seg_total={seg_total} != msgs={len(ev.call.messages)}"
            first_seg = ev.call.input_segments[0]
            assert first_seg.type == "shared" and first_seg.source_event_id is not None
            pred_ev = graph.events[first_seg.source_event_id]
            assert first_seg.message_count == len(pred_ev.call.messages), (
                f"{eid}: shared prefix truncated ({first_seg.message_count} != {len(pred_ev.call.messages)}), "
                "which would revert live outputs to placeholders"
            )
            assert len(ev.call.input_segments) >= 2 and ev.call.input_segments[1].type == "output"


# Clone a SyntheticAgenticConfig with tiny placeholder pixel dimensions for fast offline multi-session sweeps.
# Input: SyntheticAgenticConfig and proxy (width, height). Expected: copy with fast image resolution override.
def _with_fast_image_proxy(sa_cfg: SyntheticAgenticConfig, width: int = 24, height: int = 54) -> SyntheticAgenticConfig:
    assert sa_cfg.multimodal is not None
    return sa_cfg.model_copy(
        update={
            "multimodal": sa_cfg.multimodal.model_copy(
                update={
                    "image": sa_cfg.multimodal.image.model_copy(update={"resolutions": Resolution(width=width, height=height)})
                }
            )
        }
    )


# Deterministically pick a session's theme matching SyntheticAgenticDataGenerator._pick_theme.
# Input: SyntheticAgenticConfig, loaded theme map, session_index. Expected: Theme instance for that session.
def _pick_session_theme(sa_cfg: SyntheticAgenticConfig, themes: Mapping[str, Theme], session_index: int) -> Theme:
    theme_weights = sa_cfg.theme_weights()
    names = list(theme_weights.keys())
    weights = np.array([theme_weights[name] for name in names], dtype=np.float64)
    weights = weights / weights.sum()
    rng = child_rng(session_seed(sa_cfg.seed, session_index), 999)
    return themes[names[int(rng.choice(len(names), p=weights))]]


# Verify all four Cross-OS & Mobile synthetic themes load cleanly and define complete schemas and templates.
# Input: theme names in EXPECTED_THEMES. Expected: valid Theme with tools, descriptions, schemas, templates, and compaction summary.
@pytest.mark.parametrize("theme_name", EXPECTED_THEMES)
def test_cross_os_mobile_themes_load_and_validate(theme_name: str) -> None:
    theme = load_theme(theme_name)
    assert theme.name == theme_name
    assert theme.system_prompt
    assert len(theme.tool_names) >= 8
    assert "default" in theme.result_templates
    for tool_name in theme.tool_names:
        assert tool_name in theme.tool_descriptions
        assert tool_name in theme.tool_parameters
        assert tool_name in theme.result_templates
    assert theme.intro_doc_templates
    assert theme.filler_templates
    assert theme.payload_templates
    assert theme.compaction_summary_template


# Verify workload-catalog/cross-os-mobile/config.json parses and carries realized profile stats, optimizations, and standardized SLO keys.
# Input: config.json path. Expected: valid JSON with distribution blocks, pin_resolution_per_session, ttft_p95_ms, and itl_p99_ms.
def test_cross_os_mobile_config_json_profile() -> None:
    raw = json.loads((CATALOG_DIR / "config.json").read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    for key in (
        "input_sequence_length",
        "output_sequence_length",
        "number_of_turns",
        "time_between_turns",
        "system_prompt",
        "input_sequence_length_per_turn",
        "multimodal",
        "metadata",
    ):
        assert key in raw, f"Missing key {key} in config.json"
    assert raw["multi_turn"] is True
    multimodal = raw["multimodal"]
    assert isinstance(multimodal, dict)
    assert multimodal["pin_resolution_per_session"] is True
    metadata = raw["metadata"]
    assert isinstance(metadata, dict)
    optimizations = metadata["suitable_optimizations"]
    assert isinstance(optimizations, list) and len(optimizations) >= 4
    slos = metadata["slos"]
    assert isinstance(slos, dict)
    assert "ttft_p90_ms" not in slos
    assert slos["ttft_p95_ms"] > 0
    assert slos["itl_p99_ms"] > 0


# Verify all cross-os-mobile YAML configs parse via read_config and follow cross-domain standardization settings.
# Input: every YAML under workload-catalog/cross-os-mobile. Expected: TRACE_SESSION_REPLAY, 512 worker concurrency, Qwen2.5-VL-72B, tokenizer, report.
@pytest.mark.parametrize("yaml_path", EXPECTED_YAMLS, ids=lambda p: p.name)
def test_cross_os_mobile_yamls_load_via_read_config(yaml_path: Path) -> None:
    cfg = read_config(str(yaml_path))
    assert cfg.load.type == LoadType.TRACE_SESSION_REPLAY
    assert cfg.api.session_token_header_key == "x-session-token"
    assert cfg.load.worker_max_concurrency == 512
    assert cfg.server is not None and cfg.server.model_name == EXPECTED_MODEL
    assert cfg.tokenizer is not None and cfg.tokenizer.pretrained_model_name_or_path == EXPECTED_MODEL
    assert cfg.report.request_lifecycle.summary is True
    assert cfg.report.request_lifecycle.per_stage is True
    assert cfg.load.stages


# Verify profile-specific invariants across default mix, cross-os migration, AndroidWorld, replay, and iOS Simulator QA.
# Input: each profile YAML loaded via read_config. Expected: theme prefix scope, resolution pinning, corpus bounds, and stage durations.
def test_cross_os_mobile_profile_invariants() -> None:
    for yaml_path in SYNTHETIC_YAMLS:
        cfg = read_config(str(yaml_path))
        assert cfg.data.type == DataGenType.SyntheticAgentic
        assert cfg.data.synthetic_agentic is not None
        assert cfg.data.synthetic_agentic.system_head_scope == SystemHeadScope.THEME
        assert cfg.data.synthetic_agentic.multimodal is not None
        assert cfg.data.synthetic_agentic.multimodal.pin_resolution_per_session is True

    default_cfg = read_config(str(CATALOG_DIR / "inference-perf.yaml"))
    assert default_cfg.data.synthetic_agentic is not None
    assert set(default_cfg.data.synthetic_agentic.theme_weights()) == set(EXPECTED_THEMES)
    assert default_cfg.data.synthetic_agentic.multimodal is not None
    assert default_cfg.data.synthetic_agentic.multimodal.max_retained_images == 4

    fleet_cfg = read_config(str(CATALOG_DIR / "profiles" / "cross-os-fleet-migration.yaml"))
    assert fleet_cfg.data.synthetic_agentic is not None
    assert fleet_cfg.data.synthetic_agentic.theme_weights() == {
        "windows_desktop_ops": 0.35,
        "macos_desktop_ops": 0.35,
        "code_change_task": 0.30,
    }
    assert fleet_cfg.data.synthetic_agentic.multimodal is not None
    assert fleet_cfg.data.synthetic_agentic.multimodal.max_retained_images == 4

    android_cfg = read_config(str(CATALOG_DIR / "profiles" / "androidworld.yaml"))
    assert android_cfg.data.synthetic_agentic is not None
    assert android_cfg.data.synthetic_agentic.multimodal is not None
    assert android_cfg.data.synthetic_agentic.multimodal.max_retained_images == 3
    assert android_cfg.data.synthetic_agentic.multimodal.image.representation == ImageRepresentation.JPEG
    android_res = android_cfg.data.synthetic_agentic.multimodal.image.resolutions
    assert isinstance(android_res, list)
    for entry in android_res:
        assert isinstance(entry.resolution, Resolution)
        assert entry.resolution.width < entry.resolution.height

    replay_cfg = read_config(str(CATALOG_DIR / "profiles" / "androidworld-replay.yaml"))
    assert replay_cfg.data.type == DataGenType.AgentTrajectoryReplay
    assert replay_cfg.data.agent_trajectory_replay is not None
    atr = replay_cfg.data.agent_trajectory_replay
    assert atr.format == AgentTrajectoryFormat.MULTIMODAL_GUI
    assert atr.trace_directory == "./traces/androidworld"
    assert atr.num_dataset_entries == 116
    assert atr.static_model_name == EXPECTED_MODEL
    assert atr.image_retention_window == 3
    assert atr.synthesize_missing_images is True
    assert atr.default_synthetic_image_width == 1080
    assert atr.default_synthetic_image_height == 2400
    replay_total_sessions = 0
    for stage in replay_cfg.load.stages:
        assert isinstance(stage, TraceSessionReplayLoadStage)
        assert stage.num_sessions is not None
        replay_total_sessions += stage.num_sessions
    assert replay_total_sessions <= atr.num_dataset_entries

    ios_cfg = read_config(str(CATALOG_DIR / "profiles" / "ios-simulator-qa.yaml"))
    assert ios_cfg.data.synthetic_agentic is not None
    assert ios_cfg.data.synthetic_agentic.multimodal is not None
    assert ios_cfg.data.synthetic_agentic.multimodal.max_retained_images == 4
    ios_res = ios_cfg.data.synthetic_agentic.multimodal.image.resolutions
    assert isinstance(ios_res, list)
    for entry in ios_res:
        assert isinstance(entry.resolution, Resolution)
        assert entry.resolution.width < entry.resolution.height
    for stage in ios_cfg.load.stages:
        assert isinstance(stage, TraceSessionReplayLoadStage)
        assert stage.duration is not None and stage.duration >= 1200
    assert ios_cfg.data.synthetic_agentic.tool_call_latency_sec is not None
    draws = sample_values(ios_cfg.data.synthetic_agentic.tool_call_latency_sec, 64, np.random.default_rng(7), integer=False)
    assert np.any(draws < 2.0) and np.any(draws > 10.0), "Expected bimodal UI (<2s) and Xcode build (>10s) waits"


# Verify system_head_scope=theme produces byte-identical system heads within each OS theme and distinct heads across themes.
# Input: inference-perf.yaml and cross-os-fleet-migration.yaml built across distinct session indices.
# Expected: sessions sharing a theme have byte-identical system heads and tool catalogs; distinct OS themes have distinct heads.
def test_system_head_scope_theme_shares_prefix_per_os_and_separates_themes() -> None:
    tok = _WhitespaceTokenizer()
    default_cfg = read_config(str(CATALOG_DIR / "inference-perf.yaml"))
    assert default_cfg.data.synthetic_agentic is not None
    probe_cfg = _with_fast_image_proxy(
        default_cfg.data.synthetic_agentic.model_copy(
            update={
                "turns_per_session": Distribution(type="fixed", mean=1),
                "tool_loop_depth": Distribution(type="fixed", mean=1),
            }
        ),
        width=16,
        height=16,
    )

    heads_by_theme: Dict[str, str] = {}
    for theme_name in (*EXPECTED_THEMES, "code_change_task"):
        theme = load_theme(theme_name)
        g0 = build_graph_for_session(probe_cfg, theme, tok, session_index=0)
        g1 = build_graph_for_session(probe_cfg, theme, tok, session_index=7)
        c0 = g0.events["synthN0:r0:principal"].call
        c1 = g1.events["synthN7:r0:principal"].call
        assert c0.messages[0]["role"] == "system"
        assert c0.messages[0]["content"] == c1.messages[0]["content"], f"{theme_name}: system head differed across sessions"
        assert c0.tool_definitions == c1.tool_definitions, f"{theme_name}: tool catalog differed across sessions"
        heads_by_theme[theme_name] = str(c0.messages[0]["content"])

    assert len(set(heads_by_theme.values())) == len(heads_by_theme), "Distinct OS themes must produce distinct system heads"


# Verify pin_resolution_per_session=True keeps decoded (width, height) identical across every turn and portrait on mobile profiles.
# Input: androidworld.yaml, ios-simulator-qa.yaml, and inference-perf.yaml built at real configured resolutions for 3-step loops.
# Expected: every image in a session decodes to one identical (width, height), with width < height on AndroidWorld and iOS Simulator.
def test_pin_resolution_per_session_keeps_identical_dimensions_across_turns() -> None:
    tok = _WhitespaceTokenizer()
    mobile_cases = (
        (CATALOG_DIR / "profiles" / "androidworld.yaml", "android_mobile_gui", {(412, 915), (1080, 2400)}),
        (CATALOG_DIR / "profiles" / "ios-simulator-qa.yaml", "ios_simulator_qa", {(393, 852), (1179, 2556)}),
    )
    for yaml_path, theme_name, allowed_dims in mobile_cases:
        cfg = read_config(str(yaml_path))
        assert cfg.data.synthetic_agentic is not None
        probe = cfg.data.synthetic_agentic.model_copy(
            update={
                "turns_per_session": Distribution(type="fixed", mean=1),
                "tool_loop_depth": Distribution(type="fixed", mean=3),
            }
        )
        theme = load_theme(theme_name)
        for sidx in (0, 1, 2):
            graph = build_graph_for_session(probe, theme, tok, session_index=sidx)
            assert len(graph.events) == 4
            dims_in_session: Set[Tuple[int, int]] = set()
            for ev in graph.events.values():
                urls = _extract_image_urls(ev.call.messages)
                assert urls
                for url in urls:
                    wh = _decode_image_dimensions(url)
                    dims_in_session.add(wh)
            assert len(dims_in_session) == 1, f"{yaml_path.name} s{sidx}: resolution flipped mid-session: {dims_in_session}"
            w, h = next(iter(dims_in_session))
            assert w < h and (w, h) in allowed_dims

    # Mixed-resolution default suite must also pin one resolution across every turn of each session.
    default_cfg = read_config(str(CATALOG_DIR / "inference-perf.yaml"))
    assert default_cfg.data.synthetic_agentic is not None
    mixed_probe = default_cfg.data.synthetic_agentic.model_copy(
        update={
            "turns_per_session": Distribution(type="fixed", mean=1),
            "tool_loop_depth": Distribution(type="fixed", mean=2),
        }
    )
    win_theme = load_theme("windows_desktop_ops")
    for sidx in (0, 1, 2, 3):
        graph = build_graph_for_session(mixed_probe, win_theme, tok, session_index=sidx)
        dims_in_session = {
            _decode_image_dimensions(url) for ev in graph.events.values() for url in _extract_image_urls(ev.call.messages)
        }
        assert len(dims_in_session) == 1, f"inference-perf.yaml s{sidx}: resolution flipped mid-session: {dims_in_session}"


# Verify runtime max_retained_images propagation with strictly append-only compile-time segments (zero placeholder reversion).
# Input: androidworld.yaml (W=3), ios-simulator-qa.yaml (W=4), and cross-os-fleet-migration.yaml (W=4).
# Expected: GraphCall.max_retained_images matches config, compile segments stay append-only, and runtime pruning caps images to W.
def test_runtime_max_retained_images_and_append_only_segments() -> None:
    tok = _WhitespaceTokenizer()
    cases = (
        (CATALOG_DIR / "profiles" / "androidworld.yaml", "android_mobile_gui", 3, 24, 54),
        (CATALOG_DIR / "profiles" / "ios-simulator-qa.yaml", "ios_simulator_qa", 4, 24, 52),
        (CATALOG_DIR / "profiles" / "cross-os-fleet-migration.yaml", "windows_desktop_ops", 4, 32, 18),
        (CATALOG_DIR / "profiles" / "cross-os-fleet-migration.yaml", "macos_desktop_ops", 4, 32, 18),
    )
    for yaml_path, theme_name, expected_window, proxy_w, proxy_h in cases:
        cfg = read_config(str(yaml_path))
        assert cfg.data.synthetic_agentic is not None
        fast_cfg = _with_fast_image_proxy(cfg.data.synthetic_agentic, width=proxy_w, height=proxy_h)
        graph = build_graph_for_session(fast_cfg, load_theme(theme_name), tok, session_index=0)
        _assert_append_only_segments(graph)

        saw_runtime_pruning = False
        for ev in graph.events.values():
            assert ev.call.max_retained_images == expected_window
            raw_urls = _extract_image_urls(ev.call.messages)
            pruned_msgs = apply_image_retention(ev.call.messages, ev.call.max_retained_images)
            assert len(pruned_msgs) == len(ev.call.messages)
            pruned_urls = _extract_image_urls(pruned_msgs)
            assert 1 <= len(pruned_urls) <= expected_window
            if len(raw_urls) > expected_window:
                saw_runtime_pruning = True
                assert len(pruned_urls) == expected_window
                placeholder_hits = 0
                for msg in pruned_msgs:
                    content = msg.get("content")
                    if isinstance(content, list):
                        for part in content:
                            if isinstance(part, dict) and part.get("text") == DEFAULT_OMITTED_IMAGE_PLACEHOLDER:
                                placeholder_hits += 1
                assert placeholder_hits == len(raw_urls) - expected_window
        assert saw_runtime_pruning, (
            f"{yaml_path.name} ({theme_name}): expected deep steps to exercise runtime W={expected_window}"
        )


# Verify realized 16-session shape across all 4 synthetic profiles: peak prompt <= 128k, <= 1/16 cap hits, and steady-state durations.
# Input: all 4 synthetic profile YAMLs simulated for 16 sessions each with real resolution-derived visual token accounting.
# Expected: peak(prompt + output) <= 128_000, event_cap_hits <= 1, iOS stage duration >= 1200 and > simulated p90 duration, and config.json aligned.
def test_realized_16_session_shape_bounds_and_stage_durations() -> None:
    tok = _WhitespaceTokenizer()
    n_sessions = 16

    for yaml_path in SYNTHETIC_YAMLS:
        cfg = read_config(str(yaml_path))
        sa = cfg.data.synthetic_agentic
        assert sa is not None and sa.multimodal is not None
        mm = sa.multimodal
        fast_sa = _with_fast_image_proxy(sa, width=16, height=16)

        themes: Dict[str, Theme] = {
            name: (GENERIC_THEME if name == "generic" else load_theme(name)) for name in sa.theme_weights()
        }

        peak_prompt = 0
        peak_total_req = 0
        cap_hits = 0
        est_session_durations_s: List[float] = []
        all_inputs: List[int] = []
        all_outputs: List[int] = []

        for sidx in range(n_sessions):
            s_seed = session_seed(sa.seed, sidx)
            theme = _pick_session_theme(sa, themes, sidx)
            real_wh = sample_image_resolution(mm.image, child_rng(s_seed, 54))
            graph = build_graph_for_session(fast_sa, theme, tok, session_index=sidx)
            if len(graph.events) >= sa.max_events_per_session:
                cap_hits += 1

            sess_wait_s = 0.0
            sess_inf_s = 0.0
            prev_in = 0
            for idx, ev in enumerate(graph.events.values()):
                img_dims = {url: real_wh for url in _extract_image_urls(ev.call.messages)}
                prompt_toks = _accumulated_wire_tokens(
                    tok,
                    ev.call.messages,
                    ev.call.tool_definitions or [],
                    multimodal_cfg=mm,
                    image_dims=img_dims,
                )
                out_toks = ev.call.expected_output_tokens
                peak_prompt = max(peak_prompt, prompt_toks)
                peak_total_req = max(peak_total_req, prompt_toks + out_toks)
                all_inputs.append(prompt_toks)
                all_outputs.append(out_toks)

                if idx > 0:
                    sess_wait_s += min(ev.wait_ms, sa.max_wait_ms) / 1000.0
                delta_toks = prompt_toks if idx == 0 else max(0, prompt_toks - prev_in)
                sess_inf_s += 1.2 + delta_toks / 4000.0 + out_toks / 35.0
                prev_in = prompt_toks

            est_session_durations_s.append(sess_wait_s + sess_inf_s)

        assert peak_prompt <= 128_000, f"{yaml_path.name}: peak_prompt={peak_prompt} > 128000"
        assert peak_total_req <= 128_000, f"{yaml_path.name}: peak_total_req={peak_total_req} > 128000"
        assert cap_hits <= 1, f"{yaml_path.name}: cap_hits={cap_hits}/{n_sessions} exceeds 1/16"

        p90_dur = float(np.percentile(est_session_durations_s, 90))
        for stage in cfg.load.stages:
            assert isinstance(stage, TraceSessionReplayLoadStage)
            assert stage.duration is not None
            assert stage.duration >= 2.0 * p90_dur, (
                f"{yaml_path.name}: stage duration={stage.duration}s too short for p90 session duration={p90_dur:.1f}s"
            )
            if yaml_path.name == "ios-simulator-qa.yaml":
                assert stage.duration >= 1200
                assert stage.duration >= 2.5 * p90_dur

        if yaml_path.name == "inference-perf.yaml":
            cfg_json = json.loads((CATALOG_DIR / "config.json").read_text(encoding="utf-8"))
            assert cfg_json["input_sequence_length"]["max"] == peak_prompt
            assert abs(cfg_json["output_sequence_length"]["mean"] - round(float(np.mean(all_outputs)))) <= 1
