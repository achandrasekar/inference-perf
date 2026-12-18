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
"""Unit tests for the multimodal-agentic workload-catalog benchmark suite."""

import json
import struct
import zlib
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
import pytest

from inference_perf.apis.image_parts import (
    DEFAULT_OMITTED_IMAGE_PLACEHOLDER,
    apply_image_retention,
    is_image_part,
)
from inference_perf.config import AgentTrajectoryFormat, DataGenType, LoadType, read_config
from inference_perf.config.datagen.replay import SystemHeadScope
from inference_perf.config.loadgen import TraceSessionReplayLoadStage
from inference_perf.datagen.replay.replay_graph_types import ReplayGraph
from inference_perf.datagen.synthetic_agentic import synthetic_agentic_datagen as sa_mod
from inference_perf.datagen.synthetic_agentic.synthetic_agentic_datagen import (
    _accumulated_wire_tokens,
    _image_dimensions_from_part,
    _message_text_and_images,
    build_graph_for_session,
    child_rng,
    session_seed,
)
from inference_perf.datagen.synthetic_agentic.synthetic_themes import Theme, load_theme
from inference_perf.mediagen.synthesis import generate_jpeg_bytes, generate_png_bytes
from inference_perf.payloads import ImageRepresentation
from inference_perf.utils.custom_tokenizer import CustomTokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
CATALOG_DIR = REPO_ROOT / "workload-catalog" / "multimodal-agentic"

EXPECTED_MODEL = "Qwen/Qwen2.5-VL-72B-Instruct"
EXPECTED_THEMES = ("multimodal_knowledge_agent", "vision_browser_gui_agent")
SYNTHETIC_AGENTIC_YAMLS = (
    CATALOG_DIR / "inference-perf.yaml",
    CATALOG_DIR / "profiles" / "mka-climb-wsr.yaml",
    CATALOG_DIR / "profiles" / "vision-browser-gui-sliding.yaml",
    CATALOG_DIR / "profiles" / "vision-browser-gui-compacting.yaml",
)
EXPECTED_YAMLS = (
    *SYNTHETIC_AGENTIC_YAMLS,
    CATALOG_DIR / "profiles" / "osworld-replay.yaml",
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


# Count OpenAI image_url content parts across all messages in one event.
# Input: sequence of chat message mappings. Expected: total image_url part count.
def _count_event_images(messages: Sequence[Mapping[str, object]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            total += sum(1 for part in content if is_image_part(part))
    return total


# Assert segment cursor alignment on every event in a ReplayGraph that carries input_segments.
# Input: ReplayGraph. Expected: sum(seg.message_count) == len(event.call.messages) for every segmented event.
def _assert_segment_alignment(graph: ReplayGraph) -> None:
    for eid, ev in graph.events.items():
        if ev.call.input_segments:
            seg_total = sum(seg.message_count for seg in ev.call.input_segments)
            assert seg_total == len(ev.call.messages), f"{eid}: seg_total={seg_total} != msgs={len(ev.call.messages)}"


# Build one PNG chunk with CRC32 so test-cached PNG payloads remain valid decodable PNG files.
# Input: 4-byte chunk type and payload bytes. Expected: length-prefixed PNG chunk with CRC.
def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


# Install cached PNG/JPEG encoders that preserve exact (width, height) headers and RNG draws while keeping 16-session tests fast.
# Input: pytest MonkeyPatch fixture. Expected: monkeypatched encoders producing valid unique per-step PNG/JPEG bytes.
def _patch_fast_header_faithful_mediagen(monkeypatch: pytest.MonkeyPatch) -> None:
    png_cache: Dict[Tuple[int, int], bytes] = {}
    jpeg_cache: Dict[Tuple[int, int], bytes] = {}

    # Return a valid PNG of exact (width, height) by caching base pixels once per resolution and appending a seeded tEXt chunk.
    # Input: width, height, numpy RNG. Expected: valid PNG bytes with authentic IHDR dimensions.
    def _fast_png(width: int, height: int, rng: np.random.Generator) -> bytes:
        r, g, b = (int(x) for x in rng.integers(0, 256, size=3))
        base = png_cache.get((width, height))
        if base is None:
            base = generate_png_bytes(width, height, np.random.default_rng(0))
            png_cache[(width, height)] = base
        tag = _png_chunk(b"tEXt", f"rgb\x00{r},{g},{b}".encode("ascii"))
        return base[:-12] + tag + base[-12:]

    # Return a valid JPEG of exact (width, height) by caching base pixels once per resolution and inserting a seeded COM marker.
    # Input: width, height, numpy RNG, optional quality. Expected: valid JPEG bytes with authentic SOF dimensions.
    def _fast_jpeg(width: int, height: int, rng: np.random.Generator, quality: int = 75) -> bytes:
        r, g, b = (int(x) for x in rng.integers(0, 256, size=3))
        base = jpeg_cache.get((width, height))
        if base is None:
            base = generate_jpeg_bytes(width, height, np.random.default_rng(0), quality=quality)
            jpeg_cache[(width, height)] = base
        payload = f"{r},{g},{b}".encode("ascii")
        com = b"\xff\xfe" + struct.pack(">H", len(payload) + 2) + payload
        return base[:-2] + com + base[-2:]

    monkeypatch.setattr(sa_mod, "generate_png_bytes", _fast_png)
    monkeypatch.setattr(sa_mod, "generate_jpeg_bytes", _fast_jpeg)


# Pick a session's theme using the exact deterministic weighted draw from SyntheticAgenticDataGenerator._pick_theme.
# Input: theme weights mapping, loaded themes dict, base seed, session index. Expected: deterministically chosen Theme.
def _pick_theme_for_session(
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


# Verify both multimodal-agentic synthetic themes load cleanly and define complete metadata.
# Input: theme names in EXPECTED_THEMES. Expected: valid Theme with tools, descriptions, schemas, templates, and compaction summary.
@pytest.mark.parametrize("theme_name", EXPECTED_THEMES)
def test_multimodal_agentic_themes_load_and_validate(theme_name: str) -> None:
    theme = load_theme(theme_name)
    assert theme.name == theme_name
    assert theme.system_prompt
    assert len(theme.tool_names) >= 7
    assert "default" in theme.result_templates
    for tool_name in theme.tool_names:
        assert tool_name in theme.tool_descriptions
        assert tool_name in theme.tool_parameters
        assert tool_name in theme.result_templates
    assert theme.intro_doc_templates
    assert theme.filler_templates
    assert theme.payload_templates
    assert theme.compaction_summary_template


# Verify workload-catalog/multimodal-agentic/config.json parses and carries realized stats, multimodal metadata, and P95/P99 SLOs.
# Input: config.json path. Expected: valid JSON object with distribution blocks, multi_turn=True, multimodal metadata, and ttft_p95_ms/itl_p99_ms SLOs.
def test_multimodal_agentic_config_json_profile() -> None:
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
    mm = raw["multimodal"]
    assert isinstance(mm, dict)
    assert mm["pin_resolution_per_session"] is True
    assert mm["mean_visual_tokens_per_call"] > 0
    metadata = raw["metadata"]
    assert isinstance(metadata, dict)
    optimizations = metadata["suitable_optimizations"]
    assert isinstance(optimizations, list) and len(optimizations) >= 3
    slos = metadata["slos"]
    assert isinstance(slos, dict)
    assert slos["ttft_p95_ms"] > 0
    assert "ttft_p90_ms" not in slos
    assert slos["itl_p99_ms"] > 0


# Verify all multimodal-agentic YAML configs parse cleanly via read_config and follow cross-domain standard settings.
# Input: every YAML path under workload-catalog/multimodal-agentic.
# Expected: valid Config with TRACE_SESSION_REPLAY, x-session-token, worker_max_concurrency=512, Qwen2.5-VL-72B-Instruct, tokenizer, and report blocks.
@pytest.mark.parametrize("yaml_path", EXPECTED_YAMLS, ids=lambda p: p.name)
def test_multimodal_agentic_yamls_load_via_read_config(yaml_path: Path) -> None:
    cfg = read_config(str(yaml_path))
    assert cfg.load.type == LoadType.TRACE_SESSION_REPLAY
    assert cfg.load.worker_max_concurrency == 512
    assert cfg.api.session_token_header_key == "x-session-token"
    assert cfg.server is not None
    assert cfg.server.model_name == EXPECTED_MODEL
    assert cfg.tokenizer is not None
    assert cfg.tokenizer.pretrained_model_name_or_path == EXPECTED_MODEL
    assert cfg.report.request_lifecycle.summary is True
    assert cfg.report.request_lifecycle.per_stage is True
    assert cfg.load.stages


# Verify profile-specific invariants across default mix, MKA, sliding-window CUA, compacting CUA, and OSWorld replay configs.
# Input: each profile YAML loaded via read_config. Expected: matching themes, prefix scopes, wait caps, retention/compaction, and stage session alignment.
def test_multimodal_agentic_profile_invariants() -> None:
    default_cfg = read_config(str(CATALOG_DIR / "inference-perf.yaml"))
    assert default_cfg.data.type == DataGenType.SyntheticAgentic
    assert default_cfg.data.synthetic_agentic is not None
    assert set(default_cfg.data.synthetic_agentic.theme_weights()) == set(EXPECTED_THEMES)
    assert default_cfg.data.synthetic_agentic.system_head_scope == SystemHeadScope.THEME
    assert default_cfg.data.synthetic_agentic.multimodal is not None
    assert default_cfg.data.synthetic_agentic.multimodal.pin_resolution_per_session is True
    assert default_cfg.data.synthetic_agentic.multimodal.max_retained_images == 4
    assert default_cfg.data.synthetic_agentic.tool_result_tokens is not None

    mka_cfg = read_config(str(CATALOG_DIR / "profiles" / "mka-climb-wsr.yaml"))
    assert mka_cfg.data.synthetic_agentic is not None
    assert mka_cfg.data.synthetic_agentic.system_head_scope == SystemHeadScope.THEME
    assert mka_cfg.data.synthetic_agentic.max_wait_ms >= 25000
    assert mka_cfg.data.synthetic_agentic.context_compaction is not None
    assert mka_cfg.data.synthetic_agentic.multimodal is not None
    assert mka_cfg.data.synthetic_agentic.multimodal.pin_resolution_per_session is True
    assert mka_cfg.data.synthetic_agentic.multimodal.max_retained_images == 6
    assert mka_cfg.data.synthetic_agentic.multimodal.image.representation == ImageRepresentation.PNG

    sliding_cfg = read_config(str(CATALOG_DIR / "profiles" / "vision-browser-gui-sliding.yaml"))
    assert sliding_cfg.data.synthetic_agentic is not None
    assert sliding_cfg.data.synthetic_agentic.system_head_scope == SystemHeadScope.THEME
    assert sliding_cfg.data.synthetic_agentic.context_compaction is None
    assert sliding_cfg.data.synthetic_agentic.multimodal is not None
    assert sliding_cfg.data.synthetic_agentic.multimodal.pin_resolution_per_session is True
    assert sliding_cfg.data.synthetic_agentic.multimodal.max_retained_images == 3
    assert sliding_cfg.data.synthetic_agentic.multimodal.image.representation == ImageRepresentation.JPEG

    compacting_cfg = read_config(str(CATALOG_DIR / "profiles" / "vision-browser-gui-compacting.yaml"))
    assert compacting_cfg.data.synthetic_agentic is not None
    assert compacting_cfg.data.synthetic_agentic.system_head_scope == SystemHeadScope.THEME
    assert compacting_cfg.data.synthetic_agentic.multimodal is not None
    assert compacting_cfg.data.synthetic_agentic.multimodal.pin_resolution_per_session is True
    assert compacting_cfg.data.synthetic_agentic.multimodal.max_retained_images is None
    assert compacting_cfg.data.synthetic_agentic.max_model_len is None
    assert compacting_cfg.data.synthetic_agentic.context_compaction is not None

    replay_cfg = read_config(str(CATALOG_DIR / "profiles" / "osworld-replay.yaml"))
    assert replay_cfg.data.type == DataGenType.AgentTrajectoryReplay
    assert replay_cfg.data.agent_trajectory_replay is not None
    atr = replay_cfg.data.agent_trajectory_replay
    assert atr.format == AgentTrajectoryFormat.MULTIMODAL_GUI
    assert atr.trace_directory == "./traces/osworld"
    assert atr.use_static_model is True
    assert atr.static_model_name == EXPECTED_MODEL
    assert atr.image_retention_window == 3
    assert atr.synthesize_missing_images is True
    assert atr.default_synthetic_image_width == 1920
    assert atr.default_synthetic_image_height == 1080
    stage_sessions = sum(
        stage.num_sessions
        for stage in replay_cfg.load.stages
        if isinstance(stage, TraceSessionReplayLoadStage) and stage.num_sessions is not None
    )
    assert atr.num_dataset_entries == stage_sessions == 112


# Verify vision-browser-gui-sliding.yaml and vision-browser-gui-compacting.yaml form a strictly controlled A/B pair.
# Input: both vision-browser-gui YAML configs.
# Expected: turns_per_session, tool_loop_depth, tool_result_tokens, timing, image spec, stages, and seed match identically, differing only in memory policy.
def test_vision_browser_gui_ab_pair_is_controlled() -> None:
    sliding_cfg = read_config(str(CATALOG_DIR / "profiles" / "vision-browser-gui-sliding.yaml"))
    compacting_cfg = read_config(str(CATALOG_DIR / "profiles" / "vision-browser-gui-compacting.yaml"))
    s_sa = sliding_cfg.data.synthetic_agentic
    c_sa = compacting_cfg.data.synthetic_agentic
    assert s_sa is not None and c_sa is not None
    assert s_sa.multimodal is not None and c_sa.multimodal is not None

    assert s_sa.turns_per_session == c_sa.turns_per_session
    assert s_sa.tool_loop_depth == c_sa.tool_loop_depth
    assert s_sa.tool_result_tokens == c_sa.tool_result_tokens
    assert s_sa.input_tokens_per_turn == c_sa.input_tokens_per_turn
    assert s_sa.output_tokens_per_turn == c_sa.output_tokens_per_turn
    assert s_sa.tool_call_latency_sec == c_sa.tool_call_latency_sec
    assert s_sa.user_think_time_sec == c_sa.user_think_time_sec
    assert s_sa.shared_system_prompt_len == c_sa.shared_system_prompt_len
    assert s_sa.system_head_scope == c_sa.system_head_scope == SystemHeadScope.THEME
    assert s_sa.tool_catalog_size_per_agent == c_sa.tool_catalog_size_per_agent
    assert s_sa.parallel_tool_calls_per_step == c_sa.parallel_tool_calls_per_step
    assert s_sa.max_events_per_session == c_sa.max_events_per_session
    assert s_sa.max_wait_ms == c_sa.max_wait_ms
    assert s_sa.num_sessions == c_sa.num_sessions
    assert s_sa.seed == c_sa.seed == 202
    assert s_sa.theme_weights() == c_sa.theme_weights()
    assert s_sa.multimodal.image == c_sa.multimodal.image
    assert s_sa.multimodal.pin_resolution_per_session is True
    assert c_sa.multimodal.pin_resolution_per_session is True
    assert s_sa.multimodal.attachment == c_sa.multimodal.attachment
    assert [s.model_dump() for s in sliding_cfg.load.stages] == [s.model_dump() for s in compacting_cfg.load.stages]
    assert sliding_cfg.load.base_seed == compacting_cfg.load.base_seed == 202

    # Memory policy is the sole A/B variable.
    assert s_sa.multimodal.max_retained_images == 3
    assert s_sa.context_compaction is None
    assert c_sa.multimodal.max_retained_images is None
    assert c_sa.context_compaction is not None


# Verify sliding-window CUA delegates image retention to GraphCall.max_retained_images with append-only segments and pinned session resolution.
# Input: vision-browser-gui-sliding.yaml with full unpatched JPEG synthesis for session 0.
# Expected: max_retained_images==3 on every GraphCall, append-only shared+output+unique segments, runtime retention <=3 images, and one constant (w, h) per session.
def test_sliding_window_runtime_retention_and_pinned_resolution() -> None:
    cfg = read_config(str(CATALOG_DIR / "profiles" / "vision-browser-gui-sliding.yaml"))
    sa_cfg = cfg.data.synthetic_agentic
    assert sa_cfg is not None and sa_cfg.multimodal is not None
    theme = load_theme("vision_browser_gui_agent")
    tok = _WhitespaceTokenizer()

    graph = build_graph_for_session(sa_cfg, theme, tok, session_index=0)
    _assert_segment_alignment(graph)
    assert len(graph.events) >= 15

    decoded_dims: set[Tuple[int, int]] = set()
    dim_cache: Dict[str, Tuple[int, int]] = {}
    saw_runtime_eviction = False
    for ev in graph.events.values():
        assert ev.call.max_retained_images == 3
        if ev.predecessor_event_ids:
            pred_id = ev.predecessor_event_ids[0]
            pred_ev = graph.events[pred_id]
            # Compile-time segments stay append-only (shared covers the full predecessor prompt, no placeholder reversion).
            assert ev.call.input_segments
            assert ev.call.input_segments[0].type == "shared"
            assert ev.call.input_segments[0].source_event_id == pred_id
            assert ev.call.input_segments[0].message_count == len(pred_ev.call.messages)
            assert ev.call.input_segments[1].type == "output"
            assert ev.call.input_segments[1].source_event_id == pred_id
            assert ev.call.input_segments[1].message_count == 1

        raw_img_count = _count_event_images(ev.call.messages)
        for msg in ev.call.messages:
            _, imgs = _message_text_and_images(msg)
            for part in imgs:
                iu = part.get("image_url")
                url = iu.get("url") if isinstance(iu, Mapping) else iu
                if isinstance(url, str) and url in dim_cache:
                    wh = dim_cache[url]
                else:
                    wh = _image_dimensions_from_part(part)
                    if isinstance(url, str):
                        dim_cache[url] = wh
                decoded_dims.add(wh)

        retained = apply_image_retention(ev.call.messages, ev.call.max_retained_images)
        assert len(retained) == len(ev.call.messages)
        assert 1 <= _count_event_images(retained) <= 3
        if raw_img_count > 3:
            flattened = json.dumps(retained)
            assert DEFAULT_OMITTED_IMAGE_PLACEHOLDER in flattened
            saw_runtime_eviction = True

    assert saw_runtime_eviction, "Expected runtime retention to prune earlier screenshots once history exceeds 3 images"
    assert len(decoded_dims) == 1, f"Expected pin_resolution_per_session=True to keep one (w, h), got {decoded_dims}"
    assert next(iter(decoded_dims)) in {(1280, 720), (1920, 1080)}


# Verify 16-session realized shape for every synthetic_agentic profile: peak prompt <= 128k, low cap hits, pinned resolution, and compaction firing.
# Input: each synthetic_agentic YAML profile over sessions 0..15 with header-faithful cached mediagen encoders.
# Expected: max text+visual tokens <= 128_000, cap hits <= 1/16, 1 resolution/session, 1 system head/theme, and compaction firing on compacting/MKA profiles.
@pytest.mark.parametrize("yaml_path", SYNTHETIC_AGENTIC_YAMLS, ids=lambda p: p.name)
def test_synthetic_agentic_profiles_realized_shape_16_sessions(
    yaml_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_fast_header_faithful_mediagen(monkeypatch)
    cfg = read_config(str(yaml_path))
    sa_cfg = cfg.data.synthetic_agentic
    assert sa_cfg is not None and sa_cfg.multimodal is not None
    mm_cfg = sa_cfg.multimodal
    tok = _WhitespaceTokenizer()
    theme_weights = sa_cfg.theme_weights()
    themes = {name: load_theme(name) for name in theme_weights}

    peak_prompt_tokens = 0
    cap_hits = 0
    compacted_sessions = 0
    max_effective_images = 0
    sys_heads_by_theme: Dict[str, set[str]] = {}
    dim_cache: Dict[str, Tuple[int, int]] = {}

    for session_index in range(16):
        theme = _pick_theme_for_session(theme_weights, themes, sa_cfg.seed, session_index)
        graph = build_graph_for_session(sa_cfg, theme, tok, session_index)
        _assert_segment_alignment(graph)

        if len(graph.events) >= sa_cfg.max_events_per_session:
            cap_hits += 1

        session_dims: set[Tuple[int, int]] = set()
        saw_compaction = False
        for ev in graph.events.values():
            if ev.predecessor_event_ids and not ev.call.input_segments:
                saw_compaction = True
            if not ev.predecessor_event_ids and ev.call.messages and ev.call.messages[0].get("role") == "system":
                sys_heads_by_theme.setdefault(theme.name, set()).add(str(ev.call.messages[0].get("content", "")))

            raw_imgs = 0
            for msg in ev.call.messages:
                _, imgs = _message_text_and_images(msg)
                raw_imgs += len(imgs)
                for part in imgs:
                    iu = part.get("image_url")
                    url = iu.get("url") if isinstance(iu, Mapping) else iu
                    if isinstance(url, str) and url in dim_cache:
                        wh = dim_cache[url]
                    else:
                        wh = _image_dimensions_from_part(part)
                        if isinstance(url, str):
                            dim_cache[url] = wh
                    session_dims.add(wh)

            eff_imgs = min(raw_imgs, mm_cfg.max_retained_images) if mm_cfg.max_retained_images is not None else raw_imgs
            max_effective_images = max(max_effective_images, eff_imgs)

            prompt_tokens = _accumulated_wire_tokens(
                tok,
                ev.call.messages,
                ev.call.tool_definitions or [],
                multimodal_cfg=mm_cfg,
                image_dims=dim_cache,
            )
            peak_prompt_tokens = max(peak_prompt_tokens, prompt_tokens)

        assert len(session_dims) == 1, f"{yaml_path.name} session {session_index} flipped resolutions: {session_dims}"
        if saw_compaction:
            compacted_sessions += 1

    assert peak_prompt_tokens <= 128_000, f"{yaml_path.name} peak prompt {peak_prompt_tokens} exceeded 128,000"
    assert cap_hits <= 1, f"{yaml_path.name} hit max_events_per_session in {cap_hits}/16 sessions"
    for theme_name, heads in sys_heads_by_theme.items():
        assert len(heads) == 1, f"{yaml_path.name} expected theme-scoped shared system head for {theme_name}"

    if yaml_path.name == "vision-browser-gui-compacting.yaml":
        assert compacted_sessions >= 12, f"Expected compaction to fire cleanly, got {compacted_sessions}/16"
        assert 3 < max_effective_images <= 32, f"Expected append-only window >3 and <=32 images, got {max_effective_images}"
    elif yaml_path.name == "vision-browser-gui-sliding.yaml":
        assert compacted_sessions == 0
        assert max_effective_images == 3
    elif yaml_path.name == "mka-climb-wsr.yaml":
        assert sa_cfg.max_wait_ms >= 25000
        assert compacted_sessions >= 8, f"Expected MKA compaction to keep peaks bounded, got {compacted_sessions}/16"
        assert max_effective_images <= 6
