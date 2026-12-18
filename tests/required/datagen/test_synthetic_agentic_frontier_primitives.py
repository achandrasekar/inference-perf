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
"""Unit tests for synthetic_agentic frontier primitives and swarm review fixes."""

from types import SimpleNamespace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from inference_perf.apis.chat import ChatMessage
from inference_perf.apis.image_parts import DEFAULT_OMITTED_IMAGE_PLACEHOLDER, is_image_part
from inference_perf.config import APIConfig, APIType, CustomTokenizerConfig, DataConfig, DataGenType
from inference_perf.config.common import Distribution
from inference_perf.config.datagen.multimodal import (
    ImageDatagenConfig,
    Resolution,
    ResolutionPreset,
    WeightedResolution,
)
from inference_perf.config.datagen.replay import (
    ContextCompactionConfig,
    SyntheticAgenticConfig,
    SyntheticAgenticImageAttachment,
    SyntheticAgenticMultimodalConfig,
    SystemHeadScope,
    estimate_image_tokens,
)
from inference_perf.datagen.replay.replay_graph_session_datagen import SessionChatCompletionAPIData
from inference_perf.datagen.replay.replay_graph_types import ReplayGraph
from inference_perf.datagen.synthetic_agentic.synthetic_agentic_datagen import (
    SyntheticAgenticDataGenerator,
    _accumulated_wire_tokens,
    _image_dimensions_from_part,
    build_graph_for_session,
)
from inference_perf.datagen.synthetic_agentic.synthetic_themes import GENERIC_THEME, load_theme
from inference_perf.payloads import ImageRepresentation
from inference_perf.utils.custom_tokenizer import CustomTokenizer


class _FakeCustomTokenizer(CustomTokenizer):
    """Minimal whitespace CustomTokenizer subclass avoiding network access."""

    def __init__(self) -> None:
        pass

    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())


# Build a real CustomTokenizer backed by a 32,768-capped HF tokenizer mock.
# Input: none. Expected: CustomTokenizer whose count_tokens clips at 32768 while count_tokens_unbounded stays uncapped.
def _capped_32k_tokenizer() -> CustomTokenizer:
    fake_hf = MagicMock()
    fake_hf.model_max_length = 32_768
    fake_hf.backend_tokenizer = None
    fake_hf.side_effect = lambda text, add_special_tokens=True, verbose=True: SimpleNamespace(
        input_ids=list(range(len(text.split())))
    )
    fake_hf.encode.side_effect = lambda text, truncation=True, add_special_tokens=False: (
        list(range(min(len(text.split()), 32_768))) if truncation else list(range(len(text.split())))
    )
    with patch("inference_perf.utils.custom_tokenizer.AutoTokenizer") as mock_auto:
        mock_auto.from_pretrained.return_value = fake_hf
        return CustomTokenizer(CustomTokenizerConfig(pretrained_model_name_or_path="stub/qwen-32k"))


# Create a lightweight whitespace CustomTokenizer stub without touching HuggingFace Hub.
# Input: none. Expected: CustomTokenizer-compatible instance returning word counts.
def _fake_tokenizer() -> CustomTokenizer:
    return _FakeCustomTokenizer()


# Count total image parts across all messages in one GraphEvent.
# Input: sequence of message mappings. Expected: integer count of image_url content parts.
def _count_event_images(messages: Sequence[Mapping[str, object]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            total += sum(1 for part in content if is_image_part(part))
    return total


# Count total image parts across ChatMessage objects materialized for wire dispatch.
# Input: sequence of ChatMessage objects. Expected: integer count of image_url content parts.
def _count_chat_images(messages: Sequence[ChatMessage]) -> int:
    total = 0
    for msg in messages:
        if isinstance(msg.content, list):
            total += sum(1 for part in msg.content if is_image_part(part))
    return total


# Decode (width, height) pairs for every image part across a ReplayGraph.
# Input: ReplayGraph. Expected: list of (width, height) tuples for all image_url parts.
def _collect_graph_image_dims(graph: ReplayGraph) -> List[Tuple[int, int]]:
    dims: List[Tuple[int, int]] = []
    for ev in graph.events.values():
        for msg in ev.call.messages:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, Mapping) and is_image_part(part):
                        dims.append(_image_dimensions_from_part(part))
    return dims


# Verify cursor math on every event in a ReplayGraph that defines input_segments.
# Input: ReplayGraph. Expected: sum(seg.message_count) == len(event.call.messages) for every segmented event.
def _assert_segment_invariants(graph: ReplayGraph) -> None:
    for eid, ev in graph.events.items():
        if ev.call.input_segments:
            seg_total = sum(seg.message_count for seg in ev.call.input_segments)
            assert seg_total == len(ev.call.messages), f"{eid}: seg_total={seg_total} != msgs={len(ev.call.messages)}"


# tool_result_tokens pads role:tool results with domain filler to approach the target token count.
# Input: fixed tool_result_tokens=220 vs omitted. Expected: padded tool result has >= 180 words and > baseline.
def test_tool_result_tokens_pads_tool_observations() -> None:
    tok = _fake_tokenizer()
    base_cfg = SyntheticAgenticConfig(
        num_sessions=1,
        theme_mix={"generic": 1.0},
        input_tokens_per_turn=Distribution(type="fixed", mean=80),
        output_tokens_per_turn=Distribution(type="fixed", mean=40),
        tool_loop_depth=Distribution(type="fixed", mean=2),
    )
    sized_cfg = SyntheticAgenticConfig(
        num_sessions=1,
        theme_mix={"generic": 1.0},
        input_tokens_per_turn=Distribution(type="fixed", mean=80),
        output_tokens_per_turn=Distribution(type="fixed", mean=40),
        tool_loop_depth=Distribution(type="fixed", mean=2),
        tool_result_tokens=Distribution(type="fixed", mean=220),
    )
    g_base = build_graph_for_session(base_cfg, GENERIC_THEME, tok, 0)
    g_sized = build_graph_for_session(sized_cfg, GENERIC_THEME, tok, 0)

    base_tool_msgs = [m for m in g_base.events["synthN0:r0:t0"].call.messages if m.get("role") == "tool"]
    sized_tool_msgs = [m for m in g_sized.events["synthN0:r0:t0"].call.messages if m.get("role") == "tool"]
    assert len(base_tool_msgs) == 1 and len(sized_tool_msgs) == 1
    base_len = tok.count_tokens(str(base_tool_msgs[0]["content"]))
    sized_len = tok.count_tokens(str(sized_tool_msgs[0]["content"]))
    assert sized_len >= 180
    assert sized_len > base_len


# validate_max_model_len accounts for large tool_result_tokens ceilings and uses accurate breakdown wording.
# Input: tool_result_tokens=5000 with max_model_len=8000 and tool_loop_depth=2. Expected: ValidationError mentioning tool_result.
def test_tool_result_tokens_checked_by_max_model_len() -> None:
    with pytest.raises(ValidationError, match=r"tool_result\(5000\)"):
        SyntheticAgenticConfig(
            num_sessions=1,
            theme_mix={"generic": 1.0},
            input_tokens_per_turn=Distribution(type="fixed", mean=200),
            output_tokens_per_turn=Distribution(type="fixed", mean=100),
            tool_loop_depth=Distribution(type="fixed", mean=2),
            tool_result_tokens=Distribution(type="fixed", mean=5000),
            max_model_len=8000,
        )


# Multimodal user_followup keeps compile-time segments append-only and delegates max_retained_images to runtime GraphCall.
# Input: tool_loop_depth=4, max_retained_images=2, 32x24 JPEG screenshots.
# Expected: deterministic JPEG URLs, append-only [shared, output, unique] segments, max_retained_images=2 on every GraphCall.
def test_multimodal_user_followup_delegates_retention_to_runtime() -> None:
    tok = _fake_tokenizer()
    cfg = SyntheticAgenticConfig(
        num_sessions=1,
        theme_mix={"generic": 1.0},
        input_tokens_per_turn=Distribution(type="fixed", mean=60),
        output_tokens_per_turn=Distribution(type="fixed", mean=30),
        tool_loop_depth=Distribution(type="fixed", mean=4),
        multimodal=SyntheticAgenticMultimodalConfig(
            image=ImageDatagenConfig(
                count=Distribution(type="fixed", mean=1),
                resolutions=Resolution(width=32, height=24),
                representation=ImageRepresentation.JPEG,
            ),
            max_retained_images=2,
            attachment=SyntheticAgenticImageAttachment.USER_FOLLOWUP,
        ),
    )
    graph = build_graph_for_session(cfg, GENERIC_THEME, tok, 0)
    graph_repeat = build_graph_for_session(cfg, GENERIC_THEME, tok, 0)
    _assert_segment_invariants(graph)

    # Determinism: identical config + session_index emits identical image payloads.
    assert graph.events["synthN0:r0:t3"].call.messages == graph_repeat.events["synthN0:r0:t3"].call.messages

    # Compile-time transcripts remain append-only so runtime substitution keeps live outputs intact;
    # every GraphCall advertises max_retained_images=2 for runtime retention.
    for ev in graph.events.values():
        assert ev.call.max_retained_images == 2
    for step_id in ("synthN0:r0:t0", "synthN0:r0:t1", "synthN0:r0:t2", "synthN0:r0:t3"):
        segs = graph.events[step_id].call.input_segments
        assert [s.type for s in segs] == ["shared", "output", "unique"]
    assert _count_event_images(graph.events["synthN0:r0:principal"].call.messages) == 1
    assert _count_event_images(graph.events["synthN0:r0:t3"].call.messages) == 5

    # Verify JPEG data URLs emitted.
    t3_urls = [
        part["image_url"]["url"]
        for m in graph.events["synthN0:r0:t3"].call.messages
        if isinstance(m.get("content"), list)
        for part in m["content"]
        if isinstance(part, dict) and part.get("type") == "image_url"
    ]
    assert len(t3_urls) == 5
    assert all(url.startswith("data:image/jpeg;base64,") for url in t3_urls)


# End-to-end runtime image retention preserves live assistant answers and never leaks PLACEHOLDER_PRIOR_ANSWER on the wire.
# Input: 3-turn multimodal USER session with max_retained_images=2 run through SessionChatCompletionAPIData substitution.
# Expected: turn 2 retains <=2 images, replaces turn-0 image with placeholder, preserves live answers, no PLACEHOLDER_PRIOR_ANSWER.
async def test_multimodal_runtime_retention_preserves_live_assistant_answers() -> None:
    tok = _fake_tokenizer()
    data_cfg = DataConfig(
        type=DataGenType.SyntheticAgentic,
        synthetic_agentic=SyntheticAgenticConfig(
            num_sessions=1,
            theme_mix={"generic": 1.0},
            turns_per_session=Distribution(type="fixed", mean=3),
            tool_loop_depth=Distribution(type="fixed", mean=0),
            input_tokens_per_turn=Distribution(type="fixed", mean=30),
            output_tokens_per_turn=Distribution(type="fixed", mean=20),
            shared_system_prompt_len=30,
            user_think_time_sec=Distribution(type="fixed", mean=0),
            multimodal=SyntheticAgenticMultimodalConfig(
                image=ImageDatagenConfig(resolutions=Resolution(width=16, height=16)),
                max_retained_images=2,
                attachment=SyntheticAgenticImageAttachment.USER,
            ),
        ),
    )
    gen = SyntheticAgenticDataGenerator(APIConfig(type=APIType.Chat), data_cfg, tok)
    lazy_items = list(gen.get_session_events(0))
    assert len(lazy_items) == 3

    materialized: List[SessionChatCompletionAPIData] = []
    for item in lazy_items:
        item.session_id = "synthN0"
        api_data = gen.load_lazy_data(item)
        assert isinstance(api_data, SessionChatCompletionAPIData)
        materialized.append(api_data)

    # Round 0 -> record live assistant answer.
    r0, r1, r2 = materialized
    assert r2.max_retained_images == 2
    assert [s.type for s in r2.input_segments] == ["shared", "output", "unique"]

    await r0.wait_for_predecessors_and_substitute()
    assert _count_chat_images(r0.messages) == 1
    r0.registry.record(
        r0.event_id,
        "LIVE_ASSISTANT_ANSWER_R0",
        r0.messages,
        output_message={"role": "assistant", "content": "LIVE_ASSISTANT_ANSWER_R0"},
    )

    # Round 1 -> sees live R0 answer + 2 images.
    await r1.wait_for_predecessors_and_substitute()
    assert _count_chat_images(r1.messages) == 2
    assert any(m.role == "assistant" and m.content == "LIVE_ASSISTANT_ANSWER_R0" for m in r1.messages)
    r1.registry.record(
        r1.event_id,
        "LIVE_ASSISTANT_ANSWER_R1",
        r1.messages,
        output_message={"role": "assistant", "content": "LIVE_ASSISTANT_ANSWER_R1"},
    )

    # Round 2 -> 3rd image exceeds window=2, so round-0 image is replaced at runtime while both live answers survive intact.
    await r2.wait_for_predecessors_and_substitute()
    assert _count_chat_images(r2.messages) == 2
    assistant_contents = [m.content for m in r2.messages if m.role == "assistant"]
    assert "LIVE_ASSISTANT_ANSWER_R0" in assistant_contents
    assert "LIVE_ASSISTANT_ANSWER_R1" in assistant_contents
    for msg in r2.messages:
        assert "PLACEHOLDER_PRIOR_ANSWER" not in str(msg.content)
    r0_user_parts = r2.messages[1].content
    assert isinstance(r0_user_parts, list)
    assert any(isinstance(part, dict) and part.get("text") == DEFAULT_OMITTED_IMAGE_PLACEHOLDER for part in r0_user_parts)


# Multimodal tool attachment embeds images directly inside role:tool result messages, while user attachment keeps them on user turns only.
# Input: attachment=TOOL and attachment=USER configs. Expected: tool messages hold image_url under TOOL; only user turns hold image_url under USER.
def test_multimodal_tool_and_user_attachment_modes() -> None:
    tok = _fake_tokenizer()
    tool_cfg = SyntheticAgenticConfig(
        num_sessions=1,
        theme_mix={"generic": 1.0},
        input_tokens_per_turn=Distribution(type="fixed", mean=50),
        output_tokens_per_turn=Distribution(type="fixed", mean=30),
        tool_loop_depth=Distribution(type="fixed", mean=2),
        multimodal=SyntheticAgenticMultimodalConfig(
            image=ImageDatagenConfig(resolutions=ResolutionPreset.P360),
            attachment=SyntheticAgenticImageAttachment.TOOL,
        ),
    )
    user_cfg = SyntheticAgenticConfig(
        num_sessions=1,
        theme_mix={"generic": 1.0},
        turns_per_session=Distribution(type="fixed", mean=2),
        input_tokens_per_turn=Distribution(type="fixed", mean=50),
        output_tokens_per_turn=Distribution(type="fixed", mean=30),
        tool_loop_depth=Distribution(type="fixed", mean=1),
        multimodal=SyntheticAgenticMultimodalConfig(
            image=ImageDatagenConfig(resolutions=Resolution(width=16, height=16)),
            attachment=SyntheticAgenticImageAttachment.USER,
        ),
    )
    g_tool = build_graph_for_session(tool_cfg, GENERIC_THEME, tok, 0)
    g_user = build_graph_for_session(user_cfg, GENERIC_THEME, tok, 0)
    _assert_segment_invariants(g_tool)
    _assert_segment_invariants(g_user)

    tool_role_msgs = [m for m in g_tool.events["synthN0:r0:t0"].call.messages if m.get("role") == "tool"]
    assert _count_event_images(tool_role_msgs) == 1

    user_tool_msgs = [m for m in g_user.events["synthN0:r0:t0"].call.messages if m.get("role") == "tool"]
    assert _count_event_images(user_tool_msgs) == 0
    assert _count_event_images(g_user.events["synthN0:r1:principal"].call.messages) == 2


# Context compaction triggers cleanly on multimodal sessions and drops accumulated images on compaction rounds.
# Input: 3 turns, tool_loop_depth=0, multimodal 720p PNGs, compaction trigger=1400, target=120.
# Expected: compacted round resets to empty input_segments with only 1 fresh image.
def test_multimodal_compaction_resets_accumulated_images() -> None:
    tok = _fake_tokenizer()
    cfg = SyntheticAgenticConfig(
        num_sessions=1,
        theme_mix={"generic": 1.0},
        turns_per_session=Distribution(type="fixed", mean=3),
        input_tokens_per_turn=Distribution(type="fixed", mean=100),
        output_tokens_per_turn=Distribution(type="fixed", mean=40),
        tool_loop_depth=Distribution(type="fixed", mean=0),
        shared_system_prompt_len=100,
        multimodal=SyntheticAgenticMultimodalConfig(
            image=ImageDatagenConfig(resolutions=ResolutionPreset.P720),
            attachment=SyntheticAgenticImageAttachment.USER,
        ),
        context_compaction=ContextCompactionConfig(
            trigger_tokens=Distribution(type="fixed", mean=1400),
            target_tokens=Distribution(type="fixed", mean=120),
        ),
    )
    graph = build_graph_for_session(cfg, GENERIC_THEME, tok, 0)
    _assert_segment_invariants(graph)
    # Round 1 principal should compact (input_segments empty -> fresh turn with only 1 image).
    r1_principal = graph.events["synthN0:r1:principal"]
    assert r1_principal.call.input_segments == []
    assert _count_event_images(r1_principal.call.messages) == 1


# Mid-loop compaction on a multimodal tool loop drops pre-compaction screenshots while keeping the current step's image.
# Input: turns_per_session=1, tool_loop_depth=4, 720p USER_FOLLOWUP screenshots, trigger=2500, target=80.
# Expected: compacted :tN step has empty input_segments, retains only the latest step screenshot (1 image), no role:tool msgs.
def test_mid_loop_multimodal_compaction_keeps_latest_step_image() -> None:
    tok = _fake_tokenizer()
    cfg = SyntheticAgenticConfig(
        num_sessions=1,
        theme_mix={"generic": 1.0},
        turns_per_session=Distribution(type="fixed", mean=1),
        tool_loop_depth=Distribution(type="fixed", mean=4),
        tool_catalog_size_per_agent=Distribution(type="fixed", mean=2),
        input_tokens_per_turn=Distribution(type="fixed", mean=40),
        output_tokens_per_turn=Distribution(type="fixed", mean=20),
        shared_system_prompt_len=40,
        multimodal=SyntheticAgenticMultimodalConfig(
            image=ImageDatagenConfig(resolutions=ResolutionPreset.P720),
            attachment=SyntheticAgenticImageAttachment.USER_FOLLOWUP,
        ),
        context_compaction=ContextCompactionConfig(
            trigger_tokens=Distribution(type="fixed", mean=2500),
            target_tokens=Distribution(type="fixed", mean=80),
        ),
    )
    graph = build_graph_for_session(cfg, GENERIC_THEME, tok, 0)
    _assert_segment_invariants(graph)
    compacted = [t for t in range(4) if graph.events[f"synthN0:r0:t{t}"].call.input_segments == []]
    assert compacted
    first_c = graph.events[f"synthN0:r0:t{compacted[0]}"]
    assert _count_event_images(first_c.call.messages) == 1
    assert not any(m.get("role") == "tool" for m in first_c.call.messages)


# Mid-loop compaction fires inside a single-turn deep tool loop producing a sawtooth prompt-size curve.
# Input: turns_per_session=1, tool_loop_depth=12, tool_result_tokens=200, trigger=1150, target=100.
# Expected: multiple :tN steps compact (empty input_segments, system head + summary user msg, causal pred + wait_ms kept).
def test_mid_loop_compaction_fires_on_single_turn_deep_tool_loop() -> None:
    tok = _fake_tokenizer()

    # Build a single-turn deep tool-loop config with optional context compaction.
    # Input: optional ContextCompactionConfig. Expected: SyntheticAgenticConfig with 12-step loop.
    def _deep_loop_cfg(compaction: Optional[ContextCompactionConfig]) -> SyntheticAgenticConfig:
        return SyntheticAgenticConfig(
            num_sessions=1,
            theme_mix={"generic": 1.0},
            turns_per_session=Distribution(type="fixed", mean=1),
            tool_loop_depth=Distribution(type="fixed", mean=12),
            tool_catalog_size_per_agent=Distribution(type="fixed", mean=4),
            input_tokens_per_turn=Distribution(type="fixed", mean=60),
            output_tokens_per_turn=Distribution(type="fixed", mean=40),
            tool_result_tokens=Distribution(type="fixed", mean=200),
            tool_call_latency_sec=Distribution(type="fixed", mean=2),
            shared_system_prompt_len=80,
            context_compaction=compaction,
        )

    cfg_no_compact = _deep_loop_cfg(None)
    cfg_compact = _deep_loop_cfg(
        ContextCompactionConfig(
            trigger_tokens=Distribution(type="fixed", mean=1150),
            target_tokens=Distribution(type="fixed", mean=100),
        )
    )
    g_no_compact = build_graph_for_session(cfg_no_compact, GENERIC_THEME, tok, 0)
    g_compact = build_graph_for_session(cfg_compact, GENERIC_THEME, tok, 0)
    _assert_segment_invariants(g_no_compact)
    _assert_segment_invariants(g_compact)

    # Without compaction, every tool step grows cleanly via shared+output+unique.
    for t in range(12):
        assert [s.type for s in g_no_compact.events[f"synthN0:r0:t{t}"].call.input_segments] == [
            "shared",
            "output",
            "unique",
        ]

    # With compaction, multiple mid-loop steps reset to fresh compacted prompts while preserving causal ordering.
    compacted_steps = [t for t in range(12) if g_compact.events[f"synthN0:r0:t{t}"].call.input_segments == []]
    assert len(compacted_steps) >= 2
    root_head = g_compact.events["synthN0:r0:principal"].call.messages[0]
    for t in compacted_steps:
        ev = g_compact.events[f"synthN0:r0:t{t}"]
        expected_pred = "synthN0:r0:principal" if t == 0 else f"synthN0:r0:t{t - 1}"
        assert ev.predecessor_event_ids == [expected_pred]
        assert ev.wait_ms == 2000
        assert ev.call.messages[0] == root_head
        assert ev.call.messages[1]["role"] == "user"
        assert "Summary of prior context:" in str(ev.call.messages[1]["content"])
        assert not any(m.get("role") == "tool" for m in ev.call.messages)
        if t + 1 < 12 and (t + 1) not in compacted_steps:
            next_ev = g_compact.events[f"synthN0:r0:t{t + 1}"]
            assert [s.type for s in next_ev.call.input_segments] == ["shared", "output", "unique"]
            assert next_ev.call.input_segments[0].source_event_id == f"synthN0:r0:t{t}"


# Compaction uses count_tokens_unbounded so tokenizers with model_max_length=32768 still trigger >=48k compaction.
# Input: _Capped32kCustomTokenizer, trigger_tokens=48000, tool_result_tokens=20000, tool_loop_depth=4.
# Expected: count_tokens clips at 32768 while _accumulated_wire_tokens exceeds 48000 and mid-loop compaction fires.
def test_compaction_uses_unbounded_token_counting_past_32k_cap() -> None:
    tok = _capped_32k_tokenizer()
    big_text = " ".join(["token"] * 50_000)
    assert tok.count_tokens(big_text) == 32_768
    assert _accumulated_wire_tokens(tok, [{"role": "user", "content": big_text}], []) == 50_000

    cfg = SyntheticAgenticConfig(
        num_sessions=1,
        theme_mix={"generic": 1.0},
        turns_per_session=Distribution(type="fixed", mean=1),
        tool_loop_depth=Distribution(type="fixed", mean=4),
        tool_catalog_size_per_agent=Distribution(type="fixed", mean=2),
        input_tokens_per_turn=Distribution(type="fixed", mean=15_000),
        output_tokens_per_turn=Distribution(type="fixed", mean=100),
        tool_result_tokens=Distribution(type="fixed", mean=20_000),
        shared_system_prompt_len=200,
        context_compaction=ContextCompactionConfig(
            trigger_tokens=Distribution(type="fixed", mean=48_000),
            target_tokens=Distribution(type="fixed", mean=500),
        ),
    )
    graph = build_graph_for_session(cfg, GENERIC_THEME, tok, 0)
    _assert_segment_invariants(graph)
    compacted_steps = [t for t in range(4) if graph.events[f"synthN0:r0:t{t}"].call.input_segments == []]
    assert compacted_steps, "expected mid-loop compaction above 32k model_max_length cap"


# system_head_scope controls cross-session prefix sharing across session, theme, and global scopes.
# Input: two sessions of code_change_task and one of generic across SESSION, THEME, and GLOBAL scopes.
# Expected: SESSION differs per session; THEME shares head+tool catalog per theme; GLOBAL shares head across themes.
def test_system_head_scope_session_theme_and_global() -> None:
    tok = _fake_tokenizer()
    code_theme = load_theme("code_change_task")

    # Build a synthetic_agentic config parameterized by system_head_scope.
    # Input: SystemHeadScope enum value. Expected: SyntheticAgenticConfig with uniform tool catalog size 6..14.
    def _scope_cfg(scope: SystemHeadScope) -> SyntheticAgenticConfig:
        return SyntheticAgenticConfig(
            num_sessions=2,
            theme_mix={"code_change_task": 1.0},
            input_tokens_per_turn=Distribution(type="fixed", mean=60),
            output_tokens_per_turn=Distribution(type="fixed", mean=30),
            tool_loop_depth=Distribution(type="fixed", mean=1),
            tool_catalog_size_per_agent=Distribution(type="uniform", min=6, max=14),
            shared_system_prompt_len=300,
            system_head_scope=scope,
        )

    cfg_session = _scope_cfg(SystemHeadScope.SESSION)
    g_s0 = build_graph_for_session(cfg_session, code_theme, tok, 0)
    g_s1 = build_graph_for_session(cfg_session, code_theme, tok, 1)
    assert (
        g_s0.events["synthN0:r0:principal"].call.messages[0]["content"]
        != g_s1.events["synthN1:r0:principal"].call.messages[0]["content"]
    )

    cfg_theme = _scope_cfg(SystemHeadScope.THEME)
    g_t0 = build_graph_for_session(cfg_theme, code_theme, tok, 0)
    g_t1 = build_graph_for_session(cfg_theme, code_theme, tok, 1)
    g_t_generic = build_graph_for_session(cfg_theme, GENERIC_THEME, tok, 0)
    assert (
        g_t0.events["synthN0:r0:principal"].call.messages[0]["content"]
        == g_t1.events["synthN1:r0:principal"].call.messages[0]["content"]
    )
    assert (
        g_t0.events["synthN0:r0:principal"].call.tool_definitions == g_t1.events["synthN1:r0:principal"].call.tool_definitions
    )
    # User turns still vary per session, and distinct themes keep distinct system heads.
    assert (
        g_t0.events["synthN0:r0:principal"].call.messages[1]["content"]
        != g_t1.events["synthN1:r0:principal"].call.messages[1]["content"]
    )
    assert (
        g_t0.events["synthN0:r0:principal"].call.messages[0]["content"]
        != g_t_generic.events["synthN0:r0:principal"].call.messages[0]["content"]
    )

    cfg_global = _scope_cfg(SystemHeadScope.GLOBAL)
    g_g_code = build_graph_for_session(cfg_global, code_theme, tok, 0)
    g_g_generic = build_graph_for_session(cfg_global, GENERIC_THEME, tok, 1)
    assert (
        g_g_code.events["synthN0:r0:principal"].call.messages[0]["content"]
        == g_g_generic.events["synthN1:r0:principal"].call.messages[0]["content"]
    )
    assert (
        g_g_code.events["synthN0:r0:principal"].call.tool_definitions
        != g_g_generic.events["synthN1:r0:principal"].call.tool_definitions
    )


# Resolution-based visual token estimation scales with resolution and is enforced by validate_max_model_len.
# Input: 1920x1080, 1280x720, and 412x915 resolutions; max_model_len checks with and without max_retained_images.
# Expected: 1920x1080 > 1280x720 > 412x915 tokens, wire estimate respects max_retained_images, max_model_len rejects overflow.
def test_resolution_based_visual_token_estimation_and_max_model_len() -> None:
    tok = _fake_tokenizer()
    t_1080 = estimate_image_tokens(1920, 1080)
    t_720 = estimate_image_tokens(1280, 720)
    t_mobile = estimate_image_tokens(412, 915)
    assert t_1080 > t_720 > t_mobile
    assert (t_1080, t_720, t_mobile) == (2645, 1176, 481)

    # Compute accumulated wire tokens for a 2-step multimodal session at a given resolution and retention window.
    # Input: Resolution and optional max_retained_images cap. Expected: integer wire token estimate.
    def _single_turn_wire_tokens(res: Resolution, window: Optional[int] = None) -> int:
        mm = SyntheticAgenticMultimodalConfig(
            image=ImageDatagenConfig(resolutions=res),
            max_retained_images=window,
            attachment=SyntheticAgenticImageAttachment.USER_FOLLOWUP,
        )
        cfg = SyntheticAgenticConfig(
            num_sessions=1,
            theme_mix={"generic": 1.0},
            input_tokens_per_turn=Distribution(type="fixed", mean=40),
            output_tokens_per_turn=Distribution(type="fixed", mean=20),
            tool_loop_depth=Distribution(type="fixed", mean=2),
            shared_system_prompt_len=20,
            multimodal=mm,
        )
        g = build_graph_for_session(cfg, GENERIC_THEME, tok, 0)
        return _accumulated_wire_tokens(tok, g.events["synthN0:r0:t1"].call.messages, [], multimodal_cfg=mm)

    w_1080 = _single_turn_wire_tokens(Resolution(width=1920, height=1080))
    w_720 = _single_turn_wire_tokens(Resolution(width=1280, height=720))
    w_mobile = _single_turn_wire_tokens(Resolution(width=412, height=915))
    w_1080_capped = _single_turn_wire_tokens(Resolution(width=1920, height=1080), window=1)
    assert w_1080 > w_720 > w_mobile
    assert w_1080 - w_1080_capped == 2 * t_1080

    # validate_max_model_len rejects un-capped 1080p multi-step config and accepts it when max_retained_images=1 caps visual tokens.
    with pytest.raises(ValidationError, match="images"):
        SyntheticAgenticConfig(
            num_sessions=1,
            theme_mix={"generic": 1.0},
            input_tokens_per_turn=Distribution(type="fixed", mean=100),
            output_tokens_per_turn=Distribution(type="fixed", mean=50),
            tool_loop_depth=Distribution(type="fixed", mean=5),
            tool_catalog_size_per_agent=Distribution(type="fixed", mean=2),
            shared_system_prompt_len=100,
            max_model_len=8000,
            multimodal=SyntheticAgenticMultimodalConfig(
                image=ImageDatagenConfig(resolutions=ResolutionPreset.P1080),
                attachment=SyntheticAgenticImageAttachment.USER_FOLLOWUP,
            ),
        )

    capped_cfg = SyntheticAgenticConfig(
        num_sessions=1,
        theme_mix={"generic": 1.0},
        input_tokens_per_turn=Distribution(type="fixed", mean=100),
        output_tokens_per_turn=Distribution(type="fixed", mean=50),
        tool_loop_depth=Distribution(type="fixed", mean=5),
        tool_catalog_size_per_agent=Distribution(type="fixed", mean=2),
        shared_system_prompt_len=100,
        max_model_len=8000,
        multimodal=SyntheticAgenticMultimodalConfig(
            image=ImageDatagenConfig(resolutions=ResolutionPreset.P1080),
            max_retained_images=1,
            attachment=SyntheticAgenticImageAttachment.USER_FOLLOWUP,
        ),
    )
    assert capped_cfg.max_model_len == 8000


# pin_resolution_per_session keeps (width, height) constant across all steps of a session when True, and varies when False.
# Input: 50/50 weighted resolutions (40x30 vs 24x16) over tool_loop_depth=8.
# Expected: pinned sessions emit 1 resolution each (with both seen across sessions); unpinned sessions mix resolutions.
def test_pin_resolution_per_session() -> None:
    tok = _fake_tokenizer()
    weighted = [
        WeightedResolution(resolution=Resolution(width=40, height=30), weight=0.5),
        WeightedResolution(resolution=Resolution(width=24, height=16), weight=0.5),
    ]
    pinned_cfg = SyntheticAgenticConfig(
        num_sessions=10,
        theme_mix={"generic": 1.0},
        input_tokens_per_turn=Distribution(type="fixed", mean=40),
        output_tokens_per_turn=Distribution(type="fixed", mean=20),
        tool_loop_depth=Distribution(type="fixed", mean=8),
        multimodal=SyntheticAgenticMultimodalConfig(
            image=ImageDatagenConfig(resolutions=weighted),
            pin_resolution_per_session=True,
        ),
    )
    session_resolutions = set()
    for s_idx in range(10):
        g = build_graph_for_session(pinned_cfg, GENERIC_THEME, tok, s_idx)
        dims = set(_collect_graph_image_dims(g))
        assert len(dims) == 1, f"session {s_idx} flipped resolutions mid-session: {dims}"
        session_resolutions.update(dims)
    assert session_resolutions == {(40, 30), (24, 16)}

    unpinned_cfg = SyntheticAgenticConfig(
        num_sessions=2,
        theme_mix={"generic": 1.0},
        input_tokens_per_turn=Distribution(type="fixed", mean=40),
        output_tokens_per_turn=Distribution(type="fixed", mean=20),
        tool_loop_depth=Distribution(type="fixed", mean=8),
        multimodal=SyntheticAgenticMultimodalConfig(
            image=ImageDatagenConfig(resolutions=weighted),
            pin_resolution_per_session=False,
        ),
    )
    g_unpinned = build_graph_for_session(unpinned_cfg, GENERIC_THEME, tok, 0)
    assert set(_collect_graph_image_dims(g_unpinned)) == {(40, 30), (24, 16)}


# image_probability=0.5 attaches screenshots on a deterministic proper subset of eligible steps.
# Input: tool_loop_depth=16, image_probability=0.5. Expected: 0 < attached_images < 17, deterministic across runs, bounds enforced.
def test_image_probability_attaches_deterministic_subset() -> None:
    tok = _fake_tokenizer()
    cfg = SyntheticAgenticConfig(
        num_sessions=1,
        theme_mix={"generic": 1.0},
        input_tokens_per_turn=Distribution(type="fixed", mean=40),
        output_tokens_per_turn=Distribution(type="fixed", mean=20),
        tool_loop_depth=Distribution(type="fixed", mean=16),
        multimodal=SyntheticAgenticMultimodalConfig(
            image=ImageDatagenConfig(resolutions=Resolution(width=16, height=16)),
            image_probability=0.5,
        ),
    )
    g1 = build_graph_for_session(cfg, GENERIC_THEME, tok, 0)
    g2 = build_graph_for_session(cfg, GENERIC_THEME, tok, 0)
    _assert_segment_invariants(g1)

    total_attached = _count_event_images(g1.events["synthN0:r0:t15"].call.messages)
    assert 0 < total_attached < 17
    assert g1.events["synthN0:r0:t15"].call.messages == g2.events["synthN0:r0:t15"].call.messages

    with pytest.raises(ValidationError):
        SyntheticAgenticMultimodalConfig(image_probability=0.0)
    with pytest.raises(ValidationError):
        SyntheticAgenticMultimodalConfig(image_probability=1.1)


# include_subagents=False keeps sub-agents image-free on both principal and tool steps; True attaches images to sub-agents too.
# Input: fanout_probability=1.0, max_depth=1, tool_loop_depth=2 with include_subagents=False vs True.
# Expected: 0 images on all sub-agent events when False; >0 images on sub-agent principal and tool steps when True.
def test_include_subagents_controls_subagent_image_attachment() -> None:
    tok = _fake_tokenizer()

    # Build a fan-out multimodal config parameterized by include_subagents.
    # Input: include_subagents boolean. Expected: SyntheticAgenticConfig spawning 2 depth-1 sub-agents.
    def _subagent_mm_cfg(include_subagents: bool) -> SyntheticAgenticConfig:
        return SyntheticAgenticConfig(
            num_sessions=1,
            theme_mix={"generic": 1.0},
            fanout_probability=1.0,
            max_depth=1,
            sub_agents_per_spawn=Distribution(type="fixed", mean=2),
            tool_loop_depth=Distribution(type="fixed", mean=2),
            input_tokens_per_turn=Distribution(type="fixed", mean=40),
            output_tokens_per_turn=Distribution(type="fixed", mean=20),
            multimodal=SyntheticAgenticMultimodalConfig(
                image=ImageDatagenConfig(resolutions=Resolution(width=16, height=16)),
                include_subagents=include_subagents,
            ),
        )

    cfg_root_only = _subagent_mm_cfg(False)
    cfg_with_subs = _subagent_mm_cfg(True)
    g_root_only = build_graph_for_session(cfg_root_only, GENERIC_THEME, tok, 0)
    g_with_subs = build_graph_for_session(cfg_with_subs, GENERIC_THEME, tok, 0)
    _assert_segment_invariants(g_root_only)
    _assert_segment_invariants(g_with_subs)

    sub_ids_off = [eid for eid in g_root_only.events if ":sub" in eid]
    assert sub_ids_off
    for eid in sub_ids_off:
        assert _count_event_images(g_root_only.events[eid].call.messages) == 0
    assert _count_event_images(g_root_only.events["synthN0:r0:principal"].call.messages) == 1

    sub_principals_on = [eid for eid in g_with_subs.events if ":sub" in eid and eid.endswith(":principal")]
    sub_turns_on = [eid for eid in g_with_subs.events if ":sub" in eid and ":t" in eid]
    assert sub_principals_on and sub_turns_on
    for eid in sub_principals_on:
        assert _count_event_images(g_with_subs.events[eid].call.messages) == 1
    for eid in sub_turns_on:
        assert _count_event_images(g_with_subs.events[eid].call.messages) >= 2


# Spawned sub-agents receive ::sa:d{depth}:sub{c} suffixes composed onto any active ::attempt:{k} suffix.
# Input: recursive fanout (max_depth=2) with attempts_per_session=1 and fanout (max_depth=1) with attempts_per_session=2.
# Expected: root keeps None / ::attempt:{k}; children carry ::sa:d1:sub{c}; grandchildren carry ::sa:d1:sub{c1}::sa:d2:sub{c2}.
def test_subagent_session_id_suffix_composition() -> None:
    tok = _fake_tokenizer()
    cfg_nested = SyntheticAgenticConfig(
        num_sessions=1,
        theme_mix={"generic": 1.0},
        fanout_probability=1.0,
        max_depth=2,
        sub_agents_per_spawn=Distribution(type="fixed", mean=2),
        tool_loop_depth=Distribution(type="fixed", mean=1),
        input_tokens_per_turn=Distribution(type="fixed", mean=30),
        output_tokens_per_turn=Distribution(type="fixed", mean=20),
        max_events_per_session=128,
    )
    g_nested = build_graph_for_session(cfg_nested, GENERIC_THEME, tok, 0)
    assert g_nested.isolate_branch_failures is False
    assert g_nested.events["synthN0:r0:principal"].call.session_id_suffix is None
    assert g_nested.events["synthN0:r0:d0:spawn"].call.session_id_suffix is None
    assert g_nested.events["synthN0:r0:d0:dispatch_ack"].call.session_id_suffix is None
    assert g_nested.events["synthN0:r0:d1:sub0:principal"].call.session_id_suffix == "::sa:d1:sub0"
    assert g_nested.events["synthN0:r0:d1:sub1:principal"].call.session_id_suffix == "::sa:d1:sub1"
    assert g_nested.events["synthN0:r0:d1:sub0:d2:sub1:principal"].call.session_id_suffix == "::sa:d1:sub0::sa:d2:sub1"

    cfg_attempts_fanout = SyntheticAgenticConfig(
        num_sessions=1,
        theme_mix={"generic": 1.0},
        attempts_per_session=2,
        fanout_probability=1.0,
        max_depth=1,
        sub_agents_per_spawn=Distribution(type="fixed", mean=2),
        tool_loop_depth=Distribution(type="fixed", mean=1),
        input_tokens_per_turn=Distribution(type="fixed", mean=30),
        output_tokens_per_turn=Distribution(type="fixed", mean=20),
    )
    g_af = build_graph_for_session(cfg_attempts_fanout, GENERIC_THEME, tok, 0)
    assert g_af.isolate_branch_failures is True
    assert g_af.events["synthN0:a0:r0:principal"].call.session_id_suffix == "::attempt:0"
    assert g_af.events["synthN0:a0:r0:d1:sub1:principal"].call.session_id_suffix == "::attempt:0::sa:d1:sub1"
    assert g_af.events["synthN0:a1:r0:d1:sub0:principal"].call.session_id_suffix == "::attempt:1::sa:d1:sub0"


# attempts_per_session > 1 emits K parallel root trajectories with identical initial prompts, distinct suffixes, and isolated branch failures.
# Input: attempts_per_session=4, tool_loop_depth=2.
# Expected: 4 root_event_ids, isolate_branch_failures=True, identical root messages, distinct ::attempt:{0..3} suffixes.
def test_attempts_per_session_parallel_shared_prefix_fanout() -> None:
    tok = _fake_tokenizer()
    cfg = SyntheticAgenticConfig(
        num_sessions=1,
        theme_mix={"generic": 1.0},
        input_tokens_per_turn=Distribution(type="fixed", mean=80),
        output_tokens_per_turn=Distribution(type="fixed", mean=40),
        tool_loop_depth=Distribution(type="fixed", mean=2),
        attempts_per_session=4,
    )
    graph = build_graph_for_session(cfg, GENERIC_THEME, tok, 0)
    _assert_segment_invariants(graph)

    assert graph.isolate_branch_failures is True
    assert len(graph.root_event_ids) == 4
    root_msgs = [graph.events[rid].call.messages for rid in graph.root_event_ids]
    assert all(msgs == root_msgs[0] for msgs in root_msgs[1:])

    suffixes = [graph.events[rid].call.session_id_suffix for rid in graph.root_event_ids]
    assert suffixes == ["::attempt:0", "::attempt:1", "::attempt:2", "::attempt:3"]

    # Every event in attempt k carries ::attempt:k and depends only on attempt k predecessors.
    by_attempt: Dict[str, List[str]] = {}
    for eid, ev in graph.events.items():
        suffix = ev.call.session_id_suffix
        assert suffix is not None and suffix.startswith("::attempt:")
        by_attempt.setdefault(suffix, []).append(eid)
        for pred in ev.predecessor_event_ids:
            assert graph.events[pred].call.session_id_suffix == suffix
    assert len(by_attempt) == 4


# SyntheticAgenticDataGenerator builds lazy sessions cleanly with the new frontier primitives wired end to end.
# Input: DataConfig with synthetic_agentic (tool_result_tokens + multimodal + attempts_per_session=2).
# Expected: session initializes and materializes SessionChatCompletionAPIData with request_session_id suffix, retention, and branch isolation.
def test_generator_materializes_frontier_primitives() -> None:
    tok = _fake_tokenizer()
    data_cfg = DataConfig(
        type=DataGenType.SyntheticAgentic,
        synthetic_agentic=SyntheticAgenticConfig(
            num_sessions=2,
            theme_mix={"generic": 1.0},
            input_tokens_per_turn=Distribution(type="fixed", mean=60),
            output_tokens_per_turn=Distribution(type="fixed", mean=30),
            tool_loop_depth=Distribution(type="fixed", mean=1),
            tool_result_tokens=Distribution(type="fixed", mean=120),
            attempts_per_session=2,
            multimodal=SyntheticAgenticMultimodalConfig(
                image=ImageDatagenConfig(resolutions=Resolution(width=16, height=16)),
                max_retained_images=2,
            ),
        ),
    )
    gen = SyntheticAgenticDataGenerator(APIConfig(type=APIType.Chat), data_cfg, tok)
    assert gen.get_session_count() == 2
    lazy_items = list(gen.get_session_events(0))
    assert len(lazy_items) == 4  # 2 attempts * (principal + t0)
    lazy_items[0].session_id = "synthN0"
    first_api_data = gen.load_lazy_data(lazy_items[0])
    assert isinstance(first_api_data, SessionChatCompletionAPIData)
    assert first_api_data.request_session_id == "synthN0::attempt:0"
    assert first_api_data.max_retained_images == 2
    assert first_api_data.isolate_branch_failures is True
