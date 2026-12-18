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
"""Unit tests for AgentTrajectoryReplayDataGenerator (ATIF, OpenAI/ShareGPT, multimodal GUI)."""

import gzip
import json
from pathlib import Path
from typing import Dict, List, Mapping, Sequence
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image as PILImage
from pydantic import ValidationError

from inference_perf.apis import InferenceInfo, RequestLifecycleMetric
from inference_perf.apis.image_parts import DEFAULT_OMITTED_IMAGE_PLACEHOLDER, is_image_part
from inference_perf.client.server_metrics.base import StageRuntimeInfo, StageStatus
from inference_perf.config import (
    APIConfig,
    APIType,
    AgentTrajectoryFormat,
    AgentTrajectoryReplayConfig,
    Config,
    DataConfig,
    DataGenType,
    LoadConfig,
    LoadType,
    ToolImageAttachment,
    TraceSessionReplayLoadStage,
)
from inference_perf.datagen.replay.agent_trajectory.common import (
    _coerce_non_negative_int,
    _extract_end_ts_ms,
    _load_record_at_locator,
    _sniff_image_mime,
)
from inference_perf.datagen.replay.agent_trajectory.generator import _record_has_turns
from inference_perf.datagen.replay.agent_trajectory_replay_datagen import (
    AgentTrajectoryReplayDataGenerator,
    TrajectoryFilterError,
    _bound_wait_ms,
    _coerce_positive_int,
    _iter_file_records,
    _normalize_content,
    _normalize_tool_calls,
    _normalize_tool_definitions,
    _parse_timestamp_ms,
    _resolve_image_part,
    compile_trajectory_record,
    detect_trajectory_format,
    sanitize_session_id,
)
from inference_perf.datagen.replay.replay_graph_session_datagen import (
    ReplayGraphSessionGeneratorBase,
    SessionChatCompletionAPIData,
)
from inference_perf.datagen.replay.replay_graph_types import ReplayGraph
from inference_perf.mediagen.synthesis import generate_png_bytes
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen.br.v0_2 import build_partial_report
from inference_perf.reportgen.br.v0_2.scenario import _SOURCES
from inference_perf.reportgen.br.v0_2.schema import LoadSource
from inference_perf.utils.custom_tokenizer import CustomTokenizer


class _FakeCustomTokenizer(CustomTokenizer):
    """Lightweight whitespace CustomTokenizer subclass avoiding network access."""

    def __init__(self) -> None:
        pass

    def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
        return len(text.split())


# Build a CustomTokenizer stub using _FakeCustomTokenizer.
# Input: none. Expected: CustomTokenizer counting whitespace-delimited words.
def _fake_tokenizer() -> CustomTokenizer:
    return _FakeCustomTokenizer()


# Count image_url parts across all messages in an event.
# Input: sequence of message mappings. Expected: integer count of image parts.
def _count_images(messages: Sequence[Mapping[str, object]]) -> int:
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            total += sum(1 for part in content if is_image_part(part))
    return total


# Verify every segmented event in a ReplayGraph satisfies sum(message_count) == len(messages).
# Input: ReplayGraph. Expected: passes with exact cursor alignment on every event.
def _assert_segment_alignment(graph: ReplayGraph) -> None:
    for eid, ev in graph.events.items():
        if ev.call.input_segments:
            assert sum(seg.message_count for seg in ev.call.input_segments) == len(ev.call.messages), eid


# Config validation rejects missing sources, multiple sources, inverted bounds, and invalid substitution combinations.
# Input: invalid AgentTrajectoryReplayConfig combinations including attempts_per_session > 1 + disable_output_substitution.
# Expected: ValidationError on each condition.
def test_config_validation_rules() -> None:
    with pytest.raises(ValidationError, match="Either trace_directory, trace_files, or hf_dataset_path"):
        AgentTrajectoryReplayConfig()

    with pytest.raises(ValidationError, match="Cannot specify multiple trace sources"):
        AgentTrajectoryReplayConfig(trace_directory="/tmp/a", trace_files=["/tmp/b.json"])

    with pytest.raises(ValidationError, match="min_output_tokens"):
        AgentTrajectoryReplayConfig(trace_files=["/tmp/a.json"], min_output_tokens=200, max_output_tokens=100)

    with pytest.raises(ValidationError, match="disable_output_substitution"):
        AgentTrajectoryReplayConfig(
            trace_files=["/tmp/a.json"], disable_output_substitution=True, inject_random_session_id=True
        )

    with pytest.raises(ValidationError, match="disable_output_substitution"):
        AgentTrajectoryReplayConfig(
            trace_files=["/tmp/a.json"], disable_output_substitution=True, duplicate_sessions_target=10
        )

    with pytest.raises(ValidationError, match="attempts_per_session > 1"):
        AgentTrajectoryReplayConfig(trace_files=["/tmp/a.json"], disable_output_substitution=True, attempts_per_session=2)

    with pytest.raises(ValidationError, match="requires load.type 'trace_session_replay'"):
        Config(
            data=DataConfig(
                type=DataGenType.AgentTrajectoryReplay,
                agent_trajectory_replay=AgentTrajectoryReplayConfig(trace_files=["/tmp/a.json"]),
            ),
            load=LoadConfig(type=LoadType.CONSTANT),
        )


# Real Harbor Terminus-2 ATIF v1.x golden fixture compiles inline observation.results, model_name, and external subagent_trajectory_ref.
# Input: ATIF v1.5 record with source="agent", agent.model_name, step.observation.results, and a relative subagent JSON file in tmp_path.
# Expected: model_name preserved, tool replies linked via source_call_id, external subagent wired with ::sa:0_0 and join wait anchored to subagent end.
def test_compile_harbor_terminus2_atif_golden_fixture(tmp_path: Path) -> None:
    tok = _fake_tokenizer()
    sub_dir = tmp_path / "subagents"
    sub_dir.mkdir()
    sub_path = sub_dir / "explorer_sub.json"
    sub_record: Dict[str, object] = {
        "schema_version": "ATIF-v1.5",
        "session_id": "sub_explorer_1",
        "agent": {"name": "terminus-2-sub", "model_name": "claude-sonnet-4-20250514"},
        "steps": [
            {"step_id": 1, "source": "user", "message": "Inspect git blame on parser.py."},
            {
                "step_id": 2,
                "source": "agent",
                "timestamp": "2026-06-01T10:00:08Z",
                "message": "Found regression in commit deadbeef.",
                "metrics": {"completion_tokens": 22, "latency_ms": 1500},
            },
        ],
    }
    sub_path.write_text(json.dumps(sub_record), encoding="utf-8")

    # Also test a cyclic subagent ref pointing back to itself without infinite recursion.
    cyclic_path = sub_dir / "cycle.json"
    cyclic_record: Dict[str, object] = {
        "schema_version": "ATIF-v1.5",
        "steps": [
            {"step_id": 1, "source": "user", "message": "Loop test"},
            {
                "step_id": 2,
                "source": "agent",
                "message": "Calling self",
                "tool_calls": [{"tool_call_id": "c_cyc", "function_name": "spawn", "arguments": {}}],
                "observation": {
                    "results": [
                        {
                            "source_call_id": "c_cyc",
                            "content": "done",
                            "subagent_trajectory_ref": {"session_id": "cyc", "trajectory_path": "cycle.json"},
                        }
                    ]
                },
            },
        ],
    }
    cyclic_path.write_text(json.dumps(cyclic_record), encoding="utf-8")

    parent_record: Dict[str, object] = {
        "schema_version": "ATIF-v1.5",
        "session_id": "terminus2_task_42",
        "agent": {
            "name": "terminus-2",
            "version": "1.2.0",
            "model_name": "claude-sonnet-4-20250514",
            "tool_definitions": [
                {
                    "name": "bash",
                    "description": "Execute shell command",
                    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                },
                {
                    "name": "delegate",
                    "description": "Spawn subagent",
                    "parameters": {"type": "object", "properties": {"task": {"type": "string"}}},
                },
            ],
        },
        "steps": [
            {"step_id": 1, "source": "system", "message": "You are a Terminus-2 agent."},
            {"step_id": 2, "source": "user", "message": "Fix parser crash on empty input."},
            {
                "step_id": 3,
                "source": "agent",
                "timestamp": "2026-06-01T10:00:00Z",
                "message": "Running pytest and delegating git history lookup.",
                "tool_calls": [
                    {"tool_call_id": "tc_bash", "function_name": "bash", "arguments": {"cmd": "pytest -q"}},
                    {"tool_call_id": "tc_sub", "function_name": "delegate", "arguments": {"task": "git blame"}},
                ],
                "observation": {
                    "results": [
                        {"source_call_id": "tc_bash", "content": "FAILED tests/test_parser.py::test_empty"},
                        {
                            "content": "Subagent finished: commit deadbeef",
                            "subagent_trajectory_ref": [
                                {"session_id": "sub_explorer_1", "trajectory_path": "subagents/explorer_sub.json"},
                                {"session_id": "missing_sub", "trajectory_path": "subagents/does_not_exist.json"},
                            ],
                        },
                    ]
                },
                "metrics": {"prompt_tokens": 9999, "completion_tokens": 35, "latency_ms": 1000},
            },
            {
                "step_id": 4,
                "source": "agent",
                "timestamp": "2026-06-01T10:00:11Z",
                "message": "Applied fix to parser.py and all tests pass.",
                "metrics": {"completion_tokens": 40},
            },
        ],
    }

    cfg = AgentTrajectoryReplayConfig(trace_files=[str(tmp_path / "trajectory.json")], max_wait_ms=20000)
    graph, fmt = compile_trajectory_record(
        parent_record,
        session_id="terminus2_task_42",
        source_file=str(tmp_path / "trajectory.json"),
        base_dir=tmp_path,
        cfg=cfg,
        tokenizer=tok,
    )
    assert fmt == AgentTrajectoryFormat.ATIF
    assert graph.root_event_ids == ["terminus2_task_42:step_0"]
    assert len(graph.events) == 3
    _assert_segment_alignment(graph)

    step0 = graph.events["terminus2_task_42:step_0"]
    sub0 = graph.events["terminus2_task_42:s0:sa0:step_0"]
    step1 = graph.events["terminus2_task_42:step_1"]

    assert step0.call.model == "claude-sonnet-4-20250514"
    assert step0.call.expected_output_is_tool_call is True
    assert step0.call.expected_output_tool_names == ["bash", "delegate"]
    # Consistent tokenizer accounting: step0 does NOT jump to arbitrary metrics.prompt_tokens=9999.
    assert step0.call.total_input_tokens < 100
    assert step1.call.total_input_tokens > step0.call.total_input_tokens

    # External subagent wired after step_0 and joined before step_1.
    assert sub0.predecessor_event_ids == ["terminus2_task_42:step_0"]
    assert sub0.call.session_id_suffix == "::sa:0_0"
    assert set(step1.predecessor_event_ids) == {"terminus2_task_42:step_0", "terminus2_task_42:s0:sa0:step_0"}

    # Join wait anchored to subagent end (10:00:08Z + 1.5s = 10:00:09.5Z -> 10:00:11Z = 1500ms, NOT 11000ms!).
    assert step1.wait_ms == 1500

    # Tool results from inline observation.results appear as role="tool" messages in step1's input history.
    tool_msgs = [m for m in step1.call.messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 2
    assert tool_msgs[0]["tool_call_id"] == "tc_bash"
    assert "FAILED" in str(tool_msgs[0]["content"])
    # Second result omitted source_call_id -> fell back to matching tool_calls[1]["id"] ("tc_sub").
    assert tool_msgs[1]["tool_call_id"] == "tc_sub"

    # Cyclic reference terminates cleanly without recursion error.
    cyc_graph, _ = compile_trajectory_record(
        cyclic_record, session_id="cyc", source_file=str(cyclic_path), base_dir=sub_dir, cfg=cfg, tokenizer=tok
    )
    assert len(cyc_graph.events) == 2


# Legacy ATIF separate observation steps, inline subagent_trajectories, and wait_ms anchoring handle all timing patterns accurately.
# Input: ATIF with latency_ms, intervening observation timestamps, explicit tool_latency_ms, and untimestamped subagent join.
# Expected: no LLM or subagent latency double-counting; untimestamped subagent join falls back to default_step_wait_ms.
def test_compile_atif_legacy_aliases_and_wait_anchoring(tmp_path: Path) -> None:
    tok = _fake_tokenizer()
    record: Dict[str, object] = {
        "schema_version": "ATIF-v1.8",
        "session_id": "atif_sess_1",
        "agent": {
            "name": "harbor-agent",
            "model": "test-model",
            "tool_definitions": [
                {
                    "name": "bash",
                    "description": "Run bash",
                    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                }
            ],
        },
        "steps": [
            {"step_id": 1, "role": "system", "message": "You are a terminal engineer."},
            {"step_id": 2, "role": "user", "message": "Fix the failing unit test."},
            {
                "step_id": 3,
                "role": "agent",
                "timestamp": "2026-06-01T10:00:00Z",
                "message": "Running pytest first.",
                "tool_calls": [{"tool_call_id": "call_1", "name": "bash", "arguments": {"cmd": "pytest -q"}}],
                "metrics": {"prompt_tokens": 50, "completion_tokens": 25},
                "subagent_trajectories": [
                    {
                        "schema_version": "ATIF-v1.8",
                        "steps": [
                            {"step_id": 1, "role": "user", "message": "Inspect git log for recent changes."},
                            {
                                "step_id": 2,
                                "role": "agent",
                                "message": "Commit abc123 touched parser.py.",
                                "metrics": {"completion_tokens": 18},
                            },
                        ],
                    }
                ],
            },
            {
                "step_id": 4,
                "role": "observation",
                "observation_results": [{"tool_call_id": "call_1", "content": "1 failed in tests/test_parser.py"}],
            },
            {
                "step_id": 5,
                "role": "agent",
                "timestamp": "2026-06-01T10:00:09Z",
                "message": "Fixed the off-by-one bug in parser.py.",
                "metrics": {"completion_tokens": 40, "latency_ms": 2000},
            },
            {
                "step_id": 6,
                "role": "user",
                "timestamp": "2026-06-01T10:00:12Z",
                "message": "Verify edge cases.",
            },
            {
                "step_id": 7,
                "role": "agent",
                "timestamp": "2026-06-01T10:00:14Z",
                "message": "Verified with no latency recorded.",
            },
            {
                "step_id": 8,
                "role": "observation",
                "timestamp": "2026-06-01T10:00:17Z",
                "message": "All tests green.",
            },
            {
                "step_id": 9,
                "role": "agent",
                "timestamp": "2026-06-01T10:00:18Z",
                "message": "Done.",
            },
            {
                "step_id": 10,
                "role": "user",
                "tool_latency_ms": 450,
                "message": "One final check.",
            },
            {
                "step_id": 11,
                "role": "agent",
                "message": "Final check passed.",
            },
        ],
    }
    cfg = AgentTrajectoryReplayConfig(trace_files=[str(tmp_path / "t.json")], default_step_wait_ms=333, max_wait_ms=15000)
    graph, fmt = compile_trajectory_record(
        record, session_id="atif_sess_1", source_file="t.json", base_dir=tmp_path, cfg=cfg, tokenizer=tok
    )
    assert fmt == AgentTrajectoryFormat.ATIF
    assert graph.root_event_ids == ["atif_sess_1:step_0"]
    assert len(graph.events) == 6
    _assert_segment_alignment(graph)

    step0 = graph.events["atif_sess_1:step_0"]
    sub0 = graph.events["atif_sess_1:s0:sa0:step_0"]
    step1 = graph.events["atif_sess_1:step_1"]
    step2 = graph.events["atif_sess_1:step_2"]
    step3 = graph.events["atif_sess_1:step_3"]
    step4 = graph.events["atif_sess_1:step_4"]

    assert step0.call.model == "test-model"
    assert sub0.predecessor_event_ids == ["atif_sess_1:step_0"]
    assert sub0.call.session_id_suffix == "::sa:0_0"
    assert set(step1.predecessor_event_ids) == {"atif_sess_1:step_0", "atif_sess_1:s0:sa0:step_0"}
    # Subagent lacked timestamps -> join uses default_step_wait_ms (333) instead of 9000ms.
    assert step1.wait_ms == 333
    # step1 had ts=10:00:09Z + latency_ms=2000 (end=10:00:11Z); step2 at 10:00:14Z -> wait=3000ms (not 5000ms).
    assert step2.wait_ms == 3000
    # step2 had no latency_ms; observation at 10:00:17Z, step3 at 10:00:18Z -> anchored to obs_ts => wait=1000ms (not 4000ms).
    assert step3.wait_ms == 1000
    # step 10 carried explicit tool_latency_ms=450 -> step4 uses 450 directly.
    assert step4.wait_ms == 450


# ATIF observation images move to an immediately following user message by default and stay in role="tool" when configured.
# Input: ATIF trajectory with multimodal observation result under tool_image_attachment="user_followup" vs "tool".
# Expected: user_followup emits text-only role="tool" followed by role="user" image message; tool keeps image inline in role="tool".
def test_atif_tool_image_attachment_modes(tmp_path: Path) -> None:
    tok = _fake_tokenizer()
    record: Dict[str, object] = {
        "schema_version": "ATIF-v1.5",
        "steps": [
            {"step_id": 1, "source": "user", "message": "Capture dashboard."},
            {
                "step_id": 2,
                "source": "agent",
                "message": "Taking screenshot.",
                "tool_calls": [
                    {"tool_call_id": "c1", "function_name": "screenshot", "arguments": {}},
                    {"tool_call_id": "c2", "function_name": "status", "arguments": {}},
                ],
                "observation": {
                    "results": [
                        {
                            "source_call_id": "c1",
                            "content": [
                                {"type": "text", "text": "Captured view."},
                                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                            ],
                        },
                        {"source_call_id": "c2", "content": "status=ok"},
                    ]
                },
            },
            {"step_id": 3, "source": "agent", "message": "Dashboard looks healthy."},
        ],
    }

    cfg_default = AgentTrajectoryReplayConfig(trace_files=[str(tmp_path / "a.json")])
    assert cfg_default.tool_image_attachment == ToolImageAttachment.USER_FOLLOWUP
    g_followup, _ = compile_trajectory_record(
        record, session_id="img_f", source_file="a.json", base_dir=tmp_path, cfg=cfg_default, tokenizer=tok
    )
    msgs_f = g_followup.events["img_f:step_1"].call.messages
    # Order must be [user, assistant(tool_calls), tool(c1, text), tool(c2, text), user([img])] so parallel tools stay valid!
    assert [m["role"] for m in msgs_f] == ["user", "assistant", "tool", "tool", "user"]
    assert msgs_f[2]["content"] == "Captured view."
    assert msgs_f[3]["content"] == "status=ok"
    assert _count_images([msgs_f[2]]) == 0
    assert _count_images([msgs_f[4]]) == 1

    cfg_tool = AgentTrajectoryReplayConfig(
        trace_files=[str(tmp_path / "a.json")],
        tool_image_attachment=ToolImageAttachment.TOOL,
    )
    g_tool, _ = compile_trajectory_record(
        record, session_id="img_t", source_file="a.json", base_dir=tmp_path, cfg=cfg_tool, tokenizer=tok
    )
    msgs_t = g_tool.events["img_t:step_1"].call.messages
    assert [m["role"] for m in msgs_t] == ["user", "assistant", "tool", "tool"]
    assert _count_images([msgs_t[2]]) == 1


# OpenAI messages and ShareGPT conversations align timestamps with prepended system prompts and anchor waits to non-assistant timestamps.
# Input: OpenAI messages with top-level system + aligned timestamps + ShareGPT ToolACE conversation.
# Expected: timestamps stay aligned after system insertion, wait_ms avoids prior assistant decode, and segments align.
def test_compile_openai_timestamps_alignment_and_sharegpt(tmp_path: Path) -> None:
    tok = _fake_tokenizer()
    openai_rec: Dict[str, object] = {
        "task_id": "swe_1",
        "system": "Solve the GitHub issue.",
        "timestamps": [
            "2026-06-01T10:00:00Z",  # user 0
            "2026-06-01T10:00:01Z",  # assistant 0
            "2026-06-01T10:00:04Z",  # tool 0
            "2026-06-01T10:00:05Z",  # assistant 1 -> wait = 5 - 4 = 1000ms (not 5 - 1 = 4000ms!)
        ],
        "messages": [
            {"role": "user", "content": "Issue #42 fails on empty input."},
            {
                "role": "assistant",
                "content": "Inspecting code.",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "def f(x): return x[0]"},
            {"role": "assistant", "content": "Patch applied and verified across all tests."},
        ],
    }
    cfg = AgentTrajectoryReplayConfig(
        trace_files=[str(tmp_path / "swe.jsonl")],
        min_output_tokens=16,
        max_output_tokens=32,
        max_wait_ms=5000,
        image_retention_window=3,
    )
    graph, fmt = compile_trajectory_record(
        openai_rec, session_id="swe_1", source_file="swe.jsonl", base_dir=tmp_path, cfg=cfg, tokenizer=tok
    )
    assert fmt == AgentTrajectoryFormat.OPENAI_MESSAGES
    assert len(graph.events) == 2
    _assert_segment_alignment(graph)
    t0 = graph.events["swe_1:turn_0"]
    t1 = graph.events["swe_1:turn_1"]
    assert 16 <= t0.call.expected_output_tokens <= 32
    assert t0.call.max_retained_images == 3
    assert t1.call.max_retained_images == 3
    assert t1.wait_ms == 1000

    # Explicit step_latencies_ms and max_turns_per_session cap.
    lat_rec: Dict[str, object] = {
        "step_latencies_ms": [2500, 99999],
        "messages": [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
            {"role": "user", "content": "Q3"},
            {"role": "assistant", "content": "A3"},
        ],
    }
    cfg_cap = AgentTrajectoryReplayConfig(
        trace_files=[str(tmp_path / "lat.jsonl")],
        max_wait_ms=5000,
        max_turns_per_session=2,
    )
    lat_graph, _ = compile_trajectory_record(
        lat_rec, session_id="lat_1", source_file="lat.jsonl", base_dir=tmp_path, cfg=cfg_cap, tokenizer=tok
    )
    assert len(lat_graph.events) == 2
    assert lat_graph.events["lat_1:turn_1"].wait_ms == 2500

    sharegpt_rec: Dict[str, object] = {
        "system": "Enterprise support agent.",
        "conversations": [
            {"from": "human", "value": "Check my refund status."},
            {"from": "function_call", "value": json.dumps([{"name": "get_order", "arguments": '{"id": 7}'}])},
            {"from": "observation", "value": json.dumps([{"name": "get_order", "results": {"status": "refunded"}}])},
            {"from": "gpt", "value": "Your order #7 has been refunded."},
        ],
    }
    sg_graph, sg_fmt = compile_trajectory_record(
        sharegpt_rec, session_id="tau_1", source_file="tau.jsonl", base_dir=tmp_path, cfg=cfg, tokenizer=tok
    )
    assert sg_fmt == AgentTrajectoryFormat.OPENAI_MESSAGES
    assert len(sg_graph.events) == 2
    assert sg_graph.events["tau_1:turn_0"].call.expected_output_is_tool_call is True
    _assert_segment_alignment(sg_graph)


# Multimodal GUI delegates image retention to runtime max_retained_images with append-only segments and applies step t execution_time_ms before step t+1.
# Input: 4-step GUI trajectory with 1 real PNG + 3 missing paths, synthesize_missing_images=True, image_retention_window=2.
# Expected: compile-time messages are append-only, max_retained_images=2, step t execution_time_ms drives step t+1 wait_ms, and runtime prunes to 2 images while preserving live assistant replies.
async def test_compile_multimodal_gui_runtime_retention_and_wait_timing(tmp_path: Path) -> None:
    tok = _fake_tokenizer()
    img_path = tmp_path / "step0.png"
    img_path.write_bytes(generate_png_bytes(32, 24, np.random.default_rng(7)))

    gui_record: Dict[str, object] = {
        "task_id": "android_task_1",
        "instruction": "Open Settings and enable Wi-Fi.",
        "trajectory": [
            {
                "step": 1,
                "screenshot_path": "step0.png",
                "accessibility_tree": "<node text='Settings'/>",
                "agent_thought": "Tap Settings icon.",
                "action": "tap(200, 400)",
                "execution_time_ms": 800,
            },
            {
                "step": 2,
                "screenshot_path": "missing_step1.png",
                "image_width": 24,
                "image_height": 48,
                "accessibility_tree": "<node text='Network'/>",
                "agent_thought": "Tap Network.",
                "action": "tap(200, 300)",
                "execution_time_ms": 900,
            },
            {
                "step": 3,
                "screenshot_path": "missing_step2.png",
                "image_width": 24,
                "image_height": 48,
                "accessibility_tree": "<node text='Wi-Fi toggle'/>",
                "agent_thought": "Toggle Wi-Fi on.",
                "action": "tap(350, 220)",
                "execution_time_ms": 750,
            },
            {
                "step": 4,
                "screenshot_path": "missing_step3.png",
                "image_width": 24,
                "image_height": 48,
                "accessibility_tree": "<node text='Wi-Fi Connected'/>",
                "agent_thought": "Done.",
                "action": "finish()",
                "execution_time_ms": 600,
            },
        ],
    }
    gui_file = tmp_path / "gui.json"
    gui_file.write_text(json.dumps(gui_record), encoding="utf-8")

    cfg = AgentTrajectoryReplayConfig(
        trace_files=[str(gui_file)],
        synthesize_missing_images=True,
        image_retention_window=2,
    )
    graph, fmt = compile_trajectory_record(
        gui_record, session_id="android_task_1", source_file=str(gui_file), base_dir=tmp_path, cfg=cfg, tokenizer=tok
    )
    assert fmt == AgentTrajectoryFormat.MULTIMODAL_GUI
    assert len(graph.events) == 4
    _assert_segment_alignment(graph)

    # Compile-time history is append-only (no placeholder reversion) and delegates pruning via max_retained_images.
    assert _count_images(graph.events["android_task_1:gui_0"].call.messages) == 1
    assert _count_images(graph.events["android_task_1:gui_1"].call.messages) == 2
    assert _count_images(graph.events["android_task_1:gui_2"].call.messages) == 3
    assert _count_images(graph.events["android_task_1:gui_3"].call.messages) == 4
    assert all(ev.call.max_retained_images == 2 for ev in graph.events.values())

    # Step t's execution_time_ms becomes wait_ms BEFORE step t+1 (step 0 always 0).
    assert graph.events["android_task_1:gui_0"].wait_ms == 0
    assert graph.events["android_task_1:gui_1"].wait_ms == 800
    assert graph.events["android_task_1:gui_2"].wait_ms == 900
    assert graph.events["android_task_1:gui_3"].wait_ms == 750

    # Segments at gui_2 remain cleanly append-only: shared (full prev turn) + output + unique.
    gui2_segs = graph.events["android_task_1:gui_2"].call.input_segments
    assert [s.type for s in gui2_segs] == ["shared", "output", "unique"]
    assert gui2_segs[0].message_count == len(graph.events["android_task_1:gui_1"].call.messages)

    # Verify runtime execution via generator + load_lazy_data preserves live outputs and prunes oldest image.
    gen = AgentTrajectoryReplayDataGenerator(
        APIConfig(type=APIType.Chat),
        DataConfig(type=DataGenType.AgentTrajectoryReplay, agent_trajectory_replay=cfg),
        tok,
    )
    lazy_events = list(gen.get_session_events(0))
    ev0 = gen.load_lazy_data(lazy_events[0])
    ev1 = gen.load_lazy_data(lazy_events[1])
    ev2 = gen.load_lazy_data(lazy_events[2])
    assert isinstance(ev0, SessionChatCompletionAPIData)
    assert isinstance(ev1, SessionChatCompletionAPIData)
    assert isinstance(ev2, SessionChatCompletionAPIData)
    assert ev2.max_retained_images == 2
    ev1.wait_ms = 0
    ev2.wait_ms = 0

    await ev0.wait_for_predecessors_and_substitute()
    gen.output_registry.record(
        ev0.event_id, "LIVE_ACTION_0", ev0.messages, output_message={"role": "assistant", "content": "LIVE_ACTION_0"}
    )
    await ev1.wait_for_predecessors_and_substitute()
    gen.output_registry.record(
        ev1.event_id, "LIVE_ACTION_1", ev1.messages, output_message={"role": "assistant", "content": "LIVE_ACTION_1"}
    )
    await ev2.wait_for_predecessors_and_substitute()

    assert ev2.messages[2].content == "LIVE_ACTION_0"
    assert ev2.messages[4].content == "LIVE_ACTION_1"
    live_img_count = sum(1 for m in ev2.messages if isinstance(m.content, list) for part in m.content if is_image_part(part))
    assert live_img_count == 2
    assert isinstance(ev2.messages[1].content, list)
    assert ev2.messages[1].content[1] == {"type": "text", "text": DEFAULT_OMITTED_IMAGE_PLACEHOLDER}


# attempts_per_session sets isolate_branch_failures=True, preserves max_retained_images, and runs filter BEFORE expansion.
# Input: 2-turn trajectory with attempts_per_session=3, image_retention_window=2, and filter="lambda x: x['num_turns'] == 2".
# Expected: filter keeps record (pre-expansion num_turns==2), built graph has 6 events, 3 roots, isolate_branch_failures=True.
def test_attempts_per_session_isolation_and_pre_expansion_filter(tmp_path: Path) -> None:
    tok = _fake_tokenizer()
    record: Dict[str, object] = {
        "task_id": "kernel_rl_1",
        "messages": [
            {"role": "user", "content": "Optimize fused softmax Triton kernel."},
            {"role": "assistant", "content": "Draft v1 kernel."},
            {"role": "user", "content": "Profile: 1.2x speedup."},
            {"role": "assistant", "content": "Draft v2 vectorized kernel."},
        ],
    }
    rec_file = tmp_path / "k.json"
    rec_file.write_text(json.dumps(record), encoding="utf-8")

    cfg = AgentTrajectoryReplayConfig(
        trace_files=[str(rec_file)],
        attempts_per_session=3,
        image_retention_window=2,
        filter="lambda x: x['num_turns'] == 2",
    )
    graph, _ = compile_trajectory_record(
        record, session_id="kernel_rl_1", source_file=str(rec_file), base_dir=tmp_path, cfg=cfg, tokenizer=tok
    )
    assert graph.isolate_branch_failures is True
    assert len(graph.root_event_ids) == 3
    assert len(graph.events) == 6
    assert all(ev.call.max_retained_images == 2 for ev in graph.events.values())
    _assert_segment_alignment(graph)
    root_msgs = [graph.events[rid].call.messages for rid in graph.root_event_ids]
    assert all(m == root_msgs[0] for m in root_msgs[1:])
    assert [graph.events[rid].call.session_id_suffix for rid in graph.root_event_ids] == [
        "::attempt:0",
        "::attempt:1",
        "::attempt:2",
    ]

    # Through the generator, filter runs BEFORE 3-way expansion so num_turns==2 matches, then _build_session expands to 6 events.
    gen = AgentTrajectoryReplayDataGenerator(
        APIConfig(type=APIType.Chat),
        DataConfig(type=DataGenType.AgentTrajectoryReplay, agent_trajectory_replay=cfg),
        tok,
    )
    assert gen.get_session_count() == 1
    lazy_items = list(gen.get_session_events(0))
    assert len(lazy_items) == 6
    api_data = gen.load_lazy_data(lazy_items[0])
    assert isinstance(api_data, SessionChatCompletionAPIData)
    assert api_data.isolate_branch_failures is True


# Colon-containing and _dup-suffixed session IDs are sanitized so load_lazy_data resolves state, gc, request_session_id, and total_events cleanly.
# Input: records with session_id="swe:repo:123" and session_id="task_dup0" under attempts_per_session=2.
# Expected: sanitized IDs ("swe_repo_123", "task_dup0_src"), non-duplicate classification, resolved request_session_id and total_events_in_session > 0.
def test_session_id_sanitization_and_lazy_runtime_resolution(tmp_path: Path) -> None:
    assert sanitize_session_id("swe:repo:123") == "swe_repo_123"
    assert sanitize_session_id("task_dup0") == "task_dup0_src"
    assert not ReplayGraphSessionGeneratorBase.is_duplicate_session(sanitize_session_id("task_dup0"))
    assert sanitize_session_id("   ") == "traj"

    tok = _fake_tokenizer()
    jsonl_path = tmp_path / "ids.jsonl"
    records = [
        {
            "session_id": "swe:repo:123",
            "messages": [{"role": "user", "content": "Fix bug A"}, {"role": "assistant", "content": "Fixed A"}],
        },
        {
            "session_id": "task_dup0",
            "messages": [{"role": "user", "content": "Fix bug B"}, {"role": "assistant", "content": "Fixed B"}],
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    data_cfg = DataConfig(
        type=DataGenType.AgentTrajectoryReplay,
        agent_trajectory_replay=AgentTrajectoryReplayConfig(
            trace_files=[str(jsonl_path)],
            attempts_per_session=2,
            use_static_model=True,
            static_model_name="mock-model",
        ),
    )
    gen = AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), data_cfg, tok)
    assert gen.get_session_count() == 2

    # Session 0 ("swe_repo_123"): state, gc, request_session_id, and total_events_in_session resolve cleanly.
    info0 = gen.get_session_info(0)
    assert info0["session_id"] == "swe_repo_123"
    lazy0 = list(gen.get_session_events(0))
    assert len(lazy0) == 2
    lazy0[0].session_id = str(info0["session_id"])
    api0 = gen.load_lazy_data(lazy0[0])
    assert isinstance(api0, SessionChatCompletionAPIData)
    assert api0.session_id == "swe_repo_123"
    assert api0.request_session_id == "swe_repo_123::attempt:0"
    assert api0.total_events_in_session == 2
    assert api0.isolate_branch_failures is True

    # Session 1 ("task_dup0_src"): NOT treated as a synthetic duplicate session (no accidental random_string).
    info1 = gen.get_session_info(1)
    assert info1["session_id"] == "task_dup0_src"
    lazy1 = list(gen.get_session_events(1))
    lazy1[0].session_id = str(info1["session_id"])
    api1 = gen.load_lazy_data(lazy1[0])
    assert isinstance(api1, SessionChatCompletionAPIData)
    assert api1.session_id == "task_dup0_src"
    assert api1.session_random_string is None
    assert api1.total_events_in_session == 2


# Lazy session loading defers graph compilation until dispatch, supports corpus cycling, and expands duplicate_sessions_target lazily.
# Input: 2-record .jsonl file with duplicate_sessions_target=3, then requesting cycled session index 3.
# Expected: sessions list holds None before dispatch, supports_corpus_cycling() is True, and cycled index 3 builds cleanly with _dup1 ID.
def test_lazy_session_loading_duplication_and_corpus_cycling(tmp_path: Path) -> None:
    tok = _fake_tokenizer()
    jsonl_path = tmp_path / "lazy.jsonl"
    recs = [
        {"session_id": "s0", "messages": [{"role": "user", "content": "U0"}, {"role": "assistant", "content": "A0"}]},
        {"session_id": "s1", "messages": [{"role": "user", "content": "U1"}, {"role": "assistant", "content": "A1"}]},
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    data_cfg = DataConfig(
        type=DataGenType.AgentTrajectoryReplay,
        agent_trajectory_replay=AgentTrajectoryReplayConfig(
            trace_files=[str(jsonl_path)],
            duplicate_sessions_target=3,
        ),
    )
    gen = AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), data_cfg, tok)
    assert gen.get_session_count() == 3
    assert gen.supports_corpus_cycling() is True
    # Sessions are uncompiled placeholders until requested.
    assert all(slot is None for slot in gen.sessions)

    # Duplicate slot 2 builds lazily with _dup1 suffix and triggers random_string injection.
    dup_info = gen.get_session_info(2)
    assert dup_info["session_id"] == "s0_dup1"
    dup_events = list(gen.get_session_events(2))
    assert len(dup_events) == 1
    dup_events[0].session_id = str(dup_info["session_id"])
    dup_api = gen.load_lazy_data(dup_events[0])
    assert isinstance(dup_api, SessionChatCompletionAPIData)
    assert dup_api.session_id == "s0_dup1"
    assert dup_api.session_random_string is not None

    # Cycled slot 3 (beyond corpus size 3) triggers _on_cycled_slot and gets a non-colliding _dup ID.
    cycled_events = list(gen.get_session_events(3))
    cycled_info = gen.get_session_info(3)
    assert cycled_info["session_id"] == "s0_c1_dup3"
    assert ReplayGraphSessionGeneratorBase.is_duplicate_session(str(cycled_info["session_id"]))
    assert len(cycled_events) == 1
    cycled_events[0].session_id = str(cycled_info["session_id"])
    cycled_api = gen.load_lazy_data(cycled_events[0])
    assert isinstance(cycled_api, SessionChatCompletionAPIData)
    assert cycled_api.total_events_in_session == 1

    # Structural turn-presence helper covers ATIF, JSON-string GUI, custom messages_field, and empty/leading-assistant OpenAI records.
    cfg_basic = AgentTrajectoryReplayConfig(trace_files=[str(jsonl_path)])
    cfg_custom = AgentTrajectoryReplayConfig(trace_files=[str(jsonl_path)], messages_field="turns")
    assert _record_has_turns({"steps": [{"source": "agent", "message": "ok"}]}, AgentTrajectoryFormat.ATIF, cfg_basic) is True
    assert _record_has_turns({"steps": [{"source": "user", "message": "hi"}]}, AgentTrajectoryFormat.ATIF, cfg_basic) is False
    assert (
        _record_has_turns({"trajectory": json.dumps([{"action": "click"}])}, AgentTrajectoryFormat.MULTIMODAL_GUI, cfg_basic)
        is True
    )
    assert _record_has_turns({"turns": json.dumps([])}, AgentTrajectoryFormat.OPENAI_MESSAGES, cfg_custom) is False
    assert (
        _record_has_turns(
            {"turns": ["ignored", {"role": "assistant", "content": "solo greeting"}]},
            AgentTrajectoryFormat.OPENAI_MESSAGES,
            cfg_custom,
        )
        is False
    )
    assert (
        _record_has_turns(
            {"system": "sys", "turns": [{"role": "assistant", "content": "answer"}]},
            AgentTrajectoryFormat.OPENAI_MESSAGES,
            cfg_custom,
        )
        is True
    )


# PIL.Image objects, raw image bytes, and HuggingFace {"bytes": ...} dicts decode into base64 image_url parts across adapters.
# Input: PIL RGB image, PNG/JPEG/GIF/WEBP bytes, HF {"bytes": ..., "path": ...} dict, and a GUI trajectory holding PIL + bytes images.
# Expected: valid data:<mime>;base64,... image_url parts with correct MIME types and 2 images across 2 GUI turns.
def test_hf_pil_and_bytes_image_decoding(tmp_path: Path) -> None:
    tok = _fake_tokenizer()
    cfg = AgentTrajectoryReplayConfig(trace_files=[str(tmp_path / "x.json")])

    pil_img = PILImage.new("RGB", (8, 8), color=(12, 34, 56))
    pil_part = _resolve_image_part(pil_img, base_dir=None, cfg=cfg, rng_label="pil")
    assert pil_part is not None and is_image_part(pil_part)
    pil_url = pil_part["image_url"]
    assert isinstance(pil_url, dict) and str(pil_url["url"]).startswith("data:image/png;base64,")

    png_bytes = generate_png_bytes(8, 8, np.random.default_rng(1))
    hf_dict_part = _resolve_image_part(
        {"bytes": png_bytes, "path": "screen.png"}, base_dir=None, cfg=cfg, rng_label="hf_bytes"
    )
    assert hf_dict_part is not None and is_image_part(hf_dict_part)

    raw_bytes_part = _resolve_image_part(b"\xff\xd8\xff\xe0dummyjpeg", base_dir=None, cfg=cfg, rng_label="jpeg")
    assert raw_bytes_part is not None
    raw_url = raw_bytes_part["image_url"]
    assert isinstance(raw_url, dict) and str(raw_url["url"]).startswith("data:image/jpeg;base64,")
    assert _resolve_image_part(b"", base_dir=None, cfg=cfg, rng_label="empty_bytes") is None

    # Nested {"image": PILImage} and content list containing PILImage + HF bytes dict.
    nested_part = _resolve_image_part({"image": pil_img}, base_dir=None, cfg=cfg, rng_label="nested")
    assert nested_part is not None and is_image_part(nested_part)
    norm_direct = _normalize_content(pil_img, base_dir=None, cfg=cfg, rng_label="direct_pil")
    assert isinstance(norm_direct, list) and len(norm_direct) == 1 and is_image_part(norm_direct[0])
    norm_list = _normalize_content(
        ["see frame:", pil_img, {"bytes": png_bytes, "path": "f.png"}], base_dir=None, cfg=cfg, rng_label="list_hf"
    )
    assert isinstance(norm_list, list) and sum(1 for p in norm_list if is_image_part(p)) == 2

    # MIME sniffing covers PNG, JPEG, GIF, WEBP, extension fallback, and default PNG.
    assert _sniff_image_mime(b"\x89PNG\r\n\x1a\nrest") == "image/png"
    assert _sniff_image_mime(b"\xff\xd8\xffrest") == "image/jpeg"
    assert _sniff_image_mime(b"GIF89arest") == "image/gif"
    assert _sniff_image_mime(b"RIFF\x00\x00\x00\x00WEBPrest") == "image/webp"
    assert _sniff_image_mime(b"unknown", path_hint="photo.jpg") == "image/jpeg"
    assert _sniff_image_mime(b"unknown") == "image/png"

    # GUI trajectory with PIL Image on step 0 and HF bytes dict on step 1.
    gui_rec: Dict[str, object] = {
        "instruction": "Click submit.",
        "trajectory": [
            {"screenshot": pil_img, "action": "click(10, 10)", "execution_time_ms": 250},
            {"image": {"bytes": png_bytes, "path": "s1.png"}, "action": "finish()"},
        ],
    }
    graph, fmt = compile_trajectory_record(
        gui_rec, session_id="osw_1", source_file="hf", base_dir=None, cfg=cfg, tokenizer=tok
    )
    assert fmt == AgentTrajectoryFormat.MULTIMODAL_GUI
    assert _count_images(graph.events["osw_1:gui_0"].call.messages) == 1
    assert _count_images(graph.events["osw_1:gui_1"].call.messages) == 2
    assert graph.events["osw_1:gui_1"].wait_ms == 250


# BR0.2 scenario metadata maps DataGenType.AgentTrajectoryReplay to LoadSource.SAMPLED.
# Input: Config with data.type=agent_trajectory_replay and one completed RequestLifecycleMetric.
# Expected: _SOURCES entry is LoadSource.SAMPLED and build_partial_report outputs scenario.load.standardized.source == "sampled".
def test_br_v0_2_scenario_load_source_is_sampled(tmp_path: Path) -> None:
    assert _SOURCES[DataGenType.AgentTrajectoryReplay] == LoadSource.SAMPLED
    cfg = Config(
        data=DataConfig(
            type=DataGenType.AgentTrajectoryReplay,
            agent_trajectory_replay=AgentTrajectoryReplayConfig(trace_files=[str(tmp_path / "t.json")]),
        ),
        load=LoadConfig(
            type=LoadType.TRACE_SESSION_REPLAY,
            stages=[TraceSessionReplayLoadStage(concurrent_sessions=1, num_sessions=1)],
        ),
    )
    stage_info = StageRuntimeInfo(
        stage_id=1, rate=0.0, start_time=0.0, end_time=1.0, status=StageStatus.COMPLETED, concurrency_level=1
    )
    req = RequestLifecycleMetric(
        stage_id=1,
        scheduled_time=0.0,
        start_time=0.0,
        end_time=1.0,
        request_data="{}",
        response_data="ok",
        info=InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=128))),
        error=None,
    )
    partial = build_partial_report([req], None, run_uid="uid", config=cfg, stage_info=stage_info)
    scenario = partial["scenario"]
    assert isinstance(scenario, dict)
    assert scenario["load"]["standardized"]["source"] == "sampled"


# AgentTrajectoryReplayDataGenerator loads .jsonl.gz directories, applies filters, handles skip_invalid_files, and materializes lazy data.
# Input: trace_directory with valid .jsonl.gz (2 records) + corrupted .json, filter by domain, skip_invalid_files=True.
# Expected: loads only the 1 matching session, materializes SessionChatCompletionAPIData cleanly.
def test_generator_loads_directory_filters_and_materializes(tmp_path: Path) -> None:
    tok = _fake_tokenizer()
    gz_path = tmp_path / "trajs.jsonl.gz"
    rec_keep = {
        "session_id": "s_keep",
        "domain": "cyber",
        "messages": [
            {"role": "user", "content": "Find the SQL injection vector."},
            {"role": "assistant", "content": "Identified vulnerable query parameter."},
        ],
    }
    rec_drop = {
        "session_id": "s_drop",
        "domain": "other",
        "messages": [
            {"role": "user", "content": "Hello."},
            {"role": "assistant", "content": "Hi."},
        ],
    }
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(rec_keep) + "\n")
        fh.write(json.dumps(rec_drop) + "\n")
    (tmp_path / "bad.json").write_text("{not valid json", encoding="utf-8")

    data_cfg = DataConfig(
        type=DataGenType.AgentTrajectoryReplay,
        agent_trajectory_replay=AgentTrajectoryReplayConfig(
            trace_directory=str(tmp_path),
            filter="lambda x: x.get('domain') == 'cyber' and x['num_turns'] >= 1",
            skip_invalid_files=True,
            use_static_model=True,
            static_model_name="mock-model",
        ),
    )
    full_cfg = Config(
        data=data_cfg,
        load=LoadConfig(
            type=LoadType.TRACE_SESSION_REPLAY,
            stages=[TraceSessionReplayLoadStage(concurrent_sessions=1, num_sessions=1)],
        ),
    )
    assert full_cfg.data.type == DataGenType.AgentTrajectoryReplay

    gen = AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), data_cfg, tok)
    assert gen.get_session_count() == 1
    lazy_items = list(gen.get_session_events(0))
    assert len(lazy_items) == 1
    api_data = gen.load_lazy_data(lazy_items[0])
    assert api_data.graph_event_id == "s_keep:turn_0"


# Invalid filter expressions raise TrajectoryFilterError and unknown record schemas fail loudly when skip_invalid_files=False.
# Input: unknown record schema and a raising filter lambda. Expected: ValueError / TrajectoryFilterError.
def test_error_paths_unknown_format_and_bad_filter(tmp_path: Path) -> None:
    tok = _fake_tokenizer()
    cfg = AgentTrajectoryReplayConfig(trace_files=[str(tmp_path / "x.json")])
    with pytest.raises(ValueError, match="Could not detect trajectory format"):
        detect_trajectory_format({"unrelated": 123}, cfg)

    good_file = tmp_path / "good.json"
    good_file.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}),
        encoding="utf-8",
    )
    bad_filter_cfg = DataConfig(
        type=DataGenType.AgentTrajectoryReplay,
        agent_trajectory_replay=AgentTrajectoryReplayConfig(
            trace_files=[str(good_file)],
            filter="lambda x: x['missing_key'] > 0",
        ),
    )
    with pytest.raises(TrajectoryFilterError, match="Filter failed"):
        AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), bad_filter_cfg, tok)


# Timestamp, integer coercion, end-timestamp, wait bounding, and file record locator helpers handle edge-case inputs cleanly.
# Input: booleans, epoch seconds/ms, naive/bad ISO strings, duration_s/end_timestamp, empty/list JSON, blank JSONL lines.
# Expected: exact parsed values or None/empty iterators without unhandled errors.
def test_low_level_parsing_and_file_helpers(tmp_path: Path) -> None:
    assert _parse_timestamp_ms(True) is None
    assert _parse_timestamp_ms(1700000000) == 1700000000000
    assert _parse_timestamp_ms(1700000000123) == 1700000000123
    assert _parse_timestamp_ms("2026-06-01T10:00:00") is not None
    assert _parse_timestamp_ms("not-a-timestamp") is None
    assert _parse_timestamp_ms(None) is None

    assert _coerce_positive_int(True) is None
    assert _coerce_positive_int(3.6) == 4
    assert _coerce_positive_int("42") == 42
    assert _coerce_positive_int("0") is None
    assert _coerce_positive_int("abc") is None

    assert _coerce_non_negative_int(True) is None
    assert _coerce_non_negative_int(0) == 0
    assert _coerce_non_negative_int(2.4) == 2
    assert _coerce_non_negative_int("0") == 0
    assert _coerce_non_negative_int(-1) is None

    assert _extract_end_ts_ms({"end_timestamp": 1700000005}, 1700000000000) == 1700000005000
    assert _extract_end_ts_ms({}, 1000, metrics={"latency_s": 1.5}) == 2500
    assert _extract_end_ts_ms({}, None, metrics={"latency_ms": 500}) is None

    cfg_ignore = AgentTrajectoryReplayConfig(trace_files=[str(tmp_path / "x.json")], ignore_trace_delays=True)
    assert _bound_wait_ms(5000, cfg_ignore) == 0

    empty_json = tmp_path / "empty.json"
    empty_json.write_text("   ", encoding="utf-8")
    assert list(_iter_file_records(empty_json)) == []

    list_json = tmp_path / "list.json"
    list_json.write_text(json.dumps([{"a": 1}, "ignored", {"b": 2}]), encoding="utf-8")
    assert [r for r, _ in _iter_file_records(list_json)] == [{"a": 1}, {"b": 2}]
    assert _load_record_at_locator(list_json, 1, None) == {"b": 2}
    with pytest.raises(IndexError, match="Record index"):
        _load_record_at_locator(list_json, 99, None)

    jsonl_with_blanks = tmp_path / "blanks.jsonl"
    jsonl_with_blanks.write_text('\n{"x": 1}\n\n{"y": 2}\n', encoding="utf-8")
    assert [r for r, _ in _iter_file_records(jsonl_with_blanks)] == [{"x": 1}, {"y": 2}]


# Tool schema, tool call, image resolution, and multimodal content normalization cover OpenAI, ATIF, HTTP, and synthetic fallbacks.
# Input: OpenAI function definitions, JSON-encoded strings, malformed inputs, ATIF path images, HTTP URLs, and mixed content lists.
# Expected: canonical OpenAI tool/content shapes with synthetic fallback when enabled and None when disabled.
def test_tool_and_multimodal_content_normalization(tmp_path: Path) -> None:
    defs = _normalize_tool_definitions(
        json.dumps(
            [
                "not_a_dict",
                {"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}},
                {"type": "function", "function": {}},
                {"name": ""},
                {"name": "ping", "description": "Ping host"},
            ]
        )
    )
    assert defs is not None and [d["name"] for d in defs] == ["search", "ping"]
    assert _normalize_tool_definitions("{bad json") is None

    assert _normalize_tool_calls("{bad json", "s") == []
    assert _normalize_tool_calls(["bad", {"name": ""}, {"name": "run", "arguments": {"k": 1}}], "s") == [
        {"id": "call_s_2", "type": "function", "function": {"name": "run", "arguments": '{"k": 1}'}}
    ]

    cfg_synth = AgentTrajectoryReplayConfig(
        trace_files=[str(tmp_path / "x.json")],
        synthesize_missing_images=True,
        default_synthetic_image_width=16,
        default_synthetic_image_height=16,
    )
    cfg_nosynth = AgentTrajectoryReplayConfig(trace_files=[str(tmp_path / "x.json")], synthesize_missing_images=False)

    http_part = _resolve_image_part("https://example.com/frame.png", base_dir=tmp_path, cfg=cfg_nosynth, rng_label="h")
    assert http_part == {"type": "image_url", "image_url": {"url": "https://example.com/frame.png"}}

    openai_part = _resolve_image_part(
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        base_dir=tmp_path,
        cfg=cfg_nosynth,
        rng_label="o",
    )
    assert openai_part is not None and is_image_part(openai_part)

    atif_missing = {"type": "image", "source": {"path": "nope.png"}, "width": 16, "height": 16}
    assert _resolve_image_part(atif_missing, base_dir=tmp_path, cfg=cfg_nosynth, rng_label="m1") is None
    synth_part = _resolve_image_part(atif_missing, base_dir=tmp_path, cfg=cfg_synth, rng_label="m2")
    assert synth_part is not None and is_image_part(synth_part)
    assert _resolve_image_part({"type": "screenshot"}, base_dir=tmp_path, cfg=cfg_synth, rng_label="m3") is not None
    assert _resolve_image_part({"type": "screenshot"}, base_dir=tmp_path, cfg=cfg_nosynth, rng_label="m4") is None

    assert _normalize_content(None, base_dir=tmp_path, cfg=cfg_synth, rng_label="c0") == ""
    assert _normalize_content({"k": 1}, base_dir=tmp_path, cfg=cfg_synth, rng_label="c1") == '{"k": 1}'
    text_list = _normalize_content(
        ["plain", 123, {"type": "text", "text": "hello"}, {"type": "custom", "v": 2}],
        base_dir=tmp_path,
        cfg=cfg_synth,
        rng_label="c2",
    )
    assert isinstance(text_list, str) and "plain" in text_list and "hello" in text_list
    mm_list = _normalize_content(
        [{"type": "text", "text": "look"}, {"type": "screenshot", "path": "missing.png"}],
        base_dir=tmp_path,
        cfg=cfg_synth,
        rng_label="c3",
    )
    assert isinstance(mm_list, list) and len(mm_list) == 2


# OpenAI, ShareGPT, and ATIF compilers handle custom fields, timestamps, reasoning, leading assistant turns, and fallbacks.
# Input: explicit format override, ShareGPT single-dict tool call + string observation, OpenAI timestamps/reasoning, ATIF without metrics.
# Expected: accurate wait times, reasoning preservation, fallback token counting, and empty-step guards.
def test_format_compiler_edge_cases(tmp_path: Path) -> None:
    tok = _fake_tokenizer()
    explicit_cfg = AgentTrajectoryReplayConfig(
        trace_files=[str(tmp_path / "x.json")],
        format=AgentTrajectoryFormat.OPENAI_MESSAGES,
        messages_field="custom_msgs",
    )
    assert detect_trajectory_format({}, explicit_cfg) == AgentTrajectoryFormat.OPENAI_MESSAGES

    empty_graph, _ = compile_trajectory_record(
        {"custom_msgs": []}, session_id="e0", source_file="x.json", base_dir=tmp_path, cfg=explicit_cfg, tokenizer=tok
    )
    assert not empty_graph.events

    openai_rec: Dict[str, object] = {
        "custom_msgs": json.dumps(
            [
                {"role": "assistant", "content": "Leading greeting skipped."},
                {"role": "user", "content": "Question 1"},
                {
                    "role": "assistant",
                    "content": "Answer 1",
                    "reasoning_content": "Step by step reasoning here.",
                    "timestamp": "2026-06-01T12:00:00Z",
                },
                {"role": "user", "content": "Question 2"},
                {"role": "assistant", "content": "Answer 2", "timestamp": "2026-06-01T12:00:03Z"},
            ]
        )
    }
    graph, _ = compile_trajectory_record(
        openai_rec, session_id="o1", source_file="x.json", base_dir=tmp_path, cfg=explicit_cfg, tokenizer=tok
    )
    assert len(graph.events) == 2
    assert graph.events["o1:turn_1"].wait_ms == 3000

    sg_cfg = AgentTrajectoryReplayConfig(trace_files=[str(tmp_path / "sg.json")])
    sg_rec: Dict[str, object] = {
        "conversations": [
            "ignored_non_dict",
            {"from": "system", "value": "Sys prompt"},
            {"from": "human", "value": "Run tool"},
            {"from": "function_call", "value": json.dumps({"name": "lookup", "arguments": {"q": "a"}})},
            {"from": "observation", "value": "{not json plain text"},
            {"from": "function_call", "value": "{bad json"},
            {"from": "observation", "value": "plain obs"},
            {"from": "gpt", "value": "Final answer"},
        ]
    }
    sg_graph, _ = compile_trajectory_record(
        sg_rec, session_id="sg1", source_file="sg.json", base_dir=tmp_path, cfg=sg_cfg, tokenizer=tok
    )
    assert len(sg_graph.events) == 3

    atif_cfg = AgentTrajectoryReplayConfig(
        trace_files=[str(tmp_path / "a.json")],
        max_turns_per_session=2,
    )
    empty_atif, _ = compile_trajectory_record(
        {"schema_version": "ATIF-v1.8", "steps": []},
        session_id="a0",
        source_file="a.json",
        base_dir=tmp_path,
        cfg=atif_cfg,
        tokenizer=tok,
    )
    assert not empty_atif.events

    atif_rec: Dict[str, object] = {
        "steps": [
            "ignored_step",
            {"role": "unknown_role", "message": "skip"},
            {
                "role": "agent",
                "message": "First step with no prior prompt",
                "thought": "Thinking carefully.",
                "tool_calls": [{"name": "ls", "arguments": {}}],
            },
            {"role": "observation", "message": "file1.py file2.py"},
            {"role": "observation", "observation_results": ["non_dict_obs", {"content": "ok"}]},
            {"role": "agent", "message": "Second step"},
            {"role": "agent", "message": "Third step capped by max_turns_per_session"},
        ]
    }
    atif_graph, atif_fmt = compile_trajectory_record(
        atif_rec, session_id="a1", source_file="a.json", base_dir=tmp_path, cfg=atif_cfg, tokenizer=tok
    )
    assert atif_fmt == AgentTrajectoryFormat.ATIF
    assert len(atif_graph.events) == 2


# Generator initialization validates config/tokenizer/paths, deduplicates session IDs, enforces num_dataset_entries, streams HF datasets, and gives clear split errors.
# Input: missing config/tokenizer/files/dirs, duplicate IDs, skip_invalid_files toggles, mocked datasets.load_dataset (success + split ValueError/KeyError).
# Expected: proper exceptions on invalid inputs, informative split error hints, and deterministic sessions on valid inputs.
def test_generator_error_guards_and_hf_streaming(tmp_path: Path) -> None:
    tok = _fake_tokenizer()
    with pytest.raises(ValueError, match="agent_trajectory_replay configuration is required"):
        AgentTrajectoryReplayDataGenerator(
            APIConfig(type=APIType.Chat), DataConfig(type=DataGenType.AgentTrajectoryReplay), tok
        )

    good_file = tmp_path / "ok.jsonl"
    rec = {"session_id": "dup_id", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}
    good_file.write_text(json.dumps(rec) + "\n" + json.dumps(rec) + "\n" + json.dumps(rec) + "\n", encoding="utf-8")
    ok_cfg = DataConfig(
        type=DataGenType.AgentTrajectoryReplay,
        agent_trajectory_replay=AgentTrajectoryReplayConfig(trace_files=[str(good_file)], num_dataset_entries=2),
    )
    with pytest.raises(ValueError, match="Tokenizer is required"):
        AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), ok_cfg, None)

    gen_local = AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), ok_cfg, tok)
    assert gen_local.get_session_count() == 2

    missing_dir_cfg = DataConfig(
        type=DataGenType.AgentTrajectoryReplay,
        agent_trajectory_replay=AgentTrajectoryReplayConfig(trace_directory=str(tmp_path / "no_such_dir")),
    )
    with pytest.raises(FileNotFoundError, match="Trajectory directory not found"):
        AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), missing_dir_cfg, tok)

    missing_file_strict = DataConfig(
        type=DataGenType.AgentTrajectoryReplay,
        agent_trajectory_replay=AgentTrajectoryReplayConfig(
            trace_files=[str(tmp_path / "missing.json")], skip_invalid_files=False
        ),
    )
    with pytest.raises(FileNotFoundError, match="Trajectory file not found"):
        AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), missing_file_strict, tok)

    missing_file_skip = DataConfig(
        type=DataGenType.AgentTrajectoryReplay,
        agent_trajectory_replay=AgentTrajectoryReplayConfig(
            trace_files=[str(tmp_path / "missing.json")], skip_invalid_files=True
        ),
    )
    with pytest.raises(ValueError, match="No valid agent trajectories found"):
        AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), missing_file_skip, tok)

    bad_schema_file = tmp_path / "bad_schema.jsonl"
    bad_schema_file.write_text(json.dumps({"unknown": 1}) + "\n" + json.dumps(rec) + "\n", encoding="utf-8")
    strict_schema_cfg = DataConfig(
        type=DataGenType.AgentTrajectoryReplay,
        agent_trajectory_replay=AgentTrajectoryReplayConfig(trace_files=[str(bad_schema_file)], skip_invalid_files=False),
    )
    with pytest.raises(ValueError, match="Could not detect trajectory format"):
        AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), strict_schema_cfg, tok)

    skip_schema_cfg = DataConfig(
        type=DataGenType.AgentTrajectoryReplay,
        agent_trajectory_replay=AgentTrajectoryReplayConfig(trace_files=[str(bad_schema_file)], skip_invalid_files=True),
    )
    gen_skip = AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), skip_schema_cfg, tok)
    assert gen_skip.get_session_count() == 1

    # Mocked HuggingFace streaming (string, dict, and split-not-found ValueError + KeyError).
    hf_rows: List[Dict[str, object]] = [
        {"task_id": "hf_1", "messages": [{"role": "user", "content": "Solve"}, {"role": "assistant", "content": "Solved"}]},
    ]
    with patch("datasets.load_dataset", return_value=iter(hf_rows)) as mock_load:
        hf_str_cfg = DataConfig(
            type=DataGenType.AgentTrajectoryReplay,
            agent_trajectory_replay=AgentTrajectoryReplayConfig(hf_dataset_path="org/agent-trajs"),
        )
        gen_hf_str = AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), hf_str_cfg, tok)
        assert gen_hf_str.get_session_count() == 1
        assert len(list(gen_hf_str.get_session_events(0))) == 1
        mock_load.assert_called_once_with("org/agent-trajs", split="train", streaming=True)

    with patch("datasets.load_dataset", return_value=iter(hf_rows)) as mock_load_dict:
        hf_dict_cfg = DataConfig(
            type=DataGenType.AgentTrajectoryReplay,
            agent_trajectory_replay=AgentTrajectoryReplayConfig(
                hf_dataset_path={"path": "org/agent-trajs", "name": "v2", "split": "test"}
            ),
        )
        gen_hf_dict = AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), hf_dict_cfg, tok)
        assert gen_hf_dict.get_session_count() == 1
        mock_load_dict.assert_called_once_with("org/agent-trajs", name="v2", split="test", streaming=True)

    with patch("datasets.load_dataset", side_effect=ValueError('Unknown split "train". Should be one of ["tool", "xml"].')):
        hf_bad_split_cfg = DataConfig(
            type=DataGenType.AgentTrajectoryReplay,
            agent_trajectory_replay=AgentTrajectoryReplayConfig(hf_dataset_path="SWE-bench/SWE-smith-trajectories"),
        )
        with pytest.raises(ValueError, match="SWE-smith-trajectories.*split='train'.*tool"):
            AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), hf_bad_split_cfg, tok)

    with patch("datasets.load_dataset", side_effect=KeyError("train")):
        hf_key_err_cfg = DataConfig(
            type=DataGenType.AgentTrajectoryReplay,
            agent_trajectory_replay=AgentTrajectoryReplayConfig(hf_dataset_path="org/custom-splits"),
        )
        with pytest.raises(ValueError, match="split='train'"):
            AgentTrajectoryReplayDataGenerator(APIConfig(type=APIType.Chat), hf_key_err_cfg, tok)
