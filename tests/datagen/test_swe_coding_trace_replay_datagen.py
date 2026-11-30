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

"""Unit and mock end-to-end tests for SWECodingTraceReplayDataGenerator."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest
import yaml

from inference_perf.config import (
    APIConfig,
    APIType,
    Config,
    DataConfig,
    DataGenType,
    LoadConfig,
    LoadType,
    SWECodingTraceReplayConfig,
)
from inference_perf.datagen.replay.swe_coding_trace_replay_datagen import (
    SWECodingTraceReplayDataGenerator,
    compile_swe_trajectory_to_graph,
)


def _make_swe_record(idx: int, num_turns: int = 10) -> Dict[str, Any]:
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": "You are a coding assistant working in /testbed."},
        {
            "role": "user",
            "content": [{"type": "text", "text": f"Fix bug #{idx} in module_{idx}.py and verify with pytest."}],
        },
    ]
    for t in range(num_turns):
        call_id = f"toolu_{idx}_{t}"
        msgs.append(
            {
                "role": "assistant",
                "content": f"Step {t}: inspecting file_{idx}_{t}.py and running targeted pytest.",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps({"command": f"pytest tests/test_{idx}_{t}.py"}),
                        },
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_ids": [call_id],
                "content": [{"type": "text", "text": f"OBSERVATION {idx}/{t}:\n" + ("def fn(x): return x + 1\n" * 12)}],
            }
        )
    return {
        "traj_id": f"repo__proj.commit{idx}.traj{idx}",
        "instance_id": f"repo__proj.commit{idx}",
        "model": "claude-3-7-sonnet",
        "resolved": True,
        "messages": msgs,
    }


def _write_swe_jsonl(path: Path, count: int = 6, num_turns: int = 10) -> Path:
    with path.open("w", encoding="utf-8") as f:
        for i in range(count):
            f.write(json.dumps(_make_swe_record(i, num_turns=num_turns)) + "\n")
    return path


def _write_qwencoder_jsonl(path: Path) -> Path:
    rows = [
        {
            "chat_id": 100,
            "parent_chat_id": -1,
            "timestamp": 0.1,
            "input_length": 128,
            "output_length": 250,
            "type": "coder",
            "turn": 1,
            "hash_ids": [0, 1, 2, 3, 10, 11, 12, 13],
        },
        {
            "chat_id": 101,
            "parent_chat_id": -1,
            "timestamp": 0.2,
            "input_length": 128,
            "output_length": 20,
            "type": "coder",
            "turn": 1,
            "hash_ids": [0, 1, 2, 3, 20, 21, 22, 23],
        },
        {
            "chat_id": 102,
            "parent_chat_id": 100,
            "timestamp": 0.3,
            "input_length": 256,
            "output_length": 80,
            "type": "coder",
            "turn": 2,
            "hash_ids": [0, 1, 2, 3, 10, 11, 12, 13, 30, 31],
        },
    ]
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def test_graph_compilation_and_prefix_monotonicity() -> None:
    rec = _make_swe_record(0, num_turns=12)
    graph = compile_swe_trajectory_to_graph(
        record=rec,
        session_id="swe0_test",
        source_file="test.jsonl",
        model_name="Qwen/Qwen3-32B-FP8",
        seed=101,
        min_turns=8,
        max_turns_per_session=10,
        min_output_tokens=32,
        max_output_tokens=96,
        tool_think_time_min_ms=500,
        tool_think_time_max_ms=1500,
    )
    assert graph is not None
    assert len(graph.events) == 10
    assert graph.root_event_ids == ["turn_0"]

    prev_msgs: List[Dict[str, Any]] = []
    prev_tokens = 0
    for t in range(10):
        ev = graph.events[f"turn_{t}"]
        if t == 0:
            assert ev.predecessor_event_ids == []
            assert ev.wait_ms == 0
        else:
            assert ev.predecessor_event_ids == [f"turn_{t - 1}"]
            assert 500 <= ev.wait_ms <= 1500

        # Strict prefix monotonicity of messages & token counts across turns
        assert len(ev.call.messages) > len(prev_msgs)
        assert ev.call.messages[: len(prev_msgs)] == prev_msgs
        assert ev.call.total_input_tokens > prev_tokens
        assert 32 <= ev.call.expected_output_tokens <= 96
        assert ev.call.tool_definitions is None
        assert ev.call.expected_output_is_tool_call is False

        prev_msgs = ev.call.messages
        prev_tokens = ev.call.total_input_tokens

    assert graph.events["turn_9"].is_user_facing is True


def test_seed_determinism_and_request_body_ignore_eos(tmp_path: Path) -> None:
    trace_file = _write_swe_jsonl(tmp_path / "swe.jsonl", count=8, num_turns=9)

    def _build(seed: int) -> SWECodingTraceReplayDataGenerator:
        cfg = DataConfig(
            type=DataGenType.SWECodingTraceReplay,
            swe_coding_trace_replay=SWECodingTraceReplayConfig(
                trace_file=str(trace_file),
                min_turns=8,
                max_turns_per_session=9,
                min_output_tokens=32,
                max_output_tokens=96,
                tool_think_time_min_ms=500,
                tool_think_time_max_ms=1500,
                seed=seed,
                use_static_model=True,
                static_model_name="Qwen/Qwen3-32B-FP8",
            ),
        )
        return SWECodingTraceReplayDataGenerator(APIConfig(type=APIType.Chat), cfg, tokenizer=None, base_seed=seed)

    g1 = _build(101)
    g2 = _build(101)
    g3 = _build(102)

    assert g1.get_session_count() == 8
    assert g1._session_ids == g2._session_ids
    assert g1._session_ids != g3._session_ids

    # Check identical lazy events & wire payload preserves ignore_eos=True
    ev1 = g1.get_session_events(0)
    ev2 = g2.get_session_events(0)
    assert len(ev1) == len(ev2) == 9

    api1 = g1.load_lazy_data(ev1[2])
    api2 = g2.load_lazy_data(ev2[2])
    body1 = asyncio.run(api1.to_request_body("Qwen/Qwen3-32B-FP8", max_tokens=100, ignore_eos=True, streaming=True))
    body2 = asyncio.run(api2.to_request_body("Qwen/Qwen3-32B-FP8", max_tokens=100, ignore_eos=True, streaming=True))
    assert body1 == body2
    assert body1["ignore_eos"] is True
    assert 32 <= body1["max_tokens"] <= 96
    assert api1.labels == {"workload_type": "swe_coding", "turn_index": "2"}


def test_qwen_coder_oneshot_mixing_and_shared_hash_prefix(tmp_path: Path) -> None:
    swe_file = _write_swe_jsonl(tmp_path / "swe.jsonl", count=4, num_turns=8)
    qwen_file = _write_qwencoder_jsonl(tmp_path / "qwen.jsonl")

    cfg = DataConfig(
        type=DataGenType.SWECodingTraceReplay,
        swe_coding_trace_replay=SWECodingTraceReplayConfig(
            trace_file=str(swe_file),
            min_turns=8,
            max_turns_per_session=8,
            min_output_tokens=32,
            max_output_tokens=96,
            seed=201,
            oneshot_trace_file=str(qwen_file),
            oneshot_count=4,
            oneshot_min_input_tokens=64,
            oneshot_max_input_tokens=4096,
            oneshot_block_size=16,
            use_static_model=True,
            static_model_name="Qwen/Qwen3-32B-FP8",
        ),
    )
    gen = SWECodingTraceReplayDataGenerator(APIConfig(type=APIType.Chat), cfg, tokenizer=None, base_seed=201)
    assert gen.get_session_count() == 8

    oneshot_prompts: Dict[int, str] = {}
    swe_count = 0
    oneshot_count = 0
    for sidx in range(gen.get_session_count()):
        evs = gen.get_session_events(sidx)
        api = gen.load_lazy_data(evs[0])
        wtype = (api.labels or {}).get("workload_type")
        if wtype == "swe_coding":
            swe_count += 1
            assert len(evs) == 8
        elif wtype == "qwen_coder_oneshot":
            oneshot_count += 1
            assert len(evs) == 1
            body = asyncio.run(api.to_request_body("Qwen/Qwen3-32B-FP8", max_tokens=100, ignore_eos=True, streaming=True))
            assert body["ignore_eos"] is True
            assert 32 <= body["max_tokens"] <= 96
            sid = gen._session_ids[sidx]
            chat_id = int(sid.split("chat")[1])
            oneshot_prompts[chat_id] = str(body["messages"][1]["content"])

    assert swe_count == 4
    assert oneshot_count == 4
    # chat_id 100 and 101 share hash_ids [0, 1, 2, 3] and diverge at block 4 -> identical leading prefix, different suffix
    p100 = oneshot_prompts[100]
    p101 = oneshot_prompts[101]
    assert p100 != p101
    assert p100[:80] == p101[:80]


def test_config_validation_rules(tmp_path: Path) -> None:
    swe_file = _write_swe_jsonl(tmp_path / "swe.jsonl", count=2, num_turns=8)

    with pytest.raises(ValueError, match="requires 'data.swe_coding_trace_replay'"):
        DataConfig(type=DataGenType.SWECodingTraceReplay)

    with pytest.raises(ValueError, match="requires load.type 'trace_session_replay'"):
        Config(
            data=DataConfig(
                type=DataGenType.SWECodingTraceReplay,
                swe_coding_trace_replay=SWECodingTraceReplayConfig(trace_file=str(swe_file)),
            ),
            load=LoadConfig(type=LoadType.CONSTANT),
        )

    with pytest.raises(ValueError, match="oneshot_trace_file must be configured"):
        SWECodingTraceReplayConfig(trace_file=str(swe_file), oneshot_count=5)


def test_mock_server_cli_dry_run(tmp_path: Path) -> None:
    swe_file = _write_swe_jsonl(tmp_path / "swe.jsonl", count=3, num_turns=8)
    out_dir = tmp_path / "reports"
    cfg_path = tmp_path / "mock_swe.yaml"

    cfg_dict = {
        "api": {"type": "chat", "streaming": False},
        "server": {"type": "mock", "model_name": "mock-swe", "base_url": "http://mock", "ignore_eos": True},
        "data": {
            "type": "swe_coding_trace_replay",
            "swe_coding_trace_replay": {
                "trace_file": str(swe_file),
                "min_turns": 8,
                "max_turns_per_session": 8,
                "min_output_tokens": 32,
                "max_output_tokens": 64,
                "tool_think_time_min_ms": 0,
                "tool_think_time_max_ms": 0,
                "seed": 101,
                "use_static_model": True,
                "static_model_name": "mock-swe",
            },
        },
        "load": {
            "type": "trace_session_replay",
            "num_workers": 1,
            "base_seed": 101,
            "stages": [{"concurrent_sessions": 3, "num_sessions": 3}],
        },
        "report": {
            "request_lifecycle": {"summary": True, "per_stage": True, "per_request": True},
            "session_lifecycle": {"summary": True, "per_stage": True, "per_session": True},
        },
        "storage": {"local_storage": {"path": str(out_dir)}},
    }
    cfg_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")

    # Reduce MockModelServerClient default 1.0s mock latency via tiny wrapper so dry-run completes in <2s
    repo_root = Path(__file__).resolve().parents[2]
    run_code = (
        "import sys\n"
        "from inference_perf.client.modelserver.mock_client import MockModelServerClient\n"
        "_orig = MockModelServerClient.__init__\n"
        "def _fast(self, *a, **kw):\n"
        "    kw['mock_latency'] = 0.0\n"
        "    _orig(self, *a, **kw)\n"
        "MockModelServerClient.__init__ = _fast\n"
        "from inference_perf.main import main_cli\n"
        f"sys.argv = ['inference-perf', '--config_file', {str(cfg_path)!r}]\n"
        "main_cli()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", run_code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    summary_path = out_dir / "summary_lifecycle_metrics.json"
    stage_path = out_dir / "stage_0_lifecycle_metrics.json"
    per_req_path = out_dir / "per_request_lifecycle_metrics.json"
    assert summary_path.is_file()
    assert stage_path.is_file()
    assert per_req_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["successes"]["count"] == 24
    assert summary["failures"]["count"] == 0
