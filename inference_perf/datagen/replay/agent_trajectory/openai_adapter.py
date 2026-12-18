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

"""OpenAI Chat and ShareGPT/ToolACE message-list adapter for agent trajectory replay."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Dict, List, Optional

from inference_perf.config import AgentTrajectoryReplayConfig
from inference_perf.datagen.replay.agent_trajectory.common import (
    CumulativeTokenCounter,
    _bound_wait_ms,
    _build_turn_segments,
    _clamp_output_tokens,
    _coerce_positive_int,
    _extract_end_ts_ms,
    _extract_tool_names,
    _normalize_content,
    _normalize_tool_calls,
    _normalize_tool_definitions,
    _parse_timestamp_ms,
)
from inference_perf.datagen.replay.replay_graph_types import GraphCall, GraphEvent, ReplayGraph
from inference_perf.utils.custom_tokenizer import CustomTokenizer


def _expand_sharegpt_conversations(conversations: Sequence[object]) -> List[Dict[str, object]]:
    """Convert ShareGPT/ToolACE ``conversations`` entries into OpenAI chat message dicts."""
    messages: List[Dict[str, object]] = []
    pending_tool_ids: List[str] = []
    call_counter = 0
    for idx, entry in enumerate(conversations):
        if not isinstance(entry, dict):
            continue
        sender = str(entry.get("from") or entry.get("role") or "").lower()
        value = entry.get("value", entry.get("content", ""))
        if sender == "system":
            messages.append({"role": "system", "content": str(value)})
        elif sender in ("human", "user"):
            messages.append({"role": "user", "content": str(value)})
        elif sender in ("gpt", "assistant"):
            messages.append({"role": "assistant", "content": str(value)})
        elif sender == "function_call":
            calls = _normalize_tool_calls(value, f"sg_{idx}")
            if not calls and isinstance(value, str):
                try:
                    single = json.loads(value)
                    if isinstance(single, dict):
                        calls = _normalize_tool_calls([single], f"sg_{idx}")
                except json.JSONDecodeError:
                    calls = []
            for tc in calls:
                call_counter += 1
                tc["id"] = f"call_sg_{call_counter}"
            pending_tool_ids = [str(tc["id"]) for tc in calls]
            messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        elif sender in ("observation", "tool"):
            parsed_obs: object = value
            if isinstance(value, str) and value.strip().startswith(("[", "{")):
                try:
                    parsed_obs = json.loads(value)
                except json.JSONDecodeError:
                    parsed_obs = value
            if isinstance(parsed_obs, list):
                for obs_idx, obs in enumerate(parsed_obs):
                    tc_id = pending_tool_ids[obs_idx] if obs_idx < len(pending_tool_ids) else f"call_sg_obs_{idx}_{obs_idx}"
                    obs_text = json.dumps(obs.get("results", obs), ensure_ascii=False) if isinstance(obs, dict) else str(obs)
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": obs_text})
            else:
                tc_id = pending_tool_ids[0] if pending_tool_ids else f"call_sg_obs_{idx}"
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": str(value)})
            pending_tool_ids = []
    return messages


def compile_openai_messages(
    record: Mapping[str, object],
    *,
    session_id: str,
    source_file: str,
    base_dir: Optional[Path],
    cfg: AgentTrajectoryReplayConfig,
    tokenizer: CustomTokenizer,
) -> ReplayGraph:
    """Compile an OpenAI Chat / ShareGPT trajectory record into a causal ``ReplayGraph``."""
    raw_seq: object = None
    if cfg.messages_field and cfg.messages_field in record:
        raw_seq = record[cfg.messages_field]
    else:
        for key in ("messages", "trajectory", "conversations"):
            if key in record and record[key] is not None:
                raw_seq = record[key]
                break
    if isinstance(raw_seq, str):
        raw_seq = json.loads(raw_seq)
    if not isinstance(raw_seq, list) or not raw_seq:
        return ReplayGraph(events={}, root_event_ids=[], source_file=source_file)

    first_dict = next((m for m in raw_seq if isinstance(m, dict)), None)
    is_sharegpt = first_dict is not None and "from" in first_dict and "role" not in first_dict
    raw_messages: List[Dict[str, object]] = (
        _expand_sharegpt_conversations(raw_seq) if is_sharegpt else [dict(m) for m in raw_seq if isinstance(m, dict)]
    )

    tool_defs = _normalize_tool_definitions(record.get("tools") or record.get("tool_definitions"))
    model_name = str(record.get("model") or "")

    raw_timestamps = record.get("timestamps")
    timestamps: List[Optional[int]] = (
        [_parse_timestamp_ms(v) for v in raw_timestamps] if isinstance(raw_timestamps, list) else []
    )
    if isinstance(record.get("system"), str) and record["system"]:
        if not raw_messages or raw_messages[0].get("role") != "system":
            raw_messages.insert(0, {"role": "system", "content": str(record["system"])})
            # Keep message-aligned timestamps synchronized when prepending a top-level system prompt.
            if timestamps and len(timestamps) < len(raw_messages):
                timestamps.insert(0, None)

    raw_latencies = record.get("step_latencies_ms") or record.get("wait_ms_list")
    latencies: List[Optional[int]] = (
        [int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None for v in raw_latencies]
        if isinstance(raw_latencies, list)
        else []
    )

    events: Dict[str, GraphEvent] = {}
    root_ids: List[str] = []
    history: List[Dict[str, object]] = []
    token_counter = CumulativeTokenCounter(tokenizer)
    prev_event_id: Optional[str] = None
    prev_msg_count = 0
    prev_assistant_idx: Optional[int] = None
    prev_asst_ts_ms: Optional[int] = None
    prev_asst_end_ts_ms: Optional[int] = None
    last_non_asst_ts_ms: Optional[int] = None
    turn_idx = 0

    for msg_idx, raw_msg in enumerate(raw_messages):
        role = str(raw_msg.get("role") or "user")
        content = _normalize_content(
            raw_msg.get("content", ""),
            base_dir=base_dir,
            cfg=cfg,
            rng_label=f"{session_id}:m{msg_idx}",
        )
        tool_calls = _normalize_tool_calls(raw_msg.get("tool_calls"), f"{session_id}_{msg_idx}")
        reasoning = raw_msg.get("reasoning_content") or raw_msg.get("reasoning")
        reasoning_str = str(reasoning) if isinstance(reasoning, str) and reasoning else None
        msg_ts = timestamps[msg_idx] if msg_idx < len(timestamps) else _parse_timestamp_ms(raw_msg.get("timestamp"))

        if role != "assistant":
            entry: Dict[str, object] = {"role": role, "content": content}
            if role == "tool" and raw_msg.get("tool_call_id"):
                entry["tool_call_id"] = str(raw_msg["tool_call_id"])
            history.append(entry)
            token_counter.add_message(entry)
            if role in ("user", "tool") and msg_ts is not None:
                last_non_asst_ts_ms = msg_ts
            continue

        if cfg.max_turns_per_session is not None and turn_idx >= cfg.max_turns_per_session:
            break
        if not history:
            # Skip leading assistant-only greeting that has no prompt.
            asst_msg: Dict[str, object] = {"role": "assistant", "content": content}
            if tool_calls:
                asst_msg["tool_calls"] = tool_calls
            history.append(asst_msg)
            token_counter.add_message(asst_msg)
            continue

        event_id = f"{session_id}:turn_{turn_idx}"
        input_msgs = [dict(m) for m in history]
        segments = _build_turn_segments(prev_event_id, prev_msg_count, len(input_msgs), prev_assistant_idx)

        expected_text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        token_basis = expected_text
        if reasoning_str:
            token_basis = f"{reasoning_str}\n{token_basis}" if token_basis else reasoning_str
        if tool_calls:
            tc_json = json.dumps(tool_calls, ensure_ascii=False)
            token_basis = f"{token_basis}\n{tc_json}" if token_basis else tc_json
        recorded_out = _coerce_positive_int(raw_msg.get("output_tokens") or raw_msg.get("completion_tokens"))
        raw_out_tokens = (
            recorded_out
            if recorded_out is not None
            else int(tokenizer.count_tokens_unbounded(token_basis, add_special_tokens=False))
        )
        expected_out_tokens = _clamp_output_tokens(raw_out_tokens, cfg)

        raw_wait: Optional[int] = None
        if turn_idx == 0:
            raw_wait = 0
        elif turn_idx - 1 < len(latencies) and latencies[turn_idx - 1] is not None:
            raw_wait = latencies[turn_idx - 1]
        elif msg_ts is not None:
            if last_non_asst_ts_ms is not None and (prev_asst_ts_ms is None or last_non_asst_ts_ms > prev_asst_ts_ms):
                raw_wait = max(0, msg_ts - last_non_asst_ts_ms)
            elif prev_asst_end_ts_ms is not None:
                raw_wait = max(0, msg_ts - prev_asst_end_ts_ms)
            elif prev_asst_ts_ms is not None:
                raw_wait = max(0, msg_ts - prev_asst_ts_ms)
        wait_ms = 0 if turn_idx == 0 else _bound_wait_ms(raw_wait, cfg)

        last_non_asst_ts_ms = None
        prev_asst_ts_ms = msg_ts
        prev_asst_end_ts_ms = _extract_end_ts_ms(raw_msg, msg_ts)

        tool_names = _extract_tool_names(tool_calls)
        preds = [prev_event_id] if prev_event_id is not None else []
        dep_types = {prev_event_id: "full_match"} if prev_event_id is not None else {}

        events[event_id] = GraphEvent(
            event_id=event_id,
            call=GraphCall(
                call_id=event_id,
                model=model_name,
                messages=input_msgs,
                expected_output=expected_text,
                input_segments=segments,
                total_input_tokens=token_counter.total,
                expected_output_tokens=expected_out_tokens,
                temperature=None,
                max_tokens_recorded=expected_out_tokens,
                tool_definitions=tool_defs,
                expected_output_is_tool_call=bool(tool_calls),
                expected_output_tool_names=tool_names or None,
                attributes={"format": "openai_messages", "turn_index": turn_idx},
                max_retained_images=cfg.image_retention_window,
            ),
            predecessor_event_ids=preds,
            predecessor_dependency_types=dep_types,
            wait_ms=wait_ms,
            t_start_ms=0,
            t_end_ms=0,
        )
        if not preds:
            root_ids.append(event_id)

        prev_event_id = event_id
        prev_msg_count = len(input_msgs)
        prev_assistant_idx = len(history)

        recorded_asst: Dict[str, object] = {"role": "assistant", "content": content}
        if tool_calls:
            recorded_asst["tool_calls"] = tool_calls
        if reasoning_str:
            recorded_asst["reasoning_content"] = reasoning_str
        history.append(recorded_asst)
        token_counter.add_message(recorded_asst)
        turn_idx += 1

    return ReplayGraph(events=events, root_event_ids=root_ids, source_file=source_file)
