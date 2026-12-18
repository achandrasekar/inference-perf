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

"""Multimodal GUI step-trajectory adapter (OSWorld, AndroidWorld, WebArena, MKA)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Dict, List, Optional, Union

from inference_perf.config import AgentTrajectoryReplayConfig
from inference_perf.datagen.replay.agent_trajectory.common import (
    GUI_DEFAULT_SYSTEM_PROMPT,
    CumulativeTokenCounter,
    _bound_wait_ms,
    _build_turn_segments,
    _clamp_output_tokens,
    _coerce_non_negative_int,
    _coerce_positive_int,
    _normalize_tool_definitions,
    _resolve_image_part,
    _synthetic_image_part,
)
from inference_perf.datagen.replay.replay_graph_types import GraphCall, GraphEvent, ReplayGraph
from inference_perf.utils.custom_tokenizer import CustomTokenizer


def compile_multimodal_gui_trajectory(
    record: Mapping[str, object],
    *,
    session_id: str,
    source_file: str,
    base_dir: Optional[Path],
    cfg: AgentTrajectoryReplayConfig,
    tokenizer: CustomTokenizer,
) -> ReplayGraph:
    """Compile a step-based multimodal GUI trajectory (OSWorld / AndroidWorld / WebArena / MKA)."""
    raw_traj = record.get(cfg.messages_field) if cfg.messages_field else record.get("trajectory")
    if isinstance(raw_traj, str):
        raw_traj = json.loads(raw_traj)
    if not isinstance(raw_traj, list) or not raw_traj:
        return ReplayGraph(events={}, root_event_ids=[], source_file=source_file)

    system_prompt = str(record.get("system_prompt") or GUI_DEFAULT_SYSTEM_PROMPT)
    instruction = str(record.get("instruction") or record.get("goal") or record.get("task") or "Complete the GUI task.")
    model_name = str(record.get("model") or "")
    tool_defs = _normalize_tool_definitions(record.get("tools") or record.get("tool_definitions"))

    events: Dict[str, GraphEvent] = {}
    root_ids: List[str] = []
    history: List[Dict[str, object]] = [{"role": "system", "content": system_prompt}]
    token_counter = CumulativeTokenCounter(tokenizer)
    token_counter.add_message(history[0])
    prev_event_id: Optional[str] = None
    prev_msg_count = 0
    prev_assistant_idx: Optional[int] = None
    # Step t's execution_time_ms is the environment action duration AFTER step t's LLM decision,
    # so it becomes the wait_ms BEFORE step t+1 (step 0 always has wait_ms=0).
    pending_wait_ms: Optional[int] = None
    turn_idx = 0

    for step_idx, raw_step in enumerate(raw_traj):
        if not isinstance(raw_step, dict):
            continue
        if cfg.max_turns_per_session is not None and turn_idx >= cfg.max_turns_per_session:
            break

        text_chunks: List[str] = []
        if turn_idx == 0:
            text_chunks.append(f"Task instruction: {instruction}")
        else:
            text_chunks.append(f"Step {step_idx + 1} observation:")
        for obs_key in ("observation", "accessibility_tree", "dom", "ui_tree", "text"):
            val = raw_step.get(obs_key)
            if isinstance(val, str) and val.strip():
                text_chunks.append(val)
        obs_text = "\n\n".join(text_chunks)

        w_hint = _coerce_positive_int(raw_step.get("image_width") or raw_step.get("width"))
        h_hint = _coerce_positive_int(raw_step.get("image_height") or raw_step.get("height"))
        img_source: object = None
        for img_key in ("image_url", "image_base64", "screenshot_path", "screenshot", "image"):
            candidate = raw_step.get(img_key)
            if candidate is not None and candidate != "":
                img_source = candidate
                break

        img_part: Optional[Dict[str, object]] = None
        if isinstance(img_source, str) and raw_step.get("image_base64") and not img_source.startswith("data:"):
            img_part = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_source}"}}
        elif img_source is not None:
            img_part = _resolve_image_part(
                img_source,
                base_dir=base_dir,
                cfg=cfg,
                rng_label=f"{session_id}:gui_{step_idx}",
                width_hint=w_hint,
                height_hint=h_hint,
            )
        elif cfg.synthesize_missing_images:
            img_part = _synthetic_image_part(
                w_hint or cfg.default_synthetic_image_width,
                h_hint or cfg.default_synthetic_image_height,
                cfg.seed,
                f"{session_id}:gui_{step_idx}",
            )

        user_content: Union[str, List[Dict[str, object]]] = (
            [{"type": "text", "text": obs_text}, img_part] if img_part is not None else obs_text
        )
        user_msg: Dict[str, object] = {"role": "user", "content": user_content}
        history.append(user_msg)
        token_counter.add_message(user_msg)

        event_id = f"{session_id}:gui_{turn_idx}"
        input_msgs = [dict(m) for m in history]
        segments = _build_turn_segments(prev_event_id, prev_msg_count, len(input_msgs), prev_assistant_idx)

        thought = str(raw_step.get("agent_thought") or raw_step.get("thought") or raw_step.get("reasoning") or "").strip()
        action_raw = raw_step.get("action") or raw_step.get("response") or ""
        action = action_raw if isinstance(action_raw, str) else json.dumps(action_raw, ensure_ascii=False)
        expected_text = f"{thought}\n{action}".strip() if thought and action else (thought or action)
        recorded_out = _coerce_positive_int(raw_step.get("output_tokens") or raw_step.get("completion_tokens"))
        raw_out_tokens = (
            recorded_out
            if recorded_out is not None
            else int(tokenizer.count_tokens_unbounded(expected_text, add_special_tokens=False))
        )
        expected_out_tokens = _clamp_output_tokens(raw_out_tokens, cfg)

        wait_ms = 0 if turn_idx == 0 else _bound_wait_ms(pending_wait_ms, cfg)
        pending_wait_ms = _coerce_non_negative_int(raw_step.get("execution_time_ms"))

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
                expected_output_is_tool_call=False,
                expected_output_tool_names=None,
                attributes={"format": "multimodal_gui", "step_index": turn_idx},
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
        asst_msg: Dict[str, object] = {"role": "assistant", "content": expected_text}
        history.append(asst_msg)
        token_counter.add_message(asst_msg)
        turn_idx += 1

    return ReplayGraph(events=events, root_event_ids=root_ids, source_file=source_file)
