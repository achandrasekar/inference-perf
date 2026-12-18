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

"""Harbor ATIF v1.x trajectory adapter (including inline observations and subagent references)."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Tuple

from inference_perf.config import AgentTrajectoryReplayConfig, ToolImageAttachment
from inference_perf.datagen.replay.agent_trajectory.common import (
    CumulativeTokenCounter,
    TrajectoryRecord,
    _bound_wait_ms,
    _build_turn_segments,
    _clamp_output_tokens,
    _coerce_positive_int,
    _extract_end_ts_ms,
    _extract_explicit_wait_ms,
    _extract_tool_names,
    _load_json_dict,
    _normalize_content,
    _normalize_tool_calls,
    _normalize_tool_definitions,
    _parse_timestamp_ms,
    _split_content_images,
)
from inference_perf.datagen.replay.replay_graph_types import GraphCall, GraphEvent, ReplayGraph
from inference_perf.utils.custom_tokenizer import CustomTokenizer

logger = logging.getLogger(__name__)


def _max_optional_ts(a: Optional[int], b: Optional[int]) -> Optional[int]:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)


def _extract_subagent_refs(raw_refs: object) -> List[Mapping[str, object]]:
    """Normalize ATIF ``subagent_trajectory_ref`` (single dict or list of dicts)."""
    if isinstance(raw_refs, dict):
        return [raw_refs]
    if isinstance(raw_refs, list):
        return [ref for ref in raw_refs if isinstance(ref, dict)]
    return []


def _compile_subagent_record(
    sub_record: Mapping[str, object],
    *,
    session_id: str,
    turn_idx: int,
    sa_idx: int,
    source_file: str,
    sub_base_dir: Optional[Path],
    cfg: AgentTrajectoryReplayConfig,
    tokenizer: CustomTokenizer,
    parent_event_id: str,
    parent_suffix: Optional[str],
    visited_paths: FrozenSet[Path],
) -> Tuple[Dict[str, GraphEvent], List[str], Optional[int]]:
    """Compile one subagent ATIF record and return ``(events, terminal_event_ids, latest_end_ts_ms)``."""
    sub_prefix = f"{session_id}:s{turn_idx}:sa{sa_idx}"
    sub_suffix = f"{parent_suffix or ''}::sa:{turn_idx}_{sa_idx}"
    sub_graph, sub_end_ts = _compile_atif_graph(
        sub_record,
        session_id=sub_prefix,
        source_file=source_file,
        base_dir=sub_base_dir,
        cfg=cfg,
        tokenizer=tokenizer,
        parent_event_id=parent_event_id,
        session_id_suffix=sub_suffix,
        visited_paths=visited_paths,
    )
    if not sub_graph.events:
        return {}, [], sub_end_ts
    referenced = {p for ev in sub_graph.events.values() for p in ev.predecessor_event_ids}
    terminals = [eid for eid in sub_graph.events if eid not in referenced]
    return sub_graph.events, terminals, sub_end_ts


def _compile_atif_graph(
    record: Mapping[str, object],
    *,
    session_id: str,
    source_file: str,
    base_dir: Optional[Path],
    cfg: AgentTrajectoryReplayConfig,
    tokenizer: CustomTokenizer,
    parent_event_id: Optional[str] = None,
    session_id_suffix: Optional[str] = None,
    visited_paths: FrozenSet[Path] = frozenset(),
) -> Tuple[ReplayGraph, Optional[int]]:
    """Compile a Harbor ATIF v1.x trajectory and return ``(graph, latest_end_ts_ms)``."""
    raw_steps = record.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        return ReplayGraph(events={}, root_event_ids=[], source_file=source_file), None

    agent_meta = record.get("agent")
    agent_dict: Mapping[str, object] = agent_meta if isinstance(agent_meta, dict) else {}
    model_name = str(
        agent_dict.get("model_name") or agent_dict.get("model") or record.get("model_name") or record.get("model") or ""
    )
    tool_defs = _normalize_tool_definitions(
        agent_dict.get("tool_definitions") or record.get("tool_definitions") or record.get("tools")
    )

    events: Dict[str, GraphEvent] = {}
    root_ids: List[str] = []
    history: List[Dict[str, object]] = []
    token_counter = CumulativeTokenCounter(tokenizer)
    prev_event_id: Optional[str] = parent_event_id
    prev_msg_count = 0
    prev_assistant_idx: Optional[int] = None
    prev_agent_ts_ms: Optional[int] = None
    prev_agent_end_ts_ms: Optional[int] = None
    last_non_agent_ts_ms: Optional[int] = None
    pending_explicit_wait_ms: Optional[int] = None
    pending_subagent_terminals: List[str] = []
    pending_subagent_end_ts_ms: Optional[int] = None
    latest_end_ts_ms: Optional[int] = None
    turn_idx = 0

    def _append_msg(msg: Dict[str, object]) -> None:
        history.append(msg)
        token_counter.add_message(msg)

    def _process_observation_results(
        obs_results: Sequence[object],
        *,
        step_pos: int,
        owner_turn_idx: int,
        owner_event_id: Optional[str],
        owner_tool_calls: Sequence[Mapping[str, object]],
        sa_idx_start: int,
    ) -> int:
        nonlocal pending_subagent_end_ts_ms, latest_end_ts_ms
        followup_images: List[Dict[str, object]] = []
        sa_idx = sa_idx_start

        for obs_idx, obs in enumerate(obs_results):
            if not isinstance(obs, dict):
                continue
            obs_content = _normalize_content(
                obs.get("content", obs.get("output", "")),
                base_dir=base_dir,
                cfg=cfg,
                rng_label=f"{session_id}:s{step_pos}:o{obs_idx}",
            )
            fallback_tc_id = (
                str(owner_tool_calls[obs_idx]["id"])
                if obs_idx < len(owner_tool_calls) and owner_tool_calls[obs_idx].get("id")
                else f"call_{session_id}_{step_pos}_{obs_idx}"
            )
            tc_id = str(obs.get("source_call_id") or obs.get("tool_call_id") or fallback_tc_id)

            if isinstance(obs_content, list) and cfg.tool_image_attachment == ToolImageAttachment.USER_FOLLOWUP:
                text_only, img_parts = _split_content_images(obs_content)
                _append_msg({"role": "tool", "tool_call_id": tc_id, "content": text_only})
                followup_images.extend(img_parts)
            else:
                _append_msg({"role": "tool", "tool_call_id": tc_id, "content": obs_content})

            if owner_event_id is not None:
                for ref in _extract_subagent_refs(obs.get("subagent_trajectory_ref")):
                    sub_record: Optional[TrajectoryRecord] = None
                    sub_base_dir = base_dir
                    sub_source = source_file
                    next_visited = visited_paths
                    traj_path_val = ref.get("trajectory_path")
                    if isinstance(traj_path_val, str) and traj_path_val.strip():
                        sub_path = Path(traj_path_val.strip())
                        if not sub_path.is_absolute() and base_dir is not None:
                            sub_path = base_dir / sub_path
                        resolved_sub = sub_path.resolve()
                        if resolved_sub in visited_paths:
                            logger.warning("Skipping cyclic subagent trajectory reference: %s", sub_path)
                            continue
                        if not sub_path.is_file():
                            logger.warning("Subagent trajectory file not found: %s", sub_path)
                            continue
                        sub_record = _load_json_dict(sub_path)
                        sub_base_dir = sub_path.parent
                        sub_source = str(sub_path)
                        next_visited = visited_paths | {resolved_sub}
                    elif isinstance(ref.get("steps"), list):
                        sub_record = dict(ref)

                    if sub_record is None:
                        continue
                    sub_events, sub_terminals, sub_end_ts = _compile_subagent_record(
                        sub_record,
                        session_id=session_id,
                        turn_idx=owner_turn_idx,
                        sa_idx=sa_idx,
                        source_file=sub_source,
                        sub_base_dir=sub_base_dir,
                        cfg=cfg,
                        tokenizer=tokenizer,
                        parent_event_id=owner_event_id,
                        parent_suffix=session_id_suffix,
                        visited_paths=next_visited,
                    )
                    sa_idx += 1
                    if sub_events:
                        events.update(sub_events)
                        pending_subagent_terminals.extend(sub_terminals)
                        pending_subagent_end_ts_ms = _max_optional_ts(pending_subagent_end_ts_ms, sub_end_ts)
                        latest_end_ts_ms = _max_optional_ts(latest_end_ts_ms, sub_end_ts)

        if followup_images:
            _append_msg({"role": "user", "content": followup_images})
        return sa_idx

    for step_pos, raw_step in enumerate(raw_steps):
        if not isinstance(raw_step, dict):
            continue
        role = str(raw_step.get("source") or raw_step.get("role") or "").lower()
        step_ts = _parse_timestamp_ms(raw_step.get("timestamp"))

        if role == "system":
            content = _normalize_content(
                raw_step.get("message", raw_step.get("content", "")),
                base_dir=base_dir,
                cfg=cfg,
                rng_label=f"{session_id}:s{step_pos}",
            )
            _append_msg({"role": "system", "content": content})
            continue

        if role in ("user", "human"):
            content = _normalize_content(
                raw_step.get("message", raw_step.get("content", "")),
                base_dir=base_dir,
                cfg=cfg,
                rng_label=f"{session_id}:s{step_pos}",
            )
            _append_msg({"role": "user", "content": content})
            if step_ts is not None:
                last_non_agent_ts_ms = step_ts
            step_wait = _extract_explicit_wait_ms(raw_step)
            if step_wait is not None:
                pending_explicit_wait_ms = step_wait
            continue

        if role in ("observation", "tool"):
            # Backward-compatible standalone observation step (supports both observation_results and observation.results).
            obs_results = raw_step.get("observation_results")
            if not isinstance(obs_results, list):
                obs_obj = raw_step.get("observation")
                if isinstance(obs_obj, dict) and isinstance(obs_obj.get("results"), list):
                    obs_results = obs_obj["results"]
            if isinstance(obs_results, list) and obs_results:
                owner_eid = prev_event_id if prev_event_id != parent_event_id else None
                _process_observation_results(
                    obs_results,
                    step_pos=step_pos,
                    owner_turn_idx=max(0, turn_idx - 1),
                    owner_event_id=owner_eid,
                    owner_tool_calls=(),
                    sa_idx_start=len(pending_subagent_terminals),
                )
            else:
                obs_content = _normalize_content(
                    raw_step.get("message", raw_step.get("content", "")),
                    base_dir=base_dir,
                    cfg=cfg,
                    rng_label=f"{session_id}:s{step_pos}:obs",
                )
                _append_msg({"role": "user", "content": obs_content})
            if step_ts is not None:
                last_non_agent_ts_ms = step_ts
            step_wait = _extract_explicit_wait_ms(raw_step)
            if step_wait is not None:
                pending_explicit_wait_ms = step_wait
            continue

        if role not in ("agent", "assistant"):
            continue

        if cfg.max_turns_per_session is not None and turn_idx >= cfg.max_turns_per_session:
            break
        if not history:
            _append_msg({"role": "user", "content": "Continue the task."})

        event_id = f"{session_id}:step_{turn_idx}"
        input_msgs = [dict(m) for m in history]
        segments = _build_turn_segments(
            prev_event_id if prev_event_id != parent_event_id else None,
            prev_msg_count,
            len(input_msgs),
            prev_assistant_idx,
        )

        msg_content = _normalize_content(
            raw_step.get("message", raw_step.get("content", "")),
            base_dir=base_dir,
            cfg=cfg,
            rng_label=f"{session_id}:s{step_pos}:out",
        )
        expected_text = msg_content if isinstance(msg_content, str) else json.dumps(msg_content, ensure_ascii=False)
        tool_calls = _normalize_tool_calls(raw_step.get("tool_calls"), f"{session_id}_s{step_pos}")
        reasoning = raw_step.get("reasoning_content") or raw_step.get("thought")
        reasoning_str = str(reasoning) if isinstance(reasoning, str) and reasoning else None

        metrics = raw_step.get("metrics")
        metrics_dict: Mapping[str, object] = metrics if isinstance(metrics, dict) else {}
        recorded_out = _coerce_positive_int(metrics_dict.get("completion_tokens") or metrics_dict.get("output_tokens"))
        if recorded_out is not None:
            raw_out_tokens = recorded_out
        else:
            token_basis = expected_text
            if reasoning_str:
                token_basis = f"{reasoning_str}\n{token_basis}" if token_basis else reasoning_str
            if tool_calls:
                tc_json = json.dumps(tool_calls, ensure_ascii=False)
                token_basis = f"{token_basis}\n{tc_json}" if token_basis else tc_json
            raw_out_tokens = int(tokenizer.count_tokens_unbounded(token_basis, add_special_tokens=False))
        expected_out_tokens = _clamp_output_tokens(raw_out_tokens, cfg)

        # Compute external tool/user wait avoiding double-counting recorded LLM or sub-agent runtime.
        step_explicit_wait = _extract_explicit_wait_ms(raw_step)
        raw_wait: Optional[int] = None
        if turn_idx == 0 and parent_event_id is None:
            raw_wait = 0
        elif step_explicit_wait is not None:
            raw_wait = step_explicit_wait
        elif pending_explicit_wait_ms is not None:
            raw_wait = pending_explicit_wait_ms
        elif pending_subagent_terminals:
            if step_ts is not None and pending_subagent_end_ts_ms is not None:
                raw_wait = max(0, step_ts - pending_subagent_end_ts_ms)
            else:
                # Sub-agent lacked timestamps: do not measure across its full recorded runtime.
                raw_wait = None
        elif step_ts is not None:
            if prev_agent_end_ts_ms is not None:
                raw_wait = max(0, step_ts - prev_agent_end_ts_ms)
            elif last_non_agent_ts_ms is not None and (prev_agent_ts_ms is None or last_non_agent_ts_ms > prev_agent_ts_ms):
                raw_wait = max(0, step_ts - last_non_agent_ts_ms)
            elif prev_agent_ts_ms is not None:
                raw_wait = max(0, step_ts - prev_agent_ts_ms)
        wait_ms = 0 if (turn_idx == 0 and parent_event_id is None) else _bound_wait_ms(raw_wait, cfg)

        cur_agent_end_ts = _extract_end_ts_ms(raw_step, step_ts, metrics_dict)
        latest_end_ts_ms = _max_optional_ts(latest_end_ts_ms, cur_agent_end_ts if cur_agent_end_ts is not None else step_ts)
        prev_agent_ts_ms = step_ts
        prev_agent_end_ts_ms = cur_agent_end_ts
        last_non_agent_ts_ms = None
        pending_explicit_wait_ms = None
        pending_subagent_end_ts_ms = None

        preds: List[str] = []
        if prev_event_id is not None:
            preds.append(prev_event_id)
        for sub_term in pending_subagent_terminals:
            if sub_term not in preds:
                preds.append(sub_term)
        pending_subagent_terminals = []
        dep_types = {p: "full_match" for p in preds}

        tool_names = _extract_tool_names(tool_calls)
        # Use consistent cumulative tokenizer counts across all ATIF steps.
        total_in = token_counter.total

        events[event_id] = GraphEvent(
            event_id=event_id,
            call=GraphCall(
                call_id=event_id,
                model=model_name,
                messages=input_msgs,
                expected_output=expected_text,
                input_segments=segments,
                total_input_tokens=total_in,
                expected_output_tokens=expected_out_tokens,
                temperature=None,
                max_tokens_recorded=expected_out_tokens,
                tool_definitions=tool_defs,
                expected_output_is_tool_call=bool(tool_calls),
                expected_output_tool_names=tool_names or None,
                attributes={"format": "atif", "step_index": turn_idx},
                session_id_suffix=session_id_suffix,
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
        recorded_asst: Dict[str, object] = {"role": "assistant", "content": msg_content}
        if tool_calls:
            recorded_asst["tool_calls"] = tool_calls
        if reasoning_str:
            recorded_asst["reasoning_content"] = reasoning_str
        _append_msg(recorded_asst)

        sa_idx = 0
        # Canonical Harbor ATIF v1.x: inline observation.results on the agent step itself.
        raw_obs = raw_step.get("observation")
        if isinstance(raw_obs, dict):
            obs_results = raw_obs.get("results")
            if isinstance(obs_results, list) and obs_results:
                sa_idx = _process_observation_results(
                    obs_results,
                    step_pos=step_pos,
                    owner_turn_idx=turn_idx,
                    owner_event_id=event_id,
                    owner_tool_calls=tool_calls,
                    sa_idx_start=sa_idx,
                )
            obs_ts = _parse_timestamp_ms(raw_obs.get("timestamp"))
            if obs_ts is not None:
                last_non_agent_ts_ms = obs_ts
            obs_wait = _extract_explicit_wait_ms(raw_obs)
            if obs_wait is not None:
                pending_explicit_wait_ms = obs_wait

        # Backward-compatible alias: inline subagent_trajectories list on the agent step.
        nested = raw_step.get("subagent_trajectories")
        if isinstance(nested, list):
            for sub_traj in nested:
                if not isinstance(sub_traj, dict):
                    continue
                sub_events, sub_terminals, sub_end_ts = _compile_subagent_record(
                    sub_traj,
                    session_id=session_id,
                    turn_idx=turn_idx,
                    sa_idx=sa_idx,
                    source_file=source_file,
                    sub_base_dir=base_dir,
                    cfg=cfg,
                    tokenizer=tokenizer,
                    parent_event_id=event_id,
                    parent_suffix=session_id_suffix,
                    visited_paths=visited_paths,
                )
                sa_idx += 1
                if sub_events:
                    events.update(sub_events)
                    pending_subagent_terminals.extend(sub_terminals)
                    pending_subagent_end_ts_ms = _max_optional_ts(pending_subagent_end_ts_ms, sub_end_ts)
                    latest_end_ts_ms = _max_optional_ts(latest_end_ts_ms, sub_end_ts)

        turn_idx += 1

    return ReplayGraph(events=events, root_event_ids=root_ids, source_file=source_file), latest_end_ts_ms


def compile_atif_trajectory(
    record: Mapping[str, object],
    *,
    session_id: str,
    source_file: str,
    base_dir: Optional[Path],
    cfg: AgentTrajectoryReplayConfig,
    tokenizer: CustomTokenizer,
    parent_event_id: Optional[str] = None,
    session_id_suffix: Optional[str] = None,
) -> ReplayGraph:
    """Compile a Harbor ATIF v1.x trajectory (including inline observations and subagent graphs)."""
    graph, _ = _compile_atif_graph(
        record,
        session_id=session_id,
        source_file=source_file,
        base_dir=base_dir,
        cfg=cfg,
        tokenizer=tokenizer,
        parent_event_id=parent_event_id,
        session_id_suffix=session_id_suffix,
    )
    return graph
