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

"""Lazy-loading universal agent trajectory replay data generator."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from multiprocessing.managers import SyncManager
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from inference_perf.config import APIConfig, AgentTrajectoryFormat, AgentTrajectoryReplayConfig, DataConfig
from inference_perf.datagen.replay.agent_trajectory.atif_adapter import compile_atif_trajectory
from inference_perf.datagen.replay.agent_trajectory.common import (
    TRAJECTORY_FILE_SUFFIXES,
    TrajectoryFilterError,
    TrajectoryRecord,
    _expand_graph_attempts,
    _iter_file_records_with_offsets,
    _load_record_at_locator,
    _summarize_for_filter,
    detect_trajectory_format,
    sanitize_session_id,
)
from inference_perf.datagen.replay.agent_trajectory.gui_adapter import compile_multimodal_gui_trajectory
from inference_perf.datagen.replay.agent_trajectory.openai_adapter import compile_openai_messages
from inference_perf.datagen.replay.otel_trace_to_replay_graph import tag_user_facing_events
from inference_perf.datagen.replay.otel_trace_utils import _compile_filter
from inference_perf.datagen.replay.replay_graph_session_datagen import (
    ReplayGraphSessionGeneratorBase,
    ReplaySession,
)
from inference_perf.datagen.replay.replay_graph_types import ReplayGraph
from inference_perf.utils.custom_tokenizer import CustomTokenizer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _LocalRecordLocator:
    """Lightweight disk locator for one trajectory record inside a local file."""

    path: Path
    record_index: int
    byte_offset: Optional[int] = None


@dataclass(frozen=True)
class _SessionSpec:
    """Uncompiled session index entry held across workers until ``_build_session``."""

    session_id: str
    source_file: str
    base_dir: Optional[Path]
    locator: Optional[_LocalRecordLocator] = None
    raw_record: Optional[TrajectoryRecord] = None


def compile_trajectory_record(
    record: Mapping[str, object],
    *,
    session_id: str,
    source_file: str,
    base_dir: Optional[Path],
    cfg: AgentTrajectoryReplayConfig,
    tokenizer: CustomTokenizer,
    expand_attempts: bool = True,
) -> Tuple[ReplayGraph, AgentTrajectoryFormat]:
    """Compile one raw trajectory record (ATIF, OpenAI/ShareGPT, or multimodal GUI) to a ``ReplayGraph``."""
    safe_sid = sanitize_session_id(session_id)
    fmt = detect_trajectory_format(record, cfg)
    if fmt == AgentTrajectoryFormat.ATIF:
        graph = compile_atif_trajectory(
            record, session_id=safe_sid, source_file=source_file, base_dir=base_dir, cfg=cfg, tokenizer=tokenizer
        )
    elif fmt == AgentTrajectoryFormat.MULTIMODAL_GUI:
        graph = compile_multimodal_gui_trajectory(
            record, session_id=safe_sid, source_file=source_file, base_dir=base_dir, cfg=cfg, tokenizer=tokenizer
        )
    else:
        graph = compile_openai_messages(
            record, session_id=safe_sid, source_file=source_file, base_dir=base_dir, cfg=cfg, tokenizer=tokenizer
        )
    if expand_attempts and cfg.attempts_per_session > 1:
        graph = _expand_graph_attempts(graph, cfg.attempts_per_session)
    return graph, fmt


def _record_has_turns(
    record: Mapping[str, object],
    fmt: AgentTrajectoryFormat,
    cfg: AgentTrajectoryReplayConfig,
) -> bool:
    """Fast structural check that a trajectory record yields at least one LLM turn without resolving images."""
    if fmt == AgentTrajectoryFormat.ATIF:
        steps = record.get("steps")
        return isinstance(steps, list) and any(
            isinstance(step, dict) and str(step.get("source") or step.get("role") or "").lower() in ("agent", "assistant")
            for step in steps
        )
    if fmt == AgentTrajectoryFormat.MULTIMODAL_GUI:
        raw_traj = record.get(cfg.messages_field) if cfg.messages_field else record.get("trajectory")
        if isinstance(raw_traj, str):
            raw_traj = json.loads(raw_traj)
        return isinstance(raw_traj, list) and any(isinstance(step, dict) for step in raw_traj)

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
        return False

    has_prompt = isinstance(record.get("system"), str) and bool(record["system"])
    for item in raw_seq:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or item.get("from") or "user").lower()
        if role in ("assistant", "gpt", "function_call"):
            if has_prompt:
                return True
            has_prompt = True
        else:
            has_prompt = True
    return False


class AgentTrajectoryReplayDataGenerator(ReplayGraphSessionGeneratorBase):
    """Universal agent trajectory replay data generator backed by lazy ``ReplayGraphSessionGeneratorBase``."""

    def __init__(
        self,
        api_config: APIConfig,
        config: DataConfig,
        tokenizer: Optional[CustomTokenizer],
        mp_manager: Optional[SyncManager] = None,
        base_seed: Optional[int] = None,
        num_workers: int = 1,
    ) -> None:
        if config.agent_trajectory_replay is None:
            raise ValueError("agent_trajectory_replay configuration is required for AgentTrajectoryReplayDataGenerator")
        self.trajectory_config = config.agent_trajectory_replay

        super().__init__(
            api_config,
            config,
            tokenizer,
            mp_manager=mp_manager,
            base_seed=base_seed,
            num_workers=num_workers,
            replay_config=self.trajectory_config,
        )

        if self.tokenizer is None:
            raise ValueError("Tokenizer is required for AgentTrajectoryReplayDataGenerator")

        specs = self._index_session_specs()
        if not specs:
            raise ValueError("No valid agent trajectories found after loading and filtering")

        self._specs: List[_SessionSpec] = specs
        base_ids = [spec.session_id for spec in specs]
        session_ids = list(base_ids)
        self._source_indices: List[Optional[int]] = [None] * len(base_ids)

        target = self.trajectory_config.duplicate_sessions_target
        if target is not None and len(base_ids) < target:
            original_count = len(base_ids)
            dup_count = 0
            while len(session_ids) < target:
                src = dup_count % original_count
                dup_count += 1
                session_ids.append(f"{base_ids[src]}_dup{dup_count}")
                self._source_indices.append(src)
            logger.warning(
                "Session corpus small: %d sessions available. Duplicating to reach %d sessions for stress testing.",
                original_count,
                target,
            )

        self.initialize_sessions_lazy(session_ids)

    def _iter_local_records(self) -> Iterator[Tuple[TrajectoryRecord, str, Optional[Path], Optional[_LocalRecordLocator]]]:
        cfg = self.trajectory_config
        paths: List[Path] = []
        if cfg.trace_files:
            paths = [Path(p) for p in cfg.trace_files]
        elif cfg.trace_directory:
            root = Path(cfg.trace_directory)
            if not root.is_dir():
                raise FileNotFoundError(f"Trajectory directory not found: {root}")
            paths = sorted(p for p in root.rglob("*") if p.is_file() and p.name.endswith(TRAJECTORY_FILE_SUFFIXES))
        for path in paths:
            if not path.is_file():
                if cfg.skip_invalid_files:
                    logger.warning("Skipping missing trajectory file: %s", path)
                    continue
                raise FileNotFoundError(f"Trajectory file not found: {path}")
            try:
                for record, rec_idx, byte_offset in _iter_file_records_with_offsets(path):
                    locator = _LocalRecordLocator(path=path, record_index=rec_idx, byte_offset=byte_offset)
                    yield record, str(path), path.parent, locator
            except Exception as exc:
                if cfg.skip_invalid_files:
                    logger.warning("Skipping invalid trajectory file %s: %s", path, exc)
                    continue
                raise

    def _iter_hf_records(self) -> Iterator[Tuple[TrajectoryRecord, str, Optional[Path], Optional[_LocalRecordLocator]]]:
        from datasets import load_dataset

        hf_spec = self.trajectory_config.hf_dataset_path
        assert hf_spec is not None
        if isinstance(hf_spec, str):
            path = hf_spec
            kwargs: Dict[str, object] = {"split": "train", "streaming": True}
        else:
            kwargs = dict(hf_spec)
            path = str(kwargs.pop("path"))
            kwargs.setdefault("split", "train")
            kwargs.setdefault("streaming", True)

        requested_split = str(kwargs.get("split", "train"))
        try:
            ds = load_dataset(path, **kwargs)
        except (ValueError, KeyError) as exc:
            if isinstance(exc, KeyError) or "split" in str(exc).lower():
                raise ValueError(
                    f"Failed to load HuggingFace dataset {path!r} with split={requested_split!r}: {exc}. "
                    "Check available dataset splits (for example, 'SWE-bench/SWE-smith-trajectories' uses "
                    "'tool', 'xml', or 'ticks' instead of 'train') and set "
                    "hf_dataset_path: {path: ..., split: <split>}."
                ) from exc
            raise

        for row in ds:
            if isinstance(row, dict):
                yield {str(k): v for k, v in row.items()}, path, None, None

    def _index_session_specs(self) -> List[_SessionSpec]:
        cfg = self.trajectory_config
        assert self.tokenizer is not None
        filter_fn: Optional[Callable[[Dict[str, object]], object]] = _compile_filter(cfg.filter)
        records = self._iter_hf_records() if cfg.hf_dataset_path is not None else self._iter_local_records()

        specs: List[_SessionSpec] = []
        seen_ids: Dict[str, int] = {}
        for idx, (record, source_file, base_dir, locator) in enumerate(records):
            raw_sid = str(
                record.get("session_id")
                or record.get("trajectory_id")
                or record.get("task_id")
                or record.get("instance_id")
                or f"traj_{idx}"
            )
            base_sid = sanitize_session_id(raw_sid)
            count = seen_ids.get(base_sid, 0)
            seen_ids[base_sid] = count + 1
            session_id = base_sid if count == 0 else f"{base_sid}_{count}"

            if filter_fn is not None:
                try:
                    # Compile base graph WITHOUT attempts expansion so num_turns/total_tokens are not K-inflated.
                    base_graph, fmt = compile_trajectory_record(
                        record,
                        session_id=session_id,
                        source_file=source_file,
                        base_dir=base_dir,
                        cfg=cfg,
                        tokenizer=self.tokenizer,
                        expand_attempts=False,
                    )
                except Exception as exc:
                    if cfg.skip_invalid_files:
                        logger.warning("Skipping invalid trajectory %s: %s", session_id, exc)
                        continue
                    raise
                if not base_graph.events:
                    continue
                summary = _summarize_for_filter(record, session_id, fmt, base_graph)
                try:
                    keep = bool(filter_fn(summary))
                except Exception as exc:
                    raise TrajectoryFilterError(f"Filter failed on trajectory {session_id!r}: {exc!r}") from exc
                if not keep:
                    continue
            else:
                try:
                    fmt = detect_trajectory_format(record, cfg)
                    has_turns = _record_has_turns(record, fmt, cfg)
                except Exception as exc:
                    if cfg.skip_invalid_files:
                        logger.warning("Skipping invalid trajectory %s: %s", session_id, exc)
                        continue
                    raise
                if not has_turns:
                    continue

            specs.append(
                _SessionSpec(
                    session_id=session_id,
                    source_file=source_file,
                    base_dir=base_dir,
                    locator=locator,
                    raw_record=None if locator is not None else record,
                )
            )
            if len(specs) >= cfg.num_dataset_entries:
                break

        return specs

    def _cycled_session_id(self, session_index: int, source_slot: int, play: int) -> str:
        """Return a unique ``_dup``-tagged session ID that cannot collide with pre-duplicated slots."""
        base_id = self._cycle_base_ids[source_slot]
        candidate = f"{base_id}_dup{play}"
        if candidate in self._session_id_to_index:
            return f"{base_id}_c{play}_dup{session_index}"
        return candidate

    def _on_cycled_slot(self, session_index: int, source_slot: int) -> None:
        """Map a cycled session index back to its source spec slot for duration-bounded replay."""
        while len(self._source_indices) <= session_index:
            self._source_indices.append(None)
        original = self._source_indices[source_slot] if source_slot < len(self._source_indices) else None
        self._source_indices[session_index] = original if original is not None else source_slot

    def _load_record_for_spec(self, spec: _SessionSpec) -> TrajectoryRecord:
        if spec.locator is not None:
            return _load_record_at_locator(spec.locator.path, spec.locator.record_index, spec.locator.byte_offset)
        if spec.raw_record is not None:
            return spec.raw_record
        raise ValueError(f"Session spec {spec.session_id!r} has neither a local locator nor an in-memory record")

    def _build_session(self, session_index: int) -> Optional[ReplaySession]:
        """Compile one session's ReplayGraph on demand for lazy scheduling and corpus cycling."""
        assert self.tokenizer is not None
        source_idx = self._source_indices[session_index]
        slot = source_idx if source_idx is not None else session_index
        spec = self._specs[slot]
        session_id = self._session_ids[session_index]
        try:
            record = self._load_record_for_spec(spec)
            graph, _ = compile_trajectory_record(
                record,
                session_id=spec.session_id,
                source_file=spec.source_file,
                base_dir=spec.base_dir,
                cfg=self.trajectory_config,
                tokenizer=self.tokenizer,
                expand_attempts=True,
            )
        except Exception as exc:
            if self.trajectory_config.skip_invalid_files:
                logger.warning("Skipping invalid trajectory %s: %s", session_id, exc)
                return None
            raise
        if not graph.events:
            return None
        tag_user_facing_events(graph)
        return ReplaySession(
            session_id=session_id,
            source_id=spec.session_id,
            session_index=session_index,
            graph=graph,
        )
