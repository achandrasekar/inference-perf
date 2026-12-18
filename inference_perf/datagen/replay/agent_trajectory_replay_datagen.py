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

"""Backwards-compatible re-export facade for ``inference_perf.datagen.replay.agent_trajectory``."""

from inference_perf.datagen.replay.agent_trajectory import (
    TRAJECTORY_FILE_SUFFIXES,
    AgentTrajectoryReplayDataGenerator,
    CumulativeTokenCounter,
    TrajectoryFilterError,
    TrajectoryRecord,
    compile_atif_trajectory,
    compile_multimodal_gui_trajectory,
    compile_openai_messages,
    compile_trajectory_record,
    detect_trajectory_format,
    sanitize_session_id,
)
from inference_perf.datagen.replay.agent_trajectory.common import (
    _bound_wait_ms,
    _build_turn_segments,
    _clamp_output_tokens,
    _coerce_positive_int,
    _expand_graph_attempts,
    _iter_file_records,
    _normalize_content,
    _normalize_tool_calls,
    _normalize_tool_definitions,
    _parse_timestamp_ms,
    _resolve_image_part,
    _summarize_for_filter,
)

__all__ = [
    "AgentTrajectoryReplayDataGenerator",
    "CumulativeTokenCounter",
    "TRAJECTORY_FILE_SUFFIXES",
    "TrajectoryFilterError",
    "TrajectoryRecord",
    "_bound_wait_ms",
    "_build_turn_segments",
    "_clamp_output_tokens",
    "_coerce_positive_int",
    "_expand_graph_attempts",
    "_iter_file_records",
    "_normalize_content",
    "_normalize_tool_calls",
    "_normalize_tool_definitions",
    "_parse_timestamp_ms",
    "_resolve_image_part",
    "_summarize_for_filter",
    "compile_atif_trajectory",
    "compile_multimodal_gui_trajectory",
    "compile_openai_messages",
    "compile_trajectory_record",
    "detect_trajectory_format",
    "sanitize_session_id",
]
