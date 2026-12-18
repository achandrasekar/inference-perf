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

"""Universal Agent Trajectory Replay subpackage (ATIF, OpenAI/ShareGPT, Multimodal GUI)."""

from inference_perf.datagen.replay.agent_trajectory.atif_adapter import compile_atif_trajectory
from inference_perf.datagen.replay.agent_trajectory.common import (
    TRAJECTORY_FILE_SUFFIXES,
    CumulativeTokenCounter,
    TrajectoryFilterError,
    TrajectoryRecord,
    detect_trajectory_format,
    sanitize_session_id,
)
from inference_perf.datagen.replay.agent_trajectory.generator import (
    AgentTrajectoryReplayDataGenerator,
    compile_trajectory_record,
)
from inference_perf.datagen.replay.agent_trajectory.gui_adapter import compile_multimodal_gui_trajectory
from inference_perf.datagen.replay.agent_trajectory.openai_adapter import compile_openai_messages

__all__ = [
    "AgentTrajectoryReplayDataGenerator",
    "CumulativeTokenCounter",
    "TRAJECTORY_FILE_SUFFIXES",
    "TrajectoryFilterError",
    "TrajectoryRecord",
    "compile_atif_trajectory",
    "compile_multimodal_gui_trajectory",
    "compile_openai_messages",
    "compile_trajectory_record",
    "detect_trajectory_format",
    "sanitize_session_id",
]
