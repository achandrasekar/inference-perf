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

"""Shared parsing, sanitization, multimodal, token-accounting, and DAG utilities for agent trajectory replay."""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import mimetypes
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image as PILImage

from inference_perf.apis.image_parts import is_image_part, to_openai_image
from inference_perf.config import AgentTrajectoryFormat, AgentTrajectoryReplayConfig
from inference_perf.datagen.replay.replay_graph_session_datagen import ReplayGraphSessionGeneratorBase
from inference_perf.datagen.replay.replay_graph_types import (
    GraphCall,
    GraphEvent,
    InputSegment,
    ReplayGraph,
)
from inference_perf.mediagen.synthesis import generate_png_bytes
from inference_perf.utils.custom_tokenizer import CustomTokenizer

TRAJECTORY_FILE_SUFFIXES = (".json", ".jsonl", ".json.gz", ".jsonl.gz")
GUI_DEFAULT_SYSTEM_PROMPT = (
    "You are an autonomous GUI agent. Inspect the current screen observation and structured UI state, "
    "reason step by step, and output the next precise UI action."
)

TrajectoryRecord = Dict[str, object]


class TrajectoryFilterError(ValueError):
    """Raised when a user-supplied filter expression fails while evaluating a trajectory."""


def sanitize_session_id(raw_sid: str) -> str:
    """Sanitize a raw session identifier for ReplayGraph runtime compatibility.

    - Replaces any ``:`` characters with ``_`` because the base replay runtime splits
      qualified event IDs on the first ``:`` to recover ``session_id``.
    - Escapes any trailing ``_dup<digits>`` suffix (by appending ``_src``) so real
      source IDs are never misclassified as synthetic duplicate sessions by
      ``ReplayGraphSessionGeneratorBase.is_duplicate_session``.
    """
    cleaned = raw_sid.strip().replace(":", "_")
    if not cleaned:
        cleaned = "traj"
    if ReplayGraphSessionGeneratorBase.is_duplicate_session(cleaned):
        cleaned = f"{cleaned}_src"
    return cleaned


def _parse_timestamp_ms(value: object) -> Optional[int]:
    """Parse an ISO-8601 string or epoch numeric timestamp into milliseconds."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        # Treat values < 1e11 as epoch seconds, otherwise epoch milliseconds.
        return int(round(value * 1000.0)) if abs(value) < 1e11 else int(round(value))
    if isinstance(value, str) and value.strip():
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(round(dt.timestamp() * 1000.0))
    return None


def _coerce_positive_int(value: object) -> Optional[int]:
    """Return a positive int if ``value`` is an int-like number > 0, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, float) and value > 0:
        return int(round(value))
    if isinstance(value, str) and value.isdigit():
        parsed = int(value)
        return parsed if parsed > 0 else None
    return None


def _coerce_non_negative_int(value: object) -> Optional[int]:
    """Return a non-negative int if ``value`` is an int-like number >= 0, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    if isinstance(value, float) and value >= 0:
        return int(round(value))
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def _extract_explicit_wait_ms(mapping: Mapping[str, object]) -> Optional[int]:
    """Extract an explicit external wait/tool latency field in milliseconds, if present."""
    for key in ("wait_ms", "tool_latency_ms", "execution_time_ms"):
        parsed = _coerce_non_negative_int(mapping.get(key))
        if parsed is not None:
            return parsed
    return None


def _extract_end_ts_ms(
    mapping: Mapping[str, object],
    start_ts_ms: Optional[int],
    metrics: Optional[Mapping[str, object]] = None,
) -> Optional[int]:
    """Derive an event's end timestamp in milliseconds from explicit end times or recorded durations."""
    for src in (mapping, metrics):
        if src is None:
            continue
        for key in ("end_timestamp", "t_end"):
            parsed = _parse_timestamp_ms(src.get(key))
            if parsed is not None:
                return parsed
    if start_ts_ms is None:
        return None
    for src in (metrics, mapping):
        if src is None:
            continue
        for key in ("latency_ms", "duration_ms"):
            dur_ms = _coerce_non_negative_int(src.get(key))
            if dur_ms is not None:
                return start_ts_ms + dur_ms
        for key in ("latency_s", "duration_s"):
            raw_s = src.get(key)
            if isinstance(raw_s, (int, float)) and not isinstance(raw_s, bool) and raw_s >= 0:
                return start_ts_ms + int(round(raw_s * 1000.0))
    return None


def _derive_rng(seed: int, label: str) -> np.random.Generator:
    """Derive a process-independent numpy RNG from ``(seed, label)``."""
    digest = hashlib.blake2b(f"{seed}:{label}".encode("utf-8"), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "big"))


def _iter_text_lines(path: Path) -> Iterator[str]:
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            yield from handle
    else:
        with open(path, "rt", encoding="utf-8") as handle:
            yield from handle


def _iter_file_records(path: Path) -> Iterator[Tuple[TrajectoryRecord, Path]]:
    """Yield ``(record_dict, source_path)`` entries from JSON or JSONL (optionally gzipped)."""
    lines = _iter_text_lines(path)
    if path.name.endswith((".json", ".json.gz")):
        raw_text = "".join(lines).strip()
        if not raw_text:
            return
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            yield parsed, path
        elif isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict):
                    yield item, path
        return
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            yield parsed, path


def _iter_file_records_with_offsets(path: Path) -> Iterator[Tuple[TrajectoryRecord, int, Optional[int]]]:
    """Yield ``(record, record_index, byte_offset)`` for lazy local-file indexing.

    Uncompressed ``.jsonl`` files capture exact byte offsets for O(1) random reads in
    ``_load_record_at_locator``; JSON and gzipped files set ``byte_offset=None``.
    """
    if path.name.endswith(".jsonl"):
        record_idx = 0
        with open(path, "rb") as handle:
            while True:
                offset = handle.tell()
                raw_line = handle.readline()
                if not raw_line:
                    break
                stripped = raw_line.strip()
                if not stripped:
                    continue
                parsed = json.loads(stripped.decode("utf-8"))
                if isinstance(parsed, dict):
                    yield parsed, record_idx, offset
                    record_idx += 1
        return
    for record_idx, (record, _) in enumerate(_iter_file_records(path)):
        yield record, record_idx, None


def _load_record_at_locator(path: Path, record_index: int, byte_offset: Optional[int]) -> TrajectoryRecord:
    """Load a single trajectory record by byte offset (O(1)) or sequential record index."""
    if byte_offset is not None:
        with open(path, "rb") as handle:
            handle.seek(byte_offset)
            raw_line = handle.readline()
        parsed = json.loads(raw_line.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object at {path}:{byte_offset}")
        return parsed
    for idx, (record, _) in enumerate(_iter_file_records(path)):
        if idx == record_index:
            return record
    raise IndexError(f"Record index {record_index} not found in {path}")


def _load_json_dict(path: Path) -> Optional[TrajectoryRecord]:
    """Load a single JSON object file (supports ``.json`` and ``.json.gz``)."""
    raw_text = "".join(_iter_text_lines(path)).strip()
    if not raw_text:
        return None
    parsed = json.loads(raw_text)
    return parsed if isinstance(parsed, dict) else None


def _normalize_tool_definition(raw_tool: object) -> Optional[Dict[str, object]]:
    """Normalize ATIF or OpenAI tool definitions into OpenAI function tool schema."""
    if not isinstance(raw_tool, dict):
        return None
    if raw_tool.get("type") == "function" and isinstance(raw_tool.get("function"), dict):
        fn = dict(raw_tool["function"])
        name = str(fn.get("name") or raw_tool.get("name") or "")
        if not name:
            return None
        return {"type": "function", "name": name, "function": fn}
    name = str(raw_tool.get("name") or "")
    if not name:
        return None
    desc = str(raw_tool.get("description") or "")
    params = raw_tool.get("parameters")
    if not isinstance(params, dict):
        params = {"type": "object", "properties": {}}
    return {
        "type": "function",
        "name": name,
        "description": desc,
        "function": {"name": name, "description": desc, "parameters": params},
    }


def _normalize_tool_definitions(raw_tools: object) -> Optional[List[Dict[str, object]]]:
    """Parse a list (or JSON string) of tool definitions."""
    parsed = raw_tools
    if isinstance(raw_tools, str) and raw_tools.strip():
        try:
            parsed = json.loads(raw_tools)
        except json.JSONDecodeError:
            return None
    if not isinstance(parsed, list):
        return None
    normalized = [td for item in parsed if (td := _normalize_tool_definition(item)) is not None]
    return normalized or None


def _normalize_tool_calls(raw_calls: object, step_tag: str) -> List[Dict[str, object]]:
    """Normalize ATIF, OpenAI, or ShareGPT tool-call entries into OpenAI ``tool_calls``."""
    parsed = raw_calls
    if isinstance(raw_calls, str) and raw_calls.strip():
        try:
            parsed = json.loads(raw_calls)
        except json.JSONDecodeError:
            return []
    if not isinstance(parsed, list):
        return []
    out: List[Dict[str, object]] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            continue
        call_id = str(item.get("id") or item.get("tool_call_id") or f"call_{step_tag}_{idx}")
        fn_block = item.get("function")
        if isinstance(fn_block, dict):
            name = str(fn_block.get("name") or item.get("name") or "")
            raw_args = fn_block.get("arguments", "{}")
        else:
            name = str(item.get("name") or item.get("function_name") or "")
            raw_args = item.get("arguments", "{}")
        if not name:
            continue
        args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
        out.append({"id": call_id, "type": "function", "function": {"name": name, "arguments": args_str}})
    return out


def _extract_tool_names(tool_calls: Sequence[Mapping[str, object]]) -> List[str]:
    """Return function names from normalized OpenAI ``tool_calls`` entries."""
    names: List[str] = []
    for tc in tool_calls:
        fn = tc.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            names.append(str(fn["name"]))
    return names


def _sniff_image_mime(data: bytes, path_hint: Optional[str] = None) -> str:
    """Detect image MIME type from magic bytes or optional filename hint."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"GIF8"):
        return "image/gif"
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if path_hint:
        mime, _ = mimetypes.guess_type(path_hint)
        if mime and mime.startswith("image/"):
            return mime
    return "image/png"


def _image_part_from_bytes(data: bytes, path_hint: Optional[str] = None) -> Dict[str, object]:
    """Encode raw image bytes into an OpenAI ``image_url`` data URL part."""
    mime_type = _sniff_image_mime(data, path_hint=path_hint)
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}}


def _image_part_from_pil(image: PILImage.Image) -> Dict[str, object]:
    """Encode a ``PIL.Image.Image`` object as a PNG OpenAI ``image_url`` data URL part."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}


def _image_part_from_local_file(path: Path) -> Optional[Dict[str, object]]:
    """Load an image file from disk into an OpenAI ``image_url`` data URL part."""
    if not path.is_file():
        return None
    return _image_part_from_bytes(path.read_bytes(), path_hint=path.name)


def _synthetic_image_part(width: int, height: int, seed: int, label: str) -> Dict[str, object]:
    """Synthesize a deterministic PNG data URL via ``mediagen.synthesis``."""
    rng = _derive_rng(seed, label)
    encoded = base64.b64encode(generate_png_bytes(width, height, rng)).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}


def _resolve_image_part(
    raw_part: object,
    *,
    base_dir: Optional[Path],
    cfg: AgentTrajectoryReplayConfig,
    rng_label: str,
    width_hint: Optional[int] = None,
    height_hint: Optional[int] = None,
) -> Optional[Dict[str, object]]:
    """Resolve an image part, PIL image, raw/HF bytes dict, local path, or URL into an OpenAI ``image_url`` part."""
    if isinstance(raw_part, PILImage.Image):
        return _image_part_from_pil(raw_part)

    if isinstance(raw_part, (bytes, bytearray)):
        if raw_part:
            return _image_part_from_bytes(bytes(raw_part))
        return None

    if isinstance(raw_part, dict):
        # HuggingFace Image feature dict: {"bytes": b"...", "path": "..."}
        raw_bytes = raw_part.get("bytes")
        if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes:
            path_hint = raw_part.get("path") if isinstance(raw_part.get("path"), str) else None
            return _image_part_from_bytes(bytes(raw_bytes), path_hint=path_hint)

        w = _coerce_positive_int(raw_part.get("width")) or width_hint
        h = _coerce_positive_int(raw_part.get("height")) or height_hint

        nested_image = raw_part.get("image")
        if nested_image is not None:
            resolved_nested = _resolve_image_part(
                nested_image, base_dir=base_dir, cfg=cfg, rng_label=rng_label, width_hint=w, height_hint=h
            )
            if resolved_nested is not None:
                return resolved_nested

        if is_image_part(raw_part):
            converted = to_openai_image(raw_part)
            if converted is not None:
                return converted

        # ATIF / custom path-based image reference: {"type": "image", "source": {"path": "..."}} or {"path": "..."}
        source = raw_part.get("source")
        path_val = source.get("path") if isinstance(source, dict) else raw_part.get("path") or raw_part.get("uri")
        if isinstance(path_val, str) and path_val:
            return _resolve_image_part(path_val, base_dir=base_dir, cfg=cfg, rng_label=rng_label, width_hint=w, height_hint=h)
        if cfg.synthesize_missing_images:
            return _synthetic_image_part(
                w or cfg.default_synthetic_image_width,
                h or cfg.default_synthetic_image_height,
                cfg.seed,
                rng_label,
            )
        return None

    if isinstance(raw_part, str) and raw_part.strip():
        val = raw_part.strip()
        if val.startswith(("data:image/", "http://", "https://")):
            return {"type": "image_url", "image_url": {"url": val}}
        candidate = Path(val)
        if not candidate.is_absolute() and base_dir is not None:
            candidate = base_dir / candidate
        loaded = _image_part_from_local_file(candidate)
        if loaded is not None:
            return loaded
        if cfg.synthesize_missing_images:
            return _synthetic_image_part(
                width_hint or cfg.default_synthetic_image_width,
                height_hint or cfg.default_synthetic_image_height,
                cfg.seed,
                rng_label,
            )
    return None


def _normalize_content(
    content: object,
    *,
    base_dir: Optional[Path],
    cfg: AgentTrajectoryReplayConfig,
    rng_label: str,
) -> Union[str, List[Dict[str, object]]]:
    """Normalize text or multimodal content blocks into OpenAI chat message ``content``."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (PILImage.Image, bytes, bytearray)):
        img_part = _resolve_image_part(content, base_dir=base_dir, cfg=cfg, rng_label=f"{rng_label}:img0")
        return [img_part] if img_part is not None else ""
    if isinstance(content, list):
        parts: List[Dict[str, object]] = []
        has_image = False
        for idx, item in enumerate(content):
            if isinstance(item, str):
                parts.append({"type": "text", "text": item})
                continue
            if isinstance(item, (PILImage.Image, bytes, bytearray)):
                img_part = _resolve_image_part(item, base_dir=base_dir, cfg=cfg, rng_label=f"{rng_label}:img{idx}")
                if img_part is not None:
                    parts.append(img_part)
                    has_image = True
                continue
            if not isinstance(item, dict):
                parts.append({"type": "text", "text": str(item)})
                continue
            item_type = str(item.get("type") or "")
            is_hf_bytes_img = isinstance(item.get("bytes"), (bytes, bytearray)) and bool(item.get("bytes"))
            if item_type == "text":
                parts.append({"type": "text", "text": str(item.get("text") or "")})
            elif is_hf_bytes_img or is_image_part(item) or item_type in ("image_path", "screenshot"):
                img_part = _resolve_image_part(item, base_dir=base_dir, cfg=cfg, rng_label=f"{rng_label}:img{idx}")
                if img_part is not None:
                    parts.append(img_part)
                    has_image = True
            else:
                parts.append({"type": "text", "text": json.dumps(item, ensure_ascii=False)})
        if has_image:
            return parts
        return "\n".join(str(p.get("text") or "") for p in parts)
    return json.dumps(content, ensure_ascii=False)


def _split_content_images(content: Sequence[Mapping[str, object]]) -> Tuple[str, List[Dict[str, object]]]:
    """Split a multimodal content part list into ``(joined_text, image_parts)``."""
    text_chunks: List[str] = []
    image_parts: List[Dict[str, object]] = []
    for part in content:
        if is_image_part(part):
            image_parts.append(dict(part))
        elif part.get("type") == "text":
            chunk = str(part.get("text") or "")
            if chunk:
                text_chunks.append(chunk)
        else:
            text_chunks.append(json.dumps(dict(part), ensure_ascii=False))
    return "\n".join(text_chunks), image_parts


def _count_single_message_tokens(tokenizer: CustomTokenizer, msg: Mapping[str, object]) -> int:
    """Count text and tool-call tokens for a single chat message without context-length clipping."""
    parts: List[str] = []
    content = msg.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text_val = str(block.get("text") or "")
                if text_val:
                    parts.append(text_val)
    elif content:
        parts.append(str(content))
    tool_calls = msg.get("tool_calls")
    if tool_calls:
        parts.append(json.dumps(tool_calls, ensure_ascii=False))
    if not parts:
        return 0
    return int(tokenizer.count_tokens_unbounded("\n".join(parts), add_special_tokens=False))


class CumulativeTokenCounter:
    """Incremental O(1)-per-message cumulative token counter avoiding O(T^2) re-tokenization."""

    def __init__(self, tokenizer: CustomTokenizer) -> None:
        self._tokenizer = tokenizer
        self._total = 0

    @property
    def total(self) -> int:
        return self._total

    def add_message(self, msg: Mapping[str, object]) -> int:
        tokens = _count_single_message_tokens(self._tokenizer, msg)
        self._total += tokens
        return tokens


def _build_turn_segments(
    prev_event_id: Optional[str],
    prev_msg_count: int,
    curr_msg_count: int,
    prev_assistant_index: Optional[int],
) -> List[InputSegment]:
    """Build exact cursor-aligned append-only ``InputSegment`` list for a sequential trajectory turn.

    Sliding-window image retention is delegated to runtime ``GraphCall.max_retained_images``
    so compile-time history remains strictly append-only and live assistant outputs are never
    reverted to recorded text.
    """
    if prev_event_id is None or prev_assistant_index is None:
        return []
    if prev_assistant_index != prev_msg_count or prev_assistant_index >= curr_msg_count:
        return [InputSegment(type="unique", message_count=curr_msg_count, token_count=0, source_event_id=None)]

    segments: List[InputSegment] = []
    if prev_msg_count > 0:
        segments.append(
            InputSegment(type="shared", message_count=prev_msg_count, token_count=0, source_event_id=prev_event_id)
        )
    segments.append(InputSegment(type="output", message_count=1, token_count=0, source_event_id=prev_event_id))
    tail_len = curr_msg_count - prev_assistant_index - 1
    if tail_len > 0:
        segments.append(InputSegment(type="unique", message_count=tail_len, token_count=0, source_event_id=None))
    return segments


def _clamp_output_tokens(raw_tokens: int, cfg: AgentTrajectoryReplayConfig) -> int:
    """Apply default fallback and optional ``[min_output_tokens, max_output_tokens]`` clamps."""
    tokens = raw_tokens if raw_tokens > 0 else cfg.default_max_tokens
    if cfg.min_output_tokens is not None:
        tokens = max(tokens, cfg.min_output_tokens)
    if cfg.max_output_tokens is not None:
        tokens = min(tokens, cfg.max_output_tokens)
    return max(1, tokens)


def _bound_wait_ms(raw_wait_ms: Optional[int], cfg: AgentTrajectoryReplayConfig) -> int:
    """Apply ``ignore_trace_delays``, ``default_step_wait_ms``, and ``max_wait_ms``."""
    if cfg.ignore_trace_delays:
        return 0
    wait = raw_wait_ms if raw_wait_ms is not None and raw_wait_ms >= 0 else cfg.default_step_wait_ms
    return min(max(0, wait), cfg.max_wait_ms)


def detect_trajectory_format(record: Mapping[str, object], cfg: AgentTrajectoryReplayConfig) -> AgentTrajectoryFormat:
    """Detect the trajectory schema for a single record when ``cfg.format == AUTO``."""
    if cfg.format != AgentTrajectoryFormat.AUTO:
        return cfg.format
    schema_version = record.get("schema_version")
    if isinstance(schema_version, str) and schema_version.upper().startswith("ATIF"):
        return AgentTrajectoryFormat.ATIF
    if isinstance(record.get("steps"), list):
        return AgentTrajectoryFormat.ATIF
    traj = record.get("trajectory")
    if isinstance(traj, list) and traj:
        first = traj[0]
        if isinstance(first, dict) and any(
            k in first
            for k in (
                "screenshot_path",
                "screenshot",
                "image_base64",
                "image_url",
                "image",
                "accessibility_tree",
                "dom",
                "action",
                "agent_thought",
            )
        ):
            return AgentTrajectoryFormat.MULTIMODAL_GUI
    if any(k in record for k in ("messages", "conversations", "trajectory")):
        return AgentTrajectoryFormat.OPENAI_MESSAGES
    raise ValueError(
        "Could not detect trajectory format: expected 'steps' (ATIF), 'messages'/'conversations' (OpenAI/ShareGPT), "
        "or 'trajectory' (multimodal GUI)."
    )


def _expand_graph_attempts(graph: ReplayGraph, attempts: int) -> ReplayGraph:
    """Replicate a compiled ``ReplayGraph`` into ``attempts`` parallel shared-prefix branches.

    Sets ``isolate_branch_failures=True`` so an error in one parallel attempt cancels
    only its causal descendants without aborting the other ``K - 1`` independent branches.
    """
    if attempts <= 1 or not graph.events:
        return graph
    expanded_events: Dict[str, GraphEvent] = {}
    expanded_roots: List[str] = []
    for attempt_idx in range(attempts):
        prefix = f"a{attempt_idx}:"
        suffix_tag = f"::attempt:{attempt_idx}"
        for eid, ev in graph.events.items():
            new_eid = f"{prefix}{eid}"
            new_preds = [f"{prefix}{p}" for p in ev.predecessor_event_ids]
            new_deps = {f"{prefix}{p}": dep for p, dep in ev.predecessor_dependency_types.items()}
            new_segs = [
                InputSegment(
                    type=seg.type,
                    message_count=seg.message_count,
                    token_count=seg.token_count,
                    source_event_id=f"{prefix}{seg.source_event_id}" if seg.source_event_id else None,
                )
                for seg in ev.call.input_segments
            ]
            old_suffix = ev.call.session_id_suffix or ""
            new_call = GraphCall(
                call_id=new_eid,
                model=ev.call.model,
                messages=[dict(m) for m in ev.call.messages],
                expected_output=ev.call.expected_output,
                input_segments=new_segs,
                total_input_tokens=ev.call.total_input_tokens,
                expected_output_tokens=ev.call.expected_output_tokens,
                temperature=ev.call.temperature,
                max_tokens_recorded=ev.call.max_tokens_recorded,
                tool_definitions=ev.call.tool_definitions,
                expected_output_is_tool_call=ev.call.expected_output_is_tool_call,
                expected_output_tool_names=ev.call.expected_output_tool_names,
                attributes=dict(ev.call.attributes) if ev.call.attributes else None,
                session_id_suffix=f"{suffix_tag}{old_suffix}",
                reasoning_effort=ev.call.reasoning_effort,
                max_retained_images=ev.call.max_retained_images,
            )
            expanded_events[new_eid] = GraphEvent(
                event_id=new_eid,
                call=new_call,
                predecessor_event_ids=new_preds,
                predecessor_dependency_types=new_deps,
                wait_ms=ev.wait_ms,
                t_start_ms=ev.t_start_ms,
                t_end_ms=ev.t_end_ms,
                is_user_facing=ev.is_user_facing,
                is_structured_output_call=ev.is_structured_output_call,
                is_tool_internal=ev.is_tool_internal,
            )
        expanded_roots.extend(f"{prefix}{rid}" for rid in graph.root_event_ids)
    return ReplayGraph(
        events=expanded_events,
        root_event_ids=expanded_roots,
        source_file=graph.source_file,
        isolate_branch_failures=True,
    )


def _summarize_for_filter(
    record: Mapping[str, object],
    session_id: str,
    fmt: AgentTrajectoryFormat,
    graph: ReplayGraph,
) -> Dict[str, object]:
    """Build filterable metadata dict from both the raw record and base (pre-expansion) ``ReplayGraph``."""
    per_call = [ev.call.total_input_tokens + ev.call.expected_output_tokens for ev in graph.events.values()]
    has_images = any(
        isinstance(msg.get("content"), list) and any(is_image_part(part) for part in msg["content"])
        for ev in graph.events.values()
        for msg in ev.call.messages
    )
    has_tool_calls = any(ev.call.expected_output_is_tool_call for ev in graph.events.values())
    has_subagents = any(
        ev.call.session_id_suffix is not None and "::sa:" in ev.call.session_id_suffix for ev in graph.events.values()
    )
    meta: Dict[str, object] = {}
    for key, val in record.items():
        if isinstance(val, (str, int, float, bool)) or val is None:
            meta[key] = val
    meta.update(
        {
            "session_id": session_id,
            "format": fmt.value,
            "num_turns": len(graph.events),
            "total_tokens": sum(per_call),
            "max_tokens": max(per_call, default=0),
            "has_images": has_images,
            "has_tool_calls": has_tool_calls,
            "has_subagents": has_subagents,
        }
    )
    return meta
