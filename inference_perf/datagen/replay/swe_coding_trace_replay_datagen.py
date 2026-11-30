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

"""SWE Coding Trace Replay Data Generator.

Replays real multi-turn software-engineering agent trajectories (e.g., from
`SWE-bench/SWE-smith-trajectories`) natively inside `inference-perf` by
compiling each trajectory into a causal multi-turn `ReplayGraph`
(`turn_0 -> turn_1 -> ... -> turn_N`).

Key properties:
- Verbatim real coding prompts (GitHub Python source, diffs, bash/pytest logs,
  tool observations) with strict prefix monotonicity across turns so every
  KV-cache eviction policy sees 100% identical real prompts and prefix trees.
- Deterministic clamped `max_tokens = clamp(recorded_assistant_tok, min_out, max_out)`
  paired with `server.ignore_eos: true` (and `tool_definitions=None`) so every
  eviction policy executes identical decode work with zero stochastic EOS noise.
- Realistic inter-turn tool execution think time (`wait_ms` in `[min_ms, max_ms]`).
- Optional deterministic interleaving of real `Qwen-Coder` one-shot queries
  (using real `input_length`, `output_length`, and `hash_ids` prefix structure)
  for mixed multi-replica cluster evaluations.
- Deterministic `seed` shuffling of session order and think times for paired
  multi-seed experiments.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from dataclasses import dataclass
from multiprocessing.managers import SyncManager
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from inference_perf.apis import InferenceAPIData, LazyLoadInferenceAPIData
from inference_perf.config import APIConfig, DataConfig
from inference_perf.config.datagen.replay import SWECodingTraceReplayConfig
from inference_perf.datagen.replay.replay_graph_session_datagen import (
    ReplayGraphSessionGeneratorBase,
    ReplaySession,
)
from inference_perf.datagen.replay.replay_graph_types import (
    GraphCall,
    GraphEvent,
    InputSegment,
    ReplayGraph,
)
from inference_perf.utils.custom_tokenizer import CustomTokenizer

logger = logging.getLogger(__name__)

# Fallback real Python code lines used only when building hash_id one-shot blocks
# without a populated SWE-smith code corpus (e.g. minimal unit tests).
_FALLBACK_CODE_LINES: Tuple[str, ...] = (
    "def parse_interval(start: int, end: int) -> tuple[int, int]:",
    "    if start > end:",
    "        raise ValueError(f'invalid range: {start} > {end}')",
    "    return (start, end)",
    "class CacheBlockIndex:",
    "    def __init__(self, page_size: int = 64) -> None:",
    "        self.page_size = page_size",
    "        self.entries: dict[int, list[int]] = {}",
    "    def lookup(self, prefix_hash: int) -> list[int]:",
    "        return self.entries.get(prefix_hash, [])",
    "    def insert(self, prefix_hash: int, pages: list[int]) -> None:",
    "        self.entries[prefix_hash] = list(pages)",
    "def run_pytest_suite(paths: list[str], verbose: bool = True) -> int:",
    "    results = [p for p in paths if p.endswith('.py')]",
    "    return len(results)",
)


def _flatten_message_content(content: Any) -> str:
    """Flatten OpenAI/Anthropic list-of-blocks content into plain UTF-8 text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def normalize_swe_messages(raw_messages: Any) -> List[Dict[str, Any]]:
    """Normalize raw SWE-smith OpenAI messages while preserving verbatim text and tool calls."""
    if isinstance(raw_messages, str):
        parsed = json.loads(raw_messages)
    elif isinstance(raw_messages, list):
        parsed = raw_messages
    else:
        return []

    cleaned: List[Dict[str, Any]] = []
    n_assistant = 0
    for msg in parsed:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        content = _flatten_message_content(msg.get("content"))
        entry: Dict[str, Any] = {"role": role, "content": content}
        if role == "assistant":
            tcs = msg.get("tool_calls")
            if tcs and isinstance(tcs, list):
                norm_tcs: List[Dict[str, Any]] = []
                for idx, tc in enumerate(tcs):
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") or {}
                    args = fn.get("arguments", "")
                    if not isinstance(args, str):
                        args = json.dumps(args, ensure_ascii=False)
                    norm_tcs.append(
                        {
                            "id": str(tc.get("id") or f"call_{n_assistant}_{idx}"),
                            "type": "function",
                            "function": {
                                "name": str(fn.get("name") or "tool"),
                                "arguments": args,
                            },
                        }
                    )
                if norm_tcs:
                    entry["tool_calls"] = norm_tcs
            n_assistant += 1
        elif role == "tool":
            tc_id = msg.get("tool_call_id")
            if not tc_id:
                tc_ids = msg.get("tool_call_ids")
                if isinstance(tc_ids, list) and tc_ids:
                    tc_id = str(tc_ids[0])
                else:
                    tc_id = f"call_obs_{len(cleaned)}"
            entry["tool_call_id"] = str(tc_id)
        cleaned.append(entry)
    return cleaned


def _stable_uint64(key: str) -> int:
    """Process-independent 64-bit hash (never uses Python's salted hash())."""
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "big")


def _estimate_message_tokens(msg: Dict[str, Any], tokenizer: Optional[CustomTokenizer]) -> int:
    """Estimate or measure tokens for a single normalized message."""
    text = str(msg.get("content") or "")
    if "tool_calls" in msg and msg["tool_calls"]:
        text = text + "\n" + json.dumps(msg["tool_calls"], ensure_ascii=False)
    if not text:
        return 4
    if tokenizer is not None:
        return max(1, int(tokenizer.count_tokens(text))) + 4
    # Conservative code/diff chars-per-token approximation when running without a tokenizer (e.g. mock)
    return max(1, int(len(text) / 3.8)) + 4


def _clamp_int(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, val))


def _deterministic_wait_ms(seed: int, session_id: str, turn_idx: int, min_ms: int, max_ms: int) -> int:
    if max_ms <= min_ms:
        return min_ms
    span = max_ms - min_ms + 1
    return min_ms + (_stable_uint64(f"{seed}:{session_id}:wait:{turn_idx}") % span)


def compile_swe_trajectory_to_graph(
    record: Dict[str, Any],
    session_id: str,
    source_file: str,
    model_name: str,
    seed: int,
    *,
    min_turns: int = 8,
    max_turns_per_session: Optional[int] = 24,
    max_input_tokens: int = 120000,
    min_output_tokens: int = 32,
    max_output_tokens: int = 96,
    tool_think_time_min_ms: int = 500,
    tool_think_time_max_ms: int = 1500,
    tokenizer: Optional[CustomTokenizer] = None,
) -> Optional[ReplayGraph]:
    """Compile one real SWE-smith multi-turn trajectory into a causal ReplayGraph."""
    messages = normalize_swe_messages(record.get("messages"))
    if not messages:
        return None

    assistant_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if len(assistant_indices) < min_turns:
        return None

    # Pre-compute per-message token counts once in O(total_length) rather than O(T^2).
    msg_tokens = [_estimate_message_tokens(m, tokenizer) for m in messages]
    prefix_tok_sums: List[int] = [0] * (len(messages) + 1)
    for i, t in enumerate(msg_tokens):
        prefix_tok_sums[i + 1] = prefix_tok_sums[i] + t

    selected_asst_indices = (
        assistant_indices[:max_turns_per_session] if max_turns_per_session is not None else assistant_indices
    )

    events: Dict[str, GraphEvent] = {}
    root_event_ids: List[str] = []
    prev_event_id: Optional[str] = None
    prev_asst_idx: Optional[int] = None
    prev_prompt_len = 0
    prev_prompt_tokens = 0
    sim_time_ms = 0

    for turn_idx, asst_idx in enumerate(selected_asst_indices):
        if asst_idx == 0:
            continue
        prompt_tokens = prefix_tok_sums[asst_idx]
        if prompt_tokens > max_input_tokens:
            break

        prompt_msgs = [dict(m) for m in messages[:asst_idx]]
        recorded_asst = messages[asst_idx]
        recorded_out_tokens = msg_tokens[asst_idx]
        clamped_out_tokens = _clamp_int(recorded_out_tokens, min_output_tokens, max_output_tokens)

        event_id = f"turn_{turn_idx}"
        if prev_event_id is None:
            predecessors: List[str] = []
            dep_types: Dict[str, str] = {}
            wait_ms = 0
            segments = [
                InputSegment(
                    type="unique",
                    message_count=len(prompt_msgs),
                    token_count=prompt_tokens,
                )
            ]
            root_event_ids.append(event_id)
        else:
            predecessors = [prev_event_id]
            dep_types = {prev_event_id: "causal"}
            wait_ms = _deterministic_wait_ms(seed, session_id, turn_idx, tool_think_time_min_ms, tool_think_time_max_ms)
            assert prev_asst_idx is not None
            # Segment layout: [0..prev_prompt_len) shared, [prev_asst_idx] output, rest unique (tool obs)
            segments = []
            if prev_prompt_len > 0:
                segments.append(
                    InputSegment(
                        type="shared",
                        message_count=prev_prompt_len,
                        token_count=prev_prompt_tokens,
                        source_event_id=prev_event_id,
                    )
                )
            segments.append(
                InputSegment(
                    type="output",
                    message_count=1,
                    token_count=msg_tokens[prev_asst_idx],
                    source_event_id=prev_event_id,
                )
            )
            tail_start = prev_asst_idx + 1
            tail_count = len(prompt_msgs) - tail_start
            if tail_count > 0:
                tail_tokens = prefix_tok_sums[asst_idx] - prefix_tok_sums[tail_start]
                segments.append(
                    InputSegment(
                        type="unique",
                        message_count=tail_count,
                        token_count=tail_tokens,
                    )
                )

        sim_time_ms += wait_ms
        call = GraphCall(
            call_id=f"{session_id}:{event_id}",
            model=model_name,
            messages=prompt_msgs,
            expected_output=str(recorded_asst.get("content") or ""),
            input_segments=segments,
            total_input_tokens=prompt_tokens,
            expected_output_tokens=clamped_out_tokens,
            temperature=0.0,
            max_tokens_recorded=clamped_out_tokens,
            tool_definitions=None,
            expected_output_is_tool_call=False,
            expected_output_tool_names=None,
            attributes={
                "workload_type": "swe_coding",
                "turn_index": turn_idx,
                "instance_id": str(record.get("instance_id") or ""),
                "traj_id": str(record.get("traj_id") or session_id),
            },
        )
        events[event_id] = GraphEvent(
            event_id=event_id,
            call=call,
            predecessor_event_ids=predecessors,
            predecessor_dependency_types=dep_types,
            wait_ms=wait_ms,
            t_start_ms=sim_time_ms,
            t_end_ms=sim_time_ms + 100,
            is_user_facing=False,
        )
        sim_time_ms += 100
        prev_event_id = event_id
        prev_asst_idx = asst_idx
        prev_prompt_len = len(prompt_msgs)
        prev_prompt_tokens = prompt_tokens

    if len(events) < min_turns:
        return None

    if prev_event_id is not None and prev_event_id in events:
        events[prev_event_id].is_user_facing = True

    return ReplayGraph(events=events, root_event_ids=root_event_ids, source_file=source_file)


class _CodeBlockPool:
    """Deterministic real-code token/text block pool keyed by Qwen-Coder `hash_id`.

    Ensures two Qwen-Coder queries sharing leading `hash_ids` emit identical
    leading token blocks (preserving real shared-prefix KV hits) while distinct
    `hash_ids` emit distinct deterministic blocks of real Python coding text
    matching `input_length`.
    """

    def __init__(
        self,
        seed: int,
        block_size: int,
        tokenizer: Optional[CustomTokenizer],
        code_corpus_text: str,
    ) -> None:
        self.seed = seed
        self.block_size = max(1, block_size)
        self.tokenizer = tokenizer
        self._block_text_cache: Dict[int, str] = {}
        self._corpus_tokens: List[int] = []
        self._corpus_words: List[str] = []

        if tokenizer is not None:
            hf_tok = tokenizer.get_tokenizer()
            # Encode a generous slice (~200K chars -> ~50K real coding tokens) once.
            sample_text = code_corpus_text[:200_000] if code_corpus_text else "\n".join(_FALLBACK_CODE_LINES * 40)
            toks = hf_tok.encode(sample_text, add_special_tokens=False)
            if len(toks) < self.block_size * 8:
                toks = hf_tok.encode("\n".join(_FALLBACK_CODE_LINES * 64), add_special_tokens=False)
            self._corpus_tokens = list(toks)
        else:
            sample_text = code_corpus_text[:200_000] if code_corpus_text else "\n".join(_FALLBACK_CODE_LINES * 40)
            words = sample_text.split()
            if len(words) < self.block_size * 8:
                words = " ".join(_FALLBACK_CODE_LINES * 64).split()
            self._corpus_words = words

    def _block_tokens(self, hash_id: int) -> List[int]:
        n = len(self._corpus_tokens)
        start = _stable_uint64(f"{self.seed}:qwencoder_blk:{hash_id}") % n
        bs = self.block_size
        if start + bs <= n:
            return self._corpus_tokens[start : start + bs]
        return self._corpus_tokens[start:] + self._corpus_tokens[: (start + bs) - n]

    def build_prompt_text(self, hash_ids: Sequence[int], input_length: int, chat_id: int) -> str:
        bs = self.block_size
        target_blocks = max(1, input_length // bs)
        rem_tokens = max(0, input_length - target_blocks * bs)

        # Normalize hash_ids length to cover target_blocks deterministically
        eff_hashes: List[int] = list(hash_ids[:target_blocks])
        if len(eff_hashes) < target_blocks:
            base = _stable_uint64(f"{self.seed}:qwencoder_pad:{chat_id}")
            for k in range(len(eff_hashes), target_blocks):
                eff_hashes.append(int((base + k * 2654435761) & 0x7FFFFFFF))

        if self.tokenizer is not None and self._corpus_tokens:
            hf_tok = self.tokenizer.get_tokenizer()
            all_toks: List[int] = []
            for h in eff_hashes:
                all_toks.extend(self._block_tokens(h))
            if rem_tokens > 0:
                n = len(self._corpus_tokens)
                start = _stable_uint64(f"{self.seed}:qwencoder_tail:{chat_id}") % n
                if start + rem_tokens <= n:
                    all_toks.extend(self._corpus_tokens[start : start + rem_tokens])
                else:
                    all_toks.extend(self._corpus_tokens[start:])
                    all_toks.extend(self._corpus_tokens[: (start + rem_tokens) - n])
            return str(hf_tok.decode(all_toks, skip_special_tokens=True))

        # Tokenizer-free fallback (unit tests / mock mode)
        n = len(self._corpus_words)
        chunks: List[str] = []
        for h in eff_hashes:
            cached = self._block_text_cache.get(h)
            if cached is None:
                start = _stable_uint64(f"{self.seed}:qwencoder_wblk:{h}") % n
                # Approximate ~0.75 words per BPE token
                wcount = max(1, int(round(bs * 0.75)))
                if start + wcount <= n:
                    words = self._corpus_words[start : start + wcount]
                else:
                    words = self._corpus_words[start:] + self._corpus_words[: (start + wcount) - n]
                cached = " ".join(words)
                self._block_text_cache[h] = cached
            chunks.append(cached)
        if rem_tokens > 0:
            wcount = max(1, int(round(rem_tokens * 0.75)))
            start = _stable_uint64(f"{self.seed}:qwencoder_wtail:{chat_id}") % n
            words = (
                self._corpus_words[start : start + wcount]
                if start + wcount <= n
                else self._corpus_words[start:] + self._corpus_words[: (start + wcount) - n]
            )
            chunks.append(" ".join(words))
        return " ".join(chunks)


def compile_qwen_coder_oneshot_to_graph(
    record: Dict[str, Any],
    session_id: str,
    source_file: str,
    model_name: str,
    block_pool: _CodeBlockPool,
    *,
    min_output_tokens: int = 32,
    max_output_tokens: int = 96,
) -> ReplayGraph:
    """Compile one real Qwen-Coder turn-1 one-shot query into a 1-event ReplayGraph."""
    chat_id = int(record.get("chat_id", 0))
    input_length = int(record.get("input_length", 1024))
    recorded_out = int(record.get("output_length", max_output_tokens))
    hash_ids = record.get("hash_ids") or []

    prompt_text = block_pool.build_prompt_text(hash_ids, input_length, chat_id)
    messages = [
        {
            "role": "system",
            "content": "You are Qwen-Coder, an expert software engineering assistant.",
        },
        {
            "role": "user",
            "content": prompt_text,
        },
    ]
    clamped_out = _clamp_int(recorded_out, min_output_tokens, max_output_tokens)
    event_id = "turn_0"
    call = GraphCall(
        call_id=f"{session_id}:{event_id}",
        model=model_name,
        messages=messages,
        expected_output="",
        input_segments=[
            InputSegment(
                type="unique",
                message_count=len(messages),
                token_count=input_length,
            )
        ],
        total_input_tokens=input_length,
        expected_output_tokens=clamped_out,
        temperature=0.0,
        max_tokens_recorded=clamped_out,
        tool_definitions=None,
        expected_output_is_tool_call=False,
        expected_output_tool_names=None,
        attributes={
            "workload_type": "qwen_coder_oneshot",
            "turn_index": 0,
            "chat_id": chat_id,
            "input_length": input_length,
            "num_hash_ids": len(hash_ids),
        },
    )
    event = GraphEvent(
        event_id=event_id,
        call=call,
        predecessor_event_ids=[],
        predecessor_dependency_types={},
        wait_ms=0,
        t_start_ms=0,
        t_end_ms=100,
        is_user_facing=True,
    )
    return ReplayGraph(events={event_id: event}, root_event_ids=[event_id], source_file=source_file)


@dataclass(frozen=True)
class _SessionSlotSpec:
    kind: str  # "swe_coding" | "qwen_coder_oneshot"
    source_idx: int
    session_id: str
    source_id: str


def _interleave_evenly(
    swe_items: List[_SessionSlotSpec],
    oneshot_items: List[_SessionSlotSpec],
) -> List[_SessionSlotSpec]:
    """Deterministically interleave SWE multi-turn sessions and Qwen-Coder one-shots evenly."""
    if not oneshot_items:
        return list(swe_items)
    if not swe_items:
        return list(oneshot_items)

    n_swe = len(swe_items)
    n_one = len(oneshot_items)
    total = n_swe + n_one
    result: List[_SessionSlotSpec] = []
    i_swe = 0
    i_one = 0
    # Bresenham-style proportional interleaving: maintains exact ratio across every prefix
    for step in range(total):
        target_one = ((step + 1) * n_one) // total
        if i_one < target_one and i_one < n_one:
            result.append(oneshot_items[i_one])
            i_one += 1
        elif i_swe < n_swe:
            result.append(swe_items[i_swe])
            i_swe += 1
        else:
            result.append(oneshot_items[i_one])
            i_one += 1
    return result


class SWECodingTraceReplayDataGenerator(ReplayGraphSessionGeneratorBase):
    """Data generator for real multi-turn SWE-smith coding trajectories (+ optional Qwen-Coder one-shots)."""

    def __init__(
        self,
        api_config: APIConfig,
        config: DataConfig,
        tokenizer: Optional[CustomTokenizer],
        mp_manager: Optional[SyncManager] = None,
        base_seed: Optional[int] = None,
        num_workers: int = 1,
    ) -> None:
        if not hasattr(config, "swe_coding_trace_replay") or config.swe_coding_trace_replay is None:
            raise ValueError("swe_coding_trace_replay configuration is required for SWECodingTraceReplayDataGenerator")

        self.swe_config: SWECodingTraceReplayConfig = config.swe_coding_trace_replay
        effective_seed = (
            self.swe_config.seed if self.swe_config.seed is not None else (base_seed if base_seed is not None else 42)
        )

        super().__init__(
            api_config,
            config,
            tokenizer,
            mp_manager=mp_manager,
            base_seed=effective_seed,
            num_workers=num_workers,
            replay_config=self.swe_config,
        )

        self._effective_seed = effective_seed
        self._model_name = self.swe_config.static_model_name or "default"

        trace_path = Path(self.swe_config.trace_file)
        if not trace_path.is_file():
            raise ValueError(f"SWE coding trace file does not exist: {trace_path}")
        self._trace_path = str(trace_path)

        # Load and filter SWE-smith trajectories (metadata + messages)
        self._swe_records: List[Dict[str, Any]] = []
        code_snippets: List[str] = []
        with trace_path.open("r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    if self.swe_config.skip_invalid_files:
                        logger.warning("Skipping malformed JSON at %s:%d: %s", trace_path, line_num, e)
                        continue
                    raise ValueError(f"Invalid JSON at {trace_path}:{line_num}: {e}") from e

                msgs = normalize_swe_messages(rec.get("messages"))
                n_asst = sum(1 for m in msgs if m.get("role") == "assistant")
                if n_asst < self.swe_config.min_turns:
                    continue
                if self.swe_config.min_max_input_tokens > 0:
                    approx_in = rec.get("approx_max_input_tokens")
                    if approx_in is None:
                        approx_in = sum(len(str(m.get("content") or "")) for m in msgs) // 4
                    if int(approx_in) < self.swe_config.min_max_input_tokens:
                        continue
                rec_clean = dict(rec)
                rec_clean["messages"] = msgs
                self._swe_records.append(rec_clean)
                if len(code_snippets) < 40:
                    for m in msgs:
                        if m.get("role") == "tool" and len(m.get("content", "")) > 200:
                            code_snippets.append(str(m["content"])[:5000])
                            if len(code_snippets) >= 40:
                                break

        if not self._swe_records:
            raise ValueError(
                f"No valid SWE coding trajectories found in {trace_path} "
                f"(min_turns={self.swe_config.min_turns}, min_max_input_tokens={self.swe_config.min_max_input_tokens})"
            )

        # Deterministically shuffle SWE trajectories using local seeded RNG
        swe_order = list(range(len(self._swe_records)))
        rng_swe = random.Random(self._effective_seed)
        rng_swe.shuffle(swe_order)
        if self.swe_config.num_swe_sessions is not None:
            swe_order = swe_order[: self.swe_config.num_swe_sessions]

        swe_specs: List[_SessionSlotSpec] = []
        for slot, rec_idx in enumerate(swe_order):
            rec = self._swe_records[rec_idx]
            raw_id = str(rec.get("traj_id") or rec.get("instance_id") or f"traj_{rec_idx}")
            safe_id = raw_id.replace(":", "_").replace("/", "_")[:64]
            swe_specs.append(
                _SessionSlotSpec(
                    kind="swe_coding",
                    source_idx=rec_idx,
                    session_id=f"swe{slot}_{safe_id}",
                    source_id=f"{self._trace_path}#row={rec_idx}",
                )
            )

        # Optionally load and interleave real Qwen-Coder one-shot queries
        self._oneshot_records: List[Dict[str, Any]] = []
        self._oneshot_path: str = ""
        self._block_pool: Optional[_CodeBlockPool] = None
        oneshot_specs: List[_SessionSlotSpec] = []

        target_oneshots = 0
        if self.swe_config.oneshot_count is not None:
            target_oneshots = self.swe_config.oneshot_count
        elif self.swe_config.oneshot_ratio > 0.0:
            r = self.swe_config.oneshot_ratio
            target_oneshots = int(round(len(swe_specs) * r / (1.0 - r)))

        if target_oneshots > 0 and self.swe_config.oneshot_trace_file:
            os_path = Path(self.swe_config.oneshot_trace_file)
            if not os_path.is_file():
                raise ValueError(f"Qwen-Coder one-shot trace file does not exist: {os_path}")
            self._oneshot_path = str(os_path)

            candidates: List[Dict[str, Any]] = []
            with os_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if int(row.get("turn", 1)) != 1:
                        continue
                    if int(row.get("parent_chat_id", -1)) not in (-1,):
                        continue
                    in_len = int(row.get("input_length", 0))
                    if in_len < self.swe_config.oneshot_min_input_tokens or in_len > self.swe_config.oneshot_max_input_tokens:
                        continue
                    candidates.append(row)

            if not candidates:
                raise ValueError(
                    f"No valid turn-1 Qwen-Coder one-shot queries found in {os_path} within "
                    f"[{self.swe_config.oneshot_min_input_tokens}, {self.swe_config.oneshot_max_input_tokens}] tokens"
                )

            rng_one = random.Random(self._effective_seed + 1_000_003)
            rng_one.shuffle(candidates)
            # Cycle cleanly if requested count exceeds filtered candidate pool
            selected: List[Dict[str, Any]] = []
            for k in range(target_oneshots):
                selected.append(candidates[k % len(candidates)])
            self._oneshot_records = selected

            self._block_pool = _CodeBlockPool(
                seed=self._effective_seed,
                block_size=self.swe_config.oneshot_block_size,
                tokenizer=self.tokenizer,
                code_corpus_text="\n".join(code_snippets),
            )

            for slot, row in enumerate(self._oneshot_records):
                chat_id = int(row.get("chat_id", slot))
                oneshot_specs.append(
                    _SessionSlotSpec(
                        kind="qwen_coder_oneshot",
                        source_idx=slot,
                        session_id=f"qwencoder{slot}_chat{chat_id}",
                        source_id=f"{self._oneshot_path}#chat_id={chat_id}",
                    )
                )

        # Combine and evenly interleave SWE sessions + Qwen-Coder one-shots
        self._slot_specs: List[_SessionSlotSpec] = _interleave_evenly(swe_specs, oneshot_specs)

        # Support duplicate_sessions_target if requested
        base_specs = list(self._slot_specs)
        target_total = self.swe_config.duplicate_sessions_target
        if target_total is not None and len(self._slot_specs) < target_total:
            dup_num = 0
            while len(self._slot_specs) < target_total:
                src = base_specs[dup_num % len(base_specs)]
                dup_num += 1
                self._slot_specs.append(
                    _SessionSlotSpec(
                        kind=src.kind,
                        source_idx=src.source_idx,
                        session_id=f"{src.session_id}_dup{dup_num}",
                        source_id=src.source_id,
                    )
                )

        session_ids = [s.session_id for s in self._slot_specs]
        logger.info(
            "SWECodingTraceReplayDataGenerator initialized: %d SWE sessions + %d Qwen-Coder one-shots = %d total sessions (seed=%d)",
            len(swe_specs),
            len(oneshot_specs),
            len(session_ids),
            self._effective_seed,
        )
        self.initialize_sessions_lazy(session_ids)

    def _build_session(self, session_index: int) -> Optional[ReplaySession]:
        spec = self._slot_specs[session_index]
        if spec.kind == "swe_coding":
            rec = self._swe_records[spec.source_idx]
            graph = compile_swe_trajectory_to_graph(
                record=rec,
                session_id=spec.session_id,
                source_file=spec.source_id,
                model_name=self._model_name,
                seed=self._effective_seed,
                min_turns=self.swe_config.min_turns,
                max_turns_per_session=self.swe_config.max_turns_per_session,
                max_input_tokens=self.swe_config.max_input_tokens,
                min_output_tokens=self.swe_config.min_output_tokens,
                max_output_tokens=self.swe_config.max_output_tokens,
                tool_think_time_min_ms=self.swe_config.tool_think_time_min_ms,
                tool_think_time_max_ms=self.swe_config.tool_think_time_max_ms,
                tokenizer=self.tokenizer,
            )
            if graph is None:
                return None
            return ReplaySession(
                session_id=spec.session_id,
                source_id=spec.source_id,
                session_index=session_index,
                graph=graph,
            )

        assert self._block_pool is not None
        rec = self._oneshot_records[spec.source_idx]
        max_out = self.swe_config.oneshot_max_output_tokens or self.swe_config.max_output_tokens
        graph = compile_qwen_coder_oneshot_to_graph(
            record=rec,
            session_id=spec.session_id,
            source_file=spec.source_id,
            model_name=self._model_name,
            block_pool=self._block_pool,
            min_output_tokens=self.swe_config.min_output_tokens,
            max_output_tokens=max_out,
        )
        return ReplaySession(
            session_id=spec.session_id,
            source_id=spec.source_id,
            session_index=session_index,
            graph=graph,
        )

    def load_lazy_data(self, data: LazyLoadInferenceAPIData) -> InferenceAPIData:
        api_data = super().load_lazy_data(data)
        event = self._resolve_event(data)
        session_id = event.event_id.split(":")[0] if ":" in event.event_id else event.event_id
        raw_event_id = event.event_id.split(":", 1)[1] if ":" in event.event_id else event.event_id
        state = self.session_graph_state.get(session_id)
        gc = state.graph.events[raw_event_id].call if state and raw_event_id in state.graph.events else None
        if gc and gc.attributes:
            if api_data.labels is None:
                api_data.labels = {}
            api_data.labels["workload_type"] = str(gc.attributes.get("workload_type", "swe_coding"))
            api_data.labels["turn_index"] = str(gc.attributes.get("turn_index", 0))
        return api_data
