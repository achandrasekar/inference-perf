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
"""Unit tests for ReplayGraph runtime fixes: image retention, parity ignore_eos, branch failure isolation, uncapped tokens."""

import queue
from types import SimpleNamespace
from typing import Dict, List, Optional
from unittest.mock import MagicMock, patch

from inference_perf.apis.chat import ChatMessage
from inference_perf.apis.image_parts import (
    DEFAULT_OMITTED_IMAGE_PLACEHOLDER,
    apply_image_retention,
    is_image_part,
)
from inference_perf.config import APIConfig, APIType, CustomTokenizerConfig
from inference_perf.datagen.replay.replay_graph_session_datagen import (
    EventOutputRegistry,
    SessionChatCompletionAPIData,
    SessionFailureCause,
    SessionInferenceInfo,
    WorkerSessionTracker,
)
from inference_perf.datagen.replay.replay_graph_types import InputSegment
from inference_perf.utils.custom_tokenizer import CustomTokenizer


# Count image parts across a list of ChatMessage objects.
# Input: list of ChatMessage. Expected: total count of image_url content parts.
def _count_chat_images(messages: List[ChatMessage]) -> int:
    total = 0
    for msg in messages:
        if isinstance(msg.content, list):
            total += sum(1 for part in msg.content if is_image_part(part))
    return total


# Build a minimal multimodal user message carrying a fake PNG data URL.
# Input: short tag distinguishing the screenshot. Expected: OpenAI chat message dict with text + image_url parts.
def _img_msg(tag: str) -> Dict[str, object]:
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": f"Observation {tag}"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{tag}"}},
        ],
    }


# apply_image_retention leaves inputs untouched when window is None or sufficient, and prunes oldest images without mutating inputs.
# Input: 3-image message list with window=None, window=3, and window=2. Expected: 3, 3, and 2 images retained with non-mutated source.
def test_apply_image_retention_dict_helper_conditions() -> None:
    msgs = [_img_msg("A"), _img_msg("B"), _img_msg("C")]

    none_res = apply_image_retention(msgs, None)
    assert len(none_res) == 3
    assert isinstance(none_res[0]["content"], list) and is_image_part(none_res[0]["content"][1])

    exact_res = apply_image_retention(msgs, 3)
    assert isinstance(exact_res[0]["content"], list) and is_image_part(exact_res[0]["content"][1])

    pruned = apply_image_retention(msgs, 2)
    assert len(pruned) == 3
    p0 = pruned[0]["content"]
    p1 = pruned[1]["content"]
    p2 = pruned[2]["content"]
    assert isinstance(p0, list) and p0[1] == {"type": "text", "text": DEFAULT_OMITTED_IMAGE_PLACEHOLDER}
    assert isinstance(p1, list) and is_image_part(p1[1])
    assert isinstance(p2, list) and is_image_part(p2[1])
    # Source messages were not mutated in place.
    orig0 = msgs[0]["content"]
    assert isinstance(orig0, list) and is_image_part(orig0[1])


# Runtime image retention prunes oldest images after live output substitution so live assistant answers never revert to placeholders.
# Input: 3-turn multimodal session with max_retained_images=2 and live assistant answers recorded for turns 0 and 1.
# Expected: turn 2 keeps live assistant answers verbatim, retains only images B and C, and replaces image A with placeholder.
async def test_runtime_image_retention_preserves_live_outputs_and_prunes_oldest() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()

    # Turn 0 sent [img A] and received a live model answer.
    t0_msgs = [
        ChatMessage(
            role="user",
            content=[
                {"type": "text", "text": "Step 0"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            ],
        )
    ]
    registry.record("s1:t0", "LIVE_ANSWER_0", t0_msgs, output_message={"role": "assistant", "content": "LIVE_ANSWER_0"})

    # Turn 1 sent [img A, LIVE_ANSWER_0, img B] and received a live model answer.
    t1_msgs = [
        *t0_msgs,
        ChatMessage(role="assistant", content="LIVE_ANSWER_0"),
        ChatMessage(
            role="user",
            content=[
                {"type": "text", "text": "Step 1"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}},
            ],
        ),
    ]
    registry.record("s1:t1", "LIVE_ANSWER_1", t1_msgs, output_message={"role": "assistant", "content": "LIVE_ANSWER_1"})

    # Turn 2 has append-only segments referencing t1 + new img C, with placeholder text in original_messages.
    orig_t2: List[Dict[str, object]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Step 0"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            ],
        },
        {"role": "assistant", "content": "PLACEHOLDER_PRIOR_ANSWER"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Step 1"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}},
            ],
        },
        {"role": "assistant", "content": "PLACEHOLDER_PRIOR_ANSWER"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Step 2"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,CCC"}},
            ],
        },
    ]
    init_msgs = [
        ChatMessage(
            role="user",
            content=[
                {"type": "text", "text": "Step 0"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            ],
        ),
        ChatMessage(role="assistant", content="PLACEHOLDER_PRIOR_ANSWER"),
        ChatMessage(
            role="user",
            content=[
                {"type": "text", "text": "Step 1"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}},
            ],
        ),
        ChatMessage(role="assistant", content="PLACEHOLDER_PRIOR_ANSWER"),
        ChatMessage(
            role="user",
            content=[
                {"type": "text", "text": "Step 2"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,CCC"}},
            ],
        ),
    ]
    api_data = SessionChatCompletionAPIData(
        messages=init_msgs,
        max_tokens=32,
        event_id="s1:t2",
        registry=registry,
        worker_tracker=tracker,
        completion_queue=None,
        total_events_in_session=3,
        predecessor_event_ids=["s1:t1"],
        input_segments=[
            InputSegment(type="shared", message_count=3, token_count=30, source_event_id="s1:t1"),
            InputSegment(type="output", message_count=1, token_count=10, source_event_id="s1:t1"),
            InputSegment(type="unique", message_count=1, token_count=10),
        ],
        original_messages=orig_t2,
        max_retained_images=2,
    )

    await api_data.wait_for_predecessors_and_substitute()

    assert len(api_data.messages) == 5
    assert api_data.messages[1].content == "LIVE_ANSWER_0"
    assert api_data.messages[3].content == "LIVE_ANSWER_1"
    assert _count_chat_images(api_data.messages) == 2
    assert isinstance(api_data.messages[0].content, list)
    assert api_data.messages[0].content[1] == {"type": "text", "text": DEFAULT_OMITTED_IMAGE_PLACEHOLDER}


# Runtime image retention still prunes older images when disable_output_substitution=True skips substitution.
# Input: 2-image message list with disable_output_substitution=True and max_retained_images=1.
# Expected: image 0 replaced by placeholder and image 1 retained.
async def test_runtime_image_retention_works_with_substitution_disabled() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    msgs = [
        ChatMessage(
            role="user",
            content=[{"type": "text", "text": "S0"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}],
        ),
        ChatMessage(role="assistant", content="Recorded reply"),
        ChatMessage(
            role="user",
            content=[{"type": "text", "text": "S1"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}}],
        ),
    ]
    api_data = SessionChatCompletionAPIData(
        messages=msgs,
        max_tokens=16,
        event_id="s2:t1",
        registry=registry,
        worker_tracker=tracker,
        completion_queue=None,
        total_events_in_session=1,
        disable_output_substitution=True,
        max_retained_images=1,
    )
    await api_data.wait_for_predecessors_and_substitute()
    assert _count_chat_images(api_data.messages) == 1
    assert isinstance(api_data.messages[0].content, list)
    assert api_data.messages[0].content[1] == {"type": "text", "text": DEFAULT_OMITTED_IMAGE_PLACEHOLDER}


# Parity mode (disable_output_substitution=True) preserves ignore_eos=True and drops forced tool_choice on tool-advertising turns.
# Input: tool-call and plain-text turns with tool_definitions under disable_output_substitution=True vs False.
# Expected: parity mode keeps ignore_eos=True without tool_choice; live mode forces ignore_eos=False and tool_choice.
async def test_parity_mode_preserves_ignore_eos_and_drops_tool_choice() -> None:
    tools: List[Dict[str, object]] = [
        {"type": "function", "name": "bash", "function": {"name": "bash", "parameters": {"type": "object"}}}
    ]

    # Build a SessionChatCompletionAPIData with tool_definitions for parity/live mode checks.
    # Input: event_id, tool-call flag, optional tool names, and disable_output_substitution toggle.
    # Expected: configured SessionChatCompletionAPIData instance.
    def _make_event(
        event_id: str,
        *,
        is_tool_call: bool,
        tool_names: Optional[List[str]],
        disable_sub: bool,
    ) -> SessionChatCompletionAPIData:
        return SessionChatCompletionAPIData(
            messages=[ChatMessage(role="user", content="Run tests")],
            max_tokens=64,
            tool_definitions=tools,
            event_id=event_id,
            registry=EventOutputRegistry(),
            worker_tracker=WorkerSessionTracker(),
            completion_queue=None,
            total_events_in_session=1,
            expected_output_is_tool_call=is_tool_call,
            expected_output_tool_names=tool_names,
            disable_output_substitution=disable_sub,
        )

    # Parity mode on a tool-call turn: keeps ignore_eos=True and omits forced tool_choice.
    parity_tool = _make_event("p:tool", is_tool_call=True, tool_names=["bash"], disable_sub=True)
    body_parity_tool = await parity_tool.to_request_body("test-model", 64, ignore_eos=True, streaming=True)
    assert body_parity_tool["ignore_eos"] is True
    assert "tool_choice" not in body_parity_tool

    # Parity mode on a plain-text turn advertising tools: keeps ignore_eos=True and omits tool_choice="none".
    parity_text = _make_event("p:text", is_tool_call=False, tool_names=None, disable_sub=True)
    body_parity_text = await parity_text.to_request_body("test-model", 64, ignore_eos=True, streaming=True)
    assert body_parity_text["ignore_eos"] is True
    assert "tool_choice" not in body_parity_text

    # Live mode (disable_output_substitution=False): keeps existing ignore_eos=False and forced tool_choice.
    live_tool = _make_event("l:tool", is_tool_call=True, tool_names=["bash"], disable_sub=False)
    body_live_tool = await live_tool.to_request_body("test-model", 64, ignore_eos=True, streaming=True)
    assert body_live_tool["ignore_eos"] is False
    assert body_live_tool["tool_choice"] == {"type": "function", "function": {"name": "bash"}}

    live_text = _make_event("l:text", is_tool_call=False, tool_names=None, disable_sub=False)
    body_live_text = await live_text.to_request_body("test-model", 64, ignore_eos=True, streaming=True)
    assert body_live_text["ignore_eos"] is False
    assert body_live_text["tool_choice"] == "none"


# In a multi-root session (isolate_branch_failures=True), one failed root cancels only its descendants and lets sibling roots finish before emitting completion.
# Input: 2-root graph (a0->a1, b0->b1) where a0 fails. Expected: a1 skips, b0/b1 complete, and 1 completion emits after all 4 events drain.
async def test_multi_root_branch_failure_isolates_siblings_and_defers_completion() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    q: queue.Queue[Dict[str, object]] = queue.Queue()

    def _ev(eid: str, preds: List[str]) -> SessionChatCompletionAPIData:
        return SessionChatCompletionAPIData(
            messages=[ChatMessage(role="user", content=eid)],
            max_tokens=16,
            event_id=eid,
            registry=registry,
            worker_tracker=tracker,
            completion_queue=q,
            total_events_in_session=4,
            predecessor_event_ids=preds,
            isolate_branch_failures=True,
        )

    a0, a1, b0, b1 = _ev("s:a0", []), _ev("s:a1", ["s:a0"]), _ev("s:b0", []), _ev("s:b1", ["s:b0"])

    # a0 fails on the server: must NOT push completion yet while b0/b1 are still pending.
    await a0.process_failure(None, APIConfig(type=APIType.Chat), None, RuntimeError("500 upstream"))
    assert q.empty()

    # a1 waits on failed a0 -> skips cleanly via EventFailedError; still 2 sibling events left.
    await a1.wait_for_predecessors_and_substitute()
    assert a1.skip_request is True
    assert q.empty()

    # Sibling root b0 is NOT aborted by a0's failure and completes normally.
    await b0.wait_for_predecessors_and_substitute()
    assert b0.skip_request is False
    b0.on_completion(SessionInferenceInfo(input_tokens=5, output_tokens=5, output_text="ok0"))
    assert q.empty()

    # Sibling turn b1 completes -> all 4 events drained -> emits exactly one completion record.
    await b1.wait_for_predecessors_and_substitute()
    assert b1.skip_request is False
    b1.on_completion(SessionInferenceInfo(input_tokens=5, output_tokens=5, output_text="ok1"))

    assert q.qsize() == 1
    comp = q.get_nowait()
    assert comp["session_id"] == "s"
    assert comp["failed"] is True
    assert comp["failure_cause"] == SessionFailureCause.REQUEST_FAILED.value
    assert comp["cancelled_events"] == 1
    comp_times = comp["event_completion_times"]
    assert isinstance(comp_times, dict) and set(comp_times.keys()) == {"b0", "b1"}


# When all roots of an isolated multi-root session succeed, one non-failed completion emits on the final drain.
# Input: 2-root graph (a0, b0) with isolate_branch_failures=True where both succeed. Expected: 1 completion with failed=False.
async def test_multi_root_all_succeed_emits_single_success_completion() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    q: queue.Queue[Dict[str, object]] = queue.Queue()

    def _ev(eid: str) -> SessionChatCompletionAPIData:
        return SessionChatCompletionAPIData(
            messages=[ChatMessage(role="user", content=eid)],
            max_tokens=16,
            event_id=eid,
            registry=registry,
            worker_tracker=tracker,
            completion_queue=q,
            total_events_in_session=2,
            isolate_branch_failures=True,
        )

    a0, b0 = _ev("ok:a0"), _ev("ok:b0")
    a0.on_completion(SessionInferenceInfo(input_tokens=5, output_tokens=5, output_text="r0"))
    assert q.empty()
    b0.on_completion(SessionInferenceInfo(input_tokens=5, output_tokens=5, output_text="r1"))
    assert q.qsize() == 1
    comp = q.get_nowait()
    assert comp["failed"] is False


# Single-root sessions (isolate_branch_failures=False) preserve immediate session-wide skip and notification on failure.
# Input: 2 events with isolate_branch_failures=False where e0 fails. Expected: immediate completion push and e1 skips.
async def test_single_root_failure_retains_immediate_session_skip() -> None:
    registry = EventOutputRegistry()
    tracker = WorkerSessionTracker()
    q: queue.Queue[Dict[str, object]] = queue.Queue()

    e0 = SessionChatCompletionAPIData(
        messages=[ChatMessage(role="user", content="e0")],
        max_tokens=16,
        event_id="sr:e0",
        registry=registry,
        worker_tracker=tracker,
        completion_queue=q,
        total_events_in_session=2,
        isolate_branch_failures=False,
    )
    e1 = SessionChatCompletionAPIData(
        messages=[ChatMessage(role="user", content="e1")],
        max_tokens=16,
        event_id="sr:e1",
        registry=registry,
        worker_tracker=tracker,
        completion_queue=q,
        total_events_in_session=2,
        isolate_branch_failures=False,
    )
    await e0.process_failure(None, APIConfig(type=APIType.Chat), None, RuntimeError("boom"))
    assert q.qsize() == 1
    assert e1.skip_if_session_failed("test") is True
    assert e1.skip_request is True


# CustomTokenizer.count_tokens_unbounded returns the uncapped token count while count_tokens still caps at model_max_length.
# Input: tokenizer with model_max_length=10 encoding a 25-word string. Expected: 10 from count_tokens, 25 from count_tokens_unbounded.
def test_custom_tokenizer_count_tokens_unbounded() -> None:
    fake_hf = MagicMock()
    fake_hf.model_max_length = 10
    fake_hf.backend_tokenizer = None
    fake_hf.side_effect = lambda text, add_special_tokens=True, verbose=True: SimpleNamespace(
        input_ids=list(range(len(text.split())))
    )
    with patch("inference_perf.utils.custom_tokenizer.AutoTokenizer") as mock_auto:
        mock_auto.from_pretrained.return_value = fake_hf
        tok = CustomTokenizer(CustomTokenizerConfig(pretrained_model_name_or_path="stub/model"))
    long_text = " ".join(f"w{i}" for i in range(25))
    assert tok.count_tokens(long_text) == 10
    assert tok.count_tokens_unbounded(long_text) == 25
    assert tok.count_tokens_unbounded("") == 0

    # Lightweight subclass without self.tokenizer falls back to count_tokens cleanly.
    class _StubSub(CustomTokenizer):
        def __init__(self) -> None:
            pass

        def count_tokens(self, text: str, add_special_tokens: bool = True) -> int:
            return len(text.split())

    assert _StubSub().count_tokens_unbounded(long_text) == 25
