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

"""Tests for multi-tier agentic lineage headers, per-label SLO goodput, and non-pooled reports."""

from __future__ import annotations

import asyncio
from typing import Any, List, Optional

import pytest

from inference_perf.apis import (
    InferenceInfo,
    RequestLifecycleMetric,
    StreamedResponseMetrics,
)
from inference_perf.client.server_metrics.base import ModelServerMetrics, PerfRuntimeParameters, StageRuntimeInfo, StageStatus
from inference_perf.config import (
    APIConfig,
    APIType,
    Config,
    DataConfig,
    DataGenType,
    Distribution,
    GoodputConfig,
    ReportConfig,
    RequestLifecycleMetricsReportConfig,
    SyntheticAgenticConfig,
)
from inference_perf.datagen.synthetic_agentic.synthetic_agentic_datagen import (
    SyntheticAgenticDataGenerator,
    build_graph_for_session,
)
from inference_perf.datagen.synthetic_agentic.synthetic_themes import GENERIC_THEME
from inference_perf.metrics.request_collector import LocalRequestMetricCollector
from inference_perf.payloads import RequestMetrics, Text
from inference_perf.reportgen.base import ReportGenerator, summarize_requests


class _WordTokenizer:
    """Minimal deterministic whitespace tokenizer matching CustomTokenizer's count_tokens interface."""

    def count_tokens(self, text: str) -> int:
        return len(text.split()) if text else 0


def _make_stream_metric(
    *,
    stage_id: int,
    role: str,
    ttft: float,
    tpot: float,
    out_tokens: int = 100,
    in_tokens: int = 4000,
    t0: float = 1000.0,
    routed_tier: Optional[str] = None,
) -> RequestLifecycleMetric:
    token_times = [t0 + ttft + i * tpot for i in range(out_tokens)]
    end_time = token_times[-1]
    labels = {"agent_role": role}
    if routed_tier:
        labels["routed_tier"] = routed_tier
    info = InferenceInfo(
        request_metrics=RequestMetrics(text=Text(input_tokens=in_tokens)),
        response_metrics=StreamedResponseMetrics(
            output_tokens=out_tokens,
            output_token_times=token_times,
        ),
        labels=labels,
    )
    return RequestLifecycleMetric(
        stage_id=stage_id,
        session_id=f"sess-{role}",
        request_session_id=f"sess-{role}::sa:sub0" if role == "subagent" else f"sess-{role}",
        scheduled_time=t0,
        start_time=t0,
        end_time=end_time,
        request_data="{}",
        response_data="{}",
        info=info,
        error=None,
    )


def test_synthetic_agentic_tags_root_vs_subagent_and_suffixes() -> None:
    cfg = SyntheticAgenticConfig(
        num_sessions=2,
        input_tokens_per_turn=Distribution(type="fixed", mean=64),
        output_tokens_per_turn=Distribution(type="fixed", mean=32),
        turns_per_session=Distribution(type="fixed", mean=1),
        tool_loop_depth=Distribution(type="fixed", mean=1),
        fanout_probability=1.0,
        sub_agents_per_spawn=Distribution(type="fixed", mean=3),
        max_depth=1,
        shared_system_prompt_len=64,
        separate_subagent_session_ids=True,
    )
    tok: Any = _WordTokenizer()
    graph = build_graph_for_session(cfg, GENERIC_THEME, tok, session_index=0)

    root_events = [e for e in graph.events.values() if (e.call.attributes or {}).get("agent_role") == "root"]
    sub_events = [e for e in graph.events.values() if (e.call.attributes or {}).get("agent_role") == "subagent"]

    assert len(root_events) >= 3
    assert len(sub_events) >= 3
    for ev in root_events:
        assert ev.call.session_id_suffix is None
        assert ev.call.attributes["agent_depth"] == 0
    for ev in sub_events:
        assert ev.call.session_id_suffix is not None
        assert ev.call.session_id_suffix.startswith("::sa:")
        assert ev.call.attributes["agent_depth"] >= 1


def test_materialize_request_stamps_agent_role_and_parent_session_id() -> None:
    cfg = SyntheticAgenticConfig(
        num_sessions=1,
        input_tokens_per_turn=Distribution(type="fixed", mean=64),
        output_tokens_per_turn=Distribution(type="fixed", mean=32),
        turns_per_session=Distribution(type="fixed", mean=1),
        tool_loop_depth=Distribution(type="fixed", mean=1),
        fanout_probability=1.0,
        sub_agents_per_spawn=Distribution(type="fixed", mean=2),
        max_depth=1,
        shared_system_prompt_len=64,
        separate_subagent_session_ids=True,
    )
    tok: Any = _WordTokenizer()
    api_cfg = APIConfig(
        type=APIType.Chat,
        streaming=True,
        session_id_header_key="X-Dynamo-Session-ID",
        parent_session_id_header_key="X-Dynamo-Parent-Session-ID",
    )
    data_cfg = DataConfig(type=DataGenType.SyntheticAgentic, synthetic_agentic=cfg)
    gen = SyntheticAgenticDataGenerator(api_cfg, data_cfg, tok)

    lazy_events = list(gen.get_session_events(0))
    assert len(lazy_events) > 0

    roles_seen: List[str] = []
    sub_parents: List[Optional[str]] = []
    root_parents: List[Optional[str]] = []
    for lazy in lazy_events:
        lazy.session_id = "run-session-0"
        mat = gen.load_lazy_data(lazy)
        role = mat.labels.get("agent_role")
        assert role in ("root", "subagent")
        roles_seen.append(role)
        if role == "subagent":
            assert mat.request_session_id is not None and "::sa:" in mat.request_session_id
            sub_parents.append(mat.parent_session_id)
        else:
            assert mat.request_session_id is None
            root_parents.append(mat.parent_session_id)

    assert "root" in roles_seen and "subagent" in roles_seen
    assert all(p == "run-session-0" for p in sub_parents)
    assert all(p is None for p in root_parents)


def test_per_label_goodput_and_non_pooled_reports() -> None:
    # Simulate Alpha #1 tier-routed run vs. Sham control:
    # - Root turns on D_fast: TTFT=0.8s, TPOT=3.2ms (312 tok/s/u) -> PASS strict root SLO (TTFT<=2.5s, TPOT<=4.5ms)
    # - Subagent turns on D_bulk: TTFT=1.5s, TPOT=9.0ms (111 tok/s/u) -> PASS relaxed subagent SLO (TTFT<=8s, TPOT<=12ms)
    #   (whereas a root turn accidentally placed on D_bulk at TPOT=9.0ms FAILS root SLO!)
    goodput_cfg = GoodputConfig(
        label_key="agent_role",
        per_label_constraints={
            "root": {"ttft": 2.5, "tpot": 0.0045},
            "subagent": {"ttft": 8.0, "tpot": 0.012},
        },
    )

    metrics = [
        _make_stream_metric(stage_id=0, role="root", ttft=0.8, tpot=0.0032, out_tokens=200, t0=1000.0, routed_tier="fast"),
        _make_stream_metric(stage_id=0, role="root", ttft=0.9, tpot=0.0035, out_tokens=200, t0=1000.1, routed_tier="fast"),
        _make_stream_metric(stage_id=0, role="subagent", ttft=1.5, tpot=0.0090, out_tokens=300, t0=1000.2, routed_tier="bulk"),
        _make_stream_metric(stage_id=0, role="subagent", ttft=1.8, tpot=0.0095, out_tokens=300, t0=1000.3, routed_tier="bulk"),
        # One root request leaked onto D_bulk -> MUST fail strict root TPOT SLO!
        _make_stream_metric(stage_id=0, role="root", ttft=1.0, tpot=0.0090, out_tokens=200, t0=1000.4, routed_tier="bulk"),
    ]

    summary = summarize_requests(metrics, percentiles=[50, 90], goodput_config=goodput_cfg)
    gm = summary.successes["goodput_metrics"]
    assert gm["total_requests"] == 5
    assert gm["good_requests"] == 4
    assert pytest.approx(gm["goodput_percentage"], rel=1e-4) == 80.0
    assert gm["output_token_goodput"] > 0

    collector = LocalRequestMetricCollector()
    for m in metrics:
        collector.record_metric(m)

    cfg = Config(
        report=ReportConfig(
            request_lifecycle=RequestLifecycleMetricsReportConfig(
                summary=True,
                per_stage=True,
                group_by_label="agent_role",
                percentiles=[50, 90],
            ),
            goodput=goodput_cfg,
            prometheus=None,
        )
    )
    rg = ReportGenerator(metrics_client=None, metrics_collector=collector, config=cfg)
    runtime_params = PerfRuntimeParameters(
        start_time=1000.0,
        duration=10.0,
        model_server_metrics=ModelServerMetrics(),
        stages={
            0: StageRuntimeInfo(
                stage_id=0,
                status=StageStatus.COMPLETED,
                rate=1.0,
                concurrency_level=5,
                start_time=1000.0,
                end_time=1010.0,
            )
        },
    )
    reports = asyncio.run(rg.generate_reports(cfg.report, runtime_params))
    by_name = {r.name: r.contents for r in reports}

    assert "label_agent_role_root_lifecycle_metrics" in by_name
    assert "label_agent_role_subagent_lifecycle_metrics" in by_name
    assert "label_agent_role_root_stage_0_lifecycle_metrics" in by_name
    assert "label_agent_role_subagent_stage_0_lifecycle_metrics" in by_name

    root_gm = by_name["label_agent_role_root_stage_0_lifecycle_metrics"]["successes"]["goodput_metrics"]
    sub_gm = by_name["label_agent_role_subagent_stage_0_lifecycle_metrics"]["successes"]["goodput_metrics"]
    assert root_gm["total_requests"] == 3 and root_gm["good_requests"] == 2
    assert sub_gm["total_requests"] == 2 and sub_gm["good_requests"] == 2
    assert pytest.approx(sub_gm["goodput_percentage"], rel=1e-4) == 100.0
    assert by_name["label_agent_role_root_stage_0_lifecycle_metrics"]["successes"]["routed_tier_counts"] == {
        "fast": 2,
        "bulk": 1,
    }
    assert by_name["label_agent_role_subagent_stage_0_lifecycle_metrics"]["successes"]["routed_tier_counts"] == {
        "bulk": 2,
    }


def test_tool_choice_mode_none_and_disable_output_substitution() -> None:
    cfg = SyntheticAgenticConfig(
        num_sessions=1,
        input_tokens_per_turn=Distribution(type="fixed", mean=64),
        output_tokens_per_turn=Distribution(type="fixed", mean=64),
        turns_per_session=Distribution(type="fixed", mean=1),
        tool_loop_depth=Distribution(type="fixed", mean=1),
        fanout_probability=1.0,
        sub_agents_per_spawn=Distribution(type="fixed", mean=2),
        max_depth=1,
        shared_system_prompt_len=64,
        tool_catalog_size_per_agent=Distribution(type="fixed", mean=4),
        separate_subagent_session_ids=True,
        tool_choice_mode="none",
        disable_output_substitution=True,
    )
    tok: Any = _WordTokenizer()
    api_cfg = APIConfig(type=APIType.Chat, streaming=True)
    gen = SyntheticAgenticDataGenerator(api_cfg, DataConfig(type=DataGenType.SyntheticAgentic, synthetic_agentic=cfg), tok)
    for lazy in gen.get_session_events(0):
        lazy.session_id = "sess-none-0"
        mat = gen.load_lazy_data(lazy)
        body = asyncio.run(mat.to_request_body("Qwen/Qwen3.5-397B-A17B-FP8", 64, ignore_eos=True, streaming=True))
        if body.get("tools"):
            assert body.get("tool_choice") == "none"
        assert body.get("ignore_eos") is True


@pytest.mark.asyncio
async def test_openai_client_sends_parent_session_header_and_captures_routed_tier() -> None:
    from unittest.mock import AsyncMock, MagicMock
    from inference_perf.client.modelserver.openai_client import openAIModelServerClientSession

    collector = LocalRequestMetricCollector()
    client = MagicMock()
    client.uri = "http://127.0.0.1:10080"
    client.model_name = "Qwen/Qwen3.5-397B-A17B-FP8"
    client.max_completion_tokens = 64
    client.ignore_eos = True
    client.api_key = None
    client.cert_path = None
    client.key_path = None
    client.max_tcp_connections = 16
    client.timeout = None
    client.request_retries = 0
    client.request_retry_backoff_sec = 0.5
    client.metrics_collector = collector
    client.otel.enabled = False
    client.api_config = APIConfig(
        type=APIType.Chat,
        streaming=False,
        session_id_header_key="X-Dynamo-Session-ID",
        parent_session_id_header_key="X-Dynamo-Parent-Session-ID",
    )

    session = openAIModelServerClientSession(client)
    session.session = MagicMock()

    sent_headers: list[dict[str, str]] = []

    def _make_post_ctx(tier_hdr: str):
        resp = MagicMock()
        resp.status = 200
        resp.headers = {"x-decode-tier": tier_hdr}
        resp.text = AsyncMock(return_value="{}")
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=resp)
        ctx.__aexit__ = AsyncMock(return_value=None)
        return ctx

    tiers = iter(["fast", "bulk"])

    def _fake_post(url: str, *, headers: dict[str, str], data: str):
        sent_headers.append(dict(headers))
        return _make_post_ctx(next(tiers))

    session.session.post.side_effect = _fake_post

    # 1. Root request: no parent_session_id -> header omitted; router returns fast
    root_data = MagicMock()
    root_data.session_id = "sess-42"
    root_data.request_session_id = None
    root_data.parent_session_id = None
    root_data.headers = None
    root_data.labels = {"agent_role": "root"}
    root_data.graph_event_id = None
    root_data.otel_context = None
    root_data.get_route.return_value = "/v1/chat/completions"
    root_data.to_request_body = AsyncMock(return_value={"model": client.model_name, "messages": []})
    root_data.process_response = AsyncMock(
        return_value=InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=100)))
    )
    await session.process_request(root_data, stage_id=0, scheduled_time=0.0)

    # 2. Subagent request: has ::sa: request_session_id + parent_session_id -> router returns bulk
    sub_data = MagicMock()
    sub_data.session_id = "sess-42"
    sub_data.request_session_id = "sess-42::sa:sub0"
    sub_data.parent_session_id = "sess-42"
    sub_data.headers = None
    sub_data.labels = {"agent_role": "subagent"}
    sub_data.graph_event_id = None
    sub_data.otel_context = None
    sub_data.get_route.return_value = "/v1/chat/completions"
    sub_data.to_request_body = AsyncMock(return_value={"model": client.model_name, "messages": []})
    sub_data.process_response = AsyncMock(
        return_value=InferenceInfo(request_metrics=RequestMetrics(text=Text(input_tokens=100)))
    )
    await session.process_request(sub_data, stage_id=0, scheduled_time=0.0)

    assert sent_headers[0]["X-Dynamo-Session-ID"] == "sess-42"
    assert "X-Dynamo-Parent-Session-ID" not in sent_headers[0]
    assert sent_headers[1]["X-Dynamo-Session-ID"] == "sess-42::sa:sub0"
    assert sent_headers[1]["X-Dynamo-Parent-Session-ID"] == "sess-42"

    recorded = collector.get_metrics()
    assert len(recorded) == 2
    assert recorded[0].info.labels == {"agent_role": "root", "routed_tier": "fast"}
    assert recorded[1].info.labels == {"agent_role": "subagent", "routed_tier": "bulk"}
