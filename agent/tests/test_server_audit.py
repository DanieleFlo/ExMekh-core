"""Unit tests for ds4-server macroscopic state-machine auditing."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from tests.server_audit import (
    AuditPolicy,
    DiagnosticsUnavailableError,
    HttpDiagnosticsClient,
    JsonlDiagnosticsReader,
    LogEntry,
    RequestTrace,
    ServerAuditSession,
    ServerSnapshot,
    diagnostics_endpoint_url,
    evaluate_trace,
)

SYS_HASH_A = "aaaaaaaaaaaaaaaa"
SYS_HASH_B = "bbbbbbbbbbbbbbbb"
IMG_HASH_1 = "1111111111111111"


def test_final_diagnostics_error_keeps_the_original_test_failure():
    class Client:
        def wait_idle_snapshot(self, **kwargs):
            return ServerSnapshot()

        def wait_idle(self, **kwargs):
            raise DiagnosticsUnavailableError("connection lost")

    session = ServerAuditSession(
        base_url=None, node_id="lost connection", active=True, client=Client()
    )
    session.begin()
    with pytest.raises(AssertionError, match="test failure"):
        with session.section("attempt"):
            raise AssertionError("test failure")
    failed = session.complete(test_failed=True)
    assert failed.failure_message is None
    assert "connection lost" in failed.summary_to_print
    assert "connection lost" in session.complete().failure_message


def _req(**overrides: Any) -> RequestTrace:
    base: dict[str, Any] = {
        "seq": 1,
        "slot_id": 0,
        "api": "responses",
        "endpoint": "/v1/responses",
        "agent_context_id": "ctx-main",
        "agentic_present": True,
        "has_tools": True,
        "system_prefix_hash": SYS_HASH_A,
        "system_prefix_tokens": 512,
        "cache_source": "none",
        "prompt_tokens": 600,
        "cached_tokens": 0,
        "prefill_tokens": 600,
        "prefill_ms": 900.0,
        "prefill_tps": 666.7,
        "completion_tokens": 40,
        "decode_ms": 1400.0,
        "decode_tps": 28.5,
        "total_ms": 2300.0,
        "finish_reason": "stop",
        "states": (
            "cache:none",
            "prefill",
            "frontier:vram",
            "decode",
            "response_published",
        ),
    }
    base.update(overrides)
    return RequestTrace(**base)


def test_diagnostics_endpoint_url_resolution() -> None:
    assert (
        diagnostics_endpoint_url("http://127.0.0.1:8080/v1")
        == "http://127.0.0.1:8080/v1/diagnostics"
    )
    assert (
        diagnostics_endpoint_url("http://127.0.0.1:8080")
        == "http://127.0.0.1:8080/v1/diagnostics"
    )
    assert (
        diagnostics_endpoint_url("http://127.0.0.1:8080/proxy/v1/")
        == "http://127.0.0.1:8080/proxy/v1/diagnostics"
    )


def test_dynamic_multi_turn_with_skill_and_auxiliary_title_passes() -> None:
    """Model dynamism (interleaved title call, variable lengths, skill open/return) passes cleanly."""
    start = ServerSnapshot(
        model="Qwen3.8-27B-UD-Q4_K_S",
        backend="cuda",
        kv_disk_enabled=True,
        qwen_session_cache=True,
        latest_req_seq=10,
        active_skill_frames=0,
    )
    end = ServerSnapshot(
        model="Qwen3.8-27B-UD-Q4_K_S",
        backend="cuda",
        kv_disk_enabled=True,
        qwen_session_cache=True,
        latest_req_seq=14,
        active_skill_frames=0,
        skill_checkpoint_live_bytes=0,
    )
    reqs = [
        # Turn 1: cold start establishes system frontier + opens a skill
        _req(
            seq=11,
            resident_system_captured=True,
            resident_system_capture_tokens=512,
            kv_store_count=1,
            kv_store_total_ms=320.0,
            kv_store_last_tokens=512,
            kv_store_last_reason="agent-system",
            finish_reason="tool_calls",
            tool_calls_count=1,
            skill_calls_count=1,
            skill_checkpoints_saved=1,
            skill_checkpoint_tokens=640,
            skill_checkpoint_bytes=200_000_000,
            skill_checkpoint_stage_ms=200.0,
            skill_checkpoint_write_ms=400.0,
            active_skill_frames=1,
            skill_checkpoint_live_bytes=200_000_000,
            post_canonicalize_attempted=True,
            post_canonicalize_succeeded=True,
            post_canonicalize_source="memory-request",
            post_canonicalize_replay_tokens=30,
            post_canonicalize_ms=120.0,
            states=(
                "cache:none",
                "prefill",
                "resident_system_capture",
                "kv_store:agent-system",
                "frontier:vram",
                "decode",
                "skill_checkpoint",
                "response_published",
                "post_canonicalize:memory-request",
            ),
        ),
        # Interleaved unrelated auxiliary call (title generation with different system prompt)
        _req(
            seq=12,
            agent_context_id="",
            agentic_present=False,
            has_tools=False,
            structured_output=True,
            system_prefix_hash=SYS_HASH_B,
            system_prefix_tokens=20,
            cache_source="none",
            live_kv_miss_logged=True,
            cache_miss_reason="token-mismatch",
            prompt_tokens=90,
            cached_tokens=0,
            prefill_tokens=90,
            active_skill_frames=1,
            skill_checkpoint_live_bytes=200_000_000,
        ),
        # Inside skill: returns to ctx-main, restores resident system frontier
        _req(
            seq=13,
            cache_source="memory-system",
            resident_system_restored=True,
            resident_system_restore_ms=150.0,
            prompt_tokens=900,
            cached_tokens=512,
            prefill_tokens=388,
            finish_reason="tool_calls",
            tool_calls_count=1,
            skill_calls_count=0,
            active_skill_frames=1,
            skill_checkpoint_live_bytes=200_000_000,
            states=(
                "resident_system_restore",
                "cache:memory-system",
                "prefill",
                "frontier:vram",
                "decode",
                "response_published",
            ),
        ),
        # Skill return restores exact skill checkpoint and deletes file
        _req(
            seq=14,
            agentic_operation="return",
            agentic_skill_call_id="call_skill_1",
            cache_source="agentic-return",
            prompt_tokens=720,
            cached_tokens=640,
            prefill_tokens=80,
            skill_return_performed=True,
            skill_return_restored_tokens=640,
            skill_return_discarded_tokens=260,
            skill_return_read_ms=200.0,
            skill_return_restore_ms=100.0,
            skill_return_deleted=True,
            active_skill_frames=0,
            skill_checkpoint_live_bytes=0,
            states=(
                "cache:agentic-return",
                "prefill",
                "skill_return",
                "frontier:vram",
                "decode",
                "response_published",
            ),
        ),
    ]
    logs = [
        LogEntry(
            seq=1,
            req_seq=12,
            level="warning",
            ts="1203 12:00:01",
            msg="ds4-server: live kv cache miss RESPPROTO live=640 prompt=90 common=3 reason=token-mismatch",
        )
    ]
    report = evaluate_trace(start, end, reqs, logs)
    assert report.violations == []
    assert report.anomalies == []
    assert not report.failed(strict_anomalies=True)


def test_catches_unnecessary_cold_prefill_on_same_context_and_shared_system() -> None:
    snap = ServerSnapshot(kv_disk_enabled=True, qwen_session_cache=True)
    reqs = [
        _req(
            seq=1,
            agent_context_id="ctx-1",
            resident_system_captured=True,
            resident_system_capture_tokens=512,
        ),
        # Bug: same context cold-prefills from 0
        _req(
            seq=2,
            agent_context_id="ctx-1",
            cache_source="none",
            cache_miss_reason="token-mismatch",
            prompt_tokens=800,
            cached_tokens=0,
            prefill_tokens=800,
        ),
        # Bug: second context with exact same system prefix cold-prefills from 0
        _req(
            seq=3,
            agent_context_id="ctx-subagent",
            cache_source="none",
            cache_miss_reason="token-mismatch",
            prompt_tokens=700,
            cached_tokens=0,
            prefill_tokens=700,
        ),
    ]
    report = evaluate_trace(snap, snap, reqs, [])
    codes = [(f.req_seq, f.code) for f in report.violations]
    assert (2, "UNNECESSARY_COLD_PREFILL") in codes
    assert (3, "SHARED_SYSTEM_COLD_PREFILL") in codes


@pytest.mark.parametrize(("disk_tokens", "shared_prefix_is_cached"), [(86, True), (81920, False)])
def test_disk_restore_establishes_shared_cache_only_at_system_boundary(
    disk_tokens: int, shared_prefix_is_cached: bool
) -> None:
    snapshot = ServerSnapshot(kv_disk_enabled=True, qwen_session_cache=True)
    restore = _req(
        seq=36,
        agent_context_id="",
        system_prefix_tokens=86,
        cache_source="disk-text",
        disk_cached_tokens=disk_tokens,
        cached_tokens=disk_tokens,
        prompt_tokens=88096,
        prefill_tokens=88096 - disk_tokens,
    )
    compacted = _req(
        seq=37,
        agent_context_id="",
        system_prefix_tokens=86,
        cached_tokens=0,
        prompt_tokens=157,
        prefill_tokens=157,
    )
    report = evaluate_trace(snapshot, snapshot, [restore, compacted], [])
    findings = [(f.req_seq, f.code) for f in report.violations]
    assert ((37, "SHARED_SYSTEM_COLD_PREFILL") in findings) is shared_prefix_is_cached


def test_catches_broken_state_transitions_and_checkpoint_bugs() -> None:
    start = ServerSnapshot(active_skill_frames=0)
    end = ServerSnapshot(active_skill_frames=1, skill_checkpoint_live_bytes=1234)
    reqs = [
        # Post-canonicalize ran BEFORE response_published + full replay fallback
        _req(
            seq=1,
            post_canonicalize_attempted=True,
            post_canonicalize_succeeded=True,
            post_canonicalize_source="full",
            post_canonicalize_replay_tokens=600,
            states=(
                "cache:none",
                "prefill",
                "decode",
                "post_canonicalize:full",
                "response_published",
            ),
        ),
        # Spurious skill checkpoint saved without emitting any skill call
        _req(
            seq=2,
            cache_source="responses-visible",
            cached_tokens=512,
            prefill_tokens=88,
            skill_calls_count=0,
            skill_checkpoints_saved=1,
            skill_checkpoint_tokens=600,
            skill_checkpoint_bytes=1234,
            active_skill_frames=1,
            skill_checkpoint_live_bytes=1234,
        ),
        # Skill return didn't restore via agentic-return
        _req(
            seq=3,
            agentic_operation="return",
            cache_source="memory-system",
            cached_tokens=512,
            prefill_tokens=88,
            skill_return_performed=False,
            active_skill_frames=1,
            skill_checkpoint_live_bytes=1234,
        ),
    ]
    report = evaluate_trace(start, end, reqs, [])
    codes = {f.code for f in report.violations}
    assert "STATE_ORDER_INVALID" in codes
    assert "POST_CANONICALIZE_FULL_REPLAY" in codes
    assert "SKILL_CHECKPOINT_SPURIOUS" in codes
    assert "SKILL_RETURN_MISMATCH" in codes


def test_catches_vision_reencode_on_identical_image_set() -> None:
    snap = ServerSnapshot()
    reqs = [
        _req(
            seq=1,
            multimodal=True,
            image_count=2,
            images_hash=IMG_HASH_1,
            vision_cache_hits=0,
            vision_cache_misses=2,
        ),
        _req(
            seq=2,
            multimodal=True,
            image_count=2,
            images_hash=IMG_HASH_1,
            vision_cache_hits=0,
            vision_cache_misses=2,
            cache_source="memory-token",
            cached_tokens=512,
            prefill_tokens=88,
        ),
    ]
    report = evaluate_trace(snap, snap, reqs, [])
    assert [f.code for f in report.violations] == ["VISION_CACHE_MISSED_REUSE"]


def test_detects_wasted_post_response_rebuild_as_anomaly() -> None:
    snap = ServerSnapshot(kv_disk_enabled=True)
    reqs = [
        _req(
            seq=1,
            finish_reason="tool_calls",
            tool_calls_count=1,
            post_canonicalize_attempted=True,
            post_canonicalize_succeeded=True,
            post_canonicalize_source="memory-request",
            post_canonicalize_replay_tokens=89,
            post_canonicalize_ms=3156.0,
            states=(
                "cache:none",
                "prefill",
                "frontier:vram",
                "decode",
                "response_published",
                "post_canonicalize:memory-request",
            ),
        ),
        _req(
            seq=2,
            agentic_operation="return",
            cache_source="agentic-return",
            prompt_tokens=600,
            cached_tokens=520,
            prefill_tokens=80,
            skill_return_performed=True,
            skill_return_restored_tokens=520,
            skill_return_deleted=True,
            states=(
                "cache:agentic-return",
                "prefill",
                "skill_return",
                "decode",
                "response_published",
            ),
        ),
    ]
    report = evaluate_trace(snap, snap, reqs, [])
    assert report.violations == []
    anomaly_codes = {f.code for f in report.anomalies}
    assert "WASTED_POST_RESPONSE_REBUILD" in anomaly_codes
    assert "SLOW_POST_RESPONSE_REBUILD" in anomaly_codes
    assert not report.failed(strict_anomalies=False)
    assert report.failed(strict_anomalies=True)


def test_server_subsystem_warning_fails_unless_explicitly_allowed() -> None:
    snap = ServerSnapshot()
    logs = [
        LogEntry(
            seq=1,
            req_seq=1,
            level="warning",
            ts="1203 12:00:00",
            msg="ds4-server: resident system frontier capture failed: out of host memory",
        )
    ]
    report = evaluate_trace(snap, snap, [], logs)
    assert [f.code for f in report.violations] == ["SERVER_SUBSYSTEM_WARNING"]

    policy = AuditPolicy(
        allow_warning_substrings=["resident system frontier capture failed"]
    )
    allowed_report = evaluate_trace(snap, snap, [], logs, policy)
    assert allowed_report.violations == []


def test_http_client_wait_idle_and_404_handling() -> None:
    polls = {"count": 0}

    class FakeDiagHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/missing"):
                self.send_response(404)
                self.end_headers()
                return
            polls["count"] += 1
            in_flight = 1 if polls["count"] == 1 else 0
            body = json.dumps(
                {
                    "server": {
                        "model": "test-model",
                        "backend": "cpu",
                        "in_flight_jobs": in_flight,
                        "latest_req_seq": 1,
                        "latest_log_seq": 0,
                    },
                    "requests": (
                        []
                        if in_flight
                        else [
                            {
                                "seq": 1,
                                "api": "responses",
                                "prompt_tokens": 100,
                                "cached_tokens": 0,
                                "prefill_tokens": 100,
                                "finish_reason": "stop",
                                "states": [
                                    "cache:none",
                                    "prefill",
                                    "decode",
                                    "response_published",
                                ],
                            }
                        ]
                    ),
                    "logs": [],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeDiagHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = HttpDiagnosticsClient(f"http://127.0.0.1:{port}/v1")
        snap, reqs, logs = client.wait_idle(
            since_req=0, timeout_seconds=5.0, poll_interval=0.01
        )
        assert polls["count"] == 2
        assert snap.in_flight_jobs == 0
        assert len(reqs) == 1 and reqs[0].seq == 1
        assert logs == []

        missing_client = HttpDiagnosticsClient(f"http://127.0.0.1:{port}/missing/v1")
        with pytest.raises(DiagnosticsUnavailableError):
            missing_client.fetch()
    finally:
        server.shutdown()
        server.server_close()


def test_jsonl_reader_reads_incremental_records(tmp_path: Path) -> None:
    jsonl = tmp_path / "diag.jsonl"
    reader = JsonlDiagnosticsReader(jsonl)
    assert reader.current_offset() == 0
    jsonl.write_text(
        json.dumps({"seq": 1, "prompt_tokens": 50}) + "\n", encoding="utf-8"
    )
    offset = reader.current_offset()
    with jsonl.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"seq": 2, "prompt_tokens": 80}) + "\n")
    traces = reader.read_since(offset)
    assert [t.seq for t in traces] == [2]


def test_mandatory_session_fails_when_diagnostics_unavailable_and_skips_cleanly() -> (
    None
):
    session = ServerAuditSession(
        base_url="http://127.0.0.1:1/v1",
        node_id="tests/test_example.py::test_live",
        active=True,
    )
    session.begin()
    assert session.setup_error is not None
    # Skipped live test should not fail in teardown.
    session.finish(test_skipped=True, test_failed=False)
    # Failed test should not have its primary failure masked by diagnostics error.
    session.finish(test_skipped=False, test_failed=True)
    # Non-skipped live test MUST fail when mandatory diagnostics are unreachable.
    with pytest.raises(pytest.fail.Exception, match="Mandatory live server audit"):
        session.finish(test_skipped=False, test_failed=False)


def test_catches_skill_return_token_count_mismatch_by_call_id() -> None:
    snap = ServerSnapshot(kv_disk_enabled=True)
    reqs = [
        _req(
            seq=1,
            finish_reason="tool_calls",
            tool_calls_count=1,
            skill_calls_count=1,
            skill_checkpoints_saved=1,
            skill_checkpoint_call_id="call_skill_xyz",
            skill_checkpoint_tokens=640,
            skill_checkpoint_bytes=50000,
            active_skill_frames=1,
            skill_checkpoint_live_bytes=50000,
            states=(
                "cache:none",
                "prefill",
                "decode",
                "skill_checkpoint",
                "response_published",
            ),
        ),
        _req(
            seq=2,
            agentic_operation="return",
            agentic_skill_call_id="call_skill_xyz",
            cache_source="agentic-return",
            prompt_tokens=600,
            cached_tokens=512,
            prefill_tokens=88,
            skill_return_performed=True,
            skill_return_restored_tokens=512,
            skill_return_deleted=True,
            active_skill_frames=0,
            skill_checkpoint_live_bytes=0,
            states=(
                "cache:agentic-return",
                "prefill",
                "skill_return",
                "decode",
                "response_published",
            ),
        ),
    ]
    report = evaluate_trace(snap, snap, reqs, [])
    assert [f.code for f in report.violations] == ["SKILL_RETURN_MISMATCH"]


def test_audit_session_section_and_snapshot_only_client(tmp_path: Path) -> None:
    class StubClient:
        def __init__(self) -> None:
            self.snapshot_calls = 0

        def wait_idle_snapshot(
            self, *, timeout_seconds: float = 10.0, poll_interval: float = 0.05
        ) -> ServerSnapshot:
            self.snapshot_calls += 1
            return ServerSnapshot(
                model="test-model",
                backend="cuda",
                kv_disk_enabled=True,
                latest_req_seq=self.snapshot_calls,
                latest_log_seq=0,
                active_skill_frames=0,
            )

        def wait_idle(
            self,
            *,
            since_req: int = 0,
            since_log: int = 0,
            timeout_seconds: float = 15.0,
            poll_interval: float = 0.05,
        ) -> tuple[ServerSnapshot, list[RequestTrace], list[LogEntry]]:
            end = ServerSnapshot(
                model="test-model",
                backend="cuda",
                kv_disk_enabled=True,
                latest_req_seq=since_req + 2,
                latest_log_seq=0,
                active_skill_frames=0,
            )
            reqs = [
                _req(seq=since_req + 1, cached_tokens=0, prefill_tokens=600),
                _req(
                    seq=since_req + 2,
                    cache_source="responses-visible",
                    cached_tokens=512,
                    prefill_tokens=88,
                ),
            ]
            return end, reqs, []

    client = StubClient()
    session = ServerAuditSession(
        base_url="http://127.0.0.1:8080/v1",
        node_id="tests/test_example.py::test_section",
        active=True,
        artifact_dir=tmp_path,
        client=client,
    )
    session.begin()
    assert client.snapshot_calls == 1
    with session.section("two-turns") as sec:
        pass
    assert client.snapshot_calls == 2
    assert len(sec.requests) == 2
    sec.assert_no_cold_prefill_after_first()
    sec.assert_clean_skill_lifecycle()

    recorded: dict[str, Any] = {}
    session.finish(
        test_skipped=False,
        test_failed=False,
        record_property=lambda k, v: recorded.__setitem__(k, v),
    )
    assert recorded["server_audit_requests"] == 2
    assert recorded["server_audit_violations"] == 0
    assert (tmp_path / "tests_test_example.py_test_section.json").exists()


def test_audit_policy_from_env_and_encapsulated_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DS4_SERVER_AUDIT_STRICT", "1")
    monkeypatch.setenv("DS4_SERVER_AUDIT_SLOW_REBUILD_MS", "900")
    policy = AuditPolicy.from_env()
    assert policy.strict_anomalies is True
    assert policy.slow_rebuild_ms == 900.0
    policy.allow_warning("synthetic error")
    policy.allow_cold_prefill("ctx-temp")
    assert policy.is_warning_allowed("server: SYNTHETIC ERROR occurred")
    assert policy.is_cold_prefill_allowed("ctx-temp")
    assert not policy.is_cold_prefill_allowed("ctx-other")
