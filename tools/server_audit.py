"""Server diagnostics client and macroscopic state-machine auditor for ds4-server.

Collects structured per-request telemetry and server logs via GET /v1/diagnostics
(or a --diagnostics-jsonl file) and evaluates model-agnostic state-transition
invariants rather than brittle prompt/output text checks.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

# Known server warning fragments representing genuine subsystem failures rather
# than normal cross-test cache misses or model-dynamic DSML recovery.
_SUBSYSTEM_FAILURE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("failed to delete skill checkpoint", "checkpoint_delete_failed"),
    ("failed to discard prefill-failed", "kv_discard_failed"),
    ("resident request frontier restore failed", "request_frontier_restore_failed"),
    ("resident system frontier restore failed", "system_frontier_restore_failed"),
    ("resident system frontier capture failed", "system_frontier_capture_failed"),
    ("response frontier capture failed", "response_frontier_capture_failed"),
    ("checkpoint canonicalization failed", "post_canonicalize_failed"),
    ("missing reasoning state", "missing_reasoning_state"),
    ("failed to open diagnostics jsonl", "diagnostics_jsonl_failed"),
)

_EXPECTED_BENIGN_WARNINGS: tuple[str, ...] = (
    "live kv cache miss",
    "multimodal tool checkpoint canonicalization skipped",
    "recovered a complete tool",
    "ignored orphan tool",
    "incomplete",
    "repaired unterminated tool",
    "unterminated tool call",
    "invalid tool call",
)

_ZERO_HASH = "0000000000000000"


def diagnostics_endpoint_url(base_url: str) -> str:
    """Resolve GET /v1/diagnostics from either http://host:port or .../v1."""
    trimmed = base_url.strip().rstrip("/")
    parsed = urlsplit(trimmed)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"Invalid server base URL for diagnostics: {base_url!r}")
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        diag_path = f"{path}/diagnostics"
    elif path:
        diag_path = f"{path}/v1/diagnostics"
    else:
        diag_path = "/v1/diagnostics"
    return f"{parsed.scheme}://{parsed.netloc}{diag_path}"


def _safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")[:120] or "live-test"


@dataclass(frozen=True, slots=True)
class ServerSnapshot:
    model: str = ""
    backend: str = ""
    ctx_size: int = 0
    slot_count: int = 0
    kv_disk_enabled: bool = False
    qwen_session_cache: bool = False
    in_flight_jobs: int = 0
    latest_req_seq: int = 0
    latest_log_seq: int = 0
    req_ring_dropped: int = 0
    log_ring_dropped: int = 0
    skill_checkpoint_count: int = 0
    skill_return_count: int = 0
    skill_checkpoint_live_bytes: int = 0
    skill_checkpoint_peak_bytes: int = 0
    agent_context_checkpoint_count: int = 0
    agent_context_restore_count: int = 0
    active_skill_frames: int = 0
    active_agent_contexts: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ServerSnapshot:
        return cls(
            model=str(data.get("model", "")),
            backend=str(data.get("backend", "")),
            ctx_size=int(data.get("ctx_size", 0)),
            slot_count=int(data.get("slot_count", 0)),
            kv_disk_enabled=bool(data.get("kv_disk_enabled", False)),
            qwen_session_cache=bool(data.get("qwen_session_cache", False)),
            in_flight_jobs=int(data.get("in_flight_jobs", 0)),
            latest_req_seq=int(data.get("latest_req_seq", 0)),
            latest_log_seq=int(data.get("latest_log_seq", 0)),
            req_ring_dropped=int(data.get("req_ring_dropped", 0)),
            log_ring_dropped=int(data.get("log_ring_dropped", 0)),
            skill_checkpoint_count=int(data.get("skill_checkpoint_count", 0)),
            skill_return_count=int(data.get("skill_return_count", 0)),
            skill_checkpoint_live_bytes=int(
                data.get("skill_checkpoint_live_bytes", 0)
            ),
            skill_checkpoint_peak_bytes=int(
                data.get("skill_checkpoint_peak_bytes", 0)
            ),
            agent_context_checkpoint_count=int(
                data.get("agent_context_checkpoint_count", 0)
            ),
            agent_context_restore_count=int(
                data.get("agent_context_restore_count", 0)
            ),
            active_skill_frames=int(data.get("active_skill_frames", 0)),
            active_agent_contexts=int(data.get("active_agent_contexts", 0)),
        )

    def dropped_requests_since(self, earlier: ServerSnapshot) -> int:
        return max(0, self.req_ring_dropped - earlier.req_ring_dropped)

    def skill_frames_grew_since(self, earlier: ServerSnapshot) -> bool:
        return self.active_skill_frames > earlier.active_skill_frames

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "backend": self.backend,
            "ctx_size": self.ctx_size,
            "latest_req_seq": self.latest_req_seq,
            "active_skill_frames": self.active_skill_frames,
            "skill_checkpoint_live_bytes": self.skill_checkpoint_live_bytes,
        }


@dataclass(frozen=True, slots=True)
class RequestTrace:
    seq: int
    slot_id: int = 0
    started_at: float = 0.0
    finished_at: float = 0.0
    api: str = ""
    endpoint: str = ""
    agent_context_id: str = ""
    agentic_operation: str = ""
    agentic_skill_call_id: str = ""
    agentic_present: bool = False
    has_tools: bool = False
    stream: bool = False
    multimodal: bool = False
    structured_output: bool = False
    thinking_enabled: bool = False
    interactive_resumed: bool = False
    system_prefix_hash: str = _ZERO_HASH
    system_prefix_tokens: int = 0
    cache_source: str = "none"
    cache_miss_reason: str = ""
    live_pos_before: int = 0
    live_common_prefix: int = 0
    live_vision_match: bool = True
    live_kv_miss_logged: bool = False
    prompt_tokens: int = 0
    cached_tokens: int = 0
    prefill_tokens: int = 0
    disk_cached_tokens: int = 0
    disk_load_ms: float = 0.0
    resident_system_restored: bool = False
    resident_system_restore_ms: float = 0.0
    resident_system_captured: bool = False
    resident_system_capture_ms: float = 0.0
    resident_system_capture_tokens: int = 0
    kv_store_count: int = 0
    kv_store_total_ms: float = 0.0
    kv_store_last_tokens: int = 0
    kv_store_last_reason: str = ""
    image_count: int = 0
    images_hash: str = _ZERO_HASH
    vision_cache_hits: int = 0
    vision_cache_misses: int = 0
    vision_encode_ms: float = 0.0
    prefill_ms: float = 0.0
    prefill_tps: float = 0.0
    frontier_captured: bool = False
    frontier_capture_ms: float = 0.0
    frontier_capture_tokens: int = 0
    frontier_capture_location: str = ""
    completion_tokens: int = 0
    decode_ms: float = 0.0
    decode_tps: float = 0.0
    total_ms: float = 0.0
    finish_reason: str = ""
    error: str = ""
    cancelled: bool = False
    dsml_recovery_attempted: bool = False
    tool_calls_count: int = 0
    skill_calls_count: int = 0
    skill_checkpoints_saved: int = 0
    skill_checkpoint_call_id: str = ""
    skill_checkpoint_tokens: int = 0
    skill_checkpoint_bytes: int = 0
    skill_checkpoint_stage_ms: float = 0.0
    skill_checkpoint_write_ms: float = 0.0
    skill_return_performed: bool = False
    skill_return_restored_tokens: int = 0
    skill_return_discarded_tokens: int = 0
    skill_return_read_ms: float = 0.0
    skill_return_restore_ms: float = 0.0
    skill_return_deleted: bool = False
    agent_context_saved: bool = False
    agent_context_saved_tokens: int = 0
    agent_context_save_ms: float = 0.0
    agent_context_restored: bool = False
    agent_context_restored_tokens: int = 0
    agent_context_restore_ms: float = 0.0
    agent_context_deleted: bool = False
    post_canonicalize_attempted: bool = False
    post_canonicalize_succeeded: bool = False
    post_canonicalize_source: str = ""
    post_canonicalize_cached_tokens: int = 0
    post_canonicalize_replay_tokens: int = 0
    post_canonicalize_target_tokens: int = 0
    post_canonicalize_ms: float = 0.0
    live_pos_after: int = 0
    skill_checkpoint_live_bytes: int = 0
    skill_checkpoint_peak_bytes: int = 0
    active_skill_frames: int = 0
    active_agent_contexts: int = 0
    warnings_count: int = 0
    errors_count: int = 0
    states: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RequestTrace:
        raw_states = data.get("states") or []
        return cls(
            seq=int(data.get("seq", 0)),
            slot_id=int(data.get("slot_id", 0)),
            started_at=float(data.get("started_at", 0.0)),
            finished_at=float(data.get("finished_at", 0.0)),
            api=str(data.get("api", "")),
            endpoint=str(data.get("endpoint", "")),
            agent_context_id=str(data.get("agent_context_id", "")),
            agentic_operation=str(data.get("agentic_operation", "")),
            agentic_skill_call_id=str(data.get("agentic_skill_call_id", "")),
            agentic_present=bool(data.get("agentic_present", False)),
            has_tools=bool(data.get("has_tools", False)),
            stream=bool(data.get("stream", False)),
            multimodal=bool(data.get("multimodal", False)),
            structured_output=bool(data.get("structured_output", False)),
            thinking_enabled=bool(data.get("thinking_enabled", False)),
            interactive_resumed=bool(data.get("interactive_resumed", False)),
            system_prefix_hash=str(data.get("system_prefix_hash", _ZERO_HASH)),
            system_prefix_tokens=int(data.get("system_prefix_tokens", 0)),
            cache_source=str(data.get("cache_source", "none")),
            cache_miss_reason=str(data.get("cache_miss_reason", "")),
            live_pos_before=int(data.get("live_pos_before", 0)),
            live_common_prefix=int(data.get("live_common_prefix", 0)),
            live_vision_match=bool(data.get("live_vision_match", True)),
            live_kv_miss_logged=bool(data.get("live_kv_miss_logged", False)),
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            cached_tokens=int(data.get("cached_tokens", 0)),
            prefill_tokens=int(data.get("prefill_tokens", 0)),
            disk_cached_tokens=int(data.get("disk_cached_tokens", 0)),
            disk_load_ms=float(data.get("disk_load_ms", 0.0)),
            resident_system_restored=bool(
                data.get("resident_system_restored", False)
            ),
            resident_system_restore_ms=float(
                data.get("resident_system_restore_ms", 0.0)
            ),
            resident_system_captured=bool(
                data.get("resident_system_captured", False)
            ),
            resident_system_capture_ms=float(
                data.get("resident_system_capture_ms", 0.0)
            ),
            resident_system_capture_tokens=int(
                data.get("resident_system_capture_tokens", 0)
            ),
            kv_store_count=int(data.get("kv_store_count", 0)),
            kv_store_total_ms=float(data.get("kv_store_total_ms", 0.0)),
            kv_store_last_tokens=int(data.get("kv_store_last_tokens", 0)),
            kv_store_last_reason=str(data.get("kv_store_last_reason", "")),
            image_count=int(data.get("image_count", 0)),
            images_hash=str(data.get("images_hash", _ZERO_HASH)),
            vision_cache_hits=int(data.get("vision_cache_hits", 0)),
            vision_cache_misses=int(data.get("vision_cache_misses", 0)),
            vision_encode_ms=float(data.get("vision_encode_ms", 0.0)),
            prefill_ms=float(data.get("prefill_ms", 0.0)),
            prefill_tps=float(data.get("prefill_tps", 0.0)),
            frontier_captured=bool(data.get("frontier_captured", False)),
            frontier_capture_ms=float(data.get("frontier_capture_ms", 0.0)),
            frontier_capture_tokens=int(data.get("frontier_capture_tokens", 0)),
            frontier_capture_location=str(
                data.get("frontier_capture_location", "")
            ),
            completion_tokens=int(data.get("completion_tokens", 0)),
            decode_ms=float(data.get("decode_ms", 0.0)),
            decode_tps=float(data.get("decode_tps", 0.0)),
            total_ms=float(data.get("total_ms", 0.0)),
            finish_reason=str(data.get("finish_reason", "")),
            error=str(data.get("error", "")),
            cancelled=bool(data.get("cancelled", False)),
            dsml_recovery_attempted=bool(
                data.get("dsml_recovery_attempted", False)
            ),
            tool_calls_count=int(data.get("tool_calls_count", 0)),
            skill_calls_count=int(data.get("skill_calls_count", 0)),
            skill_checkpoints_saved=int(data.get("skill_checkpoints_saved", 0)),
            skill_checkpoint_call_id=str(
                data.get("skill_checkpoint_call_id", "")
            ),
            skill_checkpoint_tokens=int(data.get("skill_checkpoint_tokens", 0)),
            skill_checkpoint_bytes=int(data.get("skill_checkpoint_bytes", 0)),
            skill_checkpoint_stage_ms=float(
                data.get("skill_checkpoint_stage_ms", 0.0)
            ),
            skill_checkpoint_write_ms=float(
                data.get("skill_checkpoint_write_ms", 0.0)
            ),
            skill_return_performed=bool(
                data.get("skill_return_performed", False)
            ),
            skill_return_restored_tokens=int(
                data.get("skill_return_restored_tokens", 0)
            ),
            skill_return_discarded_tokens=int(
                data.get("skill_return_discarded_tokens", 0)
            ),
            skill_return_read_ms=float(data.get("skill_return_read_ms", 0.0)),
            skill_return_restore_ms=float(
                data.get("skill_return_restore_ms", 0.0)
            ),
            skill_return_deleted=bool(data.get("skill_return_deleted", False)),
            agent_context_saved=bool(data.get("agent_context_saved", False)),
            agent_context_saved_tokens=int(
                data.get("agent_context_saved_tokens", 0)
            ),
            agent_context_save_ms=float(data.get("agent_context_save_ms", 0.0)),
            agent_context_restored=bool(
                data.get("agent_context_restored", False)
            ),
            agent_context_restored_tokens=int(
                data.get("agent_context_restored_tokens", 0)
            ),
            agent_context_restore_ms=float(
                data.get("agent_context_restore_ms", 0.0)
            ),
            agent_context_deleted=bool(data.get("agent_context_deleted", False)),
            post_canonicalize_attempted=bool(
                data.get("post_canonicalize_attempted", False)
            ),
            post_canonicalize_succeeded=bool(
                data.get("post_canonicalize_succeeded", False)
            ),
            post_canonicalize_source=str(
                data.get("post_canonicalize_source", "")
            ),
            post_canonicalize_cached_tokens=int(
                data.get("post_canonicalize_cached_tokens", 0)
            ),
            post_canonicalize_replay_tokens=int(
                data.get("post_canonicalize_replay_tokens", 0)
            ),
            post_canonicalize_target_tokens=int(
                data.get("post_canonicalize_target_tokens", 0)
            ),
            post_canonicalize_ms=float(data.get("post_canonicalize_ms", 0.0)),
            live_pos_after=int(data.get("live_pos_after", 0)),
            skill_checkpoint_live_bytes=int(
                data.get("skill_checkpoint_live_bytes", 0)
            ),
            skill_checkpoint_peak_bytes=int(
                data.get("skill_checkpoint_peak_bytes", 0)
            ),
            active_skill_frames=int(data.get("active_skill_frames", 0)),
            active_agent_contexts=int(data.get("active_agent_contexts", 0)),
            warnings_count=int(data.get("warnings_count", 0)),
            errors_count=int(data.get("errors_count", 0)),
            states=tuple(str(item) for item in raw_states),
        )

    @property
    def completed_normally(self) -> bool:
        return not self.cancelled and self.finish_reason not in ("", "error", "cancelled")

    def has_consistent_token_accounting(self) -> bool:
        return (
            self.prompt_tokens > 0
            and self.cached_tokens >= 0
            and self.prefill_tokens >= 0
            and self.cached_tokens + self.prefill_tokens == self.prompt_tokens
        )

    def has_consistent_skill_accounting(self) -> bool:
        if self.active_skill_frames == 0:
            return self.skill_checkpoint_live_bytes == 0
        return self.skill_checkpoint_live_bytes > 0

    def has_trackable_system_prefix(self, min_tokens: int) -> bool:
        return (
            not self.multimodal
            and self.system_prefix_tokens >= min_tokens
            and self.system_prefix_hash != _ZERO_HASH
        )

    def established_persistent_system_cache(self, min_tokens: int) -> bool:
        return self.has_trackable_system_prefix(min_tokens) and (
            self.resident_system_captured
            or self.kv_store_last_reason == "agent-system"
            # A conversation checkpoint may include the whole system prompt,
            # but its recurrent state cannot restore the earlier boundary.
            or self.disk_cached_tokens == self.system_prefix_tokens
            or self.resident_system_restored
        )

    def has_trackable_images(self) -> bool:
        return (
            self.multimodal
            and self.image_count > 0
            and self.images_hash != _ZERO_HASH
        )

    def skill_save_io_ms(self) -> float:
        return self.skill_checkpoint_stage_ms + self.skill_checkpoint_write_ms

    def skill_return_io_ms(self) -> float:
        return self.skill_return_read_ms + self.skill_return_restore_ms

    def first_state_index(self, prefix: str) -> int | None:
        for idx, state in enumerate(self.states):
            if state == prefix or state.startswith(prefix + ":"):
                return idx
        return None

    def last_state_index(self, prefix: str) -> int | None:
        found: int | None = None
        for idx, state in enumerate(self.states):
            if state == prefix or state.startswith(prefix + ":"):
                found = idx
        return found

    def discarded_previous_rebuild_reason(self) -> str | None:
        if self.skill_return_performed:
            return "skill_return"
        if self.agent_context_restored:
            return "agent_context_restore"
        return None

    def format_timeline_line(self, index: int) -> str:
        parts = [
            f"#{index} seq={self.seq} {self.api}",
            f"ctx={self.cached_tokens}..{self.prompt_tokens}(+{self.prefill_tokens})",
            f"cache={self.cache_source}",
            f"prefill={self.prefill_ms:.0f}ms({self.prefill_tps:.0f}t/s)",
            f"gen={self.completion_tokens}({self.decode_tps:.1f}t/s)",
            f"finish={self.finish_reason or 'none'}",
        ]
        if self.agent_context_id:
            parts.append(f"ctx_id={self.agent_context_id[:24]}")
        if self.agentic_operation:
            parts.append(f"op={self.agentic_operation}")
        if self.interactive_resumed:
            parts.append("interactive=resume")
        if self.kv_store_count:
            parts.append(
                f"kv_save={self.kv_store_count}({self.kv_store_total_ms:.0f}ms:{self.kv_store_last_reason})"
            )
        if self.resident_system_captured:
            parts.append(
                f"sys_cap={self.resident_system_capture_tokens}({self.resident_system_capture_ms:.0f}ms)"
            )
        if self.resident_system_restored:
            parts.append(f"sys_rest={self.resident_system_restore_ms:.0f}ms")
        if self.skill_checkpoints_saved:
            parts.append(
                f"skill_cp={self.skill_checkpoints_saved}({self.skill_checkpoint_tokens}t,{self.skill_save_io_ms():.0f}ms)"
            )
        if self.skill_return_performed:
            parts.append(
                f"skill_ret={self.skill_return_restored_tokens}t(del={self.skill_return_deleted},{self.skill_return_io_ms():.0f}ms)"
            )
        if self.agent_context_saved:
            parts.append(f"ctx_save={self.agent_context_save_ms:.0f}ms")
        if self.agent_context_restored:
            parts.append(f"ctx_rest={self.agent_context_restore_ms:.0f}ms")
        if self.post_canonicalize_attempted:
            parts.append(
                f"rebuild={self.post_canonicalize_source}({self.post_canonicalize_replay_tokens}t,{self.post_canonicalize_ms:.0f}ms)"
            )
        if self.image_count:
            parts.append(
                f"vision={self.vision_cache_hits}h/{self.vision_cache_misses}m({self.vision_encode_ms:.0f}ms)"
            )
        if self.states:
            parts.append(f"states=[{' -> '.join(self.states)}]")
        return "  " + " | ".join(parts)


@dataclass(frozen=True, slots=True)
class LogEntry:
    seq: int
    req_seq: int
    level: str
    ts: str
    msg: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LogEntry:
        return cls(
            seq=int(data.get("seq", 0)),
            req_seq=int(data.get("req_seq", 0)),
            level=str(data.get("level", "default")),
            ts=str(data.get("ts", "")),
            msg=str(data.get("msg", "")),
        )

    def classify_subsystem_failure(self) -> str | None:
        lower = self.msg.lower()
        for pattern, detail_code in _SUBSYSTEM_FAILURE_PATTERNS:
            if pattern in lower:
                return detail_code
        return None

    def is_expected_benign_warning(self) -> bool:
        lower = self.msg.lower()
        return any(benign in lower for benign in _EXPECTED_BENIGN_WARNINGS)


@dataclass(frozen=True, slots=True)
class AuditFinding:
    severity: str  # "violation" or "anomaly"
    code: str
    message: str
    req_seq: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "req_seq": self.req_seq,
            "message": self.message,
            "details": self.details,
        }


@dataclass(slots=True)
class AuditPolicy:
    """Model-agnostic thresholds and explicit opt-outs for negative tests."""

    allow_warning_substrings: list[str] = field(default_factory=list)
    allow_unclosed_skills: bool = False
    allow_cold_prefill_contexts: set[str] = field(default_factory=set)
    allow_full_post_rebuild: bool = False
    allow_vision_reencode: bool = False
    strict_anomalies: bool = False
    min_system_prefix_tokens: int = 64
    wasted_rebuild_ms: float = 250.0
    slow_rebuild_ms: float = 2000.0
    slow_checkpoint_io_ms: float = 5000.0
    slow_kv_store_ms: float = 3000.0
    min_large_prefill_tokens: int = 512
    min_large_prefill_tps: float = 15.0

    @classmethod
    def from_env(cls, *, strict_anomalies: bool = False) -> AuditPolicy:
        def _env_float(name: str, default: float) -> float:
            raw = os.getenv(name, "").strip()
            if not raw:
                return default
            try:
                return float(raw)
            except ValueError:
                return default

        strict_env = os.getenv("DS4_SERVER_AUDIT_STRICT", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        return cls(
            strict_anomalies=strict_anomalies or strict_env,
            wasted_rebuild_ms=_env_float("DS4_SERVER_AUDIT_WASTED_REBUILD_MS", 250.0),
            slow_rebuild_ms=_env_float("DS4_SERVER_AUDIT_SLOW_REBUILD_MS", 2000.0),
            slow_checkpoint_io_ms=_env_float(
                "DS4_SERVER_AUDIT_SLOW_CHECKPOINT_IO_MS", 5000.0
            ),
            slow_kv_store_ms=_env_float("DS4_SERVER_AUDIT_SLOW_KV_STORE_MS", 3000.0),
            min_large_prefill_tps=_env_float(
                "DS4_SERVER_AUDIT_MIN_PREFILL_TPS", 15.0
            ),
        )

    def allow_warning(self, substring: str) -> None:
        self.allow_warning_substrings.append(substring)

    def permit_unclosed_skills(self) -> None:
        self.allow_unclosed_skills = True

    def allow_cold_prefill(self, agent_context_id: str) -> None:
        self.allow_cold_prefill_contexts.add(agent_context_id)

    def is_warning_allowed(self, message: str) -> bool:
        lower = message.lower()
        return any(pattern.lower() in lower for pattern in self.allow_warning_substrings)

    def is_cold_prefill_allowed(self, agent_context_id: str) -> bool:
        return bool(agent_context_id) and agent_context_id in self.allow_cold_prefill_contexts

    def should_fail(self, report: AuditReport) -> bool:
        return report.failed(strict_anomalies=self.strict_anomalies)


@dataclass(slots=True)
class AuditReport:
    start_snapshot: ServerSnapshot
    end_snapshot: ServerSnapshot
    requests: list[RequestTrace]
    logs: list[LogEntry]
    findings: list[AuditFinding]

    @property
    def violations(self) -> list[AuditFinding]:
        return [item for item in self.findings if item.severity == "violation"]

    @property
    def anomalies(self) -> list[AuditFinding]:
        return [item for item in self.findings if item.severity == "anomaly"]

    def anomaly_codes(self) -> tuple[str, ...]:
        return tuple(sorted({item.code for item in self.anomalies}))

    def failed(self, *, strict_anomalies: bool = False) -> bool:
        if self.violations:
            return True
        return strict_anomalies and bool(self.anomalies)

    def cold_prefills_after_first(self) -> list[RequestTrace]:
        completed = [
            req for req in self.requests if req.completed_normally and not req.multimodal
        ]
        if len(completed) < 2:
            return []
        return [req for req in completed[1:] if req.cached_tokens == 0]

    def skill_lifecycle_error(self) -> str | None:
        opened = sum(req.skill_checkpoints_saved for req in self.requests)
        returned = sum(1 for req in self.requests if req.skill_return_performed)
        if returned < opened:
            return f"Opened {opened} skill checkpoint(s) but only returned {returned}"
        if self.end_snapshot.skill_frames_grew_since(self.start_snapshot):
            return (
                f"Active skill frames leaked "
                f"({self.start_snapshot.active_skill_frames} -> "
                f"{self.end_snapshot.active_skill_frames})"
            )
        return None

    def format_timeline(self) -> str:
        if not self.requests:
            return "  (no server inference requests recorded)"
        return "\n".join(
            req.format_timeline_line(idx)
            for idx, req in enumerate(self.requests, start=1)
        )

    def format_summary(self, *, label: str = "server audit") -> str:
        model = self.end_snapshot.model or self.start_snapshot.model
        backend = self.end_snapshot.backend or self.start_snapshot.backend
        header = (
            f"[{label}] requests={len(self.requests)} "
            f"violations={len(self.violations)} anomalies={len(self.anomalies)} "
            f"model={model} backend={backend} "
            f"active_skills={self.end_snapshot.active_skill_frames} "
            f"skill_live_bytes={self.end_snapshot.skill_checkpoint_live_bytes}"
        )
        chunks = [header]
        if self.violations:
            chunks.append("Violations:")
            for item in self.violations:
                prefix = f"req={item.req_seq} " if item.req_seq is not None else ""
                chunks.append(f"  - [{item.code}] {prefix}{item.message}")
        if self.anomalies:
            chunks.append("Performance/Behavior Anomalies:")
            for item in self.anomalies:
                prefix = f"req={item.req_seq} " if item.req_seq is not None else ""
                chunks.append(f"  - [{item.code}] {prefix}{item.message}")
        chunks.append("Server Timeline:")
        chunks.append(self.format_timeline())
        return "\n".join(chunks)

    def to_dict(self, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "server_start": self.start_snapshot.to_summary_dict(),
            "server_end": self.end_snapshot.to_summary_dict(),
            "request_count": len(self.requests),
            "log_count": len(self.logs),
            "violation_count": len(self.violations),
            "anomaly_count": len(self.anomalies),
            "findings": [item.to_dict() for item in self.findings],
            "timeline": self.format_timeline().splitlines(),
        }
        if extra:
            payload.update(extra)
        return payload

    def write_json(self, path: Path, *, extra: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(extra=extra), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


class DiagnosticsUnavailableError(RuntimeError):
    """Raised when mandatory live server diagnostics cannot be reached."""


class DiagnosticsClient(Protocol):
    def wait_idle_snapshot(
        self, *, timeout_seconds: float = 10.0, poll_interval: float = 0.05
    ) -> ServerSnapshot: ...

    def wait_idle(
        self,
        *,
        since_req: int = 0,
        since_log: int = 0,
        timeout_seconds: float = 15.0,
        poll_interval: float = 0.05,
    ) -> tuple[ServerSnapshot, list[RequestTrace], list[LogEntry]]: ...


class HttpDiagnosticsClient:
    """Polls GET /v1/diagnostics from a running ds4-server or managed Core."""

    def __init__(self, base_url: str, *, timeout: float = 10.0) -> None:
        self.base_url = base_url
        self.url = diagnostics_endpoint_url(base_url)
        self.timeout = timeout

    def fetch(
        self,
        *,
        since_req: int = 0,
        since_log: int = 0,
        include_logs: bool = True,
        snapshot_only: bool = False,
    ) -> tuple[ServerSnapshot, list[RequestTrace], list[LogEntry]]:
        params: dict[str, Any] = {
            "since_req": since_req,
            "since_log": since_log,
            "include_logs": "1" if include_logs else "0",
        }
        if snapshot_only:
            params["snapshot_only"] = "1"
        req = Request(f"{self.url}?{urlencode(params)}", method="GET")
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                if resp.status != 200:
                    raise DiagnosticsUnavailableError(
                        f"GET {self.url} returned HTTP {resp.status}"
                    )
                payload = json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            raise DiagnosticsUnavailableError(
                f"GET {self.url} returned HTTP {exc.code}; rebuild/restart ds4-server with diagnostics enabled"
            ) from exc
        except (URLError, OSError, ValueError) as exc:
            raise DiagnosticsUnavailableError(
                f"Could not read server diagnostics from {self.url}: {exc}"
            ) from exc
        if not isinstance(payload, dict) or "server" not in payload:
            raise DiagnosticsUnavailableError(
                f"Unexpected diagnostics payload from {self.url}"
            )
        snap = ServerSnapshot.from_dict(payload["server"])
        reqs = [
            RequestTrace.from_dict(item)
            for item in payload.get("requests", [])
            if isinstance(item, dict)
        ]
        logs = [
            LogEntry.from_dict(item)
            for item in payload.get("logs", [])
            if isinstance(item, dict)
        ]
        return snap, reqs, logs

    def fetch_snapshot(self) -> ServerSnapshot:
        snap, _, _ = self.fetch(snapshot_only=True, include_logs=False)
        return snap

    def wait_idle_snapshot(
        self, *, timeout_seconds: float = 10.0, poll_interval: float = 0.05
    ) -> ServerSnapshot:
        deadline = time.monotonic() + timeout_seconds
        while True:
            snap = self.fetch_snapshot()
            if snap.in_flight_jobs == 0 or time.monotonic() >= deadline:
                return snap
            time.sleep(poll_interval)

    def wait_idle(
        self,
        *,
        since_req: int = 0,
        since_log: int = 0,
        timeout_seconds: float = 15.0,
        poll_interval: float = 0.05,
    ) -> tuple[ServerSnapshot, list[RequestTrace], list[LogEntry]]:
        """Wait for post-response checkpoint canonicalization to finish."""
        deadline = time.monotonic() + timeout_seconds
        while True:
            snap, reqs, logs = self.fetch(
                since_req=since_req, since_log=since_log, include_logs=True
            )
            if snap.in_flight_jobs == 0 or time.monotonic() >= deadline:
                return snap, reqs, logs
            time.sleep(poll_interval)


class JsonlDiagnosticsReader:
    """Offline/fallback reader for files written via --diagnostics-jsonl."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def current_offset(self) -> int:
        if not self.path.exists():
            return 0
        return self.path.stat().st_size

    def read_since(self, byte_offset: int) -> list[RequestTrace]:
        if not self.path.exists():
            return []
        with self.path.open("rb") as handle:
            handle.seek(byte_offset)
            raw = handle.read().decode("utf-8", errors="replace")
        traces: list[RequestTrace] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            traces.append(RequestTrace.from_dict(json.loads(line)))
        return traces


class TraceAuditor:
    """Evaluates macroscopic state-machine invariants against an AuditPolicy."""

    def __init__(self, policy: AuditPolicy | None = None) -> None:
        self._policy = policy or AuditPolicy()

    def evaluate(
        self,
        start_snapshot: ServerSnapshot,
        end_snapshot: ServerSnapshot,
        requests: list[RequestTrace],
        logs: list[LogEntry],
    ) -> AuditReport:
        findings: list[AuditFinding] = []
        self._check_ring_overflow(start_snapshot, end_snapshot, findings)
        for req in requests:
            self._check_single_request(req, findings)
        self._check_cross_request_transitions(
            start_snapshot, end_snapshot, requests, findings
        )
        self._check_server_logs(logs, findings)
        return AuditReport(
            start_snapshot=start_snapshot,
            end_snapshot=end_snapshot,
            requests=requests,
            logs=logs,
            findings=findings,
        )

    def _check_ring_overflow(
        self,
        start_snapshot: ServerSnapshot,
        end_snapshot: ServerSnapshot,
        findings: list[AuditFinding],
    ) -> None:
        dropped = end_snapshot.dropped_requests_since(start_snapshot)
        if dropped > 0:
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="RING_BUFFER_OVERFLOW",
                    message=(
                        f"Server request diagnostics ring dropped {dropped} entry(s) "
                        "during the test window"
                    ),
                )
            )

    def _check_single_request(
        self, req: RequestTrace, findings: list[AuditFinding]
    ) -> None:
        if not req.has_consistent_skill_accounting():
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="SKILL_CHECKPOINT_ACCOUNTING",
                    req_seq=req.seq,
                    message=(
                        f"active_skill_frames={req.active_skill_frames} disagrees with "
                        f"skill_checkpoint_live_bytes={req.skill_checkpoint_live_bytes}"
                    ),
                )
            )
        if not req.completed_normally:
            return
        self._check_token_conservation(req, findings)
        self._check_state_order(req, findings)
        self._check_skill_checkpoint_rules(req, findings)
        self._check_post_canonicalize(req, findings)
        self._check_performance_anomalies(req, findings)

    def _check_token_conservation(
        self, req: RequestTrace, findings: list[AuditFinding]
    ) -> None:
        if not req.has_consistent_token_accounting():
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="TOKEN_CONSERVATION_MISMATCH",
                    req_seq=req.seq,
                    message=(
                        f"cached({req.cached_tokens}) + prefill({req.prefill_tokens}) "
                        f"!= prompt({req.prompt_tokens})"
                    ),
                )
            )

    def _check_state_order(
        self, req: RequestTrace, findings: list[AuditFinding]
    ) -> None:
        if not req.states:
            return
        prefill_idx = req.first_state_index("prefill")
        decode_idx = req.first_state_index("decode")
        frontier_first = req.first_state_index("frontier")
        frontier_last = req.last_state_index("frontier")
        skill_cp_last = req.last_state_index("skill_checkpoint")
        skill_ret_last = req.last_state_index("skill_return")
        published_idx = req.first_state_index("response_published")
        post_canon_first = req.first_state_index("post_canonicalize")

        if prefill_idx is None or published_idx is None:
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="STATE_ORDER_INVALID",
                    req_seq=req.seq,
                    message=f"Missing mandatory phase in states={list(req.states)}",
                )
            )
        if prefill_idx is not None and decode_idx is not None and decode_idx < prefill_idx:
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="STATE_ORDER_INVALID",
                    req_seq=req.seq,
                    message=f"decode preceded prefill in states={list(req.states)}",
                )
            )
        if (
            frontier_first is not None
            and frontier_last is not None
            and (
                (prefill_idx is not None and frontier_first < prefill_idx)
                or (decode_idx is not None and frontier_last > decode_idx)
            )
        ):
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="STATE_ORDER_INVALID",
                    req_seq=req.seq,
                    message=(
                        "response frontier capture must sit between prefill and decode: "
                        f"{list(req.states)}"
                    ),
                )
            )
        if skill_ret_last is not None and decode_idx is not None and skill_ret_last > decode_idx:
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="STATE_ORDER_INVALID",
                    req_seq=req.seq,
                    message=f"skill_return occurred after decode: {list(req.states)}",
                )
            )
        if (
            skill_cp_last is not None
            and published_idx is not None
            and skill_cp_last > published_idx
        ):
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="STATE_ORDER_INVALID",
                    req_seq=req.seq,
                    message=f"skill_checkpoint occurred after response_published: {list(req.states)}",
                )
            )
        if (
            post_canon_first is not None
            and published_idx is not None
            and post_canon_first < published_idx
        ):
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="STATE_ORDER_INVALID",
                    req_seq=req.seq,
                    message=(
                        "post_canonicalize ran before response_published "
                        f"(latency isolation broken): {list(req.states)}"
                    ),
                )
            )

    def _check_skill_checkpoint_rules(
        self, req: RequestTrace, findings: list[AuditFinding]
    ) -> None:
        if req.agentic_present and req.finish_reason == "tool_calls" and req.skill_calls_count > 0:
            if (
                req.skill_checkpoints_saved != req.skill_calls_count
                or req.skill_checkpoint_tokens <= 0
                or req.skill_checkpoint_bytes <= 0
            ):
                findings.append(
                    AuditFinding(
                        severity="violation",
                        code="SKILL_CHECKPOINT_MISSING",
                        req_seq=req.seq,
                        message=(
                            f"Emitted {req.skill_calls_count} skill call(s) but saved "
                            f"{req.skill_checkpoints_saved} checkpoint(s) "
                            f"(tokens={req.skill_checkpoint_tokens}, bytes={req.skill_checkpoint_bytes})"
                        ),
                    )
                )
        elif req.skill_calls_count == 0 and req.skill_checkpoints_saved > 0:
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="SKILL_CHECKPOINT_SPURIOUS",
                    req_seq=req.seq,
                    message=(
                        f"Saved {req.skill_checkpoints_saved} skill checkpoint(s) without "
                        "emitting any allowed skill call"
                    ),
                )
            )

        if req.agentic_operation == "return" and (
            not req.skill_return_performed
            or req.cache_source != "agentic-return"
            or not req.skill_return_deleted
            or req.skill_return_restored_tokens <= 0
            or req.cached_tokens != req.skill_return_restored_tokens
        ):
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="SKILL_RETURN_MISMATCH",
                    req_seq=req.seq,
                    message=(
                        f"Skill return transition incomplete: performed={req.skill_return_performed} "
                        f"cache_source={req.cache_source} deleted={req.skill_return_deleted} "
                        f"cached={req.cached_tokens} restored={req.skill_return_restored_tokens}"
                    ),
                )
            )

    def _check_post_canonicalize(
        self, req: RequestTrace, findings: list[AuditFinding]
    ) -> None:
        if not req.post_canonicalize_attempted:
            return
        if req.post_canonicalize_source == "full" and not self._policy.allow_full_post_rebuild:
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="POST_CANONICALIZE_FULL_REPLAY",
                    req_seq=req.seq,
                    message=(
                        "Post-response checkpoint fell back to full token-0 replay "
                        f"({req.post_canonicalize_replay_tokens} tokens in "
                        f"{req.post_canonicalize_ms:.1f}ms)"
                    ),
                )
            )
        elif (
            not req.post_canonicalize_succeeded
            and req.post_canonicalize_source
            not in ("skipped-multimodal", "skipped-prefix")
        ):
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="POST_CANONICALIZE_FAILED",
                    req_seq=req.seq,
                    message=(
                        "Post-response checkpoint canonicalization failed "
                        f"(source={req.post_canonicalize_source})"
                    ),
                )
            )

    def _check_performance_anomalies(
        self, req: RequestTrace, findings: list[AuditFinding]
    ) -> None:
        if (
            req.post_canonicalize_attempted
            and req.post_canonicalize_ms >= self._policy.slow_rebuild_ms
        ):
            findings.append(
                AuditFinding(
                    severity="anomaly",
                    code="SLOW_POST_RESPONSE_REBUILD",
                    req_seq=req.seq,
                    message=(
                        f"Slow post-response rebuild: {req.post_canonicalize_ms:.1f}ms "
                        f"(source={req.post_canonicalize_source}, "
                        f"replay={req.post_canonicalize_replay_tokens}t)"
                    ),
                    details={
                        "ms": req.post_canonicalize_ms,
                        "source": req.post_canonicalize_source,
                        "replay_tokens": req.post_canonicalize_replay_tokens,
                    },
                )
            )

        if req.skill_checkpoints_saved > 0 and (
            req.skill_save_io_ms() >= self._policy.slow_checkpoint_io_ms
        ):
            findings.append(
                AuditFinding(
                    severity="anomaly",
                    code="SLOW_CHECKPOINT_IO",
                    req_seq=req.seq,
                    message=(
                        f"Slow skill checkpoint save: {req.skill_save_io_ms():.1f}ms "
                        f"(stage={req.skill_checkpoint_stage_ms:.1f}ms, "
                        f"write={req.skill_checkpoint_write_ms:.1f}ms, "
                        f"bytes={req.skill_checkpoint_bytes})"
                    ),
                    details={
                        "ms": req.skill_save_io_ms(),
                        "bytes": req.skill_checkpoint_bytes,
                    },
                )
            )

        if req.skill_return_performed and (
            req.skill_return_io_ms() >= self._policy.slow_checkpoint_io_ms
        ):
            findings.append(
                AuditFinding(
                    severity="anomaly",
                    code="SLOW_CHECKPOINT_IO",
                    req_seq=req.seq,
                    message=(
                        f"Slow skill checkpoint restore: {req.skill_return_io_ms():.1f}ms "
                        f"(read={req.skill_return_read_ms:.1f}ms, "
                        f"restore={req.skill_return_restore_ms:.1f}ms)"
                    ),
                    details={"ms": req.skill_return_io_ms()},
                )
            )

        if (
            req.kv_store_count > 0
            and req.kv_store_total_ms >= self._policy.slow_kv_store_ms
        ):
            findings.append(
                AuditFinding(
                    severity="anomaly",
                    code="SLOW_KV_STORE",
                    req_seq=req.seq,
                    message=(
                        f"Slow KV disk store: {req.kv_store_total_ms:.1f}ms "
                        f"(count={req.kv_store_count}, reason={req.kv_store_last_reason}, "
                        f"tokens={req.kv_store_last_tokens})"
                    ),
                    details={
                        "ms": req.kv_store_total_ms,
                        "reason": req.kv_store_last_reason,
                    },
                )
            )

        if (
            req.prefill_tokens >= self._policy.min_large_prefill_tokens
            and 0.0 < req.prefill_tps < self._policy.min_large_prefill_tps
        ):
            findings.append(
                AuditFinding(
                    severity="anomaly",
                    code="LOW_PREFILL_THROUGHPUT",
                    req_seq=req.seq,
                    message=(
                        f"Low prefill throughput on {req.prefill_tokens} tokens: "
                        f"{req.prefill_tps:.1f} t/s ({req.prefill_ms:.0f}ms)"
                    ),
                    details={
                        "prefill_tokens": req.prefill_tokens,
                        "prefill_tps": req.prefill_tps,
                        "prefill_ms": req.prefill_ms,
                    },
                )
            )

        if req.dsml_recovery_attempted:
            findings.append(
                AuditFinding(
                    severity="anomaly",
                    code="DSML_RECOVERY_WARNING",
                    req_seq=req.seq,
                    message="Server had to run DSML recovery continuation after malformed tool syntax",
                )
            )

    def _check_cross_request_transitions(
        self,
        start_snapshot: ServerSnapshot,
        end_snapshot: ServerSnapshot,
        requests: list[RequestTrace],
        findings: list[AuditFinding],
    ) -> None:
        last_by_slot: dict[int, RequestTrace] = {}
        last_by_context: dict[str, RequestTrace] = {}
        cached_system_hashes: dict[str, int] = {}
        saved_skill_tokens_by_call_id: dict[str, int] = {}
        seen_image_hashes: set[str] = set()
        opened_skills = 0
        returned_skills = 0
        had_cancellation_or_error = False
        kv_persistent = end_snapshot.kv_disk_enabled or start_snapshot.kv_disk_enabled
        min_sys = self._policy.min_system_prefix_tokens

        for req in requests:
            prev_slot = last_by_slot.get(req.slot_id)
            if not req.completed_normally:
                had_cancellation_or_error = True
                last_by_slot[req.slot_id] = req
                continue

            self._check_wasted_rebuild(prev_slot, req, findings)
            flagged_ctx_cold = self._check_same_context_cold_prefill(
                prev_slot,
                last_by_context.get(req.agent_context_id) if req.agent_context_id else None,
                req,
                kv_persistent,
                cached_system_hashes,
                findings,
            )
            if not flagged_ctx_cold:
                self._check_shared_system_cold_prefill(
                    req, cached_system_hashes, findings
                )
            self._check_skill_return_token_match(
                req, saved_skill_tokens_by_call_id, findings
            )
            self._check_vision_cache_reuse(req, seen_image_hashes, findings)

            if req.established_persistent_system_cache(min_sys):
                cached_system_hashes[req.system_prefix_hash] = req.system_prefix_tokens
            if req.skill_checkpoints_saved == 1 and req.skill_checkpoint_call_id:
                saved_skill_tokens_by_call_id[req.skill_checkpoint_call_id] = (
                    req.skill_checkpoint_tokens
                )
            opened_skills += req.skill_checkpoints_saved
            if req.skill_return_performed:
                returned_skills += 1
            if req.agent_context_id:
                last_by_context[req.agent_context_id] = req
            last_by_slot[req.slot_id] = req

        self._check_skill_leak(
            start_snapshot,
            end_snapshot,
            opened_skills,
            returned_skills,
            had_cancellation_or_error,
            findings,
        )

    def _check_wasted_rebuild(
        self,
        prev_slot: RequestTrace | None,
        req: RequestTrace,
        findings: list[AuditFinding],
    ) -> None:
        discard_reason = req.discarded_previous_rebuild_reason()
        if (
            prev_slot is None
            or discard_reason is None
            or not prev_slot.completed_normally
            or not prev_slot.post_canonicalize_attempted
            or prev_slot.post_canonicalize_replay_tokens <= 0
            or prev_slot.post_canonicalize_ms < self._policy.wasted_rebuild_ms
        ):
            return
        findings.append(
            AuditFinding(
                severity="anomaly",
                code="WASTED_POST_RESPONSE_REBUILD",
                req_seq=prev_slot.seq,
                message=(
                    f"Post-response rebuild ({prev_slot.post_canonicalize_ms:.0f}ms, "
                    f"{prev_slot.post_canonicalize_replay_tokens}t) on seq={prev_slot.seq} "
                    f"was immediately discarded by {discard_reason} on seq={req.seq}"
                ),
                details={
                    "rebuilt_seq": prev_slot.seq,
                    "discarded_by_seq": req.seq,
                    "rebuild_ms": prev_slot.post_canonicalize_ms,
                    "discard_reason": discard_reason,
                },
            )
        )

    def _check_same_context_cold_prefill(
        self,
        prev_slot: RequestTrace | None,
        prev_ctx: RequestTrace | None,
        req: RequestTrace,
        kv_persistent: bool,
        cached_system_hashes: dict[str, int],
        findings: list[AuditFinding],
    ) -> bool:
        if (
            prev_ctx is None
            or not req.agent_context_id
            or self._policy.is_cold_prefill_allowed(req.agent_context_id)
            or not req.has_trackable_system_prefix(self._policy.min_system_prefix_tokens)
            or not prev_ctx.completed_normally
            or prev_ctx.multimodal
            or prev_ctx.system_prefix_hash != req.system_prefix_hash
            or req.cached_tokens != 0
        ):
            return False
        direct_continuation = (
            prev_slot is not None
            and prev_slot.seq == prev_ctx.seq
            and not req.skill_return_performed
        )
        has_persistent_system = (
            kv_persistent or req.system_prefix_hash in cached_system_hashes
        )
        if not (direct_continuation or has_persistent_system):
            return False
        findings.append(
            AuditFinding(
                severity="violation",
                code="UNNECESSARY_COLD_PREFILL",
                req_seq=req.seq,
                message=(
                    f"Cold prefill (cached=0, prompt={req.prompt_tokens}, "
                    f"reason={req.cache_miss_reason or req.cache_source}) on "
                    f"continuation of agent_context_id={req.agent_context_id!r} "
                    f"with unchanged system_prefix ({req.system_prefix_tokens}t)"
                ),
                details={
                    "prev_seq": prev_ctx.seq,
                    "direct_continuation": direct_continuation,
                    "system_prefix_tokens": req.system_prefix_tokens,
                    "cache_miss_reason": req.cache_miss_reason,
                },
            )
        )
        return True

    def _check_shared_system_cold_prefill(
        self,
        req: RequestTrace,
        cached_system_hashes: dict[str, int],
        findings: list[AuditFinding],
    ) -> None:
        if (
            req.cached_tokens != 0
            or self._policy.is_cold_prefill_allowed(req.agent_context_id)
            or not req.has_trackable_system_prefix(self._policy.min_system_prefix_tokens)
            or req.system_prefix_hash not in cached_system_hashes
        ):
            return
        findings.append(
            AuditFinding(
                severity="violation",
                code="SHARED_SYSTEM_COLD_PREFILL",
                req_seq=req.seq,
                message=(
                    f"Cold prefill (cached=0, prompt={req.prompt_tokens}) for a "
                    f"system prefix ({req.system_prefix_tokens}t) already cached in "
                    "resident frontier or KV disk cache"
                ),
                details={
                    "system_prefix_hash": req.system_prefix_hash,
                    "system_prefix_tokens": req.system_prefix_tokens,
                    "cache_miss_reason": req.cache_miss_reason,
                },
            )
        )

    def _check_skill_return_token_match(
        self,
        req: RequestTrace,
        saved_skill_tokens_by_call_id: dict[str, int],
        findings: list[AuditFinding],
    ) -> None:
        if not req.skill_return_performed or not req.agentic_skill_call_id:
            return
        expected_tokens = saved_skill_tokens_by_call_id.get(req.agentic_skill_call_id)
        if (
            expected_tokens is not None
            and req.skill_return_restored_tokens != expected_tokens
        ):
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="SKILL_RETURN_MISMATCH",
                    req_seq=req.seq,
                    message=(
                        f"Skill return for {req.agentic_skill_call_id!r} restored "
                        f"{req.skill_return_restored_tokens} tokens, expected {expected_tokens}"
                    ),
                )
            )

    def _check_vision_cache_reuse(
        self,
        req: RequestTrace,
        seen_image_hashes: set[str],
        findings: list[AuditFinding],
    ) -> None:
        if self._policy.allow_vision_reencode or not req.has_trackable_images():
            return
        if req.images_hash in seen_image_hashes and req.vision_cache_misses > 0:
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="VISION_CACHE_MISSED_REUSE",
                    req_seq=req.seq,
                    message=(
                        f"Re-encoded {req.vision_cache_misses}/{req.image_count} image(s) "
                        "that were already encoded earlier in this test "
                        f"(images_hash={req.images_hash})"
                    ),
                )
            )
        seen_image_hashes.add(req.images_hash)

    def _check_skill_leak(
        self,
        start_snapshot: ServerSnapshot,
        end_snapshot: ServerSnapshot,
        opened_skills: int,
        returned_skills: int,
        had_cancellation_or_error: bool,
        findings: list[AuditFinding],
    ) -> None:
        if self._policy.allow_unclosed_skills or had_cancellation_or_error:
            return
        if not end_snapshot.skill_frames_grew_since(start_snapshot):
            return
        if opened_skills == 0:
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="SKILL_CHECKPOINT_LEAK",
                    message=(
                        f"Active skill frames grew from {start_snapshot.active_skill_frames} "
                        f"to {end_snapshot.active_skill_frames} with 0 skill checkpoints opened"
                    ),
                )
            )
        elif returned_skills >= opened_skills:
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="SKILL_CHECKPOINT_LEAK",
                    message=(
                        f"Opened {opened_skills} and returned {returned_skills} skill(s), "
                        f"but active_skill_frames remained {end_snapshot.active_skill_frames} "
                        f"(baseline {start_snapshot.active_skill_frames})"
                    ),
                )
            )

    def _check_server_logs(
        self, logs: list[LogEntry], findings: list[AuditFinding]
    ) -> None:
        for entry in logs:
            if self._policy.is_warning_allowed(entry.msg):
                continue
            if entry.level == "error":
                findings.append(
                    AuditFinding(
                        severity="violation",
                        code="SERVER_ERROR_LOG",
                        req_seq=entry.req_seq or None,
                        message=f"Server emitted error log: {entry.msg}",
                    )
                )
                continue
            if entry.level != "warning":
                continue
            subsystem_code = entry.classify_subsystem_failure()
            if subsystem_code is not None:
                findings.append(
                    AuditFinding(
                        severity="violation",
                        code="SERVER_SUBSYSTEM_WARNING",
                        req_seq=entry.req_seq or None,
                        message=f"Server subsystem warning ({subsystem_code}): {entry.msg}",
                        details={"subsystem_code": subsystem_code},
                    )
                )
                continue
            if entry.is_expected_benign_warning():
                continue
            findings.append(
                AuditFinding(
                    severity="violation",
                    code="SERVER_SUBSYSTEM_WARNING",
                    req_seq=entry.req_seq or None,
                    message=f"Unexpected server warning: {entry.msg}",
                )
            )


def evaluate_trace(
    start_snapshot: ServerSnapshot,
    end_snapshot: ServerSnapshot,
    requests: list[RequestTrace],
    logs: list[LogEntry],
    policy: AuditPolicy | None = None,
) -> AuditReport:
    """Evaluate all macroscopic state-machine invariants on a collected trace."""
    return TraceAuditor(policy).evaluate(start_snapshot, end_snapshot, requests, logs)


@dataclass(frozen=True, slots=True)
class AuditOutcome:
    """Framework-agnostic result produced when an AuditSession completes."""

    report: AuditReport | None = None
    failure_message: str | None = None
    summary_to_print: str | None = None


class AuditSection:
    """Captured diagnostics slice for one logical section of a live test."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.start_snapshot: ServerSnapshot | None = None
        self.report: AuditReport | None = None

    @property
    def requests(self) -> list[RequestTrace]:
        return self.report.requests if self.report is not None else []

    def assert_no_cold_prefill_after_first(self) -> None:
        assert self.report is not None, "Section has not finished yet"
        cold = self.report.cold_prefills_after_first()
        assert not cold, (
            f"[{self.name}] Unexpected cold prefill(s) after first request:\n"
            + self.report.format_summary(label=self.name)
        )

    def assert_clean_skill_lifecycle(self) -> None:
        assert self.report is not None, "Section has not finished yet"
        err = self.report.skill_lifecycle_error()
        assert err is None, (
            f"[{self.name}] {err}:\n"
            + self.report.format_summary(label=self.name)
        )


class AuditSession:
    """Framework-agnostic baseline capture, section slicing, and completion."""

    def __init__(
        self,
        *,
        base_url: str | None,
        label: str,
        active: bool = True,
        policy: AuditPolicy | None = None,
        artifact_dir: Path | None = None,
        client: DiagnosticsClient | None = None,
    ) -> None:
        self.base_url = base_url
        self.label = label
        self.active = active
        self.policy = policy or AuditPolicy.from_env()
        self.artifact_dir = artifact_dir
        self._client = client
        self.start_snapshot: ServerSnapshot | None = None
        self.setup_error: Exception | None = None
        self.last_report: AuditReport | None = None

    def _ensure_client(self) -> DiagnosticsClient:
        if self._client is None:
            if not self.base_url:
                raise DiagnosticsUnavailableError(
                    "Live test server audit has no configured base_url"
                )
            self._client = HttpDiagnosticsClient(self.base_url)
        return self._client

    def begin(self) -> None:
        if not self.active:
            return
        try:
            self.start_snapshot = self._ensure_client().wait_idle_snapshot(
                timeout_seconds=10.0
            )
        except DiagnosticsUnavailableError as exc:
            self.setup_error = exc

    def allow_warning(self, substring: str) -> None:
        self.policy.allow_warning(substring)

    def allow_unclosed_skills(self) -> None:
        self.policy.permit_unclosed_skills()

    def allow_cold_prefill(self, agent_context_id: str) -> None:
        self.policy.allow_cold_prefill(agent_context_id)

    def snapshot(self) -> AuditReport:
        if not self.active:
            empty = ServerSnapshot()
            return AuditReport(empty, empty, [], [], [])
        if self.setup_error is not None or self.start_snapshot is None:
            raise DiagnosticsUnavailableError(
                f"Mandatory server diagnostics unavailable for {self.label}: "
                f"{self.setup_error}"
            )
        report = self._capture_since(self.start_snapshot)
        self.last_report = report
        return report

    def _capture_since(self, start: ServerSnapshot) -> AuditReport:
        end, requests, logs = self._ensure_client().wait_idle(
            since_req=start.latest_req_seq,
            since_log=start.latest_log_seq,
            timeout_seconds=15.0,
        )
        return evaluate_trace(start, end, requests, logs, self.policy)

    @contextmanager
    def section(self, name: str) -> Iterator[AuditSection]:
        section = AuditSection(name)
        if not self.active:
            yield section
            return
        if self.setup_error is not None or self.start_snapshot is None:
            raise DiagnosticsUnavailableError(
                f"Mandatory server diagnostics unavailable for {self.label}: "
                f"{self.setup_error}"
            )
        client = self._ensure_client()
        start_snap = client.wait_idle_snapshot(timeout_seconds=10.0)
        section.start_snapshot = start_snap
        try:
            yield section
        except BaseException:
            with suppress(DiagnosticsUnavailableError):
                section.report = self._capture_since(start_snap)
            raise
        else:
            section.report = self._capture_since(start_snap)

    def complete(
        self,
        *,
        test_skipped: bool = False,
        test_failed: bool = False,
    ) -> AuditOutcome:
        if not self.active or test_skipped:
            return AuditOutcome()
        if self.setup_error is not None or self.start_snapshot is None:
            if test_failed:
                return AuditOutcome()
            return AuditOutcome(
                failure_message=(
                    f"Mandatory live server audit could not connect to diagnostics "
                    f"({self.base_url}): {self.setup_error}\n"
                    "Rebuild/restart ds4-server so GET /v1/diagnostics is active."
                )
            )
        try:
            report = self.snapshot()
        except DiagnosticsUnavailableError as error:
            message = f"Mandatory live server audit could not finish for {self.label}: {error}"
            if test_failed:
                return AuditOutcome(summary_to_print=message)
            return AuditOutcome(failure_message=message)
        self._save_artifact(report)
        summary = report.format_summary(label=f"server-audit:{self.label}")
        if self.policy.should_fail(report):
            if test_failed:
                return AuditOutcome(report=report, summary_to_print=summary)
            return AuditOutcome(
                report=report,
                failure_message="Live server inference audit failed:\n" + summary,
            )
        if report.anomalies or test_failed:
            return AuditOutcome(report=report, summary_to_print=summary)
        return AuditOutcome(report=report)

    def _save_artifact(self, report: AuditReport) -> None:
        if self.artifact_dir is None:
            return
        try:
            out_path = self.artifact_dir / f"{_safe_filename(self.label)}.json"
            report.write_json(out_path, extra={"node_id": self.label})
        except OSError:
            pass


def _cli() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect and audit ds4-server structured diagnostics."
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8080/v1",
        help="Server base URL (default: http://127.0.0.1:8080/v1)",
    )
    parser.add_argument(
        "--jsonl",
        default="",
        help="Inspect an offline --diagnostics-jsonl file instead of HTTP",
    )
    parser.add_argument(
        "--since-req", type=int, default=0, help="Only include requests after seq"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat performance/efficiency anomalies as failures",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print full audit report as JSON"
    )
    args = parser.parse_args()
    policy = AuditPolicy.from_env(strict_anomalies=args.strict)

    if args.jsonl:
        reader = JsonlDiagnosticsReader(args.jsonl)
        reqs = [r for r in reader.read_since(0) if r.seq > args.since_req]
        snap = ServerSnapshot(
            latest_req_seq=reqs[-1].seq if reqs else 0,
            active_skill_frames=reqs[-1].active_skill_frames if reqs else 0,
            skill_checkpoint_live_bytes=(
                reqs[-1].skill_checkpoint_live_bytes if reqs else 0
            ),
        )
        report = evaluate_trace(snap, snap, reqs, [], policy)
    else:
        client = HttpDiagnosticsClient(args.url)
        snap, reqs, logs = client.wait_idle(since_req=args.since_req)
        report = evaluate_trace(snap, snap, reqs, logs, policy)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_summary())
    return 1 if policy.should_fail(report) else 0


if __name__ == "__main__":
    sys.exit(_cli())
