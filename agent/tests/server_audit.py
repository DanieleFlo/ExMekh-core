"""Pytest adapter for mandatory ds4-server diagnostics auditing on live tests."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_CORE_MODULE_PATH = Path(__file__).resolve().parents[2] / "tools" / "server_audit.py"


def _load_core_module() -> ModuleType:
    existing = sys.modules.get("ds4_server_audit_core")
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(
        "ds4_server_audit_core", _CORE_MODULE_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load server audit module: {_CORE_MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["ds4_server_audit_core"] = module
    spec.loader.exec_module(module)
    return module


_core = _load_core_module()

AuditFinding = _core.AuditFinding
AuditOutcome = _core.AuditOutcome
AuditPolicy = _core.AuditPolicy
AuditReport = _core.AuditReport
AuditSection = _core.AuditSection
AuditSession = _core.AuditSession
DiagnosticsUnavailableError = _core.DiagnosticsUnavailableError
HttpDiagnosticsClient = _core.HttpDiagnosticsClient
JsonlDiagnosticsReader = _core.JsonlDiagnosticsReader
LogEntry = _core.LogEntry
RequestTrace = _core.RequestTrace
ServerSnapshot = _core.ServerSnapshot
TraceAuditor = _core.TraceAuditor
diagnostics_endpoint_url = _core.diagnostics_endpoint_url
evaluate_trace = _core.evaluate_trace


class PytestServerAuditSession(AuditSession):
    """Thin pytest adapter translating AuditOutcome into pytest properties/failures."""

    def __init__(
        self,
        *,
        base_url: str | None,
        node_id: str,
        active: bool,
        policy: AuditPolicy | None = None,
        artifact_dir: Path | None = None,
        client: Any | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            label=node_id,
            active=active,
            policy=policy,
            artifact_dir=artifact_dir,
            client=client,
        )

    def finish(
        self,
        *,
        test_skipped: bool,
        test_failed: bool,
        record_property: Any | None = None,
    ) -> None:
        outcome = self.complete(test_skipped=test_skipped, test_failed=test_failed)
        if outcome.report is not None and record_property is not None:
            record_property("server_audit_requests", len(outcome.report.requests))
            record_property("server_audit_violations", len(outcome.report.violations))
            record_property("server_audit_anomalies", len(outcome.report.anomalies))
            codes = outcome.report.anomaly_codes()
            if codes:
                record_property("server_audit_anomaly_codes", ",".join(codes))
        if outcome.summary_to_print:
            print("\n" + outcome.summary_to_print, file=sys.stderr, flush=True)
        if outcome.failure_message:
            pytest.fail(outcome.failure_message)


ServerAuditSection = AuditSection
ServerAuditSession = PytestServerAuditSession


def resolve_live_base_url(node: pytest.Item, default_base_url: str) -> str:
    """Resolve the server URL targeted by a given live test item."""
    module_name = getattr(node.module, "__name__", "")
    if module_name.endswith("test_flash_structured_live"):
        flash_url = os.getenv("DS4_FLASH_STRUCTURED_BASE_URL", "").strip()
        if flash_url:
            return flash_url
    return default_base_url
