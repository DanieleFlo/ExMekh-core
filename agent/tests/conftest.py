from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from nicegui import ui

from exmekh_agent.config import AppConfig, config
from exmekh_agent.state.active_turns import active_turns
from exmekh_agent.state.session_manager import session_manager
from tests.execution_policy import is_live_provider_test
from tests.server_audit import (
    AuditPolicy,
    ServerAuditSession,
    resolve_live_base_url,
)

pytest_plugins = ["tests.parallel_execution"]


@pytest.fixture(autouse=True)
def browser_history(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Unit components have no browser; spawned E2E servers use real navigation."""
    history = MagicMock()
    monkeypatch.setattr(ui.navigate, "history", history)
    return history


_LIVE_TEST_ENV_VAR = "EXMEKH_AGENT_RUN_LIVE_TESTS"
_TRUTHY_VALUES = {"1", "true", "yes", "on"}


def _live_tests_enabled(pytest_config: pytest.Config) -> bool:
    env_value = os.getenv(_LIVE_TEST_ENV_VAR, "").strip().lower()
    return bool(pytest_config.getoption("--run-live") or env_value in _TRUTHY_VALUES)


def pytest_addoption(parser: pytest.Parser) -> None:
    live_group = parser.getgroup("live tests")
    live_group.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="run tests that contact the configured live model provider",
    )
    live_group.addoption(
        "--strict-server-audit",
        action="store_true",
        default=False,
        help="fail live tests on macroscopic server performance/efficiency anomalies",
    )
    live_group.addoption(
        "--server-audit-dir",
        action="store",
        default=None,
        help="directory where per-test JSON server audit reports are written",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if _live_tests_enabled(config):
        return

    skip_live = pytest.mark.skip(
        reason=f"live test disabled; pass --run-live or set {_LIVE_TEST_ENV_VAR}=1"
    )
    for item in items:
        if is_live_provider_test(item):
            item.add_marker(skip_live)


@pytest.hookimpl(tryfirst=True, hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[object]
) -> Generator[None]:
    outcome = yield
    report = outcome.get_result()
    if report.when in ("setup", "call") and report.skipped:
        setattr(item, "_live_audit_skipped", True)
    if report.when in ("setup", "call") and report.failed:
        setattr(item, "_live_audit_failed", True)


@pytest.fixture(autouse=True)
def server_audit(
    request: pytest.FixtureRequest,
    record_property: object,
) -> Generator[ServerAuditSession]:
    """Mandatory ds4-server state-transition audit for every --run-live provider test."""
    live_active = (
        _live_tests_enabled(request.config)
        and is_live_provider_test(request.node)
        and request.node.get_closest_marker("no_server_audit") is None
    )
    if not live_active:
        yield ServerAuditSession(
            base_url=None,
            node_id=request.node.nodeid,
            active=False,
        )
        return

    strict = bool(request.config.getoption("--strict-server-audit"))
    audit_dir_opt = request.config.getoption("--server-audit-dir")
    audit_dir_raw = audit_dir_opt or os.getenv("DS4_SERVER_AUDIT_DIR", "").strip()
    if audit_dir_raw:
        artifact_dir: Path | None = Path(audit_dir_raw)
    else:
        artifact_dir = (
            Path(__file__).resolve().parents[1] / ".test-tmp" / "server-audit"
        )

    session = ServerAuditSession(
        base_url=resolve_live_base_url(request.node, config.base_url),
        node_id=request.node.nodeid,
        active=True,
        policy=AuditPolicy.from_env(strict_anomalies=strict),
        artifact_dir=artifact_dir,
    )
    session.begin()
    try:
        yield session
    finally:
        session.finish(
            test_skipped=bool(getattr(request.node, "_live_audit_skipped", False)),
            test_failed=bool(getattr(request.node, "_live_audit_failed", False)),
            record_property=record_property,
        )


@pytest.fixture(autouse=True)
def cleanup_test_chats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[None]:
    """Give every test independent state without touching user records."""
    data_dir = tmp_path / "isolated-state"
    monkeypatch.setattr(config, "data_dir", data_dir)
    with session_manager.using_storage(data_dir / "chats"):
        try:
            yield
        finally:
            active_turns.cancel_all()


@pytest.fixture(autouse=True)
def preserve_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect default settings saves to a test file, preserving explicit paths."""
    save_to_env = AppConfig.save_to_env

    def save_test_settings(self: AppConfig, env_path: Path | None = None) -> bool:
        return save_to_env(
            self, env_path if env_path is not None else tmp_path / ".env"
        )

    monkeypatch.setattr(AppConfig, "save_to_env", save_test_settings)
    monkeypatch.setattr(config, "server_context_lengths", {})
