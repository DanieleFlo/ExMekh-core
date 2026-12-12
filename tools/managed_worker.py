"""Own the native worker process, private listener and startup protocol."""

import contextlib
import http.client
import json
import os
import select
import signal
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from managed_assets import ROOT, Problem, atomic_json
from managed_catalog import SUITE_IDS
from managed_checkpoints import CachePolicy
from managed_memory import prefill_rows
from qwen_flash_launcher import tiered_cuda_environment

SUITE_STARTUP_PHASES = {
    SUITE_IDS["images"]: "registering_image",
    SUITE_IDS["embeddings"]: "registering_embeddings",
}


class Stopped(Exception):
    """The supervisor has been asked to stop its current operation."""


@dataclass(frozen=True)
class NativeLaunch:
    argv: tuple[str, ...]
    suite_config: dict | None = None
    environment: tuple[tuple[str, str], ...] = ()

    @property
    def suite_startup_phases(self) -> tuple[str, ...]:
        suite = (self.suite_config or {}).get("models", ())
        return tuple(SUITE_STARTUP_PHASES[model["model"]] for model in suite)

    @property
    def startup_phases(self) -> tuple[str, ...]:
        return (
            "opening_model",
            *self.suite_startup_phases,
            "initializing_runtime",
            "ready",
        )

    @classmethod
    def for_profile(
        cls,
        binary,
        backend,
        profile,
        model,
        vision,
        suite,
        kv_dir,
        *,
        mtp_path=None,
        cache_policy=None,
    ):
        mode = profile["mode_id"]
        argv = [
            str(binary),
            f"--{backend}",
            "--host",
            "127.0.0.1",
            "-m",
            str(model),
            "--ctx",
            str(profile["context_tokens"]),
            "--kv-disk-dir",
            str(kv_dir),
        ]
        if not profile["mtp"]:
            argv.append("--no-mtp")
        elif mtp_path:
            argv.extend(["--mtp-model", str(mtp_path)])
        else:
            argv.append("--mtp")
        # Resident Qwen27 on CUDA already has a tuned native prefill default.
        model_id = profile.get("model_id")
        if mode != "vram":
            rows = prefill_rows(model_id, mode, profile["context_tokens"])
            argv.extend(["--prefill-chunk", str(rows)])
        if mode == "ssd":
            argv.extend(["--ssd-streaming", "--ssd-streaming-cold"])
        elif mode == "unified":
            argv.append("--warm-weights")
        argv.extend((cache_policy or CachePolicy()).launch_arguments(mode))
        if vision:
            argv.extend(["--vision", str(vision)])
        environment = (
            tuple(tiered_cuda_environment(model_id).items())
            if mode == "tiered"
            else ()
        )
        return cls(tuple(argv), suite, environment)


@dataclass(frozen=True)
class NativeModel:
    name: str
    owner: str
    _operations: frozenset[str]
    qwen_vision_max_tokens: int | None = None

    @classmethod
    def from_catalog(cls, models):
        chat = next(
            model
            for model in models
            if "chat" in model.get("ds4", {}).get("operations", ["chat"])
        )
        if not isinstance(chat["id"], str) or not chat["id"]:
            raise ValueError("invalid chat model ID")
        operations = set()
        for model in models:
            metadata = model.get("ds4", {})
            accepting = metadata.get("accepting_requests")
            if accepting is None:
                accepting = metadata.get("ready") is True or (
                    metadata.get("configured") is True
                    and metadata.get("limits", {}).get("admission_required") is True
                )
            if accepting is True:
                operations.update(metadata.get("operations", ()))
        limit = chat.get("qwen_vision_max_tokens")
        return cls(
            chat["id"],
            chat.get("owned_by", ""),
            frozenset(operations),
            limit if type(limit) is int else None,
        )

    def available_features(self, configured):
        requirements = {
            "images": {"image_generate", "image_edit"},
            "embeddings": {"embed"},
        }
        return [
            feature
            for feature in configured
            if feature == "vision"
            or (feature in requirements and requirements[feature] <= self._operations)
        ]


class NativeWorker:
    def __init__(self):
        self._directory = None
        self._control = None
        self._process = None

    def is_running(self):
        return self._process is not None and self._process.poll() is None

    @property
    def pid(self):
        return self._process.pid if self._process is not None else None

    def connect(self, timeout=30):
        """Open a connection owned by the caller."""
        directory = self._directory
        if directory is None:
            raise OSError("native worker has no listener")
        connection = socket.socket(socket.AF_UNIX)
        try:
            connection.settimeout(timeout)
            connection.connect(str(Path(directory.name) / "inference.sock"))
        except BaseException:
            connection.close()
            raise
        return connection

    def start(self, launch, progress, check):
        if self._process is not None:
            raise RuntimeError("native worker already started")
        try:
            check()
            started = time.monotonic()
            self._spawn(launch)
            self._wait_for_ready(launch.startup_phases, started, progress, check)
            check()
            model = self._discover_model()
            check()
            progress("ready", time.monotonic() - started)
            return model
        except BaseException:
            self.stop()
            raise

    def _spawn(self, launch):
        # Keep the listener and its configuration private, with a short Unix path.
        self._directory = tempfile.TemporaryDirectory(prefix="exmekh-")
        directory = Path(self._directory.name)
        argv = list(launch.argv)
        if launch.suite_config:
            catalog = directory / "suite.json"
            atomic_json(catalog, launch.suite_config)
            argv.extend(("--suite-config", str(catalog)))
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(directory / "inference.sock"))
            listener.listen(128)
            self._control, child = socket.socketpair()
            with child:
                environment = dict(
                    os.environ,
                    DS4_MANAGED_LISTENER_FD=str(listener.fileno()),
                    DS4_MANAGED_CONTROL_FD=str(child.fileno()),
                )
                environment.update(launch.environment)
                self._process = subprocess.Popen(
                    argv,
                    cwd=ROOT,
                    env=environment,
                    pass_fds=(listener.fileno(), child.fileno()),
                )

    def _wait_for_ready(self, phases, started, progress, check):
        order = {phase: index for index, phase in enumerate(phases)}
        pending = b""
        last_step = -1
        while (elapsed := time.monotonic() - started) < 1800:
            check()
            if last_step < 0 and elapsed > 15:
                raise Problem(
                    "WORKER_PROTOCOL",
                    "The native worker did not announce managed startup. Rebuild Core and retry.",
                )
            progress(None, elapsed)
            if not select.select([self._control], [], [], 0.25)[0]:
                continue
            data = self._control.recv(1024)
            if not data:
                break
            pending += data
            if len(pending) > 4096:
                raise Problem(
                    "WORKER_PROTOCOL",
                    "The native worker returned an invalid startup event.",
                )
            while b"\n" in pending:
                event, pending = pending.split(b"\n", 1)
                phase = event.decode("ascii", "replace")
                step = order.get(phase, -1)
                if step <= last_step:
                    continue
                if phase == "ready":
                    return
                last_step = step
                progress(phase, time.monotonic() - started)
        raise Problem(
            "WORKER_START_FAILED",
            "Core could not start the model. Check the Core terminal, then retry or change the profile.",
        )

    def _request_json(self, path, *, timeout, method="GET"):
        with self.connect(timeout=timeout) as connection:
            connection.sendall(
                f"{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode()
            )
            with http.client.HTTPResponse(connection) as response:
                response.begin()
                if response.status != 200:
                    raise ValueError(f"unexpected HTTP status {response.status}")
                return json.loads(response.read())

    def delete_checkpoint(self, name):
        try:
            data = self._request_json(
                f"/internal/checkpoints/{name}", timeout=10, method="DELETE"
            )
            if not isinstance(data, dict) or type(data.get("deleted")) is not bool:
                raise ValueError("invalid checkpoint deletion response")
            return data["deleted"]
        except (OSError, ValueError, http.client.HTTPException) as error:
            raise Problem(
                "CHECKPOINT_DELETE_FAILED",
                "The inference worker could not remove the checkpoint.",
                503,
            ) from error

    def device_memory(self):
        try:
            data = self._request_json("/internal/memory", timeout=1)
        except (OSError, ValueError, http.client.HTTPException):
            return None
        size = data.get("device_bytes") if isinstance(data, dict) else None
        return size if type(size) is int and size > 0 else None

    def _discover_model(self):
        try:
            models = self._request_json("/v1/models", timeout=10)["data"]
            return NativeModel.from_catalog(models)
        except (
            OSError,
            http.client.HTTPException,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            StopIteration,
        ) as exc:
            raise Problem(
                "WORKER_DISCOVERY_FAILED",
                "The native worker did not report a usable chat model.",
            ) from exc

    def stop(self):
        if self._control is not None:
            self._control.close()
            self._control = None
        if self._process is not None:
            if self.is_running():
                with contextlib.suppress(ProcessLookupError):
                    self._process.terminate()
            try:
                self._process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._process = None
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None


def build_native_server(backend, suite, check):
    configured = os.environ.get(
        "DS4_MANAGED_SUITE_BIN" if suite else "DS4_MANAGED_SERVER_BIN"
    )
    if configured:
        binary = Path(configured).resolve()
        if not binary.is_file():
            raise Problem(
                "WORKER_MISSING", "The configured native binary was not found."
            )
        return binary
    target = "ds4-server-suite" if suite else "ds4-server"
    if backend == "cpu":
        run_command(["make", "-j2", "cpu"], check)
    else:
        args = ["make", "-j2", target]
        if backend == "cuda":
            args.append("CUDA_ARCH=" + os.environ.get("CUDA_ARCH", "native"))
        run_command(args, check)
    return ROOT / target


def run_command(argv, check):
    """Run a native build or asset compiler, including its subprocesses."""
    try:
        check()
        with subprocess.Popen(argv, cwd=ROOT, start_new_session=True) as process:
            try:
                while process.poll() is None:
                    check()
                    try:
                        process.wait(timeout=0.25)
                    except subprocess.TimeoutExpired:
                        continue
            except Stopped:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                raise
            if process.returncode:
                raise Problem(
                    "WORKER_BUILD_FAILED",
                    "A native build or asset preparation failed. See the Core terminal.",
                )
    except FileNotFoundError as exc:
        raise Problem(
            "BUILD_TOOL_MISSING",
            "Install the native build tools listed in the README.",
        ) from exc
