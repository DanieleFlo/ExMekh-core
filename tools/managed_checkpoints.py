"""Manage cache policy and inspect committed checkpoint metadata."""

import contextlib
import json
import logging
import os
import re
import struct
from dataclasses import asdict, dataclass
from stat import S_ISREG

from managed_assets import Problem, atomic_json

# ds4_server.c: DS4_QWEN_SESSION_CACHE_MAX_MB
MAX_BUDGET_MIB = 9216
MAX_MINIMUM_TOKENS = 262144
DEFAULT_SYSTEM_FILE_LIMIT = 10
MAX_SYSTEM_FILE_LIMIT = 2**31 - 1
CHECKPOINT_NAME = re.compile(r"[a-fA-F0-9]{40}\.kv")
# ds4_kvstore.h and ds4_kvstore.c: KVC envelope v1, reason AGENT_SYSTEM.
HEADER = struct.Struct("<4s4B3IB3x3QI")
SYSTEM_PROMPT = 5
REASONS = {
    0: "unspecified",
    1: "cold",
    2: "continued",
    3: "evict",
    4: "shutdown",
    SYSTEM_PROMPT: "system_prompt",
    6: "agent_session",
    7: "agent_history",
}
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class CachePolicy:
    budget_mib: int | None = None
    minimum_tokens: int | None = None

    budget_enabled: bool = True
    file_limit_enabled: bool = True
    system_file_limit: int = DEFAULT_SYSTEM_FILE_LIMIT

    @classmethod
    def parse(cls, values):
        if not isinstance(values, dict) or values.keys() - asdict(cls()).keys():
            raise Problem("CACHE_POLICY_INVALID", "Provide valid checkpoint settings.")
        policy = cls(**values)
        for enabled in (policy.budget_enabled, policy.file_limit_enabled):
            if type(enabled) is not bool:
                raise Problem("CACHE_POLICY_INVALID", "Use a boolean for each limit.")
        for value, maximum, optional in (
            (policy.budget_mib, MAX_BUDGET_MIB, True),
            (policy.minimum_tokens, MAX_MINIMUM_TOKENS, True),
            (policy.system_file_limit, MAX_SYSTEM_FILE_LIMIT, False),
        ):
            if value is None and optional:
                continue
            if type(value) is not int or not 1 <= value <= maximum:
                raise Problem(
                    "CACHE_POLICY_INVALID",
                    f"Use a whole number between 1 and {maximum}.",
                )
        return policy

    def launch_arguments(self, mode):
        maximum = self.system_file_limit if self.file_limit_enabled else 0
        arguments = ["--kv-cache-system-files", str(maximum)]
        budget = self.budget_mib
        if budget is None and mode == "tiered":
            budget = 8192
        if not self.budget_enabled:
            arguments.append("--kv-cache-no-byte-limit")
        elif budget is not None:
            arguments.extend(("--kv-disk-space-mb", str(budget)))
        if self.minimum_tokens is not None:
            arguments.extend(("--kv-cache-min-tokens", str(self.minimum_tokens)))
        return arguments


class CheckpointStore:
    def __init__(self, state_directory):
        self.directory = state_directory / "kv"
        self._settings = state_directory / "checkpoint-settings.json"

    def policy(self):
        try:
            values = json.loads(self._settings.read_text())
            if values.pop("version") != 1:
                raise ValueError("unrecognized checkpoint settings")
            return CachePolicy.parse(values)
        except FileNotFoundError:
            return CachePolicy()
        except (OSError, ValueError, TypeError, KeyError, AttributeError, Problem):
            LOG.warning(
                "Ignoring unreadable checkpoint settings and using native defaults"
            )
            return CachePolicy()

    def save_policy(self, values):
        if not isinstance(values, dict) or not values:
            raise Problem("CACHE_POLICY_INVALID", "Provide valid checkpoint settings.")
        policy = CachePolicy.parse({**asdict(self.policy()), **values})
        try:
            atomic_json(self._settings, {"version": 1, **asdict(policy)})
        except OSError as error:
            raise Problem(
                "CACHE_POLICY_UNAVAILABLE", "Cannot save checkpoint settings.", 503
            ) from error
        return asdict(policy)

    @staticmethod
    def validate_name(name):
        if not CHECKPOINT_NAME.fullmatch(name):
            raise Problem("CHECKPOINT_NAME_INVALID", "Invalid checkpoint file name.")

    def delete(self, name):
        self.validate_name(name)
        try:
            directory = os.open(
                self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            )
            try:
                info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                if not S_ISREG(info.st_mode):
                    return False
                os.unlink(name, dir_fd=directory)
                return True
            finally:
                os.close(directory)
        except FileNotFoundError:
            return False
        except OSError as error:
            raise Problem(
                "CHECKPOINT_DELETE_FAILED", "Core could not remove the checkpoint.", 503
            ) from error

    def inventory(self):
        totals = {
            key: {"files": 0, "bytes": 0}
            for key in ("durable", "system_prompts", "agentic")
        }
        hits = 0
        checkpoints = []
        try:
            sources = (
                self.directory.iterdir() if not self.directory.is_symlink() else ()
            )
            for entry in sources:
                if CHECKPOINT_NAME.fullmatch(entry.name):
                    checkpoint = self._read_durable(entry)
                    if checkpoint is None:
                        continue
                    checkpoints.append(checkpoint)
                    self._count(totals["durable"], checkpoint["bytes"])
                    if checkpoint["kind"] == "system_prompt":
                        self._count(totals["system_prompts"], checkpoint["bytes"])
                        hits += checkpoint["hits"]
                elif re.fullmatch(r"agentic\.[A-Za-z0-9]{6}", entry.name):
                    if entry.is_symlink() or not entry.is_dir():
                        continue
                    with contextlib.suppress(FileNotFoundError):
                        for frame in entry.iterdir():
                            if frame.suffix in {".dsk", ".dsh"}:
                                info = frame.stat(follow_symlinks=False)
                                if S_ISREG(info.st_mode):
                                    self._count(totals["agentic"], info.st_size)
        except FileNotFoundError:
            pass
        except OSError as error:
            raise Problem(
                "CHECKPOINT_STORAGE_UNAVAILABLE", "Cannot read checkpoint storage.", 503
            ) from error
        checkpoints.sort(key=lambda item: (-item["last_used"], item["name"]))
        return {
            **totals,
            "system_prompt_hits": hits,
            "directory": str(self.directory.absolute()),
            "checkpoints": checkpoints,
            "policy": asdict(self.policy()),
        }

    @staticmethod
    def _count(bucket, size):
        bucket["files"] += 1
        bucket["bytes"] += size

    @staticmethod
    def _read_durable(path):
        try:
            if not S_ISREG(path.stat(follow_symlinks=False).st_mode):
                return None
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as file:
                info = os.fstat(file.fileno())
                if not S_ISREG(info.st_mode):
                    return None
                data = file.read(HEADER.size)
        except FileNotFoundError:
            return None

        metadata = {
            "name": path.name,
            "path": str(path.absolute()),
            "bytes": info.st_size,
            "kind": "unreadable",
            "tokens": None,
            "hits": None,
            "last_used": 0,
        }
        if len(data) == HEADER.size:
            (
                magic,
                quant,
                reason,
                _,
                _,
                tokens,
                hits,
                _,
                _,
                _,
                last_used,
                payload,
                text,
            ) = HEADER.unpack(data)
            if (
                magic == b"KVC\x01"
                and quant in {2, 4, 5, 6, 8}
                and tokens > 0
                and payload > 0
                and HEADER.size + payload + text <= info.st_size
            ):
                metadata.update(
                    kind=REASONS.get(reason, "unspecified"),
                    tokens=tokens,
                    hits=hits,
                    last_used=last_used,
                )
        return metadata
