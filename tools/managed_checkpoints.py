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
# ds4_kvstore.h and ds4_kvstore.c: KVC envelope v1, reason AGENT_SYSTEM.
HEADER = struct.Struct("<4s4B3IB3x3QI")
SYSTEM_PROMPT = 5
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class CachePolicy:
    budget_mib: int | None = None
    minimum_tokens: int | None = None

    @classmethod
    def parse(cls, values):
        if not isinstance(values, dict) or set(values) != {
            "budget_mib",
            "minimum_tokens",
        }:
            raise Problem(
                "CACHE_POLICY_INVALID", "Provide a cache budget and a token threshold."
            )
        budget = values["budget_mib"]
        tokens = values["minimum_tokens"]
        for value, lower, upper in (
            (budget, 1, MAX_BUDGET_MIB),
            (tokens, 1, MAX_MINIMUM_TOKENS),
        ):
            if value is not None and (
                type(value) is not int or not lower <= value <= upper
            ):
                raise Problem(
                    "CACHE_POLICY_INVALID",
                    f"Use a whole number between {lower} and {upper}, or the model default.",
                )
        return cls(budget, tokens)

    def launch_arguments(self, mode):
        arguments = []
        budget = self.budget_mib
        if budget is None and mode == "tiered":
            budget = 8192
        if budget is not None:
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
        policy = CachePolicy.parse(values)
        try:
            atomic_json(self._settings, {"version": 1, **asdict(policy)})
        except OSError as error:
            raise Problem(
                "CACHE_POLICY_UNAVAILABLE", "Cannot save checkpoint settings.", 503
            ) from error
        return asdict(policy)

    def inventory(self):
        totals = {
            key: {"files": 0, "bytes": 0}
            for key in ("durable", "system_prompts", "agentic")
        }
        hits = 0
        try:
            sources = (
                self.directory.iterdir() if not self.directory.is_symlink() else ()
            )
            for entry in sources:
                if re.fullmatch(r"[a-fA-F0-9]{40}\.kv", entry.name):
                    hits += self._read_durable(entry, totals)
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
        return {**totals, "system_prompt_hits": hits, "policy": asdict(self.policy())}

    @staticmethod
    def _count(bucket, size):
        bucket["files"] += 1
        bucket["bytes"] += size

    def _read_durable(self, path, totals):
        try:
            info = path.stat(follow_symlinks=False)
            if not S_ISREG(info.st_mode):
                return 0
            self._count(totals["durable"], info.st_size)
            if info.st_size < HEADER.size:
                return 0
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as file:
                data = file.read(HEADER.size)
            if len(data) != HEADER.size:
                return 0
            magic, quant, reason, _, _, tokens, hits, _, _, _, _, payload, text = (
                HEADER.unpack(data)
            )
            if (
                magic == b"KVC\x01"
                and reason == SYSTEM_PROMPT
                and quant in {2, 4, 5, 6, 8}
                and tokens > 0
                and payload > 0
                and HEADER.size + payload + text <= info.st_size
            ):
                self._count(totals["system_prompts"], info.st_size)
                return hits
        except FileNotFoundError:
            pass
        return 0
