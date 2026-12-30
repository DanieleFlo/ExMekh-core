from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from dotenv import load_dotenv
from exmekh_lib.core.agents.node import DefaultCapabilities

from exmekh_agent.config.agents import DEFAULTS as AGENT_DEFAULTS
from exmekh_agent.config.approvals import (
    DEFAULT_SHELL_DENYLIST,
    normalize_shell_denylist,
)
from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.config.environment import ENVIRONMENT_FIELDS, PERSISTED_FIELDS
from exmekh_agent.config.input_suggestions import DEFAULTS as SUGGESTION_DEFAULTS
from exmekh_agent.config.input_suggestions import LIMITS as SUGGESTION_LIMITS
from exmekh_agent.config.input_suggestions import validate_limit
from exmekh_agent.config.paths import DEFAULT_DATA_DIR, DEFAULT_ENV_PATH
from exmekh_agent.config.provider import (
    DEFAULT_QWEN_IMAGE_MAX_TOKENS,
    QWEN_IMAGE_MAX_TOKEN_LIMIT,
    QWEN_IMAGE_MIN_TOKENS,
)
from exmekh_agent.config.provider import DEFAULTS as PROVIDER_DEFAULTS
from exmekh_agent.config.server import DEFAULTS as SERVER_DEFAULTS
from exmekh_agent.utils.files import atomic_write_text

# Load .env if present in the current working directory or ExMekh Agent root
load_dotenv()

logger = logging.getLogger(__name__)
SHELL_DENYLIST_FILENAME = "bash-denylist.json"


@dataclass
class AppConfig:
    _persistence_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock, init=False, repr=False, compare=False
    )
    # Server / LLM Provider settings
    base_url: str = field(
        default_factory=lambda: os.getenv(
            ENVIRONMENT_FIELDS["base_url"], PROVIDER_DEFAULTS["base_url"]
        )
    )
    api_key: str = field(
        default_factory=lambda: os.getenv(
            ENVIRONMENT_FIELDS["api_key"], PROVIDER_DEFAULTS["api_key"]
        )
    )
    default_model: str = field(
        default_factory=lambda: os.getenv(
            ENVIRONMENT_FIELDS["default_model"], PROVIDER_DEFAULTS["default_model"]
        )
    )
    context_length: int = field(
        default_factory=lambda: int(
            os.getenv(
                ENVIRONMENT_FIELDS["context_length"],
                str(PROVIDER_DEFAULTS["context_length"]),
            )
        )
    )
    server_context_lengths: dict[tuple[str, str], int] = field(default_factory=dict)
    auto_compaction_threshold_percent: int = field(
        default_factory=lambda: int(
            os.getenv(
                ENVIRONMENT_FIELDS["auto_compaction_threshold_percent"],
                str(PROVIDER_DEFAULTS["auto_compaction_threshold_percent"]),
            )
        )
    )
    model_owners: dict[tuple[str, str], str] = field(default_factory=dict)
    _qwen_image_max_tokens: dict[tuple[str, str], int] = field(
        default_factory=dict, init=False
    )
    api_type: str = field(
        default_factory=lambda: os.getenv(
            ENVIRONMENT_FIELDS["api_type"], PROVIDER_DEFAULTS["api_type"]
        )
    )  # "chat_completions" or "responses"
    reasoning_effort: str = field(
        default_factory=lambda: os.getenv(
            ENVIRONMENT_FIELDS["reasoning_effort"],
            PROVIDER_DEFAULTS["reasoning_effort"],
        )
    )  # none, low, medium, xhigh

    include_generated_images_in_context: bool = field(
        default_factory=lambda: (
            os.getenv(
                ENVIRONMENT_FIELDS["include_generated_images_in_context"], "true"
            ).lower()
            in {"1", "true", "yes"}
        )
    )

    # Words suggested while a message is typed
    input_suggestions_enabled: bool = field(
        default_factory=lambda: (
            os.getenv(
                ENVIRONMENT_FIELDS["input_suggestions_enabled"],
                str(SUGGESTION_DEFAULTS["enabled"]).lower(),
            ).lower()
            in {"1", "true", "yes"}
        )
    )
    input_suggestions_min_confidence_percent: int = field(
        default_factory=lambda: int(
            os.getenv(
                ENVIRONMENT_FIELDS["input_suggestions_min_confidence_percent"],
                str(SUGGESTION_DEFAULTS["min_confidence_percent"]),
            )
        )
    )
    input_suggestions_max_words: int = field(
        default_factory=lambda: int(
            os.getenv(
                ENVIRONMENT_FIELDS["input_suggestions_max_words"],
                str(SUGGESTION_DEFAULTS["max_words"]),
            )
        )
    )
    input_suggestions_max_tokens: int = field(
        default_factory=lambda: int(
            os.getenv(
                ENVIRONMENT_FIELDS["input_suggestions_max_tokens"],
                str(SUGGESTION_DEFAULTS["max_tokens"]),
            )
        )
    )

    # Agent settings
    name_hds: str = AGENT_DEFAULTS["name_hds"]
    capabilities_path: str = field(
        default_factory=lambda: str(DefaultCapabilities().capabilities_path)
    )
    work_root: str = field(default_factory=lambda: str(Path.cwd()))
    agent_mode: str = AGENT_DEFAULTS["agent_mode"]  # "deep_agent" or "quick_chat"
    coding_agent_persistent_history: bool = field(
        default_factory=lambda: (
            os.getenv(
                ENVIRONMENT_FIELDS["coding_agent_persistent_history"],
                str(AGENT_DEFAULTS["coding_agent_persistent_history"]).lower(),
            ).lower()
            in {"1", "true", "yes"}
        )
    )

    # Web UI settings
    host: str = field(
        default_factory=lambda: os.getenv(
            ENVIRONMENT_FIELDS["host"], SERVER_DEFAULTS["host"]
        )
    )
    port: int = field(
        default_factory=lambda: int(
            os.getenv(ENVIRONMENT_FIELDS["port"], str(SERVER_DEFAULTS["port"]))
        )
    )
    app_title: str = field(
        default_factory=lambda: os.getenv(
            ENVIRONMENT_FIELDS["app_title"], SERVER_DEFAULTS["app_title"]
        )
    )
    data_dir: Path = field(default_factory=lambda: DEFAULT_DATA_DIR)
    env_path: Path = field(default_factory=lambda: DEFAULT_ENV_PATH)

    def __post_init__(self) -> None:
        self._validate_compaction_threshold(self.auto_compaction_threshold_percent)
        for name in SUGGESTION_LIMITS:
            validate_limit(name, getattr(self, name))

    @staticmethod
    def _validate_compaction_threshold(value: object) -> None:
        if type(value) is not int or not 1 <= value <= 99:
            raise ValueError(app_text("configuration.invalid_compaction_threshold"))

    def save_to_env(self, env_path: Path | None = None) -> bool:
        """Persist settings atomically, reporting failure without changing the old file."""
        env_path = env_path or self.env_path
        lines: list[str] = []
        if env_path.exists():
            try:
                lines = env_path.read_text(encoding="utf-8").splitlines()
            except OSError as error:
                logger.warning(app_text("configuration.read_error"), env_path, error)
                return False

        env_vars = {
            ENVIRONMENT_FIELDS[name]: (
                str(getattr(self, name)).lower()
                if isinstance(getattr(self, name), bool)
                else str(getattr(self, name))
            )
            for name in PERSISTED_FIELDS
        }

        updated_keys: set[str] = set()
        new_lines: list[str] = []
        for line in lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                k = stripped.split("=", 1)[0].strip()
                if k in env_vars:
                    new_lines.append(f"{k}={env_vars[k]}")
                    updated_keys.add(k)
                    continue
            new_lines.append(line)

        for k, v in env_vars.items():
            if k not in updated_keys:
                new_lines.append(f"{k}={v}")

        try:
            atomic_write_text(env_path, "\n".join(new_lines) + "\n")
        except OSError as error:
            logger.warning(app_text("configuration.persist_error"), env_path, error)
            return False
        return True

    @property
    def shell_denylist(self) -> tuple[str, ...]:
        path = self.data_dir / SHELL_DENYLIST_FILENAME
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(entries, list) or any(
                not isinstance(entry, str) or len(entry.splitlines()) > 1
                for entry in entries
            ):
                raise ValueError(app_text("configuration.invalid_shell_denylist"))
        except FileNotFoundError:
            return DEFAULT_SHELL_DENYLIST
        except (OSError, ValueError) as error:
            logger.warning(app_text("configuration.read_error"), path, error)
            return DEFAULT_SHELL_DENYLIST
        return normalize_shell_denylist(entries)

    async def save_shell_denylist(self, text: str) -> bool:
        path = self.data_dir / SHELL_DENYLIST_FILENAME
        entries = normalize_shell_denylist(text.splitlines())

        def persist() -> bool:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text(path, json.dumps(entries, indent=2) + "\n")
            except OSError as error:
                logger.warning(app_text("configuration.persist_error"), path, error)
                return False
            return True

        async with self._persistence_lock:
            return await self._write_settings(persist)

    def set_model_context_length(
        self, model: str, length: int, *, base_url: str | None = None
    ) -> None:
        if model and type(length) is int and length > 0:
            endpoint = self.base_url if base_url is None else base_url
            self.server_context_lengths[self._model_endpoint_key(model, endpoint)] = (
                length
            )

    @staticmethod
    def _model_endpoint_key(model: str, base_url: str) -> tuple[str, str]:
        return base_url.rstrip("/"), model

    def record_provider_model(
        self,
        model: str,
        base_url: str,
        *,
        owner: str,
        context_length: int | None,
        qwen_image_max_tokens: object = None,
    ) -> None:
        """Replace metadata for one model from a successful discovery response."""
        key = self._model_endpoint_key(model, base_url)
        if type(context_length) is int and context_length > 0:
            self.server_context_lengths[key] = context_length
        else:
            self.server_context_lengths.pop(key, None)
        self.set_model_owner(model, owner, base_url)
        self.set_qwen_image_max_tokens(model, base_url, qwen_image_max_tokens)

    def set_model_owner(self, model: str, owner: str, base_url: str) -> None:
        self.model_owners[self._model_endpoint_key(model, base_url)] = owner

    def set_qwen_image_max_tokens(
        self, model: str, base_url: str, tokens: object
    ) -> None:
        key = self._model_endpoint_key(model, base_url)
        if (
            type(tokens) is int
            and QWEN_IMAGE_MIN_TOKENS <= tokens <= QWEN_IMAGE_MAX_TOKEN_LIMIT
        ):
            self._qwen_image_max_tokens[key] = tokens
        else:
            self._qwen_image_max_tokens.pop(key, None)

    def get_qwen_image_max_tokens(self, model: str, base_url: str) -> int:
        return self._qwen_image_max_tokens.get(
            self._model_endpoint_key(model, base_url), DEFAULT_QWEN_IMAGE_MAX_TOKENS
        )

    def is_ds4_model(self, model: str, base_url: str) -> bool:
        return (
            self.model_owners.get(self._model_endpoint_key(model, base_url))
            == PROVIDER_DEFAULTS["ds4_owner"]
        )

    def uses_ds4_qwen_prompt(self, model: str, base_url: str) -> bool:
        return (
            self.is_ds4_model(model, base_url)
            and PROVIDER_DEFAULTS["qwen_name_fragment"] in model.lower()
        )

    def get_context_length(
        self, model: str | None = None, *, base_url: str | None = None
    ) -> int:
        return (
            self.get_server_context_length(
                model or self.default_model, base_url or self.base_url
            )
            or self.context_length
        )

    def get_server_context_length(self, model: str, base_url: str) -> int | None:
        return self.server_context_lengths.get(
            self._model_endpoint_key(model, base_url)
        )

    def select_available_model(self, models: Sequence[str]) -> None:
        """Follow the loaded model in memory; only explicit settings saves persist it."""
        if not models:
            return
        if self.default_model not in models:
            self.default_model = models[0]

    def _apply_updates(self, values: dict[str, object]) -> None:
        threshold = values.get(
            "auto_compaction_threshold_percent", self.auto_compaction_threshold_percent
        )
        self._validate_compaction_threshold(threshold)
        for name in SUGGESTION_LIMITS.keys() & values.keys():
            validate_limit(name, values[name])
        allowed_fields = {item.name for item in fields(self) if item.init}
        for name, value in values.items():
            if name in allowed_fields:
                setattr(self, name, value)

    def update(self, **kwargs: object) -> None:
        """Apply runtime settings and persist synchronously for non-UI callers."""
        self._apply_updates(kwargs)
        self.save_to_env()

    async def update_async(self, **kwargs: object) -> bool:
        """Apply settings on the caller loop; write an independent snapshot in a worker."""
        async with self._persistence_lock:
            self._apply_updates(kwargs)
            snapshot = replace(self)
            return await self._write_settings(snapshot.save_to_env)

    @staticmethod
    async def _write_settings(persist: Callable[[], bool]) -> bool:
        write = asyncio.get_running_loop().run_in_executor(None, persist)
        try:
            return await asyncio.shield(write)
        except asyncio.CancelledError:
            # A cancelled page must not let the next save race the active write.
            await write
            raise


config = AppConfig()
