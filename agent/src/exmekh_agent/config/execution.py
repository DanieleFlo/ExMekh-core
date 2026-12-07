"""Defaults and policy for execution."""

from dataclasses import dataclass
from typing import Any

from exmekh_lib.core.models.reasoning_effort import (
    ReasoningEffortLMH,
    ReasoningEffortLMX,
)

from exmekh_agent.config.catalogs import message, settings

DEFAULTS = settings("execution")


@dataclass(frozen=True, slots=True)
class TitleGenerationSettings:
    """Own title sampling, normalization and deterministic fallback policy."""

    fallback_max_characters: int
    temperature: float
    max_output_tokens: int
    reasoning_effort: str
    trim_characters: str
    timeout_seconds: float = DEFAULTS["chat_title"]["timeout_seconds"]

    def fallback(self, prompt: str) -> str:
        clean = prompt.strip().replace("\n", " ")
        shortened = clean[: self.fallback_max_characters]
        if len(clean) > self.fallback_max_characters:
            shortened += message("execution.agent_runner.title_ellipsis")
        return shortened

    def normalize(self, title: str) -> str:
        return title.strip().strip(self.trim_characters)

    def request_extra(self, api_type: str) -> dict[str, Any]:
        sampling: dict[str, Any] = {"temperature": self.temperature}
        if api_type == "responses":
            sampling.update(
                max_output_tokens=self.max_output_tokens,
                reasoning={"effort": self.reasoning_effort},
            )
        else:
            sampling.update(
                max_tokens=self.max_output_tokens,
                reasoning_effort=self.reasoning_effort,
            )
        return sampling


TITLE_GENERATION = TitleGenerationSettings(**DEFAULTS["chat_title"])


# LMX takes precedence for the values accepted by both framework types.
_REASONING_EFFORTS = {
    effort.value: effort for effort in (*ReasoningEffortLMH, *ReasoningEffortLMX)
}


def reasoning_effort_options() -> tuple[str, ...]:
    return tuple(_REASONING_EFFORTS)


def normalize_reasoning_effort(value: str | None) -> str:
    """Normalize configured reasoning effort aliases (including Qwen4 'off')."""
    if not value:
        return ""
    normalized = value.strip().lower()
    return "none" if normalized == "off" else normalized


def is_thinking_enabled(value: str | None) -> bool:
    """Return whether a reasoning effort setting enables model thinking."""
    return normalize_reasoning_effort(value) != "none"


def parse_reasoning_effort(
    value: str | None,
) -> ReasoningEffortLMH | ReasoningEffortLMX | None:
    normalized = normalize_reasoning_effort(value)
    return _REASONING_EFFORTS.get(normalized) if normalized else None
