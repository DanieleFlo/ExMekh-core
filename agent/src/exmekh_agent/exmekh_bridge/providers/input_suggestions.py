"""Ask the loaded DS4 model for the next words of a message being typed."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from types import TracebackType

import httpx
from pydantic import BaseModel, Field, ValidationError

from exmekh_agent.config import config
from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.config.input_suggestions import DEFAULTS
from exmekh_agent.exmekh_bridge.resources import load_prompt

logger = logging.getLogger(__name__)

INSTRUCTIONS = load_prompt("input_suggestion").strip()
REQUEST = app_text("execution.input_suggestions.request")

# A word may join parts with apostrophes or hyphens ("l'altro", "e-mail"). It only
# matches when the predicted text shows where it ends.
_WORD = re.compile(r"\s*\w+(?:['’-]\w+)*(?!\w|['’-]\w|['’-]?$)")
_LAST_WORD = re.compile(r"\s*\w+(?:['’-]\w+)*")
_PUNCTUATION = re.compile(r"\s*[^\w\s]+")
_CLOSING_PUNCTUATION = re.compile(r"[.,;:!?…)\]}»”\"'’]+")


class SuggestedToken(BaseModel):
    text: str
    probability: float = Field(ge=0, le=1)


class SuggestionResponse(BaseModel):
    tokens: list[SuggestedToken]
    finish_reason: str

    def _confidence(self, start: int, end: int) -> float:
        """Multiply probabilities of all tokens overlapping this character span."""
        offset = 0
        probability = 1.0
        for token in self.tokens:
            token_end = offset + len(token.text)
            if offset < end and token_end > start:
                probability *= token.probability
            offset = token_end
        return probability

    def confident_words(self, limits: SuggestionLimits) -> str:
        """Keep complete words at the start of the first line up to the confidence limit."""
        text = "".join(token.text for token in self.tokens)
        line, newline, _ = text.partition("\n")
        complete = self.finish_reason == "stop" or bool(newline)
        position = accepted = words = 0
        while position < len(line):
            word = _WORD.match(line, position)
            if word is None and complete:
                last = _LAST_WORD.match(line, position)
                word = last if last and last.end() == len(line) else None
            unit = word or _PUNCTUATION.match(line, position)
            if (
                unit is None
                or (word and words == limits.max_words)
                or self._confidence(unit.start(), unit.end()) < limits.min_confidence
            ):
                break
            position = unit.end()
            if word:
                words += 1
                accepted = position
            elif words and _CLOSING_PUNCTUATION.fullmatch(unit.group()):
                accepted = position
        return line[:accepted]


@dataclass(frozen=True, slots=True)
class SuggestionLimits:
    min_confidence: float
    max_words: int
    max_tokens: int

    @classmethod
    def from_config(cls) -> SuggestionLimits:
        return cls(
            min_confidence=config.input_suggestions_min_confidence_percent / 100,
            max_words=config.input_suggestions_max_words,
            max_tokens=config.input_suggestions_max_tokens,
        )


def draft_window(draft: str) -> str:
    """Keep the end of a long draft, moving its start rarely so the cache stays valid."""
    excess = len(draft) - DEFAULTS["max_draft_characters"]
    if excess <= 0:
        return draft
    step = DEFAULTS["draft_window_step_characters"]
    return draft[math.ceil(excess / step) * step :].lstrip()


class InputSuggester:
    """Own the HTTP connection used by one page while its user types."""

    def __init__(self) -> None:
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> InputSuggester:
        return self

    async def __aexit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    async def close(self) -> None:
        client, self._client = self._client, None
        if client:
            await client.aclose()

    async def suggest(self, draft: str) -> str:
        """Return the words to append to the draft, or an empty string."""
        base_url, model = config.base_url.rstrip("/"), config.default_model
        text = draft_window(draft.rstrip())
        # Other servers have no endpoint for it and must not receive drafts.
        if (
            not config.input_suggestions_enabled
            or not text
            or not config.is_ds4_model(model, base_url)
        ):
            return ""
        limits = SuggestionLimits.from_config()
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=DEFAULTS["timeout_seconds"])
        try:
            response = await self._client.post(
                f"{base_url}/suggestions",
                headers=(
                    {"Authorization": f"Bearer {config.api_key}"}
                    if config.api_key
                    else {}
                ),
                json={
                    "model": model,
                    "instructions": INSTRUCTIONS,
                    "input": REQUEST,
                    "text": text,
                    "max_tokens": limits.max_tokens,
                    "min_probability": limits.min_confidence,
                },
            )
            if response.status_code != 200:
                # A busy model or an older server only means there is no suggestion.
                return ""
            result = SuggestionResponse.model_validate_json(response.content)
            words = result.confident_words(limits)
        except (httpx.HTTPError, ValidationError) as error:
            logger.debug(app_text("execution.input_suggestions.request_failed"), error)
            return ""
        if draft[-1].isspace():
            # The model continued the text without the space already typed.
            return words.lstrip() if words[:1].isspace() else ""
        return words
