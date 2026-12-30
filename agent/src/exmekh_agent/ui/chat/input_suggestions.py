"""Show the next words of a draft in grey and let Tab accept them."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path

from nicegui import background_tasks, ui
from nicegui.events import GenericEventArguments

from exmekh_agent.config import config
from exmekh_agent.config.input_suggestions import DEFAULTS
from exmekh_agent.exmekh_bridge.providers.input_suggestions import InputSuggester
from exmekh_agent.ui.resources import presentation_config, render_html

UI_PRESENTATION = presentation_config("controls/input_bar")
INPUT_SUGGESTION_JS_PATH = (
    Path(__file__).parents[1] / "resources" / "js" / "input_suggestion.js"
)


class InputSuggestionOverlay:
    """Relay drafts from one page to the model and its words back to the browser.

    The browser owns what is visible: it alone knows the caret, the current text and
    whether an answer still matches what the user has typed in the meantime.
    """

    def __init__(self, can_suggest: Callable[[], bool]) -> None:
        self._can_suggest = can_suggest
        self._suggester: InputSuggester | None = None
        self._pending: str | None = None
        self._request: asyncio.Task[None] | None = None

    def build(self) -> None:
        self._client = ui.context.client
        ui.add_head_html(
            f"<script>{INPUT_SUGGESTION_JS_PATH.read_text(encoding='utf-8')}</script>"
        )
        ui.html(render_html("shared/input_suggestion.html"), sanitize=False).classes(
            UI_PRESENTATION["build.classes.input_suggestion"]
        ).props(
            UI_PRESENTATION["build.props.input_suggestion"].format(
                debounce_ms=DEFAULTS["debounce_ms"]
            )
        )
        ui.on("exmekh_input_suggestion", self._handle_request)
        self._client.on_delete(self.cancel)

    def cancel(self) -> None:
        self._pending = None
        if self._request:
            self._request.cancel()
            self._request = None

    def _enabled(self) -> bool:
        return (
            config.input_suggestions_enabled
            and self._can_suggest()
            and not self._client.is_deleted
        )

    def _handle_request(self, event: GenericEventArguments) -> None:
        draft = event.args.get("draft") if isinstance(event.args, dict) else None
        if isinstance(draft, str) and draft.strip() and self._enabled():
            if self._suggester is None:
                self._suggester = InputSuggester()
                self._client.on_delete(self._suggester.close)
            # Finish the running answer: it is often still right for the longer draft.
            self._pending = draft
            if self._request is None or self._request.done():
                self._request = background_tasks.create(
                    self._suggest_pending(self._suggester)
                )

    async def _suggest_pending(self, suggester: InputSuggester) -> None:
        while (draft := self._pending) is not None:
            self._pending = None
            words = await suggester.suggest(draft)
            # Another tab may have disabled suggestions while the model was busy.
            if not self._enabled():
                self._pending = None
                return
            if words:
                self._client.run_javascript(
                    "window.__exmekhInputSuggestion.answer("
                    f"{json.dumps(draft)}, {json.dumps(words)})"
                )
