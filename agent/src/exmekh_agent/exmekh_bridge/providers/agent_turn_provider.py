"""Bind server checkpoints to the instructions and tools that created them."""

from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256
from uuid import uuid4

from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.provider_response import ProviderResponse
from exmekh_lib.core.models.structured_provider_request import StructuredProviderRequest
from exmekh_lib.core.models.structured_provider_response import (
    StructuredProviderResponse,
)
from exmekh_lib.providers.local import LocalProvider
from exmekh_lib.tokenizers.qwen import QwenTokenizer
from exmekh_lib.utils.json import serialize_json
from pydantic import BaseModel

from exmekh_agent.config import config
from exmekh_agent.config.storage import DEFAULTS as STORAGE_DEFAULTS
from exmekh_agent.exmekh_bridge.providers.output_ids import OutputIdSequence
from exmekh_agent.state.chat_store import ChatStore


class AgentTurnProvider(LocalProvider):
    """Keep the logical chat ID separate from the server's registry-bound context."""

    _output_ids: OutputIdSequence | None = None
    _retained_output_ids: frozenset[str] = frozenset()
    _replayed_skill_frames: frozenset[str] = frozenset()

    def retain_output_ids(self, output_ids: Iterable[str]) -> None:
        self._retained_output_ids = frozenset(output_ids)
        self._output_ids = None

    def replay_skill_frames(self, opening_call_ids: Iterable[str]) -> None:
        """Close restored skill frames using the supplied caller transcript."""
        self._replayed_skill_frames = frozenset(opening_call_ids)

    def generate_id(self) -> str:
        if self._output_ids is None:
            tokenizer = self.get_tokenizer()
            if not isinstance(tokenizer, QwenTokenizer):
                return uuid4().hex
            data_dir = config.data_dir
            chats = data_dir / STORAGE_DEFAULTS["chats_directory"]
            self._output_ids = OutputIdSequence(
                data_dir / "output_ids.sqlite3",
                tokenizer.get_id_vocabulary(),
                self._retained_output_ids,
                lambda: ChatStore(chats).retained_output_ids(),
            )
        return self._output_ids.next_id()

    def call(self, request: ProviderRequest) -> ProviderResponse:
        return super().call(self._with_server_context(request))

    def call_structured[ResponseModel: BaseModel](
        self, request: StructuredProviderRequest[ResponseModel]
    ) -> StructuredProviderResponse[ResponseModel]:
        return super().call_structured(self._with_server_context(request))

    def _with_server_context[Request: ProviderRequest](
        self, request: Request
    ) -> Request:
        extra = request.get_extra() or {}
        agentic = extra.get("agentic")
        if not isinstance(agentic, dict) or not agentic.get("agent_context_id"):
            return request
        if (
            agentic.get("operation") == "return"
            and agentic.get("skill_call_id") in self._replayed_skill_frames
        ):
            # A restored client frame has no server checkpoint for this branch.
            # The request carries the original caller and the compacted skill output.
            agentic = {
                key: value
                for key, value in agentic.items()
                if key not in {"operation", "skill_call_id"}
            }
        first = request.get_messages()[0]
        system = first.message_dump() if first.get_role_name() == "system" else None
        schemas = self.get_tools_text(request.get_tools())
        version = sha256(serialize_json((system, schemas)).encode()).hexdigest()[:32]
        return request.with_extra(
            {
                **extra,
                "agentic": {
                    **agentic,
                    "agent_context_id": f"{agentic['agent_context_id']}:{version}",
                },
            }
        )
