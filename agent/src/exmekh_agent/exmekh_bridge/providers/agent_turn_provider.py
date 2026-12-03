"""Bind server checkpoints to the instructions and tools that created them."""

from __future__ import annotations

from hashlib import sha256

from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.provider_response import ProviderResponse
from exmekh_lib.core.models.structured_provider_request import StructuredProviderRequest
from exmekh_lib.core.models.structured_provider_response import (
    StructuredProviderResponse,
)
from exmekh_lib.providers.local import LocalProvider
from exmekh_lib.utils.json import serialize_json
from pydantic import BaseModel


class AgentTurnProvider(LocalProvider):
    """Keep the logical chat ID separate from the server's registry-bound context."""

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
