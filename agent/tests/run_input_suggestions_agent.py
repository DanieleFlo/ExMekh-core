"""Isolated UI with a DS4 provider that returns scripted input suggestions."""

from __future__ import annotations

import asyncio
from typing import Any

from nicegui import app

from exmekh_agent.config import config
from exmekh_agent.exmekh_bridge.agents import agent_runner
from exmekh_agent.main import main

MODEL = "qwen4-35b-a3b"
CONTINUATIONS = {
    "Ciao, come": [(" stai", 0.9), (" oggi", 0.8), (" caro", 0.1)],
    "Ciao, come stai oggi": [("?", 0.9), (" Tutto", 0.9), (" bene", 0.2)],
    "Scrivi una funz": [("ione", 0.9), (" che", 0.8), (" legge", 0.2)],
    "Poco sicuro": [(" forse", 0.2)],
}
requests: list[dict[str, Any]] = []


@app.post("/provider/v1/suggestions")
async def suggestions(payload: dict[str, Any]) -> dict[str, Any]:
    requests.append(payload)
    await asyncio.sleep(0.15)
    tokens = CONTINUATIONS.get(payload["text"].splitlines()[-1], [])
    return {
        "object": "suggestion",
        "tokens": [{"text": text, "probability": p} for text, p in tokens],
        "finish_reason": "threshold" if tokens else "stop",
    }


@app.get("/test/requests")
def recorded() -> list[dict[str, Any]]:
    return requests


async def execute_turn(**kwargs: Any) -> str:
    await asyncio.sleep(1.5)
    kwargs["on_token"]("Done")
    return "Done"


agent_runner.execute_agent_turn_sync = lambda **kwargs: asyncio.run(
    execute_turn(**kwargs)
)
agent_runner.generate_chat_title_sync = lambda text, **kwargs: text[:30]
config.base_url = f"http://127.0.0.1:{config.port}/provider/v1"
config.default_model = MODEL
config.set_model_owner(MODEL, "ds4.c", config.base_url)

if __name__ == "__main__":
    main()
