from __future__ import annotations

import asyncio
import os

from nicegui import ui

from exmekh_agent.exmekh_bridge.agents.collector import TurnStreamCollector
from exmekh_agent.exmekh_bridge.models import ContextUsageSummary
from exmekh_agent.state.active_turns import active_turns
from exmekh_agent.state.session_manager import session_manager
from exmekh_agent.ui.chat.chat_view import ChatViewComponent
from exmekh_agent.ui.chat.input_bar import InputBarComponent
from exmekh_agent.ui.styles import load_css
from tests.interface_sample import interface_session


@ui.page("/")
def index():
    session = interface_session()
    session_manager.sessions[session.id] = session
    session_manager.current_session_id = session.id
    load_css()
    with ui.column().classes("w-full h-screen"):
        view = ChatViewComponent(lambda _: None)
        view.build()
        ui.button("Show child", on_click=lambda: view.show_sub_agent("child"))

        def start_partial_response():
            collector = TurnStreamCollector()
            collector.append_token("Partial response")
            task = asyncio.create_task(asyncio.sleep(60))
            active_turns.start(session.id, task, collector, started_at=0)
            view.start_assistant_stream()
            view.restore_stream_snapshot(collector.snapshot_message())

        ui.button("Start partial response", on_click=start_partial_response)
        composer = InputBarComponent(on_send=lambda _: None, on_stop=lambda: None)
        composer.build()
        composer.update_context_info(
            ContextUsageSummary(
                "qwen4-35b-a3b",
                7100,
                131072,
                estimated=False,
                input_tokens=7000,
                system_prompt_tokens=1250,
                output_tokens=100,
                cached_tokens=3000,
                image_tokens=80,
            )
        )


if __name__ == "__main__":
    ui.run(
        host="127.0.0.1",
        port=int(os.environ["EXMEKH_AGENT_PORT"]),
        reload=False,
        show=False,
        title="Interface test",
    )
