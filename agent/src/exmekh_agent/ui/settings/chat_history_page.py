"""Browse and export persisted Client conversations."""

import asyncio
from functools import partial

from nicegui import ui
from nicegui.client import Client

from exmekh_agent.exmekh_bridge.models import ChatSession
from exmekh_agent.state.session_manager import session_manager
from exmekh_agent.ui.navigation.chat_routes import ChatRoutes
from exmekh_agent.ui.resources import ui_text
from exmekh_agent.ui.settings.core_views import (
    STYLES,
    action_button,
    action_link,
    notify_error,
    page,
)

RECORDS_PER_PAGE = 12


def chat_history_page(destination: str, *, startup_job: str | None) -> None:
    with page(
        ui_text("system_settings.chat_history"),
        ui_text("system_settings.conversation_records_description"),
        destination,
        "chat-history",
        startup_job=startup_job,
    ):
        _conversation_records(ui.context.client)


def _conversation_records(view: Client) -> None:
    routes = ChatRoutes(session_manager)
    records = [
        session
        for session in session_manager.list_sessions_sorted()
        if not session.is_empty
    ]
    limit = RECORDS_PER_PAGE

    async def download(session: ChatSession) -> None:
        try:
            content = await asyncio.to_thread(
                session_manager.read_conversation_record, session.id
            )
        except (OSError, ValueError) as error:
            if not view.is_deleted:
                with view:
                    notify_error(error)
            return
        if not view.is_deleted:
            with view:
                ui.download.content(
                    content, f"{session.id}.json", media_type="application/json"
                )

    def render() -> None:
        rows.clear()
        term = (search.value or "").strip().casefold() if search else ""
        matches = [session for session in records if term in session.title.casefold()]
        with rows:
            if not matches:
                ui.label(
                    ui_text(
                        "system_settings.no_matching_records"
                        if records
                        else "system_settings.no_records"
                    )
                )
            for session in matches[:limit]:
                project = session_manager.get_project(session.project_id)
                with ui.row().classes(STYLES["classes.file_row"]):
                    with ui.column().classes(STYLES["classes.gap_0"]):
                        ui.label(session.title).classes(STYLES["classes.item_title"])
                        ui.label(
                            ui_text(
                                "system_settings.conversation_record_detail",
                                location=project.name
                                if project
                                else ui_text("system_settings.temporary_files_quick"),
                                checkpoints=session.saved_context_count(),
                                children=session.subagent_count,
                            )
                        ).classes(STYLES["classes.item_detail"])
                    with ui.row().classes(STYLES["classes.gap_2"]):
                        action_link(
                            ui_text("system_settings.open_chat"),
                            routes.path_for(session),
                        )
                        action_button(
                            ui_text("system_settings.download_record"),
                            partial(download, session),
                        )
            if len(matches) > limit:
                action_button(ui_text("system_settings.more_records"), show_more)

    def filter_records() -> None:
        nonlocal limit
        limit = RECORDS_PER_PAGE
        render()

    def show_more() -> None:
        nonlocal limit
        limit += RECORDS_PER_PAGE
        render()

    with ui.column().classes(STYLES["classes.section_surface"]):
        ui.label(str(session_manager.storage_dir)).classes(STYLES["classes.file_path"])
        search = None
        if records:
            search = ui.input(ui_text("system_settings.search_records")).classes(
                STYLES["classes.w_full_max_w_lg"]
            )
            search.on_value_change(filter_records)
        rows = ui.column().classes(STYLES["classes.w_full_gap_1"])
        render()
