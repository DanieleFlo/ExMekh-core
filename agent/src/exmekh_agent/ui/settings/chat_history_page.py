"""Browse and export persisted Client conversations."""

import asyncio
from datetime import UTC, datetime, tzinfo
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
    browser_timezone,
    notify_error,
    page,
    path_row,
)

RECORDS_PER_PAGE = 12
ALL_LOCATIONS = "__all__"
QUICK_CHATS = ""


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
    projects = {project.id: project.name for project in session_manager.list_projects()}
    quick_label = ui_text("system_settings.temporary_files_quick")
    limit = RECORDS_PER_PAGE
    timezone: tzinfo = UTC
    details: list[tuple[ChatSession, ui.label]] = []

    def location_name(session: ChatSession) -> str:
        return projects.get(session.project_id or "") or quick_label

    def detail_text(session: ChatSession) -> str:
        updated = datetime.fromtimestamp(session.updated_at, timezone)
        return ui_text(
            "system_settings.chat_history_detail",
            location=location_name(session),
            messages=session.message_count,
            updated=updated.strftime("%d %b %Y, %H:%M"),
            checkpoints=session.saved_context_count(),
            children=session.subagent_count,
        )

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

    def clear_filters() -> None:
        search.value = ""
        location_filter.value = ALL_LOCATIONS
        filter_records()

    def render() -> None:
        details.clear()
        rows.clear()
        term = (search.value or "").strip().casefold() if search else ""
        selected_location = location_filter.value if location_filter else ALL_LOCATIONS
        matches = [
            session
            for session in records
            if (
                selected_location == ALL_LOCATIONS
                or (selected_location == QUICK_CHATS and session.project_id is None)
                or session.project_id == selected_location
            )
            and (
                not term
                or term in session.title.casefold()
                or term in location_name(session).casefold()
            )
        ]
        shown_items = matches[:limit]
        if count_label is not None:
            count_label.set_text(
                ui_text(
                    "system_settings.chat_history_count",
                    shown=len(shown_items),
                    total=len(matches),
                )
            )
            count_label.set_visibility(bool(matches))
        with rows:
            if not matches:
                ui.label(
                    ui_text(
                        "system_settings.no_matching_records"
                        if records
                        else "system_settings.no_records"
                    )
                )
                if records and (term or selected_location != ALL_LOCATIONS):
                    action_button(
                        ui_text("system_settings.chat_history_clear_filters"),
                        clear_filters,
                    )
            for session in shown_items:
                with ui.row().classes(STYLES["classes.file_row"]):
                    with ui.column().classes(STYLES["classes.gap_0"]):
                        ui.label(session.title).classes(STYLES["classes.item_title"])
                        detail = ui.label(detail_text(session)).classes(
                            STYLES["classes.item_detail"]
                        )
                        details.append((session, detail))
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

    async def set_browser_timezone() -> None:
        nonlocal timezone
        timezone = await browser_timezone()
        if not view.is_deleted:
            with view:
                # Keep the original controls alive while a click is in flight.
                for session, label in details:
                    label.set_text(detail_text(session))

    with ui.column().classes(STYLES["classes.section_surface"]):
        path_row(str(session_manager.storage_dir))
        search = None
        location_filter = None
        count_label = None
        if records:
            location_options = {
                ALL_LOCATIONS: ui_text("system_settings.chat_history_all_locations"),
                QUICK_CHATS: quick_label,
                **projects,
            }
            with ui.row().classes(STYLES["classes.file_filters"]):
                search = ui.input(ui_text("system_settings.search_records")).props(
                    STYLES["props.search_input"]
                )
                location_filter = ui.select(
                    location_options,
                    value=ALL_LOCATIONS,
                    label=ui_text("system_settings.chat_history_location"),
                ).props(STYLES["props.outlined_dense"])
            search.on_value_change(lambda _: filter_records())
            location_filter.on_value_change(lambda _: filter_records())
            count_label = (
                ui.label("")
                .classes(STYLES["classes.item_detail"])
                .props(STYLES["props.role_status"])
            )
        rows = ui.column().classes(STYLES["classes.w_full_gap_1"])
        render()
    if records:
        ui.timer(0, set_browser_timezone, once=True)
