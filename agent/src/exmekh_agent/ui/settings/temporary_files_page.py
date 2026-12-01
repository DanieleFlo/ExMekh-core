"""Inspect staged files by scope and confirm selective cleanup."""

from datetime import UTC, datetime
from functools import partial

from nicegui import ui

from exmekh_agent.state.session_manager import session_manager
from exmekh_agent.state.temp_storage import TempFileInfo
from exmekh_agent.state.temporary_files import TemporaryFiles, TemporaryInventory
from exmekh_agent.ui.navigation.chat_routes import ChatRoutes
from exmekh_agent.ui.resources import ui_text
from exmekh_agent.ui.settings.core_views import (
    STYLES,
    action_button,
    notify_error,
    page,
)
from exmekh_agent.utils.formatting import format_file_size

PAGE_SIZE = 30
QUICK_CHATS = ""
FILE_STATES = ("all", "unused", "saved", "queued", "draft", "recent", "unrecognized")


def _text(key: str, **values: object) -> str:
    return ui_text(f"system_settings.temporary_files_{key}", **values)


async def temporary_files_page(destination: str, *, startup_job: str | None) -> None:
    service = TemporaryFiles(session_manager)
    view = ui.context.client
    chat = ChatRoutes(session_manager).resolve(destination)
    projects = {project.id: project.name for project in session_manager.list_projects()}
    selected = chat.project_id if chat and chat.project_id in projects else QUICK_CHATS
    inventory: TemporaryInventory | None = None
    pending: tuple[str | None, list[TempFileInfo]] | None = None
    revision = 0
    limit = PAGE_SIZE

    with page(
        ui_text("system_settings.temporary_files"),
        _text("description"),
        destination,
        "storage",
        startup_job=startup_job,
    ):
        with ui.row().classes(
            STYLES["classes.w_full_items_center_justify_between_gap_3"]
        ):
            scope = ui.select(
                {QUICK_CHATS: _text("quick"), **projects},
                value=selected,
                label=_text("scope"),
                with_input=len(projects) > 5,
            ).classes(STYLES["classes.w_full_max_w_lg"])
            action_button(ui_text("system_settings.refresh"), lambda: refresh())

        summary = ui.column().classes(STYLES["classes.w_full_gap_1"])
        with ui.row().classes(STYLES["classes.file_filters"]):
            search = ui.input(_text("search"))
            status = ui.select(
                {key: _text(key) for key in FILE_STATES},
                value="all",
                label=_text("filter"),
            )
        listing = ui.column().classes(STYLES["classes.w_full_gap_1"])

        async def refresh() -> None:
            nonlocal inventory, revision
            revision += 1
            request = revision
            inventory = None
            summary.clear()
            listing.clear()
            with summary:
                ui.label(ui_text("system_settings.checking_temporary_files"))
            try:
                result = await service.inventory(scope.value or None)
            except (OSError, ValueError) as error:
                if not view.is_deleted and request == revision:
                    with view:
                        summary.clear()
                        with summary:
                            ui.label(str(error)).classes(
                                STYLES["classes.text_negative"]
                            )
                return
            if view.is_deleted or request != revision:
                return
            inventory = result
            with view:
                render_summary()
                render_files(reset=True)

        def render_summary() -> None:
            summary.clear()
            unused = inventory.unused_files
            with summary:
                ui.label(str(inventory.directory)).classes(STYLES["classes.file_path"])
                ui.label(
                    _text(
                        "summary",
                        count=len(inventory.files),
                        size=format_file_size(
                            sum(item.file.size for item in inventory.files)
                        ),
                        unused=len(unused),
                        unused_size=format_file_size(sum(file.size for file in unused)),
                    )
                )
                ui.label(_text("policy")).classes(STYLES["classes.item_detail"])
                if inventory.busy:
                    ui.label(_text("busy")).props(STYLES["props.role_status"])
                elif unused:
                    action_button(
                        _text("delete_title"),
                        partial(ask_remove, unused),
                        tone="danger",
                    )

        def render_files(*, reset: bool = False) -> None:
            nonlocal limit
            if reset:
                limit = PAGE_SIZE
            listing.clear()
            if inventory is None:
                return
            term = (search.value or "").strip().casefold()
            filtered = [
                item
                for item in inventory.files
                if term in item.file.name.casefold()
                and status.value in ("all", item.use)
            ]
            with listing:
                if not filtered:
                    ui.label(_text("no_match" if inventory.files else "empty"))
                for item in filtered[:limit]:
                    file = item.file
                    with ui.row().classes(STYLES["classes.file_row"]):
                        with ui.column().classes(STYLES["classes.gap_0"]):
                            ui.label(file.name).classes(STYLES["classes.item_title"])
                            ui.label(
                                _text(
                                    "file_detail",
                                    size=format_file_size(file.size),
                                    modified=datetime.fromtimestamp(
                                        file.modified, UTC
                                    ).strftime("%d %b %Y, %H:%M UTC"),
                                )
                            ).classes(STYLES["classes.item_detail"])
                        with ui.row().classes(STYLES["classes.items_center_gap_2"]):
                            label = ui.label(_text(item.use)).classes(
                                STYLES["classes.file_status"]
                            )
                            label.props["data-file-state"] = item.use
                            if inventory.can_remove(item):
                                delete = action_button(
                                    _text("delete"),
                                    partial(ask_remove, [file]),
                                    tone="danger",
                                )
                                delete.props["aria-label"] = (
                                    f"{_text('delete')} {file.name}"
                                )
                if len(filtered) > limit:
                    action_button(_text("show_more"), show_more)

        def show_more() -> None:
            nonlocal limit
            limit += PAGE_SIZE
            render_files()

        def ask_remove(files: list[TempFileInfo]) -> None:
            nonlocal pending
            pending = (scope.value or None, files)
            explanation.set_text(
                _text("delete_one", name=files[0].name)
                if len(files) == 1
                else _text(
                    "delete_many",
                    count=len(files),
                    size=format_file_size(sum(file.size for file in files)),
                )
            )
            confirm.open()

        async def remove() -> None:
            nonlocal pending
            if pending is None:
                return
            scope_id, files = pending
            pending = None
            confirm.close()
            try:
                count, size = await service.remove(scope_id, files)
            except (OSError, ValueError) as error:
                if not view.is_deleted:
                    with view:
                        notify_error(error)
            else:
                if not view.is_deleted:
                    with view:
                        ui.notify(
                            _text("deleted", count=count, size=format_file_size(size))
                            if count
                            else _text("not_deleted")
                        )
            if not view.is_deleted:
                with view:
                    await refresh()

        with ui.dialog() as confirm, ui.card().classes(STYLES["classes.file_dialog"]):
            ui.label(_text("delete_title")).props(STYLES["props.subheading"])
            explanation = ui.label("")
            with ui.row().classes(STYLES["classes.gap_2"]):
                action_button(ui_text("system_settings.keep_files"), confirm.close)
                action_button(_text("delete"), remove, tone="danger")
        scope.on_value_change(lambda: refresh())
        search.on_value_change(lambda: render_files(reset=True))
        status.on_value_change(lambda: render_files(reset=True))
        await refresh()
