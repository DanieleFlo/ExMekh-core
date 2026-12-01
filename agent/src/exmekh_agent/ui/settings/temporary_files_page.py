"""Inspect staged files by scope and confirm selective cleanup."""

from datetime import UTC, datetime, tzinfo
from functools import partial

from nicegui import ui

from exmekh_agent.state.session_manager import session_manager
from exmekh_agent.state.temp_storage import TempFileInfo
from exmekh_agent.state.temporary_files import (
    TemporaryFile,
    TemporaryFiles,
    TemporaryInventory,
)
from exmekh_agent.ui.navigation.chat_routes import ChatRoutes
from exmekh_agent.ui.resources import ui_text
from exmekh_agent.ui.settings.core_views import (
    STYLES,
    action_button,
    browser_timezone,
    notify_error,
    page,
    path_row,
)
from exmekh_agent.utils.formatting import format_file_size

PAGE_SIZE = 30
ALL_LOCATIONS = "__all__"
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
    inventories: dict[str | None, TemporaryInventory] = {}
    pending: list[tuple[str | None, list[TempFileInfo]]] | None = None
    revision = 0
    limit = PAGE_SIZE
    timezone: tzinfo = UTC

    def scope_project_id(key: str) -> str | None:
        return None if key == QUICK_CHATS else key

    def scope_label(key: str) -> str:
        name = _text("quick") if key == QUICK_CHATS else projects[key]
        inv = inventories.get(scope_project_id(key))
        if inv is None or not inv.unused_files:
            return name
        return _text(
            "location_option",
            name=name,
            unused=len(inv.unused_files),
            size=format_file_size(inv.unused_bytes),
        )

    def scope_options() -> dict[str, str]:
        options = {
            ALL_LOCATIONS: _text("all_locations"),
            QUICK_CHATS: scope_label(QUICK_CHATS),
        }
        for project_id in projects:
            options[project_id] = scope_label(project_id)
        return options

    def selected_scope_keys() -> list[str]:
        return (
            [QUICK_CHATS, *projects] if scope.value == ALL_LOCATIONS else [scope.value]
        )

    def active_entries() -> list[tuple[str, TemporaryInventory, TemporaryFile]]:
        entries = [
            (key, inventories[scope_project_id(key)], item)
            for key in selected_scope_keys()
            if scope_project_id(key) in inventories
            for item in inventories[scope_project_id(key)].files
        ]
        entries.sort(key=lambda entry: -entry[2].file.modified)
        return entries

    with page(
        ui_text("system_settings.temporary_files"),
        _text("description"),
        destination,
        "storage",
        startup_job=startup_job,
    ):
        with ui.column().classes(STYLES["classes.section_surface"]):
            with ui.row().classes(
                STYLES["classes.w_full_items_center_justify_between_gap_3"]
            ):
                scope = (
                    ui.select(
                        scope_options(),
                        value=selected,
                        label=_text("scope"),
                        with_input=len(projects) > 5,
                    )
                    .props(STYLES["props.outlined_dense"])
                    .classes(STYLES["classes.w_full_max_w_lg"])
                )
                action_button(ui_text("system_settings.refresh"), lambda: refresh())

            summary = ui.column().classes(STYLES["classes.w_full_gap_1"])

        with ui.column().classes(STYLES["classes.section_surface"]):
            with ui.row().classes(STYLES["classes.file_filters"]):
                search = ui.input(_text("search")).props(STYLES["props.search_input"])
                status = ui.select(
                    {key: _text(key) for key in FILE_STATES},
                    value="all",
                    label=_text("filter"),
                ).props(STYLES["props.outlined_dense"])
            listing = ui.column().classes(STYLES["classes.w_full_gap_1"])

        async def refresh() -> None:
            nonlocal inventories, revision
            revision += 1
            request = revision
            inventories = {}
            summary.clear()
            listing.clear()
            with summary:
                ui.label(ui_text("system_settings.checking_temporary_files"))
            try:
                loaded = await service.inventories([None, *projects])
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
            inventories = loaded
            with view:
                scope.set_options(scope_options(), value=scope.value)
                render_summary()
                render_files(reset=True)

        def render_summary() -> None:
            summary.clear()
            if not inventories:
                return
            is_all = scope.value == ALL_LOCATIONS
            project_ids = [
                scope_project_id(key)
                for key in selected_scope_keys()
                if scope_project_id(key) in inventories
            ]
            scoped = [inventories[pid] for pid in project_ids]
            removable_batches = [
                (pid, inventories[pid].removable_files)
                for pid in project_ids
                if inventories[pid].removable_files
            ]
            removable_files = [file for _, files in removable_batches for file in files]
            total_count = sum(len(inv.files) for inv in scoped)
            total_size = sum(inv.total_bytes for inv in scoped)
            unused_count = sum(len(inv.unused_files) for inv in scoped)
            unused_size = sum(inv.unused_bytes for inv in scoped)
            any_busy = any(inv.busy for inv in scoped)
            with summary:
                if is_all:
                    ui.label(
                        _text("all_locations_directory", count=len(scoped))
                    ).classes(STYLES["classes.file_path"])
                elif scoped:
                    path_row(str(scoped[0].directory))
                ui.label(
                    _text(
                        "summary",
                        count=total_count,
                        size=format_file_size(total_size),
                        unused=unused_count,
                        unused_size=format_file_size(unused_size),
                    )
                )
                ui.label(_text("policy")).classes(STYLES["classes.item_detail"])
                if any_busy:
                    ui.label(_text("busy")).props(STYLES["props.role_status"])
                if removable_files:
                    action_button(
                        _text(
                            "delete_unused",
                            count=len(removable_files),
                            size=format_file_size(
                                sum(file.size for file in removable_files)
                            ),
                        ),
                        partial(ask_remove, removable_batches),
                        tone="danger",
                    )

        def clear_filters() -> None:
            search.value = ""
            status.value = "all"
            render_files(reset=True)

        def render_files(*, reset: bool = False) -> None:
            nonlocal limit
            if reset:
                limit = PAGE_SIZE
            listing.clear()
            if not inventories:
                return
            entries = active_entries()
            term = (search.value or "").strip().casefold()
            filtered = [
                entry
                for entry in entries
                if term in entry[2].file.name.casefold()
                and status.value in ("all", entry[2].use)
            ]
            is_all = scope.value == ALL_LOCATIONS
            with listing:
                if not filtered:
                    ui.label(_text("no_match" if entries else "empty"))
                    if entries and (term or status.value != "all"):
                        action_button(_text("clear_filters"), clear_filters)
                for key, inv, item in filtered[:limit]:
                    file = item.file
                    modified = datetime.fromtimestamp(file.modified, timezone).strftime(
                        "%d %b %Y, %H:%M %Z"
                    )
                    location = _text("quick") if key == QUICK_CHATS else projects[key]
                    detail = (
                        _text(
                            "file_detail_with_location",
                            location=location,
                            size=format_file_size(file.size),
                            modified=modified,
                        )
                        if is_all
                        else _text(
                            "file_detail",
                            size=format_file_size(file.size),
                            modified=modified,
                        )
                    )
                    with ui.row().classes(STYLES["classes.file_row"]):
                        with ui.column().classes(STYLES["classes.gap_0"]):
                            ui.label(file.name).classes(STYLES["classes.item_title"])
                            ui.label(detail).classes(STYLES["classes.item_detail"])
                        with ui.row().classes(STYLES["classes.items_center_gap_2"]):
                            label = ui.label(_text(item.use)).classes(
                                STYLES["classes.file_status"]
                            )
                            label.props["data-file-state"] = item.use
                            if inv.can_remove(item):
                                delete = action_button(
                                    _text("delete"),
                                    partial(
                                        ask_remove, [(scope_project_id(key), [file])]
                                    ),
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

        def ask_remove(batches: list[tuple[str | None, list[TempFileInfo]]]) -> None:
            nonlocal pending
            pending = batches
            files = [file for _, group in batches for file in group]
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
            batches = pending
            pending = None
            confirm.close()
            try:
                total_count, total_size = await service.remove_many(batches)
            except (OSError, ValueError) as error:
                if not view.is_deleted:
                    with view:
                        notify_error(error)
            else:
                if not view.is_deleted:
                    with view:
                        ui.notify(
                            _text(
                                "deleted",
                                count=total_count,
                                size=format_file_size(total_size),
                            )
                            if total_count
                            else _text("not_deleted")
                        )
            if not view.is_deleted:
                with view:
                    await refresh()

        async def set_browser_timezone() -> None:
            nonlocal timezone
            timezone = await browser_timezone()
            if not view.is_deleted and inventories:
                with view:
                    render_files()

        with ui.dialog() as confirm, ui.card().classes(STYLES["classes.file_dialog"]):
            ui.label(_text("delete_title")).props(STYLES["props.subheading"])
            explanation = ui.label("")
            with ui.row().classes(STYLES["classes.gap_2"]):
                action_button(ui_text("system_settings.keep_files"), confirm.close)
                action_button(_text("delete"), remove, tone="danger")

        def on_scope_change() -> None:
            render_summary()
            render_files(reset=True)

        scope.on_value_change(lambda _: on_scope_change())
        search.on_value_change(lambda _: render_files(reset=True))
        status.on_value_change(lambda _: render_files(reset=True))
        ui.timer(0, set_browser_timezone, once=True)
        await refresh()
