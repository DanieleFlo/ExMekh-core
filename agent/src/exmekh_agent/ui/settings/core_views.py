"""Shared settings layout, model rows and activity rendering."""

from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from datetime import UTC, tzinfo
from functools import partial
from itertools import groupby
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from nicegui import ui
from nicegui.events import ClickEventArguments, Handler

from exmekh_agent.exmekh_bridge.providers.core_management import (
    CoreClient,
    CoreJob,
    CoreProblem,
    CoreStatus,
    connect_core,
)
from exmekh_agent.ui.navigation.header import ThemeSwitch
from exmekh_agent.ui.resources import presentation_config, render_html, ui_text
from exmekh_agent.ui.settings.core_navigation import (
    FEATURES,
    SETTINGS,
    SETTINGS_GROUP_LABELS,
    SETTINGS_GROUPS,
    STEPS,
    activity_link,
    route,
    settings_group,
)
from exmekh_agent.ui.styles import load_css
from exmekh_agent.utils.formatting import format_file_size

STYLES = presentation_config("controls/system_pages")
ActionTone = Literal["neutral", "accent", "positive", "caution", "danger"]
ConnectionState = Literal["checking", "connected", "unavailable", "external"]
PHASES = {
    "checking_profile": ui_text("system_settings.checking_saved_profile"),
    "queued": ui_text("system_settings.queued"),
    "downloading": ui_text("system_settings.downloading"),
    "verifying": ui_text("system_settings.verifying_checksum"),
    "preparing_assets": ui_text("system_settings.preparing_model_assets"),
    "building_worker": ui_text("system_settings.building_the_native_server"),
    "draining": ui_text("system_settings.waiting_for_active_requests"),
    "opening_model": ui_text("system_settings.opening_model_weights"),
    "registering_image": ui_text("system_settings.startup_register_image"),
    "registering_embeddings": ui_text("system_settings.startup_register_embeddings"),
    "initializing_runtime": ui_text(
        "system_settings.initializing_the_inference_session"
    ),
    "rolling_back": ui_text("system_settings.restoring_the_previous_profile"),
    "completed": ui_text("system_settings.completed"),
}


def action_link(label: str, target: str, *, tone: ActionTone = "neutral") -> ui.link:
    """Style a settings link as an action while preserving its destination."""
    return (
        ui.link(label, target)
        .classes(STYLES["classes.control"])
        .props(f"data-tone={tone}")
    )


def action_button(
    label: str,
    on_click: Handler[ClickEventArguments] | None = None,
    *,
    tone: ActionTone = "neutral",
    icon: str | None = None,
) -> ui.button:
    return (
        ui.button(label, on_click=on_click, color=None, icon=icon)
        .props(STYLES["props.unelevated_no_caps"])
        .classes(STYLES["classes.control"])
        .props(f"data-tone={tone}")
    )


def primary_button(
    label: str,
    on_click: Handler[ClickEventArguments] | None = None,
    *,
    icon: str | None = None,
) -> ui.button:
    return (
        ui.button(label, on_click=on_click, icon=icon)
        .props(STYLES["props.unelevated_no_caps"])
        .classes(STYLES["classes.primary"])
    )


def copy_text(
    value: str, feedback_key: str = "system_settings.copied_to_clipboard"
) -> None:
    ui.clipboard.write(value)
    ui.notify(ui_text(feedback_key), type="positive")


def subheading(text: str) -> ui.label:
    return (
        ui.label(text)
        .props(STYLES["props.subheading"])
        .classes(STYLES["classes.font_medium"])
    )


def path_row(path: str) -> None:
    with ui.row().classes(STYLES["classes.path_row"]):
        ui.label(path).classes(STYLES["classes.file_path"])
        action_button(
            ui_text("system_settings.copy_path"),
            partial(copy_text, path, "system_settings.path_copied"),
            icon=STYLES["props.copy_icon"],
        )


def unsaved_badge() -> ui.label:
    badge = (
        ui.label(ui_text("system_settings.unsaved_changes"))
        .classes(STYLES["classes.unsaved_badge"])
        .props(STYLES["props.role_status"])
    )
    badge.set_visibility(False)
    return badge


class DirtyTracker:
    """Own unsaved-changes detection and badge visibility for a settings form."""

    def __init__(self, snapshot: Callable[[], object]) -> None:
        self._snapshot = snapshot
        self._saved = snapshot()
        self._badge: ui.label | None = None

    def build_badge(self) -> ui.label:
        self._badge = unsaved_badge()
        self.sync()
        return self._badge

    def bind(self, *controls) -> None:
        for control in controls:
            control.on_value_change(lambda _: self.sync())

    def sync(self) -> None:
        if self._badge is not None:
            self._badge.set_visibility(self._snapshot() != self._saved)

    def mark_saved(self, value: object = ...) -> None:
        self._saved = self._snapshot() if value is ... else value
        self.sync()


async def browser_timezone() -> tzinfo:
    try:
        name = await ui.run_javascript(
            "Intl.DateTimeFormat().resolvedOptions().timeZone"
        )
        return ZoneInfo(name)
    except (TimeoutError, TypeError, ValueError, ZoneInfoNotFoundError):
        return UTC


@contextmanager
def _core_frame(
    destination: str,
    *,
    group: str,
    show_back: bool = True,
    startup_job: str | None = None,
    connection_state: ConnectionState | None = None,
):
    load_css()
    ui.add_body_html(
        render_html(
            "settings/navigation_loading.html",
            chat_label=ui_text("chat.page_controller.loading_conversation"),
            settings_label=ui_text("system_settings.loading_settings"),
        )
    )
    ui.dark_mode().enable()
    client_view = ui.context.client
    with ui.element("section").classes(STYLES["classes.console"]):
        with ui.element("header").classes(STYLES["classes.topbar"]):
            with ui.row().classes(STYLES["classes.brand"]):
                ui.label(ui_text("system_settings.exmekh_agent"))
                badge = (
                    ui.label("")
                    .classes(STYLES["classes.status"])
                    .props(STYLES["props.role_status"])
                )
                if connection_state is not None:
                    show_connection(badge, connection_state)
                else:
                    show_connection(badge, "checking")

                    async def refresh_connection_badge() -> None:
                        connection = await connect_core()
                        if client_view.is_deleted:
                            return
                        with client_view:
                            show_connection(badge, connection.badge_state)

                    ui.timer(0, refresh_connection_badge, once=True)
            back = None
            with ui.row().classes(STYLES["classes.topbar_actions"]):
                ThemeSwitch()
                if show_back:
                    target = (
                        activity_link(destination, startup_job, follow=True)
                        if startup_job is not None
                        else destination
                    )
                    key = (
                        "back_to_activity"
                        if startup_job is not None
                        else "back_to_chat"
                    )
                    back = ui.link(ui_text(f"system_settings.{key}"), target).classes(
                        STYLES["classes.header_link"]
                    )
        label = ui_text("system_settings.settings_groups")
        with (
            ui.element("nav")
            .classes(STYLES["classes.settings_tabs"])
            .props(f'aria-label="{label}"')
        ):
            for key, sections in SETTINGS_GROUPS.items():
                link = ui.link(
                    SETTINGS_GROUP_LABELS[key],
                    route(
                        f"/settings/{sections[0]}", destination, startup_job=startup_job
                    ),
                )
                if key == group:
                    link.props(STYLES["props.aria_current_page"])
        yield badge, back


def _setup_navigation(step: str, targets: dict[str, str]) -> dict[str, ui.link]:
    links = {}
    with ui.element("div").classes(STYLES["classes.setup_branch"]):
        with ui.row().classes(STYLES["classes.setup_parent"]):
            parent = ui.label(SETTINGS["profile"])
            ui.icon(STYLES["icons.collapse_profile"]).props(
                STYLES["props.decorative_icon"]
            )
        with (
            ui.element("div")
            .classes(STYLES["classes.setup_steps"])
            .props(f'role=group aria-labelledby="{parent.html_id}"')
        ):
            for key, label in STEPS.items():
                if key == step:
                    ui.label(label).props(STYLES["props.aria_current_step"])
                elif target := targets.get(key):
                    links[key] = ui.link(label, target)
                else:
                    ui.label(label).props(STYLES["props.aria_disabled"])
    return links


@contextmanager
def page(
    title: str,
    subtitle: str,
    destination: str,
    section: str | None = None,
    *,
    setup_step: str | None = None,
    setup_links: dict[str, str] | None = None,
    show_back: bool = True,
    startup_job: str | None = None,
    connection_state: ConnectionState | None = None,
):
    group = settings_group(section) if section else "server"
    links = {}
    with _core_frame(
        destination,
        group=group,
        show_back=show_back,
        startup_job=startup_job,
        connection_state=connection_state,
    ) as (badge, back):
        with ui.element("div").classes(STYLES["classes.settings_layout"]):
            navigation_label = ui_text("system_settings.settings_sections")
            with (
                ui.element("nav")
                .classes(STYLES["classes.settings_navigation"])
                .props(f'aria-label="{navigation_label}"')
            ):
                for key in SETTINGS_GROUPS[group]:
                    if key == "profile":
                        if setup_step:
                            links = _setup_navigation(setup_step, setup_links or {})
                        else:
                            with (
                                ui.link(
                                    target=route(
                                        "/settings/profile",
                                        destination,
                                        startup_job=startup_job,
                                    )
                                )
                                .classes(STYLES["classes.setup_parent"])
                                .props(STYLES["props.aria_collapsed"])
                            ):
                                ui.label(SETTINGS[key])
                                ui.icon(STYLES["icons.expand_profile"]).props(
                                    STYLES["props.decorative_icon"]
                                )
                    elif key == section:
                        ui.label(SETTINGS[key]).props(STYLES["props.aria_current_page"])
                    else:
                        ui.link(
                            SETTINGS[key],
                            route(
                                f"/settings/{key}", destination, startup_job=startup_job
                            ),
                        )
            with ui.column().classes(STYLES["classes.settings_body"]):
                if title:
                    with ui.column().classes(STYLES["classes.w_full_gap_1"]):
                        ui.label(title).classes(STYLES["classes.heading"]).props(
                            STYLES["props.heading"]
                        )
                        if subtitle:
                            ui.label(subtitle).classes(STYLES["classes.subtitle"])
                yield links, badge, back


def show_connection(badge: ui.label, state: ConnectionState) -> None:
    key = {
        "checking": "connecting_to_core",
        "connected": "core_connected",
        "unavailable": "core_disconnected",
        "external": "external_provider",
    }[state]
    badge.set_text(ui_text(f"system_settings.{key}"))
    badge.props["data-state"] = state


def block(title: str, detail: str = "") -> None:
    with ui.column().classes(STYLES["classes.gap_0"]):
        ui.label(title).classes(STYLES["classes.font_medium"])
        if detail:
            ui.label(detail).classes(
                STYLES["classes.text_sm_opacity_75_whitespace_normal_break_words"]
            )


def fact(title: str, value: str) -> None:
    with ui.row().classes(
        STYLES[
            "classes.w_full_items_baseline_justify_between_gap_2_border_b_border_zinc_600"
        ]
    ):
        ui.label(title).classes(STYLES["classes.opacity_75"])
        ui.label(value).classes(STYLES["classes.font_medium_break_all"])


def notify_error(error: Exception) -> None:
    ui.notify(str(error), type="negative", close_button=True)


def whole_number(value: str | None) -> int | None:
    try:
        number = float(value or "")
    except ValueError:
        return None
    return int(number) if number.is_integer() else None


def inference_activity(
    client: CoreClient, initial: CoreStatus, *, on_busy=None
) -> None:
    with ui.column().classes(STYLES["classes.w_full_gap_1"]) as panel:
        message = ui.label("").props(STYLES["props.role_status"])

        async def stop() -> None:
            button.disable()
            try:
                await client.stop_inference()
                await refresh()
            except CoreProblem as error:
                notify_error(error)
                button.enable()

        button = action_button(
            ui_text("system_settings.stop_active_requests"), stop, tone="caution"
        )

    def render(status: CoreStatus) -> None:
        busy = status.active_requests > 0
        panel.set_visibility(busy)
        if busy:
            key = "stopping_requests" if status.stopping_requests else "active_requests"
            message.set_text(
                ui_text(f"system_settings.{key}", count=status.active_requests)
            )
            button.set_enabled(status.stopping_requests < status.active_requests)
        if on_busy:
            on_busy(busy)

    async def refresh() -> None:
        try:
            render(await client.status())
        except CoreProblem:
            pass

    render(initial)
    ui.timer(1.5, refresh, immediate=False)


def timespan(seconds: float | int | None) -> str:
    value = max(0, int(seconds or 0))
    mins, secs = divmod(value, 60)
    hours, mins = divmod(mins, 60)
    return (
        f"{hours} h {mins} min"
        if hours
        else f"{mins} min {secs} s"
        if mins
        else f"{secs} s"
    )


def progress(job: CoreJob, *, details: bool = False, show_error: bool = True) -> None:
    state = job.state
    phase = job.phase
    label = PHASES.get(phase, phase.replace("_", " ").capitalize())
    if state in {
        "paused",
        "pausing",
        "cancelling",
        "failed",
        "interrupted",
        "cancelled",
    }:
        label = state.capitalize()
    with ui.column().classes(STYLES["classes.gap_0"]):
        ui.label(label).classes(STYLES["classes.job_state_badge"]).props(
            f'data-job-state="{state}"'
        )
        if details and job.file:
            ui.label(job.file).classes(
                STYLES["classes.text_sm_opacity_75_whitespace_normal_break_words"]
            )
    data = job.progress
    elapsed = timespan(
        data.elapsed_seconds
        if data and data.elapsed_seconds is not None
        else job.elapsed_seconds
    )
    metrics = (
        [ui_text("system_settings.elapsed_time", duration=elapsed)]
        if state != "queued"
        else []
    )
    if job.active:
        percent = data.percent if data else None
        if percent is None:
            ui.linear_progress(show_value=False).classes(
                STYLES["classes.progress"]
            ).props(STYLES["props.indeterminate_aria_label_progress_unavailable"])
        else:
            ui.linear_progress(percent / 100, show_value=False).classes(
                STYLES["classes.progress"]
            ).props(f'aria-label="{label}"')
            metrics.insert(
                0,
                ui_text("system_settings.milestone_progress", percent=percent)
                if data.unit == "milestones"
                else f"{percent:g}%",
            )
        if (
            data
            and data.unit == "bytes"
            and data.total is not None
            and data.completed is not None
        ):
            metrics.append(
                f"{format_file_size(data.completed)} / {format_file_size(data.total)}"
            )
        if data and data.bytes_per_second and state == "running":
            metrics.append(f"{format_file_size(data.bytes_per_second)}/s")
        if data and data.eta_seconds is not None and state == "running":
            key = (
                "estimated_load_time"
                if data.unit == "milestones"
                else "estimated_transfer_time"
            )
            metrics.append(
                ui_text(f"system_settings.{key}", duration=timespan(data.eta_seconds))
            )
        elif data and data.unit == "milestones" and state == "running" and data.overdue:
            metrics.append(ui_text("system_settings.startup_overdue"))
        elif data and data.unit == "milestones" and state == "running":
            metrics.append(ui_text("system_settings.load_estimate_unavailable"))
    if metrics:
        ui.label(" · ".join(metrics)).classes(
            STYLES["classes.text_sm_tabular_nums_opacity_75"]
        )
    if show_error and job.error:
        ui.label(job.error["message"]).classes(STYLES["classes.text_negative"])


FILE_STATES = {
    "queued": ("schedule", "queued"),
    "downloading": ("file_download", "downloading"),
    "verifying": ("fact_check", "verifying_checksum"),
    "verified": ("check_circle", "file_verified"),
    "failed": ("error_outline", "file_failed"),
    "interrupted": ("pause_circle_outline", "file_interrupted"),
    "skipped": ("remove_circle_outline", "file_skipped"),
}


def transfer_queue(job: CoreJob) -> None:
    verified = sum(file.state == "verified" for file in job.files)
    ui.label(
        ui_text(
            "system_settings.files_verified_count",
            verified=verified,
            total=len(job.files),
        )
    ).classes(STYLES["classes.transfer_count"])
    for feature, files in groupby(job.files, key=lambda file: file.feature):
        label = (
            ui_text("system_settings.mtp")
            if feature == "mtp"
            else FEATURES.get(feature, ui_text("system_settings.chat_model"))
        )
        ui.label(label).classes(STYLES["classes.transfer_group"]).props(
            STYLES["props.subheading"]
        )
        with ui.element("ul").classes(STYLES["classes.transfer_list"]):
            for file in files:
                icon, key = FILE_STATES.get(file.state, FILE_STATES["queued"])
                label = ui_text(f"system_settings.{key}")
                with (
                    ui.element("li")
                    .classes(STYLES["classes.transfer_file"])
                    .props(f'data-state="{file.state}"')
                ):
                    with ui.row().classes(STYLES["classes.transfer_row"]):
                        ui.icon(icon).props(STYLES["props.decorative_icon"])
                        ui.label(file.name).classes(STYLES["classes.transfer_name"])
                        ui.label(label).classes(STYLES["classes.transfer_state"])
                    data = file.progress
                    details = [format_file_size(file.size_bytes)]
                    if data and data.percent is not None:
                        ui.linear_progress(
                            data.percent / 100, show_value=False
                        ).classes(STYLES["classes.progress"]).props(
                            f'aria-label="{label}"'
                        )
                        if data.completed is not None:
                            details[0] = (
                                f"{format_file_size(data.completed)} / {details[0]}"
                            )
                        details.insert(0, f"{data.percent:g}%")
                        if data.bytes_per_second:
                            details.append(
                                f"{format_file_size(data.bytes_per_second)}/s"
                            )
                        if data.eta_seconds is not None:
                            details.append(
                                ui_text(
                                    "system_settings.estimated_transfer_time",
                                    duration=timespan(data.eta_seconds),
                                )
                            )
                    ui.label(" · ".join(details)).classes(
                        STYLES["classes.transfer_details"]
                    )


async def job_action(client: CoreClient, job: CoreJob, action: str) -> None:
    try:
        await client.change_job(job.id, action)
    except CoreProblem as error:
        notify_error(error)


def job_controls(client: CoreClient, job: CoreJob) -> None:
    actions: dict[str, tuple[str, ActionTone]] = {
        "pause": ("system_settings.pause", "caution"),
        "resume": ("system_settings.resume", "positive"),
        "cancel": (
            "system_settings.stop_model_loading"
            if job.is_activation
            else "system_settings.cancel_keep_partial_files",
            "danger",
        ),
    }
    if not job.allowed_actions:
        return
    with ui.row().classes(STYLES["classes.gap_2"]):
        for action in job.allowed_actions:
            label, tone = actions[action]
            action_button(
                ui_text(label), partial(job_action, client, job, action), tone=tone
            )


def job_poll(
    client: CoreClient,
    render: Callable[[list[CoreJob], dict | None], None],
    *,
    load_inventory: Callable[[], Awaitable[dict]] | None = None,
) -> None:
    view = ui.column().classes(STYLES["classes.w_full_gap_4"])
    message = (
        ui.label("")
        .classes(STYLES["classes.text_sm_opacity_75"])
        .props(STYLES["props.role_status"])
    )
    message.set_visibility(False)
    previous = None

    async def refresh() -> None:
        nonlocal previous
        try:
            jobs = await client.jobs()
            inventory = await load_inventory() if load_inventory else None
            # Free-memory estimates change frequently. Refresh these lists when
            # the displayed catalog or its jobs change.
            visible_inventory = (
                {key: value for key, value in inventory.items() if key != "hardware"}
                if inventory is not None
                else None
            )
            state = (jobs, visible_inventory)
            if state != previous:
                view.clear()
                with view:
                    render(jobs, inventory)
                previous = state
            message.set_visibility(False)
        except CoreProblem as error:
            message.set_text(
                ui_text("system_settings.reconnecting_with_detail", detail=error)
            )
            message.set_visibility(True)

    ui.timer(1.5, refresh)


def _model_job(jobs: list[CoreJob], model_id: str) -> CoreJob | None:
    matching = [
        job
        for job in jobs
        if job.model_id == model_id
        and job.kind in {"download", "import", "remove", "discard"}
    ]
    return next(
        (job for job in matching if job.active), matching[0] if matching else None
    )


def _file_action(client: CoreClient, model_id: str, kind: str) -> ui.button:
    async def run() -> None:
        try:
            await client.start_job(kind, model_id=model_id)
        except CoreProblem as error:
            notify_error(error)

    label = {
        "download": "download",
        "import": "verify_local_file",
        "discard": "discard_partial_download",
    }[kind]
    return action_button(
        ui_text(f"system_settings.{label}"),
        run,
        tone="danger" if kind == "discard" else "accent",
    )


def _model_file_progress(
    client: CoreClient, model_id: str, job: CoreJob | None, *, can_discard: bool = False
) -> None:
    if not job or job.state == "completed":
        return
    progress(job)
    job_controls(client, job)
    if can_discard and (job.error or {}).get("code") in {
        "RESUME_UNAVAILABLE",
        "CHECKSUM_MISMATCH",
    }:
        _file_action(client, model_id, "discard")


def row_for_model(
    client: CoreClient,
    model: dict,
    jobs: list[CoreJob],
    *,
    choose,
    selected: bool,
) -> None:
    """A selectable model in the startup wizard, including download-and-start."""
    model_id = model["id"]
    job = _model_job(jobs, model_id)
    enabled = any(mode["available"] for mode in model["modes"])
    with ui.column().classes(STYLES["classes.item"]):
        with ui.row().classes(
            STYLES["classes.w_full_items_center_justify_between_gap_3"]
        ):
            with ui.element("label").classes(STYLES["classes.choice"]):
                radio = (
                    ui.element("input")
                    .props(STYLES["props.model_radio"])
                    .classes(STYLES["classes.radio"])
                )
                if selected:
                    radio.props(STYLES["props.checked"])
                if not enabled:
                    radio.props(STYLES["props.disabled"])
                radio.on("change", choose)
                model_identity(model)
            if model["installed"]:
                ui.label(ui_text("system_settings.already_downloaded")).classes(
                    STYLES["classes.installed_status"]
                )
            elif enabled and not (job and job.active):
                _file_action(
                    client, model_id, "import" if model["importable"] else "download"
                )
        _model_file_progress(client, model_id, job, can_discard=not model["importable"])
        if not enabled:
            ui.label(
                ui_text("system_settings.no_qualified_memory_mode_for_this_hardware")
            ).classes(STYLES["classes.opacity_75_text_sm"])


def _removal_button(
    client: CoreClient,
    model_id: str,
    confirmation: str,
    *,
    unavailable: str | None,
    on_remove: Callable[[str, str], None] | None = None,
) -> None:
    label = ui_text("system_settings.remove")
    button = action_button(
        "", tone="danger", icon=STYLES["icons.remove_model"]
    ).classes(STYLES["classes.model_remove"])
    button.props["aria-label"] = label
    button.props["title"] = unavailable or label
    if unavailable:
        button.disable()
        button.tooltip(unavailable)
        return
    if on_remove is not None:
        button.on_click(partial(on_remove, model_id, confirmation))
        return

    async def remove() -> None:
        confirm.close()
        try:
            await client.start_job("remove", model_id=model_id)
        except CoreProblem as error:
            notify_error(error)

    with ui.dialog() as confirm, ui.card().classes(STYLES["classes.file_dialog"]):
        ui.label(ui_text("system_settings.remove_model_title")).props(
            STYLES["props.subheading"]
        ).classes(STYLES["classes.font_medium"])
        ui.label(confirmation)
        with ui.row().classes(STYLES["classes.gap_2"]):
            action_button(ui_text("system_settings.keep_model"), confirm.close)
            action_button(label, remove, tone="danger")
    button.on_click(confirm.open)


def row_for_inventory_model(
    client: CoreClient,
    model: dict,
    jobs: list[CoreJob],
    *,
    active: bool,
    selection: tuple[str, str] | None = None,
    deselection: str | None = None,
    reason: str | None = None,
    on_remove: Callable[[str, str], None] | None = None,
    selection_tooltip: str | None = None,
    deselection_tooltip: str | None = None,
) -> None:
    model_id = model["id"]
    optional = model_id in FEATURES
    installed = model.get("installed", False)
    present = installed or model.get("present", False) or model.get("importable", False)
    external = optional and present and not model.get("managed", True)
    job = _model_job(jobs, model_id)
    busy = bool(job and job.active)
    status = (
        "model_in_use"
        if active
        else "already_downloaded"
        if installed
        else "available_for_verification"
        if present
        else "model_unavailable"
        if model.get("error")
        else "model_available_to_download"
    )
    with ui.column().classes(STYLES["classes.item"]):
        with ui.element("div").classes(STYLES["classes.inventory_row"]):
            with ui.column().classes(STYLES["classes.w_full_gap_1"]):
                if optional:
                    details = [FEATURES[model_id]]
                    if "size_bytes" in model:
                        details.append(format_file_size(model["size_bytes"]))
                    block(model["name"], " · ".join(details))
                else:
                    model_identity(model)
                if not busy or active:
                    ui.label(ui_text(f"system_settings.{status}")).classes(
                        STYLES["classes.model_status"]
                    ).props(
                        f"data-state={'active' if active else 'installed' if installed else 'available'}"
                    )
                if external:
                    ui.label(
                        ui_text("system_settings.optional_model_local_source")
                    ).classes(STYLES["classes.item_detail"])
                if deselection and not active:
                    ui.label(ui_text("system_settings.optional_model_enabled")).classes(
                        STYLES["classes.item_detail"]
                    )
            with ui.row().classes(STYLES["classes.items_center_gap_2"]):
                if not busy and not installed and not active and not model.get("error"):
                    _file_action(client, model_id, "import" if present else "download")
                if not busy and not active and installed and selection:
                    label, target = selection
                    link = action_link(label, target, tone="accent")
                    if selection_tooltip:
                        link.tooltip(selection_tooltip)
                if deselection:
                    link = action_link(
                        ui_text("system_settings.disable_optional_model"),
                        deselection,
                        tone="caution",
                    )
                    if deselection_tooltip:
                        link.tooltip(deselection_tooltip)
                if present or active or model.get("has_files"):
                    removal_note = (
                        ui_text("system_settings.optional_model_local_source")
                        if external
                        else ui_text("system_settings.model_operation_in_progress")
                        if busy
                        else ui_text("system_settings.model_removal_unavailable")
                        if active or not model.get("removable", False)
                        else None
                    )
                    confirmation = _removal_confirmation(model, optional=optional)
                    _removal_button(
                        client,
                        model_id,
                        confirmation,
                        unavailable=removal_note,
                        on_remove=on_remove,
                    )
        if detail := model.get("activation_error") or model.get("error") or reason:
            ui.label(detail).classes(STYLES["classes.item_detail"])
        _model_file_progress(
            client, model_id, job, can_discard=not optional and not present
        )


def _model_file_count(model: dict) -> int:
    return len(model.get("files") or ())


def _removal_confirmation(model: dict, *, optional: bool) -> str:
    if optional:
        return ui_text(
            "system_settings.confirm_optional_model_removal",
            name=model["name"],
        )
    target = model["name"] if _model_file_count(model) > 1 else model["filename"]
    return ui_text("system_settings.confirm_model_removal", filename=target)


def model_identity(model: dict) -> None:
    details = [format_file_size(model["size_bytes"])]
    file_count = _model_file_count(model)
    if file_count > 1:
        details.append(ui_text("system_settings.model_file_count", count=file_count))
    if any(
        feature["id"] == "vision" and feature["available"]
        for feature in model.get("features", ())
    ):
        details.append(ui_text("system_settings.vision_with_encoder"))
    with ui.column().classes(STYLES["classes.gap_0"]):
        ui.label(model["name"]).classes(STYLES["classes.item_title"])
        ui.label(" · ".join(details)).classes(STYLES["classes.item_detail"])


def hardware_summary(host: dict) -> str:
    memory = ui_text(
        "system_settings.unified_memory"
        if host["unified_memory"]
        else "system_settings.ram"
    )
    values = [host["backend"].upper()]
    if host["ram_bytes"]:
        values.append(f"{format_file_size(host['ram_bytes'])} {memory}")
    devices = host["devices"]
    if "execution_device_uuid" in host:
        devices = [
            device
            for device in devices
            if device["uuid"] == host["execution_device_uuid"]
        ]
    values.extend(
        ui_text(
            "system_settings.device_memory_free",
            device=device["name"],
            size=format_file_size(device["free_bytes"]),
        )
        for device in devices
    )
    values.append(
        ui_text(
            "system_settings.model_disk_free",
            size=format_file_size(host["disk_free_bytes"]),
        )
    )
    return " · ".join(values)
