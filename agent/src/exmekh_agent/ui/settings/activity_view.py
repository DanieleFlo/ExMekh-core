"""Follow Core startup and show the rest of the operation history."""

from datetime import UTC, tzinfo

from nicegui import ui

from exmekh_agent.exmekh_bridge.providers.core_management import (
    CoreClient,
    CoreJob,
    CoreProblem,
    CoreStatus,
)
from exmekh_agent.ui.resources import ui_text
from exmekh_agent.ui.settings.core_navigation import (
    FEATURES,
    SETTINGS,
    activity_link,
    chat_destination,
    gate,
    profile_link,
    route,
)
from exmekh_agent.ui.settings.core_views import (
    STYLES,
    action_button,
    action_link,
    block,
    browser_timezone,
    fact,
    job_controls,
    notify_error,
    page,
    progress,
    show_connection,
    subheading,
    transfer_queue,
)

HISTORY_PAGE_SIZE = 10
OPERATION_LABELS = {
    "apply": "operation_apply",
    "restore": "operation_restore",
    "download": "download",
    "import": "verify_local_file",
    "remove": "operation_remove",
    "discard": "discard_partial_download",
}
ACTIVATION_PHASES = (
    ("startup_check_profile", {"checking_profile"}),
    ("startup_prepare_files", {"downloading", "verifying", "preparing_assets"}),
    ("startup_prepare_server", {"building_worker"}),
    ("startup_finish_requests", {"draining"}),
    ("startup_load_weights", {"opening_model"}),
)
SUITE_STARTUP_STEPS = {
    "registering_image": "startup_register_image",
    "registering_embeddings": "startup_register_embeddings",
}
CHECKLIST_ICONS = {
    "done": "check_circle",
    "current": "pending",
    "pending": "radio_button_unchecked",
    "stopping": "pending",
    "stopped": "stop_circle",
    "failed": "error_outline",
}
MEMORY_MODES = {
    "vram": "memory_mode_vram",
    "ram": "memory_mode_ram",
    "unified": "memory_mode_unified",
    "tiered": "memory_mode_tiered",
    "ssd": "memory_mode_ssd",
}


async def activity_page(return_to: str, job: str, *, follow: bool) -> None:
    destination = chat_destination(return_to)
    with page(
        SETTINGS["activity"],
        ui_text("system_settings.activity_description"),
        destination,
        "activity",
        show_back=not follow,
        startup_job=job if follow else None,
        connection_state="checking",
    ) as (_, badge, back):
        if back is not None:
            back.set_visibility(False)
        await _activity_view(destination, badge, back, tracked_job=job, follow=follow)


async def _activity_view(
    destination: str,
    badge: ui.label,
    back: ui.link | None,
    *,
    tracked_job: str,
    follow: bool,
) -> None:
    client: CoreClient
    active_jobs: list[CoreJob] = []
    history: list[CoreJob] | None = None
    startup: tuple[CoreStatus, CoreJob | None] | None = None
    page = 0
    history_filter = "all"
    expanded_details: dict[tuple[str, str], bool] = {}
    timezone: tzinfo = UTC
    startup_panel = ui.column().classes(STYLES["classes.w_full_gap_4"])
    startup_panel.set_visibility(False)

    def render_job(job: CoreJob) -> None:
        operation_key = OPERATION_LABELS.get(job.kind)
        operation = (
            ui_text(f"system_settings.{operation_key}")
            if operation_key
            else job.kind.replace("_", " ").capitalize()
        )
        with ui.column().classes(STYLES["classes.item"]):
            with ui.row().classes(
                STYLES["classes.w_full_items_center_justify_between_gap_3"]
            ):
                ui.label(f"{operation} · {job.model_name or job.model_id}").classes(
                    STYLES["classes.item_title"]
                )
                if job.created_at is not None:
                    date = job.created_at.astimezone(timezone).strftime(
                        "%d %b %Y, %H:%M %Z"
                    )
                    timestamp = ui_text(
                        "system_settings.operation_requested_at", date=date
                    )
                else:
                    timestamp = ui_text("system_settings.operation_date_unavailable")
                ui.label(timestamp).classes(STYLES["classes.activity_date"])
            progress(job, details=True)
            if job.is_activation:
                with ui.expansion(
                    ui_text("system_settings.startup_checklist"),
                    value=expanded_details.get((job.id, "startup"), False),
                    on_value_change=lambda event: expanded_details.update(
                        {(job.id, "startup"): event.value}
                    ),
                ).classes(STYLES["classes.w_full"]):
                    _startup_profile(job.profile or {})
                    _startup_checklist(job)
            if job.files:
                with ui.expansion(
                    ui_text("system_settings.model_files_activity"),
                    value=expanded_details.get((job.id, "files"), False),
                    on_value_change=lambda event: expanded_details.update(
                        {(job.id, "files"): event.value}
                    ),
                ).classes(STYLES["classes.w_full"]):
                    transfer_queue(job)
            job_controls(client, job)
            if job.retryable:

                async def retry() -> None:
                    try:
                        await client.start_job(job.kind, model_id=job.model_id)
                    except CoreProblem as error:
                        notify_error(error)

                action_button(ui_text("system_settings.retry"), retry, tone="accent")

    def filtered_history() -> list[CoreJob]:
        items = history or []
        if history_filter == "failed":
            return [job for job in items if job.failed]
        return items

    def set_history_filter(value: str) -> None:
        nonlocal history_filter, page
        if history_filter == value:
            return
        history_filter = value
        page = 0
        render_history.refresh()

    def show_page(target: int) -> None:
        nonlocal page
        page = max(0, min(target, last_history_page()))
        render_history.refresh()

    def last_history_page() -> int:
        return max(0, len(filtered_history()) - 1) // HISTORY_PAGE_SIZE

    @ui.refreshable
    def render_active() -> None:
        if active_jobs:
            subheading(ui_text("system_settings.active_operations"))
            with ui.column().classes(STYLES["classes.surface"]):
                for job in active_jobs:
                    render_job(job)

    @ui.refreshable
    def render_history() -> None:
        if history is None:
            return
        if not history and startup and not (startup[1] and startup[1].active):
            return
        with ui.row().classes(
            STYLES["classes.w_full_items_center_justify_between_gap_3"]
        ):
            subheading(ui_text("system_settings.operation_history"))
            if history:
                with (
                    ui.row()
                    .classes(STYLES["classes.gap_2"])
                    .props(
                        f'role=group aria-label="{ui_text("system_settings.activity_filter_label")}"'
                    )
                ):
                    for key, text_key in (
                        ("all", "activity_filter_all"),
                        ("failed", "activity_filter_failed"),
                    ):
                        btn = action_button(
                            ui_text(f"system_settings.{text_key}"),
                            lambda value=key: set_history_filter(value),
                        ).classes(STYLES["classes.context_preset"])
                        btn.props(f"aria-pressed={str(history_filter == key).lower()}")
        if not history:
            key = (
                "no_completed_operations"
                if active_jobs or startup
                else "no_recent_activity"
            )
            ui.label(ui_text(f"system_settings.{key}"))
            return
        visible = filtered_history()
        if not visible:
            ui.label(ui_text("system_settings.no_failed_operations"))
            return
        offset = page * HISTORY_PAGE_SIZE
        end = min(offset + HISTORY_PAGE_SIZE, len(visible))
        if len(visible) > HISTORY_PAGE_SIZE:
            with ui.row().classes(
                STYLES["classes.w_full_items_center_justify_between_gap_3"]
            ):
                ui.label(
                    ui_text(
                        "system_settings.operation_history_range",
                        first=offset + 1,
                        last=end,
                        total=len(visible),
                    )
                ).props(STYLES["props.role_status"])
                with ui.row().classes(STYLES["classes.gap_2"]):
                    newer = action_button(
                        ui_text("system_settings.operation_newer"),
                        lambda: show_page(page - 1),
                    )
                    newer.set_enabled(page > 0)
                    older = action_button(
                        ui_text("system_settings.operation_older"),
                        lambda: show_page(page + 1),
                    )
                    older.set_enabled(end < len(visible))
        with ui.column().classes(STYLES["classes.surface"]):
            for job in visible[offset:end]:
                render_job(job)

    def render(jobs: list[CoreJob], *, focus_changed: bool) -> None:
        nonlocal active_jobs, history, page
        active = [job for job in jobs if job.active]
        completed = sorted(
            (job for job in jobs if not job.active),
            key=lambda job: (
                job.created_at.timestamp() if job.created_at else float("-inf")
            ),
            reverse=True,
        )
        visible_job_ids = {job.id for job in jobs}
        for key in list(expanded_details):
            if key[0] not in visible_job_ids:
                del expanded_details[key]
        had_active_jobs = bool(active_jobs)
        if active != active_jobs:
            active_jobs = active
            render_active.refresh()
        if completed != history or (
            not completed and (focus_changed or bool(active) != had_active_jobs)
        ):
            history = completed
            page = min(page, last_history_page())
            render_history.refresh()

    async def refresh() -> None:
        nonlocal client, startup, tracked_job
        try:
            client = CoreClient()
            connection = await client.connect()
            status = connection.status
            if back is not None:
                back.set_visibility(
                    connection.kind == "manual" or bool(status and status.chat_ready)
                )
            if connection.kind == "manual":
                if follow:
                    client.follow(connection)
                    polling.cancel()
                    ui.navigate.to(destination)
                else:
                    show_connection(badge, "external")
                    show_notice("activity_external_provider", connection.detail)
                return
            if status is None:
                raise CoreProblem(connection.detail)
            show_connection(badge, "connected")
            jobs = await client.jobs()
            activation = await client.activation(status, tracked_job, jobs=jobs)
            if follow:
                if activation:
                    tracked_job = activation.id
                elif status.startup_job_id:
                    tracked_job = status.startup_job_id
                if (
                    status.ready_profile
                    and not status.error
                    and (activation is None or activation.state == "completed")
                ):
                    client.follow(connection)
                    polling.cancel()
                    ui.navigate.to(destination)
                    return
                if status.state == "empty" and activation is None:
                    polling.cancel()
                    ui.navigate.to(gate(connection, destination) or destination)
                    return
            focused = (
                (status, activation)
                if status.state in {"starting", "error"}
                or status.error
                or (activation and (activation.active or follow))
                else None
            )
            focus_changed = focused != startup
            if focus_changed or reconnecting.visible:
                startup = focused
                startup_panel.clear()
                if focused:
                    with startup_panel:
                        _render_startup(
                            client, destination, status, activation, follow=follow
                        )
            startup_panel.set_visibility(focused is not None)
            reconnecting.set_visibility(False)
            operations.set_visibility(True)
            if focused and activation:
                jobs = [job for job in jobs if job.id != activation.id]
            render(jobs, focus_changed=focus_changed)
        except CoreProblem as error:
            show_connection(badge, "unavailable")
            show_notice("reconnecting_to_core", str(error))

    def show_notice(title: str, message: str) -> None:
        startup_panel.set_visibility(False)
        operations.set_visibility(False)
        notice_title.set_text(ui_text(f"system_settings.{title}"))
        failure.set_text(message)
        reconnecting.set_visibility(True)

    async def set_browser_timezone() -> None:
        nonlocal timezone
        timezone = await browser_timezone()
        render_active.refresh()
        render_history.refresh()

    with ui.column().classes(STYLES["classes.w_full_gap_4"]) as reconnecting:
        notice_title = ui.label("").classes(STYLES["classes.font_medium"])
        failure = ui.label("")
        action_link(
            ui_text("system_settings.connection_settings"),
            route(
                "/settings/connection",
                destination,
                startup_job=tracked_job if follow else None,
            ),
            tone="accent",
        )
    reconnecting.set_visibility(False)
    with ui.column().classes(STYLES["classes.w_full_gap_4"]) as operations:
        render_active()
        render_history()
    ui.timer(0, set_browser_timezone, once=True)
    polling = ui.timer(1.5, refresh, immediate=False)
    await refresh()


def _startup_profile(profile: dict) -> None:
    if not profile:
        return
    with ui.column().classes(STYLES["classes.startup_profile"]):
        subheading(ui_text("system_settings.selected_startup_profile"))
        if mode := profile.get("mode_id"):
            label = MEMORY_MODES.get(mode)
            fact(
                ui_text("system_settings.memory_mode"),
                ui_text(f"system_settings.{label}") if label else mode,
            )
        if tokens := profile.get("context_tokens"):
            fact(ui_text("system_settings.context"), f"{tokens:,} tokens")
        if isinstance(profile.get("mtp"), bool):
            fact(
                ui_text("system_settings.mtp"),
                ui_text(
                    "system_settings.profile_feature_enabled"
                    if profile["mtp"]
                    else "system_settings.profile_feature_disabled"
                ),
            )
        features = [FEATURES.get(key, key) for key in profile.get("features", [])]
        fact(
            ui_text("system_settings.optional_features"),
            ", ".join(features) or ui_text("system_settings.chat_only"),
        )


def _startup_checklist(job: CoreJob | None) -> None:
    phase = job.loading_phase if job else "checking_profile"
    recovering = job is not None and job.phase == "rolling_back"
    profile = (job.profile if job else None) or {}
    steps = [
        *ACTIVATION_PHASES,
        *(
            (SUITE_STARTUP_STEPS[item], {item})
            for item in (job.startup_phases if job else ())
            if item in SUITE_STARTUP_STEPS
        ),
        (
            "startup_initialize_chat_tiered"
            if profile.get("mode_id") == "tiered"
            else "startup_initialize_chat",
            {"initializing_runtime", "ready"},
        ),
    ]
    current = next(
        (
            index
            for index, (_, phases) in enumerate(steps)
            if phase in phases
        ),
        -1,
    )
    if job and (job.state == "completed" or phase == "completed"):
        current = len(steps)
    label = ui_text("system_settings.startup_checklist")
    with (
        ui.element("ol")
        .classes(STYLES["classes.startup_checklist"])
        .props(f'aria-label="{label}"')
    ):
        for index, (step, _) in enumerate(steps):
            state = "pending"
            if index < current:
                state = "done"
            elif index == current:
                if recovering or (job and job.state in {"cancelled", "interrupted"}):
                    state = "stopped"
                elif job and job.state == "cancelling":
                    state = "stopping"
                elif job and job.failed:
                    state = "failed"
                else:
                    state = "current"
            with (
                ui.element("li")
                .classes(STYLES["classes.startup_step"])
                .props(f'data-state="{state}"') as item
            ):
                if state == "current":
                    item.props(STYLES["props.aria_current_step"])
                ui.icon(CHECKLIST_ICONS[state]).props(STYLES["props.decorative_icon"])
                if step == "startup_load_weights" and job and job.model_name:
                    ui.label(
                        ui_text(
                            "system_settings.startup_load_named_weights",
                            model=job.model_name,
                        )
                    )
                else:
                    ui.label(ui_text(f"system_settings.{step}"))
                ui.label(ui_text(f"system_settings.startup_step_{state}")).classes(
                    STYLES["classes.startup_step_state"]
                )


def _render_startup(
    client: CoreClient,
    destination: str,
    status: CoreStatus,
    job: CoreJob | None,
    *,
    follow: bool,
) -> None:
    failure = (job.error if job else None) or (
        status.error if not job or not job.active else None
    )
    preparing = job and job.preparing_files
    profile = (job.profile if job else None) or status.profile_configuration()
    if job and job.state in {"cancelled", "interrupted"}:
        title = f"core_startup_{job.state}"
    elif failure or (job and job.failed):
        title = "core_startup_failed"
    else:
        title = "model_files" if preparing else "core_startup"
    with ui.column().classes(STYLES["classes.surface"]):
        with ui.column().classes(STYLES["classes.item"]):
            ui.label(ui_text(f"system_settings.{title}")).props(
                STYLES["props.subheading"]
            ).classes(STYLES["classes.font_medium"])
            if job:
                ui.label(job.model_name or job.model_id).classes(
                    STYLES["classes.item_detail"]
                )
                job_controls(client, job)
                if not (preparing and job.files) or job.state == "cancelling":
                    progress(job, details=bool(preparing), show_error=False)
                if preparing and job.files:
                    transfer_queue(job)
            elif status.state == "starting":
                ui.label(ui_text("system_settings.checking_saved_profile"))
            if job or status.state == "starting":
                subheading(ui_text("system_settings.startup_checklist"))
                _startup_checklist(job)
            _startup_profile(profile)
            if failure:
                ui.label(failure["message"]).classes(STYLES["classes.text_negative"])
            for feature, error in status.feature_errors.items():
                block(FEATURES.get(feature, feature), error)
            if (job and job.active) or (not job and status.state == "starting"):
                return
            with ui.row().classes(STYLES["classes.gap_2"]):
                if status.ready_profile and follow:
                    action_button(
                        ui_text("system_settings.open_chat"),
                        lambda: ui.navigate.to(destination),
                        tone="accent",
                    )
                if (
                    status.saved_profile
                    and not status.startup_job_id
                    and not status.chat_ready
                ):

                    async def restore() -> None:
                        try:
                            restored = await client.start_job("restore")
                            ui.navigate.to(
                                activity_link(destination, restored.id, follow=follow)
                            )
                        except CoreProblem as error:
                            notify_error(error)

                    action_button(
                        ui_text("system_settings.retry_saved_profile"),
                        restore,
                        tone="accent",
                    )
                action_link(
                    ui_text("system_settings.configure_startup"),
                    profile_link(
                        profile,
                        destination,
                        startup_job=job.id if job else "",
                    ),
                )
