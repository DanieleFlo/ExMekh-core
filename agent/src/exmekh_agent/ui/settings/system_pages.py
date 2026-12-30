"""System pages for a connection, model inventory and Agent preferences."""

import asyncio
import json
from functools import partial

from nicegui import ui

from exmekh_agent.config import config
from exmekh_agent.config.execution import (
    parse_reasoning_effort,
    reasoning_effort_options,
)
from exmekh_agent.config.input_suggestions import LIMITS as SUGGESTION_LIMITS
from exmekh_agent.config.provider import DEFAULTS as PROVIDER_DEFAULTS
from exmekh_agent.exmekh_bridge.capabilities.capability_repository import (
    CapabilityRepository,
)
from exmekh_agent.exmekh_bridge.providers.core_management import (
    CoreClient,
    CoreJob,
    CoreProblem,
    CoreStatus,
    connect_core,
    validated_url,
)
from exmekh_agent.ui.resources import ui_text
from exmekh_agent.ui.settings.chat_history_page import chat_history_page
from exmekh_agent.ui.settings.checkpoints_page import checkpoints_page
from exmekh_agent.ui.settings.core_navigation import (
    SETTINGS,
    activity_link,
    chat_destination,
    feature_matches_mode,
    gate,
    profile_link,
    route,
)
from exmekh_agent.ui.settings.core_views import (
    STYLES,
    DirtyTracker,
    action_button,
    action_link,
    block,
    copy_text,
    fact,
    hardware_summary,
    inference_activity,
    job_poll,
    notify_error,
    page,
    path_row,
    primary_button,
    row_for_inventory_model,
    show_connection,
    subheading,
    whole_number,
)
from exmekh_agent.ui.settings.temporary_files_page import temporary_files_page

COMPACTION_PRESETS = (60, 75, 85)
SUGGESTION_LIMIT_LABELS = {
    "input_suggestions_min_confidence_percent": "input_suggestions_min_confidence",
    "input_suggestions_max_words": "input_suggestions_max_words",
    "input_suggestions_max_tokens": "input_suggestions_max_tokens",
}


def settings_connection(
    destination: str, initial_setup: bool, *, startup_job: str | None
) -> None:
    view = ui.context.client
    with page(
        ui_text("system_settings.connect_to_core"),
        ui_text("system_settings.choose_the_server_that_agent_uses_for_inference"),
        destination,
        "connection",
        show_back=not initial_setup,
        startup_job=startup_job,
    ) as (_, badge, _):
        with ui.column().classes(STYLES["classes.section_surface"]):
            address = (
                ui.input(ui_text("system_settings.api_url"), value=config.base_url)
                .props(STYLES["props.outlined"])
                .classes(STYLES["classes.w_full_max_w_xl"])
            )
            key = (
                ui.input(
                    ui_text("system_settings.api_key_or_core_management_token"),
                    value=config.api_key,
                    password=True,
                    password_toggle_button=True,
                )
                .props(STYLES["props.outlined"])
                .classes(STYLES["classes.w_full_max_w_xl"])
            )
            protocol = (
                ui.select(
                    PROVIDER_DEFAULTS["api_types"],
                    label=ui_text("system_settings.inference_protocol"),
                    value=config.api_type,
                )
                .props(STYLES["props.outlined"])
                .classes(STYLES["classes.w_full_max_w_xl"])
            )
            status = ui.label("").props(STYLES["props.role_status"])
            if initial_setup:
                ui.label(
                    ui_text(
                        "system_settings.start_core_in_its_checkout_then_verify_the_connection"
                    )
                )
                with ui.row().classes(STYLES["classes.items_center_gap_2"]):
                    ui.code("./start-ds4-server.sh", language="bash")
                    action_button(
                        ui_text("system_settings.copy_command"),
                        partial(
                            copy_text,
                            "./start-ds4-server.sh",
                            "system_settings.command_copied",
                        ),
                        icon=STYLES["props.copy_icon"],
                    )

            dirty = DirtyTracker(
                lambda: (
                    str(address.value or ""),
                    str(key.value or ""),
                    str(protocol.value or ""),
                )
            )
            dirty.bind(address, key, protocol)

            if initial_setup:

                def using_saved_connection() -> bool:
                    return (
                        verify_button.enabled
                        and address.value == config.base_url
                        and key.value == config.api_key
                        and protocol.value == config.api_type
                    )

                async def reconnect() -> None:
                    if not using_saved_connection():
                        return
                    connection = await connect_core()
                    if view.is_deleted or not using_saved_connection():
                        return
                    show_connection(badge, connection.badge_state)
                    if connection.kind == "unavailable":
                        status.set_text(connection.detail)
                        return
                    retry.cancel()
                    ui.navigate.to(gate(connection, destination) or destination)

            async def verify() -> None:
                if not verify_button.enabled:
                    return
                controls = (verify_button, address, key, protocol)
                for control in controls:
                    control.disable()
                status.set_text(ui_text("system_settings.checking_connection"))
                try:
                    url = validated_url(address.value)
                    api_key, api_type = key.value, protocol.value
                    if any(char in api_key for char in "\r\n"):
                        raise CoreProblem(ui_text("system_settings.single_line_key"))
                    client = CoreClient(url, api_key)
                    connection = await client.connect()
                    if view.is_deleted:
                        return
                    show_connection(badge, connection.badge_state)
                    status.set_text(
                        connection.detail or ui_text("system_settings.core_reachable")
                    )
                    if connection.kind == "unavailable":
                        return
                    saved = await config.update_async(
                        base_url=url, api_key=api_key, api_type=api_type
                    )
                    client.follow(connection)
                    if view.is_deleted:
                        return
                    if not saved:
                        status.set_text(
                            ui_text("system_settings.connection_save_failed")
                        )
                        return
                    if initial_setup:
                        ui.navigate.to(gate(connection, destination) or destination)
                    else:
                        address.value = url
                        dirty.mark_saved((url, api_key, api_type))
                        status.set_text(ui_text("system_settings.connection_saved"))
                except CoreProblem as error:
                    if not view.is_deleted:
                        status.set_text(str(error))
                finally:
                    if not view.is_deleted:
                        for control in controls:
                            control.enable()

            with ui.row().classes(STYLES["classes.items_center_gap_2"]):
                verify_button = primary_button(
                    ui_text("system_settings.verify_and_save_connection"),
                    on_click=verify,
                )
                dirty.build_badge()
        if initial_setup:
            retry = ui.timer(1.5, reconnect, immediate=False)


def shell_denylist_settings() -> None:
    view = ui.context.client
    with ui.column().classes(STYLES["classes.section_surface"]):
        subheading(ui_text("system_settings.shell_denylist_title"))
        ui.label(ui_text("system_settings.shell_denylist_description")).classes(
            STYLES["classes.item_detail"]
        )
        entries = (
            ui.textarea(
                ui_text("system_settings.shell_denylist_entries"),
                value="\n".join(config.shell_denylist),
            )
            .props(STYLES["props.outlined"])
            .classes(STYLES["classes.w_full_max_w_lg"])
        )
        dirty = DirtyTracker(lambda: entries.value or "")
        dirty.bind(entries)

        async def save() -> None:
            if not save_button.enabled:
                return
            submitted = entries.value or ""
            save_button.disable()
            try:
                saved = await config.save_shell_denylist(submitted)
                if not view.is_deleted:
                    with view:
                        if saved:
                            dirty.mark_saved(submitted)
                        ui.notify(
                            ui_text(
                                "system_settings.shell_denylist_saved"
                                if saved
                                else "system_settings.shell_denylist_save_failed"
                            ),
                            type="positive" if saved else "negative",
                        )
            finally:
                if not view.is_deleted:
                    save_button.enable()

        with ui.row().classes(STYLES["classes.items_center_gap_2"]):
            save_button = primary_button(
                ui_text("system_settings.save_shell_denylist"), on_click=save
            )
            dirty.build_badge()


def client_preferences(destination: str, *, startup_job: str | None) -> None:
    view = ui.context.client
    repository = CapabilityRepository()
    reasoning_options = {
        effort: ui_text(f"system_settings.reasoning_effort_{effort}")
        for effort in reasoning_effort_options()
    }
    selected_effort = parse_reasoning_effort(config.reasoning_effort)
    with page(
        ui_text("system_settings.conversations"),
        ui_text("system_settings.defaults_for_conversations_in_agent"),
        destination,
        "conversations",
        startup_job=startup_job,
    ):
        with ui.column().classes(STYLES["classes.section_surface"]):
            with ui.column().classes(STYLES["classes.w_full_gap_1"]):
                reasoning = (
                    ui.select(
                        reasoning_options,
                        value=selected_effort.value if selected_effort else "none",
                        label=ui_text("system_settings.reasoning_effort"),
                    )
                    .props(STYLES["props.outlined"])
                    .classes(STYLES["classes.w_full_max_w_lg"])
                )
                ui.label(
                    ui_text("system_settings.reasoning_effort_description")
                ).classes(STYLES["classes.item_detail"])

            syncing_threshold = False
            preset_buttons: dict[int, ui.button] = {}
            with ui.column().classes(STYLES["classes.w_full_gap_1"]):
                threshold = (
                    ui.input(
                        ui_text("system_settings.automatic_compaction"),
                        value=str(config.auto_compaction_threshold_percent),
                    )
                    .props(STYLES["props.compaction_threshold"])
                    .classes(STYLES["classes.w_full_max_w_lg"])
                )
                slider = ui.slider(
                    min=1,
                    max=99,
                    step=1,
                    value=config.auto_compaction_threshold_percent,
                ).classes(STYLES["classes.slider"])
                with (
                    ui.row()
                    .classes(STYLES["classes.gap_2"])
                    .props(
                        f'role=group aria-label="{ui_text("system_settings.compaction_presets")}"'
                    )
                ):
                    for percent in COMPACTION_PRESETS:
                        label = ui_text(
                            "system_settings.use_compaction_threshold", percent=percent
                        )
                        btn = action_button(
                            f"{percent}%",
                            partial(threshold.set_value, str(percent)),
                        ).classes(STYLES["classes.context_preset"])
                        btn.props(f'aria-label="{label}"').tooltip(label)
                        preset_buttons[percent] = btn
                ui.label(
                    ui_text("system_settings.automatic_compaction_description")
                ).classes(STYLES["classes.item_detail"])

            with ui.column().classes(STYLES["classes.w_full_gap_1"]):
                images = ui.switch(
                    ui_text("system_settings.send_generated_images_to_the_agent"),
                    value=config.include_generated_images_in_context,
                )
                ui.label(
                    ui_text("system_settings.send_generated_images_description")
                ).classes(STYLES["classes.item_detail"])

            with ui.column().classes(STYLES["classes.w_full_gap_1"]):
                history = ui.switch(
                    ui_text("system_settings.reuse_coding_history"),
                    value=config.coding_agent_persistent_history,
                )
                ui.label(
                    ui_text("system_settings.reuse_coding_history_description")
                ).classes(STYLES["classes.item_detail"])

            with ui.column().classes(STYLES["classes.w_full_gap_1"]):
                suggestions = ui.switch(
                    ui_text("system_settings.input_suggestions"),
                    value=config.input_suggestions_enabled,
                )
                ui.label(
                    ui_text("system_settings.input_suggestions_description")
                ).classes(STYLES["classes.item_detail"])
                with ui.row().classes(STYLES["classes.suggestion_limits"]):
                    suggestion_limits = {
                        name: ui.input(
                            ui_text(f"system_settings.{label}"),
                            value=str(getattr(config, name)),
                        )
                        .props(
                            STYLES["props.suggestion_limit"].format(
                                low=SUGGESTION_LIMITS[name][0],
                                high=SUGGESTION_LIMITS[name][1],
                            )
                        )
                        .bind_enabled_from(suggestions, "value")
                        for name, label in SUGGESTION_LIMIT_LABELS.items()
                    }
                ui.label(
                    ui_text("system_settings.input_suggestions_limits_description")
                ).classes(STYLES["classes.item_detail"])

            dirty = DirtyTracker(
                lambda: (
                    str(reasoning.value or ""),
                    str(threshold.value or "").strip(),
                    bool(images.value),
                    bool(history.value),
                    bool(suggestions.value),
                    *(
                        str(limit.value or "").strip()
                        for limit in suggestion_limits.values()
                    ),
                )
            )
            dirty.bind(
                reasoning, images, history, suggestions, *suggestion_limits.values()
            )

            def sync_preset_states() -> None:
                parsed = whole_number(threshold.value)
                for percent, btn in preset_buttons.items():
                    btn.props(f"aria-pressed={str(parsed == percent).lower()}")

            def on_threshold_input() -> None:
                nonlocal syncing_threshold
                sync_preset_states()
                dirty.sync()
                if syncing_threshold:
                    return
                parsed = whole_number(threshold.value)
                if parsed is not None and 1 <= parsed <= 99 and slider.value != parsed:
                    syncing_threshold = True
                    slider.value = parsed
                    syncing_threshold = False

            def on_slider_change() -> None:
                nonlocal syncing_threshold
                if syncing_threshold:
                    return
                value = int(slider.value)
                if str(threshold.value or "").strip() != str(value):
                    syncing_threshold = True
                    threshold.value = str(value)
                    syncing_threshold = False
                sync_preset_states()
                dirty.sync()

            threshold.on_value_change(lambda _: on_threshold_input())
            slider.on_value_change(lambda _: on_slider_change())

            async def save() -> None:
                if not save_button.enabled:
                    return
                value = whole_number(threshold.value)
                if value is None or not 1 <= value <= 99:
                    notify_error(
                        ValueError(
                            ui_text("system_settings.invalid_compaction_threshold")
                        )
                    )
                    return
                limits: dict[str, int] = {}
                for name, label in SUGGESTION_LIMIT_LABELS.items():
                    low, high = SUGGESTION_LIMITS[name]
                    limit = whole_number(suggestion_limits[name].value)
                    if limit is None or not low <= limit <= high:
                        notify_error(
                            ValueError(
                                ui_text(
                                    "system_settings.invalid_input_suggestion_limit",
                                    label=ui_text(f"system_settings.{label}"),
                                    low=low,
                                    high=high,
                                )
                            )
                        )
                        return
                    limits[name] = limit
                save_button.disable()
                try:
                    saved = await config.update_async(
                        **limits,
                        input_suggestions_enabled=suggestions.value,
                        reasoning_effort=reasoning.value,
                        auto_compaction_threshold_percent=value,
                        include_generated_images_in_context=images.value,
                        coding_agent_persistent_history=history.value,
                    )
                    if not view.is_deleted:
                        with view:
                            if saved:
                                dirty.mark_saved()
                            ui.notify(
                                ui_text(
                                    "system_settings.preferences_saved"
                                    if saved
                                    else "system_settings.preferences_save_failed"
                                ),
                                type="positive" if saved else "negative",
                            )
                finally:
                    if not view.is_deleted:
                        save_button.enable()

            with ui.row().classes(STYLES["classes.items_center_gap_2"]):
                save_button = primary_button(
                    ui_text("system_settings.save_preferences"), on_click=save
                )
                dirty.build_badge()
            sync_preset_states()

        shell_denylist_settings()

        with ui.column().classes(STYLES["classes.section_surface"]):
            subheading(ui_text("system_settings.client_agent_files_title"))
            block(
                ui_text("system_settings.generated_agent_files"),
                ui_text("system_settings.generated_agent_files_description"),
            )
            path_row(str(repository.generated_directory))


async def system_settings(
    section: str, return_to: str, setup: int = 0, *, startup_job: str | None = None
) -> None:
    destination = chat_destination(return_to)
    if section == "connection":
        settings_connection(destination, bool(setup), startup_job=startup_job)
        return
    if section == "conversations":
        client_preferences(destination, startup_job=startup_job)
        return
    if section == "chat-history":
        chat_history_page(destination, startup_job=startup_job)
        return
    if section == "storage":
        await temporary_files_page(destination, startup_job=startup_job)
        return
    if section == "checkpoints":
        await checkpoints_page(destination, startup_job=startup_job)
        return

    connection = await connect_core()
    status = connection.status
    if (
        startup_job is None
        and status
        and not status.chat_ready
        and status.state in {"starting", "error"}
    ):
        startup_job = status.startup_job_id or ""
    with page(
        SETTINGS[section],
        "",
        destination,
        section,
        connection_state=connection.badge_state,
        show_back=(
            startup_job is not None
            or connection.kind == "manual"
            or bool(status and status.chat_ready)
        ),
        startup_job=startup_job,
    ):
        if connection.kind == "unavailable":
            with (
                ui.column()
                .classes(
                    STYLES["classes.section_surface"]
                    + " "
                    + STYLES["classes.connection_error"]
                )
                .props(STYLES["props.role_alert"])
            ):
                block(
                    ui_text("system_settings.core_connection_failed"), connection.detail
                )
                fact(ui_text("system_settings.api_url"), config.base_url)
                with ui.row().classes(STYLES["classes.gap_2"]):
                    action_button(
                        ui_text("system_settings.retry_connection"), ui.navigate.reload
                    )
                    action_link(
                        ui_text("system_settings.edit_connection"),
                        route(
                            "/settings/connection",
                            destination,
                            startup_job=startup_job,
                        ),
                        tone="accent",
                    )
            return
        if status is None:
            with ui.column().classes(STYLES["classes.section_surface"]):
                block(ui_text("system_settings.external_provider"), connection.detail)
                fact(ui_text("system_settings.api_url"), config.base_url)
                if section == "server":
                    fact(ui_text("system_settings.chat_model"), config.default_model)
                    fact(
                        ui_text("system_settings.context"),
                        ui_text(
                            "system_settings.token_count",
                            count=config.get_context_length(),
                        ),
                    )
                action_link(
                    ui_text("system_settings.edit_connection"),
                    route(
                        "/settings/connection",
                        destination,
                        startup_job=startup_job,
                    ),
                    tone="accent",
                )
            return
        client = CoreClient()
        if section == "server":
            await _server_overview(client, status, destination, startup_job=startup_job)
        elif section == "models":
            model_inventory(
                client,
                status.profile_configuration(),
                destination,
                startup_job=startup_job,
            )


async def _server_overview(
    client: CoreClient,
    status: CoreStatus,
    destination: str,
    *,
    startup_job: str | None = None,
) -> None:
    active = status.ready_profile
    saved_model = (status.saved_profile or {}).get("model_id")
    with ui.column().classes(STYLES["classes.section_surface"]):
        fact(ui_text("system_settings.api_url"), config.base_url)
        fact(
            ui_text("system_settings.chat_model"),
            active.api_model
            if active
            else ui_text(f"system_settings.model_{status.state}"),
        )
        if active:
            fact(
                ui_text("system_settings.context"),
                ui_text("system_settings.token_count", count=active.context_tokens),
            )
            fact(ui_text("system_settings.memory_mode"), active.mode_id.upper())
        if saved_model and (not active or saved_model != active.model_id):
            fact(ui_text("system_settings.profile_at_next_startup"), saved_model)
        with ui.row().classes(STYLES["classes.gap_2"]):
            action_link(
                ui_text("system_settings.change_startup_profile"),
                profile_link(
                    status.profile_configuration(),
                    destination,
                    startup_job=startup_job,
                ),
                tone="accent",
            )
            action_link(
                ui_text("system_settings.edit_connection"),
                route(
                    "/settings/connection",
                    destination,
                    startup_job=startup_job,
                ),
            )
            if status.startup_job_id or status.error:
                action_link(
                    ui_text(
                        "system_settings.view_startup"
                        if status.startup_job_id
                        else "system_settings.review_startup_error"
                    ),
                    activity_link(destination, status.startup_job_id or ""),
                )
        inference_activity(client, status)

    with ui.column().classes(STYLES["classes.section_surface"]):
        try:
            hardware = await client.hardware()
        except CoreProblem as error:
            block(ui_text("system_settings.hardware_unavailable"), str(error))
        else:
            block(
                ui_text("system_settings.server_hardware"), hardware_summary(hardware)
            )

    diagnostic = json.dumps(
        status.model_dump(
            include={
                "version",
                "boot_id",
                "revision",
                "state",
                "saved_profile",
                "job_id",
                "error",
            }
        ),
        indent=2,
    )
    action_button(
        ui_text("system_settings.copy_diagnostics"),
        partial(copy_text, diagnostic, "system_settings.diagnostics_copied"),
        icon=STYLES["props.copy_icon"],
    )


def model_inventory(
    client: CoreClient, profile: dict, destination: str, *, startup_job: str | None
) -> None:
    pending_remove: str | None = None

    def ask_remove(model_id: str, confirmation: str) -> None:
        nonlocal pending_remove
        pending_remove = model_id
        confirm_text.set_text(confirmation)
        confirm_dialog.open()

    async def confirm_remove() -> None:
        nonlocal pending_remove
        model_id = pending_remove
        pending_remove = None
        confirm_dialog.close()
        if not model_id:
            return
        try:
            await client.start_job("remove", model_id=model_id)
        except CoreProblem as error:
            notify_error(error)

    with (
        ui.dialog() as confirm_dialog,
        ui.card().classes(STYLES["classes.file_dialog"]),
    ):
        subheading(ui_text("system_settings.remove_model_title"))
        confirm_text = ui.label("")
        with ui.row().classes(STYLES["classes.gap_2"]):
            action_button(ui_text("system_settings.keep_model"), confirm_dialog.close)
            action_button(
                ui_text("system_settings.remove"), confirm_remove, tone="danger"
            )

    async def load_inventory() -> dict:
        inventory, status = await asyncio.gather(client.catalog(), client.status())
        active = status.ready_profile
        return {
            **inventory,
            "active_chat_model_id": active.model_id if active else None,
            "profile": inventory.get("profile")
            or status.profile_configuration()
            or profile,
        }

    def render(jobs, inventory):
        chat_models = inventory["models"]
        optional_models = inventory.get("optional_models", ())
        if not chat_models and not optional_models:
            ui.label(ui_text("system_settings.no_models_available"))
            return
        configured = inventory["profile"]
        configured_id = configured.get("model_id")
        active_id = inventory["active_chat_model_id"]
        if chat_models:
            subheading(ui_text("system_settings.chat_models"))
            with ui.column().classes(STYLES["classes.surface"]):
                for model in sorted(
                    chat_models, key=lambda item: item["id"] != active_id
                ):
                    active = model["id"] == active_id
                    available = any(mode["available"] for mode in model["modes"])
                    selection = None
                    if available and not active:
                        draft = (
                            configured
                            if model["id"] == configured_id
                            else {"model_id": model["id"]}
                        )
                        selection = (
                            ui_text("system_settings.use_model"),
                            profile_link(
                                draft, destination, "runtime", startup_job=startup_job
                            ),
                        )
                    row_for_inventory_model(
                        client,
                        model,
                        jobs,
                        active=active,
                        selection=selection,
                        reason=None
                        if available or active
                        else ui_text(
                            "system_settings.no_qualified_memory_mode_for_this_hardware"
                        ),
                        on_remove=ask_remove,
                    )
        if optional_models:
            configured_model = next(
                (model for model in chat_models if model["id"] == configured_id), {}
            )
            capabilities = {
                item["id"]: item for item in configured_model.get("features", ())
            }
            subheading(ui_text("system_settings.optional_models"))
            with ui.column().classes(STYLES["classes.surface"]):
                for model in optional_models:
                    optional_inventory_row(
                        client,
                        model,
                        jobs,
                        configured,
                        capabilities.get(model["id"], {}),
                        destination,
                        startup_job=startup_job,
                        on_remove=ask_remove,
                    )

    job_poll(client, render, load_inventory=load_inventory)


def optional_inventory_row(
    client: CoreClient,
    model: dict,
    jobs: list[CoreJob],
    profile: dict,
    capability: dict,
    destination: str,
    *,
    startup_job: str | None,
    on_remove=None,
) -> None:
    model_id = model["id"]
    features = set(profile.get("features", ()))
    compatible = bool(profile) and feature_matches_mode(capability, profile["mode_id"])
    selection = None
    deselection = None
    if model_id in features:
        draft = {**profile, "features": sorted(features - {model_id})}
        deselection = profile_link(
            draft, destination, "review", startup_job=startup_job
        )
    elif compatible:
        draft = {**profile, "features": sorted(features | {model_id})}
        selection = (
            ui_text("system_settings.enable_optional_model"),
            profile_link(draft, destination, "review", startup_job=startup_job),
        )
    row_for_inventory_model(
        client,
        model,
        jobs,
        active=model["active"],
        selection=selection,
        deselection=deselection,
        reason=None
        if compatible
        else capability.get("reason")
        or ui_text("system_settings.optional_model_needs_profile"),
        on_remove=on_remove,
        selection_tooltip=ui_text("system_settings.enable_in_profile_tooltip"),
        deselection_tooltip=ui_text("system_settings.disable_in_profile_tooltip"),
    )
