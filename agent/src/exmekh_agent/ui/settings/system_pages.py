"""System pages for a connection, model inventory and Agent preferences."""

import asyncio
import json

from exmekh_lib.core.models.reasoning_effort import ReasoningEffortLMX
from nicegui import ui

from exmekh_agent.config import config
from exmekh_agent.config.provider import DEFAULTS as PROVIDER_DEFAULTS
from exmekh_agent.exmekh_bridge.providers.core_management import (
    CoreClient,
    CoreJob,
    CoreProblem,
    CoreStatus,
    connect_core,
    validated_url,
)
from exmekh_agent.ui.resources import ui_text
from exmekh_agent.ui.settings.agent_files_page import agent_files_page
from exmekh_agent.ui.settings.chat_history_page import chat_history_page
from exmekh_agent.ui.settings.core_navigation import (
    SETTINGS,
    activity_link,
    chat_destination,
    feature_matches_mode,
    gate,
    profile_link,
)
from exmekh_agent.ui.settings.core_views import (
    STYLES,
    action_button,
    action_link,
    block,
    fact,
    hardware_summary,
    inference_activity,
    job_poll,
    notify_error,
    page,
    row_for_inventory_model,
    whole_number,
)
from exmekh_agent.ui.settings.temporary_files_page import temporary_files_page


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
    ):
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
        protocol = ui.select(
            PROVIDER_DEFAULTS["api_types"],
            label=ui_text("system_settings.inference_protocol"),
            value=config.api_type,
        ).classes(STYLES["classes.w_full_max_w_xl"])
        status = ui.label("").props(STYLES["props.role_status"])
        if initial_setup:
            ui.label(
                ui_text(
                    "system_settings.start_core_in_its_checkout_then_verify_the_connection"
                )
            )
            with ui.row().classes(STYLES["classes.items_center"]):
                ui.code("./start-ds4-server.sh", language="bash")
                action_button(
                    ui_text("system_settings.copy_command"),
                    lambda: ui.clipboard.write("./start-ds4-server.sh"),
                )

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
                    status.set_text(ui_text("system_settings.connection_save_failed"))
                    return
                if initial_setup:
                    ui.navigate.to(gate(connection, destination) or destination)
                else:
                    address.value = url
                    status.set_text(ui_text("system_settings.connection_saved"))
            except CoreProblem as error:
                if not view.is_deleted:
                    status.set_text(str(error))
            finally:
                if not view.is_deleted:
                    for control in controls:
                        control.enable()

        verify_button = (
            ui.button(
                ui_text("system_settings.verify_and_save_connection"), on_click=verify
            )
            .props(STYLES["props.unelevated_no_caps"])
            .classes(STYLES["classes.primary"])
        )
        if initial_setup:
            retry = ui.timer(1.5, reconnect, immediate=False)


def client_preferences(destination: str, *, startup_job: str | None) -> None:
    view = ui.context.client
    with page(
        ui_text("system_settings.conversations"),
        ui_text("system_settings.defaults_for_conversations_in_agent"),
        destination,
        "conversations",
        startup_job=startup_job,
    ):
        reasoning = ui.select(
            [effort.value for effort in ReasoningEffortLMX],
            value=config.reasoning_effort,
            label=ui_text("system_settings.reasoning_effort"),
        ).classes(STYLES["classes.w_full_max_w_lg"])
        threshold = ui.input(
            ui_text("system_settings.automatic_compaction"),
            value=str(config.auto_compaction_threshold_percent),
        ).props(STYLES["props.compaction_threshold"])
        images = ui.switch(
            ui_text("system_settings.send_generated_images_to_the_agent"),
            value=config.include_generated_images_in_context,
        )

        async def save() -> None:
            if not save_button.enabled:
                return
            value = whole_number(threshold.value)
            if value is None or not 1 <= value <= 99:
                notify_error(
                    ValueError(ui_text("system_settings.invalid_compaction_threshold"))
                )
                return
            save_button.disable()
            try:
                saved = await config.update_async(
                    reasoning_effort=reasoning.value,
                    auto_compaction_threshold_percent=value,
                    include_generated_images_in_context=images.value,
                )
                if not view.is_deleted:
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

        save_button = (
            ui.button(ui_text("system_settings.save_preferences"), on_click=save)
            .props(STYLES["props.unelevated_no_caps"])
            .classes(STYLES["classes.primary"])
        )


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
    if section == "agent-files":
        await agent_files_page(destination, startup_job=startup_job)
        return

    connection = await connect_core()
    status = connection.status
    if (
        startup_job is None
        and status
        and not status.chat_ready
        and status.state in {"starting", "error"}
    ):
        startup_job = status.job_id or ""
    with page(
        SETTINGS[section],
        "",
        destination,
        section,
        connection_state=(
            "connected"
            if status
            else "unavailable"
            if connection.kind == "unavailable"
            else None
        ),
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
                action_button(
                    ui_text("system_settings.retry_connection"), ui.navigate.reload
                )
            return
        if status is None:
            block(ui_text("system_settings.external_provider"), connection.detail)
            fact(ui_text("system_settings.api_url"), config.base_url)
            if section == "server":
                fact(ui_text("system_settings.chat_model"), config.default_model)
                fact(
                    ui_text("system_settings.context"),
                    ui_text(
                        "system_settings.token_count", count=config.get_context_length()
                    ),
                )
            return
        client = CoreClient()
        if section == "server":
            await _server_overview(client, status, destination)
        elif section == "models":
            model_inventory(
                client,
                status.profile_configuration(),
                destination,
                startup_job=startup_job,
            )


async def _server_overview(
    client: CoreClient, status: CoreStatus, destination: str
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
        if status.job_id or status.error:
            action_link(
                ui_text(
                    "system_settings.view_startup"
                    if status.job_id
                    else "system_settings.review_startup_error"
                ),
                activity_link(destination, status.job_id or ""),
            )
        inference_activity(client, status)

    try:
        hardware = await client.hardware()
    except CoreProblem as error:
        block(ui_text("system_settings.hardware_unavailable"), str(error))
    else:
        block(ui_text("system_settings.server_hardware"), hardware_summary(hardware))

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
        lambda: ui.clipboard.write(diagnostic),
    )


def model_inventory(
    client: CoreClient, profile: dict, destination: str, *, startup_job: str | None
) -> None:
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
            ui.label(ui_text("system_settings.chat_models")).props(
                STYLES["props.subheading"]
            ).classes(STYLES["classes.font_medium"])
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
                    )
        if optional_models:
            configured_model = next(
                (model for model in chat_models if model["id"] == configured_id), {}
            )
            capabilities = {
                item["id"]: item for item in configured_model.get("features", ())
            }
            ui.label(ui_text("system_settings.optional_models")).props(
                STYLES["props.subheading"]
            ).classes(STYLES["classes.font_medium"])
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
    )
