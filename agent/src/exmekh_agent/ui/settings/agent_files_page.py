"""Review Core checkpoint storage and save its startup policy."""

from nicegui import ui

from exmekh_agent.config import config
from exmekh_agent.exmekh_bridge.capabilities.capability_repository import (
    CapabilityRepository,
)
from exmekh_agent.exmekh_bridge.providers.core_management import (
    CheckpointPolicy,
    CoreClient,
    CoreProblem,
)
from exmekh_agent.ui.resources import ui_text
from exmekh_agent.ui.settings.core_views import (
    STYLES,
    action_button,
    block,
    fact,
    notify_error,
    page,
    whole_number,
)
from exmekh_agent.utils.formatting import format_file_size


async def agent_files_page(destination: str, *, startup_job: str | None) -> None:
    repository = CapabilityRepository()
    view = ui.context.client
    with page(
        ui_text("system_settings.agent_files"),
        ui_text("system_settings.agent_files_description"),
        destination,
        "agent-files",
        startup_job=startup_job,
    ):
        _checkpoint_storage()
        with ui.column().classes(STYLES["classes.section_surface"]):
            title("system_settings.agent_file_settings")
            block(
                ui_text("system_settings.generated_agent_files"),
                ui_text("system_settings.generated_agent_files_description"),
            )
            ui.label(str(repository.generated_directory)).classes(
                STYLES["classes.file_path"]
            )
            history = ui.switch(
                ui_text("system_settings.reuse_coding_history"),
                value=config.coding_agent_persistent_history,
            )
            ui.label(
                ui_text("system_settings.reuse_coding_history_description")
            ).classes(STYLES["classes.item_detail"])

            async def save_history() -> None:
                if not apply.enabled:
                    return
                apply.disable()
                try:
                    saved = await config.update_async(
                        coding_agent_persistent_history=history.value
                    )
                    if not view.is_deleted:
                        with view:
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
                        apply.enable()

            apply = action_button(
                ui_text("system_settings.save_preferences"), save_history
            )


def _checkpoint_storage() -> None:
    with ui.column().classes(STYLES["classes.section_surface"]):
        title("system_settings.core_checkpoint_storage")
        result = ui.column().classes(STYLES["classes.w_full_gap_1"])

    async def load() -> None:
        with result:
            loading = ui.label(ui_text("system_settings.checking_checkpoints"))
        try:
            storage = await CoreClient().checkpoint_storage()
        except CoreProblem as error:
            loading.set_text(
                ui_text("system_settings.checkpoint_storage_unsupported")
                if error.status == 404
                else str(error)
            )
        else:
            result.clear()
            with result:
                groups = [("durable", storage.durable), ("agentic", storage.agentic)]
                if storage.policy is not None:
                    groups.insert(1, ("system_prompts", storage.system_prompts))
                for key, usage in groups:
                    fact(
                        ui_text(f"system_settings.checkpoints_{key}"),
                        ui_text(
                            "system_settings.checkpoint_usage",
                            count=usage.files,
                            size=format_file_size(usage.bytes),
                        ),
                    )
                if storage.policy is not None:
                    block(
                        ui_text(
                            "system_settings.system_prompt_cache_hits",
                            count=storage.system_prompt_hits,
                        ),
                        ui_text("system_settings.system_prompt_cache_detail"),
                    )
                    _checkpoint_policy(storage.policy)
                ui.label(ui_text("system_settings.checkpoints_core_managed")).classes(
                    STYLES["classes.item_detail"]
                )

    ui.timer(0, load, once=True)


def _checkpoint_policy(policy: CheckpointPolicy) -> None:
    title("system_settings.checkpoint_settings")
    ui.label(ui_text("system_settings.checkpoint_default_policy")).classes(
        STYLES["classes.item_detail"]
    )
    inputs = []
    for field in ("budget_mib", "minimum_tokens"):
        value = getattr(policy, field)
        control = (
            ui.input(
                ui_text(f"system_settings.checkpoint_{field}"),
                value=str(value) if value is not None else "",
            )
            .props(STYLES["props.positive_integer"])
            .classes(STYLES["classes.w_full_max_w_lg"])
        )
        inputs.append(control)
    view = ui.context.client

    async def save() -> None:
        if not apply.enabled:
            return
        values = [
            whole_number(control.value) if control.value else None for control in inputs
        ]
        if any(
            control.value and value is None
            for control, value in zip(inputs, values, strict=True)
        ):
            notify_error(
                ValueError(ui_text("system_settings.checkpoint_invalid_policy"))
            )
            return
        apply.disable()
        try:
            await CoreClient().save_checkpoint_policy(
                CheckpointPolicy(budget_mib=values[0], minimum_tokens=values[1])
            )
            if not view.is_deleted:
                with view:
                    ui.notify(
                        ui_text("system_settings.checkpoint_settings_saved"),
                        type="positive",
                    )
        except CoreProblem as error:
            if not view.is_deleted:
                with view:
                    notify_error(error)
        finally:
            if not view.is_deleted:
                apply.enable()

    apply = action_button(
        ui_text("system_settings.save_checkpoint_settings"), save, tone="accent"
    )


def title(key: str) -> None:
    ui.label(ui_text(key)).props(STYLES["props.subheading"]).classes(
        STYLES["classes.font_medium"]
    )
