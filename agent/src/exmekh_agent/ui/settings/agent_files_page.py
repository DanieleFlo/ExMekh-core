"""Review Core checkpoint storage and save its startup policy."""

from collections.abc import Callable

from nicegui import ui

from exmekh_agent.config import config
from exmekh_agent.exmekh_bridge.capabilities.capability_repository import (
    CapabilityRepository,
)
from exmekh_agent.exmekh_bridge.providers.core_management import (
    CheckpointFile,
    CheckpointPolicy,
    CheckpointStorage,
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
            client = CoreClient()
            storage = await client.checkpoint_storage()
        except CoreProblem as error:
            loading.set_text(
                ui_text("system_settings.checkpoint_storage_unsupported")
                if error.status == 404
                else str(error)
            )
        else:
            result.clear()
            with result:
                if storage.policy is not None:
                    _checkpoint_policy(client, storage.policy)
                _checkpoint_inventory(client, storage)

    ui.timer(0, load, once=True)


def _checkpoint_inventory(client: CoreClient, storage: CheckpointStorage) -> None:
    view = ui.context.client
    shown = 20
    pending: CheckpointFile | None = None
    removing = False

    def choose(checkpoint: CheckpointFile) -> None:
        nonlocal pending
        if removing:
            return
        pending = checkpoint
        path_label.set_text(checkpoint.path)
        confirm.open()

    async def remove() -> None:
        nonlocal pending, removing, storage
        if pending is None or removing:
            return
        checkpoint, pending = pending, None
        removing = True
        confirm.close()
        try:
            try:
                await client.delete_checkpoint(checkpoint)
            except CoreProblem as error:
                if error.code != "CHECKPOINT_NOT_FOUND":
                    raise
            if view.is_deleted:
                return
            storage = await client.checkpoint_storage()
            if not view.is_deleted:
                with view:
                    render.refresh()
        except CoreProblem as error:
            if not view.is_deleted:
                with view:
                    notify_error(error)
        finally:
            removing = False

    with ui.dialog() as confirm, ui.card().classes(STYLES["classes.file_dialog"]):
        title("system_settings.checkpoint_delete_title")
        path_label = ui.label().classes(STYLES["classes.file_path"])
        with ui.row():
            action_button(ui_text("system_settings.keep_files"), confirm.close)
            action_button(ui_text("system_settings.remove"), remove, tone="danger")

    def show_more() -> None:
        nonlocal shown
        shown += 20
        render.refresh()

    @ui.refreshable
    def render() -> None:
        title("system_settings.checkpoint_files")
        if storage.directory is not None:
            ui.label(storage.directory).classes(STYLES["classes.file_path"])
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
        if storage.system_prompt_hits:
            ui.label(
                ui_text(
                    "system_settings.system_prompt_cache_hits",
                    count=storage.system_prompt_hits,
                )
            ).classes(STYLES["classes.item_detail"])
        if storage.agentic.files:
            ui.label(ui_text("system_settings.checkpoint_private_lifetime")).classes(
                STYLES["classes.item_detail"]
            )
        if storage.directory is None:
            return
        if not storage.checkpoints:
            ui.label(ui_text("system_settings.checkpoint_files_empty"))
        for checkpoint in storage.checkpoints[:shown]:
            _checkpoint_row(checkpoint, lambda item=checkpoint: choose(item))
        if shown < len(storage.checkpoints):
            action_button(ui_text("system_settings.checkpoint_show_more"), show_more)

    render()


def _checkpoint_row(checkpoint: CheckpointFile, remove: Callable[[], None]) -> None:
    known_kinds = {
        "system_prompt",
        "cold",
        "continued",
        "evict",
        "shutdown",
        "agent_session",
        "agent_history",
        "unreadable",
    }
    kind = ui_text(
        f"system_settings.checkpoint_kind_{checkpoint.kind}"
        if checkpoint.kind in known_kinds
        else "system_settings.checkpoint_kind_unspecified"
    )
    with ui.column().classes(STYLES["classes.item"]):
        with ui.row().classes(
            STYLES["classes.w_full_items_center_justify_between_gap_3"]
        ):
            if checkpoint.tokens is not None and checkpoint.hits is not None:
                detail = ui_text(
                    "system_settings.checkpoint_file_detail",
                    size=format_file_size(checkpoint.bytes),
                    tokens=checkpoint.tokens,
                    hits=checkpoint.hits,
                )
            else:
                detail = format_file_size(checkpoint.bytes)
            block(kind, detail)
            remove_button = action_button(
                "", remove, tone="danger", icon=STYLES["icons.remove_model"]
            ).classes(STYLES["classes.model_remove"])
            label = ui_text(
                "system_settings.checkpoint_delete_label", name=checkpoint.name
            )
            remove_button.props["aria-label"] = label
            remove_button.props["title"] = label
        ui.label(checkpoint.path).classes(STYLES["classes.file_path"])


def _checkpoint_policy(client: CoreClient, policy: CheckpointPolicy) -> None:
    title("system_settings.checkpoint_settings")
    ui.label(ui_text("system_settings.checkpoint_default_policy")).classes(
        STYLES["classes.item_detail"]
    )
    count_on = ui.switch(
        ui_text("system_settings.checkpoint_file_limit_enabled"),
        value=policy.file_limit_enabled,
    )
    count = _checkpoint_number("system_file_limit", policy.system_file_limit)
    count.bind_enabled_from(count_on, "value")
    budget_on = ui.switch(
        ui_text("system_settings.checkpoint_budget_enabled"),
        value=policy.budget_enabled,
    )
    budget = _checkpoint_number("budget_mib", policy.budget_mib)
    budget.bind_enabled_from(budget_on, "value")
    minimum = _checkpoint_number("minimum_tokens", policy.minimum_tokens)
    view = ui.context.client

    async def save() -> None:
        nonlocal policy
        if not apply.enabled:
            return
        files = (
            whole_number(count.value) if count_on.value else policy.system_file_limit
        )
        size = policy.budget_mib
        if budget_on.value:
            size = whole_number(budget.value) if budget.value else None
        tokens = whole_number(minimum.value) if minimum.value else None
        if (
            files is None
            or (budget_on.value and budget.value and size is None)
            or (minimum.value and tokens is None)
        ):
            notify_error(
                ValueError(ui_text("system_settings.checkpoint_invalid_policy"))
            )
            return
        apply.disable()
        try:
            saved = await client.save_checkpoint_policy(
                CheckpointPolicy(
                    budget_mib=size,
                    minimum_tokens=tokens,
                    budget_enabled=budget_on.value,
                    file_limit_enabled=count_on.value,
                    system_file_limit=files,
                )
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
        else:
            policy = saved
        finally:
            if not view.is_deleted:
                apply.enable()

    apply = action_button(
        ui_text("system_settings.save_checkpoint_settings"), save, tone="accent"
    )


def _checkpoint_number(field: str, value: int | None) -> ui.input:
    return (
        ui.input(
            ui_text(f"system_settings.checkpoint_{field}"),
            value=str(value) if value is not None else "",
        )
        .props(STYLES["props.positive_integer"])
        .classes(STYLES["classes.w_full_max_w_lg"])
    )


def title(key: str) -> None:
    ui.label(ui_text(key)).props(STYLES["props.subheading"]).classes(
        STYLES["classes.font_medium"]
    )
