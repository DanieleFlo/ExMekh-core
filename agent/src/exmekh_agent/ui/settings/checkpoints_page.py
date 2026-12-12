"""Review Core checkpoint storage and save its startup policy."""

from collections.abc import Callable

from nicegui import ui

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
    DirtyTracker,
    action_button,
    block,
    fact,
    notify_error,
    page,
    path_row,
    primary_button,
    subheading,
    whole_number,
)
from exmekh_agent.utils.formatting import format_file_size

KNOWN_CHECKPOINT_KINDS = frozenset(
    {
        "system_prompt",
        "cold",
        "continued",
        "evict",
        "shutdown",
        "agent_session",
        "agent_history",
        "unreadable",
    }
)


async def checkpoints_page(destination: str, *, startup_job: str | None) -> None:
    with page(
        ui_text("system_settings.checkpoints"),
        ui_text("system_settings.checkpoints_description"),
        destination,
        "checkpoints",
        startup_job=startup_job,
    ):
        _checkpoint_storage()


def _checkpoint_storage() -> None:
    with ui.column().classes(STYLES["classes.section_surface"]):
        subheading(ui_text("system_settings.core_checkpoint_storage"))
        result = ui.column().classes(STYLES["classes.w_full_gap_1"])

    async def load() -> None:
        view = ui.context.client
        with result:
            loading = ui.label(ui_text("system_settings.checking_checkpoints"))
        try:
            client = CoreClient()
            storage = await client.checkpoint_storage()
        except CoreProblem as error:
            if not view.is_deleted:
                loading.set_text(
                    ui_text("system_settings.checkpoint_storage_unsupported")
                    if error.status == 404
                    else str(error)
                )
            return
        if not view.is_deleted:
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
            await client.delete_checkpoint(checkpoint, ignore_missing=True)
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

    def ask_remove_all() -> None:
        if removing or not storage.checkpoints:
            return
        remove_all_detail.set_text(
            ui_text(
                "system_settings.checkpoint_remove_all_confirm",
                count=len(storage.checkpoints),
                size=format_file_size(storage.checkpoints_bytes),
            )
        )
        confirm_all.open()

    async def remove_all() -> None:
        nonlocal removing, storage
        if removing or not storage.checkpoints:
            return
        items = list(storage.checkpoints)
        removing = True
        confirm_all.close()
        try:
            removed, error = await client.delete_checkpoints(items)
            if error is not None and not view.is_deleted:
                with view:
                    notify_error(error)
            if view.is_deleted:
                return
            storage = await client.checkpoint_storage()
            if not view.is_deleted:
                with view:
                    if removed == len(items):
                        ui.notify(
                            ui_text(
                                "system_settings.checkpoints_removed", count=removed
                            ),
                            type="positive",
                        )
                    elif removed:
                        ui.notify(
                            ui_text(
                                "system_settings.checkpoints_removed_partial",
                                removed=removed,
                                total=len(items),
                            ),
                            type="warning",
                        )
                    render.refresh()
        except CoreProblem as error:
            if not view.is_deleted:
                with view:
                    notify_error(error)
        finally:
            removing = False

    with ui.dialog() as confirm, ui.card().classes(STYLES["classes.file_dialog"]):
        subheading(ui_text("system_settings.checkpoint_delete_title"))
        path_label = ui.label().classes(STYLES["classes.file_path"])
        with ui.row().classes(STYLES["classes.gap_2"]):
            action_button(ui_text("system_settings.keep_files"), confirm.close)
            action_button(ui_text("system_settings.remove"), remove, tone="danger")

    with ui.dialog() as confirm_all, ui.card().classes(STYLES["classes.file_dialog"]):
        subheading(ui_text("system_settings.checkpoint_remove_all_title"))
        remove_all_detail = ui.label("")
        with ui.row().classes(STYLES["classes.gap_2"]):
            action_button(ui_text("system_settings.keep_files"), confirm_all.close)
            action_button(
                ui_text("system_settings.checkpoint_remove_all"),
                remove_all,
                tone="danger",
            )

    def show_more() -> None:
        nonlocal shown
        shown += 20
        render.refresh()

    @ui.refreshable
    def render() -> None:
        with ui.row().classes(
            STYLES["classes.w_full_items_center_justify_between_gap_3"]
        ):
            subheading(ui_text("system_settings.checkpoint_files"))
            if len(storage.checkpoints) > 1:
                action_button(
                    ui_text("system_settings.checkpoint_remove_all"),
                    ask_remove_all,
                    tone="danger",
                )
        if storage.directory is not None:
            path_row(storage.directory)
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
    kind = ui_text(
        f"system_settings.checkpoint_kind_{checkpoint.kind}"
        if checkpoint.kind in KNOWN_CHECKPOINT_KINDS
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
        ui.label(checkpoint.name).classes(STYLES["classes.file_path"]).tooltip(
            checkpoint.path
        )


def _checkpoint_policy(client: CoreClient, policy: CheckpointPolicy) -> None:
    subheading(ui_text("system_settings.checkpoint_settings"))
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
    ui.label(ui_text("system_settings.checkpoint_budget_hint")).classes(
        STYLES["classes.item_detail"]
    )
    minimum = _checkpoint_number("minimum_tokens", policy.minimum_tokens)
    view = ui.context.client
    dirty = DirtyTracker(
        lambda: (
            bool(count_on.value),
            str(count.value or "").strip(),
            bool(budget_on.value),
            str(budget.value or "").strip(),
            str(minimum.value or "").strip(),
        )
    )
    dirty.bind(count_on, count, budget_on, budget, minimum)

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
            if not view.is_deleted:
                with view:
                    dirty.mark_saved()
        finally:
            if not view.is_deleted:
                apply.enable()

    with ui.row().classes(STYLES["classes.items_center_gap_2"]):
        apply = primary_button(
            ui_text("system_settings.save_checkpoint_settings"), save
        )
        dirty.build_badge()


def _checkpoint_number(field: str, value: int | None) -> ui.input:
    return (
        ui.input(
            ui_text(f"system_settings.checkpoint_{field}"),
            value=str(value) if value is not None else "",
        )
        .props(STYLES["props.positive_integer"])
        .classes(STYLES["classes.w_full_max_w_lg"])
    )
