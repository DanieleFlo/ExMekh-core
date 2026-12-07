"""Choose, review, and apply a Core startup profile."""

from functools import partial
from uuid import uuid4

from nicegui import ui

from exmekh_agent.exmekh_bridge.providers.core_management import (
    CoreClient,
    CoreProblem,
    CoreStatus,
    connect_core,
)
from exmekh_agent.ui.resources import ui_text
from exmekh_agent.ui.settings.core_navigation import (
    FEATURES,
    STEPS,
    activity_link,
    chat_destination,
    feature_matches_mode,
    route,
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
    primary_button,
    row_for_model,
    subheading,
    whole_number,
)
from exmekh_agent.utils.formatting import format_file_size


def artifact_caption(item: dict) -> str:
    if item.get("installed"):
        return ui_text("system_settings.already_downloaded")
    if size := item.get("size_bytes"):
        missing = item.get("missing_bytes", size)
        if not missing:
            return ui_text("system_settings.available_for_verification")
        return ui_text(
            "system_settings.feature_download_remaining", size=format_file_size(missing)
        )
    return ""


class _SetupNavigation:
    """Keep the sidebar links and button destinations on the same draft."""

    def __init__(self, destination: str, startup_job: str | None) -> None:
        self._destination = destination
        self._startup_job = startup_job
        self._links: dict[str, ui.link] = {}
        self._targets: dict[str, str] = {}

    def link(self, step: str, options: dict) -> str:
        return route(
            f"/setup/{step}",
            self._destination,
            startup_job=self._startup_job,
            **options,
        )

    def go(self, step: str, options: dict) -> None:
        ui.navigate.to(self.link(step, options))

    def activity_link(self, job: str) -> str:
        return activity_link(self._destination, job, follow=True)

    def bind(self, links: dict[str, ui.link], targets: dict[str, str]) -> None:
        self._links = links
        self._targets = {step: targets[step] for step in links}
        for step, link in links.items():
            # Use the same event queue as the draft controls for ordinary clicks.
            link.props(STYLES["props.server_navigation"])
            link.on(
                "click",
                lambda _, step=step: self._follow(step),
                js_handler=(
                    "event => {"
                    "  if (event.button || event.ctrlKey || event.metaKey ||"
                    "      event.shiftKey || event.altKey) return;"
                    "  event.preventDefault();"
                    "  const href = event.currentTarget.href;"
                    "  if (href) window.exmekhSettingsLoading?.show(new URL(href));"
                    "  emit();"
                    "}"
                ),
            )

    def update(
        self, options: dict, *, blocked: tuple[str, ...] = (), block_all: bool = False
    ) -> None:
        for step, link in self._links.items():
            if block_all or step in blocked:
                self._targets.pop(step, None)
                link.props(STYLES["props.aria_disabled"], remove="href")
            else:
                target = self.link(step, options)
                self._targets[step] = target
                link.props(f'href="{target}"', remove="aria-disabled")

    def _follow(self, step: str) -> None:
        if target := self._targets.get(step):
            ui.navigate.to(target)
        else:
            ui.run_javascript("window.exmekhSettingsLoading?.clear()")


class _MemoryOptions:
    """Interpret the catalog's memory estimates on every setup step."""

    def __init__(self, model: dict) -> None:
        self._modes = {item["mode_id"]: item for item in model["modes"]}
        self._mtp = model.get("mtp") or {}

    @property
    def labels(self) -> dict[str, str]:
        return {key: item["label"] for key, item in self._modes.items()}

    @property
    def available(self) -> dict[str, str]:
        return {
            key: item["label"] for key, item in self._modes.items() if item["available"]
        }

    def label(self, mode: str) -> str:
        return self._modes[mode]["label"]

    def unavailable_reason(self, mode: str) -> str | None:
        return self._modes[mode]["reason"]

    def has_vision_estimate(self, mode: str) -> bool:
        return "estimated_max_context_tokens_with_vision" in self._modes[mode]

    def supports_mtp(self, mode: str) -> bool:
        return (
            mode in self._mtp.get("available_modes", ())
            and self.limit(mode, with_mtp=True) > 0
        )

    def mtp_unavailable_reason(self) -> str | None:
        reason = self._mtp.get("reason")
        return reason if isinstance(reason, str) and reason else None

    def mtp_caption(self) -> str:
        if self._mtp.get("embedded"):
            return ui_text("system_settings.mtp_embedded")
        return artifact_caption(self._mtp)

    def mtp_selection(self, mode: str, selection: bool | None) -> bool | None:
        if selection is not None or not self._mtp:
            return selection
        return self.supports_mtp(mode) and self._modes[mode].get("mtp_default", False)

    def limit(
        self, mode: str, with_vision: bool = False, *, with_mtp: bool = False
    ) -> int:
        option = self._modes[mode]
        base = option["estimated_max_context_tokens"]
        if with_mtp:
            key = (
                "estimated_max_context_tokens_with_mtp_and_vision"
                if with_vision
                else "estimated_max_context_tokens_with_mtp"
            )
            return option.get(key) or 0
        if with_vision:
            return option.get("estimated_max_context_tokens_with_vision", base) or 0
        return base or 0

    def runtime_limit(self, mode: str, with_vision: bool, with_mtp: bool) -> int:
        # The features step can still resolve a combination with no capacity.
        return self.limit(mode, with_vision, with_mtp=with_mtp) or self.limit(
            mode, with_mtp=with_mtp
        )

    def recommendation(self, mode: str, with_vision: bool, with_mtp: bool) -> int:
        return min(
            self._modes[mode]["recommended_context_tokens"],
            self.runtime_limit(mode, with_vision, with_mtp),
        )


async def setup_page(
    step: str,
    return_to: str,
    model: str = "",
    mode: str = "",
    tokens: int = 0,
    features: str = "",
    mtp: bool | None = None,
    startup_job: str | None = None,
) -> None:
    destination = chat_destination(return_to)
    navigation = _SetupNavigation(destination, startup_job)
    connection = await connect_core()
    if not connection.status:
        with page(
            STEPS[step],
            "",
            destination,
            setup_step=step,
            show_back=startup_job is not None or connection.kind == "manual",
            startup_job=startup_job,
            connection_state=connection.badge_state,
        ):
            ui.label(connection.detail or ui_text("system_settings.core_unavailable"))
            action_link(
                ui_text("system_settings.connection_settings"),
                route("/settings/connection", destination, startup_job=startup_job),
                tone="accent",
            )
            action_button(ui_text("system_settings.retry"), ui.navigate.reload)
        return
    status = connection.status
    saved = status.profile_configuration()
    if saved and not model:
        model = saved["model_id"]
        mode = saved["mode_id"]
        tokens = saved["context_tokens"]
        features = ",".join(saved["features"])
        mtp = saved.get("mtp")
    client = CoreClient()
    try:
        catalog = await client.catalog(refresh=step != "model")
    except CoreProblem as error:
        with page(
            STEPS[step],
            ui_text("system_settings.catalog_unavailable"),
            destination,
            setup_step=step,
            show_back=startup_job is not None or status.chat_ready,
            startup_job=startup_job,
            connection_state="connected",
        ):
            ui.label(str(error))
            action_link(
                ui_text("system_settings.retry"),
                route(
                    f"/setup/{step}",
                    destination,
                    model=model,
                    mode=mode,
                    tokens=tokens or None,
                    features=features,
                    mtp=mtp,
                    startup_job=startup_job,
                ),
                tone="accent",
            )
        return
    models = {item["id"]: item for item in catalog["models"]}
    if step != "model" and model not in models:
        with page(
            STEPS[step],
            "",
            destination,
            setup_step=step,
            setup_links={
                "model": route("/setup/model", destination, startup_job=startup_job)
            },
            show_back=startup_job is not None or status.chat_ready,
            startup_job=startup_job,
            connection_state="connected",
        ):
            ui.label(ui_text("system_settings.select_chat_model_to_continue"))
            action_link(
                ui_text("system_settings.choose_chat_model"),
                route("/setup/model", destination, startup_job=startup_job),
                tone="accent",
            )
        return
    host = catalog["hardware"]
    selected = models.get(model)
    params = {
        "model": model,
        "mode": mode,
        "tokens": tokens or None,
        "features": features,
        "mtp": mtp,
    }
    step_order = tuple(STEPS)
    available_steps = step_order if saved else step_order[: step_order.index(step)]
    step_targets = {key: navigation.link(key, params) for key in available_steps}
    with page(
        ui_text("system_settings.choose_chat_model")
        if step == "model"
        else STEPS[step],
        hardware_summary(host) if step == "model" else selected["name"],
        destination,
        setup_step=step,
        setup_links=step_targets,
        show_back=startup_job is not None or status.chat_ready,
        startup_job=startup_job,
        connection_state="connected",
    ) as (links, _, _):
        navigation.bind(links, step_targets)
        if step == "model":
            _render_model_step(client, params, navigation)
            return
        memory = _MemoryOptions(selected)
        eligible = memory.available
        if not eligible:
            ui.label(
                ui_text(
                    "system_settings.this_server_has_no_qualified_memory_mode_for_the_selected_model"
                )
            ).classes(STYLES["classes.text_negative"])
            action_link(
                ui_text("system_settings.choose_another_model"),
                navigation.link("model", {"model": ""}),
            )
            return
        if mode and mode not in eligible and step != "runtime":
            ui.label(ui_text("system_settings.choose_available_memory_mode"))
            action_link(
                ui_text("system_settings.adjust_memory_and_context"),
                navigation.link("runtime", params),
                tone="accent",
            )
            navigation.update(params, blocked=("features", "review"))
            return
        mode = mode if mode in eligible else next(iter(eligible))
        params = {**params, "mode": mode, "mtp": memory.mtp_selection(mode, mtp)}

        if step == "runtime":
            _render_runtime_step(params, selected, memory, navigation)
            return
        params["tokens"] = tokens or memory.recommendation(
            params["mode"], "vision" in features.split(","), bool(params["mtp"])
        )
        if step == "features":
            _render_features_step(params, selected, catalog, memory, navigation)
        else:
            await _render_review_step(
                params, selected["name"], memory, navigation, client, status
            )


def _render_model_step(
    client: CoreClient, params: dict, navigation: _SetupNavigation
) -> None:
    model = selected_model = params["model"]

    def selected_options() -> dict:
        return params if selected_model == model else {"model": selected_model}

    def advance() -> None:
        navigation.go("runtime", selected_options())

    def render(jobs, inventory):
        nonlocal selected_model
        items = inventory["models"]
        available = [
            item["id"]
            for item in items
            if any(mode["available"] for mode in item["modes"])
        ]
        if selected_model not in available:
            selected_model = available[0] if available else ""
        configure.set_enabled(bool(available))
        navigation.update(selected_options(), block_all=not available)
        with ui.column().classes(STYLES["classes.surface"]):
            for item in items:

                def choose(item_id=item["id"]) -> None:
                    nonlocal selected_model
                    selected_model = item_id
                    navigation.update(selected_options())

                row_for_model(
                    client,
                    item,
                    jobs,
                    choose=choose,
                    selected=selected_model == item["id"],
                )

    job_poll(client, render, load_inventory=client.catalog)
    ui.label(ui_text("system_settings.model_download_hint")).classes(
        STYLES["classes.item_detail"]
    )
    with ui.row().classes(STYLES["classes.action_row"]):
        configure = primary_button(
            ui_text("system_settings.configure_memory_and_context"),
            on_click=advance,
        )
        configure.disable()


def _render_runtime_step(
    params: dict, selected: dict, memory: _MemoryOptions, navigation: _SetupNavigation
) -> None:
    selected_mode, tokens, features, mtp = (
        params[key] for key in ("mode", "tokens", "features", "mtp")
    )
    with_vision = "vision" in features.split(",")
    if model_limit := selected.get("max_context_tokens"):
        fact(
            ui_text("system_settings.model_context_limit"),
            f"{model_limit:,} tokens",
        )
    with ui.row().classes(STYLES["classes.w_full_items_center_justify_between_gap_3"]):
        subheading(ui_text("system_settings.memory_mode"))
        action_button(
            ui_text("system_settings.refresh_estimate"),
            lambda: refresh_estimate(),
        ).tooltip(ui_text("system_settings.refresh_estimate_tooltip"))

    estimates = {}
    with (
        ui.column()
        .classes(STYLES["classes.surface"])
        .props(
            f'{STYLES["props.radiogroup"]} aria-label="{ui_text("system_settings.memory_mode")}"'
        )
    ):
        for key, label in memory.labels.items():
            available = key in memory.available
            with ui.column().classes(STYLES["classes.item"]):
                with ui.element("label").classes(STYLES["classes.choice"]):
                    radio = (
                        ui.element("input")
                        .props(STYLES["props.mode_radio"])
                        .classes(STYLES["classes.radio"])
                    )
                    if key == selected_mode:
                        radio.props(STYLES["props.checked"])
                    if not available:
                        radio.props(STYLES["props.disabled"])
                    else:
                        radio.on("change", lambda _, value=key: select_mode(value))
                    with ui.column().classes(STYLES["classes.gap_0"]):
                        ui.label(label).classes(STYLES["classes.item_title"])
                        estimate = ui.label().classes(STYLES["classes.item_detail"])
                        vision_estimate = ui.label().classes(
                            STYLES["classes.item_detail"]
                        )
                        estimates[key] = (estimate, vision_estimate)

    with ui.column().classes(STYLES["classes.section_surface"]):
        with ui.column().classes(STYLES["classes.w_full_gap_1"]):
            mtp_switch = ui.switch(
                ui_text("system_settings.mtp"),
                value=bool(mtp and memory.supports_mtp(selected_mode)),
            )
            mtp_switch.set_enabled(memory.supports_mtp(selected_mode))
            ui.label(ui_text("system_settings.mtp_description")).classes(
                STYLES["classes.item_detail"]
            )
            mtp_unavailable = ui.label(
                memory.mtp_unavailable_reason()
                or ui_text("system_settings.mtp_unavailable_for_mode")
            ).classes(STYLES["classes.item_detail"])
            mtp_unavailable.set_visibility(not memory.supports_mtp(selected_mode))

        def suggested_context() -> int:
            return memory.recommendation(selected_mode, with_vision, mtp_switch.value)

        def recommend() -> None:
            number.value = str(suggested_context() or "")

        presets: dict[int, ui.button] = {}
        with ui.column().classes(STYLES["classes.w_full_gap_1"]):
            number = (
                ui.input(
                    ui_text("system_settings.context_tokens"),
                    value=str(tokens or suggested_context() or ""),
                )
                .props(STYLES["props.positive_integer"])
                .classes(STYLES["classes.w_full_max_w_lg"])
            )
            guidance = (
                ui.label("")
                .classes(STYLES["classes.item_detail"])
                .props(STYLES["props.role_status"])
            )
            max_limit = max(memory.limit(key) for key in memory.available)
            with (
                ui.row()
                .classes(STYLES["classes.gap_2"])
                .props(
                    f'role=group aria-label="{ui_text("system_settings.context_presets")}"'
                ) as preset_row
            ):
                count = 4096
                while count <= max_limit:
                    label = ui_text("system_settings.use_context_limit", limit=count)
                    button = action_button(
                        f"{count // 1024}K", partial(number.set_value, str(count))
                    ).classes(STYLES["classes.context_preset"])
                    button.props(f'aria-label="{label}"').tooltip(label)
                    presets[count] = button
                    count *= 2
                suggested_preset = action_button("", recommend).classes(
                    STYLES["classes.context_preset"]
                )

    def current_options() -> dict:
        value = whole_number(number.value)
        return {
            **params,
            "mode": selected_mode,
            "tokens": value if value is not None and value > 0 else None,
            "mtp": mtp_switch.value if mtp is not None else None,
        }

    def refresh_estimate() -> None:
        navigation.go("runtime", current_options())

    def sync_context_controls() -> None:
        options = current_options()
        count = options["tokens"]
        limit = memory.runtime_limit(selected_mode, with_vision, mtp_switch.value)
        review_limit = memory.limit(
            selected_mode, with_vision, with_mtp=mtp_switch.value
        )
        suggested = suggested_context()
        description = ui_text("system_settings.recommended_context", limit=suggested)
        number.props["aria-description"] = description if suggested else None
        if suggested and limit:
            guidance.set_text(
                ui_text(
                    "system_settings.context_guidance",
                    recommended=suggested,
                    limit=limit,
                )
            )
            guidance.set_visibility(True)
        elif limit:
            guidance.set_text(
                ui_text("system_settings.context_guidance_max_only", limit=limit)
            )
            guidance.set_visibility(True)
        else:
            guidance.set_visibility(False)
        preset_row.set_visibility(
            bool(suggested) or any(value <= limit for value in presets)
        )
        for value, button in presets.items():
            button.set_visibility(value <= limit)
            button.props(f"aria-pressed={str(value == count).lower()}")
            button.props["aria-description"] = (
                description if value == suggested else None
            )
        suggested_preset.set_visibility(bool(suggested) and suggested not in presets)
        if suggested:
            suggested_preset.set_text(
                f"{suggested // 1024}K" if suggested % 1024 == 0 else f"{suggested:,}"
            )
            suggested_preset.props["aria-label"] = ui_text(
                "system_settings.use_context_limit", limit=suggested
            )
            suggested_preset.props["aria-description"] = description
            suggested_preset.props["title"] = description
            suggested_preset.props(f"aria-pressed={str(suggested == count).lower()}")
        back_link.props(f'href="{navigation.link("model", options)}"')
        blocked = (
            ("features", "review")
            if count is None or count > limit
            else ("review",)
            if count > review_limit
            else ()
        )
        navigation.update(options, blocked=blocked)

    def sync_estimates() -> None:
        for key, (estimate, vision_estimate) in estimates.items():
            enabled = mtp_switch.value and memory.supports_mtp(key)
            limit = memory.limit(key, with_mtp=enabled)
            suggested = memory.recommendation(key, with_vision, enabled) if limit else 0
            estimate.set_text(
                ui_text(
                    "system_settings.estimated_context_limit"
                    if limit == suggested
                    else "system_settings.context_estimates",
                    limit=limit,
                    recommended=suggested,
                )
                if limit
                else memory.unavailable_reason(key)
                or ui_text("system_settings.mtp_context_unavailable")
            )
            vision_limit = (
                memory.limit(key, True, with_mtp=enabled)
                if memory.has_vision_estimate(key)
                else 0
            )
            vision_estimate.set_text(
                ui_text("system_settings.vision_context_limit", limit=vision_limit)
            )
            vision_estimate.set_visibility(bool(vision_limit))

    previous_recommendation = suggested_context()

    def change_runtime(*, mtp_changed: bool = False) -> None:
        nonlocal previous_recommendation
        value = whole_number(number.value)
        if value == previous_recommendation or (
            mtp_changed
            and value
            and value
            > memory.runtime_limit(selected_mode, with_vision, mtp_switch.value)
        ):
            recommend()
        previous_recommendation = suggested_context()
        sync_estimates()
        sync_context_controls()

    def select_mode(mode_key: str) -> None:
        nonlocal selected_mode
        if mode_key == selected_mode or mode_key not in memory.available:
            return
        selected_mode = mode_key
        available = memory.supports_mtp(selected_mode)
        mtp_switch.set_enabled(available)
        mtp_unavailable.set_visibility(not available)
        if not available and mtp_switch.value:
            mtp_switch.value = False
        else:
            change_runtime()

    mtp_switch.on_value_change(lambda _: change_runtime(mtp_changed=True))
    number.on_value_change(lambda _: sync_context_controls())

    def next_step() -> None:
        options = current_options()
        value = options["tokens"]
        limit = memory.runtime_limit(selected_mode, with_vision, mtp_switch.value)
        if not limit and mtp_switch.value:
            notify_error(ValueError(ui_text("system_settings.mtp_context_unavailable")))
            return
        if value is None or value > limit:
            notify_error(
                ValueError(ui_text("system_settings.invalid_context", limit=limit))
            )
            return
        navigation.go("features", options)

    with ui.row().classes(STYLES["classes.action_row_split"]):
        back_link = action_link(
            ui_text("system_settings.back"),
            navigation.link("model", params),
        )
        primary_button(ui_text("system_settings.continue"), on_click=next_step)

    sync_estimates()
    sync_context_controls()


def _render_features_step(
    params: dict,
    selected: dict,
    catalog: dict,
    memory: _MemoryOptions,
    navigation: _SetupNavigation,
) -> None:
    mode, tokens, features, mtp = (
        params[key] for key in ("mode", "tokens", "features", "mtp")
    )
    toggles = {}
    if mtp:
        with ui.column().classes(STYLES["classes.surface"]):
            with ui.column().classes(STYLES["classes.item"]):
                block(
                    ui_text("system_settings.mtp"),
                    ui_text("system_settings.mtp_enabled"),
                )
                if detail := memory.mtp_caption():
                    ui.label(detail).classes(STYLES["classes.item_detail"])
    optional_models = {item["id"]: item for item in catalog.get("optional_models", ())}
    with ui.column().classes(STYLES["classes.surface"]):
        for item in selected["features"]:
            key = item["id"]
            if key not in FEATURES:
                continue
            compatible = feature_matches_mode(
                item,
                mode,
                legacy=memory.limit(mode, True) > 0
                if key == "vision"
                else mode == "vram",
            )
            if key == "vision" and mtp:
                compatible = compatible and memory.limit(mode, True, with_mtp=True) > 0
            with ui.column().classes(STYLES["classes.item"]):
                toggle = ui.checkbox(
                    FEATURES[key],
                    value=compatible and key in features.split(","),
                )
                toggle.set_enabled(compatible)
                toggles[key] = toggle
                if optional := optional_models.get(key):
                    ui.label(optional["name"]).classes(STYLES["classes.item_detail"])
                if not compatible:
                    caption = item["reason"] or ui_text(
                        "system_settings.unavailable_for_memory_mode"
                    )
                else:
                    caption = artifact_caption(item)
                if key == "vision" and compatible and memory.has_vision_estimate(mode):
                    maximum = ui_text(
                        "system_settings.vision_context_limit",
                        limit=memory.limit(mode, True, with_mtp=bool(mtp)),
                    )
                    caption = " · ".join(part for part in (caption, maximum) if part)
                if caption:
                    ui.label(caption).classes(STYLES["classes.item_detail"])

    def selected_limit() -> int:
        vision = toggles.get("vision")
        return memory.limit(mode, bool(vision and vision.value), with_mtp=bool(mtp))

    def selected_features() -> str:
        return ",".join(key for key, toggle in toggles.items() if toggle.value)

    def current_options() -> dict:
        return {
            **params,
            "mode": mode,
            "tokens": tokens,
            "features": selected_features(),
        }

    skip_label = ui_text(
        "system_settings.skip_optional_features"
        if mtp
        else "system_settings.continue_with_chat_only"
    )

    def update_limit() -> None:
        limit = selected_limit()
        has_features = bool(selected_features())
        needs_adjustment = not 0 < tokens <= limit
        limit_message.set_text(
            ui_text(
                "system_settings.selected_context_limit_with_current",
                current=tokens,
                limit=limit,
            )
            if tokens > limit
            else ui_text("system_settings.selected_context_limit", limit=limit)
        )
        limit_message.set_visibility(needs_adjustment)
        adjust.set_text(ui_text("system_settings.use_context_limit", limit=limit))
        adjust.set_visibility(needs_adjustment and limit > 0)
        skip_button.set_visibility(has_features)
        review_button.set_text(
            ui_text("system_settings.review_profile") if has_features else skip_label
        )
        review_button.set_enabled(not needs_adjustment and limit > 0)
        options = current_options()
        back_link.props(f'href="{navigation.link("runtime", options)}"')
        navigation.update(
            options,
            blocked=("review",) if needs_adjustment or not limit else (),
        )

    def adjust_context() -> None:
        nonlocal tokens
        tokens = selected_limit()
        update_limit()

    def review(skip: bool) -> None:
        limit = memory.limit(mode, with_mtp=bool(mtp)) if skip else selected_limit()
        if not 0 < tokens <= limit:
            notify_error(
                ValueError(
                    ui_text("system_settings.selected_context_limit", limit=limit)
                )
            )
            return
        chosen = "" if skip else selected_features()
        navigation.go("review", {**params, "tokens": tokens, "features": chosen})

    limit_message = ui.label("").props(STYLES["props.role_status"])
    adjust = action_button("", adjust_context, tone="caution")
    with ui.row().classes(STYLES["classes.action_row_split"]):
        back_link = action_link(
            ui_text("system_settings.back"),
            navigation.link("runtime", params),
        )
        with ui.row().classes(STYLES["classes.gap_2"]):
            skip_button = action_button(skip_label, lambda: review(True))
            review_button = primary_button(
                ui_text("system_settings.review_profile"),
                on_click=lambda: review(False),
            )
    for toggle in toggles.values():
        toggle.on_value_change(lambda _: update_limit())
    update_limit()


def _render_profile_facts(
    model_name: str,
    memory: _MemoryOptions,
    mode: str,
    tokens: int,
    mtp: bool | None,
    features: list[str],
) -> None:
    fact(ui_text("system_settings.chat_model"), model_name)
    fact(ui_text("system_settings.memory_mode"), memory.label(mode))
    fact(ui_text("system_settings.context"), f"{tokens:,} tokens")
    if mtp:
        fact(
            ui_text("system_settings.mtp"),
            ui_text("system_settings.mtp_enabled"),
        )
    fact(
        ui_text("system_settings.optional_features"),
        ", ".join(FEATURES[key] for key in features)
        or ui_text("system_settings.chat_only"),
    )


async def _render_review_step(
    params: dict,
    model_name: str,
    memory: _MemoryOptions,
    navigation: _SetupNavigation,
    client: CoreClient,
    status: CoreStatus,
) -> None:
    model, tokens, features, mtp = (
        params[key] for key in ("model", "tokens", "features", "mtp")
    )
    mode = params["mode"]
    selected_features = [key for key in features.split(",") if key in FEATURES]
    profile = {
        "model_id": model,
        "mode_id": mode,
        "context_tokens": tokens,
        "features": selected_features,
    }
    if mtp is not None:
        profile["mtp"] = mtp
    try:
        plan = await client.plan(profile)
    except CoreProblem as error:
        with ui.column().classes(STYLES["classes.section_surface"]):
            _render_profile_facts(
                model_name, memory, mode, tokens, mtp, selected_features
            )
        ui.label(str(error)).classes(STYLES["classes.text_negative"])
        action_link(
            ui_text("system_settings.adjust_memory_and_context"),
            navigation.link("runtime", params),
            tone="caution",
        )
        return
    missing = plan.missing_bytes
    with ui.column().classes(STYLES["classes.section_surface"]):
        _render_profile_facts(model_name, memory, mode, tokens, mtp, selected_features)
        fact(ui_text("system_settings.remaining_download"), format_file_size(missing))
        block(
            ui_text("system_settings.next_startup"),
            ui_text(
                "system_settings.core_will_restore_this_profile_after_it_starts_successfully"
            ),
        )
        if status.chat_ready:
            ui.label(ui_text("system_settings.apply_restart_note")).classes(
                STYLES["classes.item_detail"]
            )
    application_key = uuid4().hex
    submitting = False
    expired = False
    busy = status.active_requests > 0

    def update_apply(active_requests: bool) -> None:
        nonlocal busy
        busy = active_requests
        action.set_enabled(not (busy or submitting or expired))

    async def apply() -> None:
        nonlocal submitting, expired
        if submitting or expired or busy:
            return
        submitting = True
        update_apply(busy)
        try:
            job = await client.start_job(
                "apply", plan_id=plan.id, idempotency_key=application_key
            )
            ui.navigate.to(navigation.activity_link(job.id))
        except CoreProblem as error:
            notify_error(error)
            if error.code == "PLAN_STALE":
                expired = True
                action.set_visibility(False)
                review_again.set_visibility(True)
            submitting = False
            update_apply(busy or error.code == "INFERENCE_BUSY")

    label_key = (
        "apply_profile"
        if status.chat_ready
        else "download_and_start"
        if missing
        else "start_model"
    )
    with ui.row().classes(STYLES["classes.action_row_split"]):
        action_link(
            ui_text("system_settings.back"),
            navigation.link("features", params),
        )
        with ui.row().classes(STYLES["classes.gap_2"]):
            action = primary_button(
                ui_text(f"system_settings.{label_key}"), on_click=apply
            )
            review_again = primary_button(
                ui_text("system_settings.review_updated_profile"),
                on_click=ui.navigate.reload,
            )
            review_again.set_visibility(False)
    inference_activity(client, status, on_busy=update_apply)
