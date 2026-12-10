from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Iterable
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal

from exmekh_lib.config.runtime import RUNTIME
from nicegui import ui

from exmekh_agent.config.agents import DEFAULTS as AGENT_DEFAULTS
from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.config.execution import DEFAULTS as EXECUTION_DEFAULTS
from exmekh_agent.exmekh_bridge.agents.sub_agents import SubAgentEvent
from exmekh_agent.exmekh_bridge.history.compaction import (
    CompactionActivity,
    RecordedCompaction,
)
from exmekh_agent.exmekh_bridge.history.message_attachments import (
    attached_files,
    saved_images,
)
from exmekh_agent.exmekh_bridge.history.recorded_output import RecordedToolOutput
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ChatSession,
    ContentBlock,
    ExecutionTimeline,
    QueuedMessage,
    ReasoningBlock,
    SkillNode,
    SteeringInsertion,
    SubAgentConversation,
    ToolEvent,
    ToolInvocationKey,
    record_tool_event,
)
from exmekh_agent.exmekh_bridge.models.execution import record_skill_snapshot
from exmekh_agent.exmekh_bridge.models.inference_timing import InferenceTiming
from exmekh_agent.exmekh_bridge.models.timeline import Activity
from exmekh_agent.exmekh_bridge.providers.context_usage import (
    compute_skill_node_closure_tokens,
    format_skill_closure_tokens,
    populate_skill_closure_tokens,
)
from exmekh_agent.state.session_manager import SessionManager, session_manager
from exmekh_agent.ui.chat.chat_export import ExportFormat, export_chat
from exmekh_agent.ui.chat.compaction_progress import (
    CompactionProgressView,
    render_applied_compaction,
)
from exmekh_agent.ui.chat.image_attachment import render_image_attachment
from exmekh_agent.ui.chat.image_progress import ImageProgressView, image_status_text
from exmekh_agent.ui.chat.message_editor import EditMessageCallback, MessageEditor
from exmekh_agent.ui.chat.message_text import message_display_text
from exmekh_agent.ui.chat.sub_agent_stream import (
    SubAgentCardSlot,
    SubAgentStreamRegistry,
    SubAgentStreamSlot,
)
from exmekh_agent.ui.graph.graph_view import GraphViewComponent
from exmekh_agent.ui.history.raw_history_view import RawHistoryComponent
from exmekh_agent.ui.resources import presentation_config, render_html, ui_text
from exmekh_agent.ui.shared.disclosure import Disclosure, DisclosureState
from exmekh_agent.ui.shared.file_icons import get_file_icon
from exmekh_agent.ui.shared.image_preview import render_image_thumbnail
from exmekh_agent.ui.shared.markdown_parser import parse_markdown_to_html
from exmekh_agent.ui.shared.output_format import format_output_html
from exmekh_agent.utils.execution_clock import execution_timestamp
from exmekh_agent.utils.formatting import format_duration

UI_PRESENTATION = presentation_config("controls/chat_view")

CHAT_SCROLL_JS_PATH: Path = (
    Path(__file__).parents[1] / "resources" / "js" / "chat_scroll.js"
)


def get_chat_scroll_js() -> str:
    """Read and return the raw JavaScript rules from chat_scroll.js."""
    if CHAT_SCROLL_JS_PATH.exists():
        return CHAT_SCROLL_JS_PATH.read_text(encoding="utf-8")
    return ""


def load_chat_scroll_js() -> None:
    """Inject the smart chat scroll JS script into the current NiceGUI page."""
    js_content = get_chat_scroll_js()
    if js_content:
        ui.add_head_html(f"<script>\n{js_content}\n</script>")


def _unconfirmed_steering(
    message: ChatMessage, insertions: list[SteeringInsertion]
) -> list[QueuedMessage]:
    confirmed = {insertion.message_id for insertion in insertions}
    return [
        guidance
        for guidance in message.steering_messages
        if guidance.id not in confirmed
    ]


class ChatViewComponent:
    def __init__(
        self,
        on_suggested_prompt: Callable[[str], None],
        on_edit_message: EditMessageCallback | None = None,
        on_agent_settings: Callable[[], Awaitable[None]] | None = None,
        sessions: SessionManager | None = None,
        on_split_message: Callable[[str, str], object] | None = None,
        on_attach_image: Callable[[str], object] | None = None,
    ) -> None:
        self._sessions = sessions
        self.on_suggested_prompt = on_suggested_prompt
        self.on_edit_message = on_edit_message
        self.on_agent_settings = on_agent_settings
        self.on_split_message = on_split_message
        self.on_attach_image = on_attach_image
        self.agent_settings_button: ui.button | None = None
        self._managed_model_options = False
        self.chat_container: ui.column | None = None
        self.child_chat_container: ui.column | None = None
        self.other_chat_container: ui.column | None = None
        self.stream_session_id: str | None = None
        self.current_stream_card: ui.row | None = None
        self.current_steering_container: ui.column | None = None
        self._pending_steering: list[QueuedMessage] = []
        self._streaming_steering_messages: list[QueuedMessage] = []
        self.streaming_steering_insertions: list[SteeringInsertion] = []
        self._rendering_timeline: ExecutionTimeline | None = None
        self.current_response_text: str = ""
        self.stream_started_at: float | None = None
        self.stream_duration_label: ui.label | None = None
        self._inference_timing: InferenceTiming | None = None
        self.stream_timer: ui.timer | None = None
        self.streaming_compactions: list[CompactionActivity] = []
        self.live_compaction_views: dict[str, CompactionProgressView] = {}
        self.current_thinking_label: ui.html | None = None
        self.current_live_reasoning_timer_label: ui.label | None = None
        self.current_loading_placeholder: ui.row | None = None
        self.current_live_reasoning_container: ui.column | None = None
        self.current_live_reasoning_block: ReasoningBlock | None = None
        self.current_activity_container: ui.column | None = None
        self._preparing_tool_call = False
        self._tool_preparation_skill_id: str | None = None
        self.streaming_reasoning_blocks: list[ReasoningBlock] = []
        self.streaming_content_blocks: list[ContentBlock] = []
        self.current_content_block: ContentBlock | None = None
        self.live_content_elements: dict[str, ui.html] = {}
        self.streaming_skills: list[SkillNode] = []
        self.streaming_tools: list[ToolEvent] = []
        self.live_skill_timer_labels: list[tuple[SkillNode, ui.label]] = []
        self.live_tool_timer_labels: list[tuple[ToolEvent, ui.label]] = []
        self.image_progress_views: dict[ToolInvocationKey, list[ImageProgressView]] = {}
        self.image_status_labels: dict[ToolInvocationKey, list[ui.label]] = {}
        self._sub_agent_streams = SubAgentStreamRegistry()
        self._last_rendered_activity: ChatMessage | None = None
        self._rendering_sub_agent_slot: SubAgentStreamSlot | None = None
        self._rendering_child_conversation: SubAgentConversation | None = None
        self._rendering_session: ChatSession | None = None
        self._rendering_live_activity = False
        self.active_tab: str = "chat"
        self.selected_sub_agent_id: str | None = None
        self.path_label: ui.label | None = None
        self.raw_history_view = RawHistoryComponent()
        self.child_raw_history_view = RawHistoryComponent()
        self.other_raw_history_view = RawHistoryComponent()
        self.raw_history_container: ui.column | None = None
        self.root_raw_element: ui.column | None = None
        self.child_raw_element: ui.column | None = None
        self.other_raw_element: ui.column | None = None
        self.graph_view = GraphViewComponent()
        self.graph_container: ui.column | None = None
        self.tabs_ref: ui.tabs | None = None
        self.tab_chat: ui.tab | None = None
        self.tab_raw: ui.tab | None = None
        self.tab_graph: ui.tab | None = None
        self.scroll_reset_seq: int = 0
        self.scroll_to_bottom_btn: ui.button | None = None
        self.poi_track: ui.element | None = None
        self.include_subskill_history: ui.switch | None = None
        self._rendering_message: ChatMessage | None = None
        self._streaming_history: ChatMessage | None = None
        self._disclosures = DisclosureState()

    @property
    def sessions(self) -> SessionManager:
        return self._sessions if self._sessions is not None else session_manager

    def build(self) -> ui.column:
        load_chat_scroll_js()
        with ui.column().classes(
            UI_PRESENTATION[
                "build.classes.w_full_h_full_flex_1_min_h_0_flex_grow_overfl"
            ]
        ) as outer_container:
            # 1. Top Sub-Tabs Bar directly under header
            with ui.row().classes(
                UI_PRESENTATION[
                    "build.classes.chat_subtabs_toolbar_w_full_border_b_border_z"
                ]
            ):
                with (
                    ui.tabs(value="chat", on_change=self._handle_tab_changed)
                    .props(
                        UI_PRESENTATION[
                            "build.props.dense_no_caps_inline_label_indicator_color_sk"
                        ]
                    )
                    .classes(UI_PRESENTATION["build.classes.sub_tabs_bar"]) as tabs
                ):
                    self.tabs_ref = tabs
                    self.tab_chat = ui.tab(
                        "chat",
                        label=ui_text("chat.chat_view.chat"),
                        icon=UI_PRESENTATION["build.icon.chat"],
                    )
                    self.tab_raw = ui.tab(
                        "raw_history",
                        label=ui_text("chat.chat_view.raw_history"),
                        icon=UI_PRESENTATION["build.icon.data_object"],
                    )
                    self.tab_graph = ui.tab(
                        "graph",
                        label=ui_text("chat.chat_view.graph"),
                        icon=UI_PRESENTATION["build.icon.account_tree"],
                    )
                with ui.row().classes(
                    UI_PRESENTATION[
                        "build.classes.chat_tab_tools_items_center_gap_2_min_w_0_fle"
                    ]
                ):
                    if self.on_agent_settings:
                        self.agent_settings_button = (
                            ui.button(
                                ui_text("chat.chat_view.agent"),
                                icon=UI_PRESENTATION["build.icon.account_tree"],
                                on_click=self.on_agent_settings,
                            )
                            .props(
                                UI_PRESENTATION[
                                    "build.props.flat_dense_no_caps_aria_label_chat_agent_sett"
                                ]
                            )
                            .classes(
                                UI_PRESENTATION[
                                    "build.classes.chat_agent_settings_text_xs"
                                ]
                            )
                        )
                    self.path_label = ui.label("").classes(
                        UI_PRESENTATION[
                            "build.classes.text_10px_font_mono_text_sky_300_truncate"
                        ]
                    )
                    with (
                        ui.button(icon=UI_PRESENTATION["build.icon.more_vert"])
                        .props(
                            UI_PRESENTATION[
                                "build.props.flat_round_dense_size_sm_aria_label_chat_menu"
                            ]
                        )
                        .classes(
                            UI_PRESENTATION[
                                "build.classes.chat_export_menu_btn_text_zinc_400"
                            ]
                        )
                    ):
                        ui.tooltip(ui_text("chat.chat_view.copy_entire_chat"))
                        with ui.menu().classes(
                            UI_PRESENTATION[
                                "build.classes.bg_zinc_900_border_border_zinc_700"
                            ]
                        ):
                            ui.label(
                                ui_text("chat.chat_view.copy_entire_chat")
                            ).classes(
                                UI_PRESENTATION[
                                    "build.classes.text_xs_text_zinc_400_px_4_pt_2"
                                ]
                            )
                            self.include_subskill_history = (
                                ui.switch(
                                    ui_text("chat.chat_view.include_subskill_history"),
                                    value=False,
                                )
                                .classes(UI_PRESENTATION["build.classes.text_xs_px_3"])
                                .props(UI_PRESENTATION["build.props.dense"])
                            )
                            ui.separator()
                            ui.menu_item(
                                app_text("chat.chat_view.copy_as_json"),
                                on_click=lambda: self._copy_chat("json"),
                            )
                            ui.menu_item(
                                app_text("chat.chat_view.copy_as_markdown"),
                                on_click=lambda: self._copy_chat("markdown"),
                            )

            # 2. Tab 1 Container: Chat
            with ui.column().classes(
                UI_PRESENTATION[
                    "build.classes.chat_scroll_container_w_full_flex_1_min_h_0_f"
                ]
            ) as chat_box:
                chat_box.props["data-scroll-reset-seq"] = "0"
                chat_box.props["data-scroll-pinned"] = "true"
                self.chat_container = chat_box
            with ui.column().classes(
                UI_PRESENTATION[
                    "build.classes.chat_scroll_container_w_full_flex_1_min_h_0_f"
                ]
            ) as child_chat_box:
                child_chat_box.props["data-scroll-reset-seq"] = "0"
                child_chat_box.props["data-scroll-pinned"] = "true"
                self.child_chat_container = child_chat_box
                child_chat_box.set_visibility(False)
            with ui.column().classes(
                UI_PRESENTATION[
                    "build.classes.chat_scroll_container_w_full_flex_1_min_h_0_f"
                ]
            ) as other_chat_box:
                other_chat_box.props["data-scroll-reset-seq"] = "0"
                other_chat_box.props["data-scroll-pinned"] = "true"
                self.other_chat_container = other_chat_box
                other_chat_box.set_visibility(False)

            # 3. Tab 2 Container: Raw History
            with ui.column().classes(
                UI_PRESENTATION[
                    "build.classes.chat_scroll_container_w_full_max_w_5xl_mx_aut"
                ]
            ) as raw_box:
                raw_box.props["data-scroll-reset-seq"] = "0"
                raw_box.props["data-scroll-pinned"] = "true"
                self.raw_history_container = raw_box
                self.root_raw_element = self.raw_history_view.build()
                self.child_raw_element = self.child_raw_history_view.build()
                self.other_raw_element = self.other_raw_history_view.build()
                self.child_raw_element.set_visibility(False)
                self.other_raw_element.set_visibility(False)
                raw_box.set_visibility(False)

            # 4. Tab 3 Container: Graph (Interactive Star Graph per Chat)
            with ui.column().classes(
                UI_PRESENTATION[
                    "build.classes.w_full_max_w_6xl_mx_auto_flex_1_min_h_0_flex_"
                ]
            ) as graph_box:
                self.graph_container = graph_box
                self.graph_view.build()
                graph_box.set_visibility(False)

            # Floating "Scroll to bottom" indicator button (shown when detached from bottom)
            self.scroll_to_bottom_btn = (
                ui.button(
                    icon=UI_PRESENTATION["build.icon.arrow_downward"],
                    on_click=lambda: self.reset_scroll_to_bottom(),
                )
                .props(
                    UI_PRESENTATION[
                        "build.props.id_exmekh_scroll_to_bottom_btn_round_dense_co"
                    ]
                )
                .classes(UI_PRESENTATION["build.classes.scroll_to_bottom_btn"])
            )

            # Floating points of interest rail near right scrollbar
            self.poi_track = (
                ui.element("div")
                .props(UI_PRESENTATION["build.props.id_exmekh_chat_poi_track"])
                .classes(UI_PRESENTATION["build.classes.chat_poi_track"])
            )

            self.render_current_session()
        return outer_container

    async def _copy_chat(self, export_format: ExportFormat) -> None:
        client = ui.context.client
        session = self.sessions.snapshot_current_session()
        include_history = bool(
            self.include_subskill_history and self.include_subskill_history.value
        )
        text = await asyncio.get_running_loop().run_in_executor(
            None,
            lambda: export_chat(
                session, export_format, include_history=include_history
            ),
        )
        with client:
            ui.clipboard.write(text)
            ui.notify(
                ui_text(
                    "chat.chat_view.chat_copied_as",
                    export_format_upper=export_format.upper(),
                ),
                type="positive",
            )

    def _render_copy_button(self, text: str, *, user: bool = False) -> None:
        ui.button(
            icon=UI_PRESENTATION["render_copy_button.icon.content_copy"],
            on_click=lambda: ui.clipboard.write(text),
        ).props(
            UI_PRESENTATION[
                "render_copy_button.props.flat_round_dense_size_xs_aria_label_copy_mess"
            ]
        ).classes(
            UI_PRESENTATION["render_copy_button.state_classes"]
            + (UI_PRESENTATION["render_copy_button.state_classes_2"] if user else "")
        ).tooltip(ui_text("chat.chat_view.copy_message"))

    def _handle_tab_changed(self, event: Any) -> None:
        tab_val = getattr(event, "value", event)
        self.switch_tab(str(tab_val))

    def switch_tab(self, tab: str) -> None:
        if tab == self.active_tab:
            return
        self.active_tab = tab
        self._set_chat_visibility()
        if self.raw_history_container:
            self.raw_history_container.set_visibility(tab == "raw_history")
        if self.graph_container:
            self.graph_container.set_visibility(tab == "graph")
        self._render_active_secondary_tab()
        if self.tabs_ref and self.tabs_ref.value != tab:
            self.tabs_ref.value = tab

    def _render_selected_graph(self) -> None:
        if not self.graph_view:
            return
        session = self.sessions.get_current_session()
        is_generating = self.is_streaming_session(session.id) or any(
            sub.status == "active" for sub in session.sub_agent_conversations
        )
        self.graph_view.render_session(
            session,
            selected_sub_agent_id=self.selected_sub_agent_id,
            is_generating=is_generating,
        )

    def render_current_session(self) -> None:
        self._render_chat_session()
        self._render_active_secondary_tab()

    def _render_active_secondary_tab(self) -> None:
        if self.active_tab == "raw_history":
            self._render_selected_raw_history()
        elif self.active_tab == "graph":
            self._render_selected_graph()

    def set_managed_model_options(self, enabled: bool) -> None:
        self._managed_model_options = enabled
        self._update_agent_settings_visibility()

    def _update_agent_settings_visibility(self) -> None:
        if self.agent_settings_button:
            self.agent_settings_button.set_visibility(
                self._managed_model_options
                or self.sessions.get_current_session().agent_mode == "deep_agent"
            )

    def _render_chat_session(self) -> None:
        session = self.sessions.get_current_session()
        self._update_agent_settings_visibility()
        child = session.find_sub_agent_conversation(self.selected_sub_agent_id)
        populate_skill_closure_tokens(session, sub_agent=child)
        if self.path_label:
            self.path_label.text = f"{child.path} #{child.order}" if child else ""

        if not self.chat_container:
            return
        scope = self._display_scope(session)
        target = {
            "root": self.chat_container,
            "child": self.child_chat_container,
            "other": self.other_chat_container,
        }[scope]
        self._set_chat_visibility()
        if target is None:
            return
        if target is self.chat_container and self.current_stream_card:
            return

        target.clear()

        previous_child = self._rendering_child_conversation
        previous_session = self._rendering_session
        self._rendering_child_conversation = child if scope == "child" else None
        self._rendering_session = session
        try:
            with target:
                messages = (
                    child.message_history()
                    if child
                    else self.sessions.display_history(session)
                )
                if not messages:
                    self._render_welcome_hero()
                    return

                for msg in messages:
                    self._render_message(msg)
        finally:
            self._rendering_child_conversation = previous_child
            self._rendering_session = previous_session

    def _set_chat_visibility(self) -> None:
        scope = self._display_scope(self.sessions.get_current_session())
        if self.chat_container:
            self.chat_container.set_visibility(
                self.active_tab == "chat" and scope == "root"
            )
        if self.child_chat_container:
            self.child_chat_container.set_visibility(
                self.active_tab == "chat" and scope == "child"
            )
        if self.other_chat_container:
            self.other_chat_container.set_visibility(
                self.active_tab == "chat" and scope == "other"
            )

    def _display_scope(self, session: ChatSession) -> Literal["root", "child", "other"]:
        if self.selected_sub_agent_id is not None:
            return "child"
        if self.current_stream_card and self.stream_session_id != session.id:
            return "other"
        return "root"

    def _raw_display_session(self) -> ChatSession:
        session = self.sessions.get_current_session()
        child = session.find_sub_agent_conversation(self.selected_sub_agent_id)
        if child is None:
            return session
        return ChatSession(
            title=child.path,
            messages=[
                ChatMessage(
                    role="assistant",
                    raw_history=child.raw_history,
                    skill_history_tree=child.skill_history_tree,
                )
            ]
            if child.raw_history or child.skill_history_tree
            else [],
        )

    def _render_selected_raw_history(self) -> None:
        session = self.sessions.get_current_session()
        scope = self._display_scope(session)
        if self.root_raw_element:
            self.root_raw_element.set_visibility(scope == "root")
        if self.child_raw_element:
            self.child_raw_element.set_visibility(scope == "child")
        if self.other_raw_element:
            self.other_raw_element.set_visibility(scope == "other")
        if scope == "child":
            self.child_raw_history_view.render_session(self._raw_display_session())
        elif scope == "other":
            self.other_raw_history_view.render_session(session)
        elif not self.is_streaming_session(session.id):
            self.raw_history_view.render_session(session)

    def is_streaming_session(self, session_id: str) -> bool:
        return (
            self.stream_session_id == session_id
            and self.current_stream_card is not None
        )

    def has_active_stream(self) -> bool:
        return self.current_stream_card is not None

    def finalize_session_stream(self, session_id: str) -> None:
        """Close a live turn and refresh the selected chat when its layout changes."""
        released_stream = self.is_streaming_session(session_id)
        if released_stream:
            self.finalize_stream()
        if released_stream or self.sessions.is_current_session(session_id):
            self.render_current_session()

    def selected_sub_agent(self, session: ChatSession) -> SubAgentConversation | None:
        return session.find_sub_agent_conversation(self.selected_sub_agent_id)

    def reset_scroll_to_bottom(self, target: ui.column | None = None) -> None:
        """Pin the chat scroll container back to the bottom and scroll down."""
        self.scroll_reset_seq += 1
        seq_str = str(self.scroll_reset_seq)
        containers = (
            [target]
            if target is not None
            else [
                self.chat_container,
                self.child_chat_container,
                self.other_chat_container,
                self.raw_history_container,
            ]
        )
        for container in containers:
            if container is not None:
                container.props["data-scroll-reset-seq"] = seq_str
                container.props["data-scroll-pinned"] = "true"
                container.update()

    def show_sub_agent(self, conversation_id: str) -> None:
        self.selected_sub_agent_id = conversation_id
        self.render_current_session()
        self.reset_scroll_to_bottom(self.child_chat_container)

    def show_main(self) -> None:
        self.selected_sub_agent_id = None
        self.render_current_session()
        self.reset_scroll_to_bottom(self.chat_container)

    def _render_welcome_hero(self) -> None:
        with ui.column().classes(
            UI_PRESENTATION[
                "render_welcome_hero.classes.items_center_justify_center_w_full_py_16_gap_"
            ]
        ):
            ui.icon(
                UI_PRESENTATION["render_welcome_hero.icon.terminal"],
                size=UI_PRESENTATION["render_welcome_hero.size.md"],
            ).classes(UI_PRESENTATION["render_welcome_hero.classes.text_zinc_400_mb_1"])
            ui.label(ui_text("chat.chat_view.exmekh_agent")).classes(
                UI_PRESENTATION[
                    "render_welcome_hero.classes.text_2xl_font_bold_tracking_tight_text_zinc_1"
                ]
            )
            ui.label(
                ui_text(
                    "chat.chat_view.hierarchical_agentic_framework_with_multi_depth_execution"
                )
            ).classes(
                UI_PRESENTATION[
                    "render_welcome_hero.classes.text_sm_text_zinc_400_max_w_md"
                ]
            )

            with ui.row().classes(
                UI_PRESENTATION[
                    "render_welcome_hero.classes.gap_2_mt_4_flex_wrap_justify_center"
                ]
            ):
                suggestions = [
                    (
                        app_text("chat.chat_view.calculate_example"),
                        app_text("chat.chat_view.calculate_example_prompt"),
                    ),
                    (
                        app_text("chat.chat_view.demonstrate_nested_skills"),
                        app_text("chat.chat_view.deep_thinking_example_prompt"),
                    ),
                    (
                        app_text("chat.chat_view.reasoning_test"),
                        app_text(
                            "chat.chat_view.solve_step_by_step_how_many_r_s_are_in_the_word_strawberry"
                        ),
                    ),
                ]
                for label, prompt in suggestions:
                    ui.button(
                        label, on_click=lambda _, p=prompt: self.on_suggested_prompt(p)
                    ).props(
                        UI_PRESENTATION[
                            "render_welcome_hero.props.flat_rounded_lg_no_caps_dense"
                        ]
                    ).classes(
                        UI_PRESENTATION[
                            "render_welcome_hero.classes.text_zinc_400_hover_text_white_text_xs_px_3_p"
                        ]
                    )

    async def _show_attached_file_modal(self, file_path: str) -> None:
        filename = Path(file_path).name
        session = self.sessions.get_current_session()
        storage = self.sessions.temp_storage(session)
        client = ui.context.client
        is_binary = False
        icon_name, color_class, _ = get_file_icon(filename)
        try:
            full_path = storage.resolve_attachment(file_path, allow_legacy=True)
            loop = asyncio.get_running_loop()
            data = await loop.run_in_executor(None, full_path.read_bytes)
            if b"\x00" in data:
                is_binary = True
                content_text = app_text(
                    "chat.chat_view.binary_file_value_1_bytes_text_preview_unavailable",
                    value_1=len(data),
                )
            else:
                try:
                    content_text = data.decode("utf-8")
                except UnicodeDecodeError:
                    is_binary = True
                    content_text = app_text(
                        "chat.chat_view.file_with_non_utf_8_encoding_value_1_bytes_text_preview_unavailable",
                        value_1=len(data),
                    )
        except ValueError:
            content_text = app_text("chat.chat_view.invalid_attachment_path")
        except FileNotFoundError:
            content_text = app_text("chat.chat_view.attached_file_not_found")
        except OSError:
            content_text = app_text("chat.chat_view.unable_to_read_the_file_from_disk")

        with client:
            with (
                ui.dialog() as dlg,
                ui.card().classes(
                    UI_PRESENTATION[
                        "show_attached_file_modal.classes.bg_zinc_900_border_border_zinc_800_text_zinc_"
                    ]
                ),
            ):
                with ui.row().classes(
                    UI_PRESENTATION[
                        "show_attached_file_modal.classes.w_full_items_center_justify_between_border_b_"
                    ]
                ):
                    with ui.row().classes(
                        UI_PRESENTATION[
                            "show_attached_file_modal.classes.items_center_gap_1_5_min_w_0_flex_1"
                        ]
                    ):
                        ui.icon(
                            UI_PRESENTATION[
                                "show_attached_file_modal.icon.attach_file"
                            ],
                            size=UI_PRESENTATION["show_attached_file_modal.size.18px"],
                        ).classes(
                            UI_PRESENTATION[
                                "show_attached_file_modal.classes.text_zinc_400_shrink_0"
                            ]
                        )
                        ui.icon(
                            icon_name,
                            size=UI_PRESENTATION["show_attached_file_modal.size.18px"],
                        ).classes(
                            UI_PRESENTATION[
                                "show_attached_file_modal.classes_template"
                            ].format(color_class=color_class)
                        )
                        dlg_lbl = ui.label(filename).classes(
                            UI_PRESENTATION[
                                "show_attached_file_modal.classes.font_mono_text_sm_font_semibold_text_zinc_200"
                            ]
                        )
                        dlg_lbl.tooltip(filename)
                    ui.button(
                        icon=UI_PRESENTATION["show_attached_file_modal.icon.close"],
                        on_click=dlg.close,
                    ).props(
                        UI_PRESENTATION[
                            "show_attached_file_modal.props.dense_flat_round_size_sm_text_color_zinc_400_"
                        ]
                    )
                if is_binary:
                    with ui.column().classes(
                        UI_PRESENTATION[
                            "show_attached_file_modal.classes.w_full_items_center_justify_center_p_6_gap_2_"
                        ]
                    ):
                        ui.icon(
                            icon_name,
                            size=UI_PRESENTATION["show_attached_file_modal.size.36px"],
                        ).classes(color_class)
                        ui.label(content_text).classes(
                            UI_PRESENTATION[
                                "show_attached_file_modal.classes.text_xs_font_mono_text_zinc_300"
                            ]
                        )
                        ui.label(
                            ui_text(
                                "chat.chat_view.path_formatted", file_path=file_path
                            )
                        ).classes(
                            UI_PRESENTATION[
                                "show_attached_file_modal.classes.text_10px_font_mono_text_zinc_500"
                            ]
                        )
                        ui.label(
                            ui_text("chat.chat_view.the_agent_can_access_the_file_on")
                        ).classes(
                            UI_PRESENTATION[
                                "show_attached_file_modal.classes.text_xs_text_zinc_400_italic"
                            ]
                        )
                else:
                    with ui.column().classes(
                        UI_PRESENTATION[
                            "show_attached_file_modal.classes.w_full_max_h_96_overflow_y_auto_bg_zinc_950_p"
                        ]
                    ):
                        ui.code(content_text).classes(
                            UI_PRESENTATION[
                                "show_attached_file_modal.classes.w_full_text_xs_font_mono"
                            ]
                        )
            dlg.open()

    def _open_message_editor(self, session_id: str, message: ChatMessage) -> None:
        session = self.sessions.get_session(session_id)
        if session is not None and self.on_edit_message:
            MessageEditor(
                self.on_edit_message, self.sessions.track_draft_attachments
            ).open(session_id, message, self.sessions.temp_storage(session))

    def _render_message(self, msg: ChatMessage) -> None:
        self._render_message_body(msg)
        for guidance in _unconfirmed_steering(msg, msg.confirmed_steering_insertions()):
            self._render_message_body(
                guidance.to_chat_message(),
                steering="unconfirmed",
            )

    def _render_message_body(
        self,
        msg: ChatMessage,
        *,
        steering: Literal["pending", "confirmed", "unconfirmed"] | None = None,
    ) -> None:
        if msg.role == "user":
            images = saved_images(msg)
            files = attached_files(msg)
            with ui.row().classes(
                UI_PRESENTATION[
                    "render_message_body.classes.w_full_justify_end_items_start_chat_message_r"
                ]
            ):
                bubble_class = (
                    UI_PRESENTATION["render_message_body.state_classes"]
                    if steering
                    else ""
                )
                with ui.column().classes(
                    UI_PRESENTATION["render_message_body.classes_template"].format(
                        bubble_class=bubble_class
                    )
                ):
                    if steering:
                        with ui.row().classes(
                            UI_PRESENTATION[
                                "render_message_body.classes.steering_message_label_items_center_gap_1_5"
                            ]
                        ):
                            ui.icon(
                                UI_PRESENTATION["render_message_body.icon.alt_route"],
                                size=UI_PRESENTATION["render_message_body.size.13px"],
                            )
                            ui.label(
                                ui_text("chat.chat_view.steering_unconfirmed")
                                if steering == "unconfirmed"
                                else ui_text("chat.chat_view.steering")
                            )
                            if steering == "pending":
                                ui.spinner(
                                    size=UI_PRESENTATION[
                                        "render_message_body.size.11px"
                                    ],
                                    color=UI_PRESENTATION[
                                        "render_message_body.color.grey_5"
                                    ],
                                ).classes(
                                    UI_PRESENTATION[
                                        "render_message_body.classes.steering_loading_spinner"
                                    ]
                                ).tooltip(
                                    ui_text(
                                        "chat.chat_view.pending_waiting_to_be_inserted_into_history"
                                    )
                                )
                    display_text = message_display_text(msg)

                    if display_text:
                        ui.markdown(display_text).classes(
                            UI_PRESENTATION[
                                "render_message_body.classes.text_sm_text_zinc_100"
                            ]
                        )

                    if images:
                        with ui.row().classes(
                            UI_PRESENTATION[
                                "render_message_body.classes.exmekh_message_images_gap_2_flex_wrap_mt_2"
                            ]
                        ):
                            for index, image in enumerate(images):
                                name = image.filename or app_text(
                                    "chat.chat_view.attached_image_value_1",
                                    value_1=index + 1,
                                )
                                if image.destination is None:
                                    render_image_thumbnail(image.url, name)
                                else:
                                    render_image_attachment(
                                        image.url,
                                        name,
                                        image.file_size,
                                        image.destination,
                                        card_class=UI_PRESENTATION[
                                            "image_destination.history_card_classes"
                                        ],
                                    )

                    if files:
                        with ui.row().classes(
                            UI_PRESENTATION[
                                "render_message_body.classes.exmekh_message_attachments_items_center_gap_1"
                            ]
                        ):
                            for file_path in files:
                                filename = Path(file_path).name
                                icon_name, color_class, _ = get_file_icon(filename)
                                with (
                                    ui.row()
                                    .classes(
                                        UI_PRESENTATION[
                                            "render_message_body.classes.exmekh_message_attachment_chip_items_center_g"
                                        ]
                                    )
                                    .on(
                                        "click",
                                        lambda _, p=file_path: (
                                            self._show_attached_file_modal(p)
                                        ),
                                    )
                                ):
                                    ui.icon(
                                        UI_PRESENTATION[
                                            "render_message_body.icon.attach_file"
                                        ],
                                        size=UI_PRESENTATION[
                                            "render_message_body.size.13px"
                                        ],
                                    ).classes(
                                        UI_PRESENTATION[
                                            "render_message_body.classes.text_zinc_400_shrink_0"
                                        ]
                                    )
                                    ui.icon(
                                        icon_name,
                                        size=UI_PRESENTATION[
                                            "render_message_body.size.13px"
                                        ],
                                    ).classes(
                                        UI_PRESENTATION[
                                            "render_message_body.classes_template_2"
                                        ].format(color_class=color_class)
                                    )
                                    ui.label(filename).classes(
                                        UI_PRESENTATION[
                                            "render_message_body.classes.font_mono_text_xs_text_zinc_300_truncate_max_"
                                        ]
                                    )
                                    ui.tooltip(
                                        ui_text(
                                            "chat.chat_view.attached_file_click_to_preview",
                                            filename=filename,
                                        )
                                    ).classes(
                                        UI_PRESENTATION[
                                            "render_message_body.classes.text_xs_font_mono"
                                        ]
                                    )

                    with ui.row().classes(
                        UI_PRESENTATION[
                            "render_message_body.classes.user_message_footer_w_full_justify_end_items_"
                        ]
                    ):
                        ui.label(
                            datetime.fromtimestamp(msg.timestamp).strftime("%H:%M")
                        ).classes(
                            UI_PRESENTATION[
                                "render_message_body.classes.message_time_text_10px"
                            ]
                        )
                        self._render_copy_button(display_text, user=True)
                        if self.on_edit_message and self.selected_sub_agent_id is None:
                            session_id = (
                                self._rendering_session.id
                                if self._rendering_session is not None
                                else self.sessions.get_current_session().id
                            )
                            ui.button(
                                icon=UI_PRESENTATION["render_message_body.icon.edit"],
                                on_click=lambda: self._open_message_editor(
                                    session_id, msg
                                ),
                            ).props(
                                UI_PRESENTATION[
                                    "render_message_body.props.flat_round_dense_size_xs_aria_label_edit_mess"
                                ]
                            ).classes(
                                UI_PRESENTATION[
                                    "render_message_body.classes.text_zinc_600_hover_text_zinc_300_response_co"
                                ]
                            ).tooltip(ui_text("chat.chat_view.edit_message"))

        else:
            with ui.row().classes(
                UI_PRESENTATION[
                    "render_message_body.classes.w_full_justify_start_items_start_chat_message"
                ]
            ):
                with ui.column().classes(
                    UI_PRESENTATION[
                        "render_message_body.classes.msg_assistant_w_full_gap_2_5"
                    ]
                ):
                    if msg.error in {"cancelled", "interrupted"}:
                        with ui.row().classes(
                            UI_PRESENTATION[
                                "render_message_body.classes.generation_stopped_items_center_gap_1_5_text_"
                            ]
                        ):
                            ui.icon(
                                UI_PRESENTATION["render_message_body.icon.stop_circle"],
                                size=UI_PRESENTATION["render_message_body.size.16px"],
                            )
                            ui.label(
                                ui_text(
                                    "chat.chat_view.steered_turn_recovered"
                                    if msg.error == "interrupted"
                                    else "chat.chat_view.generation_stopped_by_user"
                                )
                            )
                    with ui.column().classes(
                        UI_PRESENTATION["render_message_body.classes.w_full_gap_2"]
                    ) as activity_col:
                        if (
                            self._rendering_child_conversation is not None
                            and msg.is_streaming
                        ):
                            slot = SubAgentStreamSlot(
                                conversation_id=self._rendering_child_conversation.id,
                                message_id=msg.id,
                                container=activity_col,
                            )
                            self._sub_agent_streams.register_stream_slot(slot)
                            session = (
                                self._rendering_session
                                or self.sessions.get_current_session()
                            )
                            self._render_sub_agent_slot(slot, session, msg)
                        else:
                            self._render_turn_activity(msg)
                    for index, url in enumerate(msg.unplaced_images()):
                        with ui.column().classes(
                            UI_PRESENTATION["image_generation.classes.slot"]
                        ):
                            self._render_generated_image(
                                url, index, msg.image_gallery()
                            )

                    if msg.unsegmented_content and not (
                        self._rendering_child_conversation is not None
                        and msg.is_streaming
                    ):
                        self._render_response_text(msg.unsegmented_content)

                    # Footer actions
                    with ui.row().classes(
                        UI_PRESENTATION[
                            "render_message_body.classes.w_full_justify_end_items_center_gap_2_pt_1"
                        ]
                    ):
                        if msg.duration_seconds is not None:
                            ui.label(format_duration(msg.duration_seconds)).classes(
                                UI_PRESENTATION[
                                    "render_message_body.classes.message_time_text_10px_font_mono"
                                ]
                            )
                        ui.label(
                            datetime.fromtimestamp(msg.timestamp).strftime("%H:%M")
                        ).classes(
                            UI_PRESENTATION[
                                "render_message_body.classes.message_time_text_10px"
                            ]
                        )
                        self._render_copy_button(msg.content)

                        if (
                            self.on_split_message
                            and self.selected_sub_agent_id is None
                            and msg.can_split
                        ):
                            session_id = (
                                self._rendering_session.id
                                if self._rendering_session is not None
                                else self.sessions.get_current_session().id
                            )
                            ui.button(
                                icon="call_split",
                                on_click=partial(
                                    self.on_split_message, session_id, msg.id
                                ),
                            ).props(UI_PRESENTATION["split.props"]).classes(
                                UI_PRESENTATION["split.classes"]
                            ).tooltip(ui_text("chat.split.button"))

    def _render_reasoning_block(self, block: ReasoningBlock) -> ui.expansion:
        expansion_key = f"reasoning:{block.id}"
        with (
            ui.expansion(
                "",
                value=self._disclosures.is_expanded(expansion_key),
                on_value_change=lambda event: self._disclosures.set_expanded(
                    expansion_key, event.value
                ),
            )
            .props(UI_PRESENTATION["render_reasoning_block.props"])
            .classes(UI_PRESENTATION["render_reasoning_block.classes.expansion"])
        ) as expansion:
            with expansion.add_slot("header"):
                self._render_reasoning_header(block)
            ui.html(parse_markdown_to_html(block.content)).classes(
                UI_PRESENTATION["reasoning_text.classes"]
            )
        return expansion

    def _render_reasoning_header(
        self, block: ReasoningBlock, *, live: bool = False
    ) -> ui.label:
        style = (
            "render_streaming_reasoning.classes.header"
            if live
            else "render_reasoning_block.classes.header"
        )
        with ui.row().classes(UI_PRESENTATION[style]):
            with ui.row().classes(UI_PRESENTATION["execution_row.main"]):
                if live:
                    self._render_execution_spinner()
                else:
                    ui.icon(
                        UI_PRESENTATION["render_reasoning_block.icon.psychology"],
                        size=UI_PRESENTATION["execution_row.icon_size"],
                    ).classes(UI_PRESENTATION["execution_row.icon_classes"])
                ui.label(
                    ui_text(
                        "chat.chat_view.reasoning_in_progress"
                        if live
                        else "chat.chat_view.reasoning_process"
                    )
                ).classes(UI_PRESENTATION["execution_row.title"])
            with ui.row().classes(UI_PRESENTATION["execution_row.meta"]):
                return ui.label(format_duration(block.elapsed_seconds())).classes(
                    UI_PRESENTATION["execution_row.duration"]
                )

    @staticmethod
    def _render_execution_spinner() -> None:
        ui.spinner(
            UI_PRESENTATION["execution_row.spinner"],
            size=UI_PRESENTATION["execution_row.icon_size"],
            color=UI_PRESENTATION["execution_row.spinner_color"],
        )

    def _render_tool_preparation(self) -> None:
        with (
            ui.row()
            .classes(UI_PRESENTATION["tool_preparation.classes.header"])
            .props(UI_PRESENTATION["tool_preparation.props.status"])
        ):
            with ui.row().classes(UI_PRESENTATION["execution_row.main"]):
                self._render_execution_spinner()
                waiting = (
                    self._inference_timing and self._inference_timing.awaiting_tool
                )
                ui.label(
                    ui_text(
                        "chat.chat_view.starting_tool_call"
                        if waiting
                        else "chat.chat_view.preparing_tool_call"
                    )
                ).classes(UI_PRESENTATION["execution_row.title"])

    def _render_skill_node(self, node: SkillNode) -> None:
        if node.status == "active":
            with ui.column().classes(
                UI_PRESENTATION["render_skill_node.classes.active_container"]
            ):
                with ui.row().classes(
                    UI_PRESENTATION["render_skill_node.classes.active_header"]
                ):
                    with ui.row().classes(UI_PRESENTATION["execution_row.main"]):
                        ui.icon(
                            UI_PRESENTATION["render_skill_node.icon.hub"],
                            size=UI_PRESENTATION["execution_row.icon_size"],
                        ).classes(UI_PRESENTATION["execution_row.icon_classes"])
                        ui.label(
                            ui_text("chat.chat_view.active_skill", node_path=node.path)
                        ).classes(UI_PRESENTATION["execution_row.title"])
                    with ui.row().classes(UI_PRESENTATION["execution_row.meta"]):
                        ui.label(ui_text("chat.chat_view.depth", depth=node.depth))
                        with ui.row().classes(
                            UI_PRESENTATION[
                                "render_skill_node.classes.skill_active_badge_text_10px_font_mono_items_"
                            ]
                        ):
                            ui.spinner(
                                UI_PRESENTATION["execution_row.spinner"],
                                size=UI_PRESENTATION["execution_row.icon_size"],
                                color=UI_PRESENTATION["execution_row.spinner_color"],
                            )
                            ui.label(ui_text("chat.chat_view.running"))
                        timer = ui.label(
                            format_duration(node.elapsed_seconds())
                        ).classes(UI_PRESENTATION["execution_row.duration"])
                        self._register_activity_timer(node, timer)

                with ui.column().classes(
                    UI_PRESENTATION["render_skill_node.classes.active_body"]
                ):
                    self._render_skill_activity(node)

        else:
            expansion_key = f"skill:{node.id}"
            expanded = self._disclosures.is_expanded(expansion_key)
            output_key = f"skill-output:{node.id}"
            # Completed state: seamless accordion header with open-to-close skill timer
            with ui.column().classes(
                UI_PRESENTATION["render_skill_node.classes.finished_container"]
            ):
                body_ref: ui.column | None = None
                chevron_ref: ui.icon | None = None

                # Compacted clickable bar
                with (
                    ui.row()
                    .classes(
                        UI_PRESENTATION["render_skill_node.classes.finished_header"]
                    )
                    .classes(
                        UI_PRESENTATION["render_skill_node.classes.error_header"]
                        if node.status == "error"
                        else UI_PRESENTATION[
                            "render_skill_node.classes.completed_header"
                        ]
                    )
                ) as header:
                    with ui.row().classes(UI_PRESENTATION["execution_row.main"]):
                        ui.icon(
                            UI_PRESENTATION["render_skill_node.icon.error"]
                            if node.status == "error"
                            else UI_PRESENTATION["render_skill_node.icon.completed"],
                            size=UI_PRESENTATION["execution_row.icon_size"],
                        ).classes(
                            UI_PRESENTATION["render_skill_node.classes.status_icon"]
                        )
                        ui.label(
                            ui_text("chat.chat_view.skill", node_name=node.name)
                        ).classes(UI_PRESENTATION["execution_row.title"])
                        ui.label(node.path).classes(
                            UI_PRESENTATION["render_skill_node.classes.path"]
                        )

                    with ui.row().classes(UI_PRESENTATION["execution_row.meta"]):
                        if not node.tokens_pending:
                            before_tok, after_tok = compute_skill_node_closure_tokens(
                                node
                            )
                            token_badge_text = format_skill_closure_tokens(
                                before_tok, after_tok
                            )
                            with (
                                ui.row()
                                .classes(
                                    UI_PRESENTATION[
                                        "render_skill_node.classes.skill_closure_tokens_items_center_gap_1_px_1_"
                                    ]
                                )
                                .props(
                                    f'title="{ui_text("shared.context_compaction.tooltip", before=before_tok, after=after_tok)}"'
                                )
                            ):
                                ui.icon(
                                    UI_PRESENTATION["render_skill_node.icon.compress"],
                                    size=UI_PRESENTATION["render_skill_node.size.12px"],
                                ).classes(
                                    UI_PRESENTATION[
                                        "render_skill_node.classes.text_emerald_400"
                                    ]
                                )
                                ui.label(token_badge_text).classes(
                                    UI_PRESENTATION[
                                        "render_skill_node.classes.skill_closure_tokens_label"
                                    ]
                                )
                        ui.label(
                            ui_text(
                                "chat.chat_view.actions",
                                node_action_count=node.action_count,
                            )
                        )
                        ui.label(ui_text("chat.chat_view.depth", depth=node.depth))
                        chevron_ref = ui.icon(
                            "expand_less" if expanded else "expand_more",
                            size=UI_PRESENTATION["execution_row.icon_size"],
                        ).classes(
                            UI_PRESENTATION[
                                "render_skill_node.classes.text_zinc_500_transition_transform_duration_2"
                            ]
                        )
                        ui.label(format_duration(node.elapsed_seconds())).classes(
                            UI_PRESENTATION["execution_row.duration"]
                        )

                # Collapsible body containing all actions and nested sub-skills
                with ui.column().classes(
                    UI_PRESENTATION["render_skill_node.classes.finished_body"]
                ) as body:
                    body_ref = body
                    self._render_skill_activity(node)

                with ui.column().classes(
                    UI_PRESENTATION["render_skill_node.classes.output"]
                ):
                    self._render_scoped_text(
                        ui_text("chat.chat_view.skill_output"),
                        output_key,
                        self._output_for_call(node.opening_tool_call_id),
                    )

                image_tools = [
                    tool
                    for skill in node.iter_nodes()
                    for tool in skill.tool_events
                    if tool.tool_name == AGENT_DEFAULTS["image_tool"]
                    or tool.image_urls
                    or (
                        self._rendering_message
                        and self._rendering_message.images_for_tool(tool)
                    )
                ]
                collapsed_images = None
                if image_tools:
                    with ui.column().classes(
                        UI_PRESENTATION["image_generation.classes.collapsed_skill"]
                    ) as collapsed_images:
                        for tool in sorted(
                            image_tools, key=lambda event: event.timestamp
                        ):
                            self._render_tool_images(tool)
                    collapsed_images.set_visibility(not expanded)

                def change_expansion(value: bool) -> None:
                    self._disclosures.set_expanded(expansion_key, value)
                    if collapsed_images is not None:
                        collapsed_images.set_visibility(not value)

                Disclosure(
                    header,
                    body_ref,
                    label=app_text("chat.chat_view.show_skill_name", name=node.name),
                    expanded=expanded,
                    on_change=change_expansion,
                    chevron=chevron_ref,
                )

    def _render_skill_activity(self, node: SkillNode) -> None:
        self._render_skill_prompt(node)
        activities = (
            self._rendering_timeline.skill_activity(node)
            if self._rendering_timeline is not None
            else node.ordered_activity()
        )
        self._render_scope_activity(activities, node=node)
        if (
            self._rendering_live_activity
            and self._rendering_sub_agent_slot is None
            and node.id == self._tool_preparation_skill_id
        ):
            self._render_tool_preparation()

    def _render_scope_activity(
        self,
        activities: Iterable[Activity],
        *,
        node: SkillNode | None = None,
    ) -> None:
        for activity in activities:
            if isinstance(activity, ReasoningBlock):
                if self._rendering_live_activity and activity.end_time is None:
                    self._render_streaming_reasoning(activity)
                else:
                    self._render_reasoning_block(activity)
                continue
            if isinstance(activity, ContentBlock):
                element = self._render_response_text(activity.content)
                if self._rendering_live_activity:
                    self._register_live_content(activity.id, element)
                continue
            if isinstance(activity, SteeringInsertion):
                self._render_steering_insertion(activity)
                continue
            if isinstance(activity, CompactionActivity):
                if isinstance(activity.source, RecordedCompaction):
                    self._render_compaction(activity.source)
                else:
                    view = CompactionProgressView()
                    view.show([activity.source])
                    if self._rendering_live_activity:
                        self._register_live_compaction(activity.id, view)
                continue
            if isinstance(activity, SkillNode):
                if node is not None and node.status != "active":
                    ui.label(app_text("chat.chat_view.nested_sub_skills")).classes(
                        UI_PRESENTATION[
                            "render_skill_activity.classes.text_11px_text_zinc_500_font_mono"
                        ]
                    )
                self._render_skill_node(activity)
            else:
                self._render_tool_activity(activity)

    def _render_tool_activity(self, event: ToolEvent) -> None:
        if event.tool_name != RUNTIME.sub_agent_tool_name:
            self._render_tool_event(event)
            return
        session = self._rendering_session or self.sessions.get_current_session()
        if event.delegation_id and self._rendering_live_activity:
            with ui.column().classes(
                UI_PRESENTATION["render_sub_agent.classes.wrapper"]
            ) as wrapper:
                self._sub_agent_streams.register_card_slot(
                    SubAgentCardSlot(
                        delegation_id=event.delegation_id,
                        event=event,
                        parent_message=self._rendering_message,
                        container=wrapper,
                    )
                )
                self._render_delegated_tool_body(session, event)
            return
        self._render_delegated_tool_body(session, event)

    def _render_delegated_tool_body(
        self, session: ChatSession, event: ToolEvent
    ) -> None:
        call = session.delegated_call_for(event, self._rendering_message)
        if call is None:
            self._render_tool_event(event)
            return
        child, message = call
        self._render_sub_agent_call(event, child, message, session)

    def _render_sub_agent_call(
        self,
        event: ToolEvent,
        child: SubAgentConversation,
        message: ChatMessage,
        session: ChatSession,
    ) -> None:
        path = child.path
        live = message.is_streaming
        if not live and message.skills:
            populate_skill_closure_tokens(session, sub_agent=child)
        key = f"sub-agent:{message.id}"
        expanded = live or self._disclosures.is_expanded(key)
        title = ui_text("chat.chat_view.sub_agent_call", name=path.rsplit("/", 1)[-1])
        header_style = "active_header" if live else "finished_header"
        state_style = (
            "error_header"
            if message.error or event.execution_status == "error"
            else "completed_header"
        )
        parent = self._rendering_message
        with ui.column().classes(UI_PRESENTATION["render_sub_agent.classes.container"]):
            with (
                ui.row()
                .classes(UI_PRESENTATION[f"render_skill_node.classes.{header_style}"])
                .classes(UI_PRESENTATION["render_sub_agent.classes.header"]) as header
            ):
                if not live:
                    header.classes(
                        UI_PRESENTATION[f"render_skill_node.classes.{state_style}"]
                    )
                with ui.row().classes(UI_PRESENTATION["execution_row.main"]):
                    ui.icon(
                        UI_PRESENTATION["render_sub_agent.icon"],
                        size=UI_PRESENTATION["execution_row.icon_size"],
                    ).classes(UI_PRESENTATION["execution_row.icon_classes"])
                    ui.label(title).classes(UI_PRESENTATION["execution_row.title"])
                with ui.row().classes(UI_PRESENTATION["execution_row.meta"]):
                    if live:
                        self._render_execution_spinner()
                        ui.label(ui_text("chat.chat_view.running"))
                        chevron = None
                    else:
                        chevron = ui.icon(
                            UI_PRESENTATION["render_sub_agent.icon.expand"],
                            size=UI_PRESENTATION["execution_row.icon_size"],
                        )
                    timer = ui.label(format_duration(event.elapsed_seconds())).classes(
                        UI_PRESENTATION["execution_row.duration"]
                    )
                    if event.is_running:
                        self._register_activity_timer(event, timer)

            body_style = "active_body" if live else "finished_body"
            with (
                ui.column()
                .classes(UI_PRESENTATION[f"render_skill_node.classes.{body_style}"])
                .classes(UI_PRESENTATION["render_sub_agent.classes.body"]) as body
            ):
                arguments = (
                    parent.arguments_for_tool(event) if parent else event.arguments
                )
                if arguments:
                    self._render_tool_parameters(
                        event, json.dumps(arguments, ensure_ascii=False, indent=2)
                    )
                if live:
                    activity_col = ui.column().classes(
                        UI_PRESENTATION["render_message_body.classes.w_full_gap_2"]
                    )
                    slot = SubAgentStreamSlot(
                        conversation_id=child.id,
                        message_id=message.id,
                        container=activity_col,
                    )
                    self._sub_agent_streams.register_stream_slot(slot)
                    self._render_sub_agent_slot(slot, session, message)
                else:
                    output = self._output_for_call(event.tool_call_id)
                    self._render_turn_activity(message, omit_answer=True)
                    self._render_scoped_text(
                        ui_text("chat.chat_view.sub_agent_output"),
                        f"sub-agent-output:{message.id}",
                        output
                        if output is not None
                        else (message.error or message.content),
                    )
            if not live:
                Disclosure(
                    header,
                    body,
                    label=title,
                    expanded=expanded,
                    on_change=partial(self._disclosures.set_expanded, key),
                    chevron=chevron,
                )

    def _render_response_text(self, content: str) -> ui.html:
        return ui.html(parse_markdown_to_html(content)).classes(
            UI_PRESENTATION[
                "render_message_body.classes.text_sm_text_zinc_200_leading_relaxed_parsed_"
            ]
        )

    def _render_compaction(self, record: RecordedCompaction) -> None:
        output = (
            json.dumps(
                {"classifications": record.classification_batches},
                ensure_ascii=False,
                indent=2,
            )
            if record.classification_batches
            else None
        )
        with ui.column().classes(
            UI_PRESENTATION["render_compaction.classes.container"]
        ):
            header = render_applied_compaction(record).classes(
                UI_PRESENTATION["render_tool_event.classes.tool_output_toggle"]
            )
            panel = self._render_invocation_panel(output, "compaction-output-panel")
        key = f"compaction:{record.id}"
        Disclosure(
            header,
            panel,
            label=ui_text("chat.compaction.applied", scope=record.skill_path),
            expanded=self._disclosures.is_expanded(key),
            on_change=partial(self._disclosures.set_expanded, key),
        )

    def _output_for_call(self, call_id: str | None) -> str | None:
        message = self._rendering_message
        return message.output_for_call(call_id) if message else None

    def _render_skill_prompt(self, node: SkillNode) -> None:
        message = self._rendering_message
        if message is None:
            return
        prompt = message.skill_prompt_for_call(node.opening_tool_call_id)
        if prompt is None:
            return
        with ui.column().classes(UI_PRESENTATION["render_skill_node.classes.prompt"]):
            self._render_scoped_text(
                ui_text("chat.chat_view.skill_prompt"),
                f"skill-prompt:{node.id}",
                prompt,
                kind="prompt",
            )

    def _render_scoped_text(
        self,
        title: str,
        key: str,
        text: str | None,
        *,
        kind: Literal["output", "prompt"] = "output",
    ) -> None:
        with (
            ui.expansion(
                title,
                icon=UI_PRESENTATION[f"render_skill_node.icon.{kind}"],
                value=self._disclosures.is_expanded(key),
                on_value_change=lambda event: self._disclosures.set_expanded(
                    key, event.value
                ),
            )
            .props(UI_PRESENTATION["render_skill_node.props.dense"])
            .classes(UI_PRESENTATION[f"render_skill_node.classes.{kind}_expansion"])
        ):
            self._render_invocation_panel(text, f"skill-{kind}-panel", kind=kind)

    @staticmethod
    def _render_invocation_panel(
        text: str | None,
        panel_class: str,
        *,
        kind: Literal["output", "prompt"] = "output",
    ) -> ui.column:
        body = (
            render_html("shared/raw_output.html", body=text)
            if kind == "prompt" and text is not None
            else format_output_html(text, show_response=True)
        )
        with ui.column().classes(f"invocation-output-panel {panel_class}") as panel:
            ui.html(body).classes(UI_PRESENTATION["render_output_panel.classes.w_full"])
            if text is not None:
                ui.button(
                    icon=UI_PRESENTATION["render_output_panel.icon.content_copy"],
                    on_click=lambda: ui.clipboard.write(text),
                ).props(
                    UI_PRESENTATION["render_output_panel.props.copy"].format(
                        label=ui_text(f"chat.chat_view.copy_{kind}")
                    )
                ).classes(
                    UI_PRESENTATION["render_output_panel.classes.output_copy_button"]
                )
        return panel

    def _render_tool_parameters(self, event: ToolEvent, arguments_json: str) -> None:
        expansion_key = f"tool-parameters:{event.id}"
        with (
            ui.expansion(
                ui_text("chat.chat_view.tool_parameters"),
                icon=UI_PRESENTATION["tool_parameters.icon"],
                value=self._disclosures.is_expanded(expansion_key),
                on_value_change=lambda change: self._disclosures.set_expanded(
                    expansion_key, change.value
                ),
            )
            .props(UI_PRESENTATION["tool_parameters.props"])
            .classes(UI_PRESENTATION["tool_parameters.classes"])
        ):
            ui.html(format_output_html(arguments_json)).classes(
                UI_PRESENTATION["tool_parameters.body_classes"]
            )

    def _render_tool_event(self, ev: ToolEvent) -> None:
        if self._rendering_message is not None:
            ev = self._rendering_message.display_tool(ev)
        is_running = ev.is_running
        arguments = (
            self._rendering_message.arguments_for_tool(ev)
            if self._rendering_message is not None
            else ev.arguments
        )
        arguments_json = (
            json.dumps(arguments, ensure_ascii=False, indent=2) if arguments else ""
        )
        with ui.row().classes(
            UI_PRESENTATION[
                "render_tool_event.classes.tool_event_card_w_full_items_center_justify_b"
            ]
        ) as tool_row:
            with ui.row().classes(UI_PRESENTATION["execution_row.main"]):
                if is_running:
                    ui.spinner(
                        UI_PRESENTATION["execution_row.spinner"],
                        size=UI_PRESENTATION["execution_row.icon_size"],
                        color=UI_PRESENTATION["execution_row.spinner_color"],
                    )
                else:
                    ui.icon(
                        UI_PRESENTATION["render_tool_event.icon.terminal"],
                        size=UI_PRESENTATION["execution_row.icon_size"],
                    ).classes(UI_PRESENTATION["execution_row.icon_classes"])
                ui.label(
                    ui_text("chat.chat_view.tool", ev_tool_name=ev.tool_name)
                ).classes(UI_PRESENTATION["execution_row.title"])
                if arguments:
                    argument_preview = []
                    for name, value in arguments.items():
                        text = (
                            value
                            if isinstance(value, str)
                            else json.dumps(value, ensure_ascii=False)
                        )
                        argument_preview.append((name, " ".join(text.split())))
                    ui.html(
                        render_html(
                            "shared/tool_arguments.html", arguments=argument_preview
                        )
                    ).classes(
                        UI_PRESENTATION[
                            "render_tool_event.classes.tool_arguments_preview_font_mono_text_xs"
                        ]
                    ).tooltip(arguments_json)
            with ui.row().classes(UI_PRESENTATION["execution_row.meta"]):
                if ev.approval_state:
                    ui.icon(UI_PRESENTATION["approval.icon"], size="xs").classes(
                        UI_PRESENTATION["approval.classes_template"].format(
                            state=ev.approval_state
                        )
                    ).tooltip(app_text(f"chat.chat_view.approval_{ev.approval_state}"))
                if not is_running:
                    ui.icon(
                        "error" if ev.execution_status == "error" else "check_circle",
                        size=UI_PRESENTATION["execution_row.icon_size"],
                    ).classes(
                        UI_PRESENTATION["render_tool_event.state_classes"]
                        if ev.execution_status == "error"
                        else UI_PRESENTATION["render_tool_event.state_classes_2"]
                    ).tooltip(
                        app_text("chat.chat_view.failed")
                        if ev.execution_status == "error"
                        else app_text("chat.chat_view.completed")
                    )
                ui.label(ui_text("chat.chat_view.depth", depth=ev.depth))
                ui.label(ui_text("chat.chat_view.path", ev_skill_path=ev.skill_path))
                tool_timer_lbl = ui.label(
                    format_duration(ev.elapsed_seconds())
                ).classes(UI_PRESENTATION["execution_row.duration"])
                if is_running:
                    self._register_activity_timer(ev, tool_timer_lbl)
        if not is_running:
            output = self._output_for_call(ev.tool_call_id)
            with ui.column().classes(UI_PRESENTATION["tool_details.classes"]) as panel:
                if arguments_json and not RecordedToolOutput.has_arguments(output):
                    self._render_tool_parameters(ev, arguments_json)
                self._render_invocation_panel(output, "tool-output-panel")
            tool_row.classes(
                UI_PRESENTATION["render_tool_event.classes.tool_output_toggle"]
            )

            expansion_key = f"tool:{ev.id}"
            Disclosure(
                tool_row,
                panel,
                label=app_text(
                    "chat.chat_view.show_output_for_tool_name", tool_name=ev.tool_name
                ),
                expanded=self._disclosures.is_expanded(expansion_key),
                on_change=partial(self._disclosures.set_expanded, expansion_key),
            )

        self._render_tool_images(ev)

    def _render_tool_images(self, event: ToolEvent) -> None:
        message = self._rendering_message
        event = message.display_tool(event) if message else event
        urls = message.images_for_tool(event) if message else event.image_urls
        if not urls and event.tool_name != AGENT_DEFAULTS["image_tool"]:
            return
        arguments = message.arguments_for_tool(event) if message else event.arguments
        count = arguments.get("n", 1)
        count = count if type(count) is int and 1 <= count <= 8 else 1
        width, height = arguments.get("width", 2048), arguments.get("height", 2048)
        width = width if type(width) is int and 32 <= width <= 2048 else 2048
        height = height if type(height) is int and 32 <= height <= 2048 else 2048
        gallery = message.image_gallery() if message else urls
        generating = event.is_generating_image
        if event.tool_name == AGENT_DEFAULTS["image_tool"]:
            label = (
                ui.label(image_status_text(event, has_preview=bool(urls)))
                .classes(UI_PRESENTATION["image_generation.classes.status"])
                .props(UI_PRESENTATION["image_generation.props.status"])
            )
            if generating:
                self._register_image_status(event.invocation_key, label)
        with ui.row().classes(UI_PRESENTATION["image_generation.classes.gallery"]):
            for index in range(len(urls) if urls else count):
                with ui.column().classes(
                    UI_PRESENTATION["image_generation.classes.slot"]
                ) as slot:
                    if urls:
                        self._render_generated_image(urls[index], index, gallery)
                    else:
                        slot.style(f"aspect-ratio: {width} / {height}")
                        ui.element("div").classes(
                            UI_PRESENTATION["image_generation.classes.loading"]
                            if generating
                            else UI_PRESENTATION["image_generation.classes.unavailable"]
                        )
                        if generating:
                            progress_view = ImageProgressView(event, index)
                            self._register_image_progress(event.invocation_key, progress_view)

    def _render_generated_image(self, url: str, index: int, gallery: list[str]) -> None:
        render_image_thumbnail(
            url,
            app_text("chat.chat_view.attached_image_value_1", value_1=index + 1),
            gallery=gallery,
        )
        if self.on_attach_image:
            label = ui_text("chat.chat_view.attach_generated_image")
            ui.button(
                icon=UI_PRESENTATION["image_generation.attach_icon"],
                on_click=partial(self.on_attach_image, url),
            ).props(UI_PRESENTATION["image_generation.attach_props"]).props(
                f'aria-label="{label}"'
            ).classes(UI_PRESENTATION["image_generation.attach_classes"]).tooltip(label)

    def _render_turn_activity(
        self, message: ChatMessage, *, live: bool = False, omit_answer: bool = False
    ) -> None:
        """Render the model's timeline identically during streaming and after reload."""
        previous_timeline = self._rendering_timeline
        previous_message = self._rendering_message
        previous_session = self._rendering_session
        was_live = self._rendering_live_activity
        try:
            if live and self.stream_session_id:
                self._rendering_session = self.sessions.get_session(
                    self.stream_session_id
                )
            self._rendering_timeline = message.execution_timeline(
                include_stream=True, omit_answer=omit_answer
            )
            self._rendering_message = message
            self._rendering_live_activity = live
            self._render_scope_activity(self._rendering_timeline.root_activity())
        finally:
            self._rendering_timeline = previous_timeline
            self._rendering_message = previous_message
            self._rendering_session = previous_session
            self._rendering_live_activity = was_live

    def _render_steering_insertion(self, insertion: SteeringInsertion) -> None:
        location = (
            ui_text("chat.chat_view.steering_after_tool", tool_name=insertion.tool_name)
            if insertion.tool_name
            else ui_text("chat.chat_view.steering_before_response")
        )
        skill = (
            insertion.skill_path
            if insertion.skill_path != "/"
            else ui_text("chat.chat_view.steering_root")
        )
        with ui.row().classes(
            UI_PRESENTATION["render_steering_insertion.classes.marker"]
        ):
            ui.icon(
                UI_PRESENTATION["render_steering_insertion.icon.alt_route"],
                size=UI_PRESENTATION["execution_row.icon_size"],
            )
            ui.label(
                ui_text(
                    "chat.chat_view.steering_inserted_skill",
                    location=location,
                    skill=skill,
                )
            )
        if self._rendering_message is not None:
            guidance = self._rendering_message.find_steering_message(
                message_id=insertion.message_id
            )
            if guidance is not None:
                self._render_message_body(
                    guidance.to_chat_message(), steering="confirmed"
                )

    # Streaming support methods
    def start_assistant_stream(
        self, *, started_at: float | None = None, show_main: bool = False
    ) -> None:
        if not self.chat_container:
            return

        if self.has_active_stream():
            self.finalize_stream()
        if show_main:
            self.selected_sub_agent_id = None
        self._render_chat_session()

        self._streaming_history = None
        self._last_rendered_activity = None
        session = self.sessions.get_current_session()
        self.stream_session_id = session.id
        self.stream_started_at = (
            started_at if started_at is not None else time.monotonic()
        )

        self.streaming_reasoning_blocks.clear()
        self.streaming_content_blocks.clear()
        self.streaming_compactions.clear()
        self.streaming_skills.clear()
        self.streaming_tools.clear()
        self.streaming_steering_insertions.clear()
        self._pending_steering.clear()
        self._streaming_steering_messages.clear()
        self.live_skill_timer_labels.clear()
        self.live_tool_timer_labels.clear()
        self.image_progress_views.clear()
        self.image_status_labels.clear()
        self.current_live_reasoning_container = None
        self.current_live_reasoning_block = None
        self.current_live_reasoning_timer_label = None
        self.current_content_block = None
        self.current_response_text = ""

        with self.chat_container:
            with ui.row().classes(
                UI_PRESENTATION[
                    "start_assistant_stream.classes.w_full_justify_start_items_start_chat_message"
                ]
            ) as row:
                self.current_stream_card = row
                with ui.column().classes(
                    UI_PRESENTATION[
                        "start_assistant_stream.classes.msg_assistant_w_full_gap_2_5"
                    ]
                ):
                    # Initial loading indicator while waiting for LLM generation
                    with ui.row().classes(
                        UI_PRESENTATION[
                            "start_assistant_stream.classes.items_center_gap_2_text_xs_text_zinc_500_font"
                        ]
                    ) as loader:
                        self.current_loading_placeholder = loader
                        ui.spinner(
                            UI_PRESENTATION["start_assistant_stream.spinner.dots"],
                            size=UI_PRESENTATION["start_assistant_stream.size.sm"],
                            color=UI_PRESENTATION[
                                "start_assistant_stream.color.grey_5"
                            ],
                        )
                        ui.label(ui_text("chat.chat_view.waiting_for_response"))

                    self.current_activity_container = ui.column().classes(
                        UI_PRESENTATION["start_assistant_stream.classes.w_full_gap_2"]
                    )
                    self.stream_duration_label = ui.label(format_duration(0)).classes(
                        UI_PRESENTATION[
                            "start_assistant_stream.classes.message_time_text_10px_font_mono_self_end"
                        ]
                    )
                    self.stream_timer = ui.timer(
                        EXECUTION_DEFAULTS["stream_duration_interval_seconds"],
                        self._update_stream_duration,
                    )
            self.current_steering_container = ui.column().classes(
                UI_PRESENTATION["start_assistant_stream.classes.w_full_gap_3"]
            )

        self.raw_history_view.start_live_turn(session)
        self._render_active_secondary_tab()
        self.reset_scroll_to_bottom(self.chat_container)

    def restore_stream_snapshot(self, message: ChatMessage) -> None:
        """Show the latest live turn in a page opened after generation began."""
        if not self.current_stream_card:
            return
        compactions_changed = self._set_live_compactions(message.compaction_progress)
        previous = self._streaming_history
        execution_changed = previous is None or not message.has_same_execution_details(
            previous
        )
        structure_changed = [
            (block.id, block.end_time) for block in message.reasoning_blocks
        ] != [
            (block.id, block.end_time) for block in self.streaming_reasoning_blocks
        ] or [block.id for block in message.content_blocks] != [
            block.id for block in self.streaming_content_blocks
        ]
        self._streaming_history = message
        steering_changed = self._update_stream_steering(message)
        self.current_response_text = message.content
        if (
            message.content
            or message.content_blocks
            or message.reasoning_blocks
            or message.skills
            or message.tool_events
            or message.compaction_progress
            or (message.model_context and message.model_context.compactions)
        ) and self.current_loading_placeholder:
            self.current_loading_placeholder.set_visibility(False)

        activity = message.model_copy(deep=True)
        self.streaming_reasoning_blocks = activity.reasoning_blocks
        self.streaming_content_blocks = activity.content_blocks
        self.current_content_block = (
            message.content_blocks[-1] if message.content_blocks else None
        )
        self.streaming_skills = activity.skills
        self.streaming_tools = activity.tool_events
        self.raw_history_view.restore_live_output(message)
        if (
            execution_changed
            or structure_changed
            or steering_changed
            or compactions_changed
            or (not message.content_blocks and previous.content != message.content)
        ):
            self._refresh_streaming_activity()
        else:
            for old, block in zip(previous.content_blocks, message.content_blocks):
                if old.content != block.content:
                    self._update_live_content(block)
            if self.current_live_reasoning_block is not None:
                self.current_live_reasoning_block = self.streaming_reasoning_blocks[-1]
                self._update_live_reasoning()
            self._update_image_progress(message.iter_tool_events())

    def update_stream_history(self, message: ChatMessage) -> None:
        """Publish newly recorded output even when no tool or skill changes state."""
        previous = self._last_rendered_activity or self._streaming_history
        self._streaming_history = message
        steering_changed = self._update_stream_steering(message)
        if self.raw_history_view and self.stream_session_id is not None:
            owner = self.sessions.get_session(self.stream_session_id)
            if owner is not None:
                self.raw_history_view.update_context_snapshot(owner, message)
        rendered = self._build_streaming_message()
        if (
            steering_changed
            or previous is None
            or not rendered.has_same_execution_details(previous)
        ):
            self._refresh_streaming_activity()
        else:
            self._update_image_progress(message.iter_tool_events())

    def _update_image_progress(self, events: Iterable[ToolEvent]) -> None:
        if not self.image_progress_views and not self.image_status_labels:
            return
        for event in events:
            for label in self.image_status_labels.get(event.invocation_key, ()):
                if not label.is_deleted:
                    label.set_text(image_status_text(event))
            for view in self.image_progress_views.get(event.invocation_key, ()):
                if not view.is_deleted:
                    view.show(event)

    def _update_stream_steering(self, message: ChatMessage) -> bool:
        insertions = message.confirmed_steering_insertions()
        # A queued callback can carry an older snapshot than the latest page poll.
        if len(message.steering_messages) < len(
            self._streaming_steering_messages
        ) or len(insertions) < len(self.streaming_steering_insertions):
            return False
        self._streaming_steering_messages = list(message.steering_messages)
        pending = _unconfirmed_steering(message, insertions)
        if pending != self._pending_steering:
            self._pending_steering = pending
            self._render_pending_steering()

        if insertions == self.streaming_steering_insertions:
            return False
        self.streaming_steering_insertions = insertions
        active = self.current_live_reasoning_block
        if active is not None:
            for block in message.reasoning_blocks:
                if block.id == active.id and block.end_time is not None:
                    active.finalize_timing(now=block.end_time)
                    break
        return True

    def _render_pending_steering(self, *, finished: bool = False) -> None:
        if self.current_steering_container is None:
            return
        self.current_steering_container.clear()
        with self.current_steering_container:
            for message in self._pending_steering:
                self._render_message_body(
                    message.to_chat_message(),
                    steering="unconfirmed" if finished else "pending",
                )

    def _update_stream_duration(self) -> None:
        for views in self.image_progress_views.values():
            for view in views:
                if not view.is_deleted:
                    view.refresh()
        for view in self.live_compaction_views.values():
            view.refresh()
        self._update_stream_duration_label()
        now = execution_timestamp()
        if (
            self.current_live_reasoning_block is not None
            and self.current_live_reasoning_timer_label is not None
        ):
            self.current_live_reasoning_timer_label.text = format_duration(
                self.current_live_reasoning_block.elapsed_seconds(now)
            )
        for skill_node, skill_lbl in list(self.live_skill_timer_labels):
            if not skill_lbl.is_deleted:
                skill_lbl.text = format_duration(skill_node.elapsed_seconds(now))
        for tool_ev, tool_lbl in list(self.live_tool_timer_labels):
            if not tool_lbl.is_deleted:
                tool_lbl.text = format_duration(tool_ev.elapsed_seconds(now))
        self._sub_agent_streams.tick_timers(now)

    def update_inference_timing(self, timing: InferenceTiming | None) -> None:
        if self._inference_timing == timing:
            return
        was_waiting = bool(
            self._inference_timing and self._inference_timing.awaiting_tool
        )
        self._inference_timing = timing
        has_active_sub_agent = any(
            tool.is_running_sub_agent for tool in self.streaming_tools
        )
        preparing = (
            timing is not None
            and timing.preparing_tool
            and not has_active_sub_agent
        )
        if (
            self._preparing_tool_call
            and preparing
            and (was_waiting != timing.awaiting_tool)
        ):
            self._refresh_streaming_activity()
        self._show_tool_preparation(preparing)
        self._update_stream_duration_label()

    def _update_stream_duration_label(self) -> None:
        if self.stream_duration_label is None or self.stream_started_at is None:
            return
        duration = format_duration(time.monotonic() - self.stream_started_at)
        timing = self._inference_timing
        if timing is not None:
            phase = ui_text(f"chat.chat_view.timing_{timing.phase}")
            if timing.percent is not None:
                phase = ui_text(
                    "chat.chat_view.timing_percentage",
                    phase=phase,
                    percent=timing.percent,
                )
            activity = (
                phase
                if timing.tokens_per_second is None
                else ui_text(
                    "chat.chat_view.timing_rate",
                    phase=phase,
                    rate=timing.tokens_per_second,
                )
            )
            duration = ui_text(
                "chat.chat_view.timing_with_duration",
                timing=activity,
                duration=duration,
            )
        self.stream_duration_label.set_text(duration)

    def _close_live_reasoning_block(self) -> None:
        """Finalize end_time and duration_seconds on the currently active live thinking block."""
        if self.current_live_reasoning_block is not None:
            self.current_live_reasoning_block.finalize_timing()
            self.current_live_reasoning_block = None

    def stream_reasoning(
        self,
        text: str,
        skill_path: str = "/",
        depth: int = 0,
        generation_index: int = 1,
        *,
        recorded: ReasoningBlock | None = None,
    ) -> None:
        if self.raw_history_view:
            self.raw_history_view.stream_reasoning(
                text,
                skill_path=skill_path,
                depth=depth,
                generation_index=generation_index,
            )

        if self.current_loading_placeholder:
            self.current_loading_placeholder.set_visibility(False)

        if not self.current_activity_container:
            return

        block = self.current_live_reasoning_block
        if (
            block is not None
            and block.generation_index == generation_index
            and block.skill_path == skill_path
            and block.depth == depth
        ):
            block.content += text
            self._update_live_reasoning()
            return
        self._close_live_reasoning_block()
        self.current_content_block = None
        block = (
            recorded.model_copy(
                update={"content": text, "end_time": None, "duration_seconds": None}
            )
            if recorded is not None
            else ReasoningBlock(
                skill_path=skill_path,
                depth=depth,
                generation_index=generation_index,
                content=text,
            )
        )
        self.streaming_reasoning_blocks.append(block)
        self._refresh_streaming_activity()

    def _update_live_reasoning(self) -> None:
        if self.current_thinking_label and self.current_live_reasoning_block:
            self.current_thinking_label.content = parse_markdown_to_html(
                self.current_live_reasoning_block.content
            )

    def _register_activity_timer(self, activity: SkillNode | ToolEvent, label: ui.label) -> None:
        if self._rendering_sub_agent_slot is not None:
            self._rendering_sub_agent_slot.register_timer(activity, label)
        elif isinstance(activity, SkillNode):
            self.live_skill_timer_labels.append((activity, label))
        else:
            self.live_tool_timer_labels.append((activity, label))

    def _register_live_content(self, block_id: str, element: ui.html) -> None:
        if self._rendering_sub_agent_slot is not None:
            self._rendering_sub_agent_slot.register_content(block_id, element)
        else:
            self.live_content_elements[block_id] = element

    def _register_live_compaction(self, activity_id: str, view: CompactionProgressView) -> None:
        if self._rendering_sub_agent_slot is not None:
            self._rendering_sub_agent_slot.register_compaction(activity_id, view)
        else:
            self.live_compaction_views[activity_id] = view

    def _register_image_progress(self, key: ToolInvocationKey, view: ImageProgressView) -> None:
        if self._rendering_sub_agent_slot is not None:
            self._rendering_sub_agent_slot.register_image_progress(key, view)
        else:
            self.image_progress_views.setdefault(key, []).append(view)

    def _register_image_status(self, key: ToolInvocationKey, label: ui.label) -> None:
        if self._rendering_sub_agent_slot is not None:
            self._rendering_sub_agent_slot.register_image_status(key, label)
        else:
            self.image_status_labels.setdefault(key, []).append(label)

    def _render_streaming_reasoning(self, active_block: ReasoningBlock) -> None:
        with ui.column().classes(
            UI_PRESENTATION[
                "render_streaming_reasoning.classes.w_full_gap_2_live_reasoning"
            ]
        ) as live:
            timer_label = self._render_reasoning_header(active_block, live=True)
            thinking_label = ui.html(
                parse_markdown_to_html(active_block.content)
            ).classes(UI_PRESENTATION["reasoning_text.classes"])
        if self._rendering_sub_agent_slot is not None:
            self._rendering_sub_agent_slot.register_reasoning(
                active_block, thinking_label, timer_label
            )
            return
        self.current_live_reasoning_block = active_block
        self.current_live_reasoning_timer_label = timer_label
        self.current_thinking_label = thinking_label
        self.current_live_reasoning_container = live

    def stream_token(self, token: str, *, block: ContentBlock | None = None) -> None:
        if block is None or block.depth == 0:
            self.raw_history_view.stream_token(token)
            self.current_response_text += token
        if self.current_loading_placeholder:
            self.current_loading_placeholder.set_visibility(False)
        current = self.current_content_block
        if current is not None and (block is None or block.id == current.id):
            current.content += token
            self._update_live_content(current)
            return
        self._close_live_reasoning_block()
        current = (
            block.model_copy(update={"content": token})
            if block is not None
            else ContentBlock(content=token)
        )
        self.current_content_block = current
        self.streaming_content_blocks.append(current)
        self._refresh_streaming_activity()

    def _update_live_content(self, block: ContentBlock) -> None:
        element = self.live_content_elements.get(block.id)
        if element is not None:
            element.content = parse_markdown_to_html(block.content)

    def _show_tool_preparation(self, preparing: bool) -> None:
        """Show the current generation phase without adding an event to history."""
        if (
            self.current_activity_container is None
            or self._preparing_tool_call == preparing
        ):
            return
        self._preparing_tool_call = preparing
        if preparing:
            self._close_live_reasoning_block()
            self.current_content_block = None
            if self.current_loading_placeholder:
                self.current_loading_placeholder.set_visibility(False)
        self._refresh_streaming_activity()

    def _build_streaming_message(self) -> ChatMessage:
        message = ChatMessage(
            role="assistant",
            content=self.current_response_text,
            reasoning_blocks=self.streaming_reasoning_blocks,
            content_blocks=self.streaming_content_blocks,
            compaction_progress=self.streaming_compactions,
            skills=self.streaming_skills,
            tool_events=self.streaming_tools,
            steering_messages=self._streaming_steering_messages,
            steering_insertions=self.streaming_steering_insertions,
        )
        if self._streaming_history is not None:
            message = message.with_recorded_execution(self._streaming_history)
        return message

    def _refresh_streaming_activity(self) -> None:
        """Refresh the ordered activity when its blocks or execution details change."""
        if (
            self.active_tab == "graph"
            and self.graph_view
            and not self.graph_view.is_generating
        ):
            self._render_selected_graph()
        if not self.current_activity_container:
            return
        self.live_skill_timer_labels.clear()
        self.live_tool_timer_labels.clear()
        self.image_progress_views.clear()
        self.image_status_labels.clear()
        self.live_content_elements.clear()
        self.live_compaction_views.clear()
        self.current_live_reasoning_block = None
        self.current_live_reasoning_container = None
        self.current_live_reasoning_timer_label = None
        self.current_thinking_label = None
        message = self._build_streaming_message()
        active_skill = (
            max(
                (
                    node
                    for root in message.skills
                    for node in root.iter_nodes()
                    if node.status == "active"
                ),
                key=lambda node: (node.start_time, node.depth),
                default=None,
            )
            if self._preparing_tool_call
            else None
        )
        self._tool_preparation_skill_id = active_skill.id if active_skill else None
        with self.current_activity_container:
            self.current_activity_container.clear()
            self._render_turn_activity(message, live=True)
            if message.unsegmented_content:
                self._render_response_text(message.unsegmented_content)
            if self._preparing_tool_call and active_skill is None:
                self._render_tool_preparation()
        self._last_rendered_activity = message.model_copy(deep=True)

    def handle_live_skill_event(self, node: SkillNode, action: str) -> None:
        if action != "updated":
            self._close_live_reasoning_block()
            self.current_content_block = None
        if self.raw_history_view:
            self.raw_history_view.handle_live_skill_event(node, action)

        if self.current_loading_placeholder:
            self.current_loading_placeholder.set_visibility(False)
        if not self.current_activity_container:
            return

        updated = record_skill_snapshot(
            self.streaming_skills, node.receive_snapshot(action)
        )
        if updated is None or action != "updated":
            self._refresh_streaming_activity()
        else:
            self._update_image_progress(updated.iter_tool_events())

    def add_tool_event(self, ev: ToolEvent) -> None:
        existing = next(
            (
                item
                for item in reversed(self.streaming_tools)
                if item.matches_update(ev)
            ),
            None,
        )
        if existing is not None and ev.is_progress_update_for(existing):
            existing.merge_update(ev)
            self._update_image_progress((existing,))
            return
        if existing is None:
            if (
                ev.is_running
                and self._inference_timing
                and self._inference_timing.preparing_tool
            ):
                self._inference_timing = None
                self._preparing_tool_call = False
                self._update_stream_duration_label()
            self._close_live_reasoning_block()
            self.current_content_block = None
        if self.raw_history_view:
            self.raw_history_view.add_tool_event(ev)

        if self.current_loading_placeholder:
            self.current_loading_placeholder.set_visibility(False)
        if self.current_activity_container:
            record_tool_event(self.streaming_tools, ev)
            self._refresh_streaming_activity()

    def _render_sub_agent_slot(
        self,
        slot: SubAgentStreamSlot,
        session: ChatSession,
        message: ChatMessage,
    ) -> None:
        if not slot.is_alive():
            return
        slot.reset_views()
        previous_slot = self._rendering_sub_agent_slot
        previous_session = self._rendering_session
        self._rendering_sub_agent_slot = slot
        self._rendering_session = session
        try:
            with slot.container:
                slot.container.clear()
                self._render_turn_activity(message, live=True)
                if message.unsegmented_content:
                    self._render_response_text(message.unsegmented_content)
            slot.record_snapshot(message)
        finally:
            self._rendering_sub_agent_slot = previous_slot
            self._rendering_session = previous_session

    def _refresh_sub_agent_card_slot(
        self, slot: SubAgentCardSlot, session: ChatSession
    ) -> None:
        if not slot.is_alive():
            return
        previous_message = self._rendering_message
        previous_session = self._rendering_session
        previous_live = self._rendering_live_activity
        self._rendering_message = slot.parent_message
        self._rendering_session = session
        self._rendering_live_activity = slot.parent_live
        try:
            with slot.container:
                slot.container.clear()
                self._render_delegated_tool_body(session, slot.event)
        finally:
            self._rendering_message = previous_message
            self._rendering_session = previous_session
            self._rendering_live_activity = previous_live

    def update_sub_agent(self, session: ChatSession, event: SubAgentEvent) -> None:
        conversation = session.find_sub_agent_conversation(event.id)
        latest = conversation.latest_message() if conversation is not None else None
        if event.changes_status:
            if conversation is not None and event.action in {"completed", "error"}:
                populate_skill_closure_tokens(session, sub_agent=conversation)
            delegation_id = event.delegation_id or (
                latest.delegation_id if latest is not None else None
            )
            refreshed_card = False
            if delegation_id:
                for card_slot in self._sub_agent_streams.card_slots_for(delegation_id):
                    self._refresh_sub_agent_card_slot(card_slot, session)
                    refreshed_card = True
            if (
                not refreshed_card
                and event.action == "started"
                and self.is_streaming_session(session.id)
            ):
                self._refresh_streaming_activity()
            if not self.sessions.is_current_session(session.id):
                return
            child = self.selected_sub_agent(session)
            if child and child.id == event.id:
                self.render_current_session()
            elif self.active_tab == "graph":
                self._render_selected_graph()
            return

        if latest is not None:
            if (
                event.action == "skill"
                and event.skill_action in {"completed", "error"}
                and conversation is not None
            ):
                populate_skill_closure_tokens(session, sub_agent=conversation)
            for slot in self._sub_agent_streams.stream_slots_for(latest.id):
                if not slot.apply_event(event.action, latest):
                    self._render_sub_agent_slot(slot, session, latest)

        if not self.sessions.is_current_session(session.id):
            return
        child = self.selected_sub_agent(session)
        if (
            self.active_tab == "raw_history"
            and child
            and child.id == event.id
            and event.action == "history"
        ):
            self._render_selected_raw_history()
        elif self.active_tab == "graph" and event.action in {"tool", "skill"}:
            self._render_selected_graph()

    def finalize_stream(self) -> None:
        self._sub_agent_streams.clear()
        was_preparing_tool = self._preparing_tool_call
        self._preparing_tool_call = False
        self._inference_timing = None
        self._update_stream_duration_label()
        for view in self.live_compaction_views.values():
            view.show([])
        self.live_compaction_views.clear()
        self.streaming_compactions.clear()
        if self.stream_timer:
            self.stream_timer.cancel()
            self.stream_timer = None
        self.stream_started_at = None
        self.stream_duration_label = None
        if self.raw_history_view:
            self.raw_history_view.finalize_live_turn()

        if self.current_loading_placeholder:
            self.current_loading_placeholder.set_visibility(False)
        if self.current_live_reasoning_block is not None or was_preparing_tool:
            self._close_live_reasoning_block()
            self._refresh_streaming_activity()

        self._streaming_history = None
        self._last_rendered_activity = None
        self.current_stream_card = None
        if self._pending_steering:
            self._render_pending_steering(finished=True)
        self.current_steering_container = None
        self._pending_steering.clear()
        self._streaming_steering_messages.clear()
        self.streaming_steering_insertions.clear()
        self.stream_session_id = None
        self.current_response_text = ""
        self.current_thinking_label = None
        self.current_live_reasoning_timer_label = None
        self.current_loading_placeholder = None
        self.current_live_reasoning_container = None
        self.current_live_reasoning_block = None
        self.current_activity_container = None
        self.current_content_block = None
        self.streaming_reasoning_blocks.clear()
        self.streaming_content_blocks.clear()
        self.live_content_elements.clear()
        self.streaming_skills.clear()
        self.streaming_tools.clear()
        self.live_skill_timer_labels.clear()
        self.live_tool_timer_labels.clear()
        self.image_progress_views.clear()
        self.image_status_labels.clear()

    def _set_live_compactions(self, activities: list[CompactionActivity]) -> bool:
        changed = [item.id for item in activities] != [
            item.id for item in self.streaming_compactions
        ]
        self.streaming_compactions = list(activities)
        if not changed:
            for item in activities:
                view = self.live_compaction_views.get(item.id)
                if view is not None and not isinstance(item.source, RecordedCompaction):
                    view.show([item.source])
        return changed

    def update_compaction_progress(self, activities: list[CompactionActivity]) -> None:
        if not self.current_activity_container:
            return
        if activities and self.current_loading_placeholder:
            self.current_loading_placeholder.set_visibility(False)
        previous_ids = {item.id for item in self.streaming_compactions}
        if any(item.id not in previous_ids for item in activities):
            self._close_live_reasoning_block()
            self.current_content_block = None
        if self._set_live_compactions(activities):
            self._refresh_streaming_activity()
