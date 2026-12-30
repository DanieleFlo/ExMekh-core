from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from pathlib import Path

from nicegui import ui
from nicegui.client import Client

from exmekh_agent.config import config
from exmekh_agent.config.approvals import TOOL_APPROVAL_MANUAL
from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.config.execution import DEFAULTS as EXECUTION_DEFAULTS
from exmekh_agent.config.execution import TITLE_GENERATION
from exmekh_agent.exmekh_bridge.agents.agent_runner import (
    generate_chat_title,
    run_agent_turn,
)
from exmekh_agent.exmekh_bridge.agents.collector import TurnStreamCollector
from exmekh_agent.exmekh_bridge.agents.sub_agents import SubAgentEvent
from exmekh_agent.exmekh_bridge.errors import build_execution_error_message
from exmekh_agent.exmekh_bridge.history.message_attachments import (
    restore_staged_attachments,
    retained_attachment_paths,
)
from exmekh_agent.exmekh_bridge.history.message_edit import prepare_message_edit
from exmekh_agent.exmekh_bridge.history.pasted_input import (
    PreparedUserInput,
    StagedAttachment,
    prepare_user_input,
)
from exmekh_agent.exmekh_bridge.history.steering_rewind import SteeringTurnResume
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ChatSession,
    ContextUsageSummary,
    ProviderContextUsage,
    QueuedMessage,
    SkillNode,
    ToolEvent,
)
from exmekh_agent.exmekh_bridge.models.inference_timing import InferenceTiming
from exmekh_agent.exmekh_bridge.models.messages import ImageDestination
from exmekh_agent.exmekh_bridge.models.sessions import SteeredTurnCheckpoint
from exmekh_agent.exmekh_bridge.providers.context_usage import (
    populate_skill_closure_tokens,
)
from exmekh_agent.exmekh_bridge.providers.core_management import (
    ActiveProfile,
    CoreClient,
    CoreProblem,
)
from exmekh_agent.exmekh_bridge.tools.tool_approval import ApprovalModeChanged
from exmekh_agent.state.active_turns import active_turns
from exmekh_agent.state.session_manager import SessionManager, session_manager
from exmekh_agent.state.temp_storage import TempStorage
from exmekh_agent.ui.agents.agent_selector import AgentSelector
from exmekh_agent.ui.chat.chat_view import ChatViewComponent
from exmekh_agent.ui.chat.context_updates import ContextUsageUpdater
from exmekh_agent.ui.chat.input_bar import InputBarComponent
from exmekh_agent.ui.navigation.chat_routes import ChatRoutes
from exmekh_agent.ui.navigation.header import HeaderComponent
from exmekh_agent.ui.navigation.new_project_dialog import NewProjectDialogComponent
from exmekh_agent.ui.navigation.sidebar import SidebarComponent
from exmekh_agent.ui.resources import presentation_config, render_html, ui_text
from exmekh_agent.ui.settings.core_navigation import (
    feature_matches_mode,
    profile_link,
    route,
)
from exmekh_agent.ui.settings.core_views import notify_error
from exmekh_agent.ui.settings.project_settings_dialog import (
    ProjectSettingsDialogComponent,
)
from exmekh_agent.ui.styles import apply_theme_command
from exmekh_agent.utils.formatting import format_file_size

UI_PRESENTATION = presentation_config("controls/page_controller")

logger = logging.getLogger(__name__)
OPTIONAL_MODELS = {
    "images": "chat.page_controller.qwen_image_model",
    "embeddings": "chat.page_controller.google_embedding_model",
}

QUEUE_DRAG_JS_PATH: Path = (
    Path(__file__).parents[1] / "resources" / "js" / "queue_drag.js"
)
FILE_DROP_JS_PATH: Path = (
    Path(__file__).parents[1] / "resources" / "js" / "file_drop.js"
)
CHAT_NAVIGATION_JS_PATH = (
    Path(__file__).parents[1] / "resources" / "js" / "chat_navigation.js"
)


def load_queue_drag_js() -> None:
    if QUEUE_DRAG_JS_PATH.exists():
        js_content = QUEUE_DRAG_JS_PATH.read_text(encoding="utf-8")
        ui.add_head_html(f"<script>{js_content}</script>")


def load_file_drop_js() -> None:
    if FILE_DROP_JS_PATH.exists():
        js_content = FILE_DROP_JS_PATH.read_text(encoding="utf-8")
        ui.add_head_html(f"<script>{js_content}</script>")


class ChatPageController:
    """Coordinate one NiceGUI page and its active model turn."""

    def __init__(self, client: Client, sessions: SessionManager | None = None) -> None:
        self._sessions = sessions
        self._client = client
        self._active_tasks: dict[str, asyncio.Task[None]] = {}
        self._followed_session_id: str | None = None
        self._snapshot_session_id: str | None = None
        self._followed_revision = -1
        self._seen_history: tuple[str, int, ChatMessage | None] | None = None
        self._url_session_id: str | None = None
        self._background_tasks: set[asyncio.Task] = set()
        self._context_updates = ContextUsageUpdater(client, self._apply_context_usage)
        self.header: HeaderComponent | None = None
        self.sidebar: SidebarComponent | None = None
        self._core_profile: ActiveProfile | None = None
        self._core_paused = False
        self._provider_model = (
            config.base_url,
            config.default_model,
            config.get_context_length(),
        )
        self.project_settings_dialog: ProjectSettingsDialogComponent | None = None
        self.new_project_dialog: NewProjectDialogComponent | None = None
        self.chat_view: ChatViewComponent | None = None
        self.input_bar: InputBarComponent | None = None
        self._pending_approval: Future[bool] | None = None
        self._pending_approval_session_id: str | None = None
        self._client.on_delete(lambda: self._cancel_pending_approval())

    @property
    def sessions(self) -> SessionManager:
        return self._sessions if self._sessions is not None else session_manager

    def build(self) -> None:
        self.header = HeaderComponent(
            on_toggle_drawer=self.toggle_settings,
            on_toggle_sidebar=self.toggle_sidebar,
        )
        self.header.build()
        self.sidebar = SidebarComponent(
            on_session_switched=self.session_switched,
            sessions=self.sessions,
            on_new_chat=self.new_chat,
            on_sub_agent_selected=self.sub_agent_selected,
            on_new_project=self.open_new_project,
            on_project_chat=self.new_project_chat,
            on_project_settings=self.open_project_settings,
        )
        self.sidebar.build()
        self.project_settings_dialog = ProjectSettingsDialogComponent(
            on_saved=self.update_context_usage
        )
        self.project_settings_dialog.build()
        self.new_project_dialog = NewProjectDialogComponent(
            self.new_project_chat, self.project_settings_dialog
        )
        self.new_project_dialog.build()

        load_queue_drag_js()
        load_file_drop_js()
        ui.add_head_html(
            f"<script>{CHAT_NAVIGATION_JS_PATH.read_text(encoding='utf-8')}</script>"
        )
        ui.on("exmekh_queue_reorder", self._handle_queue_reorder_event)
        ui.on("exmekh_chat_navigate", self._handle_chat_navigation)

        with ui.column().classes(
            UI_PRESENTATION["build.classes.chat_page_layout_w_full_justify_between"]
        ):
            self.chat_view = ChatViewComponent(
                on_suggested_prompt=self.use_suggested_prompt,
                sessions=self.sessions,
                on_edit_message=self.edit_message,
                on_split_message=self.split_conversation,
                on_agent_settings=self.open_chat_agent_settings,
                on_attach_image=self.attach_generated_image,
            )
            self.chat_view.build()
            self.chat_view.set_managed_model_options(self._core_profile is not None)
            self.input_bar = InputBarComponent(
                on_send=self.start_send,
                on_send_with_attachments=self.start_send,
                on_stop=self.stop,
                on_edit_queued=self.edit_queued_message,
                on_delete_queued=self.delete_queued_message,
                on_reorder_queued=self.reorder_queued_message,
                on_resume_queue=self.resume_queue,
                on_steer_queued=self.steer_queued_message,
                temp_storage_getter=self._get_temp_storage,
                on_approval_mode_changed=self.approval_mode_changed,
                draft_text_getter=self.sessions.draft_text,
                on_draft_changed=self._input_draft_changed,
                can_send=self._can_send,
                take_staged_draft=self.sessions.take_draft_attachments,
                stash_staged_draft=self.sessions.stash_draft_attachments,
                on_return_to_main_chat=self.return_to_main_chat,
            )
            self.input_bar.build()
            self._client.on_disconnect(self._disconnect_input)
            self._client.on_connect(self.input_bar.restore_draft_attachments)
            self._client.on_delete(self._stash_input)
            self._client.on_delete(
                self.sessions.track_draft_attachments(self.input_bar.staged_drafts)
            )
            session = self.sessions.get_current_session()
            self.input_bar.set_session_id(session.id)
            self.input_bar.set_approval_mode(session.settings.tool_approval_mode)
            self.input_bar.set_agent_mode(session.agent_mode)
            ui.html(
                render_html(
                    "shared/chat_loading.html",
                    label=ui_text("chat.page_controller.loading_conversation"),
                )
            ).classes(UI_PRESENTATION["build.classes.navigation_overlay"]).props(
                UI_PRESENTATION["build.props.navigation_overlay"]
            )
        self._render_queue_ui()
        self._sync_chat_url(replace=True)
        self.update_context_usage()
        self._sync_active_turn()
        ui.timer(
            EXECUTION_DEFAULTS["turn_sync_interval_seconds"], self._sync_active_turn
        )
        ui.timer(
            EXECUTION_DEFAULTS["storage_check_delay_seconds"],
            self._check_temp_storage_alert,
            once=True,
        )

    def _input_draft_changed(self, session_id: str, text: str) -> None:
        self._track_task(asyncio.create_task(self._save_input_draft(session_id, text)))

    async def _save_input_draft(self, session_id: str, text: str) -> None:
        saved = await self.sessions.save_draft_text(session_id, text)
        if (
            not saved
            and not self._client.is_deleted
            and self.sessions.is_current_session(session_id)
        ):
            with self._client:
                ui.notify(
                    ui_text("chat.page_controller.unable_to_save_draft"),
                    type="negative",
                )

    async def attach_generated_image(self, url: str) -> None:
        """Stage an existing result through the same input API as an uploaded image."""
        if self.input_bar:
            try:
                await self.input_bar.stage_image(url)
            except (OSError, ValueError) as error:
                if not self._client.is_deleted:
                    with self._client:
                        ui.notify(
                            ui_text(
                                "chat.input_bar.upload_error_formatted", error=error
                            ),
                            type="negative",
                        )
                return
            if not self._client.is_deleted:
                with self._client:
                    self.input_bar.focus()

    def _get_temp_storage(self, session_id: str | None = None) -> TempStorage:
        session = (
            self.sessions.get_session(session_id)
            if session_id
            else self.sessions.get_current_session()
        )
        if session is None:
            raise ValueError(
                ui_text("chat.page_controller.upload_conversation_was_not_found")
            )
        return self.sessions.temp_storage(session)

    async def _check_temp_storage_alert(self) -> None:
        """Check if temporary storage exceeds 1GB and show a gentle alert on page open."""
        if self._client.is_deleted:
            return
        storage = self._get_temp_storage()
        stats = await asyncio.get_running_loop().run_in_executor(None, storage.stats)
        if not self._client.is_deleted and stats.is_over_limit:
            size_str = format_file_size(stats.total_size)
            with self._client:
                ui.notify(
                    ui_text(
                        "chat.page_controller.high_temporary_storage_usage_files",
                        size_str=size_str,
                        stats_total_files=stats.total_files,
                    ),
                    caption=app_text(
                        "chat.page_controller.you_can_free_space_in_global_settings"
                    ),
                    type="warning",
                    position="bottom-right",
                    close_button=True,
                    timeout=EXECUTION_DEFAULTS["storage_alert_timeout_ms"],
                )

    def _sync_active_turn(self) -> None:
        """Reconnect this page to a turn started by an earlier page instance."""
        if self._client.is_deleted:
            return
        self._sync_pending_approval()
        session = self.sessions.get_current_session()
        if self._url_session_id is not None and self._url_session_id != session.id:
            # A different page may delete the selected chat. Refresh the display,
            # upload scope and URL together before accepting new input.
            self.session_switched(session.id, replace_url=True)
            return
        if self._snapshot_session_id != session.id:
            self._snapshot_session_id = session.id
            self._followed_revision = -1
        snapshot = active_turns.snapshot(
            session.id, after_revision=self._followed_revision
        )
        owned_task = self._active_tasks.get(session.id)
        owns_turn = owned_task is not None and active_turns.is_task(
            session.id, owned_task
        )
        with self._client:
            if self.input_bar:
                if self.input_bar.is_busy != (snapshot is not None):
                    self.input_bar.set_busy(snapshot is not None)
                self._render_queue_ui(session)
            if (
                owns_turn
                and self.chat_view
                and self.chat_view.is_streaming_session(session.id)
                and snapshot
                and snapshot.message is not None
            ):
                self.chat_view.update_stream_history(snapshot.message)
                self._followed_revision = snapshot.revision
        if snapshot is None:
            changed = self._observe_history(session)
            if changed or self._followed_session_id == session.id:
                with self._client:
                    if self.chat_view:
                        self.chat_view.finalize_session_stream(session.id)
                    if self.input_bar:
                        self.input_bar.set_busy(False)
                    self._render_queue_ui(session)
                    if self.sidebar:
                        self.sidebar.render_sessions()
                    self.update_context_usage(session=session)
                self._followed_session_id = None
                self._followed_revision = -1
            if active_turns.claim_queue_handoff(session.id):
                with self._client:
                    self._check_and_dispatch_next_queued(session)
            return
        if (
            owns_turn
            and self.chat_view
            and self.chat_view.is_streaming_session(session.id)
        ):
            with self._client:
                self.chat_view.update_inference_timing(snapshot.timing)
            return
        with self._client:
            if self.chat_view and not self.chat_view.is_streaming_session(session.id):
                self.chat_view.start_assistant_stream(started_at=snapshot.started_at)
                self._followed_revision = -1
                snapshot = active_turns.snapshot(session.id, after_revision=-1)
            if self.input_bar:
                self.input_bar.set_busy(True)
            if self.chat_view and snapshot and snapshot.message is not None:
                self.chat_view.restore_stream_snapshot(snapshot.message)
                self.update_context_usage(session=session)
                self._followed_revision = snapshot.revision
            if self.chat_view and snapshot:
                self.chat_view.update_inference_timing(snapshot.timing)
            self._followed_session_id = session.id

    def _observe_history(self, session: ChatSession) -> bool:
        # Appends change the length; edits also replace the last message object.
        # Title, preferences and queue commits leave the visible history intact.
        count = len(session.messages)
        last = session.messages[-1] if count else None
        previous = self._seen_history
        self._seen_history = (session.id, count, last)
        return (
            previous is not None
            and previous[0] == session.id
            and (previous[1] != count or previous[2] is not last)
        )

    def update_context_usage(
        self,
        session: ChatSession | None = None,
        collector: TurnStreamCollector | None = None,
        *,
        include_live: bool = True,
    ) -> None:
        """Update the bottom-left input bar with the active model and compacted context token count."""
        if not self.input_bar:
            return
        active_session = session or self.sessions.get_current_session()
        if not self._is_session_visible(active_session):
            return
        sub_agent = None
        if self.chat_view:
            sub_agent = self.chat_view.selected_sub_agent(active_session)
        if include_live and collector is None and sub_agent is None:
            snapshot = active_turns.snapshot(active_session.id, after_revision=-1)
            if snapshot and snapshot.message is not None:
                active_session = active_session.with_message(snapshot.message)
        self._context_updates.request(
            active_session,
            collector=collector,
            sub_agent=sub_agent,
            model_name=config.default_model or active_session.model,
        )

    def _apply_context_usage(
        self, session_id: str, result: ContextUsageSummary
    ) -> None:
        if self.input_bar and self.sessions.is_current_session(session_id):
            self.input_bar.update_context_info(result)

    def _track_task(self, task: asyncio.Task) -> None:
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def toggle_settings(self) -> None:
        if self.project_settings_dialog:
            self.project_settings_dialog.close()
        self._stash_input()
        destination = ChatRoutes(self.sessions).path_for(
            self.sessions.get_current_session()
        )
        ui.navigate.to(route("/settings/server", destination))

    def _disconnect_input(self) -> None:
        if not self._client.has_socket_connection:
            self._stash_input()

    def _stash_input(self) -> None:
        if self.input_bar:
            self.input_bar.release_draft_attachments()

    def follow_core(self, profile: ActiveProfile | None) -> None:
        model = (config.base_url, config.default_model, config.get_context_length())
        if profile != self._core_profile or model != self._provider_model:
            self._core_profile = profile
            self._provider_model = model
            if self.chat_view:
                self.chat_view.set_managed_model_options(profile is not None)
            if self.input_bar:
                self.update_context_usage()

    def suspend_for_core(self, destination: str) -> None:
        self._core_paused = True
        self._stash_input()
        ui.navigate.to(destination)

    def open_project_settings(self, project_id: str) -> None:
        if self.project_settings_dialog:
            self.project_settings_dialog.open(project_id)

    def toggle_sidebar(self) -> None:
        if self.sidebar:
            self.sidebar.toggle()

    def open_new_project(self) -> None:
        if self.new_project_dialog:
            self.new_project_dialog.open()

    def new_project_chat(self, project_id: str) -> None:
        self._prepare_conversation(project_id)

    def approval_mode_changed(self, new_mode: str) -> None:
        session = self.sessions.get_current_session()
        if not self.sessions.set_tool_approval_mode(session.id, new_mode):
            if self.input_bar:
                self.input_bar.set_approval_mode(session.settings.tool_approval_mode)
            ui.notify(
                ui_text("chat.page_controller.unable_to_save_approval_mode"),
                type="negative",
            )
            return
        self._sync_pending_approval()
        ui.notify(
            ui_text(
                "chat.page_controller.approval_mode_set_to",
                new_mode=session.settings.tool_approval_mode,
            ),
            type="info",
        )

    def session_switched(self, session_id: str, *, replace_url: bool = False) -> None:
        with self._client:
            session = self.sessions.switch_session(session_id)
            if session is None:
                return
            if self._url_session_id != session.id:
                self._cancel_pending_approval()
            self._sync_chat_url(replace=replace_url)
            if self.sidebar:
                self.sidebar.show_session(session)
            if self.chat_view:
                self.chat_view.show_main()
            if self.input_bar:
                self.input_bar.set_read_only(False)
                self.input_bar.set_session_id(session.id)
                self.input_bar.set_approval_mode(session.settings.tool_approval_mode)
                self.input_bar.set_agent_mode(session.agent_mode)
            self._render_queue_ui(session)
            self.update_context_usage(session=session)
            self._sync_active_turn()

    def _sync_chat_url(self, *, replace: bool = False) -> None:
        session = self.sessions.get_current_session()
        path = ChatRoutes(self.sessions).path_for(session)
        if replace or self._url_session_id == session.id:
            ui.navigate.history.replace(path)
        else:
            ui.navigate.history.push(path)
        self._url_session_id = session.id

    def _handle_chat_navigation(self, event: object) -> None:
        args = getattr(event, "args", {})
        args = args if isinstance(args, dict) else {}
        try:
            session = ChatRoutes(self.sessions).resolve(str(args.get("path", "")))
            if session is None:
                self._sync_chat_url(replace=True)
                return
            self.session_switched(
                session.id, replace_url=bool(args.get("history", True))
            )
        finally:
            request_id = args.get("request_id")
            if type(request_id) is int:
                self._client.run_javascript(
                    f"window.exmekhChatNavigation?.finish({request_id})"
                )

    def new_chat(self) -> None:
        with self._client:
            if self._prepare_conversation():
                ui.notify(
                    ui_text("chat.page_controller.conversation_ready"), type="positive"
                )

    def _prepare_conversation(self, project_id: str | None = None) -> bool:
        # The client context survives the sidebar replacing its button's parent.
        with self._client:
            try:
                session = self.sessions.get_or_create_empty_session(project_id)
            except OSError as error:
                ui.notify(str(error), type="negative")
                return False
            self.session_switched(session.id)
            return True

    def use_suggested_prompt(self, prompt: str) -> None:
        if self.input_bar:
            self.input_bar.set_text(prompt)

    def sub_agent_selected(self, conversation_id: str) -> None:
        with self._client:
            if self.chat_view:
                self.chat_view.show_sub_agent(conversation_id)
            if self.input_bar:
                self.input_bar.set_read_only(True)
            self.update_context_usage()

    def return_to_main_chat(self) -> None:
        with self._client:
            if self.sidebar:
                self.sidebar.show_main_selection()
            if self.chat_view:
                self.chat_view.show_main()
                self.chat_view.switch_tab("chat")
            if self.input_bar:
                self.input_bar.set_read_only(False)
                self.input_bar.focus()
            self.update_context_usage()

    async def open_chat_agent_settings(self) -> None:
        session = self.sessions.get_current_session()
        deep_agent = session.agent_mode == "deep_agent"
        profile = self._core_profile
        capabilities = {}
        if profile is not None:
            try:
                capabilities = await CoreClient().model_capabilities(profile.model_id)
            except CoreProblem as error:
                notify_error(error)
            if (
                profile != self._core_profile
                or session.id != self.sessions.get_current_session().id
            ):
                return
        if not deep_agent and not capabilities:
            return
        with (
            ui.dialog() as dialog,
            ui.card().classes(
                UI_PRESENTATION[
                    "open_chat_agent_settings.classes.w_440px_max_w_94vw_bg_zinc_900"
                ]
            ),
        ):
            ui.label(ui_text("chat.page_controller.chat_agent_settings")).classes(
                UI_PRESENTATION["open_chat_agent_settings.classes.text_lg"]
            )
            selector = None
            if deep_agent:
                settings = self.sessions.execution_settings(session)
                selector = AgentSelector(
                    lambda: settings.capability_paths(config.capabilities_path)
                )
                selector.build()
                selector.set_value(settings.agent_profile, settings.agent_design)
                ui.label(
                    ui_text("chat.page_controller.applies_to_the_next_response_in_this")
                ).classes(
                    UI_PRESENTATION[
                        "open_chat_agent_settings.classes.text_xs_text_zinc_400"
                    ]
                )
            if profile is not None and capabilities:
                self._build_chat_model_options(profile, session, capabilities)

            with ui.row().classes(
                UI_PRESENTATION["open_chat_agent_settings.classes.w_full_justify_end"]
            ):
                ui.button(
                    ui_text("chat.page_controller.cancel"), on_click=dialog.close
                ).props(UI_PRESENTATION["open_chat_agent_settings.props.flat"])
                if selector is not None:
                    ui.button(
                        ui_text("chat.page_controller.save_chat_agent"),
                        on_click=partial(
                            self._save_chat_agent, session.id, selector, dialog
                        ),
                    )
        dialog.open()

    async def _save_chat_agent(
        self, session_id: str, selector: AgentSelector, dialog: ui.dialog
    ) -> None:
        if active_turns.is_running(session_id):
            ui.notify(
                ui_text(
                    "chat.page_controller.wait_for_the_current_response_before_changing"
                ),
                type="warning",
            )
            return
        saved = await asyncio.get_running_loop().run_in_executor(
            None,
            partial(
                self.sessions.save_chat_agent,
                session_id,
                selector.profile,
                selector.design_snapshot(),
            ),
        )
        with self._client:
            if saved:
                dialog.close()
                ui.notify(
                    ui_text("chat.page_controller.chat_agent_saved"), type="positive"
                )

    def _build_chat_model_options(
        self,
        profile: ActiveProfile,
        session: ChatSession,
        capabilities: dict[str, dict],
    ) -> None:
        features = set(profile.features)
        ui.label(ui_text("system_settings.optional_models"))
        toggles = {}
        for name, label in OPTIONAL_MODELS.items():
            capability = capabilities.get(name, {})
            compatible = feature_matches_mode(capability, profile.mode_id)
            toggle = ui.checkbox(ui_text(label), value=name in features)
            toggle.set_enabled(compatible or name in features)
            if not compatible and capability.get("reason"):
                toggle.tooltip(capability["reason"])
            toggles[name] = toggle

        def review_models() -> None:
            selected = features.difference(toggles) | {
                name for name, toggle in toggles.items() if toggle.value
            }
            self._stash_input()
            ui.navigate.to(
                profile_link(
                    profile.configuration(features=selected),
                    ChatRoutes(self.sessions).path_for(session),
                    "features",
                )
            )

        ui.button(
            ui_text("chat.page_controller.review_optional_models"),
            on_click=review_models,
        ).props(UI_PRESENTATION["open_chat_agent_settings.props.flat"])

    async def edit_message(
        self,
        session_id: str,
        message_id: str,
        text: str,
        attachment_paths: list[str] | None = None,
        attachments: list[StagedAttachment] | None = None,
        image_destinations: dict[str, ImageDestination] | None = None,
    ) -> bool:
        async with active_turns.updating(session_id):
            return await self._edit_message(
                session_id,
                message_id,
                text,
                attachment_paths,
                attachments,
                image_destinations,
            )

    async def split_conversation(self, session_id: str, message_id: str) -> None:
        async with active_turns.updating(session_id):
            try:
                branch = await self.sessions.split_session_async(session_id, message_id)
            except ValueError as error:
                with self._client:
                    ui.notify(str(error), type="warning")
                return
            if branch is None:
                with self._client:
                    ui.notify(ui_text("chat.split.save_failed"), type="negative")
                return
            self.session_switched(branch.id)

    async def _edit_message(
        self,
        session_id: str,
        message_id: str,
        text: str,
        attachment_paths: list[str] | None = None,
        attachments: list[StagedAttachment] | None = None,
        image_destinations: dict[str, ImageDestination] | None = None,
    ) -> bool:
        session = self.sessions.get_session(session_id)
        if session is None:
            return False
        message = self.sessions.find_user_message(session, message_id)
        if message is None:
            return False
        try:
            prepared = await asyncio.get_running_loop().run_in_executor(
                None,
                partial(
                    prepare_message_edit,
                    message,
                    text.strip(),
                    storage=self.sessions.temp_storage(session),
                    use_file_references=True,
                    attachment_paths=attachment_paths,
                    attachments=attachments,
                    image_destinations=image_destinations,
                ),
            )
        except (OSError, ValueError) as error:
            with self._client:
                ui.notify(
                    ui_text(
                        "chat.page_controller.unable_to_prepare_message", error=error
                    ),
                    type="negative",
                )
            return False
        if not prepared.prompt and not prepared.image_urls:
            return False
        replacement = prepared.to_chat_message()
        with self._client:
            if not self._can_send_message(replacement):
                return False
        await active_turns.stop_and_wait(session.id)
        if not self.sessions.owns_session(session):
            return False
        with self._client:
            if not self._retry_response_save(session):
                return False
            revision = self.sessions.revise_message(session, message_id, replacement)
            if revision is None:
                ui.notify(
                    ui_text("chat.page_controller.unable_to_save_edited_message"),
                    type="negative",
                )
                return False
            self._followed_session_id = None
            self._followed_revision = -1
            self._render_queue_ui(session)
            self._start_turn(
                session,
                revision.message,
                title_text=prepared.title_text,
                prior_history=session.message_history()[:-1],
                generate_title=False,
                resume=revision.resume,
            )
        return True

    def _chat_is_ready(self) -> bool:
        if self._core_paused:
            ui.notify(
                ui_text("system_settings.core_is_preparing_the_chat_model"),
                type="warning",
            )
            return False
        return True

    def _can_send(self, attachments: list[StagedAttachment]) -> bool:
        return self._chat_is_ready() and all(
            self._can_send_media(
                vision=bool(attachment.vision_urls),
                image_reference=attachment.uses_image_tool,
                pdf_pages=bool(attachment.pdf_pages),
            )
            for attachment in attachments
        )

    def _can_send_message(self, message: ChatMessage) -> bool:
        return self._chat_is_ready() and self._can_send_media(
            vision=bool(message.image_urls),
            image_reference=bool(message.image_references),
        )

    def _can_send_media(
        self, *, vision: bool, image_reference: bool, pdf_pages: bool = False
    ) -> bool:
        if self._core_profile is None:
            return True
        features = self._core_profile.available_features
        if vision and "vision" not in features:
            ui.notify(
                ui_text(
                    "system_settings.enable_vision_for_pdf_pages"
                    if pdf_pages
                    else "system_settings.enable_vision_in_system_settings_to_send_images_to_the_chat_model"
                ),
                type="warning",
            )
            return False
        if image_reference and "images" not in features:
            ui.notify(
                ui_text(
                    "system_settings.enable_image_generation_in_system_settings_to_use_an_image_reference"
                ),
                type="warning",
            )
            return False
        return True

    def start_send(
        self,
        user_text: str,
        attachments: list[StagedAttachment] | None = None,
    ) -> asyncio.Task[bool]:
        session = self.sessions.get_current_session()
        task = asyncio.create_task(
            self._send_to_session(session, user_text, attachments)
        )
        self._track_task(task)
        return task

    async def send(
        self,
        user_text: str,
        attachments: list[StagedAttachment] | None = None,
    ) -> None:
        await self._send_to_session(
            self.sessions.get_current_session(), user_text, attachments
        )

    async def _send_to_session(
        self,
        session: ChatSession,
        user_text: str,
        attachments: list[StagedAttachment] | None,
    ) -> bool:
        # Acquire before preparing attachments so later submissions cannot overtake us.
        async with active_turns.updating(session.id):
            if not self.sessions.owns_session(session):
                return False
            return await self._prepare_send(session, user_text, attachments)

    async def _prepare_send(
        self,
        session: ChatSession,
        user_text: str,
        attachments: list[StagedAttachment] | None,
    ) -> bool:
        with self._client:
            if not attachments and apply_theme_command(self._client, user_text):
                return True
        loop = asyncio.get_running_loop()
        try:
            prepared_input = await loop.run_in_executor(
                None,
                partial(
                    prepare_user_input,
                    user_text,
                    storage=self.sessions.temp_storage(session),
                    attachments=attachments,
                    use_file_references=True,
                ),
            )
        except (OSError, ValueError) as error:
            if not self._client.is_deleted:
                with self._client:
                    ui.notify(
                        ui_text(
                            "chat.page_controller.unable_to_prepare_attachments",
                            error=error,
                        ),
                        type="negative",
                    )
            return False
        return self._send_prepared(session, prepared_input)

    def _send_prepared(
        self, session: ChatSession, prepared_input: PreparedUserInput
    ) -> bool:
        return self._send_user_message(
            session,
            prepared_input.to_chat_message(),
            title_text=prepared_input.title_text,
        )

    def _send_user_message(
        self,
        session: ChatSession,
        message: ChatMessage,
        *,
        title_text: str,
        from_queue: bool = False,
    ) -> bool:
        if not self.sessions.owns_session(session):
            return False
        with self._client:
            if not self._can_send_message(message) or not self._retry_response_save(
                session
            ):
                return False
            running = active_turns.is_running(session.id)
            if running or (session.has_queued_messages and not from_queue):
                if from_queue:
                    return False
                if not self.sessions.enqueue_message(session, message):
                    ui.notify(
                        ui_text("chat.page_controller.unable_to_save_message"),
                        type="negative",
                    )
                    return False
                self._render_queue_ui(session)
                ui.notify(
                    ui_text("chat.page_controller.message_added_to_queue"),
                    type="info",
                    position="top",
                )
                if not running:
                    self._check_and_dispatch_next_queued(session)
                return True

            prior_history = session.message_history()
            generate_title = not prior_history
            if not self.sessions.add_message(
                session,
                message,
                from_queue=from_queue,
                model=config.default_model or None,
                title=TITLE_GENERATION.fallback(title_text) if generate_title else None,
            ):
                ui.notify(
                    ui_text("chat.page_controller.unable_to_save_message"),
                    type="negative",
                )
                return False
            if from_queue:
                self._render_queue_ui(session)
            self._start_turn(
                session,
                message,
                title_text=title_text,
                prior_history=prior_history,
                generate_title=generate_title,
            )
            return True

    def _start_turn(
        self,
        session: ChatSession,
        message: ChatMessage,
        *,
        title_text: str,
        prior_history: list[ChatMessage],
        generate_title: bool,
        resume: SteeringTurnResume | None = None,
    ) -> None:
        with self._client:
            visible = self._is_session_visible(session)
            if visible:
                self._sync_chat_url(replace=True)
            if self.sidebar:
                if visible:
                    self.sidebar.show_main_selection()
                else:
                    self.sidebar.render_sessions()
            if self.input_bar and visible:
                self.input_bar.set_read_only(False)
                self.input_bar.set_busy(True)
            started_at = time.monotonic()
            if self.chat_view and visible:
                self.chat_view.start_assistant_stream(
                    started_at=started_at, show_main=True
                )

            collector = TurnStreamCollector()
            if resume is not None:
                collector.seed_from_message(
                    resume.preserved_turn,
                    history_start=resume.raw_history_start,
                    image_content=resume.steering_image_content,
                )
                if self.chat_view and visible:
                    self.chat_view.restore_stream_snapshot(collector.snapshot_message())
            self.update_context_usage(session=session, collector=collector)

            image_routes = (
                {
                    **resume.initiating_user.image_tool_routes(),
                    **message.image_tool_routes(),
                }
                if resume is not None
                else message.image_tool_routes()
            )
            turn_user_message_id = (
                resume.initiating_user.id if resume is not None else message.id
            )
            task = asyncio.create_task(
                self._run_turn(
                    session=session,
                    user_text=message.content,
                    image_urls=message.image_urls,
                    image_routes=image_routes,
                    prior_history=prior_history,
                    collector=collector,
                    generate_title=generate_title,
                    title_text=title_text,
                    resume=resume,
                )
            )
            self._active_tasks[session.id] = task
            task.add_done_callback(partial(self._release_active_task, session.id))
            active_turns.start(
                session.id,
                task,
                collector,
                started_at=started_at,
                user_message_id=turn_user_message_id,
            )

    def _release_active_task(self, session_id: str, task: asyncio.Task[None]) -> None:
        if (
            task.done()
            and not task.cancelled()
            and (error := task.exception()) is not None
        ):
            logger.error(
                app_text("chat.page_controller.turn_ended_with_unhandled_error"),
                session_id,
                exc_info=error,
            )
        if self._active_tasks.get(session_id) is task:
            self._active_tasks.pop(session_id, None)

    def _is_session_visible(self, session: ChatSession) -> bool:
        return self.sessions.is_current_session(session.id)

    def _schedule_live_context_update(
        self,
        loop: asyncio.AbstractEventLoop,
        session: ChatSession,
        collector: TurnStreamCollector,
        *,
        force: bool = False,
        accepts_events: Callable[[], bool] | None = None,
    ) -> None:
        if not self._is_session_visible(session):
            return
        self._context_updates.schedule(
            loop,
            partial(self._update_live_context_in_client, session, collector),
            force=force,
            accepts_events=accepts_events,
        )

    def _update_live_context_in_client(
        self,
        session: ChatSession,
        collector: TurnStreamCollector,
    ) -> None:
        if self._client.is_deleted:
            return
        with self._client:
            self.update_context_usage(session=session, collector=collector)

    async def _run_turn(
        self,
        *,
        session: ChatSession,
        user_text: str,
        prior_history: list[ChatMessage],
        collector: TurnStreamCollector,
        generate_title: bool,
        title_text: str | None = None,
        image_urls: list[str] | None = None,
        image_routes: dict[str, bool] | None = None,
        resume: SteeringTurnResume | None = None,
    ) -> None:
        with self._client:
            loop = asyncio.get_running_loop()
            turn_task = asyncio.current_task()
            cancelled = False

            def accepts_events() -> bool:
                return turn_task is not None and not (
                    turn_task.done() or turn_task.cancelling() or cancelled
                )

            def accepts_pending_events() -> bool:
                # Normal completion can precede queued UI callbacks. Cancellation
                # or a replacement turn must still reject those callbacks.
                return (
                    turn_task is not None
                    and not turn_task.cancelling()
                    and not cancelled
                    and (
                        not active_turns.is_running(session.id)
                        or active_turns.is_task(session.id, turn_task)
                    )
                )

            def on_sub_agent(event: SubAgentEvent) -> None:
                if accepts_pending_events():
                    self._on_sub_agent(session, event)

            def show_stream_update(action: Callable[[ChatViewComponent], None]) -> None:
                if not self._client.is_deleted:

                    def update() -> None:
                        if accepts_pending_events():
                            self._update_stream_view(session.id, action)

                    loop.call_soon_threadsafe(update)

            def mark_stream_changed() -> None:
                active_turns.mark_changed(session.id, collector)

            def on_timing(timing: InferenceTiming | None) -> None:
                if turn_task is not None and accepts_events():
                    if collector.observe_inference_timing(timing):
                        mark_stream_changed()
                    loop.call_soon_threadsafe(
                        active_turns.set_timing, session.id, turn_task, timing
                    )

            def on_token(token: str, skill_path: str = "/", depth: int = 0) -> None:
                if not accepts_events():
                    return
                block = collector.append_token(token, skill_path, depth)
                snapshot = block.token_snapshot(token)
                mark_stream_changed()
                show_stream_update(
                    lambda view: view.stream_token(token, block=snapshot)
                )
                self._schedule_live_context_update(
                    loop, session, collector, accepts_events=accepts_pending_events
                )

            def on_reasoning(token: str, skill_path: str = "/", depth: int = 0) -> None:
                if not accepts_events():
                    return
                block = collector.append_reasoning(
                    token, skill_path=skill_path, depth=depth
                ).model_copy()
                mark_stream_changed()
                show_stream_update(
                    lambda view: view.stream_reasoning(
                        token,
                        skill_path=skill_path,
                        depth=depth,
                        generation_index=block.generation_index,
                        recorded=block,
                    )
                )
                self._schedule_live_context_update(
                    loop, session, collector, accepts_events=accepts_pending_events
                )

            def on_tool(event: ToolEvent) -> None:
                if not accepts_events():
                    return
                started = collector.append_tool(event)
                if turn_task is not None and started:
                    loop.call_soon_threadsafe(
                        active_turns.clear_tool_timing, session.id, turn_task
                    )
                mark_stream_changed()
                snapshot = event.model_copy(deep=True)
                show_stream_update(lambda view: view.add_tool_event(snapshot))
                self._schedule_live_context_update(
                    loop,
                    session,
                    collector,
                    force=True,
                    accepts_events=accepts_pending_events,
                )

            def on_skill(node: SkillNode, action: str) -> None:
                if not accepts_events():
                    return
                collector.append_skill(node, action)
                mark_stream_changed()
                populate_skill_closure_tokens(session, collector=collector)
                snapshot = collector.skill_snapshot(
                    node.path, node.opening_tool_call_id
                )
                if snapshot is None:
                    snapshot = node.model_copy(deep=True)
                show_stream_update(
                    lambda view: view.handle_live_skill_event(snapshot, action)
                )
                self._schedule_live_context_update(
                    loop,
                    session,
                    collector,
                    force=True,
                    accepts_events=accepts_pending_events,
                )

            def on_raw_history(
                raw_history: list[dict[str, object]],
                skill_tree: list[dict[str, object]],
            ) -> None:
                if not accepts_events():
                    return
                collector.set_raw_history(raw_history, skill_tree)
                publish_stream_history()
                populate_skill_closure_tokens(session, collector=collector)
                self._schedule_live_context_update(
                    loop,
                    session,
                    collector,
                    force=True,
                    accepts_events=accepts_pending_events,
                )

            def on_model_context(context) -> None:
                if accepts_events():
                    collector.set_model_context(context)

            def on_compaction_progress(event) -> None:
                if not accepts_events():
                    return
                collector.set_compaction_progress(event)
                mark_stream_changed()
                snapshot = collector.compaction_snapshot()
                show_stream_update(
                    lambda view: view.update_compaction_progress(snapshot)
                )

            def on_steering_added() -> None:
                if not accepts_events():
                    return
                collector.finish_stream_block()
                publish_stream_history()

            def publish_stream_history() -> None:
                mark_stream_changed()
                snapshot = collector.snapshot_message()
                show_stream_update(lambda view: view.update_stream_history(snapshot))
                if snapshot.steering_messages:
                    loop.call_soon_threadsafe(
                        self._checkpoint_steered_turn, session, collector
                    )

            def on_context(context: ProviderContextUsage) -> None:
                if not accepts_events():
                    return
                collector.set_provider_context(context)
                mark_stream_changed()
                for snapshot in collector.skill_snapshots():
                    show_stream_update(
                        lambda view, snapshot=snapshot: view.handle_live_skill_event(
                            snapshot, "updated"
                        )
                    )
                self._schedule_live_context_update(
                    loop,
                    session,
                    collector,
                    force=True,
                    accepts_events=accepts_pending_events,
                )

            def on_request_manual_approval(command: str) -> bool:
                decision: Future[bool] = Future()
                loop.call_soon_threadsafe(
                    self._show_manual_approval,
                    command,
                    session,
                    decision,
                    accepts_events,
                )
                return decision.result()

            def on_command_approved(
                command: str, raw_history: list[dict[str, str]]
            ) -> None:
                def record() -> None:
                    if accepts_pending_events():
                        self._record_command_approval(session, command, raw_history)

                if accepts_events():
                    loop.call_soon_threadsafe(record)

            started_at = time.time()
            message_error = None
            try:
                response_text = await run_agent_turn(
                    user_prompt=user_text,
                    image_urls=image_urls,
                    image_routes=image_routes,
                    model=config.default_model,
                    on_token=on_token,
                    on_reasoning=on_reasoning,
                    on_tool_event=on_tool,
                    agent_mode=session.agent_mode,
                    on_skill_event=on_skill,
                    on_raw_history=on_raw_history,
                    on_model_context=on_model_context,
                    on_compaction_progress=on_compaction_progress,
                    history=prior_history,
                    agent_context_id=session.id,
                    output_archive_scope=session.output_archive_scope,
                    on_sub_agent_event=lambda event: loop.call_soon_threadsafe(
                        on_sub_agent, event
                    ),
                    sub_agent_history=list(session.sub_agent_conversations),
                    settings=self.sessions.execution_settings(session),
                    on_context=on_context,
                    on_timing=on_timing,
                    on_request_manual_approval=on_request_manual_approval,
                    get_tool_approval_mode=lambda: session.settings.tool_approval_mode,
                    on_command_approved=on_command_approved,
                    steering=collector.steering,
                    on_steering_added=on_steering_added,
                    history_excludes_current=True,
                    resume=resume,
                )
            except asyncio.CancelledError:
                logger.info(
                    app_text("chat.page_controller.agent_execution_cancelled_by_user")
                )
                cancelled = True
                self.sessions.interrupt_sub_agents(session)
                response_text = ui_text("chat.page_controller.stopped_response_marker")
                message_error = "cancelled"
            except Exception as error:  # noqa: BLE001 - UI execution boundary
                self.sessions.interrupt_sub_agents(session)
                logger.exception(
                    app_text("chat.page_controller.agent_execution_failed")
                )
                response_text = build_execution_error_message(
                    error,
                    base_url=config.base_url,
                    model=config.default_model,
                )
                message_error = str(error)
                if not self._client.is_deleted:
                    ui.notify(
                        ui_text(
                            "chat.page_controller.error_during_execution", error=error
                        ),
                        type="negative",
                        position="top",
                    )
            finally:
                self._cancel_pending_approval(
                    session_id=session.id, interrupt_turn=cancelled
                )

            assistant_message = collector.build_message(
                role="assistant",
                response=response_text if message_error is None else "",
                fallback_content=response_text if message_error is not None else "",
                error=message_error,
            )
            assistant_message.duration_seconds = time.time() - started_at

            saved = False
            try:
                saved = self.sessions.save_turn_response(session, assistant_message)
                if saved:
                    if not self._client.is_deleted:
                        self._finalize_turn(session)
                    if generate_title and not cancelled:
                        self._track_task(
                            asyncio.create_task(
                                self._update_title(session, title_text or user_text)
                            )
                        )
                elif (
                    self.sessions.owns_session(session) and not self._client.is_deleted
                ):
                    self._finalize_turn(session)
                    self._render_queue_ui(session)
                    self._notify_response_save_failed()
            finally:
                if turn_task is not None:
                    self._release_active_task(session.id, turn_task)
                    active_turns.finish(
                        session.id,
                        turn_task,
                        handoff_queue=(
                            saved
                            and not cancelled
                            and self._client.is_deleted
                            and session.has_queued_messages
                            and self.sessions.owns_session(session)
                        ),
                    )
            if (
                saved
                and not cancelled
                and not self._client.is_deleted
                and self.sessions.owns_session(session)
            ):
                self._check_and_dispatch_next_queued(session)

    def _on_sub_agent(self, session: ChatSession, event: SubAgentEvent) -> None:
        if (
            not self.sessions.record_sub_agent_event(session, event)
            or self._client.is_deleted
        ):
            return
        with self._client:
            if (
                self.sidebar
                and self._is_session_visible(session)
                and event.changes_status
            ):
                self.sidebar.render_sessions()
            if self.chat_view:
                self.chat_view.update_sub_agent(session, event)
            if event.action != "timing" and self._is_session_visible(session):
                force = event.changes_status or event.action in {
                    "tool",
                    "skill",
                    "history",
                }
                self._context_updates.schedule(
                    asyncio.get_running_loop(),
                    lambda: self.update_context_usage(session=session),
                    force=force,
                )

    def _update_stream_view(
        self, session_id: str, action: Callable[[ChatViewComponent], None]
    ) -> None:
        if self._client.is_deleted:
            return
        with self._client:
            if self.chat_view and self.chat_view.is_streaming_session(session_id):
                action(self.chat_view)

    def _finalize_turn(self, session: ChatSession) -> None:
        if self.chat_view:
            self.chat_view.finalize_session_stream(session.id)
        if self.sidebar:
            self.sidebar.render_sessions()
        if self.input_bar and self._is_session_visible(session):
            self.input_bar.set_busy(False)
        self.update_context_usage(session=session, include_live=False)
        if self._is_session_visible(session):
            self._observe_history(session)

    async def _update_title(self, session: ChatSession, user_text: str) -> None:
        with self._client:
            try:
                title = await generate_chat_title(
                    user_prompt=user_text,
                    model=config.default_model,
                )
                if self.sessions.update_title(session, title):
                    if (
                        self._is_session_visible(session)
                        and not self._client.is_deleted
                    ):
                        self._sync_chat_url(replace=True)
                    if self.sidebar and not self._client.is_deleted:
                        self.sidebar.render_sessions()
            except Exception as error:  # noqa: BLE001 - optional background task
                logger.debug(
                    app_text(
                        "chat.page_controller.structured_title_generation_skipped_or_failed_s"
                    ),
                    error,
                )

    def _show_manual_approval(
        self,
        command: str,
        session: ChatSession,
        decision: Future[bool],
        accepts_events: Callable[[], bool],
    ) -> None:
        if not accepts_events():
            decision.set_exception(asyncio.CancelledError())
            return
        if session.settings.tool_approval_mode != TOOL_APPROVAL_MANUAL:
            decision.set_exception(ApprovalModeChanged())
            return
        if (
            self._client.is_deleted
            or self.input_bar is None
            or not self._is_session_visible(session)
        ):
            decision.set_result(False)
            return
        self._cancel_pending_approval()
        self._pending_approval = decision
        self._pending_approval_session_id = session.id
        with self._client:
            self.input_bar.show_approval_prompt(
                command,
                on_accept=partial(self._finish_manual_approval, decision, True),
                on_decline=partial(self._finish_manual_approval, decision, False),
            )

    def _finish_manual_approval(self, decision: Future[bool], approved: bool) -> None:
        if not decision.done():
            decision.set_result(approved)
        if self._pending_approval is decision:
            self._pending_approval = None
            self._pending_approval_session_id = None
            if not self._client.is_deleted and self.input_bar:
                with self._client:
                    self.input_bar.hide_approval_prompt()

    def _sync_pending_approval(self) -> None:
        if self._pending_approval is None:
            return
        session = self.sessions.get_session(self._pending_approval_session_id or "")
        if (
            session is not None
            and session.settings.tool_approval_mode != TOOL_APPROVAL_MANUAL
        ):
            if not self._pending_approval.done():
                self._pending_approval.set_exception(ApprovalModeChanged())
            self._finish_manual_approval(self._pending_approval, False)

    def _cancel_pending_approval(
        self, *, session_id: str | None = None, interrupt_turn: bool = False
    ) -> None:
        if session_id is not None and self._pending_approval_session_id != session_id:
            return
        if self._pending_approval is not None:
            if interrupt_turn and not self._pending_approval.done():
                self._pending_approval.set_exception(asyncio.CancelledError())
            self._finish_manual_approval(self._pending_approval, False)

    def _record_command_approval(
        self, session: ChatSession, command: str, raw_history: list[dict[str, str]]
    ) -> None:
        self.sessions.record_command_approval(session, command, raw_history)

    def stop(self) -> None:
        with self._client:
            session = self.sessions.get_current_session()
            stopped = active_turns.stop(session.id)
            self._cancel_pending_approval(session_id=session.id, interrupt_turn=stopped)
            if self.input_bar:
                self.input_bar.hide_approval_prompt()
            if stopped:
                if self.input_bar:
                    self.input_bar.set_busy(False)
                self._render_queue_ui()
                self.update_context_usage()
                ui.notify(
                    ui_text("chat.page_controller.generation_stopped"), type="warning"
                )
            elif self.chat_view and self.chat_view.is_streaming_session(session.id):
                self.chat_view.finalize_session_stream(session.id)
                if self.input_bar:
                    self.input_bar.set_busy(False)

    def _render_queue_ui(self, session: ChatSession | None = None) -> None:
        active_session = session or self.sessions.get_current_session()
        if self.input_bar and self._is_session_visible(active_session):
            self.input_bar.sync_queue(
                self.sessions.queue(active_session),
                can_steer=active_turns.can_steer(active_session.id),
                pending_response=active_turns.pending_response(active_session.id)
                is not None,
            )

    def steer_queued_message(self, message_id: str) -> None:
        with self._client:
            session = self.sessions.get_current_session()
            message = self.sessions.queued_message(session, message_id)
            if message is None:
                return
            if not self._can_send_message(message.to_chat_message()):
                return
            if not active_turns.steer(session.id, message):
                self._render_queue_ui(session)
                ui.notify(
                    ui_text(
                        "chat.page_controller.steering_requires_an_active_agent_turn"
                    ),
                    type="warning",
                )
                return
            self._checkpoint_steered_turn(session)
            self._render_queue_ui(session)
            self._sync_active_turn()

    def _checkpoint_steered_turn(
        self, session: ChatSession, collector: TurnStreamCollector | None = None
    ) -> None:
        checkpoint = active_turns.steered_checkpoint(session.id, collector)
        if checkpoint is None:
            return
        self._track_task(
            asyncio.create_task(self._save_steered_turn(session, checkpoint))
        )

    async def _save_steered_turn(
        self, session: ChatSession, checkpoint: SteeredTurnCheckpoint
    ) -> None:
        saved = await asyncio.get_running_loop().run_in_executor(
            None, self.sessions.save_steered_turn_checkpoint, session, checkpoint
        )
        if not saved and not self._client.is_deleted:
            with self._client:
                ui.notify(
                    ui_text("chat.page_controller.unable_to_save_steered_turn"),
                    type="warning",
                )

    def _notify_response_save_failed(self) -> None:
        ui.notify(
            ui_text("chat.page_controller.unable_to_save_response"),
            type="negative",
        )

    def _retry_response_save(self, session: ChatSession) -> bool:
        saved = self.sessions.retry_turn_response(session)
        if saved is None:
            return True
        if not saved:
            if not self._client.is_deleted:
                self._notify_response_save_failed()
            return False
        if not self._client.is_deleted:
            self._finalize_turn(session)
            self._render_queue_ui(session)
        return True

    def _check_and_dispatch_next_queued(self, session: ChatSession) -> None:
        if active_turns.is_running(session.id) or not self._retry_response_save(
            session
        ):
            return
        next_msg = session.next_queued_message()
        if next_msg is not None:
            self._send_user_message(
                session,
                next_msg.dispatch_message(),
                title_text=next_msg.visible_text,
                from_queue=True,
            )

    def edit_queued_message(self, message_id: str) -> None:
        with self._client:
            session = self.sessions.get_current_session()
            queued = self.sessions.queued_message(session, message_id)
            if queued is None or self.input_bar is None:
                return
            paths = retained_attachment_paths(queued.to_chat_message())
            if paths:
                self._track_task(
                    asyncio.create_task(
                        self._restore_queued_attachments(session, queued, paths)
                    )
                )
            else:
                self._finish_queued_edit(session, queued, [])

    async def _restore_queued_attachments(
        self, session: ChatSession, queued: QueuedMessage, paths: list[str]
    ) -> None:
        try:
            attachments = await asyncio.get_running_loop().run_in_executor(
                None,
                partial(
                    restore_staged_attachments,
                    queued.to_chat_message(),
                    paths,
                    storage=self.sessions.temp_storage(session),
                ),
            )
        except (OSError, ValueError) as error:
            if not self._client.is_deleted:
                with self._client:
                    ui.notify(
                        ui_text(
                            "chat.page_controller.unable_to_prepare_attachments",
                            error=error,
                        ),
                        type="negative",
                    )
            return
        if self._client.is_deleted or not self.sessions.owns_session(session):
            return
        with self._client:
            self._finish_queued_edit(session, queued, attachments)

    def _finish_queued_edit(
        self,
        session: ChatSession,
        queued: QueuedMessage,
        attachments: list[StagedAttachment],
    ) -> None:
        if (
            self.input_bar is None
            or self.sessions.queued_message(session, queued.id) is None
        ):
            return
        if self.sessions.take_queued_message(session, queued.id) is None:
            ui.notify(
                ui_text("chat.page_controller.unable_to_save_message"), type="negative"
            )
            return
        self._render_queue_ui(session)
        self.input_bar.restore_queued_draft(
            session.id, queued.visible_text, attachments
        )
        ui.notify(
            ui_text("chat.page_controller.message_returned_to_chat_for_editing"),
            type="info",
        )

    def delete_queued_message(self, message_id: str) -> None:
        with self._client:
            session = self.sessions.get_current_session()
            if self.sessions.queued_message(session, message_id) is None:
                return
            removed = self.sessions.take_queued_message(session, message_id)
            if removed:
                self._render_queue_ui(session)
                ui.notify(
                    ui_text("chat.page_controller.message_removed_from_queue"),
                    type="info",
                )
            else:
                ui.notify(
                    ui_text("chat.page_controller.unable_to_save_message"),
                    type="negative",
                )

    def reorder_queued_message(
        self, source_id: str, target_id: str, position: str = "before"
    ) -> None:
        with self._client:
            session = self.sessions.get_current_session()
            saved = self.sessions.reorder_queued_message(
                session, source_id, target_id, position
            )
            if saved:
                self._render_queue_ui(session)
            elif saved is False:
                ui.notify(
                    ui_text("chat.page_controller.unable_to_save_message"),
                    type="negative",
                )

    def resume_queue(self) -> None:
        with self._client:
            session = self.sessions.get_current_session()
            if active_turns.is_updating(session.id):
                self._track_task(
                    asyncio.create_task(self._resume_queue_after_update(session))
                )
            else:
                self._check_and_dispatch_next_queued(session)

    async def _resume_queue_after_update(self, session: ChatSession) -> None:
        async with active_turns.updating(session.id):
            if self.sessions.owns_session(session):
                with self._client:
                    self._check_and_dispatch_next_queued(session)

    def _handle_queue_reorder_event(self, e: object) -> None:
        with self._client:
            args = getattr(e, "args", {}) if hasattr(e, "args") else {}
            if isinstance(args, dict):
                src_id = str(args.get("source_id", ""))
                target_id = str(args.get("target_id", ""))
                pos = str(args.get("position", "before"))
                if src_id and target_id:
                    self.reorder_queued_message(src_id, target_id, pos)
