from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

from exmekh_agent.config import config
from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.config.paths import APPLICATION_ROOT
from exmekh_agent.config.storage import DEFAULTS as STORAGE_DEFAULTS
from exmekh_agent.exmekh_bridge.history.steering_rewind import (
    SteeringTurnResume,
    build_steering_turn_rewind,
)
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ChatSession,
    ChatSettings,
    Project,
    ProjectSettings,
    QueuedMessage,
)
from exmekh_agent.exmekh_bridge.models.sessions import SteeredTurnCheckpoint
from exmekh_agent.state.active_turns import active_turns
from exmekh_agent.state.agent_design import AgentDesign, AgentProfile
from exmekh_agent.state.chat_store import ChatStore
from exmekh_agent.state.input_drafts import AttachmentSource, InputDraftStore
from exmekh_agent.state.json_store import JsonRecordStore
from exmekh_agent.state.sub_agent_conversations import apply_sub_agent_event
from exmekh_agent.state.temp_storage import TempStorage

if TYPE_CHECKING:
    from exmekh_agent.exmekh_bridge.agents.sub_agents import SubAgentEvent
    from exmekh_agent.exmekh_bridge.history.pasted_input import StagedAttachment

logger = logging.getLogger(__name__)
CODE_WORK_ROOT = APPLICATION_ROOT


@dataclass(frozen=True, slots=True)
class MessageRevision:
    message: ChatMessage
    resume: SteeringTurnResume | None


class SessionManager:
    def __init__(self, storage_dir: Path | None = None) -> None:
        self._default_view: SessionManager | None = None
        self._initialize_storage(
            storage_dir or config.data_dir / STORAGE_DEFAULTS["chats_directory"]
        )

    def for_view(self, session_id: str | None = None) -> SessionManager:
        """Share records and persistence, retaining selection in the caller's page."""
        view = copy(self)
        view._default_view = self._default_view or self
        if session_id is not None:
            view.switch_session(session_id)
        return view

    def _initialize_storage(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.projects_dir = (
            self.storage_dir.parent / STORAGE_DEFAULTS["projects_directory"]
        )
        self._session_store = ChatStore(self.storage_dir)
        self._project_store = JsonRecordStore(self.projects_dir, Project)
        self._input_drafts = InputDraftStore(
            self.storage_dir.parent / STORAGE_DEFAULTS["drafts_directory"]
        )
        self._split_lock = asyncio.Lock()
        self._project_settings_lock = RLock()
        self._project_creation_lock = RLock()
        self._session_lock = RLock()
        self.projects: dict[str, Project] = {}
        self.sessions: dict[str, ChatSession] = {}
        self.current_session_id: str | None = None
        self.load_all()

        if not self.sessions:
            self.create_session()

    @contextmanager
    def using_storage(self, storage_dir: Path) -> Iterator[None]:
        """Use alternate persistence while retaining the previously loaded state."""
        previous = (
            self.storage_dir,
            self.projects_dir,
            self._session_store,
            self._project_store,
            self._input_drafts,
            self._split_lock,
            self._project_settings_lock,
            self._project_creation_lock,
            self._session_lock,
            self.projects,
            self.sessions,
            self.current_session_id,
        )
        try:
            self._initialize_storage(storage_dir)
            yield
        finally:
            (
                self.storage_dir,
                self.projects_dir,
                self._session_store,
                self._project_store,
                self._input_drafts,
                self._split_lock,
                self._project_settings_lock,
                self._project_creation_lock,
                self._session_lock,
                self.projects,
                self.sessions,
                self.current_session_id,
            ) = previous

    def create_project(
        self, work_root: Path | str, settings: ProjectSettings | None = None
    ) -> Project:
        root = (
            None
            if work_root is None
            or (isinstance(work_root, str) and not work_root.strip())
            else Path(work_root).expanduser().resolve()
        )
        if root is None or not root.is_dir():
            raise ValueError(
                app_text(
                    "errors_state.session_manager.select_an_existing_project_folder"
                )
            )
        with self._project_creation_lock:
            if any(
                Path(project.work_root) == root for project in self.projects.values()
            ):
                raise ValueError(
                    app_text(
                        "errors_state.session_manager.a_project_already_uses_this_folder"
                    )
                )
            project = Project(
                work_root=str(root),
                settings=(settings or ProjectSettings()).model_copy(deep=True),
            )
            self.save_project(project)
            self.projects[project.id] = project
            return project

    def get_project(self, project_id: str | None) -> Project | None:
        return self.projects.get(project_id) if project_id else None

    def list_projects(self) -> list[Project]:
        return sorted(
            self.projects.values(), key=lambda project: project.created_at, reverse=True
        )

    def save_project(self, project: Project) -> None:
        self._project_store.save(project.id, project)

    def save_project_settings(self, project_id: str, settings: ProjectSettings) -> bool:
        """Commit project preferences and publish them in the same order."""
        with self._project_settings_lock:
            project = self.get_project(project_id)
            if project is None:
                return False
            updated = project.model_copy(
                update={"settings": settings.model_copy(deep=True)}
            )
            if not self._project_store.save_existing(project.id, updated):
                return False
            with self._session_lock:
                if self.get_project(project_id) is not project:
                    return False
                self._apply_project_settings(project, updated.settings)
            return True

    async def save_project_settings_async(
        self, project_id: str, settings: ProjectSettings
    ) -> bool:
        """Complete a committed save even if the page awaiting it disconnects."""
        saving = asyncio.get_running_loop().run_in_executor(
            None, self.save_project_settings, project_id, settings.model_copy(deep=True)
        )
        try:
            return await asyncio.shield(saving)
        except asyncio.CancelledError:
            saving.add_done_callback(self._report_project_save_failure)
            raise

    @staticmethod
    def _report_project_save_failure(saving: asyncio.Future[bool]) -> None:
        if not saving.cancelled() and (error := saving.exception()) is not None:
            logger.error(
                app_text(
                    "errors_state.session_manager.could_not_save_project_preferences"
                ),
                exc_info=error,
            )

    def _apply_project_settings(
        self, project: Project, settings: ProjectSettings
    ) -> None:
        project.settings = settings
        for session in self.list_sessions(project.id):
            session.settings = self.execution_settings(session)

    def save_chat_agent(
        self, session_id: str, profile: AgentProfile, design: AgentDesign | None = None
    ) -> bool:
        with self._session_lock:
            session = self.get_session(session_id)
            if session is None:
                return False
            settings = session.settings.with_agent_override(profile, design)
            return self._save_chat_settings(session, settings)

    def execution_settings(self, session: ChatSession) -> ChatSettings:
        """Return an independent execution snapshot without mutating the conversation."""
        project = self.get_project(session.project_id)
        if project:
            return session.settings.with_project(project)
        return session.settings.model_copy(
            deep=True, update={"work_root": str(CODE_WORK_ROOT)}
        )

    def temp_storage(self, session: ChatSession) -> TempStorage:
        """Use the same staging scope for uploads, input processing, previews, and cleanup."""
        return self.temporary_storage(session.project_id)

    def temporary_storage(self, project_id: str | None) -> TempStorage:
        project = self.get_project(project_id)
        if project_id is not None and project is None:
            raise ValueError(
                app_text("errors_state.session_manager.project_was_not_found")
            )
        return TempStorage(
            project.work_root if project else CODE_WORK_ROOT,
            self._temp_dirname(project_id),
        )

    def track_draft_attachments(self, source: AttachmentSource) -> Callable[[], None]:
        return self._input_drafts.track_attachments(source)

    def draft_attachment_paths(self, session_ids: set[str]) -> set[str]:
        return self._input_drafts.attachment_paths(session_ids)

    def set_tool_approval_mode(self, session_id: str, mode: str) -> bool:
        with self._session_lock:
            session = self.get_session(session_id)
            if session is None:
                return False
            settings = session.settings.model_copy(deep=True)
            settings.set_tool_approval_mode(mode)
            return self._save_chat_settings(session, settings)

    def _save_chat_settings(self, session: ChatSession, settings: ChatSettings) -> bool:
        """Publish a chat configuration only after persisting an independent snapshot."""
        updated = session.model_copy(update={"settings": settings})
        if not self.save_session(updated):
            return False
        session.settings = settings
        session.updated_at = updated.updated_at
        return True

    @staticmethod
    def temp_dirname(session: ChatSession) -> str:
        return SessionManager._temp_dirname(session.project_id)

    @staticmethod
    def _temp_dirname(project_id: str | None) -> str:
        root = STORAGE_DEFAULTS["temp_directory"]
        return f"{root}/projects/{project_id}" if project_id else f"{root}/quickchats"

    def create_session(
        self,
        title: str = app_text("state.session_manager.new_conversation"),
        project_id: str | None = None,
    ) -> ChatSession:
        with self._session_lock:
            project = self.get_project(project_id)
            if project_id is not None and project is None:
                raise ValueError(
                    app_text("errors_state.session_manager.project_was_not_found")
                )
            session = ChatSession(
                title=title,
                project_id=project_id,
                model=config.default_model,
                agent_mode="deep_agent" if project else "quick_chat",
                settings=ChatSettings(
                    **project.settings.model_dump(), work_root=project.work_root
                )
                if project
                else ChatSettings(work_root=str(CODE_WORK_ROOT)),
            )
            if not self.save_session(session):
                raise OSError(
                    app_text(
                        "errors_state.session_manager.unable_to_create_conversation"
                    )
                )
            self.sessions[session.id] = session
            self.switch_session(session.id)
            return session

    def get_or_create_empty_session(self, project_id: str | None = None) -> ChatSession:
        """Select the most recent idle, empty chat, or create one if none exists."""
        for session in self.list_sessions_sorted():
            if (
                session.project_id == project_id
                and session.is_empty
                and not active_turns.is_running(session.id)
            ):
                self.switch_session(session.id)
                return session
        return self.create_session(project_id=project_id)

    def get_current_session(self) -> ChatSession:
        if not self.current_session_id or self.current_session_id not in self.sessions:
            self._select_fallback()
        return self.sessions[self.current_session_id]

    def read_conversation_record(self, session_id: str) -> str:
        return self._session_store.read_saved(session_id)

    def get_session(self, session_id: str) -> ChatSession | None:
        return self.sessions.get(session_id)

    def _prepare_split(self, session: ChatSession, message_id: str) -> ChatSession:
        origin = session.split_origin_id or session.id
        number = 1 + max(
            (
                item.split_number
                for item in self.sessions.values()
                if item.split_origin_id == origin
            ),
            default=0,
        )
        return session.split_after(message_id, number)

    async def split_session_async(
        self, session_id: str, message_id: str
    ) -> ChatSession | None:
        """Snapshot on the caller loop and serialize split publication across views."""
        async with self._split_lock:
            session = self.get_session(session_id)
            if session is None:
                return None
            branch = self._prepare_split(session, message_id)
            loop = asyncio.get_running_loop()
            saving = loop.run_in_executor(None, self.save_session, branch)
            try:
                saved = await asyncio.shield(saving)
            except asyncio.CancelledError:
                # Cancellation cannot stop the disk write. Keep the split lock
                # until it finishes, then remove any unpublished record.
                if await saving:
                    await loop.run_in_executor(
                        None, self._session_store.delete, branch.id
                    )
                raise
            if not saved:
                return None
            if not self.owns_session(session):
                await asyncio.get_running_loop().run_in_executor(
                    None, self._session_store.delete, branch.id
                )
                return None
            self.sessions[branch.id] = branch
            return branch

    def snapshot_current_session(self) -> ChatSession:
        """Capture persisted messages and the current unfinished response."""
        session = self.get_current_session().model_copy(deep=True)
        turn = active_turns.snapshot(session.id, after_revision=-1)
        pending = active_turns.pending_response(session.id)
        if pending is not None:
            session.add_message(pending.model_copy(deep=True))
        elif turn is not None and turn.message is not None:
            session.add_message(turn.message)
        return session

    def owns_session(self, session: ChatSession) -> bool:
        """Check that a callback still refers to the managed session instance."""
        return self.get_session(session.id) is session

    def is_current_session(self, session_id: str) -> bool:
        return self.current_session_id == session_id

    def add_message(
        self,
        session: ChatSession,
        message: ChatMessage,
        *,
        from_queue: bool = False,
        model: str | None = None,
        title: str | None = None,
    ) -> bool:
        """Commit a message and its conversation metadata together."""
        with self._session_lock:
            if not self.owns_session(session):
                return False
            updated = session.with_message(message)
            if model is not None:
                updated.model = model
            if title is not None:
                updated.title = title
            if from_queue and self.queued_message(session, message.id) is None:
                return False
            delivered = {guidance.id for guidance in message.steering_messages}
            if message.role == "assistant":
                updated.steered_turn_checkpoint = None
            if from_queue:
                delivered.add(message.id)
            if delivered:
                updated.queued_messages = [
                    queued
                    for queued in session.queued_messages
                    if queued.id not in delivered
                ]
            if not self.save_session(updated):
                return False
            session.add_message(message)
            session.model = updated.model
            session.title = updated.title
            session.steered_turn_checkpoint = updated.steered_turn_checkpoint
            if delivered:
                session.queued_messages = updated.queued_messages
            session.updated_at = updated.updated_at
            return True

    def save_turn_response(self, session: ChatSession, message: ChatMessage) -> bool:
        """Keep a failed response available for retry while its chat exists."""
        with self._session_lock:
            if self.add_message(session, message):
                return True
            if self.owns_session(session):
                active_turns.retain_response(session.id, message)
            return False

    def save_steered_turn_checkpoint(
        self, session: ChatSession, checkpoint: SteeredTurnCheckpoint
    ) -> bool:
        """Keep the newest uncommitted steering snapshot beside its actual input."""
        with self._session_lock:
            if not self.owns_session(session):
                return True
            updated = session.with_steered_turn_checkpoint(checkpoint)
            if updated is None:
                return True
            if not self.save_session(updated):
                return False
            session.steered_turn_checkpoint = checkpoint
            session.updated_at = updated.updated_at
            return True

    def _recover_steered_turn(self, session: ChatSession) -> bool | None:
        if active_turns.is_running(session.id):
            return None
        response = session.interrupted_steered_response()
        if response is None:
            return None
        checkpoint = session.steered_turn_checkpoint
        assert checkpoint is not None
        recovered = self.add_message(session, response)
        if recovered:
            logger.info(
                app_text("errors_state.session_manager.recovered_steered_turn"),
                session.id,
                checkpoint.revision,
            )
        return recovered

    def retry_turn_response(self, session: ChatSession) -> bool | None:
        """Return None if the conversation has no response awaiting a save."""
        with self._session_lock:
            pending = active_turns.pending_response(session.id)
            if pending is None:
                return self._recover_steered_turn(session)
            if not self.add_message(session, pending):
                return False
            active_turns.discard_pending_response(session.id)
            return True

    def queue(self, session: ChatSession) -> list[QueuedMessage]:
        """List messages that remain available to send, edit or remove."""
        reserved = active_turns.reserved_queue_ids(session.id)
        return [
            message for message in session.queued_messages if message.id not in reserved
        ]

    def queued_message(
        self, session: ChatSession, message_id: str
    ) -> QueuedMessage | None:
        if message_id in active_turns.reserved_queue_ids(session.id):
            return None
        return session.find_queued_message(message_id)

    def enqueue_message(self, session: ChatSession, message: ChatMessage) -> bool:
        with self._session_lock:
            if not self.owns_session(session):
                return False
            queued = QueuedMessage.from_user_message(message)
            updated = session.queue_snapshot()
            updated.enqueue_message(queued)
            if not self.save_session(updated):
                return False
            session.enqueue_message(queued)
            session.updated_at = updated.updated_at
            return True

    def take_queued_message(
        self, session: ChatSession, message_id: str
    ) -> QueuedMessage | None:
        with self._session_lock:
            if (
                not self.owns_session(session)
                or self.queued_message(session, message_id) is None
            ):
                return None
            updated = session.queue_snapshot()
            removed = updated.remove_queued_message(message_id)
            if removed is None or not self.save_session(updated):
                return None
            session.remove_queued_message(message_id)
            session.updated_at = updated.updated_at
            return removed

    def reorder_queued_message(
        self, session: ChatSession, source_id: str, target_id: str, position: str
    ) -> bool | None:
        with self._session_lock:
            if not self.owns_session(session):
                return None
            reserved = active_turns.reserved_queue_ids(session.id)
            if source_id in reserved or target_id in reserved:
                return None
            updated = session.queue_snapshot()
            if not updated.reorder_queued_message(source_id, target_id, position):
                return None
            if not self.save_session(updated):
                return False
            session.queued_messages = updated.queued_messages
            session.updated_at = updated.updated_at
            return True

    def record_sub_agent_event(
        self, session: ChatSession, event: SubAgentEvent
    ) -> bool:
        """Apply a child event to an owned conversation and persist its boundaries."""
        with self._session_lock:
            if not self.owns_session(session):
                return False
            apply_sub_agent_event(session, event)
            if event.changes_status:
                self.save_session(session)
            return True

    def interrupt_sub_agents(self, session: ChatSession) -> None:
        with self._session_lock:
            if self.owns_session(session):
                session.cleanup_active_sub_agents()

    def find_user_message(
        self, session: ChatSession, message_id: str
    ) -> ChatMessage | None:
        """Find saved input or steering in persisted, pending, checkpointed or live turns."""
        if not self.owns_session(session):
            return None
        message = session.find_user_message(message_id)
        if message is not None:
            return message
        pending = active_turns.pending_response(session.id)
        if pending is not None:
            found = pending.find_user_message(message_id)
            if found is not None:
                return found
        checkpoint = session.steered_turn_checkpoint
        if checkpoint is not None:
            found = checkpoint.response.find_user_message(message_id)
            if found is not None:
                return found
        snapshot = active_turns.snapshot(session.id, after_revision=-1)
        return (
            snapshot.message.find_user_message(message_id)
            if snapshot and snapshot.message
            else None
        )

    def display_history(self, session: ChatSession) -> list[ChatMessage]:
        """Include the latest response awaiting recovery or a disk retry."""
        messages = session.message_history()
        response = active_turns.pending_response(session.id)
        if response is None and not active_turns.is_running(session.id):
            response = session.interrupted_steered_response()
        if response is not None:
            messages.append(response)
        return messages

    def revise_message(
        self, session: ChatSession, message_id: str, replacement: ChatMessage
    ) -> MessageRevision | None:
        """Persist the edit once, rewinding in place when the turn can be restored."""
        with self._session_lock:
            if not self.owns_session(session):
                return None
            resume = build_steering_turn_rewind(session, message_id, replacement)
            if resume is None:
                updated = session.revised_user_message(message_id, replacement)
            else:
                updated = session.with_rewound_turn(
                    turn_index=resume.turn_index,
                    preserved_response=resume.preserved_turn,
                    cutoff_timestamp=resume.cutoff_timestamp,
                )
            if updated is None or not self.save_session(updated):
                return None
            session.apply_revision(updated)
            message = resume.edited_steering if resume else session.messages[-1]
            return MessageRevision(message, resume)

    def edit_message(
        self, session: ChatSession, message_id: str, replacement: ChatMessage
    ) -> bool:
        """Persist an edit without starting generation."""
        return self.revise_message(session, message_id, replacement) is not None

    def update_title(self, session: ChatSession, title: str) -> bool:
        with self._session_lock:
            if not title or not self.owns_session(session):
                return False
            updated = session.model_copy(update={"title": title})
            if not self.save_session(updated):
                return False
            session.title = title
            session.updated_at = updated.updated_at
            return True

    def record_command_approval(
        self, session: ChatSession, command: str, raw_history: list[dict[str, str]]
    ) -> bool:
        with self._session_lock:
            if not self.owns_session(session):
                return False
            settings = session.settings.model_copy(deep=True)
            settings.record_command_approval(command, raw_history)
            return self._save_chat_settings(session, settings)

    def draft_text(self, session_id: str) -> str:
        return (
            self._input_drafts.text(session_id) if session_id in self.sessions else ""
        )

    def stash_draft_attachments(
        self, session_id: str, attachments: list[StagedAttachment]
    ) -> None:
        if session_id in self.sessions:
            self._input_drafts.stash_attachments(session_id, attachments)

    def take_draft_attachments(self, session_id: str) -> list[StagedAttachment]:
        return self._input_drafts.take_attachments(session_id)

    async def save_draft_text(self, session_id: str, text: str) -> bool:
        """Persist an owned chat's draft through a single operation."""
        if session_id not in self.sessions:
            return False
        try:
            await self._input_drafts.save_text(session_id, text)
        except (OSError, ValueError) as error:
            logger.warning(
                app_text("errors_state.session_manager.could_not_save_draft"),
                session_id,
                error,
            )
            return False
        return True

    def switch_session(self, session_id: str) -> ChatSession | None:
        if session_id in self.sessions:
            self.current_session_id = session_id
            if self._default_view is not None:
                # The landing page remembers the last visited chat; existing pages
                # keep their own selection and use the shared records by identity.
                self._default_view.switch_session(session_id)
            return self.sessions[session_id]
        return None

    def delete_session(self, session_id: str) -> None:
        with self._session_lock:
            session = self.get_session(session_id)
            if session is None:
                return
            self._delete_session_record(session)
            if self.current_session_id == session_id:
                self._select_fallback(session.project_id)

    def _delete_session_record(self, session: ChatSession) -> None:
        with self._session_lock:
            # A failed disk deletion must leave the chat visible and its turn running.
            self._session_store.delete(session.id)
            active_turns.cancel_and_forget(session.id)
            del self.sessions[session.id]
            try:
                self._input_drafts.delete(session.id)
            except (OSError, ValueError) as error:
                # Draft cleanup cannot undo an already completed chat deletion.
                logger.warning(
                    app_text("errors_state.session_manager.could_not_delete_draft"),
                    session.id,
                    error,
                )

    def _select_fallback(self, project_id: str | None = None) -> None:
        candidates = self.list_sessions(project_id) or self.list_sessions_sorted()
        if candidates:
            self.switch_session(candidates[0].id)
        else:
            self.create_session()

    def delete_project(self, project_id: str) -> None:
        with self._project_creation_lock, self._session_lock:
            if self.get_project(project_id) is None:
                return
            try:
                for session in self.list_sessions(project_id):
                    self._delete_session_record(session)
                self._project_store.delete(project_id)
                del self.projects[project_id]
            finally:
                if self.current_session_id not in self.sessions:
                    self._select_fallback(project_id)

    def save_session(self, session: ChatSession) -> bool:
        with self._session_lock:
            updated = session.model_copy(update={"updated_at": time.time()})
            try:
                self._session_store.save(session.id, updated)
            except (OSError, ValueError) as error:
                logger.error(
                    app_text("errors_state.session_manager.failed_to_save_session_s_s"),
                    session.id,
                    error,
                )
                return False
            session.updated_at = updated.updated_at
            return True

    def load_all(self) -> None:
        self.projects.clear()
        self.projects.update(
            (project.id, project) for project in self._project_store.load_all()
        )
        self.sessions.clear()
        self.sessions.update(
            (session.id, session) for session in self._session_store.load_all()
        )
        for store, records in (
            (self._project_store, self.projects.values()),
            (self._session_store, self.sessions.values()),
        ):
            for record in records:
                if record.settings.migrate_legacy_capabilities_path():
                    try:
                        # Keep the original timestamps and conversation history.
                        store.save(record.id, record)
                    except (OSError, ValueError) as error:
                        logger.warning(
                            app_text(
                                "errors_state.session_manager.could_not_persist_capabilities_migration_for_s_s"
                            ),
                            record.id,
                            error,
                        )
        for session in self.list_sessions_sorted():
            needs_project = (
                "project_id" not in session.model_fields_set
                and session.agent_mode == "deep_agent"
            ) or (
                session.project_id is not None
                and self.get_project(session.project_id) is None
            )
            if needs_project:
                self._restore_session_project(session)
            session.settings = self.execution_settings(session)
            session.agent_mode = (
                "deep_agent" if self.get_project(session.project_id) else "quick_chat"
            )
            if any(
                child.status == "active"
                or (child.messages and child.messages[-1].is_streaming)
                for child in session.sub_agent_conversations
            ):
                session.cleanup_active_sub_agents()
                try:
                    self._session_store.save(session.id, session)
                except (OSError, ValueError):
                    logger.exception(
                        app_text(
                            "errors_state.session_manager.could_not_save_recovered_sub_agent_calls"
                        ),
                        session.id,
                    )
            self._recover_steered_turn(session)
        sessions = self.list_sessions_sorted()
        self.current_session_id = sessions[0].id if sessions else None

    def _restore_session_project(self, session: ChatSession) -> None:
        """Migrate legacy chats and recover missing project metadata from their snapshots."""
        root = str(Path(session.settings.work_root or CODE_WORK_ROOT).resolve())
        project = next(
            (item for item in self.list_projects() if item.work_root == root), None
        )
        if project is None:
            project = Project(
                work_root=root,
                settings=ProjectSettings.model_validate(session.settings.model_dump()),
            )
            if session.project_id:
                project.id = session.project_id
            self.projects[project.id] = project
        session.project_id = project.id
        try:
            self.save_project(project)
            # Migration keeps the original chat timestamp and uses the same atomic store.
            self._session_store.save(session.id, session)
        except (OSError, ValueError) as error:
            logger.warning(
                app_text(
                    "errors_state.session_manager.could_not_persist_project_migration_for_s_s"
                ),
                session.id,
                error,
            )

    def list_sessions(self, project_id: str | None) -> list[ChatSession]:
        """List one project's conversations, or standalone Quick Chats for None."""
        return [
            session
            for session in self.list_sessions_sorted()
            if session.project_id == project_id
        ]

    def list_sessions_sorted(self) -> list[ChatSession]:
        return sorted(self.sessions.values(), key=lambda s: s.updated_at, reverse=True)


session_manager = SessionManager()
