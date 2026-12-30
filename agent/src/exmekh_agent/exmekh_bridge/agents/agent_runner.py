from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import Any

from exmekh_lib.config.native_suite import NATIVE_SUITE
from exmekh_lib.core.agents.deep_agent import DeepAgentCompactionProgressEvent
from exmekh_lib.core.agents.deep_agent.deep_agent import DeepAgent
from exmekh_lib.core.models.client import Client
from exmekh_lib.core.models.client_request import ClientRequest
from exmekh_lib.core.models.system_message import SystemMessage
from exmekh_lib.core.models.tool_hooks import ToolHooks
from exmekh_lib.core.models.user_message import UserMessage

from exmekh_agent.config import config
from exmekh_agent.config.agents import DEFAULTS as AGENT_DEFAULTS
from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.config.execution import TITLE_GENERATION, parse_reasoning_effort
from exmekh_agent.exmekh_bridge.agents.auto_compaction import AutoCompactionPolicy
from exmekh_agent.exmekh_bridge.agents.cancellation import (
    CancellableProvider,
    TurnCancellation,
    raise_if_cancelled,
)
from exmekh_agent.exmekh_bridge.agents.event_handlers import (
    DeepAgentTurnEventHandler,
    publish_raw_history,
)
from exmekh_agent.exmekh_bridge.agents.steering import TurnSteering
from exmekh_agent.exmekh_bridge.agents.sub_agents import (
    ObservedNode,
    SubAgentEvent,
    SubAgentEventRouter,
)
from exmekh_agent.exmekh_bridge.agents.turn_request import AgentTurnRequest
from exmekh_agent.exmekh_bridge.capabilities.agent_design import (
    build_designed_agent,
    build_generic_agent,
    build_quick_agent,
)
from exmekh_agent.exmekh_bridge.capabilities.capability_repository import (
    CapabilityRepository,
)
from exmekh_agent.exmekh_bridge.history.compaction import (
    HistoryArchive,
    ModelContextCheckpoint,
    latest_model_context,
)
from exmekh_agent.exmekh_bridge.history.conversation_search import search_conversation
from exmekh_agent.exmekh_bridge.history.converter import (
    convert_to_exmekh_messages,
    exmekh_message_to_raw_dict,
    restore_node_history,
    serialize_skill_execution,
)
from exmekh_agent.exmekh_bridge.history.image_input import (
    restore_image_history,
    serialize_user_content,
    user_content,
)
from exmekh_agent.exmekh_bridge.history.steering_rewind import SteeringTurnResume
from exmekh_agent.exmekh_bridge.models import (
    ChatSettings,
    ChatTitle,
    ProviderContextUsage,
    SkillNode,
    SubAgentConversation,
    ToolEvent,
)
from exmekh_agent.exmekh_bridge.models.inference_timing import TimingObserver
from exmekh_agent.exmekh_bridge.providers.agent_turn_provider import AgentTurnProvider
from exmekh_agent.exmekh_bridge.providers.agent_turn_provider import (
    AgentTurnProvider as LocalProvider,
)
from exmekh_agent.exmekh_bridge.providers.provider_context import (
    ContextTrackingProvider,
)
from exmekh_agent.exmekh_bridge.providers.provider_health import (
    check_provider_health as check_provider_health,
)
from exmekh_agent.exmekh_bridge.providers.provider_health import (
    extract_model_context_length as extract_model_context_length,
)
from exmekh_agent.exmekh_bridge.providers.stream_timing import timing_client
from exmekh_agent.exmekh_bridge.providers.turn_transport import TurnTransport
from exmekh_agent.exmekh_bridge.resources import load_prompt
from exmekh_agent.exmekh_bridge.tools.tool_approval import (
    DEFAULT_TOOL_APPROVAL_MODE,
    CommandApprovalHook,
    CommandApprovedCallback,
)
from exmekh_agent.exmekh_bridge.tools.tool_feedback import (
    ImageArguments,
    ImagePreviews,
    ToolFeedback,
)
from exmekh_agent.state.agent_design import AgentDesign

logger = logging.getLogger(__name__)

# ds4 currently keeps one live agentic checkpoint frontier per server process.
# Serializing complete requests prevents one conversation from restoring another
# conversation's skill checkpoint.  A threading lock also covers worker threads
# used by title generation and by separate NiceGUI clients.
_provider_request_lock = threading.RLock()


def execute_agent_turn_sync(
    user_prompt: str,
    model: str,
    base_url: str,
    api_key: str,
    api_type: str,
    reasoning_effort_str: str,
    agent_mode: str,
    capabilities_path_str: str,
    name_hds: str,
    on_token: Callable[..., None],
    on_reasoning: Callable[..., None],
    on_tool_event: Callable[[ToolEvent], None],
    on_skill_event: Callable[[SkillNode, str], None] | None = None,
    on_raw_history: Callable[[list[dict[str, Any]], list[dict[str, Any]]], None]
    | None = None,
    history: Any | None = None,
    agent_context_id: str | None = None,
    on_sub_agent_event: Callable[[SubAgentEvent], None] | None = None,
    sub_agent_history: list[SubAgentConversation] | None = None,
    work_root: str | None = None,
    coding_agent_persistent_history: bool | None = None,
    on_context: Callable[[ProviderContextUsage], None] | None = None,
    on_timing: TimingObserver | None = None,
    on_request_manual_approval: Callable[[str], bool] | None = None,
    on_command_approved: CommandApprovedCallback | None = None,
    tool_approval_mode: str | None = None,
    get_tool_approval_mode: Callable[[], str] | None = None,
    approved_commands_history: list[str] | None = None,
    tool_approval_raw_history: list[dict[str, Any]] | None = None,
    cancellation_event: threading.Event | None = None,
    steering: TurnSteering | None = None,
    on_steering_added: Callable[[], None] | None = None,
    image_urls: list[str] | None = None,
    image_routes: dict[str, bool] | None = None,
    agent_profile: str = AGENT_DEFAULTS["default_profile"],
    agent_design: AgentDesign | None = None,
    capabilities_paths: list[str] | None = None,
    parameter_descriptions_in_schema: bool = False,
    on_model_context: Callable[[ModelContextCheckpoint], None] | None = None,
    on_compaction_progress: Callable[[DeepAgentCompactionProgressEvent], None]
    | None = None,
    output_archive_scope: str | None = None,
    history_excludes_current: bool = False,
    resume: SteeringTurnResume | None = None,
) -> str:
    """Run one complete provider request without overlapping another request."""
    with _provider_request_lock:
        if cancellation_event is not None:
            raise_if_cancelled(cancellation_event)
        return _execute_agent_turn_sync_unlocked(
            request=AgentTurnRequest(
                user_prompt=user_prompt,
                model=model,
                base_url=base_url,
                api_key=api_key,
                api_type=api_type,
                reasoning_effort_str=reasoning_effort_str,
                agent_mode=agent_mode,
                capabilities_path_str=capabilities_path_str,
                name_hds=name_hds,
                on_token=on_token,
                on_reasoning=on_reasoning,
                on_tool_event=on_tool_event,
                on_skill_event=on_skill_event,
                on_raw_history=on_raw_history,
                history=history,
                agent_context_id=agent_context_id,
                on_sub_agent_event=on_sub_agent_event,
                sub_agent_history=sub_agent_history,
                work_root=work_root,
                coding_agent_persistent_history=coding_agent_persistent_history,
                on_context=on_context,
                on_timing=on_timing,
                on_request_manual_approval=on_request_manual_approval,
                on_command_approved=on_command_approved,
                tool_approval_mode=tool_approval_mode,
                get_tool_approval_mode=get_tool_approval_mode,
                approved_commands_history=approved_commands_history,
                tool_approval_raw_history=tool_approval_raw_history,
                cancellation_event=cancellation_event,
                steering=steering,
                on_steering_added=on_steering_added,
                image_urls=image_urls,
                image_routes=image_routes,
                agent_profile=agent_profile,
                agent_design=agent_design,
                capabilities_paths=capabilities_paths,
                parameter_descriptions_in_schema=parameter_descriptions_in_schema,
                on_model_context=on_model_context,
                on_compaction_progress=on_compaction_progress,
                output_archive_scope=output_archive_scope,
                history_excludes_current=history_excludes_current,
                resume=resume,
            )
        )


def _execute_agent_turn_sync_unlocked(request: AgentTurnRequest) -> str:
    """Synchronous execution of a turn using exmekh_lib, dispatched in background thread."""
    reasoning_effort = parse_reasoning_effort(request.reasoning_effort_str)

    feedback = ToolFeedback()
    event_router = SubAgentEventRouter(
        request.on_sub_agent_event, feedback=feedback, on_root_timing=request.on_timing
    )
    observe_timing = (
        event_router.observe_timing
        if request.on_timing is not None or request.on_sub_agent_event is not None
        else None
    )
    with ExitStack() as resources:
        options = {}
        cancellation = request.cancellation_event
        if isinstance(cancellation, TurnCancellation):
            options["http_client"] = resources.enter_context(
                timing_client(observe_timing, transport=TurnTransport(cancellation))
            )
        elif observe_timing is not None:
            options["http_client"] = resources.enter_context(
                timing_client(observe_timing)
            )
        provider = LocalProvider(
            model=request.model,
            api="responses" if request.api_type == "responses" else "chat_completions",
            reasoning_effort=reasoning_effort,
            base_url=request.base_url,
            api_key=request.api_key,
            **options,
        )
        return _run_agent_with_provider(request, provider, event_router, feedback)


def _run_agent_with_provider(
    request: AgentTurnRequest,
    provider: LocalProvider,
    event_router: SubAgentEventRouter,
    feedback: ToolFeedback,
) -> str:
    content = user_content(request.user_prompt, request.image_urls or [])
    if request.resume is not None:
        prior_exmekh = list(request.resume.prior_messages)
    else:
        prior_exmekh = convert_to_exmekh_messages(
            request.history,
            current_user_prompt=(
                "" if request.history_excludes_current else request.user_prompt
            ),
        )
    if isinstance(provider, AgentTurnProvider):
        provider.retain_output_ids(request.retained_output_ids())
        if request.resume is not None:
            provider.replay_skill_frames(
                frame.opening_tool_call_id for frame in request.resume.active_skills
            )
    context_provider = None
    if (
        config.get_server_context_length(request.model, request.base_url) is not None
        or request.on_context
        or request.steering is not None
    ):
        context_provider = ContextTrackingProvider.for_agent_turn(
            provider,
            model=request.model,
            base_url=request.base_url,
            api_type=request.api_type,
            reasoning_effort=request.reasoning_effort_str,
            agent_mode=request.agent_mode,
            on_context=request.on_context,
            context_id=request.agent_context_id
            or (
                AGENT_DEFAULTS["quick_chat_hds"]
                if request.agent_mode == "quick_chat"
                else request.name_hds or AGENT_DEFAULTS["name_hds"]
            ),
        )
        provider = context_provider

    if request.cancellation_event is not None:
        provider = CancellableProvider(provider, request.cancellation_event)

    def image_routes() -> dict[str, bool]:
        routes = dict(request.image_routes or {})
        if request.steering is not None:
            routes.update(request.steering.image_routes())
        return routes

    def supports_image_edit() -> bool:
        return any(
            model.id == NATIVE_SUITE.image_model
            and model.ds4.configured
            and "image_edit" in model.ds4.operations
            for model in provider.native_suite().models()
        )

    effective_approval_mode = (
        request.tool_approval_mode
        if request.tool_approval_mode is not None
        else DEFAULT_TOOL_APPROVAL_MODE
    )
    approval_hook = CommandApprovalHook(
        mode=effective_approval_mode,
        get_mode=request.get_tool_approval_mode,
        on_state=feedback.approval,
        history=request.tool_approval_raw_history
        or request.approved_commands_history
        or [],
        request_manual_approval=request.on_request_manual_approval,
        on_command_approved=request.on_command_approved,
        model=request.model,
        base_url=request.base_url,
        api_key=request.api_key,
        api_type=request.api_type,
    )
    tool_hooks = {
        AGENT_DEFAULTS["shell_tool"]: ToolHooks(before=approval_hook),
        AGENT_DEFAULTS["image_tool"]: ToolHooks(
            before=ImageArguments(
                config.include_generated_images_in_context,
                feedback,
                image_routes=image_routes,
                supports_image_edit=supports_image_edit,
            ),
            after=ImagePreviews(feedback),
        ),
    }
    cap_path = Path(request.capabilities_path_str or config.capabilities_path)
    cap_paths = (
        [Path(path) for path in request.capabilities_paths]
        if request.capabilities_paths
        else [cap_path]
    )
    if request.agent_mode == "quick_chat":
        root_node = build_quick_agent(tool_hooks, request.agent_context_id)
        children = []
    elif (
        request.agent_design is not None
        or request.agent_profile != AGENT_DEFAULTS["generic_profile"]
    ):
        design = request.agent_design or CapabilityRepository().default_design(
            request.agent_profile, [str(path) for path in cap_paths]
        )
        root_node, children = build_designed_agent(
            design, event_router, tool_hooks, request.agent_context_id
        )
    else:
        root_node, children = build_generic_agent(
            cap_paths,
            event_router,
            tool_hooks,
            root_name=request.name_hds or AGENT_DEFAULTS["name_hds"],
            coding_persistent_history=config.coding_agent_persistent_history
            if request.coding_agent_persistent_history is None
            else request.coding_agent_persistent_history,
            agent_context_id=request.agent_context_id,
        )

    content_by_dump = {
        message.message_dump()["content"]: serialize_user_content(message)
        for message in [*prior_exmekh, UserMessage(content)]
        if isinstance(message, UserMessage)
        and not isinstance(message.get_message(), str)
    }

    archive = HistoryArchive(latest_model_context(request.history))
    prior_raw = [exmekh_message_to_raw_dict(message) for message in prior_exmekh]
    archive.begin_turn(
        prior_raw,
        prior_user_count=(
            request.resume.prior_user_count if request.resume is not None else None
        ),
    )

    def publish_multimodal_history(raw_history, skill_tree):
        restored_history, restored_tree = restore_image_history(
            raw_history, skill_tree, content_by_dump
        )
        expanded_history = archive.update(restored_history)
        expanded_history, expanded_tree = restore_image_history(
            expanded_history, archive.expand_tree(restored_tree), content_by_dump
        )
        checkpoint = archive.checkpoint()
        if checkpoint is not None and request.on_model_context:
            try:
                request.on_model_context(checkpoint)
            except Exception as error:
                logger.warning(
                    app_text(
                        "errors_agents.event_handlers.unable_to_publish_model_context_s"
                    ),
                    error,
                )
        if request.on_raw_history:
            publish_raw_history(
                request.on_raw_history,
                expanded_history,
                expanded_tree,
            )

    def on_compaction(event):
        if context_provider is not None:
            context_provider.invalidate_context(event.agent_context_id)
        if event.agent_context_id != root_node.agent_context_id:
            return
        archive.record_applied(event)
        publish_multimodal_history(event.history, event.history_tree)

    def on_compaction_progress(event: DeepAgentCompactionProgressEvent) -> None:
        archive.observe_compaction_progress(event)
        if request.on_compaction_progress is not None:
            request.on_compaction_progress(event)

    event_handler = DeepAgentTurnEventHandler(
        event_router,
        request.on_token,
        request.on_reasoning,
        lambda event: feedback.publish(event, request.on_tool_event),
        request.on_skill_event,
        publish_multimodal_history
        if request.on_raw_history or request.on_model_context
        else None,
        request.steering if request.agent_mode == "deep_agent" else None,
        request.on_steering_added,
        on_compaction,
        on_compaction_progress,
    )
    if context_provider is not None:
        context_provider.set_request_observer(event_handler.begin_request)

    agent = DeepAgent(
        provider=provider,
        node=root_node,
        work_root=Path(request.work_root or config.work_root),
        on_stream=event_handler,
        parameter_descriptions_in_schema=request.parameter_descriptions_in_schema,
    )
    archive_scope = request.output_archive_scope or request.agent_context_id
    for node in agent.capabilities_by_node:
        if node is root_node:
            node.set_conversation_search(partial(search_conversation, archive))
            if archive_scope:
                node.set_output_archive(f"{archive_scope}/main")
        elif isinstance(node, ObservedNode):
            node.bind_conversation_search()
            if archive_scope and node.persistent_history:
                node.set_output_archive(f"{archive_scope}/child/{node.path}")
    if any((request.image_routes or {}).values()) and not any(
        tool.get_name() == AGENT_DEFAULTS["image_tool"]
        for capabilities in agent.capabilities_by_node.values()
        for tool in capabilities.tools
    ):
        raise ValueError(app_text("errors_tools.tool_feedback.image_edit_unavailable"))
    if context_provider is not None:
        for node in agent.capabilities_by_node:
            policy = AutoCompactionPolicy(context_provider)
            node.set_history_compaction_policy(
                policy, budget_factory=context_provider.request_budget
            )

    for child in children:
        if not child.persistent_history or not request.sub_agent_history:
            continue
        previous = next(
            (
                item
                for item in reversed(request.sub_agent_history)
                if item.path == child.path and item.persistent_history
            ),
            None,
        )
        if previous:
            child.restore_conversation(
                previous,
                prior_exmekh=convert_to_exmekh_messages(previous.replay_history()),
            )

    if request.resume is not None:
        restore_node_history(
            root_node,
            request.history,
            prior_exmekh=prior_exmekh,
            active_skills=request.resume.active_skills,
            completed_skills=request.resume.completed_skills,
            restore_extra_execution=partial(
                request.resume.restore_turn_execution_state,
                restore_files=root_node.restore_output_files,
            ),
        )
        if request.resume.active_skill_nodes:
            event_handler.restore_active_skills(request.resume.active_skill_nodes)
    elif request.history:
        restore_node_history(root_node, request.history, prior_exmekh=prior_exmekh)
        if context_provider is not None:
            for message in reversed(request.history):
                usage = getattr(message, "context_usage", None)
                if usage is not None:
                    context_provider.restore_context_usage(
                        root_node.agent_context_id,
                        usage,
                        history=prior_exmekh,
                    )
                    break

    try:
        try:
            if request.steering is not None and request.agent_mode == "deep_agent":
                # Restored messages follow one system message and precede the
                # initial user message. Skill compaction preserves that prefix.
                prefix_slice = (
                    prior_raw[: request.resume.base_prefix_count]
                    if request.resume is not None
                    else prior_raw
                )
                archived_prefix = archive.expand(prefix_slice)
                request.steering.bind(
                    agent.steer, history_start=len(archived_prefix) + 2
                )
            response = agent.run(user_message=content)
        finally:
            # The root node stops accepting guidance when run() returns, even
            # if background image operations still have work to do.
            if request.steering is not None:
                request.steering.close()
        feedback.wait_for_images(request.cancellation_event, agent.capabilities_by_node)
    except BaseException:
        event_handler.finish("error")
        raise
    else:
        event_handler.finish()

    if request.on_raw_history or request.on_model_context:
        publish_multimodal_history(
            response.history,
            [serialize_skill_execution(s) for s in response.skill_executions],
        )

    return str(response.get_message() or "")


async def run_agent_turn(
    user_prompt: str,
    model: str,
    on_token: Callable[..., None],
    on_reasoning: Callable[..., None],
    on_tool_event: Callable[[ToolEvent], None],
    agent_mode: str | None = None,
    on_skill_event: Callable[[SkillNode, str], None] | None = None,
    on_raw_history: Callable[[list[dict[str, Any]], list[dict[str, Any]]], None]
    | None = None,
    history: Any | None = None,
    agent_context_id: str | None = None,
    on_sub_agent_event: Callable[[SubAgentEvent], None] | None = None,
    sub_agent_history: list[SubAgentConversation] | None = None,
    settings: ChatSettings | None = None,
    on_context: Callable[[ProviderContextUsage], None] | None = None,
    on_timing: TimingObserver | None = None,
    on_request_manual_approval: Callable[[str], bool] | None = None,
    on_command_approved: CommandApprovedCallback | None = None,
    steering: TurnSteering | None = None,
    on_steering_added: Callable[[], None] | None = None,
    image_urls: list[str] | None = None,
    image_routes: dict[str, bool] | None = None,
    get_tool_approval_mode: Callable[[], str] | None = None,
    on_model_context: Callable[[ModelContextCheckpoint], None] | None = None,
    on_compaction_progress: Callable[[DeepAgentCompactionProgressEvent], None]
    | None = None,
    output_archive_scope: str | None = None,
    history_excludes_current: bool = False,
    resume: SteeringTurnResume | None = None,
) -> str:
    """Asynchronously runs the agent turn in a background worker thread."""
    loop = asyncio.get_running_loop()

    mode = agent_mode or config.agent_mode
    settings = settings or ChatSettings()
    cancellation_event = TurnCancellation(loop)

    def request_manual_approval(callback: Callable[[str], bool], command: str) -> bool:
        raise_if_cancelled(cancellation_event)
        try:
            approved = callback(command)
        except asyncio.CancelledError:
            cancellation_event.set()
            raise
        raise_if_cancelled(cancellation_event)
        return approved

    def _call_sync() -> str:
        return execute_agent_turn_sync(
            user_prompt=user_prompt,
            model=model or config.default_model,
            base_url=config.base_url,
            api_key=config.api_key,
            api_type=config.api_type,
            reasoning_effort_str=config.reasoning_effort,
            agent_mode=mode,
            capabilities_path_str=settings.capabilities_path
            or config.capabilities_path,
            name_hds=settings.name_hds or config.name_hds,
            agent_profile=settings.agent_profile,
            agent_design=settings.agent_design,
            capabilities_paths=settings.capability_paths(config.capabilities_path),
            parameter_descriptions_in_schema=settings.parameter_descriptions_in_schema,
            on_token=on_token,
            on_reasoning=on_reasoning,
            on_tool_event=on_tool_event,
            on_skill_event=on_skill_event,
            on_raw_history=on_raw_history,
            history=history,
            agent_context_id=agent_context_id,
            on_sub_agent_event=on_sub_agent_event,
            sub_agent_history=sub_agent_history,
            work_root=settings.work_root or config.work_root,
            coding_agent_persistent_history=(
                config.coding_agent_persistent_history
                if settings.coding_agent_persistent_history is None
                else settings.coding_agent_persistent_history
            ),
            on_context=on_context,
            on_timing=on_timing,
            on_model_context=on_model_context,
            on_compaction_progress=on_compaction_progress,
            output_archive_scope=output_archive_scope,
            on_request_manual_approval=partial(
                request_manual_approval, on_request_manual_approval
            )
            if on_request_manual_approval is not None
            else None,
            on_command_approved=on_command_approved,
            tool_approval_mode=settings.tool_approval_mode,
            get_tool_approval_mode=get_tool_approval_mode,
            approved_commands_history=list(settings.approved_commands_history),
            tool_approval_raw_history=list(settings.tool_approval_raw_history),
            cancellation_event=cancellation_event,
            steering=steering,
            on_steering_added=on_steering_added,
            image_urls=image_urls,
            image_routes=image_routes,
            history_excludes_current=history_excludes_current,
            resume=resume,
        )

    try:
        return await loop.run_in_executor(None, _call_sync)
    except asyncio.CancelledError:
        cancellation_event.set()
        raise
    finally:
        if steering is not None:
            steering.close()


def generate_chat_title_sync(
    user_prompt: str,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    api_type: str | None = None,
    *,
    cancellation: TurnCancellation | None = None,
) -> str:
    """Generate a title without overlapping another local-provider request."""
    with _provider_request_lock:
        if cancellation is not None:
            raise_if_cancelled(cancellation)
        return _generate_chat_title_sync_unlocked(
            user_prompt=user_prompt,
            model=model,
            base_url=base_url,
            api_key=api_key,
            api_type=api_type,
            cancellation=cancellation,
        )


def _generate_chat_title_sync_unlocked(
    user_prompt: str,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    api_type: str | None = None,
    cancellation: TurnCancellation | None = None,
) -> str:
    """Generate a concise chat title from the user's first prompt."""
    if not user_prompt or not user_prompt.strip():
        return app_text("execution.agent_runner.new_conversation")

    fallback_title = TITLE_GENERATION.fallback(user_prompt)

    effective_model = model or config.default_model
    effective_api = api_type or config.api_type

    try:
        transport = TurnTransport(cancellation) if cancellation is not None else None
        with timing_client(None, transport=transport) as http_client:
            provider = LocalProvider(
                model=effective_model,
                api="responses" if effective_api == "responses" else "chat_completions",
                base_url=base_url or config.base_url,
                api_key=api_key or config.api_key,
                http_client=http_client,
            )

            client = Client(
                provider=provider,
                system_message=SystemMessage(load_prompt("chat_title")),
            )

            request = ClientRequest(
                message=UserMessage(
                    load_prompt("chat_title_input").format(user_prompt=user_prompt)
                ),
                extra=TITLE_GENERATION.request_extra(effective_api),
            )

            response = client.call_structured(request, ChatTitle, strict=True)

            title = TITLE_GENERATION.normalize(response.get_message().title)

            if title:
                return title
    except Exception as e:  # noqa: BLE001 - title generation intentionally falls back
        logger.warning(
            app_text(
                "errors_agents.agent_runner.error_during_structured_title_generation_via_agentic_client",
                value_1=e,
            )
        )

    return fallback_title


async def generate_chat_title(
    user_prompt: str,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    api_type: str | None = None,
) -> str:
    """Bound optional title work and release its provider lock on cancellation."""
    loop = asyncio.get_running_loop()
    cancellation = TurnCancellation(loop)
    generate = partial(
        generate_chat_title_sync,
        user_prompt,
        model or config.default_model,
        base_url or config.base_url,
        api_key or config.api_key,
        api_type or config.api_type,
        cancellation=cancellation,
    )
    try:
        async with asyncio.timeout(TITLE_GENERATION.timeout_seconds):
            return await loop.run_in_executor(None, generate)
    except TimeoutError:
        cancellation.set()
        return TITLE_GENERATION.fallback(user_prompt)
    except asyncio.CancelledError:
        cancellation.set()
        raise
