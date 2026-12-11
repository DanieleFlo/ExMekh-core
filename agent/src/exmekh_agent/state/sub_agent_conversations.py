"""Persist one visible conversation per child call or persistent child node."""

from __future__ import annotations

from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.exmekh_bridge.agents.sub_agents import SubAgentEvent
from exmekh_agent.exmekh_bridge.models import ChatSession, SubAgentConversation


def apply_sub_agent_event(
    session: ChatSession, event: SubAgentEvent
) -> SubAgentConversation:
    if event.action == "started":
        return session.start_sub_agent_conversation(
            conversation_id=event.id,
            path=event.path,
            persistent_history=event.persistent_history,
            user_message=event.user_message,
            delegation_id=event.delegation_id,
        )

    conversation = session.find_sub_agent_conversation(event.id)
    if conversation is None:
        raise ValueError(
            app_text(
                "errors_state.sub_agent_conversations.unknown_sub_agent_conversation",
                value_1=event.id,
            )
        )

    if event.action == "token":
        conversation.append_token(
            event.token,
            event.skill_path,
            event.depth,
            timestamp=event.timestamp,
        )
    elif event.action == "reasoning":
        conversation.append_reasoning(
            event.token, event.skill_path, event.depth, timestamp=event.timestamp
        )
    elif event.action == "tool" and event.tool_event:
        conversation.add_tool_event(event.tool_event)
    elif event.action == "skill" and event.skill_node:
        conversation.add_skill_event(event.skill_node, event.skill_action)
    elif event.action == "timing":
        conversation.observe_inference_timing(event.timing, now=event.timestamp)
    elif event.action == "history":
        conversation.set_raw_history(event.raw_history, event.skill_history_tree)
    elif event.action == "compaction" and event.compaction_progress:
        conversation.set_compaction_progress(
            event.compaction_progress, timestamp=event.timestamp
        )
    elif event.action == "completed":
        conversation.complete_call(
            event.response,
            event.raw_history,
            skill_history_tree=event.skill_history_tree,
        )
    if event.model_context is not None:
        conversation.set_model_context(
            event.model_context,
            event.raw_history,
            skill_history_tree=event.skill_history_tree,
        )
    if event.action == "error":
        conversation.fail_call()
    return conversation
