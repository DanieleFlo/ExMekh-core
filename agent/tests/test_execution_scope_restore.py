from unittest.mock import Mock

from exmekh_agent.exmekh_bridge.agents.skill_tracker import ExecutionScopeTracker
from exmekh_agent.exmekh_bridge.models import SkillNode, ToolEvent


def test_restore_chain_attaches_missing_descendant_and_publishes_late_opening_end():
    publish_tool, publish_skill = Mock(), Mock()
    tracker = ExecutionScopeTracker(publish_tool, publish_skill, clock=lambda: 5)
    root = SkillNode(
        name="parent", path="/parent", depth=1, opening_tool_call_id="parent-call"
    )
    child = SkillNode(
        name="child", path="/parent/child", depth=2, opening_tool_call_id="child-call"
    )
    tracker.restore_active_skills([root, child])
    end = ToolEvent(
        tool_name="child",
        skill_path=child.path,
        depth=2,
        tool_call_id="child-call",
        event_type="tool_end",
    )
    tracker.record_execution(end)
    publish_tool.assert_called_once_with(end)
    tracker.finish()
    recorded_root, action = publish_skill.call_args.args
    assert action == "completed"
    assert [item.path for item in recorded_root.sub_skills] == [child.path]
    assert recorded_root.sub_skills[0].tool_events == []
    assert root.sub_skills == []


def test_clear_restored_scope_drops_stale_stack_without_emitting_close():
    publish_skill = Mock()
    tracker = ExecutionScopeTracker(Mock(), publish_skill)
    tracker.restore_active_skills([SkillNode(path="/skill", depth=1)])
    tracker.restore_active_skills([])
    tracker.finish()
    publish_skill.assert_not_called()


def test_legacy_root_skill_does_not_close_tools_in_another_scope():
    tools = Mock()
    skills = Mock()
    tracker = ExecutionScopeTracker(tools, skills, clock=lambda: 4)
    tracker.record_execution(
        ToolEvent(
            tool_name="root",
            tool_call_id="root",
            event_type="tool_start",
            timestamp=1,
        )
    )
    # Old saved frames could lack a concrete depth or path.
    tracker.restore_active_skills([SkillNode(path="/", depth=0, start_time=2)])
    tracker.finish("error")
    finished = tools.call_args.args[0]
    assert finished.tool_call_id == "root"
    assert finished.end_time == 4
    assert finished.status == "error"
    assert skills.call_args.args[0].status == "error"
