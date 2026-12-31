"""Run via agent/.venv from agent/ with PYTHONPATH=src."""
import time
import xml.etree.ElementTree as ET

from exmekh_lib.core.models.assistant_message import AssistantMessage, FunctionCall, ToolCall
from exmekh_lib.core.models.user_message import UserMessage
from exmekh_agent.exmekh_bridge.history.compaction import HistoryArchive, ModelContextCheckpoint
from exmekh_agent.exmekh_bridge.history.conversation_search import search_conversation


def main():
    marker = ToolCall("saved", FunctionCall("compact_history", {}))
    messages = [UserMessage(["needle"]), AssistantMessage(None, tool_calls=[marker])]
    print("archived_messages,iteration,elapsed_us")
    for size in (100, 1000, 10000):
        saved = [{"role": "assistant", "content": f"needle {i}"} for i in range(size)]
        archive = HistoryArchive(ModelContextCheckpoint(replacements={"saved": saved}))
        for i in range(-2, 15):
            start = time.perf_counter_ns()
            reply = search_conversation(archive, messages, "needle", None, 2)
            elapsed = (time.perf_counter_ns() - start) / 1000
            root = ET.fromstring(reply.content)
            assert [item.findtext("excerpt") for item in root.findall("match")] == ["needle", "needle 0"]
            assert root.findtext("next-position") == "3"
            if i >= 0:
                print(f"{size},{i},{elapsed:.3f}")


if __name__ == "__main__":
    main()
