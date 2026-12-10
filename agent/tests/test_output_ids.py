from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

import pytest
from exmekh_lib.core.models.client import Client
from exmekh_lib.core.models.system_message import SystemMessage
from exmekh_lib.core.models.xml_header import XmlHeader
from exmekh_lib.core.tool_calls.output_formatter import ToolOutputFormatter
from exmekh_lib.tokenizers.qwen import QwenTokenizer

from exmekh_agent.config import config
from exmekh_agent.exmekh_bridge.history.compaction import ModelContextCheckpoint
from exmekh_agent.exmekh_bridge.models import ChatMessage, ChatSession
from exmekh_agent.exmekh_bridge.providers.agent_turn_provider import AgentTurnProvider
from exmekh_agent.exmekh_bridge.providers.output_ids import OutputIdSequence
from exmekh_agent.state.chat_store import ChatStore


def test_output_ids_resume_after_process_restart_and_reserve_legacy_ids(tmp_path):
    vocabulary = ("a", "b", "c")
    database = tmp_path / "ids.sqlite3"
    legacy = [
        "a_b_a",
        "not_a_token",
        "9e1a23b4d5764d6986c800b4140fbcdf",
        "call_3d05f7eb399bda214fc4cc496b9a3cf5",
    ]
    assert OutputIdSequence(database, vocabulary, legacy).next_id() == "a_b_b"
    assert OutputIdSequence(database, vocabulary, ()).next_id() == "a_b_c"


def test_non_qwen_provider_generates_independent_uuid_output_ids(monkeypatch):
    monkeypatch.setattr(AgentTurnProvider, "_check_provider", lambda _: None)
    with AgentTurnProvider(
        "test-model", api_key="local", base_url="http://provider.test/v1"
    ) as provider:
        monkeypatch.setattr(provider, "get_tokenizer", lambda: None)
        first, second = provider.generate_id(), provider.generate_id()
    assert first != second
    assert UUID(first).version == UUID(second).version == 4


def test_failed_reservation_leaves_the_last_available_id_for_another_turn(tmp_path):
    database = tmp_path / "ids.sqlite3"
    vocabulary = ("a", "b")
    with pytest.raises(RuntimeError, match="ID space is exhausted"):
        OutputIdSequence(database, vocabulary, ["b_b_b"]).next_id()
    assert OutputIdSequence(database, vocabulary, ["b_b_a"]).next_id() == "b_b_b"


def test_concurrent_id_reservations_cannot_reuse_an_index(tmp_path):
    database = tmp_path / "ids.sqlite3"
    sequences = [OutputIdSequence(database, ("a", "b", "c"), ()) for _ in range(12)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        ids = list(executor.map(OutputIdSequence.next_id, sequences))
    assert len(set(ids)) == len(sequences)
    assert OutputIdSequence(database, ("a", "b", "c"), ()).next_id() not in ids


def test_reservation_includes_nested_skill_result_and_compacted_original(tmp_path):
    legacy = XmlHeader("Tool", "clock", "a_a_b").prepend_to("old result")
    skill = XmlHeader("DeepSkill", "skill", "a_b_b").prepend_to("old return")
    message = ChatMessage(
        role="assistant",
        skill_history_tree=[{"children": [{"output": skill}]}],
        model_context=ModelContextCheckpoint(
            replacements={"replacement": [{"role": "tool", "content": legacy}]}
        ),
    )
    assert set(message.retained_output_ids()) == {"a_a_b", "a_b_b"}
    sequence = OutputIdSequence(
        tmp_path / "ids.sqlite3", ("a", "b", "c"), message.retained_output_ids()
    )
    assert sequence.next_id() == "a_b_c"


def test_agent_migrates_ids_from_other_saved_chats_before_first_reservation(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(config, "data_dir", tmp_path)
    monkeypatch.setattr(QwenTokenizer, "get_id_vocabulary", lambda _: ("a", "b", "c"))
    monkeypatch.setattr(AgentTurnProvider, "_check_provider", lambda _: None)
    stored = XmlHeader("Tool", "clock", "a_b_b").prepend_to("historical")
    chat = ChatSession(
        messages=[
            ChatMessage(
                role="assistant", raw_history=[{"role": "tool", "content": stored}]
            )
        ]
    )
    store = ChatStore(tmp_path / "chats")
    store.save(chat.id, chat)

    options = dict(
        model="qwen4-35b-a3b", base_url="http://localhost:8080/v1", api_key="local"
    )
    with AgentTurnProvider(**options) as provider:
        formatter = ToolOutputFormatter(
            Client(provider, SystemMessage("Test output IDs."))
        )
        output, output_id = formatter.format_tool_result("clock", "current")
        result, skill_id = formatter.format_skill_return("analysis", "done")
        assert output_id == XmlHeader.field_from_content(output, "id") == "a_b_c"
        assert skill_id == XmlHeader.field_from_content(result, "id") == "a_c_a"
    with AgentTurnProvider(**options) as provider:
        assert provider.generate_id() == "a_c_b"
    assert store.load_all()[0].messages[0].raw_history[0]["content"] == stored
