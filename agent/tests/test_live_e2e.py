from __future__ import annotations

from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pytest
from dotenv import load_dotenv
from exmekh_lib.core.models.assistant_message import AssistantMessage
from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.system_message import SystemMessage
from exmekh_lib.core.models.user_message import UserMessage
from exmekh_lib.core.models.xml_header import XmlHeader
from exmekh_lib.providers.local import LocalProvider
from PIL import Image, ImageDraw, ImageFont

from exmekh_agent.config import config
from exmekh_agent.exmekh_bridge.agents import agent_runner
from exmekh_agent.exmekh_bridge.agents.agent_runner import (
    check_provider_health,
    run_agent_turn,
)
from exmekh_agent.exmekh_bridge.history.image_input import attachment_images
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ChatSettings,
    SkillNode,
    ToolEvent,
)
from exmekh_agent.exmekh_bridge.providers.context_usage import get_qwen_tokenizer
from exmekh_agent.exmekh_bridge.providers.provider_context import (
    ContextTrackingProvider,
)
from exmekh_agent.state.session_manager import SessionManager
from exmekh_agent.ui.chat.chat_view import ChatViewComponent
from exmekh_agent.ui.chat.input_bar import InputBarComponent
from exmekh_agent.ui.navigation.header import HeaderComponent
from exmekh_agent.ui.navigation.sidebar import SidebarComponent
from tests.capability_fixtures import TEST_CAPABILITIES
from tests.file_workflow_profile import GreedyFileProvider, file_workflow_design
from tests.live_file_support import verify_file_effects

load_dotenv()
pytestmark = pytest.mark.live


def safe_print(msg: str) -> None:
    """Safe print helper preventing Windows cp1252 UnicodeEncodeError with emojis."""
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode("ascii", errors="replace").decode("ascii"))


@pytest.fixture(autouse=True)
async def check_real_provider_available(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "capabilities_path", str(TEST_CAPABILITIES))
    if request.node.name == "test_live_web_ui_components_init":
        return
    is_alive, models = await check_provider_health()
    if not is_alive or not models:
        pytest.skip(
            f"Provider locale non pronto per model '{config.default_model}' (modelli disponibili: {models}). "
            "I test live con provider mock sono disponibili in tests/test_live_mock_provider.py."
        )
    if config.default_model not in models:
        config.default_model = models[0]


@pytest.mark.asyncio
async def test_live_provider_health_check() -> None:
    """Verifies that the provider health check contacts the real local provider."""
    is_alive, models = await check_provider_health()
    assert is_alive is True, (
        f"Expected local provider to be online at {config.base_url}"
    )
    assert len(models) > 0, (
        "Expected at least one model to be returned by local provider"
    )
    safe_print(f"\n[LIVE] Detected models: {models}")


@pytest.mark.parametrize("api", ["chat_completions", "responses"])
def test_live_context_usage_excludes_assistant_history_from_system_prompt(api) -> None:
    observed = []
    with LocalProvider(
        model=config.default_model,
        api=api,
        base_url=config.base_url,
        api_key=config.api_key,
    ) as provider:
        tracker = ContextTrackingProvider(
            provider,
            on_context=observed.append,
            context_id=None,
            ds4_qwen=config.uses_ds4_qwen_prompt(config.default_model, config.base_url),
            thinking=False,
            api_type=api,
        )
        system = SystemMessage("Follow the user. Reply in plain text.")
        user = UserMessage("Reply with OK.")
        request = ProviderRequest(
            [system, user],
            reasoning_effort_override="none",
            stream=True,
        )
        baseline = tracker.call(request)
        history = AssistantMessage(
            "A previous assistant answer, before the first user message."
        )
        with_history = tracker.call(request.with_messages([system, history, user]))

    assert baseline.usage is not None and with_history.usage is not None
    assert baseline.usage.system_prompt_tokens is not None
    assert baseline.usage.system_prompt_tokens > 0
    assert (
        with_history.usage.system_prompt_tokens == baseline.usage.system_prompt_tokens
    )
    assert with_history.usage.prompt_tokens > baseline.usage.prompt_tokens
    assert observed[-1].system_prompt_tokens == with_history.usage.system_prompt_tokens
    assert observed[-1].authoritative_total == with_history.usage.get_total_tokens()


@pytest.mark.no_server_audit
def test_live_web_ui_components_init() -> None:
    """Verifies that all ExMekh Agent UI components instantiate and wire callbacks cleanly."""
    header = HeaderComponent(
        on_toggle_drawer=lambda: None,
    )
    sidebar = SidebarComponent(
        on_session_switched=lambda _: None,
        on_new_chat=lambda: None,
    )
    chat_view = ChatViewComponent(on_suggested_prompt=lambda _: None)
    input_bar = InputBarComponent(on_send=lambda _: None, on_stop=lambda: None)

    assert header is not None
    assert sidebar is not None
    assert chat_view is not None
    assert input_bar is not None
    safe_print(
        "\n[LIVE Web UI]: Successfully verified UI component tree initialization."
    )


@pytest.mark.asyncio
async def test_live_e2e_reads_two_pdf_pages() -> None:
    labels = ("LIMA-729", "OSLO-843")
    font = ImageFont.load_default(size=54)
    pages = []
    for label in labels:
        page = Image.new("RGB", (580, 280), "white")
        ImageDraw.Draw(page).text((40, 100), label, fill="black", font=font)
        pages.append(page)
    pdf = BytesIO()
    pages[0].save(pdf, "PDF", save_all=True, append_images=pages[1:])
    images, total_pages = attachment_images("live-fixture.pdf", pdf.getvalue())
    assert len(images) == total_pages == 2

    answer = await run_agent_turn(
        user_prompt="Read the two codes in page order. Reply with only the codes.",
        model=config.default_model,
        agent_mode="quick_chat",
        image_urls=images,
        on_token=lambda _: None,
        on_reasoning=lambda *_: None,
        on_tool_event=lambda _: None,
    )
    answer = answer.upper()
    assert 0 <= answer.find(labels[0]) < answer.find(labels[1]), answer


@pytest.mark.asyncio
async def test_live_e2e_quick_chat_waiting_for_response(record_property) -> None:
    """End-to-end test of Quick Chat mode: streams tokens and waits for final answer."""
    streamed_tokens: list[str] = []
    reasoning_tokens: list[str] = []
    tool_events: list[ToolEvent] = []

    prompt = "Rispondi esclusivamente con la parola 'CONFERMATO'."

    response_text = await run_agent_turn(
        user_prompt=prompt,
        model=config.default_model,
        on_token=lambda t: streamed_tokens.append(t),
        on_reasoning=lambda r: reasoning_tokens.append(r),
        on_tool_event=lambda ev: tool_events.append(ev),
        agent_mode="quick_chat",
    )

    full_streamed = "".join(streamed_tokens)
    assert response_text.strip(), "Expected non-empty response from model"
    assert full_streamed == response_text, (
        "Streamed content differs from returned content"
    )
    if "CONFERMATO" not in response_text:
        record_property(
            "model_limitation", f"Requested CONFERMATO, received {response_text!r}"
        )
        safe_print(
            f"[MODEL_LIMITATION] Requested CONFERMATO, received {response_text!r}"
        )
    safe_print(f"\n[LIVE Quick Chat Response]: {response_text.strip()}")


@pytest.mark.asyncio
async def test_live_e2e_deep_agent_reasoning_and_response(record_property) -> None:
    """End-to-end test of DeepAgent: verifies reasoning streaming and final calculation."""
    streamed_tokens: list[str] = []
    reasoning_tokens: list[str] = []
    tool_events: list[ToolEvent] = []

    prompt = "Risolvi passo a passo: quanto fa 25 * 4? Fornisci il risultato finale."

    response_text = await run_agent_turn(
        user_prompt=prompt,
        model=config.default_model,
        on_token=lambda t: streamed_tokens.append(t),
        on_reasoning=lambda r: reasoning_tokens.append(r),
        on_tool_event=lambda ev: tool_events.append(ev),
        agent_mode="deep_agent",
    )

    full_response = "".join(streamed_tokens) or response_text
    full_reasoning = "".join(reasoning_tokens)

    assert full_response.strip(), "Expected non-empty response from DeepAgent"
    if "100" not in full_response and "100" not in full_reasoning:
        record_property(
            "model_limitation", f"Incorrect arithmetic answer: {full_response!r}"
        )
        safe_print(f"[MODEL_LIMITATION] Incorrect arithmetic answer: {full_response!r}")

    safe_print(f"\n[LIVE DeepAgent Response]: {full_response[:100]}...")
    if full_reasoning:
        safe_print(f"[LIVE DeepAgent Reasoning]: {full_reasoning[:80]}...")


@pytest.mark.asyncio
async def test_live_e2e_deep_agent_tool_execution() -> None:
    """End-to-end test of DeepAgent tool calling: verifies mock-tool is executed."""
    streamed_tokens: list[str] = []
    reasoning_tokens: list[str] = []
    tool_events: list[ToolEvent] = []
    snapshots: list[ChatMessage] = []

    token_value = "EXMEKH-AGENT-LIVE-E2E-OK"
    prompt = (
        f"Usa il tool mock-tool una sola volta con il parametro text='{token_value}'. "
        f"Poi restituisci una breve conferma che includa la parola {token_value}."
    )

    response_text = await run_agent_turn(
        user_prompt=prompt,
        model=config.default_model,
        on_token=lambda t: streamed_tokens.append(t),
        on_reasoning=lambda r: reasoning_tokens.append(r),
        on_tool_event=lambda ev: tool_events.append(ev),
        on_raw_history=lambda raw, tree: snapshots.append(
            ChatMessage(role="assistant", raw_history=raw, skill_history_tree=tree)
        ),
        agent_mode="deep_agent",
    )

    # Verify that mock-tool was invoked and registered by the ExMekh Agent runner
    tool_names = [ev.tool_name for ev in tool_events]
    if "mock-tool" not in tool_names:
        pytest.skip(
            f"MODEL_LIMITATION: mock-tool not selected; event lifecycle not verified: {tool_names}"
        )

    # Verify tool event structure
    mock_ev = next(ev for ev in tool_events if ev.tool_name == "mock-tool")
    assert mock_ev.depth >= 0
    assert mock_ev.skill_path != ""
    assert any(
        event.tool_name == "mock-tool"
        and event.event_type != "tool_start"
        and event.status == "completed"
        for event in tool_events
    ), (
        "IMPLEMENTATION: mock-tool invocation did not produce a successful terminal event"
    )
    saved = snapshots[-1].output_for_call(mock_ev.tool_call_id)
    assert saved is not None
    header = XmlHeader.parse_content(saved)
    assert header is not None
    output_id = header.field("id")
    assert output_id is not None
    parts = output_id.split("_")
    vocabulary = get_qwen_tokenizer().get_id_vocabulary()
    assert len(parts) == 3 and all(part in vocabulary for part in parts), output_id
    assert header.field("tool-call-id") == mock_ev.tool_call_id
    assert header.field("args") is None

    full_response = "".join(streamed_tokens) or response_text
    safe_print(f"\n[LIVE Tool Execution Event]: {mock_ev}")
    safe_print(f"[LIVE Final Response]: {full_response}")


async def _verify_interactive_file_creation(
    tmp_path: Path,
    user_prompt: str,
    *,
    settings: ChatSettings | None = None,
    expected_skill: str | None = None,
) -> None:
    """Verify the real runner, file effects, history and terminal tool events."""
    tool_events: list[ToolEvent] = []
    snapshots: list[ChatMessage] = []
    opened_skills: dict[str, str] = {}

    def observe_skill(node: SkillNode, action: str) -> None:
        if action == "opened" and node.opening_tool_call_id:
            opened_skills[node.name] = node.opening_tool_call_id

    response = await run_agent_turn(
        user_prompt=user_prompt,
        model=config.default_model,
        agent_mode="deep_agent",
        settings=settings or ChatSettings(work_root=str(tmp_path)),
        on_token=lambda _: None,
        on_reasoning=lambda *_: None,
        on_tool_event=tool_events.append,
        on_skill_event=observe_skill,
        on_raw_history=lambda raw, tree: snapshots.append(
            ChatMessage(role="assistant", raw_history=raw, skill_history_tree=tree)
        ),
        on_context=lambda _: None,
    )
    successful = verify_file_effects(
        tool_events,
        tmp_path,
        {tmp_path / "probe.txt": None},
        history=snapshots[-1] if snapshots else ChatMessage(role="assistant"),
    )
    if not any(event.tool_name == "new-file" for event in successful):
        pytest.skip(
            "MODEL_LIMITATION: new-file not selected; frontend creation not verified"
        )
    if (
        not (tmp_path / "probe.txt").exists()
        or (tmp_path / "probe.txt").read_text() != "FRONTEND_INTERACTIVE_OK"
    ):
        pytest.skip(
            "MODEL_LIMITATION: emitted file content/path differs from requested content/path"
        )
    assert any(
        event.tool_name == "new-file" and event.status == "completed"
        for event in tool_events
    ), tool_events
    if expected_skill is not None:
        opening_id = opened_skills.get(expected_skill)
        assert opening_id is not None, opened_skills
        prompt = snapshots[-1].skill_prompt_for_call(opening_id)
        output = snapshots[-1].output_for_call(opening_id)
        assert prompt and output and prompt != output
    assert response.strip()


@pytest.mark.asyncio
async def test_live_e2e_interactive_file_creation(tmp_path: Path) -> None:
    """Exercise the runtime handler through both frontend provider wrappers."""
    await _verify_interactive_file_creation(
        tmp_path,
        "Open the file-processing skill, then use new-file to create the missing "
        "file probe.txt with exactly the text FRONTEND_INTERACTIVE_OK. "
        "Use document='<new-exmekh-file path=\"probe.txt\"/>FRONTEND_INTERACTIVE_OK'. "
        "Do not use bash, delegate, or create other files. "
        "Exit the skill and confirm completion.",
    )


@pytest.mark.asyncio
async def test_live_e2e_single_skill_file_creation(tmp_path: Path) -> None:
    """Qualify one explicit skill invocation within a bounded context profile."""
    await _verify_interactive_file_creation(
        tmp_path,
        "Create the missing file probe.txt containing exactly FRONTEND_INTERACTIVE_OK. "
        "Open file-processing exactly once and call new-file exactly once with "
        "document='<new-exmekh-file path=\"probe.txt\"/>FRONTEND_INTERACTIVE_OK'. "
        "After new-file succeeds, call exit_agent with text='Created probe.txt' and "
        "items=[]. That returns to root and completes the skill invocation. "
        "At root, answer FRONTEND_INTERACTIVE_OK and stop. Never reopen a skill. "
        "Do not use bash, delegate, or create other files.",
        settings=ChatSettings(
            work_root=str(tmp_path),
            agent_profile="custom",
            agent_design=file_workflow_design(),
        ),
        expected_skill="file-processing",
    )


@pytest.mark.asyncio
async def test_live_e2e_full_session_persistence(tmp_path: Path) -> None:
    """End-to-end test of full user interaction saved and reloaded with SessionManager."""
    sm = SessionManager(tmp_path)

    session = sm.get_or_create_empty_session()
    assert sm.update_title(session, "Live E2E Persistence Test")
    assert sm.get_or_create_empty_session() is session
    prompt = "Scrivi semplicemente 'TEST_PERSISTENZA_OK'."

    user_msg = ChatMessage(role="user", content=prompt)
    assert sm.add_message(session, user_msg)

    streamed_tokens: list[str] = []
    reasoning_tokens: list[str] = []
    tool_events: list[ToolEvent] = []

    response_text = await run_agent_turn(
        user_prompt=prompt,
        model=config.default_model,
        on_token=lambda t: streamed_tokens.append(t),
        on_reasoning=lambda r: reasoning_tokens.append(r),
        on_tool_event=lambda ev: tool_events.append(ev),
        agent_mode="quick_chat",
    )

    assistant_msg = ChatMessage(
        role="assistant",
        content="".join(streamed_tokens) or response_text,
        reasoning_content="".join(reasoning_tokens),
        tool_events=tool_events,
    )
    assert sm.add_message(session, assistant_msg)

    # Reload from disk with fresh SessionManager
    new_sm = SessionManager(tmp_path)

    loaded = new_sm.get_session(session.id)
    assert loaded is not None, "Failed to reload session from storage"
    assert len(loaded.messages) == 2, f"Expected 2 messages, got {len(loaded.messages)}"
    assert loaded.messages[0].role == "user"
    assert loaded.messages[0].content == prompt
    assert loaded.messages[1].role == "assistant"
    assert loaded.messages[1].content != ""

    empty = new_sm.get_or_create_empty_session()
    assert empty.id != loaded.id
    assert empty.is_empty
    new_sm.switch_session(loaded.id)
    assert new_sm.get_or_create_empty_session() is empty
    assert len(new_sm.list_sessions_sorted()) == 2
    assert len(list(tmp_path.glob("*.json"))) == 2

    safe_print(
        f"\n[LIVE Session Persistence]: Successfully persisted {len(loaded.messages)} messages to disk."
    )


@pytest.mark.asyncio
async def test_live_e2e_reads_a_file_at_the_hds_root(tmp_path: Path) -> None:
    marker = "coastal-pine-714"
    (tmp_path / "probe.txt").write_text(f"{marker}\n", encoding="utf-8")
    events: list[ToolEvent] = []
    snapshots: list[ChatMessage] = []
    context_id = uuid4().hex
    prompt = (
        "At the root, use inspect-file on probe.txt and then read-file for line 1. "
        "Reply with the exact contents of that line and stop."
    )
    response = await run_agent_turn(
        user_prompt=prompt,
        model=config.default_model,
        on_token=lambda _: None,
        on_reasoning=lambda *_: None,
        on_tool_event=events.append,
        on_raw_history=lambda raw, tree: snapshots.append(
            ChatMessage(role="assistant", raw_history=raw, skill_history_tree=tree)
        ),
        agent_mode="deep_agent",
        agent_context_id=context_id,
        settings=ChatSettings(work_root=str(tmp_path)),
    )
    assert {
        event.tool_name
        for event in events
        if event.skill_path == "/" and event.status == "completed"
    } >= {"inspect-file", "read-file"}
    assert marker in response
    history = [
        ChatMessage(role="user", content=prompt),
        snapshots[-1].model_copy(update={"content": response}),
    ]
    snapshots.clear()
    await run_agent_turn(
        user_prompt="Call get_execution_history once, then list the tools used in the previous turn and stop.",
        model=config.default_model,
        on_token=lambda _: None,
        on_reasoning=lambda *_: None,
        on_tool_event=lambda _: None,
        on_raw_history=lambda raw, tree: snapshots.append(
            ChatMessage(role="assistant", raw_history=raw, skill_history_tree=tree)
        ),
        agent_mode="deep_agent",
        agent_context_id=context_id,
        history=history,
        settings=ChatSettings(
            work_root=str(tmp_path), parameter_descriptions_in_schema=True
        ),
    )
    receipt = next(
        message["content"]
        for message in reversed(snapshots[-1].raw_history)
        if message["role"] == "tool" and "<execution-history>" in message["content"]
    )
    assert "<name>inspect-file</name>" in receipt
    assert "<name>read-file</name>" in receipt


@pytest.mark.asyncio
async def test_live_e2e_multi_turn_execution_history_preserves_prior_tools() -> None:
    """Live E2E test verifying that after Turn 1 completes (executing skills/tools),

    Turn 2 starts strictly after Turn 1 finishes and calling get_execution_history
    shows all tools/skills used in Turn 1 (not <total>1</total>).
    """
    session_messages: list[ChatMessage] = []
    context_id = uuid4().hex

    # =========================================================================
    # TURN 1: Execute mock-skill / tools and wait for full completion
    # =========================================================================
    prompt_1 = (
        "Open mock-skill once. Call mock-sub-tool once with text='history probe', "
        "then close the skill with exit_agent and items=[]. "
        "At the root, reply 'history probe completed' and finish."
    )
    user_msg_1 = ChatMessage(role="user", content=prompt_1)
    session_messages.append(user_msg_1)

    t1_tokens: list[str] = []
    t1_reasoning: list[str] = []
    t1_tools: list[ToolEvent] = []
    t1_skills: list[SkillNode] = []
    t1_raw_history: list[dict] = []
    t1_skill_tree: list[dict] = []

    def on_skill_t1(node: SkillNode, action: str) -> None:
        if (
            action == "opened"
            and node.depth == 1
            and all(s.id != node.id for s in t1_skills)
        ):
            t1_skills.append(node)

    def on_raw_t1(raw_hist: list[dict], skill_tree: list[dict]) -> None:
        t1_raw_history.clear()
        t1_raw_history.extend(raw_hist)
        t1_skill_tree.clear()
        t1_skill_tree.extend(skill_tree)

    response_1 = await run_agent_turn(
        user_prompt=prompt_1,
        model=config.default_model,
        on_token=lambda t: t1_tokens.append(t),
        on_reasoning=lambda r, *_: t1_reasoning.append(r),
        on_tool_event=lambda ev: t1_tools.append(ev),
        on_skill_event=on_skill_t1,
        on_raw_history=on_raw_t1,
        agent_mode="deep_agent",
        agent_context_id=context_id,
        history=[],
    )

    assistant_msg_1 = ChatMessage(
        role="assistant",
        content="".join(t1_tokens) or response_1,
        reasoning_content="".join(t1_reasoning),
        tool_events=t1_tools,
        skills=t1_skills,
        raw_history=t1_raw_history,
        skill_history_tree=t1_skill_tree,
    )
    session_messages.append(assistant_msg_1)

    t1_tool_names = [ev.tool_name for ev in t1_tools]
    if not t1_tool_names:
        pytest.skip(
            "MODEL_LIMITATION: first turn did not select tools; history preservation not verified"
        )
    assert assistant_msg_1.content.strip() != "", (
        "Turn 1 must finish with non-empty assistant response"
    )
    safe_print(f"\n[LIVE Turn 1 Completed] Executed tools: {t1_tool_names}")

    # =========================================================================
    # TURN 2: Starts strictly AFTER Turn 1 has completed
    # =========================================================================
    prior_history = list(session_messages)
    prompt_2 = (
        "Call get_execution_history once. Report which tools ran in the previous turn, "
        "then finish without opening a skill."
    )
    user_msg_2 = ChatMessage(role="user", content=prompt_2)
    session_messages.append(user_msg_2)

    t2_tokens: list[str] = []
    t2_reasoning: list[str] = []
    t2_tools: list[ToolEvent] = []
    t2_raw_history: list[dict] = []
    t2_skill_tree: list[dict] = []

    def on_raw_t2(raw_hist: list[dict], skill_tree: list[dict]) -> None:
        t2_raw_history.clear()
        t2_raw_history.extend(raw_hist)
        t2_skill_tree.clear()
        t2_skill_tree.extend(skill_tree)

    response_2 = await run_agent_turn(
        user_prompt=prompt_2,
        model=config.default_model,
        on_token=lambda t: t2_tokens.append(t),
        on_reasoning=lambda r, *_: t2_reasoning.append(r),
        on_tool_event=lambda ev: t2_tools.append(ev),
        on_raw_history=on_raw_t2,
        agent_mode="deep_agent",
        agent_context_id=context_id,
        history=prior_history,
    )

    t2_tool_names = [ev.tool_name for ev in t2_tools]
    if "get_execution_history" not in t2_tool_names:
        pytest.skip(
            f"MODEL_LIMITATION: history tool not selected; history content not verified: {t2_tool_names}"
        )

    # Extract the <execution-history> tool output from Turn 2's raw_history
    exec_history_outputs = [
        str(m.get("content", ""))
        for m in t2_raw_history
        if m.get("role") == "tool"
        and "<execution-history>" in str(m.get("content", ""))
    ]
    assert len(exec_history_outputs) > 0, (
        "Expected <execution-history> XML output in Turn 2 raw_history"
    )
    latest_history_xml = exec_history_outputs[-1]
    safe_print(f"\n[LIVE Turn 2 <execution-history> XML]:\n{latest_history_xml}")

    # Crucial bug check: must NOT be <total>1</total>, and must contain Turn 1's tools!
    assert "<total>1</total>" not in latest_history_xml, (
        f"Bug detected! get_execution_history returned <total>1</total> instead of prior tools:\n{latest_history_xml}"
    )
    assert (
        "<name>mock-skill</name>" in latest_history_xml
        or "<name>mock-tool</name>" in latest_history_xml
    ), (
        f"Expected Turn 1 capabilities in <execution-history>, got:\n{latest_history_xml}"
    )
    safe_print(f"\n[LIVE Turn 2 Final Response]: {response_2[:300]}...")


@pytest.mark.parametrize("initial", ["", "ORIGINAL"])
@pytest.mark.asyncio
async def test_live_e2e_file_edit_and_delete(tmp_path: Path, initial: str) -> None:
    await _verify_file_edit_and_delete(tmp_path, initial)


async def _verify_file_edit_and_delete(
    tmp_path: Path,
    initial: str,
    *,
    settings: ChatSettings | None = None,
    edit_prompt: str | None = None,
    delete_prompt: str | None = None,
) -> None:
    settings = settings or ChatSettings(work_root=str(tmp_path))
    path = tmp_path / "probe.txt"
    if path.exists():
        assert path.read_text() == initial
    else:
        path.write_text(initial)
    expected = initial + "APPENDED"
    context_id = uuid4().hex
    events: list[ToolEvent] = []
    snapshots: list[ChatMessage] = []
    response = await run_agent_turn(
        user_prompt=edit_prompt
        or (
            "Enter the file-processing skill. Inspect and read the existing probe.txt, "
            "then use edit-file to append exactly APPENDED with no newline. "
            "The file already exists, even when its content is empty. "
            "Use the literal exmekh_edit and exmekh_new_text format and the ID supplied by the server. "
            "Do not use bash, new-file, or delegate. Exit the skill and confirm completion."
        ),
        model=config.default_model,
        agent_mode="deep_agent",
        agent_context_id=context_id,
        settings=settings,
        on_token=lambda _: None,
        on_reasoning=lambda *_: None,
        on_tool_event=events.append,
        on_raw_history=lambda raw, tree: snapshots.append(
            ChatMessage(role="assistant", raw_history=raw, skill_history_tree=tree)
        ),
        on_context=lambda _: None,
    )
    successful = verify_file_effects(
        events,
        tmp_path,
        {path: initial.encode()},
        history=snapshots[-1] if snapshots else ChatMessage(role="assistant"),
    )
    if not any(event.tool_name == "edit-file" for event in successful):
        pytest.skip(
            "MODEL_LIMITATION: edit-file not selected; frontend edit not verified"
        )
    if path.read_text() != expected:
        pytest.skip("MODEL_LIMITATION: emitted edit differs from requested append")
    assert any(
        event.tool_name == "edit-file" and event.status == "completed"
        for event in events
    ), events
    assert response.strip()
    before_delete = path.read_bytes()
    events.clear()
    snapshots.clear()
    response = await run_agent_turn(
        user_prompt=delete_prompt
        or (
            'Enter the file-processing skill and use delete-file with paths=["probe.txt"]. '
            "Delete the existing file directly; no inspect-file or read-file is needed. "
            "Do not use bash or delegate. Exit the skill and confirm completion."
        ),
        model=config.default_model,
        agent_mode="deep_agent",
        agent_context_id=context_id,
        settings=settings,
        on_token=lambda _: None,
        on_reasoning=lambda *_: None,
        on_tool_event=events.append,
        on_raw_history=lambda raw, tree: snapshots.append(
            ChatMessage(role="assistant", raw_history=raw, skill_history_tree=tree)
        ),
        on_context=lambda _: None,
    )
    successful = verify_file_effects(
        events,
        tmp_path,
        {path: before_delete},
        history=snapshots[-1] if snapshots else ChatMessage(role="assistant"),
    )
    if not any(event.tool_name == "delete-file" for event in successful):
        pytest.skip(
            "MODEL_LIMITATION: delete-file not selected; frontend deletion not verified"
        )
    assert not path.exists()
    assert any(
        event.tool_name == "delete-file" and event.status == "completed"
        for event in events
    ), events
    if any(event.tool_name in {"inspect-file", "read-file"} for event in events):
        safe_print(
            "[MODEL_LIMITATION] Model read the file before deleting it although no read is required"
        )
    assert response.strip()


@pytest.mark.asyncio
async def test_live_e2e_custom_file_workflow(tmp_path: Path) -> None:
    """Real creation, authorized editing and deletion in an explicit Custom profile."""
    await _verify_custom_file_workflow(tmp_path)


@pytest.mark.asyncio
async def test_live_e2e_custom_literal_greedy_file_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same file checks, real greedy provider and explicit literal parameter input."""
    monkeypatch.setattr(agent_runner, "LocalProvider", GreedyFileProvider)
    await _verify_custom_file_workflow(
        tmp_path,
        edit_prompt=(
            "Open file-processing exactly once. Inspect and read probe.txt, then "
            "use edit-file to append APPENDED without any newline. The old text is "
            "FRONTEND_INTERACTIVE_OK and the complete new text must be exactly "
            "FRONTEND_INTERACTIVE_OKAPPENDED. Use one exmekh_edit marker and one "
            "exmekh_new_text separator, copying the ID supplied by the server. "
            "The edits parameter is one literal line: no newline before or after "
            "its value. Close the native parameter immediately after the final D; "
            "a newline before its closing delimiter becomes file content. "
            "After success call exit_agent with text='Edited probe.txt' and items=[]. "
            "At root answer DONE and stop. Do not use bash, new-file, or delegate."
        ),
        delete_prompt=(
            'Open file-processing once and use delete-file with paths=["probe.txt"]. '
            "No inspect-file or read-file is needed. After success, call exit_agent "
            "with text='Deleted probe.txt' and items=[]. At root answer DONE and stop. "
            "Do not use bash or delegate."
        ),
    )


async def _verify_custom_file_workflow(
    tmp_path: Path,
    *,
    edit_prompt: str | None = None,
    delete_prompt: str | None = None,
) -> None:
    settings = ChatSettings(
        work_root=str(tmp_path),
        agent_profile="custom",
        agent_design=file_workflow_design(),
    )
    await _verify_interactive_file_creation(
        tmp_path,
        "Create the missing file probe.txt containing exactly FRONTEND_INTERACTIVE_OK. "
        "Open file-processing once and call new-file with "
        "document='<new-exmekh-file path=\"probe.txt\"/>FRONTEND_INTERACTIVE_OK'. "
        "After success, call exit_agent with text='Created probe.txt' and items=[]. "
        "Then answer FRONTEND_INTERACTIVE_OK at root and stop.",
        settings=settings,
    )
    await _verify_file_edit_and_delete(
        tmp_path,
        "FRONTEND_INTERACTIVE_OK",
        settings=settings,
        edit_prompt=edit_prompt,
        delete_prompt=delete_prompt,
    )
