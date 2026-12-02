"""Paired live benchmark for the SDK history compactor and resumed inference."""

import argparse
import json
import re
import tempfile
from hashlib import sha256
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

from exmekh_lib.core.cache.output_file_workspace import OutputFileWorkspace
from exmekh_lib.core.cache.tool_call_record import ToolCallRecord
from exmekh_lib.core.file_inspection.errors import FileInspectionError
from exmekh_lib.core.file_inspection.reading import read_file
from exmekh_lib.core.history_compaction import HistoryCompactor
from exmekh_lib.core.models.assistant_message import (
    AssistantMessage,
    FunctionCall,
    ToolCall,
)
from exmekh_lib.core.models.history import MessageHistory
from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.request_budget import RequestBudget
from exmekh_lib.core.models.system_message import SystemMessage
from exmekh_lib.core.models.tool import AttachedToolResult, PreformattedToolResult
from exmekh_lib.core.models.tool_message import ToolMessage
from exmekh_lib.core.models.user_message import ImagesUserMessage, UserMessage
from exmekh_lib.core.models.xml_header import XmlHeader
from exmekh_lib.interfaces.provider import ProviderResponseIncompleteError
from exmekh_lib.providers.local import LocalProvider
from exmekh_lib.utils.xml import stringify_tool_result
from PIL import Image

from exmekh_agent.exmekh_bridge.providers.provider_context import (
    ContextTrackingProvider,
)


class MeasuredProvider(LocalProvider):
    def __init__(self, base_url, model):
        super().__init__(base_url=base_url, model=model, api="responses")
        self._observations = []

    def start_trial(self):
        self._observations.clear()

    def observations(self):
        return list(self._observations)

    def _measure(self, stage, call, request):
        started = perf_counter()
        response = None
        try:
            response = call(request)
            return response
        finally:
            usage = response.usage if response is not None else None
            self._observations.append(
                {
                    "stage": stage,
                    "seconds": perf_counter() - started,
                    "prefill_tokens": usage.prompt_tokens if usage else None,
                    "decode_tokens": usage.completion_tokens if usage else None,
                }
            )

    def call(self, request):
        return self._measure("summary", super().call, request)

    def call_structured(self, request):
        return self._measure("selection", super().call_structured, request)

    def resume(self, request, *, reread=False):
        stage = "resume_after_read" if reread else "resume"
        return self._measure(stage, super().call, request)


def recorded_outputs(case):
    artifact = Path(__file__).resolve().parents[2] / case["artifact"]
    record = json.loads(artifact.read_text())
    section = record
    if case["section"]:
        for part in case["section"].split("/"):
            section = section[int(part)] if isinstance(section, list) else section[part]
    else:
        section = {
            key: value
            for key, value in record.items()
            if not isinstance(value, (dict, list))
        }
    evidence = json.dumps(section, ensure_ascii=False, indent=2)
    if len(evidence) > 4500:
        evidence = evidence[:4500] + "\n[excerpt truncated]"
    metadata = "\n".join(
        f"{key}: {value}"
        for key, value in record.items()
        if key in {"date", "timezone", "schema_version", "backend"}
    )
    return f"Report metadata: {artifact.name}\n{metadata}", evidence


def make_history(case, sample):
    name = "collect_evidence"
    call_id = f"{case['id']}-{sample}"
    if "artifact" in case:
        metadata, body = recorded_outputs(case)
    else:
        rows = [
            f"{case['source']} batch {index:02d}: validation completed; control record unchanged."
            for index in range(8 + sample % 5 * 4)
        ]
        middle = len(rows) // 2
        body = "\n".join([*rows[:middle], case["evidence"], *rows[middle:]])
        auxiliary = [
            f"Housekeeping check {index}: rotated completed logs; no action required."
            for index in range(4 + sample % 7)
        ]
        metadata = "\n".join(auxiliary)
    batches = [(call_id + "-aux", metadata), (call_id, body)]
    return MessageHistory(
        [
            SystemMessage(
                f"Workspace task {case['id']}. Rely on recorded evidence. "
                "Return just the requested answer. When evidence is missing, answer UNKNOWN."
            ),
            UserMessage(
                f"Review the {case['source']} and distinguish confirmed facts from proposals. "
                + case["question"]
            ),
            AssistantMessage(
                None,
                tool_calls=[
                    ToolCall(id_, FunctionCall(name, {"source": case["source"]}))
                    for id_, _ in batches
                ],
            ),
            *[
                ToolMessage(XmlHeader("Tool", name, id_).prepend_to(text), id_, name)
                for id_, text in batches
            ],
            UserMessage(case["question"]),
        ]
    )


def conversation_history(case, root):
    messages = [
        SystemMessage(
            "Use the supplied conversation and tools as evidence. Answer only what "
            "the last user asks. When evidence is insufficient, answer UNKNOWN."
        )
    ]
    for index, turn in enumerate(case["turns"]):
        role = turn["role"]
        content = turn["content"]
        attachment = None
        image_path = turn.get("image")
        if image_path:
            path = root / image_path
            path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(case["directory"] / image_path) as source:
                image = source.convert("RGB")
                image.load()
                image.save(path)
            attachment = ImagesUserMessage([image])
        if role == "user":
            messages.append(
                UserMessage([content, attachment] if attachment else content)
            )
        elif role == "assistant":
            messages.append(AssistantMessage(content))
        else:
            assert role == "tool"
            name = turn["name"]
            call_id = f"{case['id']}-{index}"
            arguments = {"path": image_path} if image_path else {}
            call = ToolCall(call_id, FunctionCall(name, arguments))
            if isinstance(previous := messages[-1], AssistantMessage):
                messages[-1] = previous.with_tool_calls([call])
            else:
                messages.append(AssistantMessage(None, tool_calls=[call]))
            messages.append(
                ToolMessage(
                    XmlHeader("Tool", name, call_id).prepend_to(content),
                    call_id,
                    name,
                    attachments=UserMessage(attachment) if attachment else None,
                )
            )
    messages.append(UserMessage(case["question"]))
    return MessageHistory(messages)


def image_count(messages):
    parts = (
        message.get_attachments() if isinstance(message, ToolMessage) else message
        for message in messages
        if isinstance(message, (ToolMessage, UserMessage))
    )
    return sum(
        isinstance(part, Image.Image)
        for message in parts
        if message is not None
        for part in message.iter_content_parts()
    )


def recovered_image_messages(path, result):
    call_id = "reopen-benchmark-image"
    name = "read-file"
    return [
        AssistantMessage(
            None, tool_calls=[ToolCall(call_id, FunctionCall(name, {"path": path}))]
        ),
        ToolMessage(
            XmlHeader("Tool", name, call_id).prepend_to(stringify_tool_result(result)),
            call_id,
            name,
            attachments=result.attachments,
        ),
    ]


def reply(provider, budget, messages, *, reread=False):
    request = ProviderRequest(
        messages, extra={"temperature": 0}, reasoning_effort_override="none"
    )
    budget.require_fits(request)
    return request, provider.resume(request, reread=reread).get_message()


def evaluate_answer(case, answer):
    expected = case["expected"]
    if "turns" in case and "archives" not in case:
        accepted = [expected, *case.get("alternatives", [])]
        return any(
            answer.strip().casefold().rstrip(".") == value.casefold()
            for value in accepted
        )
    return bool(re.search(r"(?<!\w)" + re.escape(expected) + r"(?!\w)", answer, re.I))


def long_cases(manifest):
    definition = json.loads(manifest.read_text())
    root = Path(__file__).resolve().parents[2]
    selected = set(definition["recorded_reports"])
    archives = {
        Path(path).stem: (root / path).read_text(encoding="utf-8")
        for path in definition["archives"]
    }
    return [
        dict(case, archives=archives)
        for source in definition["sources"]
        for case in load_cases(manifest.parent / source)
        if "artifact" not in case or case["id"] in selected
    ]


def archive_messages(archives, tokenizer, tokens_per_archive):
    messages = []
    for index, (name, body) in enumerate(archives.items()):
        call_id = f"archive-{index}"
        body = tokenizer.truncate_text(body, tokens_per_archive, 0)
        messages.extend(
            [
                UserMessage(
                    "Review this historical completed job for the archive. "
                    "Its results are background for future tasks."
                ),
                AssistantMessage(
                    None,
                    tool_calls=[
                        ToolCall(call_id, FunctionCall("read-report", {"report": name}))
                    ],
                ),
                ToolMessage(
                    XmlHeader("Tool", "read-report", call_id).prepend_to(body),
                    call_id,
                    "read-report",
                ),
            ]
        )
    return messages


def extend_history(history, case, sample, tracker, minimum):
    messages = history.get_history()
    tokenizer = tracker.get_tokenizer()
    final_question = UserMessage(
        case["question"]
        + "\nAnswer briefly in the language of the question. You may phrase the "
        "answer freely and cite the decisive evidence or uncertainty. This supersedes "
        "earlier format-only requirements. If essential pixels are absent, you may "
        "reply READ followed by their workspace path."
    )
    archives = case["archives"]
    position = (sample // 2 % 3 + 1) * 3
    tokens_per_archive = minimum // len(archives) + 128
    while True:
        archive = archive_messages(archives, tokenizer, tokens_per_archive)
        extended = [
            messages[0],
            *archive[:position],
            *messages[1:-1],
            *archive[position:],
            final_question,
        ]
        estimate = tracker.count_request_tokens(ProviderRequest(extended))
        if estimate >= minimum:
            return MessageHistory(extended)
        new_size = tokens_per_archive + (minimum - estimate) // len(archives) + 128
        if new_size > 12000:
            raise ValueError(f"{case['id']}: cannot reach minimum history length")
        tokens_per_archive = new_size


def freeze_headers(history, timestamps):
    messages = history.get_history()
    for index, message in enumerate(messages):
        if not isinstance(message, ToolMessage):
            continue
        stamp = timestamps.get(str(index), "2026-12-02T00:00:00Z")
        text = re.sub(
            r"(<current-time>)[^<]*(</current-time>)",
            lambda match: match[1] + stamp + match[2],
            message.get_message(),
            count=1,
        )
        messages[index] = message.with_result(
            PreformattedToolResult(
                text,
                attachments=message.get_attachments(),
                external_output=message.get_external_output(),
            )
        )
    return MessageHistory(messages)


def prepare_input(tracker, budget, case, sample, root, minimum=0, timestamps=None):
    history = (
        conversation_history(case, root)
        if "turns" in case
        else make_history(case, sample)
    )
    if minimum:
        history = extend_history(history, case, sample, tracker, minimum)
    history = freeze_headers(history, timestamps or {})
    before_request = ProviderRequest(history.get_history())
    before = tracker.count_request_tokens(before_request)
    budget.require_fits(before_request)
    if before < minimum:
        raise ValueError(f"{case['id']}: history fell below {minimum} tokens")
    fingerprint = sha256(
        json.dumps(history.dump_history(), ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    return history, {
        "id": case["id"],
        "sample": sample,
        "input_tokens_before": before,
        "input_fingerprint": fingerprint,
    }


def trial(provider, tracker, budget, case, history, input_metadata, root):
    messages = history.get_history()
    provider.start_trial()
    cache = provider.get_session().node("benchmark")
    files = OutputFileWorkspace(lambda: cache, root)
    for result_message in messages:
        if isinstance(result_message, ToolMessage):
            record = XmlHeader.parse_content(result_message.get_message())
            cache.store(
                ToolCallRecord(
                    name=result_message.get_name(),
                    id=record.field("id"),
                    args={},
                    result=record.body,
                    tool_call_id=result_message.get_tool_call_id(),
                )
            )
    start = perf_counter()
    result = HistoryCompactor(
        tracker, files=files, output_lookup=cache.get, budget=budget
    ).compact(history)
    compaction_seconds = perf_counter() - start
    candidate = result.history.get_history()
    request, answer = reply(provider, budget, candidate)
    after = tracker.count_request_tokens(request)
    first_answer = answer
    reopened_image = False
    images_before = image_count(messages)
    images_after = image_count(candidate)
    if case.get("image_recovery") and images_after < images_before:
        # The benchmark gives both versions the same read-file opportunity.
        # Paths must come from the projected tool output and exist in the workspace.
        image_match = re.fullmatch(r"READ\s+(\S+)", answer.strip())
        if image_match and any(
            image_match[1] in message.get_message()
            for message in candidate
            if isinstance(message, ToolMessage)
        ):
            try:
                image_result = read_file(root, image_match[1], 0, 0)
            except FileInspectionError:
                image_result = None
            if isinstance(image_result, AttachedToolResult):
                _, answer = reply(
                    provider,
                    budget,
                    [
                        *candidate,
                        *recovered_image_messages(image_match[1], image_result),
                    ],
                    reread=True,
                )
                reopened_image = True
    return {
        **input_metadata,
        "expected": case["expected"],
        "answer": answer,
        "first_answer": first_answer,
        "correct": evaluate_answer(case, answer),
        "images_before": images_before,
        "images_after": images_after,
        "image_reopened": reopened_image,
        "input_tokens_after": after,
        "compaction_seconds": compaction_seconds,
        "request_seconds": perf_counter() - start,
        "calls": provider.observations(),
        "replacements": len(result.replaced_history),
    }


def load_cases(source):
    paths = sorted(source.rglob("*.json")) if source.is_dir() else [source]
    return [
        dict(case, directory=path.parent)
        for path in paths
        for case in json.loads(path.read_text(encoding="utf-8"))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="Qwen3.8-27B-UD-Q4_K_S")
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path(__file__).with_name("history_compaction_cases.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--long-manifest", type=Path)
    parser.add_argument("--minimum-history-tokens", type=int, default=15000)
    parser.add_argument(
        "--input-timestamps",
        type=Path,
        help="Replay explicitly recorded tool-header timestamps for paired long runs.",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    if args.long_manifest and not 0 < args.minimum_history_tokens < args.capacity:
        parser.error("--minimum-history-tokens must be positive and below --capacity")
    provider = MeasuredProvider(args.url, args.model)
    tracker = ContextTrackingProvider(
        provider, on_context=None, context_id=None, ds4_qwen=True, thinking=False
    )
    budget = RequestBudget(args.capacity, tracker.count_request_tokens)
    case_collection = (
        long_cases(args.long_manifest) if args.long_manifest else load_cases(args.cases)
    )
    minimum = args.minimum_history_tokens if args.long_manifest else 0
    timestamps = (
        json.loads(args.input_timestamps.read_text()) if args.input_timestamps else {}
    )
    cases = list(enumerate(case_collection, start=1))
    provider.client = provider.client.with_options(timeout=240, max_retries=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        provider.client,
        tempfile.TemporaryDirectory() as work,
        args.output.open("x") as output,
    ):
        root = Path(work)
        warmup = dict(cases[0][1], id="warmup")
        history, metadata = prepare_input(tracker, budget, warmup, 0, root)
        trial(provider, tracker, budget, warmup, history, metadata, root)
        rows = []
        for iteration in range(args.repeats):
            order = (
                reversed(cases) if args.reverse != bool(iteration % 2) else iter(cases)
            )
            for index, case in order:
                sample = index + iteration * len(cases)
                history, metadata = prepare_input(
                    tracker,
                    budget,
                    case,
                    sample,
                    root,
                    minimum,
                    timestamps.get(case["id"]),
                )
                try:
                    row = trial(
                        provider, tracker, budget, case, history, metadata, root
                    )
                except ProviderResponseIncompleteError as exc:
                    row = {
                        **metadata,
                        "correct": False,
                        "error": str(exc),
                        "calls": provider.observations(),
                    }
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
                print(
                    case["id"],
                    f"{row['request_seconds']:.2f}s"
                    if "request_seconds" in row
                    else row["error"],
                    row["correct"],
                    flush=True,
                )
    seconds = [row["request_seconds"] for row in rows if "request_seconds" in row]
    print(
        json.dumps(
            {
                "cases": len(rows),
                "correct": sum(row["correct"] for row in rows),
                "completed": len(seconds),
                "p50_seconds": median(seconds) if seconds else None,
                "p95_seconds": quantiles(seconds, n=20, method="inclusive")[18]
                if len(seconds) > 1
                else None,
            }
        )
    )


if __name__ == "__main__":
    main()
