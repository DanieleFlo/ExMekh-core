"""Shared display text for live inference timing."""

from exmekh_agent.exmekh_bridge.models.inference_timing import InferenceTiming
from exmekh_agent.ui.resources import presentation_config, ui_text
from exmekh_agent.utils.formatting import format_duration

TIMING_LABEL_CLASSES = presentation_config("controls/chat_view")[
    "start_assistant_stream.classes.message_time_text_10px_font_mono_self_end"
]


def format_inference_timing(seconds: float, timing: InferenceTiming | None) -> str:
    duration = format_duration(seconds)
    if timing is None:
        return duration

    phase = ui_text(
        "chat.chat_view.starting_tool_call"
        if timing.awaiting_tool
        else f"chat.chat_view.timing_{timing.phase}"
    )
    if timing.percent is not None:
        phase = ui_text(
            "chat.chat_view.timing_percentage", phase=phase, percent=timing.percent
        )
    if timing.tokens_per_second is not None:
        phase = ui_text(
            "chat.chat_view.timing_rate", phase=phase, rate=timing.tokens_per_second
        )
    return ui_text(
        "chat.chat_view.timing_with_duration", timing=phase, duration=duration
    )
