"""Approval modes and defaults for the client Bash policy."""

from collections.abc import Sequence

TOOL_APPROVAL_MANUAL = "Manual"

TOOL_APPROVAL_ALL = "Approve All"

TOOL_APPROVAL_LLM = "Approve via LLM"

DEFAULT_TOOL_APPROVAL_MODE = TOOL_APPROVAL_MANUAL
TOOL_APPROVAL_MODES: list[str] = [
    TOOL_APPROVAL_MANUAL,
    TOOL_APPROVAL_ALL,
    TOOL_APPROVAL_LLM,
]

LEGACY_TOOL_APPROVAL_MODES: dict[str, str] = {
    "Manuale": TOOL_APPROVAL_MANUAL,
    "Approva tutto": TOOL_APPROVAL_ALL,
    "Approva da un LLM": TOOL_APPROVAL_LLM,
}

DEFAULT_SHELL_DENYLIST = (
    "--upload-file",
    "--post-file",
    "--data-binary @",
    "git push --mirror",
    # Published DashScope, Model Studio, and QwenCloud endpoints.
    "dashscope.aliyuncs.com",
    "dashscope-intl.aliyuncs.com",
    "dashscope-us.aliyuncs.com",
    "maas.aliyuncs.com",
    "maas.qwencloudapi.com",
    "maas.qianwenaiapi.com",
)


def normalize_shell_denylist(entries: Sequence[str]) -> tuple[str, ...]:
    """Trim blank lines and keep the first spelling of each literal fragment."""
    unique: dict[str, str] = {}
    for entry in entries:
        fragment = entry.strip()
        if fragment:
            unique.setdefault(fragment.casefold(), fragment)
    return tuple(unique.values())


def normalize_tool_approval_mode(mode: str | None) -> str:
    """Resolve saved legacy identifiers and use the manual default for unknown modes."""
    if mode in TOOL_APPROVAL_MODES:
        return mode
    return LEGACY_TOOL_APPROVAL_MODES.get(mode, DEFAULT_TOOL_APPROVAL_MODE)
