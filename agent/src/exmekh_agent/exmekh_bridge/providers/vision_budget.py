"""Count projected visual positions from ordered provider image parts."""

from functools import lru_cache
from math import ceil, floor, sqrt

from exmekh_lib.core.models.user_message import FilesUserMessage, UserMessage
from PIL import Image

from exmekh_agent.config.provider import (
    DEFAULT_QWEN_IMAGE_MAX_TOKENS,
    QWEN_IMAGE_MIN_TOKENS,
)


@lru_cache(maxsize=256)
def qwen_image_tokens(width: int, height: int, max_tokens: int) -> int:
    """Mirror ds4_image_qwen3vl_plan in merged units of 32 × 32 pixels."""
    patch = 32
    grid_width = max(1, round(width / patch))
    grid_height = max(1, round(height / patch))
    if grid_width * grid_height > max_tokens:
        scale = sqrt(width * height / (max_tokens * patch**2))
        grid_width = max(1, floor(width / scale / patch))
        grid_height = max(1, floor(height / scale / patch))
    elif grid_width * grid_height < QWEN_IMAGE_MIN_TOKENS:
        scale = sqrt(QWEN_IMAGE_MIN_TOKENS * patch**2 / (width * height))
        grid_width = ceil(width * scale / patch)
        grid_height = ceil(height * scale / patch)
    return grid_width * grid_height


def estimated_user_content(
    message: UserMessage, *, qwen_max_tokens: int | None
) -> tuple[str, int]:
    """Return provider text and the estimated image tokens embedded in the prompt."""
    parts = []
    image_tokens = 0
    for part in message.iter_content_parts():
        if isinstance(part, Image.Image):
            if qwen_max_tokens is not None:
                positions = qwen_image_tokens(*part.size, qwen_max_tokens)
                parts.extend(
                    ("<|vision_start|>", "<|image_pad|>" * positions, "<|vision_end|>")
                )
                image_tokens += positions
            else:
                image_tokens += DEFAULT_QWEN_IMAGE_MAX_TOKENS + 2
        else:
            parts.append(
                part
                if isinstance(part, str)
                else UserMessage(FilesUserMessage([part])).message_dump()["content"]
            )
    return "".join(parts), image_tokens
