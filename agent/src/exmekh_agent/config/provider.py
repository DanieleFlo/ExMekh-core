"""Defaults and policy for provider."""

from exmekh_agent.config.catalogs import settings

DEFAULTS = settings("provider")

# DS4 Qwen image budgets used by older servers without model metadata.
DEFAULT_QWEN_IMAGE_MAX_TOKENS = 1024
QWEN_IMAGE_MIN_TOKENS = 64
QWEN_IMAGE_MAX_TOKEN_LIMIT = 16383
