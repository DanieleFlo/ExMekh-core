"""Defaults and limits for the words suggested while a message is typed."""

from exmekh_agent.config.catalogs import message, settings

DEFAULTS = settings("input_suggestions")
LIMITS: dict[str, tuple[int, int]] = {
    name: (low, high) for name, (low, high) in DEFAULTS["limits"].items()
}


def validate_limit(name: str, value: object) -> None:
    low, high = LIMITS[name]
    if type(value) is not int or not low <= value <= high:
        raise ValueError(
            message(
                "configuration.invalid_input_suggestion_limit",
                name=name,
                low=low,
                high=high,
            )
        )
