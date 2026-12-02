"""Keep execution events ordered while retaining epoch timestamps for saved history."""

from time import monotonic, time

_EPOCH_OFFSET = time() - monotonic()


def execution_timestamp() -> float:
    return _EPOCH_OFFSET + monotonic()
