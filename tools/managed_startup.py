"""Estimate native startup from successful launches on this Core installation."""

import math
from dataclasses import dataclass
from statistics import median

SUITE_FEATURES = {"images", "embeddings"}
SAMPLE_COUNT = 5


@dataclass(frozen=True)
class _StartupSample:
    differences: tuple[bool, bool, int]
    duration: float
    phase_offsets: dict[str, float]

    def remaining_at(self, phase):
        offset = self.phase_offsets.get(phase)
        if type(offset) in {int, float} and 0 <= offset < self.duration:
            return self.duration - offset
        return None


class StartupEstimate:
    def __init__(self, jobs, profile, *, required_phases=()):
        candidates = []
        features = set(profile.get("features", ()))
        for job in reversed(tuple(jobs)):
            loaded = job.get("loaded_profile") or {}
            duration = job.get("native_load_seconds")
            if (
                job.get("state") != "completed"
                or type(duration) not in {int, float}
                or not math.isfinite(duration)
                or duration <= 0
                or loaded.get("model_id") != profile["model_id"]
                or loaded.get("mode_id") != profile["mode_id"]
            ):
                continue
            previous = set(loaded.get("features", ()))
            # The suite starts its own loaders. A text-only sample misses that cost.
            if previous & SUITE_FEATURES != features & SUITE_FEATURES:
                continue
            offsets = job.get("native_phase_offsets")
            offsets = offsets if isinstance(offsets, dict) else {}
            if not all(phase in offsets for phase in required_phases):
                continue
            candidates.append(
                _StartupSample(
                    differences=(
                        ("vision" in previous) != ("vision" in features),
                        loaded.get("mtp") != profile.get("mtp"),
                        abs(
                            loaded.get("context_tokens", 0) - profile["context_tokens"]
                        ),
                    ),
                    duration=duration,
                    phase_offsets=offsets,
                )
            )
        candidates.sort(key=lambda item: item.differences)
        best = candidates[0].differences[:2] if candidates else None
        self._samples = [item for item in candidates if item.differences[:2] == best][
            :SAMPLE_COUNT
        ]
        self._phase = None
        self._offsets = {}

    def record(self, phase, elapsed):
        if phase is not None and phase not in self._offsets:
            self._phase = phase
            self._offsets[phase] = elapsed

    @property
    def phase_offsets(self):
        return dict(self._offsets)

    def remaining(self, elapsed):
        if not self._samples:
            return None, False
        total = median(sample.duration for sample in self._samples)
        remaining = total - elapsed
        if self._phase is not None:
            measured = [
                seconds
                for sample in self._samples
                if (seconds := sample.remaining_at(self._phase)) is not None
            ]
            if measured:
                remaining = median(measured) - (elapsed - self._offsets[self._phase])
        if remaining <= 0:
            return None, True
        return math.ceil(remaining), False
