#!/usr/bin/env python3
"""Read and validate the four-draft sidecar paired with a committed trace."""
from itertools import zip_longest
import struct

import numpy as np

STEPS, FUTURE, DIM, LAYERS, EXPERTS, TOP_K = 4, 40, 2048, 40, 256, 8
HEADER = struct.Struct("<8s7I")
SEQUENCE = struct.Struct("<II")
CYCLE = np.dtype([
    ("anchor", "<u4"), ("parent", "<u4"), ("steps", "<u4"), ("accepted", "<u4"),
    ("draft", "<i4", (STEPS,)), ("greedy", "<i4", (STEPS,)),
    ("hidden", "<f2", (STEPS, DIM)),
    ("routes", "u1", (STEPS, LAYERS, TOP_K)),
    ("weights", "<f2", (STEPS, LAYERS, TOP_K)),
])


def records_mtp4(path):
    """Yield the committed route weights and draft cycles for each sequence."""
    data = np.memmap(path, dtype=np.uint8, mode="r")
    expected = (b"DS4M4V1\0", 1, DIM, LAYERS, EXPERTS, TOP_K, STEPS, FUTURE)
    if len(data) < HEADER.size or HEADER.unpack_from(data) != expected:
        raise ValueError(f"{path}: invalid MTP4 header")
    offset = HEADER.size
    while offset < len(data):
        if len(data) - offset < SEQUENCE.size:
            raise ValueError(f"{path}: truncated MTP4 sequence header")
        rows, origins = SEQUENCE.unpack_from(data, offset)
        offset += SEQUENCE.size
        if rows > 1024 or origins != max(rows - FUTURE, 0):
            raise ValueError(f"{path}: incomplete or invalid future-40 coverage")
        weight_bytes = rows * LAYERS * TOP_K * 2
        end = offset + weight_bytes + origins * CYCLE.itemsize
        if end > len(data):
            raise ValueError(f"{path}: truncated MTP4 sequence")
        weights = np.ndarray((rows, LAYERS, TOP_K), dtype="<f2", buffer=data, offset=offset)
        cycles = np.ndarray((origins,), dtype=CYCLE, buffer=data, offset=offset + weight_bytes)
        yield weights, cycles
        offset = end


def future40(routes, weights, anchor):
    """Return all 40 labelled horizons relative to the last processed token."""
    horizon = slice(anchor + 1, anchor + 1 + FUTURE)
    ids = routes[horizon]
    scores = weights[horizon]
    if anchor < 0 or len(ids) != FUTURE or len(scores) != FUTURE:
        raise ValueError("the anchor does not have 40 committed future tokens")
    return ids, scores


def paired_mtp4(base_records, side):
    """Validate the join before a shard may be added to the manifest."""
    for normal, extended in zip_longest(base_records, records_mtp4(side)):
        if normal is None or extended is None:
            raise ValueError(f"{side}: base and MTP4 sequence counts differ")
        tokens, routes, draft, hidden = normal
        weights, cycles = extended
        anchors = np.arange(len(cycles))
        if (hidden is None or len(tokens) != len(weights) or not np.isfinite(weights).all()
                or not np.array_equal(cycles["anchor"], anchors)
                or not np.array_equal(cycles["parent"], tokens[anchors + 1])
                or not np.array_equal(cycles["draft"][:, 0], draft[anchors])
                or not np.array_equal(cycles["hidden"][:, 0], hidden[anchors])):
            raise ValueError(f"{side}: anchor and base stream disagree")
        steps = cycles["steps"]
        if np.any((steps < 1) | (steps > STEPS)):
            raise ValueError(f"{side}: invalid draft depth")
        valid = np.arange(STEPS) < steps[:, None]
        if (not np.isfinite(cycles["hidden"][valid]).all()
                or not np.isfinite(cycles["weights"][valid]).all()
                or np.any(cycles["draft"][valid] < 0) or np.any(cycles["greedy"][valid] < 0)):
            raise ValueError(f"{side}: invalid draft values")
        route_order = np.sort(cycles["routes"][valid], axis=-1)
        if np.any(route_order[..., 1:] == route_order[..., :-1]):
            raise ValueError(f"{side}: repeated draft route IDs")
        matching = valid & (cycles["draft"] == cycles["greedy"])
        accepted = np.cumprod(matching, axis=1).sum(axis=1)
        if not np.array_equal(accepted, cycles["accepted"]):
            raise ValueError(f"{side}: accepted prefix disagrees with draft verification")
        for step in range(STEPS):
            target = anchors + 2 + step
            same_prefix = valid[:, step] & (accepted >= step)
            if not np.array_equal(cycles["greedy"][same_prefix, step], tokens[target[same_prefix]]):
                raise ValueError(f"{side}: verification under the committed prefix differs at step {step + 1}")
            committed = accepted > step
            if (not np.array_equal(cycles["routes"][committed, step], routes[target[committed]])
                    or not np.array_equal(cycles["weights"][committed, step], weights[target[committed]])):
                raise ValueError(f"{side}: accepted draft routing differs at step {step + 1}")
        yield normal, extended
