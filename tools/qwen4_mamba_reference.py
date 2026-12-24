"""Independent CPU oracle for the exported Qwen4 Mamba-2 SSD-L predictor.

Each input row is one absolute token position. The last row is the anchor
and the preceding 200 rows retain their positions, including masked holes.
"""

import numpy as np


def _linear(x, weights, name):
    return x @ weights[name + ".weight"].T + weights[name + ".bias"]


def _norm(x, weights, name):
    centered = x - x.mean(axis=-1, keepdims=True)
    return (centered / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + 1e-5)
            * weights[name + ".weight"] + weights[name + ".bias"])


def _sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def _silu(x):
    return x * _sigmoid(x)


def _softmax(x):
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def _ssd(x, weights, level):
    name = f"temporal.{level}"
    projected = _linear(_norm(x, weights, name + ".norm"), weights, name + ".project")
    gate, u, dt = np.split(projected, (1024, 2112), axis=-1)

    # The trained depthwise cross-correlation left-pads three samples.
    padded = np.pad(u, ((3, 0), (0, 0)))
    conv = np.broadcast_to(weights[name + ".conv.bias"], u.shape).copy()
    for tap in range(4):
        conv += padded[tap:tap + len(u)] * weights[name + ".conv.weight"][:, 0, tap]
    value, key, query = np.split(_silu(conv), (1024, 1056), axis=-1)

    value = value.reshape(len(x), 8, 128).transpose(1, 0, 2)
    dt = np.logaddexp(0.0, dt + weights[name + ".dt_bias"]).T
    accumulated = np.cumsum(-np.exp(weights[name + ".log_a"])[:, None] * dt, axis=-1)
    decay = np.exp(np.minimum(accumulated[:, :, None] - accumulated[:, None, :], 0))
    causal = np.tril(decay) * (query @ key.T)
    y = (causal @ (value * dt[:, :, None]) + value * weights[name + ".skip"][:, None, None])
    y = y.transpose(1, 0, 2).reshape(len(x), 1024) * _silu(gate)
    rms = np.sqrt((y * y).mean(axis=-1, keepdims=True) + np.finfo(np.float32).eps)
    return x + _linear(y / rms * weights[name + ".out.0.weight"], weights, name + ".out.1")


def _encode(weights, routes, route_visible, features, depths):
    """Return a single past-conditioned state, with no future routing input."""
    if routes.shape != (201, 40, 8) or routes.dtype != np.uint8:
        raise ValueError("Expected uint8 routes of shape [201, 40, 8]")
    if route_visible.shape != (201,) or route_visible.dtype != np.bool_:
        raise ValueError("Expected 201 route visibility flags")
    if features.shape != (201, 4, 2048) or features.dtype != np.float16:
        raise ValueError("Expected FP16 NextN features of shape [201, 4, 2048]")
    if (depths.shape != (201,) or not np.issubdtype(depths.dtype, np.integer)
            or (depths < 0).any() or (depths > 4).any() or depths[:-51].any()):
        raise ValueError("Expected depth 0 through 4 in at most the last 51 positions")
    bank = weights["table.weight"].reshape(40, 256, 64)
    layers = np.arange(40)[:, None]
    counts = np.zeros((40, 256), dtype=np.float32)
    latest = np.zeros_like(counts)
    observed = np.zeros((201, 512), dtype=np.float32)
    for t in np.flatnonzero(route_visible):
        ids = routes[t]
        if (np.diff(np.sort(ids, axis=-1).astype(np.int16), axis=-1) == 0).any():
            raise ValueError("A visible route contains duplicate IDs")
        pooled = bank[layers, ids].sum(axis=1).reshape(40 * 64)
        observed[t] = _linear(_norm(pooled, weights, "expert.0"), weights, "expert.1")
        counts[layers, ids] += 1
        latest[layers, ids] = t + 1
    for t in np.flatnonzero(depths):
        depth = depths[t]
        g = features[t, :depth].astype(np.float32)
        if not np.isfinite(g).all():
            raise ValueError("Non-finite NextN feature")
        x = _silu(_linear(_norm(g, weights, "shared.0"), weights, "shared.1"))
        x += weights["inner"][:depth]
        p = _softmax(_linear(x, weights, "pool")[:, 0])
        observed[t] += (x * p[:, None]).sum(axis=0)
    signals = np.stack((route_visible, depths > 0), axis=-1).astype(np.float32)
    observed += signals @ weights["signals.weight"].T
    patches = observed[:-1].reshape(25, 8, 512).mean(axis=1)
    current = (observed[-1] + weights["empty"])[None, :]
    z = np.concatenate((patches, current))
    for level in range(4):
        z = _ssd(z, weights, level)
    with np.errstate(divide="ignore"):
        base = np.log(counts + 16 * weights["prior"])
    recent = np.where(latest > 0, np.exp((latest - 201) / 16), 0)
    return z[-1], base, recent


def _logits(weights, bank, state, horizons, base, recent):
    query = _norm(state + weights["h.weight"][horizons, None, :], weights, "norm")
    dot = (query.transpose(1, 0, 2) @ bank.transpose(0, 2, 1)).transpose(1, 0, 2) / 8
    return (weights["strength"][horizons] * base + weights["gain"][horizons] * dot
            + weights["recent"][horizons] * recent + weights["bias"])


def _gru(weights, x, hidden):
    xi = x @ weights["cell.weight_ih"].T + weights["cell.bias_ih"]
    hi = hidden @ weights["cell.weight_hh"].T + weights["cell.bias_hh"]
    ir, iz, candidate_input = np.split(xi, 3)
    hr, hz, candidate_hidden = np.split(hi, 3)
    update = _sigmoid(iz + hz)
    candidate = np.tanh(candidate_input + _sigmoid(ir + hr) * candidate_hidden)
    return (1 - update) * candidate + update * hidden


def forecast(weights, routes, route_visible, features, depths, horizons):
    """Return FP32 logits ordered as [query, layer, expert] for 1-based horizons."""
    horizons = np.asarray(horizons)
    if (horizons.ndim != 1 or not horizons.size or not np.issubdtype(horizons.dtype, np.integer)
            or (horizons < 1).any() or (horizons > 120).any()):
        raise ValueError("Forecast horizons must be integers in 1..120")
    hidden, base, recent = _encode(weights, routes, route_visible, features, depths)
    horizons = horizons - 1
    bank = weights["table.weight"].reshape(40, 256, 64)
    result = np.empty((len(horizons), 40, 256), dtype=np.float32)
    for start in range(0, int(horizons.max()) + 1, 8):
        state = _linear(_norm(hidden, weights, "to_layers.0"), weights, "to_layers.1").reshape(40, 64)
        selected = horizons // 8 == start // 8
        if selected.any():
            result[selected] = _logits(weights, bank, state, horizons[selected], base, recent)
        if start + 8 <= horizons.max():
            boundary = np.array([start + 7])
            p = _softmax(_logits(weights, bank, state, boundary, base, recent)[0])
            expected = (p[:, None, :] @ bank).reshape(40 * 64)
            x = _linear(_norm(expected, weights, "expert.0"), weights, "expert.1")
            hidden = _gru(weights, x, hidden)
    return result


def rank_experts(scores, top_k):
    return np.argsort(-scores, axis=-1, kind="stable")[..., :top_k]
