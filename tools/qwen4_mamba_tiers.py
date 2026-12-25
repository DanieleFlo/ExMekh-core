#!/usr/bin/env python3
"""Aggregate completed Qwen4 Mamba routing and residency measurements."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def summarize(path, frontier, windows):
    by_position = defaultdict(dict)
    completed = {}
    previous = 0
    for line in path.read_text().splitlines():
        if line.startswith("ds4-bench: prefill progress current="):
            current = int(line.split()[3].split("=")[1])
            completed[previous] = current
            previous = current
            continue
        if not line.startswith("ds4: Mamba tiers "):
            continue
        row = {
            key: tuple(map(int, value.split("/")))
            for key, value in (field.split("=", 1) for field in line.split()[3:])
        }
        position, = row["pos"]
        layer, = row["layer"]
        rows, = row["rows"]
        if position + rows <= frontier:
            if layer in by_position[position]:
                raise ValueError(f"{path}: repeated origin {position} layer {layer}")
            by_position[position][layer] = row
    if not completed:
        completed = {pos: pos + rows[39]["rows"][0] for pos, rows in by_position.items() if 39 in rows}
    last = sorted(pos for pos, end in completed.items() if end <= frontier)[-windows:]
    if not last or completed[last[-1]] != frontier:
        raise ValueError(f"{path}: no completed prefill window ending at {frontier}")
    rows = [row for pos in last for row in by_position[pos].values()]
    if not rows:
        raise ValueError(f"{path}: no predictions available before routing near {frontier}")

    def totals(key):
        return [sum(column) for column in zip(*(row[key] for row in rows))]

    def means(key):
        return [value / len(last) for value in totals(key)]

    first, all_events = totals("events")
    routed_per_token = rows[0]["events"][1] // rows[0]["rows"][0]
    complete_near = sum(min(120, completed[pos] - pos) for pos in last) * routed_per_token * 40
    complete_all = sum(completed[pos] - pos for pos in last) * routed_per_token * 40
    h2d, = totals("H2D")
    used, = totals("used")
    return {
        "frontier": frontier, "origins": last, "layers_per_origin": 40,
        "layers_with_predictions_by_origin": {pos: len(by_position[pos]) for pos in last},
        "recall_first_120": dict(zip((32, 64, 90), (n / first for n in totals("recall")))),
        "recall_whole_chunk": dict(zip((32, 64, 90), (n / all_events for n in totals("all")))),
        "usable_recall_first_120": dict(zip((32, 64, 90), (n / complete_near for n in totals("recall")))),
        "usable_recall_whole_chunk": dict(zip((32, 64, 90), (n / complete_all for n in totals("all")))),
        "tiers_order": ["ready_vram", "runtime_ram", "page_cache_ram", "file_miss"],
        "mean_catalogue_counts": means("catalog"),
        "mean_top_counts": {k: means(f"top{k}") for k in (32, 64, 90)},
        "h2d_bytes": h2d, "routed_h2d_bytes": used, "advised_file_bytes": totals("advice")[0],
        "submitted_ram_read_bytes": totals("ram_read")[0],
        "layers_with_staging": sum(bool(row["stage"][0]) for row in rows),
        "layers_ready_at_route": totals("ready")[0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--frontier", type=int, action="append", required=True)
    parser.add_argument("--windows", type=int, default=4)
    args = parser.parse_args()
    if args.windows <= 0 or any(frontier <= 0 for frontier in args.frontier):
        parser.error("windows and frontiers must be positive")
    print(json.dumps([summarize(args.log, f, args.windows) for f in args.frontier], indent=2))


if __name__ == "__main__":
    main()
