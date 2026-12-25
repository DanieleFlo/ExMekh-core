#!/usr/bin/env python3
"""Aggregate completed Qwen4 Mamba routing and residency measurements."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def summarize(path, frontier, windows):
    by_position = defaultdict(dict)
    for line in path.read_text().splitlines():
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
    complete = {pos: rows for pos, rows in by_position.items() if set(rows) == set(range(40))}
    last = sorted(complete)[-windows:]
    if not last or last[-1] + complete[last[-1]][0]["rows"][0] != frontier:
        raise ValueError(f"{path}: no complete observed window ending at {frontier}")
    rows = [row for pos in last for row in complete[pos].values()]

    def totals(key):
        return [sum(column) for column in zip(*(row[key] for row in rows))]

    def means(key):
        return [value / len(last) for value in totals(key)]

    first, all_events = totals("events")
    h2d, = totals("H2D")
    used, = totals("used")
    return {
        "frontier": frontier, "origins": last, "layers_per_origin": 40,
        "recall_first_120": dict(zip((32, 64, 90), (n / first for n in totals("recall")))),
        "recall_whole_chunk": dict(zip((32, 64, 90), (n / all_events for n in totals("all")))),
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
