"""Summarize fresh-process pairs and exclude repetition zero (warm-up)."""

import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

folder = Path(sys.argv[1])
groups = defaultdict(dict)
with (folder / "runs.csv").open() as source:
    for row in csv.DictReader(source):
        if int(row["rep"]) > 0:
            pairs = groups[row["case"], row["mtp"], row["policy"]]
            if row["rep"] in pairs:
                raise ValueError("Duplicate repetition")
            pairs[row["rep"]] = row


def stats(values):
    q = st.quantiles(values, n=10, method="inclusive")
    mean = st.mean(values)
    dev = st.stdev(values)
    return [
        len(values),
        min(values),
        q[0],
        st.median(values),
        mean,
        q[-1],
        max(values),
        dev,
        100 * dev / abs(mean) if mean else "",
    ]


def write(writer, labels, vals):
    writer.writerow(
        [*labels, *(round(x, 6) if isinstance(x, float) else x for x in vals)]
    )


with (folder / "stats.csv").open("w") as f, (folder / "pairs.csv").open("w") as p:
    dist = csv.writer(f, lineterminator="\n")
    paired = csv.writer(p, lineterminator="\n")
    dist.writerow(
        [
            "case",
            "mtp",
            "policy",
            "metric",
            "n",
            "min",
            "p10",
            "median",
            "mean",
            "p90",
            "max",
            "stdev",
            "cv_pct",
        ]
    )
    paired.writerow(
        [
            "case",
            "mtp",
            "metric",
            "n",
            "stable_median",
            "short_median",
            "median_delta",
            "mean_delta",
            "ci95_low",
            "ci95_high",
        ]
    )
    for case, mtp in sorted({k[:2] for k in groups}):
        stable = groups[case, mtp, "off"]
        short = groups[case, mtp, "short"]
        if set(stable) != set(short) or len(stable) != 5:
            raise ValueError("Expected five matched pairs after warm-up")
        for metric in (
            "gen_tps",
            "ms_per_token",
            "gen_steady_tps",
            "prefill_tps",
            "gen_first_ms",
            "tt_first_step_ms",
            "prefill_s",
            "decode_s",
            "inference_s",
            "process_s",
            "cpu_pairs",
            "cpu_wait_ms",
            "first_hits",
            "promotions",
            "h2d_bytes",
            "gpu_used_mib",
            "peak_rss_mib",
            "max_temp_c",
            "predict_ms",
            "ready_layer",
        ):
            a = [float(stable[i][metric]) for i in stable if stable[i].get(metric)]
            b = [float(short[i][metric]) for i in stable if short[i].get(metric)]
            if a:
                write(dist, [case, mtp, "off", metric], stats(a))
            if b:
                write(dist, [case, mtp, "short", metric], stats(b))
            if len(a) != 5 or len(b) != 5:
                continue
            # Signed candidate minus baseline, in the original measurement units.
            delta = [y - x for x, y in zip(a, b)]
            mu = st.mean(delta)
            half = 2.776445 * st.stdev(delta) / len(delta) ** 0.5
            write(
                paired,
                [case, mtp, metric],
                [
                    len(delta),
                    st.median(a),
                    st.median(b),
                    st.median(delta),
                    mu,
                    mu - half,
                    mu + half,
                ],
            )
