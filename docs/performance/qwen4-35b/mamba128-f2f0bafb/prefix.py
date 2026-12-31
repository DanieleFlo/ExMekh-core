"""Instrument a disposable ds4-bench with the public checkpoint API."""

import sys
from pathlib import Path

s = Path("ds4_bench.c").read_text()
needle = "        const double prefill_t0 = bench_now_sec();"
assert s.count(needle) == 1
s = s.replace(
    needle,
    r"""
        const char *path = getenv("BENCH_PREFIX");
        if (!path || cfg.repetitions != 1 || cfg.ctx_start != cfg.ctx_max ||
            frontier != 130944 || cfg.ctx_alloc != 131072) return 1;
        if (getenv("BENCH_CREATE")) {
            ds4_tokens seed = {.v = prompt.v, .len = 129024, .cap = 129024};
            if (ds4_session_sync(session, &seed, err, sizeof(err))) {
                fprintf(stderr, "seed failed %s\n", err);
                return 1;
            }
            FILE *fp = fopen(path, "wbx");
            if (!fp || ds4_session_save_payload(session, fp, err, sizeof(err)) || fclose(fp)) {
                fprintf(stderr, "save failed %s\n", err);
                return 1;
            }
        } else {
            FILE *fp = fopen(path, "rb");
            if (!fp || fseek(fp, 0, SEEK_END)) return 1;
            long bytes = ftell(fp);
            rewind(fp);
            if (ds4_session_load_payload_for_prompt(session, fp, bytes, &prefix, err, sizeof(err))) {
                fprintf(stderr, "restore failed %s\n", err);
                return 1;
            }
            fclose(fp);
        }
        previous = 129024;
"""
    + needle,
)
Path(sys.argv[1]).write_text(s)
