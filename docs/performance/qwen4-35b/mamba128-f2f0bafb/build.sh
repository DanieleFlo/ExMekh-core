#!/usr/bin/env bash
# Use the repository's Linux CUDA compile and link options for the private harness.
set -euo pipefail
d=$(realpath -e "$1")
python3 -B "$(dirname "$0")/prefix.py" "$d/bench.c"
make -f Makefile -f - scratch="$d" "$d/bench" <<'MAKE'
$(scratch)/bench.o: $(scratch)/bench.c
	$(CC) -I. $(CFLAGS) -c -o $@ $<
$(scratch)/bench: $(scratch)/bench.o ds4_help.o ds4_gpu_args.o $(CORE_OBJS)
	$(DS4_LINK) -o $@ $^ $(DS4_LINK_LIBS)
MAKE
