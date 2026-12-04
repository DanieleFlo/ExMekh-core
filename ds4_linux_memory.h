#ifndef DS4_LINUX_MEMORY_H
#define DS4_LINUX_MEMORY_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

/* CMA pages can back movable allocations, but not ordinary pinned GPU pages. */
typedef struct {
    uint64_t mem_total;
    uint64_t mem_free;
    uint64_t mem_available;
    uint64_t page_cache;       /* Buffers + Cached + SReclaimable */
    uint64_t cma_free;
    uint64_t nonmovable_avail; /* MemAvailable - CmaFree */
} ds4_linux_host_memory;

static inline bool ds4_linux_host_memory_parse(FILE *fp, ds4_linux_host_memory *out) {
    if (!fp || !out) return false;
    char line[256];
    uint64_t total = 0, mem_free = 0, available = 0, buffers = 0, cached = 0, sreclaim = 0, cma = 0;
    bool found = false;
    while (fgets(line, sizeof(line), fp)) {
        unsigned long long kib;
        if (sscanf(line, "MemTotal: %llu kB", &kib) == 1) {
            if (kib > UINT64_MAX / 1024u) return false;
            total = (uint64_t)kib * 1024u;
        } else if (sscanf(line, "MemFree: %llu kB", &kib) == 1) {
            if (kib > UINT64_MAX / 1024u) return false;
            mem_free = (uint64_t)kib * 1024u;
        } else if (sscanf(line, "MemAvailable: %llu kB", &kib) == 1) {
            if (kib > UINT64_MAX / 1024u) return false;
            available = (uint64_t)kib * 1024u;
            found = true;
        } else if (sscanf(line, "Buffers: %llu kB", &kib) == 1) {
            if (kib > UINT64_MAX / 1024u) return false;
            buffers = (uint64_t)kib * 1024u;
        } else if (sscanf(line, "Cached: %llu kB", &kib) == 1) {
            if (kib > UINT64_MAX / 1024u) return false;
            cached = (uint64_t)kib * 1024u;
        } else if (sscanf(line, "SReclaimable: %llu kB", &kib) == 1) {
            if (kib > UINT64_MAX / 1024u) return false;
            sreclaim = (uint64_t)kib * 1024u;
        } else if (sscanf(line, "CmaFree: %llu kB", &kib) == 1) {
            if (kib > UINT64_MAX / 1024u) return false;
            cma = (uint64_t)kib * 1024u;
        }
    }
    if (!found || ferror(fp)) return false;
    uint64_t pc = buffers;
    pc = cached > UINT64_MAX - pc ? UINT64_MAX : pc + cached;
    pc = sreclaim > UINT64_MAX - pc ? UINT64_MAX : pc + sreclaim;
    out->mem_total = total;
    out->mem_free = mem_free;
    out->mem_available = available;
    out->page_cache = pc;
    out->cma_free = cma;
    out->nonmovable_avail = available > cma ? available - cma : 0;
    return true;
}

static inline bool ds4_linux_host_memory_snapshot(ds4_linux_host_memory *out) {
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) return false;
    const bool ok = ds4_linux_host_memory_parse(fp, out);
    fclose(fp);
    return ok;
}

static inline bool ds4_linux_nonmovable_memory_parse(FILE *fp, uint64_t *bytes) {
    ds4_linux_host_memory hm;
    if (!bytes || !ds4_linux_host_memory_parse(fp, &hm)) return false;
    *bytes = hm.nonmovable_avail;
    return true;
}

static inline bool ds4_linux_nonmovable_memory(uint64_t *bytes) {
    ds4_linux_host_memory hm;
    if (!bytes || !ds4_linux_host_memory_snapshot(&hm)) return false;
    *bytes = hm.nonmovable_avail;
    return true;
}

#endif
