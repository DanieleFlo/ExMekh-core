/* Included in qwen4_cuda after expert_cache_get. A reuse promotion operates
 * on a complete triplet and uses the same streams and budget as demand. */
static bool expert_reuse_apply(const void *map, uint64_t gate, const int *ids,
                               unsigned count, unsigned experts, cudaStream_t copy) {
    if (!reuse_scores || !tiered_cache(map) || experts != DS4_QWEN4_REUSE_EXPERTS)
        return true;
    const auto found = stable_layer_by_gate.find(gate);
    if (found == stable_layer_by_gate.end() || found->second >= DS4_QWEN4_REUSE_LAYERS)
        return true;
    const unsigned layer_id = found->second;
    if (reuse_owner != reuse_last_owner || reuse_origin != reuse_last_origin) {
        reuse_last_owner = reuse_owner;
        reuse_last_origin = reuse_origin;
        std::fill(reuse_evaluated, reuse_evaluated + DS4_QWEN4_REUSE_LAYERS, false);
    }
    if (reuse_evaluated[layer_id]) return true;
    auto &layer = stable_layers[layer_id];
    if (!layer.selected || !layer.quota) return true;
    ++reuse_evaluations;
    const auto &p = layer.layout;
    const uint64_t gb = expert_row_bytes(p.gu_type, p.embd) * p.ff;
    const uint64_t db = expert_row_bytes(p.down_type, p.ff) * p.embd;
    const uint64_t base[] = {p.gate, p.up, p.down}, sizes[] = {gb, gb, db};
    const float *score = reuse_scores + layer_id * experts;

    bool demanded[DS4_QWEN4_REUSE_EXPERTS] = {};
    for (unsigned i = 0; i < count; ++i)
        if ((unsigned)ids[i] < experts) demanded[ids[i]] = true;
    unsigned incoming = experts;
    for (unsigned e = 0; e < experts; ++e) {
        if (!demanded[e] || (incoming < experts && score[e] <= score[incoming])) continue;
        bool available = true;
        for (unsigned w = 0; w < 3; ++w) {
            const uint64_t off = base[w] + e*sizes[w];
            if (expert_slot_by_offset.count(off) || !ram_slot_by_offset.count(off)) {
                available = false;
                break;
            }
        }
        if (available) incoming = e;
    }
    if (incoming == experts) {
        ++reuse_bypasses;
        return true;
    }

    // Keep an anchor for poor or stale forecasts. Search all other experts,
    // including the ones below any rank used in telemetry.
    bool protected_id[DS4_QWEN4_REUSE_EXPERTS] = {};
    for (unsigned i = 0; i < layer.quota/2u; ++i) protected_id[layer.order[i]] = true;
    unsigned outgoing = experts;
    size_t victims[3] = {SIZE_MAX, SIZE_MAX, SIZE_MAX};
    float lowest = INFINITY;
    for (unsigned e = 0; e < experts; ++e) {
        if (demanded[e] || protected_id[e] || score[e] >= lowest) continue;
        size_t slots[3];
        bool complete = true, ram_copy = true;
        for (unsigned w = 0; w < 3; ++w) {
            const uint64_t off = base[w] + e*sizes[w];
            const auto hit = expert_slot_by_offset.find(off);
            if (hit == expert_slot_by_offset.end()) {
                complete = false;
                break;
            }
            slots[w] = hit->second;
            const auto &slot = expert_slots[slots[w]];
            if (slot.permanent || slot.pinned_epoch == expert_epoch || slot.capacity != sizes[w] ||
                !stable_offsets.count(off)) {
                complete = false;
                break;
            }
            ram_copy = ram_copy && ram_slot_by_offset.count(off);
        }
        const float cost = score[e] * (ram_copy ? 1.0f : 1.25f);
        if (complete && cost < lowest) {
            std::copy(slots, slots+3, victims);
            outgoing = e;
            lowest = cost;
        }
    }
    if (outgoing == experts || score[incoming] <= lowest * 1.10f + 0.05f) {
        ++reuse_bypasses;
        return true;
    }
    for (unsigned w = 0; w < 3; ++w) {
        const uint64_t in = base[w] + incoming*sizes[w];
        const char *ptr = NULL;
        if (!expert_cache_get(map, in, sizes[w], copy, &ptr, victims[w]) || !ptr) return false;
        stable_offsets.erase(base[w] + outgoing*sizes[w]);
        stable_offsets[in] = true;
    }
    reuse_evaluated[layer_id] = true;
    ++reuse_promotions;
    if (ds4_env_flag_enabled("DS4_QWEN4_MAMBA_REUSE_TRACE", 0))
        fprintf(stderr, "ds4: Qwen reuse pos=%u layer=%u admit=%u victim=%u value=%.4f victim_cost=%.4f\n",
            reuse_origin, layer_id, incoming, outgoing, score[incoming], lowest);
    return true;
}
