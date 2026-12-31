/* Keep the stable set close to the recent calls while answering. The best
 * expert just served by the CPU replaces the least called resident of its
 * layer, in the background, if it repays the upload. */
static void stable_follow(unsigned layer_id, const std::vector<unsigned> &misses) {
    const auto &layer = stable_layers[layer_id];
    const unsigned in = *std::max_element(misses.begin(), misses.end(),
        [&](unsigned a, unsigned b) { return layer.rate(a) < layer.rate(b); });
    const auto incoming = layer.matrices(in);
    if (promotion_involves(layer_id, in)) return;
    for (const expert_matrix &m : incoming)
        if (expert_slot_by_offset.count(m.offset) || !ram_slot_by_offset.count(m.offset)) return;

    double lowest = layer.rate(in) - STABLE_EXCHANGE_GAIN;
    unsigned out = layer.layout.experts;
    size_t slots[3];
    for (unsigned e = 0; e < layer.layout.experts; ++e) {
        if (!(layer.rate(e) < lowest) || promotion_involves(layer_id, e)) continue;
        size_t found[3];
        unsigned w = 0;
        for (const expert_matrix &m : layer.matrices(e)) {
            const auto hit = expert_slot_by_offset.find(m.offset);
            if (hit == expert_slot_by_offset.end()) break;
            const auto &slot = expert_slots[hit->second];
            if (slot.permanent || slot.pinned_epoch == expert_epoch || slot.capacity < m.bytes) break;
            found[w++] = hit->second;
        }
        if (w < 3) continue;
        lowest = layer.rate(e);
        out = e;
        std::copy_n(found, 3, slots);
    }
    if (out == layer.layout.experts) return;
    const uint64_t base[] = {layer.layout.gate, layer.layout.up, layer.layout.down};
    const uint64_t sizes[] = {incoming[0].bytes, incoming[1].bytes, incoming[2].bytes};
    (void)promotion_start(layer_id, in, out, base, sizes, slots);
}

/* Included in qwen4_cuda after expert_cache_get. A reuse promotion operates
 * on a complete triplet and uses the same streams and budget as demand. */
static bool expert_reuse_apply(const void *map, uint64_t gate, const int *ids,
                               unsigned count, unsigned experts, cudaStream_t copy,
                               unsigned *managed_layer = NULL,
                               const uint64_t *staged_bytes = NULL,
                               bool background = false) {
    if (!reuse_scores || !tiered_cache(map) || experts != DS4_QWEN4_REUSE_EXPERTS)
        return true;
    const auto found = stable_layer_by_gate.find(gate);
    if (found == stable_layer_by_gate.end() || found->second >= DS4_QWEN4_REUSE_LAYERS)
        return true;
    const unsigned layer_id = found->second;
    if (reuse_history_epoch != reuse_last_history_epoch || reuse_origin != reuse_last_origin) {
        reuse_last_history_epoch = reuse_history_epoch;
        reuse_last_origin = reuse_origin;
        std::fill_n(reuse_admitted, DS4_QWEN4_REUSE_LAYERS, 0u);
    }
    if (!managed_layer && reuse_admitted[layer_id] >= reuse_window_limit) return true;
    auto &layer = stable_layers[layer_id];
    if (!layer.selected || !layer.quota) return true;
    if (managed_layer) *managed_layer = layer_id;
    ++reuse_evaluations;
    const auto &p = layer.layout;
    const uint64_t gb = expert_row_bytes(p.gu_type, p.embd) * p.ff;
    const uint64_t db = expert_row_bytes(p.down_type, p.ff) * p.embd;
    const uint64_t base[] = {p.gate, p.up, p.down}, sizes[] = {gb, gb, db};
    const float *score = reuse_scores + layer_id * experts;

    bool demanded[DS4_QWEN4_REUSE_EXPERTS] = {};
    for (unsigned i = 0; i < count; ++i)
        if ((unsigned)ids[i] < experts) demanded[ids[i]] = true;
    unsigned incoming[DS4_QWEN4_REUSE_EXPERTS], incoming_count = 0;
    for (unsigned e = 0; e < experts; ++e) {
        // The staging copy serves this demand without another H2D transfer.
        if (!demanded[e] || (staged_bytes && staged_bytes[e]) || promotion_involves(layer_id, e)) continue;
        bool available = true;
        for (unsigned w = 0; w < 3; ++w) {
            const uint64_t off = base[w] + e*sizes[w];
            if (expert_slot_by_offset.count(off) || !ram_slot_by_offset.count(off)) {
                available = false;
                break;
            }
        }
        if (available) incoming[incoming_count++] = e;
    }
    if (!incoming_count) {
        ++reuse_bypasses;
        return true;
    }

    // Keep an anchor for poor or stale forecasts. Search all other experts,
    // including the ones below any rank used in telemetry.
    bool protected_id[DS4_QWEN4_REUSE_EXPERTS] = {};
    for (unsigned i = 0; i < layer.quota/2u; ++i) protected_id[layer.order[i]] = true;
    struct reuse_victim {
        unsigned expert;
        float cost;
        size_t slots[3];
    };
    reuse_victim outgoing[DS4_QWEN4_REUSE_EXPERTS];
    unsigned outgoing_count = 0;
    for (unsigned e = 0; e < experts; ++e) {
        if (demanded[e] || protected_id[e] || promotion_involves(layer_id, e)) continue;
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
        if (complete) outgoing[outgoing_count++] = {e, cost, {slots[0], slots[1], slots[2]}};
    }
    const auto more_valuable = [score](unsigned a, unsigned b) {
        return score[a] != score[b] ? score[a] > score[b] : a < b;
    };
    const auto cheaper = [](const reuse_victim &a, const reuse_victim &b) {
        return a.cost != b.cost ? a.cost < b.cost : a.expert < b.expert;
    };
    unsigned limit = std::min(incoming_count, outgoing_count);
    if (managed_layer) {
        std::sort(incoming, incoming + incoming_count, more_valuable);
        std::sort(outgoing, outgoing + outgoing_count, cheaper);
    } else if (limit) {
        std::iter_swap(incoming, std::min_element(incoming, incoming + incoming_count, more_valuable));
        std::iter_swap(outgoing, std::min_element(outgoing, outgoing + outgoing_count, cheaper));
        limit = 1;
    }
    unsigned admitted = 0;
    for (unsigned i = 0; i < limit; ++i) {
        const unsigned e = incoming[i];
        const auto &victim = outgoing[i];
        if (score[e] <= victim.cost * 1.10f + 0.05f) break;
        if (background) {
            if (!promotion_start(layer_id, e, victim.expert, base, sizes, victim.slots)) break;
            ++admitted;
            continue;
        }
        for (unsigned w = 0; w < 3; ++w) {
            const uint64_t in = base[w] + e*sizes[w];
            const char *ptr = NULL;
            if (!expert_cache_get(map, in, sizes[w], copy, &ptr, victim.slots[w]) || !ptr) return false;
            stable_offsets.erase(base[w] + victim.expert*sizes[w]);
            stable_offsets[in] = true;
        }
        ++admitted;
        if (ds4_env_flag_enabled("DS4_QWEN4_MAMBA_REUSE_TRACE", 0))
            fprintf(stderr, "ds4: Qwen reuse pos=%u layer=%u admit=%u victim=%u value=%.4f victim_cost=%.4f\n",
                reuse_origin, layer_id, e, victim.expert, score[e], victim.cost);
    }
    if (!admitted) ++reuse_bypasses;
    else {
        reuse_admitted[layer_id] += admitted;
        reuse_promotions += admitted;
    }
    return true;
}
