#include "ds4_qwen4_reuse_cost.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>

using cudaStream_t = void *;
constexpr unsigned DS4_QWEN4_REUSE_EXPERTS = 256, DS4_QWEN4_REUSE_LAYERS = 40;
constexpr uint64_t gate = 0, up = 256, down = 512;

struct Layout {
    uint64_t gate = 0, up = 256, down = 512;
    unsigned gu_type = 0, down_type = 0, embd = 1, ff = 1;
};
struct Layer {
    Layout layout;
    bool selected = true;
    unsigned quota = 4;
    std::vector<unsigned> order = {0, 1, 2, 3};
};
struct Slot {
    bool permanent = false;
    unsigned pinned_epoch = 0;
    uint64_t capacity = 1, offset;
};
static Layer stable_layers[] = {{}};
static std::unordered_map<uint64_t, unsigned> stable_layer_by_gate = {{gate, 0}};
static std::unordered_map<uint64_t, size_t> expert_slot_by_offset;
static std::unordered_map<uint64_t, bool> ram_slot_by_offset, stable_offsets;
static std::vector<Slot> expert_slots;
static unsigned expert_epoch = 1, reuse_origin, reuse_last_origin;
static uint64_t reuse_evaluations, reuse_bypasses, reuse_promotions;
static uint64_t reuse_history_epoch = 1, reuse_last_history_epoch;
static unsigned reuse_admitted[40];
static unsigned reuse_window_limit = 1;
static bool reuse_direct;
static uint64_t reuse_filtered, reuse_anticipated;
static unsigned scheduled, candidate, displaced;
static float values[256];
static float *reuse_scores = values;
static const float *reuse_classic;
static bool reuse_cost;
static double reuse_price;

static bool tiered_cache(const void *) { return true; }
static uint64_t expert_row_bytes(unsigned, unsigned) { return 1; }
static bool ds4_env_flag_enabled(const char *, int) { return false; }
static bool expert_cache_get(const void *, uint64_t offset, uint64_t bytes, cudaStream_t,
                             const char **ptr, size_t victim) {
    auto &slot = expert_slots.at(victim);
    assert(bytes == slot.capacity && ram_slot_by_offset.count(offset));
    ram_slot_by_offset[slot.offset] = true;
    expert_slot_by_offset.erase(slot.offset);
    expert_slot_by_offset[offset] = victim;
    slot.offset = offset;
    *ptr = "x";
    return true;
}

static bool promotion_involves(unsigned, unsigned) { return false; }
static bool promotion_start(unsigned, unsigned in, unsigned out, const uint64_t *, const uint64_t *,
                            const size_t *, bool ahead) {
    assert(ahead || reuse_classic);
    ++scheduled;
    candidate = in;
    displaced = out;
    return true;
}

#include "ds4_qwen4_reuse.cuh"

static void demand(unsigned position, int expert) {
    reuse_origin = position;
    assert(expert_reuse_apply(NULL, gate, &expert, 1, 256, NULL));
}
static bool resident(unsigned expert) {
    for (uint64_t base : {gate, up, down})
        if (!expert_slot_by_offset.count(base + expert)) return false;
    return true;
}

int main() {
    for (uint64_t base : {gate, up, down}) {
        for (unsigned e = 0; e < 4; ++e) {
            expert_slot_by_offset[base + e] = expert_slots.size();
            expert_slots.push_back({false, 0, 1, base + e});
            stable_offsets[base + e] = true;
        }
        ram_slot_by_offset[base + 250] = true;
        ram_slot_by_offset[base + 251] = true;
    }
    for (unsigned e = 10; e < 110; ++e) values[e] = 0.99f;
    values[250] = 0.73f;
    values[251] = 0.55f;
    values[2] = 0.62f;
    values[3] = 0.05f;
    // All current routes are resident. Only anticipatory mode can schedule.
    int hit = 0;
    auto background = [&](bool ahead) {
        assert(expert_reuse_apply(NULL, gate, &hit, 1, 256, NULL, NULL, NULL, true, ahead));
    };
    background(false);
    assert(!scheduled);
    background(true);
    assert(scheduled == 1 && candidate == 250 && displaced == 3 && reuse_anticipated == 1);
    background(true);
    assert(scheduled == 1);
    ++reuse_history_epoch;
    ram_slot_by_offset.erase(down + 250);
    expert_slots[expert_slot_by_offset.at(gate + 3)].pinned_epoch = expert_epoch;
    background(true);
    assert(scheduled == 1); // Incomplete 250, and 251 cannot beat victim 2.
    expert_slots[expert_slot_by_offset.at(gate + 3)].pinned_epoch = 0;
    background(true);
    assert(scheduled == 2 && candidate == 251 && displaced == 3);
    ram_slot_by_offset[down + 250] = true;
    // With identical misses both estimates must support an exchange. In
    // particular, a cheap victim alone cannot justify uploading a triplet.
    ++reuse_history_epoch;
    float classic[256] = {};
    reuse_classic = classic;
    int missing[] = {250, 251};
    auto consensus = [&]() {
        assert(expert_reuse_apply(NULL, gate, missing, 2, 256, NULL, NULL, NULL, true));
    };
    classic[250] = 0.20f;
    classic[251] = 0.95f;
    values[251] = 0.21f;
    consensus();
    assert(scheduled == 2 && !reuse_admitted[0]);
    classic[250] = 0.72f;
    classic[3] = 0.65f;
    consensus(); // A hot resident according to either estimator must survive.
    assert(scheduled == 2 && !reuse_admitted[0]);
    classic[3] = 0.04f;
    values[251] = 0.81f;
    classic[251] = 0.66f;
    consensus(); // Strongest lower bound wins even if SSD-L alone prefers 251.
    assert(scheduled == 3 && candidate == 250 && displaced == 3 && reuse_admitted[0] == 1);
    consensus();
    assert(scheduled == 3);
    // Same probabilities and CPU wait, different measured link speeds.
    ++reuse_history_epoch;
    double recent[3] = {};
    assert(q4_link_price(recent, 0, 100) == 0);
    assert(q4_link_price(recent, 1, 2) == 0);
    assert(q4_link_price(recent, 2, 1) == 2);
    assert(q4_link_price(recent, 3, 0.5) == 1);
    reuse_cost = true;
    classic[250] = values[250] = 2.0f;
    reuse_price = q4_pair_price(1.0, 1.0, 1);
    consensus();
    assert(scheduled == 3 && !reuse_admitted[0]);
    reuse_price = q4_pair_price(0.01, 1.0, 1);
    consensus();
    assert(scheduled == 4 && candidate == 250 && displaced == 3);
    assert(q4_pair_price(0, 1, 1) == 0 && q4_pair_price(1, 0, 0) > 0);
    float hot = 0.2f, cold = hot;
    for (unsigned j = 0; j < 32; ++j) {
        hot = q4_hot_update(hot, 1);
        cold = q4_hot_update(cold, 0);
    }
    assert(std::fabs(q4_hot_count(0.2f) - 1) < 1e-5f);
    assert(q4_hot_count(hot) > 1 && q4_hot_count(cold) < 1 && hot <= 1 && cold >= 0);
    reuse_cost = false;
    values[250] = 0.73f;
    reuse_classic = NULL;
    values[251] = 0.55f;
    reuse_evaluations = reuse_promotions = reuse_bypasses = reuse_filtered = 0;
    demand(1, 250);
    assert(resident(250) && !resident(3));
    demand(2, 251);
    assert(resident(250) && !resident(251));
    demand(3, 250);
    assert(resident(250) && resident(0) && resident(1) && reuse_promotions == 1);
    // With a different forecast the same candidate can replace that slot.
    values[250] = 0.05f;
    demand(4, 251);
    assert(resident(251) && !resident(250) && reuse_promotions == 2);
    for (uint64_t base : {gate, up, down})
        assert(ram_slot_by_offset.count(base + 250));
    // One origin can admit two confirmed, RAM-backed triplets on a later
    // demand, preserving both protected experts.
    ++expert_epoch;
    for (uint64_t base : {gate, up, down})
        ram_slot_by_offset[base + 249] = true;
    // The second victim has no RAM copy, so both candidates beat its higher cost.
    values[249] = .95f;
    values[250] = .98f;
    values[251] = .05f;
    const int pair[] = {249, 250};
    unsigned managed_layer = 999;
    assert(expert_reuse_apply(NULL, gate, pair, 2, 256, NULL, &managed_layer));
    assert(managed_layer == 0 && resident(249) && resident(250));
    assert(resident(0) && resident(1) && reuse_promotions == 4);
    // A speculative staging slot already satisfies demand for expert 251.
    // Keep that transfer and admit the next eligible confirmed triplet.
    ++expert_epoch;
    ++reuse_origin;
    const int staged_and_demanded[] = {251, 3};
    uint64_t staged[DS4_QWEN4_REUSE_EXPERTS] = {};
    staged[251] = 3;
    values[251] = .99f;
    values[3] = .75f;
    values[249] = .05f;
    assert(expert_reuse_apply(NULL, gate, staged_and_demanded, 2, 256, NULL, NULL, staged));
    assert(!resident(251) && resident(3) && reuse_promotions == 5);
    assert(resident(0) && resident(1));
    // A repeat in the same prediction window cannot spend the budget again.
    ++expert_epoch;
    values[3] = .02f;
    values[251] = .99f;
    demand(reuse_origin, 251);
    assert(!resident(251) && reuse_promotions == 5);
    // A restored prefix can publish a fresh forecast at this exact position.
    ++reuse_history_epoch;
    demand(reuse_origin, 251);
    assert(resident(251) && reuse_promotions == 6);
    // The limit also applies to the new window after its first admission.
    ++expert_epoch;
    values[249] = .99f;
    values[251] = .02f;
    demand(reuse_origin, 249);
    assert(!resident(249) && reuse_promotions == 6);
    assert(resident(0) && resident(1));
    // A two-promotion window grants one promotion in each of two groups.
    // The pair of eligible candidates in the first group still shares one slot.
    reuse_window_limit = 2;
    ++reuse_origin;
    const unsigned candidates[] = {247, 248, 249};
    for (uint64_t base : {gate, up, down})
        for (const auto e : candidates)
            ram_slot_by_offset[base + e] = true;
    values[249] = .9f;
    values[248] = .8f;
    values[247] = .7f;
    values[250] = .01f;
    values[251] = .02f;
    const int first_group[] = {249, 248};
    assert(expert_reuse_apply(NULL, gate, first_group, 2, 256, NULL));
    assert(resident(249) && !resident(248) && reuse_admitted[0] == 1);
    ++expert_epoch;
    demand(reuse_origin, 248);
    assert(resident(248) && reuse_admitted[0] == 2);
    ++expert_epoch;
    values[248] = .01f;
    demand(reuse_origin, 247);
    assert(!resident(247) && reuse_admitted[0] == 2);
    demand(reuse_origin + 1, 247);
    assert(resident(247) && reuse_admitted[0] == 1);
    ++reuse_origin;
    ++expert_epoch;
    values[248] = .99f;
    values[247] = .01f;
    // A pin on a single projection protects the entire resident triplet.
    auto &active = expert_slots.at(expert_slot_by_offset.at(gate + 247));
    active.pinned_epoch = expert_epoch;
    const int pinned_group[] = {248, 249};
    assert(expert_reuse_apply(NULL, gate, pinned_group, 2, 256, NULL));
    assert(!resident(248) && resident(247) && reuse_admitted[0] == 0);
    ++expert_epoch;
    // Promotion needs the whole candidate in RAM, even if demand can
    // fetch a missing projection through its ordinary staging path.
    ram_slot_by_offset.erase(down + 248);
    assert(expert_reuse_apply(NULL, gate, pinned_group, 2, 256, NULL));
    assert(!resident(248) && resident(247) && reuse_admitted[0] == 0);
    ram_slot_by_offset[down + 248] = true;
    assert(expert_reuse_apply(NULL, gate, pinned_group, 2, 256, NULL));
    assert(resident(248) && !resident(247) && reuse_admitted[0] == 1);
    ++expert_epoch;
    ++reuse_origin;
    const auto filtered = reuse_filtered;
    demand(reuse_origin, 247);
    assert(!resident(247) && reuse_filtered == filtered + 1);
    reuse_direct = true;
    demand(reuse_origin, 247);
    assert(resident(247) && reuse_admitted[0] == 1);
    assert(resident(0) && resident(1));
    puts("Qwen4 reuse: budgets, rewind, in-flight copies, and RAM-complete triplets passed.");
}
