#ifndef DS4_INTERACTIVE_CHECKPOINT_H
#define DS4_INTERACTIVE_CHECKPOINT_H

/* Owns the live rollback, portable pause/rollback payloads and their budget.
 * The protocol lifecycle asks for capture, staging, publication or release;
 * it does not interpret resident graph state or checkpoint-list storage. */
typedef struct {
    server *owner;
    server_slot *slot;
    interactive_entry *entry;
    char *error;
    size_t error_capacity;
} interactive_checkpoint_operation;

static bool interactive_checkpoint_reserve_locked(server *s, int slot_id,
        const char *context_id, uint64_t bytes, bool *pending) {
    interactive_entry *owner = NULL;
    uint64_t used = 0;
    for (interactive_entry *entry = s->interactive_entries; entry; entry = entry->next) {
        used += entry->checkpoint_bytes + entry->rollback.reserved_bytes;
        if (entry->slot_id == slot_id && !strcmp(entry->context_id, context_id) && interactive_active(entry))
            owner = entry;
    }
    *pending = owner != NULL;
    if (!owner) return true;
    if (bytes > INTERACTIVE_CHECKPOINT_BUDGET ||
        used - owner->checkpoint_bytes > INTERACTIVE_CHECKPOINT_BUDGET - bytes) return false;
    owner->checkpoint_bytes = bytes;
    return true;
}

static void interactive_drop_checkpoint_locked(server *s, interactive_entry *e) {
    e->checkpoint_bytes = 0;
    e->live_on_slot = false;
    ds4_tokens_free(&e->paused_frontier);
    resident_kv_frontier_clear(&e->response_frontier);
    if (e->slot_id < 0 || e->slot_id >= s->slot_count) return;
    server_slot *slot = &s->slots[e->slot_id];
    agent_context_checkpoint *cp = agent_context_checkpoint_find_locked(slot, e->context_id);
    if (cp) agent_context_checkpoint_remove_locked(slot, cp, true);
}

static void interactive_rollback_clear(interactive_rollback *rollback) {
    resident_kv_frontier_clear(&rollback->resident);
    live_tool_state_free(&rollback->binding);
    agent_context_checkpoint_free(rollback->checkpoint, true);
    memset(rollback, 0, sizeof(*rollback));
}

/* Publish ownership only. The slot worker restores this payload before reuse;
 * a control/client thread never mutates a model session. */
static void interactive_publish_rollback_locked(server *s, interactive_entry *entry) {
    if (!entry->rollback.checkpoint && entry->slot_id >= 0 &&
        entry->slot_id < s->slot_count &&
        agent_context_checkpoint_restore_pending_locked(
            &s->slots[entry->slot_id], entry->context_id)) return;
    if (!entry->rollback.checkpoint && entry->live_on_slot &&
        entry->rollback.resident.valid &&
        entry->slot_id >= 0 && entry->slot_id < s->slot_count) {
        server_slot *slot = &s->slots[entry->slot_id];
        slot_pending_rollback_clear(&slot->pending_rollback);
        slot->pending_rollback.valid = true;
        slot->pending_rollback.context_id = xstrdup(entry->context_id);
        slot->pending_rollback.resident = entry->rollback.resident;
        memset(&entry->rollback.resident, 0, sizeof(entry->rollback.resident));
        slot->pending_rollback.binding = entry->rollback.binding;
        memset(&entry->rollback.binding, 0, sizeof(entry->rollback.binding));
        entry->rollback.reserved_bytes = 0;
        interactive_drop_checkpoint_locked(s, entry);
        return;
    }
    interactive_drop_checkpoint_locked(s, entry);
    if (!entry->rollback.checkpoint) return;
    server_slot *slot = &s->slots[entry->slot_id];
    agent_context_checkpoint *checkpoint = entry->rollback.checkpoint;
    checkpoint->restore_pending = true;
    checkpoint->next = slot->agent_contexts;
    slot->agent_contexts = checkpoint;
    entry->rollback.checkpoint = NULL;
    entry->rollback.reserved_bytes = 0;
}

static bool interactive_capture_rollback(const interactive_checkpoint_operation *operation,
        const request *request) {
    server *s = operation->owner;
    server_slot *slot = operation->slot;
    interactive_entry *entry = operation->entry;
    char *err = operation->error;
    size_t errlen = operation->error_capacity;
    if (!entry || request->interactive.resumed || entry->rollback.resident.valid) return true;
    slot_reuse reuse = slot_probe_reuse(s, slot, request);
    if (reuse.kind != REUSE_RESPONSES_VISIBLE && reuse.kind != REUSE_RESPONSES_TOOL_OUTPUT)
        return true;
    if (!server_resident_frontier_capture(s, slot, &entry->rollback.resident, true, err, errlen))
        return false;
    pthread_mutex_lock(&s->tool_mu);
    live_tool_state_copy_locked(&entry->rollback.binding, &slot->responses_live);
    entry->rollback.reserved_bytes = resident_kv_frontier_bytes(&entry->rollback.resident);
    pthread_mutex_unlock(&s->tool_mu);
    return true;
}

static bool interactive_stage_rollback_ex(const interactive_checkpoint_operation *operation,
        bool restore_paused) {
    server *s = operation->owner;
    server_slot *slot = operation->slot;
    interactive_entry *entry = operation->entry;
    char *err = operation->error;
    size_t errlen = operation->error_capacity;
    interactive_rollback *rollback = &entry->rollback;
    if (!rollback->resident.valid) return true;
    pthread_mutex_lock(&s->tool_mu);
    agent_context_checkpoint *paused = agent_context_checkpoint_take_locked(slot, entry->context_id);
    entry->checkpoint_bytes = 0;
    /* Reserve the detached pause while the rollback payload is written. */
    rollback->reserved_bytes = paused ? paused->checkpoint_bytes : 0;
    pthread_mutex_unlock(&s->tool_mu);
    if (!paused) { snprintf(err, errlen, "%s", interactive_rollback_pause_error); return false; }

    bool saved = server_resident_frontier_restore(s, slot, &rollback->resident, err, errlen);
    if (saved) {
        pthread_mutex_lock(&s->tool_mu);
        live_tool_state_copy_locked(&slot->responses_live, &rollback->binding);
        pthread_mutex_unlock(&s->tool_mu);
        saved = agent_context_checkpoint_save(s, slot, entry->context_id, err, errlen);
    }
    pthread_mutex_lock(&s->tool_mu);
    rollback->checkpoint = agent_context_checkpoint_take_locked(slot, entry->context_id);
    rollback->reserved_bytes = rollback->checkpoint ? rollback->checkpoint->checkpoint_bytes : 0;
    paused->next = slot->agent_contexts;
    slot->agent_contexts = paused;
    entry->checkpoint_bytes = paused->checkpoint_bytes;
    pthread_mutex_unlock(&s->tool_mu);

    bool restored = true;
    if (restore_paused) {
        char restore_error[INTERACTIVE_ERROR_BYTES] = {0};
        restored = agent_context_checkpoint_restore(s, slot, paused, NULL, restore_error, sizeof(restore_error));
        if (!restored) snprintf(err, errlen, "%s", restore_error);
    }
    resident_kv_frontier_clear(&rollback->resident);
    live_tool_state_free(&rollback->binding);
    return saved && restored;
}

/* Spill a live paused interactive entry on this slot to SSD only when another
 * context is about to evict the slot. The common pause->resume path never pays
 * for disk I/O at all. */
static bool interactive_spill_live_slot_if_needed(server *s, server_slot *slot,
        const char *incoming_context_id, bool *spilled_out,
        char *err, size_t errlen) {
    if (spilled_out) *spilled_out = false;
    if (!s || !slot) return true;
    pthread_mutex_lock(&s->tool_mu);
    interactive_entry *entry = NULL;
    for (interactive_entry *e = s->interactive_entries; e; e = e->next) {
        if (e->slot_id == slot->id && e->live_on_slot && interactive_active(e)) {
            entry = e;
            break;
        }
    }
    if (!entry || (incoming_context_id && !strcmp(entry->context_id, incoming_context_id))) {
        pthread_mutex_unlock(&s->tool_mu);
        return true;
    }
    char *context_id = xstrdup(entry->context_id);
    pthread_mutex_unlock(&s->tool_mu);

    interactive_checkpoint_operation op = {
        .owner = s, .slot = slot, .entry = entry, .error = err, .error_capacity = errlen,
    };
    bool ok = agent_context_checkpoint_save(s, slot, context_id, err, errlen);
    if (ok) ok = interactive_stage_rollback_ex(&op, false);
    pthread_mutex_lock(&s->tool_mu);
    if (ok) {
        entry->live_on_slot = false;
        ds4_tokens_free(&entry->paused_frontier);
        /* A later disk restore will advance skill_state_session_id, so this
         * compact device frontier cannot be reused after eviction. */
        resident_kv_frontier_clear(&entry->response_frontier);
    }
    pthread_mutex_unlock(&s->tool_mu);
    free(context_id);
    if (ok && spilled_out) *spilled_out = true;
    return ok;
}

static bool interactive_resume_live_frontier(server *s, server_slot *slot,
        interactive_entry *entry, ds4_tokens *prompt_out) {
    if (!s || !slot || !slot->session || !entry || !prompt_out) return false;
    pthread_mutex_lock(&s->tool_mu);
    const bool candidate = entry->live_on_slot && entry->slot_id == slot->id &&
        entry->paused_frontier.len > 0;
    ds4_tokens frontier = {0};
    if (candidate) ds4_tokens_copy(&frontier, &entry->paused_frontier);
    pthread_mutex_unlock(&s->tool_mu);
    if (!candidate) return false;

    server_inference_lock(s);
    const int live_pos = ds4_session_pos(slot->session);
    const int common = ds4_session_common_prefix(slot->session, &frontier);
    server_inference_unlock(s);
    if (live_pos != frontier.len || common != frontier.len) {
        ds4_tokens_free(&frontier);
        return false;
    }

    ds4_tokens_copy(prompt_out, &frontier);
    ds4_tokens_free(&frontier);
    pthread_mutex_lock(&s->tool_mu);
    entry->live_on_slot = false;
    ds4_tokens_free(&entry->paused_frontier);
    pthread_mutex_unlock(&s->tool_mu);
    return true;
}

static bool interactive_take_response_frontier(server *s, interactive_entry *entry,
        resident_kv_frontier *out) {
    if (!s || !entry || !out) return false;
    pthread_mutex_lock(&s->tool_mu);
    const bool valid = entry->response_frontier.valid;
    if (valid) {
        resident_kv_frontier_clear(out);
        *out = entry->response_frontier;
        memset(&entry->response_frontier, 0, sizeof(entry->response_frontier));
    }
    pthread_mutex_unlock(&s->tool_mu);
    return valid;
}

#endif
