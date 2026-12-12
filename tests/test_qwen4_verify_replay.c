/* Real-model target verifier replay. The IDs are decimal, separated by whitespace. */
#include "ds4.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int ds4_test_qwen4_verify_block(ds4_session *s, const int *tokens,
                               uint32_t count, uint32_t keep, float *rows);
uint64_t ds4_test_qwen4_authoritative_payload_bytes(ds4_session *s);

static FILE *open_artifact(const char *dir, const char *label, const char *extension, const char *mode) {
    char path[4096];
    const int n = snprintf(path, sizeof(path), "%s/%s.%s", dir, label, extension);
    return n > 0 && (size_t)n < sizeof(path) ? fopen(path, mode) : NULL;
}

static bool save_payload(ds4_session *s, const char *dir, const char *label) {
    FILE *fp = open_artifact(dir, label, "payload", "wb");
    if (!fp) return false;
    char err[160] = {0};
    const bool saved = ds4_session_save_payload(s, fp, err, sizeof(err)) == 0;
    if (!saved) fprintf(stderr, "%s: %s\n", label, err);
    return fclose(fp) == 0 && saved;
}

static bool save_rows(const float *rows, size_t count, const char *dir, const char *label) {
    FILE *fp = open_artifact(dir, label, "f32", "wb");
    if (!fp) return false;
    const bool saved = fwrite(rows, sizeof(*rows), count, fp) == count;
    return fclose(fp) == 0 && saved;
}

static bool compare_payload(ds4_session *s, const char *dir, const char *serial, const char *verified) {
    FILE *a = open_artifact(dir, serial, "payload", "rb");
    FILE *b = open_artifact(dir, verified, "payload", "rb");
    const uint64_t expected = ds4_test_qwen4_authoritative_payload_bytes(s);
    uint64_t compared = 0;
    char left[65536], right[65536];
    if (a && b) {
        while (compared < expected) {
            const uint64_t remaining = expected - compared;
            const size_t n = remaining < sizeof(left) ? (size_t)remaining : sizeof(left);
            if (fread(left, 1, n, a) != n || fread(right, 1, n, b) != n || memcmp(left, right, n)) break;
            compared += n;
        }
    }
    if (a) fclose(a);
    if (b) fclose(b);
    const bool exact = expected && compared == expected;
    printf("state=%s reference=%s identical_bytes=%llu expected_bytes=%llu %s\n", verified, serial,
           (unsigned long long)compared, (unsigned long long)expected, exact ? "EXACT" : "DIFFERENT");
    return exact;
}

static bool compare_row(const float *serial, const float *verified, int vocab,
                        unsigned depth, unsigned keep, unsigned row) {
    double sum = 0.0, worst = 0.0;
    int serial_top = 0, verifier_top = 0, max_id = 0, first = -1;
    for (int id = 0; id < vocab; id++) {
        if (!isfinite(serial[id]) || !isfinite(verified[id])) return false;
        const double delta = (double)serial[id] - verified[id];
        sum += delta * delta;
        if (fabs(delta) > worst) {
            worst = fabs(delta);
            max_id = id;
        }
        if (first < 0 && memcmp(serial + id, verified + id, sizeof(float))) first = id;
        if (serial[id] > serial[serial_top]) serial_top = id;
        if (verified[id] > verified[verifier_top]) verifier_top = id;
    }
    printf("depth=%u keep=%u row=%u top=%d/%d first_different=%d max_id=%d "
           "serial=%.9g verify=%.9g max_abs=%.9g rms=%.9g\n", depth, keep, row,
           serial_top, verifier_top, first, max_id, serial[max_id], verified[max_id],
           worst, sqrt(sum / vocab));
    return first < 0;
}

static bool evaluate(ds4_session *session, int token) {
    char err[160] = {0};
    if (ds4_session_eval(session, token, err, sizeof(err)) == 0) return true;
    fprintf(stderr, "serial eval: %s\n", err);
    return false;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s MODEL IDS PREFIX_TOKENS OUTPUT_DIR\n", argv[0]);
        return 1;
    }
    char *end = NULL;
    const long position = strtol(argv[3], &end, 10);
    if (*end || position < 1 || position > 4032) return 1;
    ds4_tokens input = {0};
    ds4_engine *engine = NULL;
    ds4_session *session = NULL;
    ds4_session_snapshot initial = {0};
    float *serial = NULL, *rows = NULL;
    char err[160] = {0};
    bool exact = true;
    int rc = 1;

    FILE *ids = fopen(argv[2], "r");
    if (!ids) goto done;
    int token;
    while (input.len < position + 5 && fscanf(ids, "%d", &token) == 1) ds4_tokens_push(&input, token);
    fclose(ids);
    if (input.len != position + 5) goto done;

    ds4_engine_options options = {.backend = DS4_BACKEND_CUDA, .model_path = argv[1],
                                  .context_size = 4096, .prefill_chunk = 256};
    if (ds4_engine_open(&engine, &options) != 0 || ds4_session_create(&session, engine, 4096) != 0) goto done;
    const int vocab = ds4_engine_vocab_size(engine);
    serial = malloc((size_t)3 * vocab * sizeof(float));
    rows = malloc((size_t)3 * vocab * sizeof(float));
    if (!serial || !rows) goto done;
    const int *forced = input.v + position;
    ds4_tokens prefix = input;
    prefix.len = (int)position;
    if (ds4_session_sync(session, &prefix, err, sizeof(err)) != 0 ||
        ds4_session_save_snapshot(session, &initial, err, sizeof(err)) != 0) goto done;
    printf("position=%ld forced=%d,%d,%d continuation=%d,%d\n",
           position, forced[0], forced[1], forced[2], forced[3], forced[4]);

    for (unsigned keep = 1; keep <= 3; keep++) {
        if (ds4_session_load_snapshot(session, &initial, err, sizeof(err)) != 0) goto done;
        for (unsigned i = 0; i < keep; i++) if (!evaluate(session, forced[i])) goto done;
        char label[32];
        snprintf(label, sizeof(label), "serial-%u", keep);
        if (ds4_session_copy_logits(session, serial + (size_t)(keep - 1) * vocab, vocab) != vocab ||
            !save_payload(session, argv[4], label)) goto done;
        snprintf(label, sizeof(label), "serial-%u-next", keep);
        if (!evaluate(session, forced[3]) || !evaluate(session, forced[4]) ||
            !save_payload(session, argv[4], label)) goto done;
    }
    if (!save_rows(serial, (size_t)3 * vocab, argv[4], "serial")) goto done;

    for (unsigned depth = 2; depth <= 3; depth++) {
        for (unsigned keep = 1; keep <= depth; keep++) {
            if (ds4_session_load_snapshot(session, &initial, err, sizeof(err)) != 0 ||
                ds4_test_qwen4_verify_block(session, forced, depth, keep, rows) != 0 ||
                ds4_session_pos(session) != position + keep) goto done;
            for (unsigned row = 0; row < depth; row++) {
                const size_t offset = (size_t)row * vocab;
                exact = compare_row(serial + offset, rows + offset, vocab, depth, keep, row) && exact;
            }
            char label[32], reference[32];
            snprintf(label, sizeof(label), "verify-%u-%u", depth, keep);
            if (!save_rows(rows, (size_t)depth * vocab, argv[4], label) || !save_payload(session, argv[4], label)) goto done;
            snprintf(reference, sizeof(reference), "serial-%u", keep);
            exact = compare_payload(session, argv[4], reference, label) && exact;
            snprintf(label, sizeof(label), "verify-%u-%u-next", depth, keep);
            if (!evaluate(session, forced[3]) || !evaluate(session, forced[4]) ||
                !save_payload(session, argv[4], label)) goto done;
            snprintf(reference, sizeof(reference), "serial-%u-next", keep);
            exact = compare_payload(session, argv[4], reference, label) && exact;
        }
    }
    rc = exact ? 0 : 2;
done:
    if (rc == 1) fprintf(stderr, "verifier replay did not complete: %s\n", err);
    free(serial);
    free(rows);
    ds4_session_snapshot_free(&initial);
    ds4_session_free(session);
    ds4_engine_close(engine);
    ds4_tokens_free(&input);
    return rc;
}
