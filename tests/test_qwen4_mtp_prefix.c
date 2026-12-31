#include "ds4_qwen4_mtp_prefix.h"
#include <assert.h>
#include <stdio.h>


static void test_hardware_feedback(void) {
    q4_prefix_fit f = {.hardware=true, .copy_ref={1,1,1}, .file_ref={1,1,1},
                      .cost={{110}, {150}, {190}, {100}, {30}, {45}}};
    q4_prefix_trial t = {.limit=2,.prob=.9,.h2d={1e8,2e8,2e8}};
    q4_prefix_feedback observed[3] = {0};
    f.accept[0][1] = 4;
    f.accept[1][1] = 4;
    /* Even certain acceptance cannot repay the first extension when
     * the target's next row is cheap. */
    assert(q4_prefix_hardware(&f, observed, false, &t) == 0);
    f.cost[4][0] = 80;
    f.cost[5][0] = 80;
    f.cost[1][2] = 80;
    assert(q4_prefix_hardware(&f, observed, false, &t) == 2);
    for (unsigned i = 0; i < 100; ++i)
        q4_prefix_feedback_update(&observed[1], 350, 200, 3e8, 2e8, 1.2e9, 6e8);
    assert(q4_prefix_hardware(&f, observed, false, &t) == 0);
    assert(q4_prefix_scale(0, 0, 1) == 1);
    assert(q4_prefix_scale(0, 32, 1) < 1);
    assert(q4_prefix_scale(8, 32, 1) <= 4);
    q4_prefix_feedback_update(&observed[0], NAN, 10, 0, 0, 0, 0);
    assert(observed[0].samples == 0);
}

int main(void) {
    test_hardware_feedback();
    assert(!q4_prefix_needs_confidence(Q4_PREFIX_OFF));
    assert(!q4_prefix_needs_confidence(Q4_PREFIX_GUARDED));
    assert(q4_prefix_needs_confidence(Q4_PREFIX_COLLECT0));
    assert(q4_prefix_needs_confidence(Q4_PREFIX_COLLECT2));
    assert(q4_prefix_needs_confidence(Q4_PREFIX_FIT));
    assert(q4_prefix_needs_confidence(Q4_PREFIX_TAIL));
    assert(!q4_prefix_parse(NULL) && !q4_prefix_parse("unknown"));
    assert(q4_prefix_parse("beta") == Q4_PREFIX_BETA);
    assert(q4_prefix_parse("logistic") == Q4_PREFIX_LOGISTIC);
    q4_prefix_trial t = {.limit=2, .q={0.8, 0.6}, .ms={100, 150, 200}};
    assert(q4_prefix_stop(&t, 0) == 1);
    assert(fabs(t.threshold[0] - 0.5) < 1e-8 && fabs(t.threshold[1] - 0.75) < 1e-8);
    t.q[1] = 0.9;
    assert(q4_prefix_stop(&t, 0) == 2);
    t.q[0] = 0.5;
    t.ms[2] = 151; /* no leap over a failed test */
    assert(q4_prefix_stop(&t, 0) == 0);
    t.q[0] = 0.6;
    assert(q4_prefix_stop(&t, 0.1) == 0);
    t.limit = 1;
    assert(q4_prefix_stop(&t, 0) == 1);
    t.limit = 0;
    assert(q4_prefix_stop(&t, 0) == 0);

    for (int mode = Q4_PREFIX_BETA; mode <= Q4_PREFIX_LOGISTIC; ++mode) {
        q4_prefix_state s = {0};
        t = (q4_prefix_trial){.limit=2, .chosen=2, .q={0.5, 0.5}};
        q4_prefix_learn(&s, mode, &t, 1, 200, 15);
        assert(s.model[0].trials == 1 && s.model[1].trials == 0);
        q4_prefix_learn(&s, mode, &t, 2, 200, 15);
        assert(s.model[1].trials == 1 && s.model[1].hits == 0);
        q4_prefix_learn(&s, mode, &t, 3, 200, 15);
        assert(s.model[1].hits == 1);
        t.chosen = 0;
        const double trials = s.model[0].trials;
        q4_prefix_learn(&s, mode, &t, 1, 100, 0);
        assert(s.model[0].trials == trials && s.cycles == 4);
        q4_prefix_learn(&s, mode, &t, 2, 100, 0);
        assert(s.cycles == 4);
        /* Start the synthetic steady workload with an untrained estimator. */
        s = (q4_prefix_state){0};
        for (int k = 0; k < 120; ++k) {
            t = (q4_prefix_trial){.limit=2,.h2d={100,70,50},.file={20,10,5}};
            unsigned n = q4_prefix_choose(&s, mode, &t, 0);
            assert(n <= 2 && t.q[0] > 0 && t.q[0] < 1);
            q4_prefix_learn(&s, mode, &t, 1+n, 100+30*n, 5);
        }
        assert(t.chosen == 2 && !t.probe);
        assert((s.model[0].w[0] != 0) == (mode == Q4_PREFIX_LOGISTIC));
        /* More missing bytes can turn a winning prefix into a losing one. */
        t.h2d[1] = 2000;
        t.file[1] = 100;
        assert(q4_prefix_choose(&s, mode, &t, 0.05) == 0);
    }
    q4_prefix_state s = {0};
    for (unsigned i = 0; i < 6; ++i) {
        t = (q4_prefix_trial){.limit=1};
        assert(q4_prefix_choose(&s, Q4_PREFIX_GUARDED, &t, 0) == 1);
        q4_prefix_learn(&s, Q4_PREFIX_GUARDED, &t, 1, 150, 5);
    }
    for (unsigned i = 0; i < 3; ++i) {
        t = (q4_prefix_trial){.limit=1, .observed_first=true, .first_matched=true};
        assert(q4_prefix_choose(&s, Q4_PREFIX_GUARDED, &t, 0) == 0);
        q4_prefix_learn(&s, Q4_PREFIX_GUARDED, &t, 1, 80, 5);
    }
    assert(s.model[0].hits > 2.8 && s.model[1].trials == 0);
    t = (q4_prefix_trial){.limit=1};
    assert(q4_prefix_choose(&s, Q4_PREFIX_GUARDED, &t, 0) == 1);
    assert(t.probe);
    t = (q4_prefix_trial){.limit=0};
    assert(!q4_prefix_choose(&s, Q4_PREFIX_GUARDED, &t, 0));
    s.model[0].hits = s.model[0].trials = 20;
    s.last_anchor = s.cycles;
    t = (q4_prefix_trial){.limit=2};
    assert(q4_prefix_choose(&s, Q4_PREFIX_GUARDED, &t, 0) == 2);
    t = (q4_prefix_trial){.limit=1};
    assert(q4_prefix_choose(&s, Q4_PREFIX_GUARDED, &t, 0) == 1);
    q4_prefix_fit f = {.cost={{110}, {150}, {160}, {100}}};
    t = (q4_prefix_trial){.limit=2,.prob=.8};
    assert(q4_prefix_parse("fit") == Q4_PREFIX_FIT);
    assert(!q4_prefix_read(NULL, &f));
    assert(q4_prefix_fitted(&f, false, &t) == 0); /* equality with A */
    f.accept[0][1] = 2;
    assert(q4_prefix_fitted(&f, false, &t) == 2);
    f.cost[2][2] = 60;
    t.h2d[2] = 1e9;
    assert(q4_prefix_fitted(&f, false, &t) == 1);
    f.margin = 0.3;
    assert(q4_prefix_fitted(&f, false, &t) == 0);
    t.limit = 1;
    f.margin = 0;
    assert(q4_prefix_fitted(&f, true, &t) == 1);
    assert(q4_prefix_choose(&s, Q4_PREFIX_COLLECT2, &t, 0) == 1);
    puts("Qwen4 MTP prefix tests passed");
}
