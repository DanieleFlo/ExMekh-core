/* Small planner-only fixture: no model, mapping, numeric execution or GPU. */
#include "../ds4_qwen_image_pipeline.c"
#include "ds4_numeric_internal.h"
#include <assert.h>

static ds4_status idle(void *context) { (void)context; return DS4_STATUS_OK; }
static void idle_discard(void *context) { (void)context; }
static void make_request(ds4_qwen_image_job *job) {
  memset(job, 0, sizeof(*job));
  job->request.groups = job->groups;
  job->request.group_count = COMPONENT_COUNT;
  job->request.variants = job->variants;
  job->request.variant_count = BASE_VARIANT_COUNT;
  job->request.victims = job->victims;
  for (uint32_t component = 0; component < COMPONENT_COUNT; component++)
    job->groups[component] = (ds4_execution_group){
        .load = idle, .release = idle,
        .memory.bytes[DS4_MEMORY_DEVICE] = 4000};
  const uint64_t scratch[PHASE_COUNT] = {700, 400, 500, 1000};
  for (size_t variant = 0; variant < BASE_VARIANT_COUNT; variant++) {
    job->variants[variant] = (ds4_execution_variant){
        .steps = job->steps[variant], .step_count = PHASE_COUNT,
        .cost = 100000 + variant, .streamed = variant >= RESIDENT_VARIANTS};
    for (uint32_t component = 0; component < COMPONENT_COUNT; component++)
      job->weight_limits[variant][component] = 1000;
    for (uint32_t phase = 0; phase < PHASE_COUNT; phase++)
      job->steps[variant][phase] = (ds4_execution_step){
          .id = phase, .groups = variant < RESIDENT_VARIANTS ? 7 : 0,
          .working.bytes = {[DS4_MEMORY_DEVICE] = 1000 + scratch[phase],
                            [DS4_MEMORY_HOST] = 100}};
  }
}
static void check_capacity(uint64_t host_limit, uint64_t device_peak) {
  ds4_resources *resources = NULL;
  ds4_resource *cache = NULL;
  assert(!ds4_resources_create(&resources));
  assert(!ds4_resources_set_unified_memory(resources, true));
  ds4_resource_budget host = {.limit = host_limit, .margin = 200};
  ds4_resource_budget device = {.limit = 3500, .margin = 100};
  assert(!ds4_resources_set_budget(resources, DS4_MEMORY_HOST, &host));
  assert(!ds4_resources_set_budget(resources, DS4_MEMORY_DEVICE, &device));
  ds4_resource_spec spec = {.owner = 1, .location = DS4_MEMORY_HOST, .device = -1,
                            .requested = 1000, .allocated = 1000, .live = 1000};
  assert(!ds4_resource_register(resources, &spec, &cache));
  ds4_qwen_image_job job;
  make_request(&job);
  ds4_execution_victim victim = {.kind = DS4_RECLAIM_CACHE, .cost = 100000,
                                  .release = idle,
                                  .reclaimed.bytes[DS4_MEMORY_HOST] = 1000};
  job.request.victims = &victim;
  job.request.victim_count = 1;
  ds4_execution_plan before, after;
  assert(!ds4_execution_plan_build(resources, &job.request, &before));
  assert(before.variant == RESIDENT_VARIANTS && !before.victims);
  assert(!expand_stream_cache(&job, resources));
  ds4_resource_info cached;
  assert(!ds4_resource_inspect(cache, &cached));
  assert(cached.spec.live == 1000 && cached.spec.allocated == 1000);
  assert(!ds4_execution_plan_build(resources, &job.request, &after));
  assert(after.variant == before.variant && after.victims == before.victims);
  assert(after.peak.bytes[DS4_MEMORY_DEVICE] == device_peak);
  assert(job.weight_limits[after.variant][ENCODER] == device_peak - 400);
  assert(job.weight_limits[after.variant][DIT] == device_peak - 500);
  assert(job.weight_limits[after.variant][VAE] == device_peak - 1000);
  for (size_t variant = RESIDENT_VARIANTS + 1; variant < BASE_VARIANT_COUNT; variant++)
    for (uint32_t component = 0; component < COMPONENT_COUNT; component++)
      assert(job.weight_limits[variant][component] == 1000);
  // One more byte needs either extra eviction or a larger explicit cap.
  ds4_execution_request trial = job.request;
  size_t variant = after.variant;
  trial.variants = job.variants + variant;
  trial.variant_count = 1;
  for (uint32_t component = 0; component < COMPONENT_COUNT; component++) {
    uint64_t limit = job.weight_limits[variant][component];
    set_stream_limit(&job, variant, component, limit + 1);
    ds4_status status = ds4_execution_plan_build(resources, &trial, &after);
    assert(status == DS4_STATUS_NOMEM || (!status && after.victims));
    set_stream_limit(&job, variant, component, limit);
  }
  ds4_resource_budget unchanged;
  assert(!ds4_resources_get_budget(resources, DS4_MEMORY_HOST, &unchanged));
  assert(unchanged.limit == host.limit && unchanged.margin == host.margin);
  assert(!ds4_resource_release(cache));
  assert(!ds4_resources_close(resources));
}
static void check_refusal(void) {
  ds4_resources *resources = NULL;
  assert(!ds4_resources_create(&resources));
  ds4_resource_budget device = {.limit = 999};
  assert(!ds4_resources_set_budget(resources, DS4_MEMORY_DEVICE, &device));
  ds4_qwen_image_job job;
  make_request(&job);
  assert(!expand_stream_cache(&job, resources));
  ds4_execution_plan plan;
  assert(ds4_execution_plan_build(resources, &job.request, &plan) == DS4_STATUS_NOMEM);
  for (size_t variant = 0; variant < BASE_VARIANT_COUNT; variant++)
    for (uint32_t component = 0; component < COMPONENT_COUNT; component++)
      assert(job.weight_limits[variant][component] == 1000);
  assert(!ds4_resources_close(resources));
}
static ds4_status refresh_once_per_plan(void *context) {
  unsigned *samples = context;
  return ++*samples == 2 ? DS4_STATUS_NOT_READY : DS4_STATUS_OK;
}
static void check_fallback_retry(void) {
  ds4_resources *resources = NULL;
  ds4_runtime *runtime = NULL;
  ds4_numeric *numeric = NULL;
  unsigned samples = 0;
  const ds4_numeric_ops ops = {.fence = idle, .refresh_memory = refresh_once_per_plan};
  assert(!ds4_resources_create(&resources));
  assert(!ds4_runtime_create(&runtime, NULL, NULL));
  assert(!ds4_numeric_create(&numeric, &ops, &samples, resources, 701, true));
  ds4_resource_budget device = {.limit = 2300};
  assert(!ds4_resources_set_budget(resources, DS4_MEMORY_DEVICE, &device));
  ds4_resource *cache = NULL;
  ds4_resource_spec spec = {.owner = 701, .location = DS4_MEMORY_DEVICE,
                            .requested = 800, .allocated = 800, .live = 800};
  assert(!ds4_resource_register(resources, &spec, &cache));
  ds4_qwen_image_pipeline pipeline = {.num = numeric, .runtime = runtime};
  ds4_qwen_image_job job;
  make_request(&job);
  job.pipeline = &pipeline;
  job.resident[VAE] = 800;
  assert(!create_execution(&job));
  ds4_execution_plan plan;
  assert(!ds4_qwen_image_job_plan(&job, &plan) && samples == 1);
  assert(plan.victims == 1 && job.request.victim_count == 1);
  assert(ds4_qwen_image_job_plan(&job, &plan) == DS4_STATUS_NOT_READY);
  assert(!ds4_qwen_image_job_plan(&job, &plan) && samples == 3);
  assert(plan.victims == 1 && job.request.victim_count == 1);
  ds4_resource_info cached;
  assert(!ds4_resource_inspect(cache, &cached) && cached.spec.live == 800);
  assert(!ds4_execution_close(job.execution));
  assert(!ds4_resource_release(cache));
  assert(!ds4_numeric_close(numeric));
  ds4_runtime_release(runtime);
  assert(!ds4_resources_close(resources));
}
static const uint64_t GIB = UINT64_C(1024) * 1024 * 1024;
static const uint64_t MIB = UINT64_C(1024) * 1024;

/* Real Qwen-Image-2.1-Turbo weight dimensions and component memory formulas. */
static void make_real_qwen_image_job(ds4_qwen_image_job *job, uint32_t width,
                                     uint32_t height, uint32_t explicit_core,
                                     const ds4_execution_victim *victims,
                                     size_t victim_count) {
  memset(job, 0, sizeof(*job));
  job->images = 1;
  job->text = 128;
  job->prefix = 128;
  job->target_count = (uint64_t)width * height / 4;
  uint32_t target_tokens = (uint32_t)(job->target_count / 64);
  job->total = job->prefix + target_tokens;
  uint64_t vae_weights = 675480808ull; /* 0.629 GiB */
  assert(!plan_decode_impl(job, NULL, width, height, explicit_core, vae_weights));
  plan_metrics m = {0};
  m.weights[ENCODER] = 15045000000ull; /* 14.012 GiB */
  m.weights[DIT] = 14230000000ull;     /* 13.253 GiB */
  m.weights[VAE] = vae_weights;
  m.min_weights[ENCODER] = 385875968ull; /* 368.0 MiB */
  m.min_weights[DIT] = 436208128ull;     /* 416.0 MiB */
  m.min_weights[VAE] = 518096424ull;     /* 494.1 MiB */
  /* Encoder activation estimate for short prompt (~256 MiB device, 128 MiB host). */
  m.enc_device = 256 * MIB;
  m.enc_host = 128 * MIB;
  /* Exact qi_dit_memory formula (D=4096, FF=12288, +128 MiB cuBLAS linear ws). */
  const uint64_t D = 4096;
  uint32_t query_span = target_tokens > job->text ? target_tokens : job->text;
  m.dit.weights = m.weights[DIT];
  m.dit.prefix_cache = (uint64_t)job->prefix * D * 4 * 32;
  m.dit.first_step =
      ((uint64_t)job->total * 62 + (uint64_t)query_span * 14) * D + 64 * MIB +
      128 * MIB;
  m.dit.host = 65536 + (uint64_t)job->total * (12 + 128 * sizeof(float)) +
               (uint64_t)target_tokens * 64 * 4;
  m.persistent_denoise =
      job->target_count * 4 + (uint64_t)job->text * 16384;
  build_plan_variants(job, &m, victims, victim_count);
}

static void check_hardware_profile(const char *label, bool unified,
                                   uint64_t device_limit, uint64_t host_limit,
                                   uint64_t llm_resident, uint64_t reclaimable_experts,
                                   uint32_t width, uint32_t height,
                                   bool expect_untiled, bool expect_zero_victims) {
  ds4_resources *rs = NULL;
  ds4_resource *llm_res = NULL;
  assert(!ds4_resources_create(&rs));
  assert(!ds4_resources_set_unified_memory(rs, unified));
  ds4_resource_budget dev = {.limit = device_limit, .margin = 256 * MIB};
  ds4_resource_budget host = {.limit = host_limit, .margin = 512 * MIB};
  assert(!ds4_resources_set_budget(rs, DS4_MEMORY_DEVICE, &dev));
  assert(!ds4_resources_set_budget(rs, DS4_MEMORY_HOST, &host));
  if (llm_resident) {
    ds4_resource_spec spec = {.owner = 10, .location = DS4_MEMORY_DEVICE,
                              .requested = llm_resident, .allocated = llm_resident,
                              .live = llm_resident};
    assert(!ds4_resource_register(rs, &spec, &llm_res));
  }
  ds4_execution_victim victims[8];
  size_t victim_count = 0;
  /* Offer geometric reclaimable expert cache buckets, plus one session victim. */
  uint64_t rem = reclaimable_experts;
  uint64_t bucket = 512 * MIB;
  while (rem && victim_count < 6) {
    uint64_t chunk = rem < bucket ? rem : bucket;
    if (victim_count == 5)
      chunk = rem;
    victims[victim_count] = (ds4_execution_victim){
        .kind = DS4_RECLAIM_CACHE,
        .cost_reclaim = true,
        .reclaimed.bytes = {[DS4_MEMORY_DEVICE] = chunk},
        .cost = chunk * 2,
        .release = idle};
    victim_count++;
    rem -= chunk;
    bucket *= 2;
  }
  uint32_t session_bit = 0;
  if (llm_resident) {
    session_bit = UINT32_C(1) << victim_count;
    victims[victim_count++] = (ds4_execution_victim){
        .kind = DS4_RECLAIM_SESSION,
        .reclaimed.bytes = {[DS4_MEMORY_DEVICE] = 2 * GIB},
        .cost = 4 * GIB,
        .quiesce = idle,
        .save = idle,
        .release = idle,
        .restore = idle,
        .discard = idle_discard};
  }
  ds4_qwen_image_job *job = calloc(1, sizeof(*job));
  assert(job);
  make_real_qwen_image_job(job, width, height, 0, victims, victim_count);
  assert(!expand_stream_cache(job, rs));
  ds4_execution_plan plan;
  ds4_status st = ds4_execution_plan_build(rs, &job->request, &plan);
  if (st != DS4_STATUS_OK) {
    fprintf(stderr, "FAIL %s %ux%u: status=%d\n", label, width, height, st);
    assert(st == DS4_STATUS_OK);
  }
  const ds4_qwen_image_vae_plan *chosen_decode =
      &job->decode_plans[job->variant_decode[plan.variant]];
  /* Must never park sessions when adaptive tiling + expert reclaim suffices. */
  assert((plan.victims & session_bit) == 0);
  if (expect_untiled)
    assert(chosen_decode->core == 0);
  if (expect_zero_victims)
    assert(plan.victims == 0);
  if (job->variants[plan.variant].streamed) {
    /* DiT weight cache must expand beyond its single-block minimum when headroom exists. */
    assert(job->weight_limits[plan.variant][DIT] > 436208128ull);
  }
  free(job);
  if (llm_res)
    assert(!ds4_resource_release(llm_res));
  assert(!ds4_resources_close(rs));
}

static void check_real_hardware_matrix(void) {
  static const uint32_t sizes[][2] = {
      {1024, 1024}, {2048, 1152}, {2048, 1536}, {2048, 2048}};
  for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
    uint32_t w = sizes[i][0], h = sizes[i][1];
    /* RTX 3090 24 GiB with Qwen4-35B resident (21 GiB total, 7.5 GiB reclaimable). */
    check_hardware_profile("3090-24G-qwen4", false, 23 * GIB, 48 * GIB,
                           21 * GIB, 7500 * MIB, w, h, false, false);
    /* Standalone 24 GiB GPU (no LLM): all 2K sizes fit untiled with zero victims. */
    check_hardware_profile("discrete-24G-idle", false, 23 * GIB, 48 * GIB,
                           0, 0, w, h, true, true);
    /* Discrete 12 GiB & 16 GiB GPUs (no LLM): 2K sizes fit adaptively via tiling. */
    check_hardware_profile("discrete-12G", false, 11 * GIB, 32 * GIB,
                           0, 0, w, h, w == 1024 && h == 1024, true);
    check_hardware_profile("discrete-16G", false, 15 * GIB, 32 * GIB,
                           0, 0, w, h, w * h <= 2048u * 1536u, true);
    /* Discrete 48 GiB GPU: resident & untiled with zero victims. */
    check_hardware_profile("discrete-48G", false, 47 * GIB, 96 * GIB,
                           0, 0, w, h, true, true);
    /* Unified 24 GiB, 36 GiB, 64 GiB (e.g. Apple Silicon / DGX Spark). */
    check_hardware_profile("unified-24G", true, 18 * GIB, 22 * GIB,
                           0, 0, w, h, true, true);
    check_hardware_profile("unified-36G-llm", true, 28 * GIB, 34 * GIB,
                           16 * GIB, 4 * GIB, w, h, false, false);
    check_hardware_profile("unified-64G", true, 52 * GIB, 60 * GIB,
                           0, 0, w, h, true, true);
  }
  /* Explicit vae_core must be respected strictly. */
  ds4_qwen_image_job *explicit_job = calloc(1, sizeof(*explicit_job));
  assert(explicit_job);
  make_real_qwen_image_job(explicit_job, 2048, 2048, 16, NULL, 0);
  assert(explicit_job->decode_plan_count == 1 &&
         explicit_job->decode_plans[0].core == 16 &&
         explicit_job->explicit_vae_core);
  free(explicit_job);

  /* 2K image editing (2048x2048 reference -> 2048x2048 & 1024x1024 target) on
   * RTX 3090 24 GiB with Qwen4 resident + reclaimable experts must admit cleanly
   * via tiled VAE encode without session parking. */
  static const uint32_t edit_targets[][2] = {{2048, 2048}, {1024, 1024}};
  for (size_t i = 0; i < 2; i++) {
    ds4_resources *rs = NULL;
    ds4_resource *llm_res = NULL;
    assert(!ds4_resources_create(&rs));
    ds4_resource_budget dev = {.limit = 23 * GIB, .margin = 256 * MIB};
    ds4_resource_budget host = {.limit = 48 * GIB, .margin = 512 * MIB};
    assert(!ds4_resources_set_budget(rs, DS4_MEMORY_DEVICE, &dev));
    assert(!ds4_resources_set_budget(rs, DS4_MEMORY_HOST, &host));
    ds4_resource_spec spec = {.owner = 10, .location = DS4_MEMORY_DEVICE,
                              .requested = 21 * GIB, .allocated = 21 * GIB, .live = 21 * GIB};
    assert(!ds4_resource_register(rs, &spec, &llm_res));
    ds4_execution_victim victims[5] = {
        {.kind = DS4_RECLAIM_CACHE, .cost_reclaim = true, .reclaimed.bytes = {[DS4_MEMORY_DEVICE] = 1 * GIB}, .cost = 2 * GIB, .release = idle},
        {.kind = DS4_RECLAIM_CACHE, .cost_reclaim = true, .reclaimed.bytes = {[DS4_MEMORY_DEVICE] = 2 * GIB}, .cost = 4 * GIB, .release = idle},
        {.kind = DS4_RECLAIM_CACHE, .cost_reclaim = true, .reclaimed.bytes = {[DS4_MEMORY_DEVICE] = 4 * GIB}, .cost = 8 * GIB, .release = idle},
        {.kind = DS4_RECLAIM_CACHE, .cost_reclaim = true, .reclaimed.bytes = {[DS4_MEMORY_DEVICE] = 2 * GIB}, .cost = 4 * GIB, .release = idle},
        {.kind = DS4_RECLAIM_SESSION, .reclaimed.bytes = {[DS4_MEMORY_DEVICE] = 2 * GIB}, .cost = 4 * GIB,
         .quiesce = idle, .save = idle, .release = idle, .restore = idle, .discard = idle_discard},
    };
    ds4_qwen_image_job *ej = calloc(1, sizeof(*ej));
    assert(ej);
    uint32_t tw = edit_targets[i][0], th = edit_targets[i][1];
    ej->images = 1;
    ej->references = 1;
    ej->text = 128;
    ej->ref_count = (uint64_t)2048 * 2048 / 4;
    ej->prefix = 128 + (2048 / 16) * (2048 / 16);
    ej->target_count = (uint64_t)tw * th / 4;
    ej->total = ej->prefix + (uint32_t)(ej->target_count / 64);
    assert(!plan_decode_impl(ej, NULL, tw, th, 0, 675480808ull));
    plan_metrics em = {0};
    em.weights[ENCODER] = 15045000000ull;
    em.weights[DIT] = 14230000000ull;
    em.weights[VAE] = 675480808ull;
    em.min_weights[ENCODER] = 385875968ull;
    em.min_weights[DIT] = 436208128ull;
    em.min_weights[VAE] = 518096424ull;
    em.max_ref_width = 2048;
    em.max_ref_height = 2048;
    ds4_qwen_image_vae_encode_plan full_enc;
    assert(!qi_vae_encode_plan_estimate(2048, 2048, 0, em.weights[VAE], &full_enc));
    em.vae_encode_device = full_enc.device;
    em.vae_encode_host = full_enc.host;
    em.enc_device = 512 * MIB;
    em.enc_host = 256 * MIB;
    em.dit.weights = em.weights[DIT];
    em.dit.prefix_cache = (uint64_t)ej->prefix * 4096 * 4 * 32;
    em.dit.first_step = ((uint64_t)ej->total * 62 + (uint64_t)(2048 / 16) * (2048 / 16) * 14) * 4096 + 192 * MIB;
    em.dit.host = 65536 + (uint64_t)ej->total * (12 + 128 * sizeof(float)) + (ej->target_count / 64) * 64 * 4;
    em.persistent_denoise = ej->target_count * 4 + ej->ref_count * 4 + (uint64_t)ej->text * 16384;
    build_plan_variants(ej, &em, victims, 5);
    assert(!expand_stream_cache(ej, rs));
    ds4_execution_plan ep;
    assert(ds4_execution_plan_build(rs, &ej->request, &ep) == DS4_STATUS_OK);
    /* Must select tiled encode and NOT park sessions. */
    assert(ej->variant_encode_core[ep.variant] != 0);
    assert((ep.victims & (UINT32_C(1) << 4)) == 0);
    /* For 2K ref -> 1K target, decode stays untiled while encode tiles! */
    if (tw == 1024 && th == 1024)
      assert(ej->decode_plans[ej->variant_decode[ep.variant]].core == 0);
    free(ej);
    assert(!ds4_resource_release(llm_res));
    assert(!ds4_resources_close(rs));
  }
}

static void check_256k_chat_image_admission(void) {
  ds4_resources *resources = NULL;
  ds4_numeric *numeric = NULL;
  ds4_runtime *runtime = NULL;
  ds4_resource *chat = NULL;
  assert(!ds4_resources_create(&resources));
  assert(!ds4_numeric_cpu(&numeric, resources, 500));
  assert(!ds4_runtime_create(&runtime, NULL, NULL));

  /* RTX 3090 after a 21k-token prompt in a 256k Qwen4 Q8 context.
   * Model the observed physical headroom and the six reclaim groups.
   * The ledger's device usage is lower than the total driver usage. */
  const uint64_t occupied = UINT64_C(21942150912);
  const uint64_t free_device = 1070 * MIB;
  ds4_resource_budget device = {.limit = 24 * GIB, .margin = 256 * MIB};
  ds4_resource_budget host = {.limit = 48 * GIB, .margin = 512 * MIB};
  assert(!ds4_resources_set_budget(resources, DS4_MEMORY_DEVICE, &device));
  assert(!ds4_resources_set_budget(resources, DS4_MEMORY_HOST, &host));
  ds4_resource_spec session = {.owner = 10, .location = DS4_MEMORY_DEVICE,
                              .allocated = occupied, .requested = occupied,
                              .live = occupied};
  assert(!ds4_resource_register(resources, &session, &chat));
  assert(!ds4_resources_reconcile(resources, DS4_MEMORY_DEVICE, free_device, true));

  const uint64_t expert_bytes[] = {348270592, 536870912, 1073741824,
                                   2147483648, 4294967296, 3863248896};
  ds4_execution_victim experts[sizeof(expert_bytes) / sizeof(*expert_bytes)];
  for (size_t i = 0; i < sizeof(experts) / sizeof(*experts); i++) {
    experts[i] = (ds4_execution_victim){
        .kind = DS4_RECLAIM_CACHE,
        .cost_reclaim = true,
        .cost = expert_bytes[i] * 2,
        .reclaimed.bytes = {[DS4_MEMORY_DEVICE] = expert_bytes[i]},
        .release = idle};
  }
  ds4_qwen_image_pipeline pipeline = {.num = numeric, .runtime = runtime};
  ds4_qwen_image_job *job = calloc(1, sizeof(*job));
  assert(job);
  ds4_execution_plan plan;
  make_real_qwen_image_job(job, 2048, 1536, 0, NULL, 0);
  job->pipeline = &pipeline;
  assert(!create_execution(job));
  assert(ds4_qwen_image_job_plan(job, &plan) == DS4_STATUS_NOMEM);
  assert(!ds4_execution_close(job->execution));

  make_real_qwen_image_job(job, 2048, 1536, 0,
                           experts, sizeof(experts) / sizeof(*experts));
  job->pipeline = &pipeline;
  assert(!create_execution(job));
  assert(!ds4_qwen_image_job_plan(job, &plan));
  assert(plan.victims && plan.peak.bytes[DS4_MEMORY_DEVICE] > free_device);
  assert(job->decode_plans[job->variant_decode[plan.variant]].core != 0);
  assert(job->width == 2048 && job->height == 1536);
  ds4_resource_info live;
  assert(!ds4_resource_inspect(chat, &live) && live.spec.live == occupied);
  assert(!ds4_execution_close(job->execution));
  free(job);
  assert(!ds4_resource_release(chat));
  assert(!ds4_numeric_close(numeric));
  ds4_runtime_release(runtime);
  assert(!ds4_resources_close(resources));
}

int main(void) {
  ds4_qwen_image_size landscape = scaled_size((ds4_qwen_image_size){2048, 1152}, 42);
  assert(landscape.width == 1344 && landscape.height == 768);
  ds4_qwen_image_size portrait = scaled_size((ds4_qwen_image_size){1152, 2048}, 42);
  assert(portrait.width == 768 && portrait.height == 1344);
  ds4_qwen_image_size thin = scaled_size((ds4_qwen_image_size){2048, 32}, 1);
  assert(thin.width == 32 && thin.height == 32);
  assert(!ds4_qwen_image_job_admission_hint(NULL).estimated_max_pixels);
  assert(ds4_numeric_refresh_memory(NULL) == DS4_STATUS_INVALID);
  ds4_resources *resources = NULL;
  ds4_numeric *numeric = NULL;
  assert(!ds4_resources_create(&resources));
  assert(!ds4_numeric_cpu(&numeric, resources, 701));
  assert(ds4_numeric_refresh_memory(numeric) == DS4_STATUS_UNSUPPORTED);
  assert(!ds4_numeric_close(numeric));
  assert(!ds4_resources_close(resources));
  check_capacity(4000, 2700); /* Unified physical host budget is limiting. */
  check_capacity(5000, 3400); /* Explicit Metal/device cap is limiting. */
  check_refusal();
  check_fallback_retry();
  check_real_hardware_matrix();
  check_256k_chat_image_admission();
  puts("Image cache budget: PASS byte limits, unified reserve, retry, hardware matrix, and 256k chat pressure");
}
