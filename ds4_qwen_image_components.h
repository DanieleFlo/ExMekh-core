#ifndef DS4_QWEN_IMAGE_COMPONENTS_H
#define DS4_QWEN_IMAGE_COMPONENTS_H
/* Private component API. Memory queries never allocate or enter model scopes. */
#include "ds4_qwen_image_dit.h"
#include "ds4_qwen_image_vae.h"
/* Packed FP32 noise and latents are contiguous by image. Trace observes the
 * first image, while cancellation applies to the whole batch. */
ds4_status qi_dit_generate_batch(ds4_qwen_image_dit *, ds4_qwen_image_dit_input *,
                                 const float *noise, uint64_t seed, uint32_t batch,
                                 const ds4_qwen_image_observer *, ds4_num_buffer **);
void qi_encoder_memory(ds4_qwen_image_encoder *, bool vision, uint64_t *weights,
                       uint64_t *resident);
void qi_dit_memory(ds4_qwen_image_dit *, uint32_t total, uint32_t target,
                   uint32_t prefix, uint32_t query_span, uint32_t batch,
                   ds4_qwen_image_dit_memory *, uint64_t *resident);
void qi_vae_memory(ds4_qwen_image_vae *, uint64_t *weights, uint64_t *resident);
/* Validated reference geometry; transient memory excludes resident weights. */
void qi_vae_encode_memory(const ds4_qwen_image_reference *,
                          ds4_runtime_estimate *);
/* Pure decode/encode plan calculations and VAE-owned tiling helpers. */
ds4_status qi_vae_decode_plan_estimate(uint32_t latent_h, uint32_t latent_w,
                                       uint32_t core, uint64_t weights,
                                       ds4_qwen_image_vae_plan *);
ds4_status qi_vae_encode_plan_estimate(uint32_t image_h, uint32_t image_w,
                                       uint32_t core, uint64_t weights,
                                       ds4_qwen_image_vae_encode_plan *);
uint64_t qi_vae_decode_extra_latents(const ds4_qwen_image_vae_plan *);
uint64_t qi_vae_encode_extra_latents(uint32_t image_h, uint32_t image_w,
                                     uint32_t core);
ds4_status qi_vae_decode_tiers(ds4_qwen_image_vae *, uint32_t image_w,
                               uint32_t image_h, uint32_t explicit_core,
                               uint64_t weights_override,
                               ds4_qwen_image_vae_plan *plans, uint32_t cap,
                               uint32_t *count_out);
uint32_t qi_vae_select_encode_core(uint32_t ref_h, uint32_t ref_w,
                                   uint64_t weights, uint64_t min_weights,
                                   uint64_t target_cap, uint64_t *device_out,
                                   uint64_t *host_out);
ds4_status qi_vae_encode_with_core(ds4_qwen_image_vae *,
                                   const ds4_qwen_image_reference *,
                                   uint32_t core,
                                   const ds4_qwen_image_observer *,
                                   ds4_num_buffer **);
ds4_status qi_encoder_load(ds4_qwen_image_encoder *, bool vision);
ds4_status qi_dit_load(ds4_qwen_image_dit *);
ds4_status qi_vae_load(ds4_qwen_image_vae *);
#endif
