# Orchestrazione adattiva della memoria e caricamento on-demand dei pesi

Specifica architetturale di riferimento per l'orchestrazione della memoria su
tutti i modelli, gli adapter multimodali e i backend di DS4 / ExMekh Core
(CUDA, Metal, ROCm e backend futuri). Le evidenze sperimentali e il confronto
upstream che hanno portato a questa specifica sono conservati nel
[report diagnostico del 10 dicembre 2026](../diagnostics/adaptive-memory-orchestration-20261210.md).

## 1. Principi vincolanti

Ogni modello LLM, encoder vision, generatore/editor immagini, modello di
embedding o futuro adapter audio/video deve rispettare cinque invarianti:

1. **Gerarchia di memoria esplicita (`VRAM / Unified → RAM → SSD`)**:
   - Nessuna costante fissa tarata su una singola GPU (es. budget o soglie
     hardcoded per RTX 3090 24 GiB). Ogni decisione di budget, tiling,
     reclaim e cache deriva dalla memoria fisica libera e dalla capacità
     totale rilevate a runtime sul dispositivo in uso.
   - Le risorse recuperabili (cache esperti, cache gruppi pesi, cache KV
     ricostruibili) devono essere cedute prima di parcheggiare sessioni o
     rifiutare richieste con `503 insufficient_resources`.
   - Quando un peso caldo viene rilasciato dalla VRAM sotto pressione, deve
     scendere di un livello (`VRAM → RAM`) quando il budget RAM lo consente,
     evitando ricariche fredde da SSD al rientro in chat.
2. **Caricamento strettamente on-demand (demand-driven residency)**:
   - I pesi opzionali o ausiliari (projector vision, encoder/DiT/VAE image,
     modelli embedding e futuri adapter multimodali) **non vengono mappati in
     VRAM/Unified all'avvio del server**.
   - Vengono caricati solo all'arrivo di una richiesta che li usa, mantenuti
     per l'intera durata logica dell'operazione (inclusi batch multi-immagine)
     e rilasciati immediatamente al termine quando l'headroom hardware serve
     agli altri modelli o alla cache esperti/KV.
3. **Velocità complessiva del flusso (end-to-end)**:
   - Il percorso veloce senza tiling né eviction vince sempre quando la
     memoria libera è sufficiente.
   - Il tiling spaziale e lo streaming bounded degradano in modo progressivo
     per evitare `503`, ridurre il session parking e liberare VRAM utile
     alla cache dei pesi ripetuti (es. blocchi DiT attraverso gli 8 passi).
4. **Simmetria tra famiglie di modelli e adapter**:
   - Nessuna whitelist implicita per singolo modello (`if (is_qwen4_35b())`,
     `if (model == GEMMA)`). Le capability di lifecycle e gli handoff della
     suite devono derivare da tabelle esaustive controllate dal compilatore
     e iterare uniformemente su tutti gli adapter registrati.
5. **Nessun degrado silenzioso della semantica**:
   - Le ottimizzazioni di collocazione fisica (reclaim, demotion `VRAM → RAM`,
     tiling con halo/attenzione globale) devono preservare i contratti
     numerici e i gate bit-exact/PSNR dei singoli modelli.

## 2. Contratto lifecycle esaustivo per famiglie LLM (`ds4_lifecycle_caps.h`)

Le capability di lifecycle del motore (`can_trim_cache`, `can_park_session`,
`can_release_weights`, `uses_elastic_cache`, `lazy_vision`) sono definite
in un unico punto in [ds4_lifecycle_caps.h](../../ds4_lifecycle_caps.h) e
consumate da [ds4_lifecycle.inc](../../ds4_lifecycle.inc).

- `ds4_lifecycle_caps_compute(const ds4_lifecycle_caps_input *)`
  usa uno `switch (in->family)` **senza clausola `default:`**, verificato in
  compilazione con `-Werror=switch` da `make test-memory-policy-contracts`.
- `uses_elastic_cache` è `true` per qualunque modello SSD-streamed o CUDA
  tierizzato (inclusi `Qwen4-35B`, `Flash Next` e `Qwen3.8-27B` streamed su
  Metal) ed è esposta al server tramite `ds4_engine_uses_elastic_cache()`,
  evitando whitelist per nome modello.
- L'aggiunta di una nuova famiglia a `ds4_model_family` in `ds4.h` obbliga
  esplicitamente a dichiararne le capability su CUDA, Metal, ROCm e CPU
  prima che la build passi.
- `ds4_suite_chat_should_release_adapter()` centralizza la policy headroom
  con cui gli adapter inattivi della suite cedono i propri pesi al ritorno
  alla chat o prima della vision: rilascia sempre quando l'LLM usa una cache
  elastica (`uses_elastic_cache`) oppure quando il budget non è noto, e per
  LLM densi residenti trattiene l'adapter solo in presenza di surplus reale
  (`free_device_bytes >= 8 GiB` e `resident_bytes <= free_device_bytes / 2`).

## 3. Ciclo di vita vision on-demand (tutti i modelli e backend)

Il percorso vision in [ds4.c](../../ds4.c), [ds4_image.c](../../ds4_image.c),
[ds4_metal.m](../../ds4_metal.m), [rocm/ds4_rocm_runtime.cuh](../../rocm/ds4_rocm_runtime.cuh)
e [ds4_server.c](../../ds4_server.c) segue questo contratto unificato:

1. **Zero caricamento eager all'avvio**: `ds4_engine_open_internal` non
   mappa il projector vision su alcuna famiglia (`Qwen3.8`, `Qwen4-35B`,
   `Flash Next`, `GLM-5.3`, `DeepSeek V4/V4.1`).
2. **Stima zero-alloc prima della GPU**: ogni `vision_kind` espone un
   planner di dimensione/scratch senza allocazioni pesanti
   (`ds4_image_qwen4_plan`, `ds4_image_glm53_plan`, `ds4_image_deepseek4_plan`),
   aggregato in `engine_vision_required_bytes()`.
3. **Preflight headroom-aware**: `engine_vision_free_memory()` interroga la
   memoria libera effettiva del backend attivo (CUDA `cudaMemGetInfo`, ROCm
   `hipMemGetInfo`, Metal `ds4_gpu_metal_resources_reconcile` +
   `ds4_resources_available`). `engine_vision_prepare_vram()` tenta prima il
   reclaim degli esperti (CUDA tiered) o il trim della cache streamed (Metal)
   e imposta `suspend_sessions = true` **solo se** `required > free_available`.
4. **Scope di batch multi-immagine**: `ds4_engine_vision_batch_begin()` e
   `ds4_engine_vision_batch_end()` avvolgono il ciclo sulle immagini di un
   turno in `ds4_server.c`. Il projector viene mappato **una sola volta** per
   tutte le immagini del turno e rilasciato (`engine_vision_release_projector`,
   incluso `ds4_gpu_release_aux_model_map` su CUDA, Metal con
   `madvise(MADV_DONTNEED)` e ROCm) prima che inizi il prefill del trunk LLM.

## 4. Reclaim esperti MoE e demotion `VRAM → RAM`

Per tutti i modelli MoE tierizzati (`Qwen4-35B-A3B`, `Flash Next`,
`Qwen4-Mini` e futuri MoE con cache a livelli) il reclaim in
[ds4_qwen4_reclaim_plan.h](../../ds4_qwen4_reclaim_plan.h) e
[ds4_qwen4_reclaim.cuh](../../ds4_qwen4_reclaim.cuh) rispetta questi vincoli:

- **Compatibilità piena con `EXPERT_POLICY=stable`**: la policy `stable`
  stabilizza i piazzamenti durante il decode ma non blocca il reclaim
  cooperativo per suite o vision. Le arene non permanenti restano
  eleggibili mentre gli `stable_offsets` vengono preservati per il rientro.
- **Bucket geometrici adattivi (`ds4_qwen4_reclaim_plan.h`)**: le arene
  eleggibili (escluse quelle permanenti) sono ordinate coldest-first e
  offerte fino all'**85%** della capacità eleggibile in al più **6 bucket
  geometrici** per `ds4_executor` (scala automaticamente da GPU da 12 GiB a
  80+ GiB) e con granularità **per-arena** per gli shortfall diretti di
  `reclaim_idle` (preflight vision).
- **Demotion asincrona `VRAM → RAM` prima di `cudaFree`**: `demote_reclaimed_arenas`
  ordina gli slot residenti più caldi delle arene in rilascio, verifica in
  sola lettura la disponibilità della RAM cache (`reclaim_ram_can_accept`,
  senza mutare `ram_victim_heaps`), accoda `expert_demote` su
  `expert_copy_stream` e sincronizza lo stream prima del `cudaFree`.
- **Abilitazione coerente**: ogni profilo CUDA tierizzato (`config/qwen4-35b-cuda-standard.env`,
  `config/flash-cuda-standard.env` e profili futuri) imposta
  `DS4_CUDA_QWEN4_SUITE_EXPERT_RECLAIM=1`; `ds4.c` non restringe il reclaim
  a una sola taglia di modello e `ds4_server.c` lo attiva sia con
  `--suite-config` sia con `--vision`.

## 5. Pianificazione adattiva, tiling VAE e handoff simmetrico della suite

### Pipeline Qwen-Image e futuri adapter ad alta risoluzione

In [ds4_qwen_image_vae.c](../../ds4_qwen_image_vae.c) e
[ds4_qwen_image_pipeline.c](../../ds4_qwen_image_pipeline.c):

- **VAE decode multi-tier**: il planner genera tier con core
  `{0, 65, 33, 17, 9, 5, 3}` (dove `step = core - 1` è potenza di 2,
  eliminando gli sliver tile di bordo) potati al pavimento
  `max(min_denoise, min_enc)` così da non introdurre varianti dominate.
- **Stima esatta dei tile**: `va_tile_max_span(dim, core, halo, overlap)`
  calcola lo span effettivo massimo della griglia invece del caso peggiore
  teorico `core + 2*halo`, evitando sovrastime sulle griglie 2×2.
- **Preferenza velocità vs residenza**: un costo proporzionale ai latenti
  extra di overlap (`256 KiB/latente × images`) garantisce che `core=0`
  (untiled) vinca sempre quando entra in VRAM senza eviction distruttive,
  mentre i tier tiled vincono contro session parking e `NOMEM`, e si
  abbinano a `expand_stream_cache` per espandere la cache blocchi DiT.
  `admitted_blocks` e `ds4_qwen_image_job_admission_hint` valutano gli
  stessi piani tiled.
- **VAE encode tiled per `/v1/images/edits`**:
  `ds4_qwen_image_vae_plan_encode_tiled` / `ds4_qwen_image_vae_encode_planned`
  applicano il tiling a `conv_in + down_blocks[0..4]` con `halo = 14`
  (superiore al campo recettivo esatto `8,75`), ricompongono in staging
  host (~24 MiB) ed eseguono `va_mid` globale esatto sul latente completo.

### Handoff simmetrico della suite (`ds4_server_suite.inc`)

In [ds4_server_suite.inc](../../ds4_server_suite.inc):

- `suite_prepare_chat_locked` (chiamata sia dal worker chat sia da
  `request_tokenize_multimodal_prompt` prima di mappare il projector vision)
  e `suite_collect_victims` iterano simmetricamente su **tutti** gli adapter
  registrati in `SUITE_MODELS` (attualmente `Qwen-Image` ed
  `EmbeddingGemma-2`, e automaticamente ogni futuro adapter
  audio/video/immagine aggiunto alla tabella).
- Al ritorno alla chat o all'ingresso di un turno multimodale, ciascun
  adapter con pesi residenti viene rilasciato in modo uniforme tramite
  `suite_release_model_weights` / `suite_drop_model_weights` quando
  `ds4_suite_chat_should_release_adapter()` rileva che chat/vision necessita
  headroom, aggiornando immediatamente lo snapshot del catalogo
  (`suite_catalog_refresh`); con surplus abbondante su LLM densi residenti
  (es. GPU da 48–80 GiB o Unified capienti) gli adapter piccoli e caldi
  possono restare residenti per accelerare le chiamate successive senza
  eviction inutili.

## 6. Checklist per futuri modelli, adapter e backend

Prima di integrare un nuovo modello LLM, un nuovo encoder vision, un nuovo
adapter della suite o un nuovo backend acceleratore:

1. **Nuova famiglia LLM (`ds4_model_family`)**: aggiungere il relativo `case`
   in [ds4_lifecycle_caps.h](../../ds4_lifecycle_caps.h) per tutti i backend
   (la build con `-Werror=switch` fallisce se manca) e verificare che il
   caricamento vision sia lazy e coperto dal batch scope.
2. **Nuovo encoder vision (`ds4_vision_kind`)**: aggiungere un planner
   zero-alloc in `ds4_image.c/.h`, collegarlo a `engine_vision_required_bytes`
   in `ds4.c`, garantire `ds4_gpu_release_aux_model_map` su tutti i backend
   supportati ed evitare qualsiasi mapping all'avvio.
3. **Nuovo modello MoE tierizzato**: riusare `ds4_qwen4_reclaim_plan.h`,
   abilitare `DS4_CUDA_QWEN4_SUITE_EXPERT_RECLAIM=1` nel profilo `.env` e
   preservare la demotion `VRAM → RAM` prima del rilascio GPU.
4. **Nuovo adapter multimodale nella suite (immagine/audio/video/embedding)**:
   registrarlo in `SUITE_MODELS` con callback di stima/rilascio pesi così da
   ereditare automaticamente `suite_prepare_chat` e `suite_collect_victims`;
   fornire varianti progressive (untiled/resident → streamed/tiled) guidate
   dalla memoria libera reale.
5. **Verifica obbligatoria dei contratti CPU-only** (eseguibili su qualsiasi
   host, inclusi target non verificabili su hardware locale):

```sh
make test-memory-policy-contracts test-memory-policy-matrix \
  test-qwen4-reclaim-plan test-qwen-image-cache-budget \
  test-executor test-resources test-suite-http
```

## 7. Stato di verifica hardware

- **Verificato su hardware reale (RTX 3090 24 GiB CUDA `sm_86`)**:
  `Qwen4-35B-A3B-Q8_0` (`EXPERT_POLICY=stable`, `--ctx 65536`),
  `Qwen3.8-27B-UD-Q4_K_S` (`--ctx 16384`), `Qwen-Image-2.1-Turbo`
  (`1024×1024`, `2048×1152`, `2048×1536`, `2048×2048` + edit `2048×2048`),
  `google/embeddinggemma-2` e vision multi-immagine CUDA. Dati completi in
  [adaptive-memory-orchestration-20261210.md](../diagnostics/adaptive-memory-orchestration-20261210.md).
- **`NOT_VERIFIED_ON_HARDWARE`**: Apple Silicon / Metal, AMD ROCm / HIP e
  modelli non presenti localmente (`Flash Next Q2`, `GLM-5.3`,
  `DeepSeek V4 / V4.1`) sono coperti dai test di contratto/simulazione
  CPU-only e dalla compilazione, ma richiedono qualifica dedicata sul
  rispettivo hardware prima di essere dichiarati verificati live.
