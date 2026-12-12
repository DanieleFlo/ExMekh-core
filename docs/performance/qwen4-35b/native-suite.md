# Qwen4-35B con la suite nativa

## Baseline CUDA · 2026-12-07

Misura singola su RTX 3090, commit `0c9d95bdd9b5bb8cd54742cf1936054269a0ae6e`.
Qwen4-35B-A3B UD-Q6_K_XL, projector F16, `--ctx 4096 --no-mtp`, suite
BF16 di `config/native-suite.example.json`. Qwen4 ha chiamato il tool per
un quadrato rosso su sfondo bianco. Qwen-Image ha generato un PNG 256×256
con seed 17. Qwen4 ha ricevuto il PNG come risultato del tool e ha
riconosciuto la forma e il colore, oltre a ricordare un identificatore
presente nel prompt iniziale.

| Fase | Tempo | Dato di controllo |
|---|---:|---|
| Primo turno con tool call | 18,82 s | 16,56 s prefill e 2,24 s decode |
| Generazione | 54,60 s | variante 10, nessuna eviction, 120.261.835.032 byte H2D nativi |
| Ripresa con immagine | 5,68 s | 2.793 token riusati |

Il percorso senza eviction può ripetere trasferimenti DiT per tutti i
passi. Al momento del passaggio, l'arena CUDA del LLM contiene anche
copie ricaricabili di esperti MoE. Il planner non può proporne il rilascio
e confronta i costi solo dopo aver privilegiato tutte le varianti senza
eviction.

## Audit prima della modifica

| Sorgente | Riscontro applicabile |
|---|---|
| Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` | La selezione e la riduzione degli esperti dipendono dai tensori di routing. La posizione fisica dei pesi non è parte del calcolo. Riacquisizione e copia devono mantenere gli stessi byte. |
| Diffusers `aea7b70be0f594bcdc15a6f2677ee2ca85e49e8e`, `pipelines/qwenimage21/pipeline_qwenimage21.py`, `models/transformers/transformer_qwenimage21.py`, `models/autoencoders/autoencoder_kl_qwenimage21.py` (sotto `src/diffusers`) | Text encoder, iterazioni DiT e decodifica VAE sono fasi distinte. Si applica la separazione delle durate di residenza. Offload e collocazione PyTorch non stabiliscono i costi di trasferimento del backend C/CUDA. |
| Strata `781d7d55abe30e99eb9394a8601f68536cf99f6c`, `engine/src/core/expert_cache.cpp`, `engine/include/strata/core/expert_cache.hpp`, `engine/src/plan/plan_main.cpp` | `ExpertCache::shrink` rilascia segmenti fisici in modalità VMM e lascia valido il resto dell'indirizzamento. Si applica la separazione delle unità di rilascio. Il backend DS4 usa allocazioni CUDA indipendenti e range indicizzati per offset, quindi aggiorna gli indici dopo ogni rilascio fisico. |
| llama.cpp `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`, `src/llama-moe-cache.cpp`, `src/llama-moe-cache.h` | Il ranking degli esperti sopravvive al riciclo degli slot. Si applica la distinzione tra frequenze e residenti. Il rimpiazzo nello stesso buffer mantiene la stessa occupazione fisica. |
| DS4 `0c9d95bd`, `ds4_qwen4_cuda.cuh`, `ds4_qwen4_transfer.cuh`, `ds4_cuda.cu`, `ds4_lifecycle.inc`, `ds4_qwen_image_pipeline.c`, `ds4_executor.c` | Riutilizzare quote e lookup del tiered cache, allocazioni già contabilizzate, stream e costo DiT del planner. L'audit precedente su CUDA e i risultati Qwen-Image BF16 sono in `cuda-optimization.md` e `../native-image-batch-20261110.md`. |

Separare le arene degli esperti ricaricabili dai tensori fissi sulla
configurazione Qwen4-35B CUDA della suite. Proporre piccoli gruppi di arene
fredde, stimando il costo di ricarica dai byte del gruppo e mantenendo
la preferenza per i piani che conservano sessioni e pesi non ricaricabili
a richiesta. La sessione conserva KV e stato ricorrente quando la cache
degli esperti basta. Il backend invalida gli indirizzi catturati prima
del rilascio e riutilizza il normale percorso di riempimento degli slot.
I pesi Qwen-Image, i dtypes e la sequenza di calcolo restano quelli del
profilo BF16 della baseline.

## Preflight del projector CUDA

Nel percorso già qualificato in
[Visione Qwen4-35B-A3B](../../diagnostics/qwen4-35b-vision.md) il
projector richiede circa 0,84 GiB solo per la mappa F16. Il test esistente
riduce la VRAM fisica libera a 768 MiB dopo aver popolato la sessione e
verifica tutti i 248.320 logit dopo l'encode.

Per l'intervento sul preflight, Transformers
`a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
`src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`
(`Qwen4MoeVisionModel`), e llama.cpp
`a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
`tools/mtmd/models/qwen3vl.cpp` e `tools/mtmd/mtmd-subcontext.cpp`,
mostrano che i buffer del tower sono indipendenti da KV e dallo stato
ricorrente del trunk. ggml gestisce i buffer del grafo vision ma non
fornisce l'eviction dell'arena del MoE DS4. Strata
`781d7d55abe30e99eb9394a8601f68536cf99f6c`,
`engine/src/core/expert_cache.cpp` (`ExpertCache::shrink`), fa rientrare
nelle quote le unità fisiche del cache. La strategia è applicabile al
preflight CUDA anche se Strata non esegue il tower di questo modello.
Diffusers resta pertinente al tool Image, non al projector Qwen4.

Prima del parking in `ds4.c:ds4_engine_vision_encode_image` provare
il minimo prefisso dei gruppi freddi in grado di coprire lo scarto
misurato. Se il totale non basta si mantiene il percorso di parking già
qualificato. Ricontrollare la memoria fisica prima di copiare il projector.
La prova usa i logit congelati, la dimensione dello span visivo e
il ripristino successivo già controllati dal test del parent agentico.

## Verifiche iniziali

- CUDA projector sotto pressione artificiale, contesto 16.384, prefill
  1.024 e 7.000 token popolati. Liberati 1.610.612.736 byte di cache
  degli esperti, nessuna sessione parcheggiata, 248.320 logit bit-exact.
  Passano anche restore skill, ricreazione della sessione e continuazione
  a tre livelli.
- Suite senza limite aggiuntivo, primo giro con codice modificato. La
  generazione impiega 53,43 s, sposta gli stessi 120.261.835.032 byte H2D
  della baseline e non libera esperti. Il PNG coincide byte per byte
  (SHA-256 `fda22b742d2c8044f68aee6b42b906283af1e62d80e8349bee5eecbb3b3c041e`).
  La ripresa riusa gli stessi 2.793 token e impiega 3,51 s. Questi sono
  campioni singoli con condizioni di memoria variabili.
- Suite con limite esplicito di 20 GiB. La generazione impiega 55,47 s,
  libera 1.227.167.232 byte dal grafo della sessione, sposta
  123.315.291.928 byte H2D nativi e produce lo stesso PNG. La ripresa
  riusa 2.793 token. Nella stessa configurazione cinque casi dell'E2E
  embedding ricevono HTTP 503 per memoria insufficiente.
- Gate Qwen4 indipendente `tests/test_qwen4_35b_live.py --sparse`,
  modalità di storage e greedy congelato inclusi. Passano anche
  `test_qwen4_cuda`, `test-executor`, `test-resources`,
  `test-qwen-image-cache-budget` e `test-suite-http`.

Per ripetere il test sotto pressione sul projector:

```sh
DS4_VISION_TIMING=1 DS4_TEST_CTX=16384 DS4_TEST_PREFILL_CHUNK=1024 \\
  DS4_TEST_PREFIX_TOKENS=7000 ./tests/test_server_agentic_payload "$model" \\
  --vision "$projector" --image "$image" --reclaim-experts
```

### Granularità del rilascio

Nel primo piano con diagnostica, l'unico gruppo proposto alla suite offre
141.066.240 byte, a fronte di 16.868.597.760 byte nei residenti MoE.
L'allocatore può scendere sotto 256 MiB quando si avvicina al margine
CUDA. Un limite espresso come metà del numero di arene può quindi
escludere quasi tutta la capacità fisica pur proponendo molti slot
piccoli. Il percorso `ExpertCache::shrink` di Strata
(`781d7d55abe30e99eb9394a8601f68536cf99f6c`,
`engine/src/core/expert_cache.cpp`) limita la capacità in byte.
Si applica lo stesso criterio alle unità fisiche DS4. Il ranking per
recenza, i kernel, il percorso ggml e i dtypes Transformers/Diffusers
restano quelli descritti nell'audit.

### Retrieval e replay Responses

Al limite standard della RTX 3090, il primo giro ExMekh-Lib supera sette
casi su otto, inclusi testo, immagini, audio, video, ranking e prefill
vision dopo i quattro rami. Il caso `llm → search-web → embedding → llm`
ricorda il codice richiesto. Il gate domanda anche KV riusata e rileva
zero token a causa di un replay completo con divergenza dopo 472 token
su 530 residenti. Il prefill lungo successivo riusa 71 token.
L'output-only via call ID durante il giro immagine riusa tutti i token
dell'assistente. Il probe di `ds4_server.c:slot_probe_reuse_locked`
richiede un match token completo per il replay Qwen4 e riserva il
binding con call ID alle richieste che inviano solo il risultato,
perché un replay completo può sostituire parti del prompt.
Questa distinzione resta valida anche quando il tool usa la suite.

## Planner con quote in byte

| Operazione | Variante | Cache esperti liberata | Byte H2D nativi | Tempo |
|---|---:|---:|---:|---:|
| Generazione baseline | 10 | 0 | 120.261.835.032 | 54,60 s |
| Generazione con rilascio selettivo | 6 | 1.694.908.416 | 108.048.007.448 | 48,03 s |
| Edit 256×256 con PNG di riferimento | 6 | 2.147.483.648 | 106.310.395.928 | 56,96 s |

Nella generazione, il trasferimento H2D scende del 10,2% e il tempo
misurato del 12,0%. Il PNG resta identico e Qwen4 riconosce il quadrato
rosso conservando il riferimento e riusando 2.793 token. L'edit riesce
a 256×256 dopo la correzione della granularità dei gruppi. La prova
precedente, con soli 131.604.480 byte candidati, aveva ricevuto 503 con
una dimensione suggerita di 192×192. Con un'immagine già nel prefisso,
la richiesta di continuazione che invia solo il nuovo allegato è
rifiutata con 409. Il client può riprovare con il replay completo,
includendo entrambe le immagini.

`reclaimed_device_bytes` e `reclaimed_expert_bytes` sommano i byte
rilasciati nei batch della richiesta. `plan` descrive l'ultimo batch.
Il costo della cache MoE è stimato in due volte i byte delle sue
capacità; il costo DiT usa i trasferimenti ripetuti delle varianti
esistenti. Per qualificare il costo complessivo servono misure
ripetute del reload nel turno Qwen4 successivo.

Il tempo della fase DiT passa da 47,18 a 41,40 s. Il campione di conferma
della generazione impiega 47,65 s e ripete gli stessi byte H2D e lo stesso
SHA-256 del primo giro con rilascio selettivo. In un controllo sui pixel
dell'edit, il centro passa da RGB (183, 0, 0) a (0, 101, 207), con circa
54.000 pixel sopra 210 in tutti e tre i canali in entrambi i PNG.

## Qualifica M6: budget 20 GiB, frammentazione arene, full-replay KV, priorità e transizioni ripetute

### Audit degli interventi aggiuntivi

- **Frammentazione arene e 4° gruppo di reclaim (`ds4_cuda.cu`, `ds4_qwen4_reclaim.cuh`)**.
  Nel primo giro a byte (`replay`), `cuda_model_arena_alloc` scendeva da
  256 MiB al singolo tensore (~860 KiB) appena la headroom residua scendeva
  sotto 256 MiB, portando `eligible_arenas` da 169 a 1.113 in quattro
  transizioni; inoltre i soli tre target `{512 MiB, 1 GiB, 2 GiB}` offrivano
  al massimo ~3,5 GiB (insufficienti a 20 GiB per i rami multimodali di
  EmbeddingGemma-2). Limitando il chunk finale alla minore tra headroom
  fisica e budget residuo del cache, e aggiungendo un quarto target da
  `4 GiB` (sempre vincolato a metà della capacità eleggibile, allineato a
  `ExpertCache::shrink` di Strata `781d7d55abe30e99eb9394a8601f68536cf99f6c`),
  il numero di arene resta compreso tra 57 e 91 e il planner può raggiungere
  la variante DiT 4 senza parcheggiare la sessione.
- **Riuso KV nel replay completo (`ds4_server_qwen4_prompt.inc`, `ds4_server.c`)**.
  Un confronto diretto sulla baseline (`0c9d95b`, `run-baseline-retrieval.sh`)
  ha confermato che `test_07_llm_ranking_embedding_llm_retains_conversation`
  falliva già in baseline con `cached_tokens = 0` (`live=530`, `common=472`).
  La traccia ha mostrato che ExMekh-Lib riordina le chiavi JSON dei parametri
  di `search-web` (`timeout_seconds`) e serializza `wait_seconds` come `60.0`:
  `tool_memory` riconosceva il `call_id` (`tool_replay: mem=1`), ma
  `qwen4_35b_message` ignorava `calls->raw_tool_text`. `qwen4_35b_raw_calls`
  riproduce il blocco generato dal server mantenendo come controllo solo i
  tag esterni `<tool_call>` e `</tool_call>` (tutti i parametri restano dati),
  e `REUSE_RESPONSES_VISIBLE` per Qwen4-35B verifica sia il match del prefisso
  visibile sia il confine di segmento di controllo `<|im_end|>\n` prima di
  delegare il suffisso a `qwen4_tokenize_range`.
- **Priorità nello scheduler multimodello (`ds4_server.c`, `ds4_server_suite_http.inc`)**.
  `dequeue_locked` assegna priorità interattiva (`0`) a chat, embedding e
  file rispetto a generazione/editing immagini (`1`) con un tetto anti-starvation
  di 3 sorpassi consecutivi, preservando lo scollegamento su cancellazione.

### Risultati misurati (RTX 3090, `UD-Q6_K_XL` + `mmproj-F16`)

| Profilo | Generazione (variante / H2D / reclaim) | Ripresa gen (cached / reload H2D) | Edit 256×256 (variante / H2D / reclaim) | Ripresa edit (cached / reload H2D) | `test_suite_embedding_tools_e2e` | `eligible_arenas` |
|---|---|---|---|---|---|---|
| Baseline `0c9d95b` | 54,60 s (v10 / 120,26 GB / 0) | 5,68 s (2.793 / —) | — | — | 7/8 in 46,57 s (`test_07` `cached=0`) | — |
| Standard 24 GiB (`m6-default2`) | 36,22 s (v4 / 80,57 GB / 5,37 GB) | 3,61 s (2.793 / 6,07 GB) | 38,15 s (v4 / 78,83 GB / 5,97 GB) | 3,44 s (2.976 / 5,85 GB) | **8/8 OK** in 27,85 s (`test_07` `cached=530`) | 66–78 (32 chiamate) |
| Limite 20 GiB (`m6-20gib`) | 38,21 s (v4 / 80,57 GB / 7,52 GB) | 3,96 s (2.793 / 7,48 GB) | 39,06 s (v4 / 81,88 GB / 7,52 GB) | 3,81 s (2.976 / 7,23 GB) | **8/8 OK** in 29,70 s (`test_07` `cached=530`, reclaim 556 MB) | 57–70 (31 chiamate) |

In entrambi i profili il PNG generato coincide byte per byte con la baseline
(`fda22b742d2c8044f68aee6b42b906283af1e62d80e8349bee5eecbb3b3c041e`), nessuna
sessione viene parcheggiata (`parked_sessions=0`), e in `test_08` a budget
standard il preflight visione libera 603 MB di esperti senza parking.

### Priorità concorrenti (T35) e transizioni ripetute (T36)

Con un job immagine attivo (`img1`) e un secondo job immagine in coda (`img2`)
seguito da richieste interattive `embeddings` e `responses`, entrambe le
richieste interattive completano prima di `img2` (stesso SHA-256 PNG per
`img1` e `img2`):

- **Contesto 4096** (`m6-qualify-4k`): `embed` anticipa `img2` di 18,58 s e
  `chat` di 14,95 s. Nei 3 cicli consecutivi `warm → generate → vision resume → embedding → full-replay followup`:
  generazione 35,94 / 37,22 / 36,95 s (v4, 80,57 / 77,51 / 80,57 GB H2D,
  reclaim 5,37–6,17 GB, PNG identico); ripresa visione 3,82 / 3,25 / 3,08 s
  (1.955 token riusati, reload esperti 6,36 / 6,41 / 5,98 GB H2D); embedding
  0,56 / 0,48 / 0,48 s (reclaim 0); follow-up full-replay 0,93 / 0,76 / 0,64 s
  (2.054 token riusati, 0,59 / 0,51 / 0,42 GB H2D). `eligible_arenas` resta
  tra 30 e 74.
- **Contesto 16384** (`m6-qualify-16k`): `embed` anticipa `img2` di 18,71 s e
  `chat` di 15,01 s. Nei 2 cicli consecutivi: generazione 35,97 / 36,89 s (v4,
  80,57 GB H2D, reclaim 5,40–5,49 GB, PNG identico); ripresa visione 4,40 /
  3,37 s (1.955 token riusati, reload esperti 6,62 / 6,33 GB H2D); embedding
  0,52 / 0,48 s; follow-up full-replay 0,97 / 0,95 s (2.054 token riusati,
  0,63 / 0,73 GB H2D). `eligible_arenas` resta tra 30 e 91.

### Gate indipendenti rieseguiti

- `tests/test_server_agentic_payload --reclaim-experts` (ctx 16384, 7.000 token):
  liberati 1.610.612.736 byte di esperti, `parked_sessions=0`, 248.320 logit
  bit-exact, skill restore e nested a 3 livelli superati.
- `tests/test_qwen4_cuda`: `all qwen4 kernel tests passed`.
- `tests/test_qwen4_35b_live.py --sparse`: tokenizzazione, prefill/decode
  greedy, storage parity e sparse prefill congelato superati.
- Unit e HTTP: `ds4_server_test` (inclusi test Qwen4 visible/raw-tool replay e
  coda a priorità con anti-starvation), `test-executor`, `test-resources`,
  `test-qwen-image-cache-budget`, `test-suite-http` tutti verdi.

Il confronto con la politica di condivisione precedente può usare
`DS4_CUDA_QWEN4_SUITE_EXPERT_RECLAIM=0` al riavvio del server. Per
eseguire i test di retrieval con il server già attivo:

```sh
DS4_SUITE_HTTP_URL=http://127.0.0.1:18851/v1 DS4_SUITE_LLM_MODEL=qwen4-35b-a3b \
  agent/.venv/bin/python -m unittest tests.test_suite_embedding_tools_e2e -v
```

## Aggiornamento 2026-12-10: `EXPERT_POLICY=stable`, bucket adattivi 85%, demotion RAM e formati 2K

I limiti fissi M6 sopra (`{512 MiB, 1 GiB, 2 GiB, 4 GiB}`, tetto `eligible/2` e
disabilitazione implicita con `EXPERT_POLICY=stable`) sono superati dal nuovo
contratto documentato in
[Orchestrazione adattiva della memoria](../../architecture/adaptive-memory-orchestration.md)
e misurato su `Qwen4-35B-A3B-Q8_0` (`EXPERT_POLICY=stable`, `--ctx 65536`) in
[adaptive-memory-orchestration-20261210.md](../../diagnostics/adaptive-memory-orchestration-20261210.md):

- `ds4_qwen4_reclaim_plan.h` + `ds4_qwen4_reclaim.cuh` offrono fino all'85%
  delle arene non permanenti anche sotto `EXPERT_POLICY=stable`, demotando gli
  slot caldi `VRAM → RAM` prima di `cudaFree` (al rientro chat 91,9% degli
  esperti proviene dalla RAM cache con `decode_hit = 93,3%` e `18,01 t/s`).
- `ds4_qwen_image_pipeline.c` + `ds4_qwen_image_vae.c` attivano il VAE decode
  e encode tiled adattivo, portando a HTTP 200 con `parked_sessions = 0` tutti
  i formati `1024×1024`, `2048×1152`, `2048×1536`, `2048×2048` e l'edit
  `2048×2048 → 2048×2048`.
