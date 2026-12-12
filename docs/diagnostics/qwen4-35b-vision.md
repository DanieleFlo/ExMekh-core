# Visione Qwen4-35B-A3B

## Sorgenti e scelta del percorso

| Sorgente | Revisione, percorso e riscontro |
| --- | --- |
| Qwen | `849378c8db0d4537b7c6731738147378729d8920`, `config.json`, `preprocessor_config.json`, `processing_qwen4.py`. Il processor usa pixel bicubici normalizzati con media e deviazione 0,5, patch 16×16, merge 2×2, due copie temporali per le immagini e area minima 65.536 pixel. Il default ufficiale massimo equivale a 16.384 token, mentre il server conserva il limite operativo configurabile di 1.024 per immagine. |
| Transformers | `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`. `Qwen4MoeVisionModel` interpola la tabella 48×48 con bilineare e align corners; Conv3D, LayerNorm e merge rispettano l’ordine 2×2. Nel trunk i dati dell’immagine sostituiscono le righe degli embedding, PLE continua a ricevere gli ID originali e mRoPE avanza di max(altezza, larghezza) dopo ciascuna griglia post-merge. |
| llama.cpp / ggml | `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`, `conversion/qwen4exp.py`, `tools/mtmd/models/qwen3vl.cpp`, `tools/mtmd/mtmd-model.cpp` e `tools/mtmd/mtmd-subcontext.cpp`. Il converter riusa il tower Qwen3-VL. Il grafo mantiene ordine 2×2 e RoPE con assi spaziali, senza deepstack per questo artifact. Il dump mtmd espone gli embedding a valle del projector. |
| Strata | `781d7d55abe30e99eb9394a8601f68536cf99f6c`, `README.md`, `engine/include/strata/core/geometries/flash_next.hpp`, `terminal/tools/qwen4_intake.py`. La copertura documentata è per Flash-Next e intake testuale. Nessuna evidenza di un gate numerico per il tower Qwen4-35B da trasferire. |
| ExMekh-core | `48292ac036a43148928ec07bf0d0f1b3483facbf`, `ds4_image.c`, `ds4.c`, `ds4_qwen4_cuda.cuh`, `ds4_server_qwen4_prompt.inc`, `ds4_server.c`. Il tower e il processor sono condivisi con Qwen3.8. Il dump isolato accetta già output 2048 e il grafo possiede posizioni multimodali. Il guard di apertura rifiuta esplicitamente il projector sul 35B. |

Sul baseline, il tower CUDA con gli stessi pesi GGUF del riferimento
Transformers supera il gate cosine minimo 0,99 su un PNG bicolore
(0,99999998) e un grafico 439×239 ridimensionato (0,99974826). La prima
modifica abilita il percorso esistente solo su CUDA e riconosce il
projector F16 congelato dal manifest T00 tramite SHA-256 prima del
binding. Il caricamento device è differito alla prima immagine. Il
confronto isolato non giustifica modifiche ai kernel o all’ordine
numerico del tower.

## Continuazione con immagini e pressione VRAM

Il test live con `look` seguito da un'immagine nel risultato riproduce
una divergenza tra 272 token con prefisso live e 274 con replay completo.
La sorgente ufficiale `encoding_qwen4.py` inserisce vision-start e
vision-end attorno a ogni immagine. `ds4_prompt_append_vision` emette
già entrambi. Il vecchio ramo di riuso ricostruiva il blocco dagli offset
degli embedding assumendo che solo GLM avesse delimitatori. Il server
conserva ora l'intervallo restituito dal proprio tokenizzatore mentre usa
la stessa API del motore per ogni famiglia. Questa correzione non cambia
la semantica o il dispatch di mRoPE, PLE o del tower.

Sul profilo CUDA caldo con contesto 16.384 e prefill 7.038, la VRAM
libera prima di due cache miss visivi era 2.946.494.464 e 1.885.016.064
byte. I due encode hanno potuto usare la memoria libera senza trasferire
lo stato del trunk. Per il caso di pressione si confrontano la dimensione
della mappa del projector e i buffer in `ds4_gpu_qwen4_vision_encode`,
compreso l'headroom per la conversione dense CUDA e cuBLAS, con la VRAM
disponibile. Si riusa il parking del grafo già qualificato in
`ds4_lifecycle.inc` solo se quello spazio non basta e si rilascia
l’allocazione visiva prima di ricreare il grafo. Le API di eviction
documentate nel confronto Strata e la mappa ggml di mtmd non espongono
un contratto direttamente riutilizzabile per liberare gli arena expert
del runtime DS4.

## Verifiche su RTX 3090

Projector Unsloth F16, SHA-256
`3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6`.
L'ispezione lo accetta e rifiuta il projector Qwen3.8-27B e una copia del
projector 35B con un byte dei pesi modificato. La mappa GPU compare alla
prima immagine, dopo che il server ha già accettato richieste.

| Input | Griglia post-merge | Cosine minimo Transformers, stessi pesi GGUF | Cosine minimo llama.cpp CPU |
| --- | ---: | ---: | ---: |
| PNG bicolore 256×256 | 8×8 | 0,99999998 | 0,99958779 |
| PNG grafico 439×239 | 7×14 | 0,99997478 | 0,99964649 |

Il test HF usa la revisione indicata sopra, un processor PIL e la stessa
area minima e massima del test nativo. Il primo confronto esplorativo
aveva usato il processor fast sul grafico, da cui il valore diverso.
Entrambi i confronti superano 0,99. La precisione del checkpoint BF16
originale è una verifica distinta dal confronto a pesi GGUF identici.
Il dump CPU di llama.cpp usa `MTMD_DEBUG_EMBEDDINGS` e
`--image-min-tokens 64 --image-max-tokens 1024`.

Il test live rileva due griglie nella stessa richiesta, il riuso
dell'embedding a parità di immagine e il ritorno live da un tool. In
quest'ultimo caso il replay completo e la ripresa live elaborano 274
token e producono lo stesso testo. La ripresa riusa 195 token.

Con una pressione VRAM artificiale, la misura durante il parking mostra
1.347.510.272 byte liberi prima di copiare il projector. La prova
ripristina 7.000 token e tutti i 248.320 logit bit per bit. Dopo la
prefill multimodale passano anche restore skill, ricreazione della
sessione e continuazione bit-exact a tre livelli, oltre al rifiuto
del checkpoint corrotto. Con spazio già sufficiente, il grafo resta
residente. Rimangono da qualificare la liberazione selettiva degli
expert e il costo delle transizioni nella suite multimodello.

## Documento attraverso l’agente

Un PDF sintetico di due pagine è stato renderizzato tramite
`attachment_images`, convertito in un messaggio da `user_content`
e inviato con ExMekh-Lib su Responses. Su Qwen4-35B la risposta
`red|blue` conferma che il contenuto delle pagine resta ordinato.
Il percorso esistente invia al massimo le prime dieci pagine come
immagini. Per T29 restano da integrare l’estrazione testuale, la
selezione delle pagine e il video con griglia temporale.

## Compatibilità ExMekh-Lib

Nel checkout `a7c17a2cb82db10f74db9912f542f6cade0d25ff`, i test
live di immagini ordinate e foto reale producono quattro successi e
quattro divergenze sul formato esatto. Le risposte divergenti riportano
i due colori e il riferimento nell’ordine richiesto, con spazi attorno
a `|`. Ripetendo gli otto casi con un confronto diagnostico dei
singoli campi senza gli spazi esterni passano anche i turni successivi.
Il test originale conserva il criterio esatto.

Su una richiesta SDK identica, llama.cpp CPU della revisione fissata
produce gli stessi campi senza spazi. Entrambi i server elaborano 228
token di prompt. La divergenza appare al separatore della risposta
generata. La causa esatta nel percorso full-model resta da isolare.
Il confronto degli embedding di questo registro resta un gate
indipendente, così come i gate testuali congelati prefill, decode
greedy e prompt QSA oltre budget, tutti superati.

## Riproduzione

Preparare i binari CUDA e usare la stessa coppia di shard UD-Q6_K_XL
del gate testuale. Per l'oracle installare il checkout Transformers
fissato sopra, le sue dipendenze e il package GGUF di llama.cpp.

```sh
python tests/qwen4_vision_ref.py --snapshot "$tokenizer" --mmproj "$projector" \
  --gguf-only --image "$image"
DS4_VISION_TIMING=1 DS4_TEST_CTX=16384 DS4_TEST_PREFILL_CHUNK=1024 \
  DS4_TEST_PREFIX_TOKENS=7000 ./tests/test_server_agentic_payload "$model" \
  --vision "$projector" --image "$image" --vision-pressure
./ds4-server --cuda -m "$model" --vision "$projector" --host 127.0.0.1 \
  --port 18845 --ctx 16384 --diagnostics-jsonl "$diagnostics"
python tests/test_qwen4_35b_vision_live.py --url http://127.0.0.1:18845 \
  --diagnostics "$diagnostics"
```

## Gate CUDA Q8 per visione e ritorno dalle skill

```sh
make test-qwen4-35b-vision-live CUDA_ARCH=sm_86 \
  QWEN4_35B_MODEL=gguf/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  QWEN4_35B_VISION=gguf/mmproj-Qwen4-35B-A3B-F16.gguf
```

Il target avvia un server locale isolato con checkpoint temporanei e lo
chiude al termine. Controlla immagini singole, risultati paralleli ordinati
per ID, riuso degli embedding e ritorno da una skill dopo un cambio del
contesto agente. Il replay completo con immagini viene confrontato col
prefill da zero. La fixture verifica anche il ritorno solo testo con KV vision
esistente, il rifiuto della coda con pixel storici mancanti, il limite sul
prompt effettivo e la disponibilità del checkpoint per il retry. Per
ripetere alla capacità dell’incidente usare `QWEN4_35B_VISION_CONTEXT=131072`.

### Ammissione dopo la ricostruzione del prompt

Sul diff di partenza di `6881cd4`, il gate CUDA Q8 a 8.192 passa.
Un probe Responses distinto apre un tool dopo un prefisso di oltre 1.024
token e invia soltanto il risultato. Il risultato rientra nel limite di
ammissione iniziale. Il prefisso live porta il prompt effettivo a **8.902
token** e il server restituisce **HTTP 500** dalla prefill.

Il protocollo di replay in `antirez/ds4` a
`68112aaa8e8edefd8657d7f7a648c8f98666ed12`, `misc/RESPONSE_API.md`,
distingue la coda legata all'ID del tool dalla cronologia completa.
La nota T01 della [roadmap Strata](../roadmaps/qwen4-35b-cuda-strata-20261209.md)
documenta analogamente il prefisso ripristinato come una frontiera separata.
Questi riferimenti motivano il controllo dopo la scelta della frontiera.
Le revisioni Transformers e llama.cpp nella tabella iniziale restano il
riferimento del tower e del rendering delle immagini.

Il server usa lo stesso limite e lo stesso errore di protocollo sul prompt
ricevuto e su quello ricostruito, prima della prefill. Per il ritorno da
skill, il caricamento del payload usa il lock del motore come il restore del
contesto agente. Il percorso solo testo con KV vision conserva l'identità
visiva durante l'append e distingue un'interruzione da un errore del motore.

Verificato su RTX 3090 con Q8_0 e projector F16. A 8.192 il risultato
troppo lungo riceve HTTP 400 `context_length_exceeded` sia in JSON sia
con streaming richiesto. Il retry più corto riusa almeno 1.024 token.
A 8.192 e 131.072 i tre ritorni da skill producono lo stesso testo del
replay completo e consumano il checkpoint solo dopo la prefill riuscita.
Passa anche `make -j4 test CUDA_ARCH=sm_86`.

## Revisione dell'ordine dei contenuti

Con gli stessi shard e il projector F16, un replay di due risultati
visivi ricevuti in ordine inverso attribuiva il blu al primo tool e il
rosso al secondo. A monte, `encoding_qwen4.py` del checkpoint Qwen
`849378c8db0d4537b7c6731738147378729d8920` usa
`_reorder_tool_results` per ordinare tutti i risultati associabili e
`_render_tool` per renderizzare uniformemente testo e media. Il runtime
locale escludeva invece dal riordino tutti i gruppi contenenti
immagini. La ragione era l'assunzione che l'ordine dei marker nel prompt
coincidesse con quello dei messaggi ricevuti. L'ordine effettivo viene
ora ricavato dal testo renderizzato per il prefill, il riuso e le chiavi
visibili. Le continuazioni mantengono il layout di tokenizzazione del testo
da cui provengono. Il tower, il preprocessing e i kernel restano gli
stessi qualificati nel confronto isolato sopra.

Il test con due risultati tool visivi confronta invio invertito e
ordinato, con e senza prefisso residente. In tutti i casi il prompt
contiene 454 token e la risposta attribuisce il rosso al primo tool e il
blu al secondo. La continuazione riusa 276 token. Il controllo della
chiave visibile verifica inoltre che la posizione dei marker dipenda dal
prompt anche quando cambia il loro ordine nei messaggi ricevuti.

Il caricamento del projector, il controllo di disponibilità e il
ripristino appartengono al motore. Un'operazione senza projector fallisce
prima di decodificare o sospendere una sessione. In caso di restore
fallito il motore prosegue con le altre sessioni, conserva il primo
errore e mantiene il checkpoint che può essere ritentato.

La regressione del percorso condiviso passa anche su Qwen3.8-27B
Q4_K_S con projector F16. Dopo aver codificato l'immagine in una
sessione con 1.600 token già elaborati, il ripristino riproduce tutti
i 248.320 logit bit per bit. Il test copre anche il ripristino dei
checkpoint delle skill annidate. Sul 35B, il test testuale verifica
che l'assenza del projector lasci intatti token e logit e che un
suffisso visibile conservi la distinzione tra token di controllo e
testo letterale.
