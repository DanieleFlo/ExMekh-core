# Ammissione immagini e ripresa dopo una delega

Base DS4 `61e2408e458a05ef1581737fd6d8542a2f6ce5c2`. Una traccia
salvata del 7 dicembre riporta `insufficient_resources` alla richiesta
2048×1536 con Qwen4-35B. La risposta indica 3.032.064 pixel stimati
e consiglia 576×448. La richiesta successiva a 1792×1344 riesce.
L'ultimo prompt del turno ha 12.201 token. Per attribuire quel rifiuto alla
capacità della sessione o alla memoria libera serve la traccia del server.

## Ripresa del parent e misura del prefill

In DS4 `generate_job_inner` ripristina la frontiera del parent e il binding
del tool prima di sincronizzare il suffisso con il risultato. Il
[report sui checkpoint CUDA](../performance/qwen4-35b/checkpoint-cuda-20261210.md)
fissa la parità di replay. Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`,
`engine/src/core/conversation_file.cpp:write_impl`, separa la pubblicazione
dal ripristino del file. Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
`src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextGatedDeltaNet`,
mantiene la ricorrenza alla frontiera della cache. llama.cpp
`a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
`src/llama-memory-hybrid.cpp:state_write,state_read`, serializza i due
componenti della cache ibrida. La telemetria di quei percorsi non misura il
suffisso DS4.

Il primo chunk del replay CUDA di questa prova ha elaborato 2.048 token
in 8,438 s. Il log riporta `chunk=0.00 t/s avg=242.72 t/s`
perché la differenza tra callback richiede un campione precedente.
In SSE il campione a zero token rappresenta preparazione. Il primo
campione positivo deve arrivare subito dopo e misurare il suffisso
rispetto al prefisso in cache. La modifica riguarda la pubblicazione della
misura e conserva la frontiera, il kernel e il dispatch.

Nel replay CUDA 262.144 il parent aveva 12.158 token nella frontiera sospesa.
La richiesta del child ha salvato 387.566.480 byte in 291,645 ms. Al ritorno
il parent ha ripristinato la frontiera in 87,582 ms e ha valutato 20 token
di suffisso. Il client ha visto il campione di preparazione a 0,089 s, il
prefill positivo a 0,989 s e il primo campione di decode a 1,729 s
dall'invio del risultato del child. Il server ha registrato 1.520,201 ms di
prefill complessivo, 1.174,187 ms di decode e 2.782,259 ms totali. Il replay
ha concluso con `stop`. Le misure si riferiscono a una singola ripresa.

In una conversazione salvata l'11 dicembre trascorrono 205,967 s tra la
chiusura di `call_sub_agent` e l'inizio del nuovo blocco di ragionamento.
Il profilo gestito dichiara 262.144 token. I 21.962 token del prompt e i
21.383 token cached visibili nella chat appartengono alla richiesta finale
del turno. Per attribuire l'intervallo precedente alle fasi di coda, cache,
prefill e decode serve la traccia della richiesta di ripresa.

Il replay più vicino al carico salvato ha usato 21.380 token cached e
575 token nuovi. Il ripristino ha impiegato 130,480 ms, il prefill
complessivo 3.867,742 ms e il decode 2.654,128 ms. I primi campioni
lato client sono arrivati a 0,132 s per la preparazione, 2,932 s per il
prefill e 4,179 s per il decode. Il server ha concluso in 6.653,029 ms
al limite di 24 token di output. La ripetizione ha usato 3.020 interi
nelle note del parent, 400 nelle note del child e 555 ripetizioni
di `verified` nel risultato.

## Ammissione a 2048×1536 con contesto da 256k

RTX 3090, Qwen4 Q8_0, profilo `config/qwen4-35b-cuda-standard.env`,
`--ctx 262144 --prefill-chunk 2048 --no-mtp`, suite nativa Qwen-Image
`fc13ba1986fcb905854dc8de2f52eee395f49b5b`. Il warmup di Responses ha
usato 21.029 token. Durante la prima richiesta immagine `nvidia-smi`
ha rilevato 1.070 MiB liberi prima del reclaim. Con seed 241 e prompt
`A sunset over the sea`, HTTP ha restituito il PNG a 2048×1536. L'intero
tentativo ha impiegato 246,812 s con mapping dei pesi al primo uso.

| Misura | Valore |
|---|---:|
| Variante del piano | 18 |
| Maschera delle vittime | 106 |
| Byte device liberati, tutti dalla cache esperti | 9.580.228.608 |
| Byte H2D della suite | 84.418.406.040 |
| Conditioning / DiT / VAE | 6,646 / 140,180 / 9,234 s |
| SHA-256 del campo Base64 del PNG | `38c00d105864d0d5739e9b3834a088dd1c5861cd7be383ab2a96ad9bbc164661` |

La ripetizione con il server finale ha verificato firma e dimensioni dal
chunk IHDR. Il campo Base64 è identico. Il file PNG ha SHA-256
`763392060f632fecee61f738a7197c1dc450e4672f142ffb830d96d869cc2e53`.
Il server ha scelto ancora la variante 18, con maschera 102 e
8.944.287.744 byte recuperati interamente dagli esperti. Conditioning,
DiT e VAE hanno impiegato 6,923, 139,470 e 9,646 s, per 256,687 s
complessivi lato client. I byte H2D coincidono con la prima prova.

Il codice del pipeline e le policy di memoria sono quelli già qualificati
nel [rapporto sull'orchestrazione adattiva](adaptive-memory-orchestration-20261210.md).
Diffusers `aea7b70be0f594bcdc15a6f2677ee2ca85e49e8e`, pipeline
`pipelines/qwenimage21/pipeline_qwenimage21.py`, DiT
`models/transformers/transformer_qwenimage21.py` e VAE
`models/autoencoders/autoencoder_kl_qwenimage21.py`, separa i working set
per fase. Il suo offload gestisce i moduli PyTorch della pipeline.
Il limite statico della richiesta HTTP resta distinto dal budget effettivo
di ogni fase. In DS4 l'ammissione riproduce il rifiuto a headroom
invariato e passa quando i sei gruppi esperti osservati diventano disponibili,
con VAE tiled e nessuna sessione candidata al parking.

`make test-qwen-image-cache-budget` esercita questo caso senza pesi,
GPU o servizi. Il registro conserva l'allocazione della chat durante la
pianificazione. I bucket catturati e il campione di memoria fissano
il profilo del test. `make test-suite-http` continua a verificare il limite di pixel
per batch e l'accettazione di ogni risoluzione singola del contratto.

## Output del sub-agent

Il pannello di risultato usa lo stesso controllo delle skill e si può
aprire mentre l'attività interna è chiusa. Playwright verifica il risultato
durante la ripresa del parent, dopo la conclusione e dopo il reload.

## Riproduzione e verifiche

Per la richiesta immagini, inviare a `/v1/responses` il testo
`Respond with the first number. ` seguito da 3.000 interi uniformi
`Random(241).randrange(100000, 999999)` separati da spazi, temperatura 0
e limite 16 token. A seguire inviare a `/v1/images/generations`
il prompt e la geometria sopra, con `n=1` e
`"ds4":{"version":1,"seed":241,"sampling":"checkpoint"}`. Il replay
della delega usa lo stesso generatore per 1.700 interi nel prompt del
parent, un child con ID contesto distinto sullo stesso slot e il ritorno
`function_call_output` con `X-DS4-Stream-Timing: 1`.

```sh
make -j5 ds4_server_test test-server-interactive ds4-server ds4-server-suite
./ds4_server_test
make test-memory-policy-contracts test-memory-policy-matrix test-qwen4-reclaim-plan test-qwen-image-cache-budget test-suite-http
python3 tests/test_qwen4_35b_live.py --model gguf/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --sparse
```

Le build incrementali usano i percorsi `SUITE_MEDIA_PREFIX`,
`SUITE_CUDA_LIBDIR` e `CUDNN_HOME` da `config/native-suite.env`.
Il gate CLI usa le sue opzioni interne. Sono passati tokenizzazione,
greedy, parità storage e token sparso congelato. I replay hardware
interessano CUDA RTX 3090.

La suite Agent `pytest -q -n 4 -m 'not live'` ha completato 1.628 test
con copertura del 100%. I 12 test Playwright selezionati passano anche
in serie. Le cache delle prove isolate sono state eliminate.

SHA-256 del binario `ds4` del gate
`e71cb344d9a35963e70249970110bc595c97bd27c3a0ad1f09359836767e0976`.
SHA-256 del binario `ds4-server-suite` della ripetizione
`1a96884385336f8a88c03c914cf7418dae046727ab935c81fb39f758b705efb2`.
