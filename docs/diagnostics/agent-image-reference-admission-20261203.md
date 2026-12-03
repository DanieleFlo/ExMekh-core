# Preparazione dei riferimenti immagine nell’agente

DS4 `a37ed408b9ceae04fe9e2292dbf7b6d915c99857` valida due limiti distinti.
`ds4_server_suite_operations.inc:suite_prepare_image` limita il numero totale
di pixel generati. Per i riferimenti, `ds4_server_suite.inc:suite_decode` usa il
limite per fotogramma di `ds4_media.c:ds4_media_default_limits`.
`ds4_qwen_image_reference.c:qi_reference_plan` richiede anche dimensioni sulla
griglia di 32 e una superficie minima quando riceve pixel già preparati.
Il client ExMekh Lib `55522672272e6296f830acc67355ff34ed764dd9` convertiva
soltanto alcuni formati in `core/models/native_suite.py:upload`. La
dimensione continuava così a dipendere dal file scelto dal modello.

Il [report di ammissione precedente](image-resolution-admission-20261113.md)
distingue il limite statico dal suggerimento dinamico del planner. Il limite
statico e quello per i riferimenti vengono pubblicati da chi li valida.
Il suggerimento dinamico resta nella risposta del server. Per il riferimento
il client usa una scala uniforme e aggiunge bordi quando la griglia impone una
forma diversa. L’originale resta sul filesystem dell’agente. Il server riceve
i byte PNG tramite upload.

Il confronto con Diffusers `aea7b70be0f594bcdc15a6f2677ee2ca85e49e8e`,
`src/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py`, conferma che
encoder e VAE condividono la geometria del riferimento e che la ricetta
upstream arrotonda le due dimensioni a multipli di 32. L’implementazione DS4
degli allineamenti Qwen VL è in `ds4_image.c:ds4_image_qwen3vl_plan`. La
modalità DS4 che accetta pixel espliciti permette di applicare i bordi
all’upload e di consegnare gli stessi pixel a entrambi gli encoder.

## Verifica

- I test SDK caricano riferimenti PNG e BMP da 120×61. Il catalogo di prova
  richiede multipli di 16 e un lato massimo di 64. L’upload contiene un
  PNG da 64×48 con contenuto da 64×33, corrispondente alla scala uniforme
  alla precisione del pixel. Il file originale resta identico.
- I test C di prefill e HTTP passano sulla revisione di base con le
  modifiche di questo intervento. Il test di prefill verifica il formato
  SSE con 150 unità completate su 300. Il test HTTP verifica che il
  server identifichi il superamento del limite del batch.
- Playwright verifica la percentuale accanto alla velocità, le transizioni
  prima e dopo la generazione e la gerarchia di due subagenti dopo il
  caricamento della cronologia. Queste prove usano trasporti simulati e
  non misurano il modello su GPU.
