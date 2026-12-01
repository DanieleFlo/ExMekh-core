# Qwen 27B CUDA · contesto a 24K con MTP

## Diagnosi prima della correzione

Checkout ExMekh a635ed067de026a6967a878bbde53c5c8cecddb0, binario
ds4-server SHA-256 f16187d3a8d2ac06fd8ae63891251b5ec6282a475b345497dbe0ad5fc3469578.
RTX 3090 SM 8.6, WSL, prefill nativo da 2.048 righe, GGUF Qwen3.8-27B
UD-Q4_K_S e sidecar MTP Q4_0 già presenti. Il Core attivo prima della
prova aveva contesto 9.973, MTP, Vision, immagini ed embedding. Il
catalogo indicava 21.215 token con MTP e 11.284 con MTP e Vision.

- In ds4.c, engine_vision_suspend_sessions parcheggia il grafo testuale
  di Qwen35, inclusi gli snapshot MTP. Il percorso CUDA rilascia il
  mapping dell'encoder prima di engine_vision_resume_sessions. I pesi
  del target e del sidecar sono il costo comune alle due fasi.
- In ds4.c, qwen_graph_context_memory_estimate e
  qwen_graph_mtp_memory_estimate stimano le allocazioni fisiche del grafo.
  La matrice dei punteggi per le righe di prefill da almeno 512 è in
  ds4_cuda.cu, qwen35_attention_gemm_rows_launch. Questo costo rimane
  presente nella stima.
- Riferimenti a monte per la geometria già esaminati nella [verifica
  del prefill residente](../performance/managed-qwen27-prefill-20261112.md).
  Transformers d4fcbccd0966ace9505b9cbd3041d28ad822d8a7, modeling_qwen3_5.py,
  descrive GDN e attenzione, senza il lifetime di allocazione DS4.
  Il riferimento locale llama.cpp
  1a064ab0921238c1daa397d6f4a900ef33884de2, src/models/qwen35.cpp, distingue
  GDN e il singolo blocco NextN con KV, ma non implementa il park di DS4.
  La copia Strata 6f32ec070f23ced9f50e704d854d775da52591ab,
  src/prefill/prefill.cpp, usa partizioni e workspace kernel-specifici.
  Il suo dimensionamento MoE non si trasferisce al 27B denso.
- Il precedente [test di capacità](../performance/managed-context-capacity-20261112.md)
  ha riscontrato workspace CUDA allocati dopo l'avvio. Per questo la
  riserva continua a coprire il picco di richiesta oltre al grafo iniziale.
  La [diagnostica del ripristino Vision](vision-session-restore-20261110.md)
  separa già parcheggio, encoder e ripristino nativo.

A freddo erano disponibili 23.374.856.192 byte. Con contesto 24.576 e
MTP erano allocati 21.585.064.864 byte sul device all'avvio, sia con sia
senza l'encoder configurato. La richiesta solo testo ha completato
22.958 token di input e restituito BLUEJAY, con un minimo NVML
campionato di 852.492.288 byte liberi. Il calcolo preesistente addizionava
encoder, workspace Vision e grafo testuale, oltre al margine fisso di
2 GiB. La somma attribuiva costi sovrapposti a fasi che il motore
esegue in sequenza.

## Approccio

Stimare il maggiore dei due picchi per Qwen 27B residente CUDA.
Conservare il costo dell'encoder come requisito per la fase immagine.
Usare un margine di 1.280 MiB per Qwen 27B con MTP sulla RTX 3090,
circa 0,57 GiB sopra il costo residuo osservato nel caso di testo.
Mantenere la riserva precedente per altri profili e per gli altri backend.
Il credito del worker residente segue il costo della fase testuale.
La convalida del profilo e il catalogo usano la medesima funzione.
Il kernel, la ricorrenza, il dispatch e le opzioni native restano invariati.

## Gate CUDA

| Profilo a 24.576 token | Input | Risultato | VRAM libera minima campionata |
| --- | ---: | --- | ---: |
| MTP | 22.958 token di testo | BLUEJAY | 852.492.288 byte |
| MTP e Vision | Lo stesso input testuale | BLUEJAY | 1.215.299.584 byte |
| MTP e Vision | 23.023 token, PNG rosso da 224 × 224 | Red | 1.220.542.464 byte |

La terza richiesta ha seguito una conversazione testuale già presente e ha
quindi esercitato anche il parcheggio e la ricostruzione del grafo. I log
nativi osservano l'encoding e il successivo prefill testuale da 56,108 s.
Il prefill dello stesso input testuale è durato rispettivamente 55,917 s
e 55,924 s con encoder assente e configurato. La VRAM è campionata via
NVML circa ogni 150 ms. Il test copre 24.576 token configurati e il carico
riportato, senza estendere il risultato a ogni forma o concorrenza.

## Verifica del supervisore

Core ha ripristinato il profilo salvato a 9.973 token con MTP. Con il budget
della scheda misurato dopo quel ripristino, il catalogo ha restituito
27.679 token con MTP, sia per il testo sia con Vision. Il piano reale
a 24.576 token con MTP, Vision, immagini ed embedding è stato accettato
con zero byte mancanti. Il piano non è stato applicato al profilo salvato.

Passati 31 test del supervisore e 58 test di gestione e lifecycle Agent.
