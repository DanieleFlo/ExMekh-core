# Qwen4-35B-A3B · Collector MTP e predittore offline

Esperimento dell’8 dicembre 2026 su ExMekh `3531f716216aeadbaeca0fcd26a7e66b25137354`, WSL2 Ubuntu 24.04, RTX 3090 e GGUF `UD-Q6_K_XL` di Unsloth `85a51187d937d87d799be9a10fa30732ee31432c`. [Piano iniziale](../../roadmaps/qwen4-mtp-expert-prediction.md)

## Contratto e provenienza

A fine elaborazione del token `t`, il target greedy ha già selezionato `t+1`. Il collector riscalda la storia causale di NextN sui token del prompt, poi cattura `g->mixed` a valle di `nextn_hc_head_norm` prima della LM head. Il target avanza per conto proprio e il collettore associa gli ID realmente usati per ogni posizione ai corrispondenti orizzonti in PyTorch. Gli 8 esperti routed sono salvati per ciascuno dei 40 layer. La rappresentazione `t` può essere interrogata da 1 a 30 token, con verifiche esplicite a 2, 20 e 30. L’indice del futuro è relativo a `t`, l’ultima posizione elaborata dal trunk. Il token successivo è già noto nell’input MTP.

| Implementazione | Revisione, percorso e relazione con il collector |
| --- | --- |
| Transformers | `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`. Le semantiche del trunk sono quelle già confrontate nel gate numerico Qwen4. Il loader salta `mtp.*`, quindi la riproiezione diagnostica usa direttamente la matrice GGUF. |
| llama.cpp / ggml | `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`, `src/models/qwen4exp.cpp:graph_mtp`, `src/llama-graph.cpp:build_norm`. Riferimento del precedente audit per embedding del prossimo token, normalizzazione per stream e grafo draft indipendente. |
| Strata | `781d7d55abe30e99eb9394a8601f68536cf99f6c`, `engine/src/qwen35/q36_engine.cu` e `engine/tests/cuda/prefill_fused_q36_test.cpp`. È trasferibile la separazione fra seed target e stato del draft. Il percorso Qwen3.6 non copre gli stream HC del Qwen4. |
| ExMekh | Base `3531f71`, `ds4.c:qwen4_graph_forward_tokens,qwen4_graph_mtp_steps_inner,qwen4_graph_router`, `ds4_qwen4_cuda.cuh:ds4_gpu_qwen4_router_topk_tensor`. Le copie del collector riguardano il top-k definitivo, in ordine logico, e il vettore proiettato sul vocabolario. Il percorso di test registra il file dei pesi CUDA tramite `DS4_QWEN4_GPU=1`. |

Il collector diagnostico usa il modello reale e conserva separatamente la storia MTP senza applicare le proposte al target. Gli audit precedenti coprono normalizzazione e gate del runtime. [MTP](mtp.md) · [Oracle full-model](../../diagnostics/qwen4-35b-oracles.md)

## Verifica della cattura

- Build CUDA `make -j5 CUDA_ARCH=sm_86 ds4`.
- Verifica isolata su tre richieste (codice, matematica, prosa), 80 token per richiesta. Tra collector e una corsa senza NextN coincidono 240 ID token e 76.800 ID di routing, in ordine. Il collector emette feature e proposte finite. Fra le 234 proposte confrontabili, 194 coincidono con il token effettivo nella posizione proposta. Il massimo errore assoluto di serializzazione FP16 è 0,0260773.
- Riproiezione indipendente su 12 posizioni, selezionando le righe 0, 10, 30 e 60 per sequenza. Matrice GGUF `output.weight`, Q8_0, forma [2.048, 248.320], dequantizzata a blocchi e proiettata in FP32 da NumPy. Top-1 identico per 12/12 feature serializzate.
- PyTorch `2.6.0+cu124` ha rilevato la RTX 3090. Uno smoke test CPU ha completato training, validazione, checkpoint e test da soli file, per gli orizzonti 2, 20 e 30. I tre esempi dello smoke test servono a verificare il flusso.

## Riproduzione

```bash
make -j5 CUDA_ARCH=sm_86 ds4
python tools/qwen4_collect_mep.py --binary ./ds4 --model "$SHARD1" --shard2 "$SHARD2" \
  --output "$DATASET" --rows 10000 --tokens 256
python tools/qwen4_replay_mep.py --dataset "$DATASET" --model "$SHARD1" \
  --output "$OUT/oracle.json"
python tools/qwen4_train_mep.py --dataset "$DATASET" --output "$OUT/mtp" \
  --horizons 2 4 8 12 16 20 24 30 --epochs 3
python tools/qwen4_train_mep.py --dataset "$DATASET" --output "$OUT/linear" \
  --horizons 2 --layers 4 --linear --epochs 3
python tools/qwen4_train_mep.py --dataset "$DATASET" --output "$OUT/mtp-history" \
  --horizons 2 4 8 12 16 20 24 30 --window 8 --epochs 3
```

La raccolta richiede NumPy e PyArrow, il replay aggiunge `gguf`, il training richiede NumPy e PyTorch. I manifest registrano revisioni e licenze delle tre sorgenti insieme agli SHA-256 dei GGUF e del binario. Il trainer legge soltanto manifest e shard e verifica i checksum. Il runner riprende uno shard alla volta. Un run con lo stesso output e `--rows 750000` può riutilizzare i dati già chiusi con gli stessi parametri di raccolta.

Il replay usa dimensioni reali degli esperti e le ipotesi dichiarate nel JSON. I 40,98 ms per token e 1,29 MiB/ms approssimano il profilo RAM streaming di T41, usando la mediana ITL e i byte SSD divisi per i tempi aggregati di lettura. I 2,8 MiB/ms per H2D derivano dall’ordine di grandezza di un microbenchmark Flash sulla stessa RTX 3090. Il simulatore usa LRU su esperti interi e scadenze uniformi per layer. Serve a stimare la quota di miss anticipabili, lasciando la misura della politica reale e del TPOT all’A/B end-to-end. [T41](memory-hierarchy.md) · [Misure H2D](../qwen38-flash-prefill-latency-20261004.md)

## Risultati del pilota

Il pilota contiene 10.415 posizioni in 54 sequenze, per 46.146.832 byte inclusi metadati. Provenienza delle posizioni: 4.718 UltraChat, 3.608 Codeforces, 2.089 GSM8K. Ripartizione per sequenza: 43 training, 5 validazione, 6 test. Le 8 invocazioni del collector hanno impiegato 465,4 secondi nel grafo, pari a 22,4 posizioni/s, con throughput variabile fra domini e su piccoli shard.

Recall@10 è la frazione degli otto esperti effettivi presente fra dieci candidati. Le celle sono medie per layer e posizione del test.

| Modello e insieme di layer | +2 token | +20 token | +30 token |
| --- | ---: | ---: | ---: |
| MTP rank 128, tutti i 40 layer, 3 epoche CUDA | 34,49% | 33,81% | 33,79% |
| MTP rank 128 con media di 8 feature MTP causali, 40 layer, 6 epoche CPU | 36,47% | 35,21% | 35,02% |
| Solo ultimi 32 routing, 40 layer | 43,05% | 39,42% | 39,37% |
| MTP combinato con routing recente, 40 layer | 44,36% | 40,60% | 40,49% |
| Proiezioni lineari indipendenti, primi 4 layer | 55,74% | 19,35% | 19,24% |
| Migliore baseline applicabile, primi 4 layer | 29,12% | 25,61% | 25,47% |

Il peso della combinazione è stato scelto per orizzonte sullo split di validazione (0,5 per tutti e tre). I guadagni appaiati rispetto a recent32 sono +1,31, +1,18 e +1,12 punti percentuali, con intervalli bootstrap al 95% per sequenza di [0,69, 1,86], [0,86, 1,53] e [0,45, 1,85] punti. Il test esplorativo ha 820, 716 e 666 posizioni rispettivamente. La proiezione lineare a +2 mostra segnale forte nei primi layer. A +20 e +30 anche il punteggio combinato recupera in media circa 3,2 degli 8 esperti cercati.

Nel replay ideale, per i primi quattro layer il trasferimento simulato copre quasi tutti i miss idonei ai tre orizzonti. Sui 40 layer, con staging condiviso di 128 MiB, la copertura teorica in byte SSD è 36,1% a +2, 33,4% a +20 e 33,2% a +30. Il replay usa miss di riferimento e capacità ipotetiche. Questi numeri quantificano il margine per i trasferimenti sotto le assunzioni esplicitate, senza misurare latenza o throughput.

Per l’esperimento esteso si riutilizzano gli shard del pilota. Budget iniziale 500.000 posizioni, circa 2,21 GB di payload. Il trainer ripete testa MTP, variante temporale e controllo lineare. La directory locale dei risultati è `.test-tmp/qwen4-mep-20261208/` del checkout WSL.

## Protocollo per il corpus esteso

Lo split finale è 80/20 training e validazione, per gruppi di richiesta e stratificato per fonte. Il trainer applica uno split deterministico con seed 35, arrotondato al numero intero di gruppi in ogni dominio, sui dati raccolti. Il test indipendente del pilota resta nei suoi artefatti. Le metriche del corpus esteso selezionano il checkpoint e vanno interpretate come risultati di validazione.

Le tre configurazioni estese usano fino a 100 epoche e patience 5. Per i modelli multi-orizzonte si sceglie il checkpoint dal recall@10 medio di validazione a +20 e +30. Il controllo lineare usa il recall@10 a +2. Ogni miglioramento strettamente positivo azzera la patience e salva atomicamente `head.pt`. Dopo cinque epoche consecutive senza miglioramenti, anche a parità di recall, il trainer ricarica il checkpoint migliore prima della valutazione finale.

```bash
python tools/qwen4_train_mep.py --dataset "$DATASET" --output "$OUT/full-mtp" \
  --split 80-20 --epochs 100 --patience 5 --selection-horizons 20 30
```

Verifica del controllo di flusso sul pilota: learning rate `1e-20` per forzare un plateau, 43 gruppi train e 11 gruppi validation. Il run si è fermato all’epoca 6, ha ricaricato l’epoca 1 e ha scritto nel JSON il medesimo recall del checkpoint. L’orchestratore locale `train-after-collection.py` attende le quote di raccolta, poi lancia e verifica i tre training con la nuova configurazione.
