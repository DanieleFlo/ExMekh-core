# Verifica di chiusura del piano Mamba SSD su Qwen4-35B

27 dicembre 2026 · [Checklist](mamba-ssd-checklist.md) · [Qualifica precedente](mamba-ssd-qualification-20261227.md)

## Problema riprodotto nella residenza dopo un ripristino

A `f86560d13be5080f56b61ff1d826a922c0e76068`, `ds4.c:qwen4_restore_device_frontier` ripristina la frontiera del modello e azzera la storia predittiva tramite `qwen4_mamba_reset`. La contabilità delle promozioni CUDA in `ds4_qwen4_reuse.cuh:expert_reuse_apply` identifica la finestra con il puntatore dell’osservatore e la posizione. Dopo il ripristino lo stesso osservatore può pubblicare nuovamente alla stessa posizione. Il bit del layer rimane impostato e il codice può saltare una promozione valida. Il test CPU usa la politica di sostituzione effettiva con slot e copie simulati e riproduce il salto prima della patch. [Asserzione fallita prima della correzione](../../../.test-tmp/q4-closeout-mmslx1gg/same-origin-before.log).

Il [confronto sorgenti già congelato](../../../.test-tmp/q4-perf-audit-6t1kgab0/upstream.json) dà i confini semantici. In Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextGatedDeltaNet` lo stato ricorrente segue il prefisso. In Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`, `engine/include/strata/core/prompt_checkpoint_grid.hpp` la griglia lega checkpoint e prefisso mentre `engine/include/strata/prefill/routed_stream.hpp` lega la vita delle copie agli eventi. In llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec`, `tools/server/server-context.cpp` distingue il ripristino del checkpoint dal replay. In ggml `ggml/src/ggml-cuda/mmq.cuh` mantiene l’associazione con i consumatori. antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12`, `ds4_server.c` e `ds4_cuda.cu:cuda_model_stage_read_from` separano riuso del prefisso, letture e copie. Nessuno di questi percorsi definisce il limite per finestra del predittore ExMekh.

La correzione identifica la vita della storia predittiva con un identificatore monotono rinnovato al reset, trasmesso insieme alla posizione. Lo stesso identificatore e la stessa posizione mantengono il limite esistente. Nuova storia o posizione nuova rinnovano il limite. Le operazioni del router, la verifica MTP e i trasferimenti richiesti restano quelli del modello. Per chiudere la regressione servono il test CPU negativo e positivo, il gate Q8_0 indipendente e un inventario HTTP che eserciti il ripristino e confronti risposte e file con la qualifica precedente.

## Stato del piano verificato

| Voce | Evidenza disponibile | Punto ancora aperto |
| --- | --- | --- |
| M0 · Baseline e misura | Fixture congelate, avvio server/worker, cache Linux, byte H2D per fase e per richiesta. | Costo separato di draft, verifica e rollback. Attribuzione delle attese sul percorso critico e dei picchi in carichi concorrenti. |
| M1 · Residenza | Riuso con domanda intermedia, ammissione conservativa, replay con limiti e correzione della storia riavvolta. | Confrontare i tetti 1/2/4 su GPU allo stesso budget, con reclaim, copie in volo e cambi di sessione. |
| M2 · Mamba e MTP | A/R e B/C su task reali. C/K replica in due ordini con la stessa politica di ammissione e piccole variazioni della quota automatica. | Propagare l’esperimento per fase a quota identica. Isolare costo e contributo delle feature MTP. |
| M3 · Prefisso tool | Divergenza BPE identificata. Sul caso inventario, recupero di 1.056 token in entrambe le repliche. Il task di modifica riusa già la frontiera live. | Qualificare pressione multi-sessione, cancellazioni e costo di memoria prima di promuovere l’opzione. |
| M4 · Profondità MTP | Controllo sperimentale, attenzione seriale del verificatore per la parità e misure dei byte per token confermato. | Tarare il costo per ciclo e misurare le alternative sotto il vincolo del callback nei tool. |
| M5 · Risoluzione temporale | Replay con finestre più fini, primo uso e calibrazione. | Misurare il beneficio marginale delle fasce e la loro scadenza con trasferimenti reali. |
| M6 · Token noti | Lookup dell’embedding del GGUF congelato e uso dei token in GPU. Pilot sui prompt tenuti fuori e append da tool. | Il vantaggio end-to-end delle nuove feature resta da dimostrare. |
| M7 · Prefill tra blocchi | Due tracce CUDA complete e replay su due finestre da 2.048. | Implementare o mettere da parte lo scheduler dopo la stima di workspace e attivazioni. Passare il gate numerico se cambia l’ordine dei kernel. |
| M8 · Teste +512 e +1024 | Addestramento con embedding Qwen congelato e proiezioni lineari apprendibili. Loader coordinato con il ramo training. Screening su prefill e tool. | Scelta dell’orizzonte per fase e tier. Soglia di convenienza in latenza reale, oltre alle recall. |
| M9 · Esecuzione GPU | Worker asincrono, punti di invio, cadenze 2–32 e layer di pubblicazione misurati. | Profilo completo di GPU, IPC, copy engine e attese prima di decidere su fusione o port nativo. |
| M10 · Matrice e limiti | Confronto breve completato entro 30 minuti. A/B/C a 128K in entrambe le quote. | A a 256K nelle due quote, C a 256K con quota 10.390 MiB e replica con prosa di B a 128K automatico. |

Le celle a 256K già misurate richiedono circa 26–28 minuti a braccio per l’inventario a freddo. La matrice a due quote viene quindi completata con più confronti limitati separatamente. La qualifica del giorno precedente ha misurato recall e tier ai confini riportati nel suo rapporto. La mancanza delle tre celle impedisce di dichiarare completa la matrice. [Matrice con le celle rinviate](../../../.test-tmp/M-long-sgz5tp6z/matrix-summary.md) · [Misure di recall e memoria](mamba-ssd-live-qualification.md).

Il collegamento PCIe ×2 risulta già diagnosticato in Windows. Per attribuirlo a connessione, riser, porta o firmware serve la verifica fisica sulla macchina. Questa è la parte del controllo che richiede accesso all’hardware.

## Verifica dei contatori con telemetria di richiesta spenta

Due coppie a freddo tra `7a0dce3c` e `f86560d1`, nello stesso ordine e in quello inverso. MTP attivo, inventario con recupero, deduplicazione e prosa. Profilo fisso da 6.927 MiB, nessun worker. Le statistiche per richiesta e dei riusi sono spente. Il log dettagliato della cache permette di conservare il totale H2D e registra anche le evizioni. Questo profilo serve a verificare la parità operativa, con dettaglio maggiore di una partenza ordinaria. [Comando, profilo e risultati](../../../.test-tmp/q4-closeout-mmslx1gg/matched.csv).

| Ordine | Prima della telemetria | Dopo la telemetria | Differenza |
| --- | ---: | ---: | ---: |
| Vecchio, nuovo | 52,27 s | 53,15 s | +0,88 s |
| Nuovo, vecchio | 52,19 s | 52,49 s | +0,30 s |

I quattro processi trasferiscono 180.994.179.072 byte, eseguono 118 cicli di verifica con 109 bozze accettate e recuperano 1.056 token dalla frontiera. Le quattro risposte, la prosa e il file finale coincidono. Due coppie con log delle evizioni lasciano incerta l’entità di un eventuale effetto sulla latenza. [Risposte e conteggi](../../../.test-tmp/q4-closeout-mmslx1gg/matched/).

### Replica senza log delle evizioni

| Ordine | Prima della telemetria | Dopo la telemetria | Differenza |
| --- | ---: | ---: | ---: |
| Vecchio, nuovo | 52,86 s | 52,32 s | −0,54 s |
| Nuovo, vecchio | 52,21 s | 53,91 s | +1,71 s |

Rimangono invariati risposte, prosa, file finale e cicli MTP. Tutti gli avvii verificano zero pagine dei due shard Linux. Il primo prefill a freddo spiega gran parte del cambiamento, con scarti −0,73 e +1,28 s nei due ordini. La differenza della durata complessiva cambia segno e non dimostra un rallentamento ripetibile. In questa replica sono spenti anche i riepiloghi di traffico. I byte provengono dal controllo precedente con il log delle evizioni. [Risultati della replica](../../../.test-tmp/q4-closeout-mmslx1gg/quiet-matched.csv) · [Controllo dei quattro avvii](../../../.test-tmp/q4-closeout-mmslx1gg/verify-quiet-results.py).

## Verifica della correzione del budget

Il test CPU ora copre tre condizioni. Un turno ulteriore nella stessa finestra rispetta il limite. Una nuova storia alla stessa posizione può promuovere un esperto RAM valido. Un turno ulteriore dopo quel ripristino rispetta di nuovo il limite. Gli esperti protetti rimangono residenti. Il test continua a verificare anche la scelta di evitare la promozione di una tripletta già in staging.

L’inventario CUDA con quota automatica parte a freddo in Linux, recupera 1.056 token ed effettua 477 promozioni Mamba. Le risposte, gli argomenti, il file con il totale 92 e la prosa coincidono con l’inventario della qualifica precedente. Le somme per fase e richiesta valgono entrambe 77.800.669.184 byte, pari al totale di processo. Il caso esatto della nuova previsione alla stessa posizione è verificato in isolamento. L’inventario controlla l’integrazione nelle richieste che fanno davvero un ripristino. [Inventario e log del candidato](../../../.test-tmp/q4-closeout-mmslx1gg/auto/rewind/) · [Verifiche](../../../.test-tmp/q4-closeout-mmslx1gg/compare.py).

```sh
make -j2 CUDA_ARCH=native ds4-server ds4 ds4_server_test
make test-memory-policy-contracts test-memory-policy-matrix test-qwen4-reclaim-plan test-qwen-image-cache-budget test-qwen4-reuse-gap
./ds4_server_test
python3 -B tests/test_bench_qwen4_mamba_live.py -v
python3 -B tests/test_qwen4_35b_live.py --ds4 ./ds4 --model "$shard_1" --sparse
```

Passano build, contratti memoria, server, test del benchmark e gate indipendente CUDA Q8_0 su tokenizzazione, greedy prefill/decode, storage e QSA. Per questa revisione il controllo hardware copre la RTX 3090 con Qwen4-35B Q8_0. [Test CPU e build](../../../.test-tmp/q4-closeout-mmslx1gg/candidate-build.log) · [Gate completo](../../../.test-tmp/q4-closeout-mmslx1gg/candidate-full-model.log) · [Hash dei binari](../../../.test-tmp/q4-closeout-mmslx1gg/binaries.sha256).

## Conservazione delle prove

Verificati tutti i 139 hash della qualifica precedente. L’analisi sui log originali riconcilia nuovamente byte per fase e richiesta. I risultati prima e dopo sono conservati con profili, comandi, esiti del test negativo e positivo e hash. Rimossi la compilazione di confronto, la copia del server della qualifica e l’eseguibile temporaneo della riproduzione CPU. [Manifest della verifica](../../../.test-tmp/q4-closeout-mmslx1gg/evidence.sha256).
