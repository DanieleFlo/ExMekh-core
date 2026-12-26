# Qwen4-35B Q8_0 e Mamba SSD su GPU · Registro di esecuzione

## Riproduzione e coordinamento

- Inferenza a `e74a36a608498cd81d6133905215a6be0c029ae4` su `codex/qwen4-mamba-ssd-inference`. Training a `cc187445ca41633856b738a7edcffa19e5c5a99d` su `codex/qwen4-mtp-expert-prediction`. Il modulo `mtp_training/routing120` è locale al worktree di training. Il manifest registra gli hash di `models.py`, `data.py`, pack, checkpoint e binario.
- RTX 3090 da 24.576 MiB, WSL2, driver 617.42, PyTorch 2.14.1+cu130 per il worker. Confronti iniziali a 8.192 posizioni allocate, chunk 256, esperti 6.927 MiB e worker attivo per ogni braccio. Fixture di testo, inventario ed edit del benchmark precedente. Manifest, condizioni e comandi in `.test-tmp/m-followup-cps02zmm/`.
- Primo esito A/C testuale. Controllo strict passato, 320 token per braccio, C riporta zero cicli MTP e 10 previsioni GPU. Traffico H2D esperti decode 46.644.527.104 → 45.346.586.624 byte (−2,78%). Un confronto appaiato. L'esito riguarda questa replica e la quota indicata.

## M3 · Audit prima della modifica

La fixture inventario osserva 1.095 token comuni su 1.128 e una sessione attiva di 1.111. Il mismatch impedisce il riuso esatto della frontiera live e il server fa prefill da zero. La causa testuale della divergenza resta da catturare con `--trace` in questa fixture. La decisione di riuso può basarsi esclusivamente sui token canonici prodotti dal renderer del turno entrante. [Misura storica](mamba-ssd-checklist.md#m3--prefisso-e-stato-ricorrente-dopo-le-tool-call).

| Sorgente | Applicabilità |
| --- | --- |
| Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`, `Qwen4MoeTextGatedDeltaNet`, `Qwen4MoeTextAttention`, `Qwen4MoeTextPLELayer` | La cronologia convolutiva, la ricorrenza, il PLE e le chiavi di attenzione devono rappresentare lo stesso prefisso. Il sorgente esatto proviene dall'audit locale. La verifica online ha reso disponibile anche Qwen3.5 MoE, utile come riscontro per stato ricorrente e maschere, con un'architettura differente. [Audit locale](checkpoint-cuda-20261210.md) · [Transformers Qwen3.5 MoE](https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py) |
| llama.cpp `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`, `src/llama-memory-hybrid.cpp:state_write,state_read` e `src/models/qwen4exp.cpp:build_layer_attn_linear`. Oracle Q8 `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec` | I segmenti di attenzione e ricorrenza hanno memorie distinte. L'oracle Q8 esistente resta riferimento del modello. Il formato di stato llama.cpp è specifico del suo backend. [Audit locale](checkpoint-cuda-20261210.md) · [Wrapper ibrido](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-memory-hybrid.cpp) |
| Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`, `engine/include/strata/core/prompt_checkpoint_grid.hpp` e `engine/src/core/conversation_file.cpp` | La griglia allinea le frontiere e lo stato. Il checkpoint persistente comprende più dati di una frontiera locale. La ricetta V100 impiega un formato diverso e non qualifica i kernel Q8 di ExMekh. [Audit locale](checkpoint-cuda-20261210.md) · [Ricetta Strata](https://github.com/Niko1221/Strata/blob/main/docs/QWEN4_35B.md) |
| antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12`, `ds4_kvstore.c:ds4_kvstore_store_live_prefix_text` e `ds4.c:qwen4_graph_state_swap` | Chiave e payload descrivono lo stesso prefisso. Il rollback del verifier ripristina lo stato ricorrente e scarta le righe speculative. La cache persistente serve per KV assente e resta il fallback. [Audit locale](checkpoint-cuda-20261210.md) · [Audit MTP e routing](mamba-ssd-reuse.md) |
| ExMekh `e74a36a6`, `ds4_server.c:slot_deferred_canon_stage,generate_job_inner`, `ds4.c:qwen4_restore_device_frontier,qwen4_graph_truncate_kv`, `ds4_qwen4_kv.cuh:kv_truncate_cache` | Riutilizzare la vita utile della frontiera differita per un checkpoint confidente in VRAM. Cattura solo nei turni OpenAI Chat con tool e conservazione solo dopo una tool call pubblicata. Al turno successivo esigere una corrispondenza esatta del prefisso della richiesta e della sessione. Riutilizzare il prompt canonico del client per il suffisso. Troncamento KV streamed, ripristino MTP e invalidazione della previsione al rewind sono requisiti di correttezza. |

Gate stabiliti prima del codice. Coprire un prefisso esatto e un mismatch prima della frontiera, oltre a cambio di sessione e modalità con immagine. Eseguire i test server e il confronto live, con controllo e candidato compilati su condizioni comparabili. Registrare prima divergenza dei token, token riusati, tempo di cattura e ripristino, output e side effect. Il controllo numerico richiede gli stessi token e frontiere equivalenti. Se cambia la partizione del prefill, confrontare anche un riferimento con la stessa partizione, secondo le [regole già stabilite per il Q8](checkpoint-cuda-20261210.md).

## M1/M5 · Replay causale con vincoli confrontabili

Otto sequenze da 512 passi, quote di 53 e 82 esperti per layer, storia di 201 token e nuove origini ogni 32 passi o a ogni gruppo più grande. I controlli usano gli stessi residenti iniziali, il nucleo stabile e il bypass. L'oracolo con futuro esatto conserva inoltre tutti i residenti richiesti nel gruppo corrente prima di scegliere le vittime. La sorgente assume i pesi residui in RAM. Nessun costo di PCIe, SSD o contesa è stimato. Risultati per sequenza in `.test-tmp/m-followup-cps02zmm/reuse-replay.csv`.

| Gruppo / quota | Classico, una | Classico, tutte | Mamba, una | Mamba, tutte | Mamba risoluzione variabile, tutte | Oracolo vincolato |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 / 53 | 268.316 | 231.349 | 263.138 | 198.275 | 200.233 | 108.721 |
| 1 / 82 | 165.192 | 127.068 | 160.311 | 100.611 | 101.872 | 53.265 |
| 128 / 53 | 74.245 | 73.506 | 74.072 | 73.262 | 73.112 | 72.467 |
| 256 / 53 | 51.052 | 51.010 | 51.012 | 50.878 | 50.851 | 50.718 |

La risoluzione variabile nel replay seleziona la prima finestra dopo il gruppo, mentre il controllo Mamba a otto seleziona per età di inizio. Le due modifiche vanno separate prima di attribuire i piccoli scarti alla granularità. La politica con tutte le ammissioni abbassa i miss simulati ma moltiplica le sostituzioni accettate, da 4.848 a 19.695 in singolo a quota 53. Misurare il costo di demozione, la contesa e il tempo della selezione prima di adottarla.

### Audit per l'intervento di cache

- Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`, `engine/include/strata/prefill/routed_stream.hpp` e `engine/src/core/expert_cache.cpp`. Riutilizzare la separazione fra possesso degli slot, copie richieste dal router e riuso. I vincoli di layout e la finestra utile di copia sono propri di Strata. [Audit locale](checkpoint-cuda-20261210.md) · [Scheduling a scadenza con Mamba e cache di esperti](https://arxiv.org/abs/2609.12978).
- Antirez ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12`, `ds4_cuda.cu:cuda_model_stage_read_from`. Ordinamento e modalità buffered/direct valgono per la sorgente corrente. ExMekh usa già `expert_transfer`, `expert_demote` e `decode_async.wait_evict_if_needed` per i trasferimenti richiesti. [Audit locale](checkpoint-cuda-20261210.md).
- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `modeling_qwen4_moe.py:Qwen4MoeTextTopKRouter,Qwen4MoeTextExperts`, e llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec`, `src/models/qwen4exp.cpp`, `ggml/src/ggml-cuda/mmq.cuh`. Il router e la numerica Q8_0 restano nei percorsi attuali. [Audit locale dei kernel e della semantica](mamba-ssd-reuse.md#ricerca-prima-dellimplementazione).
- ExMekh `e74a36a6`, `expert_reuse_apply` davanti a `stage_experts_tiered`, `expert_cache_get`, `expert_gpu_victim`. Prima prova opt-in nel decode a dati invariati. Ogni batch di route confermate permette più ammissioni di triplette intere assenti in VRAM e presenti in RAM. Per lo strato valutato, una mancata ammissione usa staging. Preservare il nucleo, i pin, la capienza misurata e le code di copia esistenti. Prefill e copie speculative SSD restano punti da valutare separatamente.

## Telemetria CUDA per le finestre lunghe

La raccolta storica di Recall@32/64/90 e residenza è nel percorso ranked CPU. La raccolta aggiuntiva riusa il conteggio di ring, distinguendo gli esperti pronti in VRAM, runtime RAM, page cache e miss file. Registra la posizione effettiva del batch e i punteggi disponibili prima dell'ammissione. Si abilita solo alle frontiere richieste, con lo stesso parser usato per il controllo classico. La rilevazione delle pagine resta osservativa. [Contratto e dati precedenti](mamba-ssd-hierarchical-prefetch.md#protocollo-128k-e-256k-sulla-rtx-3090).

## M4 · Stima del costo della verifica

Replay teacher-forced su 12 sequenze di validazione per calibrare e 16 sequenze di test. Per ogni profondità, stimata l'unione degli esperti mancanti oltre la prima riga, con cache congelata di 53 o 82 esperti per layer. Mamba usa il prodotto delle probabilità di mancato uso, con otto selezioni per riga. La calibrazione lineare corregge la sovrastima del modello indipendente. Le route confermate del dataset fanno da proxy per le righe speculative. Per supportare una scelta per proposta, serve il corrispondente tracciato del verifier, incluse le righe rigettate.

| Slot / proposte | Distinti osservati, media | MAE classico calibrato | MAE Mamba calibrato |
| --- | ---: | ---: | ---: |
| 53 / 1 | 52,89 | 15,10 | 14,28 |
| 53 / 2 | 103,66 | 24,31 | 23,08 |
| 82 / 1 | 30,60 | 10,65 | 10,22 |
| 82 / 2 | 60,24 | 17,25 | 16,62 |

Ogni riga ha 512 finestre provenienti dalle stesse 16 sequenze. Dati `mtp-union-replay.json`. L'esperimento può valutare il valore informativo della rete sul numero di esperti distinti, ma il costo esposto dipende anche dal livello di memoria e dalle copie concorrenti.

### Audit prima del controllo runtime

`ds4.c:qwen4_spec_depth,ds4_session_qwen4_spec_cycle_inner` a `e74a36a6` seleziona 2 o 3 righe in base all'accettazione. La fase di draft alimenta anche lo stato NextN. Il candidato opt-in aggiunge un confronto online fra millisecondi per token confermato alle due profondità e ricampiona quella profonda quando la finestra di accettazione lo consente. Il tempo include draft, verifica, copie esposte e rollback. La modalità target-only resta un controllo di avvio separato, dato che la riattivazione di NextN dopo salti richiede un protocollo per il suo stato. Conservare override fisso e sampling esatto. I nuovi draft di sola previsione e il costo condizionato ai token proposti richiedono un esperimento separato.

[SpecFit](https://arxiv.org/abs/2610.15417) · [H-OPT](https://arxiv.org/abs/2612.35846) · [Semantica e revisioni upstream del verifier Q8](checkpoint-cuda-20261210.md) · [MTP del modello locale](mtp.md).

## Matrice live di partenza e decisioni sui pilot

| Confronto appaiato | Testo, token/s dopo la prima emissione, primo turno / follow-up | Inventario, freddo / caldo, s | Edit, freddo / caldo, s |
| --- | --- | --- | --- |
| A · target | 9,96 / 12,73 | 71,40 / 63,51 | 36,88 / 30,06 |
| C · Mamba GPU senza MTP | 10,24 / 12,87 | 71,04 / 62,97 | 38,72 / 29,78 |
| B · MTP | 8,77 / 10,81 | 73,01 / 64,48 | 38,50 / 30,87 |
| D · MTP + Mamba GPU, contro B | 8,85 / 10,98 | 72,03 / 63,62 | 39,89 / 30,96 |
| K · MTP + politica di riuso con score classico | 9,35 / 11,14 | 72,26 / 63,73 | |
| D · MTP + Mamba GPU, contro K | 9,24 / 11,08 | 72,23 / 63,97 | |

Una replica per coppia e per task. I confronti testuali strict e le prove di inventario hanno passato il controllo degli output. Gli edit A/C e B/D hanno soddisfatto i rispettivi oracoli. K/D è un controllo a parità di percorso di riuso. Le differenze di latenza di questo sweep restano sensibili alla variabilità iniziale. Il worker, caricato per tutti i controlli, è pronto in 2,265 s in questo avvio.

### Decisione M5

Il replay appaiato isola risoluzione e allineamento. A 53 slot e gruppo di un token, Mamba a otto token conta 198.275 miss dall'inizio della finestra e 203.022 a fine gruppo. Le finestre più fini contano rispettivamente 199.531 e 200.233. A gruppo 256, con la stessa regola a fine gruppo, entrambi contano 50.851. Manteniamo il protocollo GPU corrente per questo candidato. Il confronto non include ricalibrazione delle probabilità, cadenza dinamica o profiling del protocollo fine. [CSV di replay](../../../.test-tmp/m-followup-cps02zmm/alignment-replay.csv).

### Coordinamento M6 e M8 fra i branch

Lo script di training e valutazione è in `codex/qwen4-mtp-expert-prediction@8658170d62e9ee57bb5a29f680aadca369b17c46`, `mtp_training/routing120/runtime_horizon_pilot.py`. Il commit include quel solo file. I moduli Mamba locali, il pack e il checkpoint del branch di inferenza sono identificati per hash in `manifest.json`. L'esperimento usa le sequenze della cattura `DS4BULK1`, con split a livello di sequenza e fingerprint disgiunti, e usa direttamente l'encoder compatto del worktree di inferenza. Il pilot non modifica il contratto di inferenza del pack esistente.

- Primo pilot con teste di presenza per finestre e probabilità del primo riuso fino a +512. 160 sequenze training, 48 validazione, 64 test. La Recall@64 tra +385 e +512 è 75,33% per la coda SSD-L, 72,76% per le nuove teste e 72,78% per SSD-L con token futuri noti.
- Secondo pilot con baseline SSD-L come offset e testa residuale, selezione in validazione e altre 64 sequenze di test. Fra +385 e +512 la coda registra 75,82% e i candidati 75,94% e 75,93%. Fra +1 e +8 la baseline a finestre è 90,44% e i candidati 89,64%. Conservare l'offset attuale in runtime. La prova non sostiene l'aggiunta delle teste al costo GPU durante il decode.
- Nel secondo pilot, i soli token noti migliorano il prior classico da 83,25% a 85,08% nella prima finestra. Questo esperimento usa token noti di continuazioni teacher-forced come proxy. La qualifica del primo prefill a freddo e degli output di tool richiede trace prefill di questi casi. Il collettore del branch di training oggi scrive solo le route della risposta. I risultati e le selezioni dei campioni sono in `horizon-pilot/report.json` e `horizon-residual/report.json`. Il comando esatto del secondo pilot è in `horizon-residual-command.json`.

### Acquisizione opt-in del prefill per il branch di training

La cattura corrente DS4BULK1 del branch di training non esporta le route dei token del prompt. Il runtime aggiunge un trace osservativo sulle route effettive dopo il commit del prefill. Il file DS4PF01 inizia con otto byte di magic, seguiti da posizione e ID token uint32 little-endian e 320 ID di esperti uint8 nell'ordine layer, rank. Il comando usa un file nuovo in una directory privata e un chunk di massimo 201 righe per ottenere una traccia contigua. L'output è destinato alle fixture e non entra nel percorso numerico. [Acquisizione GPU già qualificata](mamba-ssd-reuse.md#riutilizzo-della-lettura-del-router-e-sweep-finale-cuda).

### Prima prova M3 e correzione della guardia

Nel trace dell'inventario il primo mismatch è all'ID 58423 per il pezzo del token `=T` contro 28 per `=`; segue `OTAL` contro `TOTAL`. Il testo coincide. Il primo candidato cattura la frontiera da 1.056 usando circa 63,09 MiB, ma non la conserva. Il backend `SERVER_MODEL_SYNTAX_QWEN4` permette più blocchi in un turno e non usa la terminazione interna del solo blocco tool. Il test locale `test_tool_block_finishes_turn` e la distinzione fra `finish` e `final_finish` in `ds4_server.c` spiegano il mancato trigger, distinto dal mismatch BPE. La guardia corretta considera la risposta validata, un blocco realmente chiuso e un arresto regolare, con la stessa convalida esatta dei token al ripristino. Conserviamo il prefill completo come controllo della prova.

### Prefetch GPU con l'intero ranking

L'esperimento hardware precedente nel registro L8 usa l'elenco di 90 candidati del predittore CPU e conta 3,267 GB di trasferimenti predittivi inutilizzati nel task live. Nel candidato GPU nuovo, il ring usa tutti i 256 valori della previsione valida per il chunk e i limiti di staging e memoria già calcolati a runtime. L'esecuzione usa i router effettivi e interrompe la scansione quando sia staging sia budget di I/O sono esauriti. Evitiamo una seconda promozione in parallelo se il ring ha già riservato il trasferimento. I cutoff 32/64/90 restano nel conteggio di recall. Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0:engine/include/strata/prefill/routed_stream.hpp`, antirez `68112aaa8e8edefd8657d7f7a648c8f98666ed12:ds4_cuda.cu` e i riferimenti numerici del precedente audit M1 fissano priorità delle richieste, cancellazione e percorso Q8. [Esperimento precedente e limiti](mamba-ssd-hierarchical-prefetch.md#analisi-dellanticipo).

## Ripresa · Esiti CUDA e decisioni

### Frontiera dopo tool call

La seconda prova conserva la frontiera dopo una tool call validata e la ripristina sul prefisso esatto. Nel caso inventario MTP la richiesta dopo `write_summary` passa da 1.128 a 72 righe di prefill, con 1.056 token recuperati. Il trace identifica la divergenza BPE `=T` + `OTAL` contro `=` + `TOTAL`. Il ripristino osservato è di 0,765 ms e lo snapshot occupa circa 63,09 MiB. Il gate indipendente CLI su Q8_0, i test server e i contratti memoria sono passati.

| Task | Controllo, freddo / caldo | Frontiera, freddo / caldo |
| --- | ---: | ---: |
| Inventario MTP, richiesta finale | 24,32 / 24,15 s | 3,60 / 3,45 s |
| Inventario MTP, task totale | 72,07 / 64,24 s | 51,96 / 43,82 s |
| Inventario target, richiesta finale | 23,92 / 23,82 s | 3,55 / 3,46 s |
| Edit MTP, task totale | 38,55 / 30,81 s | 37,62 / 30,93 s |

Singole coppie su contesto allocato di 8.192. La partizione del prefill cambia nel solo caso di recupero. Il test funzionale del task è passato. Restano da qualificare la frontiera nei task con contesto effettivo lungo e le pressioni multi-slot. Dati `m3-fixed`.

### Residenza e trasferimenti nel verifier

La politica senza limite di ammissione mantiene gli output strict nel testo e completa i task tool, ma rallenta sui carichi provati. Con MTP il testo passa da 8,81 / 11,23 a 7,16 / 8,24 token/s tra primo turno e follow-up. Senza MTP passa da 9,25 / 12,29 a 9,01 / 10,40. In testo MTP i byte H2D di decode/verifica passano da 55,25 a 86,06 GB e le promozioni da 387 a 1.639. La policy di staging e il traffico effettivo annullano il vantaggio teorico del replay. Lasciare `DS4_QWEN4_MAMBA_REUSE_ALL` disattivata come impostazione ordinaria.

### Audit della deduplicazione dello staging prima del codice

In `ds4_qwen4_cuda.cuh:stage_experts_tiered` l'offset di staging è indicizzato per riga. Due righe di una stessa verifica che chiedono la medesima proiezione possono caricarla entrambe se manca dalla cache. Il ring prefill di ExMekh raggruppa già gli elementi per ID di esperto. Anche Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0:engine/include/strata/prefill/routed_stream.hpp` separa i pesi dai consumatori e usa eventi per il riuso. In ExMekh le righe della stessa chiamata condividono il buffer già protetto da `decode_async.wait_buffers_ready` e `publish_and_handoff`. La numerica Q8_0 e la sequenza di riduzione restano quelle del verifier, confrontate con Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e:Qwen4MoeTextTopKRouter,Qwen4MoeTextExperts` e llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec:src/models/qwen4exp.cpp`. Il trasferimento dei pesi immutabili resta nel percorso esistente di ExMekh, derivato dalle letture di antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12:ds4_cuda.cu`. Il candidato associa lo stesso puntatore a tutte le posizioni che riusano un peso già copiato in staging nello stesso gruppo. [Audit e percorso originale](mamba-ssd-reuse.md).

### Sweep e contesti lunghi

Le prove CLI a 2.049 + 64 token raggiungono 76,48 / 107,18 / 152,08 / 200,85 token/s di prefill con chunk 256/512/1024/2048, stessa quota nominale. Per il prefetch GPU attivo il gate è bit per bit uguale sui logits e sui 64 token, il prefill misura 78,03 contro 78,99 token/s. Il controllo MTP adattivo basato sul costo è entro l'1% nel singolo edit (39,09→38,88 s freddo, 30,46→30,26 s caldo) e nel decode CLI (12,31→12,36 token/s). Gli stride 2/4/8/16/32 sono vicini tra loro. In quest'ordine il decode CLI misura 12,22 / 12,20 / 12,17 / 12,35 / 12,13 token/s. Spostare l'invio dopo gli embedding misura 12,33 token/s. Per adottare una di queste configurazioni servono repliche e una differenza superiore alla variabilità. Le voci `depth0` e `prefill-collector` dello sweep precedente hanno usato per errore `--no-mtp` nel benchmark CLI. Nel CLI il target si seleziona omettendo il flag di abilitazione MTP. Il collettore corretto usa questa modalità.

| Contesto e quota | Recall@32/64/90, primi 120 token dell'ultimo chunk | VRAM / RAM runtime / RAM page cache / miss file |
| --- | --- | --- |
| 128K, auto | 84,42 / 94,75 / 97,53% | 4.160 / 0 / 5.658 / 422 |
| 128K, 10.390 MiB | 84,42 / 94,75 / 97,53% | 3.160 / 0 / 6.588 / 492 |
| 256K, auto | 84,77 / 94,70 / 97,52% | 4.164 / 526 / 4.945 / 605 |
| 256K, 10.390 MiB | 84,77 / 94,70 / 97,52% | 3.258 / 5.535 / 93 / 1.354 |

Conteggi aggregati su 40 layer del chunk finale per frontiera. Ogni esperto completo è attribuito al livello più lento delle sue proiezioni mancanti. Il miss file non equivale a una lettura fisica misurata. Lo sweep con MTP e residenza Mamba GPU ha prefill 190,75 / 100,50 token/s nei due intervalli con quota automatica e 183,06 / 97,65 a quota 10.390 MiB. Il decode alla seconda frontiera misura 16,70 / 13,31 token/s. La prova non include tutte le combinazioni cold/warm e tool a 128K/256K. Dati grezzi, tier top-K e binario di qualifica in `sweeps`.

## Test operativo delle teste prefill +512 e +1024

Il branch `codex/qwen4-mtp-expert-prediction@2fc2bd1b93c369b64b1aa537f0b83c2c1f409bf4` contiene il trainer e il formato di esportazione `qwen4-ssd-l-prefill-v1`. Il branch di inferenza produce `DS4PF01` su route realmente eseguite da Qwen4. Sono state acquisite 1.664 righe contigue per documento a chunk 128, con la RTX 3090 e MTP disattivata. Il manifest conserva la provenienza e gli hash. Quattordici documenti distinti, divisi 7/3/4, danno 42/18/24 origini con 1.024 token futuri noti. Un documento da 66 token è stato escluso dal collector. Questa è una prova su un corpus ridotto, in gran parte documentazione tecnica. L'origine zero senza storia e quelle con prefisso osservato sono riportate separatamente. Le finestre dello stesso documento si sovrappongono e non sono campioni indipendenti.

La tabella Q8_0 `token_embd.weight` ha forma 248.320 × 2.048. Il loader mappa di sola lettura il GGUF e dequantizza le righe richieste. Sei lookup campionati coincidono esattamente con il riferimento scalare Q8_0. Una proiezione lineare apprendibile da 2.048 a 48 valori usa la media degli embedding di ciascuna finestra. Si verifica numericamente l'equivalenza fra media prima e dopo la proiezione lineare. La seconda prova aggiunge una normalizzazione RMS fissa dopo la media. L'encoder SSD-L e gli embedding restano congelati. I checkpoint contengono pesi delle teste, geometria e fingerprint del GGUF, dei metadati del tokenizer e della base SSD-L. Il test esistente verifica anche che il gradiente aggiorni la proiezione. [Semantica del Q8_0](https://github.com/ggml-org/ggml/blob/master/src/ggml-quants.c) · [Segnale dei token per il routing](https://arxiv.org/abs/2612.13265).

| Fascia | Coda SSD-L | Testa con sole route | Testa con embedding Qwen4 e RMS | Coda della +512 con embedding e RMS |
| --- | ---: | ---: | ---: | ---: |
| +65…90, testa +512 | 74,19% | 77,28% | 78,79% | — |
| +385…512, testa +512 | 70,67% | 73,48% | 74,31% | — |
| +513…640, testa +1024 | 69,47% | 72,27% | 73,40% | 73,01% |
| +641…768, testa +1024 | 68,81% | 71,63% | 72,97% | 72,08% |
| +769…1024, testa +1024 | 68,55% | 70,58% | 71,16% | 71,30% |

Recall@64 aggregata sulle attivazioni. Il report contiene anche Recall@32/64/90 per finestra e documento, oltre alla recall sui mancanti con VRAM simulata da 53 e 82 esperti per layer. A 53 slot, la Recall@32 sui mancanti nella fascia finale +769…1024 è circa 40,20% con la testa +1024 e supera il 34,91% della coda SSD-L. La testa +1024 perde in quella fascia contro la coda della +512 anche con lo stesso controllo sui mancanti. Il confronto RMS è esplorativo su questi stessi documenti. La configurazione è da confermare su dati separati, in particolare attese e prefill dopo tool. Il punteggio da solo non giustifica l'attivazione in inferenza.

Percorsi di riproduzione in `.test-tmp/m-followup-cps02zmm`. `prefill-documents/provenance.json` contiene documenti, trace hash e comandi di cattura. `prefill-heads-command.json` e `prefill-heads-rms-command.json` ricostruiscono gli esperimenti. Conservare i quattro checkpoint appresi e gli input di prefill, che sono piccoli e necessari per replicare. [Checklist M6 e M8](mamba-ssd-checklist.md#m6--mamba-ssd-per-il-prefill-con-i-token-del-prompt-già-noti).

### Deduplicazione dei pesi del verifier · verifica isolata e testo

`DS4_QWEN4_STAGE_DEDUP=1` riusa il puntatore temporaneo della prima occorrenza per tutte le righe della stessa chiamata. Le proiezioni gate/up e down usano le rispettive tabelle, con la durata garantita dall'evento del buffer. La build CUDA, i quattro contratti memoria e il test di più ammissioni passano. Il gate indipendente CLI Q8_0 passa. Le frontiere con e senza deduplicazione sono identiche bit per bit su prefill e dopo 64 token. In quella prova CLI il traffico H2D è identico, quindi la misura non dimostra un vantaggio prestazionale.

| Coppia testo HTTP, MTP + Mamba | Controllo, H2D decode/MTP | Deduplicazione, H2D decode/MTP | Token/s controllo, primo / follow-up | Token/s dedup, primo / follow-up |
| --- | ---: | ---: | ---: | ---: |
| 1 | 55,257 GB | 53,972 GB | 9,65 / 11,13 | 9,62 / 11,44 |
| 2, ordine invertito | 55,260 GB | 53,985 GB | 9,78 / 11,70 | 9,75 / 11,72 |

320 token confermati per braccio per coppia. Entrambi i controlli HTTP strict passano. Il beneficio di traffico è ripetibile nel testo (~2,3%), quello di latenza è piccolo e dipende dal turno. I contatori di hit cambiano unità nel candidato perché contano i lookup effettivamente effettuati, mentre l'output continua a includere tutte le attivazioni. Per confrontare i due bracci usare byte, token e latenza. [Risultati HTTP](../../../.test-tmp/m-followup-cps02zmm/dedup/text/report.json).

Le coppie edit a ordine alternato completano entrambe tutti i tool e verificano le scritture. La prima coppia misura 37,73→38,76 s freddo e 30,48→30,56 s caldo. La seconda misura 41,02→40,35 s freddo e 30,65→30,37 s caldo. Le sovrapposizioni di variabilità e la prova CLI senza riduzione di byte motivano il mantenimento del flag sperimentale. [Report edit](../../../.test-tmp/m-followup-cps02zmm/dedup/edit/report.json).

### Profilo isolato delle due teste sulla RTX 3090

| Configurazione | Predizione CUDA completa | Testa e aggregazione | Lookup e pooling CPU da GGUF a caldo |
| --- | ---: | ---: | ---: |
| Mamba SSD-L corrente, controllo del test +512 | 1,756 ms | — | — |
| Testa +512, Qwen4 congelato e RMS | 2,061 ms | 0,430 ms | 0,826 ms |
| Mamba SSD-L corrente, controllo del test +1024 | 1,761 ms | — | — |
| Testa +1024, Qwen4 congelato e RMS | 2,347 ms | 0,690 ms | 1,880 ms |

Origine 384 del primo documento di test, CUDA Graph a caldo, mediana di otto gruppi di 30 replay per modalità. Il tempo completo include encoder SSD-L e calcolo della testa, con ingressi già sul device. Il lookup/pooling è cronometrato separatamente sul GGUF. La proiezione pesa 393.216 byte per testa, a cui si aggiungono gli altri parametri e i buffer. Il costo osservato non include IPC, contropressione delle copie o contesa con Qwen4. Il costo CPU di leggere le righe per ogni finestra giustifica il test successivo con riuso degli embedding già preparati, se il vantaggio si conferma su documenti e tool separati. [Misura CUDA con hash dei checkpoint](../../../.test-tmp/m-followup-cps02zmm/cuda-heads/cuda-heads.json).

### Chiusura della serie

Sono stati consolidati 226.968.736 byte di binari temporanei identici per hash mantenendo validi tutti i percorsi dei comandi. I binari distinti, gli input prefill, i checkpoint, i risultati numerici e i log di riproduzione restano nel laboratorio. Manifest `followup-assets.sha256` e mappa `binary-deduplication.json`.

La sola frontiera tool ha mostrato una riduzione di latenza ampia nel task che ricalcolava il prefisso. Il rendimento delle nuove teste è stato misurato offline e il loro costo è stato misurato isolatamente sulla GPU. Rimangono aperti l'uso delle teste nello scheduler live, la convalida su append da tool con dati tenuti fuori e il confronto cold/warm completo dei task multistep su entrambe le quote a 128K e 256K. Per lo stesso motivo, la policy di trasferimento con tutti gli esperti, la deduplicazione e il controllo MTP adattivo restano configurazioni sperimentali.
