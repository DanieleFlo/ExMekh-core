# Qwen4-35B Q8_0 · Inferenza CUDA con MTP e previsione degli esperti Mamba-2 SSD-L

24 dicembre 2026 · Piano di lavoro su `codex/qwen4-mamba-ssd-inference` da `main@6f34a9257653c72442738d297c3fe343f7d28501`. Il piano descrive anche attività ancora da qualificare. I risultati sperimentali sulla RTX 3090 sono riportati nei registri di prova. [Misura preliminare riproducibile su CPU, da +1 a +512](../performance/qwen4-35b/mamba-ssd-orizzonti-20261224.md). [Registro dell’implementazione e delle prove](../performance/qwen4-35b/mamba-ssd-runtime-qualification.md). La [qualifica gerarchica](../performance/qwen4-35b/mamba-ssd-hierarchical-prefetch.md) copre i contesti 128K e 256K, i due budget VRAM, la previsione asincrona e la misura GPU del predittore. La [prova della residenza con Mamba su GPU](../performance/qwen4-35b/mamba-ssd-reuse.md) collega il worker CUDA al runtime e misura la politica di prossimo riuso su decode testuale, tool call e prefill.

## 1. Decisione da prendere

Vogliamo ridurre il tempo che intercorre fra l'inizio di un task reale e il suo completamento corretto. La prima priorità è il prefill di testo nuovo, compreso il primo turno a freddo e il rientro di output tool lunghi. Misurare separatamente il decode e la ripresa. Qwen e il suo router rimangono l'autorità. NextN propone token al verificatore. Mamba ordina gli esperti che potrebbero servire e può influenzare solo il trasferimento e la residenza dei pesi.

**Prima scelta da provare.** Conservare i chunk del target, riusare i vettori che NextN produce già, calcolare una classifica per strato e anticipare i soli miss che possono risparmiare tempo. Usare il segnale lontano per scegliere cosa tenere in RAM e quello vicino per decidere le copie in VRAM. Lasciare il trasferimento a richiesta quando il vantaggio stimato è nullo. Comparare questa scelta con una previsione diretta per finestre lunghe, se i dati mostrano spazio per migliorare.

| Braccio obbligatorio | Esecuzione | Cosa deve risultare dai contatori |
| --- | --- | --- |
| A · Qwen senza MTP | Target seriale Q8, profilo standard, Mamba spenta | 40 strati del trunk, zero draft, zero allocazioni Mamba e zero copie predittive |
| B · Qwen con MTP | Stesso target, NextN esplicito, verifier qualificato, Mamba spenta | Identità dei pesi draft, righe realmente eseguite, proposte e accettazioni per profondità, zero inferenze Mamba |
| C · Qwen con MTP e predizione | Configurazione B identica più `ssd-L` e politica di memoria | Stesse proposte e decisioni di B a condizioni deterministiche. Contare predizioni, candidati, trasferimenti e utilizzo reale, inclusi i casi di astensione |

Pubblicare sempre B/A per il costo netto del drafting, C/B per l'effetto incrementale della predizione e C/A per la decisione di prodotto. A/B/C usano lo stesso binario, lo stesso limite complessivo di risorse e lo stesso lavoro. L'effetto dei pesi e del workspace sulle capacità fa parte del costo. Affiancare un confronto a capacità utile pareggiata per separare la qualità della politica dalla pressione di memoria.

Controlli diagnostici, da eseguire sui medesimi input senza sostituire i tre bracci principali.

- **A/A e B/B** quantificano rumore e ripetibilità. **C con sola acquisizione** acquisisce gli ingressi, **C in ombra** esegue anche la rete senza emettere I/O. Separano il costo dei due passaggi dal beneficio delle copie.
- **B + classico** usa `mix-64-2.0` con identico scheduler. **B + Mamba a MTP mascherato** isola l'informazione del drafter. **A + Mamba a MTP mascherato** misura la stessa rete con soli routing e prior, senza caricare NextN. Includere il solo prior e la storia dell'ultimo chunk. Le maschere sono quelle della rete addestrata.
- **C solo prefill**, **C solo decode** e **C entrambe le fasi** permettono di scoprire un prefill veloce che lasci una cache peggiore al decode. Se C richiede passi NextN extra, aggiungere B con lo stesso lavoro di acquisizione scartato e addebitare comunque l'intero costo a C/B.

## 2. Vincoli verificati e conseguenze

Il primo vincolo è la disponibilità effettiva del draft nel percorso CUDA.

1. Il [loader in ds4.c](../../ds4.c) rifiuta `mtp_path`, `mtp_auto` e `glm_mtp` sul 35B. Nel [benchmark nativo](../../ds4_bench.c) il ramo `qwen_support` seleziona Qwen3.8. [Il benchmark HTTP](../../tools/bench_qwen4_http.py) gestisce coppie. B e C richiedono un percorso sperimentale esplicito e contatori che dimostrino l'attivazione. Un flag ignorato invalida il campione.
2. Il [replay Q8 del verifier](../diagnostics/qwen4-35b-q8-verifier-20261210.md) ha confrontato esattamente 26 righe e 20 stati autorevoli su due prefissi. I test diretti con draft embedded riportavano in prosa 25,45 / 18,00 / 15,19 token confermati/s per zero, una e due proposte, un campione per braccio. Anche l'edit con 91,1% di prime accettazioni perdeva velocità. Il [registro CUDA T06–T07](../performance/qwen4-35b/checkpoint-cuda-20261210.md) segnala differenze di logit dopo finestre consecutive nel lookup. Servono verifiche su sequenze di cicli, oltre al singolo rewind.
3. Il collector MTP4 usa il genitore reale x[t+1] sul residuo del trunk a t e poi fino a tre passi ricorsivi sulle proprie proposte. Il vettore `g->mixed` ha 2.048 componenti dopo `nextn_hc_head_norm` e prima della testa sul vocabolario. La profondità di raccolta, le 1–2 proposte del verifier e l'orizzonte futuro di Mamba sono tre quantità indipendenti.
4. La rete corretta è **Mamba-2 SSD-L**, `arch=ssd`, 12.417.129 parametri, epoca 48/50, `shape=[512,64,4,8]`, `block=8`, `weighted=false`. Il modello usa quattro blocchi SSD causali densi, stato 32 e conv depthwise di ampiezza 4, poi un decoder GRU che avanza ogni otto orizzonti con l'embedding atteso dei propri output. Il porting deve riprodurre questo calcolo. Una nuova scansione ricorrente o una memoria persistente illimitata richiedono verifica autonoma.
5. Il [rapporto sulla validazione](../performance/qwen4-35b/mamba-ssd-orizzonti-20261224.md) identifica laboratorio, file fuori Git, SHA-256 e script. Una lista unica da +81…120 conserva il 63,36% degli eventi a +121…192 e il 57,68% a +385…512 con K=32, storia di 20 token. In media sono necessari 112,39 esperti distinti per strato nei primi 120 token e 165,30 nei primi 512. La copertura dei distinti a 512 con cache vuota è 19,22%. Questa prova su risposte teacher-forced motiva sia il test oltre 120 sia la misura separata dei miss reali.
6. Il [profilo CUDA](../../config/qwen4-35b-cuda-standard.env) usa chunk 2048, `stable`, ring e gerarchia di memoria. Le modifiche non committate nel checkout principale sono fuori dalla baseline. Il rapporto locale `docs/performance/qwen4-35b/cuda-prefill-decode-20261212.md`, SHA-256 `3bc4433c5672e3108bbc6be37cf83ee63951758ab27e49999144c774d368eea2`, T03.4, riporta 2,196 GB inutilizzati su 5,348 GB anticipati e prefill da 199,88/204,10 a 159,98/165,51 token/s forzando i primi gruppi. Sono dati di un altro assetto. Evitare di cambiare insieme raggruppamento e politica di anticipo. Se il lavoro confluisce in main, rifare A/A e A/B/C sulla nuova base.

## 3. Fase 0 · Congelare riferimenti e strumenti

### Riferimenti da riaprire prima di intervenire

Verificare per primo il draft Qwen e la sua identità. Il [manifest GGUF](../diagnostics/qwen4-35b-q8-manifest.json) fissa Unsloth `9bf175881f7277a5721b020e78d42b0983b07cb1` e i due shard usati anche dal laboratorio. Cominciare con l'embedded del corpus. Inventariare separatamente i 31 tensori MTP di [Qwen al 7 dicembre](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d), revisione `c93e56b88723044caa5fb44d752795e41f7a0cc8` successiva e [sidecar Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/MTP). L'audit locale T06 ha trovato corrispondenze parziali fra embedded e pesi aggiornati. Dimostrare identità o differenza su tutti i tensori dopo conversione, layout HC, scale, norme, proiezioni, head, embedding e vocabolario. Se equivalenti, confrontare solo formato e residenza. Se diversi, ripetere B e C per ciascun drafter e ricontrollare la distribuzione degli hidden.

| Sorgente e revisione dei riferimenti locali | Cosa trasferire e cosa verificare |
| --- | --- |
| [Transformers a190db5](https://github.com/huggingface/transformers/blob/a190db5d34ade1d6c52fbd6dbfa975f5e461b67e/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py), `Qwen4MoeTextTopKRouter`, GDN, PLE e attention | Softmax in float, top-k, eventuale rinormalizzazione e cast. Rispettare stati e maschere causali. Il loader ignora `mtp.*`, quindi usare un oracle distinto per NextN. |
| [llama.cpp bca9165](https://github.com/ggml-org/llama.cpp/blob/bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec/src/models/qwen4exp.cpp), `graph_mtp`, `conversion/qwen4exp.py`, `src/llama-memory-hybrid.cpp` | Controllare embedding e residuo HC, ordine della concatenazione, stato ibrido e allineamento KV/indexer. La fixture Q8 è target-only. Rivedere operatori ggml CUDA e capability per le forme effettive prima di un porting. |
| [Strata 3f72fa2](https://github.com/Niko1221/Strata/tree/3f72fa282604d2405e00a73c928c5076bc0c0df0), `engine/src/core/{mtp,verify,expert_cache}.cpp`, `engine/src/prefill/prefill.cpp`, `engine/include/strata/prefill/routed_stream.hpp` | Separare commit delle righe, eventi copy/compute e budget. Controllare anche `engine/src/q4lite/q4_mtp.cu` a `7db50583baa0cb355bcb156cd51651260c771546`. Pack Q4 e risultati su altra GPU richiedono misure Q8 locali. |
| [antirez/ds4 68112aa](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/ds4.c), `ds4_session_qwen4_spec_cycle`, `qwen4_graph_state_swap{,2}` | Ripetere l'isolamento delle frontiere. Le [varianti Q4_K e BF16](https://github.com/antirez/ds4/blob/main/docs/QWEN4_35B.md) hanno costi diversi dal Q8 locale. |

Per ogni scostamento o regressione successiva riaprire sorgenti, wrapper, test e ricerche CUDA/Metal pertinenti. Prima di cambiare kernel o dispatch scrivere nel rapporto della fase SHA completi, percorsi, prima differenza su input identici, copertura, ipotesi incompatibili, alternative e scelta. Ripetere test isolato e gate indipendente a modello intero senza allargare le tolleranze. Aggiornare la ricognizione settimanale Qwen4 a partire da MTP, incluse release e prove aperte.

### Baseline eseguibile oggi

Usare un worktree pulito, `MODEL` assoluto al primo shard Q8 accanto al secondo e spazio già verificato sia in Linux sia sul volume Windows del VHDX. Esempio per Ampere, adattare la build al dispositivo rilevato.

```bash
set -euo pipefail
test -r "$MODEL"
mkdir -p .test-tmp/qwen4-mamba
run=$(mktemp -d .test-tmp/qwen4-mamba/P0.XXXXXX)
git rev-parse HEAD > "$run/revision"
git status --short > "$run/status"
make CUDA_ARCH=sm_86 ds4 ds4-bench ds4-server tests/test_qwen4_cuda tests/test_qwen4_prefill tests/test_qwen4_verify_replay
set -a
source config/qwen4-35b-cuda-standard.env
set +a
export DS4_QWEN4_ENGRAM_MODE=pread
sha256sum ds4 ds4-server ds4-bench config/qwen4-35b-cuda-standard.env > "$run/build.sha256"
python3 tests/test_qwen4_35b_live.py --ds4 ./ds4 --model "$MODEL" --sparse
./tests/test_qwen4_prefill --target-only "$MODEL" speed-bench/promessi_sposi.txt 4096
DS4_TEST_QWEN4_MTP=1 ./tests/test_qwen4_cuda
```

Prima del timing verificare i digest degli shard contro il manifest e ripristinare lo stato di cache previsto. Eseguire il replay `tests/test_qwen4_verify_replay MODEL IDS PREFIX_TOKENS OUTPUT_DIR` con ID decimali da `qsa-over-budget`, directory vuota per posizione, prefissi 128 e 2049. Il test attuale usa contesto 4096, chunk 256 e cinque ID successivi. Estenderlo prima della prova a contesto lungo.

Congelare GPU, driver, runtime, clock, potenza, carico concorrente, link PCIe negoziato, memoria libera/totale, allocata e usata, profilo, chunk effettivi, sampler, seed, prompt tokenizzati, sequenza di richieste, versione frontend, budget di uscita, capture e hash binari. A/A deve ripetere ID, stop e stato. Misurare separatamente costo della strumentazione e tempi normali. **Uscita P0** con pacchetto riproducibile, rumore stimato e profilo per fase che mostri le attese SSD, H2D e GPU realmente esposte.

## 4. Fase 1 · Rendere affidabile B prima di usare le sue feature

Il verifier deve preservare lo stato dopo sequenze di accettazioni e rifiuti.

1. Aggiungere una modalità sperimentale esplicita a `ds4.h`, `ds4.c`, CLI, `ds4_bench.c` e server diagnostico. Proporre `target | mtp | mtp-mamba` con identità draft e politica obbligatorie nel manifest. Lasciare intatti selezione automatica, catalogo gestito e Flash. Controllare backend, modello, layout e dispositivi all'apertura. In qualifica segnalare un errore se il braccio richiesto degrada silenziosamente.
2. Ricostruire il contratto della cache NextN al prefill e dopo restore. Nel ciclo di sync in `ds4.c` il trunk completa `qwen4_graph_forward_prefill_tokens` e invalida il draft. Dimostrare riga per riga quali posizioni di `mtp_pos` sono inizializzate. Allineare la storia sui genitori già disponibili prima del riuso dei residui del chunk. Non saltare righe KV per campionare meno feature. Se si confrontano inizializzazione completa, differita o parziale, assegnare un B distinto a ciascuna e misurare anche il costo di recupero.
3. In `ds4_session_qwen4_spec_cycle_inner` partire da greedy, vocabolario intero, una proposta, poi due. Provare nessuna proposta, prima rifiutata, prima accettata e seconda respinta, tutte accettate. Iniettare candidati controllati lasciando decidere il target. Verificare P+1/P+2/P+3, due token di continuazione, molti cicli consecutivi, EOS, stop a metà blocco, limite residuo 1/2, cambio di genitore, frontiere KV e sparse, cancellazione e successiva ripresa. Vietare force-accept.
4. Confrontare prima del rewind e dopo ogni commit token, logit completi, GDN, history convoluzionale e PLE, K/V validi, indexer QSA, posizione, snapshot e stato del sampler. Confrontare fra B e C anche NextN, proposte pendenti e RNG. Separare il trailer di residenza `QEC1` dai byte autorevoli. A parità di percorso e partizione richiedere identità bit a bit. Per forme diverse rispettare i gate congelati del [verifier](../diagnostics/qwen4-35b-q8-verifier-20261210.md) e dell'[oracle GDN](../diagnostics/qwen4-35b-gdn.md), senza trasferire soglie isolate al modello intero.
5. Poi qualificare sampling, filtri, vincoli JSON/tool, cambi di modalità e rewind a inizio blocco. Con RNG controllato verificare decisioni, consumo e rollback contro riferimento seriale o implementazione indipendente del sampler previsto. Dove il consumo di casualità differisce provare la legge di campionamento con distribuzioni note e test statistico prefissato. Mantenere B/C identici a pari algoritmo e seed. Includere restart, resume ed eventuale batching in prove proprie.
6. Misurare B/A nella stessa matrice di prompt. Separare costo di warm-up, proiezione, draft, verifica, replay e token accettati. L'eventuale sidecar richiede mappa separata, lifetime, budget, confronto dei vettori su medesimi input, restore e riconoscimento del digest. Evitare di cambiare drafter fra B e C.

**Uscita P1** con matrice capacità × profondità × sampling. B corretto ma lento resta un controllo valido. B numericamente difforme blocca C live per quella modalità. Proseguono l'analisi offline e le prove a solo routing. Ripetere il gate CLI indipendente in A e aggiungere B/C alla stessa fixture in percorsi espliciti, dato che `test_qwen4_35b_live.py` oggi forza `--no-mtp`.

## 5. Fase 2 · Portare Mamba SSD in modalità osservativa

### Artefatto e contratto causale

Congelare una copia versionata dei soli sorgenti e metadati indispensabili da `mtp_training` e `ds4_qwen4_bulk.inc`. Recuperare `final/ssd-L/best.pt` con SHA-256 `0151a7e51b67a2dcbb2dbc7694a4a653bf4ae90f0b7c8ac5eba3487fc793a542`. Esportare con loader ristretto offline in tensori nominali, schema, dimensioni, dtype, endian, prior, versione del preprocessing e hash del trunk e di NextN. Rifiutare varianti con attenzione o pesi incompatibili. Caricare il pacchetto nativo solo su domanda. Nessun interprete Python sul percorso di servizio.

- In `qwen4_graph_router` e nei percorsi fusi acquisire i veri 8 ID di 256 per ciascuno dei 40 strati del trunk, compresi T=1, batch e coda. Validare layout layer-major → token-major. Escludere il blocco 40 NextN, gli esperti condivisi e le righe speculative scartate. Un accumulatore per riga deve attestare 40 strati completi prima della pubblicazione.
- In `qwen4_graph_mtp_steps_inner` e `qwen4_graph_mtp_chain_step_inner` catturare `g->mixed` prima che il buffer venga sovrascritto. Oggi T è 1…3 e il mixer finale con `want_logits` legge l'ultima riga. I passaggi di solo aggiornamento KV non producono automaticamente tutte le feature. Provare una proiezione solo sulle righe osservate. Per il riferimento replicare i vettori FP16 del collector, profondità e EOS. Misurare distintamente raccolta densa, riuso del calcolo già eseguito e ricorsione extra.
- A origine t, la storia di routing include t e fino a 200 posizioni precedenti. Il segnale MTP include il ciclo corrente e fino a 50 precedenti. Applicare `rm` e `mm` per posizione reale, con t mascherato se manca il genitore. Mantenere i buchi, senza duplicare feature o compattare il tempo. Saltare il pooling di cicli assenti evitando softmax con soli meno infinito. Un ciclo valido contiene da uno a quattro vettori. La proposta di un ramo respinto non diventa storia del ramo accettato.
- Riprodurre `Slab.inputs`, `frequency` e `Forecaster.encode/predict/decode`. Usare somme non pesate sugli otto ID, conteggi, ultima occorrenza, prior di training, proiezioni condivise, segnali delle maschere, 25 medie su 8 posizioni più il presente. Scorrendo di un token cambiano le frontiere delle medie. Prima ricalcolare i 26 elementi, poi valutare somme mobili con parità. Riprodurre la GRU e i passaggi intermedi anche se si richiede solo +120.
- Prevedere solo dopo la disponibilità reale dei dati. Marcare i suggerimenti per sessione, revisione del prefisso, generazione, posizione assoluta e identità dei pesi. Conservare storia confermata e coda provvisoria separate. Al rollback invalidare la coda, attendere gli eventi prima di riusare i buffer e ignorare completamenti obsoleti. Su edit, compaction, cambio modello o restore con storia incompleta ripartire con maschere vuote. Primo formato di checkpoint senza stato Mamba obbligatorio. Un eventuale trailer versionato e facoltativo deve superare restore su budget diverso e lettura dei vecchi checkpoint.

### Prove del porting

Costruire fixture con ingestione del collector e output PyTorch CPU FP32. Confrontare maschere, conteggi, ultimi ID, patch, output dei quattro blocchi, stato GRU, logit e liste con spareggio per ID crescente. Coprire lunghezze 0/1/5/20/50/51/200/201, profondità 1…4, orizzonti 1/8/9/119/120, buchi, EOS, rifiuto e reset. Mutare il futuro dopo il genitore noto e pretendere predizioni invariate. Verificare isolamento fra sessioni e replay dei confini di chunk. Fissare prima del porting le tolleranze interne del predittore e misurare instabilità sui pareggi, separatamente dalla bit-identità obbligatoria di Qwen B/C.

Misurare latenza batch 1, aggiornamenti al secondo, memoria, contesa GPU e costo di sincronizzazione. Confrontare CPU e CUDA, FP32 prima della precisione ridotta. Tenere le feature sul dispositivo quando possibile, evitare readback per strato e riportare solo candidati compatti. I 120 × 40 × 256 logit FP32 occupano 4.915.200 byte per origine. Ridurre per fascia in streaming e confrontare con l'output completo. **Uscita P2** con parità del porting, assenza di modifiche al target e costo marginale misurato in ombra.

## 6. Fase 3 · Scegliere l'algoritmo sul prefill reale

### Separare il tempo disponibile dall'orizzonte

Il trunk elabora un chunk per strati. Quando sono pronti tutti i routing e gli hidden a fine chunk, gli esperti di quel chunk sono già stati usati. Un orizzonte di 512 token non garantisce il tempo di 512 passi seriali. Per tutte le posizioni trattate insieme la scadenza dipende dal gruppo MoE che le consumerà. Registrare `feature_ready → scores_ready → enqueue → ready → first_use → last_use`. Nel replay scartare qualsiasi credito anteriore a `scores_ready`.

| Situazione | Esperimento | Controllo necessario |
| --- | --- | --- |
| Primo prefill senza storia | Partire da A/B e prior di training, oppure da nessuna copia speculativa. Provare un prefisso iniziale di 32/64/120/256 token che produca una prima origine reale, poi ritornare ai chunk grandi. | Eseguire A e B anche con la medesima partizione. Confrontare C con A standard, includendo il costo dei gruppi ripetuti e del warm-up. Qualificare ogni cambio di forma. |
| Prefill a più chunk | Prima scelta a frontiere target invariate. Da t a fine chunk ordinare i miss del successivo, sovrapporre copie al lavoro disponibile per strato. Confrontare con ultimo chunk e controllo senza hint. | Con chunk 2048, +512 copre solo un quarto delle posizioni. Misurare quanto la lista ordina bene anche l'unione realmente richiesta dal chunk intero. |
| Rientro tool o prefisso riusato | Predire dal prefisso confermato prima dell'append, anche durante l'attesa tool se il servizio è libero. Ridurre la fiducia su cambio di dominio. | Misurare separatamente il tempo con e senza anticipo durante il tool, includere richieste annullate e concorrenza. |
| Decode e verifica | Ricalcolare dopo commit, pesare i rami futuri per probabilità di accettazione, misurare per posizione del verifier. | Nessun aggiornamento dello storico su ID solo proposti. Separare prefetch di target, draft e pagine KV. |

Per un prompt breve interamente nel primo chunk e senza prefisso utile la previsione sullo stesso blocco è impossibile con gli ingressi attuali. Segnalare questa classe anche se la politica si astiene. Valutare una pipeline con gruppi di strati o microbatch sfalsati solo se il profilo mostra spazio residuo. Preservare causalità GDN, KV, QSA e PLE, ordine delle riduzioni e frontiere di annullamento. Un cambio dell'ordine di calcolo richiede un esperimento separato.

### Strategie da mettere in competizione

| Ordine | Candidato | Perché provarlo e quando scartarlo |
| --- | --- | --- |
| 0 | `stable` a richiesta, prior, ultimo chunk, `mix-64-2.0`, top-K naïve | Stabiliscono il valore aggiunto della rete rispetto a euristiche economiche. Usare lo stesso filtro di cache. In replay aggiungere un oracle con domanda futura reale e identici vincoli fisici per stimare il margine residuo. |
| 1 | Classifica Mamba per finestra e scadenza | Dal decoder stimare presenza e riuso nel prossimo gruppo. Eliminare duplicati e residenti, anticipare per primo chi rischia uno stallo evitabile. Candidato iniziale per i chunk successivi e gli append. |
| 2 | Due livelli di anticipo, con aggiornamento a ogni frontiera | Distante verso RAM, prossimo verso VRAM. Preferire trattenere una copia già disponibile a trasferirla due volte. Limitare la profondità dai tempi osservati, cancellare richieste decadute. |
| 3 | Previsione della prossima domanda e costo della vittima | Usare tempo al primo utilizzo e probabilità di riuso per proteggere slot caldi rispetto a `stable`. In replay confrontare anche eviction a uso più lontano con futuro noto, valida come riferimento per slot uguali. |
| 4 | Testa SSD per finestre lunghe | Se la classifica congelata perde capacità sui miss e l'oracle conserva margine, addestrare solo l'estensione del predittore e confrontarla a pari budget con 1–3. |

La separazione prefill/decode e i due stream derivano da [DuoServe-MoE v2](https://arxiv.org/abs/2509.07379v2). [SP-MoE v3](https://arxiv.org/abs/2510.10302v3) motiva il limite di anticipo per strato e la misura durante verifica. Qui il blocco NextN è unico e non ha una corrispondenza uno-a-uno con i 40 router target. [SpecPrefetch v2](https://arxiv.org/abs/2607.24787v2) separa il trasferimento dalla decisione del router. [MoE-Infinity v3](https://arxiv.org/abs/2401.14361v3) motiva il controllo con storia di attivazione, [ProMoE v3](https://arxiv.org/abs/2410.22134v3) la raccolta anticipata di segnali intermedi. [Layered Prefill v2](https://arxiv.org/abs/2510.08055v2) suggerisce di contare le riletture causate dalla frammentazione. Modelli, memoria, sistemi di serving e hardware cambiano. Nessun fattore di accelerazione pubblicato viene assunto per Qwen4 Q8.

### Dalla classifica alle copie

Calibrare su dati di sviluppo distinti per prefill, decode, strato, distanza e storia. La softmax su 256 classi descrive una distribuzione di massa. Il router sceglie otto ID correlati. Stimare empiricamente `p_use`, probabilità di almeno un utilizzo per finestra, da rango, massa massima/media, frequenza, recenza, ampiezza e tipo di append. Verificare Brier score e diagrammi di affidabilità. Distinguere il numero atteso di usi dalla probabilità di almeno un miss. Evitare la somma ingenua di probabilità su token correlati.

Per ogni candidato e tratta, stimare il beneficio in microsecondi sul percorso critico. Il tempo utile è il ritardo evitabile rispetto a servire la domanda ordinaria, limitato dalla sovrapposizione realizzabile dopo l'attesa in coda.

```text
beneficio = p_use × P(miss | uso) × attesa_evitabile
            − costo_di_contesa − costo_atteso_della_vittima − costo_di_gestione
slack = prima_scadenza − ora − coda_stimata − tempo_di_trasferimento
```

Sottrarre il costo fisso della previsione una volta per piano. Prenotare prima la banda della domanda confermata. Fra le azioni positive selezionare quelle fattibili per scadenza e beneficio per byte sul collegamento limitante. Per slack negativo consentire solo lavoro parziale riutilizzabile con beneficio residuo. Rieseguire la selezione a ogni nuovo gruppo e confrontare con ordinamento solo per probabilità e solo per scadenza. Su piccole tracce confrontare con un'ottimizzazione esatta a vincoli di byte e tempi per misurare quanto si perde con la scelta greedy.

Nel simulatore riprodurre le code SSD, H2D e compute, azioni già in volo, pagine disponibili, aggiornamenti della cache, eviction e interferenze KV/PLE. Confrontare miss, byte e attese del replay con A/B effettivi su tracce escluse dalla calibrazione. Un replay che non riproduce il caso di controllo serve solo a descrivere la copertura. **Uscita P3** con graduatoria dei candidati, margine rispetto all'oracle e previsione del punto di pareggio per fase.

## 7. Fase 4 · Cercare il punto di massima efficienza oltre 120 token

Separare quattro variabili nel registro. **H** è l'orizzonte appreso della rete, **W** la durata per cui usiamo una classifica, **S** la distanza fra origini aggiornate realmente disponibili e **T** il chunk del trunk. Registrare inoltre la profondità delle feature e il numero di proposte verificate. S inferiore a T è possibile solo dove la timeline lo dimostra. Escludere configurazioni che leggono il futuro o addebitano due volte la stessa sovrapposizione.

1. **Checkpoint immutato.** `h`, `strength`, `gain`, `recent` hanno 120 entrate. Provare query valide fino a H=8/16/32/64/96/120. Per W=120/160/192/256/384/512/768/1024/2048 confrontare l'ultima classifica, la media +81…120, una miscela che decade verso il prior e una ricalcolata alla prossima origine confermata. Tenere separati H, W e l'intervallo osservato sul campo. Vietare indici fuori limite e route future. Una previsione aggiornata dopo 120 token non è una previsione diretta a +240.
2. **Orizzonti realmente appresi oltre +120.** Inventariare prima gli esempi validi a ogni h. DS4BULK1 ha al massimo 1.064 righe per risposta e coda garantita di 40. Oltre le finestre disponibili raccogliere nuove tracce di prompt, tool ed edit lunghi, con almeno W righe di coda se si vogliono tutte le origini valide. Separare per conversazione, progetto e template prima di generare finestre. Mascherare fine sequenza, padding e orizzonti mancanti. Pubblicare risultati sia sulla coorte comune sia su tutte le origini valide.
3. **Due estensioni comparabili.** Prima congelare encoder SSD-L e decoder fino a 120, apprendere teste per le fasce 121–160, 161–192, 193–256, 257–384, 385–512, poi 513–768, 769–1024 e 1025–2048 se supportate. Obiettivi per coppia strato/esperto con BCE di presenza, livello di riuso e distribuzione discreta del primo utilizzo con censura. Confrontare con estensione delle tabelle e GRU a passi di 8, preservando gli indici originali e addestrando i nuovi parametri sulle route vere. Pesare costo e qualità per distanza. Qwen e NextN rimangono congelati. Un eventuale fine-tuning di Mamba usa un altro identificatore e deve ripassare le prove a corto raggio.
4. **Ricerca progressiva.** Replay per eliminare i casi dominati, quindi prove brevi su GPU, infine task completi su dati nuovi. Iniziare a T=2048 e frontiere invariate, con K=8/16/32/64/90 per le metriche e budget di trasferimento indipendente. Confrontare quote speculative 0, ¼, ½ e 1 del margine ammissibile dinamico, profondità MTP in ingresso 0/1/2/4 e aggiornamenti a ogni frontiera o ogni 2/4 frontiere. Provare T=128/256/512/1024/2048 e 4096 se ammesso solo dopo i gate di forma. Misurare i vicini del miglior intervallo con passi più piccoli. Se il migliore resta sul bordo, estendere la griglia quando dati e macchina lo consentono.
5. **Scelta.** Ordinare per tempo di prefill dei token nuovi e tempo al primo contenuto utile a correttezza, risorse e code di latenza ammissibili. Verificare che il tempo totale dei task migliori. Se l'ottimo cambia con la fase, usare una tabella piccola per lunghezza nuova, pressione di memoria, banda osservata e storia, con isteresi e possibilità di astensione. Validarla contro la migliore politica fissa e congelarla prima della conferma. Registrare anche i guadagni piccoli e ripetere i confronti incerti.

## 8. Fase 5 · Integrare lo scheduler e proteggere la memoria

| Punto del runtime | Modifica prevista | Prova di accettazione |
| --- | --- | --- |
| [Ring di prefill](../../ds4_qwen4_ring.cuh), `ds4_gpu_qwen4_moe_prefill_ahead` e `ds4_gpu_qwen4_moe_prefill_ring_tensor` | L'anticipo esistente usa i primi due gruppi per ID e `ring_last_routes`. Introdurre una lista compatta di miss con slot temporanei e tabella di puntatori. Conservare il raggruppamento ordinario basato sui miss, ordine logico, riduzione e dipendenze `expert_group_consumed`. | Predizione vuota, perfetta, errata, scaduta, stesso ID ripetuto e gruppo incompleto. Logit identici. Contare gruppi, riuso, copie doppie e attese di `ring_ahead_clear`. |
| [Trasferimenti CUDA](../../ds4_qwen4_cuda.cuh), `decode_async_prefetch_misses`, `stage_experts_tiered`, `expert_transfer` e [staging](../../ds4_qwen4_transfer.cuh) | Coordinare SSD→RAM e RAM→GPU. Deduplicare per modello, mappa, offset, proiezione e generazione. Promuovere a domanda un hint già in volo. Riunire letture contigue solo con scadenze compatibili. | Mai consumare slot parziali o riciclati. Un miss segue sempre il percorso originale. Esercitare errori I/O, ritardi, cache pageable e pinned, graph capture e batch. |
| [Residenza](../../ds4_qwen4_residency.cuh), `stable_prepare`, `stable_observe`, `ds4_gpu_qwen4_prefill_finish` | Tenere separati consigli e frequenze osservate. Nessun aggiornamento di popolarità su un semplice hint. Prima staging senza espulsioni, poi ammissione condizionata al beneficio sul riuso. | Verificare l'effetto sul primo decode e sul task successivo. Confrontare politica identica con soli hint disattivati. |
| [Planner](../../ds4_qwen4_plan.h), [reclaim](../../ds4_qwen4_reclaim_plan.h), [lifecycle](../../ds4_lifecycle.inc) e suite | Contabilizzare pesi, storia, scratch, trasferimenti in volo, KV, PLE e margine per la domanda. Rilasciare prima gli hint sacrificabili e poi ridurre il piano. | Pressione concorrente, park/resume, vision su richiesta, cambio modello, memoria completamente residente, VRAM limitata e RAM limitata. A profilo spento nessun costo fisso aggiuntivo. |

Applicare l'[orchestrazione adattiva](../architecture/adaptive-memory-orchestration.md). Calcolare budget e gruppi dai byte reali e dalla memoria libera/totale all'inizio e alle frontiere. Confrontare richiesta e dimensione fisica per slot, inclusi gate/up/down parzialmente residenti. Il valore storico di 3.342.336 byte per esperto Q8 serve ai conti di controllo. Usare prima il percorso residente, poi tiling e streaming, infine parking. Conservare reclaim con `stable` e demotion asincrona VRAM→RAM per gli slot caldi prima del rilascio, se la RAM lo consente. Tenere il predittore per il batch logico e liberarlo quando serve spazio. Rispettare `ds4_lifecycle_caps.h`, switch esaustivo e simmetria di `suite_prepare_chat` e `suite_collect_victims`.

Dopo modifiche a planner, configurazione, lifecycle, vision o memoria suite eseguire i contratti CPU separatamente dalle prove hardware.

```bash
make test-memory-policy-contracts test-memory-policy-matrix test-qwen4-reclaim-plan test-qwen-image-cache-budget
```

Provare priorità della domanda con banda satura, errore di lettura, hint proveniente da sessione chiusa, OOM del predittore, ID fuori intervallo e cancellazione durante H2D. In modalità sperimentale segnalare ogni fallback e invalidare il campione se il braccio è cambiato. Nel servizio disattivare la predizione e tornare al percorso qualificato dopo il drenaggio degli eventi. **Uscita P5** con test di fault, parità B/C, profili aggiornati e contabilità dei byte su hardware.

## 9. Fase 6 · Task reali multi-step e cold start

### Due modalità di esecuzione obbligatorie

**Live.** Avviare server e agente reali, strumenti reali sul workspace isolato e output libero. Ogni esecuzione parte da una copia vergine della stessa fixture. L'agente decide le chiamate. Il runner esterno conserva test e fatti attesi in sola lettura, valida ricevute, modifiche e stato finale. Ripristinare gli input a ogni braccio. Stesso prompt di sistema, modello API `qwen4-35b-a3b`, strumenti, temperatura, budget, criteri di stop e limiti. Nessun mock per rivendicare un risultato live.

**Replay abbinato.** Congelare anche i transcript e gli ID per isolare il costo di inferenza a parità di lavoro. Riutilizzare [bench_qwen4_http.py](../../tools/bench_qwen4_http.py) con `--replay-file`, restart, `min_cached_tokens` e `--strict` per i confronti deterministici. Estendere il runner a terne bilanciate conservando la modalità a coppie. Per il teacher forcing usare il replay di stato dedicato, dato che `ds4-bench` rifiuta la combinazione con MTP. Non accreditare al replay successo degli strumenti o throughput di accettazione libera.

### Matrice live minima

Riutilizzare [test_live_e2e.py](../../agent/tests/test_live_e2e.py), [verifiche sui file](../../agent/tests/live_file_support.py), [audit](../../agent/tests/server_audit.py) e [conftest](../../agent/tests/conftest.py) con `--run-live`. Allineare gli ID alla bozza locale `docs/roadmaps/live-task-harness.md`, SHA-256 `0d5767d1c3e19db301ab7f2d1418ba59d08fe9fca48e89ec7f9f03e7e9d8cad3`. La bozza è fuori dalla base Git. La matrice seguente è autonoma.

| Task | Passaggi richiesti nel mondo reale | Esito verificabile e fase sotto carico |
| --- | --- | --- |
| LT-01 · Manutenzione software | Analizzare un progetto Python difettoso, riprodurre il guasto, correggerlo, eseguire i test, applicare una seconda modifica richiesta e rieseguire. | Test esterni verdi, dati protetti invariati, diff consentito, output e ricevute coerenti. Misurare prefill del repo, edit e rientro dei log. |
| LT-02 · Indagine su più fonti | Incrociare documenti e CSV discordanti, usare gli strumenti per riconciliare cifre, correggere un errore recuperabile e produrre un rapporto. | Totali calcolati indipendentemente, riferimenti verificati e nessuna azione duplicata. Misurare cambi di dominio, output tool brevi e lunghi. |
| LT-03 · Sessione lunga | Acquisire vincoli univoci, leggere materiale sufficiente a provocare compaction, salvare, riavviare, recuperare un dato e cambiare requisito. | Compaction e hit di prefisso dimostrati, dati preservati, contesto realmente popolato. Misurare prefill nuovo, restore e tempo al primo argomento tool dopo ripresa. |
| LT-04 · Interruzione e recupero | Interrompere durante un append esteso e, in una variante, a metà verifica. Correggere una richiesta precedente e completare da checkpoint. | Nessun residuo del ramo scartato, effetti eseguiti una sola volta, cronologia coerente e risultato corretto dopo riavvio. |
| LT-05 · Pressione di memoria | Leggere un documento con tabella e immagine, estrarre dati, rilasciare il projector, continuare con calcolo e correzione testuale. | Confronto con valori noti, prova di caricamento e rilascio a domanda, recupero degli esperti e assenza di contaminazione. Riportare a parte le modalità vision non qualificate. |

Preparare più fixture per famiglia, con append di 32/120/256/512 token, ai bordi 2047/2048/2049 e oltre 4096, 8K e 32K token effettivi. Separare i casi di stress a contesto maggiore dove il planner lo permette. Misurare la lunghezza tokenizzata reale, i token riusati e i nuovi. Un passaggio essenziale non esercitato è copertura mancante. Registrare anche fallimenti, retry, timeout, stop anticipati, errori tool e task successivi a un cambio di dominio.

### Quattro dimensioni del freddo

| Dimensione | Stati da abbinare | Misura che li distingue |
| --- | --- | --- |
| Processo e caricamento | Processo nuovo, processo caldo con nuova sessione, riavvio da checkpoint | Da avvio a server pronto, prima mappa e prima inferenza Mamba, compilazione/capture, memoria di picco, da avvio a primo contenuto utile |
| Pagine e cache esperti | Shard freddi verificati, page cache calda con cache applicative vuote, esperti caldi senza KV riusato | Pagine residenti per shard prima/dopo, residenti VRAM/RAM, byte SSD e H2D, fault, latenza delle prime copie. Verificare anche la residenza del pacchetto Mamba. |
| Prefisso del target | Nessun hit, stesso prefisso, append dopo tool, modifica a metà prefisso, restore e compaction | ID e token riusati, tempo di restore, token da ricalcolare, costo del primo chunk e TTFT del turno successivo |
| Storia del predittore | L=0/1/2/4, ogni L da 5 a 20, poi 32/50/64/128/200 e storia piena. Separare disponibilità dei cicli MTP, genitore e profondità. | Recall e copertura dei miss per L e orizzonte, costo per prima predizione, primo hint utile, prima attesa evitata e punto di pareggio cumulato |

Non chiamare freddo un semplice processo nuovo. Usare verifica per file e, solo in ambiente dedicato, evizione mirata degli artefatti della prova. Evitare flush globali che alterano le altre sessioni. In WSL registrare anche l'incertezza della cache host. Etichettare le prove non controllabili `cold_unknown`. Ripristinare la medesima classe prima di ciascun braccio. Eseguire come minimo avvio completo, riavvio con pagine calde, nuova sessione su processo caldo, continuazione dopo tool e restore dopo stop.

Riprodurre `cold_start.py:Prefixes` in due pannelli. Nel **naturale** prevedere subito dopo L posizioni. Nel **matched** fissare t al ventesimo token e variare L=5/10/15/20 mantenendo gli stessi bersagli. Per L=0 separare solo prior, nessun hint e primo stato con genitore noto. Gli hidden già calcolati possono contenere contesto precedente. Aggiungere quindi un vero reset di richiesta. Rilevare anche il primo passo agente e i primi 1/4/8/16/32/64/120 token generati. Pubblicare la prima lunghezza o il primo passo in cui il risparmio cumulato B−C e A−C copre stabilmente l'avvio, oppure “mai nel task”.

## 10. Fase 7 · Misurazione, scelta e rilascio

**Registro per richiesta e passo.** Un JSONL per run con `run_id, arm, task, fixture, seed, step, session, phase, branch_epoch, prefix_hash, L, H, W, S, T, K, draft_depth, feature_depth, policy, budget, cold_state, status`. Affiancare manifest, timeline e risultati degli oracle. Usare orologio monotono host e CUDA events sulle dipendenze reali, evitando sincronizzazioni per token nelle misure finali. Separare profiling e timing.

| Famiglia | Numeri da pubblicare per A, B, C e delta appaiati |
| --- | --- |
| Prefill | ms del primo chunk e dei successivi, token nuovi/s, TTFT da richiesta e da lancio, primo testo utile o argomento tool valido, latenza dopo append. Separare template, restore, MTP e rete. |
| Decode | Token target confermati/s a tempo di parete, TPOT, inter-token p50/p95, proposte e accettati per posizione, cicli, percentuale di rifiuto, replay, costo verifica e rollback. Distinguere token di output da righe eseguite. |
| Previsione e copie | Recall@8/16/32/64/90 per strato e fascia, distinti mancanti coperti, byte utili pronti prima dell'uso, parziali, tardivi, mai usati, doppi, espulsi prima dell'uso. Hit per livello, ritardo residuo, contesa, picchi e costo rete. |
| Task | Successi su tentativi, tempo al completamento verificato e per passo, tempo modello e tool, chiamate, retry, errori di protocollo, timeout, consumo di token, costo di checkpoint e p95. Riportare separatamente il tempo totale speso diviso per successi. |

Per i byte utili contare una sola volta ogni trasferimento richiesto, associandolo alla prima domanda e al livello corretto. Dividere per i byte che il controllo avrebbe richiesto sulla stessa traccia, pubblicando anche byte aggiuntivi e inquinamento della cache. Un hit evitato non prova da solo una riduzione del tempo. Sul live con traiettorie diverse confrontare l'esito e il tempo dell'intero task. Includere il costo degli errori nel tempo osservato.

### Protocollo di scelta

La decisione si basa su task nuovi dopo aver congelato le politiche candidate.

1. Separare sviluppo, calibrazione e conferma per progetto e conversazione. Usare dati live nuovi e tenere chiuso il test del laboratorio. Fissare prima della conferma fixture, criteri di successo, pesi delle famiglie, percentili, margine ammissibile ricavato da A/A e soglia di arresto. Usare pesi uguali per famiglia se manca un mix produttivo misurato.
2. Eseguire un giro diagnostico per ogni classe, poi blocchi con i sei ordini ABC, ACB, BAC, BCA, CAB, CBA randomizzati e bilanciati per scenario. Un primo blocco di sei terne serve a stimare la variabilità. Definire da quella la numerosità di conferma con obiettivo di precisione predefinito. Non proclamare un p95 affidabile da pochi campioni. Tenere la GPU isolata, registrare derive termiche e motivare ogni esclusione tecnica.
3. Riportare campioni grezzi, mediana, p95, rapporto temporale e variazione percentuale di velocità con segno e denominatore dichiarati. Per le latenze usare `100 × (tempo_controllo − tempo_candidato) / tempo_controllo`. Bootstrap appaiato al 95% per task completo, raggruppando ripetizioni della stessa fixture. Valutare i successi per coppie e pubblicare gli esiti discordanti. Non trattare token dello stesso task come campioni indipendenti.
4. Promuovere C in una classe solo con correttezza e stabilità superate, vantaggio dimostrabile rispetto a B e A sul tempo del task, beneficio di prefill verificato per le classi di prefill e rispetto dei limiti su cold start, code e memoria. Se vince solo C/B e perde C/A, mantenere A. Se vince solo in una fase, testare la politica selettiva completa. Se il risultato resta incerto, conservare i campioni e lasciare invariato il default. Confrontare anche il costo del miglior controllo economico.
5. Validare il piano selettivo su workload misto continuo, più sessioni, cancellazioni e variazioni di memoria. Esporre stato effettivo, cause di astensione e interruttore di ripristino. Estendere il profilo gestito solo alle modalità qualificate. Ogni backend, modello o combinazione non provata resta `NOT_VERIFIED_ON_HARDWARE`.

### Registro di avanzamento e consegne

| Fase | Stato della qualifica su RTX 3090 | Evidenza |
| --- | --- | --- |
| Ricognizione | Completata | Checkpoint e sorgenti identificati, analisi oltre +120 su 483 risposte |
| P0 | Baseline congelata | A/A, fixture indipendente Q8, replay sullo stato, profilo per fase e cold start verificato per shard Linux |
| P1 | Embedded sperimentale verificato sui casi provati | Parità A/B dopo correzione QSA, verifier tool e replay di restore. Il confronto con il sidecar resta aperto. |
| P2 | Port CPU qualificato contro PyTorch | Pacchetti deterministici, controllo di causalità e tutti i 126.720 ID top-32 esatti nelle nove origini dell'oracle |
| P3–P4 | Copertura di replay e sweep di riuso su hardware | Simulazione fino a W=768 e sweep con chunk fissi. Le nuove teste oltre +120 restano un candidato successivo. |
| P5 | Read-ahead buffered sperimentale | Abilitazione esplicita, contratti CPU verdi e parità B/C. Restano da qualificare scheduler GPU, fault e pressione concorrente. |
| P6–P7 | Screening live e ripristino | Inventario, edit, append a contesto lungo e replay HTTP con riuso dopo restart. I dati grezzi e la decisione sono nel rapporto runtime. |

Eseguire P0 e costruzione delle fixture live per primi. P2 può iniziare offline mentre si qualifica B. Usare P3 e P4 per selezionare pochi candidati prima di P5, poi ripetere la ricerca locale sui costi CUDA reali prima di P6–P7. Per ogni fase conservare revisioni e hash, comandi, dati grezzi, casi falliti e decisione nel rapporto. Rimuovere da `.test-tmp` e `performance-results` copie di checkpoint, build e dump duplicati appena raccolta l'evidenza. Verificare lo spazio recuperato e registrare i file grandi da trattenere per la riproduzione.
