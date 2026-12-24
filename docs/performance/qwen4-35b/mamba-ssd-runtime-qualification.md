# Qwen4 Q8 · Qualifica del drafter e della previsione Mamba SSD

[Piano](../../roadmaps/qwen4-35b-mamba-ssd-20261224.md) · [Misura preliminare](mamba-ssd-orizzonti-20261224.md)

## P0 · Riferimenti e prima esecuzione

Branch `codex/qwen4-mamba-ssd-inference` da `6f34a9257653c72442738d297c3fe343f7d28501`. Baseline compilata da `2b1e0c603ef48a1eba6b6e6432b9c309b4fc7c15`, CUDA 12.4, RTX 3090 `sm_86`, WSL Ubuntu 24.04. Linux riportava 406 GB disponibili e il volume C del VHDX 15 GB. Il run riusa gli artefatti della checkout principale. Gli SHA-256 integrali dei due shard corrispondono al [manifest](../../diagnostics/qwen4-35b-q8-manifest.json), revisione Unsloth `9bf175881f7277a5721b020e78d42b0983b07cb1`.

La prima serie è fallita all'avvio perché il profilo scritto da Git con CRLF passava `auto\r` al parser della cache. Il benchmark nativo rifiuta `--no-mtp` e parte già in modalità target-only. La ripetizione rimuove CR prima di importare il profilo e omette l'opzione dal benchmark. La prova isolata staging/combine e il gate CLI indipendente, incluso sparse, passano. Log, hash e codici di uscita in `.test-tmp/qwen4-mamba/P0.OHRCpz`.

## P1 · Verifica preliminare prima di aprire il percorso diagnostico

| Revisione e percorso | Contratto riusato |
| --- | --- |
| [Qwen ufficiale e45bb95](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) e `c93e56b88723044caa5fb44d752795e41f7a0cc8` | L'audit locale T06 ha confrontato sei tensori embedded con l'aggiornamento. Confronto integrale dell'embedded con il sidecar ancora da eseguire. |
| [Transformers a190db5d34ade1d6c52fbd6dbfa975f5e461b67e](https://github.com/huggingface/transformers/blob/a190db5d34ade1d6c52fbd6dbfa975f5e461b67e/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py), `Qwen4MoeTextTopKRouter`, GDN, PLE | Router target top-k dopo softmax FP32. Lo stato dipende dalle sole posizioni confermate. La classe causale ignora i pesi MTP esterni. |
| [llama.cpp bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec](https://github.com/ggml-org/llama.cpp/blob/bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec/src/models/qwen4exp.cpp), `graph_mtp`, `src/llama-memory-hybrid.cpp` | Conserva il residuo HC e il token successivo come ingressi distinti. La fixture di prodotto Q8 è target-only. Non conferisce parità ai passi speculativi. |
| [Strata 3f72fa282604d2405e00a73c928c5076bc0c0df0](https://github.com/Niko1221/Strata/tree/3f72fa282604d2405e00a73c928c5076bc0c0df0), `engine/src/core/{mtp,verify}.cpp` e `7db50583baa0cb355bcb156cd51651260c771546`, `engine/src/q4lite/q4_mtp.cu` | Commit parziale, correzione della storia e cache del draft indipendente. Misure su trunk e pack Q4 non trasferibili come prestazioni Q8. |
| [antirez/ds4 68112aaa8e8edefd8657d7f7a648c8f98666ed12](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/ds4.c), `ds4_session_qwen4_spec_cycle` e `qwen4_graph_state_swap{,2}` | Due frontiere di rewind esplicite. Implementazione Q4_K/BF16. Controllare separatamente coverage di operatori e risorse Q8. |

La prova storica [T06](../../diagnostics/qwen4-35b-q8-verifier-20261210.md) ammetteva solo l'embedded con una patch temporanea al loader. Confermava il forward target e il rewind su due prefissi controllati. Lo screening di tre prompt riportava perdita di throughput con l'embedded. L'esecuzione corrente deve ripetere quel confronto senza dedurre la velocità dal tasso di accettazione.

Il prefill corrente in `ds4_session_sync` avanza il trunk e invalida il draft, mentre i passi in `qwen4_graph_mtp_steps_inner` aggiornano `mtp_pos`. Prima di usare i vettori come ingressi Mamba occorre quindi tracciare il warm-up NextN e dimostrare la continuità con append, resume e rollback. Il primo accesso mantiene un'opzione separata per replicare il pilot, misura il percorso esistente e conserva i guard dei chiamanti ordinari. Nessuna variazione al router, alle riduzioni o alle tolleranze. I risultati prodotti da questa opzione sono diagnostici.

### Correzione del benchmark

Il primo tentativo del benchmark su `2b1e0c60` più `.test-tmp/qwen4-mamba/P1.0gjHJ0/candidate.patch` stampava "speculative decoding enabled" senza cicli verificati. Il ramo usato da Qwen3.8 passava per `ds4_session_eval_speculative_constrained_sample`, che ricade sul forward seriale per la famiglia `QWEN4_EXP`. Il percorso CLI dei medesimi binari mostra due cicli reali sul prompt sparse e produce testo identico in A/A/B1/B2. Scartati i tempi di quel tentativo nativo.

La correzione usa la forma greedy del verifier della stessa famiglia con la stessa esclusione EOS del benchmark seriale e riusa `argmax_f32_excluding_unrolled8`. Gli altri percorsi mantengono il proprio criterio. Il confronto fa riferimento ai contratti di grafo e sampler della tabella precedente. La differenza era di dispatch del benchmark, prima di qualsiasi confronto sui tensori. Richiedere cicli effettivi nei log, uguale quantità di lavoro e confronto dei token prima di usare i nuovi tempi.

## P0 e P1 · Esito su RTX 3090

Replay del verifier a 128 e 2049 token, **26 righe identiche** e **20 frontiere autorevoli identiche**, incluse le continuazioni. Il test di prefill ripetuto a parità di partizione passa. Le variazioni fra forme seriali e batch restano nei log del test e non sono usate come tolleranze per cambi della cache.

Primo passaggio senza purge, secondo passaggio con pesi caldi. In ciascun processo `ds4-bench` usa 2048 token di prompt e 64 generati, escluso EOS. I 64 ID coincidono nei quattro bracci, SHA-256 `ac0c110c7bc8d6bb1ed27a9c6b071b0de8af0f8ce0e17e80e7eee3748c2a2476`. I logit finali coincidono. I tempi includono la traccia e costituiscono uno screening.

| Braccio | Prefill primo / caldo, token/s | Decode primo / caldo, token/s | Primi draft accettati / cicli |
| --- | ---: | ---: | ---: |
| A | 197,37 / 748,12 | 40,08 / 61,71 | — |
| B1 | 210,58 / 696,73 | 25,71 / 54,54 | 28 / 96 |
| B2 | 209,63 / 687,86 | 20,19 / 42,52 | 28 / 88 |
| A ripetuto | 210,01 / 749,12 | 43,34 / 61,11 | — |

Profilo A dedicato con sincronizzazioni. Sul primo prefill da 2048 token, 8491,8 ms aggregati MoE e 930,5 ms fra PLE, mixer e attenzione/GDN. Sono tempi per stadio con sincronizzazioni, non una misura diretta dell'attesa esposta. I raw log, la patch esatta, gli ID e i logit sono in `.test-tmp/qwen4-mamba/P1.x8BpXw` e `.test-tmp/qwen4-mamba/P0.OHRCpz`.

## P2 · Export e inferenza nativa di riferimento

Due esportazioni indipendenti in Safetensors coincidono byte per byte, SHA-256 `770d9eed3c9fce972ab0d5ba9f1532ee4e10dcc96e4ca8b5fbd647858381d4e2`. Verificati 12.417.129 parametri e prior. La prima serializzazione con più chiavi di metadati variava fra processi. Un unico valore JSON canonico preserva metadati e hash.

Su nove origini, con test di cold start, maschere con buchi e profondità 0…4, l'oracle NumPy differisce da PyTorch per al più 4,292 × 10⁻⁶ e il C nativo per 7,630 × 10⁻⁶. Gli insiemi top-32 coincidono per tutte le 3.960 query strato/orizzonte. CPU C scalare con `-O3 -march=native -ffp-contract=off`, mediana 122,80 ms, intervallo 82,96–266,07 ms su 11 orizzonti per origine. Lavoro su thread singolo. Il riferimento NumPy usa 3 thread. Log in `.test-tmp/qwen4-mamba/P2.dbIGpo/native-oracle.log`.

### Audit dopo la prima misura del predittore CPU

La differenza di costo si manifesta prima dell'integrazione CUDA. I loop di `linear` nel port C fanno riduzioni scalari su righe contigue di 512–2560 valori. La sorgente del laboratorio, `routing120/models.py` con SHA-256 `bf3ee386a92dd6938bcf4a48b731b370b63dae01622caf1fbd21e558d1f666fd`, usa `nn.Linear` e `bmm`. Il confronto numerico indipendente mantiene l'ordine del reset GRU e la causalità conv/SSD. Il checkout llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec` offre riduzioni SIMD in `ggml/src/ggml-cpu/arch/x86/vec.h` e `ggml/src/ggml-cpu/vec.cpp`, per prodotti contigui e con code scalari. Il batched prefill di Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0` in `engine/src/prefill/prefill.cpp` delega il calcolo ricco di matrice a GEMM. Nessuno dei due costituisce un oracle della rete Mamba e le riduzioni cambiano arrotondamento. Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e` definisce le route Qwen, estranee a questa riduzione. Provare una build con vettorizzazione delle sole riduzioni ammesse, conservando controlli di finitezza e le soglie del test. Evitare di cambiare il kernel target.

La build con `-funsafe-math-optimizations -fno-finite-math-only -ffp-contract=off` ha mediana 27,84 ms, intervallo 20,72–52,73 ms. Scarto massimo 4,769 × 10⁻⁶ e tutti i top-32 esatti. Il test usa lo stesso shard DS4BULK1 di validazione `dc313515716266bcf47aa7e6f5439edc1e7ee8b543ca0abd385852bb3b54348b`. Il runtime usa l'oggetto vettorizzato. Il percorso CPU isolato non misura overhead della capture né i trasferimenti CUDA.

## P3 e P4 · Ricerca della finestra

Primo replay su 14 risposte dello stesso shard, con 20 posizioni iniziali e almeno 768 future. Esperto Q8 da 3.342.336 byte, staging 128 MiB (40 esperti interi), SSD 1,29 MiB/ms e H2D 3,085 MiB/ms, disponibilità speculativa dimezzata. La latenza del predittore è fissata a 20 ms per lo screening e va aggiornata dai dati runtime. Unità di domanda è un esperto distinto per layer. Come storia residente ipotetica usiamo gli esperti dei 20 token osservati. Rileggere i risultati come copertura simulata, senza credito di throughput.

| W | Classico | Mamba mascherata | Mamba + MTP | Oracle futuro |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 2,92% | 12,00% | 12,08% | 15,99% |
| 120 | 2,40% | 6,84% | 6,88% | 7,30% |
| 256 | 2,30% | 5,32% | 5,31% | 5,50% |
| 384 | 2,29% | 4,67% | 4,66% | 4,79% |
| 512 | 2,27% | 4,27% | 4,26% | 4,37% |
| 768 | 2,25% | 3,83% | 3,83% | 3,92% |

Tabella a 25 ms di lavoro per strato, ripartizione uniforme ricavata dall'ordine di grandezza dei 930,5 ms non MoE su 40 strati. A 100 ms si passa dal 26,00% al 15,51% di copertura Mamba fra W=120 e W=768. Il segnale appreso tra +81 e +120 ordina ancora alcuni miss della finestra più lunga. Col margine relativamente piccolo rispetto all'oracle, dare priorità a scheduler, costo delle feature e taratura su richieste nuove prima di addestrare teste più lunghe. Conservati anche i risultati RAM, top-K senza ammissione per scadenza, cold e byte sprecati in `.test-tmp/qwen4-mamba/P3.VkdNYz/lead-{25,100}.json`.

## P5 · Prima integrazione diagnostica

Il percorso sperimentale usa la CPU nativa solo alla frontiera di un chunk, con il pacchetto da 49,7 MB aperto su domanda e digest dei pesi noto. Lo storico del prompt conserva l'ordine degli ID catturati dopo il router. Il primo vettore NextN già prodotto dai cicli reali entra solo se il genitore coincide con il token della richiesta. L'append con storia mancante resta mascherato. Restore e rewind scartano lo storico di previsione. I segnali non entrano nelle proiezioni, nel routing o nella riduzione del trunk.

La prima prova applica un solo consiglio per strato tramite `posix_fadvise`, solamente con lettura buffered esplicitamente selezionata. Il tetto sui byte deriva dalla RAM disponibile al momento del piano. L'anticipo riguarda la page cache di Linux. Il contatore dichiara byte consigliati, non copie H2D completate. Evita la variazione di raggruppamento dell'anticipo incondizionato di `ds4_qwen4_ring.cuh` già misurata in T03.4. Il confronto Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`, `engine/include/strata/prefill/routed_stream.hpp`, motiva una prova successiva col ring CUDA e reale residenza degli esperti. La cache buffered offre un controllo a bassa intrusione prima di quel cambiamento. La prova in ombra misura classificazione e capture col trasferimento predittivo spento.

Tutti e quattro i gate CPU di memoria sono passati con `SUITE_MEDIA_PREFIX` puntato alle dipendenze già presenti in `performance-results/native-suite-t13-t14-20261021/dependencies-replay`. Nessun download.

### Dispatch del sampler nelle richieste tool

Il server registrava l'avvio di NextN durante i test live B, con zero cicli realmente verificati. La chiamata in `ds4_server.c:constrained_speculative_sample_target` attraversava `ds4_session_eval_speculative_constrained_sample`, che riconosceva soltanto `ds4_session_is_qwen`. Il percorso Qwen4 ricadeva sul decode seriale anche quando il benchmark CLI esercitava il verifier. Il confronto prematuro dei tempi live B/C è invalido come misura MTP.

Riferimenti riaperti prima della modifica. In ExMekh `2b1e0c60:ds4.c:ds4_session_qwen_mtp_spec_cycle` il callback campiona ogni riga target, usa un token in attesa alla prima discordanza e restaura l'RNG se il callback declina la riga. In Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e` i logit derivano dal forward causale. La memoria ibrida in llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec:src/llama-memory-hybrid.cpp` mantiene l'attenzione e gli stati ricorrenti coerenti con il prefisso. Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0:engine/src/core/verify.cpp` e antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12:ds4.c:qwen4_graph_state_swap` mantengono il commit della sola parte accettata. Nessuna equivalenza fra i protocolli DSML esterni.

Seguire il callback target già usato dal server, una sola proposta nel profilo vincolato e nessuna riga bonus. La proposta entra nel checkpoint soltanto se coincide con il campione ammesso. In caso contrario tenere la riga iniziale e restituire il campione come token successivo pendente. Se il callback declina, ripristinare lo stato RNG e il confine dopo la prima riga tramite il rewind Qwen4 già verificato. L'accesso resta nell'opzione diagnostica esplicita sul 35B.

### Scostamento dei logit sul decode dopo prefill a 256 righe

Nel run `.test-tmp/qwen4-mamba/P5-live.OfwW39` (768 token in tre chunk, buffered I/O, 64 ID generati), tutti i bracci confermano gli stessi ID. I logit di prefill coincidono. A fine decode `A → B` cambia 248.296 di 248.320 voci, prima voce ID 0, 3,0865202 → 3,08619142, massimo 0,00653958 a ID 41.567, RMS 0,00125527. B, ombra e C coincidono fra loro. La stessa implementazione aveva dato identità a chunk 2048 nella prima fixture. Non estendere quel risultato ad altri chunk o cicli.

Dipendenze da controllare per questa nuova differenza. `ds4.c:qwen4_graph_fused,qwen4_graph_attention_tail,ds4_session_qwen4_spec_cycle_inner` sceglie batching T=2 e accorpa righe a frontiere differenti dal decode T=1. Nel confronto locale `tests/test_qwen4_verify_replay.c` le 26 righe provano due soli prefissi e proposte iniettate. llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec:src/models/qwen4exp.cpp:graph` e Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e:src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` specificano finestre causali, allineamento QSA e storia GDN, con backend e rounding distinti. Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0:engine/src/core/verify.cpp` separa commit e snapshot di blocco. Antirez `68112aaa8e8edefd8657d7f7a648c8f98666ed12:ds4.c:qwen4_graph_state_swap` fornisce un confronto strutturale con precisione del trunk diversa. La [diagnostica T07](../../diagnostics/qwen4-35b-q8-verifier-20261210.md) richiede cicli consecutivi e frontiere sparse, anche se il primo scostamento non è ancora localizzato nel nuovo caso. Conservare i dump di questo run e cercare la prima frontiera divergente con il medesimo prefisso e la stessa sequenza. Non cambiare tolleranze né promuovere MTP sulla base dei soli ID.

Con `DS4_BENCH_DECODE_LOGITS_TRACE=1` coincidono le prime sei frontiere di decode. La prima differenza è alla settima, posizione assoluta 774, token confermato 1474, proposta 11 rifiutata. B coincide su 6 frontiere delle 48 campionate. Evidenza `.test-tmp/qwen4-mamba/P1-repeat.fZ8eAW`. La divergenza appare al confine in cui `ds4_qwen4_kv.cuh:kv_attention,kv_dispatch` passa 776 chiavi teoriche al calcolo di `splits` con T=2. Il seriale T=1 passa 775. Entrambi usano 25 blocchi di riduzione, ma la larghezza sale da 31 a 32 chiavi. Il wrapper non paginato usa la stessa formula in `ds4_qwen4_cuda.cuh:ds4_gpu_qwen4_attn_decode_tensor`. A quella posizione l'attenzione è densa. Un caso statico in cui il confine coincide non identifica il primo tensore divergente.

Prima prova di disambiguazione. Riutilizzare le proiezioni K/Q/V della verifica, eseguire il solo core attention con le frontiere seriali per riga e ripetere lo stesso workload. Il grafo Metal in `2b1e0c60:ds4.c:qwen4_graph_verify_tokens` serializza intere righe per mantenere la frontiera. Qui si prova un intervento più piccolo per CUDA. Per le righe sparse conservare l'universo di blocchi completato dal prefisso di ciascuna riga. I riferimenti di forma e ordine sono le revisioni della nota precedente. Lasciare inalterati i kernel, il target-only e la policy di residenza.

## P6 · Primo task con tool e pagine verificate

Server HTTP reale, lettura di due report dal progetto, append dei risultati delle letture, scrittura con tool, controllo indipendente di `summary.json` e risposta finale DONE. Primo processo seguito da un nuovo task sullo stesso processo. Prima di ogni avvio query `mincore` dopo evizione mirata, zero pagine Linux residenti per entrambi gli shard. Le cache host Windows non sono osservabili dal test. Profili da `.test-tmp/qwen4-mamba/P6-cold.vpPbDi/live/report.json`. Una terna è uno screening, senza stima di p95.

| Braccio | Cold task, s | Nuovo task a server caldo, s | Da avvio al primo argomento tool, s | Verifiche / prime accettazioni | Mediana finestre decode del server, token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 42,453 | 27,953 | 21,899 | 0 / 0 | 23,23 |
| B | 48,101 | 29,624 | 25,576 | 104 / 98 | 20,26 |
| C | 47,074 | 29,883 | 24,862 | 104 / 98 | 20,50 |

Sei task riusciti, tre richieste per task e stessi token in ingresso e uscita in A/B/C (360/48, 1056/55, 1128/1). C registra 16 predizioni con 50 cicli NextN visibili in totale e 1.928.527.872 byte consigliati. Sul freddo, `read_bytes` è 33,56 / 34,65 / 34,81 GB per A/B/C. Sul processo caldo è 0 / 0 / 0,063 GB. Il read-ahead recupera 1,027 s rispetto a B sul freddo e aggiunge 0,259 s a caldo. Il costo di C rispetto ad A è 4,621 s a freddo e 1,930 s a caldo. Il contatore di byte consigliati include richieste già nella page cache. Non usarlo come misura di byte letti o di attese evitate.

Il test precedente del frontend da 8K ha dato persistenza riuscita e due casi oltre il contesto in A. Le prove B di quella serie sono state fermate dopo aver trovato il fallback seriale sotto grammatica. Il run a 16K con gli stessi gate di file e rewind usa il dispatch corretto. In una richiesta reale A, con strumenti e 4.479 token di contesto effettivo, la finestra finale da 19 token misura 12,59 token/s e la media dell'intera generazione è 14,94 token/s. I 40–43 token/s del benchmark nativo di A disegnano un'altra traiettoria, con generazione libera breve dopo 2048 token e senza strumenti.

### Ipotesi per l'anticipo a processo caldo

Nel microbenchmark con chunk 256, il prefill caldo B misura 548,97 token/s contro 516,71 in ombra e 519,75 con hint. Lo screening non attribuisce il delta all'I/O. Le latenze del predittore in C si sommano per circa 74 ms nei due chunk caldi. In Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0:engine/src/core/expert_cache.cpp` i miss sono definiti dalla residenza dell'esperto. Il ring CUDA locale `2b1e0c60:ds4_qwen4_ring.cuh` filtra copie quando trova lo slot VRAM. Il test locale T03.4 con anticipo incondizionato aveva trasferito 2,196 GB inutili. Il nuovo hint buffered agisce invece sulla page cache file. Usare un campione di pagine di pesi prima di invocare la rete e consultare la residenza della proiezione prima di emettere un hint. Conservare il costo dell'ispezione e misurare da freddo e da caldo. L'osservazione della page cache costituisce un'approssimazione della domanda fisica, valida solo per la tratta file/RAM del candidato. La semantica target FP32/top-k resta quella di Transformers e ggml documentata sopra. Il controllo route-only con checkpoint congelato è motivato dai replay a pari budget.

Sul replay ripetuto a 768 token il verifier originale coincide su 6/48 frontiere confermate. Con il solo core di attenzione eseguito una riga per volta coincidono **48/48**, compresa la settima frontiera che prima divergeva. Build identica con `DS4_QWEN4_35B_VERIFY_ROW_ATTN` alternato nel run `.test-tmp/qwen4-mamba/P1-row-proof.hUd5s7`. Questa è una prova a modello intero su una traccia. Ripetere sul gate sparse indipendente e separare il costo aggiuntivo della correzione.

## Comandi di riproduzione

Preparare un worktree con build CUDA, gli shard verificati dal manifest e il clock CPU/GPU registrato. Impiegare `MODEL`, `PLE`, `CHECKPOINT`, `PACK`, `BUNDLE` e `OUT` come percorsi assoluti. Il trainer PyTorch serve soltanto per export e oracle. Le inferenze del servizio usano il forward C.

```bash
export PATH=/usr/local/cuda/bin:$PATH
make CUDA_ARCH=sm_86 ds4 ds4-bench ds4-server
python tools/qwen4_mamba_export.py --checkpoint "$CHECKPOINT" --output "$PACK" --native
python tools/qwen4_mamba_export.py --checkpoint "$CHECKPOINT" --output "$BUNDLE"
sha256sum "$MODEL" "$PLE" "$PACK" "$BUNDLE" ds4 ds4-bench ds4-server
```

Per P0–P7 il profilo è `config/qwen4-35b-cuda-standard.env` convertito a LF nella directory scratch. Usare `DS4_QWEN4_ENGRAM_MODE=pread`. Avviare A col default target-only, B aggiungendo `--qwen4-35b-mtp-experimental`. Per C aggiungere gli stessi flag di B e impostare `DS4_QWEN4_MAMBA_PACK`, `DS4_QWEN4_MAMBA_READAHEAD=1` e `DS4_CUDA_NO_DIRECT_IO=1` nello stesso ambiente buffered usato dagli altri bracci. `DS4_QWEN4_MAMBA_LOOKAHEAD` limita la finestra effettiva entro il chunk. Per una finestra oltre 120 token il runtime riutilizza le query a 81, 96, 112 e 120. `DS4_QWEN4_MAMBA_COLD_ONLY=1` controlla pagine residenti e misura le astensioni. Per D usare A con `DS4_QWEN4_MAMBA_ROUTE_ONLY=1` e lo stesso pacchetto e hint di C. Impostare draft a vocabolario intero con `DS4_QWEN4_MTP_DRAFT_ROWS=0`. La modalità shadow lascia spento il read-ahead. I log per verifica e profile servono alla diagnostica e hanno un costo.

```bash
python tools/bench_qwen4_mamba_live.py --engines "$OUT/engines.json" \
    --scenario inventory --cold-shard "$MODEL" --cold-shard "$PLE" \
    --output "$OUT/inventory" --runs 1
python tools/bench_qwen4_mamba_live.py --engines "$OUT/engines.json" \
    --scenario edit --cold-shard "$MODEL" --cold-shard "$PLE" \
    --output "$OUT/edit" --runs 1
python tools/bench_qwen4_http.py --engines "$OUT/restart-engines.json" \
    --replay-file "$OUT/restart-workload.json" --output "$OUT/restart" --triplets 1 --strict
```

Un blocco confermativo bilanciato usa sei terne. Indicare nei risultati quante sono effettivamente complete e se sono state raggiunte le condizioni per proseguire. Conservare separatamente fasi cold, warm, restart, append e finestre di decode. Annotare sia il tempo totale sia l'esito verificato del task.

### Workflow lungo del frontend a 16K

Il caso di creazione, modifica e cancellazione usa davvero l'agente e gli strumenti di progetto. Il controllo target-only ha prodotto 12 risposte HTTP complete ed esercitato il ritorno dalla skill e la compaction. È stato interrotto per durata dopo oltre dieci minuti, senza un esito verificato dell'intero task. Il test raggiunge 16.382 token effettivamente elaborati. I file e i checkpoint nella fixture sono temporanei. Evidenza `.test-tmp/qwen4-mamba/P6-agent16k.MJBLwg/A/server.log` e `decision.txt`.

| Contesto al termine della finestra di decode | Finestre | Minimo token/s | Mediana token/s |
| --- | ---: | ---: | ---: |
| 0–2047 | 1 | 13,55 | 13,55 |
| 2048–4095 | 21 | 11,93 | 29,70 |
| 4096–8191 | 91 | 11,62 | 30,74 |
| 8192–16384 | 203 | 12,88 | 32,37 |

Le finestre vengono dal log del server e raggruppano token della stessa richiesta. Le finestre più brevi includono transizioni di tool. Le mediane descrivono questo caso e non sono una distribuzione indipendente fra task. Nel benchmark operativo la latenza del tool aggiunge prefill del risultato, riconciliazione del contesto, checkpoint e parsing. A 8215 token l'ultima finestra da 50 token prima della chiusura di `read-file` misura 12,88 token/s. I casi sintetici brevi di decode non coprivano questo passaggio.

Nel workflow frontend interrotto, due finestre effettive da 50 token misurano 11,62 token/s a posizione 7518 e 12,88 token/s a posizione 8215. Nel run frontend precedente, la finestra finale da 19 token alla posizione 4498 misura 12,59 token/s. I log contengono le lunghezze e i tempi e permettono di ricalcolare i valori. Tutti i bracci live usano lo stesso I/O buffered per consentire il confronto con l'anticipo sperimentale.

### Affidabilità della raccolta

Tra i run P6 il kernel WSL si è riavviato. L'uptime è ripartito da zero e il journal ha registrato uno shutdown non pulito. La prima serie `.test-tmp/qwen4-mamba/P6-final.nVkDen` contiene file troncati e viene esclusa. La build persistita coincide per hash con il manifest dei binari. La serie ripresa ripete il gate indipendente e chiude le fasi con `sync -f` nel proprio scratch. Non sono state modificate impostazioni di Windows o WSL.

### Task di modifica configurazione dopo la correzione numerica

Nuovo progetto a ogni esecuzione. Il modello legge ticket e configurazione, modifica una riga, esegue il controllo TOML reale e conferma l'esito. Il runner verifica i tre valori e il contenuto esatto del file. Stessi quattro passi per ogni braccio, token prompt/generati 382/51, 505/45, 568/14 e 605/1. Gli shard hanno zero pagine Linux residenti per ciascun avvio. Il sottocaso caldo riutilizza il server, con una nuova istanza del progetto. Leggere il risultato come un confronto appaiato di fattibilità, con una sola terna.

| Modalità | Cold task, s | Nuovo task con processo caldo, s | Decode mediano su finestre multi-token, token/s | Esito |
| --- | ---: | ---: | ---: | --- |
| A | 26,266 | 13,909 | 28,02 | 2/2 |
| B | 31,308 | 14,721 | 26,30 | 2/2 |
| C | 29,138 | 14,617 | 26,47 | 2/2 |

B e C verificano entrambi 114 cicli, 102 prime accettazioni. In C sono state eseguite 4 predizioni in cui compaiono 43 cicli MTP, con 65.732.608 byte di advice. C recupera 2,170 s a freddo rispetto a B. A finisce comunque 2,872 s prima di C. Evidenza `.test-tmp/qwen4-mamba/P6-retry.q6H84a/edit/report.json`. Il gate Q8 indipendente con caso sparse è passato con i binari dello stesso run.

### Inventario con il verifier corretto e controllo a sole route

Inventario ripetuto a parità di setup con i binari finali dopo la correzione per riga. I sei esiti sono verificati con lo stesso transcript e le stesse quantità di token. Il controllo aggiuntivo D usa il target seriale con Mamba e la sola storia delle route confermate. D passa entrambe le sessioni con gli stessi token. Gli shard ricominciano da zero pagine Linux residenti per ogni braccio.

| Serie e modalità | Task cold, s | Nuovo task warm, s | Da avvio al primo argomento tool, s | Verifiche / accettazioni | Byte letti dal processo cold |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inventario A | 44,255 | 27,098 | 24,104 | 0 / 0 | 34.076.401.664 |
| Inventario B | 46,636 | 29,073 | 25,052 | 104 / 98 | 34.754.740.224 |
| Inventario C | 46,759 | 29,304 | 24,562 | 104 / 98 | 34.777.124.864 |
| Controllo A | 44,198 | 27,317 | 23,695 | 0 / 0 | 34.072.088.576 |
| Controllo D | 45,053 | 27,919 | 24,125 | 0 / 0 | 34.233.077.760 |

Nel confronto C/B l'inventario finale differisce di +0,123 s a freddo e +0,231 s a caldo. A/D registra +0,855 s e +0,602 s per D. C usa 10 previsioni con 25 cicli MTP disponibili e 121.438.208 byte consigliati. D usa 12 previsioni e 131.465.216 byte consigliati. I contatori di C e D sommano freddo e caldo. I raw JSON sono in `.test-tmp/qwen4-mamba/P6-retry.q6H84a/{inventory,route-only}/report.json`.

Sulle risposte con tool, il server può emettere un token verificato in un passaggio precedente e associargli da solo una finestra di decode. Alcune finestre da un token riportano migliaia di token/s. I raw le conservano. Il runner esclude ora queste finestre dalla mediana diagnostica e pubblica il rapporto fra tutti i token di completamento riportati dall'API e il tempo di parete. Quest'ultimo include prefill, decode, tool e parsing se calcolato sul task. Il rate ereditato dopo il primo delta ha un confine diverso. Con i tool, il primo argomento può arrivare solo dopo il completamento della chiamata.

| Task | Token di completamento per task | A cold / warm, token/s effettivi | B cold / warm | C cold / warm | Mediana finestre multi-token A / B / C |
| --- | ---: | ---: | ---: | ---: | ---: |
| Modifica | 111 | 4,23 / 7,98 | 3,55 / 7,54 | 3,81 / 7,59 | 28,02 / 26,30 / 26,47 |
| Inventario | 104 | 2,35 / 3,84 | 2,23 / 3,58 | 2,22 / 3,55 | 23,70 / 22,60 / 22,11 |

Per i due task, l'avvio fino a server pronto occupa da 2,07 a 2,45 s. Il tempo task nelle tabelle parte con il primo invio HTTP, quindi si somma il tempo di avvio per ottenere il tempo da lancio a risultato. La tabella di P6 precedente conserva la mediana originaria per traccia storica.

## P7 · Gate sparse e ricerca su hardware

Su 2049 token, chunk 256, con 64 nuovi token escluso EOS, tutte le coppie A/B e B/C coincidono sugli ID e sui 248.320 logit di prefill e dell'ultima frontiera di decode. La configurazione attraversa la soglia QSA sparse. L'anticipo C è attivo fino alla finestra 256. CSV, log, dump e confronto sono in `.test-tmp/qwen4-mamba/P7-retry.g0Kb1M`. Il gate indipendente CLI Q8 è passato anche nel run P6 ripreso.

Il primo tentativo di accodare P7 è scaduto mentre erano ancora in corso i task multi-step. P7 è stato riavviato in autonomia dopo la chiusura del controllo D, senza campioni sovrapposti sulla GPU.

### Verifica della ripetizione del prefill

Lo sweep con `--gen-tokens 0 --repetitions 2` ha registrato centinaia di milioni di token/s nella seconda riga per ogni configurazione. Il workload ripresenta lo stesso prefisso nella sessione esistente e `ds4_session_sync` riusa tutti i token. `ds4_bench.c` continua a dividere la lunghezza nominale per il tempo della chiamata. Il risultato è un hit e il tempo non è attribuibile a un prefill. Per il confronto attuale usare soltanto le righe con un nuovo processo, `--repetitions 1` e la stessa lunghezza di contesto. Questa differenza viene dal runner prima del dispatch ed è estranea alla semantica dei kernel target e NextN. Il precedente confronto di forme sulle sorgenti sopra resta valido.

| Modalità | Finestra di riuso, token | Prefill, token/s | Tempo equivalente per 2048 token, s |
| --- | ---: | ---: | ---: |
| A | — | 178,23 | 11,49 |
| B | — | 175,88 | 11,64 |
| C | 32 | 173,13 | 11,83 |
| C | 120 | 172,19 | 11,89 |
| C | 512 | 171,63 | 11,93 |
| D | 512 | 175,30 | 11,68 |

Screening dei primi campioni, chunk 512, input 2048, nessun decode. Un nuovo processo per riga. Stato della page cache non controllato per questa prova. Nei tre C sono eseguite tre predizioni, con soli ID delle route perché non c'è ancora decode MTP, tra 29,3 e 36,9 ms per predizione registrata. Ciascun braccio predittivo consiglia 401.080.320 byte all'OS. I raw `horizon-*.csv` conservano in seconda riga l'hit escluso. L'ordine della prova è B, C32, C120, C512, D512, A.

### Riavvio e append HTTP

Il server salva il prefisso su disco, termina e viene avviato di nuovo per la richiesta `resume`. Test su prefisso da 1375 token con allineamento del checkpoint a 256. Tutti i bracci recuperano 1280 token e ne rivalutano 95 dopo il riavvio. L'append riusa 1379 token e aggiunge 26. Gli output sono `AR-42`, `AR-42`, `AR-43`. Il confronto dei risultati, del lavoro e del riuso è passato con `--strict`. I tempi partono dall'invio HTTP. Cache pagine Linux e host non controllate per questo replay.

| Modalità | Capture, s | Resume, s | Append, s | Da avvio dopo restart a primo token, s |
| --- | ---: | ---: | ---: | ---: |
| A | 14,323 | 7,386 | 2,162 | 8,959 |
| B | 14,580 | 7,763 | 2,128 | 9,368 |
| C | 14,611 | 7,581 | 2,115 | 9,108 |

Raw in `.test-tmp/qwen4-mamba/P7-retry.g0Kb1M/restart/report.json`. Le copie dei checkpoint generate dal replay sono state rimosse dal runner dopo ciascun braccio. Implementazione sperimentale in `c4ce6ccec7d95deb297c89166a8ac58038c931af`. I binari di P6–P7 sono identificati in `.test-tmp/qwen4-mamba/P6-retry.q6H84a/binaries.sha256`. Dopo l'aggiornamento della strumentazione risultano verdi anche gli 86 casi di `tests.test_perf_harness` e `tests.test_memory_policy_matrix` e i quattro contratti CPU di memoria.

## P8 · Append da migliaia di token durante il task

Fixture inventario con 180 righe di archivio per file, contesto configurato di 16.384 token, chunk 1024 e C con W=512. Il secondo turno aggiunge 8.712 token realmente elaborati, per 9.120 token di prompt. La prima prova lascia il budget standard di 128 token a richiesta. A legge correttamente entrambi i file, calcola i valori giusti e viene fermato per lunghezza durante gli argomenti della scrittura. Il report registra il fallimento, compresi testo e traiettoria. La ripetizione raddoppia il tetto per tutte le modalità per consentire il completamento della chiamata. Il cambiamento riguarda soltanto il budget di generazione della fixture.

Nel replay isolato che ha motivato la correzione, la forma per riga rende identiche tutte le 48 frontiere campionate sul prefisso da 768 token. Il risultato precedente era 6/48. I file sono in `.test-tmp/qwen4-mamba/P1-repeat.fZ8eAW` e `.test-tmp/qwen4-mamba/P1-row-proof.hUd5s7`. Nella prova sparse a 2049 token i CSV registrano 48,85 / 35,61 / 38,67 token/s in decode per i 64 token di A/B/C. Sono campioni forzati su un prefisso fisso e vengono conservati separatamente dai tempi dei task.

| Modalità | Cold fino allo stop, s | Warm fino allo stop, s | Esiti validati con budget 128 |
| --- | ---: | ---: | ---: |
| A | 63,105 | 48,476 | 0/2 |
| B | 68,646 | 51,363 | 0/2 |
| C | 68,156 | 51,291 | 0/2 |

Tutti gli stop arrivano a `finish_reason=length` dopo i medesimi primi due invii. B e C hanno 182 verifiche e 166 prime accettazioni ciascuno. I campioni, con pagine Linux verificate a zero prima di ogni avvio, sono in `.test-tmp/qwen4-mamba/P8-long.cRNbih/inventory/report.json`. Questi tempi misurano il fallimento e rimangono separati dai tempi al completamento.

### Ripetizione con budget 256

Una terna in ordine C, B, A, con gli stessi strumenti, dati e budget per tutti. Tutte le esecuzioni scrivono i totali 50, 42, 92 e terminano con DONE. I sei transcript coincidono per argomenti, testo, stato di stop e conteggi. I tre invii hanno rispettivamente 360/48, 9120/169 e 9306/1 token di prompt/completamento. La seconda richiesta riusa 408 token e richiede 8712 token nuovi. La terza riusa 9289 token e richiede 17 nuovi. Prima di ogni avvio entrambi gli shard GGUF hanno zero pagine Linux residenti. Il pacchetto Mamba non viene espulso separatamente.

| Modalità | Task cold / warm, s | Da avvio al primo argomento tool, s | Prefill dei nuovi 8712 token cold / warm, s | HTTP del secondo turno cold / warm, s | Token di completamento per secondo di task cold / warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 69,124 / 50,103 | 21,829 | 33,505 / 32,550 | 48,806 / 41,552 | 3,154 / 4,351 |
| B | 71,531 / 52,378 | 21,792 | 34,705 / 33,758 | 51,045 / 43,226 | 3,048 / 4,162 |
| C | 69,361 / 52,221 | 19,355 | 34,559 / 34,265 | 51,227 / 43,403 | 3,143 / 4,175 |

Il task cold C chiude 2,170 s prima di B. Il margine viene dalla prima richiesta, che consiste in 360 token e rientra in un solo chunk. Non c'è ancora storia di routing per emettere un hint Mamba. Al secondo turno C impiega 0,182 s in più di B a freddo e 0,177 s in più a caldo sull'intera richiesta HTTP. Sul task completo C segue A di 0,237 s a freddo e 2,118 s a caldo. B e C hanno 224 verifiche e 208 prime accettazioni ciascuno. C registra 9 predizioni, 25 cicli MTP osservati e 181.600.256 byte consigliati. Il log warm mostra esplicitamente le 25 feature MTP dopo le due letture. Evidenza in `.test-tmp/qwen4-mamba/P8-long-256.kJWhrL/inventory/report.json` e negli adiacenti log e file validati. L'avvio fino a server pronto misura 2,355 / 2,253 / 2,138 s per A/B/C.

## P9 · Conferma dello sweep con processi separati

Due giri in ordine inverso a ciascun chunk. Prefisso da 2048 token, zero decode, `--repetitions 1` per processo. L'anticipo è attivo in C anche con pagine già calde per misurare il candidato intero. Lo stato iniziale delle pagine resta non controllato. In assenza di passi decode, i candidati C classificano soltanto dalle route confermate. L'uso effettivo delle feature MTP dopo un tool è osservato separatamente nella terna live.

| Chunk | Modalità | Giri 1 / 2, token/s | Mediana, token/s |
| ---: | --- | ---: | ---: |
| 512 | B | 169,86 / 175,41 | 172,64 |
| 512 | C, W=256 | 171,78 / 171,14 | 171,46 |
| 512 | C, W=384 | 171,92 / 171,68 | 171,80 |
| 512 | C, W=512 | 171,41 / 171,43 | 171,42 |
| 1024 | B | 200,74 / 201,54 | 201,14 |
| 1024 | C, W=120 | 198,24 / 194,38 | 196,31 |
| 1024 | C, W=512 | 199,44 / 193,89 | 196,67 |
| 1024 | C, W=768 | 198,69 / 197,33 | 198,01 |

A chunk 512, W=384 ha la mediana più alta fra i C ripetuti. Il divario fra le finestre è inferiore alla variazione fra i due B. A chunk 1024, W=768 ha la mediana più alta fra i C e resta sotto B in entrambi i giri. Il risultato dello screening P7 a chunk 512 favoriva W=32 fra i C, con A davanti. Nessuna finestra testata si qualifica come accelerazione del prefill. Per il read-ahead corrente il controllo senza predizione è la scelta misurata. W misura il riuso della classifica, alimentata da query apprese al massimo a +120. Raw in `.test-tmp/qwen4-mamba/P9-horizons.URO5Do/rates.tsv` e nei CSV e log affiancati.

Nel replay di copertura P3 il filtro per scadenza con staging limitato è la politica da tenere a confronto con prior e recency. A W=512, lo score MTP supera il classico nella simulazione pur restando al 4,26% dei miss pronti in tempo nel modello a 25 ms per layer. La piccola differenza rispetto a Mamba a feature mascherate e all'oracle indica quanto contano budget di copia e scadenza. La prova hardware del read-ahead buffered non convalida i tempi di ready del modello SSD→RAM→VRAM.

## Decisione e chiusura

Il profilo ordinario resta A. Nel confronto live A conclude prima di B e C nei due task brevi e nel task da 9306 token, sia dopo avvio con shard freddi sia con processo caldo. Il vantaggio end-to-end di C su B in alcuni campioni non ha un corrispondente vantaggio nell'append lungo. I dati sono screening a terne singole per fixture e non supportano intervalli precisi o p95 fra richieste di produzione. Anche il controllo D senza MTP e il read-ahead C nei due sweep non superano i rispettivi controlli in modo ripetibile.

Il branch conserva il port Mamba SSD-L e gli interruttori diagnostici. L'esecuzione hardware qualificata in questo report riguarda il drafter embedded e gli hint buffered su RTX 3090. Sidecar ufficiale, scheduler di staging VRAM con scadenze, nuove teste apprese oltre +120, fault sotto pressione concorrente e altri backend restano fuori da questa qualifica. I risultati simulati guidano la selezione di un futuro candidato. Non costituiscono una misura di speedup del runtime.

I comandi integrali delle prove finali sono nei `run.sh` di P6–P9. I risultati grezzi, i confronti numerici e le identità della build sono elencati con SHA-256 in `.test-tmp/qwen4-mamba/final-evidence.sha256`. I test dei contratti di memoria sono CPU. La parità dei fronti, l'oracle Q8, i task multi-step e il ripristino HTTP sono stati eseguiti su CUDA.

Rimossi 35 file usa e getta per 3.244.962.948 byte, con hash e percorsi in `.test-tmp/qwen4-mamba/removed-disposables.json`. Verificata anche la rimozione delle directory KV temporanee del replay. Restano circa 481 MiB di evidenza nello scratch. Gli artefatti più grandi sono i quattro eseguibili congelati P0 (circa 286 MiB), il Safetensors canonico e il pack di runtime (circa 48 MiB ciascuno). Servono a riprodurre le misure e la parità. Alla chiusura Linux riportava 405 GB liberi e il volume C del VHDX 19 GB.
