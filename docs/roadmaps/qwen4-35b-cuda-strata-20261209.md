# Roadmap CUDA per Qwen4-35B-A3B Q8_0 da Strata 0.2.29 e DS4

La [migrazione a Q8_0](qwen4-35b-q8-integration-20261209.md) definisce l'artefatto in uso. Il [rapporto Q8 CUDA](../performance/qwen4-35b/q8-cuda-20261209.md) registra la qualifica iniziale. I risultati T42 e M8 del Q6 riportati sotto sono storici e richiedono i binari Q6 archiviati.

**10 dicembre 2026 · Qualifica del profilo CUDA Q8.** L'obiettivo è ridurre il tempo alla prima risposta utile su RTX 3090 24 GiB durante avvio, nuovo prefill, edit e restore. Il controllo usa i due shard Unsloth `Q8_0`, Engram Q8_0 in `pread`, MTP di produzione disattivato e il [profilo CUDA standard](../../config/qwen4-35b-cuda-standard.env). Il controllo A/A, l'audit dei sorgenti e i risultati del bundle sono nel [registro del ciclo Q8](../performance/qwen4-35b/checkpoint-cuda-20261210.md).

Il primo confronto riguarda **prefill a freddo e salvataggio/ripresa delle conversazioni**. Nel decode la prima domanda è se il nuovo MTP riduca il tempo per token *confermato* sul Q8 dopo aver qualificato il verifier. DFlash2 dipende dalla stessa verifica.

| Priorità | Lavoro | Metrica che decide |
| --- | --- | --- |
| P0 | [T00 baseline](#t00), [T01 frontiere](#t01), [T02 copie e persistenza](#t02) | TTFT del turno nuovo e ripreso, pausa visibile di salvataggio, pubblicazione nella cache e durabilità del park |
| P0 | [T03 prefill e alimentazione degli esperti](#t03) | Secondi al primo token con prefisso inedito, byte effettivi SSD e PCIe |
| P1 | [T04 decode ordinario](#t04), [T05 QSA lungo](#t05) | Latenza inter-token p50/p95, tempo di append e decode con contesto effettivamente popolato |
| P1 | [T06 nuovo MTP](#t06), poi [T07 lookup e DFlash2](#t07) | Token confermati/s, latenza di chat, edit e tool, costo di prefill del drafter |
| P2 | [T08 avvio, cambio modello e richieste concorrenti](#t08) | Avvio → primo contenuto, ripresa dopo vision, p95 per richiesta con due client |
| P3 | Trasferimento ai modelli secondari | A/B e gate indipendenti per famiglia e modalità di residenza |

## 1. Fonti e limiti del confronto

- **Strata.** Tag `v0.2.29`, commit `3f72fa282604d2405e00a73c928c5076bc0c0df0`, pubblicato l'8 dicembre. Il pacchetto NVIDIA Qwen4 è `strata-q4-lite` **0.1.77**. Contiene `strata` compilato con geometria `q4_lite` per i GGUF e `strata-q4-lite` per i tre build in formato `.strata` (Compact, Balanced e Ultra). I riferimenti sotto a `engine/src/core`, `program` e `prefill` riguardano il primo percorso. Quelli a `engine/src/q4lite` richiedono un controllo esplicito di formato e hardware. [Release NVIDIA](https://github.com/Niko1221/Strata/releases/tag/v0.2.29) · [Selezione del programma](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/terminal/strata_control/qwen4_family.py)
- **Novità della release.** Il draft MTP aggiornato il 7 dicembre e l'opzione DFlash2 sono le due varianti da qualificare sul trunk Q8. Strata riporta, su **RTX PRO 6000, UD-Q4_K_XL**, 385 → 414 tok/s passando dal vecchio al nuovo MTP su sei prompt. In un confronto separato sul pacchetto 0.1.77, nuovo MTP → DFlash2 dà 412 → 487 tok/s. La tabella più ampia di DFlash2 usa il MTP precedente, 0.1.76. Chat libera ed edit possono avere vincitori diversi. [Risultati e protocolli della release](https://github.com/Niko1221/Strata/releases/tag/v0.2.29) · [Revisione Qwen dei pesi MTP](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d)
- **Tecniche già presenti nel tag.** Checkpoint asincroni, cache dei prefissi, pianificazione del prefill e lookup hanno valore indipendente dal cambio del drafter. Anche il bundle NVIDIA FAST risale all'engine 0.1.76. Su RTX 3090, Strata misurò +25% nel prefill 4K del **Compact**, con CUDA 13 e possibili differenze di output. La 3090 è la stessa famiglia hardware del target locale, ma formato, budget e contratto numerico cambiano. Occorre isolare le singole tecniche. [Aggiornamento 0.1.76](https://github.com/Niko1221/Strata/releases/tag/v0.2.28)
- **DS4.** Audit statico sul branch `feature/qwen4-35b`, HEAD `3531f716216aeadbaeca0fcd26a7e66b25137354`, inclusi i report M8 e l'harness HTTP presenti nel working tree. Il [profilo CUDA standard](../../config/qwen4-35b-cuda-standard.env) contiene già ring di prefill, cache a livelli, decode graphs e KV streaming. I risultati storici sotto provengono dalle revisioni e configurazioni indicate nei singoli report.
- **DS4 di antirez.** Il ciclo corrente confronta `68112aaa8e8edefd8657d7f7a648c8f98666ed12`. I profili Qwen4 upstream Q4_K routed e BF16 usano formati, dispatch e costi di trasferimento propri. Annotare i simboli esaminati e la copertura effettiva nella scheda di ogni intervento. [Qwen4 upstream](https://github.com/antirez/ds4/blob/68112aaa8e8edefd8657d7f7a648c8f98666ed12/docs/QWEN4_35B.md)
- **Riferimenti numerici.** Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e` definisce GDN, QSA, HC e routing del trunk. Il suo forward pubblico ignora i pesi MTP. Per NextN usare anche `graph_mtp` di llama.cpp `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`. Per i dot quantizzati controllare `ggml/src/ggml-cuda/mmvq.cu` e `mmq.cu`: la quantizzazione delle attivazioni cambia il punto di arrotondamento. La fixture GGUF su CPU è l'oracle indipendente disponibile. La cattura BF16 dell'intero modello resta aperta. [Transformers Qwen4](https://github.com/huggingface/transformers/blob/a190db5d34ade1d6c52fbd6dbfa975f5e461b67e/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) · [Grafo llama.cpp](https://github.com/ggml-org/llama.cpp/blob/a4e5552dbbb8128d5a3335b7dafba40a45a24eac/src/models/qwen4exp.cpp) · [Manifest e oracle locali](../diagnostics/qwen4-35b-oracles.md)

## 2. Baseline e gate comuni

| Evidenza già misurata in DS4 | Implicazione per il piano |
| --- | --- |
| T42, 1.928 token in ingresso, 64 generati, hybrid 20 GiB, chunk 512, MTP off. Nelle cinque coppie con llama.cpp, DS4 passa da **13,39 a 6,93 s** di TTFT fra processo nuovo e pesi caldi. Prefill **144,54 → 279,26 tok/s**, decode **49,25 → 54,98 tok/s**. La page cache WSL resta attiva fra le coppie. | Misurare separatamente caricamento, primo prefill, eventuale hit di prefisso e decode. Il chunk di questa serie differisce dal 2048 del profilo standard. [Qualificazione RTX 3090](../performance/qwen4-35b/m8-qualification.md) |
| Richiesta agentica 35, **15,40 s cumulativi per nove scritture**. Un checkpoint di conversazione a 81.920 token servì la richiesta 36. Dopo compattazione, la 37 aveva un prefisso di sistema di 86 token e riusò zero KV. | Distinguere il costo cumulativo dalla parte sul percorso critico. Misurare il checkpoint al confine realmente necessario dopo l'edit o la compattazione. [Audit della compattazione](../performance/qwen4-35b/m8-qualification.md#audit-della-cache-durante-la-compattazione) |
| T41, sotto pressione con 4 GiB di esperti in VRAM, il tier RAM da 8 GiB abbassa le letture SSD da **51,92 a 3,46 MiB/token**. Il traffico H2D resta **51,92 MiB/token** in entrambi i profili. | Attribuire gli stalli al collegamento che li produce. Documentare la negoziazione PCIe sotto carico a ogni A/B. [Matrice memoria e I/O](../performance/qwen4-35b/memory-hierarchy.md) |

<a id="t00"></a>

### T00 · Congelare e riprodurre

- [ ] Fissare commit e diff, hash dei binari e dei due shard Q8, projector e drafter se attivi, driver/toolkit, clock/potenza, RAM disponibile, cache del filesystem, budget GPU/host, contesto allocato, chunk, sampler e ID del prompt. Misurare il profilo standard come baseline corrente. Usare [ds4-bench](../../ds4_bench.c), [il probe del performance harness](../../tools/perf_harness.py) e [l'harness HTTP AB/BA](../../tools/bench_qwen4_http.py).
- [ ] Congelare una sessione breve, prompt inediti da 2K/8K/32K, append di pochi token, edit dell'ultimo turno e compattazione con branch e ritorno da tool. Per ciascuno distinguere nuovo processo, pesi caldi con prefisso inedito, hit residente e restore da disco dopo riavvio. Usare gli stessi ID di ingresso e lo stesso numero di token confermati. Per vision fissare anche media, ordine e projector.
- [ ] Profilare una volta per attribuire gli stalli, poi misurare senza profiler. Alternare A/B e B/A con almeno cinque coppie e riportare dispersione. Per il p95 raccogliere un numero adeguato di richieste o intervalli e indicare il numero di osservazioni. Registrare avvio → ready, invio → primo delta SSE e → primo contenuto visibile, prefill dei soli token nuovi, inter-token, fine HTTP, save/restore e picchi VRAM/RAM pinned. Un hit riporta anche token ripristinati e token ricalcolati.
- [ ] Prima di ogni intervento compilare nel relativo report revisione e percorsi Strata, Transformers, llama.cpp/ggml, antirez/ds4 e DS4 locale, guard realmente attivo, divergenza osservata, alternative e criterio congelato. Confrontare prima gli stessi tensori, token e stato iniziale. Ripetere poi [il gate indipendente Q8](../../tests/test_qwen4_35b_live.py) e il percorso HTTP/agentico interessato. Per scheduling e storage esigere identità di ID, stati autorevoli e 248.320 logit alle frontiere abbinate. Per aritmetica usare l'[oracle isolato sui pesi Q8 reali](../diagnostics/qwen4-35b-q8-migration.md) e le sue soglie congelate. Una nuova discrepanza apre un nuovo audit.

#### T00.1 · Preparare un controllo riproducibile

I comandi sono per Bash nella radice del checkout Linux. Conservare una copia dei binari A prima di compilare B. Verificare i due shard con il [manifest Q8](../diagnostics/qwen4-35b-q8-manifest.json) e annotare che una lettura integrale per l'hash può scaldare la page cache. Per le misure di processo nuovo conservare il protocollo WSL di T42.

```bash
set -euo pipefail
model=gguf/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
ple=gguf/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf
test -r "$model" && test -r "$ple"
mkdir -p .test-tmp/qwen4-strata
run_dir=$(mktemp -d .test-tmp/qwen4-strata/T00.XXXXXX)
git rev-parse HEAD > "$run_dir/revision.txt"
git status --short > "$run_dir/worktree.txt"
git diff --binary > "$run_dir/working.patch"
sha256sum "$model" "$ple" > "$run_dir/shards.sha256"
make CUDA_ARCH=sm_86 ds4 ds4-bench ds4-server tests/test_qwen4_cuda
mkdir "$run_dir/A"
cp ds4 ds4-bench ds4-server "$run_dir/A/"
sha256sum "$run_dir"/A/* > "$run_dir/binaries.sha256"
set -a
source config/qwen4-35b-cuda-standard.env
set +a
export DS4_QWEN4_ENGRAM_MODE=pread
python3 tests/test_qwen4_35b_live.py --ds4 "$run_dir/A/ds4" --model "$model" --sparse
```

Il test usa gli ID congelati di llama.cpp, verifica la tokenizzazione, due token greedy del caso italiano e confronta i 248.320 logit FP32 fra quattro modalità locali di storage sul prompt corto. Con `--sparse` aggiunge il primo token del caso da 2.856 token in modalità `pread`. Imposta `--no-mtp` e configura il ring per ciascun braccio. Per provare un nuovo dispatch, identificare nel report quale chiamata l'ha attraversato. Restano da verificare continuazioni lunghe, stati interni del verifier, resume e protocolli di streaming. [Gate CLI e definizione dei bracci](../../tests/test_qwen4_35b_live.py)

Per una prima scomposizione per fase usare un processo dedicato. Il comando misura 2.048 token. Ripeterlo con `DS4_QWEN4_TIMING=2` solo per il profilo diagnostico. Il successivo controllo HTTP ha prompt, lunghezze e punti di misura distinti.

```bash
DS4_BENCH_TIER_DECODE=1 DS4_BENCH_DECODE_TIMES=1 \
"$run_dir/A/ds4-bench" --cuda -m "$model" --prompt-file speed-bench/promessi_sposi.txt \
  --ctx-start 2048 --ctx-max 2048 --ctx-alloc 4096 --prefill-chunk 2048 \
  --gen-tokens 64 --repetitions 2 > "$run_dir/bench.txt" 2> "$run_dir/bench.log"
```

Preparare `$run_dir/engines.json` nel formato illustrato sotto. Sostituire i due percorsi dei binari con quelli delle build congelate. Per A/A possono coincidere. Nel successivo A/B fissare lo stesso ambiente e variare solo la build o il parametro dell'esperimento. L'harness aggiunge host e porta da sé e richiede una directory di output nuova. Se disponibile, la configurazione storica `.test-tmp/qwen4-m8/t42-engines.json` riproduce il confronto esterno con llama.cpp. Per attribuire un guadagno interno servono due bracci DS4.

```json
{
  "baseline": {
    "command": ["/percorso/build-A/ds4-server", "--cuda", "-m", "gguf/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", "--ctx", "4096", "--prefill-chunk", "2048", "--no-mtp", "--memory-mode", "hybrid", "--vram-budget", "20GB"]
  },
  "candidate": {
    "command": ["/percorso/build-B/ds4-server", "--cuda", "-m", "gguf/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", "--ctx", "4096", "--prefill-chunk", "2048", "--no-mtp", "--memory-mode", "hybrid", "--vram-budget", "20GB"]
  }
}
```

```bash
python3 tools/bench_qwen4_http.py --engines "$run_dir/engines.json" \
  --prompt-file speed-bench/promessi_sposi.txt --pairs 5 --output "$run_dir/http"
```

Leggere `report.json`, ogni `server.log` e `gpu.csv`. Il programma alterna AB/BA e usa **due prompt diversi** nello stesso processo. Il primo inizia con `Chapter`, il secondo con `Volume`. Controllare i contatori di prefisso prima di attribuire la differenza ai pesi caldi. `--prompt-chars` limita caratteri, quindi costruire e tokenizzare le fixture da 8K/32K a parte. Usare `"--kv-disk-dir", "{kv_dir}"` per i checkpoint usa e getta. La directory è privata per braccio, sopravvive al riavvio interno e viene eliminata dopo l’arresto del server. Per prove che richiedono l’hash dei checkpoint salvare solo i campioni necessari. Alla chiusura del lavoro applicare le [regole per i file temporanei](../../AGENTS.md#temporary-artifacts-and-closeout).

Per edit e restore usare `--replay-file` con una lista ordinata di passi `{ "phase": "restore", "restart": true, "min_cached_tokens": 512, "payload": { "messages": [...] } }` e `--strict` se il confronto richiede stessa usage e stesso output. Gli argomenti `--kv-disk-dir {run_dir}/kv` e `--diagnostics-jsonl {run_dir}/diagnostics.jsonl` tengono file e tracce privati per campione e li conservano fra i riavvii del campione stesso. Per il restore su disco verificare anche `disk_cached_tokens` nel JSONL. `report.json` conserva richieste, digest dei binari, tempi per fase, distribuzioni e I/O esposto dal processo Linux.

#### T00.2 · Definire i casi e leggere le misure

| Caso da conservare | Preparazione e cronometro | Controllo che rende utilizzabile il risultato |
| --- | --- | --- |
| Prima risposta | Processo nuovo, prompt assente dalla sua cache. Misurare avvio → ready e invio → primo contenuto, anche come somma sullo stesso campione. | Conservare input ID, token nuovi, token in cache, completion count e motivo di stop. Annotare la condizione della page cache del sistema. |
| Pesi caldi | Stesso processo, stessa classe di lunghezza, prefisso diverso. | Confrontare i due bracci sullo stesso secondo prompt. Un hit riporta la sua lunghezza e passa nella serie appropriata. |
| Ripresa | Congelare prefisso P, append S e output greedy. Rigenerare P+S, poi provare frontiera residente e riavvio con restore da disco. | Per ciascun braccio verificare posizione realmente montata, token ricalcolati e continuazione. Ripetere dopo un edit. |
| Tool ed edit | Congelare messaggi, template, strumenti, schema, thinking e `call_id` di input. Prevedere testo copiabile e un caso poco ripetitivo. | Registrare timestamp del primo contenuto o del primo argomento tool utile, chiusura del tool e risposta finale. |
| Profilo GPU | Una replica diagnostica con contatori ed eventi CUDA posizionati sulle dipendenze esistenti, poi la stessa coppia senza profiling. | Gli intervalli su stream diversi possono sovrapporsi. Il tempo esposto è quello che ritarda il consumatore o il client. |

Il TTFT HTTP dell'harness scatta sul primo `delta.content` non vuoto. `tokens_after_first_per_second` usa `(completion_tokens - 1)/(fine HTTP - primo contenuto)`. Un delta SSE può contenere più token. Per ITL dei token, strumenti e reasoning aggiungere, se servono, timestamp nel punto di commit e nel client che interpreta gli eventi. Salvare i risultati per coppia prima delle mediane, includere errori e timeout nei conteggi e distinguere una risposta corta per EOS da una con 64 token effettivi. Prendere la dispersione A/A come riferimento del rumore per la stessa metrica.

**Dipendenze operative.** T00 abilita tutte le misure. T01 e T02 possono usare lo stesso replay, ma eseguire un confronto con policy di cattura fissa per T02. T03, T04 e T05 hanno controlli target-only indipendenti. T06 qualifica un prefisso commesso e la profondità del verifier. T07 può sviluppare lookup e drafter offline durante T06, ma può misurarli end-to-end soltanto alle profondità già qualificate. T08 può usare da subito il controllo senza drafting. Il bundle finale confronta la combinazione scelta con la build A originale.

## 3. Sequenza degli esperimenti Qwen4

<a id="t01"></a>

### T01 · Salvare il prefisso che il turno successivo potrà riusare

Strata protegge la radice della conversazione, sceglie i checkpoint periodici su una griglia ancorata al prefisso ripristinato e può conservare una frontiera vicino alla coda a fine chunk. Ha anche un confine opzionale prima dell'ultimo messaggio corto. Quest'ultimo fu provato su Flash Next, con soglie 8.192/1.024 e vincoli di topologia. DS4 dispone già di frontiere di sistema, conversazione e skill in `ds4_server.c` e di motivi di persistenza in `ds4_kvstore.h`. [Griglia Strata](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/include/strata/core/prompt_checkpoint_grid.hpp) · [Confine messaggio](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/docs/MESSAGE_BOUNDARY_CACHE.md) · [Frontiera di coda](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/docs/PROMPT_CACHE_TAIL.md)

- [ ] Riprodurre il turno invariato, edit dell'ultima domanda, storia compattata e ritorno di skill. Registrare motivo, slot, posizione, identità del prefisso, byte e tempo per ogni cattura e restore. Ricostruire gli anchor realmente disponibili per i quattro prefill a freddo ancora aperti nel report M8.
- [ ] A parità di budget confrontare policy attuale, radice protetta con coda espellibile e confine esatto prima della divergenza. Deduplicare confini coincidenti. Per GDN e history PLE occorre lo stato al token richiesto: troncare il KV di una frontiera successiva è insufficiente.
- [ ] **Uscita.** Riduzione del TTFT del turno modificato o ripreso che ripaghi il costo aggiunto al primo turno. Verificare anche prefisso corto, secondo ramo concorrente, immagini diverse con testo uguale e restore dopo riavvio. Verificare l'identità della continuazione con replay integrale.

#### T01.1 · Ricostruire una decisione della cache

1. Partire dalla preparazione del prompt e da `ensure_resident_system_frontier` in `ds4_server.c`. Seguire `server_session_sync`, `resident_kv_frontier_capture` e `resident_kv_frontier_restore`. Annotare per evento slot, richiesta, ragione, lunghezza del sistema, lunghezza live, prefisso comune e posizione esatta della cattura. Distinguere il rimpiazzo dello slot dall'eviction del file su disco.
2. Sul disco seguire `ds4_kvstore_chat_anchor_pos`, `ds4_kvstore_continued_store_target`, `ds4_kvstore_find_text_prefix` e `ds4_kvstore_try_load_text`. La chiave del file usa il prefisso testuale renderizzato. Conservare anche gli ID: dopo la ricerca per byte, verificare gli ID e il confine effettivamente caricati. Tracciare l'esito di un candidato incompatibile fino alla scelta successiva o al prefill.
3. Eseguire prima un **replay delle decisioni** sul log M8, o su un nuovo log che riproduca i confini. Per le richieste 35–37 controllare nell'ordine scritture, frontiera da 81.920 token, nuovo sistema di 86 token e soglie in vigore. Per le richieste 107/113/114/119 ricostruire creazione, sostituzione, ultima lettura ed eviction. Se il log manca di una transizione, registrare il dato mancante e catturarlo nel replay. [Fixture dell'audit](../../agent/tests/test_server_audit.py)

#### T01.2 · Sperimentare una sola politica alla volta

| Variante | Cambiamento minimo | Caso che può smentirla |
| --- | --- | --- |
| Radice | Proteggere entro il budget una frontiera prodotta al termine del sistema che il renderer considera condivisibile. Valutare i sistemi corti misurando anche il costo fisso del loro stato GDN. | Conversazioni con sistemi tutti diversi. Contare byte immobilizzati ed eviction di frontiere con più hit. |
| Coda | Scegliere al massimo una cattura già raggiunta a fine chunk vicino alla fine del prompt e deduplicarla se coincide con quella periodica. | Prompt nuovo seguito da nessun edit. L'intero costo di cattura grava sulla prima richiesta. |
| Confine messaggio | Ottenere l'offset dal rendering effettivo, verificare gli ID fino a quel punto e quantificare il costo di spezzare un chunk. | Ultimo messaggio lungo, prompt multimodale o tool con rendering canonico diverso dall'output originale. |

Costruire due rami `P+A` e `P+B`, con P identico, e una terza richiesta con una modifica *dentro* P. Per il primo edit attendersi come massimo una frontiera valida fino a P. Per il secondo il massimo precede il token modificato. Registrare posizione selezionata e numero di token riprocessati. Raddoppiare lo scenario con tool e immagine diversa a parità di testo. Il writer della cache testuale ha già guard per lo stato vision: nell'arm vision verificare il fallback o la frontiera multimodale ammessa. Proteggere il binding fra media e stato. Il controllo greedy riparte dal medesimo prefisso renderizzato.

**Decisione economica.** Sommare, sull'intero workflow abbinato, il costo esposto delle nuove capture e la latenza effettiva dei restore. Confrontare con il tempo di riprefill evitato. Per esempio, un taglio di 2 s al turno ripreso che costa 3 s sul primo invio perde 1 s in quel workflow. Riportare comunque le due latenze separatamente. Per il controllo di policy usare i test interni `test_resident_system_frontier_matches_shared_prompt_only`, `test_kv_cache_continued_uses_aligned_frontiers` e il replay HTTP con riavvio. [Ricerca e validazione del prefisso](../../ds4_kvstore.c)

<a id="t02"></a>

### T02 · Ridurre la pausa di capture, scrittura e restore

In Strata `conversation_checkpoint_save` può mettere in staging lo stato GDN. Per il park KV esiste un percorso distinto con copia D2D, eventi e due buffer pinned da 4 MiB. Il writer su disco può consumare il KV per segmenti mentre la sorgente resta stabile. Il test di concorrenza forza il riuso dello staging fra due salvataggi. DS4 deve conservare il proprio formato, le identità e le semantiche di commit di cache, skill e lifecycle. [Snapshot e contratti di copia](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/include/strata/core/conversation_snapshot.hpp) · [Test della race](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/core/conversation_ckpt_race_test.cpp) · [Persistenza Strata](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/core/conversation_file.cpp)

- [ ] Cronometrare in `kv_cache_store_live_prefix_text`, `agent_context_checkpoint_save` e nel lettore DS4 la cattura GPU, D2H, serializzazione, verifica, scrittura, pubblicazione e H2D. Per il park misurare anche il completamento del sync. Distinguere frontiera già residente, KV autorevole su host e stato disponibile solo sul device.
- [ ] Verificare quanto KV resta identico fra due capture. Strata usa `unchanged_tokens` solo se lo storage proviene dall'immagine effettivamente ripristinata e tiene conto di ogni successiva riscrittura. Provare il riuso dei segmenti in RAM con identità dell'immagine e prima posizione modificata, includendo il caso di due branch con gli stessi token iniziali. Contare i byte di copia evitati.
- [ ] A/B in due passi. Prima leggere solo i segmenti autorevoli necessari, mantenendo payload e confini. Poi confrontare writer sincrono con una coda limitata in byte che possieda uno snapshot immutabile. Per il park, provare D2D + D2H a blocchi solo con margine VRAM sufficiente. Un checkpoint richiesto esplicitamente dà conferma al livello di durabilità previsto dal chiamante.
- [ ] **Uscita.** Misurare pausa p95, tempo fino a durabilità, MiB/s, picco pinned, restore → primo token e ITL della richiesta sovrapposta. Verificare due save ravvicinati, cancel/evict durante la copia, scrittura interrotta, file troncato e lettura dei checkpoint precedenti. Il restore deve lasciare utilizzabile l'ultimo checkpoint valido. Ripetere il ciclo annidato con l'[audit del server](../../tools/server_audit.py).

#### T02.1 · Trovare la copia ridondante prima di introdurre un worker

| Entrata in DS4 | Percorso attuale da tracciare | Primo A/B utile |
| --- | --- | --- |
| Cache testuale su disco | `kv_cache_store_live_prefix_text` prende il lock di inferenza e poi `kv_mu`. Il controllo A sul 35B produce un file di staging, poi `ds4_session_write_staged_payload` lo rilegge per il file finale. | Usare `kv_store_total_ms` per includere lo staging iniziale. Il candidato scrive una volta sul temporaneo finale sotto gli stessi lock. Verificare byte previsti/scritti, trailer, budget ed errori prima di cambiare l'asincronia. |
| Snapshot residente o skill | `resident_kv_frontier_capture` distingue stato request-local e payload completo. `agent_context_checkpoint_save` salva sotto lock di inferenza, completa il file e associa il checkpoint al contesto della skill. | Cronometrare copia e tempo sotto lock. Provare due livelli di skill, restore del genitore e secondo giro con uno slot riusato. Un'immagine compatta richiede il suo stato di base ancora disponibile. |
| Park/resume lifecycle | `ds4_checkpoint_seal` e il lifecycle verificano identità, contenuto e transizione sul filesystem. Questo percorso ha un contratto di persistenza proprio, con sincronizzazione del file e della directory nei punti previsti. | Misurare park → rilascio risorse, fine commit e resume → primo token. Riavviare il processo e ripetere su un file scritto dalla build precedente. |

Nel kvstore la pubblicazione visibile passa per `fflush`, chiusura e `rename`. Chiamare quella metrica **tempo fino alla pubblicazione**. Riservare **durabilità** alla frontiera in cui il percorso garantisce anche il sync richiesto. Per una scrittura esistente di soli metadati misurare il ramo trailer separatamente. `qwen4_session_save_payload` controlla posizione e identità, serializza token, logits, stati lineari e history, KV e indexer per layer, history PLE ed eventuale stato della cache. Con NextN attivo, `mtp_rows` ha la propria frontiera. Riutilizzare le funzioni di sizing/serializzazione e controllare il numero di byte prima della pubblicazione. [Writer kvstore](../../ds4_kvstore.c) · [Envelope del lifecycle](../../ds4_checkpoint.c)

#### T02.2 · Proprietà dei buffer e comportamento al guasto

1. Sotto protezione della sessione fissare posizione, identità, generazione, token, trailer e sorgente di ogni segmento. Prima di leggere il mirror KV passare dai confini logici esistenti, compreso `kv_publish_append` per l'append differito. Contare per segmento dimensione logica, byte realmente copiati e provenienza RAM/VRAM.
2. Liberare il lock di inferenza solo quando il worker possiede byte immutabili o un buffer con durata garantita fino all'evento di copia. I callback dei trailer possono riferirsi allo slot attivo: catturarne il contenuto o garantirne esplicitamente la durata. Evitare di trattenere `kv_mu` mentre si attende un thread che deve acquisirlo per pubblicare.
3. Consentire il riuso dello staging dopo il completamento del produttore e dell'ultimo consumatore. Per due scritture sulla stessa chiave assegnare temporanei distinti o serializzare per chiave: il nome attuale contiene il PID e presuppone l'ordine del writer attuale. Un completamento tardivo deve rispettare l'ordine delle generazioni. La directory visibile e l'indice devono concordare.
4. Saturare la coda in un test. Fissare budget in **byte** per staging host e device, contabilizzare in-flight e misurare la backpressure. Un save obbligatorio può attendere o seguire il percorso sincrono. Una cattura opportunistica può essere omessa solo se il chiamante già tollera il miss. Distinguere in coda, snapshot acquisito, pubblicato e fallito nei risultati del test.
5. Iniettare errore o cancellazione dopo staging, durante la scrittura, prima del rename e durante lo shutdown. Verificare vecchio file leggibile, temporanei liberati, buffer restituiti e ordine del tool replay. Al caricamento confrontare token e logits con la sessione salvata, poi generare ancora alcuni token. Vecchio writer → nuovo reader è una prova separata dal round trip nuovo → nuovo.

**Prove già disponibili.** `tests/test_agentic_checkpoint.c` seleziona il ramo 35B dal descrittore e controlla park/resume, checkpoint portabile e rifiuto di identità incompatibile. Per un giro rapido usare un ciclo, poi ripetere la serie T45 da 100. `tests/test_qwen4_checkpoint_replay.py` avvia oggi il server con `--mtp`: per usarne lo scenario sul 35B creare un braccio target-only esplicito, conservando il caso MTP originario. La simulazione di doppio writer e la misura di pubblicazione richiedono copertura aggiuntiva quando si introduce la coda.

```bash
make CUDA_ARCH=sm_86 tests/test_agentic_checkpoint ds4_server_test
./ds4_server_test
DS4_TEST_MTP= DS4_TEST_MODEL="$model" DS4_AGENTIC_FAST=1 DS4_QWEN4_PARK_CYCLES=1 ./tests/test_agentic_checkpoint
DS4_TEST_MTP= DS4_TEST_MODEL="$model" DS4_AGENTIC_FAST=1 DS4_QWEN4_PARK_CYCLES=100 ./tests/test_agentic_checkpoint
```

<a id="t03"></a>

### T03 · Scegliere chunk e trasferimenti per il prefill del Q8

Il planner Strata stima insieme chunk, spazio preso in prestito dalla cache esperti, ring, velocità H2D/SSD e capacità della page cache. Nel percorso `routed_stream` il produttore può saltare una copia ancora in coda quando il router ha già provato che nessun token usa quell'esperto. La regola upstream riguarda le copie dall'arena pinned e conserva l'ordine dei lavori già assegnati allo stager. DS4 ha già ring asincrono, classifica `recent128` e recupero dei miss. [Planner Strata](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/include/strata/program/prefill_plan.hpp) · [Regola e limiti del ring](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/include/strata/prefill/routed_stream.hpp) · [Streaming Q6 già qualificato](../performance/qwen4-35b/q6-streaming.md)

- [ ] Su `ds4_qwen4_ring.cuh`, `ds4_qwen4_transfer.cuh` e `ds4_qwen4_tuning.cuh` tracciare per chunk esperti richiesti, anticipati, inutilizzati e già residenti, queue depth, attesa di compute e byte fisici. Provare 512/1024/2048, il primo chunk e il cambio dominio, in hybrid 20 GiB e nel profilo sotto pressione T41.
- [ ] Confrontare prima la scelta del chunk a ring fisso. Solo se il trace mostra copie inutili esposte, provare profondità limitata e pubblicazione degli ID routed, conservando gli hit e la precedenza dei trasferimenti richiesti. Tenere distinto l'effetto sul primo decode delle eviction avvenute in prefill.
- [ ] Se il profilo caldo resta dominato dal calcolo MoE, provare il raggruppamento delle righe per esperto e la selezione del kernel per numero di righe effettive. In Strata `prefill.cpp:wmma_down_type` il percorso grouped FP16 ammette Q6_K con `STRATA_Q6K_EXPERTS`. `moe_fused_iq.cu` distingue ammissione Q8_0 per gate/up e down, architettura CUDA e aspetto della tile. Verificare quale wrapper ammette tutti e tre i tensori Q8_0 sul 35B Ampere prima di trasferire il raggruppamento. Conservare router FP32 e ordine di riduzione delle otto route. Il Compact `S8_K` e i dot ggml Q8_0 × Q8_1 richiedono esperimenti numerici propri. [Prefill Strata](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/prefill/prefill.cpp) · [Esperimenti Q8 DS4](../performance/qwen4-35b/q8-cuda-20261209.md)
- [ ] **Uscita.** Profilare di nuovo e verificare TTFT a freddo, prefill caldo, append breve e ITL dei primi 64 token. Per il cambio di scheduling ripetere anche il replay misto prefill/decode, con pressione sulla cache e frontiera sparse. [Harness di replay](../../tests/test_qwen4_prefill.c)

#### T03.1 · Capire cosa attraversa davvero PCIe

1. Partire da `ds4_gpu_qwen4_moe_prefill_ring_tensor`. Il ring esistente accetta la cache a livelli, `T > 8` e liste/count compatibili con la route corrente. Restituisce `-1` quando il chiamante deve usare il fallback, `0` per errore e `1` a lavoro completato. Tracciare il ramo scelto e mantenere il significato dei tre esiti. Il dimensionamento usa i byte reali di gate/up/down e due buffer. Un gruppo composto quasi tutto da hit può entrare in una sola onda.
2. Separare **trasferimenti richiesti** e **anticipazioni**. Il percorso ordinario ha già `uses[e]` a disposizione e filtra gli esperti inutilizzati. `ds4_gpu_qwen4_moe_prefill_ahead` è invece opzionale, ha un minimo predefinito di 1024 righe e usa `ring_last_routes` per anticipare i primi gruppi. Al primo chunk freddo può uscire senza copia. Contare `ahead_groups`, `ahead_bytes` e `unrouted_bytes` insieme a byte richiesti non anticipati. Aggiungere i contatori mancanti alla sola build diagnostica. Se l'anticipazione è spenta e il ring ordinario filtra già tutto, archiviare quel ramo della proposta Strata.
3. Eseguire uno sweep a chunk fisso per braccio su prompt identici. Per ciascun layer aggregare la distribuzione di token per esperto, hit di tutte e tre le matrici, sorgente di ogni miss (RAM o SSD), byte H2D e tempo in cui la GPU aspetta. Separare primo chunk, chunk centrale, ultimo parziale e primo decode. Registrare anche la politica residenti e gli eventuali profili di routing caricati: `profile_preload` può inizializzare A e B con working set diversi.
4. Se il problema è I/O, stimare per ogni chunk candidato byte NVMe letti, byte H2D, tempo compute ed eviction necessarie per il ring. Verificare su un secondo prompt che la scelta fatta sul primo riduca il TTFT. Un aumento del chunk può diminuire il numero di riletture e contemporaneamente espellere esperti utili al decode. Un miss predetto male deve conservare il percorso a domanda per l'esperto effettivamente scelto.

| Difetto da provocare | Test da eseguire sul gruppo |
| --- | --- |
| Anticipazione errata al cambio di dominio | Congelare i token di prosa e poi di codice. Confrontare con ahead off gli ID del router, le tre sorgenti usate, le copie inutili e i logit. |
| Slot riutilizzato troppo presto | Usare un budget ridotto, alternare gruppi sui due buffer e ritardare un consumatore nel test. Il produttore deve attendere `expert_group_consumed` per il buffer fisico. Verificare il contenuto consumato, inclusi gli esperti che cambiano slot fra layer. |
| Coda SSD con lavoro già assegnato | Indurre miss consecutivi senza tier RAM e una lettura fallita. Un annullamento di una copia futura deve rispettare l'ordine dello stager e liberare ogni prenotazione. Ripetere una richiesta sana dopo l'errore. |

#### T03.2 · Scegliere la variante di calcolo e il gate

Per un collo di bottiglia MoE a pesi caldi congelare una singola chiamata con input FP32, `selected`, pesi routing, liste per esperto e blocchi Q8_0 originali. Confrontare A/B dopo gate, up, SiLU×up, down e riduzione delle otto route. Includere un esperto molto popolare, molti esperti con una sola riga, ultimo gruppo parziale e contributo shared. Ricostruire gli output nell'ordine degli slot del token. Un diverso ordine di somma può cambiare un logit vicino al pareggio anche se ogni prodotto isolato coincide. Usare l'oracle GGUF con nove esperti reali e `T=1`/`T=40`, mantenendo `abs(actual-expected) <= 0.001 + 0.00005 * abs(expected)` per elemento. [Oracle su pesi reali](../../tests/qwen4_mixed_quant_oracle.c) · [Qualifica Q8](../performance/qwen4-35b/q8-cuda-20261209.md)

**Harness.** Eseguire `tests/test_qwen4_prefill --target-only "$model" speed-bench/promessi_sposi.txt 4096` per il 35B. La modalità predefinita con MTP serve al caso Flash. Il test confronta replay con la stessa partizione e riporta TV/KL del percorso seriale a forma diversa. Per un cambio di solo trasferimento confrontare anche i dump FP32 **fra build A e B alla stessa partizione**. Una differenza di forma va analizzata con il suo oracle. [Ring CUDA](../../ds4_qwen4_ring.cuh) · [Gate misto prefill/decode](../../tests/test_qwen4_prefill.c)

<a id="t04"></a>

### T04 · Decode senza drafter e costo dei miss MoE

Strata separa ammissione in VRAM e calcolo. Nel percorso Blackwell per `.strata` deduplica gli ID routed sul device e pubblica i puntatori effettivi dopo il trasferimento. Su Ampere verificare la tecnica con eventi e slab Q8_0 locali. Il kernel upstream prevede Blackwell e un diverso collegamento PCIe. In DS4 il riarmo del router durante il replay dei CUDA Graphs e la pipeline gate/up/down sono già stati verificati. [Staging degli esperti Strata](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/q4lite/q4_lru_bw.hpp) · [Cache esperti DS4](../performance/qwen4-35b/expert-cache.md)

- [ ] Misurare a T=1 per layer readback del router, tempo CPU esposto, miss, attesa H2D e replay effettivi con `ds4_qwen4_cuda.cuh` e `ds4_qwen4_residency.cuh`. Confrontare un layer con tutti gli esperti residenti e uno con eviction. Se restano readback inutili, provare risoluzione dei puntatori sul device per il primo caso, poi riempimento a domanda con la pipeline esistente per il secondo.
- [ ] Se domina il router, confrontare isolatamente la selezione warp per 256 esperti e top-8 di Strata con `ds4_qwen4_cuda.cuh::router`. Il percorso Strata `route_topk_logits` applica la softmax ai soli otto selezionati. DS4 calcola prima la softmax sui 256 logit. Provare per prima la sola organizzazione warp con l'ordine numerico DS4. Per la variante a otto esponenziali controllare pareggi, ID, pesi normalizzati e gate dell'esperto condiviso prima del gate a modello intero. [Router CUDA Strata](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/kernels/cuda/native_router.cu) · [Test delle geometrie del router](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/tests/cuda/router_fast.cpp)
- [ ] **Uscita.** Stessi top-8, pesi, logits e ordine di commit del percorso eager anche al primo miss dopo un replay, cambio sessione, restore e reclaim per vision. Conservare la variante solo nelle condizioni in cui migliora ITL o tempo HTTP. Misurare a parte qualsiasi fusione aritmetica: T18 ha già provato combine+RMSNorm HC e overlap PLE senza guadagno stabile sul decode caldo.

#### T04.1 · Seguire un token attraverso il grafo

Seguire `qwen4_graph_decode_island` → `ds4_gpu_qwen4_router_topk_tensor` → `stage_experts_tiered` per gate/up → calcolo → staging down. `decode_async.acquire_route` può riusare i risultati del router. `decode_async_prefetch_misses` avvia già letture per i miss e anticipa down. La cache fa avanzare l'epoca e protegge le matrici selezionate prima della scelta delle vittime. `ds4_qwen4_ranks.cuh` mantiene indici di rimpiazzo CPU. Questi meccanismi vanno inclusi nel controllo A. [Staging e wrapper CUDA](../../ds4_qwen4_cuda.cuh) · [Rimpiazzo degli slot](../../ds4_qwen4_ranks.cuh)

1. Registrare per layer chiamate, readback realmente eseguiti, byte, durata della wait sul lato host, copie H2D, catture/replay del grafo e costo della scelta delle vittime. Confrontare eager, graph al primo token e graph riutilizzato. `DS4_QWEN4_TIMING` esclude le decode islands nel guard attuale: il run per-stage e quello che misura il beneficio dei grafi sono serie distinte. Usare contatori che dimostrino il replay effettivo nella seconda.
2. Creare due trace della stessa continuazione. Nel primo verificare dal mapping che tutte le matrici del layer siano residenti, nel secondo provocare un miss. Una percentuale del 100% sugli ultimi token indica solo hit delle route osservate. Per il percorso a soli puntatori device serve una garanzia per l'intero insieme ammesso o un test per ciascuna route.
3. Provare la risoluzione device in un solo layer o gruppo ammesso, con tabella distinta per gate/up/down e validità legata a engine, mappa pesi e generazione di residenza. Invalida prima della prossima lettura dopo eviction, riallocazione, reclaim, restore o cambio modello. Se il backend salta il readback, verificare come aggiornerà i contatori usati da `recent128` e dalla policy futura. Misurare un successivo tratto sotto pressione anche dopo un tratto con tutti hit.
4. Isolare la variante aritmetica del router in un altro A/B. Usare 256 logit FP32 con pareggi sulle posizioni 8/9, valori quasi uguali, picchi dominanti e una distribuzione piatta. Il codice locale risolve un pareggio scegliendo l'ID minore e rinormalizza i pesi selezionati. Un confronto su ID e pesi ordinati, shared gate e output MoE individua la prima differenza. Provare anche T=1, più token, e il controllo Flash con 512 esperti solo se il wrapper è condiviso.

**Controlli disponibili.** `DS4_TEST_QWEN4_GRAPH_BANKS=1 ./tests/test_qwen4_cuda` verifica i banchi del grafo, mentre `test_router` nella suite CUDA completa confronta fra l'altro la geometria 256/8. Aggiungere il caso esplicito T=1 con pareggi se si cambia la selezione. Misurare infine un turno HTTP lungo abbastanza da ammortizzare la cattura e un turno corto che ne paghi il costo. Un risparmio di kernel può scomparire quando il layer attende pesi su PCIe.

<a id="t05"></a>

### T05 · QSA a contesto lungo e memoria KV

- [ ] Provare sul solo prefill sparse la selezione Strata in due passate: uno score economico esclude i candidati lontani dalla soglia e il percorso preciso ricalcola la fascia ambigua. Upstream la limita al percorso tensor-core CUDA sm_80+ e prova pareggi e bound contro il **proprio** score a tre termini TF32. In DS4 la prima prova deve produrre gli stessi ID ordinati dell'indexer locale, anche al limite causale e con punteggi quasi uguali. Se il bound locale non è dimostrabile, mantenere la selezione completa. [Test e definizione del confronto](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/tests/prefill/qsa_two_pass_test.cpp)
- [ ] Come esperimento distinto, valutare crescita fisica del KV a indirizzi stabili e restituzione delle pagine agli esperti quando il contesto si accorcia. In Strata `KvElastic` scambia chunk con il tier esperti. In DS4 partire da `ds4_qwen4_kv.cuh` e dal mirror host già qualificato, con guard su VMM del driver/WSL, memoria disponibile e compatibilità dei grafi. Misurare capienza 128K con 2K token reali, poi 32K/128K effettivi, espansione, shrink e restore. [KV elastico Strata](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/q4lite/q4_kv_elastic.hpp)
- [ ] **Uscita.** TTFT, ITL e byte KV H2D per token, headroom restituita agli esperti e identità di K/V FP16, indici QSA e continuazione. Il replay DS4 con INT8/FP8 aveva gli stessi 16 ID greedy ma delta massimi dei logits di 1,49/2,98. Archiviare SealKV e le altre compressioni con perdita fra le ipotesi per un eventuale profilo di qualità distinto. [Risultati locali QSA e KV](../performance/qwen4-35b/cuda-optimization.md#replay-live-con-kv-quantizzati)

#### T05.1 · Trovare il primo indice che cambia

- In `qwen4_graph_attention_core` leggere `cpos0` (posizione assoluta della prima riga), `cT`, `n_blocks_after` e `g->k_blocks`. Il 35B Q8 conserva ratio 4 e budget 2.048 token, cioè 512 blocchi. Il codice entra nella coda sparse dalla posizione zero-based `(512 + 1) * 4 - 1 = 2051`. La richiesta con **2.052 token** è il primo prefisso che include quella riga. Eseguire almeno prefissi di 2.047/2.048/2.049/2.051/2.052/2.053 token, sia con il confine dentro un chunk sia con append di un token. Verificare che il numero di blocchi visibili dipenda dalla singola query.
- Percorso da strumentare: `ds4_gpu_qwen4_idx_score_tensor` → `qwen4_idx_select` → `ds4_gpu_qwen4_idx_expand_tensor` → attenzione con K/V. Catturare score di riferimento, blocchi selezionati per riga, token espansi con count e output dell'attenzione. Per 32K/128K scegliere alcune posizioni note, inclusa l'ultima, così il dump diagnostico resta limitato.
- Nel prototipo a due passate ogni candidato deve avere un intervallo giustificato attorno al suo score **per la matematica DS4**. Escluderlo solo se il suo estremo superiore è strettamente inferiore a una soglia inferiore già garantita per il K-esimo. Ricalcolare con il percorso preciso i casi di uguaglianza, le fasce sovrapposte e le righe per cui il bound non è disponibile. Conservare maschera causale e tie-break. Registrare quanti score sono ricalcolati e includere quel costo nella misura.
- Il test locale `test_idx_select` confronta anche il top-k come insieme. Per la sostituzione del dispatch catturare inoltre l'ordine passato a expand e i token letti a valle: una riduzione dell'attenzione può dipendere dall'ordine. Provare soglia con molti score uguali, pagina incompleta, blocco futuro con score molto alto e caso in cui tutta la fascia richieda ricalcolo. In caso di differenza salvare la prima query divergente e riprodurla fuori dal modello.

```bash
DS4_TEST_QWEN4_IDX_PREFILTER_ONLY=1 ./tests/test_qwen4_cuda
DS4_TEST_QWEN4_QSA_REGISTER_KEYS=1 ./tests/test_qwen4_cuda
python3 tests/test_qwen4_35b_live.py --model "$model" --sparse
```

#### T05.2 · Valutare il KV elastico senza cambiare precisione

`ds4_gpu_qwen4_kv_alloc` crea già due copie host logiche FP16 e un insieme limitato di slot device con mappe `page_slot`/`slot_page`. Ogni pagina logica ha quattro token. La proposta VMM riguarda la **capacità fisica** che si può restituire agli esperti. Quantificare prima i byte che il profilo attuale riserva davvero in più. Verificare appoggio del driver, granularità fisica e headroom per layer e sessione. Le pagine fisiche VMM e le pagine logiche QSA hanno unità diverse.

| Transizione | Proprietà da verificare prima di riutilizzare la memoria |
| --- | --- |
| Crescita oltre il confine fisico | Mapping e tabella GPU aggiornati prima del primo lettore. Su fallimento, la frontiera precedente resta leggibile o il runtime torna al percorso già qualificato prima di pubblicare lo stato. |
| Rewind nel mezzo di una pagina | `kv_truncate_cache` pubblica l'append pendente, invalida il prefetch dove serve e aggiorna le parti valide. Un append con token diversi deve sovrascrivere la coda del ramo precedente. |
| Shrink o rilascio agli esperti | Attendere gli eventi dell'ultimo consumatore, invalidare staging e mapping pertinenti, poi restituire byte al budget. Un replay CUDA deve vedere indirizzi e mapping validi lungo l'intera esecuzione. |
| Restore con K/V streamed | Verificare lettura logica su host, pagine residenti ricostruite e logits anche dopo il primo miss successivo. Provare un checkpoint precedente con target-only e righe NextN coerenti col reader attuale. |

Eseguire prima una prova con contesto allocato ampio e pochi token, poi il gate lungo con prompt realmente popolato. Riportare separatamente byte virtuali riservati, fisici mappati, byte RAM effettivi, page fault, KV trasferito e miss esperti. Fermare questa variante se il costo di map/unmap o le evizioni superano il tempo recuperato. [Implementazione KV attuale](../../ds4_qwen4_kv.cuh)

<a id="t06"></a>

### T06 · Qualificare il verifier e misurare il nuovo MTP

Nel pilot DS4 il NextN incorporato ha ridotto la latenza HTTP a caldo su due prompt, con vantaggi diversi per prosa e conteggio. Dopo alcuni rifiuti, ID e history PLE coincidevano mentre stati GDN e valori KV differivano. Quel pilot con il vecchio blocco 40 definisce il controllo per confrontare i nuovi pesi. Strata prepara per i GGUF Unsloth il drafter dal checkpoint Qwen fissato, tramite fetch dei tensori MTP, pack e runtime. La patch della sola coda di shard riguarda i GSQ-RCO. [Pilot DS4](../performance/qwen4-35b/mtp.md) · [Catena di preparazione e distinzione dei formati](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/terminal/strata_control/qwen4_family.py)

- [ ] In `ds4_session_qwen4_spec_cycle_inner` riprodurre T=1 contro le stesse righe del verifier da snapshot identico. Forzare accettazione completa, rifiuto alla prima e alla seconda proposta. Confrontare ogni stato commesso, storico conv/PLE, KV, QSA, quattro stream HC e logits successivi. Separare un errore di rollback da arrotondamento di un dispatch multi-riga. Mantenere il guard di produzione fino al superamento dei gate esistenti.
- [ ] A verifier qualificato, congelare il trunk Q8 e confrontare target-only, NextN incorporato e MTP aggiornato (`e45bb9529f2e6c3f4c2c91984926a3e1619f296d`). Verificare nomi, forme, ordinamento HC, RMSNorm per stream, mapping del vocabolario, hash e quantizzazione del drafter. Annotare ogni differenza di pack o precisione che impedisca di attribuire il risultato ai soli pesi.
- [ ] **Uscita.** Su chat, codice, JSON e tool registrare proposte, accettate per posizione, cicli rifiutati, tempo draft/verify/rollback, VRAM sottratta agli esperti, TTFT e token confermati/s. Iniziare con una e due proposte, provare profondità adattiva solo dove il costo per token scende. Qualificare greedy e poi, separatamente, il contratto di sampling e RNG del server.

#### T06.1 · Verificare separatamente il forward a più righe e il rewind

Il loader controlla `ds4_model_is_qwen4_35b()` all'apertura e rifiuta, fra l'altro, `mtp_path`, `mtp_auto` e `glm_mtp` su questo modello. Il catalogo gestito descrive il NextN incorporato come disabilitato. Per riprodurre il pilot circoscrivere il punto di accesso diagnostico al descrittore 35B, CUDA e artefatto verificato. Il ramo usato da Flash, le richieste normali e la selezione automatica devono conservare il loro contratto durante la qualifica. [Catalogo degli artefatti](../../tools/managed_catalog.py) · [Gate isolato GDN con stati intermedi](../diagnostics/qwen4-35b-gdn.md)

Preparare un piccolo harness di replay su ID già congelati. Partire dallo stesso snapshot a posizione P. Nella sessione A valutare una riga alla volta e salvare lo stato a P+1, P+2 e P+3. Nella sessione B far verificare gli stessi ID in due o tre righe con `qwen4_graph_verify_tokens`. Confrontare prima gli output delle righe, poi separatamente la scelta del ramo e il suo restore. Una differenza presente prima del restore indirizza l'audit verso shape, ordine delle riduzioni o lettura delle history. Una differenza che appare al restore indirizza verso selezione del banco, posizione, append KV o logits ripristinati.

| Greedy, P prima del ciclo | Stato target che deve essere visibile dopo il ciclo | Punto di ispezione |
| --- | --- | --- |
| Nessuna proposta valida o capacità residua per una sola riga | P+1 dopo il token iniziale, pari al forward seriale. | Ramo di `ds4_session_eval_internal` e invalidazione di una proposta con parent diverso. |
| Prima proposta rifiutata, una o due proposte disponibili | P+1 con i logits che predicono il token dopo quello iniziale. Il draft respinto resta fuori dalla cronologia. | `qwen4_graph_state_swap`, snapshot dopo riga 0, lunghezza del checkpoint e stato del drafter per il ciclo seguente. |
| Prima accettata, seconda rifiutata | P+2 con token iniziale e prima proposta. | `qwen4_graph_state_swap2`, snapshot dopo riga 1 e logits della seconda riga verificata. |
| Tutto accettato | P+2 per una proposta, P+3 per due. | Avanzamento di tutti i banchi attivi e catch-up del drafter tramite gli stream reali del trunk. |

Per ottenere rifiuti riproducibili, fornire ID di proposta controllati a un harness di test e lasciare decidere al verifier se accettarli. Mantenere spento il force-accept durante i gate e i benchmark. Ripetere ogni ramo appena prima di un bordo KV e con `accepted_cap`, spazio residuo del contesto o limite d'output sufficienti soltanto per parte della finestra. Dopo il rewind consumare una continuazione teacher-forced identica, salvare e ricaricare il checkpoint e controllare il primo token del turno successivo.

**Dove fermarsi alla prima differenza.** Annotare posizione, layer, tensore, indice, valore A/B, massimo assoluto e RMS. Procedere in ordine di dipendenza: input HC per stream e normalizzazione, proiezione NextN, stato GDN/storico conv, history PLE, valide K/V e indici QSA, logits per riga. Verificare anche la posizione logica del drafter e le sue proposte pendenti. Lo stato fisico di una pagina oltre la frontiera può contenere dati non più leggibili: provare la sovrascrittura con un ramo diverso prima di diagnosticare corruzione. `verify_rows_exact` nel codice attuale è attivo nella verifica profonda e da solo non rende ogni operazione equivalente a T=1. Il gate GDN isolato usa `5e-5` per stato/output e `1e-6` per la history della convoluzione sui suoi input. Applicare tali soglie al test che le definisce.

#### T06.2 · Cambiare il solo drafter e contare il costo reale

1. Preparare una tabella per tensore del blocco 40 incorporato e del nuovo artefatto: chiave sorgente, revisione, shape, dtype, destinazione, eventuale trasformazione/quantizzazione, hash del risultato. Verificare in particolare i quattro stream da 2.048, la RMSNorm per stream, l'ordine embedding/hidden alla proiezione e la testa/vocabolario riusati dal trunk. Usare `DS4_TEST_QWEN4_MTP=1 ./tests/test_qwen4_cuda` per il test di staging/combine, poi gli stessi embedding e hidden reali per confrontare i logits del drafter. I pesi aggiornati possono cambiare la *proposta*, il target resta l'autorità.
2. Eseguire i tre bracci con stesso trunk Q8 e verifier, prima con profondità 2 (token iniziale + 1 proposta), poi 3 (iniziale + 2). Registrare per posizione quante proposte erano possibili, emesse e accettate. Riportare `token confermati / secondi di decode` insieme al totale HTTP, memoria di staging, eviction esperti e costo del catch-up. Un tasso elevato sul secondo draft può riguardare pochissimi cicli se quasi tutti falliscono sul primo.
3. Per il sampling leggere il ramo `exact_sampling` di `ds4_session_qwen4_spec_cycle_inner`. Con temperatura positiva il percorso esistente usa una proposta puntuale, accettazione con la probabilità del target e, al rifiuto, campione dalla distribuzione residua. Il replacement viene valutato dal target. Riprodurre il caso su distribuzioni piccole note, con top-k/top-p/min-p, probabilità vicine a zero o uno e attraversamento del confine tool. Verificare ripetibilità a seed fissato per lo stesso algoritmo e la legge target per il confronto fra algoritmi. Il numero di estrazioni RNG può differire dalla generazione ordinaria. Registrare esplicitamente le modalità per cui è garantita parità greedy, riproducibilità o equivalenza distribuzionale.
4. Consegnare un verdetto per combinazione modalità × profondità × budget. Se la divergenza resta aperta, il candidato rimane diagnostico e il piano può proseguire su T03/T04/T05/T08. I risultati di accettazione del nuovo MTP restano separati dalla qualifica del verifier.

<a id="t07"></a>

### T07 · Lookup per edit e DFlash2 per codice e tool

- [ ] **Lookup senza pesi aggiuntivi.** Provare sul verifier qualificato una proposta da n-grammi della cronologia per edit di file e JSON ripetitivo. Confrontare prima con target-only, poi con il migliore MTP ammesso. In DS4 tenere conto del percorso `interactive_draft_suffix` già presente. Provare anche prosa nuova e match ambiguo, contando tempo speso in lookup e token respinti. La finestra Wide-64 misurata da Strata su edit appartiene a un altro formato e richiederebbe una qualifica dedicata del rollback. [Sorgenti di drafting Strata](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/q4lite/q4_draft.hpp)
- [ ] **DFlash2 opzionale.** Partire da `engine/src/core/dflash2.cpp` e `dflash2_q4lite_test.cpp`. Il pack Qwen4 richiede le attivazioni in ingresso al blocco successivo, dopo mix HC e norm, e la maschera causale del drafter Qwen4. Il blocco contiene un anchor e sette proposte. Validare tap, maschera, wrap del ring, restart e scarto dopo rifiuto su buffer identici. La 3090 soddisfa SM ≥ 7.5. Verificare la copertura esplicita del pack e misurare separatamente il costo sul Q8 streamed. [Contratto dei tap](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/include/strata/core/tap_plan.hpp) · [Test CUDA Qwen4 e Flash](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/tests/core/dflash2_q4lite_test.cpp)
- [ ] **Uscita.** Confrontare lookup, DFlash2, MTP aggiornato e target-only sugli stessi input a 1K/8K/32K, includendo il costo dei tap in prefill e della loro ricostruzione dopo restore. Per tool e JSON verificare schema, stop, ordine degli eventi SSE e cancellazione. Una selezione per workload richiede beneficio ripetibile e un fallback qualificato per modalità, memoria o formato non coperti.

#### T07.1 · Integrare la sorgente di proposte nella frontiera qualificata

Per lookup costruire una fixture di edit con intervallo copiato e una singola sostituzione. Allineare su **ID di token** l'ultima sequenza commessa al prefisso già visto. Limitare la proposta alla capacità del verifier qualificata, ai token ancora generabili e allo spazio di contesto. Ripetere con la stessa chiave JSON seguita da due valori differenti. Cache e indice dei suffissi seguono append, rewind, cambio conversazione e restore. Su miss o match ambiguo si può immediatamente tornare al target. Annotare match tentati, lunghezza suggerita, primo rifiuto e tempo CPU dell'indice.

Nel server seguire `interactive_draft_suffix` e il punto che costruisce `proposal_count`. Verificare nei log quale sorgente ha vinto per ogni ciclo quando sono attivi anche grammatica, tool o MTP. Evitare due verifiche per la stessa continuazione. I token diventano visibili nel flusso SSE, nel parser JSON, nei contatori di usage e nel checkpoint solo dopo il loro commit. Provare uno stop o una chiusura tool al primo, al secondo e all'ultimo token della finestra. Una cancellazione successiva al primo commit deve lasciare una frontiera ripristinabile al punto dichiarato dal server.

#### T07.2 · Riprodurre il drafter DFlash2 prima di collegarlo al decode

La configurazione pubblicata da RadixArk a `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` dà cinque layer draft, GQA 16/2, head dim **128**, finestra 2.048, blocchi da 8, mask ID `248077` e tap target `[19,23,27,31,35]`. La head dim 256 della QSA del trunk ha un altro ruolo. Per lo stile Strata `block-input` i cinque tap corrispondono agli input dei blocchi **20, 24, 28, 32, 36** in numerazione zero-based. Verificare questi indici contro il manifest del pack effettivamente aperto. [Config del drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7/config.json) · [Semantica dei tap in Strata](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/include/strata/core/tap_plan.hpp)

| Passo | Cosa sviluppare o riusare | Prima verifica che individua un errore |
| --- | --- | --- |
| Lettura del pack | Ispezionare `terminal/tools/dflash2_pack.py` e `engine/src/core/dflash2.cpp`. Validare versione DF2P, dimensioni, offset, quant, tap e mapping del vocabolario. Registrare checksum di pesi e pack. | Pack incompleto, pack Flash con hidden 2560, mask ID o forma incompatibile. Il fallback rilascia quanto allocato e registra la ragione. |
| Cattura dei tap | Per ciascuna posizione catturare dopo mix HC e norm, prima dell'attenzione del blocco indicato. Conservare posizione assoluta, layer, stride e ordine. Provare prima su un solo prompt e una sola riga. | Confrontare i cinque buffer individualmente contro un forward diagnostico del medesimo target. Ripetere in prefill multi-riga e a T=1, includendo il passaggio fra chunk. Un confronto di figli draft attendibili richiede prima tap attendibili. |
| Forward isolato | Usare gli stessi tap, anchor, mask, pack e regola di attenzione causale per calcolare le sette proposte. Qualificare le posizioni del ring, il selettore e la conversione in ID del vocabolario target. Registrare anche la versione del riferimento. | Confrontare buffer intermedi, logits o punteggi del selettore, poi ID per posizione. Provare 2.047/2.048/2.049 passi, reset dell'epoca e rewind dopo un rifiuto. [Test CUDA del drafter](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/tests/core/dflash2_q4lite_test.cpp) |
| Verifica e commit | Usare inizialmente solo il prefisso verificabile delle sette proposte. Ampliare la larghezza solo dopo aver verificato per ogni lunghezza accettata snapshot o replay, limiti di output e costo memoria. L'anchor conta una volta. | Coprire rifiuto al primo token, a metà e all'ultimo, accettazione completa e ritorno al target dopo restore. Per ciascun caso il riferimento è il target seriale alla stessa posizione commessa. |
| Ripresa e costi | Stabilire se i tap accettati necessari al ring sono disponibili al restore o vanno ricostruiti. Rendere esplicito il comportamento su un checkpoint target-only precedente. | Riprendere la stessa sessione con drafter spento e acceso. Contare i token di replay, il tempo al primo token e il successivo throughput. Il costo del primo turno comprende raccolta dei tap e inizializzazione. |

Provare in sequenza chat libera, edit con prefisso copiato, JSON con valori nuovi e tool con schema. Su ciascuno confrontare target-only, miglior MTP già qualificato, lookup e DFlash2, usando combinazioni di budget ammesse. Se DFlash2 vince soltanto sugli edit lunghi, qualificare quella cella e mantenere il fallback sulle altre. Usare lo stesso trunk Q8 e includere i costi dei rifiuti. La tabella pubblicata da Strata resta un riferimento per il GGUF e l'hardware di quella prova.

<a id="t08"></a>

### T08 · Avvio, residenza vision e interattività del server

- [ ] **Avvio.** Strata limita il controllo dell'engine al binario selezionato e riusa gli artefatti preparati. DS4 ha ricevute di integrità legate al fingerprint in `tools/managed_assets.py`. Tracciare cosa il launcher rilegge fra selezione del Q8, ready e primo token. Se emerge lavoro duplicato, confrontare riuso e preparazione anticipata con file invariati, aggiornati e ripresa interrotta. Misurare a parte predisposizione del sidecar e avvio normale. [Test di selezione dell'engine](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/terminal/tools/test_setup_engine_hash.py)
- [ ] **Vision e PLE.** Usare l'ammissione basata su RAM/VRAM libera di Strata per provare un budget congiunto di lettore visivo, esperti, Engram e staging dei checkpoint. DS4 ha già `pread`, cache bounded, reclaim e riuso delle feature. Confrontare testo → immagine → testo e immagine ripetuta, misurando TTFT visivo, hit, byte da ricaricare e primi token del turno testuale seguente. [Policy PLE](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/include/strata/core/ple_residency.hpp) · [Test di riserva vision](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/terminal/tests/terminal/test_qwen4_vision_reserve.py) · [Suite nativa DS4](../performance/qwen4-35b/native-suite.md)
- [ ] **Due richieste.** Strata consente di cedere il turno fra porzioni di prefill. Provare un prompt lungo mentre un secondo client genera o annulla una risposta breve, prima in testo e poi con un'immagine. Variare il numero di chunk serviti prima della cessione, rispettando l'ownership degli stati per slot. **Uscita:** registrare attesa in coda, TTFT/ITL per client, ritardo di cancel, throughput aggregato e tempo dell'ultimo client. Il test a singola richiesta resta il controllo. [Scheduling Strata](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/include/strata/program/batch_read.hpp)

#### T08.1 · Separare cold start e riavvio con modello già predisposto

Seguire `PinnedStore.inspect`, `_matches_receipt`, `ensure` e `_verify` in `tools/managed_assets.py`, poi gli eventi del worker e il caricamento reale nel server. `StartupEstimate` produce stime per il progresso visualizzato. Per decidere usare il tempo monotono osservato fino alla prima risposta. Provare quattro condizioni: installazione già verificata, primo import con verifica completa, file sostituito dopo la ricevuta e artefatto opzionale assente. Fissare una directory di test e tenere distinti tempo di download, checksum, apertura GGUF, allocazioni, preload, eventuale cattura del grafo e primo prefill.

Il controllo di integrità legge le ricevute e il fingerprint del file. Una proposta di riuso deve preservare la verifica dopo sostituzione, rinomina e preparazione interrotta. Se l'idea consiste nello spostare lavoro dal primo token a prima del ready, misurare la somma sullo stesso avvio. Usare `tests/test_suite_artifacts.py` per il percorso degli asset e aggiungere un caso mirato solo per un ramo di riuso nuovo. [Gestione degli artefatti](../../tools/managed_assets.py)

#### T08.2 · Verificare l'intero giro testo → vision → testo

1. Fissare projector, resize, hash dei pixel, template e ordine delle immagini. Eseguire prima solo testo per stabilizzare gli esperti, poi una richiesta con immagine, poi la stessa immagine e infine la continuazione testuale. Controllare le feature realmente riusate e i token prefissati separatamente. Una seconda immagine con gli stessi placeholder e colori invertiti deve produrre un'identità diversa.
2. Tracciare memoria di pesi fissi, esperti espellibili, KV, workspace, projector, Engram e staging di T02 durante la transizione. In `ds4_qwen4_reclaim.cuh` distinguere byte stimati dal piano e byte effettivamente restituiti alla chiamata `ds4_gpu_qwen4_expert_reclaim_release`. Misurare i miss e gli H2D sul **primo decode testuale successivo**. Un guadagno al solo caricamento del projector può essere interamente riassorbito al ritorno.
3. Ripetere sotto pressione, con disconnessione durante una lettura Engram e con errore I/O seguito da retry. Controllare il numero di frame attivi e i byte trattenuti dopo cancel. Verificare l'ordine di due immagini, di due output tool e il replay del turno testuale contro lo stesso transcript. Usare il test vision su server dedicato avviato con vision e diagnostics JSONL, passando a `--url` la base senza `/v1`. [Gate vision e tool](../../tests/test_qwen4_35b_vision_live.py) · [Iniezione di errore sullo shard Engram](../../tests/test_qwen4_ssd_fault.py)

#### T08.3 · Misurare la latenza del secondo client

Il server ha già `server_prefill_enter`, `server_prefill_leave`, `server_prefill_quantum_for` e `server_session_sync`. In modalità batched usa round-robin per i prefill e tiene conto di `decode_pending`; il quantum può dipendere dalla presenza di una generazione attiva. Iniziare con il server testuale standalone, `--batched-session 2` se ammesso con i budget scelti. La configurazione Native Suite rifiuta `cfg.batched_sessions` nel guard corrente. Per quella configurazione il test a due client misura accodamento/cancellazione sul server ammesso; cambiare la compatibilità della suite sarebbe un intervento distinto.

| Sequenza controllata | Misura | Rischio da verificare |
| --- | --- | --- |
| A genera 64+ token, B arriva dopo il primo delta di A con un prompt lungo | ITL p95 di A e tempo prima che B inizi e completi il prefill. Confrontare quantum diversi a chunk e budget fissi. | Il decode può affamare il prefill o il prefill può monopolizzare l'esecutore. Riportare entrambe le richieste fino alla fine. |
| A inizia il lungo prefill, B invia un prompt corto dopo il primo chunk osservato | Attesa in coda, TTFT del client corto, durata del lungo e makespan della coppia. | Un secondo slot può togliere VRAM agli esperti. Registrare il posizionamento per distinguere scheduling da perdita di residenza. |
| B cancella mentre attende, poi mentre ha un chunk in volo | Tempo da cancel al rilascio del lavoro, ultimo evento e latenza di una nuova richiesta sana. | Ownership degli slot e degli eventi. Nessun token o binding tool della vecchia richiesta deve comparire nella nuova. |

Usare una barriera nel client di prova o un evento diagnostico per rendere ripetibile l'ordine di arrivo. Congelare una sessione indipendente per client e confrontare ogni continuazione con l'esecuzione singola. Partire dai test `test_batched_prefill_round_robin`, `test_mixed_prefill_quantum_option` e `test_cancel_unlinks_queued_jobs` nel server. I test unitari esercitano le regole dello scheduler; il verdetto di latenza richiede entrambe le richieste reali.

## 4. Modelli secondari e registro decisioni

| Dopo la qualifica Qwen4 | Primo esperimento trasferibile | Controllo specifico |
| --- | --- | --- |
| Qwen3.8-Flash-Next Q2 streamed | T01/T02 su branch agentici, poi T03 su ring e copie inutilizzate | Confrontare con il precedente audit Flash. Geometria, quant degli esperti e PLE differiscono dal 35B Q8. [Report prefill Flash](../performance/qwen-flash-prefill-strata-20261008.md) |
| Qwen3.8-27B | T02 e T08 su capture/restore, append corti e concorrenza | Usare la frontiera compatta e il sidecar del 27B. Misurare di nuovo il costo di copia e il beneficio HTTP. [Roadmap dei tempi CPU/GPU](inference-idle-time-roadmap.md) |

Il [registro del ciclo Q8](../performance/qwen4-35b/checkpoint-cuda-20261210.md) conserva i risultati correnti. Dopo ogni esperimento registrare workload, revisione, unica variabile cambiata, contatori, mediana e dispersione, esiti numerici e verdetto `KEEP`, `REJECT` o `NEED_MORE_DATA`. Ripetere il profilo dopo ogni miglioramento. Misurare i piccoli guadagni compatibili insieme contro la baseline T00, includendo primo avvio, turno nuovo, turno ripreso e ritorno da tool.

### Primo ciclo di lavoro sulla 3090

1. **Produrre il controllo A/A.** Partire da T00.1 con il Q8 e il drafter spento. Usare lo stesso binario nei due bracci HTTP, confrontare i due prompt separatamente e registrare la dispersione fra coppie. Se il primo token del controllo sparse diverge già sulla build A, salvare ID e configurazione e riaprire il confronto con l'oracle prima di usare quel caso per promuovere una variante.
2. **Ricostruire un turno lento.** Su un server dedicato avviato con `--diagnostics-jsonl` e un percorso esplicito, riprodurre la sequenza `P+A`, `P+B` e il ritorno al primo ramo di T01. Per il caso di cache persistente indicare anche `--kv-disk-dir` e verificare dal log che il budget consenta la scrittura. Leggere la traccia con `python3 tools/server_audit.py --jsonl "$run_dir/diagnostics.jsonl" --strict --json`. Per ogni richiesta abbinare durata lato client, frontiera scelta, token riprocessati e numero di scritture. L'audit può segnalare lavoro ridondante. La misura del tempo esposto richiede i timestamp del client e del server.
3. **Isolare il primo intervento.** Una frontiera utile mai salvata o espulsa prima del riuso indirizza verso T01. Una frontiera corretta ma costosa da pubblicare indirizza verso il confronto sincrono di T02.1. Se domina il prefill inedito, passare al conteggio per esperto in T03.1. Conservare il replay iniziale per confrontare il candidato con A sullo stesso problema.

| Sintomo durante un A/B | Prima verifica da eseguire |
| --- | --- |
| Il flag cambia e il profilo resta identico | Mostrare una chiamata reale al ramo candidato, con forma, quant, capability e contatore di fallback. Ricontrollare il modo MTP imposto dall'harness. |
| Il writer termina prima, ma il turno successivo rallenta | Allineare acquisizione snapshot, rilascio del lock, pubblicazione, inizio del restore e primo contenuto. Sommare le pause sulle due richieste e verificare se il restore attende la coda. |
| La continuazione cambia solo dopo il restore o un rifiuto del draft | Fermarsi al primo token diverso, confrontare la posizione commessa e riprodurre dallo stesso prefisso. Controllare i primi stati divergenti fra GDN, history PLE, KV/indexer e logits prima di modificare il kernel. |
| I tok/s aumentano, ma l'utente aspetta di più | Controllare token confermati, motivo di stop e tempo fino al primo contenuto o argomento tool. Esaminare i singoli intervalli di commit per individuare una pausa che la media nasconde. |

### Come prendere in carico il task successivo

| Task | Primo risultato da produrre | Evidenza necessaria per chiuderlo |
| --- | --- | --- |
| T00 | Ripetizione A/A del caso breve e della coppia HTTP, con directory, configurazioni e hash recuperabili | Campioni grezzi, copertura degli oracle e variabilità per fase |
| T01 | Timeline delle frontiere su due rami della stessa conversazione | Bilancio capture/restore/riprefill sull'intero workflow e continuazioni corrette |
| T02 | Scomposizione di una scrittura 35B dal lock alla pubblicazione | A/B del passaggio intermedio, poi eventuale worker con prove di errore, ordine e compatibilità |
| T03 | Per layer e chunk, byte richiesti, anticipati e inutilizzati | Beneficio attribuito a chunk, trasferimenti o calcolo con frontiere Q8 e primo decode verificati |
| T04 | Trace di un token su layer residente e sul primo miss | Confronto eager/replay e tenuta della policy dopo eviction, con ITL sul turno reale |
| T05 | Dump alla prima riga sparse e mappa della memoria KV attuale | Esito distinto per selezione a due passate e per VMM su contesto realmente popolato |
| T06 | Replay seriale e multi-riga dal medesimo stato per ogni ramo del verifier | Stato successivo qualificato, identità del drafter e costo per token confermato per modalità |
| T07 | Una fixture edit con lookup e cinque tap reali confrontabili per DFlash2 | Esito distinto per lookup e DFlash2, inclusi rifiuti, restore e costi di prefill |
| T08 | Timeline avvio, sequenza testo/vision/testo e ordine di arrivo di due client | Latenza utente per ciascun caso, correttezza, risorse rilasciate ed esito del retry |

Per riprendere il lavoro usare il report della precedente prova sotto [performance Qwen4](../performance/qwen4-35b/) e aggiungere i dati al report pertinente. Un record per variante deve permettere di riprodurre sia un guadagno sia un rifiuto. Salvare nel record:

1. **Ipotesi e baseline.** Il comportamento osservato, la funzione che lo produce, lo scenario interessato e la metrica primaria. Allegare i comandi completi con working directory, ambiente e identificativi dei file A/B. Conservare il diff effettivo se il checkout contiene modifiche locali.
2. **Percorso attraversato.** Revisione e simbolo per DS4, Strata e riferimento numerico, condizioni d'ammissione e un contatore o trace che ne provi l'esecuzione. Uno switch presente nell'ambiente può comunque condurre al fallback.
3. **Correttezza.** Nome della fixture, dati iniziali, soglia e origine del criterio, confronto isolato, primo eventuale disaccordo e gate full-model indipendente. Dichiarare i test saltati, i casi già aperti sulla baseline e i controlli inapplicabili a quel backend.
4. **Prestazioni.** Per ciascuna coppia riportare valori A/B con unità e classe di cache. Per latenze usare la riduzione `(A−B)/A`, per throughput l'incremento `(B−A)/A`. Riportare anche ms risparmiati per turno, numero di richieste concluse e delta di VRAM/RAM. Archiviare log e JSON per campione accanto al comando che li genera.
5. **Decisione e ripartenza.** `KEEP` indica il preciso sottoinsieme qualificato. `REJECT` riporta quale confronto ha smentito l'ipotesi o violato un criterio. Per `NEED_MORE_DATA` indicare la singola misura o fixture che manca. Se resta un disaccordo numerico conservare input e primo tensore divergente prima di iniziare un intervento diverso.

**Chiusura del bundle.** Congelare una configurazione candidata con i soli interventi qualificati. Confrontarla con A originale e poi togliere, una alla volta, le componenti che competono per le stesse risorse. Le interazioni più importanti sono staging checkpoint contro staging esperti, chunk di prefill contro eviction del primo decode, KV elastico contro residenza del drafter, e quantum del server contro latenza del client concorrente. Ripetere i gate pertinenti con le componenti attive insieme. Se un vantaggio sparisce nel bundle, lasciare nel registro la misura della componente e le condizioni in cui resta utile.

### Prove riprese nella migrazione Q8

| Fase condivisa | Esito sulla RTX 3090 | Perimetro |
| --- | --- | --- |
| T00, T03–T04 | `KEEP` · profilo CUDA stable, chunk 2048 e quota su 40 layer | Cinque coppie HTTP su Q8, crossover e teacher forcing lungo. Ring da 128 MiB. Il quadro delle misure include decode e latenza. |
| T01–T02 | Gate di migrazione passato, scheduling da misurare | Rifiuto cache Q6, riuso cache Q8 dopo riavvio e 100 cicli park/resume. Il costo del writer su due client richiede un confronto dedicato. |
| T05 | `KEEP` · KV streaming a capacità 65.536 | Sparse indipendente a 2.856. Misura del contesto popolato a 64.512. VMM e contesti superiori restano da qualificare. |
| T06–T07 | `KEEP` · target-only | Il pilot su prosa non favorisce MTP. Il replay del verifier, lookup e DFlash2 restano aperti. |
| T08 | Gate live CUDA passato | Vision, SDK, native suite e retry dopo fault SSD. Restano da misurare le code reali con due client. |

Il ciclo del 10 dicembre ha qualificato la scrittura diretta T02.1 e abilitato la lettura adattiva T03 nel profilo standard. A page cache calda il primo contenuto del restore arriva in 6,914 s contro 8,907 s con lettura diretta. Il bundle riduce da 28,465 a 27,866 s il replay completo con cinque coppie e page cache variabile. Passano 100 cicli di park/ripresa, il gate vision, il confronto sparse e il replay del verifier a due e tre righe. Le misure di T01 respingono il salvataggio uniforme dei prefissi brevi. L'esperimento T08 sui due client mantiene il percorso seriale per il carico misurato. Il [registro corrente](../performance/qwen4-35b/checkpoint-cuda-20261210.md#registro-q8) riporta i verdetti e le verifiche aperte.

[Registro della migrazione Q8](qwen4-35b-q8-integration-20261209.md#6-registro-di-implementazione) · [Misure CUDA e riferimenti DS4/Strata](../performance/qwen4-35b/q8-cuda-20261209.md)
