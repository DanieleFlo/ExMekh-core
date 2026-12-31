# Integrazione selettiva di antirez/ds4 al 30 dicembre 2026

Base locale `79e5a917b845593434d3cc2efd1e85d4e4763f4d`. Il comando
`git fetch --no-tags upstream main` ha aggiornato il riferimento a
[18495dcc](https://github.com/antirez/ds4/commit/18495dccf94a1f15c5e3442437dcfc01f1649859).
Da `git merge-base HEAD upstream/main` e `git rev-list --count HEAD..upstream/main`
risultano 444 commit dopo `0aaea5a238fb41a35106a551e73c8409dfb751ac`.
Sono stati confrontati log per componente e diff dei singoli interventi.
I commit locali riportano la provenienza. Il ramo non dichiara integrati i
commit esclusi, che restano disponibili per confronti futuri.

## Piano e confronto prima delle modifiche

1. **Prompt e KV**. In `ds4.c:ds4_chat_append_message` entrambe le famiglie
   Qwen del fork aggiungono la chiusura ChatML. Applicare `3a783e0b` a entrambe
   in `ds4_prompt_prefix.h`. In `ds4_server.c:parse_messages` normalizzare
   solo reasoning interamente bianco (`a8ce74af`). Per le chiavi visibili
   live e su disco (`bc4712c9`, `ds4_kvstore.c` e `ds4_server.c`) confrontare
   tutta la chiave e recuperare nel suffisso la terminazione non valutata.
   Verificare anche la newline e il caso EOS già valutato.
2. **NextN**. In `ds4.c:ds4_session_sync_internal` il fork azzera le stime
   del costo ma conserva le statistiche di accettazione fra risposte.
   Applicare `831e7d35` solo dopo la validazione di nuovi token. Adattare
   `434ac1de` in `ds4_session_qwen4_spec_cycle_inner` al campionamento
   ordinario esatto del 35B CUDA sperimentale. Ora il rifiuto campiona un
   residuo e lo ricalcola. Il nuovo confronto usa la stessa estrazione del
   target e avanza il generatore solo se confermata. Il fork campiona i
   logits diretti in `ds4_session_sample`. Lasciano inalterato il proprio
   contratto il callback vincolato, Flash e la modalità greedy.
   Confrontare token e stato RNG con e senza top-k, incluso il rifiuto.
3. **Server**. Portare `04508ddb`, `86e0ab2a`, `d8d7f5e1`, `11b6f2ef`
   in `ds4_server.c`. Verificare eventi SSE, identificatori, argomenti
   parziali, annullamento, scadenze di upload e compatibilità dei protocolli locali.
4. **Agente**. `44ab4ac4` ha ritirato `ds4_agent.c`. Adattare la ricerca
   nello storico (`338a78b4`, `66f894df`), la protezione degli scambi
   (`33bdaf87`), la priorità del passaggio di consegne (`f65efc63`) e il
   margine per i tool (`0636e2a2`) al contesto per nodo ExMekh e al suo archivio.
   Usare la wheel installata come sorgente del delta riproducibile, perché
   il checkout SDK separato non contiene tutte le personalizzazioni del fork.

### Verifica di applicabilità del campionamento

- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`, righe 2488 e
  2550. La testa produce i logits target e ignora i pesi MTP. Non definisce
  un generatore casuale interoperabile con DS4.
- Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`,
  `engine/src/core/{mtp,verify}.cpp`, distingue proposta e campionamento
  della riga verificata. Stato del sampler e finestre CUDA sono propri di Strata.
- llama.cpp `1a064ab0921238c1daa397d6f4a900ef33884de2`,
  `examples/speculative/speculative.cpp`, confronta distribuzioni per più
  sequenze draft. Questo algoritmo non garantisce la sequenza RNG richiesta.
  Per la copertura GGML del 35B vedere anche `docs/performance/qwen4-35b/mtp.md`.
- Verificati `docs/performance/qwen4-35b/{mtp,mamba-ssd-runtime-qualification,mamba-ssd-mtp-prefix}.md`,
  `ds4.c:qwen4_graph_verify_tokens,qwen4_prefix_enabled,ds4_session_sample`
  e il test upstream `tests/test_qwen4_mtp_prefill.c:check_sample_draws`.
  La gestione delle penalità lato server resta nel callback locale. Nessuna
  modifica ai kernel, alla precisione, ai criteri numerici o ai default MTP.

Rimangono separati i nuovi modelli Mistral, il TP multi-host, i percorsi
Metal e ROCm e le ottimizzazioni Q4_K. Non c'è evidenza locale che valgano
per UD-Q8_K_XL. Il caricamento vision all'avvio di `0c0d8f8a` contrasta con
la politica locale di caricamento su richiesta.

## Risultato sul fork

I commit sono applicabili in ordine da `79e5a917`. Questa è una selezione
di modifiche. Un merge Git che dichiarasse assorbita tutta la storia
impedirebbe di distinguere gli interventi rinviati.

- `043fe727` corregge i confini. La chiave visibile deve coincidere interamente
  prima di ricostruire il suffisso. Si riaggiunge soltanto la parte mancante
  della chiusura. Un ragionamento fatto di soli spazi non occupa il turno.
- `7d359722` conserva la sequenza di estrazioni del target sul 35B con
  NextN integrato. La proposta per il passo successivo usa una copia dello
  stato casuale. Il rifiuto lascia al chiamante la scelta del prossimo token.
  Una sincronizzazione senza nuovi token conserva la finestra di profondità.
- `5369fc66` emette gli argomenti delle chiamate DeepSeek DSML in Responses,
  anche con caratteri UTF-8 ed escape divisi fra frammenti. Verifica gli
  identificatori a chiusura della chiamata. Il protocollo interattivo locale
  conserva il buffering per evitare conflitti con gli ID che assegna.
  Corretti gli eventi terminali e il motivo del limite di output, con
  keepalive nei periodi inattivi. Il timeout di lettura è 60 s per inattività,
  quello di invio resta 10 s. Un upload interrotto per timeout restituisce
  408, i dati malformati 400.
- `b87a8d4e` porta anche `67f2ca91`. Il campo `architecture` in
  `/v1/models` deriva le modalità dall'engine attivo, senza caricare pesi
  accessori. Restano disponibili i limiti immagine specifici di Qwen.
- Per l'agente si riusa `get_execution_history(query="...")`. La ricerca
  letterale, senza distinzione di maiuscole, segue il ramo attivo del nodo
  e le sue sostituzioni archiviate, anche dopo il ripristino. Restituisce
  estratti di 240 caratteri al massimo, nomi, ID e anteprime bash fino a
  120 caratteri. Esclude prompt di sistema, ragionamento, allegati, risultati
  dei tool e rami non raggiungibili. Senza query resta la vista di esecuzione.
  La ricerca non aggiunge una seconda copia persistente della conversazione.
- A soglia automatica, quando esistono scambi precedenti comprimibili, il
  blocco più recente di chiamate parallele e risposte rimane intero. La
  riserva anticipata è il margine di risposta più due volte il maggiore
  messaggio dell'assistente con chiamate nel turno corrente, fino al 25%
  del contesto. Il limite rigido e la compattazione esplicita mantengono
  precedenza. Il riassunto privilegia obiettivo, evidenze e passo successivo.
  Non è stato importato il riavvio a metà di una chiamata incompleta del
  loop C. Il runtime del fork conserva le proprie regole di esecuzione.

## Verifica su CUDA

WSL Ubuntu 24.04, RTX 3090 24 GiB, sm_86, driver 617.42, compilatore CUDA
12.4. Qwen4-35B-A3B UD-Q8_K_XL. Manifest locale `.verified.json` dei due
shard, con dimensione in byte e SHA-256 già verificati sul disco locale.

```text
41651081312  2a199b175fe27557ead317ce53982960ea8c9d507fa35cee965664155fe572de
21760487616  537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e
```

```bash
set -a
source <(tr -d '\r' <config/qwen4-35b-cuda-standard.env)
set +a
export DS4_TEST_MODEL=gguf/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
make -j4 ds4 ds4-server ds4_test
DS4_TEST_QWEN4_35B_MTP=1 ./ds4_test --qwen4-sampled-draws --prompt-prefix-qwen --session-rewind-resample
```

Confronto fra sessioni sullo stesso input, temperatura 0,85, top-p 0,95,
min-p 0,01, seed 919279. Risultati del test `qwen4-sampled-draws`.

| top-k | token confrontati | verifiche | accettati | rifiutati | RNG finale |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 | 32 | 16 | 15 | 1 | 8671275529815323314 |
| 0 | 32 | 16 | 15 | 1 | 8671275529815323314 |

Coincidono tutti i token e lo stato RNG a ogni avanzamento. Passati anche
il controllo di azzeramento delle statistiche, il prefisso Qwen e il test
di rewind e ricampionamento, quest'ultimo con 3 cicli e 1 proposta accettata.

Prova CLI indipendente in processi successivi. Per isolare `ds4.c`, il
controllo precedente è stato costruito da `git show 79e5a917:ds4.c` con
`cc -O3 -ffast-math -g -march=native -Wall -Wextra -std=c99 -D_GNU_SOURCE -fno-finite-math-only -I.`
e collegato agli stessi oggetti della CLI con nvcc, senza file di prefisso.

```bash
./ds4 --cuda -m "$DS4_TEST_MODEL" --ctx 512 -n 64 --nothink --seed 919279 \
  --temp 0.85 --top-p 0.95 --min-p 0.01 --qwen4-35b-mtp-experimental \
  -p 'Write the numbers from one to one hundred.'
# Per il target sostituire --qwen4-35b-mtp-experimental con --no-mtp.
```

| Variante | Prefill, token/s | Generazione, token/s | Accettati / cicli | stdout |
| --- | ---: | ---: | ---: | --- |
| Solo target | 8,96 | 14,42 | — | A |
| NextN prima | 8,54 | 16,97 | 31 / 31 | B |
| NextN dopo | 8,83 | 17,03 | 31 / 32 | A |

31 token di input e 64 di output. La prima differenza osservabile era lo
spazio dopo `10,` al posto del ritorno a capo. Ora `cmp` conferma l'uguaglianza
byte per byte con il target. Una sola esecuzione per modalità, con percorsi
di campionamento diversi. Questi tempi sono descrittivi e non dimostrano
un guadagno di velocità. Nessuna modifica ai default.

```text
SHA-256
A             44e4e5de41c19e93a7517f53a4ee3a5c7c862b31e23a3b6f91d52b03ec747f9a
B             d16964aa62407eae02aa4717e248eebb21d2cbc79609c7b267ad1dfdf5302cec
ds4 prima     b3cef39a9d88a5e1d83505bb1fd95a7ad9b606ed4504384335ed691f8b923aa6
ds4 dopo      0f1ba44019d9b646ce4eaebba7ba2c259de1e6ef68d1f792d0b69d73c6dfc60f
ds4_test      d66f563b09b370544db25b02a09a7f833768b7c7965dd4ec570e9e13b4eb2b3d
profilo CUDA  3aba45639fbc5c6ad28e2ab10960009cb05811fab67bdbcb612b1a796d1c1729
```

### Server, protocolli e contratti

```bash
media=performance-results/native-suite-t13-t14-20261021/dependencies-replay
make -j4 SUITE_MEDIA_PREFIX="$media" ds4_server_test test-server-interactive \
  test-suite-http test-server-resident-frontier test-server-sampling-matrix-static
./ds4_server_test
./tests/test_prompt_prefix
make -j3 test-memory-policy-contracts test-memory-policy-matrix \
  test-qwen4-reclaim-plan test-qwen-image-cache-budget test-product-text \
  test-qwen4-mtp-prefix test-qwen4-mamba-reuse
nvidia=$PWD/agent/.venv/lib/python3.13/site-packages/nvidia
make -j4 SUITE_MEDIA_PREFIX="$media" SUITE_CUDA_LIBDIR="$nvidia/cu13/lib" \
  CUDNN_HOME="$nvidia/cudnn" ds4-server-suite
ldd ds4-server-suite
./ds4-server-suite --help
```

- CUDA, prefisso residente. 180 token valutati su 180 senza replay. Logits
  identici bit per bit al ripristino di sistema e skill e dopo rollback.
  Il test di rifiuto del nome del tool ha verificato tutti i 248320 logits.
  Passati anche il rifiuto del checkpoint corrotto e lo scarto del nome
  incompleto senza alterare KV e logits già confermati.
- Su `./ds4-server --cuda -m "$DS4_TEST_MODEL" --ctx 1024` con indirizzo
  loopback, porta temporanea e cache KV dedicata, `GET /v1/models` ha
  restituito `qwen4-35b-a3b` con testo in ingresso e uscita. Due POST a
  `/v1/responses` con lo stesso input della CLI, temperatura zero e
  `max_output_tokens=4` hanno riportato 31 token di input e 4 di output,
  stato `incomplete` e motivo `max_output_tokens`. Con `stream=true` l'ultimo
  evento è stato `response.incomplete`. I test dei frammenti DSML usano
  stream controllati e socket locali.
- CPU e verifiche statiche. Passati server, HTTP multipart con rimozione
  dello spool su 408, runtime interattivo, matrice sampling (5), prefissi,
  contratti di memoria, matrice di memoria (7), reclaim, budget immagini,
  testi di prodotto (5), MTP prefix e 120 orizzonti di riuso Mamba.
- Il link iniziale della suite non trovava le librerie nel toolkit 12.4.
  I percorsi espliciti sopra usano le copie locali CUDA 13 e cuDNN 9,
  lasciando invariato il Makefile per gli altri ambienti. `ldd` risolve
  tutte le dipendenze, inclusi i runtime 12 e 13. Verificato `--help`.
- GroundControl. `.venv/bin/spec` con `bootstrap`, `coverage`, `audit`,
  `wiki compile`, `wiki lint` e `run` ha verificato lo snapshot
  `0e155ed84617`. Coperti 11 simboli su 11 nell'ambito gestito, risolti 13
  binding su 13. R009, 44 test superati, Lean e conformità superati.
  Digest `049ada883032992e8c0146b662593f6ef02b60ecf9aeb0712af27524bfd6e91f`.
  La wiki generata è stata verificata temporaneamente. Gli aggiornamenti
  estranei del generatore sono stati esclusi dal ramo.

```text
SHA-256
ds4-server        08fcbce72ffc8232baf03784320286936478e421c8ccdab9461a387763bbc882
ds4-server-suite  fbc03dd9a1ab2b52a988911b7a5441710d59e7263fc08bef7460b204f009982c
```

`NOT_VERIFIED_ON_HARDWARE` per altri modelli e acceleratori, le modalità
vision e media e lo streaming DSML con un modello DeepSeek reale.
La verifica sul 35B riguarda il drafter integrato. Non qualifica sidecar
separati o l'intero insieme di modelli e quantizzazioni supportati.

### Agente e dipendenza distribuita

La [patch sorgente](../../agent/vendor-patches/exmekh-lib-conversation.patch)
modifica otto file Python nella wheel fornita dal fork. Il checkout separato
di ExMekh-lib resta a `82566d1cc8ed0191326576e43ce043b02a93379f`.
Il nuovo hash è registrato in `agent/uv.lock`.

```text
SHA-256
wheel di partenza  923929ab3c626b84f659184ab4635bedac2fe9d5a089a0471d4309f6fa3ff4df
patch sorgente     33052ca1c8c1261ead6b1c3e4ed3702c8f19938f84164088e067829a92ef68bc
wheel distribuita  00b1524ddaac3b701c500948a0e52cd4336caa1deaf4e02d7417550b6f9b247b
```

```bash
d=$PWD/.test-tmp/upstream-18495dcc
mkdir -p "$d"
python3 agent/vendor-patches/rebuild_conversation.py "$d/verify.whl"
cmp "$d/verify.whl" agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl
cd agent
uv sync --offline --locked --reinstall-package exmekh-lib
.venv/bin/ruff check src tests vendor-patches/rebuild_conversation.py
COVERAGE_FILE="$d/.coverage" uv run --offline --locked pytest -n 8 -q
```

`e89fdf66`. La ricostruzione verifica 304 file e produce una wheel identica
byte per byte. Ruff ha superato il lint e il controllo del formato dei sette
file Python toccati. Una verifica di formato estesa a tutto `src` e `tests`
segnala 12 file preesistenti fuori ambito, lasciati invariati.

- Primo giro, 1729 test superati e 59 saltati in 294,84 s. Mancavano due
  rami per la copertura obbligatoria. Aggiunti test per il contesto iniziale,
  per un nodo esterno e per la visibilità dell'ultimo scambio al modello.
  I due moduli mirati hanno superato 94 test.
- Secondo giro, 1729 superati, 59 saltati e 2 timeout Playwright in 378,10 s.
  Copertura dell'applicazione 100%, 10898 istruzioni e 3536 rami. I due
  scenari Ctrl+Z di `test_board_undo_sequences_e2e.py` non hanno trovato la
  prima opzione del menu di connessione entro 5000 ms.
- Ripetuto l'intero modulo con
  `COVERAGE_FILE="$d/.coverage" uv run --offline --locked pytest -n 0 -q --cov-append tests/test_board_undo_sequences_e2e.py`.
  Tutti e 6 superati in 83,38 s senza cambiare timeout o codice dell'editor.
  Nel complesso i 1731 casi abilitati sono passati, compresi ricerca dopo
  ripristino, isolamento dei nodi, conservazione dei gruppi paralleli,
  compattazione e prove browser. La causa dei timeout in parallelo non è
  accertata. I 59 test opzionali con provider live restano esclusi.

## Criterio di consegna

Importare la serie locale in ordine dalla base indicata in apertura.
Il confronto della serie esportata usa `git format-patch --stdout --binary`,
`git mailsplit`, `git mailinfo` e `git apply --cached` con un indice temporaneo
inizializzato alla base. Ogni albero deve risultare identico al commit
corrispondente. Non occorre applicare la serie una seconda volta sul ramo
`codex/port-antirez-18495dcc`.

Lo spazio di prova dedicato `.test-tmp/upstream-18495dcc` contiene le copie
della wheel, il controllo CLI precedente, gli oggetti temporanei, la cache
KV e i log raccolti per il confronto. Dopo la verifica della serie si può
eliminare per intero. Restano il rapporto, la patch applicabile e i normali
eseguibili di lavoro. Nessun nuovo modello o checkpoint da conservare.

## Secondo port da 18495dcc, 31 dicembre 2026

Il [secondo audit](../performance/qwen4-35b/ds4-upstream-opportunities-20261231.md)
fissa i riferimenti, le differenze osservate e le prove iniziali alla base
`7b3c3c4a`. La [roadmap CUDA](../roadmaps/qwen4-35b-cuda-strata-20261209.md)
mantiene i criteri di qualifica. Procedere nell'ordine seguente.

1. **T06, NextN.** Eliminare le righe residue di K/V, IK e blocchi aggregati
   durante reset, append, ripresa e verifica. Proteggere i checkpoint.
   Verificare indipendenza dalla storia, token e RNG, poi valutare il
   prefill del predittore e la politica di vocabolario adattiva.
2. **T03, prefill.** Convoluzione a tile di 64 con riserva dinamica e
   percorso seriale per snapshot o memoria insufficiente. Confrontare
   DeltaNet a due e quattro righe mantenendo ordine di riduzione e stato.
3. **T04 e T05, proiezioni e attenzione.** Omettere IQ solo su chunk del
   target interamente densi senza MTP. Separare le capture CUDA dense e
   sparse. Misurare BF16 a ordine invariato e selezione radix stabile,
   preservando le specializzazioni del fork. Riesaminare Q8 dense e Q4_K
   solo su tensori compatibili.
4. **SDK e agente.** Rilevare round identici senza bloccare polling e job
   attivi, gestire lo streaming ripetitivo, attraversare la cronologia in
   modo incrementale. Separare inattività di rete e budget logico. Riservare
   spazio e riprendere chiamate lunghe da ricevute confermate senza duplicare
   effetti. Controllare ragionamento già escluso dal payload e PNG troncati.
   Ricostruire la wheel dal repository SDK e provarla in `agent/`.
5. **Verifica congiunta.** Confrontare la primitiva e il modello con gli
   input congelati, profilo, benchmark e test del bridge. Abilitare in
   produzione solo le varianti qualificate.
6. **Ultima fase, MTP con Mamba.** Ripetere la previsione degli esperti
   dopo le modifiche, con e senza valutazione dell'utilità della previsione.
   Incrociare target e NextN con predittore spento, diretto e filtrato.
   Separare i miss CPU dal percorso SSD e controllare che le previsioni
   raggiungano il consumer. Misurare token confermati/s, latenza, I/O,
   hit utili, scarti, costo del predittore, accettazione e rollback.
   Richiedere parità con il target prima di proporre un nuovo default.

### Diagnosi prima del codice

- `ds4.c:qwen4_graph_reset`, `ds4_session_sync_internal`,
  `qwen4_graph_mtp_steps_inner` e `qwen4_session_load_payload` partono con
  un cursore indipendente. L'audit ha riprodotto 28/28 righe precedenti.
  In antirez `92f57fc4` e `cd1c5507` il prefisso è contiguo. Strata
  `233fe3b3d56092434d36943ce7128b102cda3534:engine/src/core/mtp.cpp`
  alla riga 1833 distingue la scrittura K/V dalla proposta completa.
  Non assume il layout HC né i blocchi di quattro del fork. llama.cpp
  `3234c400b5191de9bab75da54f77ef7c700f6f34:src/models/qwen4exp.cpp`
  separa graph_mtp e mantiene la coda in ordine causale. Transformers
  `ade58b2e77395ce98de234af58736bef63c0245b:src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`
  ignora i pesi mtp e costruisce la maschera da top-k. Per lo stato NextN
  confrontare un replay indipendente, oltre all'oracolo del target.
- Profilo iniziale `DS4_QWEN4_TIMING=2`, RTX 3090, UD-Q8_K_XL, 2856
  token di qsa-over-budget, contesto 65536. A T=2048 GDN 396,1 ms,
  attenzione 224,3 ms e MoE 8503,3 ms. A T=808 rispettivamente 167,6,
  164,3 e 2731,0 ms. Il trasferimento e gli esperti dominano. La prova
  isolata a 2048 dell'audit predice al massimo circa 26 ms recuperabili
  nelle trenta convoluzioni a parità di tempi di lancio.
- Le fonti per convoluzione, GDN, BF16 e selezione sono riportate nel
  secondo audit con revisioni e percorsi. In aggiunta,
  `docs/research/guides/problem-to-source.md`, `platforms/llama-cpp.md`,
  `forks/club-3090.md` e `forks/syv-ai-qwen38-27b-rtx3090.md` distinguono
  riuso KV/GDN, riduzioni e vincoli di cattura. Non trasferire throughput
  di altri modelli o GPU. Il fork ha già vie specifiche per Ampere.

### Protocollo dell'ultima prova Mamba

Dopo la verifica delle primitive e dei logits, ripetere sullo stesso GGUF
il confronto di [cpu-misses-mtp-mamba-20261229](../performance/qwen4-35b/cpu-misses-mtp-mamba-20261229.md).
A parità di forecast SSD-L e quota per finestra, separare il ranking dal
test di convenienza in `ds4_qwen4_reuse.cuh:expert_reuse_apply`. La via
diretta conserva i vincoli su richiedenti, pin, budget, copie in corso e
triplette complete. La via valutata richiede il margine sul costo della
vittima. Contare il primo accesso reale a una promozione pubblicata, non
solo gli avvii. Strata `233fe3b3`, `routed_stream.hpp`, e llama.cpp
`3234c400`, `llama-moe-cache.cpp`, limitano il lavoro in volo in modi
diversi dalla nostra coppia di code RAM e GPU. Nessuna modifica alle route
di Transformers o all'aritmetica degli esperti. Nel profilo ibrido
le promozioni sono opportunistiche dopo il contributo CPU. La policy di
valutazione della profondità MTP resta distinta da quella sugli esperti.

### Decisione prima del confronto tra prefisso freddo e proiettato

Il replay freddo su 2de40ef9 rende riproducibili tutti e sei i confronti,
ma lascia a zero la storia. Confrontare anche il costo di prepararla.
In antirez `18495dccf94a1f15c5e3442437dcfc01f1649859:ds4.c` le funzioni
`qwen4_graph_attention_cache`, `qwen4_graph_mtp_cache_steps` e
`qwen4_graph_mtp_boundary` separano il calcolo delle proiezioni dal
verificatore. Adattare il percorso alla scratch ridimensionabile, ai tag
locali e alla ripresa tramite payload. Conservare il residuo finale del
prompt separato dai buffer di verifica. Usare il percorso in sessione
solo su richiesta e limitare ogni lancio a tre righe. Le differenze di
Strata, llama.cpp e Transformers riportate sopra valgono per la medesima
operazione. Nessuna ipotesi di equivalenza tra stato azzerato e proiettato.
Verificare logit e RNG del target, salvataggio, ripresa e append con
lo stesso campione prima di valutare tempi e numero di proposte accettate.

### Interazione tra lessico adattivo e confidenza

Prima di qualificare la combinazione, l'ispezione statica su `2ef269c5`
ha evidenziato che `ds4.c:qwen4_graph_mtp_steps_inner` calcola la
probabilità soltanto sulla testa completa. Una proposta ridotta attiverebbe
il ritorno anticipato di `qwen4_prefix_prepare` nei modi di raccolta, fit
e tail di `ds4_qwen4_mtp_prefix.h`. Il selettore di antirez
`bfa6ff324a1c4103a7d93951c95bea4fd6740ff3:ds4.c` non ha questo
consumatore. Nessun equivalente nel target Transformers, che esclude NextN.
Proteggere il denominatore della probabilità disabilitando la sola riduzione
automatica in tali modi. Lasciare inalterate le opzioni diagnostiche
esplicite. Verificare la classificazione dei modi separatamente.

### Esito dei sei punti

Gli interventi partono da `7b3c3c4a`. Le [fonti e le prove preliminari](../performance/qwen4-35b/ds4-upstream-opportunities-20261231.md)
fissano ambiente, revisioni, punti di confronto e impronte degli shard.
Le [misure del port](../performance/qwen4-35b/ds4-upstream-20261231/port/)
si riferiscono a RTX 3090 sm_86, CUDA 12.4, i9-14900K, WSL Ubuntu 24.04 e
Qwen4-35B-A3B UD-Q8_K_XL. L'esperimento usa il NextN BF16 incorporato,
con esperti del predittore in RAM. Nessun sidecar ufficiale separato è
stato misurato in questo ciclo.

#### 1. Prefisso e lessico NextN

- `2de40ef9` inizializza i buchi di K, V, IK e aggiorna le chiavi aggregate
  dei blocchi completati. Un append invalida le proposte provvisorie.
  I checkpoint MTP hanno tag distinti. Un vecchio payload con righe MTP
  senza garanzia di inizializzazione viene rifiutato. Il formato del solo
  target resta invariato.
- `2ef269c5` aggiunge `DS4_QWEN4_MTP_PREFILL=1` per sessioni CUDA testuali.
  Proietta gli stati del prompt a gruppi di massimo tre righe, saltando
  lettura di attenzione, esperti e testa. Conserva l'ultimo residuo fino
  al token successivo, anche fra chunk, in un payload o nella copia GPU
  della sessione. Il bit alto del contatore delle righe indica il residuo
  pendente. Il percorso a freddo resta quello ordinario.
- Il [replay a freddo](../performance/qwen4-35b/ds4-upstream-20261231/port/nextn-cold.txt)
  ha 0/28 righe residue per piano. Nel [replay proiettato](../performance/qwen4-35b/ds4-upstream-20261231/port/nextn-projected.txt)
  il cursore vale 42 su 43. La sonda legge fisicamente anche lo slot 42,
  fuori dal prefisso valido, che viene scritto solo al primo successore.
  In entrambe le configurazioni, quattro prove con 24/24 token del target,
  stato iniziale identico e sei confronti senza bozze diverse (0/16 a
  freddo, 0/14 con proiezione). Prima della correzione alcune storie
  producevano 3 bozze diverse su 12 confrontabili.
- `08df247b` introduce `DS4_QWEN4_MTP_ADAPTIVE_VOCAB=1`. Per l'argmax
  della proposta usa 98304 righe se negli ultimi 32 token, compreso quello
  corrente, trova meno di due ID elevati esclusi i delimitatori. Qualità,
  prove forzate e selezione esplicita mantengono le proprie regole.
  `b3e609fb` esclude il taglio automatico quando il controllo di profondità
  richiede probabilità calibrate. Verifica e campionamento del target
  conservano 248320 righe.

[Confronto CLI su 2ef269c5](../performance/qwen4-35b/ds4-upstream-20261231/port/prompt.csv).
Una esecuzione per cella, nell'ordine del CSV. Medesimo SHA-256 dello
stdout per ogni variante di ciascun prompt. Il lessico adattivo è provato
insieme al prefisso proiettato. I valori sono token generati/s e,
tra parentesi, proposte accettate su cicli. La profondità può variare.

| Prompt | Target | Freddo | Proiettato | Proiettato e adattivo |
| --- | ---: | ---: | ---: | ---: |
| Codice | 22,10 | 25,75 (43/51) | 26,23 (36/38) | 26,23 (36/38) |
| Cinese | 18,91 | 20,55 (36/55) | 21,18 (35/47) | 21,99 (35/47) |
| QSA 2856 | 27,42 | 24,23 (2/2) | 23,95 (2/2) | 26,20 (2/2) |

La domanda QSA richiede solo un numero e termina presto. Conta soprattutto
il tempo dell'intero processo, 17,25 / 17,42 / 18,55 / 18,36 s. Durante
parte delle prove QSA era attiva anche una compilazione a bassa priorità.
I casi brevi motivano ulteriori misure per lunghezza, senza cambiare la
configurazione standard.

#### 2 e 3. Prefill CUDA, proiezioni e selezione

`08df247b` e `85d5fdd3` mantengono sperimentali cinque varianti indipendenti.

| Variabile impostata a 1 | Condizione e verifica |
| --- | --- |
| `DS4_CUDA_QWEN4_CONV_TILES` | Blocchi da 64, K=4, più blocchi, senza snapshot. Riserva le tre righe di bordo per blocco e torna alla via seriale se manca spazio. Test 129×259 con e senza attivazione, output e history identici. |
| `DS4_CUDA_QWEN4_GDN_TWO_ROWS` | Due righe per warp anziché quattro con D=128, T>8 e accessi float4 allineati. Verificati output, stato, snapshot, viste e T=8191/8192/8193. |
| `DS4_CUDA_QWEN4_SKIP_DENSE_IQ` | Solo chunk completamente densi e senza MTP. Chiave del grafo distinta. Il test con IQ assente confronta Q, gate, K, V e IK byte per byte. |
| `DS4_CUDA_QWEN4_BF16_UNROLL` | Stesso ordine per lane, T=1/2 e K=2048/4096/8192, parità esatta con la via generica. |
| `DS4_CUDA_QWEN4_RADIX_SCAN` | Scansione parallela stabile nel ramo generico. Conservate le vie register keys e warp histogram. Test con parità e punteggi identici. |

Q8 denso e Q4_K per esperti non sono applicabili alle proiezioni BF16
e agli esperti Q8_0 del target esaminato. Nessuna conversione dei pesi.
Il [profilo](../performance/qwen4-35b/ds4-upstream-20261231/port/profile.txt)
a 2048 righe mostra GDN 396,1 → 349,0 ms e attenzione 224,3 → 214,6 ms.
La fase MoE varia da 8503,3 a 10601,0 ms e domina il tempo.
Una traccia per variante non permette di attribuire il guadagno ai singoli
kernel. Nessuna misura diretta di occupazione o registri via Nsight.

#### 4. Agente e SDK

Sorgenti separati in ExMekh-Lib `6aa8612ca531aa6dfadd09db4ac3b4f1fade48c6`,
integrazione e wheel in `928a5b1c`. Build ripetuta due volte, identica a
`agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl`, SHA-256
`3aa16a19bbaa683b596ab86c58f09b82de182753b7615fb2bf93a2e5e70db708`.

- Il nodo sorveglia il ragionamento in streaming con una coda limitata
  e interrompe tre copie complete di un segmento lungo. Dopo tre round
  identici con almeno 128 token di ragionamento, chiamate e risultati
  identici, chiede di cambiare strategia. Al quarto interrompe il ciclo.
  Esclude polling, lavoro ancora attivo, risultati opachi e nuove istruzioni.
- `get_execution_history` visita in modo incrementale il ramo corrente.
  Ispezione e ripristino mantengono copie indipendenti. Nella [prova
  sintetica](../performance/qwen4-35b/ds4-upstream-20261231/port/history-new.csv)
  con due risultati all'inizio di 10000 messaggi, la mediana scende da
  8562,623 a 23,290 µs (15 misure). Il dato riguarda la prima pagina.
- Il timeout di lettura e scrittura HTTP segue il traffico SSE. La scadenza
  della richiesta resta condivisa tra tentativi e riprese. Le impostazioni
  sono `EXMEKH_INTERACTIVE_IDLE_SECONDS` e `EXMEKH_INTERACTIVE_TIMEOUT_SECONDS`.
  La riserva prima delle chiamate e la ripresa con ID e ricevuta erano
  già presenti. Mantenuti e verificati JSON frammentato, UTF-8 e
  disconnessione dopo un edit, senza rieseguire comandi ambigui.
  Il mapper OpenAI già esclude i ragionamenti storici dal testo inviato.
- PNG verificati anche al recupero da archivio e cache. La prima suite
  Playwright ha rilevato che il simulatore di avanzamento ripeteva la
  stessa frase 250 volte. Ora genera passaggi numerati. Le asserzioni
  sull'interfaccia sono invariate e il test SDK del ciclo resta separato.
  Suite SDK 3873 passati, 78 saltati. Agente 1734 passati, 59 saltati,
  copertura di righe e rami 100%. Ruff superato.

#### 5. Verifica congiunta

[Gate](../performance/qwen4-35b/ds4-upstream-20261231/port/gates.txt)
e [statistiche complete](../performance/qwen4-35b/ds4-upstream-20261231/port/stats.csv).
Le statistiche usano percentili interpolati inclusivi e deviazione standard
campionaria. I CSV contengono anche il primo giro di riscaldamento.

| ds4-bench, cinque campioni dopo il riscaldamento | Base | Cinque varianti CUDA |
| --- | ---: | ---: |
| Prefill a 2048, mediana t/s | 597,01 | 602,43 |
| CV prefill | 2,36% | 1,01% |
| Decode teacher forcing, mediana t/s | 46,08 | 49,21 |
| CV decode | 11,64% | 2,26% |
| Primo token di generazione, mediana ms | 19,753 | 18,816 |

**NEED_MORE_DATA**. Il +0,91% nel prefill è inferiore alla variabilità.
Il CV del decode nella baseline supera il 5%. Questi dati non qualificano
un nuovo default. Al confine QSA di 2856 token, confronto byte per byte
dell'intero JSON di 248320 logits fra baseline, candidato e profilo.
SHA-256 `63f0da82ce1af3d5ab4c9c41e32ce6c9d1ffac62d47bbd6029bfc0f00c6ff461`.
Superati anche il riferimento indipendente di tokenizzazione, storage,
greedy e attenzione sparsa e i controlli di append, rewind, RNG e
ripristino da disco e GPU. Con top-k 20 e 0 per entrambi i prefissi,
32 token, 16 cicli, 15 accettazioni e stato finale `8671275529815323314`.

I contratti CPU di memoria, reclaim, budget immagini, prefisso MTP,
Mamba e riuso sono separati dai risultati CUDA. Gli altri backend, la
suite lenta su tutti i modelli, il vecchio shard Q6 opzionale e il
controllore con worker GPU esterno restano fuori da questa misura.
Per i percorsi hardware non provati vale `NOT_VERIFIED_ON_HARDWARE`.

#### 6. MTP con e senza filtro sulle previsioni Mamba

`78254830` rende disponibili in sessione le route del target anche nella
CLI greedy senza MTP. Il primo tentativo senza sessione non attivava il
consumer Mamba ed è stato scartato. Il controllo successivo senza forzare
la sessione rileva 152 promozioni pubblicate, 83 usate. Lo
strumento `tools/bench_qwen4_mamba_admission.py` di quella revisione forza lo stesso
percorso per tutti i casi, misura il processo con orologio monotono,
controlla la policy realmente attiva e richiede lo stesso hash del target.

[Matrice iniziale](../performance/qwen4-35b/ds4-upstream-20261231/port/mamba.csv)
su `78254830` e prefisso freddo. Due prompt di 96 token generati, due
ripetizioni in ordine inverso, quattro misure per mediana. Confronto
esplorativo su macchina condivisa. La suite SDK ha occupato parte di una
prova. La modalità diretta conserva graduatoria, quote e vincoli di
residenza. Salta il confronto fra score entrante e costo della vittima
moltiplicato per 1,10 più 0,05. Le profondità delle bozze restano a parte.

| NextN | Previsore | t/s | Processo s | Coppie CPU | Attesa CPU ms | Predizione ms | H2D GiB | Pubblicate | Usate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No | Spento | 21,53 | 12,23 | 6871 | 1022 | 0 | 0 | 0 | 0 |
| No | Filtro | 20,28 | 12,75 | 3520 | 715 | 451 | 2,668 | 857 | 618 |
| No | Diretto | 18,91 | 13,04 | 3494 | 757 | 467 | 3,953 | 1270 | 684,5 |
| Sì | Spento | 21,98 | 11,95 | 8456,5 | 1004 | 0 | 0 | 0 | 0 |
| Sì | Filtro | 21,37 | 12,59 | 4942 | 699 | 454 | 2,328 | 748 | 537,5 |
| Sì | Diretto | 21,69 | 12,37 | 5008 | 720 | 448 | 2,596 | 834 | 535 |

H2D somma solo il traffico degli esperti nelle fasi decode e MTP.
La colonna delle predizioni somma lavoro asincrono, in parte sovrapposto
all'inferenza. Le promozioni usate contano una volta la prima lettura
effettiva dopo la pubblicazione, anche se il valore è poi riutilizzato.
Il file distingue richieste di promozione, pubblicazioni, scarti, ricariche
e annullamenti. Con filtro e NextN, mediana di 475 candidati scartati.
Per il profilo ibrido adottato i miss vengono eseguiti dalla CPU. Non si
può trasferire il risultato a un profilo con esperti freddi su SSD.

[Ripetizione con prefisso proiettato e lessico adattivo](../performance/qwen4-35b/ds4-upstream-20261231/port/mamba-projected.csv)
su `2ef269c5`, una volta per combinazione. Tutti i 36 output delle due
matrici coincidono con il target per prompt. Con MTP il codice passa
da 26,12 t/s senza Mamba a 23,23 con il filtro e 23,99 in modalità diretta.
Per l'italiano si osservano 22,40, 21,88 e 21,04 t/s. Sul codice entrambe
le policy ottengono 367 primi accessi utili e mantengono 36 proposte
accettate su 38 cicli. La CPU esegue meno esperti ma il beneficio non
compensa stabilmente la previsione e gli scambi.

**Decisione**. Conservare il target come default. MTP resta sperimentale,
il filtro rimane attivo per chi abilita le promozioni Mamba. La previsione
diretta si attiva con `DS4_QWEN4_MAMBA_DIRECT=1`. Il confronto riguarda
l'ammissione in cache di esperti predetti dal modello nativo SSD-L a partire
dalle route confermate. Il verificatore del target rimane sempre attivo.

### Riproduzione e provenienza

Dalla radice del fork su WSL, con i due shard verificati e la toolchain
CUDA indicata nell'audit. Il codice del benchmark e i [dati](../performance/qwen4-35b/ds4-upstream-20261231/port/)
sono conservati con terminatori LF. Le due matrici usano rispettivamente
`78254830049251b2467ee133ae7cddd74a44cfb1` e
`2ef269c5e47788b7441a8057ce4dde875a8e3bcb`.
La verifica finale usa `b3e609fb8d4e6edb7119848c454373889ab14277`.
La sonda privata si compila come indicato nella
[procedura iniziale](../performance/qwen4-35b/ds4-upstream-opportunities-20261231.md#riproduzione)
con `DS4_QWEN4_MTP_PREFILL` posto a 0 e 1.

Gli strumenti `tools/bench_qwen4_mamba_*` citati qui sono disponibili alla
revisione `f7e09c34`. Misuravano modalità poi rimosse.

```bash
ev="$PWD/docs/performance/qwen4-35b/ds4-upstream-20261231"
d=$(mktemp -d "$PWD/.test-tmp/port-18495dcc.XXXXXXXX")
pack=.test-tmp/qwen4-mamba/P2.dbIGpo/ssd-l.pack
make -j4 ds4 ds4-server ds4-bench ds4_test tests/test_qwen4_cuda
make test-qwen4-reuse-gap test-qwen4-mtp-prefix test-qwen4-mamba-reuse \
     test-memory-policy-contracts test-memory-policy-matrix \
     test-qwen4-reclaim-plan test-qwen-image-cache-budget
export DS4_CUDA_QWEN4_CONV_TILES=1 DS4_CUDA_QWEN4_SKIP_DENSE_IQ=1
export DS4_CUDA_QWEN4_GDN_TWO_ROWS=1 DS4_CUDA_QWEN4_RADIX_SCAN=1
export DS4_CUDA_QWEN4_BF16_UNROLL=1
./tests/test_qwen4_cuda
set -a
source <(tr -d '\r' <config/qwen4-35b-cuda-standard.env)
set +a
export DS4_TEST_MODEL=gguf/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
python3 - "$d/prompt" <<'PY'
import json, pathlib, sys
cases = json.loads(pathlib.Path("docs/diagnostics/qwen4-35b-llamacpp-ud-q8-k-xl.json").read_bytes())["cases"]
pathlib.Path(sys.argv[1]).write_text(next(c["rendered"] for c in cases if c["id"] == "qsa-over-budget"))
PY
for warm in 0 1; do
    DS4_TEST_QWEN4_35B_MTP=1 DS4_QWEN4_MTP_PREFILL=$warm DS4_QWEN4_MTP_ADAPTIVE_VOCAB=1 \
        ./ds4_test --qwen4-sampled-draws --prompt-prefix-qwen --session-rewind-resample
done
python3 -B tests/test_qwen4_35b_live.py --sparse --model "$DS4_TEST_MODEL"
DS4_QWEN4_TIMING=2 ./ds4 --cuda -m "$DS4_TEST_MODEL" --ctx 65536 --no-mtp \
    --nothink --temp 0 --prompt-file "$d/prompt" --prefill-chunk 2048 --dump-logits "$d/logits.json"
./ds4-bench --cuda -m "$DS4_TEST_MODEL" --prompt-file "$d/prompt" --ctx-start 2048 \
    --ctx-max 2048 --ctx-alloc 4096 --prefill-chunk 2048 --gen-tokens 16 \
    --repetitions 6 --teacher-forced-decode --csv "$d/bench.csv"
python3 -B "$ev/port/check-prompt.py" "$d/prompts" "$d/prompt"
python3 -B tools/bench_qwen4_mamba_admission.py "$d/cold" "$pack" 2
DS4_QWEN4_MTP_PREFILL=1 DS4_QWEN4_MTP_ADAPTIVE_VOCAB=1 \
    python3 -B tools/bench_qwen4_mamba_admission.py "$d/projected" "$pack" 1
(cd exmekh_lib && PYTHONPATH=src .venv/bin/python -m pytest -n 3 -q && uv build --offline)
cmp exmekh_lib/dist/exmekh_lib-0.1.0-py3-none-any.whl agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl
(cd agent && uv sync --offline --locked --reinstall-package exmekh-lib && \
    COVERAGE_FILE="$d/.coverage" uv run --offline --locked pytest -n 8 -q)
(cd agent && PYTHONPATH=src .venv/bin/python "$ev/history_probe.py")
```

Per la baseline usare il binario di `7b3c3c4a` e il profilo standard senza
le cinque variabili sperimentali. Per il confronto dei kernel usare
`08df247b` con le cinque variabili. L'impronta SHA-256 del prompt è
`eac5dc5df168de914f501e15f46eee17fa33ec422a1fba91333743bdad0cd766`.
Il file SSD-L da 48 MiB, preesistente e riutilizzato sul posto, ha SHA-256
`d6aa9c7b8bf18dde86244e39fa03e39c7e168cdacd16230c8d3413eee0f6cb4f`.
Il percorso del pack è locale e va adattato su altre macchine.

### Controlli finali del binario b3e609fb

Tre prove separate con `DS4_QWEN4_MAMBA_ROUTE_AUDIT=1` confrontano
il percorso di riuso con le route di riferimento. Per ripeterle usare
il prompt `code` dello strumento con prefill proiettato e lessico adattivo,
MTP con filtro, MTP diretto e target con filtro. L'[audit](../performance/qwen4-35b/ds4-upstream-20261231/port/route-audit.csv)
registra zero divergenze su 1640 + 1640 + 3840 riusi e nessun fallback.
Le matrici temporizzate precedenti avevano l'audit disattivato.

Per il replay lungo sostituire nel prompt QSA la richiesta
`Quale codice ha la voce 17? Rispondi solo con il numero.` con
`Trascrivi tutte le voci del registro in una tabella Markdown, con una riga per voce e una colonna per il codice.`
e scrivere il risultato in `$d/long.txt`. Con le stesse cinque varianti
CUDA, eseguire per ciascuna delle due opzioni di modello.

```bash
for flag in --no-mtp --qwen4-35b-mtp-experimental; do
    DS4_CLI_FORCE_SESSION=1 DS4_QWEN4_MTP_PREFILL=1 DS4_QWEN4_MTP_ADAPTIVE_VOCAB=1 \
        ./ds4 --cuda -m "$DS4_TEST_MODEL" --ctx 65536 --prefill-chunk 2048 \
        --temp 0.85 --seed 919279 --top-p 0.95 --min-p 0.01 --nothink -n 128 \
        --prompt-file "$d/long.txt" "$flag" >"$d/$flag.txt"
done
cmp "$d/--no-mtp.txt" "$d/--qwen4-35b-mtp-experimental.txt"
```

Con 2866 token di input e 128 di generazione, output identici, 63 proposte
accettate su 64 cicli, 23,80 → 37,13 t/s in generazione e 207,43 → 191,09
t/s in prefill. È un singolo esempio tabellare ad alta prevedibilità.
Sul prompt QSA originale il confronto finale dell'intero JSON di logits
con la baseline passa di nuovo. Le [impronte dei binari](../performance/qwen4-35b/ds4-upstream-20261231/port/builds.txt)
e il [manifest delle misure](../performance/qwen4-35b/ds4-upstream-20261231/port/SHA256SUMS)
permettono di distinguere gli eseguibili delle diverse prove.

### Confronto diretto fra classico e Mamba durante il decode

Riesame del 31 dicembre su `75f0c546eb67fa19884fcf38fdc4010f8f0cf6ba`,
eseguibile `0434afdd7a09c0d30bdb7673e54c80ad3ea34142241df0e17f928eaa9790ea28`
e pack SSD-L con l'impronta indicata sopra. Nessun cambio a kernel,
dispatch o configurazione. Il confronto precedente usava una baseline
con residenza stabile e senza promozioni predittive. I due bracci
`direct` ed `evaluated` usavano entrambi Mamba.

Per isolare il predittore, ripetere gli argomenti di
`tools/bench_qwen4_mamba_admission.py:run` per `code` e `ita` con MTP,
profilo standard, le cinque varianti CUDA sopra, `DS4_QWEN4_MTP_PREFILL=1`
e `DS4_QWEN4_MTP_ADAPTIVE_VOCAB=1`. I prompt entrano in un solo chunk.
La prima previsione arriva dopo il prompt, a posizione 53 o 47, anche se
il log comune ai due percorsi la etichetta come «Mamba prefill».
Conservare il filtro di utilità, lo stride 8 e la quota massima di quattro
promozioni per layer e finestra. Applicare le variabili sotto direttamente
alla CLI, perché lo script originale forza il predittore nativo.

| Variabile | Classico | Mamba CPU |
| --- | ---: | ---: |
| `DS4_QWEN4_MAMBA_REUSE` | 1 | 1 |
| `DS4_QWEN4_MAMBA_CLASSIC` | 1 | 0 |
| `DS4_QWEN4_MAMBA_CPU_REUSE` | 0 | 1 |
| `DS4_QWEN4_MAMBA_DIRECT` | 0 | 0 |

Il [registro delle esecuzioni](../performance/qwen4-35b/ds4-upstream-20261231/port/classic/runs.csv)
riporta l'ordine e gli hash. Nei giri 0 e 1 si vede una variazione
anche senza predittore, da 10,55 a 23,54 t/s sul codice. La mediana dei
[tempi di previsione](../performance/qwen4-35b/ds4-upstream-20261231/port/classic/events.csv)
è 0,425 ms per il classico e 51,012 ms per Mamba in questi primi giri.
I giri 2 e 3 confrontano direttamente le due policy in ordine invertito.

| Giri 2 e 3, media per richiesta | Decode t/s | Coppie CPU | Attesa CPU ms | Promozioni usate / pubblicate | H2D esperti GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Codice, classico | 22,805 | 4612 | 600,16 | 356 / 539 | 1,678 |
| Codice, Mamba | 23,705 | 4690 | 621,24 | 359 / 570 | 1,774 |
| Italiano, classico | 19,325 | 5890 | 818,79 | 565 / 717 | 2,232 |
| Italiano, Mamba | 19,155 | 5426,5 | 818,82 | 618 / 778 | 2,422 |

Tutti i 20 stdout coincidono con gli hash precedenti per prompt. Stessi
cicli e accettazioni. Nei giri 2 e 3 il tempo mediano del worker è
0,3585 ms per il classico (48 eventi) e 35,431 ms per Mamba (47 eventi).
Il layer mediano di pubblicazione è rispettivamente 1 e 18. Il tempo del
worker è sovrapposto alla generazione, quindi non va sommato alla latenza.

In `ds4_qwen4_mamba_observe.inc:qwen4_mamba_score_classic` il classico
pesa frequenza e recenza. In `ds4_qwen4_mamba.c:ds4_qwen4_mamba_reuse`
il percorso CPU esegue quattro blocchi SSD, valuta 120 orizzonti per 40
layer e 256 esperti e aggrega probabilità in 15 intervalli. Usa soltanto
le route confermate. La [recall offline a 32](../performance/qwen4-35b/mamba-ssd-orizzonti-20261224.md#nuova-misura-a-origine-fissa)
sui primi 120 passi è 64,553% per M0 e 55,289% per il classico.
La metrica misura la copertura di una lista fissa. Nel sistema ibrido
`ds4_qwen4_hybrid.cuh` avvia gli scambi dopo il contributo CPU e
`ds4_qwen4_reuse.cuh:expert_reuse_apply` valuta solo candidati già richiesti.
L'eventuale guadagno comincia agli accessi successivi. La copia delle
tre matrici pesa 3342336 byte per esperto. Anche lo scambio inverso può
richiedere una copia. `ds4_qwen4_promote.cuh:promotion_wait` ordina le
letture successive contro l'evento CUDA del layer.

Campioni di `nvidia-smi --query-gpu=timestamp,pcie.link.gen.current,pcie.link.width.current,pcie.link.width.max,utilization.gpu,pcie.link.gen.max --format=csv`
confermano [Gen4 ×2](../performance/qwen4-35b/ds4-upstream-20261231/port/classic/link.csv)
anche al 92–93% di utilizzo GPU. Le misure non isolano la quota di copie
esposta al decode né la contesa sul processore. Il confronto non mostra
un vincitore stabile fra classico e Mamba. `NEED_MORE_DATA` per un cambio
di default. I [checksum](../performance/qwen4-35b/ds4-upstream-20261231/port/classic/SHA256SUMS)
coprono i CSV con terminatori LF.
