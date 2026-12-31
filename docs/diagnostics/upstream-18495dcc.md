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
