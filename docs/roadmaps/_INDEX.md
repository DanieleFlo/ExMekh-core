# Indice: roadmaps

Indice generato; non modificare a mano.

## [TODO Roadmap — Constrained Decoding DSML/JSON ad alte prestazioni](DS4_constrained_decoding_TODO_roadmap.md)

Queste regole sono vincolanti per tutti i macro-task.

- righe 13–39: **REGOLE DI ESECUZIONE** — Queste regole sono vincolanti per tutti i macro-task.
- righe 40–56: **DEFINIZIONE DI DONE GLOBALE** — Il progetto può essere considerato completato quando:
- righe 57–110: **ARCHITETTURA TARGET** — request: tools / JSON Schema
- righe 111–238: **MACRO 0 — Costruire baseline, oracle e benchmark differenziale** — Prima di cambiare l'algoritmo, rendere misurabile in modo riproducibile:
- righe 113–123: **Obiettivo** — Prima di cambiare l'algoritmo, rendere misurabile in modo riproducibile:
- righe 124–141: **Letteratura di riferimento** — Estratto chiave dall'abstract:
  - righe 126–137: **JSONSchemaBench — Geng et al., 2025** — Estratto chiave dall'abstract:
  - righe 138–141: **Perché è rilevante per DS4** — Una micro-suite costruita solo sui casi che DS4 gestisce bene rischia di ottimizzare il benchmark invece dell'algoritmo.
- righe 142–215: **Sottotask** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 144–152: **0.1 — Congelare l'oracle** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 153–165: **0.2 — Estendere il profiling** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 166–184: **0.3 — Costruire la suite DSML** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 185–205: **0.4 — Costruire la suite JSON Schema** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 206–215: **0.5 — Aggiungere benchmark esterno** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 216–222: **Criteri di uscita** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 223–238: **Stato e retrospettiva — MACRO 0** — ---
- righe 239–322: **MACRO 1 — Eliminare il doppio lavoro tra forced-prefix e costruzione della mask** — Fare una sola analisi dell'insieme dei token validi quando il decoder deve decidere se:
- righe 241–249: **Obiettivo** — Fare una sola analisi dell'insieme dei token validi quando il decoder deve decidere se:
- righe 250–264: **Letteratura di riferimento** — Estratto chiave:
  - righe 252–260: **Efficient Guided Generation — Willard & Louf, 2023 / Outlines** — Estratto chiave:
  - righe 261–264: **Interpretazione per DS4** — La decisione “token valido?”, la mask e l'eventuale determinismo devono derivare dalla stessa rappresentazione dell'insieme ammesso, non da passate vocabulary-wide indipendenti.
- righe 265–301: **Sottotask** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 267–277: **1.1 — Definire un risultato unico dell'analisi** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 278–285: **1.2 — Condividere il risultato** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 286–293: **1.3 — Correttezza** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 294–301: **1.4 — Performance** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 302–307: **Criteri di uscita** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 308–322: **Stato e retrospettiva — MACRO 1** — ---
- righe 323–453: **MACRO 2 — Rendere DSML e JSON Schema realmente incrementali** — Smettere di ricostruire o ri-parsare il prefisso per ogni candidate.
- righe 325–351: **Obiettivo** — Smettere di ricostruire o ri-parsare il prefisso per ogni candidate.
- righe 352–366: **Letteratura di riferimento** — Estratto chiave:
  - righe 354–362: **XGrammar — Dong et al., 2024** — Estratto chiave:
  - righe 363–366: **Interpretazione per DS4** — Il parser stack e lo stato semantico devono essere strutture runtime persistenti.
- righe 367–431: **Sottotask** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 369–384: **2.1 — Disegnare `constraint_state`** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 385–395: **2.2 — API incrementale** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 396–405: **2.3 — Migrare DSML** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 406–415: **2.4 — Migrare structured JSON output** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 416–422: **2.5 — Validazione differenziale** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 423–431: **2.6 — Completare la transizione semantica DSML edge-local** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 432–438: **Criteri di uscita** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 439–453: **Stato e retrospettiva — MACRO 2** — ---
- righe 454–571: **MACRO 3 — Precomputare i piece e costruire un trie byte-level del vocabolario** — Smettere di eseguire:
- righe 456–472: **Obiettivo** — Smettere di eseguire:
- righe 473–493: **Letteratura di riferimento** — Estratto chiave:
  - righe 475–483: **DOMINO — Beurer-Kellner, Fischer, Vechev, 2024** — Estratto chiave:
  - righe 484–489: **Outlines — Willard & Louf, 2023** — Riferimento concettuale:
  - righe 490–493: **Interpretazione per DS4** — Il trie deve essere costruito sui **piece reali del tokenizer**, non su stringhe teoriche della grammatica.
- righe 494–549: **Sottotask** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 496–504: **3.1 — Token piece table** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 505–513: **3.2 — Trie** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 514–522: **3.3 — Traversal con parser incrementale** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 523–530: **3.4 — Differential mode** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 531–541: **3.5 — Benchmark** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 542–549: **3.6 — Gate trie DSML edge-local** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 550–555: **Criteri di uscita** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 556–571: **Stato e retrospettiva — MACRO 3** — ---
- righe 572–674: **MACRO 4 — Separare token context-independent e context-dependent; introdurre mask precompilate** — Evitare di interpretare dinamicamente token la cui validità è già determinabile dalla parte statica dello stato grammaticale.
- righe 574–585: **Obiettivo** — Evitare di interpretare dinamicamente token la cui validità è già determinabile dalla parte statica dello stato grammaticale.
- righe 586–609: **Letteratura di riferimento** — Estratto chiave:
  - righe 588–596: **XGrammar — Dong et al., 2024** — Estratto chiave:
  - righe 597–605: **SynCode — Ugare et al., 2024** — Estratto chiave:
  - righe 606–609: **Interpretazione per DS4** — La struttura DSML statica, la sintassi JSON e molte transizioni locali possono essere trasformate in mask riusabili.
- righe 610–652: **Sottotask** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 612–619: **4.1 — Classificare lo stato** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 620–628: **4.2 — Static mask store** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 629–635: **4.3 — Dynamic frontier** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 636–643: **4.4 — Mask representation** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 644–652: **4.5 — Cache** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 653–658: **Criteri di uscita** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 659–674: **Stato e retrospettiva — MACRO 4** — ---
- righe 675–796: **MACRO 5 — Trasformare il forced-prefix in vero jump-forward deterministico** — Quando la grammatica determina una sequenza di byte/token senza lasciare scelte semantiche al modello, evitarne il normale ciclo mask → sample ripetuto.
- righe 677–682: **Obiettivo** — Quando la grammatica determina una sequenza di byte/token senza lasciare scelte semantiche al modello, evitarne il normale ciclo mask → sample ripetuto.
- righe 683–700: **Letteratura di riferimento** — Estratto chiave:
  - righe 685–696: **SGLang — Zheng et al., 2023** — Estratto chiave:
  - righe 697–700: **Interpretazione per DS4** — Le catene di transizioni singole possono essere compresse in archi/path deterministici.
- righe 701–767: **Sottotask** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 703–710: **5.1 — Definire determinismo grammaticale** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 711–719: **5.2 — Estrarre deterministic path** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 720–727: **5.3 — Tokenizzazione corretta** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 728–735: **5.4 — Sync modello** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 736–743: **5.5 — Dispatch micro-suffix** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 744–752: **5.6 — Gate reale DSML post-fix** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 753–760: **5.7 — Chiudere le regressioni JSONSchemaBench** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 761–767: **5.8 — Release gate del test globale** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 768–776: **Criteri di uscita** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 777–796: **Stato e retrospettiva — MACRO 5** — ---
- righe 797–934: **MACRO 6 — Adattare XGrammar 2 alla grammatica agentica DSML** — Evitare di ricompilare un enorme automa monolitico per ogni richiesta.
- righe 799–820: **Obiettivo** — Evitare di ricompilare un enorme automa monolitico per ogni richiesta.
- righe 821–839: **Letteratura di riferimento** — Estratto chiave:
  - righe 823–833: **XGrammar 2 — Li et al., 2026** — Estratto chiave:
  - righe 834–839: **Interpretazione per DS4** — Tool calling è precisamente un caso di grammatica dinamica: il protocollo resta quasi identico, mentre cambiano nomi tool e schemi.
- righe 840–909: **Sottotask** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 842–848: **6.0 — Design review XGrammar 2** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 849–855: **6.1 — Normalizzazione dei frammenti** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 856–862: **6.2 — Static core** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 863–872: **6.3 — TagDispatch reale** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 873–882: **6.4 — Cross-grammar cache** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 883–890: **6.5 — JIT** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 891–896: **6.6 — Valutare mask generation Earley** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 897–903: **6.7 — Valutare repetition compression** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 904–909: **6.8 — Gate A/B della XGrammar 2 adaptation** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 910–918: **Criteri di uscita** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 919–934: **Stato e retrospettiva — MACRO 6** — ---
- righe 935–1035: **MACRO 7 — Implementare Parser Stack Classification (PSC) per gli stati ad alto riuso** — Per stati/sottogrammatiche sufficientemente stabili, eliminare anche il costo runtime residuo proporzionale alla dimensione del vocabolario o al numero di candidate dinamici.
- righe 937–952: **Obiettivo** — Per stati/sottogrammatiche sufficientemente stabili, eliminare anche il costo runtime residuo proporzionale alla dimensione del vocabolario o al numero di candidate dinamici.
- righe 953–969: **Letteratura di riferimento** — Estratto chiave:
  - righe 955–965: **Efficient Grammar-Constrained Decoding via Parser Stack Classification — Li et al., 2026** — Estratto chiave:
  - righe 966–969: **Nota critica** — PSC è molto recente.
- righe 970–1012: **Sottotask** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 972–980: **7.1 — Identificare candidati PSC** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 981–988: **7.2 — Costruire classifier prototype** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 989–996: **7.3 — Break-even** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 997–1004: **7.4 — Hybrid selection** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1005–1012: **7.5 — Validazione** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 1013–1018: **Criteri di uscita** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 1019–1035: **Stato e retrospettiva — MACRO 7** — ---
- righe 1036–1130: **MACRO 8 — Sovrapporre constraint computation e inferenza; integrare speculative decoding solo dopo** — Una volta ridotto il costo algoritmico del constraint engine, togliere dal critical path la quota CPU residua sovrapponendola all'eval GPU quando possibile.
- righe 1038–1044: **Obiettivo** — Una volta ridotto il costo algoritmico del constraint engine, togliere dal critical path la quota CPU residua sovrapponendola all'eval GPU quando possibile.
- righe 1045–1064: **Letteratura di riferimento** — Il paper descrive il co-design fra grammar engine e inference engine per sovrapporre il grammar processing all'esecuzione GPU.
  - righe 1047–1053: **XGrammar — Dong et al., 2024** — Il paper descrive il co-design fra grammar engine e inference engine per sovrapporre il grammar processing all'esecuzione GPU.
  - righe 1054–1060: **DOMINO — Beurer-Kellner et al., 2024** — DOMINO combina pre-computation, allineamento subword e speculative decoding.
  - righe 1061–1064: **Interpretazione per DS4** — Non usare MTP per nascondere un constraint engine ancora inefficiente: prima ridurre il lavoro; poi sovrapporlo e infine speculare.
- righe 1065–1108: **Sottotask** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1067–1074: **8.1 — Overlap CPU/GPU** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1075–1082: **8.2 — Double buffering** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1083–1090: **8.3 — Speculative prerequisites** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1091–1100: **8.4 — Constrained MTP** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1101–1108: **8.5 — Benchmark** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 1109–1114: **Criteri di uscita** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 1115–1130: **Stato e retrospettiva — MACRO 8** — ---
- righe 1131–1265: **MACRO 9 — Hardening, adaptive policy e rimozione del full-scan dal percorso normale** — Integrare i backend sviluppati in una policy adattiva e dimostrare che la scansione completa del vocabolario è diventata un fallback eccezionale.
- righe 1133–1158: **Obiettivo** — Integrare i backend sviluppati in una policy adattiva e dimostrare che la scansione completa del vocabolario è diventata un fallback eccezionale.
- righe 1159–1171: **Letteratura di riferimento** — Questa macro-task sintetizza i risultati di:
- righe 1172–1238: **Sottotask** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1174–1183: **9.1 — Adaptive backend selection** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1184–1196: **9.2 — Safety** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1197–1212: **9.3 — End-to-end regression suite** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1213–1227: **9.4 — Performance gate** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1228–1238: **9.5 — Cleanup** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 1239–1246: **Criteri di uscita** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 1247–1265: **Stato e retrospettiva — MACRO 9** — ---
- righe 1266–1297: **ORDINE VINCOLANTE CONSIGLIATO** — MACRO 0 Baseline + oracle
- righe 1298–1343: **METRICHE DA MANTENERE FINO ALLA FINE** — ---
- righe 1300–1308: **Correttezza** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 1309–1322: **Constraint engine** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 1323–1330: **Compilation** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 1331–1343: **Inference end-to-end** — ---
- righe 1344–1375: **FONTI PRINCIPALI** — 1.
- righe 1376–1418: **TEMPLATE REPORT FINALE** — Da compilare al termine di MACRO 9.
- righe 1380–1395: **Risultato complessivo** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 1396–1410: **Contributo di ogni macro-task** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 1411–1418: **Conclusioni** — Sezione strutturale; consultare il contenuto locale indicato.

## [Constrained JSON e DSML: piano di completamento](constrained-json-decoding-plan.md)

**Completato quando:** un singolo token puo attraversare apertura tool, invoke,

- righe 7–18: **1. Simulatore incrementale del candidate DSML** — **Completato quando:** un singolo token puo attraversare apertura tool, invoke,
- righe 19–28: **2. Stato incrementale senza tail arbitrario** — **Completato quando:** il filtro riparte dallo stato persistente e dal primo byte
- righe 29–43: **3. Parser JSON incrementale e JSON Schema** — **Completato quando:** ogni chiusura di un valore JSON viene ammessa soltanto se
- righe 44–60: **4. Tool call vincolate end-to-end** — **Completato quando:** nome tool, nomi parametri, forma JSON e schema completo
- righe 61–75: **5. Output JSON Schema vincolati** — **Completato quando:** Chat Completions `response_format` e Responses
- righe 76–89: **6. Robustezza, regressioni e verifica** — **Completato quando:** la suite server passa senza regressioni e i casi limite
- righe 90–103: **7. Thinking con output e tool call strict** — **Completato quando:** il reasoning resta libero e separato fino al primo
- righe 104–125: **8. Fast-forward deterministico dei token vincolati** — **Completato quando:** chiavi, separatori, chiusure, `const`, rami enum gia
- righe 126–138: **Limiti intenzionali** — al primo `</think>`; subito dopo deve iniziare il documento JSON, senza whitespace
- righe 139–146: **Ultima verifica model-backed** — Chat e Responses con thinking, tool senza argomenti e tentativi adversariali
- righe 147–170: **Verifica Flash Next del 3 ottobre 2026** — preservando `const`/`enum`, required, nullable e i vincoli dei sibling.

## [Avvio guidato e impostazioni di sistema di ExMekh](core-setup-system-settings-20261111.md)

Al primo avvio `./start-ds4-server.sh` rende Core raggiungibile con zero modelli caricati.

- righe 5–12: **Esperienza prevista** — Al primo avvio `./start-ds4-server.sh` rende Core raggiungibile con zero modelli caricati.
- righe 13–41: **Navigazione e contenuto delle pagine** — L'intestazione mostra il server connesso e il passaggio corrente.
  - righe 15–27: **Percorso guidato** — L'intestazione mostra il server connesso e il passaggio corrente.
  - righe 28–41: **Impostazioni dopo l'avvio** — Da desktop una navigazione laterale identifica la pagina attiva.
- righe 42–62: **Stati che governano la navigazione** — Core applica il vincolo anche alle API di inferenza.
  - righe 56–62: **Download, verifica e caricamento** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 63–102: **Confine tra Core e Agent** — Il launcher documentato entra in **modalità gestita** per default e accetta una modalità manuale esplicita per chi usa già gli argomenti del server o gli script di qualifica.
  - righe 70–77: **Avvio del processo** — Il launcher documentato entra in **modalità gestita** per default e accetta una modalità manuale esplicita per chi usa già gli argomenti del server o gli script di qualifica.
  - righe 78–94: **Contratto HTTP proposto** — Un prefisso separato `/v1/manage` distingue il provisioning dal contratto di inferenza esistente.
  - righe 95–102: **Catalogo, stime e persistenza** — 1.
- righe 103–114: **Fasi di implementazione e accettazione** — Il primo rilascio utile comprende le fasi 1–4 per la chat.
- righe 115–129: **Implementazione e verifiche** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 122–129: **Riesame delle responsabilità** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 130–135: **Riferimenti nel checkout** — Sezione strutturale; consultare il contenuto locale indicato.

## [Roadmap: tempi morti CPU/GPU nell'inferenza Qwen](inference-idle-time-roadmap.md)

Migliorare il tempo end-to-end a contesti diversi tramite scheduling, senza

- righe 3–13: **Obiettivo e invarianti** — Migliorare il tempo end-to-end a contesti diversi tramite scheduling, senza
- righe 14–26: **Metodo e criteri** — Ogni esperimento registra ipotesi, modifica, comandi, artefatti, correttezza,
- righe 27–47: **Sequenza** — streaming e sampled MTP.
- righe 48–424: **Registro** — Letture via PowerShell/WSL fuori dal sandbox riuscite con auto-review.
  - righe 50–57: **Preparazione** — Letture via PowerShell/WSL fuori dal sandbox riuscite con auto-review.
  - righe 58–89: **0. Baseline e gate iniziali (completato)** — Build esplicita: `make -j2 ds4 ds4-server ds4-bench ds4_test ds4_server_test CUDA_ARCH=sm_86`.
  - righe 90–109: **1. Begin/finish + postprocessing (completato, REJECT standalone)** — Implementato prototipo batched con enqueue separato da wait.
  - righe 110–128: **2a. Lookahead dei constraint engine-only (completato, REJECT)** — L'analisi corrente non e CPU-only rispetto alla sessione: legge logits e
  - righe 129–139: **6a. Provenienza dei benchmark server (completato, KEEP correctness)** — Durante il primo run e emerso che server-curve/constrained-server calcolavano
  - righe 140–153: **3. Readback pinned: gate numerico intermedio** — Prototipo CUDA con un buffer pinned persistente, stream di copia nonblocking,
  - righe 154–163: **4. SSE bounded: gate trasporto intermedio** — Prototipo con writer request-scoped e limite 256 KiB; send/poll nel consumer,
  - righe 164–186: **3. Conferma stream-sync/pinned (completato, REJECT)** — `idle-readback-confirm/results.json`: stesso binario congelato
  - righe 187–216: **4. SSE asincrono (completato, REJECT per questi workload)** — Risultati `idle-sse-fast/results.json` e `idle-sse-slow/results.json`:
  - righe 217–247: **2b. Revisione constraint: callback dopo submission (gate intermedi)** — Dopo il rifiuto del lookahead engine-only, provata una sola revisione piu ampia:
  - righe 248–278: **5. MTP sampled: bulk e segmentazione (gate intermedi)** — Variante CUDA circoscritta al verifier sampled: staging pinned persistente,
  - righe 279–311: **2b. Conferma a ordine invertito e candidato ripulito** — `idle-callback-reverse-candidate` eseguito prima di
  - righe 312–333: **5. Conferma MTP sampled (completato, REJECT)** — `idle-mtp-segment-confirm/results.json`, stesso binario congelato
  - righe 334–367: **2b. Gate del candidato ripulito (completato, REJECT)** — Build, test server e nuovi test maschera/RNG/cancellazione: PASS.
  - righe 368–395: **6. Chiusura tecnica e altre idee** — Il callback post-submission e il readback realmente segmentato sono le due
  - righe 396–424: **6. Validazione finale completata (2026-09-18)** — Sorgenti di inferenza finali identici alla baseline iniziale.

## [Piano server: edit XML v2 e storico del masking v1](interactive-edit-file-server-plan.md)

dopo ogni path, una call ID e nuovi exchange ID/indici per i singoli edit.

- righe 11–69: **Implementazione v2** — dopo ogni path, una call ID e nuovi exchange ID/indici per i singoli edit.
- righe 70–75: **Storico v1 del 9 ottobre 2026** — Le sezioni seguenti conservano il piano, il wire e la qualifica precedenti.
- righe 76–83: **1. Obiettivo e confini** — DS4 deve generare prima i campi dichiarati nella configurazione, sospendere la tool call quando sono tutti completi, ricevere dati di controllo dal runtime e completare la stessa chiamata con vincoli dinamici sugli argom…
- righe 84–97: **2. Invarianti del comportamento** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 98–113: **3. Componenti da riutilizzare e responsabilità** — L'orchestrazione attuale vive soprattutto in ds4_server.c; filtri, analisi del vocabolario e snapshot della sessione sono esposti da ds4.h.
- righe 114–221: **4. Contratto wire da congelare nella prima fase** — Il server implementa il contratto v1.
  - righe 118–169: **4.1 Riutilizzo di extra_body.agentic, configurazione e negoziazione** — La struttura attuale è già adatta: `AgenticScope.build_extra()` costruisce `{"agentic": {...}}` con `agent_context_id`, `allowed_tools`, `allowed_skills` ed eventualmente `operation=return` e `skill_call_id`.
  - righe 170–179: **4.1.1 Campi prioritari e sospensione generale** — Generare i campi di `first_fields` nell'ordine dichiarato.
  - righe 180–211: **4.2 Sospensione e risposta del runtime** — {
  - righe 212–221: **4.3 Completamento, contabilità e replay** — Al completamento produrre una normale function call con argomenti JSON completi e la call ID originaria.
- righe 222–241: **5. Sospensione e vita della continuazione** — generating → awaiting_input → generating → completed
- righe 242–249: **6. Confine esatto del gruppo prioritario** — Estendere il tracker della sintassi realmente generata da ciascun modello e la conversione in argomenti JSON.
- righe 250–286: **7. Tipo dinamico di old_text** — Comporre tre rami nella grammatica dell'argomento: selezione letterale da inizio riga, all e line[N].
  - righe 254–268: **7.1 Maschera del prossimo passo** — 1.
  - righe 269–274: **7.2 Composizione con i percorsi ottimizzati esistenti** — Il vincolo dinamico deve intersecare ogni percorso di accettazione: maschere statiche, fast path delle stringhe libere, token dichiarati unconditional, sequenze forzate e verifier.
  - righe 275–286: **7.3 Marcatori e new_text** — I marcatori devono occupare l'intero campo, senza spazi, ripetizioni o aggiunte.
- righe 287–298: **8. Temperatura zero e MTP locale** — Per old usare temperatura effettiva 0 dopo il masking, selezionando il migliore token ammesso.
- righe 299–344: **9. Ordine di realizzazione e criteri di completamento** — Completamento: le fixture descrivono ogni transizione e non esiste ambiguità fra tool completo, sospensione e rifiuto.
  - righe 301–308: **Fase 1 — Congelare il contratto** — Completamento: le fixture descrivono ogni transizione e non esiste ambiguità fra tool completo, sospensione e rifiuto.
  - righe 309–318: **Fase 2 — Protocollo e storage senza masking testuale** — Completamento: un runtime simulato può sospendere/riprendere/rifiutare senza argomenti anticipati né snapshot file nel prompt; il rifiuto lascia una history canonica riproducibile.
  - righe 319–327: **Fase 3 — Vincoli dinamici e marcatori** — Completamento: nessun token accettato viola inizio riga, compatibilità letterale o regole di chiusura; il modello può continuare dopo l'unicità.
  - righe 328–335: **Fase 4 — MTP e flussi multipli** — Completamento: parità greedy con MTP spento e corrispondenza esatta di stream, chiamate ed esiti.
  - righe 336–344: **Fase 5 — Qualifica e documentazione finale** — L'integrazione con la libreria richiede il lavoro client del TODO e resta una verifica successiva; non fa parte di questa consegna server.
- righe 345–361: **10. Matrice di verifica** — Usare come riferimento un filtro semplice della maschera corrente e confrontarlo con il percorso ottimizzato sul vocabolario intero; non scrivere test che si limitino a replicare l'implementazione.
- righe 362–365: **11. Definizione di completamento** — Il lavoro server è completo quando tutte le fasi sono verificate per la matrice dichiarata, la libreria può usare il contratto senza fallback silenziosi e una chiamata può essere sospesa, rifiutata o completata con ident…
- righe 366–399: **12. Qualifica locale del 9 ottobre 2026** — Implementazione disponibile in `ds4_server.c`, `ds4_interactive_config.h`, `ds4_interactive_grammar.h`, `ds4_interactive_runtime.h`, `ds4_interactive_edit.h` e `ds4_edit_constraint.h`.
- righe 400–418: **13. Revisione delle responsabilità** — Il protocollo ora conserva configurazione e stato opachi del comportamento.

## [ExMekh-core — Live Task Harness](live-task-harness.md)

Sostituire i live test agentici frammentati con un numero ridotto di task realistici, complessi e multi-turn, mantenendo la capacità di rilevare regressioni funzionali, errori di protocollo, problemi di history, anomalie…

- righe 8–48: **1. Obiettivo** — Sostituire i live test agentici frammentati con un numero ridotto di task realistici, complessi e multi-turn, mantenendo la capacità di rilevare regressioni funzionali, errori di protocollo, problemi di history, anomalie…
  - righe 16–26: **1.1 Risultati attesi** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 27–34: **1.2 Non obiettivi** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 35–40: **1.3 Modello della fase iniziale** — **Qwen4-35B-A3B Unsloth `Q8_0`** è l'unico modello previsto per le esecuzioni live di questa roadmap, inclusi baseline M0, MVP, ripetizioni, confronto di migrazione e qualificazione.
  - righe 41–48: **1.4 Qualifica delle prestazioni CUDA** — Per Qwen4-35B-A3B `Q8_0` su CUDA la priorità è il prefill di prefissi inediti, seguito dal decode target-only.
- righe 49–77: **2. Componenti esistenti da riutilizzare** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 70–77: **2.1 Lacune rilevate nell'audit esistente** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 78–123: **3. Architettura** — flowchart TD
  - righe 101–114: **3.1 Responsabilità** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 115–123: **3.2 Vincoli architetturali** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 124–208: **4. Catalogo iniziale dei live task** — I cinque task rappresentano famiglie di scenari da eseguire con Qwen4-35B-A3B.
  - righe 128–146: **LT-01 — Project Workflow** — **Obiettivo:** riparare ed estendere un piccolo progetto Python reale in un workspace preparato dal runner.
  - righe 147–161: **LT-02 — Hierarchical Investigation** — **Obiettivo:** risolvere un problema distribuito in documenti e componenti accessibili attraverso capability differenti.
  - righe 162–177: **LT-03 — Long-running Conversation** — **Obiettivo:** proseguire una conversazione articolata con vincoli iniziali, documenti estesi, cambi di requisito, compaction e ricaricamento della sessione.
  - righe 178–193: **LT-04 — Interruption and Recovery** — **Obiettivo:** verificare la resilienza di un task complesso quando l'utente modifica la richiesta o interrompe l'esecuzione.
  - righe 194–208: **LT-05 — Multimodal Analysis** — **Obiettivo:** analizzare un dossier con immagini, PDF e testo, confrontarne i contenuti e produrre un report verificabile.
- righe 209–232: **5. Contratto degli scenari** — Ogni task deve definire:
- righe 233–273: **6. Modello di valutazione** — Verificare soltanto contratti effettivamente applicabili all'esecuzione osservata:
  - righe 235–248: **6.1 Hard invariants — gate automatici** — Verificare soltanto contratti effettivamente applicabili all'esecuzione osservata:
  - righe 249–252: **6.2 Task outcome — qualità funzionale** — Valutare il risultato attraverso oracle indipendenti: test del progetto, hash, dati attesi, schema richiesto, fatti verificabili.
  - righe 253–258: **6.3 Intelligent inspection — revisione esterna** — Valutare le evidenze per riconoscere loop, recupero dagli errori, incoerenze, omissioni, tool ridondanti, prompt ambigui, context degradation, prefill inutili, restore e I/O superflui.
  - righe 259–273: **6.4 Stati indipendenti** — Non utilizzare `pytest.skip()` dopo un'esecuzione soltanto perché il modello ha scelto un percorso inatteso.
- righe 274–312: **7. CLI unica per esecuzione e investigazione** — Entry point proposto dalla root della repository:
  - righe 291–301: **7.1 Comportamento** — Lo script shell deve delegare a `uv run python -m live_tasks`, risolvendo correttamente la root e preservando l'exit status.
  - righe 302–312: **7.2 Exit code proposti** — Il report conserva tutte le dimensioni anche quando si applica un solo exit code; precedenza proposta `1 > 2 > 3 > 0`.
- righe 313–363: **8. Evidence collector e correlazione** — Riutilizzare i callback disponibili nel runner:
  - righe 315–327: **8.1 Eventi agentici** — Riutilizzare i callback disponibili nel runner:
  - righe 328–339: **8.2 Server capture** — Riutilizzare `HttpDiagnosticsClient`, `JsonlDiagnosticsReader`, `AuditSession`, `AuditPolicy` e `TraceAuditor`.
  - righe 340–363: **8.3 Schema minimo della timeline** — {
- righe 364–405: **9. History abbreviata e report per l'agente** — Generare la vista sintetica in modo deterministico, senza chiamate a un LLM per riassumere preventivamente le evidenze.
  - righe 366–376: **9.1 Regole di abbreviazione** — Generare la vista sintetica in modo deterministico, senza chiamate a un LLM per riassumere preventivamente le evidenze.
  - righe 377–397: **9.2 Esempio di output (sintetico, non misurato)** — LIVE TASK: project_workflow | run=run-0042
  - righe 398–405: **9.3 Metriche** — Correlare `prefill_ms` e `prefill_tps` dai record server con token effettivamente elaborati, token recuperati e TTFT lato client.
- righe 406–444: **10. Artefatti per run** — agent/.test-tmp/live-tasks/<run-id>/
  - righe 437–444: **10.1 Manifest e isolamento** — Registrare commit e stato dirty, versione scenario, seed quando supportato, modello effettivo, versione ExMekh-Lib, provider/API, backend, parametri di inferenza, capability/profile, hardware disponibile, configurazione …
- righe 445–482: **11. Coverage dinamica e migrazione** — Per ogni capability conservare target, stato osservato, evento/evidenza, oracle applicato ed eventuale motivazione di mancata copertura.
  - righe 447–463: **11.1 Registro di coverage** — Per ogni capability conservare target, stato osservato, evento/evidenza, oracle applicato ed eventuale motivazione di mancata copertura.
  - righe 464–482: **11.2 Matrice iniziale di migrazione** — Prima di rimuovere un test, mappare ogni suo contratto a un oracle o invariante del nuovo task, a un test deterministico, oppure a un probe conservato.
- righe 483–522: **12. Protocollo investigativo per l'agente sviluppatore** — L'agente esterno è il valutatore intelligente.
  - righe 498–518: **12.1 Formato finding** — id: F-003
  - righe 519–522: **12.2 Confronto tra run** — Confrontare outcome, coverage, finding per categoria/codice, metriche aggregate e metriche per fase.
- righe 523–564: **13. Organizzazione dei file proposta** — ExMekh-core/
- righe 565–635: **14. Roadmap di implementazione** — **Done:** baseline riproducibile, perimetro documentato e nessun test rimosso.
  - righe 567–575: **M0 — Inventario e baseline** — **Done:** baseline riproducibile, perimetro documentato e nessun test rimosso.
  - righe 576–584: **M1 — Evidence capture affidabile** — **Done:** trace registrate o simulate producono artefatti completi; eventuali perdite sono esplicite; nessun errore viene trasformato in pass silenzioso.
  - righe 585–594: **M2 — Timeline e diagnostica consultabile** — **Done:** l'agente può ricostruire un'esecuzione registrata senza accedere al modello o leggere manualmente l'intero log.
  - righe 595–604: **M3 — MVP con LT-01 Project Workflow** — **Done:** un task reale end-to-end produce report abbreviato, evidenze raw, esito funzionale indipendente e coverage osservata.
  - righe 605–614: **M4 — Estensione dei task** — **Done:** cinque famiglie eseguibili separatamente, con limiti e prerequisiti espliciti; ogni coverage dichiarata è supportata da evidenze.
  - righe 615–624: **M5 — Validazione diagnostica e confronto** — **Done:** regressioni note e casi negativi non vengono nascosti dall'abbreviazione; gli errori oggettivi sono rilevati automaticamente e le anomalie non deterministiche risultano investigabili.
  - righe 625–635: **M6 — Migrazione e adozione** — **Done:** riduzione misurata del costo della suite, nessun contratto rimosso senza copertura sostitutiva, workflow documentato e utilizzabile dall'agente sviluppatore.
- righe 636–651: **15. Criteri di accettazione globali** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 652–660: **16. Decisioni e limiti della proposta** — **Priorità immediata:** M0 → M1 → M2 → M3.

## [Piano di supporto Metal del fork su Apple Silicon](metal-apple-silicon-support-20261028.md)

Il piano copre i modelli LLM, image ed embedding e i flussi fondamentali di ExMekh.

- righe 8–47: **1. Obiettivo e macchina di riferimento** — Il piano copre i modelli LLM, image ed embedding e i flussi fondamentali di ExMekh.
- righe 48–71: **2. Risultati dell'ispezione del fork** — Riferimento sorgenti: `837894c2af5aaf3382dfc0a0750689baee73363e`.
- righe 72–124: **3. Budget: working set dello streaming nella memoria disponibile** — Le dimensioni seguenti provengono dall'audit Qwen27
- righe 125–152: **4. Milestone e dipendenze** — Ogni task parte `PLANNED`.
- righe 153–198: **5. T00–T02: fondamenta, build e controllo della memoria** — hash, unità GB/GiB e spazio SSD.
- righe 199–299: **6. T03: porting del 27B senza alterare il modello** — **Regola utente aggiornata il primo novembre 2026:** ogni nuova differenza
  - righe 201–256: **6.1 Confronti ripetuti con Strata durante la scrittura dei kernel** — **Regola utente aggiornata il primo novembre 2026:** ogni nuova differenza
  - righe 257–299: **6.2 Implementazione e gate del 27B** — matvec di decode, prefill multi-riga e MTP.
- righe 300–346: **7. T04: portare le funzionalità del fork, oltre la chat** — **Implementazione aggiornata al 31 ottobre 2026:** T06 e Quick Chat reali
- righe 347–401: **8. T05: MTP e vision con picchi controllati** — **Implementazione aggiornata al 31 ottobre 2026:** MTP Qwen27 usa ora il
- righe 402–510: **9. T06: streaming SSD Metal, prima Flash e poi Qwen27 a 8k** — Lo streaming di questa milestone riguarda **i pesi da SSD**, distinto dallo
  - righe 413–457: **9.1 T06-A: completare e avviare Flash streamed** — transitori del Q2 reale.
  - righe 458–510: **9.2 T06-B: aggiungere lo streaming dei pesi densi del 27B** — minimo 27B a **8192/64**: embedding/output, proiezioni dei 64 layer,
- righe 511–615: **10. T07: lifecycle, embeddings e immagini della suite** — Questa milestone verifica funzionalità fondamentali del fork.
  - righe 574–615: **10.1 Matrice obbligatoria delle funzioni fondamentali** — La matrice deve essere mantenuta per backend, modello, profilo e hardware.
- righe 616–694: **11. Strategia di test contenuta** — **Nuova fase richiesta il 2 novembre 2026:** ottimizzare l'inferenza Metal
- righe 695–834: **12. T08: criteri di consegna e regressioni** — Aggiornamento6novembre: la campagna T08
  - righe 745–834: **12.1 Registro di esecuzione** — fallisce in `ds4_bundle.c` per nomi dei timestamp nascosti dalle feature

## [Ottimizzazione dell'inferenza Metal, un modello alla volta](metal-inference-performance-20261102.md)

e ms/token; per embedding latenza/throughput e per image tempi delle fasi e

- righe 84–105: **1. Regole permanenti** — e ms/token; per embedding latenza/throughput e per image tempi delle fasi e
- righe 106–130: **2. Ordine e avanzamento** — Riesame del 12 novembre sul prefill di Core gestito.
- righe 131–165: **3. Ciclo da ripetere per ciascun intervento** — 1.
- righe 166–190: **4. Scheda delle fonti obbligatoria, per esperimento** — La scheda precede il codice nel report dell'esperimento e contiene:
- righe 191–249: **5. Baseline e strumenti della prima campagna Flash** — Profilo iniziale qualificato: Flash Metal streamed,
- righe 250–278: **6. Piccoli incrementi, pacchetti e dispatch per caso** — Ogni incremento positivo credibile entra nel registro, anche sotto l'1–2%.
- righe 279–294: **7. Backlog Flash iniziale: ipotesi, non classifica misurata** — Prima attivare soltanto l'ID giustificato dalla baseline.
- righe 295–357: **8. Ricognizione del 2 novembre e fonti di ingresso** — Checkout iniziale pulito: `1544bb91eafaefefe32862ab408c412f0beed354`.
- righe 358–584: **9. Registro da aggiornare a ogni iterazione** — Artefatti per esperimento in
  - righe 430–445: **Continuazione Qwen27: cache adattiva e pack per layer** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 446–584: **Qwen Image 2.1 Turbo** — Sezione strutturale; consultare il contenuto locale indicato.

## [Piano di implementazione: suite multimodale nativa DS4](native-multimodal-suite-implementation-20261020.md)

Una sola istanza DS4 deve servire LLM, Qwen-Image-2.1-Turbo ed EmbeddingGemma 2, decidendo dinamicamente quali componenti tenere in GPU, spostare o ricaricare, senza perdita di conversazione.

- righe 7–23: **1. Risultato atteso e invarianti vincolanti** — Una sola istanza DS4 deve servire LLM, Qwen-Image-2.1-Turbo ed EmbeddingGemma 2, decidendo dinamicamente quali componenti tenere in GPU, spostare o ricaricare, senza perdita di conversazione.
- righe 24–31: **2. Regole per completare un task** — Ogni task parte `PLANNED`, passa a `IN_PROGRESS` e diventa `DONE` solo con i propri gate superati e artefatti verificabili.
- righe 32–46: **3. Milestone, ordine e dipendenze** — Ordine critico: `T00 → T01 → T02 → T03 → T04 → T05`.
- righe 47–63: **4. T00 — Congelare fonti, baseline e criteri numerici** — **Dipendenze:** nessuna.
- righe 64–79: **5. T01 — Congelare i contratti pubblici e interni** — **Dipendenze:** T00.
- righe 80–96: **6. T02 — Separare contesti modello e lifecycle del runtime** — **Dipendenze:** T00, T01.
- righe 97–113: **7. T03 — Registro risorse e accounting su GPU, RAM e SSD** — **Dipendenze:** T02.
- righe 114–131: **8. T04 — Generalizzare sospensione, checkpoint e rilascio pesi** — **Dipendenze:** T02, T03.
- righe 132–154: **9. T05 — Ammissione, pianificazione e transazione comune** — **Dipendenze:** T03, T04.
- righe 155–177: **10. T06 — Manifest, conversione e loader dei nuovi componenti** — **Dipendenze:** T00, T01, T02.
- righe 178–198: **11. T07 — Primitive numeriche e kernel CUDA comuni** — **Dipendenze:** T00, T02, T06.
- righe 199–217: **12. T08 — Encoder Qwen3-VL per Qwen Image** — **Dipendenze:** T06, T07.
- righe 218–234: **13. T09 — DiT single-stream, scheduler Turbo e prefix cache** — **Dipendenze:** T06, T07.
- righe 235–250: **14. T10 — VAE Qwen 2.1, immagini reference e RGBA** — **Dipendenze:** T06, T07.
- righe 251–275: **15. T11 — Pipeline image nativa funzionale** — **Dipendenze:** T08, T09, T10.
- righe 276–299: **16. T12 — Backbone testuale EmbeddingGemma 2 e pooling** — **Dipendenze:** T06, T07.
- righe 300–314: **17. T13 — Media e preprocessing deterministico** — **Dipendenze:** T00, T01, T06.
- righe 315–329: **18. T14 — Encoder vision e video EmbeddingGemma 2** — **Dipendenze:** T12, T13.
- righe 330–342: **19. T15 — Encoder audio EmbeddingGemma 2** — **Dipendenze:** T12, T13.
- righe 343–358: **20. T16 — Embedding multimodali composti e piano selettivo** — **Dipendenze:** T12, T14, T15.
- righe 359–382: **21. T17 — Registro modelli, HTTP e gestione dei risultati** — **Dipendenze:** T01, T05, T11, T16.
- righe 383–417: **22. T18 — Client semplice e integrazione ExMekh-lib** — **Dipendenze:** T17.
- righe 418–438: **23. T19 — Prefetch, streaming per gruppi e mantenimento adattivo** — **Perimetro concordato il 22 ottobre:** completare la consegna funzionale e
- righe 439–453: **24. T20 — Quantizzazione e ottimizzazioni numeriche misurate** — **Dipendenze:** T00, T07, T11, T16; T19 per confronti su streaming.
- righe 454–477: **25. T21 — Qualificazione integrata, guasti e regressioni** — **Dipendenze:** T17, T18, T19; tutti i profili promossi da T20.
- righe 478–495: **26. T22 — Packaging, documentazione e consegna** — **Dipendenze:** T21.
- righe 496–516: **27. Matrice obbligatoria di memoria e ripristino** — La matrice usa budget controllati e allocazioni possedute; si aggiungono prove reali sulla memoria libera della 3090.
- righe 517–554: **28. Gate numerici, di qualità e prestazionali** — Le soglie full-vocabulary dei LLM esistenti restano valide e non vengono allargate da questo piano.
  - righe 519–528: **28.1 Gate numerici** — Le soglie full-vocabulary dei LLM esistenti restano valide e non vengono allargate da questo piano.
  - righe 529–545: **28.2 Corpus di accettazione proposto** — Il corpus minimo viene congelato in T00 prima delle ottimizzazioni; può essere ampliato con un nuovo manifest, mantenendo i casi precedenti.
  - righe 546–554: **28.3 Gate prestazionali e memoria** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 555–563: **29. Definizione di completamento globale** — Il lavoro di implementazione è completo quando T00–T19, T21 e T22 sono `DONE`, T20 ha una valutazione esplicita dei candidati e tutti i profili effettivamente pubblicati hanno superato i rispettivi gate.

## [Piano di azione: Flash Next veloce, Qwen27 protetto](qwen-flash-performance-action-plan-20261004.md)

L'audit indica che la gerarchia VRAM/RAM/SSD è una base valida, ma il percorso Flash CUDA non sfrutta ancora bene la sovrapposizione fra I/O, trasferimenti e calcolo.

- righe 3–10: **Perimetro e verdetto — 4 ottobre 2026** — L'audit indica che la gerarchia VRAM/RAM/SSD è una base valida, ma il percorso Flash CUDA non sfrutta ancora bene la sovrapposizione fra I/O, trasferimenti e calcolo.
- righe 11–20: **1. Evidenze hardware e limiti del confronto** — Riferimento locale: report residency e qualifiche.
- righe 21–31: **2. Cosa è stato fatto bene** — 1.
- righe 32–49: **3. Colli di bottiglia e rischi visibili nel codice** — I numeri di riga si riferiscono al working tree osservato e potranno cambiare.
- righe 50–61: **4. Interpretazione delle misure esistenti** — Non usare la ripetizione identica del prompt per rappresentare il caso generale.
- righe 62–76: **5. Fonti esterne: idee trasferibili e incompatibilità** — Fonti consultate il 4 ottobre 2026.
- righe 77–137: **6. Sequenza operativa e criteri di uscita** — Uscita: baseline riproducibile e matrice di isolamento.
  - righe 79–87: **Fase 0 — Congelare baseline e proteggere Qwen27** — Uscita: baseline riproducibile e matrice di isolamento.
  - righe 88–96: **Fase 1 — Diagnosi corta del percorso critico** — Uscita: separare limiti di PCIe/SSD, CPU di gestione e GPU; ipotesi falsificabile per il primo intervento.
  - righe 97–106: **Fase 2 — Pipeline degli esperti, byte e matematica invariati** — Uscita: correctness breve PASS, riduzione misurabile dei gap e miglioramento end-to-end sul workload nuovo/caldo pertinente.
  - righe 107–116: **Fase 3 — Prefill e memoria per scenario** — Uscita: configurazione per capacità hardware e scenario, con fallback.
  - righe 117–126: **Fase 4 — Parità dell'agente e costo dei checkpoint** — Uscita: successo numerico e applicativo distinti, nessun full-prefill del parent quando esiste uno snapshot valido.
  - righe 127–137: **Fase 5 — Qualifica progressiva e portabilità** — Uscita: un candidato viene promosso solo per hardware/scenari verificati.
- righe 138–143: **7. Backlog successivo, solo se giustificato dai profili** — CUDA Graph per sottografi stabili dopo aver rimosso readback/allocazioni dinamiche dal percorso; ottimizzazioni attention/GDN e MMQ per le shape davvero dominanti; gestione KV paginata o tiered senza nuova quantizzazione…
- righe 144–155: **8. Provenienza locale dell'audit** — Hash SHA-256 letti durante l'audit:
- righe 156–164: **9. Prima implementazione e qualifica — 4 ottobre 2026** — Il registro di implementazione e qualifica descrive il codice risultante, i comandi riproducibili, i gate e le prestazioni.

## [Roadmap di integrazione Qwen3.8 27B UD-Q4_K_S](qwen38-implementation-roadmap.md)

Il report del 1 ottobre 2026

- righe 11–19: **Vision dopo il merge upstream** — Il report del 1 ottobre 2026
- righe 20–36: **Obiettivo e criterio di completamento** — Portare `Qwen3.8-27B-UD-Q4_K_S.gguf` allo stesso livello funzionale del target
- righe 37–52: **Stato sintetico** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 53–70: **Fase 0 — Baseline, fonti e invarianti** — knowledge base e la scheda RTX 3090.
- righe 71–105: **Fase 1 — Kernel indispensabili per il target UD** — Formati mancanti, rilevati dall'inventario pinned:
- righe 106–121: **Fase 2 — Target Qwen3.8 end-to-end** — indipendente alla revisione llama.cpp fissata; 32/32 greedy identici.
- righe 122–170: **Fase 3 — Parita' funzionale con Qwen3.6** — perplexity e dump diagnostici.
  - righe 124–130: **CLI** — perplexity e dump diagnostici.
  - righe 131–146: **Server** — constrained output e batching/multi-sessione nei percorsi applicabili.
  - righe 147–162: **MTP** — registrata a contesti brevi e lunghi.
  - righe 163–170: **SSD e agentic** — con MTP, usando il model ID Qwen3.8.
- righe 171–185: **Fase 4 — Regressione Qwen3.6** — Le fixture predefinite dichiaratamente DeepSeek e Metal Flash sono saltate
- righe 186–207: **Fase 5 — Ottimizzazioni opzionali comuni** — Valutare soltanto dopo la parita' funzionale del 3.8:
- righe 208–244: **Registro breve di decisioni e risultati** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 245–266: **Comandi e risultati da compilare durante il lavoro** — Sezione strutturale; consultare il contenuto locale indicato.

## [Roadmap CUDA per Qwen4-35B-A3B Q8_0](qwen4-35b-cuda-strata-20261209.md)

Seguire la cadenza settimanale di `AGENTS.md` e rifare il confronto prima di ogni intervento e a ogni discrepanza.

- righe 18–72: **1. Fonti e limiti del confronto** — Seguire la cadenza settimanale di `AGENTS.md` e rifare il confronto prima di ogni intervento e a ogni discrepanza.
  - righe 27–34: **Revisione upstream settimanale e porting** — Seguire la cadenza settimanale di `AGENTS.md` e rifare il confronto prima di ogni intervento e a ogni discrepanza.
  - righe 35–43: **Primo aggiornamento delle fonti · 12 dicembre 2026** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 44–53: **Nuove fonti Q8 su Ampere · 12 dicembre 2026** — <a id="q8-ninfer-plan"></a>
  - righe 54–72: **Sequenza di porting Q8 da NInfer-All e Basalt-Ampere** — Il controllo è Qwen4-35B-A3B Unsloth Q8_0 su una sola RTX 3090, con gli stessi shard, Engram/PLE Q8_0, KV FP16 e offload a livelli.
- righe 73–161: **2. Baseline e gate comuni** — <a id="t00"></a>
  - righe 83–161: **T00 · Congelare e riprodurre** — I comandi sono per Bash nella radice del checkout Linux.
    - righe 90–147: **T00.1 · Preparare un controllo riproducibile** — I comandi sono per Bash nella radice del checkout Linux.
    - righe 148–161: **T00.2 · Definire i casi e leggere le misure** — Il TTFT HTTP dell'harness scatta sul primo `delta.content` non vuoto.
- righe 162–422: **3. Sequenza degli esperimenti Qwen4** — <a id="t01"></a>
  - righe 166–193: **T01 · Salvare il prefisso che il turno successivo potrà riusare** — Strata protegge la radice della conversazione, sceglie i checkpoint periodici su una griglia ancorata al prefisso ripristinato e può conservare una frontiera vicino alla coda a fine chunk.
    - righe 174–179: **T01.1 · Ricostruire una decisione della cache** — 1.
    - righe 180–193: **T01.2 · Sperimentare una sola politica alla volta** — Costruire due rami `P+A` e `P+B`, con P identico, e una terza richiesta con una modifica *dentro* P.
  - righe 194–231: **T02 · Ridurre la pausa di capture, scrittura e restore** — In Strata `conversation_checkpoint_save` può mettere in staging lo stato GDN.
    - righe 203–212: **T02.1 · Trovare la copia ridondante prima di introdurre un worker** — Nel kvstore la pubblicazione visibile passa per `fflush`, chiusura e `rename`.
    - righe 213–231: **T02.2 · Proprietà dei buffer e comportamento al guasto** — 1.
  - righe 232–271: **T03 · Scegliere chunk e trasferimenti per il prefill del Q8** — Il planner Strata stima insieme chunk, spazio preso in prestito dalla cache esperti, ring, velocità H2D/SSD e capacità della page cache.
    - righe 241–253: **T03.1 · Capire cosa attraversa davvero PCIe** — 1.
    - righe 254–261: **T03.2 · Scegliere la variante di calcolo e il gate** — Per un collo di bottiglia MoE a pesi caldi congelare una singola chiamata con input FP32, `selected`, pesi routing, liste per esperto e blocchi Q8_0 originali.
    - righe 262–271: **T03.3 · Allocare il workspace sul suffisso effettivo** — Il profilo prenota 2.048 righe per sessione.
  - righe 272–294: **T04 · Decode senza drafter e costo dei miss MoE** — Il controllo usa gli stessi token forzati e frontiere per attribuire il costo a T=1, poi ripete il decode greedy e il replay HTTP per osservare tok/s confermati e ITL.
    - righe 282–294: **T04.1 · Seguire un token attraverso il grafo** — Seguire `qwen4_graph_decode_island` → `ds4_gpu_qwen4_router_topk_tensor` → `stage_experts_tiered` per gate/up → calcolo → staging down.
  - righe 295–330: **T05 · QSA a contesto lungo e memoria KV** — Il limite di qualifica è **262.144 token allocati**, con il prompt popolato fino alla capienza necessaria per lasciare posto al decode.
    - righe 303–315: **T05.1 · Trovare il primo indice che cambia** — DS4_TEST_QWEN4_IDX_PREFILTER_ONLY=1 ./tests/test_qwen4_cuda
    - righe 316–330: **T05.2 · Valutare il KV elastico senza cambiare precisione** — `ds4_gpu_qwen4_kv_alloc` crea già due copie host logiche FP16 e un insieme limitato di slot device con mappe `page_slot`/`slot_page`.
  - righe 331–364: **T06 · Qualificare il verifier e misurare il nuovo MTP** — Nel pilot DS4 il NextN incorporato ha ridotto la latenza HTTP a caldo su due prompt, con vantaggi diversi per prosa e conteggio.
    - righe 339–355: **T06.1 · Verificare separatamente il forward a più righe e il rewind** — Il loader controlla `ds4_model_is_qwen4_35b()` all'apertura e rifiuta, fra l'altro, `mtp_path`, `mtp_auto` e `glm_mtp` su questo modello.
    - righe 356–364: **T06.2 · Cambiare il solo drafter e contare il costo reale** — 1.
  - righe 365–392: **T07 · Lookup per edit e DFlash2 per codice e tool** — Per lookup costruire una fixture di edit con intervallo copiato e una singola sostituzione.
    - righe 371–376: **T07.1 · Integrare la sorgente di proposte nella frontiera qualificata** — Per lookup costruire una fixture di edit con intervallo copiato e una singola sostituzione.
    - righe 377–392: **T07.2 · Riprodurre il drafter DFlash2 prima di collegarlo al decode** — La configurazione pubblicata da RadixArk a `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` dà cinque layer draft, GQA 16/2, head dim **128**, finestra 2.048, blocchi da 8, mask ID `248077` e tap target `[19,23,27,31,35]`.
  - righe 393–422: **T08 · Avvio, residenza vision e interattività del server** — Seguire `PinnedStore.inspect`, `_matches_receipt`, `ensure` e `_verify` in `tools/managed_assets.py`, poi gli eventi del worker e il caricamento reale nel server.
    - righe 399–404: **T08.1 · Separare cold start e riavvio con modello già predisposto** — Seguire `PinnedStore.inspect`, `_matches_receipt`, `ensure` e `_verify` in `tools/managed_assets.py`, poi gli eventi del worker e il caricamento reale nel server.
    - righe 405–410: **T08.2 · Verificare l'intero giro testo → vision → testo** — 1.
    - righe 411–422: **T08.3 · Misurare la latenza del secondo client** — Il server ha già `server_prefill_enter`, `server_prefill_leave`, `server_prefill_quantum_for` e `server_session_sync`.
- righe 423–477: **4. Sequenza operativa e registro decisioni** — Il registro del ciclo Q8 conserva i risultati correnti.
  - righe 427–439: **Primo ciclo di lavoro sulla 3090** — 1.
  - righe 440–463: **Come prendere in carico il task successivo** — Per riprendere il lavoro usare il report della precedente prova sotto performance Qwen4 e aggiungere i dati al report pertinente.
  - righe 464–477: **Prove riprese nella migrazione Q8** — Il ciclo del 10 dicembre ha qualificato la scrittura diretta T02.1 e abilitato la lettura adattiva T03 nel profilo standard.
- righe 478–492: **5. Registro del 12 dicembre** — Report con audit, campioni grezzi, gate e decisioni

## [**ExMekh-core — Roadmap di integrazione Qwen4-35B-A3B**](qwen4-35b-integration.md)

Qwen4-35B-A3B appartiene alla stessa famiglia architetturale introdotta con Qwen3.8-Flash-Next.

- righe 25–266: ****Parte I — Analisi tecnica e implementazioni di riferimento**** — Qwen4-35B-A3B appartiene alla stessa famiglia architetturale introdotta con Qwen3.8-Flash-Next.
- righe 27–81: ****1. Struttura ufficiale di Qwen4**** — Qwen4-35B-A3B appartiene alla stessa famiglia architetturale introdotta con Qwen3.8-Flash-Next.
  - righe 39–73: ****Specifiche del modello**** — Fonti primarie: model card ufficiale, config.json, documentazione NVIDIA.&#x20;
  - righe 74–81: ****Implicazioni per ExMekh-core**** — Le componenti da gestire separatamente sono il backbone, gli esperti routed, l'Engram, lo stato ricorrente GDN, la cache QSA, il modulo MTP e il vision encoder.
- righe 82–120: ****2. Parametri interni da utilizzare nel porting**** — Questi valori, estratti dal `config.json` ufficiale, sono particolarmente importanti per dimensionare correttamente i kernel CUDA, le allocazioni e gli stati persistenti.
- righe 121–256: ****3. Repository esterni da utilizzare come riferimento**** — Ho individuato un ulteriore progetto particolarmente pertinente: **InferSSD**, che dichiara già il supporto per Qwen4-35B-A3B con streaming degli esperti da SSD.
  - righe 137–152: ****R01 — Qwen ufficiale**** — QwenLM/Qwen4
  - righe 153–174: ****R02 — llama.cpp**** — ggml-org/llama.cpp
  - righe 175–180: ****R03 — Unsloth**** — Repository Unsloth · Guida Qwen4 · GGUF · Engram intercambiabili
  - righe 181–202: ****R04 — vLLM**** — vllm-project/vllm · Recipe Qwen4 · Implementazione Engram offloading
  - righe 203–228: ****R05 — InferSSD**** — **wici-ai/inferssd**
  - righe 229–244: ****R06 — Strata**** — Niko1221/Strata
  - righe 245–256: ****R07 — DS4 upstream**** — antirez/ds4 · SSD Streaming
- righe 257–266: ****4. Unica quantizzazione supportata**** — **`UD-Q6_K_XL` di Unsloth è l’unica variante GGUF di Qwen4-35B-A3B prevista per ExMekh-core.** Il vincolo vale per loader, test, benchmark, downloader, catalogo, launcher e release.
- righe 267–476: ****Parte II — TODO list implementativa**** — La seguente roadmap è organizzata per milestone.
- righe 271–330: ****M0 — Preparazione, audit e baseline**** — Priorità P0 · Prerequisito per tutto lo sviluppo
  - righe 275–288: ****T00 — Congelamento dell'ambiente e delle sorgenti**** — **Deliverable proposto:** `docs/architecture/qwen4-35b-compatibility.md`.
  - righe 289–302: ****T01 — Audit completo del codice Flash già implementato**** — Un punto di partenza fondamentale è la documentazione Flash Next interna.
  - righe 303–316: ****T02 — Costruzione degli oracle esterni**** — Per partire sulla RTX 3090, usare `UD-Q6_K_XL` con contesto ridotto, streaming dei pesi e MTP inizialmente disabilitato.
  - righe 317–330: ****T03 — Baseline dei modelli attuali**** — Prima di qualsiasi modifica, acquisire nuove misure omogenee per Qwen3.8-27B e Flash-Next.
- righe 331–476: ****M1 — Loader GGUF e inferenza nativa**** — Priorità P0 · Obiettivo: prima generazione testuale accelerata
  - righe 335–379: ****T04 — Generalizzazione della famiglia architetturale Qwen4**** — Non duplicare integralmente il motore Flash.
  - righe 380–395: ****T05 — Loader GGUF multishard Unsloth**** — **Fonte:** converter llama.cpp, GGUF Unsloth, gestione file di InferSSD.
  - righe 396–412: ****T06 — Tipi di tensore presenti in UD-Q6_K_XL**** — Non assumere che un GGUF Q6 contenga esclusivamente tensori Q6_K.
  - righe 413–424: ****T07 — Gated DeltaNet**** — **Gate:** confronto con oracle dello stato ricorrente dopo prefill, decode e continuazione.
  - righe 425–440: ****T08 — Qwen Sparse Attention**** — La cache NVFP4 nativa descritta da vLLM va studiata, ma sulla RTX 3090 non si può presupporre la disponibilità delle accelerazioni hardware Blackwell.
  - righe 441–451: ****T09 — HyperConnections**** — **Gate:** equivalenza delle attivazioni per layer con l'oracle.
  - righe 452–464: ****T10 — MoE router ed expert execution**** — **Gate:** cambiare la residenza fisica degli esperti non deve alterare il routing o perdere contributi.
  - righe 465–476: ****T11 — Prima inferenza completa**** — **Gate M1:** inferenza testuale nativa corretta, con percorso CUDA effettivo e senza dipendenze runtime da Python, llama.cpp o vLLM.
- righe 477–623: ****M2 — Motore di memoria SSD/RAM/VRAM**** — Priorità P1 · Milestone strategica per la RTX 3090
- righe 483–623: ****Architettura target**** — Interfaccia concettuale proposta:
  - righe 485–518: ****T12 — Inventario e classificazione delle risorse**** — Interfaccia concettuale proposta:
  - righe 519–539: ****T13 — Engram storage engine**** — Riutilizzare il più possibile `ds4_engram.c` e `ds4_engram.h`.
  - righe 540–555: ****T14 — Expert storage engine**** — **Fonte prioritaria:** InferSSD, oltre al percorso SSD streaming Metal già presente in ExMekh.
  - righe 556–570: ****T15 — Cache GPU adattiva**** — Metriche obbligatorie: hit rate per layer, byte trasferiti, eviction, costo dei miss e tempo di decode.
  - righe 571–586: ****T16 — Pipeline asincrona SSD → RAM → GPU**** — Pipeline ideale con sovrapposizione delle operazioni.
  - righe 587–599: ****T17 — Placement planner e profili hardware**** — Valutare le modalità full-resident, hybrid e SSD-streamed con lo stesso `UD-Q6_K_XL`, nei limiti del budget hardware.
  - righe 600–623: ****Simulatore del budget VRAM**** — RAM installata
- righe 624–629: ****16.5 GB**** — 62% degli esperti per byte
- righe 630–635: ****10.1 GB**** — Cache intermedia
- righe 636–643: ****0.0 GB**** — Cold experts
- righe 644–740: ****M3 — Ottimizzazione dell'inferenza CUDA**** — Priorità P1 · Massimizzare le prestazioni reali su sm_86
  - righe 648–661: ****T18 — Ottimizzazione del decode**** — **Gate:** ogni ottimizzazione deve essere accompagnata da misure A/B e controlli numerici.
  - righe 662–676: ****T19 — Ottimizzazione del prefill**** — Il repository ExMekh ha già sperimentato strategie di prefetch ispirate a Strata, riscontrando anche regressioni sul primo prefill dovute ai trasferimenti inutilizzati.
  - righe 677–695: ****T20 — Multi-Token Prediction**** — Usare la testa MTP incorporata in `UD-Q6_K_XL`.
  - righe 696–707: ****T21 — Compressione e streaming della cache QSA**** — **Gate M3:** scegliere automaticamente il profilo di inferenza più efficiente tra quelli qualificati, senza deteriorare il comportamento numerico.
  - righe 708–740: **Progressi M3 · 4 dicembre 2026** — prefill routed Q6_K con operandi FP16.
- righe 741–855: ****M4 — Integrazione delle funzionalità agentiche**** — Priorità P1 · Riutilizzare il contratto Qwen3.8-27B già verificato
  - righe 755–767: ****T22 — Tokenizer e chat template**** — **Gate:** equivalenza dei token ID per tutti i template e i casi speciali previsti.
  - righe 768–783: ****T23 — Tool calling nativo Qwen4**** — La scelta fra protocollo nativo Qwen4 e adattamento DSML deve essere basata su equivalenza e successo agentico, non sulla sola comodità implementativa.
  - righe 784–796: ****T24 — Responses API e modalità streaming**** — **Gate:** l'agente esistente può utilizzare Qwen4 senza modificare la propria semantica operativa.
  - righe 797–825: ****T25 — Checkpoint completo dello stato Qwen4**** — Il checkpoint non deve contenere soltanto il KV.
  - righe 826–838: ****T26 — Skill gerarchiche e nested execution**** — **Gate M4:** superamento degli stessi workflow agentici già qualificati su Qwen3.8-27B.
  - righe 839–855: **Registro M4 · 2026-12-07** — Chat Completions e Responses.
- righe 856–957: ****M5 — Visione nativa e comprensione multimodale**** — Priorità P2 · Qwen4 Vision-Language
- righe 860–957: ****5. Struttura del vision encoder**** — Fonte: config.json ufficiale.&#x20;
  - righe 883–894: ****T27 — Loader del vision encoder**** — **Gate:** embeddings visivi confrontabili con quelli di llama.cpp e del processor ufficiale.
  - righe 895–907: ****T28 — Image preprocessing e integrazione nel grafo**** — **Gate:** confronto numerico e funzionale su immagini, screenshot, grafici e documenti.
  - righe 908–920: ****T29 — PDF, documenti e video**** — **Gate:** analisi affidabile degli input multimodali, con risorse limitate e senza perdita dello stato agentico.
  - righe 921–933: ****T30 — Parking e ripristino per la visione**** — **Gate M5:** lettura delle immagini nativa e operativa dall'agente, non soltanto dalla CLI.
  - righe 934–957: **Registro M5 · 2026-12-07** — SHA-256 e caricato su CUDA alla prima immagine.
- righe 958–1117: ****M6 — Generazione immagini e suite multimodale**** — Priorità P2 · Gestione unificata di modelli specializzati
  - righe 970–980: ****T31 — Integrazione Qwen4 con il memory planner della suite**** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 981–995: ****T32 — Generazione e editing tramite Qwen-Image-2.1-Turbo**** — **Gate:** workflow completo generazione → analisi → eventuale correzione → risposta finale.
  - righe 996–1008: ****T33 — Streaming dei pesi Qwen-Image**** — La priorità non è ottenere il massimo numero di iterazioni al secondo sacrificando qualità, ma ridurre il costo complessivo del workflow multimodale.
  - righe 1009–1020: ****T34 — EmbeddingGemma-2**** — **Gate:** ricerca multimodale funzionante senza necessità di riavviare il server LLM.
  - righe 1021–1051: ****T35 — Scheduler unificato multimodello**** — Introdurre un contratto comune di esecuzione per tutte le operazioni native.
  - righe 1052–1084: ****T36 — Ottimizzazione delle transizioni fra modelli**** — Esempio di workflow su una singola RTX 3090
  - righe 1085–1117: **Registro M6 · 2026-12-07** — gruppi freddi di esperti (512 MiB / 1 GiB / 2 GiB / 4 GiB, entro metà
- righe 1118–1215: ****M7 — Integrazione nel prodotto ExMekh**** — Priorità P2 · Rendere utilizzabili le nuove capacità
  - righe 1122–1139: ****T37 — Downloader e catalogo modelli**** — Profili CLI proposti, da implementare:
  - righe 1140–1181: ****T38 — Configurazione e launcher**** — Esempio del contratto configurabile desiderato, non ancora implementato:
  - righe 1182–1194: ****T39 — Frontend Agent**** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1195–1206: ****T40 — Compatibilità ExMekh-Lib**** — **Nota:** il repository distribuisce ExMekh-Lib come wheel sotto `agent/wheels/`, ma non contiene il suo intero sorgente di sviluppo.
  - righe 1207–1215: **Registro M7 · 2026-12-07** — Integrazione di `Qwen4-35B-A3B` (`UD-Q6_K_XL` come unica variante GGUF) nel prodotto ExMekh completata (T37–T40):
- righe 1216–1313: ****M8 — Benchmark, qualificazione e release**** — Priorità P0 per i gate di correttezza · P3 per le ottimizzazioni avanzate
  - righe 1220–1234: ****T41 — Benchmark della gerarchia di memoria**** — A parità di prompt e contesto, misurare `UD-Q6_K_XL` con Engram su SSD e RAM, cache degli esperti fredda e calda e streaming da RAM e SSD.
  - righe 1235–1238: **Registro M8 (T41) · 2026-12-07** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1239–1262: ****T42 — Qualificazione delle prestazioni RTX 3090**** — Come obiettivi esplorativi iniziali, non come prestazioni già raggiunte:
  - righe 1263–1276: ****T43 — Benchmark agentici**** — La metrica principale dovrebbe diventare il **tempo necessario per completare correttamente un task**, non soltanto i token al secondo.
  - righe 1277–1289: ****T44 — Benchmark multimodali**** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1290–1302: ****T45 — Stress test e regressioni**** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 1303–1313: ****T46 — Release e documentazione**** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 1314–1399: ****Parte III — Ordine di esecuzione**** — I test numerici e di regressione accompagnano tutte le milestone; M8 raccoglie la qualificazione finale.
- righe 1316–1319: ****6. Dipendenze fra milestone**** — I test numerici e di regressione accompagnano tutte le milestone; M8 raccoglie la qualificazione finale.
- righe 1320–1353: ****7. Tracker operativo**** — Il gate T45 verifica l'uguaglianza bit per bit del fronte di inferenza e la
  - righe 1334–1353: **Registro T42–T46 · 2026-12-07** — Il gate T45 verifica l'uguaglianza bit per bit del fronte di inferenza e la
- righe 1354–1373: ****8. Priorità delle fonti da analizzare durante lo sviluppo**** — Sezione strutturale; consultare il contenuto locale indicato.
- righe 1374–1399: ****9. Documentazione interna da produrre**** — Suggerisco questa organizzazione dei nuovi documenti, mantenendo le convenzioni già presenti nel repository:
- righe 1400–1410: ****Considerazioni progettuali finali**** — Le tre innovazioni che prioritizzerei nello sviluppo di ExMekh sono:

## [Qwen4-35B Q8_0 · Inferenza CUDA con MTP e previsione degli esperti Mamba-2 SSD-L](qwen4-35b-mamba-ssd-20261224.md)

Vogliamo ridurre il tempo che intercorre fra l'inizio di un task reale e il suo completamento corretto.

- righe 5–24: **1. Decisione da prendere** — Vogliamo ridurre il tempo che intercorre fra l'inizio di un task reale e il suo completamento corretto.
- righe 25–35: **2. Vincoli verificati e conseguenze** — Il primo vincolo è la disponibilità effettiva del draft nel percorso CUDA.
- righe 36–76: **3. Fase 0 · Congelare riferimenti e strumenti** — Verificare per primo il draft Qwen e la sua identità.
  - righe 38–50: **Riferimenti da riaprire prima di intervenire** — Verificare per primo il draft Qwen e la sua identità.
  - righe 51–76: **Baseline eseguibile oggi** — Usare un worktree pulito, `MODEL` assoluto al primo shard Q8 accanto al secondo e spazio già verificato sia in Linux sia sul volume Windows del VHDX.
- righe 77–89: **4. Fase 1 · Rendere affidabile B prima di usare le sue feature** — Il verifier deve preservare lo stato dopo sequenze di accettazioni e rifiuti.
- righe 90–107: **5. Fase 2 · Portare Mamba SSD in modalità osservativa** — Congelare una copia versionata dei soli sorgenti e metadati indispensabili da `mtp_training` e `ds4_qwen4_bulk.inc`.
  - righe 92–101: **Artefatto e contratto causale** — Congelare una copia versionata dei soli sorgenti e metadati indispensabili da `mtp_training` e `ds4_qwen4_bulk.inc`.
  - righe 102–107: **Prove del porting** — Costruire fixture con ingestione del collector e output PyTorch CPU FP32.
- righe 108–150: **6. Fase 3 · Scegliere l'algoritmo sul prefill reale** — Il trunk elabora un chunk per strati.
  - righe 110–122: **Separare il tempo disponibile dall'orizzonte** — Il trunk elabora un chunk per strati.
  - righe 123–134: **Strategie da mettere in competizione** — La separazione prefill/decode e i due stream derivano da DuoServe-MoE v2.
  - righe 135–150: **Dalla classifica alle copie** — Calibrare su dati di sviluppo distinti per prefill, decode, strato, distanza e storia.
- righe 151–160: **7. Fase 4 · Cercare il punto di massima efficienza oltre 120 token** — Separare quattro variabili nel registro.
- righe 161–179: **8. Fase 5 · Integrare lo scheduler e proteggere la memoria** — Applicare l'orchestrazione adattiva.
- righe 180–214: **9. Fase 6 · Task reali multi-step e cold start** — **Live.** Avviare server e agente reali, strumenti reali sul workspace isolato e output libero.
  - righe 182–187: **Due modalità di esecuzione obbligatorie** — **Live.** Avviare server e agente reali, strumenti reali sul workspace isolato e output libero.
  - righe 188–201: **Matrice live minima** — Riutilizzare test_live_e2e.py, verifiche sui file, audit e conftest con `--run-live`.
  - righe 202–214: **Quattro dimensioni del freddo** — Non chiamare freddo un semplice processo nuovo.
- righe 215–250: **10. Fase 7 · Misurazione, scelta e rilascio** — **Registro per richiesta e passo.** Un JSONL per run con `run_id, arm, task, fixture, seed, step, session, phase, branch_epoch, prefix_hash, L, H, W, S, T, K, draft_depth, feature_depth, policy, budget, cold_state, statu…
  - righe 228–237: **Protocollo di scelta** — La decisione si basa su task nuovi dopo aver congelato le politiche candidate.
  - righe 238–250: **Registro di avanzamento e consegne** — Eseguire P0 e costruzione delle fixture live per primi.

## [Roadmap ExMekh per Qwen4-35B-A3B Unsloth Q8_0 su CUDA](qwen4-35b-q8-integration-20261209.md)

La scelta iniziale è **`Q8_0` standard**.

- righe 7–23: **1. Artefatti e decisione sul profilo** — La scelta iniziale è **`Q8_0` standard**.
- righe 24–45: **2. Cosa ereditiamo dal Q6** — La base dell’audit è `feature/qwen4-35b` a `3531f716216aeadbaeca0fcd26a7e66b25137354`, con i report M8, il harness HTTP e le modifiche locali visibili il 9 dicembre.
- righe 46–75: **3. DS4 di antirez, Strata e riferimenti numerici** — Revisione letta `807d81acad0eef16bf07fd2b15bc2c502b68e5e3`.
  - righe 48–60: **DS4 di antirez** — Revisione letta `807d81acad0eef16bf07fd2b15bc2c502b68e5e3`.
  - righe 61–68: **Strata** — Base `v0.2.29` alla revisione `3f72fa282604d2405e00a73c928c5076bc0c0df0`.
  - righe 69–75: **Transformers e llama.cpp/ggml** — Per ogni intervento e per ogni nuova discrepanza si ripete l’audit sui simboli effettivi di Transformers, Strata, llama.cpp/ggml, DS4 upstream e sul codice e i report locali prima della modifica.
- righe 76–201: **4. Fasi di implementazione** — <a id="q8-00"></a>
  - righe 93–104: **Q8-00 · Congelare tre controlli e i dati** — **Gate.** Riproduzione A/A documentata, manifest Q8 verificato a revisione fissata, comandi R8 e corpus congelati.
  - righe 105–115: **Q8-01 · Loader, tipi e diagnostica** — **Gate.** Modello Q8 riconosciuto da inspect e CLI, coppia di shard provata, contratti del Q6 conservati.
  - righe 116–127: **Q8-02 · Percorso corretto e oracle indipendente** — **Gate.** CUDA decode/prefill Q8 e restore passano riferimento indipendente, casi di storage e risposta testuale a CLI e HTTP.
  - righe 128–139: **Q8-03 · Planner, I/O e profilo della 3090** — **Gate.** Policy, chunk e contesto operativo dichiarati con memoria osservata e margine riproducibile, niente swap nel profilo target e fallback verificato a budget ridotto.
  - righe 140–149: **Q8-04 · Turni nuovi, restore, edit e traffico di checkpoint** — **Gate.** In un ripristino Q8 omogeneo la frontiera produce gli stessi logit e ID del replay.
  - righe 150–161: **Q8-05 · Prefill e decode CUDA guidati dal profilo** — **Gate.** I contatori provano che il dispatch candidato è entrato in funzione.
  - righe 162–171: **Q8-06 · QSA a contesto lungo** — **Gate.** Stessa frontiera replay/restore e nessun superamento del budget al contesto di prodotto.
  - righe 172–181: **Q8-07 · Verifier, nuovo MTP, lookup e DFlash2** — **Gate.** Qualifica indipendente del target dopo rifiuto e rewind.
  - righe 182–193: **Q8-08 · Prodotto, visione, agent e rollback** — **Gate.** Aggiornamento reale Q6 → Q8 con history, vision e strumenti disponibili, avvio CLI e servizi verificati, prova di rollback con continuazione ricostruita dalla conversazione e usabilità confermata sulla 3090.
  - righe 194–201: **Q8-09 · Pubblicare il bundle e spostare l’alias** — **Gate.** Esiste una configurazione QA riproducibile RTX 3090 con log e manifest, correttezza R8 verificata, qualità e prestazioni misurate contro A6, miglioramenti attribuiti contro A8, migrazione e rollback eseguiti.
- righe 202–225: **5. Protocollo e registro** — Usare due bracci A/A prima di attribuire miglioramenti.
- righe 226–240: **6. Registro di implementazione** — Audit e gate numerici Q8 · Misure CUDA e confronti A/B

## [TODO — Prestazioni del server agentico e constrained decoding](todo-agentic-server-performance.md)

Questo diario separa il lavoro sulle prestazioni del server agentico dal lavoro

- righe 9–28: **Scopo e vincoli** — Questo diario separa il lavoro sulle prestazioni del server agentico dal lavoro
- righe 29–49: **Stato sintetico** — target-only/MTP su Chat e Responses agentiche.
- righe 50–165: **Baseline iniziale ricavata dai log** — Questi numeri sono osservazioni preliminari, non ancora un benchmark controllato.
  - righe 83–101: **Baseline controllata del server** — Payload fisso: Qwen3.6-27B Q4_K_S, contesto 32768, tool
  - righe 102–128: **Confronto Qwen3.8/Qwen3.6 dopo la correzione ChatML** — Il confronto del 2026-08-25 usa lo stesso binario, RTX 3090, contesto 32768,
  - righe 129–165: **Ciclo Qwen3.8 del 2026-08-27: storia agentica senza tool call** — Il fixture storico, oggi ritirato, usava tool disponibili con
- righe 166–199: **Punto 1 — Strumentazione e benchmark ripetibile** — (0.3--0.5 ms nel payload controllato, quindi non ulteriormente suddiviso);
  - righe 168–185: **Telemetria da aggiungere** — (0.3--0.5 ms nel payload controllato, quindi non ulteriormente suddiviso);
  - righe 186–199: **Matrice minima di misura** — build/commit, flags, modello, hardware e correttezza.
- righe 200–277: **Punto 2 — Rendere efficiente il constrained decoding DSML/JSON** — Il percorso corrente ha costo almeno lineare nella dimensione del vocabolario a
  - righe 202–223: **Risultato della ricerca in letteratura** — Il percorso corrente ha costo almeno lineare nella dimensione del vocabolario a
  - righe 224–277: **Sequenza sperimentale** — massima invece di richiamare e ricopiare il testo per ogni sampling.
    - righe 226–240: **2A — Eliminare lavoro ripetuto senza cambiare l'algoritmo** — massima invece di richiamare e ricopiare il testo per ogni sampling.
    - righe 241–256: **2B — Ridurre i candidati visitati** — engine/vocabolario.
    - righe 257–267: **2C — Cache adattiva per stato e schemi dinamici** — quando tracker e frontiera non contengono marker parziali.
    - righe 268–277: **2D — Parallelismo e tecniche più invasive, solo se ancora necessarie** — token appena committato: le dipendenze lo permettono, ma serve un protocollo
- righe 278–361: **Punto 3 — Sincronizzazione efficiente dei piccoli suffissi** — Questo punto resta deliberatamente dopo la telemetria e il primo intervento
  - righe 285–299: **Requisito esplicito per sessioni live e MTP** — Per preparare il percorso MTP, un prefill live di **2 token o più** deve essere
  - righe 300–311: **Audit storico completato prima del codice** — il fast-forward DSML (`git log`, `git blame`, diff e test associati).
  - righe 312–319: **Matrice di crossover da misurare** — Sezione strutturale; consultare il contenuto locale indicato.
  - righe 320–339: **Misure mirate del crossover live a contesto 8k** — La prima variante, che selezionava il percorso in base al solo `suffix_len`, ha
  - righe 340–361: **Gate finali eseguiti** — normale roundoff del probe.
- righe 362–392: **Ledger degli esperimenti e dei tentativi** — Stati ammessi:
- righe 393–466: **Registro cronologico** — 27.08 tok/s a 16k.
  - righe 395–407: **2026-08-12 — Apertura** — 27.08 tok/s a 16k.
  - righe 408–428: **2026-08-12 — Implementazione e chiusura del ciclo** — DSML controllato è passato da circa 12.47 a circa 22.3 tok/s.
  - righe 429–443: **2026-08-27 — Qwen3.8, `SEARCH` statico e storia live** — target-only/MTP con phase profiling e KV SSD.
  - righe 444–466: **2026-08-28 — Matrice sampling, thinking e MTP** — temperatura zero e non coprivano il prodotto cartesiano richiesto.
- righe 467–474: **Prossima azione** — Il ciclo corrente è chiuso.

## [TODO — GPU Kernel Engineering Harness per DS4 / Qwen 3.8 27B](todo-harness.md)

I checkbox completati sotto indicano funzionalità presenti e testate; i

- righe 9–95: **Stato verificato dell'incremento iniziale (2026-08-11)** — I checkbox completati sotto indicano funzionalità presenti e testate; i
- righe 96–149: **[x] 1. Creare il manifesto operativo dell'agente** — * [x] Creare `docs/performance/agent_performance_contract.md`.
- righe 98–143: **Sottotask** — * [x] Creare `docs/performance/agent_performance_contract.md`.
- righe 144–149: **Condizione di completamento** — Il macro-task è completo quando esiste un documento letto automaticamente dall'agente prima di ogni sessione di kernel engineering e l'harness **rifiuta un esperimento** privo di baseline, ipotesi, workload target, corre…
- righe 150–219: **[ ] 2. Costruire il rilevatore hardware della GPU** — * [x] Implementare `hardware_probe()`.
- righe 152–213: **Sottotask** — * [x] Implementare `hardware_probe()`.
- righe 214–219: **Condizione di completamento** — Il macro-task è completo quando una sola chiamata restituisce un `hardware_profile.json` sufficientemente completo da impedire all'agente di proporre una tecnica non supportata dall'hardware senza segnalarlo esplicitamen…
- righe 220–294: **[ ] 3. Creare il modello teorico dei costi del modello** — * [x] Implementare `model_cost()`.
- righe 222–288: **Sottotask** — * [x] Implementare `model_cost()`.
- righe 289–294: **Condizione di completamento** — Il macro-task è completo quando, dato un workload reale, il sistema può produrre per ogni operazione principale una stima verificabile di **FLOP, minimum bytes, arithmetic intensity e limite teorico memoria/compute**.
- righe 295–331: **[ ] 4. Definire la suite canonica dei workload** — * [x] Creare `workloads.yaml`.
- righe 297–325: **Sottotask** — * [x] Creare `workloads.yaml`.
- righe 326–331: **Condizione di completamento** — Il macro-task è completo quando ogni esperimento può essere riprodotto sulla stessa matrice di workload e nessuna dichiarazione “questo kernel è più veloce” può essere emessa senza specificare **batch, context, fase e sh…
- righe 332–375: **[ ] 5. Implementare il benchmark end-to-end affidabile** — * [x] Implementare `benchmark_model()`.
- righe 334–369: **Sottotask** — * [x] Implementare `benchmark_model()`.
- righe 370–375: **Condizione di completamento** — Il macro-task è completo quando due esecuzioni consecutive della suite producono risultati statisticamente sufficientemente stabili da permettere di distinguere in modo affidabile una regressione o un miglioramento reale…
- righe 376–420: **[ ] 6. Inserire una gerarchia NVTX nel runtime** — * [ ] Annotare con NVTX:
- righe 378–402: **Sottotask** — * [ ] Annotare con NVTX:
- righe 403–420: **Condizione di completamento** — Il macro-task è completo quando è possibile isolare automaticamente, per esempio:
- righe 421–470: **[ ] 7. Costruire il sistema di tracing con Nsight Systems** — * [ ] Implementare `trace_model()`.
- righe 423–464: **Sottotask** — * [ ] Implementare `trace_model()`.
- righe 465–470: **Condizione di completamento** — Il macro-task è completo quando l'agente riceve automaticamente una classifica dei kernel/range responsabili di almeno il **90–95% del tempo GPU osservato** e può distinguere kernel bottleneck da launch/runtime bottlenec…
- righe 471–530: **[ ] 8. Costruire il profiler dettagliato con Nsight Compute** — * [ ] Implementare `profile_kernel()`.
- righe 473–524: **Sottotask** — * [ ] Implementare `profile_kernel()`.
- righe 525–530: **Condizione di completamento** — Il macro-task è completo quando un kernel selezionato produce automaticamente una scheda strutturata sufficiente a diagnosticare **bandwidth, latency, compute, occupancy, register pressure, shared-memory pressure, insuff…
- righe 531–601: **[ ] 9. Implementare l'analisi del traffico memoria** — * [ ] Calcolare per ogni kernel:
- righe 533–583: **Sottotask** — * [ ] Calcolare per ogni kernel:
- righe 584–601: **Condizione di completamento** — Il macro-task è completo quando l'agente può distinguere chiaramente fra:
- righe 602–662: **[ ] 10. Implementare il classificatore automatico dei bottleneck** — * [ ] Creare `diagnosis_engine.py`.
- righe 604–656: **Sottotask** — * [ ] Creare `diagnosis_engine.py`.
- righe 657–662: **Condizione di completamento** — Il macro-task è completo quando almeno una suite di kernel noti può essere classificata correttamente nei principali tipi di bottleneck e ogni diagnosi contiene **evidenze, contro-evidenze e prossimo test consigliato**.
- righe 663–706: **[ ] 11. Creare il sistema di ispezione della compilazione** — * [ ] Implementare `inspect_kernel()`.
- righe 665–700: **Sottotask** — * [ ] Implementare `inspect_kernel()`.
- righe 701–706: **Condizione di completamento** — Il macro-task è completo quando ogni modifica kernel genera un diff automatico delle risorse hardware e delle principali classi di istruzione prodotte dal compilatore.
- righe 707–742: **[ ] 12. Costruire il framework di microbenchmark dei kernel** — * [ ] Implementare `benchmark_kernel()`.
- righe 709–736: **Sottotask** — * [ ] Implementare `benchmark_kernel()`.
- righe 737–742: **Condizione di completamento** — Il macro-task è completo quando qualsiasi kernel candidato può essere confrontato in modo riproducibile con reference e baseline su tutte le shape rilevanti.
- righe 743–780: **[ ] 13. Creare il framework di correctness e numerical validation** — * [x] Implementare `correctness_test()`.
- righe 745–774: **Sottotask** — * [x] Implementare `correctness_test()`.
- righe 775–780: **Condizione di completamento** — Il macro-task è completo quando nessun kernel può entrare nel ramo `accepted` senza aver superato automaticamente correctness unitario e almeno un controllo end-to-end.
- righe 781–846: **[ ] 14. Creare la Knowledge Base — fondamenti GPU** — * [ ] Creare struttura:
- righe 783–840: **Sottotask** — * [ ] Creare struttura:
- righe 841–846: **Condizione di completamento** — Il macro-task è completo quando esistono almeno **50 card GPU atomiche e operative**, ognuna recuperabile tramite sintomo, metrica, tecnica o architettura.
- righe 847–891: **[ ] 15. Creare la Knowledge Base — pattern di ottimizzazione** — * [ ] Creare card su:
- righe 849–885: **Sottotask** — * [ ] Creare card su:
- righe 886–891: **Condizione di completamento** — Il macro-task è completo quando a ogni principale classe di bottleneck corrispondono almeno **3 strategie concrete**, corredate da metriche che permettono di verificare se hanno funzionato.
- righe 892–936: **[ ] 16. Creare la Knowledge Base — anti-pattern e failure modes** — * [ ] Creare card specifiche per:
- righe 894–930: **Sottotask** — * [ ] Creare card specifiche per:
- righe 931–936: **Condizione di completamento** — Il macro-task è completo quando il retrieval può fornire all'agente **non soltanto idee da provare ma anche ragioni tecniche per cui l'idea proposta potrebbe peggiorare il kernel**.
- righe 937–991: **[ ] 17. Creare la Knowledge Base — LLM inference** — * [ ] Creare sezione specifica:
- righe 939–979: **Sottotask** — * [ ] Creare sezione specifica:
- righe 980–991: **Condizione di completamento** — Il macro-task è completo quando l'agente può ricevere una diagnosi come:
- righe 992–1027: **[ ] 18. Creare la Knowledge Base per architettura GPU** — * [ ] Creare:
- righe 994–1021: **Sottotask** — * [ ] Creare:
- righe 1022–1027: **Condizione di completamento** — Il macro-task è completo quando l'agente non propone come azione primaria un meccanismo hardware assente dalla GPU installata senza marcarlo come incompatibile.
- righe 1028–1083: **[ ] 19. Implementare il sistema di retrieval della Knowledge Base** — * [ ] Creare metadata strutturati per ogni card.
- righe 1030–1077: **Sottotask** — * [ ] Creare metadata strutturati per ogni card.
- righe 1078–1083: **Condizione di completamento** — Il macro-task è completo quando, dato un report strutturato di un kernel, il sistema restituisce automaticamente un piccolo set di conoscenze **specifiche, compatibili con l'hardware e pertinenti al bottleneck** più un s…
- righe 1084–1125: **[ ] 20. Implementare il motore di generazione delle ipotesi** — * [ ] Creare schema obbligatorio:
- righe 1086–1119: **Sottotask** — * [ ] Creare schema obbligatorio:
- righe 1120–1125: **Condizione di completamento** — Il macro-task è completo quando l'agente non può modificare un kernel senza aver prodotto prima una previsione falsificabile degli effetti hardware e prestazionali.
- righe 1126–1176: **[ ] 21. Creare il sistema di esperimenti e memoria tecnica** — * [ ] Implementare `experiment_log()`.
- righe 1128–1170: **Sottotask** — * [ ] Implementare `experiment_log()`.
- righe 1171–1176: **Condizione di completamento** — Il macro-task è completo quando l'agente può recuperare automaticamente la storia tecnica delle precedenti ottimizzazioni e non deve “riscoprire” continuamente gli stessi risultati.
- righe 1177–1211: **[ ] 22. Implementare il comparatore automatico degli esperimenti** — * [x] Implementare `compare_experiment()`.
- righe 1179–1205: **Sottotask** — * [x] Implementare `compare_experiment()`.
- righe 1206–1211: **Condizione di completamento** — Il macro-task è completo quando il sistema può decidere automaticamente se una modifica è globalmente utile rispetto agli obiettivi dichiarati, senza basarsi su una singola misura.
- righe 1212–1258: **[ ] 23. Implementare una pipeline specifica per kernel memory-bound** — * [ ] Quando classificato memory-bound, calcolare:
- righe 1214–1252: **Sottotask** — * [ ] Quando classificato memory-bound, calcolare:
- righe 1253–1258: **Condizione di completamento** — Il macro-task è completo quando ogni kernel memory-bound viene analizzato automaticamente distinguendo **saturazione della banda** da **traffico evitabile**.
- righe 1259–1288: **[ ] 24. Implementare una pipeline specifica per kernel latency-bound** — * [ ] Analizzare:
- righe 1261–1282: **Sottotask** — * [ ] Analizzare:
- righe 1283–1288: **Condizione di completamento** — Il macro-task è completo quando il sistema sa proporre esperimenti diversi per `memory latency` e `memory bandwidth`, giustificando la distinzione con metriche osservate.
- righe 1289–1316: **[ ] 25. Implementare una pipeline specifica per compute-bound** — * [ ] Analizzare:
- righe 1291–1310: **Sottotask** — * [ ] Analizzare:
- righe 1311–1316: **Condizione di completamento** — Il macro-task è completo quando un kernel compute-bound viene trattato con strategie di utilizzo delle pipeline di calcolo e non erroneamente con ottimizzazioni orientate alla DRAM.
- righe 1317–1346: **[ ] 26. Implementare pipeline register/shared-memory/occupancy** — * [ ] Monitorare automaticamente registers/thread.
- righe 1319–1340: **Sottotask** — * [ ] Monitorare automaticamente registers/thread.
- righe 1341–1346: **Condizione di completamento** — Il macro-task è completo quando il sistema sa spiegare **perché** l'occupancy è limitata e se quella limitazione è realmente correlata alle prestazioni osservate.
- righe 1347–1377: **[ ] 27. Implementare pipeline per quantizzazione** — * [ ] Distinguere sempre:
- righe 1349–1371: **Sottotask** — * [ ] Distinguere sempre:
- righe 1372–1377: **Condizione di completamento** — Il macro-task è completo quando l'agente può determinare se una quantizzazione accelera realmente il workload oppure trasferisce il costo dalla memoria a unpack/dequant/compute inefficiente.
- righe 1378–1406: **[ ] 28. Implementare pipeline specifica attention/KV-cache** — * [ ] Calcolare dimensione KV cache per workload.
- righe 1380–1400: **Sottotask** — * [ ] Calcolare dimensione KV cache per workload.
- righe 1401–1406: **Condizione di completamento** — Il macro-task è completo quando l'harness può spiegare perché l'attention cambia comportamento al crescere del context e proporre strategie diverse per prefill e decode.
- righe 1407–1430: **[ ] 29. Implementare pipeline per launch overhead e runtime** — * [ ] Analizzare timeline Nsight Systems.
- righe 1409–1424: **Sottotask** — * [ ] Analizzare timeline Nsight Systems.
- righe 1425–1430: **Condizione di completamento** — Il macro-task è completo quando il sistema può riconoscere un workload launch-bound e impedire all'agente di perdere tempo ottimizzando l'aritmetica di kernel già molto brevi.
- righe 1431–1466: **[ ] 30. Creare il kernel workspace controllato** — * [ ] Creare:
- righe 1433–1460: **Sottotask** — * [ ] Creare:
- righe 1461–1466: **Condizione di completamento** — Il macro-task è completo quando un agente può creare, compilare, testare, confrontare e scartare un kernel senza modificare manualmente lo stato stabile di DS4.
- righe 1467–1502: **[ ] 31. Creare l'interfaccia tool-facing per l'agente** — * [ ] Esporre tool ad alto livello:
- righe 1469–1496: **Sottotask** — * [ ] Esporre tool ad alto livello:
- righe 1497–1502: **Condizione di completamento** — Il macro-task è completo quando Qwen può svolgere un ciclo completo di profiling e ottimizzazione attraverso tool strutturati senza dover interpretare direttamente migliaia di righe di output Nsight.
- righe 1503–1564: **[ ] 32. Creare il report sintetico standard di un kernel** — * [ ] Definire uno schema simile:
- righe 1505–1558: **Sottotask** — * [ ] Definire uno schema simile:
- righe 1559–1564: **Condizione di completamento** — Il macro-task è completo quando l'agente può capire la situazione principale di un kernel leggendo un singolo oggetto strutturato di dimensioni limitate.
- righe 1565–1588: **[ ] 33. Creare la pipeline automatica “hotspot → proposta”** — * [ ] Benchmark iniziale.
- righe 1567–1582: **Sottotask** — * [ ] Benchmark iniziale.
- righe 1583–1588: **Condizione di completamento** — Il macro-task è completo quando il sistema può partire da un'inferenza DS4 non ottimizzata e arrivare autonomamente a una **specifica tecnica di modifica di un kernel**, accompagnata da evidenze e previsione quantitativa…
- righe 1589–1616: **[ ] 34. Creare la pipeline automatica “proposta → verdict”** — * [ ] Compilare candidate.
- righe 1591–1610: **Sottotask** — * [ ] Compilare candidate.
- righe 1611–1616: **Condizione di completamento** — Il macro-task è completo quando una modifica può attraversare autonomamente l'intero percorso dal codice candidato a un verdetto basato su correttezza, microbenchmark, profiler ed end-to-end.
- righe 1617–1646: **[ ] 35. Creare un sistema di apprendimento dagli esperimenti** — * [ ] Dopo ogni esperimento generare:
- righe 1619–1640: **Sottotask** — * [ ] Dopo ogni esperimento generare:
- righe 1641–1646: **Condizione di completamento** — Il macro-task è completo quando il sistema migliora progressivamente la propria conoscenza locale e può usare esperimenti precedenti come evidenza nelle decisioni future.
- righe 1647–1675: **[ ] 36. Costruire benchmark di validazione dell'intero harness** — Creare piccoli kernel artificiali con bottleneck intenzionali:
- righe 1649–1669: **Sottotask** — Creare piccoli kernel artificiali con bottleneck intenzionali:
- righe 1670–1675: **Condizione di completamento** — Il macro-task è completo quando l'harness supera una suite di casi con **bottleneck conosciuto a priori** e dimostra che la catena misurazione → diagnosi → retrieval → esperimento funziona correttamente.
- righe 1676–1721: **[ ] 37. Eseguire la prima caratterizzazione completa di Qwen su DS4** — * [ ] Congelare una baseline.
- righe 1678–1715: **Sottotask** — * [ ] Congelare una baseline.
- righe 1716–1721: **Condizione di completamento** — Il macro-task è completo quando esiste un report quantitativo che identifica **dove DS4/Qwen passa il tempo, perché e quali 3–5 interventi hanno il miglior rapporto potenziale/costo** sulla GPU installata.
- righe 1722–1746: **[ ] 38. Ottimizzare il primo kernel reale end-to-end** — * [ ] Selezionare il primo hotspot sulla base dei dati.
- righe 1724–1740: **Sottotask** — * [ ] Selezionare il primo hotspot sulla base dei dati.
- righe 1741–1746: **Condizione di completamento** — Il macro-task è completo quando almeno una modifica reale di un kernel DS4 produce un miglioramento end-to-end statisticamente verificabile **senza regressione di correttezza**, e l'intero processo è stato eseguito attra…
- righe 1747–1770: **[ ] 39. Ottimizzare separatamente prefill e decode** — * [ ] Costruire una classifica hotspot prefill.
- righe 1749–1764: **Sottotask** — * [ ] Costruire una classifica hotspot prefill.
- righe 1765–1770: **Condizione di completamento** — Il macro-task è completo quando DS4 può selezionare strategie/kernel differenti per workload significativamente diversi invece di utilizzare un'unica implementazione “media”.
- righe 1771–1798: **[ ] 40. Implementare dispatch e autotuning controllato** — * [ ] Identificare le dimensioni rilevanti:
- righe 1773–1792: **Sottotask** — * [ ] Identificare le dimensioni rilevanti:
- righe 1793–1798: **Condizione di completamento** — Il macro-task è completo quando DS4 può scegliere automaticamente la configurazione kernel migliore per classi di workload rappresentative usando risultati misurati e persistenti.
- righe 1799–1836: **[ ] 41. Integrare tutto nel ciclo operativo dell'agente** — * [ ] Creare prompt/system contract per il kernel agent.
- righe 1801–1830: **Sottotask** — * [ ] Creare prompt/system contract per il kernel agent.
- righe 1831–1836: **Condizione di completamento** — Il macro-task è completo quando un agente può condurre autonomamente più cicli consecutivi di kernel engineering e ogni decisione importante è ancorata a dati, conoscenza recuperata e risultati sperimentali.
- righe 1837–1891: **[ ] 42. Definition of Done dell'intero progetto** — Il progetto è completo soltanto quando **tutte** le condizioni seguenti sono vere:
- righe 1871–1891: **Condizione finale di successo** — Un agente che non possiede preventivamente una conoscenza profonda

## [PROTOCOLLO DEFINITIVO — CUDA Q8_1 / MMVQ, PARITY LLAMA.CPP E OTTIMIZZAZIONE QWEN3.8 27B](todo-performance.md)

Agisci come un senior CUDA/LLM inference engineer con competenza specifica in:

- righe 3–32: **RUOLO** — Agisci come un senior CUDA/LLM inference engineer con competenza specifica in:
- righe 33–73: **TARGET** — Modello:
- righe 74–101: **RIFERIMENTO LLAMA.CPP** — Il riferimento prestazionale e comportamentale è il commit esatto:
- righe 102–141: **STATO PRESTAZIONALE DS4 GIÀ OSSERVATO** — Baseline F32:
- righe 142–173: **EVIDENZA Q6_K GIÀ DISPONIBILE** — È stato eseguito un test nel quale:
- righe 174–196: **FATTI GIÀ DIMOSTRATI DAL CODICE DS4** — Sono già presenti:
- righe 176–196: **Q8_1 / MMVQ esiste già** — Sono già presenti:
- righe 197–242: **`ds.y`: COSA SAPPIAMO E COSA NON SAPPIAMO** — Nel MMVQ decode DS4 Q4_K/Q5_K:
- righe 243–272: **PRINCIPIO EPISTEMOLOGICO** — Distinguere sempre:
- righe 247–250: **Causa sufficiente** — Una modifica da sola è capace di produrre il problema.
- righe 251–254: **Causa necessaria** — Senza quella modifica il problema non può verificarsi.
- righe 255–272: **Causa esclusiva** — Non esiste nessun'altra discrepanza rilevante.
- righe 273–330: **PHASE 0D — ACTUAL LLAMA.CPP DISPATCH VERIFICATION** — Questa fase deve precedere l'interpretazione delle parity cross-backend.
- righe 307–319: **Metodo consigliato** — Usare una o più delle seguenti tecniche:
- righe 320–330: **Output Phase 0D** — Produrre una tabella:
- righe 331–361: **PHASE 0 — ESPERIMENTO A/B/C SUL VERO FALLIMENTO** — Riprodurre il greedy step 3 problematico tramite teacher forcing.
- righe 337–340: **A — DS4 F32** — Percorso baseline corretto.
- righe 341–344: **B — DS4 Q8_1** — Percorso ~34.5 tok/s.
- righe 345–361: **C — llama.cpp `1a064ab09`** — Con il kernel/dispatcher reale identificato nella Phase 0D.
- righe 362–381: **DUE LIVELLI DI A/B/C** — Per evitare di confondere propagazione dello stato e singola proiezione, eseguire quando possibile due confronti.
- righe 366–371: **A/B/C end-to-end teacher-forced** — Ogni engine calcola normalmente il proprio stato fino al passo critico, forzando gli stessi token precedenti.
- righe 372–381: **A/B/C frozen-input** — Catturare lo STESSO hidden vector F32 immediatamente prima della proiezione critica e fornirlo ai primitive candidati.
- righe 382–432: **LOGGING OBBLIGATORIO DEI LOGITS** — Per i due token critici registrare:
- righe 433–474: **INTERPRETAZIONE A/B/C** — `B ≈ C != A`
- righe 435–450: **Caso 1** — `B ≈ C != A`
- righe 451–464: **Caso 2** — `C ≈ A != B`
- righe 465–474: **Caso 3** — A/B/C tutti significativamente differenti
- righe 475–499: **PHASE 1 — PRIMITIVE PARITY CON Q8 PREQUANTIZZATO IDENTICO** — Eliminare il quantizzatore come variabile.
- righe 500–516: **AUDIT Q4_K/Q5_K** — Verificare:
- righe 517–554: **AUDIT Q6_K DEDICATO** — Q6_K merita un controllo dedicato perché:
- righe 555–594: **FMA E REDUCTION TOPOLOGY** — Non imporre `--fmad=false` come ground truth.
- righe 595–626: **RIDUZIONI FP32** — Confrontare:
- righe 613–618: **Mapping error** — Gli stessi termini non vengono sommati.
- righe 619–626: **Reduction-order difference** — Gli stessi termini vengono sommati in ordine differente.
- righe 627–654: **OUTPUT PHASE 1** — Per primitive:
- righe 655–674: **PHASE 2 — QUANTIZER PARITY BYTE-PER-BYTE** — Confrontare il quantizzatore DS4 contro quello REALMENTE utilizzato dal percorso llama.cpp del commit `1a064ab09`.
- righe 675–709: **ROUNDING** — Verificare esattamente quale operazione usa il commit storico:
- righe 710–723: **RANGE E CAST** — Non assumere che un cast verso `int8_t` sia saturating.
- righe 724–743: **`qsum` E `ds.y`** — Verificare direttamente:
- righe 744–766: **PHASE 3 — ABLAZIONE PURA DELLA SCALA FP16** — Non usare semplicemente:
- righe 767–811: **ESPERIMENTO `d_float` VS `d_half`** — Quantizzare una sola volta.
- righe 789–792: **Variante A** — usa `d_float`
- righe 793–811: **Variante B** — usa `d_half`
- righe 812–827: **DECISIONE DOPO PHASE 3** — Se il solo `d_float -> d_half` spiega una quota dominante dell'errore differenziale critico:
- righe 828–861: **PHASE 4 — LOCALIZZAZIONE Q4 / Q5 / Q6** — Aggiungere, se necessario, flag diagnostici temporanei per eseguire:
- righe 862–893: **PHASE 5 — PRECISION STAIRCASE** — Usare le rappresentazioni diagnostiche già disponibili:
- righe 894–913: **NOTA SU UN PRECEDENTE TEST FMA/KAHAN** — Esistono già test diagnostici in cui:
- righe 914–948: **PHASE 6 — Q8_1-32-LSQ OFFLINE** — Solo dopo parity.
- righe 949–968: **METRICHE LSQ** — Non giudicare LSQ soltanto da MAE/L2.
- righe 969–991: **DECISIONE LSQ** — Se LSQ offline NON migliora significativamente il margine critico:
- righe 992–1008: **COSTO LSQ** — Misurare separatamente:
- righe 1009–1058: **PHASE 7 — RAPPRESENTAZIONI SUCCESSIVE SOLO DATA-DRIVEN** — Se LSQ non basta, studiare la distribuzione degli errori.
- righe 1017–1026: **CASO A — ERRORE DOMINATO DALLA GRANULARITÀ** — Provare:
- righe 1027–1040: **CASO B — POCHI ELEMENTI DOMINANO IL RESIDUO** — Provare:
- righe 1041–1058: **CASO C — RESIDUO DIFFUSO** — Provare:
- righe 1059–1076: **REGOLA PER OGNI NUOVO FORMATO** — Prima:
- righe 1077–1098: **PHASE 8 — W4A16 / MARLIN-LIKE** — Se nessuna rappresentazione Q8 permette contemporaneamente:
- righe 1099–1136: **PROFILING OBBLIGATORIO** — Per ogni candidato CUDA che supera la simulazione numerica:
- righe 1137–1166: **OTTIMIZZAZIONE DEL QUANTIZZATORE — SOLO DOPO LA PARITY** — Il quantizzatore DS4 Q8_1 contiene lavoro apparentemente inutile per il decode MMVQ:
- righe 1167–1190: **DIVIETI METODOLOGICI** — NON:
- righe 1191–1288: **DECISION TREE RIASSUNTIVO** — Verifica actual llama dispatch.
- righe 1193–1198: **STEP 1** — Verifica actual llama dispatch.
- righe 1199–1220: **STEP 2** — A/B/C sul vero step 3.
  - righe 1205–1210: **Se `B≈C!=A`** — Il port Q8 è probabilmente corretto.
  - righe 1211–1214: **Se `C≈A!=B`** — Correggere DS4.
  - righe 1215–1220: **Se ambiguo** — Primitive parity.
- righe 1221–1236: **STEP 3** — Frozen Q8 primitive parity.
  - righe 1227–1230: **Se fallisce** — Correggere kernel/mapping/reduction.
  - righe 1231–1236: **Se passa** — Non toccare MMVQ.
- righe 1237–1252: **STEP 4** — Quantizer byte parity.
  - righe 1243–1246: **Se produce qs differenti** — Localizzare rounding/arithmetic/compiler semantics.
  - righe 1247–1252: **Se produce qs equivalenti** — Passare alle ablazioni numeriche.
- righe 1253–1258: **STEP 5** — `d_float` vs `d_half`.
- righe 1259–1264: **STEP 6** — Precision staircase + Q4/Q5/Q6 sensitivity.
- righe 1265–1270: **STEP 7** — LSQ offline.
- righe 1271–1276: **STEP 8** — LSQ CUDA se GO.
- righe 1277–1282: **STEP 9** — G16 → A1/A2 → R8.
- righe 1283–1288: **STEP 10** — W4A16 solo se necessario.
- righe 1289–1310: **OUTPUT RICHIESTO** — Per ogni fase produrre:
- righe 1311–1343: **AGGIORNAMENTO DELLA DOCUMENTAZIONE** — Aggiornare il markdown di avanzamento dopo ogni risultato significativo con:
- righe 1328–1331: **FATTO DIMOSTRATO** — supportato direttamente da codice/test.
- righe 1332–1335: **INFERENZA** — fortemente suggerita ma non provata.
- righe 1336–1343: **IPOTESI** — ancora da testare.
- righe 1344–1361: **PRIMO COMPITO DELLA SESSIONE** — Prima di modificare il codice:
- righe 1362–1383: **PRINCIPIO GUIDA** — **Una variabile alla volta.**
- righe 1384–1473: **NOTA DI AVANZAMENTO — 2026-08-12** — Questa nota registra l'esecuzione effettiva del piano sopra.
- righe 1391–1408: **FIN DOVE SI È ARRIVATI** — Completati STEP 1–9, inclusi Phase 0D, triangolazione A/B/C, primitive parity,
- righe 1409–1444: **FATTI DIMOSTRATI** — 1.
- righe 1445–1458: **RISULTATO PRESTAZIONALE MANTENUTO** — Direction sweep residente, warm-up esplicito, baseline F32 e candidato finale:
- righe 1459–1468: **CANDIDATI RESPINTI DOPO R8** — `32,26→31,18 tok/s` a 128 e `14,93→14,48` a 2K, −3,18% medio.
- righe 1469–1473: **HARNESS AGGIUNTO** — `tools/perf_harness.py` ora evita gli script ad hoc ripetuti:
- righe 1474–1476: **Parity dei blocchi Q8_1: ds.x/qs/qsum consumati, ds.y auditato a parte** — python3 tools/perf_harness.py q8-1-parity LEFT.bin RIGHT.bin
- righe 1477–1480: **Confronto di una riga full-vocabulary tra run A/B/C** — python3 tools/perf_harness.py qwen-logits-row --run A=...
- righe 1481–1577: **Gate completo di sequenze e argmax greedy/teacher** — python3 tools/perf_harness.py qwen-argmax-gate \
- righe 1491–1502: **PATCH MANTENUTE E STATO GIT** — profiler opt-in `DS4_CUDA_QWEN_DECODE_Q8_1_R8_PROFILE=1`.
- righe 1503–1521: **COSA RIMANE DA FARE** — 1.
- righe 1522–1577: **AGGIORNAMENTO 2026-08-12 — VISIBILITÀ DEL CLIENT E TRASFERIMENTO vLLM** — 1.
