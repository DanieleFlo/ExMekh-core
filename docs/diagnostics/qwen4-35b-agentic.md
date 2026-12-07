# Qualifica agentica Qwen4-35B-A3B

## Confronto delle sorgenti

- Qwen `849378c8db0d4537b7c6731738147378729d8920`.
  Il renderer Python serializza ogni segmento separatamente con i token
  speciali disabilitati nei dati. Usa turni `tool`, un blocco di reasoning
  senza padding e un turno di sistema separato per l'effort. Il gate usa
  `tokenization_qwen4.py`, `tokenizer_config.json` ed
  [`encoding_qwen4.py`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/encoding_qwen4.py).
- vLLM `937ab3837e9b19af5e79681c800e3c2edd3920e5`, merge della #71659.
  Il parser richiede il token di controllo di apertura e rimuove il
  fallback `<function=` in testo libero. Il renderer conserva i confini
  delle parti di testo nelle risposte dei tool. ExMekh valida anche
  allowlist, schema e completezza.
  [Parser](https://github.com/vllm-project/vllm/blob/937ab3837e9b19af5e79681c800e3c2edd3920e5/vllm/parser/qwen4.py),
  [adapter](https://github.com/vllm-project/vllm/blob/937ab3837e9b19af5e79681c800e3c2edd3920e5/vllm/tool_parsers/qwen4_engine_tool_parser.py)
  e [renderer](https://github.com/vllm-project/vllm/blob/937ab3837e9b19af5e79681c800e3c2edd3920e5/vllm/renderers/qwen4.py).
- ExMekh `3d12dd96c1f8eccc3ba6703b9a224ca7c47cfe31`, `ds4_server.c`.
  Il 35B seguiva il template di Flash-Next. Le richieste erano renderizzate
  in un'unica stringa con `<tool_response>` sotto `user` e poi tokenizzate
  in modalità trusted. Qwen3.8-27B usa DSML, compatibile a livello degli
  oggetti API ma con delimitatori diversi. Il 35B condivide l'XML del
  parser Flash e richiede un renderer dedicato. Per la cache, i token della
  richiesta segmentata devono restare autorevoli anche dopo il restore.

Il test `tests/test_agentic_checkpoint.c` ha confermato che il formato
compatto del 27B rifiuta il 35B. Il server usa già il payload completo
`qwen4_session_save_payload`, che include KV, indexer e block keys QSA,
matrice ricorrente e history della convoluzione GDN, history e ID PLE,
coordinate mRoPE e righe NextN se presenti. Il lifecycle in
`ds4_lifecycle.inc` dispone già di un'identità GGUF con directory e file
aperto. Il payload 35B deve riusarla e includere lo shard PLE separato
prima di scrivere o ripristinare lo stato GPU. Il server continua a
ricostruire il sampler alla nuova richiesta, secondo il contratto `seed`.

## Token di controllo

Il vocabolario ufficiale ha 248.044 token BPE e 276 slot speciali.
`tokenizer_config.json` nomina gli slot 248044–248076. Gli slot
248077–248319 sono riservati. Il gate include tutte le grafie dei token
speciali in un messaggio utente e verifica che gli unici ID speciali
risultanti siano quelli introdotti dal template.

| ID | Funzione |
| --- | --- |
| 248044 | Fine documento |
| 248045–248046 | Inizio e fine del turno |
| 248047–248052 | Riferimenti a oggetti, box e quadrilateri |
| 248053–248057 | Delimitatori vision e padding vision, immagine e video |
| 248058–248059 | Inizio e fine della chiamata tool |
| 248060–248065 | FIM e separatori repo/file |
| 248066–248067 | Delimitatori storici delle risposte dei tool |
| 248068–248069 | Inizio e fine del reasoning |
| 248070–248076 | Delimitatori audio e token TTS |

## Esecuzione

Il test `tests/test_qwen4_35b_chat_tokens.py` usa i file ufficiali indicati
in [`qwen4-35b-tokenizer.json`](qwen4-35b-tokenizer.json). Richiede
`tokenizers`, `tiktoken` e `transformers` nell'ambiente Python e un
`ds4_test` compilato con il backend GPU. Gli altri gate usano il GGUF
`UD-Q6_K_XL` e, per HTTP, un server locale con una directory KV dedicata.

```sh
python tests/test_qwen4_35b_chat_tokens.py --model "$model" --tokenizer "$tokenizer"
DS4_TEST_MODEL="$model" ./tests/test_agentic_checkpoint
DS4_AGENTIC_BASE_URL=http://127.0.0.1:18844 DS4_AGENTIC_MODEL=qwen4-35b-a3b \
  DS4_AGENTIC_REASONING_EFFORT=none DS4_AGENTIC_TEST_CHECKPOINT_ROOT="$kv" \
  python -m unittest tests.test_agentic_api -v
```

## Risultati

| Task | Gate su RTX 3090 |
| --- | --- |
| T22 | 11 richieste Chat Completions e una Responses con testo multipart coincidono con gli ID ufficiali. Verificati quattro effort, reasoning storico, ordinamento delle risposte dei tool e prefisso invariato. |
| T23 | I test del server coprono due chiamate consecutive, marker ordinari prima della prima chiamata e ultimo delimitatore non campionato come controllo. La suite HTTP copre nomi con prefisso comune, nomi vietati, troncamento e argomenti vincolati. |
| T24 | 19 test Responses superati, inclusi i tre SSE per reasoning e testo separati, risultato di tool su richiesta successiva e rilascio del worker dopo disconnessione. Il riavvio ha riusato 13 token da SSD e restituito la stessa risposta. |
| T25 | Checkpoint da 330.577.440 byte con parent da 10.000 token, child da 2.000 e risultato da 200. Park/resume, RAM, restore SSD su una sessione indipendente, fingerprint incompatibile e cancellazione verificati. La continuazione conserva tutti i 248.320 logit bit per bit e l'envelope conserva l'RNG del chiamante. |
| T26 | Superati i casi HTTP di skill annidate e ricorsive, registry distinti, allowlist incrementale, compaction, ritorno fuori ordine, checkpoint mancante o corrotto. Superati i quattro workflow ExMekh-Lib di delega e compaction sul checkout `a7c17a2cb82db10f74db9912f542f6cade0d25ff`. |

Il test HTTP opzionale che consuma il report del formato compatto Q4_K_S
è stato omesso per il 35B. Il test di checkpoint specifico esercita il
formato completo. Il riavvio recupera i prefissi pubblici verificati per
ID. I binding delle skill e le continuazioni interattive private hanno
validità nel processo che le ha emesse.

Il nuovo tag del payload 35B include l'identità di backbone, shard PLE e
projector se aperto. La directory GGUF include le quantizzazioni dei
singoli tensori. L'identità usa anche inode, dimensione e timestamp dei
file e quindi richiede i medesimi artifact aperti per il restore. I vecchi
snapshot 35B precedenti al fingerprint diventano cache miss e possono
essere ricostruiti dal prompt. L’MTP incorporato rimane disabilitato in produzione. Le immagini del 35B e la qualifica multimodale restano in M5.

I gate congelati `tests/test_qwen4_35b_live.py --sparse` passano per
prefill, decode greedy e il caso QSA oltre budget. La prova SSE ha
esercitato la disconnessione del client. Il server usa il limite di stallo
di scrittura già condiviso dagli endpoint.

## Revisione del replay e dei checkpoint

Il parser Responses possiede i campi di ciascun elemento fino al termine
riducendo il rilascio delle risorse a un solo percorso. Solo gli elementi
che contribuiscono alla conversazione vengono trasferiti nei messaggi.
I riepiloghi di reasoning storico sono validati e scartati. Le chiamate
consecutive, comprese quelle hosted, appartengono allo stesso turno
assistant quando non c’è un messaggio intermedio.

La sessione valida gli ID del prefisso Qwen4 testuale prima di caricare
logit e stato GPU. Una mancata corrispondenza conserva la sessione e il
file. Una cancellazione conserva il file e invalida la sessione solo se
il restore aveva già iniziato a scrivere lo stato. Il test CUDA verifica
il prefisso errato, l’interruzione prima della scrittura e il restore
successivo con tutti i 248.320 logit identici.

Il server valida le chiamate generate prima di preparare i checkpoint
skill. Se la risposta finale non viene pubblicata, ritira i checkpoint
del turno e libera lo spazio contabilizzato. Il test del server verifica
che il rollback conservi i checkpoint delle chiamate padre.

## Verifica live con audit strict

Qwen4-35B-A3B Unsloth `UD-Q6_K_XL`, CUDA RTX 3090, revisione di base
`a0d2676`, server gestito con una slot, contesto 131.072, prefill chunk
1.024 e MTP disattivato. L'audit legge `GET /v1/diagnostics` prima e
dopo ogni test. Le latenze del run includono l'attesa sul server condiviso.

| Caso | Richieste nel log | Esito |
| --- | ---: | --- |
| Quick Chat | 1 | Passa. 21 token rivalutati dopo un hit `disk-text`. |
| Deep Agent con tool | 2 | Passa anche nel rerun isolato (richieste 55–56). Il follow-up riusa `responses-visible` e rivaluta 313 token. |
| Quick Chat con due pagine PDF | 1 | Passa. Due hit nella cache degli embedding visivi. |
| Compattazione e ripresa | 2 | Passa. Le chiamate di selezione e ripresa hanno 799 e 655 token di prefill. Il prompt fuori budget viene respinto prima dell'inferenza. |

L'audit strict ha verificato quattro test con zero violazioni e zero anomalie. La suite
Responses/Native Suite ha completato 6 test su tool, visione, cancellazione e
immagini prima di fermare le esecuzioni concorrenti.
La suite embedding eseguita poi in isolamento ha superato 8 test e 12
sottocasi in 39,64 s, con quattro richieste Responses nei log e zero
violazioni o anomalie nell'audit strict.

Nel run concorrente del workflow file, la diagnostica ha segnalato
`UNNECESSARY_COLD_PREFILL` nelle richieste 27 e 33. Il server ha rivalutato
5.542 e 5.651 token con `cached_tokens=0`, `token-mismatch` e lo stesso
prefisso di sistema di 5.450 token. Il controllo in
`tools/server_audit.py:_check_same_context_cold_prefill` considera il
prefisso già catturato nelle richieste precedenti. Il motivo
`token-mismatch` in `ds4_server.c:trace_cache_miss_reason` descrive la
divergenza della frontiera live. La causa del mancato ripristino del
prefisso salvato resta da isolare. Il run ha segnalato anche
`LOW_PREFILL_THROUGHPUT` sulla richiesta 31 (684 token in 80,28 s).
Queste osservazioni richiedono un confronto isolato prima di attribuirle al
modello o alla cache.

Nel workflow file Custom con decodifica greedy e server riservato al test, il
modello ha aperto `file-processing`, chiamato `new-file` e invocato
`exit_agent` (richieste 41–43). Durante il successivo turno di modifica
ha richiamato `inspect-file` per nove risposte consecutive (44–52). Il
test è stato interrotto dopo 186 s. L'audit delle 14 richieste ha registrato
zero violazioni di stato e zero anomalie prestazionali. La creazione e il
ritorno dalla skill sono stati osservati. Modifica e cancellazione restano
senza esito.

Per riprodurre il controllo, eseguire questi comandi con il server Qwen4 già attivo.

```bash
cd agent
BASE_URL=http://127.0.0.1:8080/v1 DEFAULT_MODEL=qwen4-35b-a3b \
  .venv/bin/python -m pytest -o addopts= --run-live --strict-server-audit \
  --server-audit-dir=/tmp/ds4-qwen4-strict-audit \
  tests/test_live_e2e.py::test_live_e2e_quick_chat_waiting_for_response \
  tests/test_live_e2e.py::test_live_e2e_deep_agent_tool_execution \
  tests/test_live_e2e.py::test_live_e2e_reads_two_pdf_pages \
  tests/test_compaction_budget_live.py
```

## Ritorno da deep-thinking con markup tool nella risposta

Riproduzione osservata sulla chat «che giorno è oggi» del 7 dicembre 2026,
Qwen4-35B-A3B CUDA con streaming Responses. La skill ha chiamato
`date-time` e ha restituito la risposta corretta per Europe/Rome,
«Oggi è lunedì 7 dicembre 2026». La richiesta 65 è un
`agentic_operation=return` con 6.388 token riusati e 657 di prefill.
Il modello ha prodotto markup per riaprire `deep-thinking` e delegare a
`coding-agent`. Il server ha registrato
`invalid tool call returned as assistant text finish=stop`.

In `ds4_server.c:parse_generated_message_for_response_with_markers` un blocco
respinto dal parser viene esposto come contenuto dell'assistente. Il recupero
con continuazione è riservato alle richieste senza streaming. La UI ha
ricevuto e salvato quel contenuto. I log della richiesta non espongono i
singoli marker campionati necessari per individuare il delimitatore
respinto. Il prompt salvato indicava già di rispondere all'utente a root.

Nel replay Responses in streaming con cronologia root salvata, schema
ridotto ai due tool emessi, seed 4242 e temperatura zero, il modello ha
risposto correttamente sia con le istruzioni originali sia con una variante
che rende esplicita la chiusura della skill. Il replay ricostruisce il
prefisso e non ripristina la frontiera live della richiesta 65.

Il secondo `exit_agent` nella timeline aveva lo stesso ID dell'uscita
registrata dentro la skill. L'ordinamento ora scarta la copia nel chiamante
quando il risultato completato è già presente nella skill. Il pannello
`Skill output` resta associato all'ID di apertura.

## Identità di output e di protocollo

L'elemento XML `<id>` identifica il risultato letto da `read_tool_output`.
Il formato storico è composto da tre elementi del vocabolario del tokenizer
separati da underscore. Il commit `cc7fabd1a95f270528f1d3a70b550b06ff7be506`
del 3 dicembre 2026 ha introdotto l'UUID in
`CancellableProvider.generate_id` per evitare che il contatore temporaneo
del tokenizer ripartisse da zero dopo un riavvio. La wheel
`a7c17a2cb82db10f74db9912f542f6cade0d25ff` continua a delegare la
generazione dell'ID al provider.

L'agente usa lo stesso vocabolario storico filtrato. Tutti i 36.565 elementi
sono presenti anche nel `tiktoken.model` ufficiale Qwen4
`849378c8db0d4537b7c6731738147378729d8920`. La riserva è atomica in
`output_ids.sqlite3`. La prima assegnazione considera le chat già salvate,
le skill annidate, i checkpoint di steering e gli originali conservati dalla
compattazione. I turni successivi considerano anche la cronologia in ingresso.
Gli header salvati e i loro riferimenti mantengono gli ID originali.

`<tool-call-id>` espone l'identità della chiamata emessa dal server. La
prima wheel ExMekh-Lib nel repository (`721706e`, 2 ottobre 2026) includeva
già quel campo nel formatter. Il ramo Responses genera gli ID `call_…` da
`bb697b3b`. Il [contratto agentico](../agentic/agent-api.md#9-il-call_id-è-un-riferimento-logico)
riusa l'ID del provider per il risultato della chiamata e il checkpoint
della skill. Il test live Qwen4 con audit strict verifica che lo stesso
`call_id` compaia nell'evento e nell'header, mentre `<id>` contiene la
terna del vocabolario.

## Test di una skill con reasoning xhigh

La traccia «testa una skill» appartiene alla richiesta 80. La chat era
configurata con `REASONING_EFFORT=xhigh`. I log mostrano più di 18.000
token in fase thinking, zero tool call e annullamento dopo circa 521 s.
Il modello si era fermato prima della prima invocazione della skill.
Un altro turno con la stessa richiesta (68–74) ha completato il workflow.
In quel turno `exit_agent` aveva respinto due volte un JSON annidato in
`text`, interpretando le parentesi finali `}}` come placeholder.
Il resolver e il valutatore condividono ora la distinzione tra un oggetto
JSON e un delimitatore incompleto.

Il renderer `ds4_server_qwen4_prompt.inc:render_qwen4_35b_chat` è stato
confrontato con il renderer ufficiale Qwen
`849378c8db0d4537b7c6731738147378729d8920`,
`encoding_qwen4.py:Qwen4ChatEncoder`. Il gate esistente ha confermato
11 prompt Chat Completions e un prompt Responses. Un controllo Responses
dedicato ha confrontato la frase italiana e lo stesso schema piatto della
skill. Testo e ID coincidono per `off`, `low`, `high` e `xhigh`.
Il server ha rispettato il limite esplicito di decode.

Con il prompt precedente del valutatore, seed 4242, temperatura zero e
budget di 768 token, `xhigh` ha raggiunto il limite prima della chiamata
sia con streaming sia senza. `low` ha chiamato `deep-thinking` in 67 token
in entrambe le modalità. Nel confronto non streaming con gli stessi
controlli, la versione candidata ha chiamato `deep-thinking` a `xhigh`
in 121 token. Il replay usa il transcript sintetico del valutatore e non
replica lo stato KV e il campionamento del turno originale.

Il prompt di sistema root passa da 550 a 644 token (+17,09%) con il
tokenizer del GGUF. Schemi e cataloghi delle skill sono identici.
Cinque casi del valutatore `evaluations.harness_workflows` a effort
`low` e budget 512 passano da 3/5 a 5/5 in una ripetizione.
L'ingresso nella skill file e la risposta da root dopo il ritorno sono
i due casi recuperati. Il checkpoint italiano aggiuntivo passa con
entrambe le versioni a `low` e porta il risultato candidato a 6/6.
Il valutatore verifica la prossima azione su snapshot sintetici.

## Verifica dopo la revisione del codice

Sulla RTX 3090, cinque test ExMekh Agent hanno coperto Quick Chat, tool,
PDF a due pagine, recupero degli strumenti fra turni e compattazione con
ripresa. L'audit strict ha esaminato 12 richieste con zero violazioni e
zero segnalazioni. I cinque test live SDK hanno coperto Responses, tool,
vision, embedding, cancellazione e OCR con lettura del grafico. Il test
HTTP della suite ha verificato l'idempotenza della generazione, l'editing
e la ripresa della chat con riuso del prefisso.

La persistenza legge gli ID tramite le API pubbliche di chat, messaggio e
checkpoint. Al primo avvio, la scansione delle chat avviene prima della
transazione SQLite. La prenotazione dell'indice resta atomica fra processi.
Il pannello dei tool recupera gli argomenti dalla chiamata quando l'output
immediato li omette. Il pannello del risultato della skill rimane accessibile
quando l'attività è chiusa.

La regressione di compattazione del sottoagente ora approva esplicitamente
il solo comando della fixture. Con il comando respinto, l'XML precedente
ripeteva l'argomento lungo nel risultato e poteva innescare la compattazione
anche senza output del comando. La fixture verifica ora il flusso con
l'output effettivo.

La ripetizione dei gate live per tool e compattazione sul codice finale
ha superato entrambi i test. L'audit strict ha esaminato quattro richieste
con zero violazioni e zero segnalazioni. La suite non live dell'agente
ha riportato 1.476 test passati e 56 saltati, con copertura del 97,73%
a fronte della soglia del 100%. Il test standalone dei 100 cicli di
park/resume è stato compilato. La GPU era occupata dal server live.
