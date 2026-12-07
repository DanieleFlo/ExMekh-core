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
