# Core gestito su RTX 3090 · MTP, contesto e checkpoint

## Riferimento e isolamento

Checkout nativo `00d527d2a69ce3b084d978e1a576fad4b7862bbb`. Binario CUDA
`ds4-server` SHA-256 `f16187d3a8d2ac06fd8ae63891251b5ec6282a475b345497dbe0ad5fc3469578`.
Blob Git nativi `ds4.c` `d316453612b712fc9b10a8110340239610cd049e`,
`ds4_cuda.cu` `7ca75f689479c3288674324ed4db95beb127f95c`,
`ds4_server.c` `32f1d4b1e805307c4fb3654c40e6518836f29c4d`,
`ds4_kvstore.c` `3276a5230c8dea0ff260a83144aacccfcd525ec0` e
`ds4_kvstore.h` `cb7b29185bf45eb80ae5328a31d7929d83daf473`.

RTX 3090 su WSL, 23.478.665.216 byte di VRAM libera prima della matrice. Ogni
caso ha usato il launcher gestito `NativeLaunch.for_profile`, il listener
privato e una directory KV isolata. I GGUF erano già presenti. Il Core
ordinario è stato poi ripristinato a 9.973 token con MTP, vision, immagini ed
embedding. Non è stato modificato il profilo salvato.

## MTP e capacità

Le due generazioni brevi per modello hanno lo stesso prompt da 40 token,
temperatura zero e limite di 64 token di output. La stringa prodotta e il
motivo di fine coincidono con MTP acceso e spento su ciascun modello.
`--mtp-model` per Qwen carica il sidecar e il log di un worker riporta 44
proposte verificate e accettate su due richieste. `--mtp` per Flash usa il
NextN integrato. Il log registra 24 passi con una proposta accettata, di cui
15 accettano anche una seconda proposta, per 39 proposte accettate. Le prove
senza MTP non presentano queste tracce.

| Caso | Contesto configurato | Input più lungo completato | Esito |
| --- | ---: | ---: | --- |
| Flash Next Q2 CUDA tiered, encoder presente | 262.144 | 40 | Avvio al limite GGUF, generazione con e senza MTP |
| Qwen 27B VRAM, MTP e encoder presenti | 11.483 | 10.903 | Limite calcolato, risposta attesa BLUEJAY |
| Qwen 27B VRAM, MTP e encoder presenti | 13.531 | 12.951 | Limite superato di 2.048 token, risposta attesa BLUEJAY |

Nell'ultimo caso restavano 2.758.803.456 byte di VRAM al termine della
richiesta. Sono misure a richiesta conclusa. L'encoder era caricato e le due
prove isolate di contesto erano testuali. Il margine non qualifica quel
contesto per carichi visivi arbitrari o per l'uso simultaneo degli strumenti.
È stato mantenuto il margine CUDA di 2 GiB e quello per il runtime di visione.

Dopo il ripristino è stata eseguita una richiesta con un'immagine PNG
sintetica rossa di 56 × 56 pixel e 8.868 token di input, sul profilo
completo a 9.973 token. La risposta è stata Red in 28,19 s. Non risultano
token riusati dal disco per la richiesta multimodale.


`tools/managed_memory.py` conta il grafo Qwen e lo snapshot MTP in linea
con `ds4.c:qwen_graph_context_memory_estimate` e
`qwen_graph_mtp_memory_estimate`. La riserva per l'attenzione è compatibile
con l'allocazione FP32 `n_keys * n_tokens` di
`ds4_cuda.cu:qwen35_attention_gemm_rows_launch`. Il caso di controllo Flash
usa la cache paginata del preset CUDA, documentata nella
[qualifica del preset](../performance/qwen-flash-agent-launcher-20261008.md).
La precedente [verifica di capacità](../performance/managed-context-capacity-20261112.md)
descrive l'aumento dei workspace dopo il prefill. Per Flash qui è stato
verificato l'avvio al limite del GGUF con una generazione breve. Non è stato
eseguito un prefill da 262.144 token. Non è stato modificato alcun kernel
né il dispatch.

## Tempo rimanente

La durata storica veniva cercata per uguaglianza dell'intero profilo. Le fasi
native osservate sono in `tools/managed_worker.py` e `ds4_server.c`.
`tools/managed_startup.py` raggruppa le durate riuscite per modello, modalità
e componenti della suite, dà precedenza a vision e MTP equivalenti e usa i
contesti più vicini. Le nuove misure salvano anche l'offset di ciascuna
fase. Un avvio che supera le durate disponibili viene indicato come più
lento del previsto.

Nel riavvio reale del profilo completo la prima stima era 94 s. È scesa a
88 s dopo 6 s e a 8 s dopo 86 s. Core risultava pronto dopo 89,05 s dal
lancio del supervisore, con campionamento ogni 2 s.

## Saved data

`ds4_kvstore.c:ds4_kvstore_fill_header` e
`ds4_kvstore_read_header` definiscono l'envelope KVC. Il motivo 5 identifica
i prefissi `AGENT_SYSTEM`. Nel server attivo sono stati misurati 10 file di
quel tipo, per 2.906.238.840 byte e 28 riusi registrati nei file ancora
presenti. L'inventario legge la sola intestazione. Il prefisso reso persistente
è quello prima del primo messaggio utente. Per Qwen 27B
`DS4_KVSTORE_AGENT_SYSTEM_MAX` conserva al massimo dieci voci, con
evizione per uso recente se la quota lo richiede. Una richiesta testuale dopo il riavvio ha riusato dal disco 18 token del
prefisso salvato prima del riavvio. Il contatore di riuso è salito da 29 a 30
e la risposta alla nuova domanda è stata CARDINAL. I frame privati
`.dsk` e `.dsh` hanno una durata legata al worker.

Saved data mostra budget del disco e soglia minima dei token, che il
supervisore salva e passa al prossimo worker mediante `--kv-disk-space-mb`
e `--kv-cache-min-tokens`. I default sono 8.192 MiB e 1 token per Qwen
27B, 8.192 MiB e 512 token per Flash CUDA. Il valore massimo del budget
rispetta `DS4_QWEN_SESSION_CACHE_MAX_MB`. Le impostazioni della cache non
alterano le definizioni degli agenti o i salvataggi del Client.
