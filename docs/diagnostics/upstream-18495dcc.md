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
