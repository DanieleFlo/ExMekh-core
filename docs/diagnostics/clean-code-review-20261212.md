# Riesame di Agent, server e Core gestito

Intervallo esaminato `52481dbf..57148557`. Il riesame ha seguito i
contratti tra SDK, bridge Agent, stato delle conversazioni e NiceGUI,
la pubblicazione DSML e SSE, il launcher, le fasi del worker gestito
e le API del ciclo di vita della suite nativa.

- Lo storico del sub-agent e il checkpoint del contesto arrivano nello
  stesso evento. `SubAgentConversation` li registra con un solo
  aggiornamento e delega a `ChatMessage` il proprio snapshot. Inizio e
  fine del turno usano i timestamp emessi dal runner, anche quando
  l'aggiornamento della pagina arriva dopo. L'API di ripristino
  `set_model_context` passa dallo stesso aggiornamento.
- Il client SSE conserva il prefisso limitato della riga, riconosce
  `response.completed` anche in un evento Responses più lungo del
  buffer e attende il delimitatore dell'evento. Un errore o EOF a
  metà stream libera l'indicatore degli argomenti del tool.
- Il server prepara una lista di parametri nell'ordine dello schema
  e la usa sia per validare i nomi fuori scope sia per emettere il
  jolly. Il controllo dei nomi ammessi è condiviso col decoder.
  Il test usa `skill_path` prima di `query` nelle proprietà e
  l'ordine opposto in `required`.
- `StartupEstimate` seleziona i campioni. Ogni campione interpreta
  il proprio record salvato. Un contesto malformato o un offset
  incompatibile con la durata della fase richiesta esclude il
  campione, così la stima può usare le misure valide.

Il controllo ha compreso anche i profili CRLF, i tool del coding agent,
il manifest e la wheel del SDK, l'ammissione delle immagini, il reclaim
e i test dei checkpoint. Il diff applicato riguarda contratti, gestione
dello stato, serializzazione e test. I riferimenti per la latenza del
passaggio tra conversazioni sono nel
[replay delle deleghe](agent-image-and-delegation-20261212.md).

## Verifiche

- `cd agent && .venv/bin/python -m pytest -n 6 -m 'not live' -q`.
  Passano 1.635 test con copertura del 100%, compreso il ripristino
  dello storico con l'API pubblica del sub-agent.
- `make -j5 test test-suite-http ds4-server-suite`, con i prefissi
  media, CUDA e cuDNN di `config/native-suite.env`. Suite completa
  passata, inclusi i contratti di memoria, il modello locale su CUDA,
  il Core gestito e la suite HTTP.
- `python3 -m unittest tests.test_perf_harness tests.test_suite_bundle`.
  Passano 91 test per fixture, benchmark e bundle.
- RTX 3090, Qwen4-35B Q8_0, `--ctx 2048 --prefill-chunk 256 --no-mtp`.
  Due richieste Responses con lo schema strict e ordine invertito
  restituiscono una sola chiamata `search_tool_name` con
  `{"skill_path":null,"query":"generate-image"}`. Verificati jolly
  esplicito senza stream e implicito in SSE. Il trace registra due
  sostituzioni.
- `cd agent && uv lock --check --offline`. Il lock è coerente con
  la wheel SDK `1a661107e462fb3d0d019bfc83e9791b6a4e6be34fc68ad95fd5050570529da5`.

```text
c040c99df6cecd456f1bf2ccd6cc20d71377dd5da976246ac0d19d0150797243  ds4-server
4d44a6f40fa2eacee8e6681daf685a8472f8907d3869b4da8dd07ed227bd5970  ds4_server_test
d482b289d536c0155d8c1e5a52cb72443d9b599b440817e42750a86863de5be7  ds4-server-suite
```
