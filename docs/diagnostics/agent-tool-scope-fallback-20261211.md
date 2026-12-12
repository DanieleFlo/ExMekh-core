# Jolly per una tool call fuori scope

L'Agent registra `search_tool_name` in ogni scope. DS4 riconosce in privato
i nomi del registry nell'intestazione di una tool call. Se il nome è fuori
scope, il server scarta quella diramazione e chiude la risposta con il jolly.
La query è il nome tentato. ExMekh legge il grafo dell'HDS e delle skill e
restituisce le chiamate necessarie per raggiungere il tool. Per esempio, da
`/deep-thinking`, la ricerca di `edit-file` indica `exit_agent` seguito da
`file-processing`. La call sostitutiva passa attraverso lo schema e lo scope
ordinari. [Contratto API](../agentic/agent-api.md#sostituzione-di-un-tentativo-fuori-scope)

## Base e decisione

- DS4 `bcc89ea60f706f808069655d545bce045753374d`.
  `ds4_server.c:agentic_filter_token,generate_job_inner` separa la decisione
  sul nome dalla pubblicazione SSE. `ds4.c:qwen4_graph_state_copy_set` copia
  GDN, storia convoluzionale e PLE. `ds4_qwen4_kv.cuh:kv_truncate_cache`
  tronca le pagine e il prefetch della coda conservando il prefisso. Il
  checkpoint del jolly è legato alla sessione e alla sua sequenza di ID.
  In assenza del checkpoint compatto, il recupero sincronizza il prefisso
  salvato. [Sorgente del server](../../ds4_server.c) · [Precedenti Qwen4](../performance/qwen4-35b/checkpoint-cuda-20261210.md)
- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
  `modeling_qwen4_moe.py:Qwen4MoeTextGatedDeltaNet`, aggiorna la ricorrenza
  in base a ciascun token. Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`,
  `engine/src/core/verify.cpp`, distingue stato GDN, PLE e righe dell'indice
  nei percorsi di commit. Il rollback ricorrente di llama.cpp in
  `src/llama-memory-recurrent.cpp:seq_rm` dipende dagli snapshot
  dell'ultimo microbatch. In DS4 l'intestazione può attraversare più passi
  di decode e richiede una frontiera propria. Il caso T07 del report locale
  ha osservato differenze tra decode seriale e verifica a più righe. Le
  richieste con jolly attivo usano decode seriale per evitare che MTP o il
  prefill dei token obbligati attraversino l'intestazione privata.
  [Transformers](https://github.com/huggingface/transformers/blob/a190db5d34ade1d6c52fbd6dbfa975f5e461b67e/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) · [Strata](https://github.com/Niko1221/Strata/blob/3f72fa282604d2405e00a73c928c5076bc0c0df0/engine/src/core/verify.cpp) · [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-memory-recurrent.cpp)
- SDK ExMekh Lib `36f462d4b954e3f376549a50f8f5c80f150e74f0` con le
  patch Agent precedenti e `exmekh-lib-tool-scope-fallback.patch`.
  Il sorgente SDK di lavoro era a `e909615258e9cb4d19b179070660a91e0023f40d`
  con modifiche locali. Il wheel è stato ricostruito dal sorgente fissato.
  Rispetto al wheel iniziale sono cambiati i sei moduli previsti e `RECORD`.
  [Procedura wheel](../../agent/vendor-patches/README.md)

## Verifica

| Verifica | Esito |
|---|---|
| `make ds4_server_test test-server-interactive` e `./ds4_server_test` | Pass. Il caso nuovo prova ogni separazione dell'intestazione, il mantenimento della call ammessa precedente e la query esatta nel jolly. |
| SDK con il nuovo wheel | 182 pass in `test_node.py` e `test_cache_regressions.py`. Il caso nuovo trova una capability in una skill mai aperta usando un percorso con slash duplicati e finale. |
| Agent con il nuovo wheel | 97 pass in `test_agent_runner.py`, `test_exmekh_tool_contracts.py`, `test_tool_event_consistency.py` e `test_provider_context.py`. |
| `uv lock --check --offline` | Pass, 175 pacchetti risolti. |
| `make test-memory-policy-contracts test-qwen4-reclaim-plan test-qwen-image-cache-budget` | Pass. Il budget immagine usa il prefisso multimediale locale `performance-results/native-suite-t13-t14-20261021/dependencies/installed`. |
| `make test-memory-policy-matrix` | 6 pass, 1 failure preesistente. Il profilo `start-ds4-server.sh(qwen4-35b)` restituisce `None` per il valore di cache tiered atteso `1`. I due file letti dall'asserzione corrispondono a HEAD. |
| CUDA | Compilati `ds4-server`, `ds4-server-suite` e `tests/test_server_resident_frontier`. Pass `ds4-server-suite --help`. |

La prima prova era stata rinviata con il server Qwen4 Q8 in uso. La
verifica successiva sulla RTX 3090 ha confermato il ripristino bit per bit
di tutti i 248.320 logit e la conservazione di KV e logit quando termina
un nome incompleto. Il gate indipendente Qwen4 Q8_0 ha verificato
tokenizzazione, decodifica greedy, parità fra modalità di storage e prefill
sparso contro la fixture congelata. Le prove non costituiscono un
benchmark di latenza del jolly. Le impronte sotto appartengono alla prima
build.

~~~text
703dd4c3eceac05311e071e81f7d33091e4ff30d28f1b7817dd2daadcd9050ee  ds4-server
38bbfbb53bf37266c5247d85183310822a195982637e6f4ea064d028c1cadcec  ds4-server-suite
6679cddca9329c60f6e330bb9b3639d8326f98552d70cd398943f19a1f070a6c  tests/test_server_resident_frontier
5a63178f4992b464a9518dc788a73a41ebf4989f11060a1241a5a63c2ca84e24  agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl
~~~

Rimosso lo scratch dedicato da 19 MiB con il sorgente temporaneo e
l'installazione di verifica del wheel. Conservati il wheel di distribuzione,
la relativa patch e i dati di test della repo.

## Revisione e sincronizzazione

Nel sorgente SDK, `AgenticScope` calcola le capability ammesse e
`CapabilitySearch` usa la sua API pubblica per cercare percorsi. Il tool
`search_tool_name` passa dal compositore standard, rispetta la selezione del
profilo e restituisce XML. Le ricerche di capability e output condividono
`SkillPathFilter`. Il grafo dell'Agent usa le stesse funzioni SDK per leggere
e rendere uno scope.

La sincronizzazione ha ricostruito la wheel dagli overlay documentati in
[agent/vendor-patches/README.md](../../agent/vendor-patches/README.md). L'Agent
usa il budget di compattazione dinamico esposto dalla wheel. Il controllo
della richiesta sceglie la stima disponibile in base alla presenza del contesto.

- Sorgente SDK, `pytest -q -n 6 --dist=loadgroup -m 'not live'`.
  3.809 test passati nel checkout di sviluppo e 3.798 nel contenuto esatto
  del commit ExMekh `85c33a7677e4ed213dad15ea67a2f8dd24bae214`.
- Sorgente della wheel, test di nodo, Deep Thinking, esempi e cache.
  191 test passati.
- Agent dalla wheel installata, `uv run --frozen --offline --no-sync pytest -q -n 8 -m 'not live'`.
  1.620 test passati, compreso Playwright, con copertura dei rami al 100%.
- `make -j 4 CUDA_ARCH=sm_86 ds4 ds4_server_test tests/test_server_resident_frontier test-server-interactive`
  e `./ds4_server_test`. Entrambe le suite CPU passate.
- `tests/test_server_resident_frontier gguf/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf`
  e `python3 tests/test_qwen4_35b_live.py --sparse --model <stesso GGUF>`.
  Passati su CUDA. Il prefill a freddo ha valutato 180 token per un prompt di
  180 token. La frontiera di sistema a 150 token misurava 68,59 MiB.
- `make test-memory-policy-contracts test-memory-policy-matrix test-qwen4-reclaim-plan test-qwen-image-cache-budget`.
  Tutti passati dopo l'aggiornamento del parser del profilo.
- `cd agent && uv lock --check --offline && uv sync --frozen --offline --reinstall-package exmekh-lib`.
  Ambiente installato e lock coerenti. SHA-256
  `8ea33a6990e6ef661066a83f2601c9d72ab7684e0da9b3e14fd866cea7e22621`.

~~~text
e71cb344d9a35963e70249970110bc595c97bd27c3a0ad1f09359836767e0976  ds4
5a6e7ead0e816c5b9e1ae8be6cb3eed5891b68fdabe9acaffb12cd255f7cf807  ds4_server_test
55df745323956f43d179aadd7b8025960ab9c271e41b67f10022594fad75d428  tests/test_server_resident_frontier
~~~

## Schema Responses strict · 12 dicembre 2026

La chat «Test skill con tool non disponibile» mostra due chiamate effettive a
`calculate` nello scope `/deep-thinking`. Lo scope includeva `search_tool_name`
e `generate-image` era disponibile alla radice. Il racconto finale del modello
attribuiva le chiamate a un reindirizzamento. La chat salvata contiene le
chiamate pubblicate e il server in uso non registrava una traccia del decode.

Sul checkout `293021eb` il mapper Responses dell'SDK installato dichiarava
`required: ["query", "skill_path"]`. `skill_path` aveva `anyOf` stringa o
`null`. La validazione implicita del jolly passava soltanto `query`, quindi
lasciava attiva la maschera ordinaria. Il server ora verifica e serializza
`null` per gli altri argomenti obbligatori che accettano quel valore.
`xcalloc()` gestisce l'allocazione inizializzata dei membri passati al
validatore JSON.

- `make -j5 ds4_server_test test-server-interactive ds4-server ds4-server-suite`
  con gli stessi prefissi CUDA, cuDNN e media locali, seguito da
  `./ds4_server_test`. Compilazione incrementale e test passati. Il test CPU
  usa lo schema strict e verifica il valore JSON di `skill_path` dopo il parsing.
- RTX 3090, `ds4-server --cuda --ctx 2048 --prefill-chunk 256 --no-mtp --trace`
  su Qwen4-35B Q8_0. Due richieste Responses con lo schema prodotto dall'SDK
  e `generate-image` fuori scope hanno ottenuto HTTP 200. La prima usa il
  jolly esplicito senza streaming. La seconda usa il jolly automatico in SSE.
  Entrambe restituiscono una sola call `search_tool_name` con
  `{"query":"generate-image","skill_path":null}`. Lo stream apre un solo item
  di funzione e il trace registra due sostituzioni. Il worker isolato è stato
  chiuso dopo la prova.

~~~text
68b7f1666b99c8b1b520aa5db24b3ad687280f2fdb3c2988975047e54e68b492  ds4-server
689af74b33fb520c70468f90a3315797ae3285564f3f238fd7b4db270f8fca74  ds4-server-suite
06b2490ff5eb7f6a01559fa800be2c51d6182a2ea3ae863241b3f1111983b16d  ds4_server_test
~~~
