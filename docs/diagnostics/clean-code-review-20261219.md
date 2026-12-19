# Revisione Clean Code di Agent, libreria e strumenti

Periodo 17–19 dicembre 2026. Base ds4
`74aba45f825c6c4dd46b22d9cad64be0966e27df`, ultima revisione
[del 12 dicembre](clean-code-review-20261212.md). La libreria ExMekh
usa il branch `codex/harness-readable-text`, base
`85c33a7677e4ed213dad15ea67a2f8dd24bae214`. Il suo precedente
riesame del 18 ottobre precede 20 commit. I commit della revisione sono
`a9dc9bf` e `7c780c30ef3e53b07322c7fc15ca6e0239da0af5`.

## Ambito e interventi

Il controllo strutturale ha analizzato 295 moduli della libreria, 149
dell'applicazione, 59 file Python nell'area valutazioni (incluse alcune
fixture) e 140 script Python degli strumenti di supporto e GGUF. Sono stati
esaminati responsabilità, accessi a membri privati, duplicazioni e metodi
con molte diramazioni. Gli accessi privati rilevati nella produzione
Agent/ExMekh sono principalmente copie e metodi della stessa classe.
Negli strumenti numerici i riferimenti a implementazioni interne degli
oracoli sono parte del confronto diagnostico delle rappresentazioni.

- Un renderer comune produce anteprime coerenti nelle uscite dalle
  skill e nella compattazione. I preview della ricerca indicano il taglio
  della coda. Qwen conserva l'intervallo originale dei token omessi.
- Tool possiede ora l'API di modifica documentale dei propri argomenti.
  Il valutatore la usa senza ricostruire il callable o sostituire
  una sottoclasse con un'istanza generica.
- Il risultato esportato conserva il nome e l'ID della chiamata.
  La ricostruzione dell'app è verificata con due risultati dello stesso
  tool consegnati in ordine inverso.
- Il valutatore distingue il rifiuto di una capability dall'errore
  infrastrutturale e collega gli errori XML alla chiamata effettiva.
  L'analisi delle transizioni usa le capacità annunciate dalla sessione
  e conta una sola volta le uscite non valide alla radice.
- Le istruzioni e le descrizioni della revisione precedente, compreso
  il glossario degli header, sono incluse nel pacchetto aggiornato.

Le aree con maggiore complessità restano il runner, il controller chat,
la rappresentazione del grafo e alcune procedure di packaging e
benchmark. Il costo di un'ulteriore scomposizione va valutato sulla
singola responsabilità e sui relativi contratti. Il riesame non
certifica ogni funzione C/CUDA/Metal e non modifica il lavoro in corso
su kernel, profili e GroundControl.

## Wheel in uso

La wheel fornita all'app differiva già dal checkout ExMekh per
compattazione, ripristino delle skill, immagini, conteggio del contesto,
metadata e alcune API. L'app usa in particolare il budget factory,
la classificazione e il modello delle immagini presenti nella wheel.
Il checkout usa la compattazione a punteggio. Il semplice rebuild
integrale del checkout perderebbe contratti richiesti dall'app.

Il pacchetto è stato ricostruito dal contenuto della wheel precedente,
sostituendo le implementazioni comuni e adattando i soli metodi
divergenti interessati. Le due build hanno modificato rispettivamente
9 e 2 file, senza aggiungere o eliminare voci della libreria.

- Wheel precedente: `a278878f01e0d532eacd5ae07a06510edff25ffabe2d1371a27f463e07b24025`.
- Wheel finale: `767eabe2d708be1901e85149f76b33288bb42eb75d88ac6b69eb2db46e5e4953`.
- Correspondono esattamente tutti i 301 file della wheel all'ambiente
  installato. Il lockfile è coerente.

La divergenza dei due runtime resta un problema di manutenzione.
Per convergere serve una migrazione delle due strategie di
compattazione, ripristino e immagini con le rispettive suite.
Le correzioni comuni di questa revisione sono applicate a entrambe.

## Verifiche finali

| Verifica | Esito |
| --- | --- |
| ExMekh, suite offline | 3.819 passati, 78 live esclusi |
| ExMekh, valutatore | 209 passati |
| App, suite offline con 8 worker | 1.636 passati |
| App, verifica mirata su wheel finale | 165 passati |
| Ruff, libreria, valutatore e app | Pass |
| Pyright, libreria | 0 errori, 0 avvisi |
| Core gestito, perf harness, bundle e testo di prodotto | 133 passati |
| Contratti CPU memoria, matrice, reclaim, budget immagini | Pass |
| Lockfile offline e 301 file installati | Pass |

Comandi principali (WSL, dalla rispettiva radice):

```sh
cd exmekh_lib
.venv/bin/ruff check src tests evaluations
.venv/bin/pyright
.venv/bin/pytest -o addopts= -q -m "not live"
.venv/bin/pytest -o addopts= -q tests/evaluations

cd ../agent
.venv/bin/ruff check src tests
.venv/bin/pytest -o addopts= -n 8 --dist=loadfile -q -m "not live"
uv lock --check --offline

cd ..
make test-memory-policy-contracts test-memory-policy-matrix test-qwen4-reclaim-plan test-qwen-image-cache-budget
python3 -m unittest tests.test_perf_harness tests.test_suite_bundle tests.test_managed_core tests.test_product_text_configuration
```

Con il tokenizer Qwen nella wheel finale, un corpo di prova da oltre
600 token e un limite di 70 caratteri ha prodotto un'anteprima con
`[tokens 5-597 omitted]` e lunghezza entro budget.
Gli audit strutturali e le procedure di build sono conservati in
`.test-tmp/clean-code-review-20261217`. Le copie di test e build
disponibili solo durante l'esperimento vengono ripulite.
`NOT_VERIFIED_ON_HARDWARE` per i percorsi accelerati. Le prove sul
modello live e le misure di prestazione restano fuori da queste
verifiche offline.
