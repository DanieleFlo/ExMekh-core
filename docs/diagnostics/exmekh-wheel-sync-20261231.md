# Ricostruzione della wheel di ExMekh-Lib dai sorgenti

## Obiettivo e basi

La wheel in `agent/wheels` deve essere riproducibile con `uv build` nella
repository autonoma `exmekh_lib`. Il confronto riguarda tutti i file del
pacchetto. Il repository DS4 ignora la directory del checkout separato.

| Riferimento | Revisione |
| --- | --- |
| DS4 di partenza | `0ec49dd3ce495a67c40f457cfbde4ee20eda3f30` |
| ExMekh-Lib di partenza | `82566d1cc8ed0191326576e43ce043b02a93379f` |
| Importazione esatta | `481bc7a877164a78af1a625835f00ae1b63e8472` |
| Ripristino delle garanzie dell'SDK | `85e9a33508147b95dd2908043910e4cf97d8c64b` |
| Revisione SDK distribuita | `724adbe066714b67b7c6e3efc1067cc0fb38e32d` |

La build del checkout iniziale aveva 300 file sotto `exmekh_lib/`. La
wheel distribuita ne conteneva 301. Differivano 34 file in comune. Tre
file erano presenti soltanto nella wheel e due soltanto nel checkout.
Verificati tutti i 304 hash e le dimensioni in `RECORD`.

Il primo commit importa la classificazione degli output, i riferimenti
multimediali, il salvataggio degli originali, la ricerca nella conversazione,
i dettagli d'uso dei token, i risultati dei tool e le altre differenze.
I test storici sono stati recuperati dalle patch del frontend
`exmekh-lib-agent-overlay-a7c17a2.patch`, `exmekh-lib-immediate-output-args.patch`
e `exmekh-lib-exit-json.patch`. Le 358 voci della build intermedia avevano
gli stessi nomi, ordine e contenuti della wheel di partenza. La compressione
ZIP differiva per 273 voci. Ricomprimendo con `zipfile` come nello script
storico si ottiene anche lo stesso hash dell'archivio.

## Scelte di integrazione

L'importazione diretta ha evidenziato 12 test falliti, compresi i test che
proteggevano lo stato del nodo in caso di ripristino non valido. La vecchia
wheel sostituiva i messaggi e aggiornava la cache prima della validazione
delle skill. Il secondo commit mantiene `SkillRestorePlan`, l'identità delle
chiamate, le regole del checkpoint e la distinzione fra profondità iniziale
e skill attiva. Ripristina la compatibilità con risposte prive di dettagli
sui token. Il contratto dei tool comprende la query opzionale e gli argomenti
completi nella rilettura di un risultato. La risposta immediata li omette.

Nel caso limite di un estratto di zero caratteri, la classificazione ometteva
il messaggio di sistema. Un nuovo test riproduce il rifiuto della richiesta.
Ora anche la richiesta minima ha un messaggio di sistema e viene controllata
rispetto alla capienza. Il vincolo del backend di build ammette uv 0.12
oltre alla serie 0.11 già supportata.

La nuova wheel contiene 302 file del pacchetto, inclusa la validazione delle
skill. Le 305 voci con hash in `RECORD` sono verificate. Tutti i 302 file
installati nell'ambiente del frontend coincidono con i sorgenti. Nessuna
patch da applicare dopo la build.

## Riproduzione

WSL Ubuntu 24.04, Python 3.13.15, uv 0.12.3. Comandi dalla radice di DS4
con checkout dell'SDK alla revisione indicata e dipendenze disponibili in locale.

```bash
(cd exmekh_lib && uv lock --offline --check && uv build --offline)
cmp exmekh_lib/dist/exmekh_lib-0.1.0-py3-none-any.whl agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl
sha256sum exmekh_lib/dist/* agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl
(cd agent && uv sync --offline --locked --reinstall-package exmekh-lib)
```

Ripetuto `uv build --offline` sui soli file estratti con
`git -C exmekh_lib archive 724adbe`. Sia la wheel sia la distribuzione
sorgente coincidono con la build locale. Il confronto della serie dei tre
commit esportata con `git format-patch --stdout --binary` e riapplicata con
`git apply --cached` in un indice temporaneo restituisce lo stesso albero
a ogni commit.

```text
SHA-256
wheel DS4 di partenza    00b1524ddaac3b701c500948a0e52cd4336caa1deaf4e02d7417550b6f9b247b
build SDK prima          c547c64104843cf9348119bdb651e1038ffecf3c99f2228c3ab80ac7e1aaf262
build importazione       4cae6dcf49b4966a473d3f4c119aa5555b6857e629ae7e8aa5a4c5b9a7009583
wheel SDK e agent        284ff53842d2bc899a6b2ee2fc0c737e0e080ff797c4db0dacb78e9aa29b8971
archivio sorgente SDK    9d00b33f16c792150591e4c2502338ccc126b77d602206b734652007e112bc94
serie patch SDK          a98d7c4c63716ffba3db5e29bd23bc32632db905fc8cb3c8a087ee5a6eed5b09
```

## Verifiche

```bash
(cd exmekh_lib && uv run --offline --locked pytest -n 4 -q --cov=exmekh_lib --cov-branch --cov-report=term-missing:skip-covered --tb=short)
(cd exmekh_lib && .venv/bin/ruff check src tests && .venv/bin/pyright)
(cd agent && uv run --offline --locked pytest -n 6 -q --tb=short)
(cd agent && uv run --offline --locked pytest -n 0 -q --tb=short --cov-append tests/test_corrections_e2e.py)
```

- SDK iniziale su archivio pulito, 3820 test superati e 78 esclusi.
  Copertura 99,65%, inferiore alla soglia del progetto.
- SDK finale, 3864 superati e 78 esclusi in 24,90 s. Copertura 100% su
  17287 istruzioni e 4656 rami, senza aggiungere esclusioni.
  Pyright non segnala errori o avvisi. Ruff supera il lint e verifica il
  formato di tutti i 56 file Python modificati o aggiunti rispetto alla base.
  Il controllo esteso segnala ancora sette file preesistenti fuori ambito.
- Frontend, 1730 superati, 59 esclusi e un timeout Playwright in 385,78 s.
  Il test di aggiornamento del pannello dei tool non ha visto
  `total_seconds` entro 5000 ms. Ripetendo il modulo completo in serie
  passano tutti e tre i test in 18,43 s, senza cambi di codice o timeout.
  Complessivamente 1731 casi abilitati superati. Copertura 100% su
  10898 istruzioni e 3536 rami. La causa del timeout in parallelo resta
  indeterminata. Le suite live facoltative non sono state eseguite.

- DS4, `make -j3 test-memory-policy-contracts test-memory-policy-matrix test-qwen4-reclaim-plan test-qwen-image-cache-budget` superato, inclusi
  i sette casi della matrice. Si tratta di verifiche CPU e statiche.
  `NOT_VERIFIED_ON_HARDWARE` per l'esecuzione di modelli multimediali.

Il confronto usa `.test-tmp/exmekh-sync-00b1524d` per checkout temporanei,
log, dati di copertura, indice Git e build intermedie. Dopo il confronto
restano le distribuzioni in `exmekh_lib/dist`, la wheel distribuita, il
lock e la serie di commit esportata. Nessun peso o checkpoint aggiuntivo.
