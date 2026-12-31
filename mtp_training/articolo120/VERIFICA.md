# Verifica di conservazione · 15 dicembre 2026

Il registro lavora su copie separate. Ramo `codex/qwen4-mtp-expert-prediction`, revisione `cc187445ca41633856b738a7edcffa19e5c5a99d` con modifiche locali. Il manifest delle tracce Q8 ha SHA-256 `4bdadceb1ae4dab024ed92bb3f0e85bd2e25f61fc01dcacdf992845c1870777c`. La base verificata contiene 397 file per 617.316.264 byte, con SHA-256 di `base/SHA256SUMS` pari a `ee716eb0f8b6ccf8f42bc4bfded7b978d367d2da756c8904e7365f9c2422f20b`. Gli hash degli strumenti sono in `verifiche/install.log`.

Il 15 dicembre alle 10.20.36 UTC la prima fotografia conteneva 700 epoche, 31 esecuzioni, 143 PNG e 62 riferimenti a checkpoint verificati. Il file `fotografie/01_fase_1_e_avvio_A.zip` ha 275 voci, 26.088.958 byte e SHA-256 `845363e985a6d24b6a3b7190d9b6dd64d9a4d524061278138c4d3f22cdeb022f`. I 62 file PyTorch sono separati in `pesi`. I record del 14 dicembre sono stati confrontati voce per voce. Tutte le 625 epoche delle 30 configurazioni coincidono con la nuova copia, insieme a design, audit e metadati. Non sono stati ricalcolati i tensori del modello su GPU.

La ricostruzione delle graduatorie della fase 1 ha verificato 30, 15 e 6 prove alle rispettive soglie e 690 epoche complessive. Il primo classificato su quel pannello è seq2seq-L all'epoca 30, con composito 0,4973643629167817 contro 0,4697669942101164 del classico. La prima fotografia include le prime dieci epoche della prova 00 di A. Il registratore in background ha già acquisito la successiva, portando il totale a 701 alle 10.21.34 UTC. Questi sono dati intermedi di validazione.

## Comandi di controllo

L'ambiente Python è quello indicato in `base/ambiente/python.txt`, con CUDA disattivata per il registratore. Le prime operazioni sono state eseguite nella cartella di lavoro `/home/daniele/ds4/.test-tmp/articolo120-20261215`. Gli strumenti installati, formattati con Ruff, sono conservati con gli hash. I comandi di acquisizione sono specifici di questa macchina.

```bash
PY=/home/daniele/ds4/.test-tmp/mtp-training-20261213/.venv/bin/python
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
cd /home/daniele/ds4/.test-tmp/articolo120-20261215
$PY provenienza.py
$PY pesi.py
$PY continuita.py
cd /mnt/d/ExMekh-MTP5M/archivio120/articolo-20261215
$PY strumenti/registro.py --once
$PY strumenti/registro.py --verify
$PY -m ruff check --no-cache strumenti
PYTHONPATH="$PWD/strumenti" $PY verifiche/checks.py
```

Per eseguire il controllo di regressione `verifiche/checks.py` impostare `PYTHONPATH` alla sottocartella assoluta `strumenti` dell'archivio. Il controllo ha verificato l'unicità delle chiavi delle 700 epoche, la corrispondenza dei file interni al primo ZIP, i 62 riferimenti ai pesi e il rifiuto di un punteggio alterato su una copia in memoria. La verifica completa ha riletto gli hash della base, del registro, dei pesi e della fotografia. Nessun file temporaneo di peso rimasto. Sono stati mantenuti circa 3,7 GiB complessivi di materiale di studio su D. Le tracce Q8 e i pesi del modello restano nelle cartelle di origine. L'archivio precedente resta separato.

L'aggiornamento periodico in WSL è un processo autonomo e non modifica il codice di training. Dopo la chiusura di WSL occorre riavviarlo. I grafici e le curve vengono copiati dalla pipeline. Gli hash da soli non verificano la correttezza scientifica delle predizioni. Verifiche ancora aperte alla data del rapporto sono la selezione congiunta, la fase finale, l'analisi sul test e le misure di generazione libera.

