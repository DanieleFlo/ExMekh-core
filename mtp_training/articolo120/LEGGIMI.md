# MTP120 · archivio di ricerca

Archivio privato del progetto ExMekh Core. La domanda sperimentale è quanto lo storico del routing e le rappresentazioni MTP4 di Qwen4-35B-A3B Q8_0 aiutino a prevedere gli esperti dei successivi 1–120 passi. L'unità temporale è la posizione di token. Il modello linguistico e MTP restano congelati.

## Percorso di lettura

1. [Sintesi aggiornata](registro/SINTESI.md) e [metodi e decisioni](METODI.md).
2. [Promozioni](registro/promozioni.csv), [prove](registro/prove.csv), [epoche](registro/epoche.csv), [costi](registro/costi.csv) e [dizionario](DIZIONARIO.md).
3. [Grafici, JSON e CSV originali](registro/risultati120) e [registro dei checkpoint](registro/checkpoint.csv). La graduatoria di A da sola è provvisoria. La scelta congiunta sarà in `registro/risultati120/comparison/selected.json`.
4. [Codice versione aggiornata](base/codice/mtp_training), [codice iniziale](base/protocollo_A.zip), [notebook](base/codice/mtp_training/Routing120.ipynb), [verifiche](base/verifiche) e [continuità dopo la pausa](continuita.json).
5. [Manifest della raccolta](base/dati/manifest.json), [inventario delle tracce](base/dati/tracce.csv), [assegnazione agli split](registro/split.csv) e [posizioni del pannello](registro/pannello.csv).
6. [Fotografie ZIP](fotografie) per citare una versione fissa. Il primo ZIP include anche la parte già osservata di A. Gli altri vengono creati quando sono disponibili la selezione A, la selezione congiunta, la decisione sulla validazione e la verifica finale. La data è quella di acquisizione. La pipeline può avere già iniziato la fase successiva. Le fotografie contengono tabelle, log, grafici, hash e codice di archiviazione. I checkpoint e il materiale di base sono separati.

## Conservazione e riservatezza

La cartella `base` conserva la provenienza del lavoro. Include nove file di input privati, log locali, l'estrattore, le verifiche di preparazione, le dipendenze rilevate il 15 dicembre e i dati dei piloti tenuti separati. Conservare la cartella intera per uso interno. Prima di pubblicare, controllare le licenze delle singole sorgenti e rimuovere testi, identificatori, percorsi locali e binari dai materiali da distribuire. Nessun caricamento esterno è previsto.

I 197 file di tracce e i pesi Qwen restano nelle sedi di origine. Gli hash registrati provengono dal manifest e dal controllo della pipeline. L'archivio ha controllato la dimensione delle tracce, gli hash dei nove input, dei due Parquet, del profilo e del binario. Non è stato rifatto il calcolo degli hash dei tensori o dei pesi Qwen. La copia su D protegge dalle sovrascritture accidentali durante la ricerca. Un guasto di D può coinvolgere sia l'archivio sia parte delle tracce.

## Aggiornamento e verifica

Il processo indipendente in WSL osserva i risultati circa ogni minuto, senza usare CUDA. Registra le epoche concluse e le interruzioni. Verifica e conserva i pesi best e last alla prima fotografia, alle soglie di archivio, alla conclusione di ogni prova e quando rileva una pausa. Per una prova in corso il checkpoint più recente è nella radice di training. I pesi delle singole epoche intermedie già sovrascritte dalla pipeline non sono recuperabili. La riapertura di una fotografia non avvia il training.

La lettura parte da `/mnt/d/ExMekh-MTP5M/risultati120`. Il processo termina dopo il segnale finale del coordinatore o quando trova un file `STOP` in questa cartella. Dopo lo spegnimento del PC il registratore va riavviato insieme al coordinatore. Alla prima scansione recupera le epoche già presenti e verifica che lo storico precedente coincida. Non modifica il coordinatore, gli hash dei sorgenti di training o la politica di rilascio GPU. Errori e nuovi salvataggi sono in `registro.log`. Un lock impedisce due scrittori contemporanei.

Dalla radice di questo archivio in Ubuntu-24.04, con il registratore fermo, questi comandi rispettivamente verificano il materiale, acquisiscono una fotografia dei file correnti e seguono il training. L'ultima modalità va eseguita una sola volta per sessione.

```bash
PY=/home/daniele/ds4/.test-tmp/mtp-training-20261213/.venv/bin/python
"$PY" -B strumenti/registro.py --verify
"$PY" -B strumenti/registro.py --once
"$PY" -B -u strumenti/registro.py --watch >> registro.log 2>&1
```

Per verificare le copie fisse anche mentre il registratore è attivo si possono usare `(cd base && sha256sum -c SHA256SUMS)` e `(cd fotografie && sha256sum -c *.sha256)`. Per i pesi usare i percorsi relativi alla radice dell'archivio riportati in `pesi.sha256` dentro ogni ZIP. Gli hash rilevano discrepanze locali e non costituiscono una firma esterna.

