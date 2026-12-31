# Passaggio alla fase 2 breve

15 dicembre 2026 · Qwen4-35B-A3B Q8_0 · worktree `codex/qwen4-mtp-expert-prediction`, base Git `cc187445ca41633856b738a7edcffa19e5c5a99d`.

## Passaggio e riproducibilità

Dopo la sesta prova della ricerca A il vecchio processo aveva registrato il pruning all'epoca 6. La prova 06 era all'inizio, con zero epoche concluse. Alle 14.37 italiane sono stati fermati il precedente coordinatore e il suo processo grid dopo il controllo di PID, processo padre, comando, cartella e log. I checkpoint e le metriche rimangono in sede. La pausa è registrata in `pause-20261215-breve.json`. Alla modifica il registro conteneva 782 epoche e 74 checkpoint. Il coordinatore ha ricontrollato l'intera raccolta prima della ripresa, con gli stessi 4M/500k/500k e senza modifiche all'estrattore, al router o ai kernel.

Il coordinatore breve ha iniziato la verifica alle 14.38 e la ricerca alle 14.51.25. Il primo caso da calcolare è SSD-L, seed 35, LR 0,0001, batch 1.024. Seq2Seq-L riutilizza la prova 00 esistente. L'identità dei file del nuovo protocollo si trova in `breve120.lock.json`, SHA-256 `2be2c84f790a4e27c12b615535cdf3c932d7f327c33a808663306af68d023f8a`. I collegamenti agli esperimenti genitori e alle prove già presenti sono in `registro/risultati120/breve.json`. Le immagini e i numeri del piano esteso hanno valore storico.

## Controlli

- Simulazioni con i metadati reali in copia temporanea. Sono state verificate le selezioni con due seed, con un seed quando mancano conferme e con fallback a tempo esaurito. La ripetizione ha confermato la stessa scelta senza nuovi training.
- Test ridotto con tensori sintetici e le tre architetture effettive su CPU. Completate 15 esecuzioni brevi e tre finali, verifica della decisione e delle tabelle di test sintetiche. Il test Q8 resta chiuso.
- Prova del registro su una copia con tre storie simulate e controllo della rilettura. Il totale 842 del test locale include 60 epoche fittizie, mai immesse nell'archivio operativo. Le copie e i checkpoint sintetici sono stati rimossi alla chiusura dei test.
- Entrambi i notebook sono stati eseguiti in lettura su CPU, rispettivamente 21 e 15 celle. Il comando di ripresa di Routing120 è ora `pipeline_breve.py`. I dati originali restano archiviati separatamente.

## Stima

Il rapporto osservato per Seq2Seq-L tra il tempo medio della prova 00 e quello della fase 1 è circa 4,66. Applicando il rapporto ai tempi della fase 1 si ottengono 138,37 secondi per epoca per Seq2Seq-L, 316 per SSD-L e 325,43 per SSD-Attention-L. La previsione complessiva è 20,89 ore di calcolo e sale a 26,12 ore se l'esecuzione risulta più lenta del 25%. Lo scenario al 25% è un esempio, non un intervallo statistico. Sono esclusi tempi di preparazione, salvataggi aggiuntivi, grafici e interruzioni. Il limite operativo della fase 2 scatta alle 20 italiane del 16 dicembre al termine dell'epoca corrente. L'effettivo avvio della fase 3 dipende dalla disponibilità della macchina.

## Comandi eseguiti

Cartella di verifica in WSL `/home/daniele/ds4/.test-tmp/breve120-20261215`. Ambiente Python esistente, percorso di importazione del laboratorio e dei relativi test. I comandi di verifica non richiedono il modello Qwen in GPU. Il comando del coordinatore è riportato per riferimento storico e non va lanciato se già attivo.

```bash
PY=/home/daniele/ds4/.test-tmp/mtp-training-20261213/.venv/bin/python
LAB=/mnt/c/Users/danie/.codex/worktrees/qwen4-mtp-expert-prediction/ds4/mtp_training
export PYTHONPATH="$LAB/test:$LAB:$LAB/../tools"
CUDA_VISIBLE_DEVICES=-1 "$PY" check_breve.py
CUDA_VISIBLE_DEVICES=-1 "$PY" e2e.py
CUDA_VISIBLE_DEVICES=-1 "$PY" check_archive.py
"$PY" eta.py
cd "$LAB"
"$PY" -u pipeline_breve.py --attendi
```

Per le riprese ordinarie vedere il piano breve nella cartella superiore. L'archivio scientifico segue autonomamente la ricerca e aggiorna le tabelle complete in `registro`. La data del 16 dicembre riguarda l'ingresso nella fase 3, non la conclusione dei tre training finali.

