# Chiusura della fase 2 · 15 dicembre 2026

Questa decisione sostituisce la scadenza del piano breve e l'avvio automatico della fase 3. Il training rimane fermo fino a un nuovo avvio esplicito. È possibile spegnere il PC dopo la comparsa di **FASE_2_SALVATA.md** nella radice di questo archivio.

## Razionale e limiti

Nelle due prove di riferimento SSD il massimo del composito si è verificato all'epoca 14. Nel riferimento Seq2Seq-L il massimo entro 15 epoche è circa 51,763% contro 51,785% entro 20. Si è quindi scelto, dopo aver esaminato la validazione, di limitare il confronto a 15 epoche. Se l'ultima prova risultasse più lenta del previsto si selezionerebbe l'ultima epoca intera comune alla scadenza di sicurezza delle 22.32. La decisione è adattiva. Questo esperimento non consente di concludere che le reti convergano sempre in 15 epoche.

Si mantengono le tre famiglie già scelte. Il confronto usa il seed 35, LR 0,0001 e 0,00003, batch 1.024 e la porzione comune del calendario cosine originariamente impostato su 20 epoche. Si escludono le ulteriori prove a batch 2.048 e la conferma sul seed 137. Le vecchie misure restano in archivio. Per ogni famiglia si sceglie il maggiore dei due massimi di validazione nella finestra comune, con parità attribuita al riferimento. I risultati sono esplorativi. La selezione è stata influenzata dalle prove precedenti su Seq2Seq-L. La migliore epoca nella finestra comune può differire dall'epoca del checkpoint conservato su tutta la curva. La fase 3 riparte da zero usando gli iperparametri scelti.

## Cosa viene conservato

- `registro/risultati120/comparison/comparison.csv` è il confronto effettivo per la selezione. Contiene le epoche osservate e quelle usate, la loss, la loss di validazione e le Recall per rete, classico e LFU128.
- `registro/risultati120/comparison/grafici` contiene le curve sulla finestra comune. Le tabelle generali in `registro` mantengono tutte le epoche disponibili. La dicitura incompleta rispetto al calendario originale segnala il taglio della prova finale.
- `registro/risultati120/comparison/selected.json` contiene le tre scelte. `budget.json` contiene le prove incluse, gli hash delle metriche e il numero di epoche confrontate.
- `fotografie/03_confronto_AB.zip` raccoglie tabelle e figure. I file dei pesi sono in `pesi`, separati dallo ZIP. Gli hash vengono controllati prima della conferma di spegnimento.
- `sera/verificato.json` è il verbale della pausa. `sera/chiusura.log` riporta l'avanzamento. La fase 3 resta esclusa dalla procedura di chiusura. Non si segnala il rilascio definitivo della GPU a metà dello studio.

## Ripresa manuale

Il notebook Routing120 nel worktree usa il nuovo ingresso quando si seleziona la modalità riprendi. L'ingresso verifica la selezione e gli hash, riavvia l'archivio e demanda al coordinatore il controllo dei dati e la fase 3. La modalità di sola verifica non avvia il training. Prima della conclusione della procedura di salvataggio, la ripresa è bloccata.

```bash
cd /mnt/c/Users/danie/.codex/worktrees/qwen4-mtp-expert-prediction/ds4/mtp_training
PY=/home/daniele/ds4/.test-tmp/mtp-training-20261213/.venv/bin/python
"$PY" -B riprendi_fase3.py --check
"$PY" -B -u riprendi_fase3.py --start >> /home/daniele/ds4/.test-tmp/mtp5m-20261213/pipeline.log 2>&1
```

Per ciascuna rete sono previste 200 epoche, 4 milioni di origini di training, 500 mila di validazione e 500 mila di test. Il test si apre dopo il congelamento della graduatoria finale. Il marker di spegnimento della fase 2 viene spostato nello storico quando si riavvia il training.

