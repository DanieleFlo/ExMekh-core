# Fase 3 · Pausa condivisa a 50 epoche

Il 16 dicembre 2026 la soglia operativa è stata fissata a 50 epoche complete per ciascuna delle tre reti. Seq2Seq-L ha 45 epoche salvate all'attivazione, con l'epoca 46 in corso. Seguono SSD-L e SSD con attenzione L. La configurazione conserva 200 epoche per il calcolo del learning rate e la compatibilità dei checkpoint. La sola soglia di arresto è 50. Il dashboard del primo processo può ancora mostrare 200 come obiettivo.

## Esecuzione e ripresa

La coda in WSL è indipendente dalla chat. Il file `/home/daniele/ds4/.test-tmp/mtp5m-20261213/coda50.json` distingue attesa, passaggio di processo, addestramento, pausa ed errore. Nella stessa cartella `progress.json` indica la rete, il numero di epoca e il contatore corrente.

Il primo processo era già attivo e privo di un comando di pausa. Il supervisore identifica il trainer e il suo coordinatore e attende la pubblicazione atomica dei checkpoint, delle metriche e del pannello cold start dell'epoca 50. Invia SIGINT solo al trainer identificato, attende il rilascio del lock e conserva la traccia dell'interruzione in `error-transition50-*.json`. Il successore rigenera i grafici a partire dai dati salvati, verifica il checkpoint e passa al modello successivo. Il limite viene passato direttamente alla funzione fit per entrambe le SSD. Non sono previste nuove promozioni o valutazioni sul test.

L'archivio è `D:/ExMekh-MTP5M/archivio120/articolo-20261215/pausa50`. Per ogni rete contiene best.pt, last.pt, loss, risultati dei pannelli, grafici, configurazione e hash. Il file `avanzamento.json` viene aggiornato a ogni rete completata. Il file `verifica.json` viene prodotto dopo i tre salvataggi e i grafici comparativi. Attendere lo stato `paused` prima dello spegnimento per conservare tutto il lavoro. Il segnale definitivo di disponibilità GPU rimane riservato alla fine dell'esperimento.

Se manca corrente prima della pausa, riprendere la coda con `python -B -u pausa50.py --resume` dalla cartella del laboratorio, nello stesso ambiente WSL. Dopo la pausa di tutte e tre le reti, il comando originale `python -B -u riprendi_fase3.py --start` prosegue verso le 200 epoche ripartendo dalla 51ª per ciascuna rete, solo quando richiesto. Le copie a 50 restano nell'archivio.

## Evidenza di avvio

Base Git `cc187445ca41633856b738a7edcffa19e5c5a99d` sul branch `codex/qwen4-mtp-expert-prediction`. Il codice locale aggiunto è identificato da `codice/pausa50.lock.json`, SHA-256 `6a431d562f9dd3462e98adb38e3db4d1ecec8acb9a07c56f9656ae8d96e287aa`. Il protocollo cold start mantiene l'hash del suo lock `2ed626993d727dea0269c36297cd21fcbac4b3133fc7a3889c7bc899cc0ba718`.

Comandi usati per verifica e avvio. I PID appartengono alla sessione del 16 dicembre e non vanno riutilizzati dopo un riavvio.

```bash
cd /mnt/c/Users/danie/.codex/worktrees/qwen4-mtp-expert-prediction/ds4/mtp_training
source /home/daniele/ds4/.test-tmp/mtp-training-20261213/.venv/bin/activate
PYTHONPATH=test:.:../tools CUDA_VISIBLE_DEVICES=-1 python -B -m unittest -v test_pausa50
python -B pausa50.py --check 2512 863
python -B -u pausa50.py --follow 2512 863 >> /home/daniele/ds4/.test-tmp/mtp5m-20261213/coda50.log 2>&1
```

I controlli su CPU con dati sintetici verificano il passaggio simulato al salvataggio, la sequenza delle tre reti, gli hash, la rigenerazione dei grafici, la ripresa e la chiusura del test. A un thread i parametri e lo scheduler dopo la ripresa coincidono esattamente con quelli dell'esecuzione continua. A due thread il primo confronto ha trovato uno scarto assoluto massimo di 9,31 × 10⁻¹⁰ nel primo tensore difforme. Anche tre allenamenti continui indipendenti a due thread producono scarti massimi di 2,38 × 10⁻⁷ e 1,19 × 10⁻⁷ rispetto al primo. Nessun cambiamento ai kernel o alle tolleranze. Questi controlli non attestano determinismo su CUDA.

Verificati sul checkpoint reale dell'epoca 45 la configurazione originale, i dati di ripresa e le 45 misure cold start. Best all'epoca 8 al momento del controllo. La copia temporanea dei pesi di verifica è stata rimossa. Le sole copie permanenti aggiuntive sono previste al raggiungimento del limite per documentare il confronto. I log della prova CPU e dello stato reale si trovano nella cartella codice.

