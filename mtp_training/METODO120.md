> **Aggiornamento del 15 dicembre** · La ricerca in corso e la ripresa seguono il [piano breve](PIANO_BREVE.md) con ingresso `pipeline_breve.py`. Le sezioni originali su Optuna e i vecchi comandi sono conservati per riferimento storico.

# Predire il routing degli esperti di Qwen4 a 1–120 posizioni

Protocollo tecnico fissato prima del training MTP120 sul corpus da 5M. Le scelte sono informate da esperimenti precedenti, anche sulla validazione di una parte di questo corpus. Questo documento non costituisce una preregistrazione esterna. [Piano e iperparametri](routing120/plan.json) · [Operazioni](ROUTING120.md) · [Fonti](SCALA5M.md) · [Confronto tra classici](CLASSICO120.md) · [Notebook](Routing120.ipynb).

## Domanda e confronto primario

A parità di budget K per strato, quanto aumenta la frazione degli otto esperti effettivamente richiesti recuperata dalla rete selezionata, rispetto al doppio decadimento 4/64? L'unità di osservazione è una posizione nella risposta. L'unità di ricampionamento è l'intera risposta. Il confronto primario è la differenza di punteggio composito sul test, in punti percentuali, nell'ordine fissato dalla validazione.

Qwen4-35B-A3B Q8_0 e MTP restano congelati. I testi pubblici sono forniti al modello in teacher forcing. Si predicono esclusivamente insiemi di esperti. La misurazione standard avviene dopo che il genitore del primo passo MTP è disponibile. Il primo hidden del ciclo t include già x[t+1]. La sonda prima del genitore rimuove il ciclo corrente. Nessun routing successivo a t deve entrare negli input.

## Dati e minacce alla validità

La [preparazione](dati/prepara5m.py) usa i Parquet 0 e 3 di [Tülu 3 SFT](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture/tree/b14afda60f1bbebe55d5d2fa1e4df5042f97f8be/data). Si prende la prima coppia utente-assistente e si escludono prompt già presenti nel manifest storico. La riproduzione esatta a partire dai Parquet richiede quel manifest. L'estrattore privilegia prompt fino a 1.050 byte e risposte da 1.650 byte, con un tetto di 1.024 origini per risposta e 40 posizioni di coda. La selezione favorisce risposte lunghe. I tre domini sono etichette derivate dalle sorgenti, non annotazioni indipendenti.

La partizione è determinata da SHA-256 del prompt normalizzato con prefisso 35. Quote esatte sulle origini 80/10/10 per training, validazione e test, con proporzioni chat/codice/matematica 45/35/20 in ciascuna partizione. Le finestre sovrapposte restano nella stessa partizione. Sui sottoinsiemi da circa 200k e 1M i conteggi sono approssimati perché si conservano le risposte intere. La fase 1 può avere poche decine di risposte di validazione. Il numero di origini non è il numero di osservazioni indipendenti.

L'[audit](routing120/audit.py) ricontrolla provenienza, hash normalizzati, assegnazione e sovrapposizioni lessicali prima del training. Per il test usa soltanto dati delle sorgenti e metadati fino al congelamento della classifica. Il confronto senza quasi duplicati è un'analisi di sensibilità. Non copre tutte le parafrasi o le possibili coincidenze dopo la tokenizzazione. Conservare separatamente dati privati e tabelle aggregabili. Verificare i termini delle singole sorgenti prima di qualsiasi condivisione.

## Stimatore e addestramento

Per risposta con N origini e N+40 righe, all'orizzonte h sono valide max(0, N − max(0, h − 40)) origini. Il denominatore complessivo per h è la somma di tali conteggi moltiplicata per 40 strati e 8 esperti. La valutazione completa verifica questi numeri anche per singola risposta. Le risposte più lunghe pesano proporzionalmente al numero di origini valide. La curva sulle sole origini complete fino a +120 rende visibile il cambiamento della popolazione con h.

La loss è la media del logaritmo naturale negativo delle probabilità assegnate agli otto esperti reali, con target uniforme. L'uscita softmax descrive massa relativa per strato. La Recall@K misura la quota degli otto esperti recuperati. A punteggio esattamente uguale prevale l'ID più basso. Si applica lo stesso ordinamento stabile alla rete e al doppio decadimento. Questo dettaglio può cambiare alcuni pareggi rispetto alle curve storiche prodotte con [torch.topk](https://docs.pytorch.org/docs/stable/generated/torch.topk.html).

Il [campionatore](routing120/sampling.py) assegna gli stessi quattro orizzonti distinti a ogni origine per fase, seed ed epoca, a parità di ordine dei dati e dispositivo. Per ogni gruppo di 256 origini il limite segue i quarti del calendario 8/32/64/120 con probabilità 0,25 di usare comunque 120. Il limite viene troncato alla disponibilità reale e si campiona una distanza in ciascun quarto intero. I generatori degli orizzonti sono separati da dropout e mascheramenti. Le maschere di training possono differire tra reti. I costi computazionali non sono pareggiati. I decoder ricorsivi a blocchi corti possono richiedere più tempo. I conteggi dei 120 orizzonti in ogni epoca sono in `metrics.json`.

La selezione usa la media di 18 valori, con K in {8,16,32} e fasce 1–4, 5–19, 20–30, 31–40, 41–80, 81–120. Ogni fascia è una media uniforme degli orizzonti che la compongono. La media 1–120 nelle tabelle dà invece uguale peso ai singoli orizzonti. Le soglie 10, 64, 90 e 120 sono descrittive. Il [protocollo](ROUTING120.md) specifica promozioni, pruning, seed, batch, checkpoint e spareggi. La selezione su validazione ripetuta può sovrastimare le prestazioni. La fase 2 conferma con due seed, la fase 3 usa una sola inizializzazione per finalista.

## Controlli e incertezza

- La prova fattoriale sul pannello di validazione mantiene fissi i pesi e confronta quattro condizioni. Si vedono entrambi gli ingressi, solo lo storico degli esperti, solo MTP oppure nessuno dei due. Il profilo di training è sempre disponibile. Il classico usa lo stesso storico visibile. Queste prove misurano sensibilità al mascheramento. Non dimostrano quale risultato darebbe riaddestrare ogni variante. I grafici sono in `final/grafici/val/prova-ingressi*.png`.
- Si usa un bootstrap appaiato di 2.000 campioni di risposte con reinserimento. Gli intervalli al 95% sono condizionati ai checkpoint. L'intervallo che comprende zero lascia incerto il vantaggio. Le analisi per dominio, strato, soglia e distanza e il confronto con la seconda rete sono esplorativi, senza correzione per confronti multipli.
- Prima di una conclusione sul deployment occorrono nuove tracce di generazione libera, confronto a budget di memoria costante e misure dei trasferimenti, token/s e latenza end-to-end. Prima di attribuire il risultato a una famiglia architetturale occorrono più training finali indipendenti. La latenza offline non comprende il modello Qwen, l'I/O dei pesi o la gestione della cache.

## Come verificare

| Componente | Evidenza prodotta nella radice dei risultati |
|---|---|
| [Protocollo](routing120/study.py) | `experiment.json`, `plan.json`, `environment.json` con versioni, Git HEAD, hash dei sorgenti e ambiente hardware |
| [Campioni](routing120/data.py) | `design.json` con indici di shard, risposta, lunghezza e posizioni di validazione per fase. `audit.json` con sovrapposizioni e copertura |
| [Selezione](routing120/run.py) | `screen/round-*.json`, `search/selected.json`, `final/ranking.json` e hash dei checkpoint |
| [Inferenza statistica](routing120/decision.py) | `final/decision.json` prima del test, `final/test-report.json` dopo il test |
| [Verifica indipendente](routing120/evidence.py) | `evidence/results.md` e `evidence/results.csv` in ordine di validazione |

La radice locale è `/mnt/d/ExMekh-MTP5M/risultati120`. Il percorso è specifico della macchina di raccolta. Per controllare le tabelle su un altro computer bastano Python 3.11+, il modulo evidence, le due tabelle e, sotto final, ranking.json, decision.json, test-report.json e i file val.json e test.json delle tre reti. Conservare le sottocartelle relative. I pesi e i testi non servono. La verifica ricostruisce il composito dalle curve, controlla il delta principale, gli hash e la corrispondenza delle tabelle. Non rigenera le predizioni originali né il bootstrap. Gli hash rilevano discrepanze rispetto ai file registrati, senza fungere da firma esterna.

```bash
# Da mtp_training, dopo il completamento
python -m routing120.evidence /mnt/d/ExMekh-MTP5M/risultati120

# Suite funzionale senza GPU
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=3 python -m unittest discover -s test -v
```

Per replicare l'allenamento occorrono il dataset originale, le sorgenti JSONL verificate, l'ambiente registrato e il codice associato agli hash. Una ripresa usa la stessa radice dei risultati. Le riduzioni CUDA e le diverse versioni hardware/software possono introdurre differenze. La ripresa esatta è verificata su CPU a thread singolo. Prima di pubblicare conservare una revisione immutabile del worktree, le dipendenze e il costo effettivo di calcolo delle prove complete e interrotte.

## Riferimenti metodologici

Il protocollo segue la [checklist NeurIPS](https://neurips.cc/public/guides/PaperChecklist) per la tracciabilità delle scelte e dei limiti. Per la separazione fra selezione e stima finale si veda [Cawley e Talbot](https://jmlr.org/papers/v11/cawley10a.html). Per la contaminazione testuale si veda [Lee et al.](https://arxiv.org/abs/2107.06499), per il ricampionamento di dati correlati il [R Journal](https://journal.r-project.org/articles/RJ-2023-015/).

## Emendamento alla fase 2 del 15 dicembre 2026

Durante la prima prova di A, dopo aver esaminato la loss, è stata aggiunta una seconda ricerca B per valutare learning rate inferiori e batch maggiori. Si mantengono i risultati A e lo stesso pannello di validazione. Il [protocollo](ROUTING120.md) fissa la scelta sui due seed prima di B. Il test rimane riservato fino alla decisione sulla validazione finale.

B ha più prove e più epoche. Una vittoria di B può dipendere anche da questo vantaggio. La colonna `best_mean_within_limit` tronca entrambe le storie a 20 epoche, ma il calendario e la selezione degli iperparametri di B restano a 40. Per studiare isolatamente LR e batch si confrontano le quattro prove iniziali di B, tutte da 40 epoche e con seed 35. I due seed delle conferme comprendono il seed usato per la ricerca. La media è un criterio di selezione e non costituisce una stima indipendente della generalizzazione.
