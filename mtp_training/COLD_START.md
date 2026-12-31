# Fase 3 · Previsione degli esperti nelle prime posizioni

Avvio del 16 dicembre 2026 in WSL Ubuntu 24.04, RTX 3090. Nel [notebook](Routing120.ipynb) la sezione 3a legge grafici e tabelle senza avviare nuovi allenamenti.

## Disegno

Il modello Qwen4 Q8_0 e MTP restano congelati. Un turno è una posizione della risposta. Dati L turni, il primo bersaglio è il routing del turno L+1. Per ogni posizione osservata sono disponibili gli ID dei router e fino a quattro profondità MTP. Le maschere dei due ingressi coprono gli stessi turni. Il profilo di popolarità globale proviene esclusivamente dal training. Il riferimento classico mix-64-2.0 usa due decadimenti con emivite di 4 e 64 turni e il profilo con peso 16.

| Misura | Origine | Turni espliciti | Quando |
|---|---|---|---|
| Pannello di validazione | L | Da 1 a L, con L tra 5 e 20 | A ogni epoca |
| Inizio della risposta, natural | L | Da 1 a L per ciascun L da 5 a 20 | Checkpoint migliore |
| Obiettivi fissi, matched | 20 | Ultimi 5, 10, 15 o 20, incluso il ventesimo | Checkpoint migliore |

Il pannello assegna una sola lunghezza a ogni risposta di validazione, con 55 o 56 risposte per ciascun valore di L. La permutazione è fissa con seed 35. I confronti sul miglior checkpoint riutilizzano tutte le risposte per ogni lunghezza. In natural cambia anche il punto di previsione. In matched i bersagli sono identici e cambia solo la finestra esplicita. Le rappresentazioni MTP memorizzate possono conservare informazioni sul prompt e sul contesto anteriore alla finestra. Questo esperimento misura il cold start del predittore degli esperti. Non ricalcola Qwen su un contesto troncato.

La ripartizione è per risposta, con 4.000.000 di origini di training, 500.000 di validazione e 500.000 di test. Dai metadati risultano 893 risposte di validazione e 866 di test. Con 20 turni osservati, 890 e 866 rispettivamente hanno tutti i 120 bersagli. Si escludono solo gli orizzonti non disponibili. La colonna `responses` riporta il denominatore per orizzonte in risposte. Per confronti inferenziali l'unità è la risposta, poiché finestre e orizzonti della stessa sequenza sono correlati.

## Interpretazione

Recall@K misura la frazione degli otto esperti effettivi inclusi fra i K proposti per layer. Si misurano K pari a 8, 16, 32, 64 e 90, per 40 layer. Le medie per intervallo pesano allo stesso modo gli orizzonti, ciascuno calcolato sui suoi bersagli validi. Il delta in punti percentuali equivale a 100 × (rete − classico). La loss in nat è la log-verosimiglianza negativa media sugli ID reali validi. Per il classico si normalizzano i punteggi positivi a massa unitaria. I JSON conservano anche i risultati con una sola lista di esperti per finestre di 10, 40 e 120 turni.

Ogni rete parte da pesi nuovi. Transformer encoder-decoder L, Mamba-2 SSD L e Mamba-2 SSD con attenzione L seguono in sequenza il protocollo congelato. Sono previste 200 epoche per rete, senza arresto anticipato, batch effettivo 1.024, AdamW, LR di picco 0,0001, warmup di 5 epoche e decadimento coseno, dropout 0,1, weight decay 0,01, clipping 1 e seed 35.

Le misure aggiuntive sono descrittive. Il checkpoint resta quello con il miglior punteggio sul pannello ordinario di 4.096 origini, media di Recall@8, @16 e @32 nelle sei fasce. La classifica usa la validazione completa. Il test cold start richiede la decisione congelata e il completamento del test principale. La prima epoca con un massimo ex aequo conserva la precedenza.

## Risultati e ripresa

La radice è `/mnt/d/ExMekh-MTP5M/risultati120/final/cold_start`. Il registratore copia i file anche nell'archivio scientifico.

- `protocol.json` e `*-cohort.json` identificano codice, dati e abbinamenti tra risposte e lunghezze.
- Ogni rete ha i propri `epoch-NNN.json`, `epoche.csv`, `epoche.png`, `best-val.json` e `best-test.json`. Le curve rappresentano i pesi di ogni epoca. La legenda riporta anche l'epoca migliore finora sulla validazione ordinaria.
- `{val,test}-{natural,matched}.csv` raccoglie le fasce. I file con suffisso `-orizzonti.csv` riportano le singole distanze. I grafici coprono +1…120, +20…30 e +81…120.
- `complete.json` certifica la fine della diagnostica con gli hash dei sei risultati. Il segnale di disponibilità GPU segue il termine del processo e la verifica della memoria libera.

Per riprendere dopo un'interruzione, usare la cella di controllo del notebook con l'azione `riprendi` oppure il seguente comando nel virtualenv WSL, dalla directory `mtp_training`.

```bash
python -B -u riprendi_fase3.py --start
```

Il coordinatore verifica l'integrità dei dati e dei sorgenti. La ripresa parte dall'ultima epoca salvata e recupera l'eventuale pannello mancante. Il file `best.pt` rimane separato da `last.pt`.

