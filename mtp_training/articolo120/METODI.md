# Metodi e registro delle decisioni · 15 dicembre 2026

## Dati e unità statistiche

La raccolta usa il modello Q8_0 con input pubblici già scritti, in modalità teacher forcing. Il manifest identifica due Parquet di [Tülu 3 SFT](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture/tree/b14afda60f1bbebe55d5d2fa1e4df5042f97f8be/data). La selezione privilegia risposte lunghe. Il manifest storico per l'esclusione dei prompt già utilizzati si trova in `base/dati/deduplicazione`. L'hash del manifest Q8 è `4bdadceb1ae4dab024ed92bb3f0e85bd2e25f61fc01dcacdf992845c1870777c`.

| Split | Risposte | Origini totali | Origini con +120 disponibile |
|---|---:|---:|---:|
| Training | 6.922 | 4.000.000 | 3.446.348 |
| Validazione | 893 | 500.000 | 428.579 |
| Test | 866 | 500.000 | 430.720 |

Le origini della stessa risposta sono correlate. La raccolta conserva una coda di 40 passi. Gli orizzonti più lunghi usano le continuazioni osservate entro la stessa risposta. L'analisi finale deve distinguere tra popolazioni a copertura variabile e confronto sulle sole origini comuni. L'audit dei quasi duplicati ha segnalato due risposte di validazione e otto di test per similarità del prompt. Restano 211 prompt non valutabili da quel controllo. I risultati con esclusione dei casi segnalati costituiscono un'analisi di sensibilità.

## Obiettivo e metriche

Si prevede il routing degli esperti per strato. Le etichette sono gli otto esperti effettivamente scelti. Il numero di esperti recuperati fra i primi K diviso per otto definisce Recall@K. Il composito di selezione pesa in modo uniforme 18 combinazioni di K in {8, 16, 32} e fasce +1–4, +5–19, +20–30, +31–40, +41–80, +81–120. Recall@64 e @90 sono descrittivi. Il riferimento primario è il doppio decadimento con emivite 4 e 64 e profilo calcolato sul solo training. LFU128 è il controllo aggiuntivo. Le [prove di selezione del riferimento](base/codice/mtp_training/CLASSICO120.md) sono distinte dalla valutazione finale.

Le curve per epoca usano un pannello fisso di 4.096 posizioni di validazione per fase. Il curriculum di training campiona quattro orizzonti per origine con limiti progressivi 8, 32, 64 e 120 e una componente a pieno orizzonte. Loss di training e loss di validazione differiscono anche per campionamento e dropout. La selezione usa il massimo composito, con preferenza per la prima epoca a parità di valore.

## Cronologia e decisioni

- Il protocollo iniziale è conservato in `base/protocollo_A.zip`. La fase 1 ha allenato 30 configurazioni fino a 10 epoche, 15 fino a 20 e 6 fino a 60 con prosecuzione dello stato. Il campione effettivo comprende 161.492 origini di training, 22.149 di validazione e 22.298 di test riservato. Sono state registrate 690 epoche complessive e 32.599,92 secondi per epoca cumulati. Il 14 dicembre il lavoro era in pausa dopo 625 epoche. Tutti i 625 record e le identità delle 30 prove coincidono con l'archivio precedente.
- A usa 800.170 origini di training, 100.374 di validazione e 101.196 di test riservato. Per ciascuna delle sei configurazioni sono previste otto prove Optuna da massimo 20 epoche. Il pruning mediano può iniziare a sei epoche dopo tre prove di riferimento. Le conferme usano batch 1.024.
- Il 15 dicembre, dopo aver esaminato la loss della prima prova A, è stata aggiunta B. La motivazione è valutare learning rate inferiori e batch maggiori. Si tratta di una modifica durante la raccolta dei risultati. Le due ricerche usano gli stessi esempi e pannelli. B prevede 12 prove fino a 40 epoche. Le prime quattro incrociano 0,0003 e 0,00003 con 1.024 e 2.048 senza pruning. Dalla quinta il pruning è ammesso a partire dall'epoca 16. Il [piano B](base/codice/mtp_training/routing120/search_b.json) registra tutti i valori. Il cast del booleano di Optuna evita un errore JSON riprodotto su CPU. Gli eventuali errori effettivi della pipeline sono nei log separati.
- Per ogni architettura e taglia si sceglie la maggiore media dei migliori compositi sui seed 35 e 137. In caso di parità resta A. Si promuove una sola taglia per architettura e si selezionano tre famiglie. La fase finale riparte da zero con il batch confermato per 200 epoche, senza arresto anticipato. La scelta fra i tre checkpoint avviene sulla validazione completa prima del test.
- Il confronto primario previsto è la differenza sul test tra la rete selezionata e il doppio decadimento. Si usa il bootstrap appaiato per risposta. Sono descrittivi gli altri confronti e i risultati per dominio, distanza, input e costo. I file finali vengono verificati dal programma `routing120/evidence.py`.

## Limiti da mantenere nell'articolo

A e B differiscono per budget di ricerca e calendario. Il confronto troncato a 20 epoche non isola l'effetto del learning rate. I quattro controlli di B usano un solo seed. Le conferme comprendono il seed usato per la ricerca. La ripetizione sullo stesso pannello può favorire le configurazioni selezionate. Gli intervalli per risposta riguardano checkpoint fissi, mentre la variabilità tra training indipendenti in fase finale resta da misurare. Il miglioramento di Recall offline non quantifica il guadagno di token al secondo o le latenze del motore in generazione libera.

Per i dettagli operativi sono conservati il [protocollo](base/codice/mtp_training/ROUTING120.md), le [note metodologiche](base/codice/mtp_training/METODO120.md) e la [verifica del 15 dicembre](base/verifiche/dual120-20261215/VERIFICA.md). La base Git è `cc187445ca41633856b738a7edcffa19e5c5a99d`. Il worktree conteneva modifiche locali. Il codice effettivo è fissato dal contenuto e dagli hash, oltre alla revisione Git.

