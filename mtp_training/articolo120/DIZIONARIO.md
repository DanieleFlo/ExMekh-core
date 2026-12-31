# Dizionario dei dati

CSV in UTF-8 con intestazioni, separatore virgola e punto decimale. Le percentuali nelle tabelle Markdown corrispondono a frazioni in CSV. `run` è il percorso relativo dentro `registro/risultati120`. La chiave di una misurazione è la coppia `run, epoch`. I nomi di prova sono riutilizzati fra configurazioni.

| File in registro | Unità e uso |
|---|---|
| epoche.csv | Una riga per epoca completata. Include anche lo storico di prove interrotte. |
| prove.csv | Una riga per esecuzione fisica, all'epoca del migliore composito osservato. Le conferme che riusano un training precedente non raddoppiano il costo. |
| promozioni.csv | Una riga per configurazione e soglia, ordinata alla soglia effettiva. |
| orizzonti.csv | Numero di target campionati in training per epoca e distanza da h1 a h120. La somma è quattro volte il numero delle origini di training. |
| split.csv | Una riga per sequenza e fase. Gli indici shard e index rinviano al manifest. A e B usano entrambe search. |
| pannello.csv | Posizioni di validazione estratte per ogni fase, identificate da shard, index e position. |
| costi.csv | Tempi di training e validazione per epoca, sommati per fase. Non comprende l'intero tempo di raccolta, le attese, l'esportazione e le valutazioni estese. |
| checkpoint.csv | File best e last effettivamente archiviati, epoca, percorso, byte e SHA-256. Più fotografie possono conservare epoche diverse della stessa prova. |
| controlli_B.csv | Disponibile quando una configurazione ha concluso i quattro controlli. Massimi entro 20 e 40 epoche con differenza rispetto a B-trial-00 in punti percentuali. |
| risultati120/comparison/comparison.csv | Confronto delle conferme A/B sui due seed dopo B, con criterio di selezione e confronto troncato. |
| risultati120/evidence/results.csv | Confronti sulla validazione completa e sul test dopo il congelamento della scelta. |

## Colonne principali

- `stage` usa screen per la fase 1, search per A, search_b per B e final per la fase 3. `arch`, `size`, `shape` e `parameters` descrivono l'architettura. Il codice in `routing120/models.py` definisce le dimensioni per modello.
- `epochs_schedule` indica la durata del calendario previsto. In fase 1 è 60 anche per le prove fermate a 10 o 20 epoche. `completed` conta le epoche osservate, `epoch` in prove.csv indica l'epoca selezionata. `state` distingue complete, partial e pruned.
- `batch` è il batch effettivo, `micro` il microbatch. `lr_max` è il picco configurato e `lr` il valore dello scheduler registrato a fine epoca. `wd` è il weight decay, `clip` la soglia del gradiente, `weighted` l'uso dei pesi del router e `block` il blocco per le architetture ricorsive.
- `loss`, `loss_val` e `classic_loss_val` sono entropie incrociate in nat. `min_val_epoch` è l'epoca di minima loss di validazione osservata. Il composito governa la scelta del checkpoint.
- I prefissi net, classic e lfu128 distinguono rete, doppio decadimento e LFU128. `R32` indica Recall@32 media, `R32_20_30` la media nella fascia +20…30. Le soglie registrate per epoca sono 8, 16, 32, 64 e 90. `delta_pp` è 100 volte la differenza di composito fra rete e classico.
- `epoch_sha256` copre i metadati della prova e la riga JSON originale serializzati per chiavi ordinate. Un cambiamento retroattivo blocca l'aggiornamento delle tabelle. Gli hash delle copie e dei pesi sono separati.

