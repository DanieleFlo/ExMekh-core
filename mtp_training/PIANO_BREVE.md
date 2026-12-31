> **15 dicembre, sera** · La [chiusura della fase 2](PAUSA_FASE2.md) sostituisce la selezione, la scadenza e i comandi di avvio qui sotto. La fase 3 richiede una ripresa manuale.

# MTP120 · protocollo operativo dal 15 dicembre 2026

Questo emendamento sostituisce le parti della ricerca estesa ancora da eseguire. Il piano originale rimane documentato per la ricostruzione delle scelte. La richiesta è di avviare la fase 3 il 16 dicembre o al massimo il 17. Il limite operativo della fase 2 è fissato al 16 dicembre alle 20.00 in Italia, al termine dell'epoca in corso.

## Stato al taglio

La fase 1 si è conclusa con 690 epoche. Della ricerca A sono conservate sei prove Seq2Seq-L, quattro complete e due fermate dal pruning, in totale 92 epoche. La prova 06 aveva inizializzato la prima epoca senza completarla e resta esclusa. Le 782 epoche e i 74 riferimenti ai checkpoint erano registrati prima dell'avvio della ricerca ridotta. Il file `breve.json` conserva hash e decisioni. I risultati precedenti sono esplorativi. La selezione del riferimento è avvenuta dopo avere osservato i risultati di Seq2Seq-L.

## Nuovo confronto

Si prende la prima taglia per architettura nella classifica a 60 epoche, fino a tre famiglie distinte. Seq2Seq-L, SSD-L e SSD-Attention-L accedono alla fase 3. La fase 2 sceglie i loro iperparametri. Si mantiene il campione della ricerca A con 800.170 origini di training, 100.374 di validazione e pannello fisso di 4.096 posizioni. Le prove sono di 20 epoche con scheduler cosine, dropout 0,1, weight decay 0,01, clipping 1, blocco 8 per le reti ricorsive e pesi router disabilitati.

| Variante | LR di picco | Batch effettivo |
|---|---:|---:|
| A-base | 0,0001 | 1.024 |
| B-lr | 0,00003 | 1.024 |
| B-batch | 0,0001 | 2.048 |

Alla prima passata con seed 35 si riusa la prova 00 di Seq2Seq-L, identica ad A-base. Restano otto esecuzioni. Si confrontano le due varianti B entro ciascuna architettura. Si ripetono A e la migliore B con seed 137, per altre sei esecuzioni. Per ciascuna rete prevale la maggiore media dei massimi del composito sui seed comuni. A prevale a parità. La ricerca residua ha un massimo di 14 esecuzioni e 280 epoche.

Se il tempo non basta, si considerano solo le prove complete. Se manca una conferma si usa il seed 35 per tutte le famiglie. Se per una rete manca perfino il confronto A/B sul primo seed, si adottano i riferimenti A completati e per i mancanti gli iperparametri della fase 1. Il file `comparison/budget.json` documenta il caso effettivo. Il confronto B è influenzato dalla preselezione e dal riuso del primo seed. I dati non consentono conclusioni generali sull'ottimo di ciascuna famiglia.

La fase 3 avvia da zero una rete alla volta sui 4 milioni di origini di training con 500 mila di validazione e 500 mila di test. Restano 200 epoche per rete, senza early stopping, con migliore checkpoint scelto sul pannello e graduatoria congelata sulla validazione completa prima del test. La scadenza riguarda l'avvio della fase 3.

## Ripresa

Dal worktree attivo, nella cartella mtp_training, l'ingresso è ora `pipeline_breve.py`. Il notebook Routing120 permette di riprendere la stessa sequenza. Non rilanciare la vecchia ricerca estesa. Il lock del coordinatore impedisce avvii sovrapposti. La ripresa mantiene la scadenza assoluta, ricontrolla i 197 shard e recupera le epoche intere.

```bash
cd /mnt/c/Users/danie/.codex/worktrees/qwen4-mtp-expert-prediction/ds4/mtp_training
/home/daniele/ds4/.test-tmp/mtp-training-20261213/.venv/bin/python -u pipeline_breve.py >> /home/daniele/ds4/.test-tmp/mtp5m-20261213/pipeline.log 2>&1
```

Per l'archivio usare il registratore aggiornato in `breve/registro_breve.py` con `--watch` dalla radice dell'archivio, dopo una chiusura di WSL. I file precedenti restano disponibili per verificare la prima fotografia.

