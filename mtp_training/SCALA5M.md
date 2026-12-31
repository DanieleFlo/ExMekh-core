# Qwen4 Q8_0 · 5M esempi di routing

[Monitor Jupyter](Scala5M.ipynb) · [Piano MTP120](routing120/plan.json) · [Pipeline](pipeline5m.py) · [Lettore](dati/bulk.py) · [Risultati precedenti](RICERCA.md)

## Stato e percorsi in Ubuntu-24.04

La directory dell'esperimento è `/home/daniele/ds4/.test-tmp/mtp5m-20261213`. Contiene il binario effettivo in `build/ds4`, gli input in `sources/`, le tracce in `dataset-q8/`, i log `pipeline.log` e `collector.log`, il riepilogo `progress.json` mentre le classifiche e i checkpoint MTP120 si trovano in `/mnt/d/ExMekh-MTP5M/risultati120`. `done.json` viene scritto soltanto al termine delle tre fasi. Un errore del coordinatore viene registrato in `error.json`.

Il filesystem Linux è preferito per le scritture. Il VHDX è sul volume C. Prima di ogni blocco, se C o Linux hanno meno di 10 GiB liberi, il collector usa `/mnt/d/ExMekh-MTP5M/overflow` per i nuovi blocchi e li collega alla directory Linux. Non avvia nuove scritture di overflow se il volume D non è montato o ha meno di 12 GiB liberi. La stima è di circa 87 GB decimali per le sole tracce. Il manifest contiene esclusivamente file completati e con checksum. Copiando il dataset seguire gli eventuali link simbolici e ignorare i file pending.

## Fonti e protocollo

Il protocollo segue la miscela di dati di [Tülu 3](https://arxiv.org/abs/2411.15124) con quote locali. [AI2, Tülu 3 SFT](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture/tree/b14afda60f1bbebe55d5d2fa1e4df5042f97f8be/data), revisione b14afda60f1bbebe55d5d2fa1e4df5042f97f8be, Parquet 0 e 3 del train. Licenza della raccolta ODC-BY e condizioni specifiche dei componenti. I file possono contenere conversazioni reali, tenere private le sorgenti. Il manifest salva gli hash SHA-256 e la fonte per sequenza.

| Dominio | Fonti nel mix | Training | Val | Test |
|---|---|---:|---:|---:|
| Dialogo | WildChat, OASST1, No Robots, FLAN | 1.800.000 | 225.000 | 225.000 |
| Codice | Evol CodeAlpaca, PersonaHub Code | 1.400.000 | 175.000 | 175.000 |
| Matematica | NuminaMath TIR, PersonaHub Algebra | 800.000 | 100.000 | 100.000 |

Si usa la prima coppia utente-assistente, privilegiando risposte lunghe per ammortizzare il prefill. Deduplicazione su hash di prompt e risposta con normalizzazione di maiuscole e spazi. Esclusi gli hash dei prompt dei 140k. Il gruppo di split deriva dal prompt. Le finestre sovrapposte di una stessa sequenza non attraversano partizioni. La raccolta si arresta a 5.000.000 origini utilizzabili. Un'origine è un istante etichettato, non una conversazione indipendente.

Il trunk Q8 riceve in modalità causale la risposta pubblica tokenizzata. I 40 layer vengono registrati durante il prefill a blocchi. Ogni origine usa il vero token successivo come genitore e poi i token proposti dal modello per i passi ricorsivi 2, 3 e 4. La cache speculativa successiva viene sovrascritta dalle posizioni confermate. Gli ultimi 40 token servono solo per etichettare le origini precedenti. Nessuna verifica dei rami scartati. I 140k precedenti hanno distribuzione e quantizzazione differenti, quindi i confronti fra i due corpus non isolano un effetto della scala.

File DS4BULK1 little-endian. Dopo gli 8 byte iniziali ogni sequenza contiene il conteggio R in uint32, token int32 [R], ID uint8 e pesi FP16 [R,40,8], proposte int32 [N,4] e hidden FP16 [N,4,2048], con N=max(R−40,0). I passi mancanti dopo EOS sono marcati −1 e azzerati. g1 è il primo dei quattro vettori. La coda garantisce 40 orizzonti validi. MTP120 usa routes[t+h] per h da 1 a 120 finché t+h < R. Lo storico include t e fino a 200 posizioni precedenti. I campi history=128 e horizon=40 del manifest risalgono al protocollo iniziale. Il controllo automatico verifica lunghezze, valori finiti, step validi, unicità degli esperti e checksum.

## Esecuzione automatica

Il coordinatore completa la raccolta Q8 e, sotto lo stesso lock, esegue il [protocollo ufficiale MTP120](ROUTING120.md). Il comando interno grid esegue la fase 1 e la ricerca Optuna su Q8. Il comando full esegue la fase 3 e il test dopo la selezione. Il [notebook operativo](Routing120.ipynb) mostra i risultati e consente la ripresa. La griglia storica Q6 rimane disponibile per riproducibilità tramite le funzioni Python di scala5m.py. I risultati MTP120 sono su D in ExMekh-MTP5M/risultati120. Il segnale GPU resta riservato al completamento definitivo.

## Riproduzione e verifiche

Checkout codex/qwen4-mtp-expert-prediction a partire da cc187445ca41633856b738a7edcffa19e5c5a99d. Build CUDA SM86 isolata, senza modifica ai kernel. SHA-256 binario ea5866f65f6f7fce1b915b904592510b22f85a4080a455fb75d9ea4db6c26bef. GGUF Q8_0 shard 1 6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04 e shard 2 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e.

Benchmark Q8 su due risposte sintetiche ripetute da 800 origini, profilo stable, chunk 1024. Trunk 11,665 s, MTP 9,079 s, totale 20,754 s, seconda sequenza 6,803 s. Raccolta reale con chunk 1536 e cap di 1024 origini per sequenza. Primo blocco 4.809 origini, 70,31 origini/s inclusi avvio e verifica. Il secondo blocco aggiunge 29.067 origini. Media cumulata di 79,22 origini/s su 33.876 origini verificate. La precedente raccolta Q6 con generazione e verifica completa produceva circa 7 origini/s. È un confronto operativo fra protocolli diversi.

Il primo blocco reale ha 4.804 cicli da quattro passi, 3 da tre passi e 2 da due. I conteggi dello storico sono identici al riferimento NumPy per tutte le 4.809 origini. Eseguiti 11 test CPU inclusa una miniatura end-to-end con le tre reti. Il training GPU Q8 su 5M resta da misurare dopo l'acquisizione.

```bash
# Dalla radice del worktree, per una nuova build
make -j6 ds4 CUDA_ARCH=sm_86
cd mtp_training
source /home/daniele/ds4/.test-tmp/mtp-training-20261213/.venv/bin/activate
CUDA_VISIBLE_DEVICES=-1 python -m unittest discover -s test -v
jupyter lab Scala5M.ipynb
# Solo in caso di interruzione, con il binario originale in build/ds4
python -u pipeline5m.py >> /home/daniele/ds4/.test-tmp/mtp5m-20261213/pipeline.log 2>&1
```

Per ricreare gli input a partire dai Parquet fissati usare `/home/daniele/ds4/.test-tmp/qwen4-mep-20261208/collector-venv/bin/python dati/prepara5m.py` con PyArrow 26.0.1. Le sorgenti normalizzate sono già presenti. Il lock impedisce due coordinatori simultanei. Un arresto di Windows o WSL interrompe la sessione, senza cancellare i blocchi completati.
