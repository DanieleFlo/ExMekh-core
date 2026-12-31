# Laboratorio di predizione MoE · Qwen4 MTP4

**Esperimento attuale · Qwen4 Q8_0, 5M origini, 120 turni** · [Metodo e riproducibilità](METODO120.md) · [Protocollo](ROUTING120.md) · [Notebook operativo](Routing120.ipynb) · [Raccolta](SCALA5M.md) · [Monitor in lettura](Scala5M.ipynb)

Il codice attivo è in [routing120](routing120). Il notebook si apre in lettura. I documenti e i comandi seguenti riguardano il laboratorio storico a 40 turni.

## Archivio dei primi esperimenti

**Ricerca 140k** · [52 prove e 10 finaliste](RICERCA.md) · [Notebook Ricerca](Ricerca.ipynb)

Apri [Laboratorio.ipynb](Laboratorio.ipynb) per vedere le curve già calcolate, cambiare i prototipi, gestire le due fasi e ispezionare un esempio reale. Il notebook parte in lettura. Usa un nuovo nome per ogni ricerca. Nessun server, tokenizer o modello Qwen è richiesto per allenare il predittore.

## Avvio

In WSL, dalla cartella `mtp_training` del worktree, l'ambiente locale di questo esperimento è già pronto. Riusa la build PyTorch installata in `~/ds4/agent/.venv` attraverso un file .pth locale.

```bash
source /home/daniele/ds4/.test-tmp/mtp-training-20261213/.venv/bin/activate
jupyter lab Laboratorio.ipynb
```

Per una macchina nuova usa Python 3.11 o successivo e installa PyTorch adatto alla macchina. Mantieni i due lettori in `../tools` inclusi nel pacchetto portatile. Imposta MTP_DATA sulla directory con manifest.json e le coppie .mep / .mtp4. I dati originali restano in WSL.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MTP_DATA=/home/daniele/ds4/.test-tmp/qwen4-mep-20261208/dataset-mtp4
jupyter lab Laboratorio.ipynb
```

Nella prima cella scegli `NOME`, `FASE`, `DEVICE` e `DATASET`. In `cfg["candidates"]` puoi variare separatamente larghezza, rango, dropout, LR, aggregazione, storia e uso degli hidden. `pilot` e `full` condividono nome e configurazione. `both` esegue entrambe. Il notebook avvia il training in un processo separato. Puoi eseguire le stesse operazioni da terminale.

```bash
python esegui.py pilot --name prova02 --device cuda
python esegui.py full --name prova02 --device cuda
python diagnostica.py --name prova02 --device cuda
python -m unittest discover -s test -v
```

La diagnostica è facoltativa e va eseguita una sola volta per nome. La CLI supporta anche CPU. Tutte le tracce vengono verificate e caricate una volta per processo, compreso il pilota. Servono circa 4 GB di RAM per i tensori residenti, più le attivazioni. Per CUDA il dataset viene spostato sul dispositivo. In caso di memoria insufficiente riduci i batch o usa CPU. Il notebook in lettura usa solo il checkpoint e una sequenza per l'esempio.

## Cartelle

| Percorso | Funzione |
|---|---|
| `config/base.json` | Spazio di ricerca e parametri comuni |
| `dati/` | Hash, join dei due file, partizioni, conteggi causali, esempio |
| `modelli/mtp.py` | MLP residua comune, posizione del draft e aggregazione |
| `modelli/storia.py` | Embedding appreso per coppia layer-esperto e decoder con pesi condivisi |
| `modelli/rete.py` | Fusione, condizionamento per orizzonte e softmax |
| `allenamento.py`, `esegui.py` | Ottimizzazione, selezione, ripristino e valutazione |
| `classico.py`, `diagnostica.py` | Confronto col metodo classico, contributo degli input e intervalli |
| `risultati/<nome>/` | Configurazione, ID degli split, curve JSON, checkpoint e metriche |
| `grafici/<nome>/` | PNG generati dal notebook con `grafici/report.py` |
| `test/` | Causalità, split, masking, gradienti, pareggi, early stopping |

## Esperimento q6_01 · 13 dicembre 2026

Branch `codex/qwen4-mtp-expert-prediction`, base `cc187445`. Il dataset è Qwen4-35B-A3B **UD-Q6_K_XL**. Le misure non sono trasferibili automaticamente a Q8_0. 118 coppie, 905 sequenze, 892 con almeno un'origine valida, 140.437 origini. Hash SHA-256 del manifest `ef5489d2c4389caf9002824f0b419e4c6aafc030e00005deddb892c0ea543fa3`. Tutti i checksum e gli allineamenti sono stati verificati. Il manifest conserva provenienza, revisioni e licenze di UltraChat, Code Contests e GSM8K.

| Fase | Training | Validation | Test |
|---|---:|---:|---:|
| Ricerca | 8.576 | 1.027 | 1.238 |
| Completa | 114.004 | 12.639 | 13.794 |

Il pilota campiona circa il 10% delle sequenze di training per dominio e le ripartisce circa 80/10/10. Le partizioni finali seguono il manifest per gruppo. Le finestre sovrapposte restano nella stessa partizione. Il test pilota può rientrare nel training completo. La validation e il test finali restano esclusi dal pilota.

```mermaid
flowchart LR
  G["4 × 2048 hidden MTP"] --> M["MLP condivisa e posizione"]
  M --> P["Media o gate mascherato"]
  R["Rotte confermate fino a t"] --> F["Conteggi ultimi 128 token"]
  F --> E["Somma degli embedding per layer"]
  E --> Q["Stato per layer + embedding orizzonte"]
  P --> Q
  Q --> D["Decoder con embedding condivisi"]
  F --> B["Bias log(1 + conteggio)"]
  B --> S["Softmax su 256 esperti"]
  D --> S
  S --> K["Top K per layer e orizzonte"]
```

La rete usa i draft prima della verifica. g1 propone t+2 perché il genitore t+1 è già noto. Per +1 si predice il routing di quel genitore. Le etichette sono sempre gli otto ID osservati sul percorso confermato a t+h. Mai in input le decisioni di accettazione o le rotte future. I 60 cicli incompleti sono mascherati. L'aggregazione storica conserva la frequenza e perde l'ordine interno alla finestra. Il decoder confronta una query con i 256 embedding del layer. La softmax normalizza i punteggi per ogni coppia orizzonte-layer. La cross entropy usa probabilità 1/8 sugli esperti effettivi. La softmax non stima otto probabilità indipendenti di inclusione.

L'allenamento campiona un orizzonte casuale per decina per origine. La validation usa un pannello fisso di quattro orizzonti per origine, distribuiti sui 40 token. Il punteggio è la media fra Recall@8 a +20…30 e Recall@8 a +1…40. Il test misura ogni orizzonte su tutte le origini. Stesso seed 35, AdamW, decadimento 0,01, clipping 1, batch 256, test 64, autocast BF16 sulla 3090, massimo 100 epoche e stop dopo 5 senza miglioramento. I checkpoint contengono i pesi migliori per l'inferenza, senza stato dell'ottimizzatore.

Il pilota ha confrontato media e gate con due combinazioni di dimensioni e iperparametri. È una ricerca limitata a quattro candidati e un seed. Vince gate32 con 1.062.057 parametri, larghezza 192, rango 32, dropout 0,10, learning rate 0,003. Il training completo riparte da zero, si ferma all'epoca 9 e ripristina la 4. SHA-256 di `risultati/q6_01/full/gate32/best.pt` pari a `dac7666a882f256500a98515102cd2570a4cd9385def2c106586266745b0f895`.

## Confronto offline

| Metodo | Recall@8 +1…4 | Recall@8 +20…30 | Recall@8 +1…40 | Recall@16 +20…30 |
|---|---:|---:|---:|---:|
| gate32 | 38,40% | 35,01% | 35,70% | 49,87% |
| Classico | 36,27% | 32,99% | 33,55% | 46,83% |
| Sola frequenza | 35,98% | 32,88% | 33,42% | 46,63% |

Il classico riproduce il criterio frequenza recente e ultimo uso di `ds4_qwen4_cuda.cuh` (righe 1748–1750 e 2095–2136). Conta fino a 128 token per layer, preferisce gli usi più recenti e scioglie i pareggi residui per ID perché mancano gli indici degli slot. Si parte a freddo a ogni sequenza. Non vengono simulati prefill, profilo persistente, disponibilità degli slot, ammissione stable o trasferimenti. La sola frequenza usa i pareggi nativi di torch.topk. Il bootstrap appaiato con 5.000 ricampionamenti delle 85 sequenze finali riguarda **solo** il confronto con la sola frequenza, +2,13 punti a +20…30 con intervallo al 95% da +1,68 a +2,56.

Le prove successive sul pilota hanno dato 28,03% con solo MTP, 33,10% con MTP e frequenze, 33,16% con la rete completa e 33,19% con la sola storia. La storia conta molto. Non emerge un contributo netto degli hidden rispetto alla sola storia. Sono controlli successivi alla selezione e non hanno modificato il vincitore. La variante con soli dati storici azzera gli hidden mantenendo lo stesso ramo per il controllo sperimentale.

Latenza mediana di forward e top-8 a batch 1 su RTX 3090, 200 intervalli CUDA dopo 30 avvii di riscaldamento, 0,87 ms per 4 orizzonti e 0,84 ms per 40. I tempi includono il lancio delle operazioni PyTorch con input già su GPU. Differenze così piccole non dimostrano un vantaggio di velocità. Nessuna misura end-to-end di throughput.

Comandi usati nella cartella del laboratorio con Python 3.13 e PyTorch 2.14.1+cu130. Il confronto classico è stato aggiunto dopo il training e ora viene eseguito automaticamente.

```bash
python -u esegui.py both --name q6_01 --device cuda
python -u diagnostica.py --name q6_01 --device cuda
python classico.py --name q6_01
python -m unittest discover -s test -v
jupyter nbconvert --to notebook --execute --inplace Laboratorio.ipynb
```

## Motivazioni e fonti

- [ProMoE](https://arxiv.org/abs/2410.22134) usa rappresentazioni intermedie per anticipare le attivazioni. La sua applicabilità a 40 token di distanza va misurata.
- [TiDE](https://arxiv.org/abs/2304.08424) motiva il confronto con un encoder-decoder MLP per previsioni a più orizzonti.
- [Press e Wolf](https://arxiv.org/abs/1608.05859) studiano la condivisione degli embedding in ingresso e uscita nei modelli linguistici. Qui la stessa idea viene applicata agli ID degli esperti.
- [Kaggle OTTO](https://www.kaggle.com/c/otto-recommender-system) valuta il ranking a partire dallo storico di sessione con Recall@20. Per il routing misuriamo Recall@8 e @16 in funzione del budget di candidati.
