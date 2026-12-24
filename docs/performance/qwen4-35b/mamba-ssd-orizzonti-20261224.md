# Qwen4-35B Q8_0 · Quanto dura una previsione Mamba-2 SSD-L

24 dicembre 2026 · [Piano di integrazione e qualifica](../../roadmaps/qwen4-35b-mamba-ssd-20261224.md) · **Misura offline su CPU**. Stato della nuova inferenza Qwen su CUDA e dei task live `NOT_VERIFIED_ON_HARDWARE`.

## Decisione sperimentale

Partire da una lista per strato che ordina gli esperti assenti dalla cache. Provare una durata di 120, 192, 256, 384 e 512 token e misurare il tempo di attesa evitato. A +385…512 la lista conserva il 57,683% degli eventi di routing a K=32, contro il 46,159% del classico. Tuttavia, sull'intera finestra +1…512 copre solo il 19,22% degli esperti distinti con cache vuota. Questo rende rischioso trasferire automaticamente tutti i candidati. Sul profilo Q8 un top-32 completo per 40 strati varrebbe 3,984 GiB prima di sottrarre gli hit.

Il segnale aggiuntivo dei quattro passi MTP rispetto a due appare piccolo su questa lista. Nelle quattro fasce oltre 120, gli intervalli del delta rispetto alla stessa rete con MTP mascherato includono lo zero. Conviene misurare la versione che riusa gli stati già prodotti dal drafter, una con ingressi MTP oscurati e una a profondità piena con tutto il costo addebitato. Il confronto non dimostra equivalenza. Il punteggio da solo non determina quale politica velocizzerà Qwen.

## Provenienza e limiti

- Base di pianificazione `main@6f34a9257653c72442738d297c3fe343f7d28501`. Laboratorio locale `codex/qwen4-mtp-expert-prediction@cc187445ca41633856b738a7edcffa19e5c5a99d` più file fuori Git. Chat Codex `01a2551c-11c1-7751-9cd5-8399796e72e3`, ultimo riepilogo delle 50 epoche. L'hash del branch da solo non ricostruisce il laboratorio. Conservare il pacchetto di ricerca prima di qualsiasi porting.
- Archivio `D:/ExMekh-MTP5M/archivio120/articolo-20261215/pausa50`. Verificati configurazione, epoca, hash dei pesi e corrispondenza dei sorgenti usati con `verifica.json`. `final/ssd-L/best.pt` pesa 49.738.105 byte. Nessun aggiornamento dei pesi.
- `DS4BULK1`, raccolta Qwen4-35B-A3B Q8_0 in teacher forcing, chunk 1536. Gli hash dei due shard nel manifest corrispondono al [manifest Q8 locale](../../diagnostics/qwen4-35b-q8-manifest.json). Il profilo di raccolta coincide per hash con il [profilo standard committato](../../../config/qwen4-35b-cuda-standard.env). Il chunk dichiarato dal collector prevale sul valore 2048 del profilo.
- Origini da risposte Tülu 3, revisione `b14afda60f1bbebe55d5d2fa1e4df5042f97f8be`. Quattro milioni di origini di training, 500.000 di validazione, 500.000 di test. Letti solo i 24 shard di validazione, verificando SHA-256 prima della lettura. Il test di ricerca resta chiuso. L'analisi usa la stessa validazione che ha contribuito alla selezione del checkpoint.
- Il corpus registra le risposte e la loro coda di 40 token. Non misura prompt lunghi nuovi, sessioni reali, miss hardware, tempi di trasferimento o velocità di generazione. Selezionare risposte lunghe cambia la popolazione. Verificare su materiale indipendente e su prefissi di richieste reali.

| File o identificatore | SHA-256 |
| --- | --- |
| `verifica.json` | `cd25e99f393176b726d816babb5951875321a1a659c9f6cc94f0db00501fc4d9` |
| `final/ssd-L/best.pt` | `0151a7e51b67a2dcbb2dbc7694a4a653bf4ae90f0b7c8ac5eba3487fc793a542` |
| `final/cold_start/ssd-L/epoche.csv` | `1095e6a40ac7ef30299c432062c44c66cf6be0fb09df46697466fa8ae435ae7f` |
| `dataset-q8/manifest.json` | `4bdadceb1ae4dab024ed92bb3f0e85bd2e25f61fc01dcacdf992845c1870777c` |
| Binario collector da manifest | `ea5866f65f6f7fce1b915b904592510b22f85a4080a455fb75d9ea4db6c26bef` |
| Profilo Q8 | `fc0b0f1a7a171c861b26943d3d9eabbe88e3c0d50896c831f75fc1f6ea84f7d1` |
| `ds4_qwen4_bulk.inc` locale | `5c99379b90f44299bdad329dfe8f882f8c855fe6f668ac5d60e8cf60bd8ed08f` |
| `mtp_training/dati/bulk.py` | `829e0deace95f835cc16a47acdfad4a11a5e285896ad958e69dc38924e945cfb` |
| `routing120/models.py` | `bf3ee386a92dd6938bcf4a48b731b370b63dae01622caf1fbd21e558d1f666fd` |
| `routing120/data.py` | `4713165f74c979327b07866396a5e2b6c63a182fc2c4e70531f08b607ad80e3f` |
| `routing120/reference.py` | `e09153f8c733d0131981175a735414e45f43e74fe3f1efa6f7bfd060f866437b` |

## Cold start già misurato nel laboratorio

Il checkpoint `ssd-L` scelto all'epoca 48 ha score ordinario 0,539025138 contro 0,488457004 di `mix-64-2.0`. È la media di 18 recall con K=8,16,32 su sei fasce. Il pannello cold archiviato (`epoch-048.json`, `epoche.csv`) assegna una lunghezza fra 5 e 20 token osservati a ognuna delle 893 risposte, seed 35. Questi sono numeri dell'archivio, distinti dalla nuova prova sotto.

| Pannello cold | Mamba SSD-L | Classico |
| --- | ---: | ---: |
| Score composito | 53,595% | 42,549% |
| Recall@8, media +1…120 | 35,827% | 27,147% |
| Recall@16, media +1…120 | 50,284% | 38,573% |
| Recall@32, media +1…120 | 66,531% | 51,522% |
| Recall@32, media +81…120 | 64,014% | 46,775% |

Il pannello descrive la storia del predittore. Gli hidden possono già contenere informazione sul prompt. Per l'avvio del processo, il caricamento pesi e la prima risposta utile servono le misure live del piano.

## Nuova misura a origine fissa

Un'origine dopo i primi 20 token per ciascuna delle 483 risposte con almeno 532 righe, su 893. Chat 237, codice 133, matematica 113. Per ogni strato si ordina una sola volta la media delle 40 distribuzioni softmax della rete da +81 a +120. Si conserva lo stesso top-32 anche per gli obiettivi distanti. Lo stato iniziale comprende la storia fino a t e il primo passo MTP usa il genitore noto x[t+1]. Nessuna route oltre t entra nell'input. Le query apprese terminano a 120. **Oltre +120 misuriamo quanto resta utile la lista, senza produrre nuove query.**

Il classico pesa gli eventi di età a con `2^(-a/64) + 2·2^(-a/4)` e somma `16·prior`. M0 usa gli stessi pesi della rete con maschera MTP vuota. M2 e M4 limitano la profondità ai primi due o quattro passi disponibili. Sono prove sugli ingressi. I bracci runtime A/B/C sono definiti nel piano. La prima fascia include la seconda.

| Futuro | Classico | M0 | M2 | M4 | IC 95% M4 − classico, pp | IC 95% M4 − M0, pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–120 | 55,289% | 64,553% | 64,889% | 64,903% | [8,953, 10,293] | [0,239, 0,471] |
| 81–120 | 50,810% | 64,354% | 64,523% | 64,520% | [12,874, 14,598] | [0,002, 0,332] |
| 121–192 | 48,811% | 63,270% | 63,379% | 63,360% | [13,741, 15,386] | [−0,055, 0,237] |
| 193–256 | 47,730% | 61,908% | 61,930% | 61,922% | [13,368, 15,058] | [−0,143, 0,170] |
| 257–384 | 45,996% | 59,653% | 59,660% | 59,659% | [12,920, 14,429] | [−0,156, 0,172] |
| 385–512 | 46,159% | 57,758% | 57,690% | 57,683% | [10,727, 12,336] | [−0,245, 0,102] |

Recall@32 = eventi coperti divisi per `483 × 40 × 8 × ampiezza fascia`. Bootstrap appaiato di 2.000 campioni per risposta, seed 35, intervalli percentili esplorativi senza correzione per confronti multipli.

### Quanto lavoro di trasferimento rappresentano gli eventi

Confronto due ipotesi statiche. La prima parte senza alcun esperto. La seconda considera già residenti tutti gli esperti dei 20 token osservati e li rimuove sia dalla domanda sia dalla classifica prima del top-32. Ogni coppia strato/esperto conta una volta per finestra. Le quattro colonne centrali indicano la percentuale di domanda distinta coperta. L'ultima indica quanti dei 32 candidati M4 vengono effettivamente richiesti almeno una volta. Si ignorano banda, eviction e scadenza.

| Finestra da +1 | Cache ipotetica | Distinti mancanti/strato | Classico % | M0 % | M2 % | M4 % | Utili fra i 32 M4 % |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | Vuota | 64,46 | 37,36 | 37,56 | 37,91 | 37,94 | 76,41 |
| 32 | 20 token residenti | 31,15 | 25,35 | 44,80 | 45,37 | 45,38 | 44,18 |
| 120 | Vuota | 112,39 | 25,58 | 27,02 | 27,12 | 27,12 | 95,24 |
| 120 | 20 token residenti | 69,72 | 20,28 | 36,55 | 36,75 | 36,76 | 80,09 |
| 256 | Vuota | 140,59 | 21,35 | 22,36 | 22,39 | 22,39 | 98,35 |
| 256 | 20 token residenti | 95,02 | 18,38 | 30,50 | 30,60 | 30,60 | 90,86 |
| 512 | Vuota | 165,30 | 18,64 | 19,20 | 19,22 | 19,22 | 99,27 |
| 512 | 20 token residenti | 117,92 | 17,29 | 25,85 | 25,89 | 25,90 | 95,43 |

A +512 con storia residente, il vantaggio su classico è 8,61 punti di copertura dei distinti mancanti. Occorre ora confrontare le stesse classifiche contro il contenuto effettivo della cache `stable`. L'esperto utile a +500 può arrivare troppo presto, essere espulso e richiedere un altro trasferimento.

Su tutta la validazione, le origini con etichetta disponibile a +120, +256, +384 e +512 sono rispettivamente 428.579, 307.615, 196.098 e 109.346. Formula per sequenza `max(0,min(N,R−h))`, con N origini ed R=N+40 righe. Sono finestre sovrapposte. Riutilizzabili per prove di fattibilità, con denominatori per distanza. La coorte fissa precedente evita il cambio di popolazione fra fasce.

## Riproduzione e dati grezzi

Esecuzione WSL su CPU, Python 3.13.15, Torch 2.14.1+cu130, NumPy 2.5.5, tre thread, FP32 in valutazione e ingressi serializzati FP16. Il programma qui sotto è stato passato allo standard input. Per ripetere da questo rapporto salvare il blocco Python in `probe.py` in una directory temporanea e usare il comando seguente con `PROBE` impostato sul percorso assoluto. Eseguire senza `-O`. Ho rieseguito il blocco estratto dal documento. Conteggi, percentuali e intervalli coincidono integralmente con il primo run. La prova non ha richiesto copie di checkpoint, sessioni Qwen o modifiche al dataset. Non sono rimasti artefatti temporanei del run.

```bash
cd /mnt/c/Users/danie/.codex/worktrees/qwen4-mtp-expert-prediction/ds4/mtp_training
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=3 /home/daniele/ds4/.test-tmp/mtp-training-20261213/.venv/bin/python -B - /home/daniele/ds4/.test-tmp/mtp5m-20261213/dataset-q8 /mnt/d/ExMekh-MTP5M/archivio120/articolo-20261215/pausa50/final/ssd-L/best.pt < "$PROBE"
```

<details>
<summary>Programma di verifica offline</summary>

```python
import hashlib, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from dati.bulk import records
from routing120.data import Slab
from routing120.models import Forecaster
from routing120.reference import ranking, ordered_experts

def checked(p, expected):
    with p.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == expected
    return p

root, ckpt = map(Path, sys.argv[1:])
manifest = json.loads(checked(root/'manifest.json',
    '4bdadceb1ae4dab024ed92bb3f0e85bd2e25f61fc01dcacdf992845c1870777c').read_text())
ck = torch.load(checked(ckpt,
    '0151a7e51b67a2dcbb2dbc7694a4a653bf4ae90f0b7c8ac5eba3487fc793a542'),
    weights_only=True, map_location='cpu')
assert ck['epoch'] == 48 and ck['config']['arch'] == 'ssd'
model = Forecaster(ck['config']).eval()
model.load_state_dict(ck['model'])
torch.set_grad_enabled(False)
torch.set_num_threads(3)
print(sys.version.split()[0], torch.__version__, np.__version__, flush=True)
bands = [(1,120),(81,120),(121,192),(193,256),(257,384),(385,512)]
hs = [32,64,120,160,192,256,384,512]
# Probe demand for distinct experts, both empty and after an idealized warm prefix.
windows = [32,120,256,512]
unions = np.zeros((len(windows),2,6),dtype=np.int64)
n, selected, by_domain = 0, 0, Counter()
stats, distinct, support = [], [], np.zeros(len(hs), dtype=np.int64)
for s in manifest['shards']:
    if s['split'] != 'val':
        continue
    batch, labels = [], []
    for meta, (_,r,w,_,g,d) in zip(s['sequences'],
            records(checked(root/s['file'], s['sha256'])), strict=True):
        assert len(r) == meta['rows'] == len(g) + 40
        n += 1
        support += np.maximum(0, np.minimum(len(g), len(r)-np.array(hs)))
        if len(r) < 532:
            continue
        selected += 1
        by_domain[meta['domain']] += 1
        batch.append((selected,0,r[:60].copy(),w[:60].copy(),g[:20].copy(),d[:20].copy()))
        labels.append(r[20:532].copy())
    for i in range(0,len(batch),8):
        rows = batch[i:i+8]
        slab = Slab(rows,torch.device('cpu'))
        anchors = [20*j+19 for j in range(len(rows))]
        def args(**opts):
            return slab.inputs(anchors,len(rows),False,history=19,**opts)[0]
        def tail(**opts):
            h = torch.arange(81,121).expand(len(rows),-1)
            p = model.probabilities(args(**opts),h)
            return ordered_experts(p.mean(1),256)
        ranks = [ranking(args(),model.prior,256),tail(cycles=0,early=True),
                 tail(cycles=19,depth=2),tail(cycles=19,depth=4)]
        lists = [x[:,:,:32] for x in ranks]
        y = torch.tensor(np.stack(labels[i:i+8]),dtype=torch.long)
        def hist(a,b):
            z = y[:,a-1:b].transpose(1,2).reshape(len(rows),40,-1)
            out = torch.zeros(len(rows),40,256,dtype=torch.int32)
            return out.scatter_add_(-1,z,torch.ones_like(z,dtype=out.dtype))
        distinct.append(torch.stack([(hist(1,h)>0).sum((1,2)) for h in hs],1))
        past = args()['counts'] > 0
        for mode, cached in enumerate((torch.zeros_like(past),past)):
            # Exclude only the IDs already in this hypothetical cache.
            picks = [x.gather(2,cached.gather(2,x).int().argsort(dim=2,stable=True)[:,:,:32])
                     for x in ranks]
            assert all(not cached.gather(2,ids).any() for ids in picks)
            for k,window in enumerate(windows):
                need = (hist(1,window)>0) & ~cached
                unions[k,mode] += [need.sum().item(),len(rows)*40*32,
                                   *(need.gather(2,ids).sum().item() for ids in picks)]
        nums = []
        for a,b in bands:
            count = hist(a,b)
            nums.append(torch.stack([count.gather(2,ids).sum((1,2)) for ids in lists],1))
        stats.append(torch.stack(nums,1))
hits = torch.cat(stats).numpy()
assert n == 893 and selected == len(hits) == 483
print('n', n, selected, by_domain)
print('support', support.tolist())
print('distinct sums', torch.cat(distinct).sum(0).tolist())
print('unions',unions.tolist())
rng = np.random.default_rng(35)
idx = rng.integers(0,selected,(2000,selected))
for j,(a,b) in enumerate(bands):
    raw = hits[:,j,:].sum(0)
    den = (b-a+1)*320
    pct = hits[:,j,:]*100./den
    print(a,b,raw.tolist(),selected*den,np.round(pct.mean(0),3).tolist())
    for col in (0,1,2):
        delta = pct[:,3]-pct[:,col]
        print(col,np.round(np.percentile(delta[idx].mean(1),[2.5,97.5]),3).tolist())
```

</details>

<details>
<summary>Conteggi e intervalli originali</summary>

Ordine degli orizzonti di `support` e `distinct sums` come in `hs`. `unions` segue `windows`, poi cache vuota e storia residente. Ogni vettore contiene domanda distinta, posti candidati e hit di classico, M0, M2, M4. Per fascia seguono hit, denominatore, percentuali e IC in punti di M4 meno ciascuno dei primi tre.

```text
3.13.15 2.14.1+cu130 2.5.5
n 893 483 Counter({'chat': 237, 'code': 133, 'math': 113})
support [500000, 478568, 428579, 392951, 364485, 307615, 196098, 109346]
distinct sums [1245342, 1707510, 2171373, 2381438, 2511051, 2716198, 3000766, 3193502]
unions [[[1245342, 618240, 465261, 467786, 472149, 472423], [601901, 618240, 152606, 269676, 273096, 273120]], [[2171373, 618240, 555440, 586715, 588779, 588808], [1346912, 618240, 273130, 492231, 494984, 495163]], [[2716198, 618240, 579867, 607224, 608072, 608061], [1835818, 618240, 337451, 559967, 561677, 561739]], [[3193502, 618240, 595133, 613209, 613728, 613740], [2278248, 618240, 393889, 588870, 589943, 590000]]]
1 120 [10254585, 11972862, 12035094, 12037690] 18547200 [55.289, 64.553, 64.889, 64.903]
0 [8.953, 10.293]
1 [0.239, 0.471]
2 [-0.01, 0.038]
81 120 [3141254, 3978649, 3989050, 3988902] 6182400 [50.81, 64.354, 64.523, 64.52]
0 [12.874, 14.598]
1 [0.002, 0.332]
2 [-0.035, 0.028]
121 192 [5431813, 7040913, 7052974, 7050894] 11128320 [48.811, 63.27, 63.379, 63.36]
0 [13.741, 15.386]
1 [-0.055, 0.237]
2 [-0.056, 0.015]
193 256 [4721348, 6123861, 6126020, 6125246] 9891840 [47.73, 61.908, 61.93, 61.922]
0 [13.368, 15.058]
1 [-0.143, 0.17]
2 [-0.046, 0.031]
257 384 [9099637, 11801535, 11802951, 11802801] 19783680 [45.996, 59.653, 59.66, 59.659]
0 [12.92, 14.429]
1 [-0.156, 0.172]
2 [-0.037, 0.034]
385 512 [9131947, 11426752, 11413176, 11411827] 19783680 [46.159, 57.758, 57.69, 57.683]
0 [10.727, 12.336]
1 [-0.245, 0.102]
2 [-0.046, 0.031]
```

</details>
