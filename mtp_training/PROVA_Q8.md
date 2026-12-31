# Q8_0 · prova parziale del 13 dicembre 2026

Il blocco 47, scritto prima dello stop, ha superato i controlli su tutte le 48 sequenze e sui 26.962 esempi. SHA-256 4b33e87171041b595bd854eb6a6baebba90c436fc09b39daa4b4956d663cc427. Per i futuri blocchi su D: il collector scrive direttamente in overflow/blobs e pubblica il collegamento in WSL dopo la verifica. Una prova con mappatura aperta del primo blocco ha verificato lettura e recupero dopo la pubblicazione. Passati 11 test CPU.

Branch codex/qwen4-mtp-expert-prediction, base cc187445. Snapshot Q8 da 1.315.323 origini, manifest SHA-256 94dc2bd3c6bbc1ca35f939f0415af382a67a5e659de6cfaa8c8045ad5571911e. Cartella WSL `/home/daniele/ds4/.test-tmp/mtp5m-20261213/prove/1315323`. Contiene manifest, run.json, metrics.json, best.pt e metriche per orizzonte in validation.json, classic.json e previous.json.

Allenamento da zero di linear_sum_p16_o10 su 1.043.636 origini. Seed 35, AdamW, batch massimo 1.024, weight decay 0,02, dropout 0,30, OneCycle a 0,001 su tre epoche. Loss 4,38492 → 4,32232 → 4,30838. Migliore epoca 3. SHA-256 del checkpoint 377bcbaa5235e6af3654cfae46c57d3d1042207c5a7a9d59e6f440a9576676b3.

Confronto sulle stesse 133.308 origini di validation Q8. Le 138.379 origini di test sono rimaste escluse.

| Metodo | R@8 +1…4 | R@8 +20…30 | R@8 +1…40 | R@16 +20…30 |
|---|---:|---:|---:|---:|
| Rete Q8 | 39,04% | 35,49% | 36,28% | 50,18% |
| Rete dei 140k Q6 | 35,27% | 30,84% | 31,76% | 45,36% |
| Classico | 36,12% | 33,56% | 34,05% | 47,40% |

La prova mostra un vantaggio sulla validation Q8. Il confronto con la rete dei 140k cambia simultaneamente dimensione, distribuzione, quantizzazione e durata del training. Conserviamo il checkpoint separato dalla ricerca automatica prevista a raccolta completa.

![Confronto per orizzonte](grafici/prova_q8_1315323.png)

Comandi usati dalla cartella mtp_training, con il virtualenv del laboratorio e il manifest fermo al blocco 47.

```bash
python -u prova_q8.py
python grafici/prova_q8.py /home/daniele/ds4/.test-tmp/mtp5m-20261213/prove/1315323
CUDA_VISIBLE_DEVICES=-1 python -m unittest discover -s test -v
```
