# Confronto tra predittori classici · Qwen4-35B-A3B Q8_0

Il confronto ufficiale MTP120 usa **Doppio decadimento 4 e 64**. Il classico assegna un punteggio a ogni coppia strato-esperto e usa lo stesso ranking per i turni richiesti. La rete continua a prevedere una distribuzione distinta per turno. Cambia il riferimento di valutazione. Il router e la politica di residenza nel motore ExMekh restano invariati.

## Risultato di conferma

[Classifica iniziale](routing120/candidates.csv) · [Dati e curve](routing120/classic_q8.json) · [Implementazione](routing120/reference.py)

Confronto su 169.972 origini di 302 risposte tenute da parte per la conferma, di cui 145.812 origini valide anche a +120. Il punteggio è la media delle 18 combinazioni di K (8, 16, 32) e distanza (1–4, 5–19, 20–30, 31–40, 41–80, 81–120). Le tre colonne Recall si riferiscono a +20…30. L'ultima colonna mostra l'intervallo bootstrap al 95% della differenza di punteggio del vincitore rispetto a ciascun concorrente, in punti percentuali, con 2.000 ricampionamenti accoppiati di intere risposte.

| Metodo | Punteggio | R@8 | R@16 | R@32 | IC 95% differenza |
|---|---:|---:|---:|---:|---:|
| Doppio decadimento 4 e 64 | 48,722% | 34,246% | 48,229% | 64,165% | — |
| Doppio decadimento 4 e 32 | 48,577% | 34,168% | 48,133% | 64,012% | +0,111 … +0,177 |
| NInfer ExpertTier · conteggi | 48,357% | 34,049% | 48,028% | 63,957% | +0,330 … +0,404 |
| LFU128 · storico | 47,602% | 33,425% | 47,252% | 63,174% | +1,042 … +1,205 |

![Confronto fino a 120 turni](grafici/routing120/archivio/classici.png)

## Confronto con la rete già allenata

Le seguenti medie a +20…30 usano tutte le 351.817 origini di validazione dello snapshot a 3.414.265 origini e lo stesso checkpoint Linear Sum Q8 da 10 epoche. Questa porzione comprende la selezione del classico e non è un test indipendente.

| K | Rete | Nuovo classico | Differenza p.p. |
|---:|---:|---:|---:|
| 8 | 36,149% | 34,596% | +1,552 |
| 16 | 50,997% | 48,529% | +2,468 |
| 32 | 67,650% | 64,369% | +3,281 |

![Confronto archivio](grafici/routing120/archivio/recall.png)

## Formula e correttezza temporale

Per ogni esperto e strato si parte da 16 × p, dove p è la frequenza empirica smussata del solo training (attivazioni + 1) / (origini + 32). Per ogni attivazione osservata di età a, da 0 a 200, si aggiunge 2^(-a/64) + 2 × 2^(-a/4). Gli otto ID di un turno hanno la stessa età. Il punteggio privilegia la persistenza e l'attività recente, con il profilo come fallback a storico vuoto. Nel nuovo protocollo si usa sempre il profilo dello stesso sottoinsieme del training usato dalla rete. Nessun parametro neurale è necessario.

La selezione ha confrontato 62 configurazioni su 5.700 origini, con passo 32 e fase stabilita dall'hash di ciascuna delle 322 risposte. Sono inclusi LRU, LFU a finestre diverse, finestra adattiva ExMekh, frequenza globale, decadimento esponenziale, pesi del router, prior e varianti miste. La scelta è fissata prima di osservare le altre 302 risposte. Su queste si confrontano i primi due metodi, NInfer e LFU128 su tutti gli orizzonti disponibili. Il test Q8 resta chiuso. L'archivio usa la frequenza di training salvata come buffer fisso nel checkpoint del precedente esperimento. I 120 valori storici di LFU128 per 3 K e 40 orizzonti sono stati riprodotti entro 1e-14.

## Fonti e limiti

- [NInfer-All · ExpertTier](https://github.com/iamwavecut/ninfer-all/blob/7b66aaf79bbeb6b2b6e24a20250485cd48f9075f/src/core/expert_tier.h), [implementazione](https://github.com/iamwavecut/ninfer-all/blob/7b66aaf79bbeb6b2b6e24a20250485cd48f9075f/src/core/expert_tier.cpp) e [cache Qwen4](https://github.com/iamwavecut/ninfer-all/blob/7b66aaf79bbeb6b2b6e24a20250485cd48f9075f/src/models/qwen4_exp/expert_cache.cpp). Il replay adatta il conteggio con fattore 0,95 ogni quattro passaggi assumendo un turno per passaggio. Esclude prefill, limiti di swap, ammissione e trasferimenti, non ricostruibili dagli ID. La variante con 0,7 riprende il parametro riportato per Strata in ExpertTier. La doppia scala è una variante locale.
- [Studio della frequenza nel caching MoE](https://arxiv.org/abs/2511.05814), [semantica di replay](https://arxiv.org/abs/2608.07911) e [prevedibilità del routing futuro](https://arxiv.org/abs/2612.13265). Queste metriche descrivono il ranking degli esperti. Non dimostrano un miglioramento di token/s o un primato su altri modelli.

## Riproduzione

Con il virtualenv del laboratorio in WSL, eseguire dalla cartella mtp_training. La valutazione non usa la GPU. Il file di conferma include i risultati per sequenza e il profilo delle statistiche aggregate è in routing120/classic_q8.json.

```bash
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../tools"
scripts="$PWD/benchmark_classici"
work=$(mktemp -d)
cd "$work"
mkdir routing120
python "$scripts/prepare.py"
python "$scripts/bench.py"
g++ -std=c++17 -O3 -fPIC -shared "$scripts/count.cpp" -o count.so
python "$scripts/confirm.py"
python "$scripts/equivalence.py"
python "$scripts/analyse.py"
```
