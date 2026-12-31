# Ricerca q6_02 · predizione degli esperti di Qwen4

[Notebook eseguito](Ricerca.ipynb) · [Griglia](config/ricerca.json) · [52 prove pilota](risultati/q6_02/pilot/ranking.csv) · [10 finaliste](risultati/q6_02/full/ranking.csv) · [Dataset e formato](README.md)

## Risultato

Consiglio **linear_sum_p16_o10**. È la prima in validation e la più rapida per latenza mediana a 40 orizzonti. Usa i quattro hidden con una proiezione condivisa, SiLU, media mascherata, stato storico e decoder con embedding da 48 dimensioni. Il nome linear indica l'assenza del blocco residuo nell'encoder MTP. Il modello completo contiene non linearità e 1.277.392 parametri. Il checkpoint è dell'epoca 5 su 10. SHA-256 `6970ec6e605c03885c8b14d9d22175d43830ece715180f4b4f539e0963221af7`.

| Modello | Score validation | Test R@8 +20…30 | Test R@16 +20…30 | Mediana 40 orizzonti |
|---|---:|---:|---:|---:|
| Proiezione condivisa | 36,682% | 35,085% | 49,917% | 0,615 ms |
| Transformer a due strati | 36,623% | 35,094% | 49,960% | 1,470 ms |
| Gate con prior | 36,586% | 35,101% | 49,921% | 0,834 ms |
| Gate32 precedente | — | 35,010% | 49,866% | 0,753 ms |
| Classico | — | 32,993% | 46,829% | — |

Fra +20 e +30 la vincitrice recupera in media 2,81 degli 8 esperti per layer, oppure 3,99 proponendone 16. Il vantaggio Recall@8 sul classico è +2,092 punti, IC 95% da +1,657 a +2,494. Rispetto a gate32 la differenza di +0,075 punti ha IC da −0,029 a +0,183. Il campione non dimostra un miglioramento di recall rispetto al modello precedente. La scelta resta quella determinata dalla validation, anche se il valore puntuale più alto sul test a +20…30 è di gate_sum_p16_o10. La latenza riguarda solo il predittore. Non è stato misurato l'impatto sul throughput di Qwen4.

| Test a +20…30 | Vincitrice | Gate32 | Classico |
|---|---:|---:|---:|
| Chat | 37,16% | 36,99% | 35,31% |
| Codice | 34,53% | 34,52% | 32,14% |
| Matematica | 32,62% | 32,62% | 30,49% |

Il pilota ha completato 875 epoche totali, la fase completa 105. Ho verificato la corrispondenza delle dieci promosse, le 62 impronte dei checkpoint, la copertura dei 40 orizzonti e i 9 test CPU. Nella cartella locale rimangono i checkpoint originali del pilota (195 MiB) e quelli della fase completa (55 MiB) per riprodurre le valutazioni.

![Confronto per distanza](grafici/q6_02/orizzonti.png)

## Come sono state scelte le reti

Il pilota usa 8.576 origini di training, 1.027 di validation e 1.238 di test. Le 72 sequenze provengono dal training della fase completa. Le finestre della stessa sequenza non attraversano partizioni. Per la fase completa le 114.004 origini di training provengono da 728 sequenze. La validation contiene 12.639 origini da 79 sequenze e il test 13.794 da 85. Si tratta delle stesse tracce Q6_K_XL dell'esperimento precedente, quindi il test è già stato osservato in q6_01.

1. Ogni candidato parte da pesi casuali. AdamW con gradient clipping 1, batch 256, training con autocast BF16, due orizzonti uniformi distanziati di 20 token per esempio, cross entropy uniforme sugli 8 esperti effettivi. Ogni orizzonte ha la stessa probabilità di inclusione. Il training precedente ne campionava quattro. Ora la stessa GPU può esaminare più candidati.
2. Ogni epoca misura quattro orizzonti fissi di validation per esempio. Si ripristina il checkpoint migliore dopo cinque epoche senza miglioramento, con un tetto di 100 epoche. Il file metrics.json conserva la curva, inclusi LR a fine epoca e durata. Il salvataggio su disco della ricerca avviene a fine candidato, il best è conservato in memoria durante l'allenamento.
3. Per classificare i checkpoint si ricalcola il punteggio su **tutti** i 40 orizzonti di validation. Punteggio = 0,5 × Recall@8 medio a +20…30 + 0,5 × Recall@8 medio a +1…40. A parità prevale il minor numero di parametri. Il pilota misura il test solo per il primo dopo aver scritto la lista delle 10 finaliste.
4. Si riaddestrano da zero le dieci configurazioni selezionate sul training completo, rigenerando anche le statistiche storiche. La classifica finale viene fissata prima di valutare il test delle dieci reti. I test confrontano le stesse origini allo stesso budget di 8 o 16 esperti per layer.

## Cosa cambia nei modelli

- Ogni hidden passa per la stessa proiezione e riceve un embedding di posizione. Le proposte assenti sono mascherate. `first` usa solo il primo hidden per la predizione, `mean` media i passi validi e `gate` impara i pesi. `linear` salta il blocco residuo, mantenendo la proiezione con SiLU. `dense` concatena le rappresentazioni prima e dopo uno strato, `glu` usa un gate moltiplicativo. `history` esclude gli hidden.
- `gru` e `transformer` elaborano i passi disponibili in sequenza. I Transformer usano 4 teste, pre-normalizzazione e uno o due blocchi. L'attenzione è bidirezionale fra le sole proposte MTP già disponibili. L'inferenza non riceve né dati del verificatore né rotte future. `cross` usa una query appresa per aggregare le proposte.
- Tutte le reti apprendono un embedding della coppia layer-esperto, aggregato secondo le frequenze nei 128 token confermati fino a t. La stessa tabella decodifica le query. `sum` somma i contributi, `film` modula lo stato storico, `temporal` modula lo stato con l'orizzonte richiesto, `residual` applica una MLP residua e `layer_attn` usa self-attention fra i 40 layer.
- `p16` aggiunge ai conteggi recenti le frequenze globali del training equivalenti a 16 token. Per ogni layer ed esperto la frequenza è (occorrenze + 1) / (origini di training + 32). Le frequenze sommano a 8 per layer. Il prior viene salvato nel checkpoint. `p0` usa log(1 + conteggio). La rete corregge i log-conteggi mediante i punteggi degli embedding. Per entrambi si usa una softmax su 256 esperti.
- Il classico usa frequenza e ultimo utilizzo, poi ID per i pareggi residui. La misura offline non simula slot, prefill, trasferimenti o tempi di decoding di ExMekh.

## Learning rate e strategie Kaggle

| Codice | Picco LR | Strategia | Larghezza / rango | Dropout | Weight decay |
|---|---:|---|---|---:|---:|
| c3 | 0,0003 | warmup e coseno | 128 / 32 | 0,20 | 0,01 |
| c8 | 0,0008 | warmup e coseno | 128 / 32 | 0,20 | 0,01 |
| o10 | 0,001 | OneCycle | 192 / 48 | 0,30 | 0,02 |
| f8 | 0,0008 | fisso | 128 / 32 | 0,20 | 0,01 |
| f30 | 0,003 | fisso | 128 / 32 | 0,20 | 0,01 |

La griglia contiene 16 combinazioni di rete, testa e prior, ciascuna con c3, c8 e o10, più quattro controlli fissi. Il coseno parte dal 10% del picco, fa warmup per un'epoca e raggiunge il 10% dopo 20 epoche. OneCycle parte da 0,0001, sale fino al picco nel primo 12% dei passi del ciclo e poi scende a 0,00005. Dopo 20 epoche il LR resta al minimo. L'early stopping può interrompere entrambi i cicli prima del termine.

A parità di rete e scheduler, c8 supera c3 in **16 confronti su 16** di validation pilota, in media di 0,081 punti. Con gate e LR fisso, 0,003 batte 0,0008 sia con prior sia senza. Le prime dieci usano tutte o10. Anche larghezza, rango, dropout e weight decay cambiano in o10, quindi il confronto non isola l'effetto del solo scheduler. Le differenze sul piccolo pilota vanno interpretate con cautela, specialmente con un solo seed e sette sequenze di validation.

![Ricerca e learning rate](grafici/q6_02/ricerca.png)

Ho preso come riferimento il [write-up Riiid](https://www.kaggle.com/competitions/riiid-test-answer-prediction/writeups/westq-18th-place-solution), che riporta Adam con picco 0,0008 e warmup di 4.000 passi. Nel pilota ci sono solo 34 aggiornamenti per epoca, quindi ho adattato la durata. [Web Traffic Forecasting](https://github.com/Arturus/kaggle-web-traffic/blob/master/hparams.py) confronta ampiezze ricorrenti, attenzione e dropout con batch 256. [CAFA 5](https://github.com/m5k5/KaggleCAFAChallenge) documenta la fusione di embedding e AdamW con decadimento coseno. Ho usato gli allegati anche per formulare le prove FiLM, skip, OneCycle e decoder condiviso. I valori della griglia sono scelte locali.

## Riproduzione

Branch `codex/qwen4-mtp-expert-prediction` a partire da `cc187445`, seed 35, PyTorch 2.14.1+cu130, RTX 3090 in WSL. SHA-256 del manifest `ef5489d2c4389caf9002824f0b419e4c6aafc030e00005deddb892c0ea543fa3`. Ogni ranking.json registra l'hash del checkpoint corrispondente. I file test.json e validation.json contengono i valori per orizzonte. Le latenze CUDA misurano forward e top-8 su input residenti a batch 1, 30 iterazioni iniziali e 200 misure. L'intervallo bootstrap usa 5.000 ricampionamenti appaiati per sequenza, condizionato ai pesi scelti.

```bash
source /home/daniele/ds4/.test-tmp/mtp-training-20261213/.venv/bin/activate
python -u ricerca.py --device cuda --name q6_02 --resume
python misure.py --name q6_02
python -m unittest discover -s test -v
jupyter nbconvert --to notebook --execute --inplace Ricerca.ipynb
```

Per un nuovo esperimento cambia nome e ometti `--resume`. Il ripristino riparte dalla prima prova incompleta. Le due fasi si possono eseguire separatamente con `--phase pilot` e poi `--phase full --resume`. Le misure GPU sono facoltative e confrontano anche il checkpoint precedente q6_01. Il pacchetto portatile include i pesi delle dieci finaliste e del precedente gate32, i lettori binari, il codice e i report. I pesi delle prove pilota e il dataset restano locali.
