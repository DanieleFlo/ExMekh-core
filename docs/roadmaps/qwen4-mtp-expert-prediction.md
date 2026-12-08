# Qwen4-35B-A3B · Predire gli esperti dall’output MTP

Proposta dell’8 dicembre 2026, in attesa di approvazione. Base ExMekh `feature/qwen4-35b`, commit `3531f716216aeadbaeca0fcd26a7e66b25137354`. Primo profilo: CUDA, RTX 3090, GGUF `UD-Q6_K_XL` con NextN incorporato. Il risultato del primo esperimento sarà una testa PyTorch allenabile da file locali e un confronto con la politica di cache attuale.

## 1. Che cosa predire

Per ogni posizione `t`, il trunk ha elaborato il token `x[t]`. Il primo passo NextN riceve i residui del trunk a `t` e l’embedding di `x[t+1]`, già noto. La sua rappresentazione finale `h[t]` alimenta la LM head che propone il token in posizione `t+2`.

| Elemento | Contratto v1 |
| --- | --- |
| Input | I 2.048 valori di `g->mixed` dopo `qwen4_graph_hc_mix(...nextn_hc_head_norm...)` e immediatamente prima della proiezione sul vocabolario in `qwen4_graph_mtp_steps_inner`. Catturare una riga per posizione, con copia prima del riuso del buffer. |
| Etichetta primaria | Gli otto ID distinti scelti dal router del trunk **per il token effettivamente commesso in posizione `t+2`**, separati per layer. Acquisirli da `g->selected` all’uscita di `qwen4_graph_router`. |
| Primo output | Per ciascuno dei layer 0–3, uno score per ognuno dei 256 esperti routed. Valutare i migliori 8, 10 e 12. Il runtime continua a eseguire il top-8 del router originale. |
| Confronto di orizzonte | Con le stesse tracce, misurare anche il routing di `x[t+1]`, il token già fornito a NextN. Esporre i risultati delle due posizioni separatamente. Conservare tutti i 40 layer per provare orizzonti più ampi senza estrarre di nuovo i dati. |

Salvare per sequenza token ID, posizione e ID proposto. Valutare anche quando la proposta differisce dal token finale. In una verifica speculativa il trunk può aver eseguito esperti sul ramo poi scartato: conteggiarli nel traffico di replay e marcarli come tentativi. Tenere un solo routing definitivo per posizione nella supervisione. Escludere il blocco MTP 40 e l’esperto condiviso. Mascherare le posizioni finali prive di etichetta e impedire finestre a cavallo di due richieste.

Il percorso diagnostico `DS4_QWEN4_MTP_OUT` esporta logits di vocabolario. Il trace CUDA `DS4_CUDA_QWEN4_EXPERT_TRACE` registra richieste per offset di tensore, anche per più matrici dello stesso esperto. Occorrono due punti di cattura logici nel grafo per costruire le coppie. Nel percorso batch il codice attuale può materializzare la testa per la sola ultima riga: iniziare da una riga alla volta. Il guard di produzione del 35B è attivo; il pilota NextN ha evidenza su due prompt e ha rilevato differenze di stato. Usare un collector diagnostico con il target autoregressivo e NextN in parallelo logico sul suo prefisso. Il pilota deve verificare che la cattura preservi la traiettoria del target. [Audit NextN locale](../performance/qwen4-35b/mtp.md)

## 2. Prompt e budget

SeqMoE addestra e verifica il predittore con tracce da MATH, GSM8K, Codeforces, OpenOrca e ShareGPT. EAGLE-3 usa ShareGPT e UltraChat-200K e rigenera le risposte con il target. ProMoE documenta la raccolta offline degli esempi di routing seguita dal training sui file. Riprendiamo il campionamento per dominio e l’uso di continuazioni generate dal Qwen4 quantizzato locale. La rappresentazione MTP e le quote seguenti sono scelte di questo esperimento. [SeqMoE, §9.1](https://arxiv.org/html/2609.12978v1) · [EAGLE-3, §4](https://arxiv.org/html/2503.01840v1) · [ProMoE, predittore offline](https://arxiv.org/html/2410.22134v1)

| Sorgente di prompt | Quota di posizioni valide | Campionamento |
| --- | ---: | --- |
| Conversazioni, UltraChat-200K | 45% · 337.500 | `train_sft`, richiesta utente con eventuali turni di contesto. [Scheda UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) |
| Codice, Codeforces da CodeContests | 35% · 262.500 | `train`, `source=2`, testo del problema. È un sottoinsieme identificabile del dominio Codeforces usato da SeqMoE. [Scheda DeepMind](https://huggingface.co/datasets/deepmind/code_contests) |
| Matematica, GSM8K | 20% · 150.000 | `main/train`, solo domanda. [Scheda GSM8K](https://huggingface.co/datasets/openai/gsm8k) |

Acquisire i campi necessari in streaming, con seed fissato. Congelare nel manifest revisione di ogni sorgente, ID, attribuzioni, tokenizer, template e SHA-256 degli shard GGUF. Deduplicare i prompt prima dello split, raggruppando conversazioni, problemi e loro varianti. Assegnare train/validation/test 80/10/10 con hash per gruppo, stratificato per fonte. Contare le quote sui token di continuazione utilizzabili dopo il join. Conservare a parte un piccolo test fuori dominio su italiano e tool calling dal repository, dentro lo stesso budget.

| Voce per posizione | Byte |
| --- | ---: |
| Hidden MTP, 2.048 × FP16 | 4.096 |
| ID routed del trunk, 40 × 8 × uint8 | 320 |
| Totale tensori principali | **4.416** |

Conservare una volta sola i due array per sequenza, indicizzati per posizione. A 500.000 posizioni sono **2,208 GB** di payload e a 750.000 **3,312 GB** (GB decimali). Metadati, prompt campionati, indici, test fuori dominio e piccoli scarti di bordo sono aggiuntivi. Obiettivo 750.000 posizioni, tetto **5.000.000.000 byte** per dati locali del progetto, inclusi cache di campionamento e shard temporanei. Limitare la cache e controllare i byte prima di ogni scrittura. Chiudere anticipatamente nell’intervallo 2–5 GB se serve. Shard binari a dimensione limitata, leggibili con memory mapping, manifest con conteggi e checksum. In v1 bastano gli ID per la loss multi-label.

## 3. Sequenza degli esperimenti

1. **Qualificare il collector su 10.000 posizioni.** Usare il target greedy con NextN diagnostico a profondità uno, una sola sequenza per volta e una richiesta per dominio almeno. Confrontare con una corsa indipendente sulle stesse sequenze e configurazione: token commessi e ID top-8 identici, 40 layer completi, ID in 0–255, assenza di duplicati e hidden finiti. Verificare su posizioni nominate che la proiezione della feature FP32 riproduca la proposta registrata, quantificare lo scarto fra la feature FP32 e la sua copia serializzata in FP16, e provare esplicitamente casi di accordo, disaccordo e fine sequenza. Riportare posizioni valide/s, spazio effettivo e stima di durata per il corpus intero.
2. **Stimare il margine del prefetch.** Usare gli stessi eventi per un replay causale con esperti ideali e scadenze a partire dall’istante in cui il vero hidden è disponibile. Usare come primo scenario 4 GiB di cache esperti GPU e 8 GiB RAM. Misurare i byte e i tempi di trasferimento sul profilo locale per stimare quanti miss arriverebbero in tempo. Confrontare con `recent128` e `decay64`, già misurate nel repository. Se i primi quattro layer lasciano troppo poco tempo, provare gruppi successivi prima di estendere la raccolta. Il replay esistente stima byte e hit; per le scadenze servono tempi di disponibilità e domanda. [Replay esistente](../../tests/qwen4_expert_policy_replay.py) · [Baseline di cache locale](../performance/qwen4-35b/expert-cache.md)
3. **Raccogliere e allenare offline.** Se il pilota passa, completare gli shard e congelare il manifest. Il trainer deve poter completare un’epoca con soli shard, PyTorch e accesso ai GGUF disabilitato. Confrontare una proiezione lineare con `Linear(2048,128) → SiLU → Linear(128,4×256)`, circa 393 mila pesi più bias. Creare le maschere multi-hot nel minibatch, usare `BCEWithLogitsLoss` e AdamW. Primo budget di tre epoche, selezione del checkpoint su validation. Confrontare con frequenze per layer sul train, ultimo routing disponibile e frequenze condizionate al token già noto.
4. **Decidere sul test congelato.** Misurare recall@8/10/12 per layer e dominio, distinguendo proposte corrette ed errate. Primaria: recall@10 a `t+2`. Per procedere, chiedere un miglioramento sulla migliore baseline con intervallo bootstrap appaiato al 95% per sequenza sopra zero e meno byte richiesti in ritardo nel replay a parità di budget. Registrare byte inutili e copertura dei miss. Come limite iniziale di overfetch proponiamo +15% di byte SSD rispetto alla cache di riferimento. Se questi criteri non sono soddisfatti, riportare il risultato e fermarsi prima dell’integrazione.
5. **Solo dopo il risultato offline, qualificare il runtime.** Provare il sidecar come suggerimento di prefetch con limiti di byte in volo. A/B sullo stesso MTP, stessa cache e stessi prompt, includendo rifiuti, cache fredda e calda. Confrontare anche il target-only attualmente supportato. Verificare in modo indipendente token greedy, routing e gate numerici esistenti. Misurare separatamente prefill, tempo per token in decode, latenza p50/p95 di richiesta, attesa SSD, traffico PCIe e costo della testa. Soltanto questo confronto può stabilire il guadagno end-to-end.
