# Qwen4 Q8_0 · Dove la previsione riduce i trasferimenti

26 dicembre 2026 · [Piano operativo](mamba-ssd-checklist.md) · [Misure HTTP](mamba-ssd-live-qualification.md#chiusura-della-matrice-estesa) · [Risultati del replay](../../../.test-tmp/mamba-traffic-czfpxbtk/comparisons.csv)

**La previsione ha già ridotto il traffico rispetto a MTP. Il risparmio è concentrato nel prefill.** Con la stessa quota a 128K, su 99,774 GB risparmiati rispetto a MTP, 99,078 GB vengono dal prefill e 0,696 GB dalla generazione. Per accelerare il decode conviene verificare quanto Mamba può fare anche senza il costo del drafter.

## Confronti corretti

A significa Qwen4 da solo, B Qwen4 con MTP e C Qwen4 con MTP e Mamba SSD-L su GPU. Un processo per configurazione, inventario a freddo, inventario a caldo e prosa finale. Le cinque righe hanno 336 token emessi ciascuna. All’interno dello stesso contesto coincidono testo, chiamate, argomenti, motivi di arresto e conteggi dei token per richiesta. GB e MB decimali. Sono byte degli esperti contabilizzati dal motore, esclusi KV, attivazioni, IPC e altri pesi. Il contatore non misura direttamente i pacchetti sul bus.

| Contesto e quota esperti | Braccio | Prefill GB | Generazione GB | Totale GB | Generazione MB/token | Decode tool caldo t/s | Prosa calda t/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128K, 10.390 MiB | A | 2.009,94 | 73,60 | 2.083,54 | 219,05 | 7,43 | 10,45 |
| 128K, 10.390 MiB | B | 2.030,21 | 81,42 | 2.111,64 | 242,34 | 7,20 | 9,96 |
| 128K, 10.390 MiB | C | 1.931,13 | 80,73 | 2.011,86 | 240,26 | 7,12 | 10,13 |
| 256K, automatica | B | 3.315,98 | 49,21 | 3.365,19 | 146,47 | 8,65 | 12,96 |
| 256K, automatica | C | 2.990,84 | 48,21 | 3.039,05 | 143,49 | 9,30 | 13,31 |

- **Effetto MTP a 128K, B/A.** Il traffico di generazione aumenta del 10,63%. I log di collocamento iniziale riportano 3.240 esperti distribuiti su 40 layer in A e 3.239 su 41 in B e C. Il costo della proposta, le righe aggiuntive verificate e lo spazio dedicato al layer MTP sono cause da separare. I contatori attuali le aggregano.
- **Effetto del percorso predittivo a 128K, C/B.** Prefill −4,88%, generazione −0,86%, totale −4,72%. Il tempo dell’inventario scende del 2,95% a freddo e del 3,13% a caldo. Il decode tool caldo perde 0,08 t/s. Questo confronto include anche il cambio di politica della cache. Per isolare il valore dei punteggi serve K, il controllo basato sulle frequenze storiche, con lo stesso limite di sostituzioni e costi di esecuzione misurati separatamente.
- **Bilancio a 128K, C/A.** Il totale scende del 3,44%, ma il decode richiede ancora il 9,68% in più. Per raggiungere A sui soli byte di generazione, C dovrebbe risparmiare un altro 8,83% dei propri byte. Equivale in media a 21,21 MB per token, circa 6,35 triplette Q8_0 da 3.342.336 byte. La parità dei byte non garantisce la parità del tempo.
- **A 256K, C/B.** Prefill −9,81% circa, generazione −2,04% circa, totale −9,69%. B ha 13,01 GiB di picco esperti e C 13,04. Manca A. A 128K automatico la replica di B con prosa manca, quindi i suoi 208 token non vengono confrontati con i 336 degli altri bracci per attribuire un effetto di generazione.

### Correzione del conteggio

Nel [registro per processo](../../../.test-tmp/mamba-traffic-czfpxbtk/long.csv) ho verificato per tutte e nove le celle che la somma dei primi valori di `Qwen reuse traffic` per prefill, decode e MTP coincide al byte con `Qwen RAM cache ... h2d_bytes`. I secondi valori sono sottoinsiemi di ricariche. In tutte le sette celle B/C la differenza tra il totale e la somma di `Qwen request tiers ... expert_H2D_bytes` è esattamente il valore MTP. In entrambe le celle A la differenza è zero. Questa è una lacuna di attribuzione. Sommare di nuovo MTP al totale di processo conterebbe due volte gli stessi byte.

Il codice a `2e4d6c44ad876f8b566da98513844cf4375baef4` spiega la differenza. In [ds4_server.c](../../../ds4_server.c#L15235) le statistiche esclusive sono accumulate fra ingresso e uscita da `server_inference_lock`. Il percorso a [token singolo](../../../ds4_server.c#L20600) usa la coppia. Le chiamate di [verifica vincolata](../../../ds4_server.c#L22689) e [campionamento speculativo](../../../ds4_server.c#L22730) sono dirette. [ds4.c](../../../ds4.c#L81242) attribuisce l’intero ciclo al carico MTP. [expert_transfer](../../../ds4_qwen4_cuda.cuh#L2417) aggiorna il totale globale e quello per fase. Il riscontro riguarda questi processi seriali con statistiche attive. I contatori di chiusura condividono la stessa origine.

Per i prossimi test, misurare i delta di tutte le chiamate speculative, compresi ritorni anticipati ed errori. Usare l’attribuzione esistente dei batch condivisi, evitare doppi conteggi e nuove sincronizzazioni. Controllare separatamente KV e letture da file. Per le misure esistenti conservare le singole latenze e i totali di processo, senza ripartire i byte MTP fra strumenti e prosa per proporzione. Il 98,09% dei byte di generazione di C a quota fissa riguarda offset già visti dal processo. Una ricarica può essere obbligatoria se nel frattempo lo spazio era necessario ad altri esperti.

## Perché una previsione esatta può aumentare il traffico

Con un posto in VRAM, X residente e richieste X, Y, X, servire Y in uno spazio temporaneo costa una copia di Y. Se il sistema assegna a Y il posto stabile di X, alla terza richiesta ricopia anche X. Conoscere correttamente Y è utile se si decide anche quanto a lungo tenere X. Anticipare una copia richiesta sposta il momento del trasferimento. Per risparmiare byte occorre evitare una seconda copia, rendere persistente il peso giusto o servire più richieste con la stessa copia.

In [expert_reuse_apply](../../../ds4_qwen4_reuse.cuh#L3) l’ammissione normale richiede un esperto domandato, assente in VRAM e completo in RAM. La vittima deve essere sostituibile, fuori dalla domanda corrente e dalla metà protetta della quota. Una promozione riuscita chiude il layer per l’origine corrente. A stride 32 può quindi esaurire l’unica scelta all’inizio della finestra. Nelle nove celle il contatore `ahead_bytes` del prefill è zero. Il profilo C abilita il riuso e lascia disattivato lo [staging predittivo GPU](../../../ds4.c#L61573). Qui il miglioramento è compatibile con la ritenzione. Non dimostra un vantaggio del prefetch massivo.

Tre verifiche per orientare lo sviluppo.

1. Sul testo breve da 320 token, Mamba con sole route e MTP spento riduce il decode da 46,645 a 45,347 GB (−2,78%). Con MTP il risparmio è −1,39% rispetto a B. Rispetto allo score storico K nello stesso percorso è −1,18% e il tempo non migliora in modo chiaro. [Coppie brevi](../../../.test-tmp/mamba-traffic-czfpxbtk/short.csv) · [Latenze](mamba-ssd-followup.md#matrice-live-di-partenza-e-decisioni-sui-pilot).
2. L’esperimento senza limite ha portato il decode da 55,25 a 86,06 GB. [Il flag REUSE_ALL](../../../ds4_qwen4_cuda.cuh#L2839) cambia anche la gestione dei miss che restano in staging attraverso `reuse_managed_layer` e [expert_cache_get](../../../ds4_qwen4_cuda.cuh#L2567). Verificare quale guardia si attiva con la policy stable. Non attribuire l’intero peggioramento al numero di promozioni senza isolare questa differenza. [Risultati](mamba-ssd-followup.md#residenza-e-trasferimenti-nel-verifier).
3. La [deduplicazione del verifier](mamba-ssd-followup.md) risparmia il 2,3% dei byte in due coppie, con latenza variabile. Verificarla separatamente. Una previsione più precisa non elimina due richieste della stessa proiezione nello stesso gruppo.

## Replay a pari capacità

Ho confrontato gli stessi 512 token successivi a 201 token di storia, raggruppati a coppie, su 40 layer. Ad ogni origine di 32 token, SSD-L riceve le route già osservate e le feature della prima profondità sugli ultimi 51 passi. Il controllo storico usa il prior e due decadimenti della frequenza come [qwen4_mamba_score_classic](../../../ds4_qwen4_mamba_observe.inc#L369). Gli score di entrambe le politiche considerano 256 esperti e 120 passi raggruppati per otto. Nessun taglio a 90. Si avvia la cache con lo stesso ordinamento dello storico dei primi 201 token, si protegge metà della quota e si richiede `valore entrante > 1,10 × valore vittima + 0,05`. Ammesso al massimo un cambio per layer e coppia, solo per una tripletta richiesta. Il tetto per origine varia fra 1, 2 e 4.

Le prime 8 sequenze di validazione riproducono i 32 conteggi di miss e sostituzioni del replay di riferimento per i due controlli e le due quote. Su 16 sequenze di test, la media al 50% di Mamba e storico cambia i miss rispetto a Mamba di −0,04% con 53 posti e +0,42% con 82. Aggiungere recenza immediata alla combinazione li aumenta dello 0,83% e dello 0,90%. Tenere distinti i due metodi rende più chiaro quando conviene la previsione.

La seconda prova usa 32 input diversi, otto da ciascuno dei file di test 21, 32, 42 e 52. Le 56 impronte degli ingressi dei due esperimenti sono distinte. Si conta una mancanza per esperto distinto, layer e coppia quando il peso serve ed è assente. I confronti sono rapporti fra somme di miss. La colonna finale conta le sequenze con meno miss usando Mamba rispetto allo storico con lo stesso tetto.

| Posti per layer | Tetto ogni 32 token | Miss storico | Miss Mamba | Mamba rispetto allo storico | Mamba rispetto al proprio tetto 1 | Vittorie |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 53 | 1 | 1.215.747 | 1.190.292 | −2,09% | riferimento | 29/32 |
| 53 | 2 | 1.141.279 | 1.107.114 | −2,99% | −6,99% | 29/32 |
| 53 | 4 | 1.095.471 | 1.034.222 | −5,59% | −13,11% | 30/32 |
| 82 | 1 | 765.868 | 739.851 | −3,40% | riferimento | 29/32 |
| 82 | 2 | 700.100 | 662.173 | −5,42% | −10,50% | 30/32 |
| 82 | 4 | 645.615 | 591.378 | −8,40% | −20,07% | 30/32 |

**Ricariche evitate e aggiunte sono entrambe reali nel replay.** Con 82 posti, passando da una a quattro promozioni Mamba, si evitano 233.150 miss ma se ne introducono 84.677. Il saldo è di 148.473 miss in meno. Con 53 posti il saldo è 271.008 − 114.938 = 156.070. A 82 posti il tetto 4 richiede 60.978 sostituzioni contro 20.136. Il costo di scegliere e proteggere le vittime può annullare il vantaggio. In confronto allo storico con tetto 4, nella sequenza più sfavorevole Mamba aumenta i miss del 4,78% a quota 82.

Se la promozione migliore è ammessa solo quando l’esperto è usato anche dalla prima riga della coppia, il vantaggio rispetto a Mamba con tetto 1 resta del 12,49% / 18,95% con 53 / 82 posti. È un motivo per provare a proteggere gli esperti del token confermato dalle scelte di un draft successivamente rifiutato. Contando due copie per un esperto mancante comune alle due righe, il vantaggio di Mamba contro lo storico a tetto 4 risulta del 6,18% / 9,07%. Questa è un’analisi di sensibilità.

**Limiti.** Il replay usa route registrate in teacher forcing, con coppie consecutive reali anziché proposte rifiutate. Assume disponibilità in RAM e triplette uniformi. Non riproduce le quote disuguali fra layer, le proiezioni parziali, la concorrenza, il costo di un’evizione, la pressione del KV o il bus. Gli input distinti non garantiscono indipendenza dei documenti. Le percentuali misurano il potenziale sui miss. Il vantaggio in token/s richiede una verifica GPU.

## Indicazioni dalla letteratura e dal codice

| Fonte | Idea applicabile | Vincolo locale |
| --- | --- | --- |
| [SpecFit](https://arxiv.org/abs/2610.15417), [EVICT](https://arxiv.org/abs/2605.00342) | Stimare il guadagno marginale per token accettato usando l’unione degli esperti mancanti. | Qui le proposte sono in catena. [Il callback vincolato](../../../ds4.c#L80989) forza profondità 2 e il profilo fissa 2. Un semplice confronto 2/3 non cambia il percorso tool. |
| [H-OPT](https://arxiv.org/abs/2612.35846), [SeqMoE](https://arxiv.org/abs/2609.12978) | Separare orizzonte della previsione, prossimo uso e profondità verificata. | La previsione SSD-L già copre 120 passi. Usare il valore residuo dopo le righe consumate. Evitare draft extra finché il costo corrente resta alto. |
| [Ferry](https://arxiv.org/abs/2612.14885), [DuoServe-MoE](https://arxiv.org/abs/2509.07379) | Misurare la finestra effettiva di sovrapposizione e scegliere una politica diversa per fase. | Nessun guadagno di compressione o di altra GPU è trasferibile automaticamente al Q8_0 su PCIe Gen4 ×2. |
| [Layered prefill](https://arxiv.org/abs/2510.08055) | Riutilizzare i pesi di un layer fra blocchi, riducendo le ricariche. | Sul modello ibrido occorre rispettare KV, attenzione causale, stato GDN, PLE e frontiere di ripristino. Serve prima la prova su due blocchi contigui da 2.048. |
| [Chłędowski et al., ICML 2021](https://proceedings.mlr.press/v139/chledowski21a.html) | Confrontare in parallelo i metadati di una politica predittiva e una tradizionale. | Passare da una disposizione fisica all’altra ha un costo. Ridurre gradualmente le nuove sostituzioni e ripristinare solo su domanda. |

Riferimenti locali per le verifiche di semantica e durata dei buffer nell’[audit del ramo](mamba-ssd-followup.md#audit-per-lintervento-di-cache). Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`. llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec`, `src/models/qwen4exp.cpp` e `ggml/src/ggml-cuda/mmq.cuh`. Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`, `engine/include/strata/prefill/routed_stream.hpp`. antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12`, `ds4_cuda.cu`. L’analisi è esterna al motore. Prima di ogni modifica alla politica o al dispatch riesaminare i relativi sorgenti e test. Routing, pesi, logits, ordine delle riduzioni e regole di accettazione restano invariati.

## Riproduzione

Base del rapporto `2e4d6c44ad876f8b566da98513844cf4375baef4`. La matrice lunga usa il binario congelato SHA-256 `9c2dfe2e9562f1beee8d5598d91ae2a7ed631ff08297a49fd49797aeb2a0dada`. I test brevi AC/BD/KD sono nella [serie precedente](mamba-ssd-followup.md#riproduzione-e-coordinamento). Nuove prove CPU con NumPy 2.5.5 e riferimento nativo SSD-L. Esecuzione dalla radice del worktree di inferenza.

```bash
D=.test-tmp/mamba-traffic-czfpxbtk
P=/home/daniele/ds4/.test-tmp/mtp-training-20261213/.venv/bin/python
export PYTHONPATH="/mnt/c/Users/danie/.codex/worktrees/qwen4-mtp-expert-prediction/ds4/mtp_training:$PWD/tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B "$D/reconcile.py"
"$P" -B "$D/replay.py"
"$P" -B "$D/repeat.py"
python3 -B "$D/check.py"
sha256sum -c "$D/sha256.txt"
```

[Script e dati locali](../../../.test-tmp/mamba-traffic-czfpxbtk/) · [Confronti](../../../.test-tmp/mamba-traffic-czfpxbtk/comparisons.csv) · [Manifest SHA-256](../../../.test-tmp/mamba-traffic-czfpxbtk/sha256.txt) con impronta `bb0ad85e1b2128d1b66fcb6f13b45c133eca0f488bf6c484e17bbecb8a490867`. Circa 167 kB di evidenza, senza nuove copie dei pesi o delle tracce. Nessun nuovo benchmark GPU.
