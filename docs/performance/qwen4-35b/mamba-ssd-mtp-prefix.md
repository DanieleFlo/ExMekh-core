# Qwen4-35B Q8_0 · Lunghezza della verifica MTP

[Checklist M4.1](mamba-ssd-checklist.md#m41--scelta-sequenziale-delle-proposte-prima-del-verificatore) · Base ExMekh `3a0373fa12b43eff3e79eb0375048ca7bd437ca6` · [Misure precedenti](mamba-ssd-plan-experiments-20261227.md#richieste-libere-di-codice-e-prosa)

## Audit prima di modificare la decisione

Su codice, 2 e 3 righe richiedevano 130,28 e 126,08 ms per conferma. Su prosa 88,84 e 91,83. Nel task con strumenti 109 accettazioni su 118 verifiche coesistevano con +7,51% di H2D rispetto ad A. L’accettazione da sola trascura il costo del lotto. Le prove precedenti hanno anche misurato un vantaggio della deduplicazione dei pesi di una stessa proiezione. [Contatori e limiti](mamba-ssd-traffic-review.md).

- Qwen `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`, [confronto dei 32 tensori](mamba-ssd-live-qualification.md#riesame-del-drafter-ufficiale). Si usa il NextN incorporato, il percorso locale del 35B non carica il sidecar.
- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`, router e maschere ricorrenti. Softmax in float, top-k del router e ritorno al dtype del trunk invariati. Il forward pubblico del trunk non è un oracle NextN. Riferimento anche al [router aggiornato](https://github.com/huggingface/transformers/blob/6368664fd8ed7853c222ca878bb3210842a905a2/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py).
- Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`, `engine/src/core/{mtp,verify}.cpp`, `engine/src/prefill/moe_fused_iq.cu`, `engine/include/strata/prefill/routed_stream.hpp`. Utili il limite alle proposte, il commit del solo prefisso e la disponibilità legata agli eventi. Le dimensioni delle finestre e le scorciatoie di commit CUDA dipendono da geometria e backend. Nessun trapianto del percorso IQ o delle regole di quantizzazione.
- antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12`, `ds4.c:qwen4_spec_depth` e `ds4_cuda.cu:cuda_model_stage_read_from`. Finestra di successi e lettura dei pesi sono due segnali distinti. La politica a finestra ignora l’unione delle route prevista.
- llama.cpp/ggml `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec`, `src/models/qwen4exp.cpp:graph_mtp`, `common/speculative.cpp`, `tools/server/server-context.cpp:get_n_draft_max`, `ggml/src/ggml-cuda/{ggml-cuda.cu,mmq.cuh}`, `tests/test-backend-ops.cpp:test_mul_mat_id`. Conservare il limite dato da contesto e token residui e gli indici dei consumatori, senza modificare gli arrotondamenti MMQ. Il minimo di probabilità del drafter non misura il tempo di servizio delle cache ExMekh. [Inventario degli snapshot](../../../.test-tmp/q4-perf-audit-6t1kgab0/upstream.json).
- In `ds4.c:qwen4_graph_mtp_steps_inner` si salva una feature alla frontiera precedente. `ds4_session_qwen4_spec_cycle_inner` sceglie la larghezza **prima** che `qwen4_mamba_decode_begin` avvii una nuova previsione. Il worker corrente comprime 120 passi in 15 blocchi scontati, impossibili da interpretare come probabilità condizionate del singolo draft. Il secondo draft ricorsivo non aggiunge una feature. La nuova scelta leggerà solo un risultato già pubblicato per la stessa storia. Il costo del primo draft è già sostenuto. La catena successiva può essere differita fino alla scelta. Nessuna attesa sul worker. I router reali si conoscono solo durante il forward.
- `ds4_qwen4_cuda.cuh:stage_experts_tiered` con `DS4_QWEN4_STAGE_DEDUP=1` condivide le copie all’interno del gruppo. `ds4_qwen4_reuse.cuh` può promuovere una tripletta durante il forward. Una fotografia prima della verifica resta una stima. I byte letti da file possono essere in page cache. La disponibilità degli slot non misura il completamento DMA.

## Regola da provare

Per la proposta i, prevedere qᵢ = P(accettata | 1…i−1 accettate, informazioni precedenti). S₀=1, Sᵢ=Sᵢ₋₁qᵢ e Nₖ=1+Σᵢ₌₁…ₖ Sᵢ. Un verificatore a blocchi paga anche il lavoro sulle righe rifiutate. Perciò il costo Cₖ di tutte le righe include verifica, lancio della catena, ripristino e aggiornamento NextN. Confrontare Cₖ/Nₖ. L’estensione i è vantaggiosa se qᵢ > (Cᵢ−Cᵢ₋₁) Nᵢ₋₁ / (Cᵢ₋₁ Sᵢ₋₁). Aggiungere un margine di costo e fermarsi alla prima violazione. Una soglia sopra 1 impone lo stop. La regola marginale può perdere un vantaggio cumulativo se il costo non è convesso. Confrontare il minimo su tutti i prefissi in replay.

Per ogni layer ed esperto stimare la probabilità di uso p dal softmax Mamba con l’approssimazione di otto estrazioni. Il contributo marginale alla riga i è pᵢ ∏ⱼ<ᵢ(1−pⱼ). Sommarlo sui byte di ciascuna proiezione assente in VRAM e separare i byte senza copia RAM. L’indipendenza fra righe va controllata sui trasferimenti osservati. La sola presenza nel token precedente non certifica residenza. Nessun taglio ai ranghi 32/64/90.

[SpecDec++](https://arxiv.org/abs/2405.19715) motiva la probabilità condizionata e la soglia, [DISCO](https://arxiv.org/abs/2405.04304) la lunghezza variabile e [SP-MoE](https://arxiv.org/abs/2510.10302v3) la contesa da offload. [AcceptMoE](https://arxiv.org/abs/2608.02989) distingue impegno, unione degli esperti e traffico. Restringere il routing come in [MoE-Spec](https://arxiv.org/abs/2602.16052) cambierebbe la semantica del modello. Qui si sceglie solo quante righe inviare. Nessuna velocità pubblicata è trasferita ai risultati locali.

## Primo confronto e audit del rallentamento

Ambiente della [prima serie](../../../.test-tmp/mtp-prefix-20261228/paired/setup.json), server SHA-256 `6c72ce7952fcafbf69d596d6ca869e7e9473ca988bae1d0f2ca8af8e15174993`, CLI `f9c6cf3dfe550f7db43cbcf2172c832f52724839614218bdad7936e303be7ffc`. Su RTX 3090, quota esperti 10.390 MiB, contesto 8.192, chunk 256, stride 32. Worker SSD-L già avviato anche per i controlli, server nuovo e pagine Linux dei due shard fredde prima del codice. Segue prosa e poi inventario con tre richieste sul medesimo processo. CPU e contratti verdi. [Gate esterno Q8 e QSA](../../../.test-tmp/mtp-prefix-20261228/first-gate.log) eseguito con `--no-mtp`, quindi per le variazioni di larghezza serve anche il confronto HTTP.

Medie di due ordini inversi. Codice e prosa usano 95 intervalli HTTP successivi al primo token. I tool aggregano i 103 token delle due richieste con chiamate divisi per i rispettivi secondi di decode del server. I secondi di inventario includono prefill, strumenti e DONE. Il decode totale include tutte e cinque le richieste. [CSV](../../../.test-tmp/mtp-prefix-20261228/paired.csv) · [Decisioni e calibrazione](../../../.test-tmp/mtp-prefix-20261228/predictions.json)

| Modalità | Codice t/s | Prosa t/s | Tool t/s | Inventario s | Decode totale s | H2D generazione GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 7,50 | 10,86 | 10,60 | 34,55 | 31,45 | 45,98 |
| B | 7,62 | 11,24 | 10,65 | 35,16 | 30,90 | 50,00 |
| C a una proposta | 7,66 | 11,17 | 10,49 | 34,94 | 31,04 | 49,61 |
| C con adattivo precedente | 7,59 | 11,32 | 10,82 | 34,57 | 30,74 | 49,54 |
| Beta | 7,14 | 11,08 | 9,87 | 35,55 | 32,62 | 49,97 |
| Logistica | 7,23 | 11,11 | 9,72 | 35,83 | 32,59 | 49,96 |

Dodici firme identiche `eb6b877900d89856540ddfc2beb5d2d495de6f18731232bf3e6ecc66bd48d02e`. Ogni file verifica ALDER 50, BIRCH 42 e totale 92. I delta H2D di processo, fasi e richieste tornano al byte. I candidati includono il costo della traccia. La prima versione è respinta per l’uso automatico. In isolamento l’output dei 15 blocchi resta bit-identico, l’errore assoluto massimo di inclusione rispetto alla formula in double è 4,66·10⁻⁸. Il worker impiega 2,37 → 2,88 ms mediani per chiamata su 32 coppie. [Prova su input identico e richiesta troncata](../../../.test-tmp/mtp-prefix-20261228/isolated.log).

### Secondo riesame prima del candidato prudente

Il primo ciclo a due proposte su codice costa 571,77 ms mentre il primo senza proposta ne costa 94,75. A posizione 71 il rapporto impone una soglia di 1,41. A ogni ciclo saltato il primo stimatore conserva poche etichette, con un campione distorto dal riscaldamento. Nei tool entrambi i metodi scelgono zero proposte in 91/97 cicli in ciascun ordine. In prosa la previsione media di 458 MB per ciclo supera nettamente i 245 MB effettivi, che includono anche NextN. Il modello indipendente sovrastima l’unione o assegna massa eccessiva ai miss. L’assenza di aggiornamenti prevale sul costo della decisione di circa 0,7–0,9 ms. Un singolo ciclo non identifica un effetto causale del supporto di memoria.

Ho riesaminato gli snapshot per questa differenza. In Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `modeling_qwen4_moe.py:718–720`, la top-k osservata segue il router effettivo. In Strata `3f72fa282604d2405e00a73c928c5076bc0c0df0`, `engine/src/core/mtp.cpp:2001` e `verify.cpp:5893`, limite di draft e n_keep sono distinti e il formato IQ del prefill resta inapplicabile. In antirez/ds4 `68112aaa8e8edefd8657d7f7a648c8f98666ed12`, `ds4.c:78135–78184`, si osserva il primo draft a entrambe le profondità. In llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec`, `common/speculative.cpp:423,873,1353` confronta la fiducia del drafter con p_min. Il nostro argmax GPU non restituisce tale probabilità. Ho ricontrollato `src/models/qwen4exp.cpp:590`, il dispatch GGML_OP_MUL_MAT_ID e test_mul_mat_id. Nessuno misura il valore di una proposta ignorata. Il [ledger locale](mamba-ssd-traffic-review.md) separa il sovraccosto NextN dal riuso e avverte della componente PCIe.

Prossimo test su richieste disgiunte. Tenere una proposta come riferimento durante il riscaldamento, campionare un’alternativa quando il tasso giustifica il costo, tornare periodicamente alla prima per nuove etichette. Pesare l’incertezza del tempo di servizio prima di lasciare il riferimento. Riutilizzare l’argmax già calcolato sul token iniziale per aggiornare la prima probabilità greedy anche se la seconda riga è stata esclusa. Sotto callback il campione rimane censurato per evitare un secondo consumo del sampler. [BanditSpec](https://proceedings.mlr.press/v267/hou25h.html) motiva l’esplorazione limitata. [Not-a-Bandit](https://arxiv.org/abs/2510.20064) motiva l’uso di feedback osservabile senza ulteriori forward. Le garanzie di questi lavori richiedono ipotesi diverse. Lasciare inalterati i kernel, il routing e il sampler.

## Riproduzione e condizioni della politica

Il ramo è sperimentale, con `--qwen4-35b-mtp-experimental` e la configurazione GPU di C. Nessuna variazione al percorso del router, ai pesi Q8_0 o al checkpoint SSD-L. Il servizio GPU e il server vanno aggiornati insieme. Il nuovo protocollo `DS4GPU3` aggiunge 35 × 40 × 256 probabilità FP32 per chiamata di decode. Permette di interrogare i passi a età 0…32, con spazio per la riga iniziale e le due successive. Le 15 fasce di riuso mantengono tutti i 120 passi. Per il prefill resta `DS4GPU2`, per il decode convenzionale `DS4GPU1`.

La prima scelta utile segue la pubblicazione asincrona. In particolare la prima previsione dopo un prompt può dipendere solo dalle route pregresse. Le successive usano le feature NextN disponibili alla loro origine. Non si presume che la rete abbia osservato ogni draft della catena. Un worker lento o assente, una posizione oltre l’orizzonte o una cache senza mappa stabile lasciano una proposta nella modalità sperimentale quando legalmente disponibile. La doppia area CPU delle probabilità richiede 2.867.200 byte quando la memoria disponibile lo consente. Al reset si scartano storia e stime. Al prolungamento del prompt si invalida la posizione della previsione. I contatori e i pesi online appartengono alla sessione e non sono parte del payload persistente.

```sh
export DS4_QWEN4_MAMBA_REUSE=1 DS4_QWEN4_STAGE_DEDUP=1
export DS4_QWEN4_MAMBA_DECODE_STRIDE=32 DS4_QWEN4_MTP_DEPTH=0
export DS4_QWEN4_MTP_PREFIX=guarded DS4_QWEN4_MTP_PREFIX_MARGIN=0
export DS4_QWEN4_MTP_PREFIX_TRACE=1
```

Questo blocco completa il profilo C già configurato con cache a livelli, politica stable, socket e pack. `beta` usa uno stimatore Beta con prior uniforme e decadimento 0,97. `logistic` aggiunge una correzione logistica online alle log-odds di Beta. Intercetta, successo recente, sovrapposizione con l’ultima route e frazioni dei byte marginali e da file sono i cinque ingressi. I due modelli hanno una testa per ciascuna proposta e uno stato distinto per callback. Il margine fra 0 e 1 si applica al tempo, non direttamente alla probabilità. Per il comportamento precedente rimuovere `DS4_QWEN4_MTP_PREFIX`. Le profondità fisse 2 e 3 hanno precedenza. Campionamento a temperatura positiva e batch multisessione conservano la scelta precedente. Le misure riguardano il percorso greedy seriale.

Con `guarded` si usano inizialmente sei osservazioni a una proposta. Le bande euristiche di q₁ sotto 0,70 e sopra 0,80 permettono rispettivamente una prova più corta o più lunga. Tre misure iniziali dell’alternativa, poi aggiornamento dopo 24 cicli se ancora plausibile. Al massimo tre scelte consecutive fuori dal riferimento. L’alternativa viene penalizzata di una stima dell’errore standard del suo tempo. In caso di k=0 si confronta il primo draft già calcolato con l’argmax appena ottenuto dalla riga obbligatoria. Questa osservazione è registrata come `shadow`, senza aumentare i token confermati. I callback non generano etichette shadow. Le soglie 0,70 e 0,80 servono a limitare le esplorazioni e non rappresentano un ottimo statistico.

La previsione online dei costi parte dalla media mobile del tempo di ciclo per k. Corregge il valore corrente in base ai rapporti fra byte attesi e medie storiche di quella larghezza. La componente attribuita alla lettura usa l’attesa osservata dal thread, il resto comprende copie e calcolo. La correzione è dimezzata e limitata al 50% per tenere conto della sovrapposizione. La regressione non negativa separata nel programma di calibrazione permette di controllare quanto siano utili i byte previsti. I coefficienti in ms/MB sono costi effettivi per la sessione e non una misura fisica di ciascun SSD. Il replay usa i soli cicli con tutte le proposte legali inviate. Le righe più corte pagherebbero un tempo stimato. Questa selezione può introdurre un bias e non simula l’evoluzione successiva di KV o residenza.

### Comandi e prove

Dalla radice del worktree, con l’interprete del training per il test GPU, usare il checkpoint SSD-L congelato identificato nel [manifest](../../../.test-tmp/q4-plan-urnynefh/revisions.json). [Build CUDA](../../../.test-tmp/mtp-prefix-20261228/build-cuda.json) · [Link locale](../../../.test-tmp/mtp-prefix-20261228/build-host.json) · [Script di prova](../../../.test-tmp/mtp-prefix-20261228/validation.py)

```sh
make test-qwen4-mtp-prefix test-qwen4-reuse-gap test-memory-policy-contracts test-memory-policy-matrix test-qwen4-reclaim-plan test-qwen-image-cache-budget
python3 -B -m unittest tests.test_qwen4_mtp_prefix_report tests.test_bench_qwen4_mamba_live
python3 -B tests/qwen4_mtp_prefix_gpu.py --checkpoint "$SSD_L"
D=.test-tmp/mtp-prefix-20261228
python3 -B tests/test_qwen4_35b_live.py --ds4 "$D/ds4" --model "$QWEN_GGUF" --sparse
python3 -B tools/qwen4_mtp_prefix_report.py "$D"/validation/guarded*/server.log
python3 -B tools/qwen4_mtp_prefix_calibrate.py --train "$D"/paired/{logistic,beta}*/server.log --validation "$D"/validation/guarded*/server.log
```

I runner di laboratorio creano directory nuove. La serie iniziale usa `live.py paired C logistic beta legacy B A A-2 B-2 legacy-2 beta-2 logistic-2 C-2` con limite 29 minuti. La validazione usa `validation.py validation A legacy guarded C C-2 guarded-2 legacy-2 A-2` con limite 20 minuti. Per ripetere scegliere nomi di directory liberi. La prima partenza del controllo `holdout` è stata interrotta prima della conclusione della richiesta di prosa. Il link era terminato dopo la lettura del vecchio hash. Nessun dato di quel tentativo entra nel confronto. `validation.py` controlla la data del gate e rilegge l’hash prima di ogni avvio. Il [test CPU delle proiezioni](../../../.test-tmp/mtp-prefix-20261228/validate-cost.py) compila la funzione host del sorgente CUDA con mappe di slot isolate, inclusi ID 255, layer distinti e triplette parziali. I test su altri backend restano `NOT_VERIFIED_ON_HARDWARE`.

## Validazione su richieste disgiunte

Server SHA-256 `509b343db27d16153437a87aebe26e6765d5d2e84bc4454068affb217387edd3`, CLI `a575f0f2c7c84a301f24997fc70c665677ca3f450a0d642c5fdee393eed28af6`. Le richieste sono un generatore Python per unire eventi già ordinati, un testo italiano sulle prenotazioni di una mostra e un ticket per aumentare i tentativi da 2 a 5 preservando gli altri campi TOML. Il test esige letture dei file, modifica, controllo indipendente e risposta DONE. Il server misura 110 token nelle tre richieste con chiamate. [Setup](../../../.test-tmp/mtp-prefix-20261228/validation/setup.json) · [Misure](../../../.test-tmp/mtp-prefix-20261228/validation.csv) · [Gate Q8](../../../.test-tmp/mtp-prefix-20261228/gate.log) · [Prove CPU](../../../.test-tmp/mtp-prefix-20261228/smoke.log)

| Modalità | TTFT codice s | Codice t/s | Prosa t/s | Tool t/s | Ticket s | Decode s | Totale s | H2D generazione GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 6,128 | 6,978 | 11,573 | 13,289 | 25,092 | 30,496 | 59,820 | 41,729 |
| C a una proposta | 6,150 | 7,051 | 10,359 | 12,750 | 25,624 | 31,576 | 61,005 | 46,348 |
| C con adattivo precedente | 5,990 | 7,280 | 10,531 | 12,785 | 25,618 | 30,995 | 60,315 | 46,402 |
| C prudente | 6,194 | 7,289 | 10,267 | 12,429 | 25,899 | 31,438 | 60,893 | 46,089 |

La firma dei testi, degli argomenti e delle terminazioni coincide negli otto casi, SHA-256 `9f00109d95953686b78695d4d249c4b7aab7c2fbeec584bda05385ac5a993fad`. Il TOML è stato controllato separatamente. La TTFT in tabella parte dall’invio HTTP. Il totale somma avvio server, codice, prosa e ticket, escludendo l’avvio del worker persistente, l’evizione delle pagine e la chiusura. Le due serie richiedono rispettivamente circa 14 e 8 minuti. Nessun test a 128K o 256K in queste serie.

**Decisione.** Tenere le tre politiche opzionali. Rispetto a C fisso, la prudente guadagna 3,37% in codice, perde 0,89% in prosa e 2,52% nelle tool call. Il ticket richiede 0,275 s in più. Il traffico degli esperti in generazione diminuisce dello 0,56% e il tempo dell’intera sequenza dello 0,18%. Il precedente adattivo resta più rapido in media sulla sequenza. A ha il minor tempo totale medio e usa meno byte. Due ordini e un solo prompt per categoria lasciano molta incertezza, in particolare a freddo. Il risultato non giustifica una promozione generale.

### Copertura, probabilità e costi

Nei due ordini `guarded` decide su 387 cicli, di cui 68 esplorativi. La scelta costa 0,740 ms mediani e 0,975 ms al p95. 106 proposte greedy escluse hanno un’etichetta osservata a posteriori. In nessun ciclo a k inferiore a 2 risulta tempo speso nella catena ricorsiva. Le richieste con cap insufficiente, parent discordante o previsione non pronta possono mancare nelle tracce di decisione. Il benchmark HTTP comprende anche quelle. [Distribuzioni per richiesta e decili](../../../.test-tmp/mtp-prefix-20261228/validation-predictions.json)

| Carico | k=0 | k=1 | k=2 | Prima corretta / osservata | Brier prima | ms per conferma nei cicli tracciati |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Codice | 8 | 86 | 6 | 86/100 | 0,1366 | 137,62 |
| Prosa | 98 | 61 | 0 | 91/159 | 0,2583 | 97,07 |
| Tool | 30 | 98 | 0 | 88/98 | 0,1147 | 79,69 |

Il secondo draft ha sei etichette su codice, tutte positive. Campione troppo piccolo per concludere. Per la logistica del primo confronto il Brier del primo draft è 0,1612 su codice, 0,1917 in prosa e 0,3075 nei tool. Per Beta è 0,1764, 0,1898 e 0,2904. I carichi e le politiche di esposizione cambiano, quindi non si può usare la differenza di Brier fra serie come stima di accelerazione.

[Copertura delle feature per posizione](../../../.test-tmp/mtp-prefix-20261228/feature-coverage.csv). Associando origine = posizione − età alla previsione pubblicata nella stessa richiesta, 167/259 decisioni libere e 30/128 con tool dipendono da una previsione con almeno una feature MTP. Le altre usano la storia delle route. Il controllo dei dati di training a `b21009b43dcf52a0a16acd2d094d5d559b67ce68`, `mtp_training/routing120/{data.py:Slab.inputs,train.py:104,metrics.py:171}`, conferma che il passo +1 segue l’ultima route osservata. L’età massima misurata è 32. Il ritardo di pubblicazione e le frequenti riprese delle richieste tool riducono la copertura. La priorità successiva è misurare un aggiornamento dopo il primo vero stato NextN, evitando sincronizzazioni. L’età e il tipo di richiesta sono confondenti per qualsiasi confronto con o senza feature.

[Calibrazione indipendente](../../../.test-tmp/mtp-prefix-20261228/calibration.json). Addestramento sulle quattro tracce Beta e logistica della prima serie e validazione sulle due tracce prudenti. Il costo dei byte previsti riduce l’errore assoluto medio della stima del ciclo libero a una proposta da 65,75 a 54,96 ms su 147 casi. Nei tool a una proposta peggiora da 44,74 a 51,92 ms su 98 casi. Nei tool le stime medie di circa 598 MB/ciclo superano i 270 MB osservati, incluso NextN. Gli esperti di due token adiacenti sono correlati e la probabilità di inclusione approssimata non è calibrata sui miss. Il conteggio esatto delle proiezioni in una mappa nota non elimina questi errori.

Margini di costo 0, 1, 2, 3, 5 e 10% risultano a pari merito sulle 42 osservazioni libere e 24 con tool interamente valutabili in addestramento. L’algoritmo restituisce il primo minimo, zero. Anche il minimo globale e lo stop marginale coincidono su 9 casi liberi e 98 con tool in validazione. Non emerge una soglia univoca. Il replay propone k=0 su 93/98 cicli tool pur avendo osservato 88 primi draft corretti. Un controllo sperimentale di tutte le larghezze a parità di stato è necessario per stimare il reale valore economico di queste decisioni.

## Chiusura

[Hash degli input di compilazione](../../../.test-tmp/mtp-prefix-20261228/source-manifest.json) · [Riepilogo e hash delle misure](../../../.test-tmp/mtp-prefix-20261228/final-summary.txt) · [Controlli CPU](../../../.test-tmp/mtp-prefix-20261228/cpu.log). Revisione di partenza e file del worktree sono distinti. Nel binario di laboratorio era presente anche la guardia preesistente per la testa di prefill, che rimane fuori dalla modifica M4.1. Le teste lunghe erano disattivate in tutte le configurazioni. Per ricreare gli eseguibili temporanei usare `python3 -B "$D/build.py" cuda` e `python3 -B "$D/build.py" host` con gli oggetti restanti della build CUDA disponibili. Il confronto non modifica i binari operativi del worktree. L’hash del link può dipendere dalla toolchain e dai percorsi di build.
