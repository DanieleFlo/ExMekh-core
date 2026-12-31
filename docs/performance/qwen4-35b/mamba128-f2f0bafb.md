# Costo delle promozioni di esperti con 128 Ki token di contesto

## Diagnosi e confronto prima dell'intervento

Base `f2f0bafbc767ac78c009b2ba769cf2028bf86a02`. Il confronto
[di qualifica](mamba-qualify-b42df693.md) usa la residenza fissa
(`off`), che esegue le mancanze in RAM sulla CPU, come controllo.
Il classico che aggiorna le stime di frequenza e recenza è un terzo
percorso. Nel [CSV precedente](mamba-decode-f90b76ae/demand.csv)
senza NextN il classico pubblica 409 e 425 triplette, Mamba 440 e
458. Sul codice i primi utilizzi sono 299 in entrambi i casi.
L'aumento rispetto al classico è 31 e 33 triplette. Il confronto
storico usava capacità 65536 e opzioni sperimentali. Tutte le nuove
misure sul modello usano capacità 131072 e frontiera 130944.

In `ds4_qwen4_mamba_observe.inc:qwen4_mamba_score_classic` il classico
accumula sempre 15 blocchi. In `ds4_qwen4_mamba.c:ds4_qwen4_mamba_reuse_window`
il percorso corto ne usa due. I punteggi non hanno la stessa scala.
`ds4_qwen4_reuse.cuh:expert_reuse_apply` ordina solo gli esperti
richiesti nella chiamata corrente e accetta il migliore sopra
1,10 volte il costo della vittima più 0,05. È possibile promuovere
anche un candidato con 0,06 se la vittima ha valore quasi nullo.
L'esperto richiesto è già servito dalla CPU. Il punteggio include
anche il blocco in corso. Il limite di un'ammissione per layer e
origine è un massimo. Chi supera più spesso il filtro paga più copie.
In `ds4_qwen4_promote.cuh:promotion_advance,promotion_exchange` una
copia preparata dopo la domanda è normalmente inviata alla visita
successiva dello stesso layer dopo il calcolo. Una selezione non è
ancora una copia né un riuso. In `ds4_qwen4_cuda.cuh:expert_demote`
una vittima senza copia RAM richiede anche il ritorno D2H.

## Fonti riesaminate per questa politica

Snapshot locali sotto `.test-tmp/q4-review-20261229/up`.

- Transformers `ade58b2e77395ce98de234af58736bef63c0245b`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextTopKRouter`
  e `tests/models/qwen4_moe/test_modeling_qwen4_moe.py`. Il router del
  target usa softmax FP32 e top-k rinormalizzato. Il punteggio di
  riuso serve solo alla residenza. Nessun cambio a logit o ID.
- Strata `233fe3b3d56092434d36943ce7128b102cda3534`,
  `engine/include/strata/prefill/routed_stream.hpp`, `routed_stream_test.cpp`
  ed `expert_cache_slot_guard_test.cpp`. Programmare solo lavoro
  ancora utile e proteggere gli slot impegnati. Il ring di prefill
  non fornisce il prezzo di scambio del decode ibrido.
- llama.cpp/ggml `3234c400b5191de9bab75da54f77ef7c700f6f34`,
  `src/models/qwen4exp.cpp`, `src/llama-moe-cache.cpp:moe_cache_lru`,
  `ggml/src/ggml-cuda/ggml-cuda.cu` e `tests/test-moe-cache-ops.cpp`.
  Frequenza con decadimento, slot protetti e copie asincrone.
  La sua statistica di frequenza non è calibrata come SSD-L.
- antirez/ds4 `18495dccf94a1f15c5e3442437dcfc01f1649859`,
  `ds4_qwen4_cuda.cuh:router`. Il router e i calcoli CUDA restano
  indipendenti dall'ammissione. Il [replay causale locale](mamba-ssd-reuse.md#replay-causale-dellammissione)
  distingue domanda corrente e futura. La [prova lunga](mamba-ssd-traffic-review.md)
  comprendeva ottimizzazioni di prefill e quote diverse.

## Ipotesi

Aggiungere un controllo classico sui medesimi due blocchi. Per il
consenso usare il solo blocco futuro +9…+16 di SSD-L e della frequenza
classica sulla stessa storia. Usare il minimo dei due valori in ingresso
e il massimo per proteggere i residenti. Richiedere un vantaggio assoluto
di almeno mezzo punto di probabilità oltre al filtro preesistente.
È un'ipotesi sperimentale, indipendente dalla GPU. Nessuna estensione
oltre il blocco valido, nessuna previsione nel prefill o anticipazione.
Verificare su identici input isolati e con logits completi e contatori
delle copie completate. Separare i byte degli esperti dai trasferimenti
di attivazioni, KV e prefill. Non promuovere su singole misure.

## Seconda verifica prima di rivedere la soglia

Con il binario di prova `d62a622f42491c7bb46747049aaea1a5cc575826f234b54488b78d9834d45104`
il margine 0,50 blocca 735/735 valutazioni in decode e 992/992 con
NextN. Si perde qualunque opportunità di sottrarre lavoro alla CPU.
Riesaminati agli stessi SHA e percorsi elencati sopra il top-k di
Transformers (righe 710–716), gli slot protetti di Strata e relativo
test, il decadimento di llama.cpp (righe 846–915 della cache), il
router ds4 (riga 2280) e il replay causale locale. Nessuno richiede
una maggioranza di probabilità su otto token. Come riferimento usare
la stessa sopravvivenza del classico per 64 estrazioni uniformi su
256 esperti, cioè 1 − (255/256)^64. Entrambi i punteggi devono superare
questo valore e soddisfare ancora il margine relativo sul residente.
È un riferimento euristico, le scelte top-k sono correlate. Solo 6 delle
207 copie SSD-L sul blocco futuro superano già 0,5 prima del costo.
Il budget di memoria resta adattivo (`ds4_qwen4_cuda.cuh:1475–1495`).
Registrare la capacità effettiva per distinguere variazioni di quota.

## Costo e stati nascosti, riesame prima del terzo intervento

Il consenso a otto posizioni lascia 26 copie con 11 primi usi e 29 con
18 primi usi in verifica. Non distingue un singolo uso da molti e non
misura la velocità del collegamento. Tornando alle revisioni sopra,
Transformers (`modeling_qwen4_moe.py:710–717`) seleziona ID distinti,
perciò ogni token può contare al massimo una volta per esperto. Anche
il router CUDA di antirez (`ds4_qwen4_cuda.cuh:515,2272`) è indipendente
da queste stime. Strata (`routed_stream.hpp:1–45` e relativo test) usa
eventi e una finestra limitata, ma i tempi della sua arena pinned non
sono trasferibili. llama.cpp (`llama-moe-cache.cpp:49–57,161–182,309`,
`ggml-cuda.cu` e test della cache) usa frequenza decaduta e clock
comune, senza stimare l'attesa ibrida locale. Il replay SSD-L locale
(righe 143–145) suggerisce il valore del miss marginale. In
`ds4_qwen4_cuda.cuh:2693–2757` il tempo host H2D accumula anche staging
e invio, ed esclude il ritorno anticipato per le promozioni.
Misurare le copie con eventi sullo stream dopo che sono già pronte,
e l'attesa CPU per coppia separatamente per fase in
`ds4_qwen4_hybrid.cuh:497–524`.

Confrontare il conteggio atteso su +9…+40 con il costo in secondi
della tripletta e delle matrici senza copia host. Confrontare anche
un HMM causale a due stati sullo stesso blocco. Nessun uso delle
route future vere nella decisione. La prima copia ammissibile è una
misura di calibrazione. Controllare separatamente il risultato numerico
e i byte. Le stime non sono una promessa di velocità.

## Verifica della calibrazione

Con il primo campione come prezzo, sulla traccia senza MTP entrambe
le nuove politiche si fermano dopo un solo scambio (3,1400 e 3,1031 GB/s).
Il rapporto non distingue un primo invio lento da un collegamento lento.
Inoltre la disponibilità fisica cambia tra i gruppi, da circa 11.660 a
12.310 slot di matrici a parità di limite nominale. Riesaminati agli SHA
iniziali Transformers (router 710–716) e ds4 (router 515,2272), che non
prescrivono la tempistica delle copie, il test Strata
`routed_stream_test.cpp:39–58` (link a costo costante simulato),
`expert_cache_slot_guard_test.cpp` e la cache llama.cpp (clock
delle mancanze a riga 309, distinto dal tempo di trasferimento).
Come per le mediane locali in `tools/bench_qwen4_mamba_live.py:355–368`,
limitare l'effetto di un campione isolato. Qui si usa la mediana delle
ultime tre copie complete. Fino a tre misure restano attivi il limite
per layer, il vincolo di domanda e la soglia uniforme sui conteggi.
Nessuna copia artificiale per la calibrazione. Ripetere con un tetto
comune, inferiore alla minima disponibilità precedente, usato solo dal
benchmark. Resta attivo il limite di sicurezza dinamico della GPU.

## Cosa determina il traffico

Con la stessa capacità nominale e lo stesso prompt, nel primo confronto
il classico a 120 token seleziona 198 scambi e ne pubblica 197.
SSD-L a 16 ne seleziona 245 e ne pubblica 241. Dei 44 caricamenti
netti in più, 11 si riflettono in primi usi aggiuntivi e 33 in copie
senza uso osservato entro il termine della misura. Non sono
necessariamente gli stessi esperti. Il 95/197 del classico e il
106/241 di SSD-L descrivono l'utilità delle copie, non l'accuratezza
globale del predittore. Un uso ripetuto conta una sola volta. Nel
percorso NextN contano anche le righe della verifica speculativa.

| Configurazione iniziale | H2D esperti in byte | Copie | Almeno un uso | Espulsione senza uso | Coppie CPU |
|---|---:|---:|---:|---:|---:|
| Stabile | 0 | 0 | 0 | 0 | 1238 |
| Classico 120 | 658440192 | 197 | 95 | 0 | 1102 |
| SSD-L 16 | 805502976 | 241 | 106 | 9 | 1144 |
| Classico 16 | 558170112 | 167 | 90 | 0 | 1093 |
| Classico +9…16 | 461242368 | 138 | 72 | 0 | 1119 |
| SSD-L +9…16 | 691863552 | 207 | 99 | 2 | 1152 |
| Consenso +9…16 | 86900736 | 26 | 11 | 0 | 1213 |
| Stabile NextN | 0 | 0 | 0 | 0 | 4803 |
| Classico 120 NextN | 815529984 | 244 | 138 | 9 | 4502 |
| SSD-L 16 NextN | 989331456 | 296 | 158 | 20 | 4493 |
| Consenso NextN | 96927744 | 29 | 18 | 0 | 4731 |

Ogni tripletta pesa **3.342.336 byte**, cioè 3,1875 MiB. Il secondo
numero in `reuse traffic` è il sottoinsieme H2D già caricato in questa
sessione, incluso il prefill (`expert_account_h2d`), e non una copia
di ritorno. I byte D2H sono rilevati dalle matrici effettivamente
accodate da `promotion_demote`. I residenti avevano già una copia
host nei confronti sopra. KV, attivazioni CPU, letture SSD e prefill
sono colonne distinte. I byte dei pesi riflettono le copie accodate
sullo stream e riconciliate con i totali della sessione completata.

Il confronto sui soli +9…16 mantiene diverso il numero di copie
anche a parità di orizzonte. Con il tetto comune di 11.252 MiB e
10.590 slot di matrici, il classico scarta 383 valutazioni su 583 e
SSD-L 160 su 473. Quest'ultimo fa meno valutazioni ma ammette più
candidati. Nel layer 36 l'esperto 190 vale 0,126222 e il residente 32
vale 0,026519. La soglia è circa 0,0792. Dopo 3 token completati
parte il caricamento. Dopo 58 viene sostituito senza un primo uso.
Questo succede a 24 triplette con SSD-L e a una con il classico.
Le 283 copie SSD-L riguardano 279 coppie distinte layer/esperto.
Il grosso dell'eccesso viene quindi dalla varietà delle promozioni,
non da un ciclo di ricariche degli stessi ID. La disponibilità asincrona
dei punteggi e le scelte precedenti cambiano anche le vittime possibili.
Non si può attribuire ogni singolo scambio alla sola scala dei punteggi.

## Politiche aggiunte al decode

Base di attivazione per un pack locale compatibile con il profilo CUDA
ibrido e la residenza stabile, in un ambiente senza altri override Mamba.

```bash
export DS4_QWEN4_MAMBA_PACK="$pack" DS4_QWEN4_MAMBA_ROUTE_ONLY=1
export DS4_QWEN4_MAMBA_CPU_REUSE=1 DS4_QWEN4_MAMBA_DECODE_STRIDE=8
export DS4_QWEN4_MAMBA_PROMOTIONS_PER_WINDOW=1
```

Scegliere una delle seguenti variabili. I blocchi sono automatici.

- `DS4_QWEN4_MAMBA_CONSENSUS=1` usa due blocchi e la probabilità di
  almeno un uso nel secondo. Soglia uniforme circa 0,222.
- `DS4_QWEN4_MAMBA_COST=1` usa cinque blocchi e il numero atteso di
  chiamate nelle 32 posizioni dopo le prime otto. Per SSD-L somma
  `min(1,8p)` per token. Il classico usa la frequenza su 201 posizioni
  visibili al massimo, il prior del pack e due decadimenti con emivita
  64 e 4. La stima classica assume frequenza costante sul blocco.
- `DS4_QWEN4_MAMBA_HMM=1` sostituisce la stima classica nel costo con
  il filtro forward di un HMM per esperto. Osserva presenza o assenza
  nelle righe commesse. Probabilità di chiamata 1/128 a freddo e 1/8
  a caldo. A ogni passo mantiene lo stato con probabilità 15/16,
  altrimenti lo estrae di nuovo con probabilità a caldo 1/5. La media
  stazionaria è 8/256. I parametri sono ipotesi, senza addestramento.
  La proiezione futura applica solo le transizioni.

Per i due criteri di costo, siano B il minimo dei conteggi previsti
per il candidato, R il massimo per il residente, t il tempo osservato
di attesa per coppia CPU nella stessa fase, L i secondi per byte misurati
e D i byte H2D più quelli eventualmente necessari per il ritorno.
Il prezzo in coppie CPU è `C = R + D L / t`. Si sceglie il candidato
col B massimo tra le richieste servite in RAM e il residente con C minimo
tra quelli sostituibili. Si procede se **B > 1 e B > 1,10 C + 0,05**.
Il primo vincolo è la frequenza uniforme su 32 righe. Senza tre
campioni si omette il termine del trasferimento. La misura include
eventuali attese sullo stream e usa un unico prezzo per entrambe le
direzioni. Può sovrastimare il costo visibile se la copia si sovrappone
al calcolo. Il vantaggio marginale CPU può differire dalla media misurata.

Restano protetti gli esperti richiesti, quelli in volo e la metà
superiore del nucleo stabile. Le previsioni scadono appena il batch
invade il periodo valutato. Tutti i criteri sono opzionali, senza
previsione nel prefill né anticipazioni basate sulla sola probabilità.

## Riproduzione e criteri

RTX 3090, Linux CUDA in WSL. I [due shard verificati](ds4-upstream-opportunities-20261231.md#impronte-sha-256)
sono UD-Q8_K_XL. Prompt sintetico ripetitivo di inventario. Capacità
131.072, prefisso salvato dopo 129.024 token, altri 1.920 token di
prefill fino a 130.944 e 96 token di generazione fino a 131.040.
I processi di confronto ripristinano il prefisso con l'API pubblica,
verificano i token e ripopolano la cache esperti. Il controllo originale
prosegue senza ripristino. Serve da riferimento numerico, non cronometrico.
Si misura solo la coda del prefill. La traccia riporta i logits a ogni
passo del target (96) o ritorno del verificatore (50), non le singole
righe interne di un batch verificato insieme.

Comandi dalla radice Linux con una directory nuova e il percorso
`pack` impostato. Il wrapper ricava i comandi di compilazione dal
Makefile. Il prefisso è un artefatto temporaneo di 3.456.740.336 byte.

```bash
m=docs/performance/qwen4-35b/mamba128-f2f0bafb
d=$(mktemp -d "$PWD/.test-tmp/mamba128.XXXXXX")
PYTHONPATH=tools python3 -B - "$d" <<'PY'
from pathlib import Path
import sys
from bench_qwen4_mamba_live import prepared_project
prepared_project(Path(sys.argv[1]) / 'inventory', 2660)
PY
cat "$d"/inventory/report-{1,2,1}.txt > "$d/ledger.txt"
make -j4 ds4-bench ds4 ds4-server ds4_test tests/test_qwen4_cuda
bash "$m/build.sh" "$d"
bash "$m/run.sh" "$d" "$pack" original
tags='stable-cap classic-cap mamba-cap consensus-uni-cap cost-cap hmm-cap hmm-cap-mtp cost-cap-mtp consensus-uni-cap-mtp mamba-cap-mtp classic-cap-mtp stable-cap-mtp'
bash "$m/run.sh" "$d" "$pack" $tags
python3 -B "$m/collect.py" "$d" "$d" $tags
make test-qwen4-reuse-gap test-qwen4-mamba-reuse test-qwen4-mtp-prefix \
     test-memory-policy-contracts test-memory-policy-matrix \
     test-qwen4-reclaim-plan test-qwen-image-cache-budget
./tests/test_qwen4_cuda
```

Per replicare il controllo storico compilare il solo runtime di base
`f2f0bafb` con il medesimo wrapper prima di creare il prefisso.
I suffissi `-cap` identificano la prova finale a tetto comune.
`-time` esclude audit di route, hash intermedi e dettagli degli scambi.
Le celle D2H e di espulsione vuote indicano dati non raccolti.
`-mtp` usa NextN embedded greedy, `-greedy` il target greedy, gli altri
bracci usano teacher forcing. Le prime dieci righe del CSV usano il
prototipo a soglia 0,50 (solo `consensus` e `consensus-mtp` ne sono
influenzati), riproducibile sostituendo il vincolo uniforme di
`86756296` con `benefit(e) > victim.cost + 0.5f`. Le 12 successive
usano `8675629650bf731207f1a127d777c79beea1fee6`, le otto con prezzo
iniziale singolo `a92d4bb74832a7893c09a31c3fac18f873a8aabd`, le 12 con
tetto comune `4552b1f518666e97823f58f59790fd3b88858232`.
L'ordine dei tag in [runs.csv](mamba128-f2f0bafb/runs.csv) permette
di ripetere i gruppi separatamente. Il dettaglio di ciascuna tripletta
è in [exchanges.csv](mamba128-f2f0bafb/exchanges.csv). Le colonne
`before_*` contano i token completati prima dell'evento, non sono
indici delle righe dentro un batch.

| Artefatto | SHA-256 |
|---|---|
| Input | `f895b541b94d7fe6e3c27575dd60c47b5f5e13383ab531a04f8bd6f912cd1dc7` |
| Pack SSD-L | `d6aa9c7b8bf18dde86244e39fa03e39c7e168cdacd16230c8d3413eee0f6cb4f` |
| Profilo standard | `3aba45639fbc5c6ad28e2ab10960009cb05811fab67bdbcb612b1a796d1c1729` |
| Prefisso | `08b6e387bda9ad3bedc4a4183115035cbe866b1ef0d978002ad5ea7b44773010` |
| Controllo senza ripristino | `44e9f39bb78450753b7de79a50b819fbbf5717306487712ae66d2b505172154f` |
| Benchmark consenso | `3256cf1e4cf2fc3ac7524aca50e9f993d6cb465b64e5a4d8ee5e68fa4c021046` |
| Benchmark prezzo singolo | `656eea4ac491aec0e2b37c450b8af18a8361598b5ac20a0ce4e8cb770b2fa972` |
| Benchmark finale | `c7ae6e9af139831e76340b12011425fac39f1866a7e1d2bac4fd29a617b30561` |
| ds4 | `3f37992967a8bffa53467301091a929cb251b90e12bd719db988e0ee67c69107` |
| ds4-bench | `8f2b3c180c85e6143bb7ada4498b8410ccd933f6f223c77a4b1eb1e338b1180f` |

## Confronto finale a parità di memoria

Tutte le 12 prove tracciate hanno 3.530 posti nominali, 10.590 slot di
matrici e 21.738.553.344 byte di pesi H2D nel prefill ripetuto. Nella
fase misurata sono identici anche i byte KV e SSD fra politiche nella
stessa modalità. D2H dei pesi pari a zero. I tempi con audit includono
log e hash, quindi non sono una qualifica di velocità.

| Politica | Copie GPU | Primi usi | Espulse senza uso | Coppie CPU | Copie NextN | Primi usi NextN | Espulse senza uso NextN | Coppie CPU NextN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stabile | 0 | 0 | 0 | 1705 | 0 | 0 | 0 | 5317 |
| Classico | 198 | 119 | 1 | 1495 | 227 | 145 | 5 | 4961 |
| SSD-L | 283 | 144 | 24 | 1594 | 315 | 163 | 34 | 5027 |
| Consenso | 36 | 16 | 0 | 1665 | 39 | 24 | 0 | 5259 |
| Costo + classico | 3 | 3 | 0 | 1703 | 4 | 4 | 0 | 5311 |
| Costo + HMM | 3 | 2 | 0 | 1702 | 4 | 4 | 0 | 5312 |

La RTX 3090 riporta **PCIe Gen4 ×2** durante il carico, massimo
dichiarato Gen4 ×16. Controllato con `nvidia-smi --query-gpu=timestamp,name,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,utilization.gpu --format=csv` su Windows
([cinque letture al 90–100%](mamba128-f2f0bafb/pcie.csv)) e con la
stessa interrogazione in WSL. Non emerge il motivo della negoziazione
a due linee. Il dato spiega il costo per copia, non il maggior numero
di copie. Il tempo CUDA osservato nel decode per costo + classico è
1,088 / 1,046 / 1,059 ms. Mediana 3,156 GB/s. Attesa media CPU del
braccio 347,455 / 1703 = 0,204 ms. Una copia equivale a circa **5,2**
attese medie, prima del rischio di espulsione, del margine e di
eventuali sovrapposizioni. Con NextN si arriva a circa 7,4.

Tutti e tre i caricamenti ordinari e i quattro in verifica sono decisi
prima che la calibrazione sia disponibile. Poi il prezzo ferma ogni
ulteriore scambio in queste tracce. L'HMM ha un limite preciso. Partendo
da probabilità a caldo zero o uno e propagando senza osservazioni
per +9…+40, il conteggio atteso va da 0,817 a 1,733. Anche la differenza
massima non basta per il prezzo qui misurato. È un controllo conservativo
e non c'è prova che il filtro nascosto migliori la previsione rispetto
alla frequenza. I worker in decode hanno impiegato in totale 5,3 ms
per il classico, 157,4 ms per SSD-L, 199,2 ms per costo + classico e
210,9 ms per costo + HMM. Questi tempi asincroni non si sommano
direttamente alla latenza. Il costo del predittore rimane anche
quando le promozioni cessano.

## Verifica e decisione

In appendice alle 42 esecuzioni, con la stessa revisione finale e lo
stesso tetto, altre quattro senza tracce dettagliate. Per ripeterle
aggiungere a `tags` prima di eseguire il wrapper
`stable-cap-mtp-time-a hmm-cap-mtp-time-a hmm-cap-mtp-time-b stable-cap-mtp-time-b`. Con NextN e audit l'HMM
segnava 22,96 token/s contro 22,55 della residenza stabile.
Senza audit, prima coppia stabile 23,41 e HMM 23,70, seconda coppia
HMM 21,82 e stabile 23,67. L'HMM evita cinque coppie CPU su 5317,
al costo di quattro triplette e del lavoro di previsione. Non emerge
un vantaggio ripetibile. **Residenza stabile di default**. Nessuna
abilitazione nel prefill. Per stimare il beneficio su richieste meno
ripetitive o altre larghezze PCIe occorrono misure dedicate.

- 46 processi oltre al controllo, stessi hash dei token, dei logits
  iniziali e dei file finali anche rispetto al controllo. Con NextN
  29 draft accettati in 49 cicli. Tutte le 30 tracce complete coincidono
  passo per passo con il rispettivo riferimento a parità di modalità.
  Nessuna divergenza di route né fallback. Riconciliate 2.662 copie
  con i contatori H2D e i primi usi. Uno script in corso di esecuzione
  è stato modificato aggiungendo il tetto, causando un errore di parsing
  in uscita dopo gli otto test a prezzo singolo. Tutti gli otto output
  completi sono stati verificati separatamente. La serie finale è
  partita a script validato ed è terminata senza errori.
- PASS per test isolati del filtro, HMM, mediana, cambio di prezzo a
  input invariato, Mamba e prefisso MTP. PASS per i quattro target
  dei contratti di memoria su CPU e per `tests/test_qwen4_cuda` su GPU.
  Altri modelli e backend `NOT_VERIFIED_ON_HARDWARE`.
- SHA-256 di `runs.csv` con terminatori LF
  `712ba7117a36556e9e3acfbef8bb7fcce8f30b2a6f0c7eb4b0d970cacc25703e`.
  Per `exchanges.csv`
  `37e20f3730ea0625bb1a75df91ae4a6de3b8420e4425afd0ed5ee15d03e8afeb`.
