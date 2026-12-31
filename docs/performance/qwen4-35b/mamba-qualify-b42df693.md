# Qwen4 SSD-L sul profilo CUDA standard, 31 dicembre 2026

**REJECT per il passaggio a default del decode ibrido.** La residenza
stabile resta attiva. SSD-L a 16 token su richiesta resta disponibile
su scelta esplicita. Durante il prefill si raccolgono le route senza
eseguire il predittore. La prova riguarda il modello UD-Q8_K_XL su
questa RTX 3090. Altri backend, pack, sidecar ufficiale, sessioni già
calde su molti turni e altri modelli sono `NOT_VERIFIED_ON_HARDWARE`.

Delle 48 richieste, otto sono di riscaldamento. Nelle 20 coppie misurate
Mamba accelera il decode sei volte. In 18 coppie aumenta la durata di
prefill più generazione, in media di 400 ms sulle 20 coppie. Il tempo
dell'intero processo aumenta in media di 410 ms. Le mediane del decode
favoriscono Mamba solo sul testo italiano senza NextN. In quel caso il
+2,37% è minore della variabilità di entrambi i profili. Gli intervalli
appaiati del throughput includono lo zero in tutti e quattro i casi.
Il risultato non dimostra un rallentamento universale. Manca il guadagno
ripetibile richiesto per abilitare la previsione su tutte le richieste.

| Prompt | NextN | Stabile t/s | SSD-L t/s | CV stabile / SSD-L | Stabile s | SSD-L s | Delta medio appaiato |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Codice | spento | 20,80 | 20,00 | 2,05% / 2,24% | 9,190 | 9,609 | +513 ms |
| Italiano | spento | 19,42 | 19,88 | 3,64% / 3,49% | 8,923 | 9,038 | +240 ms |
| Codice | attivo | 21,90 | 21,38 | 0,76% / 4,04% | 9,017 | 9,278 | +455 ms |
| Italiano | attivo | 19,55 | 18,82 | 4,48% / 3,54% | 8,821 | 9,358 | +394 ms |

Velocità di decode e durata di inferenza sono mediane per gruppo di
cinque. L'ultima colonna è la media delle differenze di durata sulle
cinque coppie, quindi può differire dalla sottrazione delle mediane.

SSD-L riduce il lavoro sugli esperti CPU. Per 96 token l'attesa CPU
scende in media di 115–251 ms in funzione del caso. Il contatore delle
copie di esperti verso la GPU in decode o verifica passa da zero a
1,46–1,54 GB decimali. Questi byte escludono le attivazioni CPU.
La prima iterazione costa in media 38–54 ms in più. Il picco RSS
del processo aumenta di circa 180 MiB. Il delta medio del picco GPU
osservato va da −34 a +26 MiB. Nelle 48 esecuzioni si conservano gli
hash del testo e dei token per prompt e dei logits per modalità.
Con NextN si conservano 51 cicli e 43 draft accettati sul codice,
60 e 34 in italiano. Nessuna previsione durante il prefill.

Un costo distinto si osserva prima del decode. Con l'opzione attiva
l'apertura del pack avviene sulla prima richiesta. Nella
[prova isolata](mamba-qualify-b42df693/pack_time.py) si usa il sorgente
del caricatore con tre intervalli di misura, un riscaldamento e cinque
campioni. Il pack da 49.709.484 byte risiede su D: tramite WSL.
[Su D:](mamba-qualify-b42df693/pack.csv) l'apertura e la validazione
richiedono una mediana di 255,9 ms, inclusi 139,7 ms di lettura e
allocazione, 110,7 ms di digest e 5,0 ms di controllo dei valori finiti.
[Su filesystem Linux](mamba-qualify-b42df693/pack-linux.csv) lo stesso
pack verificato richiede 128,9 ms, di cui 12,4 ms per la lettura.
Questo risparmio isolato di 127 ms interessa l'apertura del pack.
Non è stato incluso nei numeri del modello né trasformato in una
stima di velocità del decode. Il pack originale è rimasto al suo posto.

La prova da considerare prima di riaprire la promozione è una serie
multi-turno a processo residente, con ammortamento del costo iniziale
e un limite in byte sul traffico di scambio. Anche in quella prova
servirebbe un miglioramento del decode a parità di output.

## Metodo

Il [piano dei sei punti](../../roadmaps/qwen4-35b-cuda-strata-20261209.md#esito-del-secondo-port)
era implementato. Rimaneva da verificare sul profilo distribuito il
[segnale della prova breve](mamba-decode-f90b76ae.md). La prova precedente
aggiungeva cinque opzioni CUDA, prefill NextN proiettato e vocabolario
adattivo. Qui il profilo è `config/qwen4-35b-cuda-standard.env` senza quelle
opzioni. Lo stesso binario esegue entrambe le configurazioni, sia con il
solo target sia con NextN BF16 incorporato attivato esplicitamente.
L'unica differenza dentro ogni coppia è SSD-L CPU con due blocchi da
otto token, aggiornamento ogni otto, filtro attivo, massimo uno scambio
per layer e finestra dopo domanda. Nessun anticipo o worker GPU.
Un processo nuovo per richiesta, pesi su disco già disponibili, cache
del sistema operativo condivisa. La VRAM e la RAM disponibili determinano
la quota di esperti. Nessun vincolo specifico per la scheda.

- Base `b42df69398b9cfaa1f56be4dc3510e49c3b72050`, strumento
  `3410d6bfa938e5b4acb1538d803fdb6d6bb111c9`. RTX 3090 sm_86,
  PCIe Gen4 ×2, i9-14900K, Ubuntu WSL, CUDA 12.4. [Manifest](mamba-qualify-b42df693/experiment.json)
  e [hash dei due shard UD-Q8_K_XL](ds4-upstream-opportunities-20261231.md#impronte-sha-256).
- `ds4-bench` sincronizzato, batch 1, contesto allocato 65536,
  chunk 2048. Prompt `code` e `ita` da 53 e 47 token, 96 token greedy.
  Il primo tentativo di riscaldamento è stato escluso prima della misura.
  Il messaggio predefinito di `ds4_bench.c` ha un punto finale assente
  in `ds4_cli.c`. Alle frontiere fisse si perdeva l'ultimo token della
  chat. Impostato il testo della CLI e controllato l'hash del testo
  prodotto con il ritorno a capo della CLI.
- Un giro di riscaldamento escluso dai calcoli, poi cinque giri
  alternando l'ordine tra i due profili. Ogni giro comprende i due
  prompt con e senza NextN. `gen_tps` misura la generazione inclusa
  la prima iterazione. `inference_s` è la durata di prefill più
  generazione ricostruita dai throughput del CSV, arrotondati alla
  seconda cifra decimale. `process_s` include anche l'avvio, il
  caricamento, i dump diagnostici e la chiusura del processo.
  `tt_first_step_ms` somma il prefill al primo passo di generazione,
  che con NextN può restituire più token. Non misura la latenza HTTP.
- Memoria GPU dell'intero dispositivo campionata ogni 500 ms tramite
  `nvidia-smi`. Picco RSS host osservato in `/proc/PID/status` ogni
  350 ms. Le finestre sono ricostruite a partire dal tempo di processo
  e dal salvataggio dei log. I picchi osservati possono sottostimare
  picchi brevi. Il riscaldamento è escluso anche dalla telemetria.
- I confronti sono appaiati per prompt, stato di NextN e giro. Le
  differenze nelle [coppie](mamba-qualify-b42df693/pairs.csv) sono
  candidato meno stabile nelle unità originarie. Gli intervalli al 95%
  sono t di Student con quattro gradi di libertà sulla media delle
  differenze. Sono esplorativi, senza correzione per confronti multipli.
  Media, mediana, estremi, p10, p90, deviazione campionaria e CV sono
  nelle [statistiche](mamba-qualify-b42df693/stats.csv). Il [contratto](../agent_performance_contract.md)
  considera instabile un CV superiore al 5%.

## Verifiche

La prova CPU del riuso e delle ammissioni e il test del prefisso MTP sono
passati. Per le misure teacher-forced, frontiera QSA 2048 con 64 passi
successivi e contesto allocato 65536, il JSON del vocabolario completo
prima e dopo il decode coincide byte per byte tra i profili. Coincidono
anche i 64 hash delle righe intermedie FP32. Con audit esplicito, 2.600
route riusate, zero fallback, zero differenze. Queste esecuzioni hanno
tracing attivo e sono escluse dal confronto di velocità.
[Hash e contatori](mamba-qualify-b42df693/gates.txt).

Per i due prompt, lo strumento controlla l'attivazione effettiva del
worker e di NextN, l'assenza di previsioni durante il prefill e i primi
usi di esperti promossi. I confronti dei JSON comprendono tutti i
248.320 logits iniziali e finali per lo stesso prompt e la stessa
modalità NextN. I token e il testo sono confrontati anche fra modalità.
La prima versione del parser del testo si fermava sulle triple virgolette
del Python generato. I log completi sono stati riletti con il parser corretto.
Questo riguardava il solo campo di controllo del testo. Token, confronti
dei logits e misure dei tempi sono indipendenti dal parser.
[Campioni](mamba-qualify-b42df693/runs.csv) e [log](mamba-qualify-b42df693/sessions.txt).

Ricostruzione offline di ExMekh-Lib dal checkout separato
`6aa8612ca531aa6dfadd09db4ac3b4f1fade48c6`. La wheel ricostruita è
identica a quella distribuita con l'agente e tutti i 303 file del
pacchetto, inclusi 298 moduli Python, coincidono con i sorgenti e con
l'installazione in `agent/.venv`. Nessun file Python aggiuntivo nei
due alberi. Le suite complete di agente e SDK erano già state eseguite
[sulle stesse revisioni](../../diagnostics/upstream-18495dcc.md#4-agente-e-sdk).
Qui è stata ripetuta la verifica della distribuzione.

## Interpretazione del costo

Riletti i riferimenti [dell'analisi precedente](mamba-decode-f90b76ae.md#verifiche-delle-fonti)
per distinguere il costo iniziale del pack dal lavoro del router.
Transformers `ade58b2e77395ce98de234af58736bef63c0245b`,
`src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextTopKRouter`,
applica softmax FP32 e top-k del target. Strata
`233fe3b3d56092434d36943ce7128b102cda3534`,
`engine/include/strata/prefill/routed_stream.hpp` e `routed_stream_test.cpp`
limitano il lavoro in volo nel ring di prefill. llama.cpp
`3234c400b5191de9bab75da54f77ef7c700f6f34`,
`src/llama-moe-cache.cpp` e `tests/test-moe-cache-ops.cpp`, proteggono
le pagine selezionate e separano pianificazione e copie asincrone.
Il router CUDA di antirez/ds4 `18495dccf94a1f15c5e3442437dcfc01f1649859`
è in `ds4_qwen4_cuda.cuh`. Queste implementazioni non caricano questo
pack ausiliario. Nel nostro ramo `ds4_session_sync_internal` apre
l'osservatore, `qwen4_mamba_open` carica e convalida i pesi e
`qwen4_mamba_select` esclude il prompt dalla previsione nativa.
In `ds4_qwen4_reuse.cuh:expert_reuse_apply` il filtro riguarda il
riuso stimato di una tripletta. In `ds4_qwen4_promote.cuh:promotion_exchange`
lo scambio richiede traffico anche quando riduce le coppie CPU.
Il [lavoro precedente sul traffico](mamba-ssd-traffic-review.md)
includeva condizioni diverse di prefill e residenza. Nessuna modifica
a router, kernel, validazione dei pesi o dispatch durante la qualifica.

## Riproduzione

Comandi dalla root WSL. Lo strumento legge il profilo standard e rimuove
le opzioni DS4 ereditate prima di ciascuna esecuzione. Il primo giro
ha indice zero. Per il confronto numerico a 64 passi si imposta
il profilo in shell, senza le opzioni sperimentali del port.
I campi opzionali di telemetria di memoria sono presenti nel CSV
pubblicato. Lo script di sintesi li salta se non sono stati rilevati.

Gli strumenti `tools/bench_qwen4_mamba_*` citati qui sono disponibili alla
revisione `f7e09c34`. Misuravano modalità poi rimosse.

```bash
set -e
d=$(mktemp -d "$PWD/.test-tmp/mamba-qualify.XXXXXXXX")
qa=docs/performance/qwen4-35b/mamba-qualify-b42df693
model=gguf/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
pack=.test-tmp/qwen4-mamba/P2.dbIGpo/ssd-l.pack
make ds4-bench test-qwen4-mamba-reuse test-qwen4-reuse-gap test-qwen4-mtp-prefix
make test-memory-policy-contracts test-memory-policy-matrix \
    test-qwen4-reclaim-plan test-qwen-image-cache-budget
python3 -B -m unittest tests.test_bench_qwen4_mamba_live tests.test_bench_qwen4_mamba_qualification
python3 -B tools/bench_qwen4_mamba_qualification.py "$d/slow" "$model" "$pack"
python3 -B "$qa/summarize.py" "$d/slow"
python3 -B "$qa/pack_time.py" "$d" "$pack"
python3 - "$d/prompt" <<'PY'
import json, pathlib, sys
cases = json.loads(pathlib.Path("docs/diagnostics/qwen4-35b-llamacpp-ud-q8-k-xl.json").read_bytes())["cases"]
pathlib.Path(sys.argv[1]).write_text(next(c["rendered"] for c in cases if c["id"] == "qsa-over-budget"))
PY
set -a
source <(tr -d '\r' <config/qwen4-35b-cuda-standard.env)
set +a
export DS4_CUDA_QWEN4_CACHE_STATS=1 DS4_QWEN4_MAMBA_REUSE_STATS=1
for mode in off short; do
    mkdir "$d/$mode"
    if [ "$mode" = short ]; then
        export DS4_QWEN4_MAMBA_PACK="$pack" DS4_QWEN4_MAMBA_CPU_REUSE=1
        export DS4_QWEN4_MAMBA_DECODE_STRIDE=8 DS4_QWEN4_MAMBA_DECODE_BLOCKS=2
        export DS4_QWEN4_MAMBA_ROUTE_AUDIT=1
    fi
    DS4_BENCH_DECODE_LOGITS_TRACE=1 ./ds4-bench --cuda -m "$model" \
        --prompt-file "$d/prompt" --ctx-start 2048 --ctx-max 2048 --ctx-alloc 65536 \
        --prefill-chunk 2048 --gen-tokens 64 --teacher-forced-decode \
        --dump-frontier-logits-dir "$d/$mode" --csv "$d/$mode.csv" 2>"$d/$mode.log"
done
for ext in logits decode; do
    cmp "$d/off/frontier_002048.$ext.json" "$d/short/frontier_002048.$ext.json"
done
test "$(grep -c 'decode logits ctx=' "$d/off.log")" -eq 64
cmp <(grep 'decode logits ctx=' "$d/off.log") <(grep 'decode logits ctx=' "$d/short.log")
(cd exmekh_lib && ~/.local/bin/uv build --offline --wheel --out-dir "$d/wheel")
cmp "$d/wheel/exmekh_lib-0.1.0-py3-none-any.whl" agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl
```


Per il confronto fra filesystem, copiare il solo pack in
`"$d/local.pack"`, controllare con `cmp` e ripetere
`python3 -B "$qa/pack_time.py" "$d" "$d/local.pack"`.
I test Python dei benchmark sono 11, tutti superati. È stata ripetuta
anche una generazione sul codice con NextN e SSD-L dopo le correzioni
del parser. Stessi hash e contatori, esclusa dalle mediane.
I dump completi per processo sono stati eliminati dopo il confronto.
I [checksum](mamba-qualify-b42df693/SHA256SUMS) coprono dati, log e script.
