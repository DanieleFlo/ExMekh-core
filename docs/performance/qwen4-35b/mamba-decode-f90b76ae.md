# Mamba nel decode ibrido di Qwen4, 31 dicembre 2026

La [qualifica successiva sul profilo standard](mamba-qualify-b42df693.md)
chiude la decisione sul default. Rimane attiva la residenza stabile.

## Ipotesi registrate prima degli interventi

Base `f90b76ae2851136a1f18d34867ff1af24e27bcf9`. RTX 3090 sm_86
Gen4 ×2, i9-14900K, WSL. Modello, pack, profilo, prompt, campioni e hash
del [confronto originale](../../diagnostics/upstream-18495dcc.md#confronto-diretto-fra-classico-e-mamba-durante-il-decode).
In quel confronto il worker SSD-L impiega 35,431 ms contro 0,3585 ms
del classico. Non aggiornare i default su piccoli campioni.

1. CPU. Sul pack SSD-L, 2 warm-up e 10 misure isolate, stride sintetico 17
   per token e 3 per ID, 53 e 201 righe valide. Mediane 30,46 e 33,51 ms.
   Con 201 righe la profilazione con clock() di encode, SSD, orizzonti e
   aggregazione rileva circa 3,3 / 11 / 11 / 7 ms. Raggruppare le 26 righe
   dei due prodotti FP32 per blocco, riusare i pesi tra righe e il logit
   di frontiera già calcolato. Confrontare tutti i valori con la base
   compilata con gli stessi flag. Il riferimento locale è
   `tools/qwen4_mamba_gpu_worker.py:Predictor.forward` e
   `ds4_qwen4_mamba.c:encode_patches,ssd,head,advance`. La finestra
   mobile cambia allineamento al variare delle accettazioni. Riciclare
   soltanto dati con ingressi identici. Lo stato temporale SSD cambia
   anche quando si perde una sola riga a sinistra.
2. Orizzonti. In `ds4_qwen4_mamba_observe.inc` si rinnova dopo circa
   otto token, mentre il calcolo considera 120 posizioni per 40×256 logit.
   Ridurre su richiesta i blocchi di otto, senza alterare top-k, token
   o verifica. È una stima di riuso diversa. Confrontare col riferimento
   troncato e invalidare i punteggi scaduti. Mantenere il percorso completo.
3. Scambi. Provare un anticipo per la migliore tripletta già in RAM
   anche prima del primo miss. Escludere pin e copie pendenti, mantenere
   il budget per finestra e limitare gli scambi speculativi in base al
   completamento effettivo delle copie. Verificare anche la politica
   classica a parità di limite in byte. Separare prefill e decode.
   Contare primi utilizzi, traffico e attesa, confrontare con residenza
   stabile. Le copie devono restare sullo stream esistente.

## Verifiche delle fonti

Snapshot in `.test-tmp/q4-review-20261229/up`, riletti per questa prova.

- Transformers `ade58b2e77395ce98de234af58736bef63c0245b`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextTopKRouter`
  e `tests/models/qwen4_moe/test_modeling_qwen4_moe.py`. Softmax FP32,
  top-k e rinormalizzazione del target sono indipendenti dalla stima SSD-L.
- Strata `233fe3b3d56092434d36943ce7128b102cda3534`,
  `engine/include/strata/prefill/routed_stream.hpp`, prova
  `routed_stream_test.cpp`. Riutilizzare il criterio di avanzamento
  su completamento. Il ring per gruppi di prefill non protegge le
  triplette residenti del decode.
- llama.cpp/ggml `3234c400b5191de9bab75da54f77ef7c700f6f34`,
  `src/models/qwen4exp.cpp`, `src/llama-moe-cache.cpp`,
  `ggml/src/ggml-cuda/ggml-cuda.cu` e `tests/test-moe-cache-ops.cpp`.
  Trasferimenti asincroni e assegnazione separata dal calcolo.
  Nessuno di questi percorsi implementa il predittore ausiliario SSD-L.
- antirez/ds4 `18495dccf94a1f15c5e3442437dcfc01f1649859`,
  `ds4_qwen4_cuda.cuh`. Riordino dei carichi a somma invariata.
  La rete CPU privata usa un altro layout. Consultati
  `docs/research/guides/problem-to-source.md`, `platforms/llama-cpp.md`,
  le schede `club-3090`, `syv-ai-qwen38-27b-rtx3090` e i confronti locali
  [sugli orizzonti](mamba-ssd-orizzonti-20261224.md) e
  [sulla residenza](mamba-ssd-live-qualification.md). La recall top-32
  offline non determina direttamente il costo dello scambio.

## Controllo dell'arrotondamento SSD

Una variante intermedia con indici lineari in `ssd` cambia 94.930 valori
su 153.600 a 53 righe, massimo assoluto 4,76837158203125e-7.
Riprodotto con il solo cambio di layout, prima della cache. Riletti per
questo scarto i sorgenti e le revisioni sopra, in particolare router
Transformers, moltiplicazioni di qwen4exp, copie in routed_stream e
`tools/qwen4_mamba_gpu_worker.py:72-85`. Il riferimento per gli arrotondamenti
è `ds4_qwen4_mamba.c` alla base, non il calcolo torch su GPU né il router.
GCC con unsafe-math segnala vettori da 32 byte in entrambe le versioni.
Provare matrici a righe esplicite e spazio separato per l'uscita gated,
senza dipendere da accessi oltre il primo sottoarray. Richiesta parità
binaria nella prova isolata, anche per la cache dopo slittamento.

## Implementazione e misura isolata

- `9a05b7d4c132440598dc00640e4074ecb0ff2636` raggruppa quattro
  prodotti indipendenti in `patch_linear`, riutilizza il logit di confine
  prima del softmax e mantiene le viste contigue e per riga dello stesso
  buffer SSD. La variante a indici lineari è stata scartata. Nessun cambio
  ai pesi, al router del target o alle funzioni di campionamento.
- Il worker nativo accetta `DS4_QWEN4_MAMBA_DECODE_BLOCKS` da 1 a 15,
  default 15. Il nucleo calcola 8×blocchi righe e azzera il valore futuro
  oltre l'ultima. Due blocchi coprono un aggiornamento ogni otto token
  più un intervallo di sovrapposizione. La probabilità di riuso cambia
  rispetto alla stima di 120 token. Nessuna lettura della coda scaduta.
  La cache per sessione usa solo la memoria risparmiata sullo scratch
  FP32 di 4.915.200 byte. Con due blocchi si usano 655.360 byte di scratch
  e 2.122.764 byte per la cache. In caso di mancata allocazione della cache
  si ricalcolano le righe. Ogni hit richiede tutti i 320 ID ordinati uguali.
  Conteggi, recenza e stato temporale vengono sempre ricostruiti.
- Con CPU reuse il prefill continua a raccogliere le route del prompt
  e apre il pack richiesto. Non avvia il predittore e invalida i punteggi
  del decode precedente, anche con più chunk. Il worker GPU sperimentale
  con teste specifiche per il prefill conserva il suo protocollo.
- `6037054021744f941641f8b65794c4712cc5c555` aggiunge la prova
  `DS4_QWEN4_MAMBA_AHEAD=1`, disattivata di default. Nel percorso
  ibrido CUDA con RAM paginabile si può proporre la migliore tripletta
  prima di un miss. L'anticipo conserva gli esperti richiesti e i pin,
  richiede tutte e tre le matrici in RAM e mantiene il limite per layer
  e finestra. Dopo il completamento del router di un layer successivo,
  si può inviare la copia già preparata registrando l'evento sul layer
  proprietario. Al massimo due lavori anticipati, una copia anticipata
  alla volta. Si usa il flusso di copie esistente. Sono modifiche allo
  scheduling lato host. Il nuovo kernel aritmetico è CPU.

[Replay](mamba-decode-f90b76ae/replay.py) sul pack SSD-L con GCC 13.3.0
e i flag di produzione. Il replay compila anche la versione base, cambiando
solo la costante HORIZON per i confronti troncati. Stessi ingressi a 53 e
201 righe, origini spostate di 0, 8, 11 e di nuovo 0. Confronto byte per
byte di tutte le uscite a 1, 2, 4 e 15 blocchi e delle richieste sparse
con feature MTP, query duplicate e intervalli senza logit di confine.
Le misure temporizzate a cache calda ripetono lo stesso ingresso, quindi
rappresentano il caso di riuso massimo. Due riscaldamenti e dieci misure
alternando l'ordine. Mediane in ms dai [campioni](mamba-decode-f90b76ae/kernel.csv).

| Righe | Base 120 | Batched 120 | Batched 16 | Cache 16 | Cache 8 | Cache 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 53 | 31,352 | 24,604 | 10,028 | 10,062 | 8,312 | 12,215 |
| 201 | 35,492 | 28,443 | 11,923 | 11,248 | 9,655 | 14,189 |

## Decode reale con MTP

RTX 3090, CUDA 12.4, NextN BF16 incorporato, ctx 65536, chunk 2048,
96 token greedy, seed 919279. Due giri in ordine inverso per prompt,
senza warm-up separato. Tutti con la stessa politica stabile di base.
Per le varianti attive il limite è una promozione per finestra e layer,
con filtro e aggiornamento ogni otto token. L'avvio del processo,
l'apertura del pack e il caricamento iniziale contribuiscono al tempo
totale. La prima ripetizione in ordine inverso sul codice ha avuto in
parallelo una prova CPU preliminare. La misura isolata finale è separata.

[20 esecuzioni](mamba-decode-f90b76ae/matrix.csv) ·
[192 previsioni](mamba-decode-f90b76ae/events.csv) ·
[statistiche](mamba-decode-f90b76ae/summary.csv).
Mediane per coppia. H2D riporta i GB decimali del contatore MTP.
Le coppie CPU contano il lavoro inviato alla CPU. I primi utilizzi
riguardano gli scambi effettivamente pubblicati.

| Prompt e politica | Prefill t/s | Decode t/s | Totale s | Coppie CPU | Primi utilizzi | H2D GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Codice, stabile | 11,215 | 23,580 | 12,194 | 6823 | 0 | 0 |
| Codice, classico anticipato | 10,660 | 23,390 | 12,494 | 4869 | 302 | 1,474 |
| Codice, Mamba 120 | 10,570 | 22,725 | 12,812 | 5144 | 274 | 1,334 |
| Codice, Mamba 16 | 10,980 | 24,945 | 12,029 | 5071 | 277 | 1,337 |
| Codice, Mamba 16 anticipato | 10,365 | 21,700 | 13,032 | 4934,5 | 305 | 1,497 |
| Italiano, stabile | 11,455 | 19,175 | 12,506 | 10172 | 0 | 0 |
| Italiano, classico anticipato | 10,810 | 19,235 | 12,589 | 7413,5 | 344 | 1,517 |
| Italiano, Mamba 120 | 10,730 | 18,975 | 12,773 | 7240,5 | 359,5 | 1,489 |
| Italiano, Mamba 16 | 10,710 | 19,325 | 12,573 | 7255 | 362 | 1,481 |
| Italiano, Mamba 16 anticipato | 10,760 | 18,910 | 12,698 | 6997 | 379 | 1,601 |

Le 48 previsioni di ogni variante danno mediane di 0,3615 ms per
il classico anticipato, 29,3965 ms per Mamba 120, 10,889 ms per Mamba 16
e 11,1775 ms per Mamba 16 anticipato. La pubblicazione mediana passa
dal layer 15,5 al 6 accorciando l'orizzonte. Il worker opera in parallelo
alla generazione. In modalità anticipata Mamba riduce ancora il lavoro
CPU e registra più primi utilizzi, ma trasferisce altri 160 MB sul codice
e 120 MB in italiano. In entrambi i casi rallenta rispetto a Mamba 16
su richiesta. I contatori da soli non isolano la causa del rallentamento.


## Confronto a parità di ammissione

Nel [secondo confronto](mamba-decode-f90b76ae/demand.csv) tutte le
varianti attive scambiano solo dopo domanda e con limite uno.
Una misura per cella, nell'ordine stabile, classico, Mamba 16.
Il primo tentativo senza MTP è stato fermato dal controllo del worker
perché mancava `DS4_QWEN4_MAMBA_ROUTE_ONLY=1` per il classico.
Ripetuta l'intera serie con la correzione. Decode in token/s.

| Prompt | NextN | Stabile | Classico | Mamba 16 |
| --- | --- | ---: | ---: | ---: |
| Codice | spento | 20,63 | 19,14 | 21,50 |
| Italiano | spento | 20,00 | 19,16 | 20,80 |
| Codice | attivo | 24,00 | 21,98 | 26,15 |
| Italiano | attivo | 21,45 | 20,55 | 22,15 |

Tutte le 32 generazioni delle due matrici coincidono con gli hash per
prompt del [riferimento precedente](ds4-upstream-20261231/port/mamba-projected.csv).
Con MTP il codice conserva 38 cicli e 36 draft accettati, l'italiano 59 e 35.
La sigla MTP indica il drafter incorporato. Il predittore SSD-L lavora
sulle route confermate, senza proporre token.

**Decisione — NEED_MORE_DATA.** Il kernel batched è attivo quando si usa
il predittore CPU. La variante da approfondire è Mamba 16 su richiesta.
Nella prima serie rispetto alla residenza stabile il decode guadagna
il 5,79% sul codice e lo 0,78% in italiano. In italiano il tempo totale
peggiora di 67 ms e il miglioramento del decode è minore della variabilità
della baseline. Anche nella seconda serie l'italiano con MTP richiede
11,892 s contro 11,608 s del profilo stabile. Nessun cambio del default
di residenza, nessun anticipo automatico. I campioni sono esplorativi.
Per promuovere il profilo servono warm-up, almeno cinque repliche e
la suite lenta richiesta dal [contratto](../agent_performance_contract.md).
Altri modelli, backend, sidecar ufficiale e configurazioni di memoria
differenti sono `NOT_VERIFIED_ON_HARDWARE`.

## Correttezza e riproduzione

- I test CPU per Mamba e le ammissioni passano anche con AddressSanitizer
  e UBSan. Inclusi i controlli su duplicati, dimensione del pack, blocchi
  0 e 16, guardie dei buffer, cambio di storia, fallback senza cache,
  matrici mancanti, pin e budget. Passano i test del prefisso MTP e
  i quattro target di gestione memoria, compresi sette test della matrice.
- Sulla RTX 3090 superati i test dei kernel Qwen4, tokenizzazione,
  storage, greedy e attenzione sparsa. Con SSD-L corto, anticipo e audit,
  i test di campionamento, prefisso, rewind e ripristino conservano
  32 token, 16 cicli, 15 accettazioni e RNG `8671275529815323314` sia
  con top-k 20 sia con top-k 0. I sei resoconti del test riportano
  4.680 route riusate e zero fallback o discrepanze. Nel controllo MTP
  separato sul codice si contano 1.640 route riusate, zero fallback,
  zero discrepanze e 296 anticipi. L'audit è spento nelle prove cronometrate.
- Prefill QSA con 2.856 token, chunk 2.048 e 808. Zero previsioni,
  80 route riusate, nessuna divergenza. Lo SHA-256 di tutti i 248.320
  logits resta quello congelato
  `63f0da82ce1af3d5ab4c9c41e32ce6c9d1ffac62d47bbd6029bfc0f00c6ff461`.
  La parità sparse con feature MTP nel replay isolato dà
  `b61f3dda48dc0e7f2a1b3c4b0f6ddec97ca1fda4380ec0f8ca1029050d5a73ec`
  e `f85b868e1f5c3deb7948ad3e9d07b3903ce8e59570f8a261bdce679c1f575489`
  rispettivamente a 53 e 201 righe.
- SHA-256 del binario cronometrato
  `360146ddcbd38a49e39aed0481d5fecd251f185b4f6647c58df32a823779b808`.
  Pack `d6aa9c7b8bf18dde86244e39fa03e39c7e168cdacd16230c8d3413eee0f6cb4f`.
  Prompt QSA `eac5dc5df168de914f501e15f46eee17fa33ec422a1fba91333743bdad0cd766`.
  [Hash dei due shard](ds4-upstream-opportunities-20261231.md#impronte-sha-256).
  [Manifest delle prove](mamba-decode-f90b76ae/SHA256SUMS).

Dalla root WSL, con il pack già esportato. Gli script registrano i comandi
della CLI, le statistiche e gli hash. La prima matrice richiede MTP,
la seconda confronta anche il target da solo. Per una prova manuale di
Mamba 16 su richiesta impostare `DS4_QWEN4_MAMBA_AHEAD=0` insieme alle
opzioni CPU sotto. Con il solo profilo standard la previsione rimane spenta.

Gli strumenti `tools/bench_qwen4_mamba_*` citati qui sono disponibili alla
revisione `f7e09c34`. Misuravano modalità poi rimosse.

```bash
d=$(mktemp -d "$PWD/.test-tmp/mamba-replay.XXXXXXXX")
pack=.test-tmp/qwen4-mamba/P2.dbIGpo/ssd-l.pack
out=docs/performance/qwen4-35b/mamba-decode-f90b76ae
make -j4 ds4 ds4-server ds4-bench ds4_test tests/test_qwen4_cuda
make test-qwen4-reuse-gap test-qwen4-mamba-reuse test-qwen4-mtp-prefix \
     test-memory-policy-contracts test-memory-policy-matrix \
     test-qwen4-reclaim-plan test-qwen-image-cache-budget
python3 -B -m unittest tests.test_bench_qwen4_mamba_live
python3 -B "$out/replay.py" "$d/kernel" "$pack" > "$d/kernel.csv"
export DS4_CUDA_QWEN4_CONV_TILES=1 DS4_CUDA_QWEN4_SKIP_DENSE_IQ=1
export DS4_CUDA_QWEN4_GDN_TWO_ROWS=1 DS4_CUDA_QWEN4_RADIX_SCAN=1
export DS4_CUDA_QWEN4_BF16_UNROLL=1
./tests/test_qwen4_cuda
set -a
source <(tr -d '\r' <config/qwen4-35b-cuda-standard.env)
set +a
export DS4_TEST_MODEL=gguf/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
export DS4_QWEN4_MTP_PREFILL=1 DS4_QWEN4_MTP_ADAPTIVE_VOCAB=1
python3 -B tools/bench_qwen4_mamba_admission.py "$d/ab" "$pack" 2 --decode
python3 -B tools/bench_qwen4_mamba_admission.py "$d/demand" "$pack" 1 --demand
export DS4_QWEN4_MAMBA_CPU_REUSE=1 DS4_QWEN4_MAMBA_PACK="$pack"
export DS4_QWEN4_MAMBA_DECODE_STRIDE=8 DS4_QWEN4_MAMBA_DECODE_BLOCKS=2
export DS4_QWEN4_MAMBA_AHEAD=1 DS4_QWEN4_MAMBA_ROUTE_AUDIT=1
export DS4_CUDA_QWEN4_CACHE_STATS=1 DS4_QWEN4_MAMBA_REUSE_STATS=1 DS4_QWEN4_STAGE_DEDUP=1
DS4_TEST_QWEN4_35B_MTP=1 ./ds4_test --qwen4-sampled-draws --prompt-prefix-qwen --session-rewind-resample
python3 -B tests/test_qwen4_35b_live.py --sparse --model "$DS4_TEST_MODEL"
python3 - "$d/prompt" <<'PY'
import json, pathlib, sys
cases = json.loads(pathlib.Path("docs/diagnostics/qwen4-35b-llamacpp-ud-q8-k-xl.json").read_bytes())["cases"]
pathlib.Path(sys.argv[1]).write_text(next(c["rendered"] for c in cases if c["id"] == "qsa-over-budget"))
PY
DS4_CLI_FORCE_SESSION=1 ./ds4 --cuda -m "$DS4_TEST_MODEL" --ctx 65536 --no-mtp \
    --nothink --temp 0 --prompt-file "$d/prompt" --prefill-chunk 2048 --dump-logits "$d/current.json"
DS4_QWEN4_MAMBA_REUSE=1 DS4_CLI_FORCE_SESSION=1 ./ds4 --cuda -m "$DS4_TEST_MODEL" \
    --ctx 65536 --qwen4-35b-mtp-experimental --nothink --temp 0 --seed 919279 \
    -p "$(python3 -B -c "from tools.bench_qwen4_mamba_admission import PROMPTS;print(PROMPTS['code'])")" \
    --prefill-chunk 2048 -n 96 >"$d/audit.txt"
sha256sum "$d/current.json" "$d/audit.txt"
```


## Verifica della build finale

In `8b09084dd6cde8a7008c062cec702bbdf7f62bd8` il log ora distingue
`Mamba decode` da `Mamba prefill`. Nelle matrici il vecchio prefisso
era sempre `Mamba prefill`, anche per le finestre da una a tre righe
successive al prompt. Ora il benchmark rifiuta una previsione CPU nel
prefill. Il parser live riconosce entrambe le diciture. Sette test Python
superati. SHA-256 del binario ricostruito
`93fc4fba6a168a83781b938e6bba3bb8d33fdd6b78ea7cce8e9d745732d2d6df`.
Ripetuti i contratti CPU, il confronto byte per byte QSA e il caso
`code` con MTP, `short-ahead`, 96 token e seed invariato.
Dodici previsioni di decode, nessuna di prefill, stesso output.
Il singolo controllo finale misura 25,52 t/s, sopra i due valori iniziali
di 22,31 e 21,09. È una misura separata senza controllo appaiato,
esclusa dalle mediane. [Estratti dei controlli](mamba-decode-f90b76ae/gates.txt).

Le prove hanno riusato il pack da 48 MiB, gli shard e il prompt già
presenti. Si conservano solo i risultati sintetici, i campioni e il replay.
Nessun nuovo checkpoint o dump esteso da conservare.
