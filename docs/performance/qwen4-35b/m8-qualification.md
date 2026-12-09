# Qwen4-35B-A3B · Qualificazione RTX 3090

Sessioni del 7 e 8 dicembre 2026 su revisione ExMekh `3531f71`, WSL2 Ubuntu
24.04, NVIDIA RTX 3090 (24.576 MiB, `sm_86`) e CUDA 12.4.131. Usati
gli shard `UD-Q6_K_XL` e il projector F16 di Unsloth
`85a51187d937d87d799be9a10fa30732ee31432c`. MTP disattivato. La
[matrice T41](memory-hierarchy.md) conserva i risultati RTX 3090
comparabili tra modalità di residenza e i criteri numerici.

## Confronti esterni (T42)

- llama.cpp `bca9165ac0b4f0d2fba6f3dc5cf487e1c276cbec`,
  `common/arg.cpp` e `tools/llama-bench/llama-bench.cpp`. Il percorso
  supporta lo shard PLE e l'offload degli esperti sulla CPU. L'oracle
  CPU congelato resta quello del
  [report numerico](../../diagnostics/qwen4-35b-oracles.md).
- InferSSD `b42577c9ba7086261cb6c1dbc718d6a21f8c9c19`,
  `engine/src/ssd/model-adapter.cpp` e
  `framework/src/inferssd/app/catalog.py`. Il percorso SSD elenca
  `qwen4exp`. Il catalogo Qwen4 usa `UD-Q4_K_M`, quindi per il
  confronto va verificato il caricamento manuale degli shard locali
  `UD-Q6_K_XL`. Il comando `inferssd-server --ssd-model-facts` ha
  aperto entrambi gli shard Q6 e identificato l'architettura
  `qwen4exp` con 40 layer attivi. Questo controllo legge gli header.

`tools/bench_qwen4_http.py` alterna l'ordine AB/BA e avvia un solo
server per volta. Invia lo stesso messaggio Chat Completions a entrambi i motori in
ciascuna fase, con temperatura zero, seed 1 e massimo 64 token. La
seconda richiesta cambia l'inizio del prompt per mantenere caldi i pesi
riducendo il riuso del prefisso della prima. Il benchmark registra TTFT, tempo
totale HTTP, token al secondo dopo il primo delta, output, contatori
token e telemetria GPU ogni 250 ms. La prima richiesta parte con un
nuovo processo. La page cache di WSL resta attiva fra le coppie.

Il confronto ha completato cinque coppie con 1.928 token di input e 64
token generati per ciascuna richiesta. ExMekh usa hybrid con un budget
VRAM di 20 GiB ed Engram `pread`. llama.cpp usa 16 layer MoE su CPU,
offload del resto compatibile su GPU e otto thread. Entrambi usano
contesto 2.304, batch di prefill 512 e MTP disattivato. A caldo
llama.cpp riusa 13 token di prefisso, mentre ExMekh ne riusa zero.

| Motore e fase | Prefill nativo (token/s) | Decode nativo (token/s) | TTFT HTTP (s) | Richiesta HTTP (s) |
| --- | ---: | ---: | ---: | ---: |
| ExMekh, processo nuovo | 144,54 | 49,25 | 13,39 | 14,83 |
| llama.cpp, processo nuovo | 223,06 | 52,77 | 8,65 | 9,82 |
| ExMekh, pesi caldi | 279,26 | 54,98 | 6,93 | 8,15 |
| llama.cpp, pesi caldi | 226,83 | 51,90 | 8,52 | 9,75 |

Mediane di cinque campioni per cella. Nei run ExMekh il picco di VRAM
misurato è 20.700 MiB, la temperatura massima è 66 °C, la frequenza SM
mediana è 1.995 MHz e la potenza mediana è 229,88 W. In llama.cpp i
valori corrispondenti sono 20.301 MiB, 57 °C, 1.995 MHz e 172,49 W.
Il limite è 390 W in entrambi i casi. Le continuazioni differiscono
in tutte e dieci le richieste abbinate. Le ripetizioni restituiscono lo
stesso testo per fase dentro ciascun motore. I renderer coinvolti sono
`ds4_server_qwen4_prompt.inc`, `common/chat.cpp` di llama.cpp e
`engine/common/chat.cpp` di InferSSD. Il gate di correttezza usa
separatamente l'encoder Qwen ufficiale
`849378c8db0d4537b7c6731738147378729d8920` e i confronti congelati di
token, logit e modalità di storage.

Il JSON delle misure, i comandi e i log per campione sono in
`.test-tmp/qwen4-m8/t42-chat/`. Per ripetere il confronto usare la
configurazione dei due motori in
`.test-tmp/qwen4-m8/t42-engines.json`. La configurazione è
riproducibile con questi argomenti, oltre agli indirizzi loopback e
alle porte che il runner aggiunge.

- ExMekh usa `ds4-server --cuda -m MODEL --ctx 2304 --prefill-chunk 512 --no-mtp --memory-mode hybrid --vram-budget 20GB`.
  L'ambiente imposta `DS4_QWEN4_ENGRAM_MODE=pread`,
  `DS4_CUDA_QWEN4_TIERED_CACHE=1` e
  `DS4_CUDA_QWEN4_EXPERT_POLICY=recent128`.
- llama.cpp usa `llama-server -m MODEL -c 2304 -b 512 -ub 512 -ngl 99 --n-cpu-moe 16 --flash-attn on --spec-type none -np 1 -t 8 -tb 8 --no-warmup --no-webui`.

```bash
python3 tools/bench_qwen4_http.py \
  --engines .test-tmp/qwen4-m8/t42-engines.json \
  --prompt-file speed-bench/promessi_sposi.txt \
  --output .test-tmp/qwen4-m8/t42-repeat
```

### InferSSD con cache del prompt isolata

InferSSD ha servito lo stesso Q6 su RTX 3090 e completato altre cinque
coppie. La serie preliminare riutilizzava da disco fino a 1.924 token
su 1.928 dopo il riavvio. Nella serie valida ogni processo InferSSD
riceve `XDG_CACHE_HOME` e `INFERSSD_HOME` separati tramite
`{run_dir}`, mentre il profilo hardware resta condiviso. Tutte le
richieste dei due motori hanno elaborato 1.928 token senza ripristino
di KV e generato 64 token. InferSSD sceglie batch 2.304 e
posizionamento automatico con MTP disattivato. L'ExMekh abbinato usa il
profilo a 20 GiB e batch 512 indicato sopra.

| Motore e fase | Prefill nativo (token/s) | Decode nativo (token/s) | TTFT HTTP (s) | Richiesta HTTP (s) |
| --- | ---: | ---: | ---: | ---: |
| ExMekh, processo nuovo | 145,30 | 48,15 | 13,32 | 14,60 |
| InferSSD, processo nuovo | 622,05 | 68,13 | 3,31 | 4,07 |
| ExMekh, pesi caldi | 274,14 | 52,81 | 7,07 | 8,27 |
| InferSSD, pesi caldi | 716,23 | 69,60 | 2,96 | 3,70 |

Avvio mediano di 1,78 s in ExMekh e 11,83 s in InferSSD. La mediana
complessiva di avvio e prima richiesta è 16,61 s e 15,91 s. Il picco
VRAM osservato è 19.636 MiB e 23.790 MiB, con potenza mediana di
234,95 W e 167,03 W, temperature massime di 68 °C e 63 °C e
frequenze SM mediane di 1.980 e 1.995 MHz. Limite di 390 W.
Le continuazioni dei due motori differiscono in tutte le richieste
abbinate. InferSSD ha prodotto due continuazioni distinte per fase
fra le ripetizioni. I file sono in
`.test-tmp/qwen4-m8/t42-inferssd-private-cache/`, con comandi e
ambiente in `.test-tmp/qwen4-m8/t42-inferssd-private-cache-engines.json`.

## Contesto lungo e multimodalità (T44)

Il server CUDA della suite ha superato il test di recupero con 16 fatti
su 31.198 token di input, in 122,60 s. Il turno successivo ha corretto
entrambi i valori richiesti e mantenuto gli altri 14. Ha riutilizzato
31.290 token KV dei 31.340 di input e ha completato la richiesta in
3,90 s. Il server di prova usa contesto 131.072, chunk di prefill
1.024 e MTP disattivato.

Il gate Responses ha verificato due immagini con ordine distinto, il
riuso della cache vision e la restituzione ordinata di immagini da
strumenti. I sette test SDK hanno coperto OCR e lettura di un grafico,
tool annidati, output visivi, embeddings, cancellazione e retry. Gli
otto test embedding hanno coperto inoltre retrieval con testo, immagini,
video e audio. La suite HTTP usa lo stesso video con checksum già
presente nelle fixture embedding. La variabile `DS4_SUITE_HTTP_VIDEO`
consente di selezionare un campione diverso.

Sei casi della suite HTTP a 65.536 token sono passati insieme,
inclusi generazione, editing, idempotenza, ripresa e recupero dopo
disconnessione. La validazione del catalogo ha rilevato due campi
serviti che lo schema v1 non descriveva, `accepting_requests` e
`limits.image_reference`. Entrambi sono ora descritti come campi
opzionali. Il settimo caso, che verifica catalogo ed embedding per
token ID, è passato dopo la correzione sullo stesso server. Il giro
completo successivo ha passato tutti e sette i test in 185,89 s.

## Audit della cache durante la compattazione

Nel giro agent live a 131.072 token la richiesta 36 ha ripristinato e
consumato un checkpoint di conversazione da 81.920 token. La richiesta
37, dopo la compattazione, aveva 157 token e un prefisso di sistema di
86 token. Il log riporta 89 token in comune con la frontiera live e
zero token KV riutilizzati. Alla revisione base `3531f71`,
`tools/server_audit.py:established_persistent_system_cache` considera
qualsiasi restore più lungo del prefisso come prova di un checkpoint
separato per il sistema. In `ds4_server.c:ensure_resident_system_frontier`
la soglia di cattura era 128 token, mentre
`kv_cache_cold_store_target_request` richiedeva 512 token con la
configurazione di prova. Il checkpoint della conversazione conteneva
quindi dati successivi al prefisso e la richiesta 37 non poteva usarlo.
L'audit ora richiede la prova di un restore al confine esatto. I
controlli sui checkpoint del sistema effettivamente creati
rimangono attivi. La segnalazione separata per i 15,40 s cumulativi di
scrittura dei nove checkpoint durante la richiesta 35 è misurata.
Il replay dei tre record dopo la correzione dà zero violazioni e una
segnalazione per le scritture KV. Passano tutti i 16 test dell'audit,
inclusi il replay esatto al confine e il checkpoint lungo.

Nel giro completo di 168 richieste l'audit corretto segnala quattro
prefill a freddo alle richieste 107, 113, 114 e 119. Il trace mostra
che la richiesta 93 aveva catturato 3.291 token residenti e la 95 ha
registrato una frontiera diversa nello stesso slot. La presenza in
precedenza di una frontiera residente non prova che sia ancora
riutilizzabile. I quattro prefill sono osservati. Lo stato precedente
degli anchor su disco resta da ricostruire prima di attribuirli tutti
a regressioni del runtime.

Quattro terminazioni con errore alle richieste 66, 68, 70 e 72
provengono dai test che troncano intenzionalmente l'output strutturato.
La pressione sui checkpoint delle skill resta da qualificare. Nei
workflow file interrotti sono rimasti fino a sei frame attivi per
1.232.061.940 byte registrati, prima dello spegnimento del server.

## Verifiche server e agent non live

Sono passati `ds4_test --server`, `ds4_server_test`, i test HTTP
nativi, quelli del server interattivo e quelli sulla durata delle
allocazioni host. Passano i test del planner Qwen4 e delle letture
indicizzate. Passano anche i 34 test Python di qualificazione server,
vision, downloader e launcher, e le suite CPU di riferimento per
Gemma media e Qwen-Image.

Il controllo del tokenizer confronta 11 prompt Chat Completions e
un prompt Responses con gli ID ufficiali congelati. I 1.467 test
agent non live sono passati con la copertura disattivata durante
l'esecuzione di verifica. I due nuovi casi dell'audit sono stati
eseguiti nel gruppo mirato dopo la correzione.

## Agent live

Il giro Qwen4 a 131.072 token ha passato 60 casi funzionali, saltato
cinque casi `exit_agent` per timeout e interrotto un caso Deep Agent
che continuava una chiamata tool. I 25 casi successivi sono stati
eseguiti con un limite di 240 s per caso. Cinque workflow file hanno
raggiunto quel limite. I tre casi Playwright delle immagini avevano
una fixture incompatibile con il client HTTP fornito da Agent e un
controllo di pubblicazione sensibile al Markdown. La fixture ora
osserva il client esistente e conserva il trasporto di cancellazione.
Il controllo di pubblicazione usa il prefisso stabile del messaggio.

Nel nuovo giro Playwright i tre casi arrivano tutti al modello.
Il primo ha invocato l'editing su un allegato instradato solo all'LLM
e il tool ha rifiutato il riferimento. Nel secondo Qwen4 ha invocato
due volte la generazione di due immagini, ottenendo quattro PNG
invece dei due previsti. Nel terzo ha prodotto due chiamate con
`idempotency_key` contenente un ritorno a capo seguito da `null`.
Il client ha restituito `APIConnectionError` prima di inviare le
richieste al server. Il valore esatto è stato rifiutato anche nel
controllo isolato di `h11` con `LocalProtocolError`. I tre gate UI
restano aperti.

## Stress test e regressioni (T45)

Il test CUDA standalone ha superato **100/100 cicli consecutivi** a
contesto 1.024. Tempi cumulativi di park e resume pari a 28,330 s e
25,433 s. Le capacità dopo ogni resume sono rimaste a 618.321.408 byte
device e 35.660.072 byte host. Dopo ogni ciclo i token e i 248.320 logit
del fronte coincidevano bit per bit. Sono passati anche il ripristino
SSD, il rifiuto del checkpoint incompatibile, la cancellazione di
salvataggio e ripristino e la continuazione dopo restore.

Il test live ha iniettato `EIO` nelle letture posizionali del solo
shard Engram. Il server ha risposto HTTP 500, ha mantenuto attivo il
processo e ha restituito lo stesso testo greedy del controllo al retry.
Il client è stato poi disconnesso mentre la fixture tratteneva una
lettura Engram. La diagnostica ha registrato la cancellazione e il
retry ha dato lo stesso esito del controllo. Il server ha rifiutato
un budget VRAM di 2 GiB a fronte di 5,34 GiB non espellibili. I test
kernel CUDA Qwen4 e tre test agent live Qwen27 con audit strict
(Quick Chat, tool e PDF a due pagine) sono passati.
La fixture intercetta anche le letture fortificate di glibc. I GGUF
vengono solo letti. Il test indipendente di inferenza ha confermato
tokenizzazione, greedy prefill/decode, parità fra modalità di storage
e il primo token atteso del caso QSA oltre il budget di attenzione.

Lo shard Flash Next Q2 da 137,10 GiB non era disponibile sul nodo.
Il probe di trasferimento HTTP ha misurato circa 14,8 MB/s su 16 MiB,
equivalenti a circa 2 h 46 min per acquisire il peso a quella velocità.
La regressione live Flash resta aperta.

```bash
mkdir -p .test-tmp/qwen4-m8
model=gguf/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
make CUDA_ARCH=sm_86 tests/test_agentic_checkpoint ds4 ds4-server
DS4_TEST_MODEL="$model" DS4_AGENTIC_FAST=1 DS4_QWEN4_PARK_CYCLES=100 \
  ./tests/test_agentic_checkpoint
python3 tests/test_qwen4_ssd_fault.py --model "$model" \
  --log .test-tmp/qwen4-m8/engram-fault-server.log
python3 tests/test_qwen4_35b_live.py --model "$model" --sparse
```

SHA-256 del backbone `078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d`.
SHA-256 dello shard Engram `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`.

## Log e stato della release

`.test-tmp/qwen4-m8/combined-server.log` conserva 4.237 righe da
51 log di server, prove di guasto e benchmark. L'indice
`.test-tmp/qwen4-m8/server-log-review.json` riassume 191 richieste
con diagnostica strutturata e le righe che richiedono attenzione.
Nei log consolidati non compaiono OOM, errori CUDA fatali o crash.
Gli audit strict isolati di Qwen27 e dei due ultimi giri della suite
nativa sono passati. L'audit strict del giro completo Qwen4 resta
aperto per i quattro prefill a freddo e il costo delle scritture KV.

La release resta aperta per i workflow file, i tre gate UI di
generazione e routing, i checkpoint delle skill dopo timeout, il
corpus di qualità visiva e le regressioni Flash Next Q2, Metal e
ROCm. La valutazione dell'harness e dei prompt è rimasta fuori dal
giro. BFCL e il confronto fra modalità di history rimangono nel
registro T43.
