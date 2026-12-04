# T03 · Baseline prima del porting Qwen4

## Evidenza locale del 4 dicembre 2026

Checkout `344ae43c40f80c07b630c47a9ecd4a283de71e7a`. Il tentativo
pre-modifica con `ds4-bench --cpu`, Qwen3.8-27B, prefisso di 512 token e
8 token di decode è terminato con exit 2. Il lock era detenuto da un
server di suite attivo. Il backend CPU è inoltre escluso dall'engine
Qwen27 per l'inferenza. Nessun dato di timing del tentativo entra nella
baseline. La RTX 3090 aveva 1.453 MiB di VRAM libera e un link Gen 4 ×2.

Il checkpoint Qwen27, il relativo MTP e il projector erano presenti.
La ricerca locale ha trovato solo il lock del checkpoint Flash Next Q2,
il cui artefatto atteso misura 147.207.127.040 byte. Il volume Windows
che ospita il VHDX WSL aveva 45 GiB liberi.

| Misura | Qwen27 CUDA | Flash Next Q2 CUDA streamed |
| --- | --- | --- |
| Prefill/decode a 512, 4K, 16K, 32K, 64K e 128K | Da acquisire su GPU disponibile | Mancano checkpoint e GPU disponibile |
| TTFT freddo e caldo, decode MTP e acceptance | Da acquisire su istanza dedicata | Da acquisire su istanza dedicata |
| Peak VRAM, RAM, PCIe, letture SSD | Da acquisire insieme alle latenze | Da acquisire insieme alle latenze |
| Checkpoint, skill e ritorno al parent | Da acquisire con percorso agentico | Da acquisire con percorso agentico |
| Parking, generazione immagini, restore, input visivi | Da acquisire con il bundle compatibile | Da acquisire con il bundle compatibile |

Il gate T03 resta aperto. I risultati storici della
[residenza Flash sulla 3090](../qwen38-flash-3090-residency-20261003.md),
della [suite nativa](../native-suite-t00-20261020/) e del
[checkpoint vision Qwen27](../../architecture/qwen27-vision-checkpoint-20261001.md)
sono riferimenti con condizioni proprie.

## Riproduzione a partire dal sorgente congelato

Compilare `ds4-bench`, `ds4-server` e `tools/probe_suite_baseline` dal
commit sopra. I tre eseguibili disponibili al momento del tentativo
avevano questi hash.

| Binario | SHA-256 |
| --- | --- |
| ds4 | `5359641dee1ec06adeb9f05df05cd91abc7c676345c6911a5ef98808931a895c` |
| ds4-bench | `ab0289f26f24ce6a76e4b26616697a209824e19c5e5d353cef3af3dd95401812` |
| ds4-server | `bb9c5cf3c511dfc9a5c7c92bdf54350a13bd47705afca77c806045c5ef0bcc2b` |

Usare gli stessi prefissi e lo stesso numero di token di decode per
entrambi i modelli. Per ogni lunghezza eseguire `ds4-bench --cuda` a
frontiera singola con `--ctx-start N --ctx-max N --ctx-alloc $((N+64))`,
`--gen-tokens 32 --repetitions 5` e output CSV. Eseguire target-only e MTP
in processi separati. Per Flash fissare i parametri del launcher tiered e
registrare contatori H2D, SSD e cache insieme al CSV. Per TTFT e lifecycle
usare i driver HTTP/agentici in `tools/` e un server dedicato, registrando
TTFT cold e warm separatamente dalla latenza di prefill e decode.
Conservare il profiler e il report grezzo dei workflow vision e parking.
