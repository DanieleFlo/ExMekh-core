# Seconda verifica di antirez/ds4 sul fork, 31 dicembre 2026

**Ordine consigliato**

1. Rendere le proposte NextN indipendenti dalla conversazione precedente.
   Il problema è riproducibile con due storie diverse e lo stesso prompt.
2. Profilare e integrare la convoluzione CUDA a blocchi. Poi evitare la
   proiezione IQ quando tutta l'attenzione è densa e MTP è disabilitato.
3. Per l'agente, riconoscere i cicli senza progresso e rendere incrementale
   la ricerca nelle conversazioni compattate.

La sezione [Risultati e decisioni](#risultati-e-decisioni) riporta i dati.
I [comandi](#riproduzione) e i sorgenti delle prove accompagnano le misure.
Il runtime e le impostazioni restano invariati.

## Protocollo deciso prima delle prove

Base `2294c6f2fbef4a3f737134dcb0ffc15811a70b23`, origine
[antirez/ds4 18495dcc](https://github.com/antirez/ds4/commit/18495dccf94a1f15c5e3442437dcfc01f1649859),
invariata dopo `git fetch --no-tags upstream main`. Dal punto comune
`0aaea5a238fb41a35106a551e73c8409dfb751ac` ci sono 444 commit nel ramo
upstream. Il [primo port](../../diagnostics/upstream-18495dcc.md) ha già
trasferito il campionamento esatto e il reset della profondità. Qui si
valutano opportunità residue senza cambiare kernel, dispatch o default.

### MTP per primo

[Il criterio di scelta del vocabolario](https://github.com/antirez/ds4/commit/bfa6ff324a1c4103a7d93951c95bea4fd6740ff3)
in `ds4.c:qwen4_draft_prefix` usa le prime 98304 righe della testa di
proposta quando nella finestra di 32 token ci sono meno di due ID alti,
esclusi i quattro delimitatori. Onora le opzioni esplicite e la modalità
qualità. Il verificatore continua a usare tutte le 248320 righe.

Nel fork `ds4.c:qwen4_graph_mtp_steps_inner` usa già
`DS4_QWEN4_MTP_DRAFT_ROWS` per l'argmax GPU senza logits richiesti.
Il ramo di confidenza del predittore Mamba richiede la testa completa.
`qwen4_prefix_enabled` richiede temperatura zero. La prova a temperatura
positiva isola la scelta delle righe, senza stimare quella interazione.
Il supporto NextN BF16 di `f427509c` e la prova di `7d359722` superano
il precedente vincolo Q8_0 descritto in `ud-q8-audit-mamba-20261229.md`.
Vedere `cpu-misses-mtp-mamba-20261229.md`, `mtp.md` e
`mamba-ssd-mtp-prefix.md`. Il beneficio varia con il carico e la frequenza
delle verifiche riuscite.

Sono stati riletti gli snapshot di `.test-tmp/q4-review-20261229/up/`.
Transformers `ade58b2e77395ce98de234af58736bef63c0245b`,
`src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`, esclude i
pesi MTP dal target e calcola i logits della testa completa. Strata
`233fe3b3d56092434d36943ce7128b102cda3534`,
`engine/src/core/mtp.cpp`, supporta un sottoinsieme esplicito, che non
equivale a un prefisso dinamico. llama.cpp
`3234c400b5191de9bab75da54f77ef7c700f6f34`,
`src/models/qwen4exp.cpp:graph_mtp`, mantiene il grafo di proposta
separato. Queste fonti non danno misure del prefisso sul GGUF locale.

Si confrontano in processi successivi target, NextN completo e NextN con
limite fisso. Confrontare stdout esatto contro il target prima di leggere
i tempi. Misurare separatamente prefill, decode, durata CLI e accettazione.
Ripetere il gate locale su entrambe le configurazioni MTP. Il limite
fisso misura la sensibilità al taglio del vocabolario. Il selettore
adattivo richiederebbe una prova a parte.

### Perimetro della prova isolata sulla convoluzione

Prima del confronto è stato letto l'header GGUF dei due shard con
`header()` dal file `.test-tmp/q4-review-20261229/inventory.py`.
Il tensore `blk.0.ssm_conv1d.weight` è FP32, 4 per 8192. Le forme e i
tipi sono distinti da quelli dei test storici Flash. Nelle proiezioni
del blocco 0 `attn_qkv_gate` è BF16 2048 per 12288.
`output.weight` è BF16 2048 per 248320. La quantizzazione degli esperti
non determina il tipo delle proiezioni dense.

- Fonte [95d7a203](https://github.com/antirez/ds4/commit/95d7a20369004573e47f42726870fd5a3e5fe575),
  poi [c3b75789](https://github.com/antirez/ds4/commit/c3b757894f0c8703549865689b1e2a8b13fd3714).
  Nel file `ds4_qwen4_conv.cuh` del tip, `launch_conv` richiede più di
  una tile di 64 token, al massimo 65535 tile, K=4 e nessuno snapshot.
  `conv_boundary` salva tre righe prima della scrittura in place.
  `tests/test_qwen4_kernels.c:test_conv_tiles` confronta output e history.
- Nel fork `ds4.c:qwen4_graph_linear` usa le due vie
  `ds4_qwen4_cuda.cuh:ds4_gpu_qwen4_gdn_front_tensor` e
  `ds4_gpu_qwen4_conv_stream_tensor`. Entrambe eseguono il ciclo seriale.
  `ds4_metal.m:ds4_gpu_qwen4_conv_stream_rows2_tensor` e i casi snapshot in
  `tests/test_qwen4_kernels.c` richiedono di preservare lo stato intermedio.
  Le misure GDN di `cuda-optimization.md` includono altro lavoro e non
  identificano il peso della sola convoluzione sul 35B.
- Alle revisioni esterne sopra, Transformers `causal_conv1d_update` e
  `causal_conv1d_fn` definiscono la coda causale e l'attivazione, senza
  prescrivere le FMA del backend. In llama.cpp `src/models/qwen4exp.cpp`
  costruisce la finestra, `ggml/src/ggml-cuda/ssm-conv.cu` ha anche una
  variante a gruppi di 32 token e un percorso con stato. La disposizione
  degli input non equivale alla sovrascrittura in place del fork. Strata
  `engine/src/kernels/cuda/native_gdn_preprocess.cu:native_gdn_conv_silu`
  vincola i tap a quattro. `fused_gdn.cu:gdn_conv_l2_kernel` fonde anche
  la normalizzazione. `engine/tests/gdn_tc_sm75_check.cu` riguarda lo
  scan su Turing, non valida la coda convolutiva su Ampere.
- Prova di laboratorio senza modifica al runtime. Confrontare i due kernel
  originali con identici input FP32 sintetici, SiLU del fork, C=8192,
  K=4. Includere il costo del kernel che salva i bordi. Escludere copie,
  allocazione e I/O. Richiedere identità binaria di tutte le uscite e
  delle tre righe di history prima di interpretare i tempi. Un port
  richiederebbe ancora il profilo completo e i gate indipendenti.

## Risultati e decisioni

### 1. Correggere il prefisso del predittore prima di tarare MTP

Il cambio di prompt in una sessione riusata influenza le proposte del
NextN sperimentale. In `ds4.c:ds4_session_sync`, il reset azzera
`mtp_pos`. La chiamata a `qwen4_graph_forward_prefill_tokens` passa
dal solo modello principale. Le cache del predittore restano residenti
per scelta esplicita (`ds4.c:60516`). Il troncamento in
`ds4_qwen4_kv.cuh:ds4_gpu_qwen4_kv_truncate` ha effetto sulle cache
paginate. Il primo passo di proposta scrive alla posizione corrente e
l'attenzione legge il prefisso. Il solo reset della profondità adattiva
non sistema queste righe.

**Riproduzione su RTX 3090.** [Il test](ds4-upstream-20261231/nextn_probe.c)
legge gli stati interni senza sovrascriverli. Usa la stessa sessione e lo
stesso seed. Prima genera una risposta di riferimento al prompt B con
`ds4_session_eval`. Poi esegue A→B due volte e C→B due volte. A e C sono
prompt differenti da 15 token, entrambi seguiti da 40 token generati. B è
lo stesso prompt italiano da 43 token, senza riuso del prefisso. A ogni
sincronizzazione di B si confrontano le posizioni da 15 a 42 comprese.

- In tutti e quattro i passaggi le **28 righe su 28** di K, V e IK
  precedentemente valorizzate sono rimaste identiche byte per byte.
  Il cursore del predittore è passato da 55 a 0 e quello del target a 43.
- Con la stessa storia, il primo stato nascosto di 32768 byte coincide e
  coincidono le proposte in tutte le posizioni comuni, 15/15 e 16/16.
  Cambiando storia cambia il primo stato. Il primo argmax resta 6138,
  poi **3 proposte su 12** a posizioni confrontabili differiscono in
  ciascuno dei quattro confronti incrociati. Le coppie hanno percorsi
  di verifica diversi, perciò si contano solo posizioni comuni.
- I token confermati su B coincidono con il target per **24/24** in ogni
  prova. [Dati grezzi](ds4-upstream-20261231/nextn.txt). Il test dimostra
  la dipendenza delle bozze dalla storia precedente. Non misura la perdita
  media di accettazione o un errore nei token emessi.

**Port da preparare.** [92f57fc4](https://github.com/antirez/ds4/commit/92f57fc4d704bdd49a28d5d1d912a5aa6ad41301)
prepara K/V, chiavi dell'indicizzatore e aggregati durante il prefill,
senza eseguire esperti e testa di uscita NextN. Conserva l'ultima riga
del modello principale finché è noto il token successivo.
[cd1c5507](https://github.com/antirez/ds4/commit/cd1c5507b660a2e0348520d34501dac1bdb2aafb)
aggiunge una via economica che azzera le righe storiche, ricalcola i blocchi
parziali e mantiene la riga in sospeso. L'originale sceglie in funzione
dello streaming su SSD. Il nostro profilo è ibrido, con esperti NextN su
CPU. Confrontare le due vie sul profilo reale prima di scegliere il default.

Un port va esteso al ripristino delle sessioni e ai percorsi locali di
verifica e rollback. Versionare il formato dei checkpoint, invalidare
payload senza prefisso canonico, distinguere righe confermate e provvisorie.
Ripetere il test con due prompt precedenti, poi append, prefill a blocchi,
rifiuto con sostituzione, rewind, salvataggio e ripresa, greedy e sampling
esatto. Includere il passaggio a sparse attention e il replay lungo di
[a6ad6361](https://github.com/antirez/ds4/commit/a6ad6361cad41ee46fa459cfcaedcba88a4e343c).
Misurare separatamente primo token, prefill, token accettati/s e durata
della richiesta, confrontando i token e lo stato RNG con il target.

### 2. Portare la convoluzione a blocchi come primo esperimento CUDA

[Misure grezze](ds4-upstream-20261231/conv.csv) e
[driver di confronto](ds4-upstream-20261231/conv_probe.py).
Per ogni T, quattro coppie di riscaldamento e 32 misurate in ordine
alternato AB/BA. Input e stato ripristinati su GPU prima di ogni misura.
Eventi CUDA sullo stesso stream. L'operazione upstream include
`conv_boundary` e `conv<true>`. Confronto binario di tutte le uscite e
della coda sulla prima coppia di riscaldamento e sull'ultima misurata.

| Token | Seriale, mediana µs | A blocchi, mediana µs | Rapporto | Uscite e coda |
| ---: | ---: | ---: | ---: | --- |
| 65 | 30,720 | 18,432 | 1,67× | identiche |
| 128 | 59,392 | 24,576 | 2,42× | identiche |
| 256 | 148,480 | 36,864 | 4,03× | identiche |
| 513 | 288,768 | 53,248 | 5,42× | identiche |
| 1024 | 537,632 | 111,104 | 4,84× | identiche |
| 2048 | 1073,152 | 201,728 | 5,32× | identiche |

Sono tempi di una singola convoluzione isolata con dati sintetici. Il
GGUF ha 30 convoluzioni di questa forma. La CLI usata nella prova MTP ha un limite
di prefill di 512 per il contesto scelto. Prima di stimare il guadagno
sulla richiesta profilare le forme effettive e la frazione di tempo spesa
qui. Riservare `ceil(T/64) * 3 * C * sizeof(float)` solo quando c'è margine
nel budget di memoria (3 MiB a T=2048). Mantenere il percorso seriale per
snapshot, verifiche brevi, memoria insufficiente e forme non ammesse.
Ripetere il confronto con attivazioni registrate, poi il gate indipendente
sul modello completo a criteri invariati. Altri backend e modelli restano
`NOT_VERIFIED_ON_HARDWARE`.

### 3. Evitare proiezioni inutilizzate nel prefisso denso

[29607116](https://github.com/antirez/ds4/commit/29607116c3ffd50b6e66d8baa1a9708ac47093c1)
sposta la decisione prima della proiezione delle query dell'indicizzatore.
Il fork ha già un ramo denso in `ds4.c:qwen4_graph_attention_core`, ma
`qwen4_graph_attention_front` calcola IQ anche lì, sia nel prodotto
multiplo fuso sia nel ramo separato. La preparazione successiva la normalizza.

Nel GGUF locale, `top_k=2048`, rapporto 4, quindi 512 blocchi e prima
posizione sparsa `(512+1)*4-1 = 2051` con indici da zero. Le dieci matrici
IQ BF16 da 2048×512 corrispondono a 20 MiB di pesi complessivi. È una
dimensione statica. I byte realmente letti dalla VRAM dipendono dalle cache.
Per blocchi interamente densi del target senza MTP si possono omettere IQ
e la sua normalizzazione. Conservare K, V, IK e tutte le chiavi aggregate.
Lasciare intatti i blocchi misti, la forma dei prodotti rimasti e il ramo
MTP. Provare 2050, 2051, 2052, blocchi a cavallo, T=1/2/3/128 e destinazioni
IQ riempite con sentinelle. Nessuna stima di accelerazione senza misura.

### 4. Altri kernel da selezionare per forma e hardware

| Idea upstream | Differenza locale e prossima prova |
| --- | --- |
| [BF16 per T=1/2](https://github.com/antirez/ds4/commit/739646ff46df3a2af9811078156f4fcaa4788c3a) | Le larghezze 2048/4096/8192 sono rilevanti. In `ds4_qwen4_cuda.cuh:dot` e `matvec_rows` il tipo 30 percorre gli elementi a passo 32. Il kernel upstream raggruppa quattro elementi consecutivi per lane. Cambia l'ordine di accumulo. Provare a srotolare il ciclo mantenendo l'ordine locale, con confronto bit per bit. |
| [DeltaNet a due righe](https://github.com/antirez/ds4/commit/83356ca91afd6d09422bc23af601ceb203cdd4d9) | Con D=128, T>8 e basi allineate il fork usa già `float4` e quattro righe per warp. Confrontare due contro quattro righe con gli stessi accessi vettoriali. Misurare registri, occupazione, tempi e snapshot. |
| [Selezione radix stabile](https://github.com/antirez/ds4/commit/782b7cf05e3a326803e4bc3298e7f5ba19aa5eb3) | Valutare la scansione parallela di `ds4_qwen4_index.cuh` nel ramo generico di `ds4_gpu_qwen4_idx_select_tensor`. Preservare le varianti locali in registri per T≤8 e a istogrammi per warp su sm_86. Importare i test sull'ordine degli ex aequo. |
| [Q8 dense](https://github.com/antirez/ds4/commit/32604bc6de8c08e5794080a9a206b0ed8f4adc43) e [Q4_K esperti](https://github.com/antirez/ds4/commit/c2c280a9631d3ff3be8e959f131053a45c011acb) | Bassa priorità con questo GGUF. Le 120 matrici degli esperti del target sono Q8_0. Anche `per_layer_token_embd` è Q8_0. La testa e le grandi proiezioni dense esaminate sono BF16. [b7615c14](https://github.com/antirez/ds4/commit/b7615c141f4c4100d1a4e23366b10ef36e176823) limita l'intervento Q8 al singolo token. |

### 5. Vocabolario NextN e costo del verificatore

[13 esecuzioni CLI](ds4-upstream-20261231/mtp.csv). Ogni riga è un processo.
I confronti usano lo stesso prompt, seed e opzioni di campionamento. I
valori di decode sono mediane, in token/s. Per ogni modalità MTP ci sono
due prove sui primi due prompt e una sul terzo. Per il target una per
prompt. Accettate/cicli è riportato per singola esecuzione.

| Caso | Target | 248320 righe | 98304 righe | Accettate/cicli, completa → ridotta |
| --- | ---: | ---: | ---: | --- |
| Sequenza numerica | 15,35 | 18,14 | 17,85 | 31/32 → 31/32 |
| Codice in italiano | 16,34 | 13,34 | 12,73 | 31/32 → 29/34 |
| Spiegazione in cinese | 14,44 | 12,07 | 10,44 | 21/41 → 16/46 |

I dieci stdout MTP coincidono byte per byte con i tre riferimenti.
Per entrambi i limiti il test indipendente `--qwen4-sampled-draws` ha
confermato 32 token, 16 verifiche, 15 accettazioni e stato RNG finale
`8671275529815323314` sia con top-k 20 sia con top-k 0. Superati anche
`--prompt-prefix-qwen` e `--session-rewind-resample`.

Lasciare invariato il default. Il campione è piccolo e la macchina non
era riservata. L'accettazione alta da sola non garantisce un decode più
rapido. Il limite fisso non dà un guadagno ripetibile. Riesaminare il
selettore adattivo soltanto dopo aver stabilizzato il prefisso NextN.
La [cronologia ufficiale di Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B/commits/main)
riporta ancora `c93e56b88723044caa5fb44d752795e41f7a0cc8` dopo
`e45bb9529f2e6c3f4c2c91984926a3e1619f296d`. Vedere il
[confronto dei puntatori agli shard](cuda-prefill-decode-20261212.md).
Questa prova usa il blocco 40 incorporato nel GGUF UD. Nessun sidecar
separato del 35B era presente in `gguf/`. Il [precedente confronto del
sidecar](mamba-ssd-live-qualification.md) riguarda un altro manifest.

### 6. Agente e strumenti

Verificati `exmekh_lib` a `724adbe066714b67b7c6e3efc1067cc0fb38e32d`
e il bridge in `agent/src/exmekh_agent/exmekh_bridge` alla base del fork.
Il runtime C originale non è l'agente distribuito qui.

**Prima scelta, interrompere i cicli senza progresso.**
[c3800535](https://github.com/antirez/ds4/commit/c380053510ea9c1ecc1b12086d8fbfb4fc2cc2e3)
in `ds4_agent.c:agent_loop_record_round` confronta ragionamento lungo
(almeno 128 token), risposta, chiamate e risultati completati. Dopo tre
ripetizioni consecutive dà un suggerimento, alla quarta mette in pausa.
Esclude status, stop, processi in corso e immagini. Il nuovo input azzera
il contatore. Il solo comando ripetuto è insufficiente.

In `exmekh_lib/src/exmekh_lib/core/agents/node/node_runtime.py`,
`_route_until_complete` prosegue dopo la consegna dei risultati. È il punto
dove verificare il batch completato, usando `ToolResultRecorder` per
associare risultati e argomenti effettivi. Conservare soltanto l'impronta
del ciclo precedente e il contatore per turno. Ignorare ID di trasporto,
PID e tempi, mantenere stato d'uscita e contenuto. Escludere job pendenti,
interruzioni, allegati e polling intenzionale. Resettare anche su steering e
cambio di sottoagente. In `agent/` visualizzare motivo e possibilità di
ripresa. Evitare di eseguire nuovamente operazioni con effetti collaterali
per verificare se siano ripetitive. Il recupero
[entro un singolo blocco](https://github.com/antirez/ds4/commit/859d5381b8071de3f6f1fb922bc196d2ab804a39)
richiede il controllo del decoder sui token di chiusura, assente nel
normale stream remoto.

**Seconda scelta, ricerca incrementale nella cronologia.**
L'originale [registra separatamente i turni visibili](https://github.com/antirez/ds4/commit/338a78b444b0653af15fa576ac3bcdc9ecde71f6).
Il fork espone già `get_execution_history(query=...)`.
`history/conversation_search.py:_entries` invoca `archive.expand` e
`history/compaction.py:ModelContextCheckpoint.expand` copia con
`deepcopy` ogni messaggio raggiungibile prima di poter restituire la
prima pagina. Si può aggiungere un iteratore di sola lettura che attraversi
solo i riferimenti del ramo attivo, preservi la protezione dai cicli e si
fermi alla corrispondenza successiva al limite. Lasciare la copia completa
alle viste di ispezione e ripristino. Testare rewind, rami abbandonati,
compattazioni annidate, paginazione e filtro di output privati.

[Prova sintetica](ds4-upstream-20261231/history_probe.py) sul percorso
attuale, Python 3.13.15, due chiamate preliminari e 15 cronometrate.
Si richiedono due risultati e si controlla che la pagina successiva inizi
dal terzo. Tutte le corrispondenze necessarie sono in testa. Creazione
dell'archivio e verifica XML escluse dal tempo. Mediane di 122,051 µs
per 100 messaggi, 862,897 µs per 1000 e 8562,623 µs per 10000.
[Campioni](ds4-upstream-20261231/history.csv). È il costo attuale con
messaggi brevi. Il guadagno del nuovo iteratore resta da misurare.

**Altre decisioni.**

- [Timeout per inattività](https://github.com/antirez/ds4/commit/689f28bef4a0f03ea12166799db2404c737cdaf1).
  In `ds4_agent_api.h` anche un keepalive SSE conta come traffico.
  Distinguere il timer di rete dal limite complessivo intenzionale di
  `core/providers/interactive_openai.py` e `interactive_transport.py`.
  Preservare il contratto di `test_logical_timeout_is_not_reset_after_the_pause`.
  Su disconnessione verificare la ricevuta dell'operazione e l'ID esistente.
- [Ripresa di chiamate lunghe](https://github.com/antirez/ds4/commit/0636e2a22b7fe1af7e7dbfbe3feb4423b1d01010).
  Riservare spazio prima dell'apertura di una chiamata. Per edit e comandi
  accettare soltanto JSON completo e riprendere dallo stato confermato.
  Provare interruzioni a metà stringa UTF-8, tra argomenti, dopo l'effetto
  e prima della ricevuta. Evitare il reinvio automatico di azioni ambigue.
- [Rimozione del ragionamento storico](https://github.com/antirez/ds4/commit/281baea2e9dba7d5165b45553a38ba4e9053f19d).
  Il mapper standard dell'SDK `ToOpenAIChatCompletionMapper.map_assistant_message`
  già serializza testo e chiamate senza un campo di ragionamento. Il bridge
  usa `ds4_prompt.py` anche per le stime di contesto. Misurare i dati
  effettivamente inviati per provider prima di eliminare altro. Conservare
  originali, turni aperti e dati per il rewind.
- [Validazione PNG](https://github.com/antirez/ds4/commit/9591ffda3e3319d70ecff9227e5cdc9628a3e237).
  Esistono già `image.verify()` in `core/models/native_suite.py` e
  `core/web_navigation/image_discovery.py`. Aggiungere eventualmente test
  per file troncati su altre vie d'ingresso, evitando una seconda decodifica
  sui percorsi già coperti.

## Riproduzione

WSL Ubuntu 24.04, Intel i9-14900K, RTX 3090 sm_86, CUDA 12.4, driver
617.42. Profilo CUDA standard, collocamento ibrido, NextN BF16 su CPU.
I comandi seguenti partono dalla radice alla revisione indicata, con
`upstream/main` disponibile localmente e binari CUDA già compilati.

```bash
git fetch --no-tags upstream main
git rev-list --count 0aaea5a238fb41a35106a551e73c8409dfb751ac..18495dcc
ev="$PWD/docs/performance/qwen4-35b/ds4-upstream-20261231"
mkdir -p .test-tmp
d=$(mktemp -d "$PWD/.test-tmp/ds4-audit.XXXXXXXX")
set -a
source <(tr -d '\r' <config/qwen4-35b-cuda-standard.env)
set +a
export DS4_TEST_MODEL=gguf/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
TMPDIR="$d" python3 "$ev/conv_probe.py" > "$d/conv.csv"

probe_cli() {
    local mode=$1 rows=0 flag=--qwen4-35b-mtp-experimental
    if [[ $mode == target ]]; then flag=--no-mtp; fi
    if [[ $mode == short ]]; then rows=98304; fi
    DS4_QWEN4_MTP_DRAFT_ROWS=$rows ./ds4 --cuda -m "$DS4_TEST_MODEL" \
      --ctx 512 -n 64 --nothink --seed 919279 --temp 0.85 --top-p 0.95 \
      --min-p 0.01 "$flag" -p "$2"
}
probe_cli full 'Write the numbers from one to one hundred.'
for rows in 0 98304; do
    DS4_TEST_QWEN4_35B_MTP=1 DS4_QWEN4_MTP_DRAFT_ROWS=$rows \
      ./ds4_test --qwen4-sampled-draws --prompt-prefix-qwen --session-rewind-resample
done

cc -O3 -ffast-math -march=native -std=c99 -D_GNU_SOURCE -fno-finite-math-only \
   -I. -c "$ev/nextn_probe.c" -o "$d/probe.o"
objs=$(make -n -W ds4_cli.o ds4 | awk '/-o ds4 ds4_cli.o/{
    for(i=1;i<=NF;i++) if($i ~ /\.o$/ && $i!="ds4.o" && $i!="ds4_cli.o")print $i}')
/usr/local/cuda/bin/nvcc -arch=sm_86 -Xcompiler -pthread -o "$d/probe" \
   "$d/probe.o" $objs -lm -lcudart -lcublas
DS4_QWEN4_MTP_DRAFT_ROWS=0 "$d/probe"
(cd agent && PYTHONPATH=src .venv/bin/python "$ev/history_probe.py")
```

Per le 13 chiamate usare l'ordine di `mtp.csv` e `probe_cli` con i prompt
seguenti. Il CSV riporta anche il tempo di processo con orologio monotono,
le velocità stampate dalla CLI e lo SHA-256 dello stdout grezzo.

- `seq` — `Write the numbers from one to one hundred.`
- `ita` — `Scrivi una funzione Python che unisca due liste ordinate senza duplicati. Includi un esempio.`
- `han` — `请用中文详细解释为什么天空是蓝色的，以及日落时的颜色变化。`

Verifica dei contratti esistenti in locale.

```bash
(cd exmekh_lib && PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider \
    tests/core/agents/node/test_tool_call_executor.py \
    tests/core/history_compaction/{test_archive_recall,test_compactor}.py \
    tests/providers/{test_interactive,test_interactive_failure_boundaries}.py)
(cd agent && PYTHONPATH=src .venv/bin/python -m pytest -q -rs -p no:cacheprovider \
    -o addopts="" tests/{test_auto_compaction,test_context_usage,test_chat_history_preservation,test_steering_rewind,test_stream_timing}.py)
```

SDK, 235 superati. Agente, 166 superati, un test live disattivato
(`test_steering_rewind.py:1348`). Il primo lancio della selezione dell'agente
con le opzioni globali è uscito con errore di copertura, 54,99% rispetto al
100% richiesto per l'intero pacchetto. Il comando riportato ripete i test
mirati senza le opzioni globali. Nessun cambiamento alle soglie del progetto.
La copertura della suite completa resta da verificare.

### Impronte SHA-256

Gli hash dei pesi vengono dai manifest locali `*.verified.json`.
Per CSV e testo si usano i file con terminatori LF come registrati in Git.
L'eseguibile NextN è un artefatto temporaneo. Il sorgente e i campioni
rimangono nella cartella del report.

| Artefatto | SHA-256 |
| --- | --- |
| UD-Q8_K_XL shard 1 | `2a199b175fe27557ead317ce53982960ea8c9d507fa35cee965664155fe572de` |
| UD-Q8_K_XL shard 2 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| ds4 | `0f1ba44019d9b646ce4eaebba7ba2c259de1e6ef68d1f792d0b69d73c6dfc60f` |
| ds4_test | `d66f563b09b370544db25b02a09a7f833768b7c7965dd4ec570e9e13b4eb2b3d` |
| ds4_qwen4_cuda.cuh locale | `64d819997de97321de87346eb4db6095560caaa8874fbee0dfcdb22bbf46e15f` |
| ds4_qwen4_conv.cuh originale | `51394001780925ff9f049c8df02f9b7c29df2e94f8df0db962920aca8bba5687` |
| eseguibile diagnostico NextN | `542102d2ab1a5c0ddf05d55fea26406837028809836f85b391f2d184f481fe23` |
| nextn.txt | `c4e77844b73963434c698cde459e5e4891ba613553d428d9799bc1f71353fe33` |
| conv.csv | `018a377f9962c7fc1533e403206629c0eb966ee9902331053938f724cc15a387` |
| mtp.csv | `13ea6ed7b519cc2964e787c330d7584f98d1cedab80e5b471b7102382841879a` |
| history.csv | `9922dd6b14c870ab10262e9b268d7f268a8583a55580914c370cfba9785241d6` |
