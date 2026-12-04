# T06 · Quantizzazioni miste Qwen4-35B-A3B

Il supporto del loader e degli oracle GGUF è fissato al profilo Unsloth
UD-Q6_K_XL. Gli altri formati qui documentati sono campioni di confronto.
[Vincolo applicato nel loader](qwen4-35b-gdn.md)

## Evidenza e confronto prima dell'intervento

Gli inventari degli header del [gate T05](qwen4-35b-loader.md) mostrano il
contratto per singolo tensore. Gli shard Unsloth provengono dalla revisione
`85a51187d937d87d799be9a10fa30732ee31432c`. Il primo shard Q6 è disponibile
localmente e il secondo contiene la tabella Q8_0.

| Profilo | Routed gate/up nel trunk | Routed down nel trunk | Routed MTP | Engram |
| --- | --- | --- | --- | --- |
| IQ4_XS | 80 IQ4_XS | 40 Q4_K | 3 Q5_K | IQ4_NL |
| Q4_K_XL | 48 Q4_K e 32 Q5_K | 24 Q6_K e 16 Q5_K | 3 Q5_K | IQ4_NL |
| Q6_K_XL | 80 Q6_K | 40 Q6_K | 3 Q8_0 | Q8_0 |
| Q8_K_XL | 80 Q8_0 | 40 Q8_0 | 3 BF16 | Q8_0 |

Il gruppo denso del trunk contiene F32, F16, BF16 e Q8_0 in tutti i
profili. IQ4_XS aggiunge 31 Q5_K e 81 Q6_K. Q4_K_XL aggiunge un Q6_K
e un IQ4_NL. Le 27 proiezioni e i vettori densi del blocco MTP usano
Q5_K/F32/BF16 in IQ4_XS e Q4_K_XL, Q8_0/F32/BF16 in Q6_K_XL, e
BF16/F32 in Q8_K_XL.

- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`,
  classi `Qwen4MoeTextExperts`, `Qwen4MoeTextTopKRouter` e
  `Qwen4MoeTextSparseMoeBlock`. Il grafo calcola gate/up, SiLU e prodotto,
  quindi down, pesi di routing e shared expert. Il softmax del router
  usa FP32. Il checkpoint BF16 resta un oracle del grafo.
- llama.cpp `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
  `ggml/src/ggml-quants.c`, `ggml/src/ggml-cuda/mmq.cu` e
  `src/models/qwen4exp.cpp`. Le funzioni `dequantize_row_*` stabiliscono
  il layout e i valori della riga. MMQ CUDA ha istanze per Q5_K, Q6_K,
  IQ4_XS e IQ4_NL con quantizzazione Q8 delle attivazioni. Il grafo MTP
  carica dtype per tensore con le stesse geometrie routed del trunk.
- Strata `781d7d55abe30e99eb9394a8601f68536cf99f6c`,
  `engine/src/kernels/cuda/native_mmvq.cu`,
  `engine/src/prefill/moe_fused_iq.cu` e
  `engine/src/kernels/native_dense_types_parity.cpp`. MMVQ copre anche
  Q5_K, Q6_K e IQ4_XS con attivazioni quantizzate. Il prefill Q6_K CUDA
  fuso è opt-in e varie geometrie documentate appartengono a Flash.
- ExMekh `344ae43c40f80c07b630c47a9ecd4a283de71e7a`,
  `ds4_cuda.cu` contiene già i reader device dei quattro formati.
  `ds4_qwen4_cuda.cuh` aveva dispatch denso e routed solo per i tipi
  Flash. `ds4.c` aveva lookup PLE BF16 e un oracle riga-per-riga che
  copriva i formati del profilo Flash. Il vendoring MMQ usa llama.cpp
  `5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a`.
  [Audit Strata](../performance/qwen-flash-strata-audit-20261007.md)

Riuso dei reader device esistenti in tutti i punti d'ingresso rilevanti e
del prefill grouped FP32 per i nuovi dtype. La scelta preserva gli operandi
FP32 di Qwen4: MMQ/MMVQ introduce una diversa frontiera di arrotondamento
e va qualificato separatamente prima della promozione. La proiezione
densa usa i tile FP32 esistenti e la proiezione routed legge i blocchi
GGUF in sede. La PLE decodifica una sola riga dopo `pread`. I kernel
specializzati Flash conservano le precedenti condizioni di dispatch.

Verifica isolata prevista con righe identiche all'oracle ggml, prodotti
densi e routed a geometria FFN 512, gate/up e down, decode e grouped
prefill, input FP32 distinti per token e route. Il gate di riga
richiede uguaglianza dei valori dequantizzati su CPU. Per le riduzioni
CUDA in FP32, usare errore assoluto massimo 0,001 più errore relativo
massimo 0,00005 sul riferimento, applicati congiuntamente per elemento.

## Esito e riproduzione

Su CPU, 32 righe sintetiche da 512 valori per tipo coincidono esattamente
con ggml per Q5_1, Q8_0, Q5_K, Q6_K, IQ4_NL, IQ4_XS e BF16. Il campione
del backbone Q6 reale include gate/up/down Q6_K dei layer di trunk,
gate/up/down Q8_0 del blocco MTP, router F32 e output Q8_0. Le righe
controllate per questi tensori coincidono con ggml. Per la PLE,
cinque righe reali da 128 valori ciascuna coincidono con ggml sia
su Q8_0 che su IQ4_NL nei dati già scritti dai download.

L'[oracle CUDA](../../tests/qwen4_mixed_quant_oracle.c) passa sulla RTX 3090
`sm_86` con CUDA 12.4.131. Usa tre esperti, due route per token, input
di dimensione 2048 e FFN 512, con un token in decode e 40 in prefill.
Le colonne riportano gli errori assoluti massimi.

| Sorgente | Gate/up · down | Denso | Gate/up | Down |
| --- | --- | ---: | ---: | ---: |
| Trunk Unsloth Q6, layer 0 | Q6_K · Q6_K | 6,38e-7 | 1,01e-5 | 3,76e-6 |
| MTP Unsloth Q6, layer 40 | Q8_0 · Q8_0 | 1,75e-6 | 1,48e-5 | 9,25e-6 |
| Sintetico | IQ4_XS · Q4_K | 1,01e-6 | 1,08e-5 | 5,57e-4 |
| Sintetico | Q5_K · Q6_K | 8,59e-7 | 1,20e-5 | 2,55e-6 |
| Sintetico | IQ4_NL · Q5_K | 8,15e-7 | 1,01e-5 | 2,70e-6 |
| Sintetico | BF16 · BF16 | 9,12e-7 | 7,63e-6 | 3,74e-6 |

Il valore down più alto è il caso misto con Q4_K, che resta sul
percorso grouped Flash già esistente. `tests/test_qwen4_ngrams` passa
le prove dei lookup Q8_0, IQ4_NL e Q5_1, inclusi valori non finiti.
`tests/test_qwen4_cpu` passa l'oracle MoE FP64 esistente.

Per ripetere l'oracle CUDA, impostare `ggml_src` sulla sorgente
llama.cpp fissata sopra e `ggml_lib` sulla directory della build che
contiene `libggml-base.so`. Eseguire dal checkout ExMekh.

```bash
make CUDA_ARCH=sm_86 tests/test_qwen4_cuda ds4_qwen4_cpu.o ds4_resources.o
tmp="$(mktemp -d)"
cc -D_GNU_SOURCE -std=c99 -O3 -I. -I"$ggml_src/ggml/include" \
  -c tests/qwen4_mixed_quant_oracle.c -o "$tmp/oracle.o"
/usr/local/cuda/bin/nvcc -arch=sm_86 -o "$tmp/oracle" "$tmp/oracle.o" \
  ds4_cuda.o ds4_image.o ds4_qwen4_cpu.o ds4_resources.o \
  cuda/mmq/ds4_ggml_stubs.o cuda/mmq/ds4_mmq.o cuda/mmq/ds4_mmq_d2r.o \
  cuda/mmq/quantize.o cuda/mmq/mmid.o cuda/mmq/mmvq.o cuda/mmq/ds4_repack.o \
  -L"$ggml_lib" -lggml-base -Xlinker "-rpath=$ggml_lib" -Xcompiler -pthread -lm -lcublas
"$tmp/oracle" gguf/qwen4-oracle/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
```

Il gate numerico isolato T06 è passato. Le prove coprono le singole
operazioni. Il gate a modello intero resta aperto. Il grafo Qwen4-35B
richiede ancora la qualifica di GDN, QSA e HyperConnections. Al momento
delle prove il secondo shard Q6 era ancora in scaricamento.
