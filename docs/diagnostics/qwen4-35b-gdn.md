# T07 · Gated DeltaNet su Qwen4-35B-A3B UD-Q6_K_XL

## Audit prima dell'intervento

Nel GGUF Unsloth `85a51187d937d87d799be9a10fa30732ee31432c`, i layer GDN
usano `attn_qkv_gate.weight` Q8_0 [2048,12288] e
`ssm_beta_alpha.weight` Q8_0 [2048,64]. La convoluzione causale usa
[4,8192] F32, lo stato ricorrente usa 32 teste V, 16 teste Q/K e
dimensione 128, il gate Z ha 4096 canali e `ssm_out.weight` è Q8_0.
Il binding T05 riconosce le due matrici accorpate, e i consumatori GDN
tentano di leggere i quattro puntatori delle proiezioni separate.

- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`,
  `Qwen4MoeTextGatedDeltaNet`, `torch_chunk_gated_delta_rule` e
  `torch_recurrent_gated_delta_rule`. La convoluzione modifica Q/K/V,
  segue SiLU. Il calcolo delta e lo stato sono F32. Q/K ricevono norma L2
  con epsilon 1e-6 e Q scala con 1/sqrt(128). Beta usa sigmoid, alpha
  genera il decadimento, e Z usa sigmoid dopo RMSNorm. Il checkpoint
  originale espande le teste Q/K con repeat_interleave.
  [Sorgente Transformers](https://github.com/huggingface/transformers/blob/a190db5d34ade1d6c52fbd6dbfa975f5e461b67e/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
- llama.cpp `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
  `conversion/qwen4exp.py`, `conversion/qwen.py`,
  `src/models/qwen4exp.cpp` (`build_qkvz`, `build_layer_attn_linear`),
  `src/models/delta-net-base.cpp`, `ggml/src/ggml-cpu/ops.cpp`,
  `ggml/src/ggml-cuda/gated_delta_net.cu`
  e `tests/test-backend-ops.cpp`. Le strisce sono [Q,K,V] poi Z, e beta
  poi alpha. Il converter ordina le teste V in modo che la testa chiave
  sia `v_head % n_k_heads`. Il percorso ggml tiene uno stato F32 e il
  ramo di replay ricostruisce il prefisso conservato. Il percorso MMA
  ha capability dedicate e va qualificato separatamente su Ampere.
  [Grafo llama.cpp](https://github.com/ggml-org/llama.cpp/blob/a4e5552dbbb8128d5a3335b7dafba40a45a24eac/src/models/qwen4exp.cpp)
- Strata `781d7d55abe30e99eb9394a8601f68536cf99f6c`,
  `engine/src/kernels/cuda/native_gdn.cu`,
  `engine/src/kernels/cuda/native_gdn_preprocess.cu` e
  `engine/src/prefill/gdn_rec_parity.cu`. Il wrapper recurrent accetta
  conteggi positivi divisibili e dimensione 128. Il suo stato usa
  stride [key,head,value]. Il prefill a copie asincrone e il suo test
  locale sono Flash, ossia 48 teste V e tre teste V per testa K.
- ExMekh `344ae43c40f80c07b630c47a9ecd4a283de71e7a`,
  `ds4.c` (binding, reference, grafo, batch e payload),
  `ds4_qwen4_cuda.cuh` (front, nucleo scan, out),
  `ds4_metal.m`, `tests/test_qwen4_kernels.c` e
  [audit Flash/Strata](../performance/qwen-flash-prefill-strata-20261008.md).
  Il grafo CUDA usa lo stato [head,value,key], il riferimento ds4 lo
  tiene [head,key,value]. Il kernel restituisce snapshot dopo il token
  richiesto. Le routine correnti accettano la geometria CUDA 16:32:128.
  Il precedente test CUDA copre la geometria 16:48 di Flash.

Le matrici del Q6 si rappresentano tramite quattro viste su righe complete,
con stride calcolato dal tipo GGUF. Lo stesso binding alimenta riferimento,
decode, prefill e batching. La proiezione Q8 già disponibile può essere
riutilizzata su queste viste. Il conteggio fisico dei tensori GGUF resta
quello originale. Il test esistente misura errore assoluto massimo di
5e-5 su output e stato e 1e-6 sulla storia della convoluzione con input
sintetico. Si mantiene questo criterio per la nuova geometria, incluso
prefill, passo singolo e continuazione da snapshot.

Il perimetro Q6 è verificabile dal formato. I cinque header Unsloth
esaminati dichiarano `general.file_type` 30, 15, 15, 18 e 7 per IQ4_XS,
Q4_K_M, Q4_K_XL, Q6_K_XL e Q8_K_XL. Il valore 18 coincide con
`LLAMA_FTYPE_MOSTLY_Q6_K` in `include/llama.h` alla revisione fissata.
Per Qwen4-35B il loader richiede questo valore, i due shard e una tabella
PLE Q8_0, anche se fornita tramite `--ple`. Il binding conferma Q6_K
per i tre tensori routed nel trunk e Q8_0 per il blocco MTP.

## Verifica

L'[oracle GDN](../../tests/qwen4_35b_gdn_oracle.c) usa le matrici reali
del layer 0. Su RTX 3090, CUDA 12.4.131 e modalità qualità FP32,
confronta il grafo CUDA con il riferimento ExMekh CPU su 40 token.
Confronta anche lo stato con la ricorrenza ggml CPU, usando i medesimi
Q/K/V, decadimenti e beta della fase di preparazione. Tutti gli errori
sono massimi assoluti, con soglie 5e-5 per stato e output e 1e-6
per la storia della convoluzione.

| Prova | Output | Stato | Storia convoluzione |
| --- | ---: | ---: | ---: |
| Prefill a 40 token rispetto a ExMekh CPU | 5,22e-8 | 4,20e-9 | 1,79e-7 |
| Stato prefill rispetto a ggml CPU | | 9,32e-10 | |
| Verifica a tre righe, prime due accettate | 3,71e-8 | 4,66e-9 | 1,79e-7 |
| Decode a una riga dopo ripristino dello snapshot 2 | 2,57e-8 | 4,89e-9 | 2,99e-8 |

La suite sintetica CUDA è passata per Flash e per la nuova geometria
16:32:128. I test CPU per n-grammi e MoE sono passati. L'ispezione del
GGUF reale ha trovato 912 tensori e ha lasciato l'Engram sul descrittore
disco separato. Gli header IQ4_XS, Q4_K_M, Q4_K_XL e Q8_K_XL producono
l'errore di profilo. La PLE IQ4_NL produce l'errore di tipo anche con
un backbone Q6 valido.

La [cattura llama.cpp del modello intero](qwen4-35b-llamacpp-q6.json)
contiene sette casi con due token generati per caso. I sei input
testuali hanno gli stessi ID del tokenizer ufficiale. Il comando CUDA
ExMekh sul modello intero termina alla guardia di ispezione.
La parità end-to-end, il round trip del checkpoint di sessione e il
profilo delle prestazioni restano da verificare dopo l'integrazione
delle altre operazioni del grafo.

## Riproduzione

Impostare `ggml_src` sulla sorgente llama.cpp fissata sopra e
`ggml_lib` sulla directory della build CPU con `libggml-base.so` e
`libggml-cpu.so`. Eseguire dal checkout ExMekh con entrambi gli shard Q6.

```bash
make -j4 CUDA_ARCH=sm_86 ds4 tests/test_qwen4_cuda tests/test_qwen4_ngrams tests/test_qwen4_cpu
./tests/test_qwen4_ngrams
./tests/test_qwen4_cpu
./tests/test_qwen4_cuda
tmp="$(mktemp -d)"
cc -D_GNU_SOURCE -std=c99 -O2 -I"$ggml_src/ggml/include" \
  -c tests/qwen4_35b_gdn_oracle.c -o "$tmp/gdn.o"
/usr/local/cuda/bin/nvcc -arch=sm_86 -o "$tmp/gdn" "$tmp/gdn.o" \
  ds4_runtime.o ds4_executor.o ds4_bundle.o ds4_resources.o ds4_checkpoint.o ds4_image.o \
  ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_cuda.o ds4_layer_pack.o ds4_engram.o ds4_qwen4_cpu.o \
  cuda/mmq/ds4_ggml_stubs.o cuda/mmq/ds4_mmq.o cuda/mmq/ds4_mmq_d2r.o cuda/mmq/quantize.o \
  cuda/mmq/mmid.o cuda/mmq/mmvq.o cuda/mmq/ds4_repack.o \
  -L"$ggml_lib" -lggml-base -lggml-cpu -Xlinker "-rpath=$ggml_lib" -Xcompiler -pthread -lm -lcublas
"$tmp/gdn" gguf/qwen4-oracle/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
```

## Revisione del 4 dicembre 2026

Il binding conserva le quattro proiezioni logiche come descrittori per
valore. Il riferimento, il grafo e il batching ricevono lo stesso layout
per proiezioni separate e accorpate. Il nuovo oracle con pesi reali ha
ripetuto tutti i confronti della tabella con gli stessi errori massimi.

Il loader verifica gli indici e il totale dei file numerati sia con
ricerca automatica sia con `--ple`. Il file standalone Unsloth
`split.no=0`, `split.count=1` può conservare il conteggio del modello
di origine. L'ispezione del Q6 ha restituito lo stesso inventario di
912 tensori con entrambi i percorsi numerati. Il test copre anche
un file numerato con totale incongruente. L'opzione compare nell'help
di `ds4`, che espone `--inspect`.

La ripetizione live di llama.cpp ha confermato gli ID generati e le
logprob dei sette casi. Il marker di immagine viene generato per richiesta
in `tools/server/server-common.cpp` di llama.cpp alla revisione fissata
sopra. La cattura lo normalizza durante la serializzazione e invia
alla relativa richiesta il marker originale. Il confronto rifiuta
catture con ID dei casi duplicati.

La verifica live di regressione su ds4-server CUDA con Qwen3.8-27B
UD-Q4_K_S, projector F16 e contesto 22.593 ha passato 16 prove
dell'API agentica. Il caso che richiede `DS4_AGENTIC_MODEL_REPORT` è
stato saltato. Le suite CPU, CUDA e del server sono passate in WSL.
I binari Metal non sono stati eseguiti.
