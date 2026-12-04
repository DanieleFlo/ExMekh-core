# T04–T05 · Profilo e loader Qwen4-35B-A3B

## Confronto prima della modifica

- Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
  `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py` e config BF16
  `849378c8db0d4537b7c6731738147378729d8920`. La forma cambia rispetto a
  Flash ma il PLE resta al layer zero-based 1. Il trunk di 40 layer,
  MTP opzionale, GDN 16:32, MoE 256/8 e dimensione 2048 si rappresentano
  nel descrittore `ds4_shape` esistente.
- llama.cpp `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
  `conversion/qwen4exp.py`, `src/models/qwen4exp.cpp` e
  `src/llama-model-loader.cpp`. Il loader numera gli shard a partire da
  zero, controlla il totale dichiarato e riconosce le tabelle PLE-only.
  Il profilo Unsloth osservato ha il backbone e l'intero MTP nello shard 1
  e un unico `per_layer_token_embd.weight` nello shard 2.
  Il convertitore e il loader upstream supportano le proiezioni fuse
  `hc_*_down_inject`, `attn_qkv_gate` e `ssm_beta_alpha` presenti
  nell'IQ4_XS osservato. Il loader DS4 conserva tali tensori interi e ne
  controlla la forma, dedicando il percorso originale ai file Flash.
- InferSSD `0123896e7871373323c1a541b2f34443c1dbb036`,
  `engine/src/ssd/model-facts.cpp`,
  `engine/ggml/src/ggml-ssd/store/gguf.cpp` e `docs/quickstart.md`.
  Indicizzazione separata dei byte per sorgente, riusabile come concetto.
  La dispersione generica degli esperti fra sorgenti richiederebbe
  modifiche al loro runtime di mapping e streaming.
- Strata `781d7d55abe30e99eb9394a8601f68536cf99f6c`,
  `terminal/tools/qwen4_intake.py` e
  `engine/include/strata/core/geometries/flash_next.hpp`. L'intake
  controlla schema e geometria, mentre le geometrie Flash ottimizzate
  appartengono alla famiglia e alle forme già qualificate.
- ExMekh `344ae43c40f80c07b630c47a9ecd4a283de71e7a`,
  `ds4.c`, `ds4_file_reader.h`,
  [audit T01](../architecture/qwen4-35b-compatibility.md) e
  [ricerca sulla residenza Flash](../performance/qwen38-flash-3090-residency-20261003.md).
  Il backbone è accessibile con un solo mapping, il PLE BF16 originale si
  legge già tramite un descrittore separato. Gli header Unsloth mostrano
  IQ4_XS, Q5_K, Q6_K e un PLE IQ4_NL, oltre ai tipi Flash già gestiti.

La scelta è riusare geometria e parser, tenere il backbone file-backed e
associare lo shard PLE-only a un descrittore di file dedicato con offset
locale. L'ispezione del nuovo profilo valida forme, righe e tipi di storage
prima di qualunque allocazione GPU. L'ammissione all'inferenza resta un
controllo separato, in attesa dei kernel e dei gate delle milestone successive.

## Riscontro storico sul blocco MTP Q8

L'header Unsloth `UD-Q8_K_XL` alla revisione
`85a51187d937d87d799be9a10fa30732ee31432c` dichiara BF16 per
`blk.40.ffn_{gate,up,down}_exps.weight`. Gli altri profili provati
quantizzano quei tensori. Al commit llama.cpp fissato sopra,
`src/models/qwen4exp.cpp` carica gli esperti MTP con lo stesso contratto
di forma degli esperti del trunk e legge il dtype dal file. Anche
Transformers usa un router separato dal dtype dei pesi esperti. Il
loader DS4 accettava quindi BF16 durante l'audit dei formati. Il profilo
supportato per ExMekh è ora UD-Q6_K_XL, con esperti Q6_K nel trunk, MTP
Q8_0 e PLE Q8_0 anche tramite `--ple`. Il loader applica il vincolo al
file type e ai tensori. [Audit del vincolo](qwen4-35b-gdn.md)

## Utilizzo

```bash
./ds4 --cpu --inspect -m /path/to/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
./ds4 --cpu --inspect -m /path/to/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
  --ple /path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file
```

Il primo comando cerca lo shard 2 a fianco del backbone. Il secondo
usa il file PLE esplicito, anche se lo shard 2 standard è assente.
`--inspect` valida il profilo e il blocco MTP incorporato, poi stampa
dimensioni, inventario aggregato e tipi di storage. La mappa dei pesi
punta al primo file. Il descrittore PLE conserva l'offset a 64 bit nel
secondo file, con lettura differita. Il riepilogo conta una sola tabella.

## Verifica

Sono state confrontate le directory complete DS4 e gguf/ggml del
commit llama.cpp fissato sopra. Il formato canonico del confronto
usa una riga per tensore, con nome, tipo GGML, quattro dimensioni
GGUF, offset assoluto nel file, byte e indice zero-based dello shard.

| Profilo | Voci identiche | SHA-256 dell'inventario canonico |
| --- | ---: | --- |
| UD-IQ4_XS | 912 | `7d451fc7fbc92c04941a47a99f1850a43e8ea26f193aed6dfa5a5b75ae77136f` |
| UD-Q4_K_M | 912 | `b0c9053b364b7ea09ae986d213b02b0d58ea8550af0dc87f9ba1293c5b4c257a` |
| UD-Q4_K_XL | 912 | `ce4698d26e5bed0e75ebed171354ff78e628e5c635a310b58c57facf9ade25b6` |
| UD-Q6_K_XL | 912 | `28463d31a95c135b1aa28bd13047740421405ce76ee1f001ab272aaf7dd57d3d` |
| UD-Q8_K_XL | 912 | `ce0b6d954e0c1878c8ae1677b18a65108a17762ba605f2066086e8ace70f4c7e` |

Gli header reali sono stati copiati in fixture sparse con la dimensione
pubblicata degli artefatti. La prova copre metadata, disposizione e
binding, mentre il confronto numerico richiede il payload completo.
Nella sostituzione IQ4_NL → Q8_0 le 911 voci del backbone coincidono.
La sola PLE usa il tipo 8, forma `[128, 160003584]`, offset 192 e
21.760.487.424 byte. Lo shard invertito, la tabella mancante e la
geometria PLE incompatibile producono un errore.

`tests/test_qwen4_ngrams` verifica il percorso Flash BF16, il lookup
dal secondo file oltre 4 GiB e la sostituzione BF16 in un fixture
sintetico. `tests/test_qwen4_cpu` passa i confronti isolati contro
l'oracle FP64 MoE. Il gate full-model Flash resta aperto per
l'indisponibilità del checkpoint e della GPU dedicata, come registrato
nella [baseline T03](../performance/qwen4-35b/baseline.md).
