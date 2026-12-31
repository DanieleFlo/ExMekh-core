# Esperti in VRAM scelti dalle chiamate recenti

31 dicembre 2026. WSL Ubuntu 24.04, RTX 3090 su PCIe Gen4 ×2, i9-14900K,
Qwen4-35B-A3B UD-Q8_K_XL, codice `ec6c05b0`. Una tripletta gate, up e down
occupa 3.342.336 byte. Copiarla costa circa 1,06 ms, servirne una chiamata
sulla CPU 0,16–0,22 ms di attesa.

**Decisione.** Il default è il conteggio classico con decadimento
esponenziale, emivita 256 token. SSD-L (Mamba) resta opzionale con
`DS4_QWEN4_MAMBA_PACK`. HMM, costo, consenso, anticipo e ammissione diretta
sono stati rimossi: il codice è nella storia fino a `f7e09c34`.

## Che cosa rallentava

- A fine prefill si sceglievano gli esperti dagli ultimi 128 token e poi
  restavano fissi per tutta la risposta.
- Lo scambio di fine prefill bloccava le copie RAM degli esperti da
  tenere. La RAM piena scartava così proprio la copia della vittima
  successiva, e ogni caricamento richiedeva anche una copia D2H. Con circa
  5 GiB per verso il blocco durava 3,3 s.
- La quota per layer superava lo spazio reale. L'ultimo layer iniziava il
  decode senza alcun esperto in VRAM.

## Come funziona ora

1. `stable_rank` ordina tutti gli esperti di tutti i layer per chiamate
   recenti. A fine prefill il migliore assente sostituisce il peggiore
   residente finché il guadagno supera la soglia.
2. Durante il decode `stable_follow` applica lo stesso criterio al miglior
   esperto appena servito dalla CPU, con copia in background.
3. La soglia è 1,5 chiamate in più su 64 token. Uno scambio meno certo non
   ripaga la copia.
4. Quando la RAM è piena si scarta per prima la copia del residente più
   richiesto, quello che con minore probabilità lascerà la VRAM.

## Perché non Mamba o HMM

Regressione su 20.480 token reali di testo misto, validata per argomento.
Miss per token stimati con 105 esperti residenti per layer.

| Orizzonte | Classico a più scale | Con SSD-L | Con SSD-L e HMM |
| ---: | ---: | ---: | ---: |
| 16 token | 25,09 | 22,90 | 22,86 |
| 64 token | 28,77 | 27,98 | 27,93 |
| 128 token | 32,20 | 31,88 | 31,82 |

SSD-L è informativo a breve. Una copia si ripaga però dopo almeno cinque
chiamate, quindi conta l'orizzonte lungo, dove il vantaggio scende
all'1–3%. L'HMM vede la stessa storia del classico e non aggiunge nulla.

Prova sulla GPU, contesto allocato 131.072, prompt di 5.120 token, 1.024 token
di decode, tre ripetizioni in ordine ruotato. Mediane.

| Politica | Decode t/s | Coppie CPU | Scambi in background |
| --- | ---: | ---: | ---: |
| Precedente | 34,17 | 53.095 | 0 |
| Nuovo piazzamento, fisso nel decode | 36,25 | 38.053 | 0 |
| **Classico** | **37,27** | **28.977** | **686** |
| Classico + SSD-L | 36,17 | 29.614 | 1.373 |
| HMM + SSD-L | 35,39 | 32.305 | 1.478 |

Le varianti con SSD-L usano una soglia doppia, perché sommano due stime.
Con la stessa soglia del classico SSD-L evita circa il 5–7% di coppie CPU in
più, ma triplica gli scambi (2.185 contro circa 700, una prova).

In simulazione, su risposte di 4.096 token che cambiano argomento, il
piazzamento fisso passa da 41 a 106 miss per token. Con gli scambi resta fra
29 e 43, con meno di 1,2 scambi per token.

## Chunk di prefill

Il prefill è limitato dalla PCIe, perché ogni chunk ricarica gli esperti
assenti. Raddoppiare il chunk dimezza le riletture ma toglie VRAM agli
esperti. Prompt di 16.384 token, contesto 131.072, una prova per riga.

| Chunk | Prefill t/s | Decode t/s |
| ---: | ---: | ---: |
| 2048 | 288 | 36,4 |
| **4096** | **420** | **36,8** |
| 8192 | 574 | 33,8 |

Il default passa a 4096. 8192 conviene solo con prompt lunghi e risposte
brevi: `DS4_PREFILL_CHUNK=8192`.

## Confronto con `main`

Prompt di 8.192 token, 512 di decode, ordine alternato. `main` è `79e5a917`
con il suo chunk 2048, la nuova versione usa 4096. Mediane, dati in
[runs.csv](recent-calls-ec6c05b0/runs.csv).

| Contesto allocato | Coppie | Prefill t/s | Decode t/s |
| ---: | ---: | ---: | ---: |
| 131.072 | 6 | 242,0 → **376,6** | 34,26 → **35,45** |
| 262.144 | 3 | 237,3 → **362,1** | 32,48 → **33,73** |

I cinque kernel portati da `18495dcc` (BF16 srotolato, convoluzione a blocchi,
GDN a due righe, radix a scansione, IQ densa esclusa) entrano nel profilo
standard. Sei coppie alternate, prompt di 16.384 token e chunk 4096: prefill
mediano da 415,7 a 420,0 t/s, più veloce in tutte le coppie. Il decode resta nel
rumore. Logits identici.

## Contesto pieno

Il launcher del server riduceva il chunk a 1024 oltre 64 Ki e a 512 oltre
128 Ki. La riduzione è stata tolta dopo questa prova, 256 token di decode, un
campione per riga.

| Versione | Allocato | Occupato | Chunk | Prefill t/s | Decode t/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `main` | 131.072 | 125.000 | 1024 | 174,7 | 30,2 |
| Nuova | 131.072 | 125.000 | 4096 | 448,4 | 30,0 |
| Nuova | 262.144 | 125.000 | 4096 | 427,5 | 27,2 |
| Nuova | 262.144 | 125.000 → 250.000 | 4096 | 380,4 | 28,0 |

A contesto pieno il decode è pari. Nella prova a 262.144 sono rimasti liberi
almeno 1,5 GiB di VRAM.

Con NextN il decode è uguale alla generazione semplice su questo
testo (33,9 t/s, una prova), quindi MTP resta spento.

## Correttezza

- Logits di prefill e tracce di 96 passi di decode identici byte per byte fra
  `main`, il ramo unito e la nuova versione, a 2.048 e 5.120 token.
- Stesso risultato a 8.192 token con 262.144 posizioni e chunk 2048 o 4096.
- Logits e 256 passi di decode identici a `main` anche con 125.000 token
  occupati, chunk 4096 contro 1024.
- `ds4-server` con il profilo standard: tre turni con riuso della KV cache,
  risposte identiche a `main`.
- Testo greedy di 512 token identico con e senza NextN, e a `main` con NextN.
- `test_qwen4_cuda` normale e tiered con `DS4_CUDA_QWEN4_CHECK_VICTIMS=1`,
  politiche `stable` e `decay`. `test_qwen4_ranks`, `test-qwen4-reuse-gap`,
  contratti e matrice di memoria. Tutti PASS.
- Altri modelli, Metal e ROCm: `NOT_VERIFIED_ON_HARDWARE`.

## Riproduzione

```bash
set -a; source <(tr -d '\r' <config/qwen4-35b-cuda-standard.env); set +a
DS4_CUDA_QWEN4_CACHE_STATS=1 ./ds4-bench --cuda \
  -m gguf/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf --prompt-file TESTO \
  --ctx-start 8192 --ctx-max 8192 --ctx-alloc 131072 --prefill-chunk 4096 \
  --gen-tokens 512 --teacher-forced-decode --csv misura.csv
```

Per i logits aggiungere `--dump-frontier-logits-dir DIR` e
`DS4_BENCH_DECODE_LOGITS_TRACE=1`.
