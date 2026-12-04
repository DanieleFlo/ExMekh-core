# Qwen4-35B-A3B · NextN incorporato (M3 T20)

## Contratto del primo esperimento

Il profilo UD-Q6_K_XL contiene un singolo blocco NextN (layer 40),
con esperti Q8_0. Il trunk usa Q6_K per gli esperti routed.
Il gate del loader ha già qualificato le forme dei tensori.
I gate del runtime devono misurare distintamente l'esattezza del
drafter, la parità greedy del verifier e il throughput dei token
commessi, includendo il costo dei rifiuti.

| Implementazione | Revisione e percorsi | Riscontro |
| --- | --- | --- |
| Transformers | `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`, `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:Qwen4MoeTextRMSNorm,Qwen4MoeTextGatedResidual,Qwen4MoeTextForCausalLM` | RMSNorm raggruppata sui residui HC del trunk. La classe causale ignora i pesi `mtp.*` al caricamento, quindi il ramo Transformers non è un oracle eseguibile per il drafter di questo GGUF. |
| llama.cpp / ggml | `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`, `src/models/qwen4exp.cpp:graph_mtp`, `src/llama-graph.cpp:build_norm`, `ggml/src/ggml-cpu/ops.cpp:ggml_compute_forward_rms_norm_f32` | Lo stesso embedding del trunk alimenta il drafter. I residui diventano `[E, hc, T]` prima di RMSNorm. ggml calcola il fattore su `ne00=E` per ogni riga HC, poi proietta `[enorm(e), hnorm(h)]` e riusa la testa output. llm graph mantiene memoria QSA indicizzata propria del drafter. |
| Strata | `781d7d55abe30e99eb9394a8601f68536cf99f6c`, `engine/src/qwen35/q36_engine.cu` (`k_rms_ld`, input MTP, verifier) e `engine/tests/cuda/prefill_fused_q36_test.cpp` | Usa un vettore seed per token e normalizza separatamente embedding e seed prima della proiezione. Sono trasferibili la separazione dei buffer e il confronto con target-only. L'MTP di Qwen3.6 non ha i quattro stream HC del Qwen4 e il test di prefill non copre il rollback GDN/PLE Qwen4. |
| ExMekh | `268628d` e diff T19/T18 locale. `ds4.c:qwen4_graph_mtp_steps_inner,qwen4_graph_mtp_chain_step,ds4_session_qwen4_spec_cycle_inner`, `ds4_qwen4_cuda.cuh:mtp_stage`, `tests/test_qwen4_kernels.c:test_mtp` | Flash calcola un unico RMS sui `hc*E` valori. Il test esistente conferma questo contratto e non copre la forma Qwen4 per-stream. I percorsi di rollback Flash conservano snapshot GDN e PLE. L'audit locale `docs/performance/qwen-flash-strata-audit-20261007.md` mostra che la parità del testo da sola può nascondere un errore di stato nel replay. |

### Differenza e scelta prima dell'implementazione

Per due stream costanti di ampiezza 1 e 2 (gamma 1, epsilon
`1e-6`), il riferimento per-stream produce circa 1 e 1,
mentre il percorso Flash produce circa 0,63246 e 1,26491.
La differenza precede proiezione, attenzione e sampling. Provare
la normalizzazione per-stream sul solo profilo CUDA Qwen4-35B,
mantenendo il packing esistente di embedding ed HC in blocchi
disgiunti e la loro somma dopo la proiezione. Conservare il
contratto Flash. Verificare su vettori a scale diverse prima di
valutare l'ammissione del drafter. Una semplice rimozione del guard
con la normalizzazione Flash non consentirebbe un confronto MTP
interpretabile. L'eventuale riuso degli indici QSA e le larghezze
oltre il verifier Flash attuale richiedono prove separate.

### Prove iniziali su RTX 3090

Oracle isolato `DS4_TEST_QWEN4_MTP=1`: (E=2048, hc=4) con
quattro ampiezze diverse. La variante per-stream differisce al
massimo di `3,47e-7` dal riferimento FP64, entro `1e-5`.
Il combine è esatto. I casi Flash (E=2560) e (E=64) passano
con il loro oracle esistente.

Per il primo A/B si è compilato un binario temporaneo
`/tmp/ds4-qwen4-t20/ds4-mtp-pilot`, che scavalca esclusivamente
il guard Qwen4-35B. CLI forzata sul percorso sessione, cache a
livelli, contesto 2048, chunk 64, greedy non-thinking, 64
token per prompt. La profondità interna Flash 2 corrisponde a
una proposta e 3 a due proposte, poiché include il token target
già scelto. Gli stdout coincidono byte per byte con target-only
per entrambi i prompt. Il trace rileva accettazioni e rifiuti
reali. Questi run a freddo non misurano il throughput stazionario.

| Prompt | Target-only (t/s) | Una proposta (t/s) | Due proposte (t/s) | Esito |
| --- | ---: | ---: | ---: | --- |
| Prosa libera | 20,04 | 18,87 | 16,71 | 25/38 prime proposte accettate con una proposta. Con due, 22/35 prime e 6 seconde accettate. |
| Sequenza numerica | 26,22 | 28,37 | 29,15 | 31/31 prime proposte accettate con una proposta. Con due, 21/21 prime e 20 seconde accettate. |

La prima misura verifica il testo greedy sui due casi. La
sezione successiva confronta gli ID e lo stato. Restano da
qualificare il throughput a caldo e il costo cache separato. Il
guard di produzione rimane attivo. Le profondità tre e quattro
e il riuso QSA sono aperti.

### Verifica degli ID e dello stato

Una CLI diagnostica emette l'ID di ogni token commesso e salva il
payload finale dopo la valutazione effettiva del 64º token in
entrambi i percorsi. In tutte e quattro le coppie (prosa e
conteggio per profondità 1 e 2) coincidono integralmente gli ID
commessi e gli ID del checkpoint. Lo storico PLE è bit-identico.
I log della prosa contengono rifiuti effettivi della prima e
della seconda proposta. Per il conteggio non si osservano
rifiuti della prima proposta.

| Prompt e proposte | Max delta logits finali | Max delta stato GDN | Max delta storico conv GDN | Max delta V FP16 | Delta PLE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prosa, 1 | 2,146e-04 | 9,000e-06 | 1,570e-04 | 1,953e-03 | 0,000e+00 |
| Prosa, 2 | 2,432e-04 | 1,234e-05 | 4,787e-04 | 1,953e-03 | 0,000e+00 |
| Conteggio, 1 | 2,029e-04 | 5,391e-05 | 2,403e-03 | 6,250e-02 | 0,000e+00 |
| Conteggio, 2 | 1,764e-04 | 4,357e-05 | 1,884e-03 | 4,688e-02 | 0,000e+00 |

I dati grezzi in `/tmp/ds4-qwen4-t20/compare-state.log`
sono l'autorità per i delta per singola prova. Il confronto non
attribuisce i delta a un errore specifico di rollback.

Per riesaminare questa nuova differenza si confrontano DS4
`268628d` con diff locale M3 e pilot, in
`ds4.c:ds4_session_qwen4_spec_cycle_inner,qwen4_graph_state_swap2,qwen4_graph_attention_tail`
e `ds4_qwen4_cuda.cuh:gdn_scan,matvec_dispatch`. Il verifier
elabora due o tre righe per ciclo. L'eager ne elabora una.
Il flag `verify_rows_exact` marca la verifica profonda e
separa l'attenzione in 2+1. Non uniforma tutti i percorsi
aritmetici a T=1. L'audit
`docs/performance/qwen-flash-strata-audit-20261007.md` mostra
come distinguere un errore di banchi da un delta numerico con
un oracle residente indipendente. Transformers
`a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`,
`modeling_qwen4_moe.py:Qwen4MoeTextGatedDeltaNet`, specifica
ricorrenza e history, senza il verifier DS4. llama.cpp
`a4e5552dbbb8128d5a3335b7dafba40a45a24eac`,
`src/models/qwen4exp.cpp:graph::graph,graph_mtp`, mantiene
il grafo target e il drafter separati. Strata
`781d7d55abe30e99eb9394a8601f68536cf99f6c`,
`engine/src/qwen35/q36_engine.cu` (verifier e salvataggio
stato), espone il confine tra snapshot e commit su una diversa
topologia e senza PLE Qwen4. Il prossimo confronto numerico deve
isolare lo stesso blocco di verifica con stato iniziale
congelato e confrontare ogni stato commesso dopo un rifiuto.
Conservare il guard fino alla qualifica.

### A/B HTTP a cache esperti calda

Il server pilota temporaneo conserva il solo bypass del guard
e usa i kernel CUDA aggiornati (dot Q6_K e default dual-TF32).
Con contesto 2048, chunk 64, due sweep warm per processo,
64 token greedy per richiesta, tutte le risposte hanno testo
identico al target-only. La mediana sotto è latenza HTTP
end-to-end e include prefill breve e serializzazione.

| Politica | Prosa (s) | Conteggio (s) |
| --- | ---: | ---: |
| Target-only | 1,2500 | 1,1665 |
| Una proposta | 1,1310 | 0,9270 |
| Due proposte | 1,1725 | 0,8385 |
| Adattiva Flash | 1,1385 | 0,9070 |

Il costo del ciclo dipende dalla distribuzione e dalla cache.
A caldo, una proposta riduce la latenza del 9,5% sulla prosa
e due la riducono del 28,1% sul conteggio. Le misure a freddo
della prima A/B hanno segno diverso sulla prosa. Questa
prova copre due prompt, nessuna modalità stocastica e
solo profondità fino a due proposte. I delta degli stati
GDN e KV impediscono di presentare il pilot come qualifica
completa per l'abilitazione di produzione. Artefatti in
`/tmp/ds4-qwen4-t20/warm`.
