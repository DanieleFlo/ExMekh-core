# Provenienza Qwen4-35B-A3B

## Codice originale della milestone M0

Il [driver degli oracle](../../gguf-tools/quality-testing/run_qwen4_35b_oracle.py)
usa le API pubbliche di Transformers, llama.cpp, InferSSD e vLLM. Il codice del
driver, il [corpus](../../gguf-tools/quality-testing/qwen4_35b_cases.json) e la
generazione dell'immagine sintetica sono originali di questa milestone.

## Codice di produzione e attribuzioni preesistenti

Il porting parte da ExMekh-core
`344ae43c40f80c07b630c47a9ecd4a283de71e7a`. I percorsi Flash Next e 27B citati
nell'audit appartengono a quel checkout. Conservare la [licenza del
repository](../../LICENSE), le licenze vendorizzate di
[Transformers](../../third_party/transformers/LICENSE) e
[Strata](../../third_party/strata/LICENSE), e l'attribuzione riportata nei
file sorgente interessati.

La pipeline degli oracle usa i sorgenti esterni fissati come eseguibili o
moduli locali. Il tokenizer/processor Python ufficiale è distribuito con i
checkpoint Qwen sotto la relativa licenza Apache-2.0. Il driver controlla i
byte dei moduli inclusi nel manifest prima di caricare il processor ufficiale.

## Riferimenti tecnici

| Sorgente | Impiego nella milestone |
| --- | --- |
| Qwen e Transformers | Configurazione, tokenizer, template e contratto numerico dei layer. |
| llama.cpp e ggml | Mapping GGUF e riferimento quantizzato. |
| Unsloth | Shard quantizzati, projector e sostituzione Engram. |
| vLLM | Configurazione FP8, Engram e API del riferimento FP8. |
| InferSSD | Stesso GGUF Q4 con expert streaming e confronto con llama.cpp. |
| Strata e DS4 upstream | Geometria Flash, prefill, placement degli esperti, kernel di riferimento. |
| NeMo AutoModel | Verifica del riuso parametrico della famiglia Flash Next. |

[Revisioni esatte, dimensioni e hash](qwen4-35b-sources.json) ·
[Audit e percorsi delle fonti](qwen4-35b-compatibility.md)
