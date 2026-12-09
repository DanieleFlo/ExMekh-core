# T02 · Oracle per Qwen4-35B-A3B

Le revisioni, gli hash e la provenienza sono nel
[manifest bloccato](../architecture/qwen4-35b-sources.json) e nel
[rapporto di compatibilità](../architecture/qwen4-35b-compatibility.md).
Il [corpus condiviso](../../gguf-tools/quality-testing/qwen4_35b_cases.json)
copre italiano, inglese, codice, matematica, tool calling, un'immagine sintetica
bicolore e un prompt con più di 2048 token per superare il budget QSA. Il caso
tool fornisce soltanto uno schema e cattura la risposta.

## Evidenze e gate

| Oracle | Stato |
| --- | --- |
| Tokenizer e processor ufficiali | [Fixture di sette input](qwen4-35b-tokenizer.json) esportata con Transformers e il codice del checkpoint verificato. L'immagine ha griglia `[1,16,16]` e il caso QSA ha 2856 token. |
| Transformers BF16 | Collector provato su un modello sintetico a quattro layer. Il test estrae router, stati GDN, indici QSA e logits. Il checkpoint reale richiede un ambiente di riferimento più capiente della RTX 3090 e dei 47 GiB RAM WSL. |
| llama.cpp UD-Q6_K_XL | Due shard e projector verificati con SHA-256. Il server CPU fissato ha completato sette casi a contesto 4096 e MTP disattivato. Gli ID di output e le logprob dei tre casi ripetuti coincidono nei due run. [Cattura GGUF Q6](qwen4-35b-llamacpp-q6.json) |
| InferSSD UD-Q6_K_XL | Server CPU compilato e test upstream `test-qwen4-spill-rows` passato. La cattura di inferenza sullo stesso Q6 resta da acquisire. |
| vLLM FP8 | Collector e confronto preparati. La ricetta upstream richiede almeno 48 GB VRAM per il profilo FP8 e un dispositivo supportato. |

La cattura llama.cpp costituisce la fixture reale GGUF per T02. I token ID
del tokenizer costituiscono la fixture di input. I run con il checkpoint
Transformers BF16 e il server vLLM FP8 restano aperti. Il contratto HTTP
dei tre adapter è stato provato anche con un server locale di test.

## Campi e confronto

| Riferimento | Esportazione |
| --- | --- |
| Transformers | Input ID, griglia visiva, logits completi e top-k logprob sulla frontiera, ultimo token degli hidden dei layer 0/2/3/39, logits/pesi/indici router per layer, stato GDN dei layer 0/2/38, indici QSA per ogni layer full-attention. Il forward pubblico esegue il trunk. |
| llama.cpp e InferSSD | Render del template, input ID testuali, output ID, top-k logprob grezze prima dei campionatori e risposta. Con media, il prompt espande i marker internamente al server. La cattura usa un segnaposto stabile per il marker multimediale casuale del server. Il callback ggml negli esempi upstream è il punto di osservazione dei tensori di grafo, fuori dal payload HTTP. |
| vLLM | Input/output ID e top-k logprob restituite dal server, risposta, uso e stop. L'API HTTP non espone gli stati interni di MTP, router, GDN o QSA. |

Il confronto verifica hash di corpus e immagine e uguaglianza della sequenza
di input. Sulle sequenze identiche riporta uguaglianza del primo token,
intersezione dei top-k e massimo delta assoluto dei logprob sugli ID comuni.
Una misura tra BF16 e GGUF/FP8 descrive anche gli effetti della
quantizzazione. Il gate numerico del porting dovrà confrontare la stessa
precisione, gli stessi artefatti, l'identico prefisso e lo stesso stato
MTP. I due server GGUF vanno confrontati sugli stessi shard UD-Q6_K_XL.

## Riproduzione

Eseguire dal checkout del repository. Il run usa contesto 4096, greedy,
thinking disattivato e MTP disattivato.

```bash
oracle=gguf-tools/quality-testing/run_qwen4_35b_oracle.py
artifacts="$PWD/gguf/qwen4-oracle"
quant=unsloth/Qwen4-35B-A3B-GGUF
rev=85a51187d937d87d799be9a10fa30732ee31432c
q6=UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL

hf download "$quant" "${q6}-00001-of-00002.gguf" \
  "${q6}-00002-of-00002.gguf" mmproj-F16.gguf --revision "$rev" --local-dir "$artifacts"
python3 "$oracle" verify "$quant" "$artifacts" --quant UD-Q6_K_XL

llama-server -m "$artifacts/${q6}-00001-of-00002.gguf" \
  --mmproj "$artifacts/mmproj-F16.gguf" -c 4096 -ngl 0 --no-mmproj-offload \
  --spec-type none -np 1 -t 8 -tb 8 --no-warmup --host 127.0.0.1 --port 8081 --no-webui
```

Con il server attivo, acquisire la cattura. Per InferSSD usare gli stessi
file Q6 verificati, con il [profilo Qwen4Exp di InferSSD](https://github.com/wici-ai/inferssd/blob/0123896e7871373323c1a541b2f34443c1dbb036/docs/quickstart.md),
contesto 4096, projector F16 e speculative decoding disattivato.

```bash
python3 "$oracle" llama.cpp --url http://127.0.0.1:8081 --out "$artifacts/llama-q6.json" \
  --model-dir "$artifacts" --quant UD-Q6_K_XL --max-tokens 2 --timeout 360
python3 "$oracle" inferssd --url http://127.0.0.1:8082 --out "$artifacts/inferssd-q6.json" \
  --model-dir "$artifacts" --quant UD-Q6_K_XL --max-tokens 2 --timeout 360
python3 "$oracle" compare "$artifacts/llama-q6.json" "$artifacts/inferssd-q6.json"
```

Per il tokenizer e Transformers, usare lo stesso checkout Transformers
`a190db5d34ade1d6c52fbd6dbfa975f5e461b67e`. L'ambiente di verifica del
tokenizer usa Python 3.13.15, Torch 2.14.0+cu130, HF Hub 2.5.0, Tokenizers
0.23.1, Safetensors 0.8.0, tiktoken 0.14.0, xgrammar 0.2.9 e
apache-tvm-ffi 0.1.16. Scaricare i file del tokenizer, processor e i moduli
Python della revisione ufficiale `849378c8db0d4537b7c6731738147378729d8920`
per `tokenizer`, e aggiungere i pesi della stessa revisione per
`transformers`. Il driver verifica gli artefatti locali prima del caricamento.

```bash
python "$oracle" tokenizer --model-dir "$artifacts/official-tokenizer" \
  --out "$artifacts/tokenizer.json"
python "$oracle" transformers --model-dir "$artifacts/official-bf16" \
  --device cuda:0 --out "$artifacts/transformers-bf16.json"
```

Per vLLM usare la [ricetta fissata](https://github.com/vllm-project/vllm/blob/2dab11399a5f302f93101fc696284640974564d0/recipes/models/Qwen/Qwen4-35B-A3B.yaml)
su hardware compatibile, con checkpoint FP8
`4d35041fcd017a5608bd83bb65388757919d029c`, modello memorizzato in una
directory verificata, `--max-model-len 4096`, `--no-enable-prefix-caching`
e speculative decoding disattivato. Tenere attivi il parser reasoning
`qwen4` e il parser tool `qwen4` per il caso tool calling. Registrare il
commit del runtime o il digest dell'immagine nel run, così da evitare un tag
Docker mobile.

```bash
python3 "$oracle" vllm --url http://127.0.0.1:8083 --out "$artifacts/vllm-fp8.json"
python3 "$oracle" compare "$artifacts/transformers-bf16.json" "$artifacts/vllm-fp8.json"
```

Il capture regola l'ampiezza con `--case` e, per l'output, con
`--max-tokens` e `--top-k`. Registra la revisione attesa per i server HTTP.
La verifica delle loro revisioni e dei file caricati fa parte della procedura
di avvio, perché i server non attestano gli hash dei pesi via HTTP.
