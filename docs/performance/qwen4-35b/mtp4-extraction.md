# Acquisizione diagnostica Qwen4-MTP4

Il corpus v1 resta separato. Il nuovo esperimento mantiene il file v1 con `g` e routing commesso, affiancato da un file per i cicli diagnostici. Un ciclo contiene un passo NextN avviato sul residuo del trunk e fino a tre passi ricorsivi NextN. Per ogni passo conserva tutti i 2.048 valori post-mixer in FP16, il token proposto, il token greedy che il target proporrebbe sullo stesso prefisso e gli otto ID routed con i rispettivi pesi per ciascuno dei 40 layer del tronco.

Il replay del target percorre la catena dei draft in shadow dopo aver elaborato il parent già noto. Per i passi dopo il primo rifiuto, il routing appartiene al prefisso ipotetico dichiarato. Un conteggio indica il prefisso che il target greedy avrebbe accettato. Il routing del testo commesso si recupera separatamente dal file v1. Le proposte EOS e le sequenze corte conservano soltanto i passi validi.

## Fonti e scope prima della modifica

| Implementazione | Riscontro |
| --- | --- |
| ExMekh `428e384` | `ds4.c:qwen4_graph_mtp_steps_inner,qwen4_graph_mtp_chain_step_inner,qwen4_graph_state_copy0,qwen4_graph_truncate_kv`. Entrambi i passi hanno lo stesso mixer finale. Il chain-step usa il residuo HC del draft precedente. Il verificatore di sessione corrente ammette uno o due draft e ricalcola NextN sui token confermati. Il nuovo ciclo a quattro proposte è confinato al collector. |
| llama.cpp `a4e5552dbbb8128d5a3335b7dafba40a45a24eac` | `src/models/qwen4exp.cpp:graph_mtp` espone sia il residuo HC ricorsivo sia il vettore proiettato al vocabolario. Sono due punti diversi nello stesso blocco NextN. Il codice non costituisce un oracle dei rollback PLE di ExMekh. |
| Strata `781d7d55abe30e99eb9394a8601f68536cf99f6c` e Transformers `a190db5d34ade1d6c52fbd6dbfa975f5e461b67e` | Il confronto in [mtp.md](mtp.md) distingue lo snapshot di stato Qwen3.6 e la semantica del modello Qwen4. Il primo non ha lo stesso PLE/HC, il secondo non esegue il draft GGUF. |

Il replay target usa decode a una riga e il rollback esistente di GDN/PLE e KV. Nessuna modifica al routing o ai dispatch del verificatore di produzione. Il controllo del collector confronta tutti i token, gli ID routed e le feature base sugli stessi prompt con e senza la cattura estesa.

## Contratto dei file e verifica

Il file `.mep` conserva la linea temporale commessa e tutti i vettori `g` di base. Il file `.mtp4` contiene, per la stessa richiesta, i pesi del router sulla linea reale e un record per ciascuna posizione con almeno 40 token successivi. Per la posizione `t`, il lettore `future40` restituisce le righe `t+1 … t+40` di ID e pesi, entrambe con forma `[40, 40, 8]`. Il ciclo ha fino a quattro vettori post-mixer e fino a quattro risultati del router sul ramo proposto, con forme `[4, 2048]` e `[4, 40, 8]`. Il conteggio dei passi validi gestisce uno stop del draft. Il conteggio del prefisso accettato è riferito al target greedy.

Il collector può generare fino a 40 token di coda per completare le finestre. Se Qwen4 termina prima, le posizioni che non hanno la coda completa rimangono nel file della sequenza come etichette, con zero record aggiuntivi per gli orizzonti incompleti. I dati dei due rami rimangono distinguibili dopo il primo rifiuto. Il manifest conserva la coppia di file, i relativi SHA-256 e il numero di origini complete per richiesta.

Su tre richieste, con lo stesso GGUF e impostazioni greedy, le corse estesa e base hanno prodotto **312 token** con ID token, ID routed, draft di base e vettori `g` FP16 identici. Il sidecar ha superato il controllo su **192 finestre complete**, ognuna con quattro proposte, e il controllo del routing del prefisso accettato. Ben 177 cicli contenevano almeno un rifiuto. L’integrazione raccoglie i quattro stati con il chain-step ricorsivo in una corsa diagnostica. Le misure si riferiscono a questo collector greedy, senza cambiare la profondità del verificatore di sessione in produzione.

Prima del riavvio erano stati pubblicati 93.638 token. Dallo shard interrotto sono state recuperate 3.081 posizioni in 14 richieste UltraChat con ID delle fonti ricostruiti, salvate come `recovered-v1` nella directory locale dei risultati. Le tracce originali sono rimaste intatte.

La raccolta estesa salva `dataset-mtp4` sotto `.test-tmp/qwen4-mep-20261208/`, con obiettivo 140.000 origini complete nei tre domini e limite di 4,5 GB per i nuovi file. Il primo shard pubblico ha superato la verifica con 320 token commessi e 240 origini. Il runner avvia soltanto il collector. Il segnale GPU resta subordinato al completamento della raccolta e alla verifica finale della VRAM.
