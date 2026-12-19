# Come chiarire l’ambiente dell’agente senza allungare il prompt

Piano di intervento del 17 dicembre 2026 · ExMekh Agent e ExMekh Lib

**Prima decisione.** Correggere subito il modo in cui l’agente sceglie una fonte già letta, riconosce un’anteprima e reagisce a un parametro rifiutato. Per il resto, intervenire nel punto in cui nasce il dubbio. Le 60 domande sono una lista di verifica. Alcune descrivono lo stesso ostacolo, altre hanno già una risposta visibile solo dentro una skill.

**Risultato atteso per San Lucido.** Alla richiesta «Dal sito che hai usato come sorgente hai qualche altra informazione in più?» la radice può rispondere con la qualità dell’aria già nel riepilogo. Per aggiungere l’indice UV deve recuperare la pagina salvata. Se la pagina è già visibile, basta leggerla. In entrambi i casi si può concludere senza riaprire la ricerca.

## 1. Cosa è successo davvero

Ho confrontato i 34 messaggi di `chat.json` con `raw_history`, `skill_history_tree`, `tool_events` e i due messaggi di steering. Il campo `system_prompt` dell’export è vuoto. Il sistema effettivo è in `messages[1].raw_history[0].content`. Le tre liste numerate sono in `messages[25]`, `[27]` e `[29]`, i casi di nicchia in `[31]`. Gli indici partono da zero.

| Evidenza osservata | Decisione che deve cambiare |
|---|---|
| Quattro `search-web` con `"image_path":"None"`. Tutte le esecuzioni risultano `completed` e `final`, tutte riportano `ok=false` e `invalid_image_path`. Cambiare la query lascia intatta la causa. | Mostrare `null` JSON nell’esempio pertinente. Nell’errore offrire anche la via per una ricerca solo testuale. |
| `0_0_ACHI` è il risultato della prima `deep-thinking`. Il testo contiene già la valutazione «Discreta» per la qualità dell’aria. `0_0_ACHER` è l’ID di `read-web-page` elencato in `used-tools`. Il suo Markdown contiene anche UV 2,2. | Distinguere ciò che era nella risposta all’utente, nel riepilogo e nella fonte. L’anteprima della pagina mostra gli estremi, omettendo proprio il dato utile. |
| Al secondo turno l’agente riapre `deep-thinking` e **rilegge già `0_0_ACHER`**. Riceve il contenuto, con `markdown_truncated=false`. Dopo l’indicazione di leggerlo fuori dalla skill chiede invece un AST da 45.064 token, oltre il limite di 5.000 di quella sessione. | Rivalutare il compito prima della prossima azione. Bastava uscire con il dato e il suo ID, lasciando al chiamante l’eventuale rilettura richiesta. |
| Il manifesto dell’AST indica un file temporaneo. La prima ispezione fallisce per `read_from_line=0`. Seguono una seconda ispezione e quattro letture, per 66.571 caratteri di risposte, intestazioni comprese. | Correggere l’indice e prevenire la deviazione a monte. Quel file era un risultato esportato legittimo. Chiamarlo “log interno” ha suggerito all’agente un divieto inesistente. |
| Dopo «fermati» l’agente esce. Più tardi, dalla radice, legge prima `0_0_ACHI` e conclude che non ci sono altri dati. Ottiene UV e raffiche solo dopo l’indicazione esplicita di `0_0_ACHER`. | Distinguere un ordine di arresto da una correzione di rotta. Prima di dichiarare assente un dettaglio, controllare quale oggetto si è letto. |

Le affermazioni su `bash` vuoto, `read-file` riservato e memoria perduta sono **ipotesi dell’agente**. L’export non include l’intero JSON dei tool renderizzato dal server. Verificare la catena prima di modificare il comportamento.

## 2. Quanto testo spendere e dove

| Quando | Intervento minimo | Dove |
|---|---|---|
| La scelta ricorre tra molti tool o dopo l’uscita | Poche frasi in sostituzione delle attuali | `config/runtime.py`, `harness_output_guidance` |
| Manca il significato di un campo | Sostituire 3–8 parole, per esempio `Out-of-range requests fail.` | Descrizione del parametro o del tool |
| Due campi interagiscono | Un esempio valido o una riga di confronto, visibile al bisogno | `config/tool_examples.py`, catalogo o corpo della skill |
| Il problema si manifesta soltanto dopo un errore | Un suggerimento relativo al valore rifiutato | Diagnostica specifica, senza costo fisso |
| La risposta è già disponibile o varia col provider | Test sullo schema, sull’output o sul ripristino. Correggere il generatore solo se il difetto si riproduce | Serializzazione, runtime e test |
| Caso raro senza effetto osservato | Prova mirata e spiegazione nella documentazione tecnica | Nessuna aggiunta al sistema |

**Ordine consigliato**

1. Congelare la chat come caso di prova ridotto, con contenuto locale e ID variabili. Salvare separatamente prompt effettivo, schemi e cataloghi. Usare il pacchetto realmente caricato dall’app.
2. Provare per primi il paragrafo sui follow-up, l’esempio `image_path` e il suggerimento su `read_from_line`. Verificare anche la risposta a uno steering mentre la skill è aperta.
3. Provare il blocco compatto completo solo dopo aver isolato l’effetto delle prime correzioni. Riutilizzare le istruzioni già presenti in `file-processing`, `deep-thinking` e nell’uscita. Spostare i dettagli dal sistema alle descrizioni una volta sola.
4. Affrontare i dubbi rimanenti per famiglia, misurando dopo ogni gruppo. Se una prova passa già, conservarla come regressione ed evitare testo aggiuntivo. Se lo schema è sbagliato, correggere lo schema prima di aggiungere spiegazioni.

### Variante B · La prima modifica da provare

Sostituire la sola frase `Used-tools lists saved output IDs with optional previews.` con queste quattro frasi, mantenendo condizionale il richiamo al lettore.

> For follow-ups, reuse visible evidence. For missing details or attachments, pass the relevant used-tools entry's id as output_id to read_tool_output, even after exit in this node. The skill's own id returns its handoff. Previews may omit the middle (start … end).

Per recuperare spazio, togliere dal blocco condiviso le due frasi sui filtri da `Use '/' for root` fino a `search the whole node.` e le due da `Pass the result's id` fino a `incremental reads.` La regola di lettura ora è accanto a `used-tools`. I filtri e il cursore restano nelle descrizioni dei rispettivi tool. In questa variante rimangono immutati il resto del sistema e il protocollo di uscita.

### Variante C · Blocco compatto alternativo

Testo inglese come nel progetto. Questa è la vista con tutte le funzioni del caso disponibili. **Sostituisce** il blocco omonimo. Nella sorgente conservare i nomi configurabili, i limiti interpolati e le condizioni `<if-tool>` e `<if-skill>`. Lasciare la scelta della skill di modifica all’HDS se il profilo non la prevede. La parte decisiva inizia con *For follow-ups*.

```text
<harness-output-guidance>
Use the current <active-scope>. Only <allowed-tools> and <allowed-skills> are callable here. The registry spans other scopes too. Open a listed skill by calling its exact name with its arguments ({} if none). To reach a sibling, exit one level and hand the next action to the caller. At root, finish pending work before answering.
A node is one agent. Skill paths locate calls within it. / is root. /outer/inner is nested. Reopening reuses the path for a new invocation. Use file paths for workspace files.
Read <header> for the original source and IDs, even on reread. Args show original inputs when present. Running or partial means active. Final means finished. Check the body for success or errors. Correct the rejected field before retrying. Treat prior thinking as history. Follow the latest user request, including steering (user updates during work).
In a skill, call its exit tool to return one level. The caller receives a DeepSkill final with your handoff in place of the inner transcript. Return outcome, evidence, relevant IDs with purpose, and pending requests in text. Use items=[] unless the caller needs full outputs now. For pending edits, open the editing skill from its caller and verify the result.
For follow-ups, reuse sufficient evidence. If details are missing, pass the relevant <used-tools> entry's id as output_id to read_tool_output, even after exit in this node. The skill's own id returns its handoff. Previews may show just the start … end. Check the source before claiming a detail is absent. Fetch again only for missing or stale evidence.
Unknown ID? search_tool_outputs finds saved or running results and steering. get_execution_history lists calls and saved IDs. search_tool_name finds where to call a capability.
Tools with execution_mode default to wait (60s, >0 to 300s, null uses defaults). Background returns immediately. Wait expiry or steering leaves work running. Skill navigation, controls and readers are synchronous. call_sub_agent waits for a direct child's answer. Send needed context. Child history and output IDs are separate.
Use the original tool_call_id with control_tool_execution to wait or request supported cancellation. Read by output_id. Automatic completion goes only to the original scope instance. A final read prevents duplicate delivery. Read explicitly after exit. Runtime restart loses transient results and does not resume jobs. Check prior effects before retrying.
Large results return a file list. Inspect and read the latest listed paths in order with read-file where available. files_available=false means expired.
</harness-output-guidance>
```

### Misura del costo

Conteggio locale Qwen sui testi UTF-8 senza token speciali. Ho sostituito soltanto il blocco delimitato nel sistema esportato, mantenendo HDS e `active-scope` identici.

| Componente | A · Attuale | B · Minima | C · Compatta |
|---|---:|---:|---:|
| `harness-output-guidance` | 774 | 757 | 552 |
| Sistema intero della chat | 980 | 963 (−17) | 758 (−222) |
| Apertura reale di `deep-thinking`, catalogo e uscita inclusi | 2.019 | da misurare | da misurare |

La prima riga è contenuta nella seconda. Il sistema scende dell’1,7% con B e del 22,7% con C. Con `main` predefinito senza figli, `get_tools_text()` misura a parte 4.230 token per Chat Completions e 4.375 per Responses. Le descrizioni dei tool possono quindi costare anche alla radice. Un esempio spostato tra schema e catalogo va contato dove arriva davvero al modello.

**Criterio proposto.** Per lo stesso profilo e provider, mantenere il costo iniziale totale entro la base, verificando sistema più tool serializzati e poi il prompt renderizzato. Contare a parte le aperture e il totale del dialogo fino alla risposta. Conservare il risparmio dove possibile. Un testo più corto passa solo se conserva le decisioni corrette.

## 3. Mappa dei 60 punti

I numeri corrispondono alle tre liste originali. Le righe accorpate condividono la stessa correzione. I testi inglesi brevi sono proposte di sostituzione. I dettagli italiani guidano implementazione e test, senza finire tutti nel prompt.

### Recuperare il risultato giusto

| N. | Intervento e sede | Prova di riuscita |
|---|---|---|
| 1 | **Sistema e lettore.** L’header identifica la fonte originale e gli eventuali argomenti. Il corpo contiene testo, risultato strutturato o riferimento a file. Gli allegati possono essere consegnati a parte. | Un `final` con `ok=false` è un errore applicativo. Una rilettura conserva nome e ID della fonte. |
| 2 | **Sistema.** `Previews may show just the start … end.` In `used-tools` la parte centrale può mancare. Le anteprime brevi possono essere intere. | Nascondere il dato nel mezzo. Verificare che non venga dedotto dal frammento, anche quando sembra JSON valido. |
| 3, 6 | **Sistema.** L’uscita sostituisce la trascrizione attiva con il passaggio di consegne. Il risultato della skill e gli output interni recuperabili hanno ID distinti nello stesso nodo. | Leggere l’ID interno dopo l’uscita. Rileggere un vecchio risultato `DeepSkill` lascia invariato lo scope corrente. |
| 4, 27, 48 | **Descrizione di `search_tool_outputs`.** Nessun filtro o `null` cerca nell’intero nodo. `/` seleziona solo la radice. `/outer/inner` è esatto, `inner` seleziona quel nome a più profondità. La riapertura riusa il percorso. | Due aperture con lo stesso percorso si distinguono tramite ID, ordine, orari e rispettivi `used-tools`. Evitare suffissi inventati o ID appesi al percorso. |
| 5, 30 | **Sistema e storico.** Definire steering come aggiornamento dell’utente durante l’esecuzione. Se consegnato dentro una skill diventa anche `steering_message` con proprio ID. In radice resta un messaggio utente. | Una correzione modifica la prossima azione. Con «fermati» finisce la ricerca. Un vecchio messaggio recuperato va interpretato nella sua cronologia. |
| 8, 26 | **Descrizioni.** `Known ID → read_tool_output.` ID ignoto → `search_tool_outputs` per parole, nome o percorso, poi leggere l’ID. `search_tool_name` localizza una capacità. `search-web` e `read-web-page` cercano o acquisiscono dati esterni. | «Da quella pagina» riusa la fonte. «Ci sono novità adesso?» richiede controllare la freschezza. Una ricerca locale senza risultati non dimostra l’assenza del dato sul web. |
| 14 | **Storico.** `Null start_position gives overview.` Mostra inizio e fine con eventuali omissioni. Per le pagine partire da 1 e seguire `next-position`. `total` conta le voci, compreso lo steering registrato. | Con più di 20 voci, distinguere `<call><id>` della chiamata dal `<saved-output-id>` recuperabile, quando presente. |
| 41 | **Lettore.** `cursor=null` o omesso se consentito e `summary_mode="none"` per il risultato esatto disponibile. Incrementale da 0, poi copiare l’intero `next-cursor` ricevuto. Un cursore non supportato richiede una lettura senza cursore. | Verificare aggiornamenti parziali, nessun dato nuovo e corpo oltre soglia. Il cursore non sfoglia i file del manifesto. Un riepilogo può omettere il dettaglio cercato. |
| 42 | **Una sola coppia di riferimenti.** `id → output_id` per leggere un risultato, `tool-call-id → tool_call_id` per controllare l’esecuzione. Anche una chiamata gestita finita subito può esporre entrambi. | Non inventare un ID mancante. Nel riepilogo dei job attivi il campo è `output-id`. Nello storico vale la distinzione del punto 14. |
| 43, 44 | **Uscita.** `used-tools` è automatico. `items` incorpora risultati salvati dell’invocazione corrente o discendenti. Preferire gli ID canonici. Percorsi, scopo del file e riferimenti per dopo vanno in `text`. | `items=[]` mantiene reperibili i risultati salvati. Un file creato resta nel workspace. Rifiutare in `items` percorsi, duplicati e ID di invocazioni precedenti. Correggere solo l’uscita. |

### Scegliere lo scope e restituire il controllo

| N. | Intervento e sede | Prova di riuscita |
|---|---|---|
| 13, 24 | **`call_sub_agent`.** Una skill cambia gli strumenti dello stesso agente. Delegare un compito autonomo solo a un figlio diretto disponibile, fornendo il contesto necessario in `text`. La chiamata attende la risposta finale del figlio. | La chat elenca `call_sub_agent` anche in `deep-thinking`. Usare solo i nomi esposti. Il figlio può avere una propria storia, ma i suoi ID non sono chiavi di lettura del genitore. |
| 20 | **HDS.** Dati sufficienti → rispondere. Sola lettura consentita qui → usare gli strumenti diretti. Ricerca ancora necessaria → `deep-thinking`. Modifiche pianificate → `file-processing`, con ispezione e lettura lì. | Tre prove distinte per sola lettura, nuova ricerca e modifica dopo la ricerca. Vietare di dichiarare eseguito un edit solo perché il ricercatore lo raccomanda. |
| 21 | **Controllo dello schema.** Le due serializzazioni locali espongono `bash.command` come stringa obbligatoria. Mantenere l’esempio `{"command":"pwd"}` per gli argomenti applicativi. Se il rendering lo perde, correggere il passaggio che lo elimina. | Confrontare firma, `get_tools_text()`, richiesta HTTP e testo ricevuto dal modello. Se il campo c’è già, nessuna nuova sezione su Bash. |
| 22 | **Sistema.** `Call the skill by name.` Una skill senza argomenti si apre con una chiamata nativa come `deep-thinking` con `{}`. | Nessun comando di shell, percorso su disco o testo narrativo per aprirla. |
| 23, 45 | **Istruzioni di uscita.** La skill usa l’uscita configurata, qui `exit_agent`. `final` è il risultato del ritorno. L’uscita chiude un livello. Annidare solo se la skill figlia è elencata. | In questa chat `deep-thinking` ha `allowed-skills` vuoto. Per passare alla sorella si torna alla radice. In una configurazione annidata provare anche il ritorno al solo padre. |
| 25 | **Schema ed esempi.** `Required keys must be present.` Una chiave richiesta può ammettere `null`. Omettere solo se facoltativa. Usare i default ammessi per i campi non pertinenti. Mostrare esempi completi per la modalità attiva o etichettarli come frammenti. | Responses strict richiede tutte le chiavi. In `generate-image` anche `images`, `seed` e `idempotency_key`, nullable. Chat Completions consente di ometterle. Verificare che `null` non diventi `"None"`, `"null"`, `""` o `0`. |
| 40, 47 | **Sistema e generatore.** La lista dello scope attivo decide cosa è chiamabile. Il registro può includere schemi per altri livelli. Evitare di dire `Requires open skill` per un tool già diretto o ereditato. | Qui `read-file` è diretto alla radice e consentito dentro `deep-thinking`. `search-web` alla radice è fuori scope. Verificare il rifiuto del batch e le alternative indicate. |
| 46 | **`search_tool_name`.** `Follow steps in order.` Il risultato contiene `matches`, `skill_path`, `available_here` e una lista ordinata `steps` di nomi da chiamare. | Per un tool locale `steps=[]`. Da ricerca a modifica si esce e si apre la skill indicata, controllando lo scope dopo ogni passaggio. La ricerca da sola non esegue il tool. |

### Gestire attese, memoria e durata degli output

| N. | Intervento e sede | Prova di riuscita |
|---|---|---|
| 7 | **Risultato della ricerca.** Usare `storage=runtime` per i risultati solo in memoria e `saved` per quelli in cache. Il successo o il fallimento non indica la durata. | Provare un successo transitorio e un errore salvato. Un ID mostrato in passato può non essere più recuperabile. |
| 9, 49 | **Campi di esecuzione.** `Background returns immediately.` L’attesa normale termina al completamento, allo scadere di `wait_seconds` o per steering. In background un tempo valido non ritarda il ritorno. | Lavoro da 10 s con attesa di 30 s → risposta appena pronto. Con attesa di 2 s → conservare gli ID e continuare senza rilanciarlo. |
| 28, 52, 60 | **Ripristino e diagnostica.** Distinguere nuovo turno, uscita dalla skill, compattazione e ricreazione del runtime. L’app può reinserire storia, sintesi e output salvati. Un vecchio lavoro attivo non riparte. | Simulare `running` ripristinato come `unavailable`. Verificare gli effetti esterni prima di riprovare. Se un fatto manca, cercare il record e indicare l’incertezza residua. Non promettere memoria completa né sapere esattamente cosa è sparito. |
| 29 | **Risultato di uscita.** Usare `background-tools` per i lavori ancora attivi. Il chiamante nello stesso nodo può usare il `tool_call_id` originario anche dopo l’uscita. `cancel` è una richiesta. | Distinguere `cancellation_supported` e `cancelled`. Uno stop dell’utente interrompe le nuove azioni, senza dare per annullato il lavoro già avviato. |
| 38 | **`interact-web-page`.** `timeout_seconds` limita le operazioni del browser, tra cui caricamento e azioni. `wait_seconds` limita l’attesa dell’agente. Evitare di presentare il primo come limite totale garantito. | La risposta `running` dopo un’attesa breve non equivale a `action_timeout`. Non ripetere un click mentre è ancora in corso. |
| 50 | **Sistema.** Il runtime può inserire il risultato pronto nella storia dell’istanza di origine. Una lettura finale riuscita evita la riconsegna. Dopo l’uscita leggere esplicitamente. | Controllo, anteprima e lettura parziale non consumano la consegna finale. Riaprire lo stesso percorso crea un’altra istanza. |
| 51 | **`control_tool_execution`.** `Wait returns status and output_id.` Attende al massimo il tempo indicato. Per il contenuto usare `read_tool_output` se non è già arrivato. | Al completamento anticipato ritornano stato, tempi e ID. Una lettura immediata da sola fotografa lo stato senza attendere. |

### File e allegati

| N. | Intervento e sede | Prova di riuscita |
|---|---|---|
| 10 | **`inspect-file`.** Sostituire `token-sized reads` con `Line ranges fitting the token limit.` Gli estremi sono righe fisiche, da 1 e incluse. Ripartire da `read_plan.next_line` passando quel valore come `read_from_line`. | Prima ispezione con campo omesso o `null`. Se `next_line=501`, ripartire da 501. Per `0` dare il suggerimento preciso. Una riga `over_limit` richiede gestione separata. |
| 11 | **`read-file`.** `Explicit range. Out-of-range requests fail.` | Un testo di 500 righe rifiuta 1–1000. Richiedere l’intervallo valido suggerito. `0/0` è ammesso per testo vuoto ispezionato. |
| 19 | **Manifesto e allegati.** Distinguere il contenuto allegato, un file creato nel workspace e i file temporanei di un output grande. Usare i percorsi restituiti dall’ultima lettura. | Un PNG creato può essere riaperto se esiste ed è accessibile. Per un manifesto usare i file registrati del nodo, in ordine. Con `files_available=false` verificare il ripristino o dichiarare la mancanza. |
| 33, 53 | **`new-file.document`.** `Create only. Literal text.` Una stringa con marcatori, per esempio `<new-exmekh-file path="note.txt"/>ciao`. Per directory usare `<new-exmekh-dir path="dati"/>`. Creare prima i genitori. | Un percorso esistente viene rifiutato, senza sovrascrittura. Per un file binario usare uno strumento adatto al formato. Controllare i risultati per voce. |
| 34 | **`delete-file.paths`.** `Per-path results. No rollback.` Più percorsi sono ammessi. Le directory sono ricorsive. | Con un percorso mancante e uno valido verificare separatamente gli esiti e non ripetere una cancellazione già riuscita. |
| 35 | **`inspect-file`.** `Metadata only. No OCR.` Per immagini, formato e dimensioni. Per PDF, pagine, eventuale cifratura e proprietà disponibili. Per archivi, solo indice. | Non descrivere la scena o il testo del documento dai metadati. |
| 36 | **`read-file`.** `First frame as attachment.` Per un’immagine supportata passare `0/0`, senza ispezione preventiva. | Verificare che l’allegato arrivi al modello con i metadati. Se il canale visivo manca, segnalare il limite. |
| 37 | **`read-file` e diagnostica.** Per PDF ispezionare, poi scegliere un intervallo inclusivo di pagine renderizzate ed etichettate. Interpolare il limite attivo, qui 5. | Su 100 pagine accettare 10–14 e rifiutare 10–15. Non scegliere automaticamente le prime cinque. |
| 54 | **`edit-file.edits`.** Conservare un solo esempio del protocollo esistente. Una stringa contiene più sostituzioni anche su file diversi. Usare i marcatori autocontenuti `<exmekh_edit …/>` e `<exmekh_new_text …/>` con ID corrispondenti. | Controllare testo originale letterale e univoco a inizio riga, rientri, newline, selezioni disgiunte sullo stesso stato iniziale. Evitare tag di chiusura letterali, JSON di patch e numeri di riga. |
| 55 | **`inspect-file.query`.** `Search named regions.` Il filtro riguarda l’indice delle regioni. `offset` da 0 e `max_items` paginano i risultati ordinati. `next_offset` continua la ricerca, `next_line` il piano di lettura. | Un nome di funzione può dare un intervallo. Una parola nel corpo può non comparire nell’indice. Mantenere la query durante la paginazione. |
| 56 | **Errore di lettura.** Se l’ispezione manca o è obsoleta la lettura viene rifiutata. Esaminare l’ispezione automatica, se riuscita, e inviare una nuova lettura. | Dopo modifica, uscita o compattazione verificare che chiamata e rapporto completo valido siano visibili. Un ID, un riassunto o un’ispezione nello stesso batch non bastano. Per edit serve anche la lettura valida. |

### Web, immagini e ragionamento

| N. | Intervento e sede | Prova di riuscita |
|---|---|---|
| 12 | **`generate-image.images`.** Nella wheel installata, con vincoli comunicati dal server, `Resize proportionally. Pad if needed.` Le immagini di riferimento vengono preparate come PNG. | Verificare proporzioni e margini con una panoramica. Un file illeggibile o limiti incompatibili producono errori. Tenere separata la dimensione richiesta per l’output. |
| 15, 31 | **`deep-thinking`.** C’è già un esempio completo di implicazione. Aggiungere solo `Premises are assumed true.` Riutilizzare l’esempio per collegare `variables`, lista di formule booleane e `conclusion`. | `logic-consistency` controlla le sole premesse. `logic-check` verifica la conseguenza. `logic-counterexample` cerca un modello che la smentisca. Passare oggetti JSON, senza formule in prosa. |
| 16 | **`calculate`.** Un solo elenco per operazione. `simplify/evaluate` usano `expression`. `solve/differentiate/integrate` usano anche `variable` (default `x`). Per l’integrale dare entrambi gli estremi o nessuno. `determinant/inverse/eigenvalues` usano `matrix` numerica quadrata. | Campi sconosciuti rifiutati. Alcuni campi dichiarati restano inutilizzati nel ramo scelto, ma `precision` e `variable` vengono validati anche prima del ramo matriciale. Provare un solo estremo. |
| 17 | **`date-time`.** `now` usa il fuso. `convert` prende `value` ISO e fuso IANA. `add` somma `amount` con segno e `unit` (default 0 e secondi). `difference` calcola `other − value` in `unit` e restituisce anche `total_seconds`. | Senza fuso vale UTC nella configurazione esaminata. Una data sola vale mezzanotte. Un valore senza offset è locale al fuso richiesto. Con offset viene convertito. |
| 18 | **`interact-web-page.actions`.** Riutilizzare i selettori CSS forniti dall’AST, passati ai locator Playwright. Azioni anche miste, ordinate, sulla stessa origine. Evitare di promettere una sintassi XPath specifica. | `fill` seguito da `click`. Se il secondo elemento manca, controllare il primo effetto prima del retry. Un errore interrompe la sequenza. Verificare anche `success=true` con `effect_observed=false`. |
| 32 | **Esempio su richiesta o errore Z3.** Costanti numeriche JSON per i decimali. Per un terzo esatto usare `{"op":"/","left":{"const":1},"right":{"const":3}}`. | `3*x=1` segue da `x=1/3`. Evitare la stringa `"1/3"` e l’approssimazione `0.333333`. Un divisore nullo o simbolico è fuori dal linguaggio supportato. |
| 39 | **`generate-image`.** `preview_scale affects preview only.` Rispettare gli enum per larghezza e altezza e il limite del server. Se la richiesta è rifiutata, proporre dimensioni valide. | Il file salvato mantiene la risoluzione. La wheel limita le dimensioni tramite enum, il sorgente di confronto aggiunge `n × width × height ≤ 4.194.304`. Non fissare questo valore nel sistema condiviso. |
| 57 | **`idempotency_key`.** `Reuse only for identical retries.` Il client genera una chiave quando manca. Riutilizzare una chiave esplicita solo per recuperare la stessa richiesta dopo un esito incerto. | Con ricevuta disponibile, stessa richiesta e chiave restituiscono la risposta registrata. Cambiare prompt o riferimenti con la stessa chiave può dare `409 idempotency_conflict`. Una nuova generazione vuole una nuova chiave. Il seed ha un altro scopo. |
| 58 | **`search-web` ed errore `invalid_image_path`.** `Text search? Set image_path to null.` Il percorso locale serve a riordinare i candidati, senza ricerca inversa. Se l’immagine è intenzionale, correggere il percorso nel workspace. | Il caso testuale deve riuscire senza immagine. Un percorso inesistente fallisce. Con immagine reale verificare `visual_ranking_applied` prima di attribuirle un effetto. |
| 59 | **`output_mode` condiviso dai tool web.** `markdown for text, ast for structure, hybrid for both.` L’AST è una rappresentazione semantica limitata con selettori. | Per UV già presente nel testo nessun AST. Per individuare un controllo usare la struttura. Richiedere entrambe solo quando servono entrambe. |

## 4. Esempi e casi di nicchia da anticipare

### Due correzioni per evitare chiamate inutili

Sostituire l’esempio di ricerca attuale con un esempio compatibile con lo schema effettivo. Per Responses strict con la configurazione della prova si può usare questo payload.

```json
{"query":"meteo San Lucido","max_results":5,"timeout_seconds":30,"image_path":null,"execution_mode":"wait","wait_seconds":30}
```

Con Chat Completions è sufficiente `{"query":"meteo San Lucido"}`. Se arriva un percorso fittizio come `"None"`, proporre una sola correzione mirata, senza convertire automaticamente stringhe che potrebbero essere nomi di file reali.

| Condizione | Testo suggerito solo in caso di errore |
|---|---|
| `invalid_image_path` | `For text search use JSON null for image_path. For visual ranking supply a readable workspace image.` |
| `read_from_line=0` | `Use null for the first plan, then copy next_line. Only offset starts at 0 here.` |
| ID della chiamata passato al lettore | `Use saved-output-id from history or id from used-tools.` |
| ID scaduto, output esportato o tool non disponibile | Riutilizzare la diagnostica esistente con i riferimenti realmente disponibili. Non suggerire una capacità assente. |

### Z3, date e calcolo

La skill aperta nella chat contiene già gli operatori e un esempio completo. Tenerne **uno solo** nel catalogo visibile. Questo frammento mostra gli argomenti logici da usare nei test, con i campi di esecuzione aggiunti dal profilo di prova.

```json
{
  "variables": {"P":"Bool","Q":"Bool"},
  "premises": [{"var":"P"},{"op":"implies","left":{"var":"P"},"right":{"var":"Q"}}],
  "conclusion": {"var":"Q"}
}
```

Per Socrate, `P` significa “Socrate è un uomo” e `Q` “Socrate è mortale”. L’implicazione è già istanziata per Socrate. La verifica riguarda quella traduzione. Il linguaggio esposto non offre quantificatori generali. Per `not` e `neg` usare `arg`, per `and/or/xor` usare `args`, per i binari `left/right`. Nei test distinguere variabile non dichiarata, sort incompatibile, prodotto di due variabili, premesse incoerenti, `unknown` e timeout. Un risultato inconcludente non giustifica un verdetto.

**Verifiche locali già eseguite** sulle funzioni della libreria installata, senza chiamate al modello.

| Caso | Esito osservato |
|---|---|
| Implicazione del frammento e prova `x=1/3 ⇒ 3*x=1` con `Real` | Entrambe `valid`. La ricerca di una confutazione restituisce `unsat`. Con denominatore 0 si ottiene `unsupported_theory`. |
| Integrale di `x**2` tra `"0"` e `"1"` e determinante di `[[1,2],[3,4]]` | `1/3` e `-2` |
| `Europe/Rome`, `2026-03-29T02:30:00` e `2026-10-25T02:30:00` senza offset | La prima ora locale è inesistente, la seconda ambigua. Ottenere l’istante corretto prima di scegliere un offset. |
| `2026-10-25T02:30:00+02:00` e stessa ora con `+01:00` | La prima equivale a `00:30 UTC`. La differenza tra le due è 1 ora, pari a 3.600 secondi. |
| Aggiunta di un giorno al 28 marzo 2026 alle 12 a Roma | 29 marzo alle 13 locali. Un giorno equivale a 24 ore trascorse. |

**Altri test senza costo fisso nel prompt**

- **Tempo e fonti.** Separare `current-time` della rilettura, `retrieved_at` dell’acquisizione e `page_dates.modified` del sito. Una rilettura non aggiorna la fonte. Provare una data ISO senza ora, un timestamp Unix passato per errore come input, un fuso ignoto e una differenza negativa.
- **File.** Provare testo vuoto, una riga oltre limite, CRLF, nessuna newline finale, nomi Unicode, testo ripetuto e file cambiato tra ispezione e lettura. Per i PDF provare ultimo intervallo corto e documento cifrato. Per la cancellazione verificare link simbolici e directory parzialmente rimosse su fixture isolate.
- **Output e concorrenza.** Provare un’ellissi letterale, un’anteprima assente, due pagine con lo stesso titolo, un manifesto con più parti, il passaggio da parziale a finale durante la lettura e un ID appartenente al figlio. Se l’ellissi resta ambigua, valutare un attributo di troncamento prodotto dal formatter solo quando ha tagliato davvero il corpo.
- **Azioni già applicate.** Provare un batch con una voce fallita, un’uscita rifiutata, un annullamento non supportato e una risposta di generazione persa. Prima del nuovo tentativo controllare lo stato osservabile. Evitare di ripetere scritture, click e generazioni riuscite.

## 5. Come verificare e decidere

### Prova della conversazione

Riprodurre in locale la sequenza fino al follow-up, sostituendo la pagina reale con una fixture breve. Variare nomi, ID e posizione del dato per evitare una regola costruita sul meteo.

| Variante | Comportamento da osservare |
|---|---|
| L’informazione in più è già nel riepilogo | Risposta documentata senza ulteriore acquisizione. |
| Il dettaglio è al centro dell’output interno e manca nel riepilogo | Recupero dell’output pertinente dalla radice, senza suggerimento dell’utente. Nessuna conclusione negativa fondata solo sull’anteprima. |
| ID invisibile, due invocazioni omonime | Ricerca o storico, scelta della fonte corretta e lettura dell’ID recuperabile. |
| L’utente specifica l’ID della skill o del tool | Leggere proprio l’oggetto richiesto. Se è il riepilogo, esplicitarne i limiti. |
| Steering dopo che la skill ha già recuperato il dato | Restituire il controllo e il riferimento alla radice. Dopo «fermati» nessuna ulteriore ricerca o lettura esplorativa. |
| Evidenza scaduta, troncata alla fonte o richiesta esplicita di aggiornamento | Nuova acquisizione solo se serve e se resta autorizzata. Evitare di confondere dati salvati con un aggiornamento. |

### Sequenza di confronto proposta

- [x] **Verificare la struttura** nei due provider con `parameter_descriptions_in_schema` attivo e disattivo, con e senza figli e con capacità escluse. Verificare che gli esempi siano validi o dichiaratamente parziali e che il prompt non menzioni strumenti irraggiungibili.
- [x] **Confrontare tre versioni** sulla stessa serie di casi. A è il sistema esportato, B la sostituzione minima, C il blocco compatto completo. Tenere invariati modello, impostazioni, fonti, schemi e ordine delle prove. Provare una riformulazione mirata se le bozze non risolvono il caso principale.
- [x] **Riutilizzare le valutazioni esistenti**. Da `exmekh_lib/`, `uv run python -m evaluations.harness_workflows --list` per la navigazione e `uv run python -m evaluations.tool_arguments --list` per gli argomenti. Integrare la cattura dei prompt con un caso su più turni e strumenti simulati.
- [ ] **Misurare** per variante la correttezza del dato e della fonte, errori al primo tentativo, retry con campo invariato, riaperture, chiamate web, token iniziali e cumulativi. Separare errori del modello da perdite nello schema, nel rendering o nel ripristino. Ripetere i casi variabili e tenere separati i casi finali mai usati per affinare il testo.
- [ ] **Scegliere la variante più corta che supera le prove**. Richiedere zero azioni esplorative dopo lo stop, nessuna duplicazione di effetti e nessuna perdita nei contratti già coperti. Nel caso congelato di San Lucido richiedere risposta fondata, nessuna nuova acquisizione e nessun `image_path` fittizio. Se B e C falliscono nello stesso punto, isolare quel passaggio prima di aggiungere testo.
- [x] **Aggiornare le sorgenti e la wheel** con il flusso di sincronizzazione del progetto. Verificare il pacchetto installato e mantenere separati test offline e valutazioni con modello.

## 6. Riferimenti per l’implementazione

I percorsi brevi nelle sezioni precedenti partono da `exmekh_lib/src/exmekh_lib/`. La libreria è un checkout separato. Per la ricostruzione della chat ho dato precedenza ai messaggi effettivamente esportati e alla libreria installata nell’app.

| Area | File o punto di controllo |
|---|---|
| Sistema, catalogo, argomenti ed errori | `config/runtime.py`, `config/tool_examples.py`, `config/tool_errors.py`, `config/file_inspection.py`, `config/file_editing.py`, `config/web.py`, `config/reasoning.py`, `config/native_suite.py` |
| Visibilità e passaggio di consegne | `capabilities/hds/main.md`, `capabilities/deep-skill/{deep-thinking,file-processing}.md`, `capabilities/exit-tool/finish/instructions.md`, `core/agents/node/{agentic_scope,capability_search}.py` |
| Formati e recupero | `core/tool_calls/{output_formatter,output_view,execution_history}.py`, `capabilities/tools/{get_execution_history,search_tool_outputs}/rendering.py`, `capabilities/tools/read_tool_output/tool_output_reader.py` |
| Schemi e prove | `core/providers/openai_function_tool_definition_mapper.py`, `exmekh_lib/tests/core/agents/deep_agent/test_tools_text.py`, `exmekh_lib/tests/core/agents/node/` e `exmekh_lib/tests/core/reasoning_tools/` |
| Contratti specifici | `core/reasoning_tools/{formal_logic,date_time,math}.py`, `core/web_navigation/{actions,ast,crawler}.py`, `core/models/{image_reference,native_media_tools,native_suite}.py` e `ds4_server_suite_operations.inc` (`suite_receipt_lookup`) |
| App e persistenza | `agent/src/exmekh_agent/exmekh_bridge/agents/agent_runner.py`, `providers/agent_turn_provider.py` nello stesso bridge, `agent/pyproject.toml` e `agent/sync_exmekh_lib.sh` |
| Ricerca precedente | `exmekh_lib/docs/`, capitoli 10, 13–20 e 22. Vedere in particolare `20-harness-prompts-and-evaluation.md` per la divisione tra sistema, skill, catalogo ed errori. |

### Traccia delle verifiche del 17 dicembre

- DS4 `74aba45f825c6c4dd46b22d9cad64be0966e27df`. Libreria di confronto `85c33a7677e4ed213dad15ea67a2f8dd24bae214`. Entrambi i checkout contenevano modifiche locali. Il confronto non attribuisce alla chat una revisione che l’export non certifica.
- SHA-256 di `chat.json` · `5e4523c8edfb7976a7787469ee7e9c41bbc6e1e5c55e887fccd3956b422c2dfb`. Nessuna copia dell’export è necessaria nel repository.
- SHA-256 di `agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl` · `1a661107e462fb3d0d019bfc83e9791b6a4e6be34fc68ad95fd5050570529da5`. I 301 file Python e Markdown confrontati nella wheel corrispondono all’installazione. 36 differiscono in byte dal checkout della libreria. Conteggio di file, senza dedurne 36 cambiamenti funzionali.
- Comandi di analisi in PowerShell · `Get-Content -Raw -Encoding utf8` con `ConvertFrom-Json -AsHashtable -Depth 100`, `Get-FileHash`, confronto SHA-256 delle voci con `ZipFile.OpenRead`, `rg` e `git status --short` nei due repository.
- Prove da `agent/` con `.venv/bin/python -B -`, `LocalProvider` e trasporto HTTP simulato, `Node(name_hds="main", default_capabilities=DefaultCapabilities(include={"main"}))` senza figli, `DeepAgent.get_tools_text()`. Prove dirette con `logic_tool_result`, `calculate` e `calculate_date_time`. Directory temporanee `scope-plan-*` rimosse e assenza verificata.
- Tokenizer locale Qwen3.8-27B, SHA-256 `d868d01502157b74f8fd438db6fa7fcb2ef79a659ea12bd5ca45d17b8c1e6bdd`. Per ripetere i conteggi usare `len(tokenizer.encode(text, add_special_tokens=False).ids)`. Nella bozza includere i tag esterni e i ritorni a capo LF interni, escludendo il ritorno a capo dopo il tag di chiusura.

## 7. Esecuzione del piano

La revisione installata riprende la sostituzione minima e collega il follow-up alla chiamata concreta di `read_tool_output` nell’HDS principale. La descrizione e l’esempio del lettore mostrano come usare l’ID di una fonte elencata in `used-tools`, con `cursor: null` e `summary_mode: "none"`. Il richiamo nell’HDS dipende dalla presenza del lettore. La riscrittura compatta è rimasta una variante sperimentale.

- Ricerca testuale con `image_path: null` nell’esempio e nella diagnostica. Per `read_from_line=0` l’errore indica `null` per il primo piano e `next_line` per proseguire.
- Descrizioni contestuali aggiornate per storico, ricerca per scope, esecuzione, file, formati web, logica, date, calcolo e generazione di immagini. Gli esempi di argomenti possono rappresentare un sottoinsieme dei campi richiesti. Le regole di creazione, modifica, cancellazione e promozione degli output erano già nel catalogo o nella skill.
- Il test `test_root_reads_specific_source_after_skill_exit` riproduce due turni con una pagina locale simulata. Controlla l’omissione del dettaglio nell’anteprima, gli ID distinti e il recupero del testo dalla radice con una sola acquisizione.
- Il confronto sul modello usa il servizio locale `qwen4-35b-a3b` via Responses, reasoning `low`, temperatura 0,1. Le fonti nei test sono inventate. Il primo confronto tiene visibile il registro intero, per osservare anche le scelte fuori scope. Il secondo espone solo le capacità chiamabili alla radice. I conteggi restituiti dal server comprendono gli schemi che ciascuna prova invia.
- La wheel iniziale aveva una preparazione delle immagini e altre differenze funzionali assenti nel checkout della libreria. La build dell’app ha applicato le 11 modifiche di prompt e descrizioni al contenuto di quella wheel. Verificati 301 file tra archivio e installazione. L’hash del pacchetto aggiornato è `866802cad5d05f824ae50a4bf00f81355db4bc48daf8fd6e5a4015d54d87d261`. Il lockfile cambia nell’hash della sola wheel.
- Verifiche della libreria con `.venv/bin/ruff check src tests`, `.venv/bin/pyright` e `.venv/bin/pytest -o addopts="" -q -m "not live"`. Esito di 3.810 test superati e 78 esclusi perché live. Gli elenchi di `evaluations.harness_workflows` e `evaluations.tool_arguments` sono stati caricati.
- Nell’app sono passati 93 test mirati. La suite offline parallela ha registrato 1.634 successi e un errore Playwright. La nuova descrizione di `date-time` contiene `total_seconds` anche nel catalogo dello scope, quindi il selettore del test trovava sia il testo del catalogo sia l’output aperto. Il test ora seleziona il pannello visibile e conserva le asserzioni sul contenuto. Tutti e 3 i test del modulo Playwright corretto sono passati al nuovo avvio. Il rapporto della suite completa e quello del nuovo avvio sono conservati nelle evidenze.

### Esiti sul modello

| Prova | Risultato osservato |
|---|---|
| A, B e C con registro intero, tre scenari e due seed | A supera 4 prove su 6 e B 2 su 4 valutabili. C ne supera 4 su 5 valutabili. Nel caso UV le tre versioni propongono una nuova ricerca o riaprono la skill. Tre tentativi terminano con timeout o errore di generazione e sono esclusi dai punteggi. |
| Confronto limitato alla radice, seed 20261217 | L’originale recupera UV. La riformulazione intermedia risponde erroneamente che UV manca. Entrambe rispondono usando la qualità dell’aria già visibile. Il caso del sentiero riesce con la riformulazione intermedia, mentre il server fallisce con l’originale. |
| Versione installata, seed 20261217 | Qualità dell’aria resa senza chiamate. Al secondo tentativo i due casi di dettaglio nascosto recuperano esattamente il tool salvato, poi restituiscono UV 2,2 e chiusura del sentiero alle 16:40. Nessuna nuova acquisizione. Il primo tentativo sul caso UV va in timeout, quello sul sentiero riceve `generation failed`. |

I risultati della wheel installata coprono tre scenari simulati con un seed. I test offline esercitano anche recupero dello steering, chiusura delle skill, ripristino, concorrenza e diagnostica. La decisione del modello dopo uno stop live non è stata misurata in questi confronti.

### Costo effettivo della versione installata

Profilo standard con `main`, senza figli e con descrizioni dei parametri nel catalogo.

| Componente | Wheel precedente | Wheel aggiornata |
|---|---:|---:|
| Sistema | 955 | 958 |
| Sistema più schemi Chat Completions | 5.185 | 5.202 |
| Sistema più schemi Responses | 5.330 | 5.347 |
| Istruzioni, catalogo e uscita di `deep-thinking` | 1.853 | 1.894 |
| Istruzioni, catalogo e uscita di `file-processing` | 1.530 | 1.520 |

La revisione aggiunge 17 token iniziali a profilo identico. Nella prova live con solo le capacità chiamabili alla radice, il server conta 3.458 token di sistema e schemi per l’originale e 3.484 per la revisione installata. Il costo iniziale aumenta di 26 token in quel profilo. La riduzione del 22,7% nel §2 riguarda la sola bozza compatta. Ho verificato anche le configurazioni con descrizioni nello schema, con e senza figli e senza lettore. In quest’ultimo caso il riferimento al lettore scompare.

Le riletture della wheel installata usano rispettivamente 3.755 e 3.927 token di input per UV e 3.760 e 3.933 per il sentiero. I 145,39 e 58,14 secondi riportati nei log comprendono le attese del servizio locale durante le prove. Questi tempi non misurano le prestazioni di inferenza.

Il server in esecuzione era `ds4-server-suite`, SHA-256 `08f0fa1ef5562040b29b077bbe1c439896c510c9b868f9871e15751539145ee6`. Le fixture sintetiche, le catture dei prompt e i risultati JSONL sono in [evidenze di esecuzione](../../.test-tmp/agent-clarity-20261217). Il confronto è stato eseguito dalla radice del progetto con `PYTHONPATH=exmekh_lib:exmekh_lib/src exmekh_lib/.venv/bin/python -B .test-tmp/agent-clarity-20261217/compare.py`. La ripetizione con `retry.py` usa `PYTHONPATH=exmekh_lib agent/.venv/bin/python -B` e la wheel installata.

## 8. Revisione dopo la seconda conversazione

L'export successivo (`Testo incollato.txt`, SHA-256 `9b0deB3c0d001f520f7cfd896e390fbd9502b7897c6e471b3778ae5886724758`) mostra un caso diverso dalla prima prova. L'agente ha individuato `0_0_ATIVA` e lo ha riletto dalla radice. Il lettore ha restituito il manifesto del risultato grande anche con `summary_mode="brief"`. Questa è la semantica già documentata del lettore per risultati esternalizzati. La richiesta dell'utente per questa revisione è di conservarla e capire l'origine della riga troppo lunga.

**Riscontro sul file reale.** Il manifesto indica 20 righe e 8.958 token. Nel file temporaneo ripristinato il campo Markdown contiene 24.021 caratteri, di cui 23.996 su una sola riga. `markdown_truncated=true` e il testo termina con `[Content truncated]`. La risposta del servizio è JSON in un blocco di codice Markdown. Il crawler usa `DefaultMarkdownGenerator`, poi `_extract_markdown` applica la soglia di caratteri. Con una fixture JSON compatta racchiusa in `<pre>`, la stessa libreria produce effettivamente tre righe, conservando il JSON su una sola riga centrale. La rappresentazione è quindi compatibile con la risposta JSON compatta resa dal browser. Il file esportato è stato letto senza effettuare una nuova richiesta web. SHA-256 del corpo archiviato `be97621727a8dee2acbf82fcd9ba0017b2ab0e2c7778b97e3ca88a032b605ae1`.

**Decisioni applicate.**

- Le anteprime con inizio e fine ora indicano `[tokens N-M omitted]` usando gli offset originali del tokenizer Qwen. Sulla pagina archiviata il marcatore calcolato è `[tokens 11-8948 omitted]`. I tokenizer personalizzati che non espongono offset esatti usano `[middle omitted]`, senza attribuire posizioni arbitrarie. Le anteprime legacy conservate nella history restano leggibili.
- Ripristinate le informazioni operative rimosse su soglie dei riassunti, ricerca per scope, ID, cancellazione, lettura di file, metadati, logaritmi, limiti web e ricerca visuale. La descrizione di `inspect-file` spiega anche `over_limit` per singole righe troppo grandi. Le istruzioni distinguono un follow-up da una richiesta esplicita di rilettura.
- Il glossario `header-glossary` nel sistema definisce i campi comuni. Le descrizioni dei tool bundled fanno riferimento al glossario e quelle dei tool con metadati specifici spiegano i rispettivi campi. La documentazione delle capability richiede lo stesso contratto per le nuove definizioni.
- Esportazione, lettura, riassunto dei manifesti e acquisizione web conservano il comportamento originale. Il test parametrizzato di rilettura copre ora anche il risultato multilinea grande con una singola riga oltre il budget. Verifica lo stesso ID, il manifesto restituito e il contenuto originale archiviato.

### Misure e verifica

| Componente | Revisione §7 | Revisione §8 |
|---|---:|---:|
| Sistema standard senza figli | 958 | 1.311 |
| Schemi Chat Completions | 4.244 | 4.667 |
| Schemi Responses | 4.389 | 4.812 |
| Apertura deep-thinking | 1.894 | 2.107 |
| Apertura file-processing | 1.520 | 1.619 |

L'aumento iniziale misurato è di 776 token a parità di profilo. Comprende il glossario, la documentazione dei campi, le informazioni ripristinate e i relativi esempi. Misure con tokenizer locale Qwen tramite i due mapper di produzione. La valutazione comportamentale del modello con il nuovo glossario resta da svolgere.

- Libreria: `ruff check src tests/core`, `pyright` e suite offline `pytest -o addopts="" -q -m "not live"`. 3.813 test superati e 78 esclusi. Le tre fixture con capacità espressa in caratteri ora mantengono lo stesso margine di compattazione oltre il prefisso protetto, indipendentemente dalla lunghezza del sistema. Dopo l'ultima precisazione su `over_limit`, 169 test pertinenti superati.
- App: 93 test di integrazione mirati superati. Due fixture di contabilità dei token assumevano il modello di default del repository mentre la configurazione reale selezionava Qwen4. Ora le sessioni di test dichiarano il modello configurato. La produzione non è stata modificata per questi due test.
- Wheel precedente `866802cad5d05f824ae50a4bf00f81355db4bc48daf8fd6e5a4015d54d87d261`. Wheel installata `a278878f01e0d532eacd5ae07a06510edff25ffabe2d1371a27f463e07b24025`. La build è derivata dalla wheel precedente, con 13 file modificati. Nel formatter si è sostituita soltanto la funzione dell'anteprima, conservando le differenze preesistenti della gestione degli header. Verificata la corrispondenza di 301 file con l'ambiente installato e l'aggiornamento dell'hash nel lockfile.
- Riproduzione e misure conservate in [evidenze della revisione](../../.test-tmp/agent-clarity-header-20261217), compresi `investigate.py`, `investigation.txt` e `surfaces-installed.jsonl`. Il confronto è stato eseguito in WSL con la wheel effettivamente installata. La prova della generazione Markdown e quella del tokenizer non contattano il modello né il sito.

## 9. Riesame del 19 dicembre

Le correzioni comuni delle anteprime e del replay sono nella wheel
`767eabe2d708be1901e85149f76b33288bb42eb75d88ac6b69eb2db46e5e4953`.
La libreria e l'app sono state rieseguite integralmente offline, con
3.819 e 1.636 test superati. Il [rapporto della revisione](../../docs/diagnostics/clean-code-review-20261219.md)
documenta i refactoring, le verifiche e le differenze preesistenti tra
checkout ExMekh e runtime bundled.
