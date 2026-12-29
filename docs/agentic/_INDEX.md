# Indice: agentic

Indice generato; non modificare a mano.

## [Task: supporto Skill gerarchiche nel motore di inferenza senza full prefill](agent-api.md)

Una skill viene chiamata dal modello esattamente come un normale tool.

- righe 21–58: **1. Concetto generale di Skill** — Una skill viene chiamata dal modello esattamente come un normale tool.
- righe 59–96: **2. Registry dei tool statico** — Tutti i tool e tutte le skill devono essere presenti nel registry iniziale inviato al modello.
- righe 97–125: **3. Il runtime decide quali tool e skill sono utilizzabili** — Il motore di inferenza non deve implementare la semantica della gerarchia.
- righe 126–179: **4. Estensione API** — Mantenere il normale payload OpenAI-compatible e aggiungere le informazioni specifiche del sistema in un namespace:
- righe 180–257: **5. `allowed_tools` e `allowed_skills`** — `allowed_tools` contiene i tool ordinari utilizzabili nello scope corrente.
- righe 204–257: **Sostituzione di un tentativo fuori scope** — Nelle richieste Responses con grammatica DSML o Qwen nativa, il client può
- righe 258–283: **6. Tool masking** — Durante una call il modello deve poter generare solamente uno dei nomi presenti in:
- righe 284–309: **7. Il path non serve all'inference engine** — Il modello può ricevere informazioni sul path corrente tramite le istruzioni della skill o altri messaggi costruiti dal runtime.
- righe 310–347: **8. Apertura di una skill** — Una skill viene aperta attraverso una normale tool call.
- righe 348–386: **9. Il `call_id` è un riferimento logico** — Non utilizzare il `call_id` stesso come rappresentazione fisica del checkpoint.
- righe 387–418: **10. Posizione esatta del checkpoint** — Il checkpoint associato alla skill deve rappresentare:
- righe 419–456: **11. Entrata nella skill** — Dopo aver salvato su SSD lo stato ricorrente e registrato la frontiera parent, il runtime può aggiungere i nuovi token necessari alla skill:
- righe 457–491: **12. Non serve un'operazione `enter`** — Non è necessario introdurre:
- righe 492–512: **13. Esecuzione interna della skill** — Durante l'esecuzione interna la sequence può continuare normalmente:
- righe 513–535: **14. Chiusura della skill** — La skill termina tramite il proprio tool di uscita e produce un risultato.
- righe 536–591: **15. API di return** — In fase di risalita il runtime invia:
- righe 592–624: **16. Semantica di `return`** — Quando riceve:
- righe 625–650: **17. History prima e dopo il return** — Prima:
- righe 651–698: **18. Prefill alla risalita** — Il risultato della skill deve essere processato nuovamente nel contesto parent.
- righe 699–745: **19. Implementazione della frontiera e checkpoint SSD** — La sessione deve rappresentare logicamente una struttura tipo:
- righe 746–794: **20. Skill annidate** — Il sistema deve supportare skill annidate arbitrariamente.
- righe 795–822: **21. Skill ricorsive** — Non assumere che ogni `skill_id` compaia una sola volta.
- righe 823–875: **22. API finale da supportare** — "agentic": {
- righe 825–844: **Caso normale** — "agentic": {
- righe 845–875: **Return da skill** — "agentic": {
- righe 876–907: **23. Compatibilità** — Il campo:
- righe 908–930: **24. Stato interno da verificare durante restore** — Il restore non riguarda necessariamente solo i tensori KV.
- righe 931–968: **25. Test fondamentale: apertura** — Creare un parent prefix molto lungo.
- righe 969–1007: **26. Test fondamentale: return** — Esempio:
- righe 1008–1073: **27. Test API sintetici, classificazione e masking** — Implementare una suite Python sottile che invii richieste HTTP fittizie alle API esistenti e concateni normali response/tool output/skill return.
- righe 1074–1098: **28. Metriche utili** — Aggiungere o verificare metriche equivalenti a:
- righe 1099–1126: **29. Logging utile** — Apertura:
- righe 1127–1189: **30. Requisito finale** — Il comportamento che vogliamo ottenere è:
- righe 1190–1206: **31. Implementazione e gate di validazione** — Il server usa il payload KV completo della sessione, comprendente full-attention,

## [Validazione checkpoint agentici Qwen3.6 — 2026-08-07](agentic-checkpoint-validation-2026-08-07.md)

`PASS` / `PROMOTE` per i task 10 e 11 sul percorso CUDA singola GPU.

- righe 3–19: **Esito** — `PASS` / `PROMOTE` per i task 10 e 11 sul percorso CUDA singola GPU.
- righe 20–45: **Comandi riproducibili** — make tests/test_agentic_checkpoint ds4-server ds4_test
- righe 46–68: **Gate lungo Q4_K_S target-only** — Il caso usa una frontiera parent da 10.000 token, seguita dalla SkillCall.
- righe 69–88: **Gate MTP** — Il gate MTP usa una frontiera corta mirata, perché il sidecar aggiorna la propria
- righe 89–123: **Robustezza e lifetime** — Il gate model-backed verifica che i seguenti errori non modifichino token o

## [ExMekh Agent](frontend.md)

Da root, avviare il server in un terminale:

- righe 8–42: **Avvio in WSL / Linux** — Da root, avviare il server in un terminale:
- righe 43–59: **Configurazione e stato** — Copiare `agent/.env.example` in `agent/.env` per personalizzare il provider.
- righe 60–87: **Modifica dei messaggi** — Il pulsante con la matita compare accanto a quello di copia quando si passa
- righe 88–107: **Confini dell'integrazione** — ExMekh-Lib possiede i messaggi e il risultato dell'esecuzione dei tool.
- righe 108–159: **Dipendenza ExMekh-Lib** — `agent/pyproject.toml` installa ExMekh-Lib dalla wheel versionata in `agent/wheels/`.
- righe 160–187: **Verifica** — Da `agent/`:

## [Chiamate interattive: edit letterali v3](interactive-calls.md)

Il client conserva i controlli sul workroot, sui permessi, sulle identità dei

- righe 14–26: **Tool e responsabilità** — Il client conserva i controlli sul workroot, sui permessi, sulle identità dei
- righe 27–48: **Configurazione** — {
- righe 49–75: **Due marcatori e corpi letterali** — <exmekh_edit path="notes.txt" id="427" />vecchio testo<exmekh_new_text id="427"/>nuovo testo
- righe 76–96: **Selezione e ID omessi** — La selezione letterale deve partire da un confine di riga fisica, comprendere
- righe 97–119: **Autorizzazione, applicazione e trasporto** — Ogni path richiede uno scambio `file_snapshot`, con call ID, exchange ID
