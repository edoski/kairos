# Roadmap operativa: controllo ottimo con dati mempool

Data iniziale: 25 novembre 2026. Aggiornamento 5 dicembre 2026: il [nuovo modello matematico di Alessio](math_correction.md) è il riferimento corrente. Le fasi 1–6 sono concluse sul pilota del 19 luglio sotto le convenzioni precedenti. La fase 7 allinea i dati e il costo, calibra M, fullness e inclusione, quindi adatta Bellman ai due regimi e verifica cinque blocchi.

Persone: Emanuele, Alessio e Codex come supporto allo sviluppo e alla verifica.

**13 dicembre 2026 · Decisione sul learning rate per il timing.** Manteniamo la **TCN con attività a 18 epoche** come riferimento per l’optimal stopping e lasciamo invariato il [protocollo di conferma indipendente](protocollo_conferma_timing.md). Nel replay storico, a 100 epoche e a parità di aggiornamenti, il costo medio dell’adattivo meno il fisso è **+22.089 wei/gas** con il seme principale 2026 e **−28.543 wei/gas** con il seme 2027; entrambi gli IC al 95% includono zero. Lo scheduler è intervenuto sette volte per seme, ma nel confronto principale la validazione economica ha scelto l’epoca 18 per entrambi i piani. Il risultato non giustifica l’adozione di questo scheduler e non esclude altri piani di training. Nessuna modifica al controllo completo. [Report AdamW e tabelle](adamw_tcn.md).

**13 dicembre 2026 · Dal rialzo deciso al rialzo eseguibile.** [Report](report_rialzi_eseguibili.md) · [Tabella per percorso](../../outputs/control_exp/execution_audit/admission.csv) · [Conti per scenario](../../outputs/control_exp/execution_audit/scenarios.csv) · [Manifest](../../outputs/control_exp/execution_audit/manifest.json)

- **Verificato.** I 15 rialzi distinti del menu superano il solo requisito sulla tip di Geth v1.15.11 al 10%. I 19 rialzi comparabili su 18 nonce di terzi supererebbero entrambi i requisiti di prezzo con il predecessore residente. Un hash ha riscontro canonico al figlio. Copertura delle offerte richieste zero.
- **Simulato.** Bellman MLP 64×4 risparmia 0,017104 gwei/gas per incluso rispetto alla miscela nell’istantaneo. Con un blocco di ritardo la 10→100 risparmia 0,000471 rispetto a Bellman con identiche masse di inclusione in ogni slot. Il quinto blocco spiega l’inversione. Le soglie 11,44% e 48,35% sono sensibilità.
- **Non identificabile oggi.** Mancano percorso, fee cap firmati, esito di ingresso e disponibilità presso il costruttore. Lo slot 2 è escluso per costruzione dalla regola temporale stretta del feed. Prossimo passo proposto, previa disponibilità di una fonte, il [conteggio mirato](pilot_rialzi_eseguibili.md) sulle 62 celle. Nessuna raccolta avviata. Rete Bellman-informed dopo i benchmark. Timing separato, solo inventario verificato.

**12 dicembre 2026 · Validazione delle versioni e del supporto.** Completato il replay con azioni MLP 64×4 congelate. Aggiungere i giorni 7–19 al fit del 6 luglio lascia a zero la massa coperta dei rialzi prescritti per Bellman e rampe. Il singolo rialzo comparabile con hash verificato nel blocco successivo riguarda offerte diverse. Il vantaggio sulla miscela resta condizionato all’esecuzione. Un ritardo di un blocco su oltre l’11,44% delle origini porta il confronto fuori tolleranza. Il prossimo dato richiesto è un estratto storico mirato dei tentativi di sostituzione con esito del nodo e vincitore canonico. [Tre risposte e risultati](report_validazione_versioni.md) · [Piano e soglia del pilot](protocollo_validazione_versioni.md) · [Manifest](../../outputs/control_exp/version_validation/manifest.json)

**12 dicembre 2026 · Scelta del predittore per il controllo completo.** Mantenere la MLP sequenziale 64×4 come riferimento interno. Su 13.141 origini del 20–21 luglio, a 4σ la TCN con attività e la MLP producono lo stesso percorso di cinque offerte in ogni episodio. Entrambe pagano 0,137172 gwei/gas per incluso al 98,903% di affidabilità simulata. L’effetto dei rialzi sullo stesso nonce resta la principale lacuna per una decisione operativa. [Report e frontiera](report_controllo_candidati.md) · [Protocollo registrato](protocollo_controllo_candidati.md) · [Microdati](../../outputs/control_exp/full_control/test/origins.parquet)

**12 dicembre 2026 · Benchmark Laurent–Brotcorne–Fortz chiuso sul replay di luglio.** Il confronto sulle 13.141 origini usa il Bellman completo e due versioni post-EIP-1559 di Laurent, strutturale e calibrata sui prezzi firmati. Nel valutatore primario Bellman AR paga 0,13567 gwei/gas con il 98,90% di inclusione. Laurent calibrato al 95% paga 0,11994 con il 97,69%; al 99% paga 0,21551 con il 97,99%. La validation non raggiunge l’affidabilità AR con i quattro α. Nei tre scenari in cui è possibile fissare una miscela in validation, il delta di pagamento AR meno Laurent sul replay passa da −0,04883 a +0,01951 gwei/gas, con affidabilità AR sempre lievemente inferiore. Il prezzo minore a pari affidabilità resta indimostrato. Priorità per una conferma: osservare gli effetti dei rialzi sullo stesso nonce e concordare con Alessio un margine di affidabilità. [Report e frontiera](report_benchmark_laurent.md) · [Audit del paper](audit_riproducibilita_laurent_2022.md) · [Handoff](handoff_2026_12_09_timing_e_inclusione.md)

**11 dicembre 2026 · Validazione economica e attribuzione del contributo di Bellman completate sullo storico.** Su 13.141 origini il valutatore prospettico stima 98,903% di inclusione per Bellman AR contro 87,473% per KAIROS rolling + P50. L’AR paga 0,135666 contro 0,280206 gwei/gas per origine. Il sequenziale 32×4 ripete una sola scala su tutte le origini. Una seconda scala prefissata, scelta in validation fra tutte le 65.780 ammesse, paga 0,128698 con identica distribuzione simulata di prima inclusione dell’AR. La parità dipende dalle fasce di prezzo del valutatore. Fra 280 hash che partono dalla stessa tip di Bellman, 26 superano il primo blocco e nessuno esegue il primo rialzo prescritto. Il vantaggio economico reale resta non identificato. [Report di validazione](report_validazione_contributo_bellman.md) · [Registro dei controlli](verifica_validazione_e2e.md) · [Passaggio di consegne](handoff_2026_12_09_timing_e_inclusione.md)

**11 dicembre 2026 · Completato il confronto end-to-end esplorativo.** Abbiamo riattivato submit e priority persistente secondo Alessio e confrontato Student-t, MLP a 64 prototipi con griglia 32×4, KAIROS rolling esteso con la P50 dei comparabili e Laurent–Brotcorne–Fortz adattato. Sulle 13.141 origini comuni del 20–21 luglio, nel valutatore primario Bellman AR paga 0,13738 gwei/gas e raggiunge 96,02% d’inclusione, KAIROS 0,26930 e 81,34%. Con una difficoltà persistente per transazione il delta obiettivo AR meno KAIROS passa da −0,80427 a +0,04135 gwei/gas. Laurent ai quattro α raggiunge 77,57–82,31% nel valutatore comune. La validation non consente il confronto con Bellman a pari affidabilità. I due Bellman hanno percorsi di offerte identici su 13.139 origini. Il terminale pending è già definito dalla §4. Il punto aperto è la validazione di submit e sostituzioni su dati osservati. Il piano indipendente timing resta riservato. [Report e criteri completati](report_end_to_end_bellman_kairos_laurent.md) · [Audit del paper Laurent](audit_laurent_brotcorne_fortz.md) · [Handoff](handoff_2026_12_09_timing_e_inclusione.md)

**10 dicembre 2026 · Chiusura della serie esplorativa sul timing.** La TCN temporale con 64 prototipi, 20 lag, loss originale e griglia 32×4, nominata sui soli fold purgati del training, paga **175,901565 Mwei/gas** sulle 321.066 origini storiche. KAIROS rolling paga **175,830759**. Il delta di **+70.806 wei/gas** ha IC 95% giornaliero [+3.504, +139.223] e in blocchi di tre giorni [−15.111, +163.233]. La TCN coglie 2.412 primi minimi in più di KAIROS. La GRU migliora CRPS e dipendenza nei due fold senza ottenere il minor costo. L’unico confronto confermativo programmato per questa serie usa i cinque candidati congelati nel periodo **1° gennaio–14 febbraio 2027 UTC**. [Report conclusivo](report_encoder_temporale_bellman.md) · [Tabella di tutte le famiglie](famiglie_timing_bellman.md) · [Conferma con controllo della molteplicità](conferma_encoder_temporale_2027.md) · [Handoff](handoff_2026_12_09_timing_e_inclusione.md)

**10 dicembre 2026 · Concluso il confronto FVI/LSMC sulla continuazione.** Fra 18 candidati eleggibili e due controlli, la validation ha selezionato `mlp_fvi_ratio_enriched`. Sullo storico comune di 321.066 origini costa **175,932002 Mwei/gas**, contro **175,830759** di KAIROS rolling. L’eccesso di **101.243 wei/gas** ha IC 95% giornaliero [+29.575, +174.884] e in blocchi di tre giorni [+18.177, +197.497]. La rete trova 2.533 primi minimi in più di KAIROS. Il refit riproduce esattamente tutti i 601.620 valori di continuazione in validation. I tre candidati Bellman precedenti mantengono i propri freeze. La prossima verifica indipendente è il confronto simultaneo sul Corpus finalizzato dal 1° gennaio al 14 febbraio 2027. [Report e ablation](report_regressione_continuazione.md) · [Verifiche a legge nota](verifica_numerica_continuazione.md) · [Handoff](handoff_2026_12_09_timing_e_inclusione.md)

**Incremento precedente del 10 dicembre 2026.** Lo studio del kernel sequenziale ha congelato `q64x4` dopo 32 confronti di validation. Sul replay storico KAIROS rolling conserva il costo minore. L’IC del delta fra il nuovo modello e KAIROS comprende zero. I due Bellman hanno manifesti separati. [Report del raffinamento](raffinamento_bellman_sequenziale.md) · [Handoff corrente](handoff_2026_12_09_timing_e_inclusione.md)

**Aggiornamento del 10 dicembre 2026.** La sezione 8 e il [rapporto sul Bellman distribuzionale](report_bellman_distribuzionale_kairos.md) raccolgono le ablation della risoluzione, della capacità e della loss, il controllo Monte Carlo e il nuovo confronto con le quattro teste KAIROS. Il [protocollo del 2027](protocollo_bellman_distribuzionale_2027.md) fissa la prossima misura indipendente.

**Precedenti del meeting del 9 dicembre 2026.** Il confronto Ethereum sulla sola decisione di invio e l’analisi delle feature di inclusione sono conclusi. Il [passaggio di consegne con prompt](handoff_2026_12_09_timing_e_inclusione.md) indica i notebook eseguiti e le tabelle da cui riprodurre le conclusioni. La prova con traiettorie ML di fullness è conclusa. KAIROS conserva il vantaggio economico nel test storico. La rete a 32 prototipi individua 1.510 minimi in più in validation e 2.883 in più nell’audit retrospettivo del test. Il [report per il team](report_fullness_ml_kairos.md) distingue i due risultati. La fase 7.6.7 sul controllo resta sospesa.

## 1. Obiettivo e modo d'uso

Costruire un algoritmo che decida quando inviare una transazione Ethereum e quale priority fee offrire, tenendo conto della probabilità d'inclusione e di una scadenza di cinque blocchi. Confrontarlo infine con KAIROS rolling, usando gli stessi episodi e la stessa definizione di costo.

La domanda finale è semplice: **il nostro controllo permette di spendere meno di KAIROS nelle condizioni valutate?** Il risultato può essere positivo, nullo o negativo: non modifichiamo il confronto per ottenere il risultato desiderato.

Questo è un documento di lavoro aggiornabile. Per ogni fase contiene azioni, risultato atteso e condizione per proseguire. Le caselle indicano attività da svolgere, non risultati già ottenuti.

**Regola pratica:** lavorare su un solo incremento alla volta. Prima ottenere una piccola pipeline completa; poi migliorarla. Non serve completare ogni approfondimento statistico prima di provare il primo controllo.

### Percorso in breve

| Traguardo | Fasi | Cosa dobbiamo poter mostrare |
| --- | --- | --- |
| A. Specifica e dati pilota | 0–2 | Sappiamo che cosa simuliamo e quali dati possiamo usare a ogni decisione |
| B. Dataset e inclusione | 3–4 | Una curva d'inclusione verificata su transazioni osservate |
| C. Primo controllo completo | 5–6 | Una politica che aspetta o offre una fee, con esiti e costi registrati |
| D. Controllo a cinque blocchi e consolidamento | 7–8 | Penalità per gas, confronto dei modelli di fullness e inclusione, kernel congiunto e Bellman a due regimi |
| E. Confronto economico | 9–11 | Una tabella comune fra nostro controllo e KAIROS rolling |

## 2. Punto di partenza: cosa esiste e cosa manca

Gli undici step statistici sono già stati eseguiti. Costituiscono evidenza da riutilizzare; alcuni risultati richiedono approfondimenti, ma non si riparte da zero.

| Materiale esistente | Come lo riutilizziamo |
| --- | --- |
| [Indice degli step 1–11](../../experiments/math_exp/stats_analysis/README.md) | Dati, ordine delle dipendenze e limiti delle analisi |
| [Modello corretto di Alessio](math_correction.md) | Specifica corrente: optimal stopping, optimal control, kernel congiunto ed esistenza della politica ottima |
| [Modello precedente](ethereum_eip1559_control_model_and_statistical_checklist.md) | Riferimento storico per i notebook delle fasi 1–6 |
| [Documento precedente](ethereum_eip1559_optimal_stopping_summary.md) | Contesto del problema di stopping e checklist originaria |
| [Modelli di transizione](../../experiments/math_exp/stats_analysis/step10/transition_models.py) | Generatori esistenti; il cutoff di X in [0,2] è già presente |
| [Solver attuale](../../experiments/math_exp/stats_analysis/step11/stopping.py) | Base numerica per Bellman; assume inclusione e usa regole d'offerta prefissate |
| [Valutazione KAIROS](../../src/kairos/evaluation.py) | Riproduzione della politica rolling e metriche esistenti |
| [Glossario](../CONTEXT.md) e [riferimento KAIROS](../KAIROS.md) | Significato esatto di origine, orizzonte, azione e rolling |

La risposta di Ivan, riportata nella conversazione, indica Mempool Dumpster di Flashbots come fonte pubblica per Ethereum. La copertura delle altre blockchain non è parte di questa prima implementazione. Il 25 novembre è stato verificato il CSV del 19 luglio 2026: [findings del pilota](flashbots_pilot_findings.md). Questo audit non ricostruisce la mempool né valida un modello d'inclusione.

**Cosa aggiungiamo:** acquisizione mempool, allineamento temporale, dataset transazione-decisione, modello d'inclusione, simulatore congiunto, nuovo controllo e confronto economico comune.

## 3. Come coordinarci e usare Codex

| Persona | Responsabilità pratica |
| --- | --- |
| Emanuele | Sceglie il prossimo incremento, esegue o segue gli esperimenti, legge i risultati e aggiorna questo documento |
| Alessio | Discute le ipotesi scientifiche, lo stato, la penalità, le azioni e l'interpretazione dei risultati |
| Codex | Legge il codice rilevante, propone modifiche piccole, implementa quelle richieste, verifica e produce risultati riproducibili |

Codex può prendere decisioni tecniche ordinarie e reversibili. Le ipotesi che cambiano il significato del modello devono essere evidenziate, motivate e registrate, non nascoste nell'implementazione. Una domanda per Alessio non blocca attività indipendenti, come l'audit dei file.

### Un ciclo di lavoro

1. Scegliere una casella o un piccolo gruppo di caselle della fase attiva.
2. Definire la domanda e cosa conterà come risultato verificato.
3. Chiedere a Codex un cambiamento circoscritto.
4. Eseguire prima un caso piccolo; estendere solo se funziona.
5. Leggere insieme numeri, limiti ed eventuali errori.
6. Registrare cosa è cambiato, cosa abbiamo imparato e il prossimo passo.
7. Eseguire commit e push solo su richiesta esplicita di Emanuele.

Non affidare a Codex l'intera roadmap in una sola richiesta. Non cambiare contemporaneamente preprocessing, numero di lag, distribuzione e politica: sarebbe difficile capire l'origine del miglioramento.

### Prompt riutilizzabile per iniziare una sessione

```text
Leggi docs/math_dev/roadmap_controllo_ottimo_mempool.md e le istruzioni applicabili.
Stiamo lavorando alla fase [numero], attività [casella o obiettivo].
Controlla lo stato Git e i file pertinenti senza sovrascrivere lavoro esistente.
Obiettivo di questa sessione: [un risultato concreto].
Implementa soltanto questo incremento, con verifiche proporzionate.
Non modificare le ipotesi scientifiche in silenzio e non usare dati futuri.
Esegui prima un campione piccolo; per il download usa il limite concordato.
Alla fine indica file modificati, comandi eseguiti, risultati reali, limiti e
aggiorna il registro di avanzamento. Non fare commit o push automaticamente.
```

## Fase 0 — Definire esattamente il modello e il confronto

**Obiettivo:** sapere quale problema stiamo implementando, prima di costruire il solver.

- [x] Confermare Ethereum, K=5 e deadline fissata al blocco h+5 dopo il parent h. Controllo sequenziale: si rivaluta l'azione corrente, senza riaprire cinque blocchi dopo un fallimento.
- [x] Limitare il pilota e la prima stima di q alle transazioni EIP-1559 di tipo 2. Il formato permette di impostare separatamente il tetto della priority fee e quello della fee totale. Scelta confermata da Emanuele il 28/11/2026.
- [x] Usare come riferimento un trasferimento semplice di ETH di tipo 2 con 21.000 gas consumati (`L = 21.000`). Per la prima stima di q, selezionare dal pilota le osservazioni con 21.000 gas dichiarati.
- [x] Usare costi e M per unità di gas (wei/gas o gwei/gas coerenti). Moltiplicare per L soltanto per eventuali riepiloghi di costo del trasferimento. Confermato il 03/12.
- [x] Stato di mercato Z = (B, X), con base fee e fullness X = 2 × gas utilizzato / gas limit in [0,2]; regime, priority corrente nel regime attivo e tempo residuo completano il problema decisionale.
- [x] Applicare M a ogni mancata inclusione entro h+5, sia mai inviata sia pending, come nel nuovo documento.
- [x] Calibrare M per gas utilizzando il riferimento media più quattro deviazioni standard e verificare la sensibilità sul pilota. Valore 4,5809021406 gwei/gas; verifica economica a cinque blocchi nella fase 7.5.
- [x] Trascurare maxFeePerGas nel nuovo modello (cap non vincolante per la transazione simulata); conservare i cap dei dati storici. Il cap automatico/stretto delle fasi 4–6 resta evidenza storica.
- [x] Ammettere probabilità positiva ma trascurabile con priority zero nel regime attivo, senza imporre uno zero esatto. Nel regime inattivo nessuna inclusione finché non si invia.
- [x] Assumere e dichiarare se la nostra singola transazione ha impatto trascurabile sul mercato simulato. Confermato da Alessio nello scambio del 25/11/2026 riportato da Emanuele.
- [ ] Identificare la configurazione KAIROS rolling da riprodurre, senza sceglierla in funzione dei nostri risultati testing.

**Decisione importante con Alessio: cosa succede alla nostra transazione dopo un fallimento?**

Il documento matematico consente nuove offerte dopo un mancato ingresso. Una transazione pubblica Ethereum può però restare pending, e sostituirla non equivale a ritirarla liberamente e gratuitamente.

- [x] Scegliere se la prima implementazione rappresenta offerte astratte valide per un blocco, esplicitando questa ipotesi. Scelta concordata nello scambio riportato il 26/11/2026: offerta persistente, mantenibile o aggiornabile verso l'alto; non offerte che decadono dopo un blocco.
- [ ] Adattare il solver ai regimi espliciti C (inattivo) e U (attivo), con mantenimento o aumento della priority nel secondo; vincoli di sostituzione dei client fuori dal modello ridotto.
- [x] Definire il costo di eventuali cancellazioni effettive; non aggiungere costi a tentativi semplicemente non inclusi, ma non confonderli con cancellazioni on-chain. Primo modello concordato: nessuna azione di cancellazione, nessuna fee aggiuntiva per un aggiornamento non incluso. Il nuovo documento stabilisce M anche per il pending; la scadenza simulata non costituisce una cancellazione on-chain.

**Accordo storico del 26/11/2026 (pilota precedente):** ultima priority offerta nello stato, inizialmente zero; prima dell'invio si può attendere oppure offrire una priority positiva. Dopo l'invio si può mantenere la priority oppure scegliere una nuova offerta maggiore o uguale alla precedente. L'uguaglianza significa mantenimento, non una nuova trasmissione obbligatoria. Nel primo simulatore la nuova offerta sostituisce immediatamente la precedente; si ignora la competizione fra vecchie versioni. È un'approssimazione concordata, non una garanzia di propagazione nella rete. Zero può identificare «non ancora inviata» solo riservandolo a questo significato; se si ammetteranno offerte a tip zero, occorrerà distinguere lo stato pending esplicitamente. Il vincolo riguarda il tip cap offerto, non una garanzia di monotonia del tip effettivamente pagato quando il fee cap vincola. Le convenzioni del pilota sono superate per il nuovo lavoro dalle scelte del 03/12 e dalla specifica corretta.

**Output:** tabella delle scelte nella sezione 7, con motivazioni. **Per proseguire:** specifica sufficiente per costruire i dati; eventuali scelte ancora aperte sul controllo non impediscono l'audit mempool.

## Fase 1 — Acquisizione pilota e verifica della fonte

**Obiettivo:** capire che cosa contengono realmente i file Flashbots, senza scaricare mesi di dati.

- [x] Elencare i file e leggere lo schema del 19 luglio 2026, già compreso nei blocchi disponibili: 18 colonne CSV verificate.
- [x] Concordare il limite iniziale di 150 MiB di corpi HTTP e 1 GiB locale; misurare byte e memoria effettivi.
- [x] Scaricare una giornata, solo il 19 luglio. Altre date e giorni di ricostruzione iniziale restano da concordare nella fase 2; nessuna estensione automatica.
- [x] Conservare origine, date, dimensioni, checksum e schema; ZIP e risultati sotto `outputs/`, esclusi da Git.
- [x] Leggere prima i metadati, poi 1.000 righe e infine tutta la giornata a chunk di 50.000 righe, senza estrarre lo ZIP.
- [x] Controllare timestamp, hash, chain, tipo, sender, nonce, gas, fee cap, tip cap, fonti e inclusioni. `sources` è vuoto in tutte le righe: limite misurato, non ricostruito artificialmente.
- [x] Misurare nulli, duplicati, distribuzione oraria e minuti senza osservazioni; rilevate 202 inclusioni oltre mezzanotte, con un caso confermato via RPC.
- [x] Verificare le codifiche reali: 18.020 righe con altezza/timestamp zero restano esiti irrisolti; conservati 53.541 ritardi negativi con formula coerente.
- [x] Riconciliare 100 inclusioni del campione con gli aggregati locali e sei con transazione/ricevuta/blocco RPC; hash canonici attuali coerenti. Questo non esclude riorganizzazioni storiche.

**Esito del pilota (25/11/2026):** 886.253 hash unici, nessun duplicato o errore di parsing intero rilevato, 731.847 transazioni tipo 2 utilizzabili per il campione descrittivo. I 14.074 casi non elencati nella tabella dei tipi del summary sono tipo 4 e restano fuori dal campione tipo 2. Notebook eseguito e [findings](flashbots_pilot_findings.md) aggiornati. La fase 1 è completata per questo giorno e questi controlli; copertura dell'intera rete, espulsioni, tempi per fonte ed esiti definitivi delle righe zero non sono dimostrati.

**Output:** rapporto del pilota e campione pulito. **Per proseguire:** sappiamo quali campi sono affidabili e quali richiedono fonti aggiuntive. In caso contrario si corregge l'acquisizione prima di stimare q.

**Prompt utile:** «Implementa solo l'audit di un giorno mempool: schema, copertura, duplicati, nulli e riconciliazione di un campione. Non stimare ancora modelli e non scaricare altri periodi automaticamente».

## Fase 2 — Tempo osservabile e ricostruzione della mempool

**Obiettivo:** ricostruire che cosa potevamo sapere a ogni decisione.

- [x] Definire un cutoff temporale per ogni origine dopo il parent chiuso. Distinguere timestamp del blocco, ricezione del blocco e prima osservazione della transazione.
- [x] Documentare la convenzione di latenza se mancano i tempi di ricezione dei blocchi; verificare almeno una variante prudente.
- [x] Allineare secondi e millisecondi, UTC e identificatori di blocco.
- [x] Analizzare i casi con inclusionDelayMs negativo: possono dipendere dalla convenzione del timestamp del blocco, non essere errori. Mettere a parte i casi non allineabili con affidabilità.
- [x] Inserire una transazione nello stato soltanto dopo la sua osservazione; non ricostruire gli arrivi dalla sua inclusione futura.
- [x] Rimuoverla quando l'inclusione è diventata osservabile; usare sender e nonce per gestire alternative/sostituzioni senza contarle tutte come domanda indipendente eseguibile.
- [x] Distinguere transazioni eseguibili e vincolate da nonce precedenti. Dove non è verificabile, conservare un indicatore d'incertezza o limitare esplicitamente il campione.
- [x] Definire una regola per transazioni vecchie senza esito e un periodo iniziale di ricostruzione. Provare più durate ragionevoli se la fonte non registra le espulsioni.
- [x] Non chiamare questa ricostruzione «mempool completa della rete»: è la parte osservabile attraverso la fonte.
- [x] Verificare che modificare dati futuri non cambi lo stato già costruito per un'origine passata.

**Esito del pilota (25/11/2026):** [notebook eseguito](../../experiments/math_exp/control_exp/phase2_mempool_reconstruction.ipynb) e [findings](mempool_reconstruction_findings.md). Replay su 886.253 righe, 7.168 origini comuni e tre varianti: latenza 1s/4s, TTL 120/30 minuti; warmup confrontato a 30/120 minuti. Sono convenzioni operative da discutere con Alessio, non tempi misurati o nuove ipotesi definitive del controllo. L'ultimo parent è escluso perché il cutoff uscirebbe dal giorno osservato. Nessun nuovo download.

Le dieci caselle indicano codice e controlli completati **per la parte osservata del pilota**, non conoscenza della mempool completa. Tutti i gruppi mantengono incertezza d'eseguibilità; il nonce incluso osservato fornisce solo un limite inferiore. Il warmup non recupera gli arrivi anteriori a mezzanotte; TTL non prova espulsione. Nessun esito non allineabile rilevato nel giorno, ma il codice lo mette da parte senza cancellare l'arrivo. Confermare le convenzioni prima di congelare i dataset della fase 3.

**Output:** ricostruzione cronologica e audit di sei origini per variante, riepilogo per ogni parent e test d'invarianza rispetto a cambiamenti degli eventi futuri. **Per proseguire:** ogni variabile ha una disponibilità temporale spiegabile e le ambiguità sono quantificate.

## Fase 3 — Dataset di mercato e dataset d'inclusione

**Obiettivo:** separare le informazioni che descrivono il mercato dalle osservazioni che insegnano quando una transazione entra.

### A. Stato di mercato: una riga per origine

- [x] Conservare la sequenza delle origini osservabili, compreso il parent vuoto. Il cutoff dell'ultimo parent del giorno richiederebbe arrivi del giorno successivo: una origine esclusa al bordo.
- [x] Salvare percentili nulli nel parent vuoto e conservare gli zeri misurati. Nessun riempimento.
- [x] Riutilizzare utilizzo X, base fee del prossimo blocco ricostruita esattamente, fee e dispersione dei blocchi chiusi.
- [x] Aggiungere quantili del tip pagabile degli hash tipo 2 ammissibili, conteggi, somma del gas richiesto massimo per gruppo sender/nonce, arrivi recenti, anzianità e quota non ammissibile.
- [x] Distinguere quantili per hash da quantili ponderati per gas dichiarato. I percentili del parent sono invece ponderati per gas consumato nel blocco chiuso.

### B. Inclusione: una riga per transazione e decisione

- [x] Associare lo stato osservabile tramite `parent_height`, mantenendo offerta, fee cap, gas richiesto, età e stato parziale del nonce. L'eseguibilità di ogni candidato resta incerta.
- [x] Calcolare il tip pagabile come min(tip cap, fee cap − base fee) quando il cap è sufficiente. Conservare i tip pari a zero e indicare tip nullo quando il cap è insufficiente.
- [x] Etichettare l'ingresso sempre in h+1. Distinguere inclusione, mancato ingresso con evidenza e caso irrisolto. Indicare quando la fonte riporta un altro hash dello stesso sender/nonce nel target. Questo attesta il consumo del nonce da un'altra versione sotto le evidenze del pilota.
- [x] Conservare tutte le osservazioni tipo 2 al cutoff, con inclusi, esclusi e irrisolti. Peso 1 per ogni riga.
- [x] Contare il revert come inclusione anche quando la ricevuta ha status 0. Verificato con un test sintetico. Nel dataset reale è stata associata una ricevuta disponibile, con status 1.
- [x] Definire le regole di separazione. Ruoli cronologici contigui, esclusione dei gruppi sender/nonce che attraversano i ruoli, disponibilità dell'esito entro il ruolo assegnato e conteggio delle origini prive di target. Il giorno del pilota è interamente di sviluppo. Per K=5 andrà verificato l'intero orizzonte.
- [x] Confrontare le inclusioni riportate da Flashbots con il totale del Corpus. Registrare separatamente quelle ancora nello stato osservato al cutoff.
- [x] Verificare le etichette su blocchi scelti prima di guardare gli esiti. Documentare supporto per gas dichiarato, offerta e condizioni di mercato prima di stimare q.

**Output pilota:** [notebook eseguito e dizionario](../../experiments/math_exp/control_exp/phase3_market_inclusion.ipynb). Sotto `outputs/control_exp/mempool_pilot/2026-07-19/phase3_pilot/` si trovano `market.jsonl.gz`, `inclusion.jsonl.gz` e `report.json`. Baseline provvisoria: latenza 1 s, TTL e warmup 120 minuti. Le convenzioni di costruzione sopra sono state confermate da Emanuele. Nessun conflitto con ADR 0009.

**Verifica indipendente conclusa:** il manifesto `phase3_label_sample.json` fissa 132 target del 19 luglio, uno per finestra di dieci minuti UTC dopo il warmup, scelti con seme 20260719 usando soltanto gli orari delle origini. Il controllo iniziale sui 12 target ha dato 96 inclusioni e 1.659 assenze. Il controllo sui 132 ha dato 1.797 inclusioni e 20.835 assenze, comprese 20.671 righe precedentemente irrisolte. Nessuna etichetta già nota è cambiata. I 131 blocchi con transazioni sono stati verificati su RPC Flashbots e riconciliati con il Corpus. Per il blocco vuoto il Corpus certifica la lista vuota. Tutti i 15.340 hash riportati da Flashbots nei blocchi selezionati compaiono nelle liste complete, che contano 29.549 transazioni on-chain.

Dalla radice del repository, con accesso a un RPC HTTPS:

```sh
PYTHONPATH=src .venv/bin/python -m experiments.math_exp.control_exp.phase3_verify_labels
PYTHONPATH=src .venv/bin/python -m experiments.math_exp.control_exp.phase3_verify_labels --full
```

Il primo comando verifica i 12 target. Il secondo si abilita dopo il loro riscontro positivo. L'endpoint predefinito è Flashbots. Per usarne un altro impostare `KAIROS_RPC_URL` in locale. L'opzione `--cache-only` permette di ripetere il confronto offline e segnala copertura incompleta con codice di uscita 1. Il rapporto definitivo è `phase3_labels_full.json`. Le righe in `phase3_labels_full_rows.jsonl.gz` si collegano al dataset esistente tramite `parent_height` e `tx_hash`. I rapporti con suffisso `_partial` documentano tentativi precedenti con copertura incompleta. Gli esiti fuori campione conservano il livello di evidenza del pilota.

**Ingresso in fase 4.** Il pilota contiene entrambi gli esiti ammissibili in 91 target. Tra le osservazioni con 21.000 gas dichiarati e cap sufficiente ci sono 442 inclusioni e 903 assenze verificate. Il gas dichiarato è disponibile al cutoff e serve come approssimazione per selezionare transazioni confrontabili con il trasferimento di riferimento. Il pilota è un giorno di sviluppo. Servono altri periodi per valutare q fuori campione.

## Fase 4 — Prima curva d'inclusione

**Obiettivo:** stimare la probabilità di ingresso nel prossimo blocco per transazioni confrontabili con la nostra.

**Tetto della fee totale per il pilota.** All'origine, calcolare `maxFeePerGas = 2 * next_base_fee_wei + p_max`, dove `p_max` è la priority fee più alta della griglia sperimentale, scelta sulle offerte coperte dal training. Il fattore 2 lascia margine ai quattro possibili aumenti della base fee dopo il primo blocco. Se l'utente specifica un budget per la commissione, il tetto è il budget in wei diviso per 21.000, arrotondato per difetto. Usare lo stesso tetto per tutto l'orizzonte. In ogni blocco, assegnare probabilità zero se la base fee supera il tetto. Altrimenti passare alla curva la mancia pagabile, pari al minimo tra la priority offerta e il margine lasciato dalla base fee.

- [x] Fissare il trasferimento semplice di ETH di tipo 2 da 21.000 gas come riferimento.
- [x] Collegare le etichette verificate alle osservazioni di fase 3 tramite `parent_height` e `tx_hash`, poi aggiungere lo stato di mercato tramite `parent_height`. Usare il sottoinsieme con 21.000 gas dichiarati e fee cap sufficiente.
- [x] Stimare una logistica con mancia pagabile e utilizzo del parent chiuso (`parent_x`), imponendo una risposta non decrescente nella mancia a parità di utilizzo.
- [x] Provare la curva con il tetto automatico e con un budget più stretto, riportando mancia offerta, mancia pagabile e probabilità stimata per le offerte coperte.
- [x] Verificare le probabilità in [0,1] e la monotonia sulla griglia di offerte ammissibili.
- [x] Dividere il pilota cronologicamente tra training e verifica interna. Rimuovere i gruppi sender/nonce che attraversano il confine e verificare che le etichette di training siano già disponibili.
- [x] Produrre la curva di calibrazione e il Brier score della verifica interna.
- [x] Mappare la copertura per fasce di mancia e utilizzo entro la classe dei 21.000 gas dichiarati. Limitare l'uso della curva alle combinazioni coperte dal training.

**Esito del pilota (29/11/2026).** Il [notebook di fase 4](../../experiments/math_exp/control_exp/phase4_inclusion_curve.ipynb) usa 759 osservazioni per il fit e 574 per la verifica interna. Nelle 487 righe coperte, il Brier è 0,15883, contro 0,18853 per una probabilità costante e 0,16050 per una logistica con il solo utilizzo del parent. Il contributo incrementale della mancia è contenuto. Nelle stesse righe la probabilità media stimata è 27,5% e la frequenza osservata è 22,0%. La curva è utilizzabile per il prototipo della fase 5 entro la copertura misurata sul pilota.

**Verifiche ancora aperte**

- [ ] Riservare giorni distinti per la valutazione fuori periodo e misurare l'incertezza tenendo conto delle osservazioni ripetute e della dipendenza temporale.
- [ ] Discutere con Alessio la comparabilità fra candidati già osservati pending e una transazione al primo invio. Esplicitare le ipotesi necessarie per usare la curva su offerte ipotetiche e valutare età e indicatori parziali di eseguibilità negli esperimenti successivi.

## Fase 5 — Primo simulatore congiunto

**Obiettivo:** generare insieme il prossimo stato di mercato e l'esito dell'offerta.

**Incremento eseguito:** simulare un solo passo da un parent chiuso `h` per poche origini e offerte coperte dal training della fase 4, quindi verificare percorsi fino a cinque blocchi.

1. Riutilizzare il [kernel empirico dello step 10](../../experiments/math_exp/stats_analysis/step10/transition_models.py) per generare insieme l'utilizzo e la priority fee del blocco `h+1`. La base fee di `h+1` è già nota dal parent. La base fee di `h+2` si aggiorna con il gas del blocco simulato e l'aritmetica EIP-1559.
2. Usare gli stessi scenari di mercato per due versioni. Nel riferimento indipendente, ogni scenario ha probabilità d'inclusione `q` della fase 4. Nella versione congiunta, la probabilità varia con l'utilizzo simulato di `h+1`, con una relazione da verificare sul training, e la media sugli scenari resta pari alla stessa `q`.
3. Per ciascuna origine e offerta, verificare la `q` marginale e confrontare la distribuzione del prossimo stato dopo un mancato ingresso. Controllare il cap fisso, il caso di base fee superiore al cap e la copertura della curva negli stati simulati. Estendere a cinque blocchi dopo questi controlli.

- [x] Riprendere il campionamento empirico dello step 10. Estrarre insieme utilizzo e P50 del prossimo blocco e aggiornare la base fee con l'aritmetica EIP-1559 esatta.
- [x] Definire uno stato di mercato compatto con altezza, utilizzo, P50 del parent chiuso, base fee già nota del figlio e gas limit. La `q` della fase 4 usa solo mancia pagabile e utilizzo del parent.
- [x] Collegare l'inclusione all'utilizzo simulato del figlio e conservare la probabilità marginale `q`. Mantenere la variante indipendente come riferimento esplicito sugli stessi scenari di mercato.
- [x] Confrontare l'utilizzo medio del prossimo blocco dopo un mancato ingresso. Estendere il controllo alla distribuzione e ad altri giorni prima di consolidare il kernel.
- [x] Verificare sul pilota supporto di `X` in `[0, 2]`, fee non negative, masse ai bordi e percorsi fino a cinque blocchi.
- [x] Dichiarare le ipotesi del pilota. Gas limit fisso a quello dell'origine e impatto trascurabile della singola transazione sul mercato.
- [ ] Generare anche l'evoluzione degli indicatori mempool se saranno aggiunti a `q` o allo stato simulato.

**Output:** generatore di coppie «prossimo stato, inclusione» dato stato e offerta. **Per proseguire:** percorsi validi e dipendenza coerente con le evidenze disponibili.

**Esito sul pilota:** il [notebook di fase 5](../../experiments/math_exp/control_exp/phase5_joint_transition.ipynb) conserva `q` e verifica 1.057 passi simulati su 300 percorsi. Sulle 487 osservazioni coperte della verifica cronologica, il Brier è 0,15980 per il congiunto e 0,15883 per l'indipendente. La dipendenza stimata è debole. Le due varianti passano alla fase 6 per verificare se producono decisioni diverse. La verifica su più giorni resta aperta.

## Fase 6 — Primo controllo completo su scala piccola

**Obiettivo:** chiudere il primo ciclo dati → inclusione → simulazione → decisione → costo.

Con le convenzioni storiche (costo totale, cap esplicito e fullness in [0,2]), il pilota confronta Bellman con l'enumerazione delle azioni in un caso a uno e due blocchi con poche offerte. Dopo un mancato ingresso, l'offerta resta attiva e può entrare al blocco successivo anche se viene mantenuta. `M` è un parametro espresso nella stessa unità del costo totale.

- [x] Estendere Bellman alle azioni della fase 0, usando poche offerte e pochi stati.
- [x] Usare un valore terminale pari a `M` e un costo immediato nullo per attesa e mancata inclusione.
- [x] Includere nello stato l'offerta attiva e il tempo residuo. La ricorsione consente inclusione e costo anche quando si mantiene l'offerta.
- [x] Pagare base fee e tip effettivo solo quando la transazione viene inclusa, moltiplicando per il gas consumato assunto. Il pilota prevede solo mantenimento o aumento dell'offerta attiva.
- [x] Registrare per ogni origine la storia delle azioni, le offerte, l'esito, il blocco d'inclusione, il pagamento, la penalità e il fallback.
- [x] Confrontare il solver con l'enumerazione delle azioni su un caso a uno e due blocchi.
- [x] Verificare inclusione certa e impossibile, fee superiore a `M` con offerta già attiva, ultima opportunità e scadenza.
- [x] Verificare che il costo ottimo sia non decrescente in `M` a configurazione invariata.
- [x] Esplicitare la regola del pilota fuori supporto. Bellman usa il maggiore tra costo di inclusione e valore di continuazione. L'episodio simulato resta indeterminato.
- [x] Provare un raffinamento della griglia e del campione. Da 3 a 9 origini e da 4 a 7 offerte positive, la griglia più fine ha cambiato il tip iniziale in una configurazione su 54 e ha lasciato invariata la scelta tra attendere e inviare.

**Esito.** Fase 6 conclusa sul pilota a due blocchi. Il [notebook eseguito](../../experiments/math_exp/control_exp/phase6_bellman_pilot.ipynb) documenta il confronto tra i kernel e spiega tre decisioni. L'estensione a cinque blocchi parte dalla fase 7.1, dedicata alla scadenza e alla calibrazione di `M`.

**Prompt utile:** «Verifica Bellman su un caso enumerabile a uno o due blocchi con offerta persistente e poche azioni. Poi confronta le decisioni sui due kernel del pilota di fase 5 e documenta le scelte sulla penalità e sul fuori supporto».

## Fase 7 — Modello corretto: calibrazione, kernel e Bellman

**Obiettivo.** Implementare in incrementi il [modello corretto](math_correction.md) e le convenzioni del 03/12, preservando i risultati delle fasi 1–6.

### 7.1 — Allineamento dei dati e penalità M

- [x] Preparare una vista dei dati: X = 2 × gas_used / gas_limit = parent_x e analogamente per il prossimo blocco. Conservare dati originali e blocchi esattamente vuoti/pieni. Z_n = (B_n, X_n), con B_n del parent e B_{n+1} ricavata dalla regola EIP-1559; gas limit come parametro tecnico.
- [x] Controllare origine, target h+1 e base fee nota; fullness futura solo come target o scenario simulato, non informazione osservata alla decisione. Decisioni dopo h fino a h+4, inclusioni da h+1 a h+5.
- [x] Stimare M = μ_F + 4σ_F, dove F = base fee + P50 del tip effettivo dello stesso blocco, su dati di sviluppo in wei/gas. Misurare i superamenti empirici senza presupporre normalità. Non moltiplicare M per 21.000 nella ricorsione.
- [x] Valutare sensibilità a pochi valori di M; M è un incentivo finito e non garantisce l'inclusione. Valore terminale di entrambi i regimi pari a M dopo h+5.

**Esito (03/12/2026):** fase 7.1 conclusa sul pilota. Notebook `phase7_1_data_&_penality.ipynb` eseguito. Quattro artefatti salvati in `outputs/control_exp/mempool_pilot/2026-07-19/phase7_1/`: 7.168 stati, 7.167 transizioni (4.611 training, 1.959 validation, 596 warmup e una al confine esclusa), tabella delle penalità e JSON con provenienza e parametri. Fullness tra 0 e 1,9999998 (scala [0,2] ripristinata su indicazione di Alessio il 03/12); un blocco vuoto conservato, nessun blocco esattamente pieno. Base fee successiva verificata esattamente contro il Corpus. M di riferimento = 4,5809021406 gwei/gas, stimato su 4.611 costi rappresentativi di training (media 0,0936814193 e deviazione standard campionaria 1,1218051803 gwei/gas). La sensibilità a 3, 4 e 5 sigma e il caso sintetico all'ultimo blocco sono stati eseguiti. La sensibilità economica a cinque blocchi resta nella fase 7.5: M non è una garanzia di inclusione. La fase 7.2 è stata successivamente completata.

### 7.2 — Distribuzione condizionata della fullness

- [x] Riutilizzare coppie cronologiche di blocchi consecutivi. Adattare il kernel empirico già disponibile alle due variabili come benchmark.
- [x] Confrontare empirico condizionato, autoregressivo logit-gaussiano, beta autoregressivo e autoregressivo logit-Student-t. Per logit e Beta usare internamente R = X/2 ∈ [0,1], con X futuro = 2R futuro. Per tutti i modelli pubblicare CDF, quantili e scenari sulla scala X ∈ [0,2]; trattare esplicitamente le masse agli estremi 0 e 2.
- [x] Confrontare sugli stessi target di validation cronologica CRPS sulla scala [0,2], copertura dei quantili, calibrazione degli estremi (X ≤ 0,1 e X > 1,9), log-likelihood dove confrontabile (Jacobiano della riscalatura) e costo di calcolo.

**Esito (04/12/2026):** fase 7.2 conclusa sul pilota. [Notebook](../../experiments/math_exp/control_exp/phase7_2_fullness_models.ipynb) eseguito, con correzione Markdown per X ∈ [0,2]. Output: `model_comparison.csv`, `support_comparison.csv`, `model_parameters.json` in `outputs/control_exp/mempool_pilot/2026-07-19/phase7_2/`. Tutti i modelli usano 4.611 transizioni di training e 1.959 di validation; CDF, quantili e campionamento verificati in [0,2] (probabilità in [0,1]).

| Modello | CRPS ↓ | Coverage 90% | Log-likelihood media ↑ | CRPS dentro/fuori range |
| --- | ---: | ---: | ---: | --- |
| Logit-Student-t | 0,27427 | 92,29% | −0,52439 | 0,27015 / 0,29851 |
| Empirico condizionato (100 vicini) | 0,29262 | 87,75% | non confrontabile | 0,29158 / 0,29869 |
| Beta | 0,29513 | 91,88% | −0,62134 | 0,29890 / 0,27300 |
| Logit-Gaussian | 0,31809 | 94,18% | −0,86392 | 0,32051 / 0,30388 |

**Interpretazione:** Student-t è il candidato statistico principale (ν ≈ 1,7334; code pesanti sulla scala logit, non nella fullness limitata). Beta è la migliore alternativa fuori range (285/1.959 righe, tutte per B). Con Student-t le probabilità medie degli estremi X ≤ 0,1 e X > 1,9 sono 5,99% e 5,59%, contro 0,20% e 8,37% osservate: calibrazione delle code ancora imperfetta. Un confronto aggiuntivo in memoria con la distribuzione empirica non condizionata del training dà CRPS 0,27808: Student-t migliora solo dell'1,37%. Il contributo informativo dello stato corrente B,X è quindi modesto sul giorno considerato. Il benchmark non condizionato non è un quinto modello salvato nel notebook. Nessuna scelta economica definitiva; conservare i quattro candidati, usare Student-t e Beta per il primo confronto congiunto e la distribuzione non condizionata come controllo. La dinamica della fullness indipendente dall'offerta individuale resta un'ipotesi del modello, non un risultato empirico.

**Per proseguire:** requisito di generazione verificato sul pilota; eventuali estensioni dello stato e test su altri periodi restano in 7.6 e 8.

### 7.3 — Probabilità di inclusione condizionata

- [x] Associare alle osservazioni verificate delle fasi 3–4 base fee e fullness corrente e futura. Conservare cap e tip effettivi storici per distinguere offerte vincolate e non ammissibili; definire un campione coerente con cap non vincolante e riportarne copertura e possibili bias.
- [x] Stimare direttamente π(z,x',p) = P(I=1 | Z=z, fullness futura=x', priority=p) con la sigmoide proposta da Alessio (soglia e temperatura positiva). Verificare monotonia nella priority e probabilità in [0,1] (riuscito).
- [x] Verificare osservazioni storiche a tip zero e quasi zero, mantenendo il cap non vincolante e lo split per gruppi. Confrontare anche modelli monotoni con priority lineare/logaritmica.
- [ ] Concordare con Alessio come trattare π(z,x',0) nella specifica definitiva: i due esempi di validation a zero sono inclusi, ma 17 osservazioni totali non identificano una probabilità condizionata affidabile. Non imporre uno zero esatto né un vincolo numerico arbitrario prima del chiarimento.
- [x] Confrontare soglia dura e sigmoidi sullo stesso campione: Brier, log-loss (anche infinita per errori con probabilità esatte 0/1), accuracy, calibrazione per fasce, sensibilità alla fullness futura e supporto. Modello senza fullness futura e costante come riferimenti correnti; logistica delle fasi 4–5 come riferimento storico.
- [x] Completare le diagnostiche del pilota per congestione e tempi di fit/predizione dei candidati semplici; ripetere il confronto in una seconda finestra cronologica interna al training, senza riusare label future.
- [ ] Ripetere su più giornate e regimi di base fee prima della selezione definitiva; utilizzare finestre cronologiche separate e non riadattare sul test finale.
- [x] Valutare il supporto marginale delle quattro feature sul pilota; predisporre l’interfaccia per la probabilità marginale mediante media sugli scenari di fullness (test sintetico).
- [x] Valutare supporto congiunto, densità delle offerte e differenze tra transazioni osservate di recente e precedentemente osservate (proxy di anzianità, non identificazione del primo invio). Riportare conteggi per parent e sender/nonce.
- [ ] Verificare su dati più ampi la trasferibilità e la rappresentatività rispetto alla transazione controllata; non attribuire significato causale alle frequenze osservate. L’integrazione con la fullness simulata reale è nella fase 7.4.

**Esito (05/12/2026):** implementazione e confronto iniziale della fase 7.3 completati, ma **calibrazione non ancora validata per il controllo ottimo**. [Notebook](../../experiments/math_exp/control_exp/phase7_3_inclusion_models.ipynb) eseguito e aggiornato nel commit `95453f11` (correzione loss). Output: `inclusion_models.json`, `metrics.csv`, `support.csv`, `validation_predictions.csv` in `outputs/control_exp/mempool_pilot/2026-07-19/phase7_3/`. Su 132 blocchi verificati sono state associate tutte le 22.632 righe; dopo i filtri tipo 2, gas dichiarato 21.000, tip positivo, cap interamente pagabile e gruppi sender/nonce non attraversanti lo split, restano 1.242 righe (5,49%): 713 training su 61 parent (35,34% inclusi), 529 validation su 32 parent (30,06% inclusi). Sono osservazioni di transazioni pendenti, non esperimenti causali sull'offerta.

| Modello | Brier ↓ | Log-loss ↓ | Accuracy | P media su validation |
| --- | ---: | ---: | ---: | ---: |
| Costante (media training) | 0,21302 | 0,61762 | 69,94% | 35,34% |
| Logistica parent-only | 0,23319 | 0,66638 | 69,38% | 44,78% |
| Sigmoide condizionata | 0,26002 | 0,74031 | 63,89% | 48,67% |
| Soglia dura dalla stessa sigmoide | 0,36106 | ∞ | 63,89% | 41,21% |

**Interpretazione:** la sigmoide condizionata ha coefficiente positivo per la priority e negativo per la fullness futura a parità delle altre variabili, ma il Brier peggiora dell'11,51% rispetto a parent-only. La costante vince sull'intero validation; dentro il range marginale di B (355 righe) parent-only = 0,18486, condizionata = 0,19523, costante = 0,20914. Fuori range (174 righe, 32,89%) condizionata = 0,39219, parent-only = 0,33179, costante = 0,22094. La distribuzione della base fee è cambiata e il campione contiene poche osservazioni indipendenti per blocco. Il modello condizionato è valutato con fullness futura osservata: non è ancora una previsione utilizzabile all'origine.

**Punto critico da risolvere prima di Bellman:** τ = 0,91056 gwei/gas; il 40,83% delle soglie stimate in validation è negativo. Sostituendo q con zero nei 529 stati di validation, la sigmoide restituisce P media 48,36% (mediana 45,70%; 40,83% degli stati con P ≥ 50%). Si tratta di una verifica ipotetica del modello, non di probabilità osservate a zero: il fit esclude i tip nulli. L'interfaccia attuale rifiuta q = 0. Questo contrasta con la specifica corrente di probabilità trascurabile a zero, essenziale per U(z,0), e non si risolve semplicemente ammettendo lo zero nell'assert. Inoltre q mediana training = 0,0001 gwei/gas e percentile 90 = 0,000933881 gwei/gas; un intervallo min-max molto ampio non certifica il supporto vicino alle offerte ottimizzate. Le verifiche aggiuntive sono ora eseguite e documentate qui sotto; la condizione modellistica a zero non è ancora risolta.

#### Verifiche critiche aggiuntive (05/12/2026)

Le sezioni 9–14 del notebook conservano le celle e i risultati originali. Riammettendo il tip zero senza cambiare gli altri filtri si ottengono 728 righe training e 531 validation (61 e 32 parent), con gruppi disgiunti e disponibilità delle label verificata. Output separati `critical_*.csv` e `critical_candidate_models.json` nella stessa cartella phase7_3.

| Tip offerto | Training inclusi / osservazioni | Validation inclusi / osservazioni |
| --- | ---: | ---: |
| 0 | 0 / 15 (13 parent) | 2 / 2 (2 parent) |
| (0, 1.000] wei/gas | 8 / 46 | 35 / 162 |

**Zero:** i due casi positivi in validation sono etichette verificate e cap compatibile; non è lecito dichiarare impossibile l'inclusione a zero, né stimare un 100% affidabile da due esempi. Il conflitto con la probabilità trascurabile concordata va sottoposto ad Alessio. La sigmoide originaria continua a sovrastimare a zero: non sostituire silenziosamente il modello né l'interfaccia originaria.

**Candidati semplici:** stessa selezione estesa per tutti i nuovi fit, monotonia rispetto alla priority verificata, confronto sulla medesima validation positiva di 529 righe più controllo sulla validation estesa di 531. Log-priority = log(1 + q/(1 wei/gas)), non la sigmoide affine in q del documento (la scala della temperatura cambia). Tempi di fit e predizione dei candidati registrati: tutti inferiori a 1 ms nella singola misurazione locale, non benchmark del solver.

| Modello | Brier validation positiva ↓ | Brier estesa ↓ | P media ipotetica a q=0 (su 531 stati) |
| --- | ---: | ---: | ---: |
| Costante estesa | 0,21231 | 0,21312 | 34,62% (costante) |
| Sola priority lineare | 0,20885 | 0,20970 | 34,12% |
| Sola priority logaritmica | **0,19528** | **0,19785** | 6,29% |
| Parent-only lineare | 0,22723 | 0,22714 | 42,94% |
| Parent-only logaritmica | 0,21035 | 0,21233 | 9,22% |
| Condizionata lineare | 0,25049 | 0,25020 | 46,60% |
| Condizionata logaritmica | 0,24135 | 0,24319 | 10,29% |

La sola priority log migliora il Brier di circa 8% rispetto alla costante ristimata sulla validation positiva; non è però universalmente migliore: nella finestra interna (342 righe/31 parent per fit, 386/31 per verifica, entrambe ricavate dal training) la condizionata lineare ottiene Brier 0,20367 contro 0,27098 della sola priority log e 0,26593 della costante. La gerarchia dei modelli cambia con il regime; non selezionare su un giorno già consultato. Anche i candidati log non dimostrano che π a zero sia trascurabile in tutti gli stati.

**Supporto e rappresentatività:** fasce fisse di tip, B sotto/sopra mediana training, X e X futuro sotto/sopra 1. Criterio esplorativo: almeno 20 gruppi sender/nonce e 5 parent per cella, contemporaneamente entro i range marginali. Solo 158/531 righe validation (29,76%, 10 parent) coperte, 373 non coperte; le combinazioni rare e le offerte alte restano poco supportate. L'inclusione dei recenti osservati rispetto a quelli già osservati al cutoff precedente è 39,29% vs 30,61% nel training e 40,31% vs 24,48% in validation. È un segnale di possibile eterogeneità/selection bias, non prova causale o identificazione del primo invio. Metriche per congestione, supporto e anzianità nei file aggiuntivi. Per esempio, parent-only log ha Brier 0,15710 dentro range B, 0,32468 fuori range; sola priority log 0,17152 e 0,25143. Il riferimento costante resta migliore di tutti questi candidati fuori range B (0,22180).

**Stato:** verifiche critiche sul pilota completate. Pronti al kernel tecnico 7.4 con varianti esplicite (priority-only come riferimento indipendente dalla fullness futura, condizionata affine/log come candidati congiunti; costante come benchmark), senza scegliere definitivamente la calibrazione. La soluzione definitiva richiede confronto con Alessio su zero, più giorni, supporto adeguato e verifica economica.

**Candidato aggiuntivo, non prerequisito.** Il [paper di Laurent et al., §§4, 6–8](ottimizzazione_spese_transazione_blockchain.pdf) resta un confronto facoltativo: simulare arrivi e composizione di blocco dalla mempool al cutoff con limiti di gas, precedenze di nonce, alternative sender/nonce ed eseguibilità incerta; confrontare frequenza d'inclusione e soglia di prezzo. Eventuali predittori mempool aggiuntivi sono estensioni dello stato da concordare.

**Per proseguire:** esperimento di inclusione e verifiche critiche completati sul pilota. Procedere con la 7.4 come integrazione tecnica esplorativa; dichiarare le varianti di π a q=0 e registrare gli stati/offerte non coperti. Prima di attribuire valore economico definitivo alla politica, chiarire la specifica a zero e ripetere la calibrazione su più giorni. Preferire la sigmoide alla soglia dura per la struttura teorica e i risultati del confronto iniziale; non presumere che la condizionata sia la migliore.

### 7.4 — Kernel congiunto

**Esito (06/12/2026): conclusa come integrazione tecnica esplorativa, pronta per la 7.5.** [Notebook](../../experiments/math_exp/control_exp/phase7_4_joint_kernel.ipynb) eseguito integralmente. Student-t, Beta ed empirico condizionato vengono combinati con costante, priority-only lineare/log e condizionata lineare/log, senza un nuovo fit. Il gas limit è fissato all'origine; cap non vincolante; priority in wei/gas. Gli scenari sono comuni fra candidati.

- [x] Generare x' dato z, aggiornare deterministicamente la base fee e valutare I ~ Bernoulli(π(z,x',q)) con offerta fissata prima della simulazione. Verificate esattamente tutte le 7.167 transizioni storiche della base fee.
- [x] Verificare marginalizzazione, distribuzione della fullness dopo mancata inclusione, supporto e traiettorie a cinque blocchi. La soglia dura resta un riferimento storico della 7.3, non un candidato operativo del kernel.
- [x] Imporre il vincolo fisico sulla probabilità stessa: X' è la fullness totale e π=0 se round(X' × gas_limit/2) < L=21.000. Applicato a tutti i modelli nei percorsi e nella validation ex-ante/ex-post; per quest'ultima si usa il gas limit target effettivo soltanto come diagnostica. Verificati 0, L−1, L e L+1 gas, modalità fitted/blocked e assenza di inclusioni non ammissibili. Il benchmark con identica marginale è indipendente da X' tra i soli scenari ammissibili, zero negli altri; non confondere dipendenza fisica e dipendenza aggiuntiva della sigmoide.
- [x] Affiancare al parent centrale fuori range B (25.569.219) il primo parent di validation (25.568.240), scelto cronologicamente senza esiti futuri. A q=100.000 wei/gas, con 10.000 scenari per modello, la copertura è 0 per il centrale e 46,86% / 63,38% / 46,66% per Student-t / Beta / empirico al primo parent. Nel primo parent con Student-t, condizionata log: marginale 29,54%, media X' 0,97075, media X' dopo mancata inclusione 1,02446 (benchmark a marginale identica e vincolo fisico: 0,96602); la dipendenza aggiuntiva resta visibile. Non è una certificazione di generalizzazione.
- [x] Confrontare descrittivamente il kernel precedente di fase 5 e documentare i limiti di regolarità del nuovo kernel. I Brier storici della fase 5 (0,15883 indipendente, 0,15980 congiunto) non sono confrontabili direttamente con la 7.4 per campione, stato e cap diversi. La soglia fisica, l'arrotondamento, il benchmark empirico e la variante blocked a q=0 non consentono di presumere la continuità debole del kernel completo.

**Risultati empirici:** 531 osservazioni su 32 parent in validation; 158 (29,76%) coperte con la fullness osservata. La copertura media ex-ante per gli scenari è 21,43% (Student-t), 22,39% (Beta), 23,65% (empirico). Brier ex-ante Student-t: priority-log 0,19811, priority-raw 0,20978, costante 0,21316, conditional-log 0,23477, conditional-raw 0,24490. Il vincolo fisico non cambia i Brier ex-post né la copertura, ma modifica leggermente le marginali ex-ante; anche la priority-only dipende da X' attraverso la sola fattibilità fisica. Nel riesame prima della correzione, la conditional-log superava la priority-log dentro il range B (0,16486 vs 0,17151), mentre peggiorava significativamente fuori range (0,38191 vs 0,25143; 175 righe). Il confronto training/validation con X' osservato per conditional-log (0,17083 / 0,24319) e priority-log (0,21312 / 0,19785) è compatibile con instabilità temporale e overfitting, non una dimostrazione causale. I dati di inclusione sono pochi e dipendenti per parent.

**Percorsi:** 225 configurazioni, 112.500 traiettorie (500 per configurazione, 3 origini, 5 blocchi), 1.264 passi con gas consumato < L (1.197 Student-t, 67 Beta, nessuno empirico), tutti con probabilità d'inclusione zero verificata dal kernel. La modalità blocked a q=0 non produce inclusioni; fitted conserva le probabilità dei candidati nei blocchi ammissibili. Per Student-t e priority-log, inclusione simulata entro 5 blocchi: 28,67% a q=0, 88,60% a 100.000, 94,47% a 933.881, 100% a floor(M). Gli ultimi risultati restano simulazioni esplorative: a q=0 e floor(M) tutte le traiettorie sono fuori supporto almeno una volta. Non sono frequenze controfattuali osservate.

**Per proseguire:** fase 7.5 pronta per un Bellman esplorativo a griglia finita. Riutilizzare `inclusion_probability(..., gas_limit=...)` con il vincolo fisico anche nell'integrazione diretta delle probabilità, non solo in Bernoulli. Mantenere distinti i regimi C/U, q=0 fitted/blocked, e confrontare esplicitamente estrapolazione e trattamento prudenziale fuori supporto; nessuna politica definitiva prima di chiarire q=0 con Alessio e ampliare le giornate. La scelta del modello va verificata economicamente, non soltanto tramite Brier.

### 7.5 — Bellman a due regimi e prova a cinque blocchi

- [x] Separare C_n(z) (inattivo: aspettare o entrare con U_n(z,0)) e U_n(z,p) (attivo: minimizzare sulle offerte q ∈ [p,M] senza ritorno al regime inattivo). L'ingresso permette subito la scelta della priority, senza perdere un blocco.
- [x] Usare B_{n+1}+q all'inclusione e M alla mancata inclusione entro la deadline, entrambi per gas. Nessun costo per attesa o mancata inclusione prima della scadenza; cap non vincolante nel modello.
- [x] Ripetere le verifiche sintetiche della fase 6 con nuove unità, regimi distinti ed eventuale inclusione a priority zero. Verificare ultima opportunità, persistenza, raffinamento della griglia e fuori supporto.
- [x] Eseguire il pilota a cinque blocchi su poche origini del 19 luglio, su scenari comuni per i candidati. Registrare costi per gas, fee, penalità, mancati invii, pending alla deadline, tempo di inclusione, aumenti e runtime. I test numerici non sostituiscono la dimostrazione teorica.

**Esito del pilota del 19 luglio.** Il notebook `phase7_5_bellman_control.ipynb` implementa l'ingresso con limite inferiore p=0 e scelta immediata di q. In caso di parità si privilegia l'attesa da inattivo con tolleranza 1e-12 e, fra offerte a pari costo, la più bassa ammessa. Resta aperta la stima dell'inclusione a q=0.

Il confronto simulato con tip fisso su tre origini, con 20.000 percorsi nuovi per origine, dà alla politica priority-log un risparmio del 13,01% sotto il proprio modello e del 10,63% sotto conditional-log. Nel secondo caso migliora una sola origine. Il confronto dipende dal modello di valutazione e non misura un risparmio reale rispetto a KAIROS.

### 7.6 — Approfondimenti statistici già previsti

**Ordine operativo concordato l'8 dicembre 2026**

- [x] 7.6.1 — Audit dei blocchi, calendario e divisione cronologica. Il notebook [phase7_6_1_dataset_extension.ipynb](../../experiments/math_exp/control_exp/phase7_6_1_dataset_extension.ipynb) comprende anche la procedura del punto successivo.
- [x] 7.6.2 — Verificate 16 giornate e confrontate le due logistiche sulla stessa validation del 20–21 luglio. Miglior candidato di sviluppo conditional-log a 7 giorni. La scelta va ripetuta su più periodi.
- [x] 7.6.3 — Verificata la stabilità temporale sul 6–21 luglio. Priority-log a 3 e 7 giorni vicine per Brier medio giornaliero. Frequenza ottimale e cambiamenti strutturali restano incerti.
- [x] 7.6.4 — Verificate età osservata e informazioni parziali sul nonce. L'età migliora entrambe le logistiche nelle nove giornate. Il trasferimento a un primo invio rimane aperto.
- [x] 7.6.5 — Confrontati 1–200 lag sugli stessi 59.167 blocchi. CRPS medio migliore a 50 lag, vicino a 100. Restano dipendenze residue con p50 e p90.
- [x] 7.6.6 — Confrontate le curve non lineari su nove giornate. Soglia continua con tip ed età come riferimento di sviluppo, boosting conditional con interazioni come candidato di mercato.
- [x] Approfondimento richiesto al meeting del 9 dicembre — analisi della devianza e rimozione delle singole feature con valutazione sul giorno successivo. [Notebook eseguito](../../experiments/math_exp/control_exp/phase7_6_feature_relevance.ipynb).
- [ ] 7.6.7 — Sospesa dopo il meeting. Riguarda le conseguenze per Bellman e il controllo della priority fee.

| Punto dell'incontro | Incremento da eseguire | Decisione che deve aiutare |
| --- | --- | --- |
| Step 1: blocchi vuoti | Applicare il trattamento della fase 3 e rieseguire gli step dipendenti | Come rappresentare una fee non osservata senza alterare i blocchi |
| Step 4: aprile | Analizzare il cambiamento, controllare estremi, confrontare stime prima/dopo e finestre mobili | Quanto passato usare e quando ristimare |
| Step 5: più lag | Griglia 1, 5, 10, 20, 50, 100, 200; stessi target; valutare regolarizzazione | Quanta memoria produce un beneficio stabile |
| Step 6: pending | Integrare quanto verificato nelle fasi 1–5 | Quali indicatori e osservazioni sono utili |
| Step 8: p-value residui | Correlazione, intervallo e test compatibile con dipendenza temporale; ripetere dopo i nuovi lag | Quale dipendenza resta da modellare |
| Step 9: memoria | Confrontare storia estesa e rappresentazioni compatte | Quale stato è utilizzabile nella soluzione numerica |
| Step 10: cutoff | Misurare masse artificiali a 0/2 del clipping storico; confrontare un'alternativa limitata | Quale generatore produce percorsi e decisioni più affidabili |

- [ ] Cambiare un componente alla volta, mantenendo un riferimento precedente.
- [ ] Separare aumento dei lag e aumento della finestra di training.
- [ ] Confrontare stato con soli blocchi e stato arricchito dalla mempool.
- [ ] Valutare il contributo incrementale di B nel kernel rispetto a X soltanto e alla distribuzione non condizionata (B già incluso nei quattro modelli della 7.2).
- [ ] Non trasferire automaticamente 200 lag in una griglia Bellman a 200 dimensioni: usare uno stato compatto o cambiare approssimazione numerica, motivandolo.
- [ ] Registrare anche gli esperimenti senza beneficio e motivare ogni estensione con un errore osservato. La sequenza originaria comprendeva il kernel 7.4, la prova pilota 7.5 e le curve non lineari 7.6.6. I rispettivi notebook sono eseguiti. Per la scelta definitiva in fase 8 resta aperta la stabilità fuori dalle giornate di sviluppo, inclusa la regolarità da discutere con Alessio.

**Output della fase 7.** M per gas, confronto dei quattro modelli di fullness e delle due formulazioni di inclusione, kernel congiunto, Bellman C/U a cinque blocchi e tabella dei risultati e limiti. La fase 8 usa le evidenze per scegliere la configurazione da consolidare.

## Fase 8 — Consolidare il modello e la valutazione dell'inclusione

**Obiettivo:** ottenere una configurazione credibile prima del confronto finale.

- [ ] Ristimare transizioni e inclusione sui periodi di sviluppo appropriati, includendo le nuove variabili selezionate.
- [ ] Verificare calibrazione, code in livelli, autocorrelazione e comportamento in congestione. Non richiedere che ogni test dia p-value alto per procedere; leggere dimensione e conseguenze degli scostamenti.
- [ ] Scegliere modelli e politica sulla validation considerando il costo, oltre alle diagnostiche previsive.
- [ ] Controllare che le offerte ottimizzate restino in regioni dove l'inclusione è supportata da osservazioni.
- [ ] Separare quanto possibile il modello usato per costruire la politica e la verifica usata per valutarla. Usare controlli su transazioni tenute da parte e almeno una variante plausibile dell'inclusione.
- [ ] Non dichiarare risparmio reale osservato per azioni ipotetiche mai eseguite. Il confronto simulato dipende dall'affidabilità del valutatore d'inclusione.
- [ ] Documentare la regolarità richiesta dalla teoria: il kernel empirico non garantisce automaticamente le ipotesi di continuità del documento di Alessio.

**Output:** configurazione candidata, parametri e limiti. **Con Alessio:** riesame di stato, inclusione, sostituzioni e interpretazione del costo. **Per proseguire:** modello sufficientemente stabile per un confronto congelato.

## Fase 9 — Riprodurre KAIROS rolling e completarne la politica economica

**Obiettivo:** un benchmark corretto senza trasformare il confronto in un secondo progetto.

- [x] Per Ethereum, verificati il corpus pubblicato, i quattro LSTM, il fit delle feature e i confini di training, validation e test.
- [x] Riprodotto il rolling K=5,4,3,2 con scadenza al quinto blocco e avanzamento del parent quando si sceglie la posizione terminale.
- [x] Riprodotte le metriche di timing del paper sulle 321.066 origini originarie. Il replay coincide con i tre valori pubblicati per Ethereum alla precisione stampata.

Il meeting del 9 dicembre ha assegnato priorità al confronto sulla sola decisione di invio, ora completato nel [notebook del confronto](../../experiments/math_exp/control_exp/paper_timing_comparison.ipynb). I punti seguenti riguardano il secondo problema, rinviato dal team.

- [ ] Aggiungere una regola d'offerta praticabile, con pochi parametri scelti sulla validation, e regole esplicite dopo una mancata inclusione.
- [ ] Chiamare il benchmark «KAIROS rolling + regola di offerta». Conservare separatamente i numeri della valutazione originaria.
- [ ] Applicare a entrambe le politiche stessi episodi, costo per gas, ipotesi di cap non vincolante, fonte temporale, meccanismo d’inclusione e penalità.
- [ ] Usare scenari casuali comuni per confronti simulati, senza adattare gli esiti per favorire una politica.

KAIROS non ottimizza la priority fee, ma questo non significa che una transazione inviata con la sua decisione paghi tip zero. Il P50 retrospettivo del blocco scelto resta un proxy diverso dalla fee decisa prima dell'invio: non mescolare le due contabilità.

**Output:** valutatore comune e benchmark riprodotto/completato. **Per proseguire:** possiamo spiegare come viene calcolato ciascun costo e come si gestisce ciascun fallimento.

## Fase 10 — Estendere i dati e congelare l'esperimento

**Obiettivo:** tenere la misura finale separata dalle scelte del modello.

Proposta iniziale, da confermare dopo l'audit dei file e degli artefatti KAIROS:

| Ruolo | Periodo proposto | Nota |
| --- | --- | --- |
| Sviluppo/stima | Fino al 22 luglio 2026, con finestre scelte e documentate | Comprende periodi già esplorati; non è tutto testing nuovo |
| Validation finale | 23–31 luglio 2026 | Richiede blocchi ulteriori rispetto al dataset statistico attuale |
| Testing finale | 1–14 agosto 2026 | Da lasciare inutilizzato per scelte e debugging delle politiche |

- [ ] Verificare copertura congiunta e acquisire i blocchi aggiuntivi necessari prima di confermare queste date.
- [ ] Se una finestra non è utilizzabile o risulta già usata per selezionare il benchmark, sostituirla prima di confrontare i risultati, registrando il motivo.
- [ ] Acquisire storia precedente per le feature e osservazioni successive per risolvere etichette e orizzonti. Non far entrare queste ultime nel fitting precedente.
- [ ] Separare esempi con orizzonti sovrapposti ai confini e transazioni che attraversano i ruoli. Gli esiti necessari al training devono essere già osservati al suo cutoff.
- [ ] Congelare stato, trasformazioni, lag, parametri, griglie, penalità, regole fee e comportamento dei fallback.
- [ ] Identificare codice, file fonte, seed e configurazione per ripetere l'esperimento.
- [ ] Se si scopre un bug dopo aver visto il test, documentarlo; una nuova scelta adattata a quel risultato richiede un ulteriore periodo finale.

**Output:** configurazione congelata e lista esatta delle origini comuni. **Per proseguire:** nessun componente è scelto guardando il confronto testing finale.

## Fase 11 — Confronto economico e restituzione ad Alessio

**Obiettivo:** rispondere alla domanda finale con poche misure comprensibili.

Per ogni episodio si registra il pagamento per gas (base fee + priority) se incluso, oppure M per gas se non incluso entro la scadenza. La media di questi valori è il costo dell’obiettivo di controllo.

**Risparmio rispetto a KAIROS (%) = 100 × (1 − costo medio nostro / costo medio KAIROS).**

La formula presuppone un costo medio KAIROS positivo. È un rapporto fra costi medi, non la media dei risparmi percentuali per origine.

- [ ] Eseguire entrambe le politiche sulle stesse origini; non scartare a posteriori i casi in cui una va male.
- [ ] Riportare costo medio, risparmio relativo e frequenza di mancata inclusione.
- [ ] Distinguere pagamento di fee e penalità nel riepilogo: pagare meno perché non si esegue non equivale a ottenere un servizio migliore.
- [ ] Calcolare un intervallo sulla differenza appaiata di costo con ricampionamento temporale adatto. Non trattare blocchi adiacenti come indipendenti.
- [ ] Verificare il segno del risultato per periodo e sotto poche variazioni ragionevoli d'inclusione e M.
- [ ] Includere fallback e casi irrisolti secondo le regole congelate; dichiararne il numero.
- [ ] Concludere «vantaggio nelle condizioni valutate», «risultato incerto» oppure «nessun vantaggio», secondo l'evidenza.

| Politica | Costo medio, inclusa penalità | Risparmio rispetto a KAIROS | Mancata inclusione entro deadline |
| --- | --- | --- | --- |
| KAIROS rolling + regola di offerta | Da misurare | Riferimento | Da misurare |
| Nostro controllo | Da misurare | Da misurare | Da misurare |

**Output finale:** tabella, grafico semplice dei costi, configurazione riproducibile e una pagina di osservazioni per Alessio. I costi controfattuali stimati restano distinti da pagamenti realmente osservati.

## 4. Organizzazione proposta dei nuovi materiali

I percorsi seguenti indicano l'organizzazione prevista. Notebook, helper, test e findings della fase 1 ora esistono; per gli incrementi successivi Codex deve verificare la struttura effettiva prima di creare altri file.

| Contenuto | Posizione proposta |
| --- | --- |
| Protocollo scientifico e dizionario dati | `docs/math_dev/` |
| Pipeline sperimentale riutilizzabile | `experiments/math_exp/control_exp/` |
| Notebook brevi di esplorazione e lettura risultati | Accanto ai rispettivi incrementi della pipeline |
| Dati derivati, modelli e risultati | Una cartella dedicata sotto `outputs/`, separata dagli step 1–11 |
| Dati grezzi pesanti | Percorso dati configurabile, escluso dal versionamento Git |
| Verifiche mirate su tempo, costi, vincoli e solver | `tests/` |

Usare funzioni/moduli per il codice condiviso e notebook per spiegare gli esperimenti. Non lasciare logica critica soltanto in celle che dipendono da variabili di altre esecuzioni.

Ogni incremento dovrebbe lasciare: comando ripetibile, configurazione, identità dei dati, riepilogo numerico e breve interpretazione. Nessun risultato va indicato come verificato se il codice non è stato realmente eseguito.

## 5. I primi tre incrementi da avviare

### Incremento 1 — Audit di una giornata

- [x] Leggere la specifica, definire il pilota e fissare il limite di download; le decisioni scientifiche della fase 0 restano aperte.
- [x] Ispezionare schema e copertura del 19 luglio 2026.
- [x] Produrre una tabella dei campi e delle anomalie nei findings.

**Domanda finale:** abbiamo osservazioni e inclusioni sufficienti per costruire un dataset utile?

### Incremento 2 — Alcune origini ricostruite e controllate

- [ ] Applicare il cutoff temporale a poche origini consecutive.
- [ ] Ricostruire le transazioni osservabili e verificare manualmente un campione.
- [ ] Mostrare informazioni note ed esito successivo in colonne separate.

**Domanda finale:** le righe che passiamo al modello rappresentano davvero ciò che potevamo sapere?

### Incremento 3 — Prima curva d'inclusione

- [x] Costruire esempi positivi e negativi verificabili per la classe di riferimento.
- [x] Stimare il modello semplice e produrre una curva di calibrazione sulla verifica cronologica interna.
- [x] Riepilogare nel registro calibrazione, copertura e confronto dei tetti da discutere con Alessio.

**Domanda finale:** il modello distingue offerte e condizioni diverse con probabilità credibili?

Non avviare subito download estesi, ricerca su tutti i modelli e Bellman ad alta dimensione. Prima chiudere questi tre incrementi, poi il prototipo completo delle fasi 5–6.

## 6. Come preparare un confronto breve con Alessio

Per ogni incontro portare al massimo:

1. Domanda affrontata e ipotesi usata.
2. Una tabella o figura essenziale.
3. Che cosa abbiamo verificato e cosa rimane incerto.
4. Decisione scientifica da prendere.
5. Prossimo incremento proposto.

Esempio: «Abbiamo ricostruito le origini del pilota. La copertura è X e i casi temporali ambigui sono Y. Con la convenzione A la curva d'inclusione è questa; con B cambia così. Proponiamo A per questi motivi e teniamo B come sensibilità». X e Y vanno sostituiti soltanto con valori realmente misurati.

## 7. Registro delle decisioni

Aggiornare una riga quando una scelta viene effettuata; distinguere proposta da decisione concordata. Non attribuire ad Alessio approvazioni non ricevute.

| Tema | Stato iniziale | Scelta e motivazione | Data / discussione |
| --- | --- | --- | --- |
| Chain e deadline | Concordato; sequenzialità chiarita | Ethereum, cinque blocchi; deadline originale h+5 fissa, azione sull'ora e opportunità residue decrescenti | 25/11/2026, risposte riportate in chat |
| Benchmark temporale | Concordato nella conversazione | KAIROS rolling | Da mantenere |
| Formato della transazione | Tipo 2 confermato da Emanuele | Pilota e prima stima di q sulle transazioni EIP-1559 di tipo 2, che espongono separatamente i due tetti di fee | 28/11/2026, conferma di Emanuele in chat |
| Classe di operazioni e gas L | Fissati per il campione | Trasferimento ETH da 21.000 gas; L non entra nella ricorsione per gas, serve per selezione del campione ed eventuale conversione monetaria | 29/11 e 03/12/2026, Emanuele |
| Regimi e persistenza | Specifica corretta | C inattivo, U attivo con priority non decrescente e senza cancellazione; U(z,0) è il valore all’ingresso. Regime esplicito: zero non identifica più necessariamente una transazione non inviata | 02/12/2026, math_correction.md |
| Penalità M e unità | Unità confermata; calibrata sul pilota | M = μ_F + 4σ_F = 4,5809021406 gwei/gas; M per ogni mancata inclusione entro h+5 indipendentemente dall’invio. Sensibilità economica ancora da valutare | 30/11 incontro; 02/12 documento; 03/12 fase 7.1 |
| Regola maxFeePerGas e sostituzione | Cap trascurato | Cap non vincolante nel modello; vincoli client fuori modello. Cap storici conservati per identificare i casi vincolati. Cap automatico/stretto solo riferimento storico | 03/12/2026, Emanuele |
| Impatto sul mercato | Confermato da Alessio | La singola transazione non modifica la dinamica del mercato simulato | 25/11/2026, risposta riportata in chat |
| Cutoff temporale e latenza | Implementato e confrontato nel pilota; convenzione provvisoria | Cutoff = timestamp parent in ms UTC + 1s; variante prudente +4s. Inclusioni disponibili alla stessa ricezione convenzionale. Arrivi dalla prima osservazione fonte; nessun cutoff oltre la finestra disponibile. Tempi reali ignoti | 25/11/2026, fase 2; da discutere con Alessio |
| Gestione nonce, espulsioni e ricostruzione iniziale | Implementato con indicatori d’incertezza, non eseguibilità certificata | Alternative raggruppate sender/nonce; consumo del nonce solo da inclusioni già osservabili. Limite inferiore al nonce, gap incerti. TTL 120/30 min e warmup 120/30 min dal giorno disponibile; nessuna espulsione o storia precedente inventata | 25/11/2026, fase 2; convenzioni da confermare |
| Trattamento blocchi vuoti | Proposta operativa | Conservare blocchi; distinguere fee non osservate | Da confermare nell'implementazione |
| Stato, memoria e finestre di stima | Stato di riferimento confermato | Z = (B, X), X = 2 × gas_used / gas_limit ∈ [0,2]; priority corrente solo in U e tempo residuo. Lag, P50 nello stato e mempool sono eventuali estensioni | 03/12/2026, Emanuele; scala [0,2] confermata successivamente da Alessio |
| Pending oltre deadline | Regola terminale fissata | C = U = M a deadline; inclusione successiva fuori episodio. Non significa cancellazione gratuita né assenza di eventuali costi reali successivi | 02/12/2026, math_correction.md |
| Modello d’inclusione e uso controfattuale | Esperimento e verifiche pilota completati; validazione definitiva aperta | Sigmoide affine, soglia dura e candidati log. Priority-only log migliore nel validation esterno, condizionata lineare nella finestra interna. π a zero da chiarire con Alessio: 0/15 train e 2/2 validation. Kernel tecnico esplorativo; più dati e confronto economico prima della selezione. Paper mempool candidato aggiuntivo | 02/12 documento; 03/12 Emanuele; 05/12 fase 7.3 |
| Regola fee del benchmark | P50 dell'ultimo blocco chiuso confermato | Priority pari al P50 dell'ultimo blocco già chiuso al momento dell'offerta. Restano da definire fallback e ritentativi entro deadline; stessa penalità terminale M, non automaticamente al primo fallimento | 25/11/2026, conferma esplicita nel secondo riscontro |
| Periodi finali | Proposta, non congelata | Date della fase 10 subordinate alla copertura | — |

## 8. Registro di avanzamento e ripresa

### 13 dicembre 2026 · Audit dei rialzi congelati

Riprodurre con `sh experiments/math_exp/control_exp/execution_audit/run.sh --verify` sulla copia locale. Il controllo riusa la curva e le masse per versione di luglio. Nessun aggiornamento all’obiettivo o ai pesi. Prima di ampliare il campione servono almeno +10 punti di copertura utile dei rialzi per **entrambe** le policy e almeno 90% di esiti canonici risolti nelle nuove celle. Vedere il [passaggio di consegne](handoff_2026_12_09_timing_e_inclusione.md) per i prerequisiti osservativi.

**Rialzi su nonce pending.** Il controllo dell’esecuzione ora separa vecchio hash, nuovo, altre versioni, cancellazioni riconoscibili e censura. Sei ricevute documentano pagamenti su nonce a un solo hash. Nel replay del 20–21 manca una storia pending con cap ampio che replichi il rialzo Bellman al suo cutoff. Ripartire dai conteggi di supporto prima di acquisire altri giorni. [Handoff](handoff_2026_12_09_timing_e_inclusione.md) · [Curve per giorno e tipo di azione](../../outputs/control_exp/version_validation/support/curve.csv)

**Ripresa del 12 dicembre.** Completato il confronto retrospettivo a quattro con le due dinamiche 64×4 congelate nel solver a due regimi. Per ricostruire risultati, controlli e assunzioni usare il [passaggio di consegne](handoff_2026_12_09_timing_e_inclusione.md) e il [manifest locale](../../outputs/control_exp/full_control/manifest.json). Il test riservato del solo timing mantiene il protocollo già registrato.

### 11 dicembre 2026 · Chiusura della validazione end-to-end sul periodo di luglio

Completati audit del benchmark congelato, ricostruzione delle storie, modelli di sopravvivenza, confronto economico per origine e controllo indipendente delle 65.780 scale monotone. Il nuovo valutatore migliora il Brier a cinque blocchi sui nuovi arrivi e lo peggiora sulle pending. Con il trattamento principale dei rialzi l’AR ha J pari a 0,185935, il rolling + P50 a 0,854059 e la sequenza prefissata a pari affidabilità a 0,178967. Il 5,14% di risparmio di quest’ultima è interno alla superficie a fasce. Le due uniche eccezioni AR alla scala sequenziale limitano a 0,01522 punti percentuali l’effetto massimo del cambio di kernel su queste origini. La discussione con Alessio riguarda il successo per hash o per trasferimento, la propagazione dei rimpiazzi, la P50 certificata e la tolleranza d’inclusione. Il prossimo dato risolutivo è una storia verificabile delle versioni concorrenti. Il programma di conferma gennaio–febbraio 2027 mantiene il suo protocollo separato. [Risultati completi](report_validazione_contributo_bellman.md) · [Codice riproducibile](../../experiments/math_exp/control_exp/e2e_validation/reproduce.sh) · [Checkpoint](../../outputs/control_exp/e2e_validation/)

### 10 dicembre 2026 · Encoder temporali distribuzionali, ultimo confronto esplorativo

Completati TCN e GRU con loss originale o loss con variogramma, griglie 32×4 e 64×4, MLP originale a controllo. Due fold interni di 295.316 origini ciascuno, 200 parent di purge, 18 epoche per fit. Esclusa la validation ufficiale. La TCN originale 32×4 ha vinto per costo aggregato. Il criterio prefissato per le storie a 50 o 100 blocchi non è scattato. Sullo sviluppo successivo di 295.317 origini il candidato costa +76.870 wei/gas rispetto alla MLP 32×4, con IC a uno e tre giorni che includono zero. Il freeze finale vincola 181 file. Il replay storico ha verificato l’intero roster di riferimento e la corrispondenza delle azioni ricostruite dalle Q. Le conclusioni economiche e il ruolo delle perdite condizionate sono nel report. [Protocollo e scelte](protocollo_encoder_temporale.md) · [Diagnostica dello sviluppo](diagnostica_encoder_temporale.md) · [Freeze](../../outputs/control_exp/temporal_bellman/freeze.json) · [Notebook eseguito](../../experiments/math_exp/control_exp/temporal_bellman/analysis.ipynb)

**Punto di ripresa.** Discutere con Alessio target economico, compressione nelle due coordinate e stabilità del risultato per settimana. Per la prossima misura utilizzare il Corpus futuro finalizzato e i cinque modelli congelati. I due holdout mempool sono riservati alla parte di inclusione, che resta sospesa. [Handoff con comando di verifica](handoff_2026_12_09_timing_e_inclusione.md) · [Piano 2027](conferma_encoder_temporale_2027.md)

### 10 dicembre 2026 · Raffinamento della legge sequenziale

Il controllo interno ha rifatto encoder e kernel su 886.548 origini e ha misurato la stabilità su 295.317 origini successive. Nella validation ufficiale a 150.405 origini il miglior candidato è il modello con 64 prototipi, quattro kernel di prezzo iniziale, 64×4 stati e 32 marche di gas. Risparmia 5.540 wei/gas sul Bellman 32×4. Nel successivo replay storico su 321.066 origini il risparmio sul 32×4 è di 205 wei/gas, IC 95% del delta nuovo meno congelato [−16.622, +13.052]. Rispetto a KAIROS rolling il nuovo costo è superiore di 15.239 wei/gas, IC 95% [−48.416, +82.941]. I confronti indipendenti di gennaio–febbraio 2027 rimangono aperti. Il controllo della priority e le finestre finali mempool restano riservati. [Rapporto con tutte le ablation](raffinamento_bellman_sequenziale.md) · [Nuovo freeze](../../outputs/control_exp/distributional_refinement/selection.json) · [Handoff con i due manifesti](handoff_2026_12_09_timing_e_inclusione.md)

**Stato dell’incremento precedente — 10/12/2026.** Conclusa la selezione del Bellman distribuzionale sul solo timing, con cinque opportunità, inclusione certa e priority zero, seguita dal replay retrospettivo contro KAIROS rolling e contro il precedente modello a 32 prototipi e quattro fasce. Le fasi 7.6.1–6 e i replay precedenti rimangono riferimenti storici. Il controllo della priority nel regime attivo della 7.6.7 rimane sospeso. I periodi finali mempool del 23–31 luglio e 1–14 agosto 2026 restano riservati.

### 10 dicembre 2026 · Sviluppo distribuzionale e chiusura del confronto storico

Su 150.405 origini di validation la classifica di 28 configurazioni seleziona l’encoder probabilistico a 64 prototipi con un kernel sequenziale condizionato al quartile di prezzo iniziale. Pesi, 32 × 4 stati per kernel, 32 fasce di gas e regola hard sono congelati. Sui 321.066 episodi storici il nuovo Bellman costa 175,846 Mwei/gas, contro 175,831 di KAIROS e 176,439 del Bellman precedente. Il delta verso KAIROS è +15.444 wei/gas, IC 95% [−50.067, +82.228]. Il confronto resta retrospettivo. La granularità e la capacità sono state verificate separatamente, insieme a regolarizzazione dei prefissi, donatori condizionati alla volatilità, quattro numerosità Monte Carlo con tre semi e fine-tuning economico. Il prossimo traguardo sperimentale richiede il Corpus indipendente del 1° gennaio–14 febbraio 2027 UTC. [Rapporto e risultati](report_bellman_distribuzionale_kairos.md) · [Manifesto del freeze](../../outputs/control_exp/distributional_bellman/selection.json) · [Handoff corrente](handoff_2026_12_09_timing_e_inclusione.md)

### 10 dicembre 2026 · Bellman inattivo a scadenza fissa

- **Specifica e audit.** Da $I=1$ e priority zero segue $U_n(s,0)=B_{n+1}$, già determinata al parent. L’invio è obbligatorio per l’ultimo blocco. Zero ricorso a $M$. Nel rolling del paper la testa successiva viene eseguita anche sullo stesso parent. Bellman condivide l'orizzonte massimo ma può conservare le opportunità scartate dal rolling. [Audit pre-implementazione e protocollo](audit_policy_timing_bellman.md).
- **Riproduzione.** Ricalcolate le quattro teste pubblicate sui due ruoli, 1.885.896 azioni grezze uguali agli archivi. Sulle 321.066 origini storiche KAIROS rolling raggiunge il 2,09788% di risparmio. Le sette metriche di 115 righe archiviate sono state replicate senza differenze numeriche.
- **Controllo a legge fissa.** Prototipi condizionati a quattro fasce, scelti per costo medio in validation. Nel test storico retrospettivo, one-shot 1,23308%, rolling a prior fisso 1,67983%, Bellman 1,76648%. Bellman meno rolling a legge fissa: **−113.017 wei/gas** [−184.742; −44.355]. Bellman meno KAIROS: **+607.860 wei/gas** [490.991; 735.186]. La cascata fee con rete riemessa ottiene 1,79299%, con accesso a nuovi header. La Student-t e la Beta conditional hanno bias multi-step di segno opposto e con Bellman ottengono rispettivamente −0,427% e −0,096% rispetto all’immediato.
- **Prossima attività di sviluppo.** Verificare su segmenti cronologici di validation la sola risoluzione dei prefissi e la copertura dei nodi rari. Con pesi e donatori identici, otto fasce invece di quattro risparmiano 202.361 wei/gas in validation [111.735; 324.292]. La variante a otto fasce è rimasta sullo sviluppo. Per la **conferma prospettica** sono fissati i parent dal 1° gennaio al 14 febbraio 2027 UTC, il candidato a quattro fasce e due confronti appaiati. Il test indipendente è ancora da effettuare.
- **Materiale di lavoro.** [Report](report_timing_bellman_kairos.md) · [PDF](report_timing_bellman_kairos.pdf) · [Notebook eseguito](../../experiments/math_exp/control_exp/paper_timing_stopping.ipynb) · [Azioni e tabelle](../../outputs/control_exp/paper_stopping/) · [Candidato e impronte](../../outputs/control_exp/paper_stopping/validation_lock.json) · [Handoff corrente](handoff_2026_12_09_timing_e_inclusione.md).

### 10 dicembre 2026 · Previsione ML della fullness e confronto del timing

**Esito economico.** Stesso corpus e rolling K=5 del paper. Sul test storico di 321.066 origini KAIROS risparmia il **2,09788%** di base fee. La rete dei minimi scelta in validation risparmia **1,48447%** con la regola di costo (differenza appaiata −0,61342 punti, IC 95% giornaliero da −0,65976 a −0,56742) e **1,92424%** con la regola del minimo più probabile. L’estensione che sceglie i donatori per ottili della fullness prevista arriva all’**1,59683%** con la regola di costo. Il riferimento economico rimane KAIROS.

**Valore del condizionamento.** Con gli stessi donatori il CRPS a un blocco della rete dei minimi scende da **0,24048 a 0,22315**. A quattro blocchi passa da 0,24048 a 0,24029. Con la regola di costo il guadagno economico rispetto al modello non condizionato è positivo su 45/45 giorni e nei tre terzili della fullness osservata al parent. Il modello non condizionato sceglie sempre l’invio immediato. Le 70 feature iniziali usano soltanto i 20 blocchi già chiusi. I metodi diretti prevedono quattro fullness congiuntamente.

**Minimo esatto.** Sulle 150.405 origini di validation i 32 prototipi appresi dalla sola fullness, con tutta la coorte di training, raggiungono il **43,705%** di accuracy, contro **42,701%** di KAIROS. Il risparmio è **2,022%** contro **2,053%**, e il gap sopra l’oracolo è **3,312%** contro **3,285%**. Il criterio economico ha escluso la variante dalla selezione principale. Per rispondere anche alla domanda esplicita sul minimo esatto, un [audit retrospettivo separato](../../outputs/control_exp/paper_timing_ml/accuracy_audit_manifest.json) ha mantenuto pesi e regola hit fissati in validation. Sul test storico i prototipi raggiungono il **43,369%** contro **42,471%**, **2.883 minimi in più**, delta **+0,898 punti** [0,631; 1,154]. Il risparmio è **2,054%** contro **2,098%**, delta **−0,043 punti** [−0,085; −0,004]. Nei 34.329 casi in cui entrambi sbagliano e scelgono blocchi diversi i prototipi perdono più di quanto guadagnino dai minimi aggiuntivi. L’accuracy va ora verificata su un periodo indipendente con obiettivo dichiarato in anticipo.

**Materiale e ripresa.** [Report dettagliato](report_fullness_ml_kairos.md) · [PDF per il team](report_fullness_ml_kairos.pdf) · [Notebook eseguito](../../experiments/math_exp/control_exp/paper_timing_ml.ipynb) · [Metriche appaiate](../../outputs/control_exp/paper_timing_ml/paired.csv) · [Handoff con prompt](handoff_2026_12_09_timing_e_inclusione.md). Prima dell’esperimento Bellman, il successivo approfondimento proposto sul timing era localizzare, sullo sviluppo, i casi in cui i due modelli mancano entrambi il minimo ma incorrono in costi diversi. I periodi finali mempool restano riservati.

### 10 dicembre 2026 · La Beta della 7.2 cambia il confronto sul timing?

Il [notebook eseguito](../../experiments/math_exp/control_exp/paper_timing_beta.ipynb) riproduce il fit Beta del pilota e ristima le specifiche conditional e unconditional sulle sole 1.182.065 origini di training del paper. Validation e test usano gli stessi parent, le stesse scadenze, gli stessi punti Sobol e la stessa ricorrenza EIP-1559 del confronto originario. La Beta usa la quota di gas in livelli per prevedere entrambi i parametri di forma; la Student-t originaria usa il logit della quota e una scala costante. Entrambi i modelli vedono gli stessi segnali al parent.

Nel test storico di 321.066 origini, la Beta conditional rolling individua il minimo nel **21,820%** con la regola hit. Con la regola fee il risparmio è **−0,04581%**, rispetto a **−0,42751%** per la Student-t originaria, **−0,03473%** per la sua ricalibrazione esplorativa, **0%** per la Beta unconditional che invia subito e **+2,09788%** per KAIROS. Rispetto alla Student-t originaria la Beta migliora il risparmio di **0,382 punti** e perde **7,568 punti** di accuracy, con lo stesso verso in tutte le 45 giornate. Il condizionamento della Beta, rispetto alla sua variante unconditional, riduce l’accuracy di 1,338 punti e il risparmio di 0,046 punti.

La fullness reale media è 1,0113. La Beta conditional prevede 1,0883 e sceglie il primo blocco nell’84,98% delle origini con la regola fee. La Student-t prevede 0,9416 e sceglie il quinto nel 99,28%. Il vantaggio CRPS della Beta nel vecchio pilota riguardava 285 parent fuori dall’intervallo di training. Nel confronto del paper tutti i parent di validation e test rientrano negli intervalli dei due regressori. La prova è una sensibilità richiesta dopo aver consultato il test. [Risultati per ruolo e modello](../../outputs/control_exp/paper_timing_beta/beta_scores.csv) · [Confronti appaiati](../../outputs/control_exp/paper_timing_beta/paired_intervals.csv).

### Riunione del team del 9 dicembre 2026 · rilevanza delle feature e confronto temporale

**Quali informazioni aiutano l’inclusione?** «ANORA» è stato interpretato come ANOVA. Per l’esito binario il [notebook sulle feature](../../experiments/math_exp/control_exp/phase7_6_feature_relevance.ipynb) misura la devianza di modelli logistici annidati sul training. Sul giorno successivo rimuove e ristima un gruppo di feature alla volta, anche nel boosting con interazioni. Stessi scenari e stesse 15.654 coppie parent/hash del 13–21 luglio su 992 parent. I giorni sono le repliche temporali. Il Brier della logistica con priority ed età è 0,177305. Aggiungere l’età alla priority migliora il Brier di 0,049526 in media e migliora tutti i nove giorni. Nel boosting completo aggiungere la base fee migliora il Brier di 0,005910, sei giorni su nove, con segno positivo anche escludendo ciascuna data a turno. Nella logistica completa peggiora il Brier di 0,014677. Il pacchetto completo di mercato nel boosting guadagna 0,003809 a tre giorni, perde 0,002446 escludendo il 13 luglio e perde 0,000142 a sette giorni di training. È emersa una feature utile con interazioni. Il campione lascia aperta la stabilità del condizionamento nel tempo.

**Confronto richiesto da Montori, Ethereum, cinque blocchi.** Paper di Zyrianoff et al., sezioni IV–V e figure 2, 3, 7. Due protocolli, one-shot e cascata, con target nel primo minimo della base fee in wei. La metrica economica è la media per origine del risparmio relativo al blocco immediato. Il P50 storico entra tra le feature di KAIROS. Entrambe le politiche assumono esecuzione nel blocco scelto. Corpus Zenodo, quattro pesi distribuiti e 321.066 origini consecutive dall’8 giugno al 22 luglio; il training termina il 17 maggio, la validation il 7 giugno. Il [notebook](../../experiments/math_exp/control_exp/paper_timing_comparison.ipynb) genera decisioni per origine, tabelle per giorno e per offset, grafici, intervalli appaiati per ora e per giorno, impronte degli input e dei risultati.

| Politica rolling | Accuracy | Macro-F1 | Risparmio base fee | Sovracosto sull’oracolo |
|---|---:|---:|---:|---:|
| KAIROS originale | 42,471% | 41,994% | +2,098% | 3,594% |
| Student-t conditional, minimo più probabile | 29,388% | 10,189% | −0,425% | 6,126% |
| Student-t conditional, costo medio più basso | 29,370% | 10,092% | −0,428% | 6,129% |
| Student-t unconditional, entrambe le regole | 29,054% | 9,005% | −0,462% | 6,166% |

**Interpretazione del timing.** La conditional originaria aumenta l’accuracy di 0,334 punti rispetto alla unconditional e il risparmio di 0,034 punti per le rispettive regole. KAIROS resta avanti di 13,084 e 2,525 punti. In training la Student-t conditional prevede fullness media 0,936757 a fronte di 1,013446 osservata. In test la regola economica sceglie il quinto blocco nel 99,28% delle origini. Un controllo esplorativo successivo al confronto corregge la sola intercetta sul training di +0,195342. Il ritardo si riduce anche in validation. Nel test già consultato la perdita economica rolling scende a 0,035% e l’accuracy a 21,96%. La calibrazione della media spiega la tendenza ad aspettare, mentre individuare il minimo richiede anche informazione sulla distribuzione dei cinque prezzi. Il test pubblico si sovrappone parzialmente allo sviluppo storico di luglio. Il vantaggio di KAIROS compare anche prima del 6 luglio.

Le due analisi producono risultati locali rispettivamente in `outputs/control_exp/phase7_6/feature_relevance/` e `outputs/control_exp/paper_timing/`. Il confronto riguarda il momento di invio su Ethereum a parità di assunzione sull’esecuzione, con la sola base fee a carico di entrambe le politiche.

**Prossima domanda proposta.** Sul training e sulla validation del paper, quanto spesso il modello attribuisce il minimo a ciascuno dei cinque blocchi, e quanto spesso lo osserviamo davvero? Confrontare anche il costo previsto e realizzato di attendere ciascun offset rispetto a inviare subito. Leggere questi scarti per livello di fullness già osservabile al parent può distinguere un errore medio da un errore nella risposta alla congestione. Il [passaggio di consegne](handoff_2026_12_09_timing_e_inclusione.md) descrive il primo confronto appaiato. Il test pubblico già consultato resta il benchmark storico congelato.

### Nota di sessione — 9 dicembre 2026, chiusura della 7.6.6

**Esperimento.** Il [notebook eseguito](../../experiments/math_exp/control_exp/phase7_6_6_nonlinear_inclusion.ipynb) incrocia forma della curva e informazioni di mercato su 15.654 coppie parent/hash, 992 parent e 4.525 inclusioni del 13–21 luglio. Confronta tip ed età, aggiunta di base fee e fullness del parent, e aggiunta della fullness del figlio integrata sui 512 scenari originali Student-t a un lag. La finestra primaria è di tre giorni, la sensibilità di sette. Su 20–21 luglio sono confrontabili anche quattordici giorni. Logistica, cerniera continua nell’età, due GAM e due boosting hanno la stessa coorte. Il beneficio delle interazioni con i dati del parent ha motivato una rete monotona continua a otto unità, con due semi prefissati. Complessivamente 480 fit e 833.112 previsioni ex ante per i confronti. Probabilità delle logistiche simple e conditional identiche alla 7.6.4 su tutte le 31.308 chiavi giorno/finestra/parent/hash per famiglia.

**Risultati a tre giorni.** Brier medio giornaliero 0,177305 per la logistica semplice e 0,173813 per la soglia semplice. Quest’ultima migliora sette date su nove e conserva un vantaggio di almeno 0,002892 escludendo una data a turno. Migliorano log loss, errori a pari peso per parent e sugli hash recenti. Il GAM sul tip arriva a 0,174845, il GAM completo a 0,175910. La rete semplice raggiunge 0,173718 con il seme primario e batte la soglia in quattro date su nove. La rete conditional arriva a 0,179404 e migliora la propria versione semplice in una sola giornata.

**Contributo del mercato.** Con il boosting con interazioni i Brier sono 0,177124 semplice, 0,174872 al parent e 0,173314 conditional. Il guadagno della conditional sulla versione semplice è 0,003809 su nove giornate, con cinque vittorie. Omettendo il 13 luglio diventa −0,002446. Rispetto alla soglia semplice il guadagno è 0,000499 con quattro vittorie. Per lo stesso boosting a sette giorni il Brier è 0,178321 conditional contro 0,178180 semplice. Limitando tutte le finestre al 20–21 luglio, i guadagni della conditional sono −0,004297, −0,007048 e −0,015916 rispettivamente a tre, sette e quattordici giorni. La rete a sette giorni raggiunge un sostanziale pareggio con il seme primario (0,176193 conditional e 0,176207 semplice). La forma e il periodo influiscono sul risultato. Le repliche contigue e la composizione variabile dello storico lasciano aperta la generalizzazione.

**Decisione di sviluppo.** Conservare la soglia semplice come riferimento interpretabile e il boosting conditional con interazioni come candidato per il segnale di mercato. Le vere probabilità condizionate a informazioni osservabili più ricche possono migliorare il Brier atteso. Parent e conditional integrata dispongono delle stesse osservazioni all’offerta e stimano la marginale con due procedimenti diversi. Il Brier della probabilità calcolata con il figlio realizzato è soltanto una diagnostica. L’età della fonte descrive un hash pending e il confronto lascia aperta la trasferibilità a un invio controllato.

**Riproduzione e verifiche.** Python 3.11 del progetto, cache locali, scikit-learn 1.7.1 per gli alberi. Risultati separati in `outputs/control_exp/phase7_6/nonlinear_inclusion/`, con previsioni per offerta, punteggi per giorno, calibrazione, supporto e curve. Le previsioni dei sei modelli principali coincidono fra riesecuzioni. Verificate la monotonia e la media diretta dei 512 scenari. Sulle due date finali dello **sviluppo**, un controllo indipendente della rete con seme 42 riproduce 18 Brier e 54 previsioni puntuali entro 5,6 × 10⁻¹⁷. Il fit parent del 18 luglio con seme 142 ha richiesto una tolleranza più stretta dell’ottimizzatore. Architettura, penalità e criterio di accettazione sono rimasti quelli del confronto. Superati 69 test mirati. Il lavoro svolto riguarda l’inclusione a un blocco.

### Nota di sessione — 9 dicembre 2026, chiusura della 7.6.5

**Domanda e protocollo.** Quanta storia dei blocchi migliora la distribuzione prevista della fullness di h+1? Nove repliche giornaliere dal 13 al 21 luglio UTC con sette giorni di training precedenti ciascuna. Stessi parent, stessa base fee e Student-t con masse a 0 e 2. Confrontati sette ordini da 1 a 200, una sintesi dei 19 lag precedenti al parent e una penalità ridge fissata a 0,01 oltre al fit libero. Per ogni giorno sono disponibili previsioni, CRPS, RMSE, bias e copertura. [Notebook eseguito](../../experiments/math_exp/control_exp/phase7_6_5_fullness_lags.ipynb).

**Evidenza.** Su 59.167 target, il CRPS a pari peso per giorno scende da 0,251182 a un lag a 0,249437 a 50 lag (−0,69%, miglioramento in 8 giorni su 9). Il 19 luglio peggiora di 0,002868. A 100 e 200 lag il CRPS è 0,249482 e 0,249744. Sul training la log-verosimiglianza libera migliora per tutti gli ampliamenti. La sintesi compatta ottiene 0,250957. La penalità provata modifica poco le differenze. Sul 13 luglio il massimo scarto fra 1.536 scenari appaiati del riferimento originale e della nuova stima è 0,00000107 sulla scala [0,2].

**Dipendenza e decisione.** Con 50 lag l'autocorrelazione al primo ritardo degli errori di fullness è −0,117 (IC95% HAC −0,132 a −0,101). Le correlazioni residue contemporanee con log1p(p50) e log1p(p90) sono −0,238 (−0,262 a −0,214) e −0,347 (−0,373 a −0,321). Campione con percentili osservati, 59.122 coppie. Il notebook riporta p-value puntuali e sensibilità alla banda HAC. Conservare il riferimento a un lag e 50 lag come confronto predittivo di sviluppo. Nove giorni contigui consentono una conclusione locale. L'effetto sul costo e lo stato da utilizzare in Bellman restano aperti.

### Nota di sessione — 8 dicembre 2026, chiusura della 7.6.4

**Controllo del 14 luglio.** [Notebook eseguito](../../experiments/math_exp/control_exp/phase7_6_4_pending_inclusion.ipynb), sezioni 2 e 8. Riconciliate le 1.764 etichette su 107 parent con gli elenchi di hash RPC locali. Stima alternativa con SLSQP, gradienti numerici e integrazione per parent sugli stessi scenari Student-t. Scarto massimo delle probabilità rispetto alla 7.6.3 inferiore a 0,00001. Nessun errore rilevato nei calcoli controllati. Restano condivisi il campione e il generatore di mercato. A 7 giorni la log loss penalizzata di training scende da 0,41984 a 0,38361 passando da priority-log al condizionato. Il Brier del giorno successivo passa da 0,23073 a 0,35885 già aggiungendo la sola base fee, a 0,23121 aggiungendo soltanto X corrente e a 0,35224 con il condizionato completo. La garanzia di miglioramento del rischio quadratico atteso per le vere probabilità condizionate non si estende automaticamente a modelli stimati su dati storici.

**Protocollo.** Stesse 15.654 coppie parent/hash, 992 parent, nove giornate 13–21 luglio UTC e stessi scenari della 7.6.3. Ricalibrazione giornaliera. Varianti separate per hash recente (osservato dopo il cutoff precedente), log(1 + età in secondi), tre indicatori del nonce e combinazione età più indicatori. Gli indicatori segnalano riferimento mancante per il nonce, salto osservato nella sequenza e più hash pendenti dello stesso mittente con lo stesso nonce. Nessuno certifica l'eseguibilità. Età misurata dalla prima osservazione della fonte con TTL di due ore.

| Brier medio giornaliero | Base | Recente | Età | Nonce | Età e nonce |
|---|---:|---:|---:|---:|---:|
| Priority-log 3 g | 0,22683 | 0,20366 | 0,17731 | 0,21692 | 0,17486 |
| Priority-log 7 g | 0,22686 | 0,20293 | 0,17936 | 0,21107 | 0,17631 |
| Conditional-log 3 g | 0,25147 | 0,22727 | 0,19473 | 0,22934 | 0,18384 |
| Conditional-log 7 g | 0,24121 | 0,21716 | 0,18767 | 0,21803 | 0,18100 |

**Interpretazione.** La sola età migliora tutti e quattro i riferimenti in 9 giornate su 9. Ingresso osservato nel 45,39% dei casi recenti e nel 20,53% dei precedenti. Differenza media di +18,62 punti percentuali nelle 645 celle con entrambi i gruppi, stesso parent e stessa fascia di tip. Il 12 luglio l'età mediana è 142,43 secondi e manca un riferimento sul nonce per il 94,46% delle righe. Nelle 458 osservazioni critiche del 14 luglio la media del condizionato a 7 giorni scende dal 95,98% al 62,69% con età e nonce, a fronte del 33,19% osservato. Rimane una sovrastima.

**Decisione di sviluppo proposta.** Priority con età a 3 giorni come riferimento semplice. Aggiungere i nonce riduce il Brier complessivo ma migliora solo 4 giornate su 9 rispetto alla sola età e peggiora sugli hash recenti (0,22346 → 0,23178) e a pari peso per parent (0,17059 → 0,17159). Conservare la combinazione, i 7 giorni e il condizionato come confronti. Nessuna conclusione causale sull'attesa. Prima di introdurre l'età in Bellman discutere con Alessio origine dell'età, aggiornamento in caso di sostituzione, durata dei blocchi e trasferibilità agli invii controllati. Stato del controllo, M e convenzione a q=0 invariati.

**Riproduzione.** Eseguire il notebook con Python 3.11 della `.venv` e cache locali. [Modulo pending](../../experiments/math_exp/control_exp/pending_inclusion.py), [funzioni condivise](../../experiments/math_exp/control_exp/inclusion_extension.py) e [test](../../tests/test_mempool_extension.py). Prima prova sul 13 luglio. Due esecuzioni concordano su 31.308 righe di previsioni con 10 varianti per riga. Verificate le aggregazioni e riprodotte tutte le 88.005 righe di previsione della 7.6.3. Output separati in `outputs/control_exp/phase7_6/pending_inclusion/` con 15 CSV e configurazione. Passati 59 test mempool e Ruff. Vulture segnala gli stessi tre parametri dei mock RPC della fase precedente. Nessun download, commit o push.

### Nota di sessione — 8 dicembre 2026, chiusura della 7.6.3

**Protocollo.** [Notebook eseguito](../../experiments/math_exp/control_exp/phase7_6_3_temporal_stability.ipynb), [funzioni condivise](../../experiments/math_exp/control_exp/inclusion_extension.py) e [test](../../tests/test_mempool_extension.py). Prima replica del 13 luglio su 3.108 coppie e 116 parent. Sul 13–21 luglio abbiamo valutato 15.654 coppie distinte parent/hash, 992 parent e 4.525 inclusioni. Ogni giornata ha lo stesso peso nella metrica primaria. Nessun dato successivo al 21 luglio entra nella stima o nella valutazione.

La Student-t è ristimata ogni mezzanotte UTC sui giorni disponibili dal 6, fino a 14 giorni precedenti. Scenari comuni a tutte le stime della giornata. Il confronto tra fit aggiornato e fit della vigilia riguarda solo l'inclusione, la sua standardizzazione, il supporto e la costante. Ogni esito di training è disponibile strettamente prima del rispettivo confine. Stesse chiavi per giornata dopo l'esclusione dei gruppi sender/nonce visti nell'unione dei training prima dei filtri economici.

| Storico | Brier costante | Brier priority-log | Brier conditional-log | Log loss priority-log | Supporto ex ante |
|---|---:|---:|---:|---:|---:|
| 1 giorno | 0,23796 | 0,23652 | 0,24183 | 0,68381 | 41,67% |
| 3 giorni | 0,23533 | 0,22683 | 0,25147 | 0,66603 | 68,76% |
| 7 giorni | 0,23525 | 0,22686 | 0,24121 | 0,67220 | 76,30% |

**Storico e pesi.** Priority-log a 7 giorni migliora il Brier rispetto a 3 giorni in 6 giornate su 9. Il vantaggio medio cambia segno escludendo una giornata alla volta. A 3 giorni la log loss e il peggior Brier giornaliero sono inferiori. A 7 giorni migliorano la copertura e lo scarto assoluto medio tra previsioni e frequenze giornaliere (9,55 contro 11,10 punti percentuali). A pari peso per riga vince priority-log a 7 giorni (0,20939). A pari peso per parent vince la costante a 1 giorno (0,24267). Confronto supplementare sul solo 20–21 luglio aggiornando i fit ogni giorno, conditional-log a 7 giorni 0,21216, a 14 giorni 0,23015, costante a 14 giorni 0,22687. Due date non bastano per scegliere la finestra lunga.

**Frequenza.** Dal 14 al 21 luglio priority-log a 3 giorni ottiene Brier 0,23180 aggiornando ogni giorno, 0,23114 aggiornando nei giorni pari e 0,22991 nei dispari. Il fit della vigilia è migliore in 6 giornate su 8. A 7 giorni i valori sono 0,23267, 0,23238 e 0,23506. Il beneficio della ricalibrazione dipende dalla finestra e dalle giornate. Le date condividono parte del training. Nessuna conclusione inferenziale sulla frequenza ottimale.

**Diagnosi.** Il 12 luglio pesa il 44,81% del training 6–19, con 6,23% di inclusioni e 86,18% delle offerte nella fascia (1.000, 100.000] wei/gas. La diversa composizione limita l'interpretazione come cambio strutturale. Conditional-log a 7 giorni perde contro priority-log in 7 giornate su 9. Il 14 luglio tutte le 458 previsioni sopra il 90% della finestra a 7 giorni ricadono su 20 parent, con 95,98% previsto contro 33,19% osservato. Senza il 14 il divario medio di Brier scende da +0,01435 a +0,00096. Tip zero il 20 e 21 luglio, rispettivamente 22/49 e 10/414 inclusioni. Rimane aperta la specifica a zero.

**Decisione di sviluppo proposta.** Conservare priority-log a 3 giorni con aggiornamento giornaliero come riferimento comune, a 7 giorni come confronto di copertura e calibrazione e a giorni alterni come sensibilità. Mantenere conditional-log per studiare la dipendenza del kernel. Nessuna modifica a Bellman o alla specifica di Alessio. Il campione non identifica effetti causali delle offerte.

**Riproduzione.** Eseguire tutte le celle in ordine dalla radice con il kernel Python 3.11 della `.venv`. Solo cache locali e output separati in `outputs/control_exp/phase7_6/temporal_stability/` (15 CSV e configurazione). Due esecuzioni concordano su 53 configurazioni e 88.005 righe di previsioni appaiate. Verificati separatamente i calendari e le tre ponderazioni. Riprodotti anche i risultati della 7.6.2, con file precedenti invariati. Passati 58 test con `PYTHONPATH="$PWD:$PWD/src" .venv/bin/python -m pytest -q tests/test_mempool*.py` e Ruff sui file interessati. Vulture segnala tre parametri preesistenti dei mock RPC, mantenuti per le firme dei callback. Nessun download, commit o push.

### Nota di sessione — 8 dicembre 2026, chiusura della 7.6.2

Riesecuzione offline delle 16 giornate dal 6 al 21 luglio, con 114.766 stati e 826.463 coppie parent/candidato prima dei filtri. Stesse previsioni e metriche nei due run. Le sole differenze nel calendario iniziale riguardano la presenza in cache dei due ZIP di validation. Controllati i checksum dei 2.010 download delle 15 giornate aggiuntive e superati 57 test.

La validation interna contiene 3.405 coppie su 234 parent, di cui 1.059 incluse. Le finestre modificano la storia dell'inclusione. La dinamica Student-t resta stimata sui 14 giorni di sviluppo. La costante stima la frequenza di inclusione nel training della finestra corrispondente.

| Giorni | Righe train | Supporto ex ante | Brier costante | Brier priority-log | Brier conditional-log | Log loss conditional-log |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.259 | 34,46% | 0,21457 | 0,21662 | 0,26974 | 1,87075 |
| 3 | 4.355 | 73,75% | 0,21616 | 0,21678 | 0,26538 | 0,74357 |
| 7 | 12.249 | 82,46% | 0,21507 | 0,21379 | 0,21158 | 0,60660 |
| 14 | 39.423 | 97,79% | 0,22476 | 0,23155 | 0,22897 | 0,65998 |

La conditional a 7 giorni riduce il Brier dell'1,03% rispetto alla priority-only. Il divario conditional meno priority è −0,00664 il 20 luglio e +0,00292 il 21. A 14 giorni entrambe peggiorano e la costante batte le due logistiche. Il 6–12 luglio pesa il 68,93% del training esteso e presenta un tasso di inclusione del 17,52%, contro il 28,30% della settimana più recente e il 31,10% in validation. La composizione del campione può contribuire alla sottostima. Un maggiore supporto non basta a garantire un errore minore.

**Ripresa in 7.6.3.** Ripetere i confronti su finestre cronologiche mobili, con lo stesso insieme di target per i modelli in ciascuna finestra. Controllare calibrazione, dipendenza per parent e differenze nella composizione delle offerte prima di scegliere quanto storico usare. Le tabelle giornaliere e il riferimento costante sono riproducibili nella sezione 5.1 del notebook.

### Nota di sessione — 8 dicembre 2026, ripresa del 18 luglio

- Verificati i checksum dei download dal 6 al 18 luglio e delle tabelle completate fino al 17. Il pilota del 19 è riutilizzabile. Il 18 luglio sono disponibili 44 blocchi RPC su 132. La prima richiesta mancante riguarda il blocco 25.558.284. Restano da completare il 18 e i due giorni di validation interna, 20 e 21 luglio.
- Un file `.network.lock` preesistente impediva la ripresa. Ora il sistema operativo gestisce l'esclusione fra processi locali tramite `flock` e rilascia il lock alla chiusura del processo. Il file rimane nella cartella. Verificati la ripresa offline fino alla prima richiesta mancante, il rilascio dopo un arresto improvviso e 57 test mempool. Riavviare il kernel e rieseguire in modalità estesa per caricare la modifica.

### Nota di sessione — 8 dicembre 2026, ripresa dopo HTTP 429

- Il 6 luglio è completo e riletto dalla cache con 7.178 stati, 41.157 candidati e 1.874 righe dopo i filtri economici. Il 7 luglio ha superato l'audit dell'archivio. Sono verificati la chain e i primi nove blocchi campionati. Flashbots RPC ha risposto con HTTP 429 sul blocco 25.482.912. Mancano ancora i risultati della validation multigiorno.
- Il modulo `mempool_extension.py` ora attende due secondi prima di ogni nuova richiesta RPC. In caso di 429 riprova lo stesso blocco fino a cinque volte con attese crescenti, rispettando Retry-After. Le cache verificate si leggono senza pause. Verificata offline la ripresa al blocco mancante senza modificare il registro. Superati 55 test. La ripresa online richiede un riavvio del kernel e l'esecuzione di tutte le celle in modalità estesa.

### Nota di sessione — 8 dicembre 2026, audit e avvio della 7.6.2

- **Disegno.** Sviluppo dal 6 al 19 luglio UTC, finestre finali di 1, 3, 7 e 14 giorni. Validation interna fissa il 20–21 luglio. Per isolare la storia dell'inclusione la Student-t rimane stimata sulla finestra più ampia. Nessun uso della validation finale o del test della fase 10.
- **Blocchi reali.** 114.782 blocchi nel calendario di 16 giorni. Dei 13.147 parent utili del 20–21 luglio, l'86,35% rientra nell'intervallo di base fee del giorno precedente, il 99,985% in quello di tre giorni, il 100% in quello di sette e quattordici. È copertura marginale sui blocchi. Il supporto congiunto sulle offerte richiede la mempool.
- **Pilota.** Replay del 19 luglio riconciliato con 7.168 stati e 22.632 candidati. Dopo i filtri, 728 righe di training e 531 di validation su 32 parent. Copertura ex ante da 0% a 21,43% aumentando il training da 4 ore a tutta la storia utile. Brier finale priority-log 0,19811 e conditional-log 0,23477. Nelle 175 osservazioni sotto il minimo di base fee il condizionato stima il 67,86% di inclusioni contro il 33,14% osservato. Nel range di base fee il suo Brier migliora di 0,00722 rispetto al riferimento, mentre sui 158 casi a supporto congiunto osservato peggiora di 0,01566. Analisi descrittiva su un solo giorno.
- **Riproduzione e limiti.** Eseguire il notebook con `MODE = "pilot"` per la replica offline oppure `MODE = "extended"` e `DOWNLOAD = True` per completare le giornate mancanti. Cache e risultati separati in `outputs/control_exp/phase7_6/`. Il tentativo sul 6 luglio si è fermato alla risoluzione DNS, zero byte acquisiti. Mancano 15 archivi e le relative verifiche RPC. Verificato il flusso su 16 giorni con blocchi reali ed etichette sintetiche soltanto come test del codice. Superati 52 test mempool. Ripetendo il pilota gli otto file di risultato sono identici.

### Nota di sessione — 6 dicembre 2026, chiusura tecnica della fase 7.4

- **Ambito:** corretto solo il notebook 7.4 e rigenerati i cinque artefatti sotto `outputs/control_exp/mempool_pilot/2026-07-19/phase7_4/`. Parametri 7.1–7.3, sorgenti KAIROS e specifica matematica di Alessio invariati.
- **Verifiche:** eseguite tutte le 20 celle di codice in ordine in IPython in-process (grafici e output conservati), validato nbformat; asserzioni sul limite fisico, marginali e supporto superate. I quattro CSV e il JSON pubblicati coincidono byte per byte con i risultati della riesecuzione; Brier ex-post e coperture identici alla versione precedente. Risultati quantitativi riportati in 7.4. Il primo tentativo di esecuzione della copia temporanea si è fermato su un assert DataFrame non scalare; corretto con doppia riduzione e rieseguito integralmente prima di sostituire i risultati locali.
- **Limiti e ripresa:** nessun nuovo download, fit, dipendenza, commit o push. Restano aperti il trattamento prudenziale fuori supporto, la calibrazione multi-giornata, q=0 e l'analisi di regolarità teorica. Nessun nuovo solver implementato; prossimo passo fase 7.5.

### Nota di sessione — 5 dicembre 2026, completamento delle verifiche critiche 7.3

- **Implementazione:** aggiunte le sezioni 9–14 al notebook `phase7_3_inclusion_models.ipynb`, utilizzando i dataset e le funzioni esistenti. Audit tip zero, sei fit semplici su sample esteso, metriche comparabili, supporto congiunto, proxy di anzianità, stabilità interna e salvataggio separato dei risultati. Tutte le nuove celle eseguite, modello/risultati originari conservati. Parametri esplorativi distinti in `critical_candidate_models.json`; nessuna sostituzione implicita della calibrazione precedente.
- **Risultati:** 0/15 e 2/2 inclusi a zero in train/validation; priority-only log migliora il Brier (0,19528 su 529 righe) ma non vince nella finestra interna. Solo 29,76% della validation estesa coperto nel criterio congiunto. Differenza di frequenza tra hash osservati recentemente e precedentemente; relazioni osservazionali, campione piccolo. Tutte le cifre e limiti nella sezione 7.3.
- **Decisione operativa:** 7.4 pronta per un'implementazione tecnica, non per certificare la politica finale. Chiarire la specifica a zero con Alessio, ampliare dati dopo l'integrazione del kernel, testare candidati non lineari prima della selezione definitiva; non promettere un guadagno economico sulla base del Brier. Nessun nuovo download, modifica a math_correction.md, commit o push.

### Nota di sessione — 5 dicembre 2026, verifica delle fasi 7.1–7.3 e aggiornamento roadmap

- **Provenienza:** ultima conversazione diramata: Emanuele ha implementato, eseguito e pubblicato i notebook delle tre sottofasi e aggiornato la loss. Controllati i notebook locali versionati, i commit e gli artefatti del pilota 19 luglio; HEAD coincide con origin/math-dev nella copia locale. Nessun fetch o push effettuato.
- **Verifica:** nbformat valido; 10/10, 17/17 e 10/10 celle di codice non vuote eseguite senza errori salvati nei tre notebook. Ricalcolata M dai dati della 7.1, ricontrollati i conteggi/split della 7.2 e il benchmark non condizionato; i risultati della 7.2 erano già stati riprodotti nella sessione del 04/12. Rieseguita in memoria tutta la calibrazione della 7.3 (escluso il salvataggio, grafici non mostrati), con confronto dei coefficienti e delle metriche dei file salvati; corrispondono entro tolleranza numerica. Verifiche aggiuntive: Brier dentro/fuori range B, diagnostica ipotetica q=0. Risultati e limiti riportati nelle sezioni 7.2–7.3. Nessuna modifica a notebook o risultati.
- **Decisioni operative:** Student-t primo candidato per la fullness, Beta alternativa (migliore fuori range); mantenere benchmark e nessuna scelta economica definitiva. La sigmoide condizionata è un candidato strutturale, non il migliore sulla validation; non basta passare i test di monotonia e di range. Risolvere q=0 e supporto prima del solver, poi verificare marginalizzazione e percorsi congiunti in 7.4. Valutare modelli più complessi dopo una prima pipeline tecnica completa, in 7.6/8; correzioni scientifiche essenziali non devono essere rimandate.
- **Ambito:** aggiornato soltanto il documento locale della roadmap. Nessun download aggiuntivo, modifica al modello matematico di Alessio, commit o push. Le valutazioni restano riferite a un solo giorno di sviluppo, non al test finale.

### Nota di sessione — 3 dicembre 2026, revisione della normalizzazione della fullness

- **Decisione:** Alessio richiede X ∈ [0,2], riportato da Emanuele dopo la chiusura iniziale della fase 7.1. Ripristinata X = 2 × gas_used / gas_limit. La sezione di calibrazione del documento originale usa [0,1]: nella fase 7.2 tale scala è solo una coordinata interna Y = X/2 per logit e Beta, non lo stato restituito. Non modificato il documento di Alessio.
- **Implementazione:** aggiornate le celle di normalizzazione e verifica del notebook 7.1, eseguite tutte le dieci celle di codice non vuote in IPython in-process dopo il blocco del kernel locale nel sandbox; notebook salvato con output. Rigenerati states.csv e transitions.csv e verificata l'identità di tutte le colonne non legate a X rispetto ai file precedenti; x e target_x raddoppiate, range osservato [0, 1,9999998]. 7.168 stati, 7.167 transizioni, stesso split e base fee. penalty.json dichiara fullness_range [0,2]; M e sensitivity verificati identici.
- **Ripresa:** fase 7.1 resta conclusa; fase 7.2 pronta con dati aggiornati. Le istruzioni in chat per 7.2 usano coordinate interne [0,1] per le distribuzioni e output [0,2]; nessun notebook 7.2 modificato, nessun nuovo download o commit. Nessun conflitto ADR.

### Nota di sessione — 3 dicembre 2026, chiusura fase 7.1

- **Verifica:** notebook `experiments/math_exp/control_exp/phase7_1_data_&_penality.ipynb` eseguito da Emanuele; tutte le dieci celle di codice non vuote hanno output o conteggio d'esecuzione, nessun errore salvato. Artefatti `states.csv`, `transitions.csv`, `penalty_sensitivity.csv`, `penalty.json` verificati indipendentemente in lettura: range, continuità delle altezze, separazione temporale (confine 19 luglio 17:26:24 UTC), corrispondenza della fullness target e della base fee successiva, P50 mancante solo per il blocco vuoto, ricalcolo di M. Corpus Ethereum e checksum nel report.
- **Risultati:** M = 4.580.902.140,59545 wei/gas. Per 3/4/5 sigma: M rispettivamente 3,4591/4,5809/5,7027 gwei/gas, superamenti training 3/3/2 su 4.611, validation 2/2/2 su 1.960 costi. Con 4 sigma, 0,0651% training e 0,1020% validation contro 0,00317% della normale teorica. Massimi osservati 74,7983 e 124,8377 gwei/gas: il riferimento non è un limite hard né prova di normalità. Nel caso sintetico, elevare M da 3 a 4 sigma rende ottima la priority alta tra le due offerte considerate.
- **Limiti:** un solo giorno, sensibilità economica sintetica non empirica; 15 gas limit distinti, parametro tecnico conservato. Non ancora stimata la distribuzione condizionata o l'inclusione. Nessuna modifica al notebook, ai dati o al codice, nessun nuovo download, commit o push; sola roadmap aggiornata. Nessun conflitto ADR.
- **Ripresa:** fase 7.2 con le 4.611 transizioni train e 1.959 validation di `transitions.csv`. Trattare esplicitamente lo zero osservato e non escluderlo dalle transizioni; confrontare i quattro candidati sugli stessi target. Tenere distinta la calibratura di M dall'ottimizzazione economica nella fase 7.5.

### Nota di sessione — 3 dicembre 2026, allineamento alla matematica corretta

- **Riferimento:** commit cd058031, math_correction.md e spiegazione audio di Alessio trascritta in chat. Emanuele conferma stato con fullness e base fee, range [0,1] per fullness, costo per gas, maxFeePerGas trascurato e probabilità trascurabile (non necessariamente nulla) a priority zero.
- **Interpretazione:** regime inattivo e attivo distinti; ingresso con ottimizzazione immediata della priority; M alla mancata inclusione in entrambi i regimi. Nel nuovo documento q indica la priority candidata e π la probabilità; le note e i notebook storici mantengono la precedente notazione.
- **Ambito:** sola roadmap; nessuna nuova stima, download, modifica a codice, notebook o dati; nessun commit o push. Nessun conflitto ADR introdotto.
- **Ripresa:** 7.1, vista derivata e penalità per gas senza riscrivere i risultati precedenti.

### Nota di sessione — 30 novembre 2026, accordi dell’incontro

- **Scadenza.** La penalità elevata riguarda esplicitamente l’episodio che arriva al termine di `h+5` senza alcun invio. La prima offerta resta possibile per `h+5`. Per verificare l’accordo, contare separatamente mancati invii, invii senza inclusione entro la scadenza e inclusioni. Il Bellman a due blocchi addebita oggi lo stesso `M` a tutti i mancati ingressi. Prima di estenderlo decidere il costo terminale del pending. Un `M` finito incentiva il comportamento modellato. La probabilità effettiva di ciascun esito va misurata.
- **Calibrazione.** Interpretare «media + 4 deviazioni standard» come riferimento per `M` per il singolo trasferimento, in linea con il punto 2 della guida all’incontro. Stimare i momenti sulla somma delle fee appaiate, `F = base fee + tip effettivo`, usando soltanto dati di sviluppo già disponibili. Per la prima prova si può usare come proxy per blocco `F = base fee + P50 del tip effettivo`. Misurare la quota di superamenti e confrontarla con la coda della normale approssimata. La scelta tra proxy da blocchi chiusi, fee effettive della classe di riferimento e offerte nella mempool resta da verificare. Moltiplicare il riferimento per `L = 21.000` per ottenere `M` in wei se `F` è in wei/gas. `maxFeePerGas` è un parametro EIP-1559 distinto.
- **Inclusione.** Lettura delle sezioni 4 e 6–8 del paper completata. Il suo stimatore Monte Carlo e la ricerca del prezzo minimo motivano la prova a un blocco della fase 7. La soglia `α` è una diagnostica della curva e la politica continua a scegliere tramite Bellman. Nessun nuovo fit eseguito.

- **Verifica di avvio della fase 4.** Rilette localmente le 22.632 etichette e collegate alle osservazioni della fase 3. Confermate 442 inclusioni e 903 assenze con 21.000 gas dichiarati e cap sufficiente. Controllata la mancia pagabile rispetto alla base fee del prossimo blocco.

### Nota di sessione — 30 novembre 2026, chiusura del pilota di fase 6

- Il notebook eseguito contiene il caso sintetico, il confronto tra kernel e la spiegazione delle tre decisioni. Confermate le 18 combinazioni con la stessa azione iniziale, i 72 episodi appaiati con la stessa storia di azioni e i 16 percorsi indeterminati su 144, contando i due kernel.
- Verifica di sensibilità eseguita in memoria sullo stesso giorno e a due blocchi, con `M` e cap fissi. Selezionate nove origini a intervalli regolari nell'elenco delle 1.814 origini già ammissibili, includendo le tre iniziali. La griglia aggiunge 85.000, 144.218 e 561.159 wei/gas come punti intermedi tra le offerte positive esistenti.
- Sulle tre origini iniziali, la griglia più fine conserva tutte le prime azioni. Sulle nove origini, cambia un solo tip su 54 combinazioni di origine, cap e `M`. A 25.569.709, con cap automatico e `M` alta, entrambi i kernel passano da 188.437 a 561.159 wei/gas. La scelta tra attendere e inviare coincide su tutte le configurazioni. Le prime azioni dei due kernel coincidono su tutte le 54 combinazioni con entrambe le griglie.
- La prova riguarda le decisioni e i costi attesi di Bellman su un giorno di sviluppo. Prima dell'estensione a cinque blocchi, discutere con Alessio la regola prudenziale fuori supporto e il costo del pending oltre scadenza. La calibrazione di `M` resta aperta. La chiusura documentale aggiorna questa roadmap.

### Nota di sessione — 30 novembre 2026, preparazione guidata e prova offline della fase 6

- **Ambito e Git.** Branch `math-dev`, HEAD `95a8057f`, allineato al riferimento locale `origin/math-dev`. La roadmap e i materiali delle fasi precedenti erano già non tracciati. Modificata solo questa roadmap. Il notebook proposto `experiments/math_exp/control_exp/phase6_bellman_pilot.ipynb` sarà scritto da Emanuele. Zero nuovi byte HTTP. Nessun commit o push.
- **Verifica numerica.** Esecuzione in memoria con `PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg .venv/bin/python -`. Prima un caso sintetico con `M = 20`. I costi Bellman per attesa e tip 1/3 a un blocco sono 20, 15,5 e 14,4. A due blocchi sono 13, 9,9 e 12,65, uguali all'enumerazione di tutte le scelte ammissibili dopo ciascun mancato ingresso. Verificati inclusione certa e impossibile, mantenimento di un'offerta attiva, scadenza e monotonia del costo ottimo al crescere di `M`. Con tip 3 già attivo, il caso sintetico può pagare 21 anche con `M = 20` perché la cancellazione è indisponibile.
- **Pilota riproducibile.** Ricaricati offline i notebook delle fasi 4–5 e il Corpus locale validato da Blockweaver. Verificato il confine temporale delle etichette e delle 4.611 coppie di training. Scelte le origini 25.568.240, 25.569.223 e 25.570.197, prima, centrale e ultima tra 1.814 origini ammissibili per copertura e finestra. La selezione usa covariate di mercato e supporto del training, senza etichette d'inclusione delle origini. Il secondo stato viene simulato dai donatori di training. Costi totali in wei per 21.000 gas, con i due cap fissi della fase 5 e le quattro offerte 70.000, 100.000, 188.437 e 933.881 wei/gas.
- **Scelte sperimentali sulla penalità e sul supporto.** `M` comune ai due cap e ai due kernel, pari a 0,75, 1,25 o 2 volte `L * (mediana base fee del training + massimo tip della griglia)`. Valori 697.164.599.250, 1.161.940.998.750 e 1.859.105.598.000 wei. La scadenza chiude la valutazione; non cancella un'offerta pubblica. Se il cap è sotto la base, l'inclusione è impossibile. Se `q` è fuori supporto, Bellman usa il maggiore tra costo d'inclusione e valore di continuazione per scenario, senza assegnare una probabilità. L'episodio simulato si arresta come indeterminato, con costo e penalità mancanti. Il fallback di mercato «solo X» resta quello della fase 5 ed è distinto dal fuori supporto di `q`.
- **Risultati del confronto.** Stessa prima azione nei due kernel in tutte le 18 combinazioni di origine, cap e `M`, con monotonia del costo ottimo in ciascuna configurazione. Differenza massima tra i valori iniziali circa 0,000000000849 ETH. A `M` centrale, tutti scelgono 70.000 wei/gas e le storie delle azioni coincidono nei 72 episodi appaiati. Per kernel, su 36 episodi col cap automatico: 9 inclusioni, 22 scadenze e 5 indeterminati. Col cap stretto: 4, 29 e 3 rispettivamente. Nessun fallback di mercato nei percorsi simulati. In 22 traiettorie, contando entrambi i kernel, il tip di 70.000 wei/gas viene mantenuto e incluso al secondo blocco.
- **Tre decisioni da discutere.** Con cap automatico e `M` bassa, a 25.568.240 aspettare vale 0,69716 µETH, contro 0,76818 µETH per la migliore offerta positiva nell'indipendente. Con `M` centrale, a 25.569.223 inviare 70.000 vale 0,96833 µETH contro 1,03181 µETH per aspettare. Con `M` alta a 25.570.197, il cap automatico favorisce 933.881 wei/gas; il cap stretto rende uguali i valori stimati delle tre offerte da 100.000 in su e lo spareggio conserva la più bassa.
- **Limiti e ripresa.** Un giorno di sviluppo, orizzonte massimo di due blocchi, griglia invariata, inclusioni controfattuali e pochi episodi simulati. Il modello della fase 4 resta da validare su altri periodi e sulle offerte al primo invio. I risultati non calibrano `M` e non valutano il pending oltre scadenza. Nessun conflitto con ADR 0009. Inserire le celle, riprodurre i numeri e discutere con Alessio i due valori esterni di `M` e la regola prudenziale prima di raffinare la griglia o estendere a cinque blocchi.

### Nota di sessione — 29 novembre 2026, chiusura del pilota di fase 5

- Emanuele ha eseguito il notebook di fase 5. Gli output salvati confermano la prova iniziale con 18 donatori, 4.611 coppie di mercato prima del confine di training, il controllo della `q` marginale e 1.057 passi validi. Il fuori supporto ha fermato 14 percorsi con cap automatico e 12 con cap stretto.
- Sulle 487 osservazioni coperte, il Brier del congiunto è 0,15980 e quello dell'indipendente è 0,15883. L'utilizzo medio osservato dopo un mancato ingresso è 1,123, rispetto a 1,060 nel congiunto e 1,056 nell'indipendente. Il congiunto resta una variante esplorativa. Si confronteranno le decisioni prodotte dai due kernel in fase 6.
- Primo caso Bellman a uno o due blocchi, con offerta persistente e `M` parametrica nella stessa unità del costo totale. Prima di estendere a cinque blocchi, definire il trattamento del fuori supporto. La lettura degli output e la revisione della roadmap non hanno richiesto una nuova esecuzione dei notebook o nuovi download.

### Nota di sessione — 29 novembre 2026, preparazione guidata e prova offline della fase 5

- **Ambito e Git.** Branch `math-dev`, HEAD `95a8057f`, allineato al riferimento locale `origin/math-dev`. La roadmap e i materiali delle fasi precedenti erano già non tracciati. Mappa e codice consegnati in chat, con verifica in memoria. Modificato solo questo registro. Zero nuovi byte HTTP e nessun commit o push.
- **Campione e comandi.** Letti roadmap, glossario, ADR 0009, kernel empirico dello step 10 e notebook di fase 4 con `rg`, `sed`, `cat` e `.venv/bin/python`. Con `PYTHONPATH=src MPLBACKEND=Agg .venv/bin/python -` sono state ricaricate prima le 1.755 etichette dei 12 target del campione e provate 128 coppie cronologiche di mercato. Nel primo stato, 18 donatori e media congiunta pari alla `q` sintetica 0,27. Poi verificati il Corpus locale `e7b17cfb-320d-4e6c-93c1-06dbc24f312d` e 4.611 coppie di blocchi consecutivi dopo il warmup, con il cutoff del figlio precedente al confine della fase 4. Risultano 21 celle empiriche con donatori, un figlio vuoto e nessun figlio con `X = 2` esatto nel training.
- **Scelte di prototipo.** Stato composto da altezza, utilizzo e P50 del parent chiuso, base fee già nota del figlio e gas limit. Il campionamento riprende le fasce dello step 10 e conserva P50 interi e P50 mancante nel blocco vuoto. Se manca una cella congiunta si usa la sola fascia di utilizzo. Il gas limit resta quello dell'origine e il gas usato simulato è arrotondato all'intero prima dell'aggiornamento EIP-1559. La transazione singola lascia invariato lo scenario di mercato, come da accordo di fase 0. I percorsi mantengono l'offerta attiva e il cap fisso. L'esito è indeterminato quando la mancia pagabile è fuori supporto, anche se è zero con cap uguale alla base.
- **Dipendenza e verifica cronologica.** Su 708 righe di training coperte, il coefficiente additivo del prossimo utilizzo sulla scala logit è −0,0721. Ricalibrando l'intercetta sul pool per ogni stato e ogni offerta, la media delle probabilità differisce da `q` di meno di `1e-12` nei controlli. Sulle 487 righe coperte di verifica, da 29 parent, Brier 0,15980 per la probabilità congiunta calcolata a posteriori sul blocco osservato e 0,15883 per il riferimento `q`. L'utilizzo medio osservato del figlio dopo un mancato ingresso è 1,123, contro 1,060 nel congiunto e 1,056 nell'indipendente, aggregando con i pesi di fallimento previsti. L'effetto è debole e resta una sensibilità del pilota.
- **Percorsi.** Su tre origini di verifica, 50 percorsi per origine e per tipo di cap, con la priority massima della griglia mantenuta fino a inclusione o arresto. Tutti i passi effettivamente generati hanno rispettato altezza, supporto di utilizzo, fee e aritmetica EIP-1559. Cap automatico: 116 inclusioni simulate, 20 scadenze e 14 arresti fuori supporto. Cap stretto: 53, 85 e 12, con 259 passi in cui il cap era sotto la base fee e l'inclusione era impossibile. Nessun fallback di mercato o blocco esattamente vuoto/pieno nei 1.057 passi simulati. Le frequenze descrivono un controllo tecnico e dipendono dalle tre origini, dal cap e dall'offerta fissata.
- **Ripresa.** Scrivere ed eseguire `experiments/math_exp/control_exp/phase5_joint_transition.ipynb` con il codice proposto. Riesaminare la dipendenza su dati di più giorni e la copertura delle offerte lungo i percorsi prima di adottare il kernel per Bellman. L'utilizzo effettivo del figlio è disponibile solo per fit e diagnostica a posteriori. La transizione usa scenari simulati alla decisione. Restano aperte la trasferibilità alle offerte ipotetiche e la gestione economica oltre la deadline. Nessun conflitto con ADR 0009.

### Nota di sessione — 29 novembre 2026, revisione dei risultati della fase 4

- **Verifica riprodotta:** riletto il [notebook di fase 4](../../experiments/math_exp/control_exp/phase4_inclusion_curve.ipynb) e rieseguite in memoria tutte le celle di codice. Fit con 759 osservazioni e verifica cronologica con 574 osservazioni, distribuite su 34 parent con righe confrontabili. La logistica converge con coefficiente della mancia 0,552 e coefficiente di `parent_x` 1,424. Il notebook verifica la monotonia nella mancia a parità di parent.
- **Brier score:** 0,20093 contro 0,21453 del riferimento costante sulla verifica completa. Nelle 487 righe coperte, 0,15883 contro 0,18853. Una logistica aggiuntiva, stimata in memoria sul medesimo training con solo `parent_x` e la stessa penalizzazione, ha Brier 0,16050 sulle righe coperte. Il guadagno incrementale della mancia entro la copertura è contenuto.
- **Calibrazione e tetti di spesa:** nelle righe coperte, la q media è 27,5% e la frequenza 22,0%. Nella fascia con q fra 0,50 e 0,75, q media 57,2% e frequenza 43,5% su 92 righe. Fuori supporto, Brier 0,43655 e frequenza del 79,3% contro q media del 33,0% su 87 righe. Nell'esempio del notebook, la q al massimo della griglia è 61,77% con tetto automatico e 60,73% con budget stretto. Se la transazione fosse rimasta pending, la base fee osservata per il blocco ancora successivo, 0,047373996 gwei/gas, avrebbe superato il tetto fisso stretto di 0,044513754 gwei/gas.
- **Valutazione e passo successivo:** pilota della fase 4 sufficiente per progettare una transizione congiunta a un blocco. Primo controllo: mantenere q marginale su ogni stato e offerta coperte, quindi confrontare il prossimo stato dopo un mancato ingresso con il caso di indipendenza. Il supporto va controllato anche sugli stati simulati. Verifica su altri giorni, intervalli che tengano conto della dipendenza e uso controfattuale restano aperti. Nessun download, modifica al notebook, commit o push.

### Nota di sessione — 29 novembre 2026, preparazione guidata della fase 4

- **Ambito e stato Git:** preparate in chat la mappa e le celle per il notebook che scriverà Emanuele. Branch `math-dev`, HEAD `95a8057f5b810f91361be8b43f6c0b7ffb8dd5e0`, allineato al riferimento locale `origin/math-dev`. La roadmap e i materiali delle fasi precedenti erano già presenti come file non tracciati. Modificato solo questo registro. Nessun notebook, modello, commit o push.
- **Verifica offline, dal piccolo al completo:** sui 12 target prefissati sono state ricongiunte 1.755 etichette, 96 inclusioni e 1.659 assenze. Nel sottoinsieme con 21.000 gas dichiarati e cap sufficiente ci sono 26 inclusioni e 90 assenze. Sui 132 target sono state ricongiunte 22.632 etichette, con 442 inclusioni e 903 assenze nella classe confrontabile. Controllati cutoff, corrispondenza delle chiavi e mancia pagabile ricostruita dal parent.
- **Verifica della divisione proposta:** primi 92 target per il training e ultimi 40 per la verifica interna. Confine al cutoff del primo parent di verifica, 17:26:24 UTC. Sulle righe tipo 2 verificate si individuano 101 gruppi sender/nonce presenti in entrambe le porzioni. La loro esclusione toglie 12 osservazioni dalla classe confrontabile. Non ci sono ulteriori esclusioni per label di training disponibile oltre il confine. Restano 759 righe di training, 266 incluse e 493 assenti, e 574 di verifica interna, 176 incluse e 398 assenti.
- **Supporto osservato:** per tip pagabile positivo inferiore a 0,01 gwei/gas ci sono 300 righe di training con `parent_x <= 1` e 408 con `parent_x > 1`, distribuite rispettivamente su 32 e 29 parent. Ogni altra cella, usando zero, [0,01, 0,1), [0,1, 1) e almeno 1 gwei/gas, contiene al massimo nove righe per fascia di `parent_x`. La guida propone di limitare le offerte sperimentali alle celle con almeno 20 gruppi sender/nonce e cinque parent, entro gli intervalli osservati in training. Le soglie sono una convenzione esplorativa.
- **Comandi, dati e limiti:** `git status --short --branch`, `git log -5 --oneline`, `git rev-parse HEAD`, `rg`, `sed`, `cat`, letture con `.venv/bin/python` dei JSON/JSONL gzip locali e `git diff --check`. Zero nuovi byte HTTP. Registro di acquisizione invariato a 87.815.037 byte, con limiti esistenti di 150 MiB HTTP cumulativi e 1 GiB locale. Nessuna regressione o calibrazione eseguita. Il gas dichiarato e le offerte osservate descrivono un campione del solo 19 luglio, con eseguibilità e arrivi della nostra futura transazione ancora da discutere.
- **Prossima azione:** eseguire in ordine le celle del notebook della fase 4, dalla verifica sui 12 target alla logistica monotona, quindi leggere calibrazione e confronto fra i due tetti. Riservare giorni distinti per la verifica fuori periodo. Le caselle della fase 4 restano aperte fino ai risultati del notebook.

### Nota di sessione — 28 novembre 2026, verifica indipendente delle etichette

- **Codice:** aggiunto `phase3_verify_labels.py`. Il controllo confronta i metadati dei blocchi e la cardinalità della lista con il Corpus. Confronta gli hash riportati da Flashbots e le etichette esistenti con la lista RPC. Il report conserva le discordanze ed elenca i blocchi ancora privi di evidenza completa.
- **Campione:** il manifesto preesistente rimane la base della verifica. Nei primi 12 target ci sono 1.755 righe tipo 2, con 96 etichette positive della fonte, una negativa con evidenza e 1.658 irrisolte prima del riscontro RPC. Nei 132 target ci sono 22.632 righe candidate.
- **Riscontro locale:** un target su 132 ha copertura completa, il blocco vuoto 25.564.157. Le sue 130 etichette negative coincidono con il pilota. Nessuno dei primi 12 target ha una lista completa locale. Il verificatore ha riprodotto 39 positivi e 108 negativi su un blocco RPC già riconciliato, esterno al campione. Ha rifiutato una lista troncata e metadati incoerenti. Passano i 49 test di audit, replay e dataset, oltre a Ruff e Vulture.
- **Verifica RPC:** PublicNode è andato in timeout sul chain ID. Flashbots è risultato raggiungibile. Il primo controllo ha verificato 12 su 12 blocchi. La verifica estesa ha coperto 132 su 132 con nessuna discordanza tra etichette già note e liste complete. L'estensione ha riusato i primi 12 blocchi e ha acquisito gli altri in gruppi di al massimo otto richieste, con prenotazione dei byte prima di leggere.
- **Controllo dell'export:** rilette tutte le 22.632 righe, ricongiunte agli input con chiavi univoche e ricontrollate per appartenenza alla lista di ciascun blocco. I 20.671 esiti precedentemente irrisolti sono tutti assenze in h+1 nel campione. Nessun incluso aveva un fee cap insufficiente.
- **Supporto tra candidati con cap sufficiente:** 909 inclusioni e 7.834 assenze con utilizzo relativo al target del parent X ≤ 1, 888 inclusioni e 6.780 assenze con X > 1. Per tip pagabile in gwei/gas, conteggi inclusi/assenti: 6/141 a zero, 1.657/12.262 in (0, 0,1), 87/880 in [0,1, 1) e 47/1.331 da 1 in su. Sono frequenze descrittive del pilota.
- **Budget:** 2.536.209 nuovi byte HTTP per i 12 e l'estensione. Contatore cumulativo 87.815.037 byte su 157.286.400. Spazio finale del pilota 222.751.230 byte, entro 1 GiB.

### Nota di sessione — 28 novembre 2026, dataset della fase 3

- **Codice:** aggiunti `mempool_datasets.py`, `phase3_market_inclusion.ipynb` e `tests/test_mempool_datasets.py`. Aggiornata questa roadmap. Stato di partenza `math-dev` a `95a8057f`, con il lavoro precedente già presente nel workspace.
- **Prefisso verificato:** 1.000 righe sorgente su dieci origini, con 599 osservazioni. 110 positive riportate dalla fonte, due negative per altro hash con stesso sender/nonce e 487 irrisolte.
- **Giornata completa:** 886.253 righe sorgente, 7.168 origini, 6.572 dopo warmup, un parent vuoto e 1.170.177 osservazioni tipo 2. Esiti: 103.405 inclusioni, 2.649 assenze con evidenza e 1.064.123 irrisolti. Per i sei target con copertura completa, cinque con lista RPC già disponibile e un blocco vuoto, sono 192 inclusioni e 660 assenze tra gli hash tipo 2 osservati.
- **Copertura:** 867.978 inclusioni Flashbots su 1.592.049 transazioni on-chain nei 7.168 blocchi target (54,52%). 118.939 hash di qualunque tipo riportati come inclusi erano ancora nello stato ricostruito al cutoff (7,47% del totale on-chain). In 143 target non vuoti i conteggi fonte e Corpus coincidono. La coincidenza è una diagnostica aggregata e da sola non verifica ogni hash.
- **Verifiche:** 49 test con pytest per audit, replay e dataset, Ruff e Vulture. Notebook eseguito in IPython e verificato con nbformat. Riletti entrambi gli export completi: chiavi univoche, tipi e cutoff coerenti, tip e cap ricalcolati, label e conteggi riconciliati. Tutte le origini coincidono con la baseline della fase 2 per cutoff e conteggi.
- **Budget:** 0 nuovi byte HTTP. Contatore cumulativo 85.278.828 byte. Picco locale campionato 595.102.779 byte. I due dataset compressi occupano 640.966 e 128.376.546 byte.
- **Prossimo passo:** partire dai 12 target del manifesto indipendente dagli esiti. Le sei liste del pilota provengono dall'audit precedente e dal blocco vuoto. I numeri delle loro 852 osservazioni descrivono quei blocchi e vanno usati per verificare le etichette. Prima del fitting servono dati completi per un campione con supporto nella classe concordata. Nessun fitting eseguito.

**Ultimo accordo fase 0 — 26/11/2026:** [priority non decrescente e sostituzione semplificata](domande_alessio_fase0_whatsapp.md#accordo-del-26-novembre-2026--priority-non-decrescente). Emanuele e Alessio concordano offerta persistente, ultima priority nello stato e aggiornamenti verso l'alto, senza cancellazione separata; sostituzione immediata assunta nel primo modello. Questo aggiorna le ipotesi aperte negli scambi storici sotto. Alessio riscriverà la matematica; cap, condizione terminale e completamento del benchmark restano da precisare. Nessun solver implementato in questo aggiornamento e nessuna modifica alle fasi dati 1–2.

**Aggiornamento fase 0 — risposte di Alessio ricevute:** vedere [risposte e chiarimenti](domande_alessio_fase0_whatsapp.md#risposte-ricevute-e-chiarimenti--25-novembre-2026). Registrati controllo sequenziale, L come input, sola priority come controllo e impatto di mercato trascurabile. Fase 0 ancora aperta: astrazione del ritiro, calibrazione/unità di M, cap, stato e ritentativi del benchmark. Il lavoro della fase 1 sotto resta indipendente; nessun file del pilota modificato in questo aggiornamento.

**Secondo riscontro fase 0:** [cancellazione e P50](domande_alessio_fase0_whatsapp.md#secondo-riscontro-di-alessio--cancellazione-e-p50). Confermato il P50 dell'ultimo blocco chiuso per KAIROS. Chiarimento da condividere: sostituzione dell'offerta e cancellazione sono azioni diverse; non si aggiunge automaticamente una fee di cancellazione a ogni mancata inclusione. Nessuna modifica al modello matematico o al solver; decisione sul pending e sugli esiti oltre deadline ancora aperta.

| Data | Incremento | File / configurazione | Verifica realmente eseguita | Cosa abbiamo imparato | Prossima azione |
| --- | --- | --- | --- | --- | --- |
| 25/11/2026 | Preparazione roadmap | Questo documento | Coerenza con i materiali letti; nessuna pipeline nuova eseguita | Priorità al pilota dati e inclusione | Iniziare incremento 1 |
| 25/11/2026 | Fase 0: domande da porre ad Alessio | [Testo WhatsApp e mappa delle decisioni](domande_alessio_fase0_whatsapp.md) | Stato Git, lettura mirata di modello, solver e rolling; verifica di link locali, copertura della fase 0 e conservazione dei file preesistenti | Da chiarire soprattutto persistenza dopo il mancato ingresso, costo terminale, M, gas, fee cap e benchmark; il solver attuale assume inclusione | Inviare il testo, acquisire risposte senza attribuire approvazioni; fissare il limite del pilota |
| 25/11/2026 | Fase 1: domande operative e guida all'audit, senza implementazione | Guida in chat; aggiornato soltanto questo registro | Lettura dell'indice di luglio e del summary del 19; footer Parquet locale, dipendenze installate e cache RPC; integrità documentale | CSV ZIP indicato a 81 MB, Parquet a 238 MB; nessun sourcelog elencato; totale per tipi del summary inferiore di 14.074 al totale dichiarato; dati locali senza ricevute né hash per transazione | Creare notebook/helper e controlli minimi proposti, poi campione da 1.000 righe; non estendere giorni o budget automaticamente |
| 25/11/2026 | Fase 1: implementazione ed esecuzione completa del pilota | [Notebook](../../experiments/math_exp/control_exp/phase1_mempool_audit.ipynb), helper, test e [findings](flashbots_pilot_findings.md) | Controlli sintetici; 1.000 righe, poi 886.253; confronto locale e sei ricevute/blocchi RPC; notebook eseguito integralmente; verifiche riportate nella nota sotto | Nessun duplicato; 202 inclusioni oltre mezzanotte; 53.541 ritardi negativi coerenti; `sources` sempre vuoto; lo scarto del summary è il tipo 4 | Discutere i limiti e preparare cutoff e ricostruzione della fase 2, senza scaricare altri giorni automaticamente |
| 25/11/2026 | Fase 0: acquisire risposte e distinguere ipotesi da comportamento Ethereum | Questo registro e sezione finale del documento WhatsApp | Fonti primarie EIP-1559, Ethereum e MetaMask; esempio sintetico su M; integrità dei file e link locali | Ritiro gratuito richiede astrazione esplicita; M basato solo su sigma può essere nullo; normalizzare L richiede M/L; P50 benchmark deve essere osservabile | Condividere chiarimenti con Alessio, poi fissare le scelte ancora aperte senza cambiare l'audit in corso |
| 25/11/2026 | Fase 0: secondo riscontro, costo di cancellazione e sostituzione | Questo documento e sezione finale delle domande WhatsApp | EIP-1559, MetaMask, documentazione nonce e sorgente Geth; esempio Decimal; hash e link locali | Costo solo per cancellazione inclusa, dipendente da stato e offerta; aumentare la fee non impone una cancellazione separata. P50 ultimo blocco chiuso confermato | Condividere la distinzione, definire stato pending e gestione terminale senza aggiungere costi automatici al solver |
| 25/11/2026 | Fase 2: implementazione e replay della parte osservata | [Notebook](../../experiments/math_exp/control_exp/phase2_mempool_reconstruction.ipynb), helper, test e [findings](mempool_reconstruction_findings.md) | Prima 1.000 righe, poi giorno completo su 7.168 origini e tre varianti; 44 test passati, Ruff/Vulture e notebook eseguito | Cutoff e TTL cambiano materialmente i conteggi; 53.541 ritardi negativi gestiti senza resurrezione; nonce sempre incerto, nessun nuovo download | Discutere latenza/TTL/warmup e costruire solo dopo i due dataset della fase 3 |
| 26/11/2026 | Fase 0: accordo sulla priority non decrescente | Roadmap e sezione finale delle domande WhatsApp | Lettura dello scambio e sorgente Geth; traccia sintetica di cinque blocchi; integrità e link locali | Scelto pending persistente con sostituzione immediata semplificata; mantenere non ritira l'offerta; nessuna fee automatica per aggiornamento | Alessio aggiorna matematica; precisare cap, terminale e benchmark prima del solver |

### Nota di sessione — 26 novembre 2026, accordo sulla priority non decrescente

- **Fonte:** ultimi messaggi di Alessio e risposta di Emanuele riportati in chat. Accordo sul modello semplice, senza implementazione richiesta del solver.
- **Stato Git e file:** branch `math-dev`, HEAD `95a8057f5b810f91361be8b43f6c0b7ffb8dd5e0`; otto voci non tracciate preesistenti. Modificati solo roadmap (fase 0 e registri) e `domande_alessio_fase0_whatsapp.md` (sezione aggiunta); modello matematico originale e lavoro dati 1–2 conservati.
- **Scelte registrate:** pending persistente, ultima priority inizialmente zero, prima offerta positiva, mantenimento o aumento successivo; sostituzione immediata senza vecchie versioni nel primo simulatore; nessuna cancellazione separata nel primo modello. Non adottata automaticamente una policy reale Geth né una regola maxFeePerGas.
- **Verifiche:** `git status --short`, `git branch --show-current`, `git rev-parse HEAD`, `rg -n`, `sed -n`, `tail`; fonti primarie su nonce e sostituzione; `python3` via heredoc per snapshot SHA-256, traccia sintetica e link locali; `git diff --check`. La traccia inventata attende, offre 2, mantiene 2, aggiorna a 3 ed è inclusa al quinto blocco: un pagamento di base fee più 3, nessuna fee per i fallimenti precedenti. Non è un solver o una stima empirica.
- **Limiti:** il vincolo matematico non decrescente non riproduce soglie tip/cap e propagazione reali; uguaglianza significa mantenimento. Zero come sentinella richiede offerte strettamente positive. Fee cap e penalità terminale con pending sono ancora da definire. Nessuna certezza di inclusione e nessuna cancellazione alla scadenza implicita.
- **Prossimo passo:** integrare la matematica di Alessio quando disponibile e fissare questi dettagli prima del solver; per KAIROS resta confermato il P50 dell'ultimo blocco chiuso al primo invio, ma non sono ancora concordati mantenimento/aumenti e ritentativi successivi. Nessun download, messaggio esterno, commit o push.

### Nota di sessione — 25 novembre 2026, secondo riscontro di Alessio

- **Fonte:** messaggio di Alessio trascritto da Emanuele. Alessio propone una continuazione con costo di cancellazione e chiede da cosa dipenda; conferma il P50 dell'ultimo blocco chiuso. Non attribuite approvazioni a una nuova ricorsione.
- **File modificati:** questo documento (registri decisioni/avanzamento) e `docs/math_dev/domande_alessio_fase0_whatsapp.md` (sezione aggiunta). Modello matematico, codice, notebook, test e findings del pilota invariati.
- **Comandi e verifiche:** `git status --short`, `sed -n`; fonti web primarie; `python3` via heredoc per snapshot SHA-256, aritmetica Decimal e verifica link/ambito; `git diff --check`. Solo documentazione, nessun test applicativo o solver eseguito.
- **Risultato reale:** distinto il costo di cancellare dall'aggiornamento di un'offerta. Esempio sintetico per cancellazione ordinaria da 21.000 gas con tip effettivo 2 gwei/gas: costo 0,000462 ETH con base fee 20, oppure 0,000882 ETH con base fee 40. Non è una stima sui dati del pilota.
- **Limiti e prossimo passo:** includere eventualmente cancellazione come azione stocastica con esiti e tempi, non come addebito a ogni fallimento; mantenere memoria pending, precedente offerta/cap e tempo residuo. Definizione terminale e ritentativi KAIROS restano aperti. Geth consultato su `master`, non adottata una policy versionata. Nessuna acquisizione dati, messaggio esterno, commit o push.

### Nota di sessione — 25 novembre 2026, risposte di Alessio

- **Fonte e perimetro:** risposte WhatsApp e chiarimenti successivi riportati da Emanuele in chat; nessun messaggio inviato da Codex. Interpretazione documentale, nessun solver implementato e nessuna nuova acquisizione di dati.
- **Stato Git:** `math-dev`, HEAD `95a8057f5b810f91361be8b43f6c0b7ffb8dd5e0`; sei voci non tracciate iniziali, incluse cartella `control_exp`, test e findings del pilota. Questi ultimi e il PDF non sono stati modificati. Nessun commit o push.
- **File modificati:** questo documento (due caselle confermate, registro decisioni e avanzamento); `docs/math_dev/domande_alessio_fase0_whatsapp.md` (stato aggiornato, risposte, precisazioni e fonti). Il modello matematico originale resta invariato.
- **Comandi e verifiche:** `git status --short`, `git branch --show-current`, `git rev-parse HEAD`, `sed -n`, `rg --files`; consultazione web di fonti primarie; `python3` via heredoc per snapshot SHA-256, esempio sintetico e verifica dei link/ambito delle modifiche; `git diff --check`. Nessun test applicativo necessario per questo incremento documentale.
- **Risultati e limiti:** risposte registrate senza trasformare il ritiro gratuito in una proprietà Ethereum; M numerico, classe/L, cap e benchmark restano aperti. Esempio sintetico con base fee 20 e priority 2 costanti: entrambe le deviazioni standard sono zero, quindi 2 sigma(B)+2 sigma(P50)=0 a fronte di fee positiva. Nessuna stima sul dataset. Nessun dato futuro usato per una decisione.
- **Prossimo passo:** condividere le precisazioni e confermare l'eventuale modello astratto, il significato di M e i ritentativi KAIROS; l'audit della fase 1 può proseguire entro i limiti già concordati, senza dipendere da queste scelte del solver.

### Nota di sessione — 25 novembre 2026, domande della fase 0

- **Fase e attività:** 0; preparare le domande per sapere quale problema implementare. La fase resta aperta e le caselle scientifiche non vengono segnate come completate.
- **Commit di partenza / stato:** branch `math-dev`, HEAD `95a8057f5b810f91361be8b43f6c0b7ffb8dd5e0`; già non tracciati `docs/math_dev/roadmap_controllo_ottimo_mempool.md` e `docs/math_dev/ottimizzazione_spese_transazione_blockchain.pdf`. Nessuna modifica tracciata iniziale.
- **File modificati:** aggiunto `docs/math_dev/domande_alessio_fase0_whatsapp.md`; aggiornato solo il registro di avanzamento di questa roadmap. PDF e materiali scientifici preesistenti conservati.
- **Dati e periodo utilizzati:** nessun dataset letto o scaricato; solo documenti e codice locali. Del PDF locale consultati metadati e testo delle prime due pagine come campione documentale, non come verifica del modello corrente. Nessun campione mempool o esperimento eseguito; nessun uso di esiti futuri.
- **Comandi e verifiche:** `pwd`, `git status --short`, `git branch --show-current`, `git log -4 --oneline`, `git rev-parse HEAD`; `rg --files`, `rg -n`, `cat`, `sed -n`, `ls -la` per istruzioni e materiali pertinenti; `command -v`, `pdfinfo`, `pdftotext -f 1 -l 2 -layout … -` per il campione PDF. `python3` via heredoc per snapshot SHA-256 e controlli documentali; `git diff --check`, `git diff --stat` e confronto con copia iniziale della roadmap per limitare l'editing al registro. La ricerca iniziale ha anche segnalato percorsi assenti (`docs/decisions`, `.agents`, `.codex`), poi esclusi dalle letture.
- **Risultati reali:** otto domande in due messaggi copiabili, con mappa delle decisioni e distinzione tra chiarimenti scientifici e verifiche del pilota. I link locali e la conservazione dei file preesistenti sono stati controllati. Nessun test numerico o controllo di dead code necessario per questo incremento solo documentale.
- **Ipotesi o limiti:** nessuna risposta di Alessio ancora acquisita; nessuna nuova ipotesi scientifica approvata; limite di download non ancora concordato. Il documento non certifica copertura Flashbots, validità del modello d'inclusione o disponibilità dei checkpoint. Nessun conflitto ADR introdotto: non cambiano Corpus, autorità Blockweaver o pipeline.
- **Decisioni da discutere:** offerte per un blocco/pending, gestione oltre deadline e cancellazioni, classe e L, unità e M, maxFeePerGas e offerte, impatto sul mercato, stato e dipendenza congiunta, completamento economico del benchmark.
- **Prossima azione concreta:** Emanuele invia le domande su WhatsApp; le risposte aggiornano la sezione 7. L'audit indipendente dei dati può iniziare quando è fissato il limite di acquisizione. Nessun messaggio inviato da Codex; nessun commit o push eseguito.

### Nota di sessione — 25 novembre 2026, preparazione guidata della fase 1

- **Fase e attività:** 1; capire contenuti e collegamenti dei file Flashbots e definire il codice che Emanuele scriverà. Solo indicazioni in chat, nessun codice applicativo o notebook creato. Le caselle della fase 1 restano aperte: consultare lo schema documentato non verifica lo schema reale del CSV.
- **Commit di partenza / stato:** branch `math-dev`, HEAD `95a8057f5b810f91361be8b43f6c0b7ffb8dd5e0`; già non tracciati roadmap, domande WhatsApp e PDF. Nessuna modifica tracciata iniziale; nessun commit o push.
- **Scelte esplicite di Emanuele:** notebook guidato; solo 19 luglio 2026; limite cumulativo futuro 150 MiB di download e 1 GiB per l'intera cartella locale del pilota; nessun download di transazioni oggi. Accesso RPC non noto: verificare ciò che esiste senza richiedere o registrare credenziali. Il 19 è stato scelto tra i giorni già proposti perché l'indice indica un CSV ZIP più piccolo.
- **Fonti consultate:** [README Flashbots](https://github.com/flashbots/mempool-dumpster/blob/main/README.md), [indice luglio](https://mempool-dumpster.flashbots.net/ethereum/mainnet/2026-07/index.html), [summary del 19 luglio](https://mempool-dumpster.flashbots.net/ethereum/mainnet/2026-07/2026-07-19_summary.txt). Consultati solo pagine e piccolo summary, nessun CSV/Parquet Flashbots o sourcelog acquisito. URL su `main` e contenuti web non costituiscono una versione immutabile.
- **Riscontri reali:** indice: CSV ZIP 81 MB e Parquet 238 MB, valori visualizzati arrotondati, non dimensioni misurate con HEAD. Sourcelog non elencato per luglio: disponibilità non dimostrata. Summary: 886.253 transazioni uniche dichiarate, 868.233 incluse e 18.020 "not included"; le categorie di tipo mostrate sommano a 872.179, con scarto di 14.074. Lo scarto richiede controllo sul file, senza attribuirlo automaticamente a un tipo specifico. I conteggi sono dichiarazioni della fonte, non risultati riprodotti nel progetto.
- **Riscontro locale:** footer del Parquet Ethereum esistente: 1.654.536 righe e otto colonne aggregate, senza hash delle singole transazioni, ricevute o hash di ogni blocco. Manifest con chain ID 1 e intervallo che include il giorno pilota. La cache RPC dello step 1 riguarda casi estremi di blocco e non certifica transazioni Flashbots. Dipendenze locali presenti: pandas 3.1.1, pyarrow 26.0.1, nbformat 5.11.1, ipykernel 7.4.0. Nessuna installazione.
- **Proposta tecnica da realizzare, non file esistenti:** `experiments/math_exp/control_exp/phase1_mempool_audit.ipynb` come guida a celle; `experiments/math_exp/control_exp/mempool_audit.py` per download limitato, parsing intero e audit a blocchi; `tests/test_mempool_audit.py` per pochi casi sintetici; `docs/math_dev/flashbots_pilot_findings.md` per risultati realmente osservati. Artefatti sotto `outputs/control_exp/mempool_pilot/2026-07-19/`, già esclusi da Git dalla regola `/outputs/`. Nessuna nuova dipendenza, modifica al Corpus Blockweaver o modifica a `src/kairos/`; nessun conflitto ADR introdotto.
- **Ordine proposto:** configurazione e budget persistente; indice/HEAD/summary; download del solo CSV ZIP con limite effettivo sul flusso e checksum; lettura diretta dallo ZIP di 1.000 righe; verifica dello schema e dei valori sentinella; audit completo a chunk soltanto dopo controllo positivo; campione deterministico distribuito sulla giornata; controllo parziale contro blocchi locali; riconciliazione transazione/ricevuta/blocco solo quando disponibile un RPC appropriato; findings con limiti e criterio di prosecuzione. Non scaricare Parquet, altri giorni o sourcelog per tentativi automatici.
- **Campi e tempo:** mantenere hash come chiave e fee/gas/nonce come interi esatti, conservare valori originali; distinguere prima osservazione da esiti d'inclusione aggiunti successivamente. Zero o nullo non provano fallimento definitivo; ritardi negativi non vanno cancellati automaticamente. Nessuna ricostruzione della mempool, stima di q o decisione di controllo in questo incremento. I dati d'inclusione servono qui al riscontro, non a costruire input ex ante.
- **Comandi e verifiche:** `pwd`, `git status --short --branch`, `git rev-parse HEAD`, `rg --files`, `rg -n`, `cat`, `sed -n`, `head`, `ls`; `.venv/bin/python -c` per leggere solo schema/footer Parquet e versioni delle dipendenze; `python3` per snapshot SHA-256, copia temporanea della roadmap e verifica finale; `git diff --check`. Alcune ricerche hanno segnalato il percorso assente `scripts`; due tentativi di lettura del sorgente Flashbots non sono riusciti. Nessuna verifica dell'implementazione upstream di sentinelle o aggiornamento degli esiti. Controllo finale: modifica limitata alla sezione 8 e hash invariati per domande/PDF; nessun test numerico o Vulture, perché non cambia codice.
- **Limiti e prossima azione:** fase 1 non completata; byte effettivi, schema CSV, copertura, nulli, duplicati, memoria e inclusioni oltre mezzanotte ancora da misurare. La guida è un piano operativo, non una pipeline verificata. Emanuele inizia con configurazione e controlli sintetici; si procede poi con il solo giorno autorizzato entro i due limiti. Le risposte scientifiche di Alessio restano da registrare nella sezione 7.

### Nota di sessione — 25 novembre 2026, implementazione ed esecuzione della fase 1

- **Autorizzazione e ambito:** richiesta di implementare tutte le celle per terminare la fase 1. Acquisito solo il giorno già concordato; nessun Parquet Flashbots, sourcelog o altra data. Nessun commit o push.
- **Stato iniziale:** branch `math-dev`, HEAD `95a8057f5b810f91361be8b43f6c0b7ffb8dd5e0`. Notebook non tracciato con sola introduzione e celle vuote; helper, test e findings vuoti. Introduzione conservata e completata. Domande WhatsApp, PDF, `src/kairos/` e step 1–11 non modificati.
- **File modificati:** `experiments/math_exp/control_exp/phase1_mempool_audit.ipynb` (24 celle, 12 di codice, eseguite); `experiments/math_exp/control_exp/mempool_audit.py`; `tests/test_mempool_audit.py`; `docs/math_dev/flashbots_pilot_findings.md`; questa roadmap.
- **Acquisizione:** ZIP 84.860.389 byte, SHA-256 `ea2ac829e0aaa2160df038ed5a7855e16a39afaeeef51bc4a9340aa50492dc09`. Corpi HTTP complessivi, compresi indice, summary e RPC: 85.278.828 byte, inferiori a 157.286.400. Spazio misurato dopo il notebook: 85.814.064 byte, inferiore a 1.073.741.824. Il registro persistente non viene azzerato dalle riesecuzioni; cache verificate con checksum, nessun retry di download parziale. HEAD non disponibile: dimensioni ZIP misurate dal file e controlli durante la lettura HTTP.
- **Lettura e memoria:** schema reale a 18 colonne; controlli sintetici prima della rete, campione di 1.000 righe prima della scansione completa; chunk di 50.000 righe. Picco del chunk grezzo 19.201.197 byte; massimo RSS del processo nella verifica finale 283.820.032 byte, comprensivo delle celle precedenti. Interi esatti, nessuna conversione numerica attraverso float; raw e campione JSON conservati.
- **Risultati reali:** 886.253 righe/hash unici, chain 1, nessun duplicato o intero non valido rilevato. 868.233 inclusioni registrate e 18.020 esiti irrisolti con altezza/timestamp zero. 202 inclusioni oltre mezzanotte; 53.541 ritardi negativi conservati; nessuna discordanza della formula del ritardo. Tutte le 24 ore coperte e nessun minuto completamente vuoto, senza inferire completezza della rete. 6.270 gruppi sender/nonce con hash diversi, non sostituzioni dimostrate.
- **Tipi e fonti:** tipo 2: 731.847; tipo 0: 139.745; tipo 1: 587; tipo 4: 14.074. Questi ultimi spiegano lo scarto della tabella del summary. L'audit conserva tutti i tipi; il campione pulito contiene solo tipo 2. `sources` vuoto su 886.253 righe e nessun sourcelog elencato: non conosciamo i tempi per fonte.
- **Collegamento:** 104 hash campionati deterministicamente per ora e categorie diagnostiche. Dei 100 con inclusione registrata, 100 coerenti con timestamp e fee cap del dataset Blockweaver verificato; quattro esiti irrisolti conservati. Sei transazioni controllate con RPC PublicNode, transazione/ricevuta/blocco per hash e blocco canonico per numero: tutte confermate, compreso un caso oltre mezzanotte. Risposte e data originale salvate; riusare la cache non verifica nuovamente la canonicalità.
- **Comandi e verifiche:** letture Git/documenti e schema locale; `.venv/bin/python -m pytest tests/test_mempool_audit.py -q` (28 test passati); `.venv/bin/ruff check` e `ruff format` sui due Python e sul notebook (controlli passati); `UV_CACHE_DIR=/tmp/kairos-uv-cache uv run --no-sync vulture experiments/math_exp/control_exp/mempool_audit.py tests/test_mempool_audit.py` (nessuna segnalazione finale); esecuzione integrale tramite `nbclient.NotebookClient` con kernel `.venv/bin/python`; validazione `nbformat`, controlli degli artefatti e whitespace. Il primo comando uv non poteva leggere la cache utente: ripetuto con cache in `/tmp`. Le segnalazioni Vulture riguardavano parametri obbligatori dei mock; mantenute le firme e resi espliciti i parametri intenzionalmente inutilizzati, senza cancellare callback.
- **Limiti e confini:** nessuna stima di q, ricostruzione mempool, scelta di gas L/M/maxFee o simulazione di controllo. Gli esiti successivi restano distinti dagli input osservabili. Il campione stratificato per esiti serve all'audit, non alla stima. Sei conferme non certificano tutte le transazioni o l'assenza di riorganizzazioni storiche. Gli esiti zero non diventano mancati ingressi definitivi; osservazioni precedenti al giorno e espulsioni restano ignote.
- **Prossima azione:** discutere i findings e la fase 0 con Alessio; progettare la fase 2 sul campione disponibile. Eventuali giorni di warmup o altre fonti richiedono una scelta esplicita entro il budget residuo o un nuovo limite concordato.

### Nota di sessione — 25 novembre 2026, implementazione ed esecuzione della fase 2

- **Autorizzazione e ambito:** implementare l'intera fase 2 con codice semplice, documentato e controlli proporzionati. Nessuna fase 3–11, acquisizione aggiuntiva, stima di q, modifica al solver o scelta economica della fase 0. Nessun commit o push.
- **Stato iniziale:** branch `math-dev`, HEAD `95a8057f5b810f91361be8b43f6c0b7ffb8dd5e0`. Già non tracciati roadmap, domande WhatsApp, PDF, findings della fase 1, `control_exp/` e test dell'audit. Creati nuovi file senza sovrascrivere quelli della fase 1; hash dei sei file preesistenti verificati a fine lavoro. Roadmap aggiornata solo nello stato, fase 2, due righe delle convenzioni e registro.
- **File modificati:** aggiunti `experiments/math_exp/control_exp/mempool_replay.py`, `experiments/math_exp/control_exp/phase2_mempool_reconstruction.ipynb` (14 celle, sei di codice, con output), `tests/test_mempool_replay.py`, `docs/math_dev/mempool_reconstruction_findings.md`; aggiornata questa roadmap. Nessuna modifica a `src/`, dipendenze, Corpus o step 1–11.
- **Dati utilizzati:** ZIP già acquisito del 19 luglio (SHA-256 `ea2ac829e0aaa2160df038ed5a7855e16a39afaeeef51bc4a9340aa50492dc09`), prima 1.000 righe e poi 886.253. Blocchi già locali del 19–20 luglio dal Corpus `e7b17cfb-320d-4e6c-93c1-06dbc24f312d`, verificato tramite Blockweaver, hash Parquet `4a8482552e3730ad68243a042eaa92b112450b36411f11a18947e9682d2e62e0`. Il 20 serve solo ad allineare inclusioni successive, mai come stato futuro del 19.
- **Implementazione:** arrivi e inclusioni ordinati su SQLite temporaneo; replay in avanti con stato corrente in RAM. Inclusioni visibili a timestamp del blocco + latenza; alternative note eliminate solo dopo consumo osservabile del nonce. Arrivo mai ricostruito dal futuro; esiti incoerenti messi da parte senza eliminare l'arrivo. Tutti i tipi mantenuti. Fee/gas/nonce interi esatti, senza float o overflow SQLite delle fee. Snapshot dello stato privi di colonne d'esito futuro.
- **Convenzioni esplicite:** baseline latenza 1s e TTL 120 minuti, sensibilità latenza 4s e TTL 30 minuti; warmup 30/120 minuti a partire da mezzanotte. Arrivi della fonte assunti disponibili senza ulteriore ritardo; ricezioni reali non misurate. Tutti i gruppi hanno eseguibilità incerta: senza ancora, consecutivi dal limite inferiore del nonce o dopo gap osservato. Il limite non è il nonce account esatto. TTL non equivale a espulsione e warmup non recupera lo storico precedente. Convenzioni da discutere, senza attribuire approvazioni ad Alessio.
- **Risultati reali:** 7.169 blocchi nel giorno, 7.168 origini comuni, parent 25.563.032–25.570.199; escluso l'ultimo cutoff per censura del bordo finale. Tre varianti, 21.504 righe di riepilogo, sei origini d'audit per variante con cinque esempi ciascuna. Tutte le 868.233 inclusioni allineate a numero/timestamp, 18.020 esiti irrisolti, 53.541 ritardi negativi, nessuna osservazione invalida o esito non allineabile rilevato. Allineamento non significa ricevute verificate su tutte le transazioni.
- **Sensibilità reale:** dopo 120 minuti di warmup, 6.572 origini; mediane hash 184 baseline, 215 con latenza 4s, 95 con TTL 30 minuti. La latenza cambia 7.168 conteggi, differenze da −180 a +1.004; TTL cambia 7.014 conteggi e non aggiunge hash a parità di origine. Le differenze giustificano la discussione delle convenzioni, non una scelta sul testing economico.
- **Comandi e verifiche:** `pwd`, `git status --short`, `git branch --show-current`, `git rev-parse HEAD`, letture `rg`/`cat`/`sed` di istruzioni, roadmap, glossario, ADR e codice pertinente; `.venv/bin/python -m pytest tests/test_mempool_replay.py tests/test_mempool_audit.py -q` (**44 passati**, 16 nuovi); `.venv/bin/ruff format` e `ruff check` sui tre nuovi file eseguibili; `UV_CACHE_DIR=/tmp/kairos-uv-cache uv run --no-sync vulture experiments/math_exp/control_exp/mempool_replay.py tests/test_mempool_replay.py` (nessuna segnalazione). Esecuzione integrale delle sei celle in ordine tramite IPython in-process, con output salvati e validazione `nbformat`; test d'invarianza agli eventi futuri anche tramite CSV. Primo tentativo `nbclient` impedito dal sandbox sul bind di porte locali; nessun risultato attribuito a quel tentativo. Ripetuto il replay dopo la correzione del bordo finale. Verifiche finali di coerenza artefatti, link, integrità preesistente e whitespace.
- **Risorse:** zero nuovi byte HTTP; contatore invariato a 85.278.828 entro 150 MiB. Spazio finale misurato con database temporaneo 467.245.069 byte entro 1 GiB; database eliminato al termine. Massimo RSS del processo nell'esecuzione finale 417.579.008 byte. Nessun nuovo periodo di arrivi, RPC o sourcelog acquisito.
- **Artefatti:** `phase2_prefix.json`, `phase2_origins.csv`, `phase2_report.json` sotto `outputs/control_exp/mempool_pilot/2026-07-19/`, esclusi da Git; conservano provenienza, convenzioni, diagnostiche e campioni. Nessuna modifica all'autorità Blockweaver; nessun conflitto ADR.
- **Limiti e prossima azione:** replay verificato sotto proxy temporali, non mempool completa o eseguibilità certificata. Mancano ricezioni reali, espulsioni, stato account, inclusioni non viste e storia precedente; riorganizzazioni storiche non escluse. Concordare con Alessio le convenzioni e il trattamento dell'incertezza; poi implementare separatamente i due dataset della fase 3. Le scelte scientifiche ancora aperte della fase 0 rimangono aperte.

### Nota di fine sessione da compilare

```text
Fase e attività:
Commit di partenza / stato delle modifiche:
File modificati:
Dati e periodo utilizzati:
Comandi e verifiche eseguiti:
Risultati reali:
Ipotesi o limiti:
Decisioni da discutere con Alessio:
Prossima azione concreta:
```

Alla ripresa leggere lo **Stato corrente** in apertura della sezione 8 e il [passaggio di consegne del 9 dicembre](handoff_2026_12_09_timing_e_inclusione.md). Il registro conserva anche le indicazioni di ripresa delle sessioni precedenti.

## 9. Glossario pratico

| Termine | Significato nel nostro lavoro |
| --- | --- |
| Parent chiuso | Ultimo blocco concluso e disponibile alla decisione |
| Origine decisionale | Momento dopo il parent in cui scegliamo cosa fare |
| Mempool osservata | Transazioni viste dalla fonte, non necessariamente tutte quelle della rete |
| Priority fee / tip | Parte della tariffa per gas che incentiva l'inclusione |
| Fee cap | Massimo totale per gas dichiarato dalla transazione |
| q, π | Nelle fasi 1–6 q indica la probabilità di inclusione. Nella specifica corretta q indica la priority candidata e π la probabilità condizionata di inclusione |
| Calibrazione | Se diciamo 70% su molti casi comparabili, circa il 70% deve verificarsi |
| Censura | Non sappiamo ancora l'esito oltre la fine dell'osservazione; non equivale a fallimento permanente |
| Leakage | Uso, anche involontario, di informazioni che alla decisione non erano disponibili |
| Kernel / transizione | Regola probabilistica con cui generiamo il prossimo stato e, qui, anche l'inclusione |
| Stato | Riassunto del passato usato dal modello per decidere e simulare il futuro |
| Bellman | Confronto ricorsivo tra costo di agire e costo atteso di continuare |
| Validation | Dati usati per scegliere fra alternative |
| Testing | Dati riservati alla misura finale dopo le scelte |
| Controfattuale | Esito ipotizzato di un'azione diversa da quella realmente osservata |
| Fallback | Regola esplicita usata quando il metodo principale non può decidere, per esempio fuori griglia |
| Confronto appaiato | Entrambe le politiche sono valutate sulle stesse origini e condizioni |

## 10. Fonti e limiti di questo piano

- Specifica matematica e file del repository indicati nella sezione 2.
- Risposta di Ivan riportata nella conversazione: fonte pubblica Ethereum, limiti delle osservazioni mempool e possibile contatto con gli autori se necessario. Questo documento non attesta la lettura di una copia separata della mail.
- [Archivio Mempool Dumpster](https://mempool-dumpster.flashbots.net/index.html).
- [Schema e convenzioni Flashbots](https://github.com/flashbots/mempool-dumpster/blob/main/README.md): verificare i campi sui file effettivi, i timestamp e la disponibilità degli esiti.
- [Indice luglio 2026](https://mempool-dumpster.flashbots.net/ethereum/mainnet/2026-07/index.html), per il pilota.
- [EIP-1559](https://eips.ethereum.org/EIPS/eip-1559), per ammissibilità e tariffa effettiva.
- [Implementazione delle sostituzioni Geth](https://github.com/ethereum/go-ethereum/blob/master/core/txpool/legacypool/list.go), da fissare a una versione se usata nella specifica.

Nella preparazione del piano non era stato scaricato alcun file mempool. Il successivo audit del 25 novembre ha verificato il CSV del solo 19 luglio, con risultati e limiti riportati sopra. Altre date, copertura dell'intera rete, periodi finali e prestazioni del controllo restano da verificare. Le nuove fonti rendono possibile uno studio empirico dell'inclusione; non garantiscono automaticamente identificazione causale o conoscenza esatta degli esiti delle nostre offerte ipotetiche.
