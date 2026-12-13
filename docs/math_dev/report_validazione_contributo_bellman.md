# Quanto aggiunge Bellman a una scala di priority fee?

Validazione end-to-end KAIROS · Ethereum · 11 dicembre 2026  
Replay retrospettivo del 20–21 luglio 2026 · 13.141 origini comuni · trasferimento tipo 2 da 21.000 gas · cinque blocchi

## Risultato in cinque risposte

| Domanda | Riscontro |
|---|---|
| **1. Bellman supera ancora KAIROS rolling + P50?** | **Sì nel nuovo simulatore.** L’AR arriva al **98,90%** di inclusione entro cinque blocchi e paga **0,13567 gwei/gas** per origine. KAIROS arriva all’**87,47%** e paga **0,28021**. Il vantaggio di costo obiettivo è **0,66812 gwei/gas**. I dati consentono anche scenari in cui cambia segno. Una vittoria economica sul mercato, a pari affidabilità, resta indimostrata. |
| **2. Supera una sequenza crescente predefinita?** | **No, nel confronto decisivo a pari affidabilità.** La scala diagnostica riproduce il sequenziale. In un controllo aggiuntivo, una sequenza scelta sulla sola validation fra tutte le 65.780 ammissibili paga **il 5,14% in meno dell’AR**, con identiche probabilità simulate a ogni passo su tutte le origini. Il vantaggio dipende da come il valutatore raggruppa le tip. |
| **3. Quanto aggiunge il sequenziale rispetto all’AR?** | I due danno le stesse cinque offerte su **13.139 origini su 13.141**. Il sequenziale costa circa **808 wei/gas in più** nella nuova valutazione, a identica inclusione simulata. Affinando la risoluzione di stato con le stesse 22 offerte scompaiono anche le due eccezioni AR. |
| **4. Che cosa regge al cambio di ipotesi?** | Su queste origini si può sostituire il sequenziale con una tabella di cinque offerte **senza cambiare alcuna decisione**. Il miglioramento predittivo del nuovo valutatore riguarda i nuovi arrivi. Sugli hash già pendenti peggiora il Brier a cinque blocchi. Il valore monetario di inviare subito e il vantaggio di alzare la fee dipendono dalla legge di esecuzione. |
| **5. Che cosa serve discutere con Alessio?** | Quale hash considera un successo il modello quando convivono due versioni dello stesso nonce? Quale prezzo paga se vince la versione precedente? Come misurare la probabilità di accettazione e la latenza del rialzo? Quale differenza d’inclusione è accettabile a fronte di una fee più bassa? Sono le decisioni che cambiano l’interpretazione economica. |

Il risultato riguarda due giorni che erano già serviti al confronto Laurent. Il test indipendente gennaio–febbraio 2027 resta riservato. L’evidenza principale a favore di Bellman è un vantaggio della **strategia di submit e offerte che ha generato** rispetto alla particolare estensione P50. L’evidenza sulle azioni consente di misurare separatamente il valore dell’eseguire la ricorsione a ogni blocco. [Protocollo e scelte di validation](protocollo_validazione_contributo_bellman.md) · [Benchmark Laurent originale](report_end_to_end_bellman_kairos_laurent.md)

## 1. Che cosa è stato misurato

Dopo il parent chiuso si sceglie se attendere o entrare con stato iniziale di priority zero. All’ingresso si può già scegliere una tip positiva. Finché l’ordine resta attivo la tip può solo crescere o restare ferma. Alla prima inclusione la transazione paga una volta la base del blocco più la tip. Se scade, sia il mancato submit sia il pending terminale costano M nell’obiettivo. La spesa on-chain alla deadline è zero in entrambi i casi. La penalità M principale vale **4,58090214 gwei/gas**. Per leggere le tabelle vale l’identità

$$
J = \mathbb E[\text{pagamento per origine}] + M\,(1-P(\text{inclusione entro 5})).
$$

Un punto percentuale di inclusione vale quindi 0,045809 gwei/gas nell’obiettivo a M principale. Per convertire una spesa per origine da gwei/gas a ETH per trasferimento si moltiplica per 0,000021. Per esempio, 0,135666 gwei/gas corrispondono a circa 0,000002849 ETH. [Formulazione integrale e terminali](math_correction.md) · [Verifica economica indipendente](verifica_validazione_e2e.md)

| Ruolo | Date UTC e uso |
|---|---|
| Training dell’esecuzione | 6–18 luglio. Le storie degli hash stimano le probabilità. La curva interna del controller e i modelli di fullness restano quelli congelati nel progetto. |
| Validation | 19 luglio, con **1.956 origini economiche dalle 17:26:24 UTC**. Il fit originale di alcuni parametri del controller usa una parte precedente della stessa giornata. Il selettore del valutatore, i parametri delle baseline e i pesi delle miscele usano solo validation. |
| Replay storico | 6.566 origini il 20 luglio e 6.575 il 21. Stessi parent, stessi cinque header canonici e stesso M per le politiche di ogni confronto. Le 13.141 origini possono condividere blocchi. |
| Conferma indipendente | Nessun nuovo periodo acquisito. I due holdout mempool di luglio–agosto e il test indipendente del 2027 rimangono separati. |

Le decisioni consumano soltanto informazioni disponibili al loro parent. Il modello prospettico stima la sopravvivenza dalla storia visibile all’origine. Gli header futuri valorizzano ex post il pagamento nel blocco di eventuale inclusione. Il valutatore congelato usava anche la fullness realizzata del figlio per lo scoring. Il campionamento dei roster e i filtri di cap definiscono le popolazioni fattuali. [Audit della coorte](audit_coorte_end_to_end.md) · [Controlli sui confini temporali](verifica_validazione_e2e.md)

## 2. Perché i due Bellman scelgono quasi sempre la stessa offerta

Entrambi usano la logistica interna `priority_log`, la stessa penalità e le stesse 22 tip. La competitività stimata dipende principalmente dall’offerta. La dinamica di mercato cambia il costo di continuazione, ma quasi mai abbastanza da spostare il minimo su un’altra tip. Al primo passo, persino nel caso più vicino all’attesa, l’ingresso immediato ha un vantaggio di 0,03040 gwei/gas nell’AR e di 0,05341 nel sequenziale. Entrambi sottomettono al primo blocco in tutti gli episodi.

| Opportunità se ancora pending | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Scala del sequenziale, gwei/gas | 0,010000000 | 0,020752041 | 0,020752041 | 0,100000000 | 0,134917278 |

Le sole eccezioni AR sono le prime offerte ai parent 25.579.341 e 25.579.342. L’AR sceglie 0,003191935 gwei/gas. Entrambe le tip iniziali cadono nella stessa fascia dei due valutatori principali. Il vecchio valutatore attribuisce 633 wei/gas di costo medio aggiuntivo al sequenziale e il nuovo circa 808. La differenza deriva dal pagamento in caso d’inclusione iniziale su quei due parent. La scala diagnostica era emersa nel benchmark precedente. In validation entrambi i Bellman la seguono su tutte le 1.956 origini. [Margini sui singoli parent e ricostruzione delle azioni](validazione_benchmark_congelato.md)

**Limite indipendente dal valutatore.** A identica storia di azioni e stesso ordine corrisponde lo stesso esito potenziale. Solo due origini possono quindi generare un divario AR–sequenziale. Anche lasciando libera la risposta del mercato dal primo atto diverso, il divario assoluto di inclusione media è al massimo **2/13.141 = 0,01522 punti percentuali**. Usando i pagamenti possibili dei cinque blocchi e M, il divario assoluto di obiettivo è al massimo **0,0006302 gwei/gas**. Questo limite riguarda il valore medio del cambio di modello su questi parent, senza estrapolazioni ad altri mercati. [Limiti sui prefissi di azioni comuni](../../outputs/control_exp/e2e_validation/verification/frozen_prefix_bounds.csv)

![Dipendenza delle decisioni dalla griglia della tip, dalla risoluzione dello stato e da M](../../outputs/control_exp/e2e_validation/policies/schedules_sensitivity.png)

Con 34 offerte il percorso cambia su tutte le origini. Nel nuovo simulatore l’AR più fine paga circa 0,00613 gwei/gas in più a identica affidabilità. Cambiare soltanto la risoluzione di stato, mantenendo le 22 tip, toglie le due differenze AR. Con M a 3σ o 5σ cambiano rispettivamente 1.722 e 5.897 percorsi AR, mentre l’invio resta immediato. La variante con curva interna `conditional_log` produce 329 percorsi AR e 288 sequenziali e rinvia parte dei submit. Nel valutatore principale i rispettivi costi obiettivo salgono a 0,98947 e 1,01142. La possibilità di condizionare le azioni al mercato esiste già nel solver. Su questo campione la semplice attivazione di tale dipendenza non produce un guadagno. [Sensibilità, offerte e configurazioni](validazione_politiche.md)

## 3. Che cosa dicono le transazioni realmente osservate

Abbiamo ricostruito i primi avvistamenti, l’età, le altre versioni dello stesso sender/nonce, il consumo del nonce e la censura su **22.941.840 record** di 16 giorni. Esistono 2.111 roster RPC conservati su 114.782 blocchi e nessuna delle 100.544 origini comuni del periodo ha cinque roster RPC consecutivi. Un’inclusione positiva può essere attestata anche da altezza e timestamp della fonte allineati all’header. Un altro hash che consuma lo stesso nonce può risolvere un esito negativo per l’hash iniziale. Il primo avvistamento è quello del feed. Le osservazioni non certificano la presenza in ogni mempool o l’accettazione da parte di un builder. [Storie e provenienza degli esiti](validazione_storie.md)

Le due popolazioni hanno comportamenti molto diversi. I **nuovi arrivi** sono prime versioni visibili entro un secondo dopo il cutoff, con fee cap sufficiente. Le **pending** sono hash già presenti allo snapshot. La tabella usa le stesse osservazioni e l’offerta firmata di ciascun hash. Gli estremi fattuali assegnano gli esiti irrisolti prima tutti a zero e poi tutti a uno. Brier e log-loss sono sui casi risolti. Le tabelle tecniche forniscono anche gli estremi per l’intero campione.

| Popolazione | Blocchi | Intervallo fattuale | Previsto, vecchio → nuovo | Brier, vecchio → nuovo | Log-loss, vecchio → nuovo |
|---|---:|---:|---:|---:|---:|
| Nuovi arrivi, 4.318 | 1 | 81,43–81,52% | 68,16% → 77,96% | 0,1365 → 0,1190 | 0,4264 → 0,3710 |
| Nuovi arrivi, 4.318 | 5 | 95,53–95,62% | 92,43% → 94,82% | 0,0556 → 0,0388 | 0,1889 → 0,1498 |
| Già pending, 1.132 | 1 | 26,24% | 22,49% → 24,48% | 0,1295 → 0,1260 | 0,4008 → 0,3790 |
| Già pending, 1.132 | 5 | 66,87–75,62% | 54,32% → 50,27% | 0,1910 → 0,2077 | 0,5367 → 0,5996 |

Abbiamo confrontato due modelli di sopravvivenza discreta. Il primo usa durata, età e fascia della tip. Il secondo aggiunge le alternative già viste, base e fullness del parent e interazioni con la durata. Il secondo vince il criterio preregistrato sulla validation, con 0,10450 contro 0,11624 sul limite superiore medio del Brier a cinque blocchi, pesando allo stesso modo le due popolazioni. I dati futuri del mercato non entrano nelle sue probabilità fattuali. A cinque blocchi il Brier del nuovo modello migliora sui nuovi arrivi e peggiora sulle pending per ogni assegnazione degli esiti sconosciuti di questo campione. Il 21 luglio, sulle sole pending, prevede il 46,17% a fronte di almeno il 75,04% osservato. Nel gruppo pending con tip zero si osserva il 72,77% contro il 33,59% previsto. Il supporto empirico stretto su tutti e cinque i passi copre il 38,00% dei nuovi arrivi e il 29,33% delle pending. Per Bellman AR, il 30,71% della massa dei tentativi simulati ancora attivi cade fuori supporto e il 30,53% segue almeno un rialzo. [Superfici, metriche, errori per regime e dipendenza residua](validazione_sopravvivenza.md)

![Calibrazione fattuale per orizzonte e popolazione](../../outputs/control_exp/e2e_validation/survival/affidabilita.png)

**Quanta evidenza c’è sul primo rialzo di Bellman?** Sulle 161 origini in cui troviamo almeno un nuovo hash con la stessa offerta iniziale ci sono 280 hash comparabili. Di questi, **254 sono inclusi al primo blocco**. Dei 26 altri, 25 sono inclusi entro la deadline con la versione iniziale. Nell’unico gruppo con una seconda offerta osservata, il rialzo effettivo è a **1 gwei/gas**, contro **0,020752041** della scala Bellman. Nessun hash alternativo pubblicamente osservato riproduce il primo rialzo prescritto nemmeno ampliando la finestra sino alla deadline. I 279/280 ingressi dell’hash originario quantificano il comportamento di quella popolazione a quella fee iniziale. [Coincidenze per policy e origine](../../outputs/control_exp/e2e_validation/bump_support/test.csv) · [Verifica diretta sugli ZIP](../../outputs/control_exp/e2e_validation/verification/transport_and_raw_bump_independent.json)

Nell’inventario completo dei due giorni, su 12.544 gruppi multi-hash, 35 rispettano i criteri di medesimo trasferimento semplice e rialzo osservato prima del mining entro cinque blocchi sulle origini comuni. In 30 casi entra la seconda versione, in due la prima, in uno una versione successiva, in due il nonce viene consumato dopo la deadline. Richiedendo che entrambe le versioni abbiano anche cap ampio, rimangono 13 gruppi. Richiedendo inoltre il primo avvistamento entro un secondo, ne rimane **uno**. Selezionare i gruppi che all’effettivo rialzo erano ancora pendenti descrive il loro esito da quel momento. Il valore che avrebbero avuto mantenendo la vecchia offerta resta ignoto. [Inventario degli aumenti osservati](../../outputs/control_exp/e2e_validation/histories/observed_increases.csv) · [Esito del gruppo e della seconda versione](validazione_sopravvivenza.md)

## 4. Pagamenti, affidabilità e costo obiettivo

Le probabilità e i pagamenti seguenti sono **simulati con il nuovo valutatore**, sui medesimi header di luglio. Le medie per incluso dividono la somma dei pagamenti attesi per la somma delle probabilità d’inclusione. Tutte le policy della tabella sottomettono entro la scadenza in ogni origine. Il complemento della probabilità d’inclusione è dunque interamente pending terminale.

| Strategia | Inclusa entro 5 | Pending | Base per origine | Tip per origine | Pagato per origine | Pagato per incluso | Obiettivo J |
|---|---:|---:|---:|---:|---:|---:|---:|
| KAIROS rolling + P50 | 87,473% | 12,527% | 0,10276 | 0,17745 | 0,28021 | 0,32034 | 0,85406 |
| Submit immediato + P50 | 95,965% | 4,035% | 0,11548 | 0,18117 | 0,29665 | 0,30912 | 0,48150 |
| Fissa 0,003, scelta su sei livelli | 97,686% | 2,314% | 0,11722 | 0,00293 | 0,12015 | 0,12300 | 0,22617 |
| Crescente 0,03 → 0,30, scelta su tre rampe | 99,464% | 0,536% | 0,11957 | 0,04418 | 0,16375 | 0,16464 | 0,18832 |
| Scala diagnostica | 98,903% | 1,097% | 0,11882 | 0,01685 | 0,13567 | 0,13717 | 0,18594 |
| Bellman AR | 98,903% | 1,097% | 0,11882 | 0,01685 | 0,13567 | 0,13717 | 0,18593 |
| Bellman sequenziale 32×4 | 98,903% | 1,097% | 0,11882 | 0,01685 | 0,13567 | 0,13717 | 0,18594 |

Tutte le colonne monetarie sono in gwei/gas. La tabella riporta il menu primario. Il controllo aggiunto sulla griglia completa compare più avanti. Per un incluso AR, la base media è 0,12014 e la priority 0,01703. Per un incluso KAIROS sono 0,11748 e 0,20286. L’AR impiega in media 1,40 blocchi, ossia 15,86 secondi dal cutoff iniziale. Per KAIROS sono 3,19 blocchi e 37,47 secondi dal cutoff, di cui 13,52 secondi dal submit effettivo. L’attesa prima del submit spiega la maggior parte della differenza di latenza. [Tutte le componenti, i livelli fissi e i due denominatori](../../outputs/control_exp/e2e_validation/economics/test/improved_summary.csv) · [Esiti per episodio e probabilità a ogni passo](../../outputs/control_exp/e2e_validation/economics/test/improved.parquet)

### Timing, quotazione e penalità

- **Timing a parità di quotazione.** Fissando in entrambi i casi la P50 del parent iniziale, passare dal submit ritardato del rolling al submit immediato porta l’inclusione dall’87,399% al 95,965%. Aumenta il pagato per origine di 0,01680 ma riduce J di 0,37558. Aggiornare la P50 al parent effettivo, come fa il rolling congelato, abbassa J del rolling di 0,00302 rispetto all’usare quella iniziale.
- **Priority a parità di timing.** Passare dalla P50 immediata alla scala di Bellman aggiunge **2,938 punti** di inclusione, riduce il pagamento di **0,16098** e J di **0,29557**. Anche mantenendo la stessa scala crescente, il timing rolling raggiunge l’88,706% contro il 98,903% del submit immediato. I risultati misurano il comportamento delle politiche nell’ambiente dichiarato.
- **Quanto pesa M.** Nel confronto diretto AR meno KAIROS la spesa cambia di −0,14454, la penalità attesa di circa −0,52358 e J di −0,66812. Circa il 78% della differenza di J viene attribuito dal simulatore al minor rischio terminale. Con M a 3σ e 5σ, risolvendo di nuovo entrambi i controller, il divario di J è rispettivamente −0,53902 e −0,80628. Le tre penalità sono 3,45910, 4,58090 e 5,70271 gwei/gas.

La P50 contemporanea dei trasferimenti comparabili è identificata al submit rolling in **1.142/13.141** casi. In 11.999 il preventivo viene dall’ultimo parent certificato, con distanza mediana di 23 blocchi sull’intero campione e massima di 225. Dodici offerte vengono troncate al tetto M. Nel sottogruppo contemporaneo i costi obiettivo rolling e Bellman sono 0,71102 e 0,18536. Il sottogruppo dipende dal parent raggiunto dal rolling. Un nodo con P50 completa a ogni blocco costituirebbe un’altra baseline osservabile. [Ablation a timing e quotazione controllati](validazione_politiche.md)

### Affidabilità comparabile

Il singolo punto KAIROS congelato non raggiunge l’affidabilità AR in validation. Manca quindi un confronto diretto KAIROS–AR a pari affidabilità. Le famiglie di tip fisse e crescenti permettono invece di centrare il **99,2513%** AR di validation mescolando a priori due regole complete. Sul replay si misura nuovamente sia il pagamento sia l’affidabilità effettiva.

| Miscela di minimo pagamento di validation | Δ pagamento AR − miscela, gwei/gas | Δ inclusione AR − miscela, punti percentuali | IC 95% intraperiodo del Δ pagamento, blocchi di tre ore |
|---|---:|---:|---:|
| Fissa 0,03 o 0,30, con 48,86% di peso sulla seconda | −0,14482 | −0,0478 | [−0,14515, −0,14450] |
| Rampa 0,003 → 0,030 o 0,030 → 0,300, con 67,89% di peso sulla seconda | −0,01455 | −0,0209 | [−0,01470, −0,01439] |

Questi risultati riguardano il menu specificato. Nella selezione primaria per intervallo più stretto, lo spareggio sceglieva la fissa 0,10 invece di 0,03, pur avendo le due identica affidabilità stimata. La tabella usa il controllo aggiuntivo di costo minimo fra tutte le coppie della stessa famiglia, scelto e ponderato sulla sola validation. Nessun margine di equivalenza economica è stato concordato. Una piccola differenza residua misurata sul replay va riportata insieme al risparmio. [Regole di miscela e contrasti](validazione_economia.md) · [Tutti gli intervalli appaiati](../../outputs/control_exp/e2e_validation/economics/test/efficient_matched.csv)

![Frontiera costo e affidabilità dei controlli semplici preselezionati e delle politiche principali](../../outputs/control_exp/e2e_validation/economics/frontiera.png)

### Confronto aggiuntivo sulla stessa griglia di 22 offerte

Per rendere esplicito quanto dipenda dalle sole tre rampe generiche, abbiamo aggiunto un controllo esplorativo dopo il confronto primario. Prima di misurare queste regole nel replay, abbiamo enumerato **tutte le 65.780 sequenze non decrescenti** di cinque tip nella griglia originale. Ogni regola invia subito e usa solo il numero del blocco residuo. Sulla validation del 19 luglio abbiamo scelto il minimo di J e, separatamente, il minimo pagamento al target di inclusione AR. La curva esterna serve qui a valutare regole prefissate e può favorire offerte al bordo inferiore delle sue fasce. Le policy Bellman congelate continuano a usare la loro curva interna.

La sequenza a uguale affidabilità selezionata in validation è **0,003191935 → 0,020752041 → 0,020752041 → 0,020752041 → 0,134917278** gwei/gas. Sulle 13.141 origini ha **lo stesso vettore di cinque probabilità di prima inclusione** dell’AR nel simulatore primario, e paga **0,006968 gwei/gas in meno per origine**. Risparmia circa **il 5,14%** del pagamento medio AR. Il risparmio proviene dal primo slot (0,005137) e dal quarto (0,001831). I due prezzi più bassi restano nelle stesse fasce utilizzate dal valutatore. **A parità esatta di affidabilità simulata Bellman perde questo confronto.** Sul mercato due tip nella stessa fascia possono invece avere probabilità diverse. [Confronto economico e risultati dell’enumerazione](validazione_economia.md)

La sequenza che minimizza direttamente J in validation vale **0,003191935 → 0,003191935 → 0,134917278 → 0,134917278 → 0,134917278**. Nel replay raggiunge **99,719%**, paga 0,13679 e ha J pari a **0,14966**, contro 0,18593 dell’AR. Spende leggermente di più per origine. L’ulteriore affidabilità simulata ripaga la differenza nella specifica con M. Questi risultati, compreso il minimo al target esatto, sono aggiuntivi al confronto preregistrato sulle tre rampe. Il loro massimo interesse è diagnostico. Nei landmark fattuali del replay non c’è un singolo esempio esattamente a 3.191.935, 20.752.041 o 134.917.278 wei/gas. Trattare come equivalenti le offerte nella stessa fascia è una proprietà del valutatore. Nello scenario che riavvia l’età al cambio di hash, l’AR ottiene 1,176 punti di inclusione in più della sequenza al target e recupera vantaggio su J. [Scelte congelate sulla validation](../../outputs/control_exp/e2e_validation/open_loop/selection.json) · [Esiti per origine](../../outputs/control_exp/e2e_validation/open_loop/test_improved.parquet) · [Supporto esatto per offerta](../../outputs/control_exp/e2e_validation/open_loop/test_exact_factual_support.csv) · [Verifica dell’intera griglia](../../outputs/control_exp/e2e_validation/verification/open_loop_validation.json)

![Sequenze predefinite sulla griglia originale e risultati per costo e inclusione](../../outputs/control_exp/e2e_validation/open_loop/open_loop.png)

## 5. Che cosa cambia se i rialzi funzionano diversamente?

Il punto di partenza congelato è riproducibile dalle azioni e dal fit a 38.164 righe. Nel primo modello di esecuzione AR e sequenziale raggiungono il 96,018% e il rolling l’81,341%. Il vecchio stress a difficoltà persistente conserva un rango per transazione e ribalta il divario d’inclusione. Con il nuovo modello lo stesso stress fallisce un controllo fattuale sulle offerte costanti, prevedendo il 77,96% per i nuovi hash contro almeno il 95,53% osservato. Rimane uno stress informativo sul meccanismo. Dati di affidabilità a fee costante da soli non verificano il trasporto ai rialzi.

| Valutazione delle stesse decisioni principali | Inclusione AR | Inclusione KAIROS | Δ J AR − KAIROS | Δ J AR − rampa generica scelta |
|---|---:|---:|---:|---:|
| Congelata, hazard successivi | 96,018% | 81,341% | −0,80427 | +0,06390 |
| Congelata, difficoltà persistente | 64,341% | 68,645% | **+0,04135** | +0,46682 |
| Nuova, storia all’origine | 98,903% | 87,473% | **−0,66812** | **−0,00239** |
| Nuova, età dell’hash riavviata al rialzo | 96,313% | 87,473% | −0,54755 | **+0,06342** |
| Nuova, difficoltà persistente | 75,460% | 75,007% | −0,18181 | **+0,02975** |
| Nuova, gas storico insufficiente reso vincolante | 98,899% | 87,461% | −0,66847 | −0,00233 |

**Stress che rispettano ogni distribuzione stimata a tip invariata.** Abbiamo costruito due esecuzioni con uno stesso rango latente per ordine. Nella prima, dopo il rialzo l’ordine entra anche se la tip nuova avrebbe già superato la soglia in un blocco precedente. Nella seconda, la tip deve essere attiva proprio nel blocco di inclusione potenziale. Entrambe riproducono l’intera distribuzione a uno, due, tre, quattro e cinque blocchi di ogni offerta mantenuta costante. Rispetto alla fissa 0,003, il delta di J dell’AR diventa rispettivamente **−0,08606** e **+0,09358**. Rispetto al rolling resta favorevole in entrambi gli scenari, **−0,71395** e **−0,53431**. La calibrazione delle offerte costanti può quindi coesistere con ordinamenti opposti rispetto a una baseline semplice. [Microdati per origine e ipotesi](../../outputs/control_exp/e2e_validation/fixed_marginals/test.parquet)

**Quanto pesa la parte non osservata?** Come stress di trasporto, una frazione degli ordini ancora vivi al primo rialzo segue il modello primario e la frazione restante resta pendente sino alla deadline. Prima del rialzo tutte le azioni seguono la stessa legge. Le offerte costanti mantengono le stesse probabilità in ogni blocco. Quando la frazione conservata varia da zero a uno, il delta di J AR meno KAIROS passa da **+0,36748** a **−0,66812**. Il pareggio è al **35,48%**. Per battere la rampa generica selezionata occorre conservare più del **92,56%** e per battere la fissa 0,003 più del **96,11%**. Queste soglie descrivono una miscela di leggi per episodio. I 26 sopravvissuti senza rialzo corrispondente osservato non permettono di stimarne il peso. Lo scenario estremo ammette che il cambio di versione pregiudichi l’inclusione dell’ordine. Un’ipotesi che garantisca individualmente l’assenza di danno da sostituzione restringerebbe la classe di scenari e va motivata separatamente.

![Pareggio del costo obiettivo al variare della conservazione della massa di esecuzione dopo il primo rialzo](../../outputs/control_exp/e2e_validation/fixed_marginals/sensibilita_rialzi.png)

**Intervalli di identificazione e incertezza temporale.** Lasciando libere le probabilità dopo ogni rialzo e nelle celle senza supporto, ma fissando ai valori stimati quelle nelle celle supportate, il delta AR meno KAIROS è tra **−0,89041 e +0,44158** per J e tra **−13,67 e +16,37 punti** per l’inclusione. Il pagamento per origine resta inferiore in questo esercizio condizionato, con delta tra −0,18494 e −0,11180, ma comprende anche le origini non incluse. Eliminando anche l’ipotesi sui valori supportati, i limiti di J sul nastro storico si allargano a [−4,45122, +4,28355]. La stima puntuale condizionata al simulatore è molto più precisa. Nel modello principale i delta di J dei due singoli giorni sono −0,65985 e −0,67639. L’IC appaiato al 95% in blocchi di tre ore è [−0,73566, −0,61306]. Con due soli giorni il bootstrap giornaliero ha solo tre medie distinte. Nessuno di questi intervalli temporali include il rischio di aver specificato male l’esecuzione. [Limiti condizionati al supporto](../../outputs/control_exp/e2e_validation/economics/test/identification.csv) · [Limiti per consistenza delle azioni](../../outputs/control_exp/e2e_validation/verification/policy_prefix_bounds.csv) · [Sensibilità economiche](validazione_economia.md)

## 6. Decisioni per Alessio

1. **Definire l’evento di successo quando circolano più hash.** Nei 35 gruppi comparabili si osservano due vittorie della prima versione anche dopo un rialzo. La distinzione fra «entra l’ultima versione» ed «entra una versione che esegue il trasferimento richiesto» cambia sia l’etichetta sia la priority effettivamente pagata. Nel controllo fattuale dal primo rialzo osservato, un modello semplice stimato su 333 gruppi prevede 97,75% di successo per il gruppo contro 33/35 osservati e 92,24% per il secondo hash contro 30/35. La piccola coorte permette questo controllo descrittivo.
2. **Stabilire che cosa sappiamo di un rialzo prima di usarlo in un kernel di controllo.** Servono, per lo stesso trasferimento, tempi di invio e ricezione delle versioni, fee e cap esatti, politica di sostituzione del destinatario, visibilità della vecchia versione e versione effettivamente inclusa. I roster completi e i payload della classe consentirebbero anche una P50 contemporanea più spesso certificabile. Osservare una sola delle due offerte alternative limita comunque l’identificazione causale.
3. **Concordare affidabilità minima e significato operativo di M.** Una strategia può pagare meno lasciando pending più transazioni. L’attuale funzione obiettivo valorizza esplicitamente questo esito. Per un confronto operativo servono un target o una tolleranza d’inclusione concordati prima della misura.
4. **Decidere se età e storia devono entrare nella matematica.** Qui restano covariate del valutatore esterno. Usarle direttamente per scegliere q potrebbe richiedere uno stato esteso e una specifica del trattamento delle versioni precedenti. È una proposta da discutere separatamente. La formulazione attuale è rimasta quella di Alessio. La Bellman-informed neural network resta un filone successivo.

## 7. Registro dei controlli e riproduzione

| Controllo | Evidenza conservata |
|---|---|
| Integrità del precedente benchmark | Identiche 225 impronte SHA-256 prima e dopo. Ricostruita la superficie originale da 38.164 righe e rigenerate le decisioni primarie. Scarto massimo sulle quantità per episodio 1,78 × 10⁻¹⁵. [Ricevuta del benchmark](../../outputs/control_exp/e2e_validation/frozen_audit/verification.json) |
| Provenienza e censura | Controllati i 16 ZIP, i roster e gli header. Si conservano separatamente 73.579 righe parent/hash e i cataloghi degli hash alternativi. Nessun gruppo fattuale attraversa train, validation e replay nella coorte usata per il valutatore. [Manifesto delle storie](../../outputs/control_exp/e2e_validation/histories/manifest.json) |
| Pilot e congelamento | Audit delle storie su un giorno, pilot delle policy su 32 origini, fit di sopravvivenza su un sottocampione e scoring cronologico. I checkpoint giornalieri permettono la ripresa. Scelte di modelli, pesi delle miscele e sequenze registrate. [Valutatore](../../outputs/control_exp/e2e_validation/survival/selection.json) · [Policy primarie](../../outputs/control_exp/e2e_validation/economics/validation/selection.json) · [Sequenze supplementari](../../outputs/control_exp/e2e_validation/open_loop/selection.json) |
| Verifica fattuale | Riprodotti obiettivi di validation, Brier, log-loss ed estremi per gli esiti ignoti. Distinto il controllo ex ante sui nuovi arrivi da quello sugli hash già pendenti. Ricontrollati direttamente sugli ZIP gli hash con stessa offerta al primo rialzo prescritto. [Registro fattuale](../../outputs/control_exp/e2e_validation/verification/factual_checks.csv) · [Verifica dei rialzi e dei pareggi](../../outputs/control_exp/e2e_validation/verification/transport_and_raw_bump_independent.json) |
| Verifica economica indipendente | Ricalcolate 2.702.363 righe origine–policy–scenario nella validazione economica e altre 815.238 nel confronto aggiuntivo sulla griglia. Questi conteggi comprendono la stessa origine sotto più interventi. Verificate persistenza, primo ingresso assorbente, scomposizione del pagato, terminali, latenza, supporto, confronti appaiati e limiti. Massimo scarto assoluto nel primo ricalcolo 1,43 × 10⁻¹⁴. [Registro per scenario](../../outputs/control_exp/e2e_validation/verification/scenario_checks.csv) · [Registro della griglia](../../outputs/control_exp/e2e_validation/verification/open_loop_checks.csv) |
| Prove software | 43 test sintetici e di regressione superati. Ruff e Vulture sui nuovi moduli e test. L’esecuzione usa il progetto locale su `math-dev`, HEAD `ac7e1a77`, con dipendenze già installate. Il benchmark e i sorgenti storici erano in parte non tracciati, perciò la riproduzione richiede anche gli input congelati locali. |

Il driver completo è stato rieseguito dalla radice del progetto sui checkpoint locali e ha completato anche le verifiche indipendenti finali. Il primo comando ripete questo percorso. La raccolta dei test richiede che sia la radice sia la directory `src` siano nel percorso Python, impostato dal driver. Il secondo verifica le impronte del rilascio corrente. Il manifesto include codice, tabelle, grafici e report; roadmap e handoff sono documenti di lavoro destinati ad aggiornarsi. Tutte le elaborazioni sono offline.

```sh
sh experiments/math_exp/control_exp/e2e_validation/reproduce.sh
PYTHONPATH=.:src .venv/bin/python -m experiments.math_exp.control_exp.e2e_validation.receipt verify
```

[Driver di riproduzione](../../experiments/math_exp/control_exp/e2e_validation/reproduce.sh) · [Manifesto dei risultati](../../outputs/control_exp/e2e_validation/manifest.json) · [Verifica indipendente](verifica_validazione_e2e.md) · [Handoff](handoff_2026_12_09_timing_e_inclusione.md)
