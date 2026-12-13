# Bellman e Laurent–Brotcorne–Fortz su Ethereum: quanto costa l’inclusione entro cinque blocchi?

**12 dicembre 2026 · Replay retrospettivo Ethereum del 20–21 luglio 2026.**

**Su 13.141 origini comuni, i dati non dimostrano che Bellman costi meno a uguale affidabilità.** Nel valutatore primario Bellman AR include il **98,90%** pagando **0,13567 gwei/gas** per origine. Laurent calibrato con α = 0,95 costa meno (**0,11994**) e include meno (**97,69%**). Con α = 0,99 costa di più (**0,21551**) e include ancora meno (**97,99%**). Bellman domina quindi quest’ultima configurazione nel simulatore. Già in validation, tuttavia, la massima affidabilità di Laurent calibrato era **98,56%**, sotto il **99,25%** di Bellman. Nessuna miscela dei prezzi ammessi permette il confronto primario al livello richiesto. Nei tre scenari secondari che ammettono una miscela, il segno della differenza di pagamento cambia. [Protocollo fissato prima dei nuovi punteggi](protocollo_benchmark_laurent.md) · [Decisioni di validation](../../outputs/control_exp/laurent_benchmark/metrics/validation_matching.json)

![Frontiera del pagamento medio e della probabilità di inclusione con IC su entrambi gli assi](../../outputs/control_exp/laurent_benchmark/metrics/test/frontier.png)

*Ogni punto usa gli stessi parent. Verso destra aumenta l’affidabilità, verso il basso diminuisce la spesa. Le barre mostrano gli intervalli marginali dei due assi. Le differenze fra strategie sono calcolate direttamente sulle coppie di episodi.*

## Che cosa misura l’esperimento

| Ruolo | Date UTC, osservazioni e uso |
|---|---|
| Training dell’esecuzione e del calibratore | 6–18 luglio. Storie fattuali e fee firmate. Il calibratore supplementare dispone di 25.935 primi hash comparabili, di cui 25.920 con esito risolto a cinque blocchi. I controller conservano i fit originali di fullness e inclusione. |
| Validation economica | 19 luglio, **1.956 origini** dal parent 25.568.240, dopo il fit originale del controller. Qui si determinano coppie di α e pesi delle miscele. |
| Replay economico | 20 luglio, **6.566** origini; 21 luglio, **6.575**. Cinque header canonici consecutivi per origine. Tutte le strategie usano ogni episodio ammissibile. |
| Conferma indipendente | Le due giornate erano già note al progetto. Il periodo gennaio–febbraio 2027 e le altre finestre riservate restano disponibili per una verifica separata. |

La decisione si prende al cutoff di un secondo dopo il timestamp del parent. Il trasferimento ipotetico è di tipo 2, consuma 21.000 gas e ha cap sufficiente. Si paga una sola volta nel primo blocco di inclusione. Per ogni strategia valorizziamo **la base realmente registrata in quel blocco più la tip dell’offerta**. Il blocco in cui sarebbe entrata la transazione è un esito controfattuale. La funzione obiettivo è definita da

$$
J = E[\text{pagamento entro cinque blocchi per origine}]
+ M\,P(\text{nessuna inclusione entro cinque blocchi}).
$$

Il §4 di Alessio assegna **M sia a chi resta inattivo sia a chi resta pending alla deadline**. Nel libro dei pagamenti entrambi spendono zero entro l’orizzonte. Nei solver l’ordine entra con priorità iniziale zero e può scegliere subito una tip positiva, poi mantenerla o aumentarla. Gli aumenti sono gratuiti nel modello. [Matematica e terminali](math_correction.md) · [Criteri della coorte](audit_coorte_end_to_end.md)

### Dal paper ai due benchmark contemporanei

1. **Metodo storico, verificato indipendentemente.** Laurent, Brotcorne e Fortz minimizzano la gasprice di un ordine da inviare subito sotto il vincolo di inclusione entro un tempo T con probabilità almeno α, eq. (2)–(3). Nel caso deterministico la distribuzione sulla coda combina prezzo minimo dei miner, capienza e numero di blocchi, eq. (4)–(10). Il simulatore stocastico conta gli eventi di inclusione, eq. (11); la ricerca binaria individua la prima offerta ammissibile. Le eq. (14)–(22) riguardano la calibrazione di arrivi, blocchi, miner, gas e prezzi; le eq. (23)–(24) confrontano il quantile temporale previsto con l’esito al prezzo realmente firmato. In un caso PoW con un concorrente, la soluzione analitica vale **45,0017%** e 2.500 estrazioni restituiscono **45,0000%**. I dati del listener Utocat, circa cinque milioni di transazioni del 6–13 novembre 2019, e il codice degli autori non sono stati individuati nelle fonti pubbliche controllate. La riproduzione delle tabelle originali resta aperta. [Audit del testo, delle ambiguità e degli archivi pubblici](audit_riproducibilita_laurent_2022.md) · [Articolo e DOI](https://orbi.uliege.be/handle/2268/308573) · [Caso analitico eseguibile](../../outputs/control_exp/laurent_benchmark/historical_fixed_order.json)
2. **LBF strutturale, adattamento post-EIP-1559.** Al parent h la policy ricostruisce la coda pubblica visibile con TTL di due ore e le precedenze per nonce. Parte da tutte le 100 finestre storiche equiprobabili di cinque blocchi con inizio da h−104 a h−5, già chiuse al cutoff. Trasporta arrivi, fee cap, tip cap, capacità e pressione pubblica stimata. Per i concorrenti dinamici la tip effettiva è il minimo fra tip cap e fee cap meno base fee. Se il cap non copre la base, la transazione è inammissibile. Un builder simulato confronta le teste eseguibili per nonce, controlla il gas residuo e aggiorna la base tra blocchi. LBF invia subito e mantiene il **più piccolo bid intero** che nella coda raggiunge α. Se il tetto impedisce di raggiungerlo, la regola invia al tetto e registra l’insuccesso. Nessun caso irraggiungibile sui quattro α del replay. La quota di capacità pubblica, gli arrivi nascosti, i saldi non osservati e la relazione fra mittenti reali e ricampionati restano ipotesi. [Adattamenti componente per componente](audit_laurent_brotcorne_fortz.md) · [Riscontro su capacità e orologi](../../outputs/control_exp/laurent_benchmark/inputs/verified_market.json)
3. **LBF calibrato, variante supplementare.** La policy corregge la probabilità della stessa coda con una regressione logistica monotona sulla frequenza simulata e sulla tip realmente firmata, poi inverte la curva mantenendo lo stesso α e la stessa regola di invio. La specifica è stata scelta conoscendo il precedente studio di luglio e prima di produrre le nuove quotazioni. Fit esclusivamente sul training, controllo sui 15 esiti ignoti, nessuna scelta del calibratore o di α sulla base del replay. Anche qui i quattro vincoli sono sempre raggiungibili **nella previsione della policy**. [Formula, coefficienti, dati e calibrazione](benchmark_laurent_metodo_e_dati.md) · [Controllo dei minimi interi](../../outputs/control_exp/laurent_benchmark/verification.json)

Il **Bellman AR completo** usa logit–Student-t per la fullness e la curva interna `priority_log` con zero stimato ed estrapolazione. Il **sequenziale completo** cambia la dinamica della fullness: MLP 96/64, 64 prototipi, kernel `combination_64_price`, griglia di stati **32×4**. Entrambi ottimizzano attesa, submit e rialzi con le medesime equazioni; a M principale hanno 22 offerte. **KAIROS rolling + P50** decide il timing con le quattro teste congelate e mantiene la P50 dei trasferimenti comparabili disponibile al submit. In 1.142 casi la P50 è certificabile nel parent corrente, negli altri 11.999 usa l’ultima disponibile, con ritardo mediano di 23 blocchi e massimo di 225. [Identità e parametri dei Bellman](audit_bellman_completo.md) · [Provenienza della P50](audit_rolling_p50.md)

### Chi assegna l’inclusione

Il valutatore primario è il modello esterno di sopravvivenza `history`, stimato sulle storie di luglio e selezionato precedentemente in validation. Le policy gli sottopongono i percorsi di offerte. Il valutatore stima il rischio d’inclusione del pending sopravvissuto in ciascuno dei cinque blocchi. Gli header realizzati valorizzano il pagamento se l’ordine entra. Il modello interno dei Bellman, il simulatore della coda Laurent e il valutatore sono distinti; il calibratore Laurent e il valutatore condividono la fonte osservativa. Nessuna origine comune ha cinque roster RPC completi. Per questi ordini ipotetici si conservano le masse controfattuali di **prima** inclusione. Nel controllo Monte Carlo ogni policy riceve gli stessi uniformi per origine; a 64 draw lo scarto massimo fra inclusione campionata e integrata nel primario è **0,040 punti percentuali**. [Validazione sui trasferimenti osservati](validazione_sopravvivenza.md) · [Esiti comuni per episodio](../../outputs/control_exp/laurent_benchmark/evaluation/test.parquet) · [Controllo Monte Carlo dell’esecuzione](../../outputs/control_exp/laurent_benchmark/evaluation/test_crn.csv)

## 1. Costo e affidabilità

**Valutatore primario, M comune = 4,58090214 gwei/gas.** Le colonne di costo sono gwei/gas salvo l’ultima. Base, priority, pagamento e obiettivo sono medie su tutte le 13.141 origini. Il costo condizionato è il pagamento complessivo diviso per la massa attesa di inclusioni. Il totale in ETH è il pagamento per origine × 13.141 × 21.000 / 10⁹. Le origini sono esperimenti separati, anche quando i cinque blocchi si sovrappongono.

<!-- levels -->

| Strategia | Inclusione (%) | Base | Priority | Pagato | Pagato se inclusa | Obiettivo | Totale atteso (ETH) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Rolling + P50 | 87,473 | 0,10276 | 0,17744 | 0,28021 | 0,32033 | 0,85406 | 0,077326 |
| Bellman AR | 98,903 | 0,11882 | 0,01685 | 0,13567 | 0,13717 | 0,18593 | 0,037438 |
| Bellman sequenziale | 98,903 | 0,11882 | 0,01685 | 0,13567 | 0,13717 | 0,18594 | 0,037439 |
| LBF strutturale 80% | 88,154 | 0,10515 | 0,00007 | 0,10522 | 0,11936 | 0,64788 | 0,029038 |
| LBF strutturale 90% | 89,029 | 0,10627 | 0,00015 | 0,10641 | 0,11953 | 0,60897 | 0,029366 |
| LBF strutturale 95% | 89,263 | 0,10652 | 0,00020 | 0,10672 | 0,11956 | 0,59858 | 0,029452 |
| LBF strutturale 99% | 89,956 | 0,10734 | 0,00060 | 0,10794 | 0,11999 | 0,56804 | 0,029787 |
| LBF calibrato 80% | 87,592 | 0,10441 | 0,00003 | 0,10445 | 0,11924 | 0,67286 | 0,028824 |
| LBF calibrato 90% | 89,470 | 0,10672 | 0,00027 | 0,10699 | 0,11958 | 0,58936 | 0,029524 |
| LBF calibrato 95% | 97,686 | 0,11722 | 0,00272 | 0,11994 | 0,12278 | 0,22596 | 0,033098 |
| LBF calibrato 99% | 97,986 | 0,11761 | 0,09789 | 0,21551 | 0,21994 | 0,30777 | 0,059472 |

<!-- /levels -->

[Tabella completa con denominatori e masse dei cinque blocchi](../../outputs/control_exp/laurent_benchmark/metrics/test/summary.csv)

Confrontando **AR meno LBF strutturale a α = 0,99**, Bellman paga **0,027725 gwei/gas in più**, IC giornaliero 95% [+0,025940, +0,029508], e guadagna **8,9465 punti di inclusione**, IC [+8,5087, +9,3836]. Grazie alla minore probabilità di incorrere nella penalità, il costo obiettivo scende di **0,382104 gwei/gas**. Con **LBF calibrato a α = 0,99** cambia il confronto: Bellman paga **0,079843 gwei/gas in meno** e guadagna **0,9168 punti**. Per quel singolo punto la minore spesa di Bellman è compatibile con un servizio migliore nel primario. Il confronto con α = 0,95 mostra perché tale risultato non si estende all’intera frontiera. [Stime e IC appaiati per ogni livello](../../outputs/control_exp/laurent_benchmark/metrics/test/paired_levels.csv)

### Confronto a livello di servizio fissato

Per ogni valutatore e valore di M, il target è l’affidabilità del Bellman in validation. Si cerca un singolo punto Laurent coincidente o la coppia di α con l’intervallo più stretto che racchiude il target. Una miscela sceglie una delle due **policy intere** all’origine. Coppia e probabilità di scelta sono congelate il 19 luglio. Un riferimento «più vicino» indica che non si può interpolare. Nel test si ricalcolano separatamente costo e affidabilità della miscela. I dati non fissano una tolleranza entro cui dichiarare due livelli di servizio equivalenti.

Per LBF strutturale nessuna delle 30 combinazioni modello/M/valutatore ammette una miscela. Per LBF calibrato sono 18 su 30, tutte nei tre scenari secondari indicati sotto. Ogni differenza è **AR a M principale meno LBF calibrato**. Fra parentesi quadre sono riportati gli IC 95% appaiati per giorno UTC.

<!-- matching -->

| Valutatore | Riferimento dalla validation | Δ inclusione (pp) | Δ pagato | Δ obiettivo |
| --- | --- | --- | --- | --- |
| Primario | α 99% più vicino | 0,917 [0,880, 0,953] | -0,07984 [-0,08021, -0,07947] | -0,12184 [-0,12314, -0,12054] |
| Età dell’hash azzerata | α 90/95, 85,81% su 95 | -0,207 [-0,221, -0,193] | 0,01951 [0,01928, 0,01974] | 0,02899 [0,02859, 0,02940] |
| Rango, finestra del blocco | α 90/95, 80,11% su 95 | -0,226 [-0,250, -0,202] | 0,01116 [0,01104, 0,01129] | 0,02152 [0,02055, 0,02250] |
| Rango, recupero dei blocchi precedenti | α 99% più vicino | 1,974 [1,883, 2,066] | -0,07722 [-0,07781, -0,07663] | -0,16767 [-0,17125, -0,16408] |
| Valutatore storico | α 95/99, 73,00% su 99 | -0,183 [-0,202, -0,165] | -0,04883 [-0,04902, -0,04863] | -0,04043 [-0,04145, -0,03940] |

<!-- /matching -->

![Differenze di costo e di affidabilità per le tre miscele scelte in validation](../../outputs/control_exp/laurent_benchmark/metrics/test/matched_scenarios.png)

- **Valutatore storico.** Con l’esecutore esterno dello studio precedente, Bellman risparmia **0,04883 gwei/gas** e perde **0,183 punti** di inclusione rispetto alla miscela scelta in validation.
- **Età dell’hash azzerata e rango per finestra.** Nel primo caso un rialzo fa ripartire l’orologio dell’hash. Nel secondo, ogni opportunità accetta l’ordine quando il suo rango latente cade nella finestra di quel blocco. Bellman paga rispettivamente **0,01951 e 0,01116 in più** e include **0,207 e 0,226 punti in meno**.
- **Rango con recupero.** Un’offerta più alta può recuperare ranghi che sarebbero stati inclusi precedentemente a quel prezzo. Anche questa ipotesi conserva i tempi marginali di prima inclusione per un’offerta costante. Come nel primario, la validation non consente il pareggio.

Le 5.000 repliche di bootstrap, seed 2026, riutilizzano gli stessi giorni per entrambe le strategie e pesano per il numero di origini. Con soli due giorni, gli intervalli giornalieri hanno risoluzione limitata. Gli intervalli su blocchi orari UTC riportati nel CSV misurano la variabilità interna del periodo. Nessuno dei due bootstrap include l’incertezza del modello di esecuzione. Per i tre confronti con miscela, lasciando libera la risposta dopo i rialzi e fuori supporto, gli intervalli appaiati di pagamento comprendono tutti zero. Gli estremi sono [−0,02186, +0,04520] per il reset, [−0,02109, +0,04588] per il rango per finestra e [−0,19690, +0,13254] per il valutatore storico. [Contrasti con entrambe le unità di ricampionamento](../../outputs/control_exp/laurent_benchmark/metrics/test/matching.csv) · [Limiti di identificazione delle miscele](../../outputs/control_exp/laurent_benchmark/evaluation/test_matched_bounds_scenarios.csv)

## 2. Quanto dipende dal submit e quanto dal prezzo?

**Contro Laurent il contributo del timing è zero su questa coorte.** I due Bellman e LBF inviano tutti al primo blocco. Cambiano la prima offerta e il suo aggiornamento dopo un fallimento. Contro LBF strutturale al 99%, la sola prima tip AR mantenuta aggiunge **7,73 punti d’inclusione** al costo di **0,01905 gwei/gas** per origine. I rialzi successivi aggiungono **1,22 punti** e **0,00868 gwei/gas**. Con LBF calibrato al 95%, la prima tip AR mantenuta dà quasi la stessa inclusione stimata; costa circa 0,00705 gwei/gas in più. Il valutatore assegna probabilità per fasce di prezzo e può trattare allo stesso modo importi diversi.

Contro KAIROS la prima parte della differenza riguarda anche il **momento di submit**. Le prime quattro righe sostituiscono una decisione alla volta dal rolling a Bellman AR. Fissare prima la P50 già disponibile all’origine permette poi di anticipare il submit mantenendo identica l’offerta. La scomposizione dipende dall’ordine delle sostituzioni. Delta appaiati con IC giornalieri 95%.

<!-- contribution -->

| Confronto appaiato | Δ inclusione (pp) | Δ pagato | Δ obiettivo |
| --- | --- | --- | --- |
| Quotare P50 all’origine, stesso timing rolling | -0,074 [-0,100, -0,048] | -0,00036 [-0,00181, 0,00108] | 0,00302 [0,00277, 0,00328] |
| Anticipare il submit, stessa P50 | 8,566 [7,941, 9,189] | 0,01680 [0,01479, 0,01881] | -0,37558 [-0,40213, -0,34899] |
| Adottare la prima tip AR, mantenuta | 1,721 [1,601, 1,841] | -0,16966 [-0,18403, -0,15530] | -0,24849 [-0,26839, -0,22862] |
| Eseguire anche i rialzi AR | 1,217 [1,170, 1,264] | 0,00868 [0,00836, 0,00899] | -0,04707 [-0,04892, -0,04523] |
| Prima tip AR mantenuta meno LBF strutturale 99% | 7,729 [7,339, 8,119] | 0,01905 [0,01758, 0,02052] | -0,33503 [-0,35143, -0,31861] |
| AR completo meno rolling + P50 | 11,430 [10,853, 12,006] | -0,14454 [-0,16269, -0,12642] | -0,66812 [-0,67639, -0,65984] |

<!-- /contribution -->

**Tempi e scadenze.** Il tempo al submit parte dal cutoff dell’origine ed è condizionato al submit. Il blocco e i secondi di prima inclusione sono condizionati all’inclusione entro il quinto blocco. Il CSV riporta anche il tempo dal submit all’inclusione.

<!-- time -->

| Strategia | Mai inviata (%) | Pending (%) | Opportunità di submit | Secondi al submit | Blocco di inclusione | Secondi all’inclusione |
| --- | --- | --- | --- | --- | --- | --- |
| Rolling + P50 | 0,00 | 12,527 | 3,117 | 25,48 | 3,193 | 37,47 |
| Bellman AR | 0,00 | 1,097 | 1,000 | 0,00 | 1,400 | 15,86 |
| Bellman sequenziale | 0,00 | 1,097 | 1,000 | 0,00 | 1,400 | 15,86 |
| LBF strutturale 80% | 0,00 | 11,846 | 1,000 | 0,00 | 1,629 | 18,62 |
| LBF strutturale 90% | 0,00 | 10,971 | 1,000 | 0,00 | 1,614 | 18,45 |
| LBF strutturale 95% | 0,00 | 10,737 | 1,000 | 0,00 | 1,610 | 18,39 |
| LBF strutturale 99% | 0,00 | 10,044 | 1,000 | 0,00 | 1,590 | 18,15 |
| LBF calibrato 80% | 0,00 | 12,408 | 1,000 | 0,00 | 1,637 | 18,72 |
| LBF calibrato 90% | 0,00 | 10,530 | 1,000 | 0,00 | 1,605 | 18,33 |
| LBF calibrato 95% | 0,00 | 2,314 | 1,000 | 0,00 | 1,365 | 15,44 |
| LBF calibrato 99% | 0,00 | 2,014 | 1,000 | 0,00 | 1,348 | 15,24 |

<!-- /time -->

[Percorsi fatturati nell’esecutore comune](../../outputs/control_exp/laurent_benchmark/evaluation/test.parquet) · [Metriche temporali](../../outputs/control_exp/laurent_benchmark/metrics/test/summary.csv)

## 3. Il kernel sequenziale aggiunge valore nel problema completo?

Al M di riferimento, AR e sequenziale scelgono le stesse cinque offerte in **13.139 origini su 13.141**. Negli altri due casi cambia solo la prima tip. Il valutatore assegna le due offerte alla stessa fascia: l’inclusione stimata coincide e il sequenziale costa in media **808 wei/gas in più**. La sequenza del modello a 64 prototipi coincide sempre con una sola scala prefissata. Questo limita il valore economico attribuibile alla sua dipendenza dallo stato in questo campione. [Margini, prezzi e due origini eccezionali](validazione_benchmark_congelato.md)

Le penalità usate dai solver sono 3,459096960, 4,580902141 e 5,702707321 gwei/gas. Il confronto principale contabilizza sempre a 4σ. L’ultima colonna mostra separatamente l’obiettivo valutato alla penalità per cui il solver è stato ottimizzato.

<!-- penalties -->

| Bellman | σ oltre la media | Inclusione (%) | Pagato | Obiettivo a M comune | Obiettivo al proprio M |
| --- | --- | --- | --- | --- | --- |
| AR | 3 | 98,8972 | 0,13536 | 0,18587 | 0,17350 |
| Sequenziale | 3 | 98,9025 | 0,13566 | 0,18594 | 0,17363 |
| AR | 4 | 98,9026 | 0,13567 | 0,18593 | 0,18593 |
| Sequenziale | 4 | 98,9026 | 0,13567 | 0,18594 | 0,18594 |
| AR | 5 | 99,0821 | 0,13634 | 0,17839 | 0,18868 |
| Sequenziale | 5 | 99,1007 | 0,13641 | 0,17761 | 0,18769 |

<!-- /penalties -->

A 3σ i percorsi divergono in 1.720 origini; a 5σ in 390. A 5σ il sequenziale migliora l’obiettivo comune di circa 0,00078 gwei/gas aumentando l’inclusione di 0,0186 punti e pagando 0,00007 gwei/gas in più. Queste variazioni, e il quasi pareggio a 4σ, non stabiliscono un vantaggio monetario robusto del kernel sequenziale. [Ricostruzione delle azioni a ogni M](../../outputs/control_exp/laurent_benchmark/evaluation/test_bellman_rebuild.csv) · [Diversità dei percorsi](../../outputs/control_exp/laurent_benchmark/evaluation/test_support_actions.csv)

**Regimi e giorni.** Nel primario, passando dal terzile di fullness più basso al più alto, AR risparmia rispetto a LBF calibrato al 99% rispettivamente 0,0773, 0,0793 e 0,0829 gwei/gas; il vantaggio d’inclusione scende da 1,24 a 0,54 punti. Nei tre terzili di base fee il risparmio è circa 0,0822, 0,0802 e 0,0775 gwei/gas. Il 20 e il 21 luglio AR paga rispettivamente 0,12487 e 0,14645, contro 0,20509 e 0,22592 per LBF calibrato al 99%; in entrambi i giorni il calibrato al 95% rimane meno costoso e meno affidabile di AR. Sono variazioni all’interno delle stesse due giornate. [Risultati per regimi e per tutte le strategie](../../outputs/control_exp/laurent_benchmark/metrics/test/regimes.csv) · [Risultati giornalieri](../../outputs/control_exp/laurent_benchmark/metrics/test/daily.csv)

## 4. Cosa possiamo difendere con dati osservati?

**L’inclusione al prezzo firmato è direttamente verificabile in una coorte distinta dalle strategie simulate.** Su 4.318 hash comparabili nel replay, 4.125 entrano entro cinque blocchi, 189 falliscono con esito risolto, 4 restano ignoti. La frequenza fattuale è quindi **95,53–95,62%**. Per le 4.125 inclusioni attestate il pagamento effettivo entro la deadline ammonta a **0,074699 ETH**. Fra i 175 hash che firmano esattamente il preventivo strutturale per α = 0,99 entrano 161, **92,00%** (IC per ore 88,39–95,53%), contro 99,73% previsto su quelle stesse offerte. Si tratta di mittenti che hanno scelto proprio quel prezzo. [Transazioni, costo e coincidenze per ciascun α](benchmark_laurent_metodo_e_dati.md)

**La calibrazione migliora la previsione sui prezzi osservati.** La media prevista passa da 97,32% a 95,38% e il Brier sui 4.314 risolti da 0,04358 a 0,03807. L’IC appaiato sulla riduzione del Brier, includendo i quattro esiti ignoti, è [0,00023, 0,01193]. Per α calibrato 0,90 entrano 136 delle 152 transazioni a prezzo coincidente. Per α calibrato 0,80, 0,95 e 0,99 le coincidenze allo stesso parent sono zero. A 0,99 la distanza mediana dalla fee firmata più vicina nel training è solo 109.106 wei/gas, ma manca l’esito al bid alternativo per la stessa transazione. [Controllo appaiato del Brier](../../outputs/control_exp/laurent_benchmark/inputs/calibrated_brier_delta_test.csv) · [Supporto dei preventivi](../../outputs/control_exp/laurent_benchmark/inputs/calibrated_bid_support_test.csv)

**La risposta ai rialzi resta il limite principale.** Fra 280 hash già studiati che partivano dalla stessa tip di Bellman, 26 superavano il primo blocco e nessuno eseguiva il primo rialzo prescritto. Nel primario il 30,71% della massa attesa dei tentativi AR cade fuori dal supporto stretto del valutatore. Per AR meno LBF calibrato al 99%, mantenendo la legge nelle sole celle supportate prima dei rialzi, i limiti di pagamento sono [−0,12068, −0,03812] gwei/gas, mentre quelli d’inclusione vanno da **−23,73 a +11,10 punti**. Anche se la minore spesa regge a questa sensibilità, il vantaggio congiunto di costo e affidabilità richiede informazioni sulla risposta alle sostituzioni. [Limiti appaiati](../../outputs/control_exp/laurent_benchmark/evaluation/test_paired_bounds.csv) · [Evidenza sui rialzi reali](report_validazione_contributo_bellman.md)

**Con Alessio rimangono tre decisioni operative.** Quale hash conta come successo se convivono più versioni dello stesso trasferimento? Quale prezzo paga l’ordine se vince una versione precedente? Quale differenza d’inclusione sarebbe accettabile a fronte di una fee inferiore? Per una conferma indipendente servono un target o margine concordato prima del test e dati su invio, ricezione, rialzo, accettazione e inclusione delle singole versioni. Il terminale economico del pending è già esplicito nella matematica.

## 5. Cosa chiedere agli autori

1. **Log del listener Utocat**, con hash e tempi di prima ricezione di transazioni e blocchi, periodi di disconnessione, hash mai minati o apparsi soltanto on-chain. Consentirebbero di ricostruire la coda vista dall’utente.
2. **Identificativi delle dieci coorti da mille transazioni**, regole di selezione e censura, finestre T e K, snapshot puliti con saldi e nonce e receipt con gas consumato. Permetterebbero di riprodurre le tabelle di copertura.
3. **Implementazione, seed e parametri effettivi**, inclusi floor e pesi dei miner, precedenze degli arrivi futuri, pareggi, delay e gestione del primo blocco. Un piccolo caso condivisibile con scenari estratti, soglie e prezzi attesi permetterebbe di verificare le convenzioni anche senza l’intera traccia. [Dettaglio delle richieste e relative verifiche](audit_riproducibilita_laurent_2022.md)

## Riproduzione e controlli di accettazione

Dalla radice locale di KAIROS, con la venv Python 3.11, un compilatore C++17, Corpus Ethereum, ZIP Flashbots, storie e pesi congelati. Un commit del solo codice non ricostruisce gli input locali. Per verificare l’integrità di **questa consegna** e per rigenerare lo studio sono disponibili due comandi distinti, da eseguire nell’ordine indicato se si desiderano entrambi i controlli.

```sh
PYTHONPATH=.:src .venv/bin/python -m experiments.math_exp.control_exp.laurent_benchmark.manifest verify
sh experiments/math_exp/control_exp/laurent_benchmark/reproduce.sh
```

Dopo una nuova esecuzione i tempi e i file che li registrano possono cambiare. L’audit numerico ricostruisce dalle fonti le quantità del confronto. L’analisi usa checkpoint giornalieri; l’integrazione esatta delle 100 tracce evita rumore Monte Carlo aggiuntivo. Nel test, passando da 100 a 500 e 2.500 estrazioni con reinserimento, l’errore medio di probabilità rispetto alla legge finita scende da 1,64 a 0,68 e 0,30 punti. A 2.500 estrazioni il prezzo minimo coincide nell’84,09% dei casi. Più estrazioni dalla stessa legge non migliorano la sua rappresentatività del mercato. Per i 16 giorni sono stati riscontrati 22.941.840 record (2,09 GiB compressi). La lettura degli ZIP, il calcolo della coda e il salvataggio delle tre giornate di offerte hanno richiesto circa 108 s complessivi sul Mac arm64, a cui si aggiungono circa 177 s per costruire gli esempi dei tredici giorni di training del calibratore. La sola generazione delle azioni di test AR/sequenziale con modelli caricati richiede circa 0,64/0,87 s; la lettura delle decisioni rolling già stimate circa 0,01 s. I tempi riguardano fasi diverse. [Perimetro e tempi](benchmark_laurent_metodo_e_dati.md) · [Misure per policy](../../outputs/control_exp/laurent_benchmark/metrics/resources.csv)

| Criterio | Evidenza di chiusura |
|---|---|
| Paper, casi a soluzione nota, precedenze e capacità | [Audit storico §§4–8](audit_riproducibilita_laurent_2022.md), caso PoW analitico e controlli con target inserito esplicitamente in coda. La replica empirica del 2019 resta bloccata dal materiale originale mancante. |
| Fonte, causalità, quote | [Controllo dei 16 ZIP](../../outputs/control_exp/laurent_benchmark/inputs/daily.csv), sensibilità della capacità, verifica indipendente su 21.514 header del 19–21 luglio. Riprodotti gli artefatti originali e verificati tutti i **120.776 minimi interi** di validation e test, quattro α per due versioni. [Ricevuta del replay originale](../../outputs/control_exp/laurent_benchmark/forecast/forecast_replay.json) |
| Fit, validation e pilot | Fit sui soli giorni precedenti, parent/hash disgiunti tra ruoli, controllo delle perdite sugli esiti ignoti. Pilot di otto origini per la coda e 32 per il confronto comune. [Fit verificato](../../outputs/control_exp/laurent_benchmark/inputs/calibrated_fit_verified.json) · [Ricevuta del pilot](../../outputs/control_exp/laurent_benchmark/evaluation/pilot.json) |
| Tutti gli episodi e confronti | 176.040 righe di validation e 1.182.690 di test. Per il test sono 13.141 origini × 18 configurazioni × 5 valutatori, oltre alle miscele ricavate dalle strategie di base. [Decisioni ed esiti per episodio](../../outputs/control_exp/laurent_benchmark/evaluation/test.parquet) |
| Riproducibilità numerica | Verificati 60 casi di matching, 960 stime con IC, 864 gruppi giorno/regime di test e somme in ETH. Scarto massimo **8,88 × 10⁻¹⁶** nel controllo indipendente dei conti di test. Riconciliate le tabelle del report con i CSV. [Verifica numerica](../../outputs/control_exp/laurent_benchmark/verification.json) · [Notebook eseguito](../../experiments/math_exp/control_exp/laurent_benchmark/benchmark_laurent.ipynb) · [Manifesto dei file](../../outputs/control_exp/laurent_benchmark/manifest.json) |

La suite mirata ha superato **57 test**, con esito positivo anche per Ruff e Vulture. Un ricalcolo economico isolato, su una directory nuova con proiezione dei soli 114.782 header del periodo autorizzato e le offerte congelate, ha riprodotto **47 artefatti**: pannelli combinati, matching, intervalli, limiti e i due grafici. La ricevuta distingue i file identici byte per byte dai registri in cui è escluso il solo tempo di esecuzione. L’assenza di log Utocat originali, la scarsità di rialzi osservati e la durata del replay delimitano le conclusioni scientifiche. [Ricevuta della ricostruzione isolata](../../outputs/control_exp/laurent_benchmark/qa/cold_economic_rebuild.json) · [Esito dei test](../../outputs/control_exp/laurent_benchmark/qa/pytest.log) · [Roadmap](roadmap_controllo_ottimo_mempool.md) · [Handoff](handoff_2026_12_09_timing_e_inclusione.md)
