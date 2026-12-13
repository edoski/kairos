# Quanto vale poter decidere di nuovo?

**KAIROS · Ethereum · Ricerca sul timing · 10 dicembre 2026**

Su **321.066 origini** del test storico, cambiare soltanto la policy riduce il costo medio della transazione sotto la legge a prototipi condizionati. Bellman costa **113.017 wei/gas in meno** della cascata costruita sulla stessa previsione, con IC 95% da **44.355 a 184.742 wei/gas risparmiati**. Rispetto a **KAIROS originale**, Bellman costa **607.860 wei/gas in più**, con IC da 490.991 a 735.186. Gli intervalli ricampionano giorni UTC e mantengono le politiche appaiate per origine.

| Stesse cinque opportunità | Costo medio (Mwei/gas) | Risparmio medio¹ | Primo minimo |
|:---|---:|---:|---:|
| Invio immediato | 180,143 | 0,000% | 23,158% |
| Prototipi · scelta one-shot | 177,238 | 1,233% | 33,159% |
| Prototipi · cascata a legge fissa | 176,552 | 1,680% | 37,181% |
| **Prototipi · Bellman a legge fissa** | **176,439** | **1,766%** | **41,902%** |
| Prototipi · cascata fee con rete riemessa | 176,320 | 1,793% | 37,173% |
| **KAIROS · rolling pubblicato** | **175,831** | **2,098%** | **42,471%** |
| Oracolo ex post | 170,283 | 5,465% | 100,000% |

¹ Media dei risparmi percentuali rispetto all'invio immediato di ciascuna origine. Un Mwei è un milione di wei. Il costo in wei/gas è la metrica primaria coerente con la funzione obiettivo. L'accuracy misura la scelta del primo minimo fra cinque prezzi. In questo esperimento ogni sottomissione è inclusa con probabilità uno.

**Quanto possiamo attribuire alla policy.** Sullo stesso prior condizionale e gli stessi prefissi osservabili, Bellman guadagna **0,08665 punti percentuali** di risparmio sulla cascata, IC 95% **[0,03048; 0,15349]**. Sulla validation il guadagno era **0,10535 punti**. Il confronto con KAIROS comprende anche differenze di previsione e di aggiornamento dell'informazione. Il divario economico sul test storico è **−0,33141 punti**, IC **[−0,38001; −0,27764]**. Con le due leggi autoregressive i risultati dipendono soprattutto dalla direzione in cui il modello fa evolvere il prezzo.

**Come leggere il replay.** Fit sul training del paper, scelta del candidato esclusivamente in validation, confronto storico su dati già esaminati. Il test indipendente è fissato al **1° gennaio–14 febbraio 2027 UTC**. L'esperimento lascia sospeso il controllo della priority fee della fase 7.6.7.

---

## Quale decisione stiamo confrontando?

Alla chiusura del parent $h$ la prima opportunità costa $B_{h+1}$, calcolabile esattamente da base fee, gas usato e gas limit di $h$. Le quattro fullness ancora sconosciute dei blocchi da $h+1$ a $h+4$ determinano i quattro prezzi successivi. La deadline assoluta è $h+5$. Il primo offset pubblico vale 1. Il classificatore nativo codifica le stesse cinque azioni da 0 a 4.

**Derivazione.** Nella §2 di Alessio fissiamo la priority fee a zero e l'indicatore d'inclusione a uno alla prima sottomissione. Il termine di continuazione nel regime attivo è moltiplicato per zero. Rimane il valore di entrata $U_n(s,0)=E[B_{n+1}|s]=B_{\mathrm{next}}(s)$. La §3 confronta questo costo con quello di rimanere inattivi. Se sono già trascorsi $j$ blocchi, restano $k=5-j$ opportunità. Poiché all'ultima si deve inviare,

$$
V_1(s)=B_{\mathrm{next}}(s),\qquad V_k(s)=\min\left\{B_{\mathrm{next}}(s),\ E[V_{k-1}(S')\mid s]\right\},\quad k=2,\ldots,5.
$$

La parità di costo dà l'invio immediato. La penalità terminale $M$ della specifica generale è irraggiungibile. Queste ipotesi specializzano il problema inattivo. Il documento originale e le regole del regime pendente mantengono la loro formulazione.

| Policy | Come usa le opportunità |
|:---|:---|
| One-shot fee | Al parent iniziale sceglie il primo $j$ che minimizza $E[B_{h+j}\mid s]$ e si impegna su quella data. La variante storica *hit* sceglie invece il primo $j$ con massima probabilità di essere il primo minimo. |
| Rolling, algoritmo 1 | Esegue le teste 5, 4, 3, 2 in ordine. Un voto per l'ultimo blocco avanza il parent di uno. Ogni altro voto lascia il parent fermo. In entrambi i casi si passa alla testa più corta. Dopo la testa 2 si invia sul prossimo blocco. |
| Bellman | Invia se il prezzo già certo è minore o uguale al costo atteso di conservare la facoltà di scegliere. Se aspetta, osserva un nuovo blocco e conserva tutte le opportunità fino alla deadline. |
| Oracolo | A fini di scoring conosce tutti e cinque i prezzi reali e prende il primo minimo in wei. La sua informazione eccede quella disponibile a ogni policy. |

**Esempio dal replay.** Al parent **25.269.049** le quattro teste KAIROS rendono, sui parent visitati, **1, 4, 3, 2**. La prima lascia il parent fermo, le altre tre fanno attendere un blocco ciascuna. One-shot paga 145.204.545 wei/gas al primo blocco, rolling ne paga 150.759.029 al quarto. Il primo voto 1 non chiude la cascata. Sulle 321.066 origini il rolling cambia la decisione one-shot di KAIROS 146.821 volte.

Nella notazione in costo, con $R_1=B_{\rm next}$, il costo atteso della cascata passa a $R_{k-1}(s)$ se la testa accorcia l'orizzonte sullo stesso parent, oppure a $E[R_{k-1}(S')\mid s]$ se avanza. Questo permette di valutarla nella stessa legge di Bellman. I quattro classificatori KAIROS non identificano la distribuzione degli stati futuri necessaria per calcolare un Bellman nativo. Per essi riportiamo i costi realizzati. [Audit con riferimenti al codice e al paper](audit_policy_timing_bellman.md).

---

## Come trasformiamo le previsioni in un costo di attesa?

**Student-t e Beta.** Riprendiamo i fit conditional e unconditional del training ufficiale. Lo stato usa la base fee del parent e la quota $u=g/L$; nelle tabelle la fullness è $X=2u$, con target 1. Per ogni stato, la legge stimata indica la probabilità che la prossima quota cada in ciascuna cella, comprese le masse ai bordi. Nella transizione si aggiorna prima la base fee determinata dal parent, poi si integra sul gas del nuovo blocco. In questo modo è possibile valutare la decisione che sarà disponibile al passo seguente senza osservare il suo esito reale.

Le superfici di valore sono normalizzate per il prezzo immediato e interpolate in log-prezzo e fullness. L'intervallo di prezzo e il margine per i quattro passi derivano dal training. Il solver primario ha risoluzione 128 e gas limit rappresentativo di 60 milioni nei nodi interni. Al parent reale il primo prezzo usa la ricorrenza intera e il limite effettivo. Il valore della cascata, il costo a data fissa e il Bellman usano la stessa quadratura. L'archivio Sobol a 512 traiettorie costituisce un controllo separato. [Solver e albero numerico](../../experiments/math_exp/control_exp/stopping_kernels.py).

**Prototipi.** Manteniamo i 32 cluster congelati e le loro traiettorie di training. Al parent iniziale la rete assegna i pesi dai 20 blocchi chiusi e dalle feature di calendario. Dopo un'attesa, le tre policy del confronto controllato osservano la fascia di fullness del blocco appena chiuso e conoscono la base fee immediata. Le quattro fasce primarie su $[0,2]$ hanno ampiezza 0,5. L'identità del donatore, la classe futura e il suffisso dei percorsi rimangono latenti. One-shot usa le stesse medie iniziali dell'archivio. La variante unconditional parte dai pesi fissi di training e impara dal prefisso osservato quando aspetta.

Per un prefisso $n$ di profondità $d$ poniamo $r(n)=E[B_{h+d+1}/B_{h+1}\mid n]$. Sotto i pesi iniziali, il nodo figlio $c$ ha probabilità $P(c\mid n)$ e moltiplicatore di prezzo $r(c)/r(n)$. Il prezzo già noto al parent è l'unità di scala per stop e continuazione. Si integra sui figli prima di scegliere. La ricorsione è esatta per questo albero proiettato. Il prezzo esatto scala i costi senza rivelare ulteriori informazioni sul suffisso all’interno della fascia. Quattro fasce approssimano l'informazione continua dei donatori. Il replay economico usa sempre il prezzo on-chain intero del blocco raggiunto. [Albero dei prefissi e replay](../../experiments/math_exp/control_exp/stopping_ml.py).

La rete originaria può riemettere un prior utilizzando anche nuovi tempi, conteggi e tip. Le traiettorie archiviate generano fullness e prezzi, ma non un intero header sufficiente per riemettere la rete dentro un'aspettativa. La riga “rete riemessa” misura il rolling storico con questa informazione aggiuntiva. Non le attribuiamo un costo atteso sotto l'albero fisso. L'obiettivo storico *hit* dei prototipi riemessi raggiunge **43,369%** di minimi e **2,054%** di risparmio. La domanda economica qui si riferisce alla regola *fee*.

**Origini.** Training dal 3 dicembre 2025 al 17 maggio 2026, 1.182.065 origini; validation dal 18 maggio al 7 giugno, 150.405; test storico dall'8 giugno al 22 luglio, 321.066. Gli intervalli hanno 200 parent di separazione tra ruoli. Ogni origine ha cinque esiti contigui, con target dentro la finestra verificata del replay. La validation comprende 21 date UTC e il test 45, con l'ultimo giorno parziale.

![Variazione prevista e osservata della base fee sui cinque offset nel campione di validation.](../../outputs/control_exp/paper_stopping/stopping_propagazione.png)

---

## Costi, offset e distribuzione dei risultati

Ciascuna riga segue le stesse 321.066 origini retrospettive. Le tre colonne del risparmio sono percentuali rispetto al primo blocco di ogni origine. Il regret assoluto è il costo pagato meno il prezzo dell'oracolo sulla stessa finestra. Per ogni legge il rapporto tra il costo atteso e quello realizzato dipende dalla calibrazione delle transizioni.

| Legge | One-shot | Rolling | Bellman | Regret Bellman (Mwei/gas) |
|:---|---:|---:|---:|---:|
| Student-t cond. | -0,459% | -0,428% | -0,428% | 9,743 |
| Student-t uncond. | -0,462% | -0,462% | -0,462% | 9,859 |
| Beta cond. | -0,046% | -0,046% | -0,096% | 10,094 |
| Beta uncond. | 0,000% | 0,000% | 0,000% | 9,859 |
| Prototipi cond. | 1,233% | 1,680% | 1,766% | 6,156 |
| Prototipi uncond. | 0,000% | 0,000% | 0,688% | 8,307 |
| Student-t con intercetta corretta | -0,035% | -0,034% | -0,016% | 10,120 |

### Costi previsti e realizzati del candidato selezionato

| Policy prototipi cond. | Atteso (Mwei/gas) | Realizzato (Mwei/gas) | Sovracosto medio su oracolo |
|:---|---:|---:|---:|
| One-shot | 178,034 | 177,238 | 4,554% |
| Cascata | 177,127 | 176,552 | 4,085% |
| Bellman | 176,709 | 176,439 | 3,919% |

L'aspettativa si calcola al parent iniziale per l'intera strategia, integrando anche le future decisioni. Per tutte le origini controllate, a precisione numerica, il Bellman costa al modello al massimo quanto ciascuna alternativa con la medesima informazione. Il miglioramento realizzato dipende da quanto quella legge descrive il mercato.

### Dove si fermano i modelli

| Frequenze % | 1 | 2 | 3 | 4 | 5 |
|:---|---:|---:|---:|---:|---:|
| Student-t · Bellman | 0,04 | 0,05 | 0,06 | 0,54 | 99,31 |
| Beta · Bellman | 81,93 | 14,63 | 2,61 | 0,59 | 0,25 |
| Prototipi · one-shot | 33,82 | 9,19 | 7,44 | 11,11 | 38,44 |
| Prototipi · cascata | 33,82 | 16,37 | 12,48 | 14,24 | 23,09 |
| Prototipi · Bellman | 21,75 | 9,82 | 9,42 | 15,47 | 43,54 |
| KAIROS · rolling | 22,81 | 16,47 | 15,19 | 15,36 | 30,17 |

La massa ai blocchi intermedi è una conseguenza della regola e delle transizioni. Per la Student-t condizionata, alla radice il costo di aspettare è in media **2,758% sotto** il prezzo immediato. Solo 125 origini inviano subito e 318.849 arrivano all'invio obbligatorio. Per la Beta condizionata, aspettare costa in media **0,864% in più** e 263.046 inviano subito. Fra gli stati Beta, il decimo percentile del costo relativo di attesa alla radice è −0,537% e il novantesimo è +2,053%. Il segno cambia, quindi il modello trova anche occasioni in cui aspettare. [Decisioni raggiunte per orizzonte](../../outputs/control_exp/paper_stopping/waiting_testing.csv).

---

## Il risultato dipende dal periodo o dal prezzo?

| Fullness parent | Origini | Prototipi · cascata | Prototipi · Bellman | KAIROS rolling |
|:---|---:|---:|---:|---:|
| Bassa | 96.879 | 1,097% | 1,250% | 1,441% |
| Media | 117.931 | 2,433% | 2,581% | 2,899% |
| Alta | 106.256 | 1,375% | 1,333% | 1,807% |

Le tre fasce di fullness del parent, disponibili alla decisione, usano i terzili di training **0,782 e 1,138** su scala 0–2. La tabella riporta il risparmio medio sull’immediato per fascia. Nel test storico, rispetto alla cascata della stessa legge, Bellman riduce il costo medio in wei in **33 giorni su 45** e aumenta il risparmio percentuale in **29 su 45**. Contro KAIROS prevale in **2 giorni su 45** su entrambe le misure.

Gli intervalli al 95% usano 5.000 ricampionamenti di giorni UTC, seme 2026, con pesi per numero di origini. Conservano insieme le policy e le finestre sovrapposte dello stesso giorno. La sensibilità con blocchi circolari di tre giorni dà, per Bellman meno cascata a legge fissa, **[−181.297; −50.745] wei/gas** e **[+0,0192; +0,1618] punti**. Rispetto a KAIROS dà **[+473.141; +767.436] wei/gas**. I risultati riguardano il periodo osservato, a pesi del modello fissati.

Separando per prezzo immediato già noto, il quartile superiore di training comincia a **189,17 Mwei/gas**. I parent storici in questa fascia spiegano **315.093** dei **607.860 wei/gas** del divario medio fra Bellman e KAIROS (51,8%). La fascia appena inferiore contribuisce per 243.887 wei/gas e per −0,1932 punti di risparmio. Nel quartile più economico Bellman guadagna invece 97.059 wei/gas per origine della fascia. [Scomposizione per livello di prezzo](../../outputs/control_exp/paper_stopping/price_contributions_testing.csv).

La media della fee in wei dà maggior peso economico alle decisioni nei blocchi costosi. La media del risparmio relativo assegna lo stesso peso percentuale a ciascuna origine. La differenza fra i denominatori spiega perché un ordinamento possa cambiare. Tutti i dettagli per origine, giorno e regime sono nel [notebook eseguito](../../experiments/math_exp/control_exp/paper_timing_stopping.ipynb) e nella [tabella dei confronti appaiati](../../outputs/control_exp/paper_stopping/paired_testing.csv).

![Differenze giornaliere fra Bellman e i due rolling nel replay storico.](../../outputs/control_exp/paper_stopping/stopping_daily.png)

---

## Perché gli autoregressivi scelgono quasi sempre un estremo?

Abbiamo variato una componente alla volta. Le diagnostiche seguenti usano il solo sviluppo. Il confronto a 512 traiettorie Sobol usa un parent ogni 37 della validation, **4.065 origini**. Sul campione, la variazione reale media fra primo e quinto prezzo è **+0,435%**.

| Controllo | Evidenza di validation | Interpretazione |
|:---|:---|:---|
| Transizione Student-t | A un passo prevede fullness 0,948 contro 1,017 osservata. A cinque prezzi prevede −2,458%. I costi medi per offset scendono strettamente nel 98,82% delle origini. | Quattro applicazioni della ricorrenza accumulano la pressione al ribasso. |
| Transizione Beta | Prevede 1,083 a un passo e +3,462% sul quinto prezzo. I costi salgono strettamente nell'85,17% dei casi. | La direzione del bias è opposta. Restano meno occasioni in cui il modello attribuisce valore all'attesa. |
| Sola intercetta Student-t | La correzione già stimata sul training porta la previsione sul quinto prezzo a +1,240%. Ora il 90,06% delle scelte one-shot è sul primo blocco. | La calibrazione della media sposta fortemente il punto di arresto; resta un errore multi-step. |
| Dipendenza dei passi | Preservando ogni marginale e fattorizzando il prodotto dei moltiplicatori, il quinto prezzo previsto cambia di 0,063 e 0,221 punti in valore assoluto. Cambia lo 0,049% e lo 0% delle scelte one-shot rispettivamente. | Nel campione AR il drift medio spiega gran parte della concentrazione. Questo controllo riguarda one-shot e queste due leggi. |
| Stato e history | Con medie empiriche per cella, affinare le celle del parent da 4×4 a 8×8 riduce l'RMSE fullness da 0,39683 a 0,39276. Un solo lag aggiuntivo porta a 0,39216. Il risparmio one-shot passa da 0,470% a 0,499% e a 0,550% sull'intera validation. | Un migliore stato può aiutare la previsione. Queste sonde adottano una scelta a data fissa; un guadagno Bellman rimane da misurare. |
| Dispersione dei prezzi | Per la Student-t condizionato one-shot, il quartile di spread oltre il 13,70%, soglia fissata sul training, perde il 7,71% contro l'immediato nelle 772 origini corrispondenti. | Le grandi escursioni penalizzano gli errori di direzione. Lo spread futuro è usato solo per spiegare gli esiti. |

**Distribuzione incondizionata.** Con innovazioni i.i.d. un moltiplicatore con media persistentemente sotto o sopra 1 rende naturale attendere fino alla fine o inviare subito. Nel campione Student-t e Beta unconditional adottano rispettivamente queste due soluzioni con tutte e tre le policy. La biblioteca incondizionata dei prototipi conserva dipendenza temporale fra le fullness dello stesso donatore; dopo un'attesa, il prefisso osservato cambia le probabilità di continuazione. Questo spiega come il Bellman possa risparmiare lo 0,688% anche con un prior iniziale fisso.

---

## Verifiche, riproducibilità e prossimo incremento

**Benchmark originale.** Le quattro teste KAIROS sono state rieseguite dai pesi pubblicati. Sono state confrontate **1.885.896 azioni** e ricalcolate le sette metriche di 115 righe archiviate, con scarto massimo zero in questo ambiente. Gli offset grezzi coincidono con l'archivio per entrambi i ruoli, inclusi i parent aggiuntivi usati dalla cascata. La formula intera per il prezzo successivo coincide con gli header effettivi su tutti i parent raggiungibili. Il replay restituisce **2,097883%** di risparmio, **+1,031143 punti** rispetto al one-shot e **−1,101312 punti** di costo relativo sopra l'oracolo. Tutti riproducono il paper alla precisione pubblicata. Per le leggi sperimentali abbiamo ricostruito la cascata dalle azioni salvate e ricalcolato i benchmark; per i prototipi abbiamo inoltre verificato la decodifica dei pesi congelati. I risultati nuovi sono scritti in una cartella separata.

**Causalità e scadenza.** I test comprendono prezzi identici con invio immediato, quattro attese con invio a $h+5$, alterazione del suffisso dopo uno stop e una biforcazione osservabile verificabile a mano. Nel test sui prototipi, l'enumerazione dei donatori verifica che il costo medio delle policy simulate coincida con l'induzione. Il notebook espone un caso manuale dove impegnarsi subito sulla data migliore costa 100, mantenere la facoltà di scelta costa 98 e conoscere il futuro costa 95.

**Precisione AR.** Su tutta la validation passare dalla risoluzione 128 a 256 cambia l'offset Bellman nello 0,0060% dei casi Student-t conditional e nello 0,0040% dei casi Beta conditional. Un secondo calcolo ad albero mantiene il gas limit reale e usa 12 e 24 nodi di integrazione. Tutte le 75 decisioni controllate a 24 nodi concordano con la griglia. Il massimo scarto sul costo di attesa è lo 0,0039% del prezzo immediato. La verifica su un campione finito non fornisce un limite uniforme.

**Granularità ML.** Sull'intera validation, passare da 4 a 8 fasce, lasciando fissi pesi e donatori, cambia il 19,52% degli arresti condizionali. Il one-shot resta identico, la cascata passa da 1,606% a 1,625% di risparmio e Bellman da 1,711% a 1,796%. Il miglioramento economico del Bellman è **202.361 wei/gas**, IC 95% **[111.735; 324.292]**. Tra 8 e 16 fasce cambia ancora l'11,35% delle decisioni condizionali nel sottocampione di 1.551 origini. È una sensibilità alla quantità d'informazione rivelata dal prefisso. Il valore numerico viene integrato esattamente in ogni singolo albero. **Il prossimo incremento proposto è verificare la granularità dei prefissi su segmenti di sviluppo cronologici e la copertura dei nodi rari**, mantenendo fissi rete, training, donatori e criterio. Le otto fasce restano un risultato di sviluppo.

**Conferma futura.** Il criterio di scelta e la finestra indipendente sono stati scritti prima dei nuovi risultati. Il minor costo medio realizzato in validation ha selezionato i prototipi condizionati a quattro fasce. Le nuove azioni sul test storico erano già state generate quando è stato salvato il file con le impronte; il selettore legge esclusivamente la validation. Per i parent dal **1° gennaio al 14 febbraio 2027 UTC**, verificare copertura e canonicalità, applicare i pesi e le regole congelati e confrontare Bellman con la sua cascata e con KAIROS. Per dichiarare un vantaggio su entrambe, entrambi gli estremi superiori degli IC del delta di costo devono essere negativi. I periodi finali mempool 23–31 luglio e 1–14 agosto 2026 restano riservati. [Protocollo](audit_policy_timing_bellman.md) · [Candidato e impronte](../../outputs/control_exp/paper_stopping/validation_lock.json).

**Per riprodurre.** Il notebook contiene i comandi completi per ricalcolare i benchmark, le griglie, l'albero dei donatori, le verifiche di convergenza e le tabelle appaiate a partire dalla copia locale e dagli asset congelati. Il [passaggio di consegne](handoff_2026_12_09_timing_e_inclusione.md) indica l'ordine di esecuzione e i risultati da ottenere.
