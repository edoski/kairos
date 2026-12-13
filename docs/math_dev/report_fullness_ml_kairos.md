# Prevedere la fullness per scegliere quando inviare su Ethereum

**Risultati per Emanuele, Alessio e il prof. Montori · 10 dicembre 2026 · Orizzonte di cinque blocchi**

**Abbiamo superato KAIROS nella scelta del minimo sul periodo storico del paper. KAIROS conserva il vantaggio economico.** Nella verifica retrospettiva su **321.066 origini** la rete a 32 prototipi di fullness sceglie il blocco minimo nel **43,369%** dei casi contro **42,471%** di KAIROS. Sono **2.883 minimi esatti in più** e un vantaggio in **39 giorni su 45**. Il risparmio medio sull'invio immediato è **2,054%** contro **2,098%** di KAIROS. Il risultato è appaiato sulle identiche cinque base fee e usa il medesimo rolling.

La rete scelta nel **confronto economico principale** era la rete dei minimi con regola costo. Risparmia l’**1,484%**, con uno scarto da KAIROS di **−0,613 punti** [−0,660; −0,567]. Con la regola del minimo più probabile, la stessa rete risparmia **1,924%**. I 32 prototipi erano rimasti fuori dalla selezione economica. Il loro test di accuracy è un’analisi secondaria aperta dopo aver osservato il vantaggio in validation (**+1,004 punti**, positivo in **19 giorni su 21**) e i risultati delle altre politiche sul periodo storico. Pesi, input, regola e orizzonte sono rimasti quelli congelati in validation.

**Il condizionamento aiuta.** Sullo stesso test, la rete dei minimi riduce il CRPS a un blocco da **0,24048 a 0,22315** (−7,2%). Con la regola di costo il vantaggio economico sulla legge senza condizionamento è positivo in **45 giorni su 45** e in tutte e tre le fasce di fullness del parent. Si misura così il valore della storia recente anche quando il benchmark pubblicato rimane più conveniente.

[Notebook eseguito](../../experiments/math_exp/control_exp/paper_timing_ml.ipynb) · [Sintesi illustrata in PDF](report_fullness_ml_kairos.pdf) · [Esiti per origine](../../outputs/control_exp/paper_timing_ml/decisions_testing.parquet)


## Che cosa poteva sapere ciascun metodo

La decisione nasce alla chiusura del blocco $h$. Il prossimo prezzo $B_{h+1}$ è già determinato dalla base fee, dal gas usato e dal gas limit di $h$. Per scegliere tra $h+1$ e $h+5$ restano da prevedere le quattro fullness $X_{h+1},\ldots,X_{h+4}$, con $X=2g/L$ e target 1. Se $X_{h+1}<1$, per esempio, il prezzo del secondo blocco tende a scendere rispetto al primo. Conta anche quanto scende e che cosa accade nei tre passi seguenti.

Il corpus Ethereum del paper fornisce conteggio delle transazioni, tempi, gas e percentili P50/P90 delle priority fee dei blocchi già chiusi. I quattro candidati iniziali usano 70 variabili ricavate dai venti header fino a $h$. Vi entrano i livelli più recenti, i lag di fullness, transazioni e priority, le statistiche su 4, 12 e 20 blocchi, l'ora e il giorno della settimana. Il P50 storico può essere un segnale di domanda. Nei costi riportati qui si paga la sola base fee. L'ipotesi comune del confronto è l'esecuzione della transazione nel blocco selezionato. Nessun modello prevede la probabilità di inclusione di una particolare offerta.

| Ruolo | Parent Ethereum, estremi inclusi | Origini | Impiego |
|---|---:|---:|---|
| Training, 3 dicembre 2025 – 17 maggio 2026 | 23.936.094–25.118.158 | 1.182.065 disponibili | Per i quattro candidati principali si prende un'origine ogni tre, dalla prima, per un totale di 394.022. Stessa selezione per pesi e donatori. |
| Validation, 18 maggio – 7 giugno 2026 | 25.118.359–25.268.763 | 150.405 | Selezione a parità di giorni e di scadenze. |
| Test storico, 8 giugno – 22 luglio 2026 | 25.268.964–25.590.029 | 321.066 | Confronto retrospettivo col paper, 45 giorni UTC. L'ultimo giorno è parziale. |

Fra ruoli consecutivi ci sono 200 parent esclusi. Le etichette di training terminano prima della storia di validation. Tutte le origini di valutazione hanno cinque esiti reali, compreso il primo minimo in wei. La profonda sovrapposizione delle finestre impedisce di trattare 321.066 origini come altrettanti esperimenti indipendenti. L'intervallo principale ricampiona con reinserimento i giorni UTC, ricalcolando le differenze sulle stesse origini per entrambe le politiche. Le 5.000 repliche con seme 2026 misurano la variabilità temporale osservata, a pesi del modello fissati. La sensibilità per ora è disponibile a parte. Restano possibili dipendenze tra giorni e cambiamenti di regime.

## Come trasformiamo quattro fullness in una distribuzione dei prezzi

Ogni origine nel training dona una **traiettoria intera**. La riga contiene le quattro fullness realmente consecutive e i cinque prezzi $R_j=B_{h+j}/B_{h+1}$, calcolati dagli header. Questo conserva, per esempio, una sequenza in cui un blocco molto pieno è seguito da due blocchi scarichi. Quattro estrazioni marginali indipendenti perderebbero questa informazione.

Per i candidati iniziali si raggruppano le traiettorie in sedici classi $C$. Dalla storia osservata $H_h$ ogni modello stima i pesi $p_c(H_h)$. Dentro ciascuna classe si dà pari peso ai donatori. Per ogni insieme di traiettorie $A$, la legge prevista è

$$
  \widehat P(A\mid H_h) = \sum_c \widehat p_c(H_h)\, \widehat P_{\mathrm{train}}(A\mid C=c).
$$

**Nuova ipotesi matematica.** Una volta assegnata la classe, la distribuzione interna delle ampiezze e della dipendenza temporale si può trasferire dal training al nuovo parent. Un mercato cambiato anche all'interno di una classe può violare l'ipotesi. La versione unconditional usa le frequenze di training di tutte le classi e ricostruisce esattamente il campione empirico dei donatori.

| Candidato | Come stima i pesi | Che cosa definisce una classe |
|---|---|---|
| Foresta ExtraTrees | 48 alberi, profondità massima 14, almeno 128 esempi per foglia | Quattro indicatori di nuovo minimo della base fee |
| Boosting a istogrammi | 48 iterazioni multiclasse, fino a 15 foglie, almeno 100 esempi per foglia | Stessa definizione della foresta |
| Rete dei minimi | Rete a due strati nascosti di 64 e 32 unità, 12 epoche | Stessa definizione della foresta |
| Rete dei segni di fullness | Stessa rete, dati, budget e seme | Quattro indicatori $X_{h+j}<1$, uno per blocco |

Per le prime tre famiglie il bit $j$ vale 1 quando $B_{h+j+1}$ scende **strettamente** sotto tutti i prezzi precedenti della finestra. Se l'ultimo bit acceso è il numero $j$, il primo minimo del prefisso è all'offset $j+1$. Se tutti i bit sono zero, è al primo blocco. I prezzi futuri entrano solo nelle etichette del training e nello scoring. Le prime tre famiglie ricevono quindi supervisione orientata alla decisione. La rete dei segni impara i quattro indicatori dalla sola fullness. Il confronto fra le due reti isola questa scelta tenendo fisse le altre componenti. Entrambe apprendono anche quattro medie future con una perdita ausiliaria di peso 0,25. Per il confronto principale si valutano le medie e le distribuzioni della legge dei donatori, ossia quelle usate dalla politica.

**Trasporto in wei.** La simulazione trasferisce al nuovo parent i rapporti di prezzo dei donatori e li scala con la base del primo blocco, nota alla decisione. L'approssimazione trascura i piccoli effetti di arrotondamento intero e del diverso gas limit. Su 65.536 coppie indipendenti da qualsiasi etichetta di test, un ricalcolo EIP-1559 in interi al gas limit del parent di validation ha cambiato l'offset minimo in una coppia a cinque blocchi su 65.536. Lo scarto assoluto medio tra rapporti è 9,54×10⁻⁹ e il massimo 1,53×10⁻⁷. Questa verifica riguarda i percorsi singoli. I risultati economici finali usano sempre le base fee effettive in wei.

## Due decisioni, due criteri di successo

Per ogni orizzonte $K$, la regola **fee** sceglie l'offset con il minore $E[R_j\mid H_h]$. La regola **hit** sceglie quello con la maggiore probabilità di essere il primo minimo della finestra. Fee può scegliere un blocco che vince meno spesso se su quel blocco il risparmio medio è maggiore. A parità si sceglie l'offset più vicino.

In modalità *one-shot* si mantiene la scelta iniziale. Nel *rolling* entrambi i metodi seguono l'Algoritmo 1 del paper a scadenza fissa. Da $K=5$ a 3 si avanza il parent di un blocco solo se il modello sceglie l'ultima opportunità del prefisso. Si passa poi al modello dell'orizzonte inferiore. A $K=2$ si decide tra i due blocchi rimasti. Perciò ridurre il costo previsto in una scelta one-shot al singolo passaggio non garantisce il maggior risparmio dell'intera procedura rolling.

La selezione principale è il minimo **costo sopra l'oracolo** in validation fra i quattro candidati con regola fee rolling. È la media di $100(B_{scelto}/B_{min}-1)$ per origine. L'esito economico di interesse è il **risparmio sull'invio immediato**, media di $100(1-B_{scelto}/B_{h+1})$. Le due metriche pesano diversamente gli episodi. L'accuracy conta l'esattezza del blocco, il macro-F1 dà pari peso alle classi di offset. Per la fullness si riportano errore medio, MAE ed RMSE delle medie previste, e CRPS della distribuzione marginale a ciascun orizzonte. Il CRPS è approssimato integrando il Brier della funzione di ripartizione con 40 punti medi su [0,2]. Valori più piccoli indicano una previsione migliore. Gli asset KAIROS rilasciano decisioni di timing e non una distribuzione di fullness direttamente confrontabile.

## Quanto si risparmia e quante volte si coglie il minimo

Il **gap** misura il costo percentuale sopra l’oracolo. Un valore più basso è migliore. Accuracy, F1 e risparmio migliorano quando aumentano. Ogni riga confronta gli stessi parent con la stessa scadenza. La scelta sulla validation per la prova principale è la **rete dei minimi con regola costo**, per il gap rolling più basso fra le quattro regole costo. I pesi, il codice, la scelta e le metriche di validation sono stati registrati prima dei punteggi ML sul test.


| Metodo | Regola | Risparmio val. % | Gap val. % | Accuracy test % | F1 test % | Risparmio test % | Gap test % |
|---|---:|---:|---:|---:|---:|---:|---:|
| KAIROS originale | pubblicata | 2,053 | 3,285 | 42,471 | 41,994 | 2,098 | 3,594 |
| Donatori senza condizionamento | costo | 0,000 | 5,685 | 23,158 | 7,521 | 0,000 | 6,082 |
| Donatori senza condizionamento | minimo | -0,402 | 5,772 | 29,054 | 9,005 | -0,462 | 6,166 |
| Foresta ExtraTrees | costo | 1,098 | 4,387 | 30,849 | 28,950 | 1,076 | 4,783 |
| Foresta ExtraTrees | minimo | 1,557 | 3,770 | 41,587 | 40,966 | 1,487 | 4,202 |
| Boosting | costo | 1,410 | 4,043 | 33,574 | 32,015 | 1,437 | 4,389 |
| Boosting | minimo | 1,806 | 3,551 | 41,957 | 41,922 | 1,839 | 3,876 |
| Rete dei segni | costo | 1,114 | 4,387 | 29,756 | 25,766 | 1,198 | 4,675 |
| Rete dei segni | minimo | 1,875 | 3,482 | 41,635 | 41,379 | 1,904 | 3,817 |
| Rete dei minimi | costo | 1,483 | 3,964 | 33,876 | 31,740 | 1,484 | 4,341 |
| Rete dei minimi | minimo | 1,920 | 3,431 | 41,625 | 41,057 | 1,924 | 3,797 |


La rete dei minimi con regola costo guadagna **1,484 punti** rispetto ai donatori senza condizionamento, che scelgono sempre il primo blocco. Con regola minimo guadagna **2,386 punti** rispetto ai donatori senza condizionamento, che scelgono il quinto. Il guadagno della regola minimo rispetto al suo riferimento include quindi anche la perdita che si evita abbandonando la scelta sistematica della scadenza. Tutti gli scarti riportati nelle tabelle appaiate sono in punti percentuali.


| Regola rete | Riferimento | Δ accuracy [IC 95%] | Δ risparmio [IC 95%] | Δ gap [IC 95%] |
|---|---:|---:|---:|---:|
| fee | KAIROS originale | -8,596 [-9,071; -8,114] | -0,613 [-0,660; -0,567] | 0,746 [0,694; 0,801] |
| hit | KAIROS originale | -0,846 [-1,201; -0,517] | -0,174 [-0,230; -0,122] | 0,203 [0,146; 0,265] |
| fee | Donatori senza condizionamento | 10,717 [9,756; 11,589] | 1,484 [1,402; 1,559] | -1,741 [-1,819; -1,655] |
| hit | Donatori senza condizionamento | 12,572 [11,535; 13,588] | 2,386 [2,290; 2,478] | -2,370 [-2,474; -2,261] |


Rispetto alle prove autoregressive precedenti, il passaggio da Student-t a Beta aveva portato il risparmio conditional rolling con regola costo da **−0,428% a −0,046%**. La rete con la stessa regola arriva a **+1,484%**. Si tratta di un miglioramento dell’intera configurazione. Il metodo ML vede anche informazioni aggiuntive rispetto ai precedenti modelli a due variabili. La coppia rete dei minimi/rete dei segni, a ingressi identici, permette un confronto più preciso della scelta di supervisione.

![Risultati di timing sul test](../../outputs/control_exp/paper_timing_ml/ml_timing.png)

### Quando aiuta la storia del mercato

Le soglie dei terzili di fullness del parent sono **0,78153 e 1,13819**, stimate sul solo training campionato. I conteggi per fascia cambiano nel test. Nelle colonne economiche la metrica è il risparmio medio sull'invio immediato, con regola costo per i due metodi basati su traiettorie.


| Fullness parent | Origini | Rete fee % | Unconditional fee % | KAIROS % | Accuracy rete % | Accuracy KAIROS % |
|---|---:|---:|---:|---:|---:|---:|
| bassa | 96.879 | 0,845 | 0,000 | 1,441 | 38,296 | 44,074 |
| media | 117.931 | 2,130 | 0,000 | 2,899 | 32,711 | 43,336 |
| alta | 106.256 | 1,351 | 0,000 | 1,807 | 31,138 | 40,051 |


Il vantaggio della rete condizionata è maggiore nella fascia centrale. KAIROS conserva il vantaggio in tutte e tre le fasce. Nel test la rete con regola costo risparmia meno di KAIROS in **45 giorni su 45**. Con regola minimo supera KAIROS in **6 giorni su 45**, con una media complessiva inferiore. Questi conteggi e gli intervalli appaiati rispondono a domande diverse: il primo dà lo stesso peso ai giorni, le metriche aggregate danno lo stesso peso alle origini.

![Differenze giornaliere di risparmio](../../outputs/control_exp/paper_timing_ml/ml_giorni.png)

### Accuratezza della distribuzione di fullness


| Distribuzione | CRPS +1 | CRPS +2 | CRPS +3 | CRPS +4 | MAE +1 | Bias +1 |
|---|---:|---:|---:|---:|---:|---:|
| Donatori senza condizionamento | 0,24048 | 0,24050 | 0,24049 | 0,24048 | 0,33637 | 0,00217 |
| Foresta ExtraTrees | 0,23053 | 0,23972 | 0,24029 | 0,24054 | 0,32405 | 0,00170 |
| Boosting | 0,22506 | 0,23891 | 0,24004 | 0,24050 | 0,31617 | 0,00381 |
| Rete dei segni | 0,22628 | 0,23861 | 0,23970 | 0,23978 | 0,31621 | 0,00386 |
| Rete dei minimi | 0,22315 | 0,23829 | 0,23981 | 0,24029 | 0,31331 | 0,00326 |


Il beneficio del condizionamento è concentrato al primo passo. Per la rete dei minimi la riduzione del CRPS rispetto alla legge unconditional scende da circa **0,01733 a un blocco** a **0,00019 a quattro blocchi**. La rete dei segni conserva più segnale al quarto passo. A quattro blocchi il CRPS della foresta è leggermente più alto del riferimento unconditional. La persistenza della memoria predittiva dipende sia dall’orizzonte sia dalla famiglia.

Per una vera legge condizionata, informarsi su $H$ può solo ridurre il CRPS atteso: a ogni soglia $t$, la riduzione attesa del Brier rispetto alla probabilità marginale è $\mathrm{Var}(P(X\le t\mid H))$. Integrando su $t$ si ottiene il risultato per il CRPS. Qui stimiamo la legge sul passato. Il teorema non garantisce il guadagno su un altro periodo e riguarda la fullness, mentre il risparmio dipende dall’intera traiettoria e dalle decisioni successive.

![Qualità probabilistica per orizzonte](../../outputs/control_exp/paper_timing_ml/ml_fullness.png)

### Una sola decisione all’origine


| Metodo | Regola | Risparmio val. % | Gap val. % | Accuracy test % | F1 test % | Risparmio test % | Gap test % |
|---|---:|---:|---:|---:|---:|---:|---:|
| KAIROS originale | pubblicata | 0,997 | 4,415 | 35,436 | 20,424 | 1,067 | 4,695 |
| Donatori senza condizionamento | costo | 0,000 | 5,685 | 23,158 | 7,521 | 0,000 | 6,082 |
| Donatori senza condizionamento | minimo | -0,402 | 5,772 | 29,054 | 9,005 | -0,462 | 6,166 |
| Foresta ExtraTrees | costo | 0,677 | 4,817 | 27,149 | 23,706 | 0,660 | 5,203 |
| Foresta ExtraTrees | minimo | 0,555 | 4,842 | 33,144 | 16,854 | 0,487 | 5,264 |
| Boosting | costo | 0,876 | 4,580 | 30,399 | 25,128 | 0,928 | 4,890 |
| Boosting | minimo | 0,752 | 4,653 | 34,199 | 18,305 | 0,745 | 5,011 |
| Rete dei segni | costo | 0,893 | 4,606 | 29,107 | 23,043 | 0,977 | 4,889 |
| Rete dei segni | minimo | 0,819 | 4,593 | 34,293 | 18,030 | 0,825 | 4,941 |
| Rete dei minimi | costo | 0,967 | 4,489 | 31,119 | 25,336 | 1,052 | 4,770 |
| Rete dei minimi | minimo | 0,854 | 4,550 | 34,776 | 19,761 | 0,916 | 4,845 |


Rispetto a KAIROS one-shot la rete dei minimi con regola costo si avvicina al risparmio del benchmark (**1,052%** contro **1,067%**) e registra un macro-F1 più alto (**25,336%** contro **20,424%**). KAIROS sceglie però il minimo più spesso (**35,436%** contro **31,119%**). Il risultato primario riguarda le decisioni rolling. [Risultati one-shot e rolling](../../outputs/control_exp/paper_timing_ml/scores.csv)

## Due verifiche ulteriori sulle ampiezze

**1. Mantenere i quattro segni e cambiare solo i donatori.** A parità di rete dei segni e probabilità delle 16 classi, ogni parent sceglie i donatori nell’ottile corrispondente alla media prevista di $X_{h+1}$. Le sette soglie sono stimate sul training. Tutte le 128 celle ottile/classe contengono donatori. Questa variante cambia l’ipotesi matematica: a classe di segni fissata, le ampiezze possono dipendere anche dal livello previsto di fullness.

| Regola rolling | Gap validation % | Accuracy test % | Risparmio test % | Gap test % |
|---|---:|---:|---:|---:|
| Donatori per ottile, costo | 3,884 | 35,468 | 1,597 | 4,204 |
| Donatori per ottile, minimo | 3,472 | 41,781 | 1,911 | 3,812 |

La regola costo è passata al test perché in validation ha ridotto il gap rispetto alla migliore regola costo principale (3,884% contro 3,964%). Sul test, il risparmio sale dall’**1,198%** della rete dei segni con donatori globali all’**1,597%**. Il CRPS a un blocco scende da **0,22628 a 0,22282**. Rimane uno scarto economico di **−0,501 punti** rispetto a KAIROS, IC 95% giornaliero [−0,557; −0,448]. Il confronto fra donatori globali e locali isola il contributo della scelta dei donatori a parità di rete. [Regola di ammissione](../../outputs/control_exp/paper_timing_ml/local_validation_lock.json) · [Risultati](../../outputs/control_exp/paper_timing_ml/local_scores_testing.csv)

**2. Imparare 32 forme direttamente dalle fullness continue.** MiniBatchKMeans raggruppa i vettori di quattro fullness con la distanza euclidea, usando un’origine di training ogni tre. Una nuova rete di 96 e 64 unità impara i pesi di queste classi con tutte le **1.182.065** origini di training, 18 epoche e un termine ausiliario sulle quattro medie. Aggiunge alle 70 feature le coppie seno/coseno del timestamp su 60 e 300 secondi, entrambe disponibili al parent. L’ipotesi è che cammini vicini in termini di fullness abbiano una dinamica di prezzo simile e che la fase temporale possa contenere segnale. La scelta della forma usa la sola fullness. Il passaggio a questa configurazione cambia anche campione, capacità e calendario; i dati non isolano il contributo del singolo cambiamento.

| Rolling in validation | Accuratezza % | Macro-F1 % | Risparmio % | Gap % |
|---|---:|---:|---:|---:|
| KAIROS originale | 42,701 | 42,318 | 2,053 | 3,285 |
| 32 prototipi, costo | 37,518 | 36,732 | 1,743 | 3,666 |
| 32 prototipi, minimo | **43,705** | **43,245** | 2,022 | 3,312 |

**Perché più minimi indovinati possono costare di più.** Su 150.405 origini di validation, le due politiche fanno la stessa scelta 114.506 volte. In 11.249 casi solo i prototipi colgono il minimo. In 9.739 casi solo KAIROS coglie il minimo. Rimangono 14.911 casi in cui sbagliano entrambi e scelgono blocchi diversi. I contributi dei tre gruppi alla differenza di costo sopra l’oracolo sono rispettivamente **−0,43139**, **+0,40425** e **+0,05396** punti. Sommandoli si ottiene **+0,02682**: gli errori in comune ma con ampiezze diverse bastano a ribaltare il vantaggio nel conteggio dei minimi. Il delta di risparmio è **−0,03081 punti** [−0,06188; −0,00221]. Il delta di gap ha intervallo [−0,00352; +0,06047]. Il criterio di ammissione richiedeva un gap osservato strettamente inferiore a KAIROS e alla rete principale. La selezione economica dei prototipi si è chiusa in validation. La verifica successiva sulla loro accuracy è documentata qui sotto. [Punteggi](../../outputs/control_exp/paper_timing_ml/prototype_scores_validation.csv) · [Confronti appaiati](../../outputs/control_exp/paper_timing_ml/prototype_paired_validation.csv) · [Selezione archiviata](../../outputs/control_exp/paper_timing_ml/prototype_selection.json)

## Verifica retrospettiva della scelta del minimo sul test del paper

La domanda originale del team comprendeva anche il numero di volte in cui si individua il blocco giusto. Per rispondere sugli stessi giorni del paper abbiamo registrato, prima della relativa inferenza, un controllo secondario distinto. Sono state caricate la rete a 32 prototipi già addestrata e la sua regola **hit rolling**, identica a quella della validation. Lo stesso test storico era già stato consultato nelle altre prove. Questa scelta successiva limita la portata degli intervalli, che descrivono la variabilità temporale per le politiche fissate e non correggono la selezione fra varianti.

| Test storico, 321.066 origini | Prototipi hit | KAIROS | Differenza in punti [IC 95% giornaliero] |
|---|---:|---:|---:|
| Primo minimo individuato | **43,369%** | 42,471% | **+0,898** [+0,631; +1,154] |
| Macro-F1 sui cinque offset | **42,931%** | 41,994% | +0,938 [+0,692; +1,177] |
| Risparmio medio rispetto all’invio immediato | 2,054% | **2,098%** | **−0,043** [−0,085; −0,004] |
| Costo sopra il minimo | 3,642% | **3,594%** | +0,048 [+0,005; +0,094] |

I prototipi superano KAIROS nell’accuracy in **39 giorni su 45** e nel risparmio in **20 giorni su 45**. Nel 75,22% delle origini i due metodi scelgono esattamente lo stesso blocco. Le restanti origini spiegano la coesistenza di più previsioni corrette e maggior costo medio.

| Esito sulla stessa origine | Origini | Contributo al Δ risparmio medio, punti |
|---|---:|---:|
| Entrambi scelgono lo stesso blocco | 241.510 | 0,0000 |
| Solo i prototipi colgono il minimo | 24.055 | +0,4469 |
| Solo KAIROS coglie il minimo | 21.172 | −0,4149 |
| Entrambi mancano il minimo e scelgono blocchi diversi | 34.329 | −0,0754 |
| **Totale** | **321.066** | **−0,0434** |

Si guadagnano **2.883 minimi** per differenza tra 24.055 e 21.172. I gruppi in cui solo uno coglie il minimo rendono insieme circa **+0,0320 punti** di risparmio ai prototipi. Nei 34.329 casi in cui sbagliano entrambi e pagano prezzi diversi, la perdita di **0,0754 punti** supera quel guadagno. Il contributo di ogni gruppo è la somma delle differenze di risparmio delle sue origini divisa per tutte le 321.066 origini. Perciò le righe si possono sommare.

**Dove si guadagna l’accuracy.** Raggruppando per posizione del vero minimo, le differenze nei successi dei prototipi rispetto a KAIROS sono **+129, −219, −533, −1.182, +4.688** agli offset da 1 a 5. Quando il minimo è al quinto blocco, i prototipi lo trovano **46.349 volte su 93.281**, contro **41.661** per KAIROS. Scelgono però il quinto blocco più spesso, nel 35,70% delle origini contro il 30,17%. Fra le volte in cui scelgono il quinto, la quota di scelte esatte è 40,44% per i prototipi e 43,01% per KAIROS. È una spiegazione osservabile del comportamento e un punto preciso da verificare su un nuovo periodo.

![Differenze giornaliere dei prototipi rispetto a KAIROS](../../outputs/control_exp/paper_timing_ml/ml_prototipi_accuracy.png)

[Intento e impronte prima dell’inferenza](../../outputs/control_exp/paper_timing_ml/accuracy_audit_manifest.json) · [Decisioni per origine](../../outputs/control_exp/paper_timing_ml/accuracy_audit_decisions.parquet) · [Intervalli appaiati](../../outputs/control_exp/paper_timing_ml/accuracy_audit_paired.csv) · [Contributi dei quattro gruppi](../../outputs/control_exp/paper_timing_ml/accuracy_audit_decomposition.csv).

## Decisione per il progetto

Per la **sola scelta economica del momento di invio**, il riferimento rimane KAIROS rolling. Per lo studio della dinamica di mercato si può conservare la legge dei donatori condizionata: ha supporto fisico, genera percorsi congiunti ispezionabili e porta un vantaggio ripetuto rispetto alla legge unconditional. Per **individuare il minimo**, il candidato da congelare su un nuovo periodo indipendente è la rete a prototipi: ha un vantaggio in validation e nel replay retrospettivo del test. Un’altra domanda precisa è come ridurre la perdita nei casi in cui entrambe le politiche sbagliano il minimo.

Questo è un replay storico del paper già esaminato nelle prove Student-t e Beta. Le reti nuove hanno appreso solo dal training ufficiale e la scelta principale è stata congelata in validation. L’evidenza di generalizzazione è limitata a Ethereum e al periodo osservato. Le finestre finali mempool del 23–31 luglio e 1–14 agosto sono riservate. Restano distinti il rischio di inclusione, la priority e il controllo ottimo.

## Riproduzione

Dalla radice del progetto, con i dati Zenodo locali, i quattro pesi distribuiti e l’ambiente Python 3.11 del progetto:

```bash
export PYTHONPATH=.:src
export KAIROS_SKLEARN_PYTHON=/opt/anaconda3/envs/Finance/bin/python
.venv/bin/python -m experiments.math_exp.control_exp.paper_timing_ml --stage train
.venv/bin/python -m experiments.math_exp.control_exp.paper_timing_ml --stage validate
.venv/bin/python -m experiments.math_exp.control_exp.paper_ml_local_donors validation
.venv/bin/python -m experiments.math_exp.control_exp.paper_ml_prototypes --stage train-validation
.venv/bin/python -m experiments.math_exp.control_exp.paper_timing_ml --stage test
.venv/bin/python -m experiments.math_exp.control_exp.paper_ml_local_donors testing
.venv/bin/python -m experiments.math_exp.control_exp.paper_ml_prototype_accuracy
```

Per riprodurre subito tabelle e figure basta rieseguire il notebook con gli output consegnati. Per una ristima integrale usare una copia della cartella di lavoro con il corpus e gli asset originali e una directory di risultati ML inizialmente vuota: i manifest conservano le impronte del singolo fit e l’audit verifica quella precisa versione dei pesi. Le impronte verificano il corpus, gli asset KAIROS, i pesi e la selezione. Il training degli alberi usa scikit-learn 1.7.1, le reti PyTorch 2.7.1. La cartella dei risultati conserva anche azioni per origine, semi, versioni e bootstrap per giorno e per ora. [Script principale](../../experiments/math_exp/control_exp/paper_timing_ml.py) · [Protocollo principale](../../outputs/control_exp/paper_timing_ml/protocol.json) · [Selezione](../../outputs/control_exp/paper_timing_ml/selection.json) · [Paper locale, sezioni IV–V e Algoritmo 1](../../../Zonia/ICDCS_2026.pdf) · [Roadmap](roadmap_controllo_ottimo_mempool.md) · [Handoff e prompt](handoff_2026_12_09_timing_e_inclusione.md)

**Verifiche eseguite.** La suite del progetto ha superato 251 test. I due test degli alberi saltati nell’ambiente principale sono stati eseguiti con esito positivo nell’ambiente scikit-learn 1.7.1. La verifica indipendente ha ricalcolato dalle cinque base fee e dalle azioni le 26 righe del confronto primario e dell’estensione con donatori locali, oltre alle 990 righe giornaliere dei metodi principali. La parità col precedente replay di KAIROS è entro 10⁻¹¹ sulle metriche aggregate. Il notebook si esegue dalla radice o dalla sua cartella.
