# Quanto errore predittivo possiamo ancora togliere?

**Sullo storico abbiamo ridotto l’errore quadratico medio della fullness dello 0,214% rispetto al Bellman 64×4.** Il costo medio è sceso di 29.317 wei/gas sullo stesso riferimento e di 14.078 rispetto a KAIROS rolling. Entrambi gli intervalli economici includono zero. Il segnale predittivo più utile arriva dai profili di attività dei blocchi già chiusi.

## Due cambiamenti separati

La rete originale (MLP) assegna pesi a 64 famiglie di traiettorie. Il kernel raggruppa due previsioni, la prossima fullness e la media delle tre successive. Il primo modello congelato usa 32×4 stati per quartile di prezzo, quello raffinato ne usa 64×4. Entrambi usano gli stessi 64 prototipi. Il riferimento principale è il raffinato.

Abbiamo riutilizzato una sola rete convoluzionale temporale (TCN), mantenendo fissi prototipi, kernel 64×4 e Bellman. Prima riceve le stesse 74 feature dell’MLP. Poi aggiungiamo i profili completi dei conteggi di transazioni e delle tip P50 e P90 sui 20 blocchi chiusi. Prima di questa aggiunta erano disponibili solo alcuni ritardi e riepiloghi di queste serie.

| Variazione sullo storico | Δ MSE (10⁻⁴) | IC 95% (10⁻⁴) | Δ costo in wei/gas |
|---|---:|---:|---:|
| TCN meno MLP 64×4 | −0,41 | [−1,48 a +0,70] | +34.995 |
| TCN con attività meno TCN | −3,32 | [−5,14 a −1,65] | −64.312 |
| TCN con attività meno MLP 64×4 | −3,74 | [−4,95 a −2,64] | −29.317 |

![Errore per orizzonte](../../outputs/control_exp/predictive_error/errore.png)

**Il guadagno si concentra nei primi due passi.** L’MSE medio sui quattro passi passa da 0,174982 a 0,174608. La persistenza, che ripete la fullness del parent, vale 0,373450. Al quarto passo l’RMSE passa appena da 0,426334 a 0,426268. Lo 0,4165 discusso in precedenza riguardava 1.551 origini di validazione e l’albero a 32 prototipi con 8 fasce.

## Cosa è stato riprodotto

Dopo il parent h, la base fee di h+1 è già nota. Le quattro fullness future determinano i prezzi da h+2 a h+5. Si invia in parità e comunque alla quinta opportunità, con inclusione certa e priority fee zero.

Sulle 150.405 origini di validazione e sulle 321.066 storiche, gli offset dei due Bellman e delle quattro teste KAIROS in cascata coincidono con gli archivi. Anche i prezzi, i valori iniziali e le metriche predittive pubblicate verificate coincidono alla precisione numerica. Qui usiamo la CRPS esatta della legge discreta. La vecchia quadratura a 40 punti è stata ricalcolata separatamente.

---

# Quanto del residuo dipende dal mercato?

**La quota di errore dovuta al rumore resta non identificabile con questi dati.** La stima cambia con il periodo e in alcuni passi supera perfino l’errore osservato della propria previsione media. Il miglioramento fuori campione misura quanto abbiamo recuperato finora. Il margine ancora recuperabile rimane ignoto.

## Previsioni marginali e dipendenza temporale

| Passo | RMSE 64×4 | RMSE TCN + attività | CRPS 64×4 | CRPS TCN + attività | ECE prima → dopo |
|---|---:|---:|---:|---:|---:|
| h+1 | 0,39760 | 0,39637 | 0,22048 | 0,21960 | 2,35% → 1,90% |
| h+2 | 0,42306 | 0,42263 | 0,23665 | 0,23635 | 1,01% → 0,95% |
| h+3 | 0,42556 | 0,42545 | 0,23837 | 0,23827 | 1,01% → 0,97% |
| h+4 | 0,42633 | 0,42627 | 0,23898 | 0,23892 | 0,90% → 0,89% |

![Calibrazione delle probabilità](../../outputs/control_exp/predictive_error/calibrazione.png)

L’ECE pesa gli scarti assoluti tra probabilità e frequenze per numerosità. Al quarto passo, 309.470 previsioni su 321.066 cadono tra 50% e 60%. Una buona calibrazione qui dice poco sulla capacità di distinguere gli stati. Il variogram score di ordine ½ sulle sei coppie scende da 0,083611 a 0,083481. La differenza è −0,000130 [−0,000162 a −0,000100]. Valori inferiori sono migliori.

## Due stime dei momenti sul passato

Per ciascuna fullness futura Y e per l’informazione F disponibile al parent, se f usa soltanto F vale

**MSE = E[Var(Y | F)] + E[(E[Y | F] − f(F))²].**

Per le 74 feature originali abbiamo stimato media e secondo momento con regressione ridge e una MLP separata. Ogni fit precede il periodo valutato. Sul sintetico a varianza nota lo scarto massimo della media è 0,00133. Nello storico, al quarto passo, le stime sono 0,19609 [0,18953 a 0,20356] e 0,19553 [0,18909 a 0,20307]. L’MSE della MLP dei momenti vale 0,18080. La differenza dalla stima di varianza vale −0,01473 [−0,01781 a −0,01181], incompatibile con una lettura affidabile come limite inferiore.

**Compressione.** A parità di stato e quartile, con gli stessi pesi MLP, l’MSE sale da 0,16051 a 0,18819 sopra la mediana di dispersione dei prototipi. Il regret cambia di −0,512 Mwei/gas [−1,178 a +0,095]. Su 1.009 stati confrontabili restano 320.977 origini. Il 54,36% delle transizioni storiche del 64×4 era assente dal training e il 98,25% aveva al massimo cinque esempi, inclusi gli zeri. Abbiamo evitato un’ulteriore suddivisione.

---

# Quando cambia la decisione di inviare?

**La TCN con attività costa lo 0,0080% in meno di KAIROS rolling sullo storico.** Risparmia in 27 giorni su 45. La differenza di −14.078 wei/gas ha IC 95% da −92.595 a +69.554. Anche ricampionando giorni singoli l’intervallo include zero. Il vantaggio economico rispetto a KAIROS resta incerto.

| Policy | Costo medio Mwei/gas | Regret Mwei/gas | Primo minimo |
|---|---:|---:|---:|
| KAIROS rolling | 175,830759 | 5,547737 | 42,471% |
| MLP 32×4 | 175,846203 | 5,563181 | 43,624% |
| MLP 64×4 | 175,845998 | 5,562976 | 43,601% |
| TCN | 175,880993 | 5,597971 | 43,417% |
| TCN con attività | 175,816681 | 5,533660 | 43,828% |
| Oracolo con i cinque prezzi futuri | 170,283022 | 0 | 100% |

![Differenze appaiate di costo e regret](../../outputs/control_exp/predictive_error/costo.png)

## Dove si concentra il risparmio

Il candidato cambia blocco nel 26,29% degli episodi rispetto a KAIROS e nel 14,72% rispetto all’MLP 64×4. Rispetto a quest’ultima, cambia la prima azione nel 42,17% degli 8.075 casi in cui attendere e inviare differiscono di meno dello 0,2% del prezzo noto. Altrove la frequenza scende al 4,43%.

Seguendo entrambe le policy fino alla prima azione diversa, 11.657 cambi vicini alla parità risparmiano in media 605.324 wei/gas ciascuno, contro 66.176 negli altri 35.607 cambi. I primi spiegano 21.978 dei 29.317 wei/gas di risparmio medio sull’intera coorte. È una lettura descrittiva delle traiettorie realizzate.

## Verdetto

Nei tre fold cronologici interni il costo rispetto al 64×4 cambia di +156.086, −98.044 e +72.227 wei/gas. La sola validazione ufficiale seleziona la TCN con attività (−81.811). Lo storico dell’8 giugno–22 luglio 2026 era già stato studiato. Gli intervalli usano 5.000 repliche appaiate a blocchi di tre giorni UTC, a pesi fissi.

**Fermare qui la ricerca di architetture.** Il prossimo esperimento utile è una replica prospettica a pesi congelati della TCN con e senza attività contro i due Bellman e KAIROS. Il criterio primario resta il costo. La conferma indipendente di gennaio–febbraio resta chiusa.
