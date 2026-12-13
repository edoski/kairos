# KAIROS · Quando inviare e quanto offrire

**Evidenze disponibili al 13 dicembre 2026** · Ethereum · branch `math-dev` · Date UTC  
[Tabella A](#a) · [Tabella B](#b) · [Fonti e controlli](#fonti) · [CSV del timing](A_timing.csv) · [CSV del controllo](B_controllo.csv)

**Timing.** La TCN con attività centra il 43,83% dei primi minimi contro il 42,47% di KAIROS. Il costo medio scende dello 0,0080%, ma l’IC include zero (A611, A173).  
**Controllo.** A M4 TCN e MLP scelgono le stesse offerte. Nel replay principale Bellman costa meno per incluso e raggiunge un’inclusione maggiore di rolling + P50 (B66928, B66931, B66938).  
**Rialzi.** Con sostituzione istantanea, Bellman costa meno della miscela entro le soglie di servizio. Con un blocco di ritardo la rampa 10→100 pareggia il servizio e costa meno (B66939, B67290, B67293).  
**Limite.** Nessun rialzo della policy ha ammissione e disponibilità in tempo certificate. La conferma indipendente del timing è pronta, senza esito.  
**Dato necessario.** Servono log sincronizzati di nodo e costruttore collegati a hash e ricevute, oltre al nuovo Corpus finalizzato per il timing.

<a id="a"></a>

## Tabella A · Optimal stopping. Quando inviare

**Unità e segni.** Costo medio e intervalli in **wei/gas**. Sulla stessa coorte, indicando con C il costo medio della riga, con I l’invio immediato e con K il rolling, il risparmio è **100 × (I − C) / I**. La differenza è **100 × (C − K) / K**. Un Δ negativo favorisce la riga. L’IC riguarda C − K in valore assoluto. Gli ID rimandano alle chiavi e ai percorsi di [A_timing.csv](A_timing.csv).

**Regole dei pannelli economici.** Dopo il parent chiuso h, la base fee di h+1 è nota. Si sceglie fra h+1 e h+5, con inclusione certa nel blocco scelto, priority fee zero e invio obbligatorio alla quinta opportunità. L’accuracy è la quota di scelte della **prima occorrenza del minimo** fra i cinque prezzi interi. Per Bellman si invia in parità fra prezzo immediato e costo atteso di continuazione. Nel rolling le teste 5, 4, 3 e 2 si sostituiscono in ordine. Il parent avanza di un blocco solo quando la testa vota l’ultima posizione. A parità di logit vince la prima. [Regole e offset](../audit_policy_timing_bellman.md) · [Protocollo](../protocollo_conferma_timing.md)

**Come leggere i modelli.** I 64 prototipi sono famiglie di traiettorie di quattro fullness future. La griglia 64×4 suddivide due segnali, la prossima fullness prevista e la media delle tre seguenti. Ci sono 64 fasce del primo e quattro del secondo dentro ciascuna fascia. Nei modelli con quattro regimi si ripete la griglia in ciascun quartile del prezzo iniziale, mantenuto fisso nell’episodio. Le due MLP congelate a griglia 32×4 e 64×4 condividono i 64 prototipi. Le fasce dell’albero a pesi fissi descrivono invece la fullness osservata dopo l’attesa. [Kernel e soglie](../protocollo_conferma_timing.md#perimetro-e-regole-congelate)

### A1 · Ultimo confronto comune e candidati arrivati allo storico

**8 giugno–22 luglio 2026 · 321.066 origini · 45 giorni, ultimo parziale.** Stesse origini e cinque prezzi per tutte le righe. Le TCN a griglia 64×4 hanno pesi distinti. La versione con attività aggiunge le sequenze del **conteggio transazioni e dei P50/P90 delle tip effettive pesate per gas** nei 20 blocchi chiusi h−19…h. Il controllo conserva le sintesi già presenti. IC appaiati al 95% su blocchi di tre giorni. [Previsioni e costi](../report_errore_predittivo.md) · [Coorti](../../../outputs/control_exp/predictive_error/splits.csv)

| Modello / policy | Caratteristiche | Costo medio | Risp. % | Δ KAIROS % | Acc. % | IC 95% Δ | ID |
|---|---|---:|---:|---:|---:|---:|---|
| **KAIROS rolling** | LSTM in cascata 5→2 | 175.830.759 | +2,3935 | 0,00000 | 42,471 | rif. | A173 |
| **TCN con attività** | 64×4, tre profili sui 20 blocchi chiusi | 175.816.681 | +2,4013 | −0,00801 | 43,828 | [−92.595, +69.554] | A611 |
| TCN 64×4 | 74 feature, profili aggiuntivi azzerati | 175.880.993 | +2,3656 | +0,02857 | 43,417 | [−49.079, +148.830] | A610 |
| MLP 64×4 | Stessa MLP, griglia più fine | 175.845.998 | +2,3851 | +0,00867 | 43,601 | [−65.284, +102.084] | A292 |
| MLP 32×4 | 64 prototipi, quattro regimi | 175.846.203 | +2,3850 | +0,00878 | 43,624 | [−64.763, +102.380] | A291 |
| TCN 32×4 | Prima serie temporale, loss originale | 175.901.565 | +2,3542 | +0,04027 | 43,223 | [−15.111, +163.233] | A480 |
| MLP FVI | Regressione del margine relativo | 175.932.002 | +2,3373 | +0,05758 | 43,260 | [+18.177, +197.497] | A481 |
| Bellman a pesi fissi | 32 prototipi, quattro fasce osservate | 176.438.619 | +2,0561 | +0,34571 | 41,902 | [+473.141, +767.436] | A243 |
| Invio immediato | h+1 | 180.142.515 | 0,0000 | +2,45222 | 23,158 | n.d. | A169 |
| Oracolo | Primo minimo noto ex post | 170.283.022 | +5,4732 | −3,15516 | 100,000 | n.d. | A171 |

**4.355 minimi in più, con vantaggio di costo incerto.** La TCN con attività sceglie il primo minimo 140.716 volte e KAIROS 136.361. Il costo medio è 175.816.681,25 contro 175.830.758,89 wei/gas. La differenza di **−14.077,64 wei/gas** ha IC **[−92.595, +69.554]**, che include zero. La TCN costa meno in 27 giorni su 45. La riduzione dell’errore di previsione non dimostra da sola un beneficio economico. [Microdati, campi fees e offset](../../../outputs/control_exp/predictive_error/testing/evidence.npz) · [IC, activity contro kairos, span 3](../../../outputs/control_exp/predictive_error/paired_cost.csv)

L’IC dell’altra TCN, quella a **32×4**, cambia lettura con il ricampionamento. A giorni singoli vale [+3.504, +139.223] e a tre giorni attraversa lo zero. La FVI rimane più costosa a entrambe le durate. Gli intervalli descrivono lo storico già esaminato. [Encoder temporali](../report_encoder_temporale_bellman.md) · [Regressione](../report_regressione_continuazione.md)

### A2 · Stesso storico, dalle previsioni della fullness alla scelta del blocco

**8 giugno–22 luglio 2026 · 321.066 origini.** La regola *fee* sceglie il blocco con costo atteso minimo. La regola *hit* sceglie quello con maggiore probabilità di essere il primo minimo. In parità si prende il primo indice. Qui entrambe passano per la cascata, salvo dove specificato. Gli IC disponibili in questo pannello usano singoli giorni UTC. **n.d.** indica che manca l’IC del costo assoluto contro rolling. Gli intervalli su accuracy o risparmi individuali misurano altre quantità. [Fullness ML](../report_fullness_ml_kairos.md) · [Timing Bellman](../report_timing_bellman_kairos.md)

| Modello / policy | Caratteristiche | Costo medio | Risp. % | Δ KAIROS % | Acc. % | IC 95% Δ | ID |
|---|---|---:|---:|---:|---:|---:|---|
| **KAIROS rolling** | LSTM in cascata 5→2 | 175.830.759 | +2,3935 | 0,00000 | 42,471 | rif. | A173 |
| KAIROS singolo | Una sola previsione a cinque blocchi | 177.438.793 | +1,5009 | +0,91454 | 35,436 | [+1.389.762, +1.846.901] | A172 |
| Student-t senza stato | Fee, Sobol 512 | 180.142.332 | +0,0001 | +2,45212 | 29,054 | n.d. | A187 |
| Student-t AR | Fee, fullness e base, Sobol 512 | 180.052.347 | +0,0501 | +2,40094 | 29,370 | n.d. | A179 |
| Student-t AR | Hit, stessi percorsi | 180.062.065 | +0,0447 | +2,40646 | 29,388 | n.d. | A181 |
| Student-t ricalibrata | Fee, sola intercetta, esplorativa | 180.299.031 | −0,0869 | +2,54123 | 21,963 | n.d. | A191 |
| Beta AR | Fee, Sobol 512 | 180.255.114 | −0,0625 | +2,51626 | 21,809 | n.d. | A195 |
| Beta AR | Hit, stessi percorsi | 180.296.246 | −0,0853 | +2,53965 | 21,820 | n.d. | A197 |
| Student-t su griglia | Cascata, quadratura 128 | 180.051.295 | +0,0506 | +2,40034 | 29,369 | [+3.483.314, +5.038.777] | A228 |
| Student-t su griglia | Bellman, stessa quadratura | 180.025.734 | +0,0648 | +2,38580 | 29,373 | [+3.481.949, +4.984.035] | A229 |
| Beta su griglia | Bellman, quadratura 128 | 180.376.565 | −0,1299 | +2,58533 | 21,851 | [+3.771.181, +5.366.761] | A232 |
| ExtraTrees | Fee, classi dei nuovi minimi | 177.670.591 | +1,3722 | +1,04637 | 30,849 | n.d. | A207 |
| Boosting | Fee, classi dei nuovi minimi | 177.048.841 | +1,7173 | +0,69276 | 33,574 | n.d. | A211 |
| MLP dei minimi | Fee, scelta primaria ML | 176.935.670 | +1,7802 | +0,62839 | 33,876 | n.d. | A215 |
| MLP dei minimi | Hit, stessa rete | 176.126.087 | +2,2296 | +0,16796 | 41,625 | n.d. | A217 |
| MLP dei segni | Fee, donatori globali | 177.617.465 | +1,4017 | +1,01615 | 29,756 | n.d. | A219 |
| MLP dei segni | Fee, donatori locali | 176.861.916 | +1,8211 | +0,58645 | 35,468 | n.d. | A225 |
| MLP a 32 prototipi | Hit, audit storico di accuracy | 175.873.261 | +2,3699 | +0,02417 | 43,369 | n.d. | A226 |
| 32 prototipi | Fee, nuovi pesi dopo attesa | 176.320.315 | +2,1218 | +0,27842 | 37,173 | [+414.089, +583.723] | A245 |
| 32 prototipi | Fee, prior fisso e prefissi | 176.551.636 | +1,9934 | +0,40998 | 37,181 | [+612.644, +850.689] | A244 |
| 32 prototipi | Bellman, stessi pesi e prefissi | 176.438.619 | +2,0561 | +0,34571 | 41,902 | [+490.991, +735.186] | A243 |

**Perché qualche percentuale cambia segno.** I report iniziali fanno la media di 100 × (Iᵢ − Cᵢ) / Iᵢ. Nel rapporto delle medie le origini con fee immediata alta pesano di più. Per KAIROS i due numeri sono rispettivamente **2,097883% e 2,393525%**. Per Student-t AR fee con Sobol sono **−0,427515% e +0,050054%** (A173, A179). Il CSV conserva entrambi. Nel confronto a pesi fissi la differenza tra cascata e Bellman isola la regola di decisione. Riemettere la rete cambia anche l’informazione disponibile. Per i 32 prototipi si è verificata la regola *hit* sullo storico dopo l’esclusione dalla selezione economica ML. [Decisione ML](../../../outputs/control_exp/paper_timing_ml/prototype_selection.json)

### A3 · Validazione ufficiale, discretizzazione e stima della continuazione

**18 maggio–7 giugno 2026 · 150.405 origini.** Pannello di selezione riutilizzato. Gli IC usano giorni UTC singoli, tranne quello della TCN con attività che usa blocchi di tre giorni. Dove manca il contrasto assoluto l’IC è n.d. I costi riguardano la sola validazione. Le varianti prive di replay storico restano in questo pannello o nel CSV. [28 candidati distribuzionali](../../../outputs/control_exp/distributional_bellman/validation_ranking.csv) · [32 raffinamenti](../../../outputs/control_exp/distributional_refinement/validation_ranking.csv) · [LSMC e FVI](../report_regressione_continuazione.md)

| Modello / policy | Caratteristiche | Costo medio | Risp. % | Δ KAIROS % | Acc. % | IC 95% Δ | ID |
|---|---|---:|---:|---:|---:|---:|---|
| KAIROS rolling | LSTM in cascata 5→2 | 271.705.076 | +2,3793 | 0,00000 | 42,701 | rif. | A005 |
| Albero, 32 prototipi | Quattro fasce di fullness | 272.563.050 | +2,0710 | +0,31577 | 42,204 | [+586.390, +1.211.487] | A070 |
| Albero, 32 prototipi | Otto fasce uniformi | 272.360.690 | +2,1437 | +0,24130 | 43,016 | n.d. | A125 |
| Albero, 32 prototipi | 16 fasce uniformi | 272.231.174 | +2,1903 | +0,19363 | 43,572 | n.d. | A293 |
| Albero, 32 prototipi | 16 quantili | 272.237.882 | +2,1879 | +0,19610 | 43,574 | n.d. | A295 |
| Albero, 32 prototipi | 32 fasce, figli rari raggruppati | 272.235.057 | +2,1889 | +0,19506 | 43,516 | n.d. | A297 |
| Albero, 64 prototipi | Otto fasce | 272.254.641 | +2,1818 | +0,20226 | 42,937 | n.d. | A298 |
| Albero, 128 prototipi | Otto fasce | 272.264.792 | +2,1782 | +0,20600 | 42,989 | n.d. | A299 |
| Albero con volatilità | 64 prototipi, 16 fasce | 272.171.385 | +2,2118 | +0,17162 | 43,314 | n.d. | A302 |
| Loss di controllo | 64 prototipi, 16 fasce, fit prolungato | 272.171.489 | +2,2117 | +0,17166 | 43,639 | n.d. | A311 |
| Loss economica | Stesso albero, λ=4, T=0,005 | 272.134.436 | +2,2250 | +0,15802 | 43,795 | n.d. | A312 |
| MLP sequenziale | 32 prototipi, 32×4, un regime | 271.764.962 | +2,3578 | +0,02204 | 43,962 | n.d. | A315 |
| MLP sequenziale | 64 prototipi, 32×4, un regime | 271.729.201 | +2,3706 | +0,00888 | 44,021 | n.d. | A317 |
| MLP 32×4 | 64 prototipi, quattro regimi | 271.704.981 | +2,3793 | −0,00004 | 44,022 | [−63.674, +72.118] | A318 |
| MLP 64×4 | Stessa MLP, griglia più fine | 271.699.441 | +2,3813 | −0,00207 | 43,991 | [−64.954, +61.984] | A319 |
| MLP 64×4 | Loss economica, quattro regimi | 271.702.891 | +2,3801 | −0,00080 | 43,935 | n.d. | A321 |
| MLP LSMC | Costo futuro realizzato dalla policy | 271.848.797 | +2,3277 | +0,05290 | 43,032 | n.d. | A462 |
| MLP FVI | Valore stimato al passo successivo | 271.790.861 | +2,3485 | +0,03157 | 43,488 | [−34.488, +192.731] | A460 |
| TCN con attività | 64×4, tre profili sui 20 blocchi chiusi | 271.617.630 | +2,4107 | −0,03218 | 44,194 | [−234.402, +23.042] | A606 |

Sulla validazione, il passaggio ai quattro regimi porta la MLP 32×4 a soli **95 wei/gas sotto** KAIROS in validazione. Il raffinamento 64×4 la porta a circa **5.635 sotto**. Sullo storico A1 entrambe costano leggermente di più. Per isolare l’effetto della loss economica sull’albero si confrontano controllo e variante a parità di 64 prototipi e 16 fasce. [Raffinamento](../raffinamento_bellman_sequenziale.md) · [Loss](../distributional_economic.md)

### A4 · Monte Carlo, sul solo pannello di controllo

**18 maggio–7 giugno 2026 · 1.551 origini**, una ogni 97 a partire dalla prima. Albero condizionato a 32 prototipi e otto fasce. Medie sui tre semi salvati, senza IC di costo archiviato. [Controllo numerico](../distributional_tree.md) · [Risultati per seme](../../../outputs/control_exp/distributional_bellman/mc_validation.csv)

| Modello / policy | Caratteristiche | Costo medio | Risp. % | Δ KAIROS % | Acc. % | ID |
|---|---|---:|---:|---:|---:|---|
| KAIROS rolling | LSTM in cascata 5→2 | 273.321.343 | +2,0201 | 0,00000 | 43,714 | A132 |
| Integrazione esatta | Riferimento dello stesso albero | 274.176.518 | +1,7135 | +0,31288 | 44,294 | A135 |
| Monte Carlo | 256 traiettorie per origine | 275.202.365 | +1,3458 | +0,68821 | 36,364 | A378 |
| Monte Carlo | 1.024 traiettorie per origine | 274.537.428 | +1,5841 | +0,44493 | 40,017 | A379 |
| Monte Carlo | 4.096 traiettorie per origine | 274.074.802 | +1,7500 | +0,27567 | 43,112 | A380 |
| Monte Carlo | 16.384 traiettorie per origine | 274.171.041 | +1,7155 | +0,31088 | 43,843 | A381 |

L’integrazione esatta misura il limite numerico per la legge stimata. Avvicinarsi a quel limite non assicura che la legge descriva bene i blocchi futuri. Il controllo sequenziale separato su 128 origini misura il valore atteso sotto il modello. Nel CSV non gli attribuiamo un costo realizzato. [Valore atteso](../../../outputs/control_exp/distributional_bellman/sequential_mc_validation.csv)

### A5 · Scelta dell’encoder sui due segmenti del training

**295.316 origini per periodo**. Le date sono parziali ai bordi e i parent sono disgiunti. KAIROS rolling è n.d. su entrambi perché queste origini appartengono al suo training e il confronto non è stato eseguito. Ogni riga riporta l’accuracy della decisione nel proprio segmento. La GRU si è fermata qui. Le estensioni TCN a 50 e 100 ritardi non sono state avviate. [Graduatoria su due segmenti](../../../outputs/control_exp/temporal_bellman/ranking.csv) · [Criterio sui ritardi](../../../outputs/control_exp/temporal_bellman/lag_gate.json)

**14 gennaio–24 febbraio 2026 · segmento 1.** KAIROS rolling n.d. per il motivo indicato sopra.

| Modello / policy | Caratteristiche | Costo medio | Risp. % | Δ KAIROS % | Acc. % | ID |
|---|---|---:|---:|---:|---:|---|
| MLP 32×4 | Controllo a 64 prototipi | 257.142.039 | +2,8274 | n.d. | 46,906 | A490 |
| TCN 32×4 | Loss originale, 20 blocchi | 256.892.791 | +2,9216 | n.d. | 46,853 | A494 |
| GRU 32×4 | Loss originale, 20 blocchi | 257.380.083 | +2,7375 | n.d. | 47,056 | A488 |
| TCN 64×4 | Loss con variogramma | 257.030.182 | +2,8697 | n.d. | 46,561 | A493 |
| GRU 64×4 | Loss con variogramma | 257.352.368 | +2,7480 | n.d. | 47,021 | A487 |

**24 febbraio–6 aprile 2026 · segmento 2.** KAIROS rolling n.d. per il motivo indicato sopra.

| Modello / policy | Caratteristiche | Costo medio | Risp. % | Δ KAIROS % | Acc. % | ID |
|---|---|---:|---:|---:|---:|---|
| MLP 32×4 | Controllo a 64 prototipi | 125.556.511 | +2,3303 | n.d. | 43,321 | A500 |
| TCN 32×4 | Loss originale, 20 blocchi | 125.603.817 | +2,2935 | n.d. | 43,292 | A504 |
| GRU 32×4 | Loss originale, 20 blocchi | 125.621.984 | +2,2794 | n.d. | 43,485 | A498 |
| TCN 64×4 | Loss con variogramma | 125.559.644 | +2,3279 | n.d. | 43,472 | A503 |
| GRU 64×4 | Loss con variogramma | 125.642.273 | +2,2636 | n.d. | 43,539 | A497 |

Sul successivo segmento del 6 aprile–17 maggio (295.317 origini) il KAIROS di A506 è un riferimento già addestrato su quei dati. La MLP 64×4 costa **23.808 wei/gas in più della 32×4** (A349, A354). Lo studio dell’errore predittivo esclude il rolling dai tre confronti interni. I suoi Δ contro KAIROS restano n.d. dove previsto dal [protocollo diagnostico](../../../experiments/math_exp/control_exp/predictive_error/protocol.md).

### A6 · Controlli su sottoinsiemi dello storico

**Coorte del controllo completo, sola base fee.** Le azioni della MLP 32×4 e di KAIROS sono ritagliate dallo storico A1. Qui l’inclusione avviene nel blocco scelto, tip zero. IC sulle ore UTC del parent. La tabella B userà le stesse origini e una diversa regola di pagamento. [Coorte e ritaglio](../audit_coorte_end_to_end.md)

**19 luglio 2026 · 1.956 origini di validazione**

| Modello / policy | Caratteristiche | Costo medio | Risp. % | Δ KAIROS % | Acc. % | IC 95% Δ | ID |
|---|---|---:|---:|---:|---:|---:|---|
| KAIROS rolling | Quattro teste | 34.945.625 | +2,5716 | 0,00000 | 40,184 | rif. | A623 |
| MLP 32×4 | 64 prototipi, quattro regimi | 34.783.134 | +3,0246 | −0,46498 | 44,734 | [−237.418, −97.698] | A624 |

**20–21 luglio 2026 · 13.141 origini di replay**

| Modello / policy | Caratteristiche | Costo medio | Risp. % | Δ KAIROS % | Acc. % | IC 95% Δ | ID |
|---|---|---:|---:|---:|---:|---:|---|
| KAIROS rolling | Quattro teste | 117.877.293 | +2,0433 | 0,00000 | 40,492 | rif. | A621 |
| MLP 32×4 | 64 prototipi, quattro regimi | 118.118.157 | +1,8431 | +0,20433 | 40,446 | [+113.520, +372.859] | A622 |

**8–10 giugno 2026 · 21.529 origini · replica tecnica.** I cinque prezzi e le quattro decisioni coincidono con gli archivi. I tre giorni sono già inclusi in A1. Nessuna nuova prova economica né IC su tre giorni. [Verifica della replica](../report_conferma_timing.md)

| Modello / policy | Caratteristiche | Costo medio | Risp. % | Δ KAIROS % | Acc. % | ID |
|---|---|---:|---:|---:|---:|---|
| KAIROS rolling | Quattro teste | 251.174.640 | +2,2602 | 0,00000 | 41,586 | A617 |
| MLP 64×4 | Riferimento congelato | 251.047.522 | +2,3097 | −0,05061 | 42,668 | A618 |
| TCN 64×4 | 74 feature, profili aggiuntivi azzerati | 251.045.836 | +2,3103 | −0,05128 | 42,422 | A619 |
| TCN con attività | 64×4, tre profili sui 20 blocchi chiusi | 250.922.954 | +2,3581 | −0,10020 | 43,026 | A620 |

**1° gennaio–14 febbraio 2027 · risultato n.d.** Pipeline pronta, finestra riservata. La conferma primaria TCN con attività contro rolling usa l’IC al 95% a tre giorni. La famiglia precedente di cinque candidati ha un protocollo distinto con IC individuali al 99%. Nessun risultato sintetico o della replica confluisce nella conferma. [Test definitivo](../test_definitivo_timing.md) · [Famiglia precedente](../conferma_encoder_temporale_2027.md) · A625–A633.

<a id="b"></a>

## Tabella B · Controllo completo. Quando inviare, quanto offrire e quando si entra

**Coorte comune dei pannelli B.** 13.141 origini del **20–21 luglio 2026** (6.566 e 6.575), già nello storico A. Trasferimento tipo 2 da 21.000 gas. Cutoff al timestamp del parent +1 s, due ore di inizializzazione, cinque opportunità ed esiti entro la giornata. Il valutatore usa il 6–18 luglio per la stima e il 19 per la selezione, con 1.956 origini dal cutoff delle 17:26:24. Il pilot tecnico di 32 origini ne è un prefisso. [Calendario e filtri](../audit_coorte_end_to_end.md) · [CSV completo](B_controllo.csv)

**Denominatori.** Tutti gli importi sono in **gwei/gas**. Sia P la somma delle probabilità di prima inclusione nei cinque blocchi, S la somma dei pagamenti attesi e N il numero di origini. *Costo/incl.* = S / P. *Incl.* = 100 × P / N. *Att.* = somma degli indici 1…5 pesati con le masse di prima inclusione, divisa per P, contando dal primo cutoff. *Spesa* = S / N. *Pen.* = M × (1 − P / N). *J* = spesa + penalità. Le somme possono differire all’ultima cifra per arrotondamento.

**Δ B % = 100 × (costo per incluso del Bellman di riferimento − costo per incluso della riga) / costo per incluso della riga.** Negativo favorisce Bellman. Ogni scenario ha il proprio riferimento in grassetto. Con *No* la differenza è soltanto descrittiva. *Sì, uguale* indica inclusione e attesa medie simulate coincidenti alla precisione numerica. *Sì, soglie* richiede contemporaneamente scarti assoluti ≤0,10 punti percentuali di inclusione e ≤0,25 blocchi di attesa. Queste tolleranze valgono solo per candidati e versioni, pannelli B1–B3. [Criterio registrato](../protocollo_controllo_candidati.md)

### Postilla KAIROS · Due definizioni del P50

**Rolling + P50 è la nostra estensione del timing del paper.** La cascata determina il primo blocco eleggibile. Si quota la tip al parent chiuso immediatamente precedente quel blocco e la si mantiene fino all’inclusione o alla scadenza, salvo i controlli esplicitamente etichettati.

- **Gas, B1–B3.** P50 delle tip effettive di tutte le transazioni del parent di submit, pesate per gas usato. I 20 parent vuoti hanno P50 zero. Il tetto intero della policy, ⌊M⌋ in wei/gas, limita 26 quotazioni. [Audit delle feature](../audit_feature_candidati.md) · [Raccordo con la versione precedente](../report_controllo_candidati.md#audit-degli-originali-e-riproduzione)
- **Legacy, B4–B6 e controllo in B1.** Trasferimenti tipo 2 con gas dichiarato 21.000, incluso il tip zero, stesso peso per transazione. Quantile lineare alla posizione (n−1)p arrotondato per eccesso al wei. Per 1.142 origini il P50 è certificato sul parent di submit, per 11.999 si riporta l’ultimo identificabile. Dodici offerte troncate. Il conteggio sul parent iniziale misura un altro istante. [Definizione e copertura](../audit_rolling_p50.md)

### Postilla inclusione · Che cosa si paga

**In tutti i pannelli B l’inclusione è simulata.** La transazione resta inattiva finché la policy attende. Entrando da priorità iniziale zero Bellman può offrire subito q positiva. Dopo l’invio l’offerta persiste sullo stesso nonce e può essere mantenuta o rialzata. La sostituzione è immediata e gratuita salvo gli scenari espliciti in B2. Le policy con tip fissa scelgono di mantenerla. La curva interna di decisione dei Bellman è `priority_log` salvo indicazioni diverse. I valutatori esterni assegnano le probabilità alle azioni archiviate.

**Si paga una sola volta la base fee del blocco di effettiva inclusione più la tip della versione vincente.** Il submit può precedere quel blocco. Nei dati, a cap sufficiente per la base, la tip effettiva è min(tip cap, fee cap − base fee). Per l’ordine simulato il cap totale è assunto non vincolante. Il limite M sull’offerta è un vincolo diverso. Se entro h+5 la transazione è ancora pendente o mai inviata, la spesa on-chain entro l’orizzonte è zero e si addebita M una sola volta a J. Una mancata inclusione non genera un risparmio. [Terminali del modello](../math_correction.md) · [Pagamento ed esecuzione](../audit_esecuzione_end_to_end.md)

**M4 = μ + 4σ = 4,58090214059545 gwei/gas** da 4.611 osservazioni di training del pilota del 19 luglio. M3 e M5 cambiano il moltiplicatore in 3 e 5. Tutte le righe principali sotto usano M4. [Stima di μ e σ](../../../outputs/control_exp/mempool_pilot/2026-07-19/phase7_1/penalty.json) · [Configurazione](../../../outputs/control_exp/mempool_pilot/2026-07-19/phase7_5/configuration.json)

### B1 · Confronto principale, offerte subito disponibili

**Valutatore esterno H = `history`.** Il rischio di prima inclusione di un ordine ancora vivo dipende dal mercato al primo invio, dall’età e dalla tip corrente. Il rialzo conserva l’età. La vecchia versione esce subito. Le rampe sono espresse in **milioni di wei/gas**, da distribuire geometricamente sui cinque slot. La miscela sorteggia **una rampa all’origine** e la segue fino alla fine. Sceglie la 30→300 con probabilità 65,3305% e la 10→100 nel resto dei casi. Non si mediano le offerte. [Pesi di validazione](../../../outputs/control_exp/full_control/validation/matching.json) · [Report candidati](../report_controllo_candidati.md)

| Policy | Invio e tip | Scenario | Costo/incl. | Incl. % | Att. | Spesa | Pen. | J | Δ B % | Pari? | ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **MLP 64×4** | Bellman, subito e rialzi | H | 0,137172 | 98,903 | 1,400 | 0,135667 | 0,050269 | 0,185935 | rif. | Rif. | B66931 |
| TCN attività | Bellman, subito e rialzi | H | 0,137172 | 98,903 | 1,400 | 0,135667 | 0,050269 | 0,185935 | 0,0000 | Sì, uguale | B66928 |
| KAIROS + P50 | Rolling, gas, fissa | H | 0,224665 | 88,769 | 3,178 | 0,199434 | 0,514470 | 0,713904 | −38,9438 | No | B66938 |
| P50 legacy | Rolling, classe, fissa | H | 0,320335 | 87,473 | 3,193 | 0,280206 | 0,573853 | 0,854059 | −57,1785 | No | B66937 |
| 3→30 | Subito, geometrica | H | 0,124367 | 97,782 | 1,367 | 0,121609 | 0,101607 | 0,223215 | +10,2959 | No | B66936 |
| 10→100 | Subito, geometrica | H | 0,134444 | 97,901 | 1,363 | 0,131621 | 0,096174 | 0,227795 | +2,0293 | No | B66934 |
| 30→300 | Subito, geometrica | H | 0,164635 | 99,464 | 1,386 | 0,163752 | 0,024573 | 0,188324 | −16,6812 | No | B66935 |
| Miscela | Una rampa all’origine | H | 0,154276 | 98,922 | 1,378 | 0,152612 | 0,049396 | 0,202009 | −11,0866 | Sì, soglie | B66939 |

**TCN e MLP scelgono le stesse azioni.** A M4 entrambe inviano al primo slot in tutte le origini. Sul ramo ancora pendente le cinque offerte sono 10.000.000 → 20.752.041 → 20.752.041 → 100.000.000 → 134.917.278 wei/gas. Zero scarti su 65.705 decisioni. A M3 e M5 i percorsi divergono rispettivamente in 24 e 83 origini. [Azioni](../../../outputs/control_exp/full_control/test/actions.csv) · [Confronti a M diverso](../../../outputs/control_exp/full_control/test/common_inclusions.csv)

**Rispetto a rolling + P50 gas**, Bellman paga il **38,94% in meno per incluso** e raggiunge **10,133 punti percentuali in più di inclusione**. Lo scarto è −0,087493 gwei/gas, IC 95% [−0,113206, −0,062102]. Il 19 luglio il rolling offre un solo punto al 90,5695%, lontano dal target Bellman del 99,2513%. Manca un prezzo rolling a pari affidabilità. [Target e punto disponibile](../../../outputs/control_exp/full_control/validation/matching.json) Il 20 e il 21 luglio le differenze per incluso sono −0,094617 e −0,080409. [Contrasti diretti](../../../outputs/control_exp/full_control/test/paired.csv) · [Per giorno](../../../outputs/control_exp/full_control/test/paired_daily.csv)

**Rispetto alla miscela**, Bellman paga **0,017104 in meno per incluso** (−11,09%), IC 95% [−0,017275, −0,016915]. Rientra nelle soglie con −0,019 punti di inclusione e +0,022 blocchi di attesa. I due giorni danno −0,017026 e −0,017181. Gli IC ricampionano 16 intervalli di tre ore, 5.000 repliche appaiate. Descrivono questi due giorni condizionatamente al simulatore. [Contrasto matched](../../../outputs/control_exp/full_control/test/paired.csv) · [Protocollo](../protocollo_controllo_candidati.md)

### B2 · Le stesse azioni, cambiando la disponibilità dei rialzi

**H esterno, MLP 64×4 congelata.** Il primo invio è immediatamente visibile. In *gara* prevale la versione più vecchia idonea a rango comune. Con *ritardo +1* il rialzo arriva al cutoff successivo e intanto può entrare la precedente. Con *solo prima* tutti i rialzi restano invisibili. Con *stop* dal primo rialzo non è più visibile alcuna versione. Il caso istantaneo è B1. Rolling + P50 gas mantiene l’offerta, quindi il suo esito resta quello di B1. [Leggi di esecuzione](../protocollo_scenari_versioni.md) · [Scenari completi](../../../outputs/control_exp/version_validation/replay/test/metrics.csv)

| Policy | Invio e tip | Scenario | Costo/incl. | Incl. % | Att. | Spesa | Pen. | J | Δ B % | Pari? | ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **MLP 64×4** | Bellman, subito e rialzi | Gara | 0,131469 | 98,903 | 1,400 | 0,130026 | 0,050269 | 0,180295 | rif. | Rif. | B67272 |
| Miscela | Una rampa all’origine | Gara | 0,145219 | 98,922 | 1,378 | 0,143653 | 0,049396 | 0,193049 | −9,4682 | Sì, soglie | B67287 |
| 30→300 | Subito, geometrica | Gara | 0,153133 | 99,464 | 1,386 | 0,152311 | 0,024573 | 0,176884 | −14,1468 | No | B67278 |
| **MLP 64×4** | Bellman, subito e rialzi | Ritardo +1 | 0,132016 | 97,835 | 1,367 | 0,129158 | 0,099193 | 0,228351 | rif. | Rif. | B67290 |
| Miscela | Una rampa all’origine | Ritardo +1 | 0,147399 | 98,561 | 1,378 | 0,145278 | 0,065905 | 0,211183 | −10,4358 | No | B67305 |
| 10→100 | Subito, geometrica | Ritardo +1 | 0,131545 | 97,835 | 1,367 | 0,128697 | 0,099193 | 0,227890 | +0,3580 | Sì, uguale | B67293 |
| 3→30 | Subito, geometrica | Ritardo +1 | 0,123466 | 97,733 | 1,366 | 0,120667 | 0,103857 | 0,224524 | +6,9251 | No | B67299 |
| **MLP 64×4** | Bellman, subito e rialzi | Solo prima | 0,129997 | 97,686 | 1,365 | 0,126988 | 0,106021 | 0,233010 | rif. | Rif. | B67308 |
| Miscela | Una rampa all’origine | Solo prima | 0,143101 | 97,882 | 1,354 | 0,140069 | 0,097045 | 0,237114 | −9,1567 | No | B67323 |
| 10→100 | Subito, geometrica | Solo prima | 0,129997 | 97,686 | 1,365 | 0,126988 | 0,106021 | 0,233010 | 0,0000 | Sì, uguale | B67311 |
| 3→30 | Subito, geometrica | Solo prima | 0,122997 | 97,686 | 1,365 | 0,120150 | 0,106021 | 0,226172 | +5,6912 | Sì, uguale | B67317 |
| **MLP 64×4** | Bellman, subito e rialzi | Stop | 0,129066 | 75,460 | 1,000 | 0,097394 | 1,124142 | 1,221536 | rif. | Rif. | B67326 |
| Miscela | Una rampa all’origine | Stop | 0,142226 | 76,122 | 1,000 | 0,108265 | 1,093833 | 1,202099 | −9,2527 | No | B67341 |

**Un blocco cambia il confronto.** Con le vecchie versioni in gara il vantaggio sulla miscela vale ancora 0,013750 gwei/gas. Con il ritardo la miscela esce dalle tolleranze. La **rampa 10→100** ha le stesse masse di prima inclusione di Bellman in ogni slot e costa **0,131545 contro 0,132016**. La differenza Bellman meno rampa è **+0,000471**, IC [+0,000441, +0,000498], con +0,000458 il 20 e +0,000484 il 21. Al quinto slot la differenza di tip supera il vantaggio cumulato di Bellman nei precedenti. La 3→30 manca la soglia per poco, con 0,1018 punti di scarto. [Per blocco](../../../outputs/control_exp/execution_audit/delay_10_100.csv) · [Per giorno e IC](../../../outputs/control_exp/version_validation/replay/test/paired.csv)

**Soglie di sensibilità.** Se la frazione di origini con ritardo passa da zero a uno, sopra l’11,44% si perde la comparabilità con la miscela e sopra il 48,35% J favorisce la miscela. La quota effettiva è ignota. [Soglie](../../../outputs/control_exp/version_validation/replay/test/tipping.csv) · [Validazione delle versioni](../report_validazione_versioni.md)

### B3 · Cambio di valutatore con le azioni dei candidati ferme

**O esterno = `original`**, usa anche gas e fullness dei figli storici per assegnare il rischio, informazioni assenti dalle decisioni. **H fisico = `history_fixed_tape`**, controllo ex post che azzera il rischio sui figli con meno di 21.000 gas usati. Sostituzione istantanea e pesi di B1. [Sensibilità](../../../outputs/control_exp/full_control/test/frontier.csv)

| Policy | Invio e tip | Scenario | Costo/incl. | Incl. % | Att. | Spesa | Pen. | J | Δ B % | Pari? | ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **MLP 64×4** | Bellman, subito e rialzi | O | 0,143081 | 96,018 | 1,738 | 0,137384 | 0,182406 | 0,319790 | rif. | Rif. | B66955 |
| KAIROS + P50 | Rolling, gas, fissa | O | 0,232132 | 82,830 | 3,160 | 0,192275 | 0,786535 | 0,978810 | −38,3622 | No | B66962 |
| 30→300 | Subito, geometrica | O | 0,168502 | 98,019 | 1,457 | 0,165165 | 0,090729 | 0,255893 | −15,0865 | No | B66959 |
| Miscela | Una rampa all’origine | O | 0,158310 | 96,972 | 1,540 | 0,153516 | 0,138723 | 0,292239 | −9,6200 | No | B66963 |
| **MLP 64×4** | Bellman, subito e rialzi | H fisico | 0,137181 | 98,899 | 1,401 | 0,135670 | 0,050450 | 0,186120 | rif. | Rif. | B66943 |
| Miscela | Una rampa all’origine | H fisico | 0,154295 | 98,918 | 1,379 | 0,152625 | 0,049562 | 0,202187 | −11,0914 | Sì, soglie | B66951 |

In O la miscela supera Bellman di 0,954 punti di inclusione. Il confronto esce dalle soglie. Anche il segno di J contro la 30→300 dipende dal valutatore. Bellman meno rampa vale −0,002389 in H e +0,063896 in O (B66931, B66935, B66955, B66959).

### B4 · Benchmark originario, P50 legacy

**O esterno, rialzo istantaneo.** Il Bellman AR usa la logit-AR Student-t. Il sequenziale usa 64 prototipi e griglia **32×4**. Il valutatore della serie originaria combina i rischi condizionali dei tentativi. Lo stress *O rango* conserva la stessa difficoltà latente per l’intero episodio. Per questi studi precedenti riportiamo parità solo se coincidono le due medie simulate. [Studio originario](../report_end_to_end_bellman_kairos_laurent.md) · [Esecuzione](../audit_esecuzione_end_to_end.md)

| Policy | Invio e tip | Scenario | Costo/incl. | Incl. % | Att. | Spesa | Pen. | J | Δ B % | Pari? | ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Bellman AR** | Student-t, ottimizza q | O | 0,143080 | 96,018 | 1,738 | 0,137383 | 0,182406 | 0,319789 | rif. | Rif. | B00017 |
| MLP 32×4 | Bellman, ottimizza q | O | 0,143081 | 96,018 | 1,738 | 0,137384 | 0,182406 | 0,319790 | −0,0005 | Sì, uguale | B00020 |
| KAIROS + P50 | Rolling, legacy, fissa | O | 0,331072 | 81,341 | 3,186 | 0,269297 | 0,854759 | 1,124056 | −56,7828 | No | B00030 |
| Subito + P50 | Legacy, tip fissa | O | 0,318411 | 92,062 | 1,552 | 0,293137 | 0,363611 | 0,656748 | −55,0642 | No | B00023 |
| Rolling + P25 | Classe, quantile basso | O | 0,155039 | 71,149 | 3,239 | 0,110308 | 1,321656 | 1,431965 | −7,7134 | No | B00029 |
| Rolling + P75 | Classe, quantile alto | O | 0,975683 | 91,195 | 3,152 | 0,889777 | 0,403332 | 1,293109 | −85,3354 | No | B00031 |
| P50 visibile | Rolling, soli osservati | O | 0,502916 | 85,449 | 3,138 | 0,429737 | 0,666565 | 1,096301 | −71,5498 | No | B00032 |
| AR condizionale | Curva interna di mercato | O | 0,723279 | 91,696 | 1,433 | 0,663220 | 0,380384 | 1,043604 | −80,2178 | No | B00018 |
| Laurent 80% | Subito, tip minima fissa | O | 0,132524 | 77,569 | 2,043 | 0,102798 | 1,027526 | 1,130324 | +7,9659 | No | B00024 |
| Laurent 99% | Subito, tip minima fissa | O | 0,130192 | 82,315 | 1,934 | 0,107167 | 0,810153 | 0,917320 | +9,8996 | No | B00027 |
| **Bellman AR** | Student-t, ottimizza q | O rango | 0,135882 | 64,341 | 1,236 | 0,087428 | 1,633505 | 1,720933 | rif. | Rif. | B00057 |
| KAIROS + P50 | Rolling, legacy, fissa | O rango | 0,354382 | 68,645 | 3,093 | 0,243267 | 1,436320 | 1,679587 | −61,6567 | No | B00070 |

Il primo report apre con **0,13738** per Bellman AR e **0,26930** per rolling. Sono pagamenti **per origine**. Per incluso si ottengono rispettivamente **0,143080** e **0,331072**. Nello stress a rango persistente l’inclusione di AR scende sotto quella del rolling e J diventa più alto. Il costo dei soli successi può dare una lettura opposta a J. [Dati e denominatori](../../../outputs/control_exp/end_to_end/analysis/summary.csv)

### B5 · Validazione del contributo di Bellman e regole semplici

**H esterno, P50 legacy, aumento immediato.** Le tip delle fisse e delle rampe sono in milioni di wei/gas. Il valutatore conserva l’età dell’ordine dal primo submit. Si separano il momento della quotazione, la possibilità di adattare la tip e il valore di un calendario prefissato. Il riferimento è ancora Bellman AR. [Validazione economica](../report_validazione_contributo_bellman.md) · [Regole](../validazione_politiche.md)

| Policy | Invio e tip | Scenario | Costo/incl. | Incl. % | Att. | Spesa | Pen. | J | Δ B % | Pari? | ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Bellman AR** | Student-t, ottimizza q | H | 0,137171 | 98,903 | 1,400 | 0,135666 | 0,050269 | 0,185935 | rif. | Rif. | B00660 |
| MLP 32×4 | Bellman, ottimizza q | H | 0,137172 | 98,903 | 1,400 | 0,135667 | 0,050269 | 0,185935 | −0,0006 | Sì, uguale | B00663 |
| KAIROS + P50 | Rolling, legacy, fissa | H | 0,320335 | 87,473 | 3,193 | 0,280206 | 0,573853 | 0,854059 | −57,1788 | No | B00679 |
| P50 all’origine | Rolling, quota bloccata a h | H | 0,320193 | 87,399 | 3,194 | 0,279845 | 0,577237 | 0,857082 | −57,1598 | No | B00678 |
| Subito + P50 | Legacy fissata a h | H | 0,309122 | 95,965 | 1,338 | 0,296647 | 0,184855 | 0,481503 | −55,6255 | No | B00673 |
| Fissa 3 | Subito, 3 milioni | H | 0,122997 | 97,686 | 1,365 | 0,120150 | 0,106021 | 0,226172 | +11,5238 | No | B00672 |
| Fissa 10 | Subito, 10 milioni | H | 0,129997 | 97,686 | 1,365 | 0,126988 | 0,106021 | 0,233010 | +5,5186 | No | B00668 |
| AR, 34 tip | Griglia ampliata | H | 0,143369 | 98,903 | 1,400 | 0,141796 | 0,050269 | 0,192064 | −4,3229 | Sì, uguale | B00662 |
| Scala diagnostica | Subito, percorso MLP prefissato | H | 0,137172 | 98,903 | 1,400 | 0,135667 | 0,050269 | 0,185935 | −0,0006 | Sì, uguale | B00666 |
| Rolling + scala | Dopo il voto, scala prefissata | H | 0,130167 | 88,706 | 3,201 | 0,115466 | 0,517364 | 0,632830 | +5,3810 | No | B00677 |
| Miscela fisse | Subito, 100 o 300 | H | 0,318903 | 98,950 | 1,226 | 0,315556 | 0,048078 | 0,363634 | −56,9866 | No | B00681 |
| Miscela rampe | Subito, 10→100 o 30→300 | H | 0,154276 | 98,922 | 1,378 | 0,152612 | 0,049396 | 0,202009 | −11,0871 | No | B00682 |
| Altra miscela | Subito, 3→30 o 30→300 | H | 0,151853 | 98,924 | 1,380 | 0,150218 | 0,049312 | 0,199529 | −9,6682 | No | B00684 |
| Scala a pari target | Subito, calendario prefissato | H | 0,130126 | 98,903 | 1,400 | 0,128698 | 0,050269 | 0,178967 | +5,4140 | Sì, uguale | B00685 |
| Scala minimo J | Subito, calendario prefissato | H | 0,137177 | 99,719 | 1,379 | 0,136791 | 0,012871 | 0,149662 | −0,0040 | No | B00686 |

**Una scala prefissata costa meno di Bellman AR a pari servizio simulato.** Scelta tra 65.780 sequenze non decrescenti in validazione, `open_exact` offre 3.191.935 → 20.752.041 → 20.752.041 → 20.752.041 → 134.917.278 wei/gas. Paga 0,130126 per incluso a identico servizio simulato di AR. Il valutatore raggruppa offerte diverse entro le stesse fasce. L’identità del servizio dipende da queste fasce. [Scelta delle scale](../../../outputs/control_exp/e2e_validation/open_loop/selection.json) · [Griglia](../../../outputs/control_exp/e2e_validation/open_loop/validation_grid.parquet)

La miscela 10→100 o 30→300 è quella di B1. La validazione precedente non aveva un margine di equivalenza, quindi conserva il suo scarto residuo. In B1 cambia il riferimento e si applicano le due tolleranze fissate per quello studio. La miscela con la 3→30 ha invece composizione e peso diversi (B00682, B00684, B66939).

### B6 · Laurent, Brotcorne e Fortz adattato a EIP-1559

**H esterno, P50 legacy, rialzi Bellman immediati.** Laurent invia subito e tiene la minima tip intera che soddisfa il target α secondo la sua coda, stimata su 100 finestre storiche chiuse. La versione calibrata corregge la probabilità con una logistica monotona sulle offerte firmate. **α è un obiettivo interno.** L’inclusione in tabella viene dal valutatore comune esterno. [Benchmark](../report_benchmark_laurent.md) · [Metodo](../benchmark_laurent_metodo_e_dati.md)

| Policy | Invio e tip | Scenario | Costo/incl. | Incl. % | Att. | Spesa | Pen. | J | Δ B % | Pari? | ID |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Bellman AR** | Controllo completo | H | 0,137171 | 98,903 | 1,400 | 0,135666 | 0,050269 | 0,185935 | rif. | Rif. | B66604 |
| MLP 32×4 | Controllo completo | H | 0,137172 | 98,903 | 1,400 | 0,135667 | 0,050269 | 0,185935 | −0,0006 | Sì, uguale | B66607 |
| KAIROS + P50 | Rolling, legacy, fissa | H | 0,320335 | 87,473 | 3,193 | 0,280206 | 0,573853 | 0,854059 | −57,1788 | No | B66619 |
| AR senza rialzi | Prima tip mantenuta | H | 0,129996 | 97,686 | 1,365 | 0,126987 | 0,106021 | 0,233009 | +5,5194 | No | B66602 |
| Laurent 80% | Subito, tip minima fissa | H | 0,119364 | 88,154 | 1,629 | 0,105224 | 0,542657 | 0,647881 | +14,9187 | No | B66610 |
| Laurent 90% | Subito, tip minima fissa | H | 0,119528 | 89,029 | 1,614 | 0,106415 | 0,502551 | 0,608966 | +14,7610 | No | B66611 |
| Laurent 95% | Subito, tip minima fissa | H | 0,119561 | 89,263 | 1,610 | 0,106724 | 0,491854 | 0,598578 | +14,7289 | No | B66612 |
| Laurent 99% | Subito, tip minima fissa | H | 0,119993 | 89,956 | 1,590 | 0,107941 | 0,460098 | 0,568038 | +14,3164 | No | B66613 |
| Calibrato 80% | Subito, tip minima fissa | H | 0,119245 | 87,592 | 1,637 | 0,104448 | 0,568412 | 0,672861 | +15,0334 | No | B66614 |
| Calibrato 90% | Subito, tip minima fissa | H | 0,119578 | 89,470 | 1,605 | 0,106987 | 0,482372 | 0,589359 | +14,7125 | No | B66615 |
| Calibrato 95% | Subito, tip minima fissa | H | 0,122780 | 97,686 | 1,365 | 0,119938 | 0,106020 | 0,225958 | +11,7210 | No | B66616 |
| Calibrato 99% | Subito, tip minima fissa | H | 0,219939 | 97,986 | 1,348 | 0,215509 | 0,092266 | 0,307775 | −37,6321 | No | B66617 |

In validazione il massimo calibrato è **98,5574%** contro **99,2513%** di AR. Nessuna combinazione dei quattro α raggiunge quel target in H. Le miscele fissabili negli scenari alternativi originario, azzeramento dell’età e rango per slot restano nel CSV. Il segno del confronto di costo varia e il servizio non coincide sul replay. [Livelli di validazione](../../../outputs/control_exp/laurent_benchmark/metrics/validation/summary.csv) · [Regole di abbinamento](../../../outputs/control_exp/laurent_benchmark/metrics/validation_matching.json)

Il primo benchmark e lo studio Laurent successivo riusano le stesse quotazioni strutturali. Il passaggio da O a H riprezza le azioni. L’aggiunta sostanziale è la versione calibrata. Anche qui i pagamenti riportati per origine, per esempio 0,11994 e 0,21551 per i target calibrati 95% e 99%, diventano 0,122780 e 0,219939 per incluso (B66616–B66617).

<a id="fonti"></a>

## Fonti, riconciliazioni e controlli

### Come risalire dal numero al file

Cercare l’**ID** nel CSV corrispondente. Ogni pannello ripete il riferimento valido sul suo campione. La colonna `fonte` contiene percorsi dalla radice di KAIROS, `chiavi` specifica campi, selettori o paragrafo. I risultati sotto `outputs/` sono archivi locali ignorati da Git. Gli ID di riga rimangono gli stessi quando il Markdown ripete un riferimento. `id_config` raggruppa la stessa specifica fra campioni, semi e repliche. La numerazione identifica un inventario, senza valore di graduatoria.

- **[A_timing.csv](A_timing.csv)** contiene **653 righe e 311 configurazioni** tra regole, specifiche numeriche, diagnostiche e piani. Per 217 configurazioni compare almeno un costo su origini di mercato, comprese le validazioni e i sottocampioni. Sul campione completo da 321.066 origini ci sono 87 righe con costo, inclusi i riferimenti. La sola previsione a un passo delle fasi 7.2 e 7.6.5 è separata dai replay. Le bande sintetiche e i controlli del valore atteso non misurano il risparmio sul mercato.
- **[B_controllo.csv](B_controllo.csv)** contiene **67.343 righe e 66.408 configurazioni**. La chiave combina regola, parametri, valutatore, esecuzione e penalità usata per J. Cambiare campione o ripetere una verifica non crea un nuovo modello. **65.780** sono calendari della stessa griglia di validazione, incluse sei sequenze già presenti con un nome proprio. Restano 628 configurazioni esterne a quella griglia. Sul replay completo da 13.141 origini compaiono 463 combinazioni con esito economico, comprese le sensibilità. Sono valutazioni dello stesso mercato.
- **Griglia delle offerte.** `griglia_iloc` seleziona la riga da zero nel [Parquet di validazione](../../../outputs/control_exp/e2e_validation/open_loop/validation_grid.parquet) e nella [replica tecnica](../../../outputs/control_exp/e2e_validation/open_loop/pilot/validation_grid.parquet). Le tre colonne `pilot32_*` leggono allo stesso indice inclusione, spesa e J sul prefisso di 32 origini. Per le righe fuori griglia questi campi sono n.d. Per 65.774 sequenze la griglia salva solo aggregati e manca la distribuzione temporale richiesta per l’attesa. I sei percorsi già valutati separatamente usano i rispettivi microdati. `open_at_least` e `open_exact` scelgono la stessa sequenza. [Selezione](../../../outputs/control_exp/e2e_validation/open_loop/selection.json)
- **Dati mancanti.** In A un IC mancante indica che manca il contrasto assoluto con rolling, o che la riga è il riferimento. Le colonne a tre giorni si compilano soltanto quando il contrasto è archiviato. Nei confronti sintetici, nei controlli parziali e nelle configurazioni escluse dai replay, n.d. indica che la grandezza non è definita o non è ricostruibile. I motivi specifici sono in `stato`, `ic_base`, `ruolo` o `note`. In B le righe senza Bellman comune, il pilot e le sole quotazioni non attestano parità di servizio. `ripresa_di` è valorizzato solo per i raccordi tra studi. I CSV usano la virgola come separatore e il punto decimale.

**Il pilot di fase 7.5 è separato dai benchmark.** Il gruppo `fase 7.5` usa il mercato Student-t simulato e le due curve interne sul 19 luglio. Il riferimento è il costo simulato con terminale M. Solo tre origini sono usate per i confronti ordinari e una per le sensibilità. La selezione della tip fissa usa 2.000 percorsi per origine e il confronto finale 20.000. Le righe di sola selezione e confronto delle fisse non archiviano l’attesa. [Impostazioni](../../../outputs/control_exp/mempool_pilot/2026-07-19/phase7_5/configuration.json) · [Confronti](../../../outputs/control_exp/mempool_pilot/2026-07-19/phase7_5/fixed_tip_comparison.csv)

### Fonti che sembrano discordare

1. **Costo e metrica.** Prevalgono gli offset interi e le cinque fee sulla stessa chiave, poi le tabelle non arrotondate. Il rapporto delle medie e la media delle percentuali individuali restano distinti. Anche con lo stesso nome, la Student-t a 512 traiettorie e la quadratura a 128 hanno decisioni proprie (A179, A228). La prima rete a prototipi con regola *hit*, il Bellman a pesi fissi e la MLP sequenziale rispondono a domande diverse.
2. **P50 e valutatore.** Con H si passa da 87,473% per il P50 legacy a 88,769% per il P50 gas (B66937–B66938). Con O il legacy raggiunge 81,341% (B66961). La base al submit non consente di ricostruire la spesa se l’inclusione avviene oltre quel blocco. Il costo per incluso, la spesa per origine e J hanno denominatori o componenti differenti.
3. **M5.** Il vecchio [audit del solver](../audit_bellman_completo.md) riporta 5,7027053209169. Prevalgono la [configurazione 7.5](../../../outputs/control_exp/mempool_pilot/2026-07-19/phase7_5/configuration.json), μ + 5σ e `M_wei` nei [record dei candidati](../../../outputs/control_exp/full_control/test/origins.parquet). Il valore è **5,702707320916889 gwei/gas**, 2.000 wei/gas in più. In Laurent si possono ottimizzare le azioni a M3 o M5 e valutarle a M4 comune. Negli altri pannelli il CSV riporta la penalità effettiva di scoring.
4. **Studio, sensibilità, audit.** La nuova curva di sopravvivenza modifica il valutatore, Laurent calibrato modifica la quotazione, `full_control` ricalcola le azioni dei due encoder. `version_validation` conserva le azioni e cambia la disponibilità delle versioni. `execution_audit` riconcilia gli stessi conti e valuta l’ammissibilità. Le 23 righe istantanee già presenti sono accorpate. I 120 raccordi di controllo tra serie conservano gli ID della configurazione e collegano la riga precedente per rendere leggibile ogni contrasto. [Inventario delle serie](../audit_replay_candidati.md) · [Manifest candidati](../../../outputs/control_exp/full_control/manifest.json) · [Manifest versioni](../../../outputs/control_exp/version_validation/manifest.json) · [Manifest audit](../../../outputs/control_exp/execution_audit/manifest.json)
5. **Hash osservati e origini simulate.** La [prima verifica Laurent](../audit_laurent_brotcorne_fortz.md) riporta 4.319 hash e 4.310 esiti risolti. La [verifica successiva](../benchmark_laurent_metodo_e_dati.md) usa 4.318 hash, 4.314 risolti, compresi cinque nonce consumati da una versione alternativa. Per la calibrazione aggiornata prevale il [registro successivo](../../../outputs/control_exp/laurent_benchmark/inputs/factual_predictions.parquet), che registra il motivo dell’esito. La prima aggregazione non permette di attribuire con certezza lo scarto di una riga a uno specifico hash. Entrambe le tavole economiche mantengono le 13.141 origini comuni.

### Controllo indipendente sui dati archiviati

- **Timing.** Per ciascuna origine è stato indicizzato il vettore `fees` con `activity_offset − 1` e `kairos_offset − 1`, confrontando l’offset con il primo argmin. Somme delle fee scelte, rispettivamente **56.448.758.581.200** e **56.453.278.433.421**. Dividendo la differenza per 321.066 si ritrova il Δ di A1. I prezzi e le quattro decisioni delle prime 21.529 origini coincidono anche con il [dry run](../../../outputs/control_exp/timing_confirmation/dry_run_e16219b781ef/origins.parquet). [Microdati storici](../../../outputs/control_exp/predictive_error/testing/evidence.npz) · [Aggregati](../../../outputs/control_exp/predictive_error/cost.csv)
- **Controllo.** Per ogni origine e slot j, la massa di prima inclusione è il rischio condizionale `p_j` moltiplicato per le sopravvivenze precedenti. È stata confrontata con `inc_j` e usata per pesare `base_wei_j + q_j` e l’indice j. Sul replay H, MLP e rolling gas hanno masse **12.996,796547** e **11.665,165603**. Le rispettive somme di slot pesati sono 18.194,531111 e 37.070,382663. I rapporti restituiscono 1,399924 e 3,177870 blocchi. Le somme dei pagamenti attesi sono 1.782,795976 e 2.620,756686 gwei/gas. La divisione per le rispettive masse dà i costi per incluso di B1. [Microdati, evaluator=history, policy=base e rolling_p50](../../../outputs/control_exp/full_control/test/origins.parquet) · [Frontiera](../../../outputs/control_exp/full_control/test/frontier.csv)
- **Versioni.** Le masse per versione attribuiscono al vincitore il proprio prezzo. L’[audit dei rialzi](../report_rialzi_eseguibili.md) ricontrolla i 328.525 conti sulle cinque policy elementari e sui cinque scenari. La miscela combina le masse e le spese prima di dividere. [Masse per hash](../../../outputs/control_exp/version_validation/replay/test/version_masses.parquet) · [Replica dei conti](../../../outputs/control_exp/execution_audit/scenarios.csv)

### Che cosa manca per passare alla rete reale

**Rialzo deciso, ammesso dal nodo e disponibile in tempo sono tre eventi distinti.** I 15 rialzi del menu superano il solo requisito sulla tip nello scenario Geth documentato. Mancano fee cap firmati, percorso e risposta del nodo. Fra 19 rialzi comparabili di terzi su 18 nonce, un nuovo hash ha una conferma canonica nel figlio, a prezzi diversi. Nessun rialzo prescritto è coperto. I 35 casi del vecchio audit includono 33 vincitori già entrati al primo cutoff che vede il rialzo. I due ancora pendenti hanno cap stretto. Le prove disponibili non identificano la probabilità di eseguire le azioni simulate. [Menu](../../../outputs/control_exp/execution_audit/menu.csv) · [Ammissione](../../../outputs/control_exp/execution_audit/admission.csv) · [Storie precedenti](../../../outputs/control_exp/version_validation/verification/previous_35.csv)

Il [pilot documentato](../pilot_rialzi_eseguibili.md) richiede tempi sincronizzati di decisione, invio, ricezione e ammissione al nodo, disponibilità al costruttore, coppie di cap e identità delle versioni sullo stesso nonce, collegate al blocco canonico e alla ricevuta. La prima verifica riguarda il rialzo **10.000.000 → 20.752.041** e le due rampe della miscela. La conferma del timing richiede separatamente il Corpus finalizzato della finestra prevista. [Roadmap](../roadmap_controllo_ottimo_mempool.md) · [Handoff](../handoff_2026_12_09_timing_e_inclusione.md)
