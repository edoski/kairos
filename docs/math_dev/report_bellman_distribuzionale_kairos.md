# Bellman distribuzionale per il timing delle transazioni Ethereum

**Risultato retrospettivo · 10 dicembre 2026.** Sulle 321.066 origini storiche il candidato selezionato esclusivamente in validation costa **175,846 Mwei/gas**, contro **175,831** per KAIROS rolling e **176,439** per il precedente Bellman. Il delta del candidato meno KAIROS è **+15.444 wei/gas**, IC 95% giornaliero **[−50.067, +82.228]**. Il nuovo metodo recupera **592.416 wei/gas**, pari al **97,46%** del divario precedente sullo stesso periodo. Il costo osservato più basso resta quello di KAIROS. L’intervallo comprende un vantaggio e uno svantaggio economico del candidato. La conferma indipendente resta fissata a gennaio–febbraio 2027. [Confronti appaiati](../../outputs/control_exp/distributional_bellman/paired_testing.csv) · [Manifesto verificato dal replay](../../outputs/control_exp/distributional_bellman/replay_testing.json)

| Test storico sulle stesse origini | Costo Mwei/gas | Risparmio medio % | Primo minimo % | Regret Mwei/gas | Quote degli offset da 1 a 5, % |
|---|---:|---:|---:|---:|---|
| KAIROS rolling pubblicato | **175,830759** | 2,09788 | 42,471 | **5,547737** | 22,81 / 16,47 / 15,19 / 15,36 / 30,17 |
| Bellman precedente, 32 prototipi e 4 fasce | 176,438619 | 1,76648 | 41,902 | 6,155597 | 21,75 / 9,82 / 9,42 / 15,47 / 43,54 |
| **Nuovo Bellman sequenziale** | 175,846203 | **2,09991** | **43,624** | 5,563181 | 20,54 / 15,45 / 13,94 / 14,15 / 35,92 |

Un Mwei equivale a un milione di wei. L’invio immediato costa in media 180,142515 Mwei/gas e il minimo ex post 170,283022. Il risparmio è la media delle percentuali per origine. L’accuracy sale di **1,152 punti** rispetto a KAIROS, IC 95% **[+0,758, +1,549]**. Il delta di risparmio relativo è +0,00203 punti [−0,05029, +0,05369]. Una decisione corretta pesa uno nell’accuracy, mentre il costo assoluto dà maggior peso agli errori su blocchi costosi. Il regret assoluto sottrae a entrambi lo stesso costo dell’oracolo, quindi il suo delta coincide con il delta di costo. Il miglioramento rispetto al Bellman precedente è **−592.416 wei/gas [−705.951, −483.946]**. Il confronto delle baseline riproduce **+607.860 wei/gas [+490.991, +735.186]**. [Metriche storiche complete](../../outputs/control_exp/distributional_bellman/scores_testing.csv)

## Domanda, coorti e informazione

Misuriamo quanto costa scegliere il blocco di invio con inclusione garantita, priority fee zero e cinque opportunità. Per un parent chiuso al blocco $h$ la prima opportunità ha prezzo $B_{h+1}$, già determinato dall’header del parent. Le quattro fullness $2g/L$ di $h+1,\ldots,h+4$ determinano i quattro aggiornamenti successivi, con il gas target intero $\lfloor L/2\rfloor$. La ricorsione è $V_1(s)=B_{\rm next}(s)$ e $V_k(s)=\min\{B_{\rm next}(s),E[V_{k-1}(S')\mid s]\}$. Si invia in parità e obbligatoriamente a $h+5$. La possibilità di fermarsi in un nodo dipende dal prefisso osservato. Nel replay ciascuna azione paga la base fee intera effettiva del blocco scelto. L’accuracy richiede il **primo** minimo sui cinque interi. [Specifica di Alessio](math_correction.md) · [Audit delle convenzioni del paper](audit_policy_timing_bellman.md)

| Ruolo | Parent iniziale e finale, inclusi | Origini | Date UTC dei parent |
|---|---|---:|---|
| Training | 23.936.094–25.118.158 | 1.182.065 | 3 dicembre 2025–17 maggio 2026 |
| Validation | 25.118.359–25.268.763 | 150.405 | 18 maggio–7 giugno 2026 |
| Test storico | 25.268.964–25.590.029 | 321.066 | 8 giugno–22 luglio 2026 |

Il Corpus Blockweaver di Ethereum è quello pubblicato con KAIROS. I 200 parent esclusi fra ruoli proteggono sia la storia delle feature sia i target. Il training stima pesi, centroidi, donatori, soglie e kernel. Tutta la selezione usa la somma dei costi interi sulle 150.405 origini comuni di validation, equivalente alla media richiesta. In caso di parità completa è prefissato l’ordine alfabetico degli identificatori. Il costo sopra l’oracolo in percentuale resta una misura diagnostica. Per gli Study KAIROS nativi continua a valere il criterio del glossario. Il nuovo esperimento vive nella directory di ricerca. [Finestre verificate](../../outputs/control_exp/paper_timing/paper_cohorts.csv) · [Glossario](../CONTEXT.md) · [Autorità del Corpus](../adr/0009-blockweaver-dataset-authority.md)

## Cosa hanno isolato le ablation

| Prova su tutta la validation | Costo medio Mwei/gas | Risparmio medio % | Primo minimo % |
|---|---:|---:|---:|
| 32 prototipi, 4 fasce uniformi | 272,563050 | 1,71103 | 42,204 |
| Stessi pesi e donatori, 8 fasce | 272,360690 | 1,79590 | 43,016 |
| Stessi pesi e donatori, 16 fasce | 272,231174 | 1,83695 | 43,572 |
| Stessi pesi e donatori, 32 fasce | 272,236269 | 1,82655 | 43,506 |
| 64 prototipi, 8 fasce | 272,254641 | 1,82281 | 42,937 |
| 128 prototipi, 8 fasce | 272,264792 | 1,82793 | 42,989 |
| 64 prototipi, 16 fasce | 272,177484 | 1,85464 | 43,422 |
| 64 prototipi, 16 fasce, donatori condizionati alla volatilità | 272,171385 | 1,86560 | 43,314 |
| 64 prototipi, 16 fasce, loss economica | 272,134436 | 1,85304 | 43,795 |
| Kernel sequenziale a 128 stati, rete originale a 32 prototipi | 271,764962 | 2,02759 | 43,962 |
| Stesso kernel con rete economica a 32 prototipi | 271,716120 | 2,02811 | 44,043 |
| Stesso kernel con rete probabilistica a 64 prototipi | 271,729201 | 2,03999 | 44,021 |
| **Rete probabilistica a 64 prototipi, kernel per prezzo iniziale** | **271,704981** | **2,04840** | **44,022** |
| KAIROS rolling pubblicato | 271,705076 | 2,05298 | 42,701 |

**Risoluzione e copertura.** Le otto fasce risparmiano 202.361 wei/gas sulle quattro, IC 95% da 111.735 a 324.292 wei/gas risparmiati. Le sedici fasce risparmiano altri 129.516, IC da 65.613 a 227.642. Il valore ottimo previsto dalla legge diminuisce al raffinare della partizione annidata. Il costo su dati reali smette di migliorare a 32 fasce, dove i prefissi con pochi donatori rendono le stime più instabili. Gli intervalli per quantili e il raggruppamento regolarizzato dei figli rari a 32 donatori sono stati provati sullo stesso training. [Fasce, copertura, calibrazione, errore e tempi](distributional_tree.md)

**Capacità della legge.** Ciascuno dei 32, 64 o 128 prototipi rappresenta un cluster di traiettorie storiche con ampiezze e dipendenza temporale proprie. A otto fasce, 64 prototipi risparmiano 106.049 wei/gas rispetto a 32. Passare a 128 migliora leggermente la CRPS a un blocco ma peggiora di 10.152 wei/gas il costo. Il modello a 128 sovrastima ancora la dispersione e l’anticorrelazione fra passi adiacenti. Una seconda miscela di donatori per volatilità recente riduce la varianza prevista, con effetto economico incerto. [Campioni, protocollo, CRPS, copertura, covarianze e ablation per capacità](distributional_capacity.md)

**Integrazione Monte Carlo.** Ogni simulazione seleziona un cluster secondo il prior dell’origine, quindi un donatore condizionato. I quattro passi di uno stesso donatore rimangono insieme. Il tensore di cammini alimenta una ricorsione sui prefissi e gli interi di gas del donatore aggiornano i prezzi dall’ancora reale. A pesi invariati, passando da 256 a 16.384 cammini, l’errore assoluto medio della radice scende da 2,094 a 0,128 Mwei/gas rispetto all’albero proiettato esatto nella medesima convenzione. Il disaccordo degli offset scende dal 41,0% al 7,48%. La verifica con trasporto intero di **tutti** i donatori su 12 origini trova uno scarto massimo di 1,096 wei/gas e gli stessi offset. Il replay finale usa integrazione deterministica. La copertura Monte Carlo limitata e la qualità della distribuzione appresa hanno cause e misure distinte. [Quattro numerosità, tre semi, tempi, memoria ed enumerazione](distributional_tree.md)

**Allenamento economico.** Alla loss probabilistica abbiamo affiancato il costo realizzato di una policy di arresto morbida, con la decisione al nodo calcolata prima di osservare il target. I controlli comprendono la loss originaria, il medesimo fine-tuning con λ zero e la loss pesata per il prezzo già noto. La migliore variante del reticolo, λ=4 e temperatura relativa 0,005, migliora il controllo a parità di fine-tuning di 37.052 wei/gas nella combinazione 64 × 16. L’IC giornaliero include zero. Il quartile di prezzo più alto spiega 35.369 wei/gas di quella riduzione. Il confronto operativo usa sempre la scelta hard di Alessio. La rete probabilistica con loss originaria entra nella configurazione finale. [Formule, temperature, ablation delle loss e calibrazione](distributional_economic.md)

La [classifica completa delle 28 configurazioni](../../outputs/control_exp/distributional_bellman/validation_ranking.csv) riporta costo, risparmio, accuracy, regret, errore relativo sull’oracolo, costo atteso e tutte le frequenze di offset. Le repliche Monte Carlo misurano il solver su pannelli comuni. Il seme più favorevole non entra nella selezione.

## Perché una legge sequenziale

Con un prior fissato all’origine il donatore rivela progressivamente la fullness. Un’attesa reale rende disponibili anche timestamp, conteggio delle transazioni e statistiche delle tip del nuovo parent. Per modellare il loro contenuto informativo dentro l’aspettativa abbiamo stimato una legge congiunta per la prossima fullness e il prossimo **stato di previsione**. Anche sotto questa legge la decisione dipende soltanto da informazioni acquisite al parent corrente. Le tip osservate sono feature di mercato. La priority pagata dalla transazione simulata è sempre zero. Il confronto fra le due leggi comprende il diverso aggiornamento dell’informazione.

1. Dai 20 blocchi chiusi e dalle feature di calendario, la rete stima i pesi dei cluster. Combinando le medie dei donatori si ottengono due segnali disponibili al parent, la media prevista di fullness a un passo e la media delle previsioni ai passi due, tre e quattro. Le alternative iniziali usano 16 o 32 fasce del primo segnale, o 32 fasce seguite da quattro quantili del secondo segnale entro la prima fascia. I quantili bilanciano i campioni di training.
2. La variante finale suddivide il training per quartili del prezzo immediato in wei/gas. Le soglie sono 40.966.708, 88.980.431 e 189.159.886. Ogni kernel ha 32 × 4 stati con 2.308–2.309 transizioni di training per stato. Ad ogni origine il prezzo noto determina il kernel per tutto l’episodio. Dopo un’attesa si aggiorna lo stato di previsione nella medesima partizione. Questa ipotesi tratta il regime iniziale come informativo per cinque opportunità.
3. Per ogni passaggio di training dal parent $t$ a $t+1$ si contano insieme lo stato successivo e la fascia di fullness del figlio. Le 32 fasce di gas usano ciascuna una coppia intera gas usato/gas limit di training, scelta per prossimità alla fullness media nella fascia. Ogni arco porta così una probabilità e una coppia di interi. Durante la pianificazione si somma sui possibili archi futuri. Durante il replay l’header effettivamente chiuso fornisce il nuovo stato e il prezzo della prossima opportunità.
4. Questa è un’approssimazione statistica di Markov su uno stato compresso. I segnali usati per stimare le transizioni di training provengono da una rete addestrata sul medesimo training. Il replay di validation e quello storico usano periodi successivi. La legge non genera un header completo. È sufficiente generare congiuntamente le variabili necessarie alla ricorsione successiva. [Encoder e solver](../../experiments/math_exp/control_exp/distributional_bellman/sequential.py) · [Kernel per regime iniziale](../../experiments/math_exp/control_exp/distributional_bellman/combination.py)

**Prezzi e precisione.** Per un arco con target intero $T=\lfloor L/2\rfloor$ e gas $g$, il fattore senza arrotondamento è $f=1+(g-T)/(8T)$. La funzione intera Ethereum differisce da $bf$ di al massimo un wei per aggiornamento, incluso l’incremento minimo unitario. Su $d$ aggiornamenti l’errore di prezzo è al più $\sum_{i=0}^{d-1}f_{\max}^i$. Si può applicare lo stesso accoppiamento a ogni politica e quindi anche ai valori ottimi. Il solver integra in anticipo il valore omogeneo per stato. Alla decisione confronta il margine con il limite d’errore, aggiungendo $10^{-12}b$ per il calcolo flottante. Se il segno è ambiguo risolve il sottoalbero con la formula intera a partire dal prezzo effettivo. Gli offset sono così verificati rispetto alla legge discreta. Il valore atteso riportato nei casi certificati conserva l’errore limitato, inferiore a cinque wei per i quattro aggiornamenti. L’incertezza della legge appresa può essere molto maggiore. [Test enumerabile delle transizioni e delle parità](../../tests/test_distributional_sequential.py)

**Controllo probabilistico del vincitore.** In validation la CRPS ai quattro passi è 0,2100, 0,2260, 0,2275 e 0,2280. Gli RMSE sono 0,3794, 0,4050, 0,4071 e 0,4078. La media prevista sottostima la fullness rispettivamente di 0,0121, 0,0097, 0,0074 e 0,0054. Gli intervalli predittivi fra 5° e 95° percentile coprono il 90,24%, 91,60%, 91,97% e 92,31% delle osservazioni. La copertura comprende la discretizzazione delle masse e non garantisce calibrazione in ciascun regime. Nel primo quartile di prezzo ci sono soltanto 98 origini di validation. A un passo la CRPS dei donatori a 64 cluster è leggermente migliore, 0,2091. La scelta economica beneficia anche di come si aggiorna lo stato dopo un’attesa. [Previsioni per orizzonte e regime](../../outputs/control_exp/distributional_bellman/combination_64_price_forecast.csv) · [Dipendenza fra passi](../../outputs/control_exp/distributional_bellman/combination_64_price_dependence.csv)

**Risorse e ripetibilità numerica.** Il fit delle reti a 64 e 128 prototipi ha richiesto rispettivamente 20,2 e 23,7 secondi locali, oltre a circa 1,2 s di preparazione comune. Per il kernel vincitore, nella corsa archiviata il calcolo condiviso dei segnali di training e validation ha richiesto 1,79 s, la stima dei quattro kernel 1,08 s e l’applicazione della policy alle origini di validation 0,19 s. Il massimo RSS cumulato del processo è stato 952 MB decimali. Questi tempi dipendono da macchina, librerie native e concorrenza. La simulazione indipendente del kernel vincitore su 128 origini, con 16.384 cammini per origine, trova un costo medio della policy di 10.023 wei/gas superiore al valore deterministico, con errore standard Monte Carlo medio per replica di 18.858 wei/gas. [Tempi della combinazione finale](../../outputs/control_exp/distributional_bellman/combination_64_price_resources.csv) · [Controllo Monte Carlo della policy congelata](../../outputs/control_exp/distributional_bellman/sequential_mc_validation.csv)

**Entità del segnale di validation.** Il delta vincitore meno KAIROS è −95 wei/gas, IC 95% da −63.674 a +72.118. Le tre settimane hanno differenze medie di −5.375, −2.300 e +7.428 wei/gas. La diversa ponderazione per livello di prezzo porta a un risparmio medio percentuale di 2,04840% per il vincitore e 2,05298% per KAIROS. Queste piccole differenze, osservate nella finestra usata per la scelta, non costituiscono evidenza indipendente di superiorità. [Confronti appaiati di validation](../../outputs/control_exp/distributional_bellman/paired_validation.csv) · [Settimane](../../outputs/control_exp/distributional_bellman/weeks_validation.csv)

## Dove resta il divario storico

Le soglie di **analisi** dei prezzi riproducono il precedente report, prendendo un parent di training ogni tre. I tagli sono 40.964.767,25, 88.950.967,50 e 189.167.372,75 wei/gas. Le soglie **interne al kernel** sono invece stimate su tutti i parent di training. Nella tabella, il contributo è la somma delle differenze del quartile divisa per tutte le 321.066 origini. Le quattro righe si sommano al delta complessivo, a meno dell’arrotondamento.

| Prezzo iniziale secondo il training | Origini storiche | Nuovo meno KAIROS, wei/gas nella fascia | Contributo al delta complessivo | Contributo del precedente Bellman |
|---|---:|---:|---:|---:|
| Q1 | 5.827 | −191.753 | −3.480 | −1.762 |
| Q2 | 97.765 | −42.940 | −13.075 | +50.641 |
| Q3 | 147.171 | +70.772 | +32.441 | +243.887 |
| Q4, più costoso | 70.303 | −2.016 | −441 | +315.093 |

La fascia alta spiegava oltre metà dei +607.860 wei/gas del Bellman precedente. Ora il suo contributo è vicino allo zero. Lo scarto residuo si concentra nel terzo quartile, che rappresenta circa il 46% delle origini. La scomposizione è descrittiva. Include l’effetto congiunto di rete, aggiornamento informativo e kernel. Per i terzili di fullness del parent, il delta medio rispetto a KAIROS è +116.406, +15.258 e −76.403 wei/gas da bassa ad alta fullness. [Regimi di prezzo](../../outputs/control_exp/distributional_bellman/price_testing.csv) · [Regimi di fullness](../../outputs/control_exp/distributional_bellman/fullness_testing.csv)

**Sensibilità al calendario.** Il candidato costa meno di KAIROS in 23 giorni su 45 e meno del Bellman precedente in 44 su 45. Nelle prime quattro settimane i delta rispetto a KAIROS sono −64.061, −56.635, −12.108 e −171.494 wei/gas. Seguono +55.535, +277.409 e +177.131 nell’ultimo segmento di tre giorni. Includiamo anche il giorno parziale al bordo della coorte. Con bootstrap circolare di blocchi di tre giorni l’IC del delta primario diventa [−64.763, +102.380] wei/gas. Gli intervalli mantengono le politiche fisse, le osservazioni appaiate e i pesi per origine. Non correggono per i confronti multipli effettuati nello sviluppo né per il riutilizzo storico di questo periodo da parte del progetto. [Settimane](../../outputs/control_exp/distributional_bellman/weeks_testing.csv) · [Giorni](../../outputs/control_exp/distributional_bellman/daily_testing.csv) · [Intervalli](../../outputs/control_exp/distributional_bellman/paired_testing.csv)

**Errore del modello e del solver.** Il costo atteso all’origine per il vincitore è 175,727949 Mwei/gas, circa 118.254 wei/gas sotto il realizzato storico. Nessuna decisione visitata nelle due coorti ha richiesto la ricorsione intera di ripiego per il vincitore. La precisione numerica dei segni lascia quindi un errore economicamente osservabile nella previsione delle transizioni. Sul test, la CRPS passa da 0,2206 a un passo a 0,2391 a quattro, con RMSE da 0,3978 a 0,4263. La copertura dell’intervallo centrale al 90% va dall’89,87% al 91,86%. La discretizzazione delle coppie di gas, l’approssimazione di Markov nei due segnali e la stabilità del regime di prezzo lungo l’episodio contribuiscono ai limiti del modello. [Diagnostica storica per i quattro passi](../../outputs/control_exp/distributional_bellman/forecast_testing.csv) · [Momenti congiunti](../../outputs/control_exp/distributional_bellman/dependence_testing.csv) · [Offset e prezzi per origine](../../outputs/control_exp/distributional_bellman/decisions_testing.parquet)

**Interpretazione.** La nuova legge recupera quasi tutto il precedente divario sul periodo già conosciuto. Il miglioramento dell’accuracy sopravvive al replay e il confronto primario dei costi rimane incerto. L’intervallo che comprende zero non stabilisce equivalenza. Per un risultato indipendente servono i 45 giorni già fissati, con la stessa politica, le stesse unità, la stessa regola di parità e le stesse condizioni di inclusione.

## Riproduzione e verifiche

Il notebook apre gli artefatti locali e riconcilia costi e scelte con le cinque fee. Per rifare l’intero training, usare una copia separata del progetto con Corpus, asset e output storici, lasciando inizialmente vuota la nuova directory `outputs/control_exp/distributional_bellman/`. I tempi, la data di freeze e i byte di alcuni formati serializzati possono cambiare fra esecuzioni. Il freeze identifica esattamente il singolo fit. Per ripetere l’inferenza dei pesi qui consegnati bastano gli ultimi due comandi di replay. I comandi vanno eseguiti dalla radice con la venv Python 3.11 del progetto e l’ambiente scikit-learn 1.7.1 configurato. [Notebook eseguito](../../experiments/math_exp/control_exp/distributional_bellman/study.ipynb) · [Manifesto dei 109 file congelati](../../outputs/control_exp/distributional_bellman/selection.json)

```bash
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
export KAIROS_SKLEARN_PYTHON=/opt/anaconda3/envs/Finance/bin/python
m=experiments.math_exp.control_exp.distributional_bellman
.venv/bin/python -m "$m.capacity" train 64 128
.venv/bin/python -m "$m.tree_validation" resolution
.venv/bin/python -m "$m.tree_validation" mc
.venv/bin/python -m "$m.capacity" validation 32 64 128 --bins 8
.venv/bin/python -m "$m.capacity" validation 64 --bins 16
.venv/bin/python -m "$m.capacity_conditional" --clusters 64 --bins 8
.venv/bin/python -m "$m.capacity_conditional" --clusters 64 --bins 16
.venv/bin/python -m "$m.capacity_contrasts"
.venv/bin/python -m "$m.economic" train
.venv/bin/python -m "$m.economic" score
.venv/bin/python -m "$m.economic" score --bins 16 --variants original control l4_t005
.venv/bin/python -m "$m.economic" train --clusters 64 --variants control l4_t005
.venv/bin/python -m "$m.economic" score --clusters 64 --bins 16 --variants original control l4_t005
.venv/bin/python -m "$m.economic_contrasts"
.venv/bin/python -m "$m.sequential"
.venv/bin/python -m "$m.combination"
.venv/bin/python -m "$m.sequential_mc"
.venv/bin/python -m "$m.study" freeze
.venv/bin/python -m "$m.study" validation
.venv/bin/python -m "$m.study" historical
```

La selezione ha preceduto l’inferenza storica del nuovo candidato. Il replay ha verificato il calcolo intero di $B_{\rm next}$ su ogni parent raggiungibile, tutte le cinque fee, le chiavi di origine, gli offset delle quattro teste pubblicate dopo la cascata e quelli del precedente Bellman. Le azioni per origine consentono il ricalcolo indipendente dei due benchmark. Ruff e Vulture al 90% hanno completato i controlli sui moduli aggiunti. Nella venv la suite ha superato 275 test con due skip per scikit-learn. I due test sono passati nell’ambiente Finance con backend sequenziale. In una prima esecuzione parallela il test preesistente della foresta ha fallito l’uguaglianza bit per bit fra probabilità prima e dopo pickle. La foresta non partecipa al vincitore né ai due benchmark.

Il [protocollo indipendente](protocollo_bellman_distribuzionale_2027.md) fissa la conferma sui parent UTC del **1° gennaio–14 febbraio 2027**. Il nuovo confronto e quello già congelato per il precedente Bellman conservano i propri criteri. Il regime attivo della priority fee e le finestre finali mempool restano riservati.
