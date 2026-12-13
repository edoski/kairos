# Raffinamento della legge di transizione del Bellman sequenziale

**KAIROS rolling conserva il costo medio più basso nel replay storico.** Su 321.066 origini il nuovo Bellman `q64x4` costa 175.845.997,934 wei/gas, contro 175.830.758,889 per KAIROS. Il delta appaiato è **+15.239 wei/gas**, IC 95% giornaliero **[−48.416, +82.941]**. Rispetto al Bellman congelato `combination_64_price` il delta è **−205 wei/gas** [−16.622, +13.052]. Il guadagno di 5.540 wei/gas sul congelato osservato in validation si riduce a 205 nel replay. Entrambi i candidati sono congelati separatamente per il periodo indipendente. [Manifesto del nuovo candidato](../../outputs/control_exp/distributional_refinement/selection.json) · [Confronti appaiati](../../outputs/control_exp/distributional_refinement/paired_testing.csv) · [Notebook](../../experiments/math_exp/control_exp/distributional_bellman/refinement.ipynb)

## Disegno e indipendenza dei periodi

L’episodio inizia dopo un parent chiuso. L’header di quel parent determina già la base fee intera della prima opportunità. In ogni nodo il Bellman usa $V_1(s)=B_{\mathrm{next}}(s)$ e $V_k(s)=\min\{B_{\mathrm{next}}(s),\mathbb E[V_{k-1}(S')\mid s]\}$. Si invia in parità e alla quinta opportunità. Il costo è la sola base fee in wei/gas con inclusione certa e priority zero. Le cinque fee osservate servono allo scoring. La stessa deadline vale per tutti i modelli, anche dopo un’attesa. La fase attiva resta sospesa. [Modello di Alessio](math_correction.md)

I centri dei 64 prototipi, le statistiche dei donatori, la normalizzazione, le partizioni e le masse di transizione sono stimati sul training. Le varianti con encoder archiviato riusano il training originario. Il registro iniziale fissa i 29 confronti di kernel, i budget, il criterio economico e i tre confronti successivi di encoder. Il ranking usa la somma delle fee intere scelte nelle 150.405 origini di validation, equivalente al costo medio assoluto sulla coorte comune. L’eventuale parità si risolve per nome. La validation era già stata usata per lo studio del candidato precedente. Gli IC dei confronti usati per scegliere sono descrittivi. [Registro](../../outputs/control_exp/distributional_refinement/preregistration.json) · [Specifiche aggiuntive registrate prima degli score](../../outputs/control_exp/distributional_refinement/preregistration_details.json)

| Ruolo | Origini | Uso |
|---|---:|---|
| Training del candidato finale | 1.182.065 | Fit della rete e della legge, fino al 17 maggio 2026 UTC |
| Fit interno, prefisso del training | 886.548 | Nuovo fit indipendente di centri, scaler, rete a 18 epoche, donatori e kernel |
| Verifica interna, coda del training | 295.317 | Dopo 200 origini escluse, due metà contigue per la stabilità |
| Validation, 18 maggio–7 giugno | 150.405 | Selezione per costo medio e confronto fra ablation |
| Replay storico, 8 giugno–22 luglio | 321.066 | Un solo nuovo candidato dopo il freeze |
| Conferma, 1 gennaio–14 febbraio 2027 | 45 giorni UTC | Finestra indipendente riservata |

Il controllo interno ripete tutti i kernel con un encoder che non ha visto la successiva coda del training. La preregistrazione consente di combinare modifiche di famiglie diverse soltanto quando il miglior elemento della famiglia riduce il costo sia in validation sia nel segmento interno. Per una singola configurazione il criterio di selezione rimane il costo di validation. Gli encoder di fine-tuning preesistenti usano l’intero training, quindi per questa fase si confrontano sulla successiva validation. La stima del kernel finale usa gli stati di training di una rete addestrata sullo stesso periodo. [Fit del prefisso](../../experiments/math_exp/control_exp/distributional_bellman/research_prefix.py) · [Metadati del controllo interno](../../outputs/control_exp/distributional_refinement/prefix.json)

## Audit del riferimento

Tutte le celle dei quattro kernel originari e tutti gli offset di validation sono stati ricostruiti. Ogni stato sorgente dispone di 2.308–2.309 transizioni, eppure il 21,71% degli esiti congiunti a un passo osservati in validation cade in una cella assente dal training. Il test di un evento congiunto mostra che la dipendenza è informativa. Il Brier passa da 0,13649 a 0,14837 quando si moltiplicano le marginali di fullness e stato successivo. Sulla scala di fullness da 0 a 2 il bias previsto meno osservato va da −0,01214 al primo passo a −0,00538 al quarto. Nel gruppo oltre il 99° percentile del prezzo di training l’attesa di un blocco ha reso in media 44,46 Mwei/gas più del previsto, su 1.043 origini distribuite in quattro giorni.

All’origine, il costo atteso del Bellman congelato era 271,376138 Mwei/gas, il costo realizzato 271,704981. Per 4.151 origini il margine assoluto fra attendere e inviare è inferiore a 20 punti base del prezzo immediato. In quel gruppo il 46,42% delle scelte costa più dell’azione alternativa ricostruita a posteriori sulla stessa traiettoria. La quota complessiva è 31,64%. Questo confronto misura il rumore e il costo delle scelte ex post. Un decisore causale non conosce tale alternativa realizzata al momento dello stop. Il rapporto di audit contiene le visite per opportunità, il costo di arresti precoci e attese costose, la copertura degli intervalli, le transizioni rare e il drift per giorno e mese. [Audit completo delle transizioni](audit_transizioni_sequenziali.md)

## Rappresentazione e leggi messe a confronto

Le due coordinate storiche sono la previsione della prossima fullness e la media delle previsioni ai passi 2–4. A parità di 128 stati, le varianti 16×4×2 aggiungono una sola coordinata. La pendenza è metà della differenza fra quarto e secondo passo, la curvatura è la differenza seconda delle tre previsioni, la dispersione è la deviazione standard **fra le medie dei prototipi** al primo passo. Le variabili di mercato sono la deviazione standard delle ultime 12 fullness, la variazione logaritmica della base fee fra il primo e l’ultimo di quattro parent chiusi e la fullness dell’ultimo parent. Il clustering usa Lloyd su coordinate standardizzate sul training, seed 2026 e al massimo 30 iterazioni. Le partizioni per quantili sono annidate. Tutti gli aggiornamenti di stato al replay usano osservazioni già disponibili. [Feature](../../experiments/math_exp/control_exp/distributional_bellman/research_data.py) · [Partizioni e kernel](../../experiments/math_exp/control_exp/distributional_bellman/research_kernel.py)

Il kernel empirico conta congiuntamente la marca di gas e il nuovo stato. Il pooling locale aggiunge 100 o 500 pseudo-osservazioni dalla miscela dei quattro centri più vicini, pesati per l’inverso della distanza. Il pooling tra fasce di prezzo aggiunge altrettante pseudo-osservazioni dalle transizioni degli altri regimi ricodificate nelle partizioni della fascia corrente. Il modello probabilistico locale distribuisce ciascuna transizione sui quattro centri sorgente più vicini con pesi gaussiani normalizzati e conserva la coppia osservata nel figlio. I confronti includono uno, due, quattro e otto regimi e soglie ai percentili 50, 80 e 95 del prezzo anziché ai quartili.

Il confronto del prezzo aggiornabile usa due leggi con le **stesse** partizioni comuni 32×4, 16 header interi e quattro kernel di transizione. In una variante la banda rimane quella d’origine. Nell’altra, su ogni arco si calcola il prezzo intero EIP-1559 e si applica al prezzo ottenuto la stessa griglia di training. Le controimmagini intere dei confini rendono possibile la somma deterministica sul corretto regime di ciascun figlio. Cambia la legge condizionata all’informazione di mercato disponibile nel nodo. Il minimo e la deadline sono identici. Le varianti a 16, 32 e 64 fasce uniformi, a quantili e a due estremi per fascia isolano la discretizzazione dell’header. La miscela dei due estremi conserva il fattore affine medio per stato sorgente, fascia di gas e stato successivo. [Regime aggiornabile](../../experiments/math_exp/control_exp/distributional_bellman/research_price.py) · [Test per enumerazione](../../tests/test_research_price.py)

## Ablation economiche prima del freeze

Ogni riga usa tutte le 150.405 origini di validation. I delta di validation sottraggono da ciascun candidato il costo del Bellman congelato 32×4 con encoder originale. Il delta interno confronta le stesse due configurazioni rifittate sul prefisso. «Scelte diverse» conta gli offset differenti, anche quando hanno lo stesso costo. Il supporto minimo è il numero di sorgenti di training nella cella meno popolata.

| Configurazione | Costo validation Mwei/gas | Δ validation wei/gas | Δ interno wei/gas | Scelte diverse | Supporto minimo |
|---|---:|---:|---:|---:|---:|
| `frozen_refit` | 271,704981 | +0 | +0 | 0 | 2.308 |
| `q16x4` | 271,723745 | +18.764 | −169.793 | 7.184 | 4.617 |
| `q64x4` | 271,699441 | −5.540 | +23.808 | 3.516 | 1.154 |
| `q32x2` | 271,703223 | −1.758 | +55.015 | 7.707 | 4.617 |
| `q16x8` | 271,713861 | +8.880 | +122.021 | 6.327 | 2.308 |
| `q16x4x2_dispersion` | 271,713624 | +8.643 | −92.260 | 7.238 | 2.308 |
| `q16x4x2_slope` | 271,728211 | +23.229 | −119.326 | 7.138 | 2.308 |
| `q16x4x2_curvature` | 271,715549 | +10.568 | +187.700 | 7.319 | 2.308 |
| `q16x4x2_volatility` | 271,700357 | −4.624 | +9.709 | 7.860 | 2.308 |
| `q16x4x2_change` | 271,727895 | +22.914 | −29.953 | 7.182 | 2.308 |
| `q16x4x2_lag` | 271,706337 | +1.356 | +15.325 | 7.829 | 2.308 |
| `cluster_pair` | 271,724331 | +19.350 | +76.905 | 7.754 | 95 |
| `cluster_slope` | 271,748495 | +43.514 | −253.386 | 11.849 | 125 |
| `cluster_volatility` | 271,749239 | +44.258 | −154.114 | 14.498 | 124 |
| `one_regime` | 271,729201 | +24.220 | +183.762 | 6.415 | 9.234 |
| `two_regimes` | 271,718867 | +13.886 | −105.629 | 7.946 | 4.617 |
| `eight_regimes` | 271,710616 | +5.635 | +103.488 | 7.572 | 1.154 |
| `tail_regimes` | 271,711066 | +6.085 | +55.075 | 5.078 | 461 |
| `neighbors_100` | 271,704981 | +0 | −24 | 0 | 2.308 |
| `price_pool_100` | 271,704942 | −39 | −2 | 2 | 2.308 |
| `neighbors_500` | 271,705022 | +41 | −2 | 263 | 2.308 |
| `price_pool_500` | 271,705541 | +560 | +34.335 | 570 | 2.308 |
| `gas_16` | 271,704981 | +0 | +7 | 0 | 2.308 |
| `gas_64` | 271,704981 | +0 | +0 | 0 | 2.308 |
| `gas_quantiles` | 271,704383 | −598 | +7 | 669 | 2.308 |
| `joint_header` | 271,704981 | +0 | +0 | 0 | 2.308 |
| `soft_joint` | 271,719456 | +14.475 | −1.242 | 2.198 | 2.308 |
| `common_price_fixed` | 271,709137 | +4.156 | −35.956 | 6.343 | 255 |
| `common_price_dynamic` | 271,709010 | +4.029 | −35.976 | 6.364 | 255 |
| `q64x4__economic` | 271,702891 | −2.090 | — | 10.538 | 1.154 |
| `q64x4__calibrated` | 271,710919 | +5.938 | — | 4.786 | 1.154 |
| `q64x4__control` | 271,731223 | +26.241 | — | 10.789 | 1.154 |

Il passaggio da 32×4 a 64×4 dimezza il supporto per stato. Riduce il costo medio di 5.540 wei/gas in validation, con IC 95% giornaliero del delta [−19.739, +8.833]. Sul controllo interno il delta diventa +23.808 wei/gas, rispettivamente +30.457 e +17.160 nelle due metà. Anche la volatilità recente e il clustering cambiano ordine tra periodi. Fra i migliori elementi delle singole famiglie, solo il pooling tra fasce a 100 pseudo-osservazioni migliora su entrambe le coorti. Il suo guadagno di validation è 39 wei/gas. La regola registrata non genera una combinazione di due componenti.

Il regime aggiornabile migliora di 127 wei/gas sul suo controllo a partizioni comuni, ma costa 4.029 wei/gas più del Bellman congelato. Cambiare da 32 a 16 o a 64 marche uniformi, o preservare il fattore medio condizionato su ogni arco, lascia uguale il costo di validation. La precisione nel riprodurre un singolo header e la precisione nel *segno* del margine di Bellman misurano effetti diversi. I moltissimi esiti mai osservati contano attraverso una somma pesata della continuazione. Rendere più densa la legge con la miscela locale ha peggiorato il costo di 14.475 wei/gas.

Sul confronto probabilistico il costo del raddoppio di risoluzione è misurabile. Le CRPS del kernel 64×4 sono 0,20987, 0,22595, 0,22744 e 0,22799 dal primo al quarto passo. Le corrispondenti CRPS del 32×4 sono 0,20997, 0,22604, 0,22748 e 0,22802. La quota di esiti congiunti a probabilità zero sale però dal 21,71% al 54,07%. Nel 32×4 il pooling a 100 pseudo-osservazioni la abbassa al 4,60% tra stati vicini e al 7,70% tra regimi di prezzo. La diversa copertura migliora poco le decisioni di costo in questa validation. Per il confronto con regime aggiornabile, il controllo probabilistico pubblicato è a un passo, dove i due kernel coincidono. Il confronto economico copre l’intero episodio. [Diagnostiche per candidato, orizzonte e regime](../../outputs/control_exp/distributional_refinement/kernel_diagnostics/)

Il confronto degli encoder mantiene la partizione 64×4 scelta dopo le ablation del kernel. Il controllo a λ=0 e il fine-tuning a λ=4, temperatura 0,005, riprendono i checkpoint archiviati con identico punto di partenza, tre epoche, seed, batch e ordine degli esempi. La loss economica usava il surrogato differenziabile a prefissi dello studio precedente. Qui entrambi i checkpoint vengono valutati con un nuovo kernel sequenziale fittato dal training e il Bellman hard-min. La calibrazione per prezzo e volatilità modifica la temperatura dell’intero vettore di probabilità sui 64 prototipi. Il criterio di training combina il Brier su quattro orizzonti e sette soglie con 0,02 volte la log loss di classe. I pesi aggiornati rimangono una distribuzione congiunta di traiettorie. [Specifiche di fine-tuning](distributional_economic.md) · [Calibrazione fittata](../../outputs/control_exp/distributional_refinement/calibration.json)

| Encoder sul kernel 64×4 | CRPS donatori, passo 1 | CRPS, passo 4 | Brier fullness ≤1, passo 1 | Δ costo vs 64×4 originale, wei/gas |
|---|---:|---:|---:|---:|
| original | 0,209119 | 0,226823 | 0,227510 | +0 |
| control | 0,208998 | 0,226781 | 0,227433 | +31.781 |
| economic | 0,208974 | 0,226920 | 0,227339 | +3.450 |
| calibrated | 0,208742 | 0,226703 | 0,227173 | +11.478 |

Il fine-tuning economico recupera parte del costo del controllo λ=0. L’encoder originale conserva il costo più basso delle quattro varianti. La calibrazione sceglie temperatura 0,875 in sette celle su otto e 1 nell’altra. La tabella probabilistica per ogni fascia di prezzo e ogni orizzonte permette di distinguere l’effetto sulle probabilità dei donatori da quello della legge sequenziale. [Ranking completo e IC vs congelato](../../outputs/control_exp/distributional_refinement/validation_ranking.csv) · [Forecast degli encoder](../../outputs/control_exp/distributional_refinement/encoder_forecasts_validation.csv) · [Costi, tempi, copertura e offset per configurazione](../../outputs/control_exp/distributional_refinement/validation/) · [Stabilità interna per configurazione](../../outputs/control_exp/distributional_refinement/internal/)

## Confronto finale sulle decisioni per origine

In validation il nuovo Bellman costa 5.635 wei/gas in meno di KAIROS rolling, IC giornaliero 95% [−64.954, +61.984]. Il replay storico accoppia le politiche sulle stesse 321.066 origini. Per ogni parent si è riapplicata la cascata nativa KAIROS K=5,4,3,2 e si è ricalcolata la policy del Bellman congelato. Tutti gli offset dei comparatori e tutte le cinque fee coincidono con l’archivio. Il risparmio è la media per origine di 100 × (prezzo immediato − costo)/prezzo immediato. Il regret è la media della differenza dal minimo delle cinque fee intere. L’accuracy richiede l’offset del primo minimo.

| Politica | Costo medio wei/gas | Risparmio % | Primo minimo % | Regret wei/gas | Offset 1 / 2 / 3 / 4 / 5 (%) |
|---|---:|---:|---:|---:|---|
| Nuovo Bellman 64×4 | 175.845.997,934 | 2,09712 | 43,601 | 5.562.976,304 | 20,33 / 15,18 / 14,21 / 14,17 / 36,11 |
| Bellman congelato 32×4 | 175.846.202,717 | 2,09991 | 43,624 | 5.563.181,087 | 20,54 / 15,45 / 13,94 / 14,15 / 35,92 |
| KAIROS rolling originale | 175.830.758,889 | 2,09788 | 42,471 | 5.547.737,258 | 22,81 / 16,47 / 15,19 / 15,36 / 30,17 |

| Differenza appaiata di costo | Media wei/gas | IC 95% giorni UTC | IC 95% blocchi circolari di 3 giorni |
|---|---:|---:|---:|
| Nuovo Bellman 64×4 meno KAIROS rolling originale | +15.239 | [−48.416, +82.941] | [−65.284, +102.084] |
| Nuovo Bellman 64×4 meno Bellman congelato 32×4 | −205 | [−16.622, +13.052] | [−10.128, +8.365] |
| Bellman congelato 32×4 meno KAIROS rolling originale | +15.444 | [−50.067, +82.228] | [−64.763, +102.380] |

Il bootstrap percentile ricampiona con reinserimento giornate UTC intere, con 5.000 repliche e seed 2026. La somma delle differenze di ciascuna replica è divisa per il numero totale di origini estratte. La sensibilità a tre giorni conserva dipendenza temporale più lunga. Il nuovo Bellman ha costo minore di KAIROS in 25 dei 45 giorni. I delta delle settimane consecutive, inclusa l’ultima frazione, in wei/gas sono −59.022, −71.505, −21.362, −168.057, +63.238, +280.434, +186.286. [Tutti gli IC, incluso il risparmio](../../outputs/control_exp/distributional_refinement/paired_testing.csv) · [Settimane](../../outputs/control_exp/distributional_refinement/weeks_testing.csv)

| Fascia definita sul training | Origini storiche | Nuovo meno KAIROS, wei/gas | Contributo al delta complessivo | Nuovo meno congelato, wei/gas |
|---|---:|---:|---:|---:|
| Prezzo Q1 | 5.827 | −196.039 | −3.558 | −4.287 |
| Prezzo Q2 | 97.765 | −35.149 | −10.703 | +7.792 |
| Prezzo Q3 | 147.171 | +68.514 | +31.406 | −2.258 |
| Prezzo Q4 | 70.303 | −8.704 | −1.906 | −6.688 |
| Fullness T1 | 96.879 | +121.305 | +36.603 | +4.898 |
| Fullness T2 | 117.931 | +19.672 | +7.226 | +4.414 |
| Fullness T3 | 106.256 | −86.387 | −28.589 | −9.984 |

Le soglie descrittive di prezzo e fullness usano un parent di training ogni tre, come nel report precedente. I quartili interni del modello usano invece tutto il training. Ciascuna delle due partizioni riconcilia l’intero delta tramite i contributi pesati. Il dettaglio include i giorni rappresentati e gli IC giornalieri per ciascuna fascia. [IC per regime](../../outputs/control_exp/distributional_refinement/regime_intervals_testing.csv) · [Decisioni e cinque fee per origine](../../outputs/control_exp/distributional_refinement/decisions_testing.parquet) · [Score di validation](../../outputs/control_exp/distributional_refinement/scores_validation.csv)

### Perché il miglioramento economico resta piccolo

Il 64×4 cambia 8.131 offset rispetto al 32×4, il 2,53% delle origini. Costa meno in 4.096 casi, in media di 9,066 Mwei/gas, e di più in 4.035 casi, in media di 9,187 Mwei/gas. La quasi compensazione lascia il delta di −205 wei/gas. Rispetto a KAIROS i casi favorevoli sono più numerosi di quelli sfavorevoli, ma questi ultimi pesano di più. Il Bellman risparmia in 45.366 origini (8,173 Mwei/gas medi), perde in 41.085 (9,144 Mwei/gas medi) e paga la stessa fee in 234.615. Così un’accuracy superiore di 1,130 punti percentuali coesiste con un costo medio superiore. Il terzo quartile contribuisce +31.406 wei/gas al delta complessivo, compensato in parte dagli altri tre quartili. Questa scomposizione è successiva al freeze.

Il limite misurato è nella stabilità della stima della continuazione. Raddoppiare gli stati migliora di poco le marginali, dimezza il supporto per stato e fa salire al 54,07% gli esiti congiunti fuori supporto in validation. Il controllo interno già mostrava un’inversione del segno del vantaggio economico. Il pooling ripristina copertura con scarso effetto sugli stop; aumentare la precisione degli header lascia invariati gli offset del controllo. Nel test storico il costo ex ante medio del nuovo modello è 175,755 Mwei/gas, contro 175,846 realizzati. Queste misure localizzano le difficoltà nella generalizzazione della legge e nell’ampiezza economica degli errori. Non isolano una singola causa del gap e non motivano una nuova selezione sullo storico.



## Tempi, memoria e controlli

Il fit completo dell’encoder interno a 18 epoche e la rigenerazione dei suoi segnali hanno richiesto 17,36 s, con picco RSS di 1,23 GB decimali. Nella verifica ripetuta delle 32 configurazioni sulla validation la stima dei kernel ha richiesto complessivamente 70,77 s, il replay Bellman 4,20 s. I 29 confronti interni hanno richiesto 49,98 s e 7,29 s rispettivamente. Il picco RSS cumulativo del processo è stato 1,35 GB. Questi tempi escludono caricamento, hash e scoring. Le diagnostiche probabilistiche di validation su tutti i candidati hanno richiesto 99,11 s e 1,15 GB. Il replay completo di validation, inclusa la ricostruzione delle quattro teste KAIROS, ha richiesto 102,37 s e 0,97 GB. Il replay storico verificato ha richiesto 208,67 s e 1,28 GB. Le operazioni usano CPU Apple Silicon, prodotti matriciali e inferenza in batch. [Risorse del prefisso](../../outputs/control_exp/distributional_refinement/prefix.json) · [Risorse delle diagnostiche](../../outputs/control_exp/distributional_refinement/kernel_diagnostics/resources.json) · [Manifesto del replay di validation](../../outputs/control_exp/distributional_refinement/replay_validation.json)

I test sintetici confrontano il controllo con la legge originaria, verificano normalizzazione e supporto, il fattore medio condizionato delle quadrature, gli effetti della modifica degli header futuri sulla prima decisione, parità, deadline e classificazione dei confini interi del prezzo. Il regime aggiornabile è confrontato con enumerazione esplicita per due stati, tre marche, tre regimi, più fee iniziali e tutti gli orizzonti decisionali. I due segnali congelati coincidono bit per bit su tutti i parent codificati di training e validation. Un secondo fit ha riprodotto tutti gli offset dei 61 confronti di sviluppo. Le azioni della policy sono certificate dal limite dell’arrotondamento EIP-1559, con ricorsione intera nei casi ambigui. L’attesa monetaria riportata sui casi certificati conserva l’errore limitato del calcolo affine (meno di cinque wei a cinque opportunità).

La suite locale ha superato **287 test**, con due skip per l’assenza di scikit-learn nella venv. Entrambi i test sono passati separatamente nell’ambiente Finance con scikit-learn 1.7.1 e backend sequenziale. Ruff ha verificato stile e formattazione dei nuovi moduli e test. `uv run --offline --frozen vulture` ha completato il controllo al 90% senza segnalazioni. [Log della suite](../../outputs/control_exp/distributional_refinement/tests.log) · [Verifiche dei kernel](../../tests/test_research_kernel.py) · [Verifiche delle feature](../../tests/test_research_data.py)

## Riproduzione e conferma

Il freeze registra il kernel, l’encoder di partenza, il corpus, il ranking, le decisioni di sviluppo, le impronte delle dipendenze locali e il criterio di conferma. Il primo freeze conserva l’identità originale. Il notebook consegnato si può rieseguire in lettura sugli artefatti. Per ripetere i fit usare una copia separata del progetto con venv, Corpus, checkpoint e output originari, e creare una nuova directory `outputs/control_exp/distributional_refinement/` contenente inizialmente solo i due JSON di preregistrazione di questo studio. Il codice locale e gli artefatti ignorati da Git fanno parte della riproduzione. Date, tempi e byte dei fit possono variare tra esecuzioni. [Freeze 64×4](../../outputs/control_exp/distributional_refinement/selection.json) · [Freeze 32×4](../../outputs/control_exp/distributional_bellman/selection.json) · [Notebook eseguito](../../experiments/math_exp/control_exp/distributional_bellman/refinement.ipynb)

```bash
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
export KAIROS_SKLEARN_PYTHON=/opt/anaconda3/envs/Finance/bin/python
m=experiments.math_exp.control_exp.distributional_bellman
.venv/bin/python -m "$m.research_data" original
.venv/bin/python -m "$m.research_prefix"
.venv/bin/python -m "$m.research_audit"
.venv/bin/python -m "$m.research_study" kernels
.venv/bin/python -m "$m.research_data" learning
.venv/bin/python -m "$m.research_forecasts"
.venv/bin/python -m "$m.research_study" freeze
.venv/bin/python -m "$m.research_replay" validation
.venv/bin/python -m "$m.research_replay" testing
```

Per la conferma indipendente utilizzare i due candidati congelati sul medesimo Corpus Ethereum finalizzato, con UUID e digest verificati, 20 blocchi precedenti e tutti i cinque esiti dell’ultimo parent. La popolazione e la regola del confronto individuale sono quelle già registrate. Per il nuovo modello la differenza primaria è il costo medio del 64×4 meno KAIROS rolling. L’estremo superiore dell’IC 95% giornaliero deve essere strettamente negativo. Il replay del 64×4 confronta anche il 32×4 e conserva un output distinto; il protocollo originario resta disponibile per i confronti del primo freeze. Un’affermazione simultanea sui due candidati richiederebbe il controllo della molteplicità. I due IC individuali al 95% documentano i rispettivi confronti. Nessun dato del 2027 né delle finestre finali mempool è entrato nello sviluppo o nel replay storico. [Protocollo del 2027](protocollo_bellman_distribuzionale_2027.md) · [Driver del nuovo replay](../../experiments/math_exp/control_exp/distributional_bellman/research_replay.py)

```bash
.venv/bin/python -m "$m.research_replay" confirmation \
  --corpus-root "$KAIROS_CONFIRMATION_STORAGE" --corpus-id "$KAIROS_CONFIRMATION_UUID"
```
