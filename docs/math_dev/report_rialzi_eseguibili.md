# Dal rialzo deciso al rialzo eseguibile

**1. Quali rialzi sono eseguibili?** Tutti i 15 passaggi distinti del menu superano il requisito sulla tip di un pool ordinario Geth v1.15.11 al 10%. **Per nessuno si può certificare l’ammissione.** Le policy non salvano i due fee cap totali e il progetto non fissa un percorso di invio. Nei dati di terzi tutti i 19 rialzi comparabili passerebbero il controllo di prezzo se sul nodo fosse presente proprio la versione precedente. Nel campione comparabile un solo nuovo hash ha conferma canonica nel blocco successivo, a prezzi diversi da quelli richiesti.

**2. Quanto regge la convenienza di Bellman?** A servizio comparabile, Bellman risparmia sulla miscela **0,017104 gwei/gas per incluso** con sostituzione istantanea e **0,013750** con le vecchie versioni in gara. Con un blocco di ritardo, perde 0,7267 punti di inclusione rispetto alla miscela e la rampa **10→100 costa 0,000471 in meno** a identica inclusione e attesa. Il vantaggio economico fuori dal simulatore resta da dimostrare.

**3. Quale dato manca?** Servono, sullo stesso percorso e per ciascun hash, la decisione con entrambi i cap, la versione residente e l’esito di ingresso al nodo, più l’istante in cui il costruttore del blocco poteva ancora scegliere quella versione. Vanno collegati anche i casi rifiutati, le versioni perdenti e i nonce mai inclusi. Il [pilot lato fonte](pilot_rialzi_eseguibili.md) prepara il conteggio del 1° giugno–5 luglio 2026. Non è stato avviato.

[Passa / non passa / ignoto](../../outputs/control_exp/execution_audit/admission.csv) · [Tabella economica](../../outputs/control_exp/execution_audit/scenarios.csv) · [Manifest](../../outputs/control_exp/execution_audit/manifest.json) · [Comando](../../experiments/math_exp/control_exp/execution_audit/run.sh)

## Che cosa è stato verificato

| Fonte locale | Coorte o oggetto | Evidenza e limite |
|---|---|---|
| [Specifica di Alessio](math_correction.md), [solver](../../experiments/math_exp/control_exp/full_control/solver.py), [replay](../../experiments/math_exp/control_exp/full_control/replay.py) | Tipo 2, 21.000 gas, cinque opportunità, M4 = 4,58090214059545 gwei/gas | Inattivo fino al submit, poi offerta persistente, mantenimento oppure aumento. Prima inclusione assorbente. M una volta sul residuo anche se già pending. Il cap ampio è un’ipotesi economica. |
| [Microdati del controllo](../../outputs/control_exp/full_control/test/origins.parquet) e [pesi del 19 luglio](../../outputs/control_exp/full_control/validation/matching.json) | 6.566 origini del 20 e 6.575 del 21 luglio, stessi parent, cutoff e figli per ogni policy | 65.705 decisioni del ramo sopravvissuto identiche per TCN con attività e MLP sequenziale 64×4 a M4. Identici anche submit e conti primari. Resta la MLP. |
| [Archivi e RPC](../../outputs/control_exp/version_validation/histories/inventory.csv), [versioni](../../outputs/control_exp/version_validation/histories/versions.parquet) e [ordini](../../outputs/control_exp/version_validation/histories/episodes.parquet) | 16 giorni, 22.941.840 osservazioni, 133.981 nonce multiversione, 2.117 roster controllati | 2.400 vincitori multiversione verificati nel roster, 109.316 nel solo feed allineato, 22.265 ignoti. Le sei ricevute locali riguardano nonce a un solo hash. |
| [Inventario](../../outputs/control_exp/version_validation/support/inventory.csv), [curva](../../outputs/control_exp/version_validation/support/curve.csv) e [azioni](../../outputs/control_exp/version_validation/support/actions.parquet) | Tutti i 14 prefissi dal 6 al 19 luglio, a denominatore del replay fisso | Da 2.429 a 29.201 chiavi distinte mittente/nonce. Alla fine 29.371 osservazioni ai cutoff, di cui 19 rialzi su 18 nonce di 7 mittenti. Un mittente contribuisce 9 rialzi. |
| [Masse per versione](../../outputs/control_exp/version_validation/replay/test/version_masses.parquet) e [scenari](protocollo_scenari_versioni.md) | 13.141 origini × 5 policy elementari × 5 leggi = 328.525 conti | Tutti simulati. La miscela si ricava dai due componenti. Verificate 90 righe di metriche complessive e giornaliere e 600 differenze appaiate. |

Le rampe sono scalette di tip in milioni di wei/gas. La miscela sceglie una sola rampa all’origine, con peso 0,6533049112035156 sulla 30→300 e il complemento sulla 10→100. Rolling usa la P50 delle tip effettive pesate per gas dell’ultimo parent chiuso al submit e poi la mantiene. Il [protocollo economico](protocollo_controllo_candidati.md), il valutatore `history`, le azioni e i pesi sono rimasti invariati. Sono stati riusati i checkpoint già sigillati. Nessun nuovo fit o replay del mercato.

## Dal prezzo deciso al controllo del nodo

L’[app](../../app/src/rpc.ts) legge blocchi e fee history. I dati Flashbots e le RPC locali documentano osservazioni e riscontri. La [roadmap](roadmap_controllo_ottimo_mempool.md) lascia fuori dal modello ridotto i vincoli del client. Non risulta una configurazione di firma, nodo o relay adottata per inviare le policy. Il controllo seguente è condizionale e non prescrive un client di produzione.

Per transazioni tipo 2 ordinarie uso [Geth v1.15.11, configurazione](https://github.com/ethereum/go-ethereum/blob/v1.15.11/core/txpool/legacypool/legacypool.go#L156-L170) con `--txpool.pricebump 10` e `--txpool.pricelimit 1`. Il [ramo pending](https://github.com/ethereum/go-ethereum/blob/v1.15.11/core/txpool/legacypool/legacypool.go#L777-L798) cerca il mittente e il nonce. [list.Add](https://github.com/ethereum/go-ethereum/blob/v1.15.11/core/txpool/legacypool/list.go#L303-L326) richiede separatamente per **ciascuno** dei due cap interi, in wei/gas,

\[
x_{\rm nuovo}\ \ge\ \max\{x_{\rm vecchio}+1,\ \lfloor110x_{\rm vecchio}/100\rfloor\}.
\]

La divisione intera arrotonda verso il basso. L’incremento stretto resta obbligatorio per importi piccoli. Con la stessa tip si mantiene l’hash, senza una nuova trasmissione. Se il vecchio hash è assente, il nodo può vedere una prima offerta o confrontare un altro residente. L’esito di quella coppia resta ignoto. Anche quando il prezzo passa restano verifiche di validità, saldo, nonce e stato del pool. [SendTx](https://github.com/ethereum/go-ethereum/blob/v1.15.11/eth/api_backend.go#L310-L329) distingue anche la risposta RPC dal risultato di Add in presenza del tracker locale.

### Offerte simulate

Il [menu per slot](../../outputs/control_exp/execution_audit/menu.csv) espone entrambi i valori di tip e il minimo richiesto. Per Bellman la sequenza è 10.000.000 → 20.752.041 → mantenimento → 100.000.000 → 134.917.278. I minimi dei tre rialzi sono 11.000.000, 22.827.245 e 110.000.000. Per le versioni del modello l’identità è lo slot di pubblicazione sullo stesso ordine. Mittente, nonce, hash firmati e `maxFeePerGas` non sono registrati. Il flag `wide_cap=True` non identifica quanto sia aumentato il cap.

La tabella pesa ogni rialzo per la probabilità di aver raggiunto il suo slot nel replay primario. I conteggi frazionari sono masse attese. Il rolling ha denominatore nullo. Non sommare la miscela alle sue componenti.

| Policy | Massa rialzi | Passano la sola tip | Entrambi passano | Non passano | Entrambi, esito ignoto | Nodo reale ignoto | In gara in tempo, ignoto |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bellman | 4.416,29 | 4.416,29 | 0 | 0 | 4.416,29 | 4.416,29 | 4.416,29 |
| 3→30 | 5.886,47 | 5.886,47 | 0 | 0 | 5.886,47 | 5.886,47 | 5.886,47 |
| 10→100 | 5.774,55 | 5.774,55 | 0 | 0 | 5.774,55 | 5.774,55 | 5.774,55 |
| 30→300 | 5.326,48 | 5.326,48 | 0 | 0 | 5.326,48 | 5.326,48 | 5.326,48 |
| Miscela | 5.481,83 | 5.481,83 | 0 | 0 | 5.481,83 | 5.481,83 | 5.481,83 |
| Rolling + P50 | 0 | — | — | — | — | — | — |

Il [dettaglio per percorso, slot e regime](../../outputs/control_exp/execution_audit/admission_by_slot_regime.csv) incrocia le quattro fasce del prezzo all’origine con base e fullness al parent corrente. Le 197.115 righe di rialzo sulle cinque policy elementari coincidono con le differenze delle offerte archiviate. Per ogni strato manca il fee cap. Sia con predecessore residente sia con predecessore non osservato, la massa complessiva classificabile è zero. Zero anche i riscontri esatti e vicini per tutti i rialzi e per i 1.358,25 mantenimenti successivi di Bellman. Il 30,71% riportato nello [studio dei candidati](report_controllo_candidati.md) si riferiva a tutti i tentativi e a un altro criterio di supporto.

**Scelta operativa ancora da approvare.** Il sistema di firma dovrebbe stabilire il cap iniziale, il suo limite di budget e la regola per ogni aumento. Su questo pool occorrerebbe soddisfare almeno il minimo del fee cap precedente e mantenere spazio sufficiente per base e nuova tip, tenendo conto del saldo. Un cap anche molto ampio lasciato invariato fallirebbe il requisito di sostituzione. Questa regola non è stata inserita nel solver né nelle azioni salvate.

### Versioni effettivamente avvistate

Le [1.269 coppie](../../outputs/control_exp/execution_audit/observed_caps.csv) sono rialzi non ambigui di due versioni consecutive dello stesso trasferimento tipo 2, a parità di chain, mittente, nonce, destinatario, valore, gas 21.000 e dati vuoti. I due hash e i quattro cap sono ricontrollati sulle versioni. Il confronto condizionale ipotizza che sul nodo risieda l’hash precedente del feed. I sottoinsiemi sono annidati o sovrapposti.

| Insieme | Coppie | Nonce | Passa | Non passa | Ignoto sul prezzo | Esito reale del nodo ignoto |
|---|---:|---:|---:|---:|---:|---:|
| Stesso trasferimento, prima dei filtri temporali | 1.269 | 1.234 | 1.263 | 6 | 0 | 1.269 |
| Ancora pendenti al cutoff su origini comuni | 38 | 37 | 37 | 1 | 0 | 38 |
| Anche con cap ampio | 23 | 22 | 22 | 1 | 0 | 23 |
| Con regola temporale stretta, fit del 6–19 | 19 | 18 | 19 | 0 | 0 | 19 |
| Audit precedente del 20–21 | 35 | 35 | 35 | 0 | 0 | 35 |

Sulle 1.269 coppie, cinque falliscono per il fee cap e una per la tip. In quattro dei 19 casi del fit entrambi i cap coincidono con i minimi interi. Nessuna delle 1.269 coppie replica esattamente i prezzi prescritti. Ignorando per diagnosi tutti gli altri requisiti, solo **quattro** rientrano nelle fasce di prezzo e incremento di almeno una rampa. Tre arrivano dopo la deadline e per una il feed indica già il consumo al cutoff. Alcune fasce sono condivise da più slot, ogni coppia è contata una volta. Nessuna corrisponde a Bellman. [Riepilogo dei due controlli](../../outputs/control_exp/execution_audit/observed_summary.csv)

**Un esempio separa cap ampio e sostituibilità.** Il 19 luglio la tip 26.652 → 39.978 supera il minimo 29.317. Il fee cap 47.021.067 → 47.285.728 resta sotto 51.723.173. La coppia fallirebbe sul pool ipotizzato. Il feed indica poi il nuovo hash nel blocco 25.569.320. Non conosciamo il nodo, la versione presente né la propagazione. Questo episodio appartiene alla sola [sensibilità temporale](../../outputs/control_exp/execution_audit/other_wide.csv), con prima osservazione a +606 ms ed età 11.394 ms. È fuori anche dalle fasce di età e prezzo del primo rialzo.

### Vincitori e pagamenti

| Campione e orizzonte | Evidenza | Vecchio | Nuovo | Altro | Nessuno | Ignoto |
|---|---|---:|---:|---:|---:|---:|
| 19 rialzi, figlio immediato | Canonica | 0 | 1 | 0 | 0 | 18 |
| 19 rialzi, figlio immediato | Anche feed | 0 | 15 | 0 | 4 | 0 |
| 18 primi rialzi per nonce, figlio immediato | Canonica | 0 | 1 | 0 | 0 | 17 |
| 18 primi rialzi per nonce, figlio immediato | Anche feed | 0 | 14 | 0 | 4 | 0 |
| 18 primi rialzi per nonce, fino alla deadline | Canonica | 0 | 1 | 0 | 0 | 17 |
| 18 primi rialzi per nonce, fino alla deadline | Anche feed | 0 | 14 | 1 | 3 | 0 |
| 35 del precedente audit, dalla decisione iniziale alla deadline | Canonica | 0 | 0 | 0 | 0 | 35 |
| 35 del precedente audit, dalla decisione iniziale alla deadline | Anche feed | 2 | 30 | 1 | 2 | 0 |

Le categorie sono esclusive. Il vincitore è identificato dall’hash e la prova canonica richiede roster o ricevuta coerente. L’avanzamento del nonce non attribuisce un hash. Per gli [episodi del fit](../../outputs/control_exp/execution_audit/factual_raises.csv), il nuovo hash verificato al figlio può rappresentare da 1/18 a 18/18 dei primi rialzi, il vecchio da 0 a 17/18. La riga a 19 misura azioni, quindi non va usata come registro di 19 pagamenti. Dei [35 precedenti](../../outputs/control_exp/execution_audit/previous_35.csv), 33 risultano già inclusi al primo cutoff che vede il rialzo. I due pendenti hanno cap stretto ed entrano secondo il feed al blocco 19 dall’origine. [Tutti gli orizzonti](../../outputs/control_exp/execution_audit/factual_outcomes.csv)

Il 16 luglio il roster del blocco 25.546.843 conferma il nuovo hash. Tip cap 23.698.590 → 48.787.098, fee cap 182.441.824 → 227.973.058. Il prezzo ricostruito è 129.782.375 di base più 48.787.098 di tip, pari a **178.569.473 wei/gas**. Per [EIP-1559](https://eips.ethereum.org/EIPS/eip-1559), se la base è coperta la tip pagabile è il minimo fra tip cap e fee cap meno base. Il pagamento documentato richiede gasUsed × effectiveGasPrice della ricevuta del vincitore. L’inclusione attesta che questo costruttore ha potuto usare la nuova versione. Rimangono ignoti percorso, momento di ricezione e disponibilità del vecchio hash. Qui la ricevuta manca. Le [sei ricevute di controllo](../../outputs/control_exp/version_validation/histories/receipt_controls.csv) si riconciliano una volta ciascuna, tutte fuori dagli ordini multiversione.

## Quanto cambia il risultato nel simulatore

Ogni slot ripartisce solo la massa ancora viva. L’istantaneo usa l’ultima versione. Nella gara, a parità di rango uniforme, la più vecchia fra le versioni idonee vince e ciascuna successiva riceve solo l’incremento rispetto alla massima probabilità precedente. Nel ritardo entra in gara l’ultimo rialzo disponibile dal cutoff precedente. Negli altri due scenari resta solo la prima offerta oppure, dal primo tentativo di rialzo, nessuna versione. Sono leggi ipotetiche comuni alle policy.

**Primo rialzo Bellman.** Fra gli ordini arrivati allo slot 2, l’istantaneo assegna il 57,8806% al nuovo hash. Con entrambe le versioni in gara il 56,5263% va al vecchio, l’1,3543% al nuovo e il 42,1194% a nessuna inclusione nel figlio. Al quarto slot si distingue la precedente immediata (1,3276%) da una versione ancora più vecchia (39,2887%). La nuova ha massa zero. Gli ignoti sono zero per costruzione del simulatore. [Cause concorrenti per policy e slot](../../outputs/control_exp/execution_audit/race_causes.csv)

### Costo e servizio sulle 13.141 origini

Importi in gwei/gas. Costo per incluso = somma dei pagamenti divisa per la massa inclusa. Spesa, penalità e J sono per origine. J = spesa + M4 × probabilità di mancata inclusione. Attesa in blocchi dal primo cutoff per incluso. La colonna finale richiede differenze assolute rispetto a Bellman **≤ 0,10 punti percentuali di inclusione e ≤ 0,25 blocchi** nello stesso scenario, prima degli arrotondamenti. I valori per giorno, in secondi e con fallimenti a cinque blocchi sono nel [CSV completo](../../outputs/control_exp/execution_audit/scenarios.csv).

| Scenario | Policy | Costo/incluso | Spesa | Inclusa % | Attesa | Penalità | J | Pari servizio |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| Istantanea | Bellman | 0,137172 | 0,135667 | 98,9026 | 1,3999 | 0,050269 | 0,185935 | rif. |
| Istantanea | Miscela | 0,154276 | 0,152612 | 98,9217 | 1,3781 | 0,049396 | 0,202009 | **sì** |
| Istantanea | 3→30 | 0,124367 | 0,121609 | 97,7820 | 1,3674 | 0,101607 | 0,223215 | no |
| Istantanea | 10→100 | 0,134444 | 0,131621 | 97,9005 | 1,3631 | 0,096174 | 0,227795 | no |
| Istantanea | 30→300 | 0,164635 | 0,163752 | 99,4636 | 1,3859 | 0,024573 | 0,188324 | no |
| Istantanea | Rolling + P50 | 0,224665 | 0,199434 | 88,7692 | 3,1779 | 0,514470 | 0,713904 | no |
| In gara | Bellman | 0,131469 | 0,130026 | 98,9026 | 1,3999 | 0,050269 | 0,180295 | rif. |
| In gara | Miscela | 0,145219 | 0,143653 | 98,9217 | 1,3781 | 0,049396 | 0,193049 | **sì** |
| In gara | 3→30 | 0,123025 | 0,120296 | 97,7820 | 1,3674 | 0,101607 | 0,221903 | no |
| In gara | 10→100 | 0,130068 | 0,127338 | 97,9005 | 1,3631 | 0,096174 | 0,223512 | no |
| In gara | 30→300 | 0,153133 | 0,152311 | 99,4636 | 1,3859 | 0,024573 | 0,176884 | no |
| In gara | Rolling + P50 | 0,224665 | 0,199434 | 88,7692 | 3,1779 | 0,514470 | 0,713904 | no |
| Ritardo 1 | Bellman | 0,132016 | 0,129158 | 97,8346 | 1,3670 | 0,099193 | 0,228351 | rif. |
| Ritardo 1 | Miscela | 0,147399 | 0,145278 | 98,5613 | 1,3777 | 0,065905 | 0,211183 | no |
| Ritardo 1 | 3→30 | 0,123466 | 0,120667 | 97,7328 | 1,3664 | 0,103857 | 0,224524 | no |
| Ritardo 1 | 10→100 | 0,131545 | 0,128697 | 97,8346 | 1,3670 | 0,099193 | 0,227890 | **sì** |
| Ritardo 1 | 30→300 | 0,155717 | 0,154077 | 98,9469 | 1,3833 | 0,048240 | 0,202318 | no |
| Ritardo 1 | Rolling + P50 | 0,224665 | 0,199434 | 88,7692 | 3,1779 | 0,514470 | 0,713904 | no |
| Solo prima | Bellman | 0,129997 | 0,126988 | 97,6856 | 1,3646 | 0,106021 | 0,233010 | rif. |
| Solo prima | Miscela | 0,143101 | 0,140069 | 97,8815 | 1,3536 | 0,097045 | 0,237114 | no |
| Solo prima | 3→30 | 0,122997 | 0,120150 | 97,6856 | 1,3646 | 0,106021 | 0,226172 | **sì** |
| Solo prima | 10→100 | 0,129997 | 0,126988 | 97,6856 | 1,3646 | 0,106021 | 0,233010 | **sì** |
| Solo prima | 30→300 | 0,150033 | 0,147011 | 97,9855 | 1,3478 | 0,092281 | 0,239292 | no |
| Solo prima | Rolling + P50 | 0,224665 | 0,199434 | 88,7692 | 3,1779 | 0,514470 | 0,713904 | no |
| Interruzione | Bellman | 0,129066 | 0,097394 | 75,4602 | 1,0000 | 1,124142 | 1,221536 | rif. |
| Interruzione | Miscela | 0,142226 | 0,108265 | 76,1219 | 1,0000 | 1,093833 | 1,202099 | no |
| Interruzione | 3→30 | 0,122066 | 0,092112 | 75,4602 | 1,0000 | 1,124142 | 1,216254 | **sì** |
| Interruzione | 10→100 | 0,129066 | 0,097394 | 75,4602 | 1,0000 | 1,124142 | 1,221536 | **sì** |
| Interruzione | 30→300 | 0,149117 | 0,114034 | 76,4730 | 1,0000 | 1,077749 | 1,191783 | no |
| Interruzione | Rolling + P50 | 0,224665 | 0,199434 | 88,7692 | 3,1779 | 0,514470 | 0,713904 | no |

**Perché la 10→100 passa davanti nel ritardo.** Le masse di prima inclusione coincidono in ogni slot per ciascuna origine. Anche la spesa per base e la penalità coincidono. La differenza viene dalla tip della versione entrata. Nei primi due blocchi si pagano 10 milioni per entrambe. Il contributo al delta di costo Bellman meno rampa è +145.620 wei/gas al terzo, −265.019 al quarto e **+590.391** al quinto. Al quinto è ancora disponibile l’offerta del quarto, 100.000.000 contro 56.234.133. Il rialzo finale arriva oltre la scadenza. La somma è **+470.992 wei/gas per incluso**. La spesa attesa di Bellman è superiore in tutte le 13.141 origini di questo scenario. [Scomposizione per blocco](../../outputs/control_exp/execution_audit/delay_10_100.csv)

La 3→30 in ritardo costa meno ma perde 0,101812 punti di inclusione, appena oltre il limite. È entro tolleranza il 20 luglio e fuori il 21. Se resta la prima offerta o si interrompe al primo rialzo, la 3→30 risparmia **0,007000 gwei/gas** a identico servizio, mentre la 10→100 pareggia. Le singole rampe sono confronti descrittivi del menu fissato il 19. La miscela resta il confronto prefissato. Il rolling non ha un punto comparabile in queste cinque leggi.

### Sensibilità e limiti

Per una frazione comune di origini esposte al ritardo di un blocco si combinano le somme incondizionate dei due estremi prima di dividere per la massa inclusa. L’esposizione è indipendente dallo stato e comune alle policy. Nel confronto Bellman meno miscela, l’inclusione passa da −0,019045 a −0,726669 punti e J da −0,016073 a +0,017168 gwei/gas. [Ricostruzione delle soglie](../../outputs/control_exp/execution_audit/thresholds.csv)

| Quota ipotetica delle origini | Δ inclusione in punti | Δ attesa in blocchi | Δ costo per incluso | Δ J | Interpretazione |
|---|---:|---:|---:|---:|---|
| 11,440388% | −0,100000 | +0,018140 | −0,016904 | −0,012270 | Limite compreso. Oltre, il servizio esce dalla tolleranza. |
| 48,353749% | −0,361208 | +0,006187 | −0,016264 | 0 | Pareggio di J. Oltre, J favorisce la miscela. |

Queste soglie sono **sensibilità**, senza una frequenza misurata sul percorso. La percentuale di singoli rialzi lenti fra quelli osservati non equivale alla quota di origini per cui tutti i rialzi seguono la legge di ritardo. Senza supporto dei rialzi, il costo condizionato alla sola massa supportata è indefinito.

Il delta per incluso nell’istantaneo contro la miscela vale −0,017026 il 20 e −0,017181 il 21. Nel ritardo contro la 10→100 vale +0,000458 e +0,000484. Gli [IC 95% già archiviati](../../outputs/control_exp/version_validation/replay/test/paired.csv) per i due contrasti sono [−0,017275, −0,016915] e [+0,000441, +0,000498]. Le origini possono condividere quattro figli. Il bootstrap appaiato su 16 intervalli di tre ore descrive la variabilità locale, condizionata alla legge simulata. Due giorni non stabiliscono quale legge operi dal vivo o se il risultato si generalizzi.

## Verifica riproducibile e seguito

Dalla radice della copia locale con la sua `.venv` e gli archivi originali eseguire

```sh
sh experiments/math_exp/control_exp/execution_audit/run.sh
```

Con `--verify` ripetere i controlli in una directory temporanea e confrontare byte per byte le impronte del manifest e dei CSV senza riscrivere i risultati. Il comando usa il [manifest di luglio](../../outputs/control_exp/version_validation/manifest.json), i checkpoint locali, il pilot del 19 su 32 origini e l’intera coorte. La riconciliazione dei pagamenti avviene in lotti da 16.384 righe. Scarto massimo sui conti 3,55 × 10⁻¹⁵. Nel primo passaggio completo i 51 test sono passati. Il pilot del 19 ha esaminato 480 rialzi in 0,146 s. La verifica integrale ha richiesto 22,14 s esclusi i test, con picco RSS di 1,35 GiB, compreso il caricamento delle dipendenze. CPU sufficiente per lettura e somme. Geth e Go non erano disponibili nel PATH. I test sintetici riproducono il predicato di prezzo della versione fissata, senza avviare nodi o trasmettere transazioni.

Per il [timing separato](test_definitivo_timing.md) verificati sintassi degli script, ambiente Python 3.11.15, 15 file necessari ai modelli, 40 sorgenti e 3 file di integrazione. Nessun comando di inferenza, apertura delle finestre riservate o verdetto di timing. Il prossimo passo per il controllo completo è il [conteggio mirato](pilot_rialzi_eseguibili.md). La rete Bellman-informed resta successiva ai benchmark.
