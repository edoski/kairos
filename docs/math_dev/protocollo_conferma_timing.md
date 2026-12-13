# Conferma del timing di invio su Ethereum

Registrazione del 12 dicembre 2026, prima della prova dai grezzi. La domanda primaria è se la TCN con attività riduca il costo medio rispetto a KAIROS rolling. L'unità statistica è un parent chiuso. L'unità di costo è wei/gas. Un Δ negativo favorisce la TCN.

## Perimetro e regole congelate

La [selezione](../../outputs/control_exp/predictive_error/selection.json) ha nominato e scelto `activity` sulle 150.405 origini di validazione. Restano fissi quattro metodi. Le due TCN hanno pesi distinti del fit completo in `predictive_error/validation`. La TCN di controllo mantiene le 74 variabili statiche, comprese le sintesi di attività, e azzera solo i tre profili aggiuntivi. L'MLP usa `fit_64.pkl` e `distributional_refinement/winner.pkl`. La quarta policy usa le quattro LSTM Ethereum pubblicate. Nessun aggiornamento dei pesi, degli scaler, delle soglie o della selezione. Il [manifest](manifest_conferma_timing.json) fissa file, configurazioni e impronte.

Dopo la chiusura di h la base fee intera di h+1 è già calcolabile da base fee, gas usato e gas limit di h con l'aggiornamento EIP-1559. Al tempo h i prezzi effettivi di h+2…h+5 restano ignoti. Si osserva un nuovo blocco solo dopo un'attesa. A parità di informazioni e scadenza, si assume inclusione certa nel blocco scelto, priority fee zero e nessuna influenza dell'operazione sul mercato. Gli offset del report sono **1…5**, dalla prima opportunità h+1 alla quinta h+5, obbligatoria se ancora in attesa.

Per i tre Bellman vale la specializzazione inattiva di [math_correction.md](math_correction.md).

\[
 V_1(s)=B_{next}(s),\qquad
 V_k(s)=\min\{B_{next}(s),\mathbb E[V_{k-1}(S')\mid s]\}.
\]

Si invia in parità, con la convenzione numerica di `stop_now` (16 epsilon macchina relativi). Il solver usa il segno certificato e la ricorsione intera nei casi ambigui. I 64 prototipi comuni sono famiglie di quattro fullness di training, con X = 2 gasUsed / gasLimit. Ciascun encoder produce due segnali dalle medie dei donatori, la stima di X successiva e la media delle tre stime seguenti. In ciascun quartile del prezzo iniziale i quantili di training del primo segnale formano 64 fasce. Dentro ciascuna fascia, i quartili del secondo formano **64×4 stati**. I tre kernel sono distinti. I tagli di prezzo sono 40.966.708, 88.980.431 e 189.159.886 wei/gas. Le soglie esatte appartengono alla fascia inferiore. Il regime iniziale resta fisso, lo stato viene ricalcolato dopo ogni attesa. Le transizioni associano stato successivo e una di 32 classi uniformi di fullness, con un header intero rappresentativo per classe.

KAIROS usa nell'ordine le teste 5, 4, 3, 2. Ogni testa sostituisce la precedente. Solo il voto per l'ultima posizione della testa fa avanzare il parent di un blocco. Altrimenti la testa seguente usa lo stesso parent. In parità dei logit prevale la prima posizione. Si invia nel figlio del parent finale.

## Coorte indipendente e qualità

Manteniamo i 45 giorni UTC già previsti nel progetto, **[1 gennaio 2027, 15 febbraio 2027)**, fino al 14 febbraio incluso. Questa ipotesi singola al 95% è distinta dalla [famiglia di cinque candidati](conferma_encoder_temporale_2027.md), che conserva la sua regola al 99%. Non si combinano i due test per scegliere il risultato più favorevole. Nessuna lettura intermedia di costi, decisioni o classifiche. Una sola analisi dopo la chiusura e la verifica dell'intera finestra. Eventuali correzioni tecniche vanno documentate e la prova ripetuta integralmente, senza modificare i criteri.

1. Richiedere un nuovo Corpus Blockweaver Ethereum mainnet (chain ID 1) finalizzato e canonico. Conservare UUID, manifest, SHA-256, estremi, fonte, versione ed evidenza di finalizzazione almeno fino all'ultimo esito. Verificare che i timestamp attraversino entrambe le frontiere. Usare tutti i parent della finestra, anche a cavallo di mezzanotte. Leggere da h iniziale − 20 (predecessore del contesto KAIROS) a h finale + 5. Solo le origini interne entrano nello score.
2. Richiedere lo schema a otto colonne intere, altezze consecutive univoche, timestamp UTC strettamente crescenti, fee positive coerenti con ogni aggiornamento intero, gas limit ≥ 2, gas usato tra zero e limite, conteggio non negativo, 0 ≤ P50 ≤ P90 e nessun dato mancante. Un intervallo oltre 12 secondi con altezze consecutive è ammesso. Si tengono i blocchi vuoti validi. Nessun filtro sul costo, sulle tip o sul regime.
3. Chiave comune (altezza del parent, timestamp in secondi UTC). Confrontare anche i cinque prezzi. In caso di buco, duplicato anche identico, inversione, campo non valido, disallineamento o esito mancante, registrare causa, altezze e numero di origini coinvolte una volta sola. Sospendere lo scoring, ripristinare il Corpus canonico e ripetere i controlli. Nessuna imputazione né eliminazione selettiva. Se irrisolto, pubblicare conteggi ed esclusioni per causa e dichiarare la conferma incompleta. Richiedere tutti i 45 giorni con origini valide per tutte le policy.

## Analisi predefinita

Per l'origine i il costo è la fee intera del blocco selezionato. Calcolare dᵢ = costo(activity) − costo(KAIROS) e **Δ = somma dᵢ / numero di origini**. Registrare numerosità e somme per giorno UTC del parent. Riportare Δ con segno e dimensione in wei/gas, anche in percentuale del costo medio KAIROS, IC, origini candidate, incluse ed escluse. Secondari descrittivi per le quattro policy sono costo medio, regret medio (fee scelta meno minimo dei cinque prezzi) e accuracy (quota che sceglie la prima occorrenza del minimo). Le differenze delle altre policy non sostituiscono il contrasto primario.

IC percentile bilaterale al 95%, **5.000 repliche appaiate, seed 2026**, generatore NumPy default_rng riavviato per ciascuna lunghezza. Blocchi circolari di **tre giorni UTC**. Per replica estrarre con reinserimento inizio uniforme per ciascun blocco, concatenare giorni consecutivi modulo 45 fino a raggiungere 45 e troncare l'eccesso. Stesse molteplicità giornaliere per entrambe le policy. Dividere la somma delle differenze ricampionate per il numero ricampionato di origini. Quantili lineari 0,025 e 0,975. Controlli a uno (multinomiale uniforme) e sette giorni con la stessa procedura di `stopping_metrics._draw_counts`. I controlli non cambiano il verdetto.

- Estremo superiore strettamente negativo → evidenza di minor costo della TCN sul campione.
- Zero compreso, anche come estremo → inconcludente.
- Estremo inferiore strettamente positivo → evidenza di maggior costo della TCN sul campione.

## Prova storica fissata prima del replay

Finestra dei parent **[8 giugno 2026 00:00 UTC, 11 giugno 2026 00:00 UTC)** sul Corpus storico Zenodo. Smoke test sulle prime 256 origini, quindi tutte le origini dei tre giorni. Usare i medesimi controlli di ammissibilità e il contesto completo. Ricostruire soltanto i kernel mancanti dagli input di training del fit originario. Le decisioni archiviate servono esclusivamente per la verifica. Confrontare le stesse righe, senza confronto con la media di 45 giorni né inferenza economica su tre giorni.

Prima, centro e fine della finestra, più percorsi dopo un'attesa, devono superare il ricalcolo a input troncato al parent visibile. Prezzi, offset, stato discreto, azioni, costo, regret, indicatore di primo minimo e chiavi richiedono identità esatta. Tolleranze assolute, rtol zero, senza NaN. Per probabilità e proiezioni di rete 1e−6, logit LSTM 1e−5, leggi e momenti del kernel e margini relativi 1e−12, continuazioni in wei/gas 2e−5. Una discrepanza invalida il PASS fino a diagnosi e riesecuzione. Il PASS certifica riproducibilità offline, senza attestare latenza live o beneficio economico.
