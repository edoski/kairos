# Test definitivo del timing Ethereum

**PRONTO TECNICAMENTE** · 12 dicembre 2026 · `math-dev`. La verifica riguarda la pipeline offline. Il risultato economico della conferma resta da misurare.

## Unico comando di febbraio

Eseguire dalla radice della copia locale con la sua `.venv`, dopo le **00:00 UTC del 15 febbraio 2027** e dopo la finalizzazione del quinto successore dell’ultimo parent. La variabile `KAIROS_CONFIRMATION_CORPUS` indica la directory locale `…/datasets/<UUID>` del nuovo Corpus. Deve contenere solo il manifest canonico Blockweaver `manifest.json` e `blocks.parquet`.

```sh
sh experiments/math_exp/control_exp/timing_confirmation/confirm.sh \
  --corpus "${KAIROS_CONFIRMATION_CORPUS:?Indicare la directory UUID del Corpus}" \
  --output outputs/control_exp/timing_confirmation_2027
```

Il comando non scarica dati. Prima della chiusura UTC si arresta senza leggere il Corpus. Dopo la chiusura verifica l’intero export, inclusi provenienza, UUID, SHA-256, chain ID 1, accordo del verificatore, data di completamento e ancoraggio `finalized`. Un ancoraggio `safe` è insufficiente.

Per ogni parent in **[2027-01-01, 2027-02-15)** servono la stessa sequenza di altezze per tutte le policy, 20 blocchi precedenti e cinque successivi. Servono origini in ciascuno dei 45 giorni. Lo schema richiede otto colonne Int64 ordinate, senza nulli. Si controllano anche le tip, i conteggi, i limiti del gas e la base fee intera di ogni figlio. I timestamp crescono strettamente. Un intervallo oltre 12 secondi con altezze contigue è ammesso.

**In caso di errore** il comando termina con codice diverso da zero. La diagnostica su stderr indica causa, prime altezze disponibili e per i difetti di riga l’unione delle origini osservate coinvolte. Un buco non permette di conoscere il timestamp del parent assente. Conservare il messaggio, ripristinare il Corpus canonico e ripetere l’intera prova. Nessuna imputazione, selezione di righe o pubblicazione parziale.

## Cosa calcola e salva

Il [protocollo](protocollo_conferma_timing.md) e il [manifest storico](manifest_conferma_timing.json) restano invariati. Il [manifest di integrazione](manifest_integrazione_timing.json) lega lo script e i due nuovi moduli Python all’impronta storica. La conferma richiede le versioni congelate, i 40 file di codice, configurazione e protocollo e i 15 artefatti d’inferenza. Può operare senza il Corpus storico, le decisioni archiviate e gli array di training. Se manca un peso o un kernel, si ferma.

Il [replay comune](../../experiments/math_exp/control_exp/timing_confirmation/replay.py) usa 64 prototipi e kernel con griglie di 64×4 stati per ciascuna delle quattro fasce di prezzo. La TCN di controllo azzera i tre profili aggiuntivi, conservando le 74 feature statiche. Completano il confronto l’MLP e il rolling originale a quattro teste. Nessun aggiornamento dei modelli. Dopo la chiusura di h, il prezzo di h+1 si ricava da h. I segnali del parent seguente diventano utilizzabili solo dopo aver atteso. I prezzi osservati dei cinque figli sono indicizzati per lo scoring dopo le decisioni. Inclusione certa, tip zero, pareggi come nel protocollo e quinta opportunità obbligatoria.

La directory `outputs/control_exp/timing_confirmation_2027/<UUID>/` appare solo al termine dei controlli. Una ripetizione accetta soltanto gli stessi cinque file identici byte per byte. Se cambiano le evidenze, l’originale resta intatto.

| File | Contenuto |
|---|---|
| `origins.parquet` | Una riga per altezza e timestamp UTC del parent, fascia iniziale, cinque prezzi, offset 1–5, costo, regret e indicatore del primo minimo per ciascuna policy |
| `daily.csv` | Data UTC, numero di origini e somma delle differenze di costo in wei/gas |
| `results.json` | Metriche per policy, Δ, percentuale sul costo di KAIROS, IC e verdetto |
| `summary.md` | Riepilogo leggibile, mostrato anche sul terminale in conferma reale |
| `manifest.json` | Manifest del Corpus con provenienza e hash, estremi, coorte, esclusioni, versioni, parametri e impronte del codice, dei modelli e dei quattro risultati |

Il [bootstrap congelato](../../experiments/math_exp/control_exp/timing_confirmation/paired.py) ricampiona congiuntamente le differenze **TCN con attività − KAIROS rolling** e le numerosità. Ogni replica divide la somma ricampionata per il numero ricampionato di origini. Con 5.000 repliche e seed 2026 decide solo l’IC percentile al 95% su blocchi circolari di tre giorni UTC. Se l’IC è interamente negativo o positivo indica rispettivamente minor o maggior costo sul campione. Se comprende o tocca zero, l’esito è inconcludente. Le lunghezze 1 e 7 sono descrittive.

## Verifiche eseguite sul MacBook Air

| Esito | Prova | Evidenza |
|---|---|---|
| PASS | [Comando storico](../../experiments/math_exp/control_exp/timing_confirmation/run.sh) e nuova inferenza sull’8–10 giugno 2026 | [21.529 origini](../../outputs/control_exp/timing_confirmation/dry_run_e16219b781ef/checks.json), 0 escluse. Identità esatta delle 24 colonne, 107.645 prezzi e 86.116 coppie policy–origine, inclusi offset, costo, regret e primo minimo. |
| PASS | [Fixture Blockweaver](../../tests/timing_confirmation_fixture.py) sintetica finalizzata | 2.134 blocchi, 2.109 origini, 44–50 al giorno. Due lanci completi con [le stesse impronte](../../outputs/control_exp/timing_confirmation/fixture_checks_8f35a197a3d9/fixture-00000000-0000-4000-8000-000000000045/manifest.json). Risultato marcato `fixture`, verdetto nullo. Solo questa fixture registrata è ammessa con `--fixture`. La modalità reale la rifiuta. |
| PASS | [Cutoff](../../tests/test_timing_confirmation_cutoff.py) | Mutazione del futuro a h e dopo una, due e tre attese su una traiettoria che arriva alla quinta per tutte le policy. Invariati segnali, probabilità, continuazioni, logit visibili e azioni. Sullo storico anche troncamento a 7 origini e 36 decisioni dopo attesa. |
| PASS | [Errori e integrazione](../../tests/test_timing_confirmation_prospective.py) | Rifiutati contesto o esiti mancanti, giorno assente, buchi, duplicati, timestamp incoerenti, campi mancanti al cutoff, colonne future, fee errate, finalizzazione insufficiente, impronte alterate e policy assente. Provati arresto anticipato e protezione degli output preesistenti. |
| PASS | [Inferenza statistica](../../tests/test_timing_confirmation_paired.py) | Numerosità diverse, ricampionamento circolare, sensibilità discordi, IC che tocca zero. Test mirati complessivi **55/55**, Ruff e Vulture superati. |

La prova sintetica verifica l’integrazione su 45 giorni fittizi. La finalizzazione è simulata e l’export storico non documenta la latenza RPC dal vivo. Nessun accesso ai dati reali delle finestre riservate. Nessun verdetto economico in questa verifica.

Impronta SHA-256 del manifest storico `e16219b781ef3a13b29fbc958fe79c5ebfb7a99a4e88a9d5d576c91e3532d6fc`. Impronta del manifest di integrazione `8f35a197a3d96a04b6e512311d9ddac12fbf97b09616671698088d4685e04bf1`.
