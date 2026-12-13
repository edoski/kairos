# KAIROS · verifica del timing dai blocchi grezzi

**PRONTO per la conferma offline.** L'8–10 giugno 2026 UTC, il replay ha riprodotto i cinque prezzi e le quattro decisioni finali di ciascuna delle **21.529 origini**, senza esclusioni. Il vantaggio economico resta da confermare. L'[analisi storica](report_errore_predittivo.md) era inconcludente perché l'IC includeva zero.

## Riproduzione

Dalla radice della copia locale `math-dev`, con la sua `.venv` e gli archivi locali, eseguire un solo comando.

```sh
sh experiments/math_exp/control_exp/timing_confirmation/run.sh
```

[Protocollo di conferma](protocollo_conferma_timing.md) · [Manifest e SHA-256](manifest_conferma_timing.json) · [Controlli e risultati](../../outputs/control_exp/timing_confirmation/dry_run_e16219b781ef/checks.json) · [Origini](../../outputs/control_exp/timing_confirmation/dry_run_e16219b781ef/origins.parquet) · [Azioni al cutoff](../../outputs/control_exp/timing_confirmation/dry_run_e16219b781ef/cutoff.csv)

Il manifest finale ha SHA-256 `e16219b781ef3a13b29fbc958fe79c5ebfb7a99a4e88a9d5d576c91e3532d6fc`. Il solo commit Git non contiene tutti gli input. Il comando usa CPU, due thread Torch, batch e percorsi separati dagli archivi. Rigenera soltanto i kernel TCN eventualmente assenti, richiedendo gli stessi hash. Una riesecuzione verifica i risultati esistenti senza sostituirli.

## Risultati sui soli tre giorni

**Δ = −251.685,66 wei/gas (−0,1002%)** per TCN con attività meno KAIROS. È una verifica descrittiva su dati già studiati. Tre giorni non permettono di stimare l'incertezza con blocchi di tre giorni. La conferma richiede la finestra completa del 1° gennaio–14 febbraio 2027 UTC.

| Policy | Costo medio in wei/gas | Regret medio in wei/gas | Primo minimo | Scarti di offset o costo |
|---|---:|---:|---:|---:|
| TCN con attività | 250.922.953,95 | 7.531.081,48 | 43,026% | 0 |
| TCN senza i tre profili | 251.045.836,10 | 7.653.963,63 | 42,422% | 0 |
| Bellman MLP 64×4 | 251.047.521,97 | 7.655.649,50 | 42,668% | 0 |
| KAIROS rolling | 251.174.639,62 | 7.782.767,14 | 41,586% | 0 |

## Controlli

| Esito | Verifica | Evidenza |
|---|---|---|
| PASS | Coorte | 21.554 righe da 25.268.944 a 25.290.497. Parent da 25.268.964 alle 00:00:11 dell'8 a 25.290.492 alle 23:59:59 del 10. Venti righe prima e cinque dopo. Nessun buco o duplicato. I 70 intervalli oltre 12 s hanno altezze contigue. |
| PASS | Pesi e kernel | Impronte dei due training TCN ricostruite dai blocchi e dalle etichette originali. Due conteggi indipendenti coincidono su 8.388.608 celle per modello. Scarto zero per leggi, marche e momenti congiunti archiviati nei 1.024 stati di ciascun modello. |
| PASS | Smoke test e replay | Le prime 256 origini coincidono col replay completo. Aggiornamento intero EIP-1559 verificato. 107.645 prezzi e 86.116 coppie policy–origine allineati per altezza e timestamp. Zero differenze su offset, costo, regret e indicatore del primo minimo. Segnali e margini Bellman identici agli archivi. |
| PASS | Cutoff | Sette origini, compresi primo, centro e ultimo parent. 36 decisioni dopo attesa, su tutte le policy. Nessun cambio di stato discreto, voto o azione. Scarti massimi di 2,03×10⁻⁸ sui pesi, 8,11×10⁻⁸ sui segnali, 4,17×10⁻⁷ sui logit e zero sulla continuazione in wei/gas. |
| PASS | Ripetibilità | Due esecuzioni del comando e una prova isolata senza i due kernel TCN hanno prodotto gli stessi tre file byte per byte. 30 test mirati superati, inclusi buchi, duplicati, parità, primo errore, integrità e bootstrap su dati sintetici. |

## Cosa era osservabile

Il [manifest del Corpus](../../outputs/zenodo-22094893/datasets/e7b17cfb-320d-4e6c-93c1-06dbc24f312d/manifest.json) documenta un export RPC finalizzato di Blockweaver 0.3.2. Il dato più grezzo disponibile per questo confronto è una riga di otto interi per blocco. Il conteggio viene dalla lunghezza di `transactions` del blocco h. I percentili P50 e P90 della tip effettiva, pesati per gas usato, provengono da `reward` di `eth_feeHistory` alla stessa altezza. Il contratto locale 0.3.4 verifica inizio e numero delle righe, poi le accoppia agli header in ordine (`_contract.py`, funzione `parse_header`, e `_sources.py`, funzioni `rows` e `_parse_fee_history`). Anche il [lettore RPC dell'app](../../app/src/rpc.ts) termina la richiesta al blocco noto.

[design](../../experiments/math_exp/control_exp/predictive_error/train.py) e [features](../../experiments/math_exp/control_exp/paper_ml_features.py) utilizzano h−19…h. Il rolling legge anche h−20 per il primo intervallo. [Il replay](../../experiments/math_exp/control_exp/timing_confirmation/replay.py) tronca fisicamente l'input a ogni parent controllato, conserva la fascia iniziale e confronta le previsioni con i batch completi. Per esempio, da 25.268.967 la TCN con attività attende e decide di inviare solo dopo aver osservato 25.268.968. [La verifica](../../experiments/math_exp/control_exp/timing_confirmation/verify.py) consulta gli offset storici solo dopo il calcolo delle decisioni.

## Limiti aperti

- Le TCN non avevano un'impronta storica del tensore congiunto completo. [La ricostruzione](../../experiments/math_exp/control_exp/timing_confirmation/freeze.py) usa i segnali di training verificati e gli header originari. Le distribuzioni di validazione e gli esiti della prova confermano l'identità osservabile. I nuovi hash fissano ora i due tensori separatamente.
- Le quattro fasce di prezzo contano 0, 287, 12.037 e 9.205 origini. Il regime più economico è verificato nelle tabelle di validazione e resta fuori dal replay di questi tre giorni.
- L'export non contiene ricevute individuali né orari di consegna RPC. Per attestare l'operatività prima di h+1 servirebbero log sincronizzati di ricezione, coerenza della catena e fine inferenza. Il verdetto riguarda la riproducibilità offline. Le finestre riservate restano chiuse. Il [bootstrap](../../experiments/math_exp/control_exp/timing_confirmation/paired.py) è stato testato solo su dati sintetici per i 45 giorni previsti.
