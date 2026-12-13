# Checkpoint KAIROS · 13 dicembre 2026

**Scopo:** registrare cosa abbiamo imparato su optimal stopping e controllo completo, e indicare come leggere o ripetere i confronti. Il solver di ricerca è offline: non è ancora integrato nell’app e questi replay non dimostrano un risparmio su transazioni reali.

## 1 · Optimal stopping: quando inviare

Cinque opportunità, inclusione certa, priority fee zero, invio obbligatorio all’ultima. Sul replay storico comune (321.066 origini), TCN con attività: **43,83%** di primi minimi contro **42,47%** di KAIROS rolling; differenza di costo medio **−14.078 wei/gas** (−0,0080%, IC 95% da −92.595 a +69.554). È un vantaggio puntuale, non confermato. La TCN con attività guarda anche conteggio delle transazioni e P50/P90 delle priority fee; l’encoder prevede la fullness, il kernel empirico stima la transizione e Bellman decide.

Restano il candidato con **18 epoche** e il protocollo congelato. Da 30 a 90 giorni di storico il costo scende nei confronti a budget comparabile; oltre 90 giorni l’evidenza è meno netta. Più epoche e lo scheduler AdamW testato non danno un vantaggio stabile. La conferma prospettica rimane separata e non risulta eseguita.

**Da leggere:** [fullness e primi modelli](../report_fullness_ml_kairos.md), [Bellman distribuzionale](../report_bellman_distribuzionale_kairos.md), [kernel sequenziale](../raffinamento_bellman_sequenziale.md), [FVI/LSMC](../report_regressione_continuazione.md), [TCN con attività](../report_errore_predittivo.md), [epoche e storico](../epoche_e_storico.md), [AdamW](../adamw_tcn.md), [protocollo di conferma](../protocollo_conferma_timing.md).

**Codice e notebook:** [kernel 64×4](../../../experiments/math_exp/control_exp/distributional_bellman/refinement.ipynb), [encoder temporali](../../../experiments/math_exp/control_exp/temporal_bellman/analysis.ipynb), [TCN con attività e replay](../../../experiments/math_exp/control_exp/predictive_error/), [epoche e storico](../../../experiments/math_exp/control_exp/epoch_history/), [scheduler](../../../experiments/math_exp/control_exp/lr_schedule/), [conferma dai grezzi](../../../experiments/math_exp/control_exp/timing_confirmation/confirm.sh).

## 2 · Controllo completo: invio, tip, inclusione e rialzi

Sul replay principale di 13.141 origini, alla penalità di riferimento, MLP sequenziale 64×4 e TCN con attività hanno fatto le stesse scelte. La MLP resta il riferimento interno. Entrambe danno **0,137 gwei/gas per incluso** e **98,90%** di inclusione entro cinque blocchi; **KAIROS rolling + P50** dà **0,225** e **88,77%**. La P50 è la priority fee mediana effettiva ponderata per il gas dell’ultimo blocco chiuso al momento dell’offerta. È un’estensione introdotta nel progetto, non il benchmark originale del paper. Questi numeri non sono a pari affidabilità e dipendono dal valutatore simulato.

Più discriminante è il confronto a servizio comparabile con le rampe: Bellman risparmia rispetto alla miscela se il rialzo diventa effettivo subito; con un blocco di ritardo una rampa semplice pareggia il servizio e costa un po’ meno. Il ritardo è simulato, non misurato. Il prossimo dato utile è l’esito di ammissione e la disponibilità in tempo delle versioni concorrenti sul percorso di invio scelto.

**Da leggere:** [matematica di Alessio](../math_correction.md), [controllo dei due candidati](../report_controllo_candidati.md), [Laurent adattato](../report_benchmark_laurent.md), [audit dei rialzi](../report_rialzi_eseguibili.md), [pilot proposto](../pilot_rialzi_eseguibili.md).

**Codice e notebook:** [solver completo](../../../experiments/math_exp/control_exp/full_control/solver.py), [replay completo](../../../experiments/math_exp/control_exp/full_control/study.py), [notebook end-to-end](../../../experiments/math_exp/control_exp/end_to_end/report.ipynb), [benchmark Laurent](../../../experiments/math_exp/control_exp/laurent_benchmark/benchmark_laurent.ipynb), [audit e pilot](../../../experiments/math_exp/control_exp/execution_audit/).

## 3 · Come orientarsi nei file

- [Due tabelle comparative](../confronti_2026_12_13/Confronti_KAIROS.md) e [righe principali delle due tabelle](evidenze/). I ritagli CSV conservano ID, valori e provenienza originali; non sostituiscono le griglie complete.
- [Roadmap e decisioni recenti](../roadmap_controllo_ottimo_mempool.md). La scheda breve, il PDF delle tabelle, la specifica di design e le griglie CSV complete restano materiali di consultazione, non necessari al checkpoint Git.
- I sorgenti restano nei percorsi originali: i manifest, gli import e gli script li utilizzano. Nell’file locale `catalogo_locale.md` sono indicati anche gli esperimenti, i notebook e le appendici non selezionati.
- Log, dati grezzi, output intermedi, pesi e confronti esaustivi restano fuori da Git. I notebook inclusi spiegano i passaggi ma in una copia nuova richiedono gli artefatti originali: non sono autonomi. I manifest identificano per percorso e SHA-256 gli input da ripristinare, e non autorizzano l’accesso alle finestre riservate. Non ricalcolare né sostituire i candidati congelati per far passare il test.
- Per l’ambiente usa il lockfile e il gruppo di sviluppo. Le prove che eseguono il clustering/boosting richiedono anche `scikit-learn`, non dichiarato nel lockfile corrente. I test non richiedono i dati della finestra riservata; nove casi di integrazione usano gli input e i pesi storici congelati.

Commit suggerito: `docs(research): checkpoint Bellman timing and fee control`.
