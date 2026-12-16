"""Additional fixed-budget and action comparisons. No checkpoint re-selection."""

import json

import numpy as np
import pandas as pd
import torch

from . import data, train
from .policy import CFG, OUT, Policy, menu
from .replay import Evaluator


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    d = data.load("test")
    ev = Evaluator(d["origins"])
    m, tips = menu("M4")
    q = [f"q_{i}" for i in range(1, 6)]
    effects, exposure = [], []
    tape = {days: data.load("train", days) for days in CFG["days"]}
    for row in json.loads((OUT / "training.json").read_text()):
        key = row["key"]
        ck = torch.load(OUT / f"checkpoints/{key}.pt", weights_only=True)
        assert ck["step"] == CFG["steps"]
        arm, seed, days = row["arm"], row["seed"], row["days"]
        draws = train.batches(row["origins"], seed)[: row["step"]]
        info = dict(
            key=key,
            step=row["step"],
            draws=draws.size,
            distinct=len(np.unique(draws)),
            days_seen=len(np.unique(tape[days]["day"][draws])),
        )
        assert info["days_seen"] == days

        def plan(name):
            path = OUT / f"episodes/test/{name}__instant.parquet"
            return pd.read_parquet(path, columns=q).to_numpy()

        chosen = plan(key)
        for peer in {"B": ["A"], "C": ["B"], "D": ["C"]}[arm]:
            other = plan(f"A__{row['level']}__13__0" if peer == "A" else peer + key[1:])
            effects.append(
                dict(
                    key=key,
                    comparator=peer,
                    slots=(chosen != other).sum(),
                    paths=(chosen != other).any(1).sum(),
                    stop_changes=((chosen < 0) != (other < 0)).any(1).sum(),
                )
            )
        if row["level"] == "M4":
            net = Policy(len(tips))
            net.load_state_dict(ck["net"])
            encoder = None
            if arm == "D":
                encoder = data.encoder()
                encoder.load_state_dict(ck["best"]["enc"])
                w = data.continuous(encoder, d["history"][:256], d["static"][:256])
                drift = (w - torch.as_tensor(d["weights"][:256])).abs().sum(-1).mean().item()
                assert drift > 0
                info["selected_weight_l1"] = drift
                encoder.load_state_dict(ck["enc"])
            final, _, _ = train.predict(net, encoder, arm, d, ev, tips, m, CFG["temperature"][-1])
            table = ev.score(final, m, key)
            info.update(
                final_changes=(final != chosen).any(1).sum(),
                final_inclusion=table.inclusion.mean(),
                final_paid_if_included=table.paid.sum() / table.inclusion.sum(),
                final_wait=table.mass_steps.sum() / table.inclusion.sum(),
                final_J=table.objective.mean(),
            )
        exposure.append(info)
    pd.DataFrame(effects).to_csv(OUT / "differenze_azioni.csv", index=False)
    pd.DataFrame(exposure).to_csv(OUT / "budget.csv", index=False)


if __name__ == "__main__":
    run()
