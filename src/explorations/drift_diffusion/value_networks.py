"""Reading the answers' values off a trial with networks that read the looks one by one, as
Russek, Callaway & Griffiths (2024) did, beside the trees of `value_recovery.py`.

**Why.** `value_recovery.py` sums each trial up in fixed numbers per answer (how long, how often,
first and last looks) before a model sees it, so anything in the order and timing of the looks
that those numbers miss is lost. A sequence network reads the looks themselves, in order.

**The same simulated trials.** The training and scoring trials come from
`value_recovery.simulate_examples`: the best aDDM at its fit, four values drawn uniformly from 0
to `value_recovery.V_MAX`. Real trials come from `value_recovery.real_trials`.

**What the network sees** (`sequences`). One token per look, in time order: the place looked at
(the question or one of the four answer places), how long the look lasted, when it began and how
long before the press it ended (as shares of the decision time), whether it was the first look at
that place, and the words at that place. For each answer place: its words, whether it was chosen,
and which place it is. For the trial: the decision time, the question's words and ease, the
person's `d` and `sigma`, and the number of looks.

**The networks** (`ValueNet`). The looks pass through a GRU, an LSTM or a Transformer. Each answer
place is then described by the network's outputs at the looks at it, averaged, beside a summary
of the whole trial and that place's own numbers, and one small network, the same for all four
places, gives its value. So the four places are treated alike and the network learns from the
looks what tells them apart. Trained by squared error, like the trees, so a prediction is the
average value among simulated trials that look alike. A tenth of the training trials is held back
to stop the training when it no longer improves on them; these are simulated trials, never real
ones.

Needs PyTorch. In the project's main environment PyTorch does not load (two copies of the OpenMP
library clash), so this runs in an environment with a working PyTorch.
"""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from src.explorations.drift_diffusion import addm as A
from src.explorations.drift_diffusion import value_recovery as V
from src.explorations.drift_diffusion.data import load_fixations, load_layout, load_trials, usable
from src.explorations.drift_diffusion.signatures import ANALYSIS
from src.lib.plotting.output import save_output

TOKEN_NAMES = ["at_question", "at_top", "at_left", "at_right", "at_bottom", "look_s", "log_look", "start_share",
               "end_to_press_share", "first_look_here", "log_words"]
PLACE_NAMES = ["log_words", "chosen", "is_top", "is_left", "is_right", "is_bottom"]
TRIAL_NAMES = ["rt_s", "log_rt", "log_question_words", "log_ease", "log_d", "log_sigma", "n_looks_10"]


def sequences(ex: dict) -> dict:
    """The network's inputs for the trials in `ex` (as `value_recovery.features` takes them): the
    tokens of all looks in trial order (`tokens`, one row per look, columns `TOKEN_NAMES`), where
    each trial's looks start (`offsets`, n + 1), the place of each look (`place`, 0 the question,
    1-4 top, left, right, bottom), the numbers per answer place (`places`, n x 4 x
    `PLACE_NAMES`) and per trial (`trial`, n x `TRIAL_NAMES`); with `values` in `ex`, also each
    place's value (`target`, n x 4)."""
    vt, place, start, end = ex["vt"], ex["place"], ex["start"], ex["end"]
    rt = ex["rt_ms"]
    n = len(rt)
    assert (np.diff(vt) >= 0).all(), "looks not in trial order"
    counts = np.bincount(vt, minlength=n)
    assert (counts > 0).all(), "a trial with no looks"
    offsets = np.concatenate([[0], np.cumsum(counts)])
    dur = end - start
    first_here = ~_duplicated(vt * 5 + place)
    words = ex["words"][vt, place]
    tokens = np.column_stack([
        np.eye(5)[place], dur / 1000, np.log1p(dur / 100), start / rt[vt], (rt[vt] - end) / rt[vt], first_here,
        np.log(words),
    ]).astype(np.float32)
    rows = np.arange(n)
    chosen_place = np.argmax(ex["letters"] == ex["choice"][:, None], axis=1)
    places = np.concatenate([
        np.log(ex["words"][:, 1:])[..., None], (np.arange(4)[None, :] == chosen_place[:, None])[..., None],
        np.broadcast_to(np.eye(4), (n, 4, 4)),
    ], axis=2).astype(np.float32)
    trial = np.column_stack([
        rt / 1000, np.log(rt), np.log(ex["words"][:, 0]), np.log(ex["ease"]), np.log(ex["d"]), np.log(ex["sigma"]),
        counts / 10,
    ]).astype(np.float32)
    out = {"tokens": tokens, "offsets": offsets, "place": place.astype(np.int64), "places": places, "trial": trial,
           "letters": ex["letters"]}
    if "values" in ex:
        out["target"] = ex["values"][rows[:, None], ex["letters"]].astype(np.float32)  # by place
    for k in ["tokens", "places", "trial"]:
        assert np.isfinite(out[k]).all(), f"{k}: a number that is not finite"
    return out


def _duplicated(x: np.ndarray) -> np.ndarray:
    """Whether each element has appeared earlier in `x`."""
    _, first = np.unique(x, return_index=True)
    dup = np.ones(len(x), bool)
    dup[first] = False
    return dup


class ValueNet(nn.Module):
    """The looks through a GRU, LSTM or Transformer (`kind`), then one value per answer place from
    the place's looks, the whole trial and the place's own numbers (see the module docstring)."""

    def __init__(self, kind: str, *, hidden: int = 128, layers: int = 2):
        super().__init__()
        self.kind = kind
        self.embed = nn.Sequential(nn.Linear(len(TOKEN_NAMES), hidden), nn.GELU())
        if kind == "gru":
            self.encoder = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True)
        elif kind == "lstm":
            self.encoder = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True)
        elif kind == "transformer":
            layer = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=2 * hidden, dropout=0.0,
                                               batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=layers + 1, enable_nested_tensor=False)
        else:
            raise ValueError(kind)
        width = 2 * hidden + len(PLACE_NAMES) + len(TRIAL_NAMES)
        self.head = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, tokens, lengths, place, places, trial):
        x = self.embed(tokens)
        mask = torch.arange(tokens.shape[1], device=tokens.device)[None, :] < lengths[:, None]
        if self.kind == "transformer":
            out = self.encoder(x, src_key_padding_mask=~mask)
            out = out * mask[..., None]
            whole = out.sum(1) / lengths[:, None]
        else:
            packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            res, state = self.encoder(packed)
            h = state[0] if self.kind == "lstm" else state
            whole = h[-1]
            out, _ = nn.utils.rnn.pad_packed_sequence(res, batch_first=True, total_length=tokens.shape[1])
        at = nn.functional.one_hot(place, 5)[..., 1:].float() * mask[..., None]  # B x L x 4
        pooled = at.transpose(1, 2) @ out / at.sum(1)[..., None].clamp(min=1.0)    # B x 4 x hidden
        z = torch.cat([pooled, whole[:, None].expand(-1, 4, -1), places, trial[:, None].expand(-1, 4, -1)], dim=-1)
        return self.head(z).squeeze(-1)


def _batch(seq: dict, idx: np.ndarray, device) -> tuple:
    """The trials `idx` of `seq`, padded to the longest of them, on `device`."""
    lengths = seq["offsets"][idx + 1] - seq["offsets"][idx]
    width = int(lengths.max())
    pos = seq["offsets"][idx][:, None] + np.arange(width)[None, :]
    valid = np.arange(width)[None, :] < lengths[:, None]
    pos = np.where(valid, pos, 0)
    tokens = np.where(valid[..., None], seq["tokens"][pos], 0.0).astype(np.float32)
    place = np.where(valid, seq["place"][pos], 0)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
    out = (t(tokens), t(lengths), t(place), t(seq["places"][idx]), t(seq["trial"][idx]))
    return out + ((t(seq["target"][idx]),) if "target" in seq else ())


def _order(seq: dict, idx: np.ndarray, batch_size: int, rng: Optional[np.random.Generator]) -> list:
    """Batches of `idx`, trials of similar length together so little is padding; shuffled when
    `rng` is given."""
    if rng is not None:
        idx = rng.permutation(idx)
    lengths = seq["offsets"][idx + 1] - seq["offsets"][idx]
    chunk = 50 * batch_size
    batches = []
    for s in range(0, len(idx), chunk):
        part = idx[s:s + chunk][np.argsort(lengths[s:s + chunk], kind="stable")]
        batches += [part[b:b + batch_size] for b in range(0, len(part), batch_size)]
    if rng is not None:
        batches = [batches[i] for i in rng.permutation(len(batches))]
    return batches


def train(seq: dict, kind: str, *, epochs: int = 30, batch_size: int = 512, lr: float = 1e-3, patience: int = 4,
          seed: int = 0, device: str = "cuda", verbose: bool = True) -> ValueNet:
    """A `ValueNet` of `kind` trained on the simulated trials `seq` (`sequences`). A tenth of them
    is held back; training stops once the squared error on those has not improved for `patience`
    passes, and the network as it was at its best is returned."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(seq["trial"])
    perm = rng.permutation(n)
    held, fit_idx = perm[: n // 10], perm[n // 10:]
    net = ValueNet(kind).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, waited = np.inf, None, 0
    for epoch in range(epochs):
        t0 = time.perf_counter()
        net.train()
        for b in _order(seq, fit_idx, batch_size, rng):
            *x, y = _batch(seq, b, device)
            loss = nn.functional.mse_loss(net(*x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        err = float(((predict(net, seq, held, device=device) - seq["target"][held]) ** 2).mean())
        if verbose:
            print(f"    {kind} pass {epoch + 1}: held-back squared error {err:.4f} ({time.perf_counter() - t0:.0f} s)")
        if err < best - 1e-4:
            best, waited = err, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                break
    net.load_state_dict(best_state)
    return net


@torch.no_grad()
def predict(net: ValueNet, seq: dict, idx: Optional[np.ndarray] = None, *, device: str = "cuda",
            batch_size: int = 2048) -> np.ndarray:
    """The predicted value of each answer place (len(idx) x 4) of the trials `idx` of `seq` (all of
    them by default), in the order of `idx`."""
    net.eval()
    idx = np.arange(len(seq["trial"])) if idx is None else idx
    out = np.empty((len(idx), 4), np.float32)
    where = np.empty(len(seq["trial"]), np.int64)
    where[idx] = np.arange(len(idx))
    for b in _order(seq, idx, batch_size, None):
        x = _batch(seq, b, device)[:5]
        out[where[b]] = net(*x).cpu().numpy()
    return out


def by_letter(seq: dict, pred_place: np.ndarray) -> np.ndarray:
    """Predicted values by place (n x 4) put back in letter order (A-D), as the trees give them."""
    out = np.empty_like(pred_place)
    out[np.arange(len(out))[:, None], seq["letters"]] = pred_place
    return out


def compare(dataset_key: str, *, n_reps_train: int, n_reps_test: int, kinds=("gru", "lstm", "transformer"),
            seed: int = 0, save: Optional[bool] = None) -> dict:
    """The trees of `value_recovery.py` and the networks `kinds`, trained on the same simulated
    trials of one study (`n_reps_train` per real trial, from the best aDDM's fit, read from the cache
    where it was fitted before) and scored on the same `n_reps_test` more (`value_recovery.score`).
    Saves the scores. Returns them, with each model's predicted values on the scoring trials and on
    the real trials (A-D)."""
    fix = load_fixations(dataset_key)
    trials = load_trials(dataset_key, fix)
    layout = load_layout(dataset_key)
    res = A.run_variants(fix, trials, layout, dataset_key, verbose=False)
    tr = A.trial_items(usable(trials), dataset_key)
    tr = tr.assign(ease=A.item_ease(tr, dataset_key))
    fit = res["fits"][res["fits"]["variant"] == A.BEST[0]].iloc[0].to_dict()
    people = res["people"][res["people"]["variant"] == A.BEST[1]]
    train_ex = V.simulate_examples(tr, people, fit, res["habit"], res["visits"], layout, n_reps=n_reps_train,
                                   seed=seed + 1_000)
    test_ex = V.simulate_examples(tr, people, fit, res["habit"], res["visits"], layout, n_reps=n_reps_test,
                                  seed=seed + 5_000_000)
    real_ex = V.real_trials(tr, res["visits"], layout, people)
    rows, preds = [], {}
    x_train, x_test, x_real = V.features(train_ex), V.features(test_ex), V.features(real_ex)
    start = time.perf_counter()
    tree = V.train(x_train, train_ex["values"].ravel(), V.COLUMNS, seed=seed)
    preds["trees"] = {"test": V.predict(tree, x_test, V.COLUMNS), "real": V.predict(tree, x_real, V.COLUMNS)}
    rows.append({"model": "trees", **V.score(preds["trees"]["test"], test_ex["values"]),
                 "minutes": (time.perf_counter() - start) / 60})
    seq_train, seq_test, seq_real = sequences(train_ex), sequences(test_ex), sequences(real_ex)
    for kind in kinds:
        start = time.perf_counter()
        net = train(seq_train, kind, seed=seed)
        preds[kind] = {"test": by_letter(seq_test, predict(net, seq_test)),
                       "real": by_letter(seq_real, predict(net, seq_real))}
        rows.append({"model": kind, **V.score(preds[kind]["test"], test_ex["values"]),
                     "minutes": (time.perf_counter() - start) / 60})
    scores = pd.DataFrame(rows).assign(variant=A.BEST[0], n_train_trials=len(train_ex["rt_ms"]),
                                       n_test_trials=len(test_ex["rt_ms"]))
    save_output(None, analysis=ANALYSIS, plot="addm_value_networks", tables={"scores": scores}, save=save,
                dataset=dataset_key)
    return {"scores": scores, "preds": preds, "test_values": test_ex["values"], "trials": tr}
