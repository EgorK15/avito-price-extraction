"""Score immutable top-five candidates, train the small MLP and decode exact spans."""
import argparse
import json
from dataclasses import dataclass

import numpy as np
import torch

from price.candidates import read_options
from price.cleanup import edit
from price.data import NONE, write_submission, check_submission
from price.filters import inspect
from price.fusion import Combiner, fit_net, infer
from price.local_check import ambiguous
from price.meaning import ROLES, index_mentions
from price.metrics import evaluate
from price.role_score import PRIOR, parts, decode
from .paths import BASE, VERIFY, MULTI, READER, NETWORKS, OUTPUT, ROLES as ROLE_MODEL, dataset, original
from .postprocess import apply

K = 5


@dataclass
class Panel:
    rows: list
    pools: dict
    valid: np.ndarray
    words: np.ndarray
    reader: np.ndarray
    verifier: np.ndarray
    offsets: np.ndarray

    def features(self, reader):
        return np.stack((np.clip(reader, -25, 25)/10, self.verifier/6), axis=2).astype(np.float32)

    def base(self, reader):
        return np.where(self.valid, .75*reader + .25*self.verifier + self.offsets, -1e6)

    def predict(self, adjusted, held=False):
        x, base = self.features(adjusted), self.base(adjusted)
        folds = parts(self.rows) if held else None
        scores = np.zeros_like(base)
        seen = np.zeros(len(x), int)
        for i in range(5):
            model = Combiner("scores")
            model.load_state_dict(torch.load(NETWORKS/f"{i}.pt", map_location="cpu", weights_only=True))
            model.eval()
            if held:
                fit, idx = folds[i]
                if np.intersect1d(fit, idx).size:
                    raise ValueError("Overlapping folds")
                scores[idx] = infer(model, x[idx], base[idx])
                seen[idx] += 1
            else:
                scores += infer(model, x, base) / 5
        if held and not (seen == 1).all():
            raise ValueError("Missing out-of-fold predictions")
        delta = np.clip(.25*(scores + 1 - base), -1., 1.)
        return decode(self.rows, self.words, np.where(self.valid, base + delta, -1e6))

    def train(self):
        if any(NETWORKS.glob("*.pt")):
            raise FileExistsError(NETWORKS)
        NETWORKS.mkdir(parents=True, exist_ok=True)
        x, base = self.features(self.reader), self.base(self.reader)
        labels = np.array([r.target for r in self.rows])[:, None]
        target = (labels != NONE) & (self.words == labels) & self.valid
        for i, (fit, _) in enumerate(parts(self.rows)):
            model = fit_net("scores", x[fit], self.valid[fit], target[fit], base[fit], 202+i)
            torch.save(model.state_dict(), NETWORKS/f"{i}.pt")


def panel(split, rows):
    pools = original(split, rows)
    verified = read_options(VERIFY/f"{split}_verified.jsonl", rows)
    thresholds = json.loads((BASE/"reader.json").read_text(encoding="utf-8"))["thresholds"]
    active = {r.id for r in rows if ambiguous(pools[r.id])}
    ballots = [json.loads(s) for s in (VERIFY/f"{split}_local_json.jsonl").read_text(encoding="utf-8").splitlines()]
    votes = {b["chat_id"]: b["scores"] for b in ballots}
    if set(votes) != active or len(ballots) != len(votes):
        raise ValueError("Vote coverage changed")
    _, mapping = index_mentions(rows, pools)
    with np.load(ROLE_MODEL/f"{split}.npz", allow_pickle=False) as data:
        if data["classes"].tolist() != list(ROLES):
            raise ValueError("Role order changed")
        roles = dict(zip(data["keys"], data["prob"], strict=True))
    with np.load(MULTI/f"{split}.npz", allow_pickle=False) as data:
        if data["ids"].tolist() != [r.id for r in rows]:
            raise ValueError("Service classifier alignment")
        service = data["logits"][...,1] - data["logits"][...,0]
    shape = (len(rows), K)
    valid = np.zeros(shape, bool)
    words = np.full(shape, NONE, dtype=object)
    reader, verifier, offsets = [np.zeros(shape) for _ in range(3)]
    for i, r in enumerate(rows):
        group = pools[r.id]
        vote = votes.get(r.id)
        if vote is not None and (len(vote) != len(group) or not set(vote) <= {-1, 0, 1}):
            raise ValueError("Vote alignment")
        for j, (c, v) in enumerate(zip(group, verified[r.id], strict=True)):
            if (c.text,c.message,c.start,c.end) != (v.text,v.message,v.start,v.end):
                raise ValueError("Verifier alignment")
            flag = inspect(r, c)
            valid[i,j] = not (flag.units or flag.refusal)
            words[i,j] = edit(r, c, group, "richer").text
            reader[i,j] = c.score
            verifier[i,j] = service[i,j] if r.vertical == "Services" else v.score
            offsets[i,j] = -thresholds[r.vertical]
            if vote and r.vertical != "Services":
                offsets[i,j] += 4.5*vote[j]
            key = mapping[r.id][j]
            if key and r.id in active and r.vertical in ("Services", "Realty"):
                offsets[i,j] += 4*(roles[key] @ PRIOR)
    return Panel(rows, pools, valid, words, reader, verifier, offsets)


def predict(split, experiment=False):
    rows = dataset(split)
    features = panel(split, rows)
    with np.load(READER/f"{split}.npz", allow_pickle=False) as data:
        if data["ids"].tolist() != [r.id for r in rows]:
            raise ValueError("Reader alignment")
        scores = data["scores"].astype(float)
    if scores.shape != features.valid.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid reader scores")
    base = features.predict(scores, held=split=="cal")
    answers = apply(rows, base, features.pools)
    if split != "test":
        write_submission(OUTPUT / f"{split}_base.csv", rows, base)
    if experiment:
        from .evaluate_rules import CANDIDATE, merge, trial
        variants = {r.id: trial(r, answers[r.id], features.pools[r.id]) for r in rows}
        answers.update(merge(variants, CANDIDATE))
    folder = OUTPUT / "experiment" if experiment else OUTPUT
    file = folder / ("answer.csv" if split=="test" else f"{split}.csv")
    write_submission(file, rows, answers)
    if check_submission(file, rows) != answers:
        raise ValueError("CSV round trip failed")
    print(file, len(rows), "rows.", sum(base[k] != answers[k] for k in answers), "postprocessing edits")
    if split != "test":
        print(json.dumps(evaluate(rows, answers), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("cal", "val", "test"))
    parser.add_argument("--experiment", action="store_true", help="Write the optional rules to a separate directory")
    torch.set_num_threads(3)
    args = parser.parse_args()
    predict(args.split, args.experiment)
