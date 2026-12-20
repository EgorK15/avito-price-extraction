"""Fine-tune the role encoder on all annotated Services mentions. No hidden-split path."""
import gc
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from price.candidates import partitions as split_train
from price.crossfit import fit_passes
from price.data import VERTICALS, read_chats
from price.meaning import MASK, mention
from price.metrics import Candidate
from price.run import dump, file_hash
from price.spans import MARKERS
from price.verifier import Marked, logits, pack
from . import roles
from .paths import BASE, DATA, ROLES
from .service_experiment import partitions
from .service_numbers import LABELS, ROLES as NEW, annotations, numbers
from .service_warmup import ROOT, corpus, fold_path, initializer, services, verify_init

CLASSES = tuple(NEW)
EPOCHS = 3
SEED = 127
LENGTH = 384


@dataclass
class Window:
    ids: list
    # Open marker -> (chat, message, start, end). Labels never enter the token stream.
    anchors: dict


def key(row, number):
    return row.id, number.message, number.start, number.end


def windows(row, tok, length=LENGTH):
    """Assign each mention once, keeping the side marker even for long messages."""
    first = tok.get_vocab_size(with_added_tokens=False)
    opening = first + len(MARKERS)
    header = [1, first + 2 + VERTICALS.index(row.vertical)]
    width = length - len(header) - 1
    stream, spans = [], []
    groups = {}
    for number in numbers(row):
        groups.setdefault(number.message, []).append(number)
    if not groups:
        return []

    def tokens(text):
        return tok.encode(MASK.sub(" ", text), add_special_tokens=False).ids

    for i, (side, text) in enumerate(row.messages):
        speaker = first + int(side)
        stream.append(speaker)
        start = 0
        for number in groups.get(i, []):
            stream.extend(tokens(text[start:number.start]))
            anchor = len(stream) + 1
            stream.extend([speaker, opening])
            stream.extend(tokens(number.value))
            stream.append(opening + 1)
            spans.append((anchor, len(stream), key(row, number)))
            start = number.end
        stream.extend(tokens(text[start:]))
        stream.append(2)

    result = []
    pos = 0
    while pos < len(spans):
        anchor, end, _ = spans[pos]
        if end - anchor + 1 > width:
            raise ValueError("A mention does not fit in the context window")
        left = max(0, min(anchor - width // 4 - 1, len(stream) - width))
        left = max(left, end - width)
        stop = min(left + width, len(stream))
        marked = {}
        while pos < len(spans):
            a, b, k = spans[pos]
            if b > stop or (stop < len(stream) and a >= stop - width // 4 and marked):
                break
            if a <= left:
                raise ValueError("Lost speaker token")
            marked[len(header) + a - left] = k
            pos += 1
        result.append(Window(header + stream[left:stop] + [2], marked))
    return result


def expand(model):
    """Reuse the dense layer and compatible logits. Old G and new G have different meanings."""
    old = model.classifier.out_proj
    head = torch.nn.Linear(old.in_features, len(CLASSES))
    model._init_weights(head)
    with torch.no_grad():
        for i, name in enumerate(CLASSES):
            if name in "ABCDEFH":
                j = model.config.label2id[name]
                head.weight[i].copy_(old.weight[j])
                head.bias[i].copy_(old.bias[j])
    model.classifier.out_proj = head
    model.num_labels = len(CLASSES)
    model.config.id2label = dict(enumerate(CLASSES))
    model.config.label2id = {c: i for i, c in enumerate(CLASSES)}


def forward(model, batch, device):
    width = (max(len(w.ids) for w in batch) + 7) // 8 * 8
    tokens = torch.tensor([w.ids + [0] * (width - len(w.ids)) for w in batch], device=device)
    locations = [(i, a, k) for i, w in enumerate(batch) for a, k in w.anchors.items()]
    rows, cols, keys = zip(*locations)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        state = model.roberta(input_ids=tokens, attention_mask=tokens.ne(0).long()).last_hidden_state
        selected = state[list(rows), list(cols)]
        output = model.classifier(selected.unsqueeze(1))
    return keys, output.float()


def fit(model, train, gold, device, label):
    torch.manual_seed(SEED)
    expand(model)
    model.to(device)
    keys = [k for w in train for k in w.anchors.values()]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Empty or repeated training mentions")
    y = torch.tensor([gold[k] for k in keys], device=device)
    positions = {k: i for i, k in enumerate(keys)}
    weights = torch.bincount(y, minlength=len(CLASSES)).clamp_min(1).float().rsqrt()

    def loss(model, batch):
        locations, z = forward(model, batch, device)
        target = y[[positions[k] for k in locations]]
        return torch.nn.functional.cross_entropy(z, target, weight=weights)

    batches = [pack(train, SEED + n) for n in range(EPOCHS)]
    print(label, "training", len(train), "windows", len(keys), "mentions", flush=True)
    history = []
    for stats in fit_passes(model, batches, loss, device, 1.5e-5, label):
        print(label, stats, flush=True)
        history.append(stats)
    return history


@torch.inference_mode()
def infer(model, examples, device):
    model.eval()
    result = {}
    for batch in pack(examples):
        keys, z = forward(model, batch, device)
        result.update(zip(keys, torch.softmax(z, 1).cpu().tolist()))
    return result


@torch.inference_mode()
def before(model, rows, tok, device):
    """Original single-mention classifier, evaluated only on buyer numbers."""
    items, keys = [], []
    for r in rows:
        for m in numbers(r):
            if m.seller or not m.value[0].isdigit():
                continue
            c = Candidate(m.value, 0., m.message, m.start, m.end)
            # Do not let a number in the metadata become the selected mention.
            sample = mention(r, c)
            if sample is None or sample.start != m.start or sample.end != m.end:
                continue
            items.append(Marked(r.id, len(keys), roles.encode_role(sample, tok)))
            keys.append(key(r, m))
    model.eval()
    result = {}
    for batch in pack(items):
        scores = torch.softmax(logits(model, batch, device), 1).cpu().tolist()
        result.update((keys[x.rank], s) for x, s in zip(batch, scores))
    return result


def examples(rows, prepared):
    return [window for r in rows for window in prepared[r.id]]


def save_results(dest, old, updated, history, metadata):
    records = [dict(key=k, prior=old.get(k), scores=v) for k, v in sorted(updated.items())]
    if set(old) - updated.keys():
        raise ValueError("Prior classifier scored a foreign mention")
    part = dest / "predictions.tmp"
    part.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    part.replace(dest / "predictions.jsonl")
    dump(dest / "run.json", dict(metadata=metadata, history=history, rows=len(records),
                                 digest=file_hash(dest / "predictions.jsonl")))


def run_fold(name, folder, rows, held, prepared, gold, tok, device, meta):
    from transformers import AutoModelForSequenceClassification

    out = ROOT / name
    out.mkdir(exist_ok=True, parents=True)
    train = examples(rows, prepared)
    evaluation = examples(held, prepared)
    if {r.id for r in rows} & {r.id for r in held}:
        raise ValueError("Overlapping chats")
    meta = dict(meta, model=file_hash(folder / "model.safetensors"), classes=list(CLASSES),
                epochs=EPOCHS, seed=SEED, length=LENGTH)
    if (out / "run.json").exists():
        old = json.loads((out / "run.json").read_text(encoding="utf-8"))
        if old["metadata"] != meta or old["digest"] != file_hash(out / "predictions.jsonl"):
            raise ValueError(f"Stale fold in {out}")
        print(name, "cached", flush=True)
        return
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True, use_safetensors=True)
    if tuple(model.config.id2label.values()) != roles.CLASSES:
        raise ValueError("Wrong eight-class initializer")
    model.to(device)
    baseline = before(model, held, tok, device)
    history = fit(model, train, gold, device, name)
    predictions = infer(model, evaluation, device)
    expected = {key(r, m) for r in held for m in numbers(r)}
    if predictions.keys() != expected or not all(np.isfinite(p).all() for p in predictions.values()):
        raise ValueError("Invalid prediction coverage")
    if name == "full":
        model.save_pretrained(out, safe_serialization=True)
        tok.save(str(out / "bpe.json"))
    save_results(out, baseline, predictions, history, meta)
    print(name, "scored", len(predictions), flush=True)


def main():
    from tokenizers import Tokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    torch.set_num_threads(4)
    device = torch.device("cuda")
    train, calibration = split_train(BASE, DATA)
    original, y = corpus(train)
    rows = services(train)
    unseen = services(calibration) + services(read_chats(DATA / "val.csv", labeled=True))
    index = annotations()
    tok = Tokenizer.from_file(str(ROLES / "bpe.json"))
    gold = {key(r, m): CLASSES.index(index[r.messages][m.message, m.start, m.end])
            for r in rows for m in numbers(r)}
    prepared = {r.id: windows(replace(r, target=None), tok) for r in rows + unseen}
    if len(prepared) != len(rows) + len(unseen):
        raise ValueError("Repeated chat across splits")
    meta = dict(labels=file_hash(LABELS), train=file_hash(DATA / "train.csv"),
                val=file_hash(DATA / "val.csv"), tokenizer=file_hash(ROLES / "bpe.json"),
                script=file_hash(Path(__file__)))
    for i, keys in enumerate(partitions(rows)):
        folder = fold_path(i)
        _, _, fold = initializer(keys, i, original, y)
        verify_init(folder, fold)
        if file_hash(folder / "bpe.json") != meta["tokenizer"]:
            raise ValueError("Different role tokenizers")
        fit_rows = [r for r in rows if r.id not in keys]
        held = [r for r in rows if r.id in keys]
        run_fold(f"fold_{i}", folder, fit_rows, held, prepared, gold, tok, device, dict(meta, fold=fold))
        gc.collect()
        torch.cuda.empty_cache()
    run_fold("full", ROLES, rows, unseen, prepared, gold, tok, device, meta)


if __name__ == "__main__":
    main()
