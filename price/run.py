"""Training, calibration and offline inference for the extractive price reader."""
import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from .data import NONE, VERTICALS, check_submission, read_chats, split_train, write_submission
from .errors import write_errors
from .metrics import calibrate, decide, evaluate
from .spans import Format, encode


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(rows, tok, fmt):
    examples = []
    skipped = Counter()
    for r in rows:
        ex = encode(r, tok, fmt, supervise=True)
        if r.positive and not any(w.gold for w in ex.windows):
            skipped["no_alignment"] += 1
        elif not ex.windows:
            skipped["empty_buyer"] += 1
        else:
            examples.append(ex)
    return examples, dict(skipped)


def train(args):
    import torch
    from .model import BASE, REVISION, initialize, tokenizer_at
    from .reader import batches, forward, marginal_loss, predict

    run = args.run
    if (run / "config.json").exists():
        raise FileExistsError(f"Trained model found in {run}. Choose a new --run directory.")
    run.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    fmt = Format(args.length, args.overlap, args.width)
    path, val_path = args.data / "train.csv", args.data / "val.csv"
    raw = read_chats(path, labeled=True, allow_duplicates=True)
    validation = read_chats(val_path, labeled=True)
    training, cal = split_train(raw, validation, args.calibration, args.seed)
    tok = tokenizer_at()
    examples, skipped = prepare(training, tok, fmt)
    held = [encode(r, tok, fmt) for r in cal]
    stats = dict(raw=len(raw), removed=len(raw)-len(training)-len(cal), training=len(examples),
                 skipped=skipped, windows=sum(len(ex.windows) for ex in examples), calibration=len(cal),
                 calibration_positives=dict(Counter(r.vertical for r in cal if r.positive)))
    print("Data", stats, flush=True)
    dump(run / "training.json", dict(
        base=BASE, revision=REVISION, torch=torch.__version__, counts=stats,
        train_sha256=file_hash(path), val_sha256=file_hash(val_path),
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    ))
    model = initialize(tok)
    if args.heads != "shared":
        from .heads import VerticalReader
        first = tok.get_vocab_size(with_added_tokens=False) + 2
        model = VerticalReader(model.roberta, first, args.heads, model.qa_outputs)
    model.to(device)
    print("Device", device, "parameters", sum(p.numel() for p in model.parameters()), flush=True)
    schedule = [batches(examples, args.tokens, args.batch_size, args.seed+i) for i in range(args.epochs)]
    steps = sum(map(len, schedule))
    warmup = max(1, round(0.08*steps))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=device.type == "cuda")
    best, step, history = -1, 0, []
    for epoch, group_list in enumerate(schedule, 1):
        model.train()
        tick = perf_counter()
        loss_sum = torch.zeros((), device=device)
        seen = 0
        for batch in group_list:
            step += 1
            lr = args.lr * min(step / warmup, (steps - step + 1) / max(1, steps - warmup))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss = marginal_loss(forward(model, batch, fmt.width, device), batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            loss_sum += loss.detach() * len(batch)
            seen += len(batch)
            if step == 1 or step % 100 == 0:
                print(f"epoch={epoch} step={step}/{steps} chats={seen} loss={loss_sum.item()/seen:.4f} "
                      f"elapsed={perf_counter()-tick:.0f}s", flush=True)
        options = predict(model, held, fmt.width, device, args.tokens, args.batch_size)
        thresholds = calibrate(cal, options)
        results = evaluate(cal, decide(cal, options, thresholds))
        summary = dict(epoch=epoch, train_loss=loss_sum.item()/seen, calibration=results,
                       thresholds=thresholds, seconds=round(perf_counter()-tick, 1))
        if device.type == "cuda":
            summary["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        history.append(summary)
        print(json.dumps(summary), flush=True)
        if results["macro_f1"] > best:
            best = results["macro_f1"]
            model.save_pretrained(run, safe_serialization=True)
            tok.save(str(run / "bpe.json"))
            dump(run / "reader.json", dict(format=asdict(fmt), thresholds=thresholds, epoch=epoch))
        dump(run / "history.json", history)


def infer(args):
    import torch
    from .model import restore
    from .reader import predict

    labeled = args.action == "evaluate"
    split = "val" if labeled else "test"
    rows = read_chats(args.data / f"{split}.csv", labeled=labeled)
    config = json.loads((args.run / "reader.json").read_text(encoding="utf-8"))
    fmt = Format(**config["format"])
    model, tok = restore(args.run)
    device = torch.device(args.device)
    model.to(device)
    examples = [encode(r, tok, fmt) for r in rows]
    options = predict(model, examples, fmt.width, device, args.tokens, args.batch_size)
    answers = decide(rows, options, config["thresholds"])
    if labeled:
        scores = evaluate(rows, answers)
        for v in VERTICALS:
            scores[v]["top3"] = sum(r.positive and r.target in [o.text for o in options[r.id][:3]]
                                    for r in rows if r.vertical == v)
        dump(args.run / "val_metrics.json", scores)
        write_errors(args.run / "val_errors.csv", rows, answers, options, config["thresholds"])
        print(json.dumps(scores, indent=2))
    dest = args.output or (args.run / "val.csv" if labeled else Path("answer.csv"))
    if dest.resolve() in {(args.data / f"{name}.csv").resolve() for name in ("train", "val", "test")}:
        raise ValueError("Output would overwrite input data")
    write_submission(dest, rows, answers)
    # Offsets and raw scores preserve alternatives for future reranking.
    with (args.run / f"{split}_candidates.jsonl").open("w", encoding="utf-8") as dst:
        for r in rows:
            rec = dict(chat_id=r.id, vertical=r.vertical, candidates=[asdict(c) for c in options[r.id]])
            dst.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{dest}: {len(answers)} rows, {sum(x != NONE for x in answers.values())} prices")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "train", "evaluate", "predict", "score", "check"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--run", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--heads", choices=["shared", "linear", "mlp", "transport"], default="shared",
                        help="Shared, per-vertical, or a Transport head plus one for all other verticals")
    parser.add_argument("--calibration", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--device", help="Defaults to cuda if available, otherwise cpu")
    args = parser.parse_args()
    if min(args.epochs, args.lr, args.tokens, args.batch_size) <= 0:
        parser.error("epochs, lr, tokens and batch-size must be positive")
    if args.action in ("train", "evaluate", "predict") and not args.device:
        import torch
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.action == "score":
        rows = read_chats(args.data / "val.csv", labeled=True)
        predictions = check_submission(args.output or args.run / "val.csv", rows)
        print(json.dumps(evaluate(rows, predictions), indent=2))
    elif args.action == "check":
        rows = read_chats(args.data / "test.csv", labeled=False)
        answers = check_submission(args.output or "answer.csv", rows)
        print("OK", len(answers))
    elif args.action == "fetch":
        from .model import fetch
        fetch()
    elif args.action == "train":
        train(args)
    else:
        infer(args)


if __name__ == "__main__":
    main()
