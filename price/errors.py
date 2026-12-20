"""Group validation errors by cause without writing the full dialogs to disk."""
import csv
from pathlib import Path

from .data import NONE


def write_errors(path: Path, rows, answers, options, thresholds):
    fields = ("vertical", "chat_id", "error", "target", "prediction", "best_candidate",
              "target_rank", "margin", "message", "start", "end")
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(fields)
        for r in rows:
            pred, candidates = answers[r.id], options[r.id]
            if pred == r.target:
                continue
            best = candidates[0] if candidates else None
            rank = next((i for i, c in enumerate(candidates, 1) if c.text == r.target), "")
            if not r.positive:
                kind = "extra"
            elif pred == NONE:
                kind = "missed"
            else:
                kind = "wrong_text"
            info = ("", "", "", "") if not best else (
                round(best.score-thresholds[r.vertical], 5), best.message, best.start, best.end
            )
            writer.writerow((r.vertical, r.id, kind, r.target, pred, best.text if best else "", rank, *info))
