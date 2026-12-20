"""Add meaning evidence to candidate logits; keep the original rejection boundary."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax, logsumexp
from sklearn.model_selection import StratifiedKFold

from .data import VERTICALS, NONE
from .meaning import ROLES

# A offer, B budget, C resale, D question, E reported, F incidental, G non-money, H unclear.
PRIOR = np.array([.75, 1., .25, -1., -.75, -1., -1., 0.])
SCALES = (.5, 1., 2., 4.)


def fit_offsets(scores, probabilities, target, mask, penalty=2.):
    """Regularized logistic offsets. The reader/verifier margin has fixed coefficient 1."""
    take = mask[:, None] & (probabilities.sum(axis=-1) > 0) & (scores > -12)
    x, offset, y = probabilities[take], scores[take], target[take].astype(float)

    def loss(w):
        logits = offset + x @ w
        nll = (np.logaddexp(0., logits) - y * logits).sum()
        return nll + penalty/2 * (w @ w), x.T @ (expit(logits) - y) + penalty*w

    result = minimize(loss, np.zeros(len(ROLES)), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def fit_listwise(scores, probabilities, target, mask, penalty=2.):
    """One softmax per chat over eligible candidates and a fixed NONE logit of zero."""
    use = mask & (probabilities.sum(axis=(1, 2)) > 0)
    x = probabilities[use]
    offset = scores[use]
    y = target[use].astype(float)
    if np.any(y.sum(axis=1) > 1):
        raise ValueError("Repeated exact answer")
    if not len(x):
        return np.zeros(len(ROLES))

    def loss(w):
        logits = offset + x @ w
        # A non-price chat has no positive candidate. Its target is the final zero logit.
        joint = np.column_stack((logits, np.zeros(len(x))))
        nll = logsumexp(joint, axis=1).sum() - (y*logits).sum()
        residual = softmax(joint, axis=1)[:, :-1] - y
        grad = np.einsum("nk,nkd->d", residual, x)
        return nll + penalty/2 * (w @ w), grad + penalty*w

    result = minimize(loss, np.zeros(len(ROLES)), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def parts(rows):
    strata = [f"{r.vertical}-{int(r.positive)}" for r in rows]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=319)
    return list(folds.split(np.zeros(len(rows)), strata))


def choices(margins):
    best = margins.argmax(axis=1)
    return np.where(margins[np.arange(len(best)), best] >= 0, best, -1)


def decode(rows, words, margins):
    return {r.id: (NONE if j < 0 else words[i][j]) for i, (r, j) in enumerate(zip(rows, choices(margins)))}


def choose(rows, scores, raw, display, prob, folds, *, listwise=False):
    """Select a global strength on calibration. Learned coefficients are cross-fitted by chat."""
    if any(r.target is None for r in rows):
        raise ValueError("Calibration requires labels")
    expected = np.array([r.target for r in rows], dtype=object)
    positive = expected != NONE
    exact = (raw == expected[:, None]) & positive[:, None]
    correct = (display == expected[:, None]) & positive[:, None]
    by_v = [np.array([r.vertical == v for r in rows]) for v in VERTICALS]

    def score(margins):
        idx = choices(margins)
        hit = (idx >= 0) & correct[np.arange(len(rows)), idx]
        return float(np.mean([2 * hit[g].sum() / max(1, positive[g].sum() + (idx[g] >= 0).sum())
                              for g in by_v]))

    learned = np.zeros_like(scores)
    fit_fn = fit_listwise if listwise else fit_offsets
    valid = np.ones(len(rows), dtype=bool)
    if listwise:
        valid = ~positive | (exact & (scores > -1e5)).any(axis=1)
    for fit, held in folds:
        use = np.zeros(len(rows), dtype=bool)
        use[fit] = True
        w = fit_fn(scores, prob, exact, use & valid)
        learned[held] = prob[held] @ w
    fitted = fit_fn(scores, prob, exact, valid)
    trials = []
    policies = (("listwise", learned),) if listwise else (("prior", prob @ PRIOR), ("learned", learned))
    for mode, delta in policies:
        for alpha in SCALES:
            trials.append(dict(mode=mode, alpha=alpha, cal=score(scores + alpha * delta)))
    # Report the best nonzero effect even when the safe choice is the unmodified baseline.
    best = max(trials, key=lambda x: (x["cal"], -x["alpha"], x["mode"] == "prior"))
    weights = PRIOR if best["mode"] == "prior" else fitted
    return dict(**best, base=score(scores), weights=(weights * best["alpha"]).tolist(),
                learned=fitted.tolist(), trials=trials)
