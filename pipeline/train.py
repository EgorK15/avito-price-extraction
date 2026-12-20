"""Run one stage of training in a separate process to release its models."""
import argparse

import torch

from price.crossfit import mine
from price.model import tokenizer_at
from price.verifier import train_verifier
from . import bargain, roles, service
from .ensemble import panel
from .paths import BASE, DATA, MULTI, ROLES, VERIFY, dataset


def run(stage):
    device = torch.device("cuda")
    if stage == "folds":
        mine(BASE, DATA, VERIFY, device)
    elif stage == "verifier":
        train_verifier(BASE, DATA, VERIFY, device)
    elif stage == "labels":
        roles.annotate()
    elif stage == "roles":
        if (ROLES/"config.json").exists():
            raise FileExistsError(ROLES)
        ROLES.mkdir(parents=True, exist_ok=True)
        items = roles.load_mentions(roles.TRAIN)
        roles.neural_fit(ROLES, items, roles.labels("focus_train", items))
    elif stage == "service":
        tok = tokenizer_at()
        service.train("role", MULTI, tok, device, *service.training_data(tok))
    elif stage == "bargain":
        bargain.train(device)
    elif stage == "fusion":
        torch.set_num_threads(3)
        panel("cal", dataset("cal")).train()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("folds", "verifier", "labels", "roles", "service", "bargain", "fusion"))
    run(p.parse_args().stage)
