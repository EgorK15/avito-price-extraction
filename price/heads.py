"""Route each window to the QA head of its vertical, using the existing marker."""
import copy

import torch
from torch import nn
from safetensors.torch import load_file, save_file
from transformers.modeling_outputs import QuestionAnsweringModelOutput

from .data import VERTICALS


class VerticalReader(nn.Module):
    def __init__(self, encoder, first_vertical_id, kind, initial=None):
        super().__init__()
        self.encoder = encoder
        self.first_vertical_id = first_vertical_id
        dim = encoder.config.hidden_size
        self.transport_only = kind == "transport"
        if kind in ("linear", "transport"):
            template = initial if initial is not None else nn.Linear(dim, 2)
        elif kind == "mlp":
            template = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, 2))
            template.apply(encoder._init_weights)
        else:
            raise ValueError(f"Unknown head: {kind}")
        n_heads = 2 if self.transport_only else len(VERTICALS)
        self.heads = nn.ModuleList(copy.deepcopy(template) for _ in range(n_heads))
        encoder.config.price_heads = kind
        encoder.config.price_verticals = list(VERTICALS)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # encode() prepends BOS and a vertical marker to every window. Gather
        # on device so a batch can contain different verticals and window counts.
        index = input_ids[:, 1] - self.first_vertical_id
        if self.transport_only:
            index = (index == VERTICALS.index("Transport")).long()
        logits = torch.stack([head(hidden) for head in self.heads], dim=1)
        index = index[:, None, None, None].expand(-1, 1, hidden.size(1), 2)
        start, end = logits.gather(1, index).squeeze(1).unbind(-1)
        return QuestionAnsweringModelOutput(start_logits=start, end_logits=end)

    def save_pretrained(self, path, *, safe_serialization=True):
        self.encoder.save_pretrained(path, safe_serialization=safe_serialization)
        save_file(self.heads.state_dict(), str(path / "heads.safetensors"))

    @classmethod
    def load(cls, path, tokenizer):
        from transformers import RobertaModel
        encoder = RobertaModel.from_pretrained(path, add_pooling_layer=False, local_files_only=True,
                                               use_safetensors=True)
        if tuple(encoder.config.price_verticals) != VERTICALS:
            raise ValueError("Incompatible vertical order")
        first = tokenizer.get_vocab_size(with_added_tokens=False) + 2
        model = cls(encoder, first, encoder.config.price_heads)
        model.heads.load_state_dict(load_file(str(path / "heads.safetensors")))
        return model.eval()
