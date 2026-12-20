"""Map raw character offsets to legal buyer spans in overlapping windows."""
import re
from dataclasses import dataclass

from .data import VERTICALS, Chat

META = re.compile(r"<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}")
MARKERS = ("Покупатель", "Продавец", "Товары", "Транспорт", "Недвижимость", "Услуги")


@dataclass(frozen=True)
class Format:
    length: int = 512
    overlap: int = 128
    width: int = 24

    def __post_init__(self):
        if not (1 <= self.width <= self.overlap < self.length - 4 and self.length <= 512):
            raise ValueError("Require 1 <= width <= overlap < length - 4, length <= 512")


@dataclass
class Window:
    ids: list[int]
    # Each entry is (message number, start char, end char) in the source chat.
    positions: list[tuple[int, int, int]]
    starts: list[int]
    ends: list[int]
    gold: list[tuple[int, int]]


@dataclass
class Example:
    chat: Chat
    windows: list[Window]


def encode(chat, tokenizer, fmt, *, supervise=False):
    """Only supervised encoding reads the target. Each possible start has one owner."""
    # Counting added tokens would rebuild the 50k-item vocabulary for each chat.
    marker = tokenizer.get_vocab_size(with_added_tokens=False)
    bos, eos = tokenizer.token_to_id("<s>"), tokenizer.token_to_id("</s>")
    prefix = [bos, marker + 2 + VERTICALS.index(chat.vertical)]
    special = (-1, 0, 0)
    ids, pos, starts, ends, gold = [], [], [], [], []

    def boundary(token):
        ids.append(token)
        pos.append(special)
        starts.append(0)
        ends.append(0)

    for j, (seller, text) in enumerate(chat.messages):
        boundary(marker + int(seller))
        enc = tokenizer.encode(text, add_special_tokens=False)
        offsets = enc.offsets
        blocked = {i for m in META.finditer(text) for i in range(*m.span())}
        left, right = {}, {}
        for k, (a, b) in enumerate(offsets):
            group = j + 1 if not seller and b > a else 0
            # Byte-level BPE can split a single character into several pieces.
            can_start = (group and a not in blocked and not text[a].isspace()
                         and (k == 0 or offsets[k-1][1] <= a)
                         and not (a and text[a-1].isdigit() and text[a].isdigit()))
            can_end = (group and b-1 not in blocked and not text[b-1].isspace()
                       and (k+1 == len(offsets) or offsets[k+1][0] >= b)
                       and not (b < len(text) and text[b-1].isdigit() and text[b].isdigit()))
            if can_start:
                left[a] = len(ids) + k
            if can_end:
                right[b] = len(ids) + k
            starts.append(group if can_start else 0)
            ends.append(group if can_end else 0)
            pos.append((j, a, b))
        ids.extend(enc.ids)
        if supervise and chat.positive and not seller:
            for a, first in left.items():
                last = right.get(a + len(chat.target))
                if last is not None and 0 <= last-first < fmt.width and text.startswith(chat.target, a):
                    gold.append((first, last))
        boundary(eos)

    # Keep one role token when a window starts part-way through a message.
    size = fmt.length - 4
    windows = []
    offset = 0
    while True:
        stop = min(offset + size, len(ids))
        lead = prefix.copy()
        if offset and pos[offset][0] >= 0:
            lead.append(marker + int(chat.messages[pos[offset][0]][0]))
        tail = [] if stop and ids[stop-1] == eos else [eos]
        pad_l, pad_r = len(lead), len(tail)
        # Split ownership halfway through the overlap. Leave room for complete answers.
        margin = (fmt.overlap - fmt.width) // 2
        lo = offset + (margin if offset else 0)
        hi = stop - fmt.overlap + margin if stop < len(ids) else stop
        w = Window(
            lead + ids[offset:stop] + tail,
            [special] * pad_l + pos[offset:stop] + [special] * pad_r,
            [0] * (pad_l + lo-offset) + starts[lo:hi] + [0] * (stop-hi + pad_r),
            [0] * pad_l + ends[offset:stop] + [0] * pad_r,
            [(i-offset+pad_l, k-offset+pad_l) for i, k in gold if lo <= i < hi],
        )
        if any(w.starts):
            windows.append(w)
        if stop == len(ids):
            break
        offset = stop - fmt.overlap
    return Example(chat, windows)


def value_at(chat, window, start, end):
    j, a, _ = window.positions[start]
    k, _, b = window.positions[end]
    if j != k or j < 0 or chat.messages[j][0] or not a < b:
        raise ValueError("Invalid answer span")
    return chat.messages[j][1][a:b]
