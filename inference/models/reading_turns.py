# SPDX-License-Identifier: GPL-3.0-only
"""Predict sentence pauses from text, paragraph layout and changes of voice."""

import torch
from torch import nn

from inference.frontend.clauses import clauses
from inference.models.reading_dialogue import quote_structure, attribution, inverted_length
from inference.models.reading_paragraphs import offsets
from inference.models.reading_punctuation import sentence_pair
from inference.frontend.text import WORD

MARKS = (".", "!", "?")
MIN_SECONDS = .12
MAX_SECONDS = 2.2
GAP_BINS = 27
GAP_STEP = (MAX_SECONDS-MIN_SECONDS)/(GAP_BINS-1)

PRONOUNS = frozenset("i you he she it we they me him her us them my your his its our their".split())
CONNECTIVES = frozenset("and also but or yet so still however therefore nevertheless for nor".split())
TIME_CUES = frozenset("after afterwards meanwhile presently later now then yesterday tomorrow next soon before finally".split())
FUNCTION_WORDS = PRONOUNS | CONNECTIVES | frozenset(
    "a an the this that these those as at by in of on out to from up with is was were are be been had has have".split())


def seams(text, inside=False, *, continuous=False):
    """Index by printed clause boundary, including skipped nonterminal marks."""
    parts = list(clauses(text, complete=True))
    flags, _, reopened = quote_structure(text, inside)
    breaks = offsets(text)
    pos = 0
    for j, ((left, mark), (right, end)) in enumerate(zip(parts, parts[1:])):
        pos += len(left)
        if mark not in MARKS:
            continue
        a, b = flags[pos-1], flags[pos]
        if continuous and (mark != "." or not a or not b or pos in breaks or pos in reopened):
            continue
        pair = sentence_pair(parts, j)
        direct = attribution(right)
        inverted = bool(inverted_length(right))
        features = [mark == m for m in MARKS]+[pos in breaks, a, b, a != b,
                    direct, inverted, a and not b and not (direct or inverted),
                    min(len(left), 24)/12, min(len(right), 24)/12,
                    min(len(pair[0][0]), 40)/20, min(len(pair[1][0]), 40)/20,
                    len(left) <= 2, len(right) <= 2, end in ("?", "!"),
                    right[0] in ("he", "she", "they", "i", "we"),
                    right[0] in ("and", "but", "then", "so"),
                    left[0] in ("why", "what", "when", "where", "how", "who")]
        yield j, features, pair


def eligible(row):
    """Only untagged questions and exclamations within a paragraph."""
    _, cues, pair = row
    return pair[0][1] in ("?", "!") and not (cues[3] or cues[7] or cues[8])


def cohesion(pair):
    (left, mark), (right, _) = pair
    a = {w for w in left if WORD.fullmatch(w) and w not in FUNCTION_WORDS}
    b = {w for w in right if WORD.fullmatch(w) and w not in FUNCTION_WORDS}
    shared = a & b
    first = right[0]
    return [bool(shared), len(shared)/max(1, min(len(a), len(b))),
            bool(shared.intersection(left[-6:]) & set(right[:6])),
            first in PRONOUNS, first in CONNECTIVES, first in TIME_CUES,
            first in ("this", "that", "these", "those", "such"),
            first in ("yes", "no", "well", "oh", "why"),
            mark == "?" and len(b) < 4,
            "," in left[-7:], "," in right[:7]]


def inputs(rows, mode, device):
    raw = [r[1] for r in rows]
    if mode == "semantic":
        from inference.models.reading_punctuation import features
        return features(raw, [r[2] for r in rows], device)
    if mode == "cohesion":
        raw = [features+cohesion(row[2]) for features, row in zip(raw, rows, strict=True)]
    x = torch.tensor(raw, device=device, dtype=torch.float32)
    return x[:, :4] if mode == "layout" else x


def network(size, width, bins=1):
    return nn.Sequential(nn.Linear(size, width), nn.SiLU(), nn.Dropout(.2),
                         nn.Linear(width, bins))


def gap_quantile(cdf, quantile):
    """Interpolate within the first bin whose cumulative mass reaches the quantile."""
    index = (cdf < quantile).sum(-1, keepdim=True).clamp(max=GAP_BINS-1)
    high = cdf.gather(-1, index)
    low = cdf.gather(-1, (index-1).clamp_min(0)).masked_fill(index == 0, 0)
    position = index + ((quantile-low)/(high-low).clamp_min(1e-8)).clamp(0, 1) - .5
    return (MIN_SECONDS+GAP_STEP*position.squeeze(-1)).clamp(MIN_SECONDS, MAX_SECONDS)


@torch.inference_mode()
def predict(rows, config):
    if not rows:
        return []
    mode = config["mode"]
    device = "cuda" if mode == "semantic" and torch.cuda.is_available() else "cpu"
    x = inputs(rows, mode, device).cpu()
    ordinal = config.get("ordinal", False)
    if config.get("continuous") and not ordinal:
        from inference.backends.reading_graphs import ensemble
        mean = ensemble("continuous_period", lambda: network(x.size(1), config["width"]),
                        config["states"], x)
        return mean[:, 0].clamp(MIN_SECONDS, MAX_SECONDS).tolist()
    net = network(x.size(1), config["width"], GAP_BINS if ordinal else 1).eval()
    results = []
    for state in config["states"]:
        net.load_state_dict(state)
        prediction = net(x)
        results.append(prediction.softmax(-1).cumsum(-1) if ordinal else prediction[:, 0])
    mean = torch.stack(results).mean(0)
    if ordinal:
        mean = gap_quantile(mean, config.get("quantile", .5))
    return mean.clamp(MIN_SECONDS, MAX_SECONDS).tolist()


def boundary(left, right, inside, *, continuous=False):
    """Find the sentence seam where two streamed chunks meet."""
    parts = list(clauses(left, complete=True))
    if parts and parts[-1][1] in MARKS:
        index = len(parts)-1
        return next((r for r in seams(left+" "+right, inside, continuous=continuous) if r[0] == index), None)
    return None


def enabled(row, config):
    if row is None:
        return False
    if config.get("quoted_periods"):
        return row[1][0] and not row[1][3] and row[1][5]
    if config.get("within_paragraph") and row[1][3]:
        return False
    if config.get("dialogue"):
        cues = row[1]
        return not cues[3] and (cues[4] or cues[5] or any(cues[1:3]))
    return not config.get("selective") or eligible(row)


def duration_frames(baseline, seconds, config):
    from inference.models.vocoder import RATE, STEP
    weight = config.get("weight", 1.)
    return round((1-weight)*baseline + weight*seconds*RATE/STEP)


def adjust(text, inside, internal, counts, config, previous=None, following="", *, streaming=False):
    """Allocate a sentence gap before and after a streamed seam."""
    from inference.models.vocoder import RATE, STEP
    continuous = config.get("continuous", False)
    rows = [row for row in seams(text, inside, continuous=continuous) if enabled(row, config)]
    leading = boundary(previous[0], text, previous[2], continuous=continuous) if previous else None
    weight = config.get("weight", 1.)
    # A mixed gap depends on the original tail and lead. A shortened tail
    # would change that baseline, so only preallocate full predictions.
    trailing = boundary(text, following, inside, continuous=continuous) if following and weight == 1 else None
    if not enabled(leading, config):
        leading = None
    if not enabled(trailing, config):
        trailing = None
    candidates = rows + ([leading] if leading else []) + ([trailing] if trailing else [])
    values = iter(predict(candidates, config))

    for index, _, _ in rows:
        phone = internal[index]
        counts[phone] = duration_frames(counts[phone], next(values), config)
    if leading:
        tail = previous[1]
        counts[0] = max(counts[0], duration_frames(counts[0]+tail, next(values), config)-tail)
    if streaming and config.get("deferred"):
        parts = list(clauses(text, complete=True))
        if parts and parts[-1][1] in MARKS:
            # Emit a short decay now and allocate the rest when the next text arrives.
            counts[-1] = min(counts[-1], 6)
    if trailing:
        # Leave room for the next chunk's leading silence. Keep the usual tail
        # whenever it already fits within half of the predicted gap.
        half = round(next(values)*RATE/(2*STEP))
        counts[-1] = min(counts[-1], max(1, half))
