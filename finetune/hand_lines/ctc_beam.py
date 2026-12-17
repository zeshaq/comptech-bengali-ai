"""CPU CTC search for the frozen lines47 logical readers. Operate on integer channels only.

All scoring uses float64 natural logs. Average frame probabilities, not logits.
A prefix carries separate blank and nonblank mass. The optional character term
is a search weight, applied once on extension, never a calibrated probability.
Return original collapsed nonblank IDs. The caller applies order.logical once.
"""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np


CLASSES = 165
BEAM = 16
SEEDS = (1217, 1218, 1219)
FIT = {512: 4395, 768: 5801, 1024: 968, 1280: 67, 1536: 3}
FIT_PIN = "39eaf35f1c265c90ba6b6dfc8b808a1e6ead33b4c2ef5337dca51f35c0823810"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _pinned(path, digest):
    check(path.is_file() and not path.is_symlink(), "Expected ordinary training file")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == digest, "Changed training file")
    return raw


def _training_rows(root):
    """Only the pinned integer lengths and targets. No pixels, references or split metadata."""
    root = Path(root)
    check(root.is_dir() and not root.is_symlink(), "Missing training array directory")
    spec = json.loads(_pinned(root/"hashes.json", FIT_PIN))
    check(spec["version"] == "hand-lines-fit-v1" and spec["n"] == sum(FIT.values()), "Not the fitting split")

    def load(name, shape):
        raw = _pinned(root/name, spec["sha256"][name])
        array = np.load(BytesIO(raw), allow_pickle=False)
        check(array.shape == shape and array.dtype.str == "<i4" and array.flags.c_contiguous,
              "Different training layout")
        return array

    for width, n in FIT.items():
        sizes = load(f"lengths_{width}.npy", (n,))
        targets = load(f"targets_{width}.npy", (n, 128))
        check(0 < sizes.min() and sizes.max() <= 128 and 0 <= targets.min() and targets.max() <= 161
              and np.array_equal(targets != 0, np.arange(128) < sizes[:, None]), "Bad training target")
        for row, length in zip(targets, sizes, strict=True):
            yield row[:length].astype(np.uint8).tobytes()


class CharacterLM:
    """Interpolated character 4-gram. Each history resets at each line. No boundary tokens."""

    def __init__(self, lines, classes=CLASSES):
        check(2 <= classes <= 256, "Invalid channel count")
        self.classes = classes
        self.lines = self.tokens = 0
        counts = defaultdict(lambda: np.zeros(classes-1, dtype=np.float64))
        for line in lines:
            check(isinstance(line, bytes) and line and 0 < min(line) and max(line) < classes,
                  "Expected nonblank training channels")
            self.lines += 1
            self.tokens += len(line)
            for i, c in enumerate(line):
                for j in range(max(0, i-3), i+1):
                    counts[line[j:i]][c-1] += 1
        check(self.lines > 0, "Empty training stream")
        # Add-one unigram, including reserved labels. Higher orders interpolate with
        # four pseudo-observations drawn according to the shorter suffix.
        self._table = dict(counts)
        for history in sorted(self._table, key=len):
            v = self._table[history]
            n = v.sum()
            if history:
                v += 4*self._table[history[1:]]
                v /= n+4
            else:
                v += 1
                v /= n+classes-1
        for v in self._table.values():
            np.log(v, out=v)
            v += 3.
            v *= .20
            v.setflags(write=False)

    def weights(self, prefix):
        """Unseen contexts back off without assigning any character zero probability."""
        key = prefix[-3:]
        while key not in self._table:
            key = key[1:]
        return self._table[key]


def fit_lm(fit_dir):
    lm = CharacterLM(_training_rows(fit_dir))
    check((lm.lines, lm.tokens) == (11234, 474874), "Incomplete fitting data")
    return lm


def log_probs(logits):
    """Stable row log-softmax, with no flooring of improbable labels."""
    check(isinstance(logits, np.ndarray) and logits.ndim == 2 and logits.dtype == np.float32
          and 2 <= logits.shape[1] <= 256 and np.isfinite(logits).all(), "Expected finite FP32 logits")
    x = logits.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x-np.log(np.exp(x).sum(axis=1, keepdims=True))


def combine(traces):
    """Log of the equally weighted arithmetic mixture of frame probabilities."""
    return np.logaddexp.reduce(np.stack(traces), axis=0) - math.log(len(traces))


def greedy(logp):
    # Argmax breaks ties with the smallest ID. Collapse adjacent equal IDs before removing blanks.
    path = np.argmax(logp, axis=1).tolist()
    return [c for j, c in enumerate(path) if c and (j == 0 or c != path[j-1])]


def _select(scores, prefixes, width):
    """Keep the best unique strings. Include every boundary tie before sorting by length and IDs."""
    flat = scores.ravel()
    limit = np.partition(flat, -width)[-width] if len(flat) > width else -np.inf
    candidates = np.flatnonzero(flat >= limit if limit > -np.inf else flat > -np.inf)
    ranked = []
    for ix in candidates.tolist():
        parent, c = divmod(ix, scores.shape[1])
        prefix = prefixes[parent] + bytes([c]) if c else prefixes[parent]
        ranked.append((-flat[ix], len(prefix), prefix, parent, c))
    ranked.sort()
    return ranked[:width]


def search(logp, lm=None, width=BEAM):
    """Return ordered (byte sequence of label IDs, log weight) pairs. Blank is always channel 0.

    Every retained prefix can stay or append any nonblank. Distinct extensions
    cannot collide with each other. The only duplicate is an extension that
    equals another retained prefix. Merge that mass before beam pruning.
    """
    check(type(width) is int and width > 0 and logp.dtype == np.float64 and logp.ndim == 2
          and 2 <= logp.shape[1] <= 256 and (lm is None or lm.classes == logp.shape[1])
          and not np.isnan(logp).any() and np.isfinite(logp.max(axis=1)).all(), "Invalid search input")
    prefixes = [b""]
    pb, pn = np.array([0.]), np.array([-np.inf])
    ranked = [(0., 0, b"", 0, 0)]
    for frame in logp:
        cols = np.array([p[-1] if p else 0 for p in prefixes])
        rows = np.arange(len(prefixes))
        scores = np.logaddexp(pb, pn)[:, None] + frame
        blank = scores[:, 0].copy()
        # A repeated last character stays on the prefix unless separated by a blank.
        same = pn + frame[cols]
        scores[rows, cols] = pb + frame[cols]
        if lm is not None:
            for i, p in enumerate(prefixes):
                scores[i, 1:] += lm.weights(p)
        index = {p: i for i, p in enumerate(prefixes)}
        for i, p in enumerate(prefixes):
            if p and (j := index.get(p[:-1])) is not None:
                same[i] = np.logaddexp(same[i], scores[j, p[-1]])
                scores[j, p[-1]] = -np.inf
        # Column zero now represents preserving the prefix, including both CTC endings.
        scores[:, 0] = np.logaddexp(blank, same)
        ranked = _select(scores, prefixes, width)
        prefixes = [r[2] for r in ranked]
        pb = np.array([blank[i] if not c else -np.inf for _, _, _, i, c in ranked])
        pn = np.array([same[i] if not c else scores[i, c] for _, _, _, i, c in ranked])
    return [(p, float(-neg)) for neg, _, p, _, _ in ranked]


def decode(logits, lm):
    """One blind line. Pass three aligned FP32 frame matrices in seed order."""
    check(len(logits) == 3 and all(isinstance(x, np.ndarray) and x.shape == logits[0].shape for x in logits)
          and logits[0].shape in ((128, CLASSES), (192, CLASSES), (256, CLASSES))
          and isinstance(lm, CharacterLM) and lm.classes == CLASSES, "Wrong line or language model")
    traces = [log_probs(x) for x in logits]
    output = {}
    for index, (seed, x) in enumerate(zip((*SEEDS, None), [*traces, combine(traces)], strict=True)):
        suffix = f"-{seed}" if seed else ""
        # The individual baseline must reproduce direct FP32 argmax, even for
        # two distinct inputs separated by less than one log-softmax ULP.
        output["logical"+suffix if seed else "greedy"] = greedy(logits[index] if seed else x)
        output["beam"+suffix] = list(search(x)[0][0])
        output["beam_lm"+suffix] = list(search(x, lm)[0][0])
    return output
