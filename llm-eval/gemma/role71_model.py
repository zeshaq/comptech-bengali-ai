"""Fixed local label readers for study 71. The neural and logistic inputs exclude every value."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter
import unicodedata as ud

import numpy as np
from safetensors.torch import load_file, save_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import line_roles_control as syntax
else:
    import line_roles_control as syntax

SYNTAX = "5d7f9ea5170882f63a8748e9569b8984a2078e09cbf4bc9ee4e64d1d08e3a3a9"
SEEDS = (1217, 1218, 1219)
BATCH = 32
WIDTHS = (2, 3, 4, 5, 7, 11)
EPOCHS = 60
FIELD = ("id", "total", "date")
MODELS = ("logistic", *(f"cnn-{s}" for s in SEEDS))
READERS = ("null", "rules", *MODELS, "ensemble", "agreement")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    check(path.is_file() and not path.is_symlink(), "Expected a regular file")
    return sha256(path.read_bytes()).hexdigest()


def encode(row):
    return (json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n").encode()


def write(path, obj):
    with path.open("xb") as stream:
        stream.write(encode(obj))
    return digest(path)


def setup():
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
          all(os.environ.get(k) == "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"))
          and digest(Path(syntax.__file__)) == SYNTAX, "Use the reviewed CPU-only single-thread environment")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def candidates(text):
    """Bind exact offsets to the shared syntax, then discard all typed literals for the learned readers."""
    rows = []
    for key, span, label in syntax._parts(text):
        kind = syntax.FIELDS.index(key)
        label = ud.normalize("NFC", label).casefold()
        check(1 <= len(label) <= 128 and not any(c.isdecimal() or 0xe000 <= ord(c) <= 0xe002 for c in label),
              "Bad candidate label")
        rows.append((span["line"], (kind, label), span["start"], span["end"]))
    check(len(rows) == len({r[0] for r in rows}) == 6
          and Counter(k for _, (k, _), _, _ in rows) == {0: 2, 1: 2, 2: 2}, "Unexpected candidate roster")
    return rows


def collect(pairs):
    table = defaultdict(Counter)
    for row, ann in pairs:
        check(row["id"] == ann["id"] and len(ann["occurrences"]) == 6, "Mismatched annotations")
        for (line, key, a, b), item in zip(candidates("\n".join(row["lines"])), ann["occurrences"], strict=True):
            check((line, FIELD[key[0]], a, b) == (item["line"], item["field"], item["start"], item["end"])
                  and type(item["current"]) is bool, "Bad typed span")
            table[key][item["current"]] += 1
    keys = sorted(table)
    counts = [[table[k][False], table[k][True]] for k in keys]
    return keys, counts


def documents(keys):
    return [chr(0xe000+i)+label for i, label in keys]


def vectorizer(**extra):
    return TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, sublinear_tf=True,
                           norm="l2", **extra)


def linear_scores(model, keys):
    vec = vectorizer(vocabulary=model["terms"])
    vec.idf_ = np.array(model["idf"], dtype=np.float64)
    x = vec.transform(documents(keys))
    raw = x @ np.array(model["coef"], dtype=np.float64) + model["bias"]
    return 1/(1+np.exp(-raw))


def fit_linear(keys, targets):
    vec = vectorizer()
    x = vec.fit_transform(documents(keys))
    # One unit of weight per distinct phrase even when both classes use that phrase.
    weights = np.stack([1-targets, targets], axis=1)
    row, y = np.nonzero(weights)
    clf = LogisticRegression(C=4, solver="lbfgs", max_iter=500, tol=1e-8)
    clf.fit(x[row], y, sample_weight=weights[row, y])
    model = dict(terms=vec.get_feature_names_out().tolist(), idf=vec.idf_.tolist(),
                 coef=clf.coef_[0].tolist(), bias=float(clf.intercept_[0]))
    check(clf.n_iter_[0] < 500 and np.allclose(clf.predict_proba(x)[:, 1],
          linear_scores(model, keys), rtol=0, atol=1e-12), "Logistic replay mismatch")
    return model, int(clf.n_iter_[0])


def symbols(keys, alphabet):
    lookup = {ch: j for j, ch in enumerate(alphabet, 5)}
    rows = torch.zeros(len(keys), 129, dtype=torch.long)
    for i, (field, label) in enumerate(keys):
        check(type(field) is int and 0 <= field < 3 and 1 <= len(label) <= 128, "Bad training form")
        values = [2+field, *[lookup.get(ch, 1) for ch in label]]
        rows[i, :len(values)] = torch.tensor(values)
    return rows


class Role(nn.Module):
    """All convolution windows start at real tokens. Out-of-range context is zero."""
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(5+size, 32, padding_idx=0)
        self.filters = nn.ModuleList(nn.Conv1d(32, 48, w) for w in WIDTHS)
        self.head = nn.Sequential(nn.Dropout(.25), nn.Linear(2*48*len(WIDTHS), 1))

    def forward(self, ids):
        mask = (ids != 0).unsqueeze(1)
        length = mask.sum(-1)
        x = self.embedding(ids).transpose(1, 2)
        pooled = []
        for conv, w in zip(self.filters, WIDTHS, strict=True):
            v = F.gelu(conv(F.pad(x, (0, w-1))))
            pooled.append(v.masked_fill(~mask, -torch.inf).amax(-1))
            pooled.append((v*mask).sum(-1)/length)
        return self.head(torch.cat(pooled, 1)).squeeze(1)


def fit_neural(seed, ids, targets, size, path):
    check(seed in SEEDS and len(ids) == len(targets), "Bad training plan")
    torch.manual_seed(seed)
    shuffled = torch.Generator().manual_seed(71000+seed)
    model = Role(size)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    losses, order = [], sha256()
    tick = perf_counter()
    for _ in range(EPOCHS):
        perm = torch.randperm(len(ids), generator=shuffled)
        order.update(perm.numpy().tobytes())
        total = 0.
        for take in perm.split(BATCH):
            opt.zero_grad(set_to_none=True)
            x = ids[take]
            # Same valid windows and padding at the end of every phrase.
            x = x[:, :int((x != 0).sum(1).max())]
            loss = F.binary_cross_entropy_with_logits(model(x), targets[take])
            check(torch.isfinite(loss).item(), "Nonfinite fit")
            loss.backward()
            opt.step()
            total += loss.item()*len(take)
        losses.append(total/len(ids))
    elapsed = perf_counter()-tick
    check(not path.exists() and not path.is_symlink() and all(
          torch.isfinite(v).all().item() for v in model.state_dict().values()), "Invalid model state")
    save_file(model.state_dict(), path)
    state = load_file(path, device="cpu")
    check(set(state) == set(model.state_dict()) and all(torch.equal(v, state[k]) for k, v in
          model.state_dict().items()), "Weight replay failed")
    return dict(weights=digest(path), seed=seed, seconds=elapsed, epochs=EPOCHS, order=order.hexdigest(),
                losses=losses, steps=EPOCHS*((len(ids)+BATCH-1)//BATCH), parameters=sum(p.numel() for p in model.parameters()))


@torch.inference_mode()
def neural_scores(model, ids):
    model.eval()
    return torch.cat([model(x).sigmoid() for x in ids.split(BATCH)]).tolist()


def decide(text, rows, probabilities):
    """Return null for an empty or ambiguous selection, regardless of equality of literals."""
    empty = dict.fromkeys(syntax.FIELDS)
    answers = dict(null=empty, rules=syntax.select(text))
    votes = {}
    for j, (line, key, _, _) in enumerate(rows):
        scores = probabilities[key]
        check(set(scores) == set(MODELS) and all(type(p) is float and 0 <= p <= 1 for p in scores.values()),
              "Missing or invalid label scores")
        votes[j] = dict(scores, ensemble=sum(scores[f"cnn-{s}"] for s in SEEDS)/len(SEEDS))
    for method in (*MODELS, "ensemble"):
        values = {}
        for index, field in enumerate(syntax.FIELDS):
            active = [line for j, (line, key, _, _) in enumerate(rows)
                      if key[0] == index and votes[j][method] > .5]
            values[field] = active[0] if len(active) == 1 else None
        answers[method] = values
    answers["agreement"] = {f: answers["rules"][f] if all(
        answers[m][f] == answers["rules"][f] for m in MODELS) else None for f in syntax.FIELDS}
    for result in answers.values():
        syntax.bind(text, result)
    return answers
