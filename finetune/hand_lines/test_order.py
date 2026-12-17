"""Synthetic tests and an optional aggregate audit using only the pinned fit targets."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import unittest

import order

FIT = "39eaf35f1c265c90ba6b6dfc8b808a1e6ead33b4c2ef5337dca51f35c0823810"
C, D, N, V = 97, 98, 129, 140
LEFT, MARK = 131, 162


def minimum(ids):
    return len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))


class OrderTests(unittest.TestCase):
    def test_consonant_runs_nukta_virama_and_repeated_bases(self):
        for sign, marker in zip((131, 136, 137), (162, 163, 164), strict=True):
            for run in ([C], [C, N], [D, V, C], [D, N, V, C, V, C, N]):
                source = [2, *run, sign, 2]
                copy = source.copy()
                encoded = order.encode(source)
                self.assertEqual(encoded, [2, marker, *run, 2])
                self.assertEqual(order.decode(encoded), (source, 0))
                self.assertEqual(source, copy)
        self.assertEqual(order.encode([C, C, LEFT]), [C, MARK, C])
        self.assertEqual(order.encode([C, LEFT, C]), [MARK, C, C])
        self.assertEqual(order.encode([C, LEFT, LEFT]), [MARK, C, LEFT])
        self.assertEqual(order.encode([C, LEFT, D, LEFT]), [MARK, C, MARK, D])

    def test_controls_boundaries_and_ambiguous_ends(self):
        for boundary in (1, 153, 154):
            self.assertEqual(order.encode([C, V, boundary, D, LEFT]), [C, V, boundary, MARK, D])
            self.assertEqual(order.encode([C, boundary, LEFT]), [C, boundary, LEFT])
        for seq in ([LEFT], [C, V, LEFT], [C, LEFT, N], [C, LEFT, V, D], [C, N, LEFT, N],
                    [C, V, D, LEFT, V], [N, N, LEFT], [V, LEFT]):
            self.assertEqual(order.encode(seq), seq)
            self.assertEqual(order.decode(seq), (seq, 0))

    def test_invalid_marker_recovery_and_count(self):
        for ids in ([MARK], [MARK, 153, D], [MARK, C, N, N], [MARK, D, V],
                    [MARK, V, D], [C, V, MARK, D], [C, N, V, MARK, D]):
            self.assertEqual(order.decode(ids), ([LEFT if x == MARK else x for x in ids], 1))
        self.assertEqual(order.decode([163, MARK, C, 164]), ([136, C, LEFT, 137], 2))
        self.assertEqual(order.decode([MARK, MARK, MARK]), ([LEFT]*3, 3))
        self.assertEqual(order.decode([]), ([], 0))

    def test_input_domain(self):
        for invalid in ([0], [True], [-1], [1.], [165], None, "131"):
            for fn in (order.encode, order.decode, order.logical):
                with self.assertRaises(ValueError):
                    fn(invalid)
        with self.assertRaises(ValueError):
            order.encode([MARK, C])

    def test_control_never_moves_markers(self):
        self.assertEqual(order.logical([]), ([], 0))
        self.assertEqual(order.decode([]), ([], 0))
        row = [MARK, C, 163, D, 164]
        self.assertEqual(order.logical(row), ([LEFT, C, 136, D, 137], 3))
        self.assertEqual(order.decode(row), ([C, LEFT, D, 136, 137], 1))
        self.assertEqual(order.logical([C, LEFT, C]), ([C, LEFT, C], 0))

    def test_exhaustive_short_sequences(self):
        # Include ill-formed sequences, split joins, repeated signs and controls.
        for n in range(7):
            for row in product([C, N, V, LEFT, 153, 1], repeat=n):
                encoded = order.encode(list(row))
                self.assertEqual(len(encoded), n)
                self.assertEqual(order.decode(encoded), (list(row), 0))

    def test_ctc_may_grow_or_shrink(self):
        for logical, before, after in (([C, LEFT, C], 3, 4), ([C, C, LEFT], 4, 3)):
            self.assertEqual((minimum(logical), minimum(order.encode(logical))), (before, after))


def checked(path, digest):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Expected regular fit file")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Wrong fit pin")
    return raw


def check_map(characters):
    ids = {ord(c): n for n, c in enumerate(characters, 1)}
    consonants = {*range(0x995, 0x9ba), 0x9dc, 0x9dd, 0x9df, 0x9ce}
    moves = {ids[cp]: i for i, cp in enumerate((0x9bf, 0x9c7, 0x9c8), 162)}
    if (len(ids) != order.SYMBOLS or set(ids[c] for c in consonants if c in ids) != order._CONSONANTS
            or moves != order._MOVE or (ids[0x9bc], ids[0x9cd]) != (order._NUKTA, order._VIRAMA)):
        raise ValueError("Different class assignments")


def audit(root):
    """Workstation only. No images, private index, diagnostic data or model imports."""
    from io import BytesIO
    import numpy as np

    vocab = json.loads(checked(root / "vocabulary.json", order.VOCABULARY_SHA256))
    check_map(vocab["characters"])
    fit = root / "fit"
    pins = json.loads(checked(fit / "hashes.json", FIT))["sha256"]

    def array(kind, bucket):
        name = f"{kind}_{bucket}.npy"
        return np.load(BytesIO(checked(fit / name, pins[name])), allow_pickle=False)

    totals = Counter()
    per_sign = Counter()
    distribution = Counter()
    digest = sha256()
    for bucket in (512, 768, 1024, 1280, 1536):
        targets, lengths = array("targets", bucket), array("lengths", bucket)
        for labels, n in zip(targets, lengths, strict=True):
            if not 0 < n <= 128 or np.any(labels[n:]):
                raise ValueError("Invalid padding")
            original = labels[:n].tolist()
            encoded = order.encode(original)
            if (len(encoded) != len(original) or order.decode(encoded) != (original, 0)
                    or order.logical(original) != (original, 0)):
                raise ValueError("Sequence did not round-trip")
            digest.update(bytes([len(encoded), *encoded]))
            a, b = minimum(original), minimum(encoded)
            moved = sum(token in order._LITERAL for token in encoded)
            per_sign.update(token for token in encoded if token in order._LITERAL)
            distribution[b-a] += 1
            totals.update(lines=1, length=len(original), moved=moved, changed_lines=int(encoded != original),
                          changed_positions=sum(x!=y for x, y in zip(original, encoded, strict=True)),
                          left_literal=sum(token in order._MOVE for token in encoded), logical_steps=a, ordered_steps=b,
                          shorter=int(a>b), longer=int(a<b), equal=int(a==b))
            for name, steps in (("logical", a), ("ordered", b)):
                totals[name+"_max"] = max(totals[name+"_max"], steps)
                slack = bucket//4 - steps
                if slack < 0:
                    raise ValueError("Insufficient CTC frames")
                key = name+"_min_slack"
                totals[key] = min(totals.get(key, slack), slack)
    if totals["lines"] != 11234 or totals["length"] != 474874:
        raise ValueError("Incomplete fit set")
    return dict(totals, per_marker=per_sign, delta_steps=distribution, stream_sha256=digest.hexdigest())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), sort_keys=True))
    else:
        unittest.main()
