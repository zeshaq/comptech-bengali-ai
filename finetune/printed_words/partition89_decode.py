"""Exact CPU decoding over measured gaps. No model, document or reference dependency.

For n internal gaps, pass n FP32 logits and n+1 rows of length n+1 through
1. Row i, offset j-i-1 stores the score of the word from i to j. Values
must be finite FP32 numbers converted losslessly to Python floats.
"""
import math
import struct


# Every binary32 is an integer multiple of this reciprocal, including subnormals.
DENOMINATOR = 1 << 149
LIMIT = float.fromhex("0x1.fffffep127")
F32 = struct.Struct("<f")


def units(value):
    if (type(value) is not float or not math.isfinite(value) or abs(value) > LIMIT
            or F32.unpack(F32.pack(value))[0] != value):
        raise ValueError("Expected a finite binary32 score")
    numerator, divisor = value.as_integer_ratio()
    return numerator*(DENOMINATOR//divisor)


def decode(logits, spans):
    stop = len(logits)+1
    if len(spans) != stop or any(len(row) != stop-i for i,row in enumerate(spans)):
        raise ValueError("Incomplete span triangle")
    unary = [0,*map(units,logits),0]
    edges = [[units(x)+unary[j] for j,x in enumerate(row,i+1)] for i,row in enumerate(spans)]
    # Prefix includes its right endpoint's logit. In a tie, retain the
    # path with fewer boundaries, then the earliest sequence of positions.
    forward, paths = [0], [()]
    for j in range(1,stop+1):
        best = min(range(j),key=lambda i:(-forward[i]-edges[i][j-i-1],len(paths[i]),paths[i]))
        forward.append(forward[best]+edges[best][j-best-1])
        paths.append(paths[best]+((j,) if j < stop else ()))
    backward = [0]*(stop+1)
    skip = [None]*stop
    for i in range(stop-1,-1,-1):
        # A partition avoiding cut k has one and only one arc i < k < j.
        # Sweep j backwards so each arc contributes to all interior k in
        # quadratic time. Suffix scores exclude the starting logit.
        top = None
        for j in range(stop,i,-1):
            right = edges[i][j-i-1]+backward[j]
            top = right if top is None else max(top,right)
            k = j-1
            if k > i:
                score = forward[i]+top
                if skip[k] is None or score > skip[k]:
                    skip[k] = score
        backward[i] = top
    if forward[stop] != backward[0]:
        raise ValueError("Contradictory path scores")
    chosen = set(paths[stop])
    margins, cuts = [], []
    for k in range(1,stop):
        include, omit = forward[k]+backward[k], skip[k]
        if max(include,omit) != forward[stop] or (include if k in chosen else omit) != forward[stop]:
            raise ValueError("Missing optimum")
        cuts.append(k in chosen)
        margins.append((include-omit)/DENOMINATOR)
    return dict(cuts=cuts,margins=margins,tied=0. in margins,score=forward[stop]/DENOMINATOR)
