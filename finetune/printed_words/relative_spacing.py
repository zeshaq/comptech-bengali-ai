"""Development candidate for routing the parent and narrow boundary heads.

Pass two aligned lists of raw Python logits from the same RobustLine contexts.
Keep a zero threshold on the return value. A cut's logit belongs to the selected
head and has no interpretation as a probability of the routed decision.

Constants were chosen on synthetic development lines. Short words, mixed
spacing, different resolutions and other scripts require independent testing.
"""
from math import inf, isfinite


def _check(extent, gaps, broad, narrow):
    if len(gaps) != len(broad) or len(gaps) != len(narrow):
        raise ValueError("Expected one result per head per gap")
    if not extent and not gaps:
        return
    if len(extent) != 4 or not all(type(v) is int for v in extent):
        raise ValueError("Expected integer ink extent")
    previous, y, end, bottom = extent
    if not (0 <= previous < end and 0 <= y < bottom):
        raise ValueError("Invalid ink extent")
    for (left, right), one, two in zip(gaps, broad, narrow, strict=True):
        if type(left) is not int or type(right) is not int or not previous < left < right < end:
            raise ValueError("Expected distinct ordered internal gaps with intervening ink")
        if (type(one) not in (float, int) or type(two) not in (float, int)
                or not isfinite(one) or not isfinite(two)):
            raise ValueError("Invalid cut logit")
        previous = right


def route(extent, gaps, broad, narrow):
    """Select raw logits for one entire line using only ink geometry and the two heads.

    Every parent cut is retained. For narrow-only proposals the margin must cover
    a width cost and a cost for leaving a short fragment near an edge or a competing
    proposal. A margin exactly covering the cost wins. These costs are heuristics.
    """
    _check(extent, gaps, broad, narrow)
    output = list(broad)
    if not gaps:
        return output
    start, top, end, bottom = extent
    h = bottom - top
    votes = [i for i in range(len(gaps)) if broad[i] >= 0 or narrow[i] >= 0]
    widths = [gaps[i][1] - gaps[i][0] for i in votes]
    wide = [broad[i] >= 0 and 10 * w >= 3 * h for i, w in zip(votes, widths, strict=True)]
    candidates = []
    for j, i in enumerate(votes):
        left, right = gaps[i]
        if broad[i] >= 0:
            candidates.append((i, left, right, inf))
            continue
        # A clear conventional gap protects nearby ordinary words. Limit its reach
        # to four proposals in each direction, even on very long lines.
        window = slice(max(0, j - 4), j + 5)
        if any(wide[window]):
            continue
        local = sorted(widths[window])
        typical = local[3 * len(local) // 4]
        small = 12 * widths[j] < h or 5 * widths[j] < 3 * typical
        margin = narrow[i] - (6 if small else 0)
        if margin >= 0:
            candidates.append((i, left, right, margin))

    # Simultaneous decisions. An equal or stronger neighbor competes on that
    # side. A weaker neighbor cannot suppress a better proposal. Each side costs
    # six logit units per missing height below 2.5 heights of horizontal span.
    for j, (i, left, right, margin) in enumerate(candidates):
        if broad[i] >= 0:
            continue
        lo, hi = start, end
        if j and candidates[j - 1][3] >= margin:
            lo = candidates[j - 1][2]
        if j + 1 < len(candidates) and candidates[j + 1][3] >= margin:
            hi = candidates[j + 1][1]
        short = max(0, 5*h - 2*(left-lo)) + max(0, 5*h - 2*(hi-right))
        if margin >= 3 * short / h:
            output[i] = narrow[i]
    return output


def route_batch(lines, broad_flat, narrow_flat):
    """Flattened logits in Line.contexts order, after collecting *all* chunks."""
    if len(broad_flat) != len(narrow_flat):
        raise ValueError("Unpaired heads")
    output = []
    for line in lines:
        first = len(output)
        stop = first + len(line.gaps)
        output.extend(route(line.extent, line.gaps, broad_flat[first:stop], narrow_flat[first:stop]))
    if len(output) != len(broad_flat):
        raise ValueError("Unconsumed logits")
    return output
