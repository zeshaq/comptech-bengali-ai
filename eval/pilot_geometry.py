"""Proposed printed-pilot geometry only. No text, scoring, routing or release decision.

Pass lists or tuples of open polygon rings in one original image frame. Bounds
are pixel edges, inclusive from (0, 0) to (width, height). Either winding is
valid. Parse decimal JSON coordinates with parse_float=Decimal for lossless input.
A finite Python float denotes its shortest round-trip decimal spelling. All
subsequent operations are exact, including clipping and the assignment cost.

Intended for word polygons on ordinary pages. Concave outlines, holes, repeated
closing points and collinear vertices are invalid. Vertex checks are quadratic
in ring size. Bounding-box pruning and independent components help sparse pages,
but crowded overlaps or very high precision can still be expensive. A caller
must enforce its own input size and time budgets and account for invalid pages.
"""
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from heapq import heappop, heappush
from math import isfinite


_ONE = Fraction(1)


def _dimensions(width, height):
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("Expected positive integer page dimensions")


def _coordinate(x, limit):
    if type(x) is float and isfinite(x):
        x = Fraction(str(x))
    elif type(x) is Decimal and x.is_finite() and 0 <= x <= limit:
        x = Fraction(x)
    if type(x) not in (int, Fraction) or not 0 <= x <= limit:
        raise ValueError("Expected a finite coordinate within the original page")
    return x


def _side(a, b, p):
    return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])


def _area2(ring):
    return sum(ring[i-1][0]*y - ring[i-1][1]*x for i, (x, y) in enumerate(ring))


def polygon(points, width, height):
    """Return a strictly convex ring starting at the smallest (x, y), positive signed area."""
    _dimensions(width, height)
    if not isinstance(points, (list, tuple)) or len(points) < 3:
        raise ValueError("Expected three or more ordered vertices")
    ring = []
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError("Expected (x, y) vertices")
        ring.append((_coordinate(p[0], width), _coordinate(p[1], height)))
    if _area2(ring) < 0:
        ring.reverse()
    # Checking just successive turns would accept some self-crossing stars.
    # Every directed edge must strictly support all its nonincident vertices.
    for i, b in enumerate(ring):
        prev = (i-1) % len(ring)
        if any(_side(ring[prev], b, p) <= 0 for k, p in enumerate(ring) if k not in (prev, i)):
            raise ValueError("Expected a simple, strictly convex polygon")
    start = ring.index(min(ring))
    return tuple(ring[start:]+ring[:start])


@dataclass(frozen=True)
class _Region:
    ring: tuple
    bounds: tuple
    area2: int | Fraction


def _region(points, width, height):
    ring = polygon(points, width, height)
    x, y = zip(*ring)
    return _Region(ring, (min(x), min(y), max(x), max(y)), _area2(ring))


def _clip(points, a, b):
    """Clip a convex ring against the closed left half-plane of a directed edge."""
    result = []
    prev = points[-1]
    x = _side(a, b, prev)
    for curr in points:
        y = _side(a, b, curr)
        if x < 0 < y or y < 0 < x:
            t = Fraction(x, x-y)
            result.append(tuple(u + t*(v-u) for u, v in zip(prev, curr)))
        if y >= 0:
            result.append(curr)
        prev, x = curr, y
    return result


def _iou(a, b, *, eligible_only=False):
    if a.ring == b.ring:
        return _ONE
    x0, y0, x1, y1 = a.bounds
    x2, y2, x3, y3 = b.bounds
    w = min(x1, x3) - max(x0, x2)
    h = min(y1, y3) - max(y0, y2)
    if w <= 0 or h <= 0:
        return Fraction(0)
    total = a.area2+b.area2
    # Intersection / union >= 1/2 iff 3 * intersection >= sum of areas.
    if eligible_only and 3*min(a.area2, b.area2, 2*w*h) < total:
        return Fraction(0)
    if a.area2 == 2*(x1-x0)*(y1-y0) and b.area2 == 2*(x3-x2)*(y3-y2):
        intersection = 2*w*h
    else:
        clipped = a.ring
        for i, end in enumerate(b.ring):
            clipped = _clip(clipped, b.ring[i-1], end)
            if len(clipped) < 3:
                return Fraction(0)
        intersection = _area2(clipped)
    return Fraction(intersection, total-intersection)


def iou(a, b, width, height):
    """Exact intersection over union of two validated original-page polygons."""
    return _iou(_region(a, width, height), _region(b, width, height))


def _edges(gold, predictions, links=None):
    # End events precede starts at the same x. A shared edge has no area.
    events = []
    for side, regions in enumerate((gold, predictions)):
        for i, reg in enumerate(regions):
            events.append((reg.bounds[0], True, side, i))
            events.append((reg.bounds[2], False, side, i))
    active = ({}, {})
    edges = defaultdict(dict)
    for _, opening, side, i in sorted(events):
        if not opening:
            del active[side][i]
            continue
        region = (gold, predictions)[side][i]
        top, bottom = region.bounds[1::2]
        for k, other in active[1-side].items():
            if top >= other.bounds[3] or bottom <= other.bounds[1]:
                continue
            j, ref = (i, k) if side else (k, i)
            value = _iou(region, other, eligible_only=links is None)
            # r = I/(A+B-I). Compare 2*I to min(A, B) with exact arithmetic.
            if links is not None and (2*value*(region.area2+other.area2)
                                      >= (1+value)*min(region.area2, other.area2)):
                links.append((j, ref))
            if 2*value.numerator >= value.denominator:
                edges[j][ref] = value
        active[side][i] = region
    return edges


def _augment(graph, potential, source, sink):
    """One shortest residual path. Potentials keep reduced costs nonnegative."""
    dist, parent = {source: (0, 0)}, {}
    heap = [(0, 0, source)]
    while heap:
        loss, tie, u = heappop(heap)
        if dist[u] != (loss, tie):
            continue
        loss += potential[u][0]
        tie += potential[u][1]
        for v, (weight, rank) in graph[u].items():
            cost = loss + weight - potential[v][0], tie + rank - potential[v][1]
            if v not in dist or cost < dist[v]:
                dist[v] = cost
                parent[v] = u
                heappush(heap, (*cost, v))
    if sink not in parent:
        return False
    for v, (loss, tie) in dist.items():
        a, b = potential[v]
        potential[v] = a + loss, b + tie
    v = sink
    while v != source:
        u = parent[v]
        a, b = graph[u].pop(v)
        graph[v][u] = -a, -b
        v = u
    return True


def _component(rows, cols, edges):
    """Unit-capacity flow. Exhaust augmenting paths for maximum cardinality."""
    n, m = len(rows), len(cols)
    if m == 1:
        i = cols[0]
        return [(min(rows, key=lambda j: (-edges[j][i], j)), i)]
    # When rows can independently attain their first choice all three
    # objectives are met. Duplicate detections also have a closed form.
    if n <= m:
        best = [min(edges[j], key=lambda i: (-edges[j][i], i)) for j in rows]
        if len(set(best)) == n:
            return list(zip(rows, best))
    first = edges[rows[0]]
    if all(edges[j] == first for j in rows):
        best = sorted(cols, key=lambda i: (-first[i], i))[:n]
        return list(zip(rows, sorted(best)))
    source, sink = n+m, n+m+1
    graph = [{} for _ in range(n+m+2)]
    # At fixed flow, minimize sum(1-IoU), then prefer the lexicographically
    # earliest sorted (prediction, reference) pairs. Give each prediction one
    # base-(m+1) digit, unmatched 0, earliest reference m. Subtract the reward
    # from a common per-edge offset so even perfect edges start nonnegative.
    ranks = {i: k for k, i in enumerate(cols)}
    offset = (m+1)**n
    place = offset
    for j, row in enumerate(rows):
        graph[source][j] = 0, 0
        place //= m+1
        for i, value in edges[row].items():
            k = ranks[i]
            graph[j][n+k] = 1-value, offset-(m-k)*place
    for k in range(m):
        graph[n+k][sink] = 0, 0
    potential = [(0, 0)]*len(graph)
    while _augment(graph, potential, source, sink):
        pass
    return [(rows[j], col) for k, col in enumerate(cols) for j in graph[n+k] if j < n]


def _assign(edges):
    """Partition by shared references. Isolated vertices cannot affect any pair."""
    reverse = defaultdict(list)
    for j, row in edges.items():
        for i in row:
            reverse[i].append(j)
    result, used = [], set()
    for first in edges:
        if first in used:
            continue
        rows, cols, stack = [], set(), [first]
        while stack:
            j = stack.pop()
            if j not in used:
                used.add(j)
                rows.append(j)
                for i in edges[j]:
                    if i not in cols:
                        cols.add(i)
                        stack.extend(reverse[i])
        result.extend(_component(sorted(rows), sorted(cols), edges))
    return tuple(sorted(result))


def match(gold, predictions, width, height):
    """Return sorted (prediction index, reference index) pairs at polygon IoU >= 1/2.

    Maximize count, then exact total IoU, then choose the lexicographically
    smallest pair tuple. All indices are zero-based in caller order. Empty
    rosters give no pairs. Both sides are always validated, even on blank pages.
    """
    _dimensions(width, height)
    if not all(isinstance(side, (list, tuple)) for side in (gold, predictions)):
        raise ValueError("Expected two sequences of polygons")
    refs = [_region(points, width, height) for points in gold]
    proposed = [_region(points, width, height) for points in predictions]
    return _assign(_edges(refs, proposed))


def match_and_links(gold, predictions, width, height):
    """Return primary matches and all pairs covering at least half the smaller polygon.

    The second tuple is for detecting potential splits, merges and duplicates.
    Neither ordering nor assignment of a primary match depends on those links.
    """
    _dimensions(width, height)
    if not all(isinstance(side, (list, tuple)) for side in (gold, predictions)):
        raise ValueError("Expected two sequences of polygons")
    refs = [_region(points, width, height) for points in gold]
    proposed = [_region(points, width, height) for points in predictions]
    links = []
    return _assign(_edges(refs, proposed, links)), tuple(sorted(links))
