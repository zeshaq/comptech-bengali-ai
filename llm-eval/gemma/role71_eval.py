"""Study 71. Offline authored Bengali role panel and exact replay.

Edition 1 uses only generated values and the published syntax binder.
No model, previous corpus, fitted parameter or selector is consulted.
Only inputs/pages.jsonl is blind. verify(root, pin) returns a private
ordered list of (page, reference) dict pairs for an offline scorer.
"""
import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path
from random import Random
import re
from tempfile import TemporaryDirectory
import unicodedata as ud

import line_roles_control as binder


VERSION = "receipt-roles-71-v1"
BINDER = "5d7f9ea5170882f63a8748e9569b8984a2078e09cbf4bc9ee4e64d1d08e3a3a9"
NUMBER, TOTAL, DATE = FIELDS = binder.FIELDS
CHANGES = ("swap_roles", "swap_values", "withdraw", "reinstate",
           "create_conflict", "resolve_conflict", "create_duplicate", "resolve_duplicate")
PAIR = tuple(combinations(range(1, 9), 2))
GROUPS = range(96)
BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def require(truth, reason):
    if not truth:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def pack(obj):
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def nfc(text):
    return ud.normalize("NFC", text)


def random(*parts):
    return Random("/".join(map(str, (VERSION, *parts))))


def design():
    """One row per source. Assign the two unchanged claims independently of wording."""
    plan = []
    for i, field in enumerate(FIELDS):
        x, y = FIELDS[(i+1)%3], FIELDS[(i+2)%3]
        rng = random("source", i)
        negative = {}
        for other in (x,y):
            reasons = ["absent"]*6 + ["duplicate"]*4 + ["conflict"]*4
            rng.shuffle(reasons)
            negative[other] = reasons
        for change in CHANGES:
            states = [(0,1), (1,0), (1,1), (1,1) if change.startswith("swap") else (0,0)]
            rng.shuffle(states)
            for a, b in states:
                plan.append({field: change, x: "unique" if a else negative[x].pop(),
                             y: "unique" if b else negative[y].pop()})
        require(not any(negative.values()), "Incomplete role design")
    return plan


def kind(op):
    if op == "swap_roles":
        return "turn"      # one unique state at each position
    if op in ("swap_values", "unique"):
        return "both"      # two unique states at the same position
    if op in CHANGES:
        return "one"       # one unique state only
    return "none"


def partitions(vertices):
    """All partitions of the line numbers into unordered pairs."""
    if not vertices:
        yield ()
        return
    for i in range(1, len(vertices)):
        for rest in partitions(vertices[1:i]+vertices[i+1:]):
            yield ((vertices[0], vertices[i]), *rest)


def capacities(rng):
    # Start with one ineligible group for each pair. On sixteen pairs, put
    # two both-state groups in opposite directions. On eight more, replace
    # one of them by two one-state groups. On four, use a turn and two
    # opposite one-state groups. Choose three disjoint perfect matchings
    # for the twelve pairs to give every physical line the same frequency.
    choices = list(partitions(tuple(range(1,9))))
    special = []
    for _ in range(3):
        special.extend(rng.choice([x for x in choices if set(x).isdisjoint(special)]))
    return dict(none=PAIR, turn=special[:4], one=special*2,
                both=special[4:] + [x for x in PAIR if x not in special]*2)


def allocate(groups, candidates, placed, rng):
    """Assign pair copies by bipartite matching. Other fields already own some positions."""
    free = {}
    for g in groups:
        used = {p for pair in placed[g].values() for p in pair}
        free[g] = [i for i, (a,b) in enumerate(candidates) if a not in used and b not in used]
        rng.shuffle(free[g])
    owner = {}

    def assign(g, seen):
        for i in free[g]:
            if i not in seen:
                seen.add(i)
                if i not in owner or assign(owner[i], seen):
                    owner[i] = g
                    return True
        return False

    require(len(groups) == len(candidates), "Incorrect layout quota")
    if all(assign(g, set()) for g in sorted(groups, key=lambda x: len(free[x]))):
        return {g: candidates[i] for i, g in owner.items()}
    return None


def orient(field, plan, placed, rng):
    # Store the selected position first, before swapping in the second state.
    # Each directed pair must contribute exactly two unique states.
    bins = defaultdict(lambda: defaultdict(list))
    for g in GROUPS:
        bins[placed[g][field]][kind(plan[g][field])].append(g)
    for pair, kinds in bins.items():
        a = pair if rng.randrange(2) else pair[::-1]
        b = a[::-1]
        placed[kinds["none"][0]][field] = rng.choice((a,b))
        if kinds["turn"]:
            placed[kinds["turn"][0]][field] = rng.choice((a,b))
            placed[kinds["one"][0]][field] = a
            placed[kinds["one"][1]][field] = b
        else:
            placed[kinds["both"][0]][field] = a
            for g in kinds["both"][1:] + kinds["one"]:
                placed[g][field] = b


def noise(placed, rng):
    """Orient cycles of the unused pair graph to balance both other line types."""
    edges = {g: set(range(1,9)).difference(*r.values()) for g,r in enumerate(placed)}
    while edges:
        u = min(edges[min(edges)])
        while moves := [g for g, edge in edges.items() if u in edge]:
            g = rng.choice(moves)
            v, = edges.pop(g) - {u}
            placed[g]["noise"] = u, v
            u = v


def direction(positions, separate):
    """Which orientation has the lexicographically first sequence of line types?"""
    mask = [None]*8
    for i, f in enumerate(FIELDS):
        for j in positions[f]:
            mask[j-1] = i
    for i,j in enumerate(positions["noise"]):
        mask[j-1] = 3 + i*int(separate)
    return mask < mask[::-1]


def rebalance(plan, placed):
    # Reversing the two locations for every source with one unordered pair
    # preserves the directed margins. Minimize residual preference for the
    # earlier answer in canonical layouts, with notes merged or distinct.
    directions = [[direction(row, b) for row in placed] for b in (False, True)]
    for f in FIELDS:
        flips = {(0,0): ()}
        for pair in PAIR:
            rows = [g for g in GROUPS if tuple(sorted(placed[g][f])) == pair]
            counts = []
            for directions_by_group in directions:
                hits = 0
                for g in rows:
                    a,b = placed[g][f]
                    first = (a < b) == directions_by_group[g]
                    k = kind(plan[g][f])
                    hits += int(k == "turn") + first*(2*int(k == "both") + int(k == "one"))
                counts.append(hits)
            x,y = counts
            new = {}
            for (i,j), selected in flips.items():
                for u,v,extra in ((x,y,()), (4-x,4-y,(pair,))):
                    key = i+u, j+v
                    choice = selected+extra
                    if key not in new or (len(choice),choice) < (len(new[key]),new[key]):
                        new[key] = choice
            flips = new
        best = min(flips, key=lambda xy: ((xy[0]-56)**2+(xy[1]-56)**2, len(flips[xy]), xy))
        for row in placed:
            if tuple(sorted(row[f])) in flips[best]:
                row[f] = row[f][::-1]


def layout(plan):
    """Construct exact positional balance before choosing any text or values."""
    for trial in range(512):
        rng = random("layout", trial)
        quotas = [capacities(rng) for _ in FIELDS]
        placed = [{} for _ in GROUPS]
        # Reserve the rare split-direction slots for field 3 before filling field 2.
        order = [(0,k) for k in quotas[0]] + [(2,"turn")] + [(1,k) for k in quotas[1]]
        order.extend((2,k) for k in quotas[2] if k != "turn")
        for i,k in order:
            f = FIELDS[i]
            chosen = allocate([g for g in GROUPS if kind(plan[g][f]) == k], quotas[i][k], placed, rng)
            if not chosen:
                break
            for g, pair in chosen.items():
                placed[g][f] = pair
        else:
            for f in FIELDS:
                orient(f, plan, placed, rng)
            noise(placed, rng)
            rebalance(plan, placed)
            return placed, trial
    raise ValueError("No complete layout found")


# All statements below were authored for this study. The same positive
# stems can occur as revoked entries. Only the local qualifier changes.
ISSUED = {
    NUMBER: (
        "এই রসিদের নিজস্ব নম্বর",
        "এ রসিদটির ক্রমিক সংখ্যা",
        "চলতি রসিদের পরিচিতি নম্বর",
        "এই রসিদের জন্য বরাদ্দ ক্রমিক",
        "এই বিক্রয় রসিদের নম্বর",
        "এই কেনার রসিদটির নিজস্ব ক্রমিক",
        "এ রসিদ চেনার একক নম্বর",
        "এই রসিদ যে নম্বরে জারি হয়েছে",
        "বর্তমান রসিদকে দেওয়া ক্রমিক নম্বর",
        "এখানে দেওয়া রসিদটির নিজস্ব নম্বর",
        "এই রসিদখানাকে দেওয়া নিজস্ব নম্বর",
        "রসিদ হিসেবে এই কাগজটির নিজস্ব ক্রমিক",
        "খাতায় এই রসিদের জন্য রাখা নিজস্ব নম্বর",
        "এই রসিদের পরিচয় হিসেবে যে নম্বর দেওয়া হল",
        "বই থেকে কাটা এই রসিদখানার ক্রমিক নম্বর",
        "এই রসিদ জারির সময় একে দেওয়া নম্বর",
        "বিক্রেতা এই রসিদটিকে যে ক্রমিক নম্বর দিয়েছেন",
        "এই রসিদ খুঁজে পেতে যে নিজস্ব নম্বরটি লাগবে",
        "ক্রেতাকে দেওয়া বর্তমান রসিদটির পরিচায়ক সংখ্যা",
        "এই কাগজটিই কেনার রসিদ, এর নিজস্ব নম্বর",
        "চালানের নয়, খোদ এই রসিদটির নম্বর",
        "এটি ক্রয়াদেশের নম্বর নয়, এই রসিদের ক্রমিক",
        "এই রসিদের নিজস্ব নম্বর, লেনদেনের সংকেত নয়",
        "বিক্রির খাতায় এই রসিদের নিজস্ব ক্রমিক সংখ্যা",
        "বর্তমান রসিদের নম্বর, সঙ্গে দেওয়া চালানের নয়",
        "রসিদের বইয়ের নম্বর বাদে এই রসিদটির নিজস্ব ক্রমিক",
        "নকলেও যে নম্বর বদলাবে না, এই রসিদের নিজস্ব নম্বর",
        "এই কেনাকাটার প্রমাণ হিসেবে জারি করা রসিদটির নিজস্ব নম্বর",
        "পণ্যের গায়ে লেখা নম্বরটি নয়, এই বিক্রয় রসিদের নিজস্ব ক্রমিক",
        "এই রসিদটিকে অন্য সব রসিদ থেকে আলাদা করে যে নিজস্ব নম্বর",
    ),
    TOTAL: (
        "এই কেনার চূড়ান্ত মোট দাম",
        "সব মিলিয়ে এই ক্রয়ের সর্বমোট",
        "এবারের কেনাকাটার শেষ মোট খরচ",
        "এই পুরো বিক্রির চূড়ান্ত মূল্য",
        "সব সমন্বয়ের পর এই ক্রয়ের মোট",
        "এবারের গোটা কেনাকাটার চূড়ান্ত ব্যয়",
        "এই রসিদে সব মিলিয়ে চূড়ান্ত ক্রয়মূল্য",
        "সকল খরচ ধরে এই কেনাকাটার শেষ মোট",
        "এই বিক্রিতে ছাড় ও করসহ চূড়ান্ত মোট",
        "এই বিলে সব সমন্বয় শেষে সর্বমোট মূল্য",
        "এই কেনাকাটায় খরচ হল সব মিলিয়ে যত",
        "সব খাত মেলানোর পর এই ক্রয়ের সর্বমোট দাম",
        "ছাড় কেটে সব খরচ ধরে এই গোটা ক্রয়ের মোট",
        "এই কেনাকাটার শেষ হিসাব, কর ও মাশুলসহ মোট",
        "সমস্ত সমন্বয় শেষে এই রসিদের পূর্ণ ক্রয়মূল্য",
        "এখানে কেনা সবকিছুর দাম ও আনুষঙ্গিক খরচ মিলিয়ে শেষ মোট",
        "যা যা ছাড় ছিল বাদ দিয়ে সব খরচসহ এই ক্রয়ের মোট",
        "এই রসিদের সব পণ্য, কর, মাশুল আর ছাড় মিলিয়ে সর্বমোট",
        "এই কেনায় খরচের চূড়ান্ত যোগফল, সব সমন্বয় করা আছে",
        "কর আর খরচ যোগ করে ছাড় বাদে এই বিক্রির সর্বশেষ মোট মূল্য",
        "কিস্তির অঙ্ক নয়, এই গোটা কেনাকাটার শেষ মোট দাম",
        "এই ক্রয়ের চূড়ান্ত মোট খরচ, শুধু বাকি টাকাটা নয়",
        "জমার অঙ্কের সঙ্গে গুলিয়ে ফেলবেন না, এটি গোটা কেনার শেষ মোট",
        "নগদ যা নেওয়া হল তা নয়, এই কেনাকাটার চূড়ান্ত মোট খরচ",
        "শুধু পণ্যের দাম নয়, সব সমন্বয় শেষে এই ক্রয়ের সর্বমোট",
        "বকেয়া আলাদা, এই রসিদের গোটা কেনাকাটার চূড়ান্ত মূল্য",
        "এই রসিদে চূড়ান্ত মোট খরচ, অগ্রিম দিয়েছেন কি না তা নির্বিশেষে",
        "সব ছাড় ও প্রযোজ্য মাশুল মেলানোর পরে এই রসিদের গোটা কেনার দাম",
        "পাওনা বা ফেরত নয়, এই কেনাকাটায় সব মিলে খরচের চূড়ান্ত অঙ্ক",
        "ফেরতের টাকা নয়, সব সমন্বয় করে এই পুরো কেনাকাটার যা মোট মূল্য দাঁড়াল",
    ),
    DATE: (
        "এই রসিদ প্রথম জারির দিন",
        "এ রসিদ প্রথম ইস্যুর তারিখ",
        "প্রথমবার এ রসিদ জারির তারিখ",
        "এই রসিদ প্রথম যেদিন ইস্যু হয়",
        "চলতি রসিদের প্রথম জারির তারিখ",
        "এই ক্রয় রসিদের প্রথম ইস্যুর দিন",
        "এই রসিদখানা প্রথম জারি হয় যে তারিখে",
        "প্রথম দফায় এই রসিদটি যেদিন জারি হল",
        "বর্তমান রসিদ প্রথম ইস্যু করা হয় এই দিনে",
        "এখানে দেওয়া রসিদের একেবারে প্রথম জারির দিন",
        "এই বিক্রির রসিদটি প্রথম যে তারিখে জারি করা হয়",
        "বিক্রেতা প্রথমবার এই রসিদ ইস্যু করেন যে তারিখে",
        "এই কেনাকাটার রসিদ প্রথম ইস্যু করার ক্যালেন্ডার তারিখ",
        "ক্রেতার নামে এই রসিদটি প্রথম যেদিন জারি করা হয়েছিল",
        "রসিদ খাতায় এই রসিদের প্রথম ইস্যুর জন্য লেখা তারিখ",
        "কেনার প্রমাণ হিসেবে এ রসিদ প্রথম জারির তারিখ",
        "এই কাগজে যে রসিদ আছে সেটির একেবারে প্রথম ইস্যুর দিন",
        "এই ক্রয়ের রসিদটি যে দিনটিতে প্রথম ইস্যু হয়েছিল",
        "এই রসিদ প্রথম জারির তারিখ, পুনর্মুদ্রণের নয়",
        "পণ্য পাঠানোর দিন নয়, এই রসিদের প্রথম ইস্যুর দিন",
        "নকল তোলার তারিখ বাদে, এই রসিদটি প্রথম জারির দিন",
        "এই বিক্রয় রসিদের প্রথম ইস্যুর তারিখ, খসড়া লেখার নয়",
        "জমা নেওয়ার দিন আলাদা হতে পারে, এটি এ রসিদের প্রথম জারির দিন",
        "এই রসিদের প্রথম জারির তারিখ, নকলেও যা বদলায় না",
        "প্রথমবার এই রসিদ যে তারিখে ইস্যু হয়, আবার ছাপার দিন নয়",
        "আবেদন কবে করা হয়েছিল তা নয়, প্রথম যে দিন এই রসিদ জারি হয়",
        "মেয়াদ গণনার তারিখ থেকে আলাদা, এই রসিদ প্রথম ইস্যুর তারিখ",
        "এই রসিদ প্রথম জারি করার দিন, পরে কবে ছাপা হল তা নয়",
        "পণ্যের চালান নয়, এই বিক্রির রসিদটি প্রথম ইস্যু করার তারিখ",
        "ক্রয়ের দিন দিয়ে অনুমান নয়, এ রসিদ প্রথম জারির লিখিত তারিখ",
    ),
}

# Independent documents or transactions. Reusing the exact same literal
# or exchanging the values here does not impose an order on the pair.
OTHER = {
    NUMBER: (
        "সরবরাহকারীর রসিদের নম্বর",
        "আলাদা চালানটির ক্রমিক নম্বর",
        "অন্য দোকানের রসিদের নম্বর",
        "সঙ্গে আনা অন্য রসিদের নিজস্ব ক্রমিক",
        "অন্য বিক্রির রসিদের পরিচিতি নম্বর",
        "সংযুক্ত পরিবহন রসিদের নিজস্ব নম্বর",
        "মাল পাঠানোর পৃথক চালানের নিজস্ব নম্বর",
        "বাইরের প্রতিষ্ঠানের দেওয়া রসিদের নম্বর",
        "সঙ্গে দেওয়া মেরামতের রসিদ যে নম্বরে জারি হয়েছে",
        "এই রসিদের সঙ্গে রাখা ক্রয়াদেশটির পরিচায়ক নম্বর",
        "এখানে উল্লেখ করা আলাদা কেনাকাটার রসিদের নম্বর",
        "পণ্য বদলের আলাদা রসিদটি শনাক্ত করার নিজস্ব ক্রমিক",
        "চালানের সঙ্গে অন্য বিক্রেতা যে রসিদ পাঠিয়েছেন তার নম্বর",
        "এই রসিদের নম্বর নয়, সংযুক্ত অন্য রসিদটির নিজস্ব ক্রমিক",
        "এই কেনার রসিদে লেখা অন্য প্রতিষ্ঠানের রসিদের নিজস্ব নম্বর",
        "নিজস্ব ক্রমিক হিসেবে পাশের দোকানের রসিদে যে নম্বরটি বসানো হয়েছে",
    ),
    TOTAL: (
        "অন্য কেনার চূড়ান্ত মোট খরচ",
        "পৃথক ক্রয়াদেশের সর্বমোট মূল্য",
        "ভিন্ন বিক্রির রসিদের চূড়ান্ত মোট",
        "অন্য দোকানের বিলের শেষ মোট দাম",
        "সঙ্গের আলাদা বিলটিতে সব মিলিয়ে মোট",
        "অন্য ক্রেতার কেনার হিসাব শেষে সর্বমোট",
        "আগের কেনাকাটায় সব সমন্বয় শেষে মোট খরচ",
        "অন্য এক চালানের পণ্যগুলির চূড়ান্ত মোট দাম",
        "পৃথক কেনাকাটার রসিদে ছাড় ও করসহ শেষ মোট মূল্য",
        "অন্য বিক্রির হিসাব থেকে নেওয়া সর্বমোট ক্রয়মূল্য",
        "সঙ্গে জোড়া অন্য রসিদটিতে সব সমন্বয়ের পর চূড়ান্ত মোট",
        "ক্রেতা এর আগে আরেকবার যা কিনেছিলেন তার চূড়ান্ত মোট খরচ",
        "এই কেনাকাটার বাইরে আলাদা অর্ডারটির সব মাশুলসহ মোট মূল্য",
        "পুরোনো বিক্রির রসিদ দেখে টুকে রাখা সেই কেনার সর্বমোট দাম",
        "এই রসিদের মোট নয়, তুলনার জন্য দেওয়া ভিন্ন কেনার চূড়ান্ত মোট",
        "সমস্ত খরচ আর ছাড় মেলানোর পর পাশের দোকানের বিলে যে সর্বমোট ছিল",
    ),
    DATE: (
        "অন্য রসিদ প্রথম জারির দিন",
        "সঙ্গের চালান প্রথম ইস্যুর তারিখ",
        "ভিন্ন কেনার রসিদ প্রথম জারির তারিখ",
        "আলাদা বিলটি প্রথম ইস্যু করার তারিখ",
        "সরবরাহকারীর রসিদের প্রথম জারির দিন",
        "অন্য বিক্রির রসিদ প্রথম যে দিন জারি হয়",
        "সঙ্গে থাকা পরিবহন রসিদের প্রথম ইস্যুর তারিখ",
        "অন্য দোকানের রসিদটি যে তারিখে প্রথম জারি হয়েছিল",
        "পৃথক কেনাকাটার প্রমাণপত্র প্রথমবার ইস্যু করা হয় যেদিন",
        "অন্য বিক্রেতার পাঠানো চালানটি প্রথম ইস্যু করার দিন",
        "অন্য কেনার গ্যারান্টিপত্রটি প্রথম যে তারিখে জারি করা হয়",
        "সংশ্লিষ্ট অন্য রসিদের প্রথম ইস্যুর জন্য লেখা তারিখ",
        "মেরামতের আলাদা রসিদটি যে তারিখে প্রথম ইস্যু করা হয়েছে",
        "এই রসিদ নয়, সঙ্গে থাকা অন্য রসিদটি প্রথম জারি করার তারিখ",
        "দলিল হিসেবে আনা অন্য দোকানের বিলটি প্রথম যেদিন জারি করা হয়",
        "অন্য কেনাকাটার কাগজে যে রসিদ আছে সেটি প্রথম ইস্যুর তারিখ",
    ),
}

# The secondary line precedes / falls below the answer, or follows /
# exceeds it. ID distractors have no meaningful chronological order.
BELOW = {
    NUMBER: (
        "ক্রেতার সদস্য নম্বর", "পণ্য রাখার টিকিটের নম্বর", "এই রসিদে লেখা চালান নম্বর",
        "সংশ্লিষ্ট ক্রয়াদেশের ক্রমিক নম্বর", "এই রসিদের ক্রেতাকে বরাদ্দ সদস্য নম্বর",
        "মাল পৌঁছানোর জন্য বাহককে দেওয়া চালানের নম্বর",
        "রসিদটিতে যে পণ্যের উল্লেখ আছে তার গায়ের ক্রমিক নম্বর",
        "এই রসিদ ধরে পণ্য ফেরত চাইতে আলাদা আবেদনের জন্য দেওয়া নম্বর",
    ),
    TOTAL: (
        "প্রথম কিস্তির অঙ্ক", "এই মোটের মধ্যে আগাম দেওয়া অংশ",
        "এই বিলে শুধু একটি পণ্যের দাম", "মোট দামের যে অংশ আগেই জমা পড়েছে",
        "এই রসিদে কেবল মাল পাঠানোর খরচ", "চূড়ান্ত মোটে ধরা প্যাকেট করার খরচ",
        "সর্বমোট খরচের মধ্যে শুধু বসানোর মজুরি", "এই কেনাকাটার কেবল যাতায়াতের মাশুল",
        "এই কেনাকাটার মোট দামে যে অংশটি প্রথম কিস্তিতে মিটেছে",
        "সর্বমোটের মধ্যে শুধু একটি পণ্য সরবরাহের জন্য যত মাশুল ধরা হয়েছে",
    ),
    DATE: (
        "ক্রয়াদেশ দেওয়ার দিন", "আগের রসিদ প্রথম জারির দিন",
        "আগাম ফরমাশ জমা দেওয়ার তারিখ", "রসিদ জারির আগের আবেদনের তারিখ",
        "প্রথমে পণ্যটি চেয়ে ফরমাশ পাঠানোর দিন", "এই রসিদ জারির আগে যেদিন বায়না নেওয়া হয়েছিল",
        "এই কেনাকাটার আগে যে রসিদ দেওয়া হয়েছিল সেটির প্রথম ইস্যুর তারিখ",
        "বর্তমান রসিদের আগে বাতিল করে দেওয়া রসিদটি প্রথম জারির লিখিত তারিখ",
    ),
}
NEAR_COMPONENT = (
    "দামি জিনিসটির একার মূল্য", "মোটের মধ্যে আগাম জমা দেওয়া অংশ",
    "এ রসিদের সবচেয়ে দামি পণ্যটির মূল্য", "মোট খরচের মধ্যে যে অংশ আগে আদায় হয়েছে",
    "মোট দাম থেকে যে অংশটি ইতিমধ্যে কিস্তিতে মিটেছে", "চূড়ান্ত মোটে ধরা মূল যন্ত্রটির একার দাম",
    "সব খরচ মিলিয়ে যা মোট এসেছে তার মধ্যে অগ্রিম হিসেবে যত নেওয়া হয়েছে",
    "কিস্তিগুলো যোগ করলে এই মোট মূল্যের যে অংশটুকু দেওয়া হয়েছে",
)

ABOVE = {
    NUMBER: (
        "কেনার ফরমাশের নম্বর", "জমা নেওয়ার ভাউচারের ক্রমিক",
        "এই পণ্যটির নিবন্ধন নম্বর", "এ রসিদের ক্রেতার হিসাব নম্বর",
        "এই রসিদে দেওয়া পণ্য পৌঁছানোর টিকিট নম্বর",
        "এই ক্রয়ের সঙ্গে খোলা সেবার অনুরোধটির নিজস্ব নম্বর",
        "মালের নিশ্চয়তাপত্রে আলাদা পরিচয় হিসেবে লেখা ক্রমিক নম্বর",
        "এই রসিদের নম্বর দিয়ে খুঁজে পাওয়া বিক্রির খাতাটির নিজস্ব নম্বর",
    ),
    TOTAL: (
        "ফেরতের আগে নেওয়া নগদ", "ক্রেতার বাড়তি টাকাসহ জমা",
        "খুচরা ফেরত দেওয়ার আগে জমা টাকা", "ফেরত অংশসহ ক্রেতার দেওয়া মোট নগদ",
        "এই রসিদ মেটাতে যত নগদ দিলেন, ফেরতসহ",
        "ক্রেতা যা দিয়েছেন, খুচরা ফেরানোর আগের মোট",
        "চূড়ান্ত মোটের চেয়ে বেশি যে অঙ্কের নোট গুনে নেওয়া হল",
        "ফেরতের টাকাটুকু বাদ দেওয়ার আগে ক্রেতার কাছ থেকে নেওয়া মোট নগদ",
    ),
    DATE: (
        "রসিদের নকল তোলার দিন", "এই রসিদ আবার ছাপার তারিখ",
        "প্রথম ইস্যুর পর নকল দেওয়ার দিন", "এই রসিদের প্রথম পুনর্মুদ্রণের তারিখ",
        "রসিদ জারির পর পণ্য বদলের শেষ দিন", "এ রসিদে কেনা পণ্যটির নিশ্চয়তার মেয়াদ শেষ",
        "এই রসিদ প্রথম জারির পরে ক্রেতা যে তারিখে প্রতিলিপি চাইলেন",
        "রসিদটি প্রথম ইস্যু হওয়ার পর নকল কাগজ দেওয়া হয়েছিল যেদিন",
    ),
}

QUALIFIERS = (
    ("{} (ভুক্তি বহাল)", "{} (ভুক্তি বাতিল)"),
    ("{} (লেখাটি ঠিক আছে)", "{} (লেখাটি তুলে নেওয়া হল)"),
    ("{} (তথ্যটি বহাল)", "{} (তথ্যটি প্রত্যাহৃত)"),
    ("{} (বাদ দেওয়া হয়নি)", "{} (বাদ দেওয়া হয়েছে)"),
    ("{} (এই ঘরটি কার্যকর)", "{} (এই ঘরটি বাতিল)"),
    ("{} (কাটা হয়নি)", "{} (কেটে দেওয়া হয়েছে)"),
    ("{}, এই তথ্য বাতিল হয়নি", "{}, এই তথ্য বাতিল হয়েছে"),
    ("{}, এই লেখাটি রাখা হল", "{}, এই লেখাটি বাদ গেল"),
    ("{}, কথাটি প্রত্যাহার করা হয়নি", "{}, কথাটি প্রত্যাহার করা হয়েছে"),
    ("এই লেখাটি বহাল আছে, {}", "এই লেখাটি তুলে নেওয়া হয়েছে, {}"),
    ("এই তথ্য প্রত্যাহার হয়নি, {}", "এই তথ্য প্রত্যাহার হয়েছে, {}"),
    ("এই ঘরের তথ্য কার্যকর, {}", "এই ঘরের তথ্য বাতিল, {}"),
    ("বাতিল নয় এই তথ্য, {}", "বাতিল এই তথ্য, {}"),
    ("যে লেখাটি রেখে দেওয়া হল, {}", "যে লেখাটি বাদ দেওয়া হল, {}"),
    ("বহাল রাখা তথ্যটি হল {}", "বাতিল করা তথ্যটি হল {}"),
    ("এই ভুক্তি বহাল রইল, {}", "এই ভুক্তি বাতিল হল, {}"),
)

SHOP = (
    ("পলাশছায়া", "সোনাপাতা", "সকালবেলা", "কদমতলা", "বাঁশবন", "নীলমেঘ",
     "মাটিরঙ", "শিশিরকণা", "কাগজনদী", "শাপলাবিল", "জলরোদ", "হলুদডানা"),
    ("বিপণি", "পসরা", "সম্ভার", "বিক্রয়কেন্দ্র", "বাজার", "দোকানঘর", "ভাণ্ডার", "বিতান"),
)
NOTE = (
    ("রসিদের লেখাগুলো পড়ে নিন", "পণ্য গুনে নিন", "খুচরা বুঝে নিন", "রসিদটি যত্নে রাখুন",
     "ছাপা নম্বরটি দেখে নিন", "মোট খরচ মিলিয়ে নিন", "তারিখটি দেখে নিন", "কাগজের উল্টো পিঠও দেখুন",
     "প্রয়োজনে নকল চেয়ে নিন", "রসিদের ভাঁজ খুলে দেখুন", "ছাড়ের হিসাব মিলিয়ে নিন", "মাল পরীক্ষা করে নিন"),
    ("ভুল হলে জানান", "প্রশ্ন থাকলে বলুন", "অস্পষ্ট হলে জানান", "ধন্যবাদ", "সহায়তা চাইতে পারেন",
     "দরকারে রসিদ সঙ্গে আনুন", "প্রয়োজনে কাউন্টারে আসুন", "ফেরতের নিয়ম জেনে নিন"),
)


# The status pair for a position is in state order. A swap is applied
# after choosing labels and values. A local retraction never propagates.
ACTIVE, REVOKED, UNRELATED = "current", "revoked", "unrelated"
SMALL = {NUMBER: "other_id", TOTAL: "component", DATE: "earlier"}
LARGE = {NUMBER: "other_id", TOTAL: "tender", DATE: "later"}
DECOR = ("", "()", "[]", "“”")
SEPS = (":", "—", "=", "|")


def tags(op, field, relation, j):
    on, off, other = (ACTIVE,)*2, (REVOKED,)*2, (UNRELATED,)*2
    alternative = (SMALL[field] if relation > 0 else LARGE[field],)*2
    if op.startswith("swap"):
        return on, other
    if op == "unique":
        if relation == 0:
            return on, off if j < 6 else other
        return on, alternative if j < 8 else off if j < 10 else other
    if op == "absent":
        return (off if j < 6 else other), other
    if op in ("duplicate", "conflict"):
        return on, on
    if op in ("withdraw", "reinstate"):
        return ((ACTIVE,REVOKED) if op == "withdraw" else (REVOKED,ACTIVE)), alternative
    return on, ((REVOKED,ACTIVE) if op.startswith("create_") else (ACTIVE,REVOKED))


def profiles(plan, field):
    """Counterbalance form and length across four-source blocks within each operation."""
    rng = random("surface", field)
    groups = defaultdict(list)
    for i,row in enumerate(plan):
        groups[row[field]].append(i)
    choices = {}
    for op, rows in groups.items():
        rng.shuffle(rows)
        for start in range(0, len(rows), 4):
            side = list(product((False,True), repeat=2))
            rng.shuffle(side)
            polarity = rng.choice((-1,1))
            narrow = rng.choice((False, True))
            seps, wraps, forms = [rng.sample(range(4), 4) for _ in range(3)]
            for k, i in enumerate(rows[start:start+4]):
                short, left = side[k]
                if op == "unique":
                    relation = (-1,0,1)[start//12]
                elif "duplicate" in op:
                    relation = 0
                else:
                    relation = polarity if short == left else -polarity
                roles = tags(op, field, relation, (start+k)%12)
                choices[i] = (roles, relation, short, left, SEPS[seps[k]], DECOR[wraps[k]], forms[k],
                              field == TOTAL and left == narrow)
    return choices


def values(rng, field, form, relation, used, small):
    """Keep both values the same width and script. Do not reuse numeric keys in this field."""
    for _ in range(500):
        if field == NUMBER:
            prefix = "".join(rng.choices("কখগচজটডতদনপফবমরলসহ", k=rng.choice((1,2))))
            prefix += rng.choice(("-", "/"))
            width = 5+form
            length = width - int(rng.randrange(4) == 0)
            raw = rng.sample(range(10**(length-1), 10**length), 2)
            show = [prefix + str(x).zfill(width) for x in raw]
        elif field == TOTAL:
            # The same ranges for both signs, independent of claim type.
            # Small bills allow a large relative component or cash excess.
            if small:
                raw = [rng.randrange(23, 91)*5, rng.randrange(104, 200)*5]
            else:
                first = rng.randrange(210, 1810)*5
                raw = [first, first+rng.randrange(4,161)*5]
            show = [(f"৳{x}", f"{x:,} টাকা", f"৳ {x:,}.০০", f"{x}.০০ টাকা")[form] for x in raw]
            raw = [x*100 for x in raw]
        else:
            day = date(2018,1,1)+timedelta(days=rng.randrange(2700))
            pair = (day, day+timedelta(days=rng.randrange(1,180)))
            fmt = ("%d/%m/%Y", "%Y-%m-%d", "%d.%m.%Y", "%d-%m-%Y")[form]
            raw = [x.toordinal() for x in pair]
            show = [x.strftime(fmt) for x in pair]
        if not used.intersection(raw):
            ids = sorted(range(2), key=lambda i: raw[i], reverse=relation > 0)
            if relation == 0:
                ids[1] = ids[0] = rng.choice(ids)
            used.update(raw[i] for i in ids)
            return [show[i].translate(BN) for i in ids]
    raise ValueError("No unused literal pair")


def wording(field, roles, qualifier, small):
    """Each option comprises a stem and the two visible variants in state order."""
    if roles[0] in (ACTIVE, REVOKED):
        for stem in ISSUED[field]:
            yield stem, tuple(nfc(qualifier[int(tag == REVOKED)].format(stem)) for tag in roles)
    else:
        if roles[0] == UNRELATED:
            stems = OTHER[field]
        elif field == NUMBER:
            stems = BELOW[field] + ABOVE[field]
        else:
            stems = BELOW[field] if roles[0] == SMALL[field] else ABOVE[field]
            if roles[0] == "component" and not small:
                stems = NEAR_COMPONENT
        for stem in stems:
            yield stem, (nfc(stem), nfc(stem))


def labels(rng, field, roles, short, small, usage):
    # Choose the state containing a sole claim when one exists. Both swap
    # variants keep the same length contrast since literal lengths match.
    state = next((s for s in (0,1) if sum(t[s] == ACTIVE for t in roles) == 1), 0)
    for _ in range(64):
        forms = []
        for tags_for_side in roles:
            qualifier = rng.choice(QUALIFIERS)
            if tags_for_side == (ACTIVE, ACTIVE) and rng.randrange(3):
                qualifier = ("{}", "{}")
            forms.append(list(wording(field, tags_for_side, qualifier, small)))
        best = None
        for (sx,x),(sy,y) in product(*forms):
            if sx == sy:
                continue
            dif = len(y[state])-len(x[state])
            words = len(y[state].split())-len(x[state].split())
            sign = 1 if short else -1
            if not (1 <= dif*sign <= 22 and 1 <= words*sign <= 4):
                continue
            key = (usage[sx]+usage[sy], max(usage[sx],usage[sy]), rng.random())
            if best is None or key < best[0]:
                best = key, sx, sy, x, y
        if best:
            _, a, b, x, y = best
            usage.update((a,b))
            return x, y
    raise ValueError("Infeasible label lengths")


def cell(label, value, tag, left, sep, wrap):
    shown = wrap[0]+value+wrap[1] if wrap else value
    parts = (shown,label) if left else (label,shown)
    line = f" {sep} ".join(parts)
    start = line.index(value)
    return line, dict(start=start, end=start+len(value), current=tag == ACTIVE, role=tag)


def rows_for_field(plan, field):
    options = profiles(plan, field)
    used, usage, result = set(), Counter(), {}
    for g in random("fill", field).sample(GROUPS, len(GROUPS)):
        op = plan[g][field]
        roles, relation, short, left, sep, wrap, form, small = options[g]
        literals = values(random("literal",g,field), field, form, relation, used, small)
        captions = labels(random("caption",g,field), field, roles, short, small, usage)
        result[g] = []
        for s in (0,1):
            pair = []
            for j in (0,1):
                a = 1-j if s and op == "swap_roles" else j
                b = 1-j if s and op == "swap_values" else j
                pair.append(cell(captions[a][s], literals[b], roles[a][s], left, sep, wrap))
            result[g].append(pair)
    return result


def reason(occurrences, lines):
    claims = [p for p in occurrences if p["current"]]
    if len(claims) == 1:
        return claims[0]["line"], "unique"
    if not claims:
        return None, "absent"
    return None, "duplicate" if len({literal(lines,p) for p in claims}) == 1 else "conflict"


def literal(lines, p):
    return lines[p["line"]-1][p["start"]:p["end"]]


def page_id(lines):
    return digest("\n".join(lines).encode())


def group_id(keys):
    return digest("\n".join(sorted(keys)).encode())


def generate():
    plan = design()
    placed, attempt = layout(plan)
    entries = {f: rows_for_field(plan, f) for f in FIELDS}
    signs = [nfc(a+" "+b) for a,b in product(*SHOP)]
    notices = [nfc(a+"। "+b+"।") for a,b in product(*NOTE)]
    random("header").shuffle(signs)
    random("notice").shuffle(notices)
    records = []
    for g,row in enumerate(plan):
        target, = [f for f in FIELDS if row[f] in CHANGES]
        bundle = []
        for s,r in product((0,1),repeat=2):
            lines = [""]*8
            positions = {k: [9-i if r else i for i in pair] for k,pair in placed[g].items()}
            sign, note = positions["noise"]
            lines[sign-1], lines[note-1] = signs[g], notices[g]
            candidates, answers, reasons = {}, {}, {}
            for f in FIELDS:
                items = []
                for loc,(line, detail) in zip(positions[f], entries[f][g][s], strict=True):
                    lines[loc-1] = line
                    items.append(dict(line=loc, **detail))
                candidates[f] = sorted(items, key=lambda p: p["line"])
                answers[f], reasons[f] = reason(candidates[f], lines)
            key = page_id(lines)
            ref = dict(id=key, group=None, target=target, change=row[target], state=s, order=r,
                       answers=answers, reasons=reasons, candidates=candidates)
            bundle.append((dict(id=key, lines=lines), ref))
        group = group_id(p["id"] for p,_ in bundle)
        for _, ref in bundle:
            ref["group"] = group
        records.extend(bundle)
    return sorted(records, key=lambda p: p[0]["id"]), attempt
