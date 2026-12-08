import os


def packed_capacity(items, cap, total_value):
    # dp[c] = best value with weight <= c, packed one lane per capacity
    # into a big integer; lane-wise max via SWAR guard-bit subtraction.
    lane = total_value.bit_length() + 1
    lanes = cap + 1
    repunit = ((1 << (lane * lanes)) - 1) // ((1 << lane) - 1)
    guard = repunit << (lane - 1)
    full = (1 << (lane * lanes)) - 1
    dp = 0
    for w, v in items:
        cand = ((dp + v * repunit) << (lane * w)) & full
        # guard bit of each lane of d is set iff dp lane >= cand lane
        d = (dp | guard) - cand
        m = d & guard
        mask = m - (m >> (lane - 1))
        dp = cand ^ ((dp ^ cand) & mask)
    return dp >> (lane * cap)


def packed_value(items, cap, total_value, max_w):
    # dp[x] = min weight achieving value x (capped at cap+1), packed
    # one lane per value; lane-wise min via SWAR guard-bit subtraction.
    inf = cap + 1
    limit = inf + max_w
    lane = limit.bit_length() + 1
    lanes = total_value + 1
    repunit = ((1 << (lane * lanes)) - 1) // ((1 << lane) - 1)
    guard = repunit << (lane - 1)
    full = (1 << (lane * lanes)) - 1
    # Work with e[x] = inf - dp[x] (higher is better, 0 = unreachable),
    # so the shifted candidate clamps to 0 instead of leaking min-weight
    # 0 into lanes below the item's value.
    e = inf  # lane 0 only: value 0 needs weight 0
    for w, v in items:
        shifted = (e << (lane * v)) & full
        t = (shifted | guard) - w * repunit
        m = t & guard
        cand = t & (m - (m >> (lane - 1)))
        d = (e | guard) - cand
        m = d & guard
        mask = m - (m >> (lane - 1))
        e = cand ^ ((e ^ cand) & mask)
    # dp[x] <= cap iff e[x] >= 1; guard bit set iff e lane >= 1
    t = (e | guard) - repunit
    m = t & guard
    return (m.bit_length() - 1) // lane


def branch_and_bound(items, cap, node_cap):
    # Exact DFS in density order with fractional-knapsack upper bound.
    # Returns None if the node cap is exceeded (caller falls back).
    from bisect import bisect_right
    from functools import cmp_to_key

    def denser(a, b):
        lhs = a[1] * b[0]
        rhs = b[1] * a[0]
        return -1 if lhs > rhs else (1 if lhs < rhs else 0)

    it = sorted(items, key=cmp_to_key(denser))
    n = len(it)
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + it[i][0]
        pv[i + 1] = pv[i] + it[i][1]
    # greedy incumbent in density order, plus best single item
    best = 0
    room = cap
    got = 0
    for w, v in it:
        if v > best:
            best = v
        if w <= room:
            room -= w
            got += v
    if got > best:
        best = got
    nodes = 0

    def dfs(i, room, got):
        nonlocal best, nodes
        nodes += 1
        if nodes > node_cap:
            return False
        if got > best:
            best = got
        if i == n:
            return True
        # fractional bound over items[i:]
        j = bisect_right(pw, pw[i] + room, i + 1, n + 1) - 1
        bound = got + (pv[j] - pv[i])
        if j < n:
            left = room - (pw[j] - pw[i])
            if left:
                wj, vj = it[j]
                bound += (left * vj) // wj
        if bound <= best:
            return True
        w, v = it[i]
        if w <= room:
            if not dfs(i + 1, room - w, got + v):
                return False
        return dfs(i + 1, room, got)

    if dfs(0, cap, 0):
        return best
    return None


def meet_in_middle(items, cap):
    from bisect import bisect_right

    half = len(items) // 2

    def subsets(part):
        pairs = [(0, 0)]
        for w, v in part:
            pairs += [(sw + w, sv + v) for sw, sv in pairs if sw + w <= cap]
        return pairs

    right = subsets(items[half:])
    right.sort()
    rw = []
    rv = []
    top = -1
    for w, v in right:
        if v > top:
            top = v
            rw.append(w)
            rv.append(v)
    best = 0
    for w, v in subsets(items[:half]):
        k = bisect_right(rw, cap - w) - 1
        cand = v + rv[k]
        if cand > best:
            best = cand
    return best


def reduce_by_weight(items, cap):
    # At most cap//w items of weight w can be taken; keep the best ones.
    from itertools import groupby
    from operator import itemgetter

    items.sort()
    kept = []
    for w, group in groupby(items, itemgetter(0)):
        lst = list(group)
        k = cap // w
        if len(lst) > k:
            lst = lst[-k:]
        kept.extend(lst)
    return kept


def reduce_by_value(items, cap):
    # For one value, only the lightest items whose total weight fits
    # can ever be used; heavier same-value items are never needed.
    from itertools import groupby
    from operator import itemgetter

    swapped = sorted((v, w) for w, v in items)
    kept = []
    for v, group in groupby(swapped, itemgetter(0)):
        room = cap
        for _, w in group:
            if w > room:
                break
            room -= w
            kept.append((w, v))
    return kept


def solve_case(items, cap, total_w, total_v):
    n = len(items)
    if n == 0:
        return 0
    if total_w <= cap:
        return total_v
    if n == 1:
        return items[0][1]
    cap_cells = n * cap
    val_cells = n * total_v
    if n <= 30 and cap_cells > 300000 and val_cells > 300000:
        ans = branch_and_bound(items, cap, 2500)
        if ans is None:
            ans = meet_in_middle(items, cap)
        return ans
    if cap_cells <= val_cells:
        if n > cap // 4 and n > 64:
            items = reduce_by_weight(items, cap)
            if sum(w for w, _ in items) <= cap:
                return sum(v for _, v in items)
        return packed_capacity(items, cap, total_v)
    if n > total_v // 4 and n > 64:
        items = reduce_by_value(items, cap)
    max_w = max(w for w, _ in items)
    return packed_value(items, cap, total_v, max_w)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for entry in sorted(os.listdir(in_dir)):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(in_dir, name), "rb") as f:
        data = list(map(int, f.read().split()))
    answers = []
    if data:
        pos = 1
        for _ in range(data[0]):
            n = data[pos]
            cap = data[pos + 1]
            pos += 2
            seg = data[pos:pos + 2 * n]
            pos += 2 * n
            items = [(w, v) for w, v in zip(seg[0::2], seg[1::2])
                     if w <= cap and v > 0]
            if items:
                total_w = sum(w for w, _ in items)
                total_v = sum(v for _, v in items)
                answers.append(solve_case(items, cap, total_w, total_v))
            else:
                answers.append(0)
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    out_name = name[:-3] + ".out" if name else "answer.out"
    with open(os.path.join(out_dir, out_name), "w") as f:
        if answers:
            f.write("\n".join(map(str, answers)) + "\n")


if __name__ == "__main__":
    main()
