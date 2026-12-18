"""Futoshiki Blitz solver.

Bitmask candidate domains per cell, fixpoint constraint propagation
(row/column singleton elimination, hidden singles, and inequality
bound tightening through empty cells), then MRV backtracking only if
propagation stalls. Reads /input/<id>.in -> /output/<id>.out in the
harness; stdin -> stdout when run by hand with piped input.
"""
import glob
import os
import sys


def solve_one(n, grid, cons):
    """grid: flat list of n*n ints (0=empty). cons: (a, b) meaning a < b.
    Returns flat solved list."""
    full = (1 << n) - 1  # bit v-1 set <=> value v still possible
    dom = [full] * (n * n)
    for i, v in enumerate(grid):
        if v:
            dom[i] = 1 << (v - 1)
    rows = [[r * n + c for c in range(n)] for r in range(n)]
    cols = [[r * n + c for r in range(n)] for c in range(n)]
    units = rows + cols
    peers = [[] for _ in range(n * n)]
    for unit in units:
        for i in unit:
            peers[i].extend(j for j in unit if j != i)
    less = [[] for _ in range(n * n)]    # cells that must be greater
    greater = [[] for _ in range(n * n)]  # cells that must be smaller
    for a, b in cons:
        less[a].append(b)
        greater[b].append(a)

    def propagate(dom):
        """Tighten domains to a fixpoint. Returns dom or None if dead."""
        changed = True
        while changed:
            changed = False
            # Singleton elimination along rows/columns.
            for i, d in enumerate(dom):
                if d == 0:
                    return None
                if d & (d - 1) == 0:
                    for j in peers[i]:
                        if dom[j] & d and dom[j] != d:
                            dom[j] &= ~d
                            if dom[j] == 0:
                                return None
                            changed = True
            # Hidden singles: a value with one home in a unit goes there.
            for unit in units:
                seen_once = 0
                seen_twice = 0
                for i in unit:
                    seen_twice |= seen_once & dom[i]
                    seen_once |= dom[i]
                if seen_once != full:
                    return None
                singles = seen_once & ~seen_twice
                while singles:
                    bit = singles & -singles
                    singles ^= bit
                    for i in unit:
                        if dom[i] & bit and dom[i] != bit:
                            dom[i] = bit
                            changed = True
                            break
            # Inequality bounds: a < b caps a below max(b), floors b
            # above min(a); chain through empty cells via the fixpoint.
            for a, b in cons:
                da, db = dom[a], dom[b]
                max_b = db.bit_length()          # largest value in b
                min_a = (da & -da).bit_length()  # smallest value in a
                na = da & ((1 << (max_b - 1)) - 1)
                nb = db & (full ^ ((1 << min_a) - 1))
                if na == 0 or nb == 0:
                    return None
                if na != da:
                    dom[a] = na
                    changed = True
                if nb != db:
                    dom[b] = nb
                    changed = True
        return dom

    def search(dom):
        dom = propagate(dom)
        if dom is None:
            return None
        # MRV: branch on the cell with fewest remaining candidates.
        best, best_count = -1, n + 1
        for i, d in enumerate(dom):
            c = d.bit_count()
            if 1 < c < best_count:
                best, best_count = i, c
                if c == 2:
                    break
        if best < 0:
            return dom
        d = dom[best]
        while d:
            bit = d & -d
            d ^= bit
            nxt = dom[:]
            nxt[best] = bit
            got = search(nxt)
            if got is not None:
                return got
        return None

    solved = search(dom)
    return [d.bit_length() for d in solved]


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    out_lines = []
    for _ in range(nums[0]):
        n, k = nums[pos], nums[pos + 1]
        pos += 2
        grid = nums[pos:pos + n * n]
        pos += n * n
        cons = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            cons.append((r1 * n + c1, r2 * n + c2))
        sol = solve_one(n, grid, cons)
        for r in range(n):
            out_lines.append(" ".join(map(str, sol[r * n:(r + 1) * n])))
    return "\n".join(out_lines) + "\n"


def main():
    ins = sorted(glob.glob("/input/*.in"))
    if ins:
        os.makedirs("/output", exist_ok=True)
        for path in ins:
            base = os.path.basename(path)[:-3]
            with open(path) as f:
                result = solve(f.read())
            with open(f"/output/{base}.out", "w") as f:
                f.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.read()))


if __name__ == "__main__":
    main()
