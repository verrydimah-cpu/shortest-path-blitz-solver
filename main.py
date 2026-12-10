"""Shortest Path Blitz solver.

Reads one case from /input/<id>.in (the only file in /input) and writes
answers to /output/<id>.out, one per query. Optional argv[1]/argv[2]
override the input/output paths (used for local testing).

Strategy: group queries by source, run one Dijkstra per distinct
source, and stop as soon as every distinct target asked from that
source has been settled. When every edge weight is small (<= 64, the
many-ties shape) the priority queue is Dial's bucket queue -- a dict
from distance to the nodes at that distance, with a small heap over
the live bucket distances, so no empty distances are ever scanned;
otherwise it is a binary heap. Distances live in one reused list; the
nodes a run touched are reset afterwards, so many-source cases never
pay for a fresh O(N) list per source. Exact Python integers throughout
(path weights can pass 2**53).
"""

import os
import sys
from heapq import heappop, heappush

INF = 1 << 62


def solve(data):
    nums = list(map(int, data.split()))
    n, m, q = nums[0], nums[1], nums[2]
    ans = [-1] * q

    # Group query indices by source; s == t is answered 0 immediately
    # and never forces a search on its own.
    groups = {}
    i = 3 + 3 * m
    for qi in range(q):
        s = nums[i]
        t = nums[i + 1]
        i += 2
        if s == t:
            ans[qi] = 0
        else:
            g = groups.get(s)
            if g is None:
                groups[s] = [(t, qi)]
            else:
                g.append((t, qi))
    if not groups or m == 0:
        return ans

    adj = [[] for _ in range(n)]
    end = 3 + 3 * m
    ws = nums[5:end:3]
    for u, v, w in zip(nums[3:end:3], nums[4:end:3], ws):
        adj[u].append((v, w))
    use_dial = max(ws) <= 64

    dist = [INF] * n
    need = [0] * n  # stamp of the source run that still wants this node
    stamp = 0
    push = heappush
    pop = heappop

    for s, pairs in groups.items():
        stamp += 1
        remaining = 0
        for t, _ in pairs:
            if need[t] != stamp:
                need[t] = stamp
                remaining += 1

        touched = [s]
        dist[s] = 0
        if use_dial:
            # Bucket queue: distance -> nodes waiting at that distance.
            # A heap over live bucket distances gives the next distance
            # directly; zero-weight edges re-open the current bucket,
            # which the heap then serves before any larger distance.
            buckets = {0: [s]}
            bheap = [0]
            while bheap and remaining:
                cur = pop(bheap)
                bucket = buckets.pop(cur, None)
                if bucket is None:
                    continue
                while bucket and remaining:
                    u = bucket.pop()
                    if dist[u] != cur:
                        continue
                    if need[u] == stamp:
                        remaining -= 1
                        if remaining == 0:
                            break
                    for v, w in adj[u]:
                        nd = cur + w
                        if nd < dist[v]:
                            if dist[v] == INF:
                                touched.append(v)
                            dist[v] = nd
                            b = buckets.get(nd)
                            if b is None:
                                buckets[nd] = [v]
                                push(bheap, nd)
                            else:
                                b.append(v)
        else:
            heap = [(0, s)]
            while heap:
                d, u = pop(heap)
                if d != dist[u]:
                    continue
                if need[u] == stamp:
                    remaining -= 1
                    if remaining == 0:
                        break
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        if dist[v] == INF:
                            touched.append(v)
                        dist[v] = nd
                        push(heap, (nd, v))

        for t, qi in pairs:
            d = dist[t]
            if d != INF:
                ans[qi] = d
        for v in touched:
            dist[v] = INF

    return ans


def main():
    argv = sys.argv
    if len(argv) > 2:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) > 1:
        in_path = argv[1]
        out_path = in_path.rsplit(".", 1)[0] + ".out"
    else:
        name = os.listdir("/input")[0]
        in_path = "/input/" + name
        out_path = "/output/" + name.rsplit(".", 1)[0] + ".out"

    with open(in_path, "rb") as f:
        data = f.read()
    ans = solve(data)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(("\n".join(map(str, ans)) + "\n").encode())


if __name__ == "__main__":
    main()
