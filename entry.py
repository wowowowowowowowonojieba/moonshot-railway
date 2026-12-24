"""Beat the slime mould: greedy network design + pruning + local search.

Recipe: candidate Steiner nodes are placed on the densest population cells;
candidate track segments join nearby nodes (Delaunay + nearest neighbours).
Starting from a minimum spanning tree over the peaks, segments are added
greedily by benefit per km, where benefit counts newly covered people,
reduced peak-to-peak detour, and elimination of bridge track whose break
would strand a peak. The network is then pruned back to safety targets
(people near track, detour, cut-off share), improved by destroy-and-repair
local search and degree-2 shortcuts, and the best of several node-pool
sizes is kept. All peaks are treated as counted, which leaves a margin
for the unknown counted subset. Deterministic: fixed seeds, fixed
iteration counts, no clock, no internet, reads only the city file given.
"""
import json, math, sys, copy
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import (minimum_spanning_tree, dijkstra,
                                  connected_components)

# Safety targets (planning values, all 50 peaks treated as counted).
# Practice real railways: people-near <= 0.734, detour >= 1.422,
# cut-off share >= 0.035, so these leave a margin on every test.
TP, TD, TC = 0.755, 1.34, 0.02


def bridges(n, edges):
    adj = [[] for _ in range(n)]
    for i, (a, b) in enumerate(edges):
        adj[a].append((b, i)); adj[b].append((a, i))
    disc = [-1] * n; low = [0] * n; isbr = [False] * len(edges); timer = 0
    for s in range(n):
        if disc[s] != -1:
            continue
        disc[s] = low[s] = timer; timer += 1
        frames = [(s, -1, 0)]
        while frames:
            u, pe, idx = frames[-1]
            if idx < len(adj[u]):
                v, eid = adj[u][idx]; frames[-1] = (u, pe, idx + 1)
                if eid == pe:
                    continue
                if disc[v] != -1:
                    low[u] = min(low[u], disc[v])
                else:
                    disc[v] = low[v] = timer; timer += 1
                    frames.append((v, eid, 0))
            else:
                frames.pop()
                if pe != -1:
                    p = frames[-1][0]
                    low[p] = min(low[p], low[u])
                    if low[u] > disc[p]:
                        isbr[pe] = True
    return isbr


def extra_nodes(people, peaks, n_extra, spacing):
    X = np.array(people, float); P = np.array(peaks, float)
    tree = cKDTree(X[:, :2])
    idx = tree.query_ball_point(X[:, :2], 1.2)
    smooth = np.array([X[i, 2].sum() for i in idx])
    sel = []
    for i in np.argsort(-smooth, kind="stable"):
        if len(sel) >= n_extra:
            break
        p = X[i, :2]
        if np.hypot(*(P - p).T).min() < 0.9:
            continue
        if sel and np.hypot(*(np.array(sel) - p).T).min() < spacing:
            continue
        sel.append(p)
    return np.array(sel) if sel else np.zeros((0, 2))


def candidate_edges(nodes, npeak, knn=10):
    E = set()
    try:
        for tri in Delaunay(nodes).simplices:
            for a, b in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[0], tri[2])]:
                E.add((min(a, b), max(a, b)))
    except Exception:
        pass
    d, idx = cKDTree(nodes).query(nodes, k=min(knn + 1, len(nodes)))
    for a in range(len(nodes)):
        for b in idx[a, 1:]:
            E.add((min(a, int(b)), max(a, int(b))))
    # each peak to its 12 nearest nodes regardless of distance, so a far
    # peak can always be put on a loop instead of a single bridge
    d, idx = cKDTree(nodes).query(nodes[:npeak], k=min(13, len(nodes)))
    exempt = set()
    for a in range(npeak):
        for b in idx[a, 1:]:
            e = (min(a, int(b)), max(a, int(b))); E.add(e); exempt.add(e)
    out = []
    for a, b in E:
        L = math.dist(nodes[a], nodes[b])
        cap = 16.0 if (a < npeak or b < npeak) else 6.5
        if L <= cap or (a, b) in exempt:
            out.append((a, b, L))
    return out


def seg_cells(nodes, cand, X, rad=0.99):
    tree = cKDTree(X[:, :2]); out = []
    for a, b, L in cand:
        p, q = nodes[a], nodes[b]
        idx = tree.query_ball_point((p + q) / 2, L / 2 + rad)
        if not idx:
            out.append(np.array([], int)); continue
        pts = X[idx, :2]; d = q - p; ll = d @ d
        t = np.clip(((pts - p) @ d) / ll, 0, 1) if ll > 0 else np.zeros(len(idx))
        dist = np.hypot(*(pts - (p + t[:, None] * d)).T)
        out.append(np.array(idx)[dist <= rad])
    return out


class State:
    def __init__(self, people, peaks, n_extra=380, spacing=0.95):
        P = np.array(peaks, float); X = np.array(people, float)
        self.X = X; self.P = P; self.npeak = len(P)
        extra = extra_nodes(people, peaks, n_extra, spacing)
        self.nodes = np.vstack([P, extra]) if len(extra) else P.copy()
        self.n = len(self.nodes)
        cand = candidate_edges(self.nodes, self.npeak)
        M = minimum_spanning_tree(cdist(P, P)).tocoo()
        mst = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in zip(M.row, M.col)]
        cd = {(a, b): L for a, b, L in cand}
        for a, b in mst:
            cd.setdefault((a, b), math.dist(self.nodes[a], self.nodes[b]))
        self.cand = sorted(cd.items())
        self.cidx = {e: i for i, (e, L) in enumerate(self.cand)}
        self.cells = seg_cells(self.nodes, [(a, b, L) for (a, b), L in self.cand], X)
        self.pop = X[:, 2]; self.totpop = self.pop.sum()
        rows = np.concatenate([np.full(len(c), i) for i, c in enumerate(self.cells)]) \
            if any(len(c) for c in self.cells) else np.array([], int)
        cols = np.concatenate(self.cells) if any(len(c) for c in self.cells) \
            else np.array([], int)
        from scipy.sparse import csr_matrix as _csr
        self.cov = _csr((self.pop[cols] / self.totpop, (rows, cols)),
                        shape=(len(self.cand), len(X)))
        self.chosen = set(self.cidx[e] for e in mst)
        self.cover_count = np.zeros(len(X), int)
        for i in self.chosen:
            self.cover_count[self.cells[i]] += 1
        self.straight = cdist(P, P); np.fill_diagonal(self.straight, 1.0)
        self.refresh()

    def length(self):
        return sum(self.cand[i][1] for i in self.chosen)

    def people(self):
        return float(self.pop[self.cover_count > 0].sum() / self.totpop)

    def graph(self, chosen=None):
        chosen = self.chosen if chosen is None else chosen
        rows, cols, w = [], [], []
        for i in chosen:
            (a, b), L = self.cand[i]; rows += [a, b]; cols += [b, a]; w += [L, L]
        return csr_matrix((w, (rows, cols)), shape=(self.n, self.n))

    def refresh(self):
        D = dijkstra(self.graph(), indices=list(range(self.npeak)))
        self.Dnodes = D; self.Dpeak = D[:, :self.npeak]
        iu = np.triu_indices(self.npeak, 1)
        self.detour = float(np.mean(self.Dpeak[iu] / self.straight[iu])) \
            if np.isfinite(self.Dpeak).all() else float("inf")
        edges = [self.cand[i][0] for i in sorted(self.chosen)]
        self.chosen_sorted = sorted(self.chosen)
        isbr = bridges(self.n, edges)
        nb = [e for e, br in zip(edges, isbr) if not br]
        rows = [a for a, b in nb] + [b for a, b in nb]
        cols = [b for a, b in nb] + [a for a, b in nb]
        nc, lab = connected_components(
            csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.n, self.n)),
            directed=False)
        self.comp = lab
        held = np.zeros(nc, int)
        for p in range(self.npeak):
            held[lab[p]] += 1
        badj = {}
        for (a, b), br, i in zip(edges, isbr, self.chosen_sorted):
            if br:
                badj.setdefault(lab[a], []).append((lab[b], self.cand[i][1]))
                badj.setdefault(lab[b], []).append((lab[a], self.cand[i][1]))
        parent, pw, depth = {}, {}, {}
        self.bridge_km_sep = 0.0
        for s in list(badj):
            if s in parent:
                continue
            parent[s] = -1; pw[s] = 0.0; depth[s] = 0
            stack = [s]; order = []
            while stack:
                u = stack.pop(); order.append(u)
                for v, w in badj.get(u, []):
                    if v not in parent:
                        parent[v] = u; pw[v] = w; depth[v] = depth[u] + 1
                        stack.append(v)
            tot = sum(held[u] for u in order); sub = {u: held[u] for u in order}
            sepw = {}
            for u in reversed(order):
                if parent[u] >= 0:
                    sepw[u] = pw[u] if 0 < sub[u] < tot else 0.0
                    sub[parent[u]] += sub[u]
            for u in order:
                pw[u] = sepw.get(u, 0.0)
                self.bridge_km_sep += pw[u]
        self.bparent, self.bpw, self.bdepth = parent, pw, depth
        self.bpref = {}
        for u in sorted(parent, key=lambda u: depth[u]):
            self.bpref[u] = pw[u] + (self.bpref[parent[u]] if parent[u] >= 0 else 0.0)

    def bridge_path_km(self, a, b):
        ca, cb = self.comp[a], self.comp[b]
        if ca == cb or ca not in self.bparent or cb not in self.bparent:
            return 0.0
        x, y = ca, cb
        while self.bdepth[x] > self.bdepth[y]:
            x = self.bparent[x]
        while self.bdepth[y] > self.bdepth[x]:
            y = self.bparent[y]
        while x != y:
            x = self.bparent[x]; y = self.bparent[y]
            if x < 0 or y < 0:
                return 0.0
        return self.bpref[ca] + self.bpref[cb] - 2 * self.bpref[x]

    def metrics(self):
        L = self.length()
        return dict(length=L, people=self.people(), detour=self.detour,
                    cutoff_km=self.bridge_km_sep,
                    cutoff=self.bridge_km_sep / L if L else 0.0)

    def add(self, i):
        self.chosen.add(i); self.cover_count[self.cells[i]] += 1

    def remove(self, i):
        self.chosen.discard(i); self.cover_count[self.cells[i]] -= 1

    def add_candidate(self, a, b):
        e = (min(a, b), max(a, b))
        if e in self.cidx:
            return self.cidx[e]
        L = math.dist(self.nodes[a], self.nodes[b])
        self.cand.append((e, L)); self.cidx[e] = len(self.cand) - 1
        cells = seg_cells(self.nodes, [(e[0], e[1], L)], self.X)[0]
        self.cells.append(cells)
        from scipy.sparse import csr_matrix as _csr, vstack as _vstack
        row = _csr((self.pop[cells] / self.totpop,
                    (np.zeros(len(cells), int), cells)), shape=(1, len(self.X)))
        self.cov = _vstack([self.cov, row]).tocsr()
        return self.cidx[e]


def greedy(st, Wp=1100, Wd=420, Wc=1.6, Tp=TP + 0.02, Td=TD - 0.04,
           Tc=0.016, noise=0.0, seed=0, maxlen=980):
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(st.npeak, 1)
    det_cache = np.zeros(len(st.cand)); since_det = 99
    while True:
        m = st.metrics()
        if m["people"] >= Tp and m["detour"] <= Td and m["cutoff"] <= Tc:
            break
        if m["length"] > maxlen:
            break
        reach = np.isfinite(st.Dnodes[0])
        if not reach[:st.npeak].all():
            cand = [i for i in range(len(st.cand)) if i not in st.chosen
                    and reach[st.cand[i][0][0]] != reach[st.cand[i][0][1]]]
            if not cand:
                break
            st.add(min(cand, key=lambda i: st.cand[i][1])); st.refresh()
            since_det = 99; continue
        wp = Wp if m["people"] < Tp else Wp * 0.02
        wd = Wd if m["detour"] > Td else Wd * 0.02
        if m["cutoff"] > Tc and m["people"] >= Tp and m["detour"] <= Td:
            wc = Wc * 6
        elif m["cutoff"] > Tc:
            wc = Wc
        else:
            wc = Wc * 0.1
        cand_idx = np.array([i for i in range(len(st.cand)) if i not in st.chosen
                             and (reach[st.cand[i][0][0]] or reach[st.cand[i][0][1]])])
        if len(cand_idx) == 0:
            break
        A = np.array([st.cand[i][0][0] for i in cand_idx])
        B = np.array([st.cand[i][0][1] for i in cand_idx])
        Ls = np.array([st.cand[i][1] for i in cand_idx])
        if since_det >= 3:
            if len(det_cache) < len(st.cand):
                det_cache = np.pad(det_cache, (0, len(st.cand) - len(det_cache)))
            DA = np.minimum(st.Dnodes[:, A].T, 1e6)
            DB = np.minimum(st.Dnodes[:, B].T, 1e6)
            Dp, S = st.Dpeak, st.straight
            gains = np.zeros(len(cand_idx))
            for s0 in range(0, len(cand_idx), 256):
                da, db, l = DA[s0:s0 + 256], DB[s0:s0 + 256], Ls[s0:s0 + 256]
                via = np.minimum(da[:, :, None] + l[:, None, None] + db[:, None, :],
                                 db[:, :, None] + l[:, None, None] + da[:, None, :])
                gain = np.maximum(0, Dp[None, :, :] - via) / S[None, :, :]
                gains[s0:s0 + 256] = gain[:, iu[0], iu[1]].mean(axis=1)
            det_cache[cand_idx] = gains
            since_det = 0
        dpop = st.cov[cand_idx] @ (st.cover_count == 0).astype(float)
        # bridge km eliminated, vectorised LCA on the bridge tree
        ca = st.comp[A]; cb = st.comp[B]
        dcut = np.zeros(len(cand_idx))
        ok = (ca != cb) & np.array([c in st.bparent for c in ca]) \
            & np.array([c in st.bparent for c in cb])
        if ok.any():
            x = ca[ok].copy(); y = cb[ok].copy()
            dx = np.array([st.bdepth[c] for c in x]); dy = np.array([st.bdepth[c] for c in y])
            parent = st.bparent
            for _ in range(200):
                move_x = dx > dy; move_y = dy > dx
                if not (move_x.any() or move_y.any()):
                    break
                x[move_x] = [parent[c] for c in x[move_x]]; dx[move_x] -= 1
                y[move_y] = [parent[c] for c in y[move_y]]; dy[move_y] -= 1
            for _ in range(200):
                diff = x != y
                if not diff.any() or (x[diff] < 0).any():
                    break
                x[diff] = [parent[c] for c in x[diff]]
                y[diff] = [parent[c] for c in y[diff]]
            same_root = x == y
            vals = (np.array([st.bpref[c] for c in ca[ok]])
                    + np.array([st.bpref[c] for c in cb[ok]])
                    - 2 * np.array([st.bpref[c] if c >= 0 else 0.0 for c in x]))
            dcut[np.where(ok)[0][same_root]] = vals[same_root]
        benefit = wp * np.asarray(dpop).ravel() + wd * det_cache[cand_idx] + wc * dcut
        ratio = benefit / Ls
        if noise:
            ratio = ratio * np.exp(rng.normal(0, noise, len(ratio)))
        k = int(np.argmax(ratio)); bestratio = float(ratio[k]); best = int(cand_idx[k])
        if bestratio < 0.05 and m["people"] >= 0.74 and m["detour"] <= 1.32:
            break
        if bestratio < 0.32 and m["people"] >= 0.74 and m["detour"] <= 1.32 \
                and m["cutoff"] <= 0.025:
            break
        st.add(best); st.refresh(); since_det += 1
    return st


def detour_cutoff(st, chosen):
    D = dijkstra(st.graph(chosen), indices=list(range(st.npeak)))[:, :st.npeak]
    if not np.isfinite(D).all():
        return None
    iu = np.triu_indices(st.npeak, 1)
    det = float(np.mean(D[iu] / st.straight[iu]))
    edges = [st.cand[i][0] for i in sorted(chosen)]
    isbr = bridges(st.n, edges)
    nb = [e for e, br in zip(edges, isbr) if not br]
    r = [a for a, b in nb] + [b for a, b in nb]
    cc = [b for a, b in nb] + [a for a, b in nb]
    nc, lab = connected_components(
        csr_matrix((np.ones(len(r)), (r, cc)), shape=(st.n, st.n)), directed=False)
    held = np.zeros(nc, int)
    for p in range(st.npeak):
        held[lab[p]] += 1
    badj = {}
    for (a, b), br, i in zip(edges, isbr, sorted(chosen)):
        if br:
            badj.setdefault(lab[a], []).append((lab[b], st.cand[i][1]))
            badj.setdefault(lab[b], []).append((lab[a], st.cand[i][1]))
    low = 0.0; seen = set()
    for s in list(badj):
        if s in seen:
            continue
        parent = {s: -1}; pw = {s: 0.0}; stack = [s]; order = []
        while stack:
            u = stack.pop(); order.append(u); seen.add(u)
            for v, wgt in badj.get(u, []):
                if v not in parent:
                    parent[v] = u; pw[v] = wgt; stack.append(v)
        tot = sum(held[u] for u in order); sub = {u: held[u] for u in order}
        for u in reversed(order):
            if parent[u] >= 0:
                if 0 < sub[u] < tot:
                    low += pw[u]
                sub[parent[u]] += sub[u]
    L = sum(st.cand[i][1] for i in chosen)
    return det, (low / L if L else 0.0), L


def reachable_edges(st, chosen):
    adj = {}
    for i in chosen:
        a, b = st.cand[i][0]
        adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    seen = {0}; stack = [0]
    while stack:
        u = stack.pop()
        for v in adj.get(u, []):
            if v not in seen:
                seen.add(v); stack.append(v)
    return {i for i in chosen if st.cand[i][0][0] in seen}


def feasible(st, Tp=TP, Td=TD, Tc=TC):
    m = st.metrics()
    return m["people"] >= Tp and m["detour"] <= Td and m["cutoff"] <= Tc


def prune_fast(st, Tp=TP, Td=TD, Tc=TC, passes=3):
    for _ in range(passes):
        removed = 0
        for i in sorted(st.chosen, key=lambda i: -st.cand[i][1]):
            if i not in st.chosen:
                continue
            trial = reachable_edges(st, st.chosen - {i})
            if len(trial) == len(st.chosen):
                continue
            cover = st.cover_count.copy()
            for j in st.chosen - trial:
                cover[st.cells[j]] -= 1
            if st.pop[cover > 0].sum() / st.totpop < Tp:
                continue
            dc = detour_cutoff(st, trial)
            if dc is None:
                continue
            det, cut, _ = dc
            if det <= Td and cut <= Tc:
                for j in list(st.chosen - trial):
                    st.remove(j)
                removed += 1
        if removed == 0:
            break
    st.refresh()
    return st


def shortcuts(st, Tp=TP, Td=TD, Tc=TC):
    """Replace a two-segment path through a degree-2 Steiner node by the
    direct segment when that saves track and keeps every target."""
    improved = True; rounds = 0
    while improved and rounds < 3:
        improved = False; rounds += 1
        adj = {}
        for i in st.chosen:
            a, b = st.cand[i][0]
            adj.setdefault(a, []).append(i); adj.setdefault(b, []).append(i)
        for node in range(st.npeak, st.n):
            inc = adj.get(node, [])
            if len(inc) != 2:
                continue
            i1, i2 = inc
            a = st.cand[i1][0][0] if st.cand[i1][0][1] == node else st.cand[i1][0][1]
            b = st.cand[i2][0][0] if st.cand[i2][0][1] == node else st.cand[i2][0][1]
            if a == b:
                continue
            direct = st.add_candidate(a, b)
            if direct in st.chosen:
                continue
            saving = st.cand[i1][1] + st.cand[i2][1] - st.cand[direct][1]
            if saving <= 0.02:
                continue
            st.remove(i1); st.remove(i2); st.add(direct); st.refresh()
            if feasible(st, Tp, Td, Tc):
                improved = True
                break
            st.remove(direct); st.add(i1); st.add(i2); st.refresh()
    return st


def lns(st, iters=10, seed=7):
    rng = np.random.default_rng(seed)
    best = copy.deepcopy(st); best_len = best.length() if feasible(best) else 1e18
    cur = copy.deepcopy(st)
    for it in range(iters):
        s = copy.deepcopy(cur)
        chosen = list(s.chosen); mode = it % 3
        if mode == 0:
            cen = s.P[rng.integers(0, s.npeak)]
            rad = rng.uniform(3.5, 8)
            rem = [i for i in chosen
                   if math.dist(s.nodes[s.cand[i][0][0]], cen) < rad
                   or math.dist(s.nodes[s.cand[i][0][1]], cen) < rad]
            rng.shuffle(rem)
            rem = rem[:max(6, int(len(rem) * rng.uniform(0.4, 0.8)))]
        elif mode == 1:
            rem = sorted(chosen, key=lambda i: -s.cand[i][1])[:60]
            rng.shuffle(rem); rem = rem[:int(rng.integers(6, 18))]
        else:
            rng.shuffle(chosen); rem = chosen[:int(rng.integers(8, 26))]
        for i in rem:
            if i in s.chosen:
                s.remove(i)
        s.refresh()
        greedy(s, Tp=TP + 0.012, Td=TD - 0.03, Tc=TC, noise=0.25,
               seed=int(rng.integers(1 << 30)), maxlen=best_len + 90)
        if s.length() > best_len + 70:
            continue
        prune_fast(s, passes=2)
        if feasible(s):
            if s.length() < best_len - 0.05:
                best = copy.deepcopy(s); best_len = s.length(); cur = s
            elif s.length() < cur.length() + 12 and rng.random() < 0.3:
                cur = s
        if it % 5 == 4:
            cur = copy.deepcopy(best)
    return best


def penalty(st):
    m = st.metrics()
    return (m["length"] + 6000 * max(0.0, TP - m["people"])
            + 1500 * max(0.0, m["detour"] - TD)
            + 6000 * max(0.0, m["cutoff"] - TC))


def solve(people, peaks):
    results = []
    for n_extra, spacing in [(320, 1.05), (430, 0.9), (560, 0.8), (700, 0.7)]:
        st = State(people, peaks, n_extra, spacing)
        greedy(st)
        prune_fast(st)
        shortcuts(st)
        prune_fast(st)
        results.append(st)
    results.sort(key=penalty)
    best = lns(results[0], iters=16)
    shortcuts(best)
    prune_fast(best)
    if penalty(best) > penalty(results[0]):
        best = results[0]
    return best


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    st = solve(city["people"], city["peaks"])
    chosen = reachable_edges(st, st.chosen)
    links = [[int(a), int(b)] for a, b in (st.cand[i][0] for i in sorted(chosen))]
    nodes = [[float(x), float(y)] for x, y in st.nodes]
    # peaks must sit exactly on the given peak coordinates
    for i, p in enumerate(city["peaks"]):
        nodes[i] = [float(p[0]), float(p[1])]
    json.dump({"nodes": nodes, "links": links,
               "peaks": list(range(len(city["peaks"])))},
              open(sys.argv[2], "w"))
