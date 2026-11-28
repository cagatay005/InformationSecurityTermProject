"""Fine-grained Extended Isolation Forest (FEIF), our implementation of Frimpong et al. (2025), Alg. 3.

Paper settings: 100 trees, maximum depth 10, fine-grained splitting threshold eps = 0.05.
Interpretation choices (the paper does not fully specify them; reported as assumptions):
  * EIF split: random unit normal vector w ~ N(0, I) normalised (fully extended hyperplanes);
    the hyperplane threshold is drawn uniformly in the range of the node's projections x.w
    (version 2, 9 Nov); split value = (x - p) . w (signed distance to the hyperplane).
  * Fine-grained split: points with |split value| < eps form a third child ("sub-hyperplane"
    band around the boundary); otherwise the standard EIF two-way split is used.
  * Each tree is grown on psi = 256 points sampled without replacement (standard IF sub-sampling).
  * Anomaly score s(x) = 2^(-E[h(x)] / c(psi)), h = depth + c(leaf size). Higher = more anomalous.
Inputs are expected to be standardised (eps is in standard-deviation units).
"""
import numpy as np

EULER = 0.5772156649
VERSION = "v2-projection-range (9 Nov)"


def c_factor(n):
    n = np.asarray(n, dtype=np.float64)
    out = np.zeros_like(n)
    out[n == 2] = 1.0
    m = n > 2
    out[m] = 2.0 * (np.log(n[m] - 1.0) + EULER) - 2.0 * (n[m] - 1.0) / n[m]
    return out


class _Tree:
    def __init__(self, d):
        self.W, self.P, self.child, self.size, self.leaf, self.depth = [], [], [], [], [], []
        self.d = d

    def _new(self, depth):
        self.W.append(np.zeros(self.d)); self.P.append(np.zeros(self.d))
        self.child.append([-1, -1, -1]); self.size.append(0); self.leaf.append(True)
        self.depth.append(depth)
        return len(self.W) - 1

    def grow(self, X, rng, max_depth, eps):
        stack = [(self._new(0), X)]
        while stack:
            node, Xn = stack.pop()
            n, depth = len(Xn), self.depth[node]
            self.size[node] = n
            if depth >= max_depth or n <= 1:
                continue
            w = rng.standard_normal(self.d); w /= np.linalg.norm(w)
            proj = Xn @ w
            lo, hi = proj.min(), proj.max()
            if hi - lo <= 0:
                continue
            # v2 (9 Nov): intercept chosen so the hyperplane cuts INSIDE the node's data
            # (threshold uniform in the range of the projections). v1 drew p uniformly in the
            # bounding box; in 64-d that hyperplane usually missed the data, the node became a
            # leaf and trees stopped at depth ~4-5 instead of 10 (found by the IForest check).
            p = w * rng.uniform(lo, hi)
            sv = (Xn - p) @ w
            parts = [sv <= -eps, np.abs(sv) < eps, sv >= eps]
            if max(int(m.sum()) for m in parts) == n:      # degenerate split -> leaf
                continue
            self.W[node], self.P[node], self.leaf[node] = w, p, False
            for k, m in enumerate(parts):
                ch = self._new(depth + 1)
                self.child[node][k] = ch
                stack.append((ch, Xn[m]))

    def finalize(self):
        self.W = np.array(self.W); self.P = np.array(self.P)
        self.child = np.array(self.child, dtype=np.int64)
        self.size = np.array(self.size); self.leaf = np.array(self.leaf)
        self.depth = np.array(self.depth, dtype=np.float64)
        self.leaf_h = self.depth + c_factor(self.size)
        return self

    def path_length(self, X, eps):
        node = np.zeros(len(X), dtype=np.int64)
        for _ in range(int(self.depth.max()) + 1):
            act = np.flatnonzero(~self.leaf[node])
            if act.size == 0:
                break
            nd = node[act]
            sv = np.einsum("ij,ij->i", X[act] - self.P[nd], self.W[nd])
            k = np.where(sv <= -eps, 0, np.where(sv >= eps, 2, 1))
            node[act] = self.child[nd, k]
        return self.leaf_h[node]


class FEIF:
    def __init__(self, n_trees=100, max_depth=10, eps=0.05, psi=256, seed=0):
        self.n_trees, self.max_depth, self.eps, self.psi, self.seed = n_trees, max_depth, eps, psi, seed

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        psi = min(self.psi, len(X))
        self.trees = []
        for _ in range(self.n_trees):
            t = _Tree(X.shape[1])
            t.grow(X[rng.choice(len(X), psi, replace=False)], rng, self.max_depth, self.eps)
            self.trees.append(t.finalize())
        self.cn = float(c_factor(psi))
        return self

    def score(self, X, chunk=200_000):
        X = np.asarray(X, dtype=np.float64)
        out = np.empty(len(X))
        for s in range(0, len(X), chunk):
            xs = X[s:s + chunk]
            h = np.mean([t.path_length(xs, self.eps) for t in self.trees], axis=0)
            out[s:s + chunk] = 2.0 ** (-h / self.cn)
        return out
