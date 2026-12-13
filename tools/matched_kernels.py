"""Matched CPU and CUDA scoring kernels for the EWIDS evaluation suite."""

import json

import numpy as np
from ewids import baselines as b
from ewids.model import train_denoising_autoencoder
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM


def empirical(z, xp, key, variant):
    size = (24, 12, 48)[variant]
    pseudo = (1.0, 0.5, 2.0)[variant]
    n = len(z)
    params = []
    for col in z.T:
        if key == "HBOS":
            hist, bins = np.histogram(col, bins=size, range=(col.min() - 1e-4, col.max() + 1e-4))
            params.append((xp.asarray(bins), xp.asarray((hist + 1.0) / (n + size))))
        else:
            params.append((xp.asarray(np.sort(col)), np.mean((col - col.mean()) ** 3) < 0))

    def score(x):
        s = xp.zeros(len(x))
        for v, (p, q) in zip(x.T, params):
            if key == "HBOS":
                idx = xp.searchsorted(p[1:-1], v)
                s -= xp.log(xp.where((v < p[0]) | (v > p[-1]), 0.25 / (n + size), q[idx]))
            else:
                a = -xp.log((xp.searchsorted(p, v, side="right") + pseudo) / (n + 2 * pseudo))
                c = -xp.log((n - xp.searchsorted(p, v) + pseudo) / (n + 2 * pseudo))
                mx = xp.maximum(a, c)
                s += mx if key == "COPOD" else 0.5 * (mx + (a if q else c))
        return s

    return score


def neighbors(model, cp, lof):
    train = cp.asarray(model._fit_X)
    if lof:
        k = model.n_neighbors_
        radius = cp.asarray(model._distances_fit_X_[:, -1])
        density = cp.asarray(model._lrd)
    else:
        k = model.n_neighbors

    def score(x):
        d = cp.maximum(0.0, cp.sum(x * x, 1)[:, None] + cp.sum(train * train, 1)[None, :] - 2 * x @ train.T)
        idx = cp.argpartition(d, k - 1, axis=1)[:, :k]
        ds = cp.take_along_axis(d, idx, axis=1)
        if lof:
            reach = cp.maximum(cp.sqrt(ds), radius[idx])
            return cp.mean(density[idx], 1) * (cp.mean(reach, 1) + 1e-10)
        return cp.log1p(cp.mean(ds, 1))

    return score


def forest_gpu(model, name, cp):
    """Evaluate the fitted numeric trees. Fail closed on unsupported splits."""
    from sklearn.ensemble._iforest import _average_path_length

    nodes = []
    roots = []
    base = 0.0

    def add(feature=-1, value=0.0, left=0, right=0):
        nodes.append([feature, value, left, right])
        return len(nodes) - 1

    def visit(node):
        if "leaf" in node or "leaf_value" in node:
            return add(value=node.get("leaf", node.get("leaf_value")))
        if "children" in node:
            child = {c["nodeid"]: c for c in node["children"]}
            left, right = visit(child[node["yes"]]), visit(child[node["no"]])
            return add(int(node["split"][1:]), float(np.float32(node["split_condition"])), left, right)
        if node["decision_type"] != "<=":
            raise ValueError("Unsupported tree split")
        return add(
            node["split_feature"], node["threshold"], visit(node["left_child"]), visit(node["right_child"])
        )

    if name == "XGBoost":
        bst = model.get_booster()
        cfg = json.loads(bst.save_config())["learner"]["learner_model_param"]
        prob = float(cfg["base_score"].strip("[]"))
        base = np.log(prob / (1 - prob))
        roots = [visit(json.loads(tree)) for tree in bst.get_dump(dump_format="json")]
    elif name == "LightGBM":
        roots = [visit(t["tree_structure"]) for t in model.booster_.dump_model()["tree_info"]]
    else:
        for clf in getattr(model, "estimators_", [model]):
            t = clf.tree_
            start = len(nodes)
            roots.append(start)
            if name == "Isolation Forest":
                outputs = t.compute_node_depths() - 1 + _average_path_length(t.n_node_samples)
            else:
                outputs = t.value[:, 0, 1] / t.value[:, 0, :].sum(1)
            for i, f in enumerate(t.feature):
                if f < 0:
                    add(value=outputs[i])
                else:
                    add(f, t.threshold[i], start + t.children_left[i], start + t.children_right[i])
    table = cp.asarray(nodes, dtype=cp.float64)
    offsets = cp.asarray(roots, dtype=cp.int32)
    kernel = cp.RawKernel(
        r"""
    extern "C" __global__ void tree(const double *x,const double *nodes,const int *root,
                                     int count,int n,int mode,double *out) {
        int j=blockIdx.x*blockDim.x+threadIdx.x;
        if(j>=n*count)return;
        int k=root[j%count];
        const double *row=x+16*(j/count);
        while(nodes[4*k]>=0) {
            double v=row[(int)nodes[4*k]];
            if(mode!=2)v=(float)v;
            bool left=mode==1 ? v<nodes[4*k+1] : v<=nodes[4*k+1];
            k=(int)nodes[4*k+(left?2:3)];
        }
        out[j]=nodes[4*k+1];
    }
    """,
        "tree",
    )
    if name == "Isolation Forest":
        norm = _average_path_length([model.max_samples_])[0]
    mode = {"XGBoost": 1, "LightGBM": 2}.get(name, 0)

    def predict(x):
        if x.ndim != 2 or x.shape[1] != 16:
            raise ValueError("Expected 16 columns")
        x = cp.ascontiguousarray(x, dtype=cp.float64)
        vals = cp.empty((len(x), len(roots)))
        kernel(
            ((vals.size + 127) // 128,),
            (128,),
            (x, table, offsets, np.int32(len(roots)), np.int32(len(x)), np.int32(mode), vals),
        )
        if name == "Isolation Forest":
            return cp.exp2(-vals.mean(1) / norm)
        if mode:
            return 1 / (1 + cp.exp(-base - vals.sum(1)))
        return vals.mean(1)

    return predict


def supervised(clf, name, cp):
    if not hasattr(clf, "coefs_"):
        return forest_gpu(clf, name, cp)
    weights = list(zip(map(cp.asarray, clf.coefs_), map(cp.asarray, clf.intercepts_)))

    def predict(x):
        for w, bias in weights[:-1]:
            x = cp.maximum(0.0, x @ w + bias)
        w, bias = weights[-1]
        return 1 / (1 + cp.exp(-(x @ w + bias)[:, 0]))

    return predict


def other_kernels(z, cp, choices=None):
    def choice(key):
        return choices[key] if choices else 0

    for key, fit in [
        ("KitNET", b.fit_kitnet),
        ("Deep SVDD", b.fit_deep_svdd),
        ("MCM", b.fit_mcm),
        ("VIME", b.fit_vime),
    ]:
        epochs = int(
            {"KitNET": 120, "Deep SVDD": 120, "MCM": 160, "VIME": 150}[key] * (1, 0.5, 1.5)[choice(key)]
        )
        cpu, gpu = fit(z, epochs=epochs), fit(z, xp=cp, epochs=epochs)
        if key == "MCM":
            yield key, cpu, gpu
        else:
            yield key, lambda x, cpu=cpu: np.log1p(cpu(x)), lambda x, gpu=gpu: cp.log1p(gpu(x))
    for key in ["HBOS", "ECOD", "COPOD"]:
        yield key, empirical(z, np, key, choice(key)), empirical(z, cp, key, choice(key))
    dae = train_denoising_autoencoder(
        z,
        d_hidden=(16, 12, 24)[choice("MSE-DAE")],
        d_bottleneck=8,
        epochs=180,
        lr=4e-3,
        seed=1042,
        qat_int16=False,
    )

    def mse(xp):
        params = {k: xp.asarray(v) for k, v in dae.items()}

        def score(x):
            h = x
            for i in range(1, 4):
                h = xp.maximum(0.0, h @ params[f"W{i}"] + params[f"b{i}"])
            return xp.log1p(xp.mean((h @ params["W4"] + params["b4"] - x) ** 2, 1))

        return score

    yield "MSE-DAE", mse(np), mse(cp)
    nn = NearestNeighbors(n_neighbors=(15, 5, 35)[choice("kNN (DTE-NP)")], n_jobs=1).fit(z)
    yield (
        "kNN (DTE-NP)",
        lambda x: np.log1p(np.mean(nn.kneighbors(x)[0] ** 2, axis=1)),
        neighbors(nn, cp, False),
    )
    lof = LocalOutlierFactor(n_neighbors=(35, 15, 55)[choice("LOF")], novelty=True, n_jobs=1).fit(z)
    yield "LOF", lambda x: -lof.score_samples(x), neighbors(lof, cp, True)
    svm = OneClassSVM(kernel="rbf", nu=0.02, gamma=("scale", 0.01, 0.1)[choice("One-Class SVM")]).fit(z)
    v = cp.asarray(svm.support_vectors_)
    w = cp.asarray(svm.dual_coef_[0])

    def rbf(x):
        d = cp.sum(x * x, 1)[:, None] + cp.sum(v * v, 1)[None, :] - 2 * x @ v.T
        return cp.exp(-svm._gamma * d) @ (-w)

    yield "One-Class SVM", lambda x: -svm.score_samples(x), rbf
    gmm = GaussianMixture(
        n_components=(4, 2, 6)[choice("GMM (K=4)")], covariance_type="full", reg_covar=0.01, random_state=42
    ).fit(z)
    m = cp.asarray(gmm.means_)
    p = cp.asarray(gmm.precisions_cholesky_)
    constant = (
        cp.log(cp.asarray(gmm.weights_))
        + cp.log(cp.diagonal(p, axis1=1, axis2=2)).sum(1)
        - 8 * np.log(2 * np.pi)
    )

    def mixture(x):
        from cupyx.scipy.special import logsumexp

        d = (x[None, :, :] - m[:, None, :]) @ p
        return -logsumexp(constant[:, None] - 0.5 * cp.sum(d * d, 2), axis=0)

    yield "GMM (K=4)", lambda x: -gmm.score_samples(x), mixture
    iso = IsolationForest(
        n_estimators=(200, 100, 300)[choice("Isolation Forest")], random_state=42, n_jobs=1
    ).fit(z)
    yield "Isolation Forest", lambda x: -iso.score_samples(x), forest_gpu(iso, "Isolation Forest", cp)
