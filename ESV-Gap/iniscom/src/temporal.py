"""Camera-ready check (Reviewer 1, comment 3): do additional temporal features help?

Adds four groups of temporal features to the seven-feature logistic forecaster, one group at a
time and all together, under the same publication-year-separated protocol as gaps.py. Every
feature uses counts up to the cutoff T only.

  short_growth   one-year growth of each concept, log((n_T + 1) / (n_{T-1} + 1)); min and max
  acceleration   change of one-year growth, growth(T) - growth(T-1); min and max
  age            years since the concept first reached 5 yearly mentions (left-censored at 2010); min and max
  cn_growth      common neighbours of (a, b) gained in the last three years, log(1 + count), and the
                 log ratio of the two concepts' recent to earlier co-occurrence partner counts (min)

    python src/temporal.py   (after build_index.py; writes outputs/temporal.json)
"""
import argparse
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

import gaps
from gaps import FEATURES, FIRST_TRAIN, ROOT, TEST_CUTOFFS

GROUPS = {
    "short_growth": ["sg_min", "sg_max"],
    "acceleration": ["acc_min", "acc_max"],
    "age": ["age_min", "age_max"],
    "cn_growth": ["cn_new", "partner_growth_min"],
}
AGE_THRESHOLD = 5


def add_temporal(rows, T, years, occ, co):
    t = int(np.where(years == T)[0][0])
    o = occ.astype(float)
    g1 = np.log((o[t] + 1) / (o[t - 1] + 1))
    g0 = np.log((o[t - 1] + 1) / (o[t - 2] + 1))
    acc = g1 - g0
    first = np.full(occ.shape[1], np.nan)
    for c in range(occ.shape[1]):
        hit = np.where(occ[: t + 1, c] >= AGE_THRESHOLD)[0]
        first[c] = years[hit[0]] if len(hit) else T
    age = T - first
    C = occ.shape[1]
    eye = np.eye(C, dtype=bool)
    nb_now = (co[: t + 1].sum(0) > 0) & ~eye
    nb_old = (co[: max(0, t - 2)].sum(0) > 0) & ~eye
    nb_rec = (co[max(0, t - 2): t + 1].sum(0) > 0) & ~eye
    nb_prev = (co[max(0, t - 5): max(0, t - 2)].sum(0) > 0) & ~eye
    partner_growth = np.log((nb_rec.sum(1) + 1) / (nb_prev.sum(1) + 1))
    for r in rows:
        a, b = r["a"], r["b"]
        r["sg_min"], r["sg_max"] = min(g1[a], g1[b]), max(g1[a], g1[b])
        r["acc_min"], r["acc_max"] = min(acc[a], acc[b]), max(acc[a], acc[b])
        r["age_min"], r["age_max"] = min(age[a], age[b]), max(age[a], age[b])
        new_cn = (nb_now[a] & nb_now[b]) & ~(nb_old[a] & nb_old[b])
        r["cn_new"] = float(np.log1p(new_cn.sum()))
        r["partner_growth_min"] = min(partner_growth[a], partner_growth[b])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-occ", type=int, default=50)
    ap.add_argument("--g", type=int, default=0)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--h", type=int, default=3)
    args = ap.parse_args()
    years, docs, occ, co, concepts = gaps.load()
    sem = gaps.semantic_sim(concepts)
    tables = {T: add_temporal(gaps.cutoff_table(T, years, docs, occ, co, sem, args), T, years, occ, co)
              for T in range(FIRST_TRAIN, TEST_CUTOFFS[-1] + 1)}
    all_temporal = [f for g in GROUPS.values() for f in g]
    sets = {"base (7 features)": FEATURES}
    sets.update({f"+ {g}": FEATURES + fs for g, fs in GROUPS.items()})
    sets["+ all temporal"] = FEATURES + all_temporal
    sets["temporal only"] = ["growth_min", "growth_max"] + all_temporal
    out = {"args": vars(args), "groups": GROUPS, "sets": {}}
    base_scores = {}
    for name, feats in sets.items():
        aucs, aps, cis = [], [], []
        for T in TEST_CUTOFFS:
            train = [r for Tp in range(FIRST_TRAIN, T - args.h + 1) for r in tables[Tp]]
            rows = tables[T]
            y = np.array([r["filled"] for r in rows])
            sc, m = gaps.fit(train, feats)
            s = m.decision_function(sc.transform(gaps.matrix_of(rows, feats)))
            aucs.append(float(roc_auc_score(y, s)))
            aps.append(float(average_precision_score(y, s)))
            if name.startswith("base"):
                base_scores[T] = s
            else:
                cis.append(gaps.concept_boot_auc_diff(rows, y, s, base_scores[T], len(concepts),
                                                      np.random.default_rng(T)))
        e = {"auc": float(np.mean(aucs)), "ap": float(np.mean(aps)), "auc_by_cutoff": aucs}
        if cis:
            e["ci_cluster_minus_base"] = cis
            e["ci_excludes_zero_positive"] = int(sum(lo > 0 for lo, hi in cis))
            e["ci_excludes_zero_negative"] = int(sum(hi < 0 for lo, hi in cis))
        out["sets"][name] = e
        print(f"{name:22s} AUC {e['auc']:.3f} AP {e['ap']:.3f} by cutoff {[round(a, 3) for a in aucs]}"
              + (f" CI>0 at {e['ci_excludes_zero_positive']}/4" if cis else ""), flush=True)
    # nonlinear check with every temporal feature
    aucs = []
    for T in TEST_CUTOFFS:
        train = [r for Tp in range(FIRST_TRAIN, T - args.h + 1) for r in tables[Tp]]
        feats = FEATURES + all_temporal
        gbm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, random_state=0)
        gbm.fit(gaps.matrix_of(train, feats), [r["filled"] for r in train])
        rows = tables[T]
        aucs.append(float(roc_auc_score([r["filled"] for r in rows],
                                        gbm.predict_proba(gaps.matrix_of(rows, feats))[:, 1])))
    out["gbm_all_temporal"] = {"auc": float(np.mean(aucs)), "auc_by_cutoff": aucs}
    print(f"GBM + all temporal     AUC {np.mean(aucs):.3f}")
    json.dump(out, open(ROOT / "outputs" / "temporal.json", "w"), indent=1)


if __name__ == "__main__":
    main()
