# coding: utf-8

"""
Validates the network inputs of a sample set before a training: all samples are loaded with the same code, columns,
selection and dynamic (masked) columns as in the training, and the inputs are checked for

- non-finite values (NaN, inf),
- leftover placeholders of missing objects (|x| > 900 for quantities that are not momenta, energies or masses),
- categorical values that are not listed in config.embedding_expected_inputs (they would be embedded as zeros),
- unphysical four-vectors (|p| > E) of the objects passed to the LBN.

Finally, the number of events per sample and the mean per class, minimum and maximum of every continuous input are
printed. Only running statistics are kept, so the memory consumption is of the order of the largest single sample.

Requires the environment of setup.sh. Example:

    python scripts/validate_inputs.py --sample-set smoketest2024_res2b

Exits with code 1 if problems were found.
"""

from __future__ import annotations

import re
import sys
import argparse

import numpy as np

import tautaunn.config as cfg
from tautaunn.util import load_sample_root, calc_new_columns


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample-set", default="singleH2024_res1b+res2b_train", choices=list(cfg.sample_sets))
    parser.add_argument("--label-set", default="multi4_singleH", choices=list(cfg.label_sets))
    parser.add_argument("--cont-feature-set", default="run3_v1", choices=list(cfg.cont_feature_sets))
    parser.add_argument("--cat-feature-set", default="run3_v1", choices=list(cfg.cat_feature_sets))
    parser.add_argument("--lbn-set", default="run3_v1", help="LBN set, or 'none'")
    parser.add_argument("--selection-set", default="baseline", help="selection set, or 'none'")
    args = parser.parse_args()

    samples = cfg.expand_samples(cfg.sample_sets[args.sample_set])
    class_names = {label: data["name"] for label, data in cfg.label_sets[args.label_set].items()}

    # continuous inputs including those of the lbn, categorical inputs
    cont = list(cfg.cont_feature_sets[args.cont_feature_set])
    if args.lbn_set != "none":
        for name in cfg.lbn_sets[args.lbn_set].input_features:
            if name and name not in cont:
                cont.append(name)
    cat = list(cfg.cat_feature_sets[args.cat_feature_set])

    # selection
    sel = None
    if args.selection_set != "none":
        sel = " & ".join(f"({s})" for s in cfg.selection_sets[args.selection_set])

    # columns to read, expanding dynamic columns
    cols = set(cont + cat + ["event", "genWeight", "puWeight"])
    if sel:
        cols |= set(re.findall(r"[a-zA-Z_][\w_]*", sel))
    dyn = set()
    while (to_expand := cols & set(cfg.dynamic_columns)):
        for name in to_expand:
            cols |= set(cfg.dynamic_columns[name][0])
        cols -= to_expand
        dyn |= to_expand
    dyn = sorted(dyn, key=list(cfg.dynamic_columns).index)

    # objects whose four-vectors are checked
    four_vectors = [
        name[:-2] for name in cont
        if name.endswith("_e") and all(f"{name[:-2]}_{c}" in cont for c in ["px", "py", "pz"])
    ]
    # quantities allowed to exceed |x| > 900 (momenta, energies, masses)
    large_ok = lambda name: name.endswith(("_e", "_px", "_py", "_pz", "_mass")) or name in ("M_chi",)  # noqa: E731

    print(f"sample set {args.sample_set}: {len(samples)} sample(s), {len(cont)} continuous and {len(cat)} categorical "
          f"inputs, selection {args.selection_set}")

    problems = []
    stats = {}  # feature -> label -> [n, sum, min, max]
    n_events = {}
    for sample in samples:
        rec = load_sample_root(
            cfg.skim_dirs[sample.year], cfg.precounter_dirs[sample.year], sample, list(cols), sel, cache_dir=None,
        )
        n_events[sample.key] = len(rec)
        if not len(rec):
            continue
        rec = calc_new_columns(rec, {name: cfg.dynamic_columns[name] for name in dyn})

        for name in cont:
            v = np.asarray(rec[name], dtype=np.float64)
            if (bad := int((~np.isfinite(v)).sum())):
                problems.append(f"{sample.key}: {name} has {bad} non-finite value(s)")
            if not large_ok(name) and (n_large := int((np.abs(v) > 900).sum())):
                problems.append(
                    f"{sample.key}: {name} has {n_large} value(s) with |x| > 900 (placeholder?), "
                    f"min {v.min():.4g}, max {v.max():.4g}",
                )
            st = stats.setdefault(name, {}).setdefault(sample.label, [0, 0.0, np.inf, -np.inf])
            st[0] += len(v)
            st[1] += float(np.nansum(v))
            st[2] = min(st[2], float(np.nanmin(v)))
            st[3] = max(st[3], float(np.nanmax(v)))
            del v

        for name in cat:
            unknown = set(np.unique(rec[name]).tolist()) - set(cfg.embedding_expected_inputs[name])
            if unknown:
                problems.append(f"{sample.key}: categorical {name} has unexpected value(s) {sorted(unknown)}")

        for obj in four_vectors:
            e = np.asarray(rec[f"{obj}_e"], dtype=np.float64)
            p = np.sqrt(sum(np.asarray(rec[f"{obj}_{c}"], dtype=np.float64)**2 for c in ["px", "py", "pz"]))
            if (bad := int((p > e * 1.01 + 1.0).sum())):
                problems.append(f"{sample.key}: {obj} has {bad} event(s) with |p| > E (unphysical four-vector)")
        del rec

    print("\n=== events after selection per sample")
    for key, n in n_events.items():
        print(f"  {key:60s} {n:12_d}")
    print(f"  {'total':60s} {sum(n_events.values()):12_d}")

    labels = sorted({label for d in stats.values() for label in d})
    header = " ".join(f"{class_names.get(label, label):>10s}" for label in labels)
    print(f"\n=== continuous inputs: mean per class, minimum and maximum over all samples\n  {'':22s} {header}")
    for name, d in stats.items():
        means = " ".join(f"{d[label][1] / d[label][0]:10.4g}" if label in d else f"{'-':>10s}" for label in labels)
        lo = min(x[2] for x in d.values())
        hi = max(x[3] for x in d.values())
        print(f"  {name:22s} {means}   min {lo:10.4g} max {hi:10.4g}")

    print(f"\n=== {len(problems)} problem(s) found" if problems else "\n=== no problems found")
    for p in problems:
        print(f"  {p}")

    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
