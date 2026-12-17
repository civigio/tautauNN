# coding: utf-8

"""
Re-bins the output score of one node using per-event predictions (validation_predictions.npz or
heldout_predictions.npz, written by the training), plots it per true class and prints the
content of every bin and class, with the percentages of the last bins (--detail-bins).

Two weightings are shown:
    comp  weights resembling the class composition seen in the training (balanced classes)
    phys  expected physical yields (lumi * xsec * efficiency); for the HH class only the samples matching
          --phys-hh-pattern (default: the SM point kl=1) are used, as summing the kl benchmarks is not physical

With --preset (e.g. 2024_res2b_tautau), the events are restricted to one category (res1b/res2b, taken from the
sample names) and the HH node is binned with exactly the bin edges of the corresponding prefit datacard (see PRESETS).
Presets need a single channel: the channel is read from the selection stored in the meta.json next to the npz and must
match the one of the preset. This holds for single-channel trainings (e.g. selection set tautau_v1) and for the
<model>/heldout_categories/<category>_<channel>/ outputs of the training.

At the end, the tail ratio N(score >= 0.99) / N(score >= 0.75) of the node is printed per true class and weighting
(--ratio-thresholds), on the selected events and independently of the binning; the training writes the same numbers
for the HH node to HH_score_ratio.txt, so this is mainly for models trained before that.

Only numpy, matplotlib and tautaunn/score_ratio.py are needed. Examples:

    python scripts/plot_outputs.py v1_etau_res1b/hbt_.../validation_predictions.npz --preset 2024_res1b_etau
    python scripts/plot_outputs.py <model>/heldout_categories/res2b_tautau/heldout_predictions.npz \
        --preset 2024_res2b_tautau --detail-bins 3
    python scripts/plot_outputs.py v1_test1/hbt_.../validation_predictions.npz --node HH --bins 40 --range 0 1
"""

from __future__ import annotations

import os
import re
import sys
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tautaunn without setup.sh
from tautaunn.score_ratio import score_ratio_table, format_score_ratio_table


# channel name -> pairType (0 = mutau, 1 = etau, 2 = tautau, 6 = boosted tautau; checked on the skims)
PAIR_TYPES = {"mutau": 0, "etau": 1, "tautau": 2}

# HH node bin edges of the prefit datacards in /home/civigio/bbtautau/datacards/prefit_datacards_20261118
# (hhbbtt_<category>_<channel>_2024_13p6TeV.root, axis "DNN score (HH node)"; all histograms of a file share them);
# the values are the float32 edges stored in the files, printed exactly, so that scores (float32) are binned identically
PRESET_EDGES = {
    "2024_res1b_etau": [0.7490000128746033, 0.7789999842643738, 0.8410000205039978, 0.8840000033378601, 0.916100025177002, 0.9391999840736389, 0.9567000269889832, 0.9692999720573425, 0.9793939590454102, 0.9878787994384766, 0.9927272796630859, 0.996666669845581, 1.0],  # noqa: E501
    "2024_res1b_mutau": [0.7490000128746033, 0.7549999952316284, 0.8159999847412109, 0.859000027179718, 0.8939999938011169, 0.9203000068664551, 0.9412999749183655, 0.9567000269889832, 0.9685999751091003, 0.9778788089752197, 0.9848484992980957, 0.9900000095367432, 0.9939393997192383, 0.9972727298736572, 1.0],  # noqa: E501
    "2024_res1b_tautau": [0.7490000128746033, 0.7730000019073486, 0.8790000081062317, 0.9265999794006348, 0.9517999887466431, 0.967199981212616, 0.9775757789611816, 0.9842424392700195, 0.9890909194946289, 0.9927272796630859, 0.9951515197753906, 0.9975757598876953, 1.0],  # noqa: E501
    "2024_res2b_etau": [0.7490000128746033, 0.8339999914169312, 0.9021000266075134, 0.9434000253677368, 0.9657999873161316, 0.9793939590454102, 0.9875757694244385, 0.993030309677124, 0.9957575798034668, 0.9981818199157715, 1.0],  # noqa: E501
    "2024_res2b_mutau": [0.7490000128746033, 0.7850000262260437, 0.8690000176429749, 0.9175000190734863, 0.9469000101089478, 0.9664999842643738, 0.978787899017334, 0.9863636493682861, 0.9912121295928955, 0.9942424297332764, 0.996363639831543, 0.9981818199157715, 1.0],  # noqa: E501
    "2024_res2b_tautau": [0.7490000128746033, 0.8759999871253967, 0.963699996471405, 0.9827272891998291, 0.9903030395507812, 0.9942424297332764, 0.996363639831543, 0.9993939399719238, 1.0],  # noqa: E501
}

# preset name -> node, category, channel and bin edges
PRESETS = {
    name: {
        "node": "HH",
        "year": name.split("_")[0],
        "category": name.split("_")[1],
        "channel": name.split("_")[2],
        "pair_type": PAIR_TYPES[name.split("_")[2]],
        "edges": edges,
    }
    for name, edges in PRESET_EDGES.items()
}


def single_pair_type_from_meta(npz_path: str) -> int | None:
    """
    Returns the pairType if the selection in the meta.json next to *npz_path* restricts the training to a single one
    (e.g. "... & (pairType == 1) & ..."), and None otherwise (e.g. the baseline, which ORs several channels).
    """
    meta_path = os.path.join(os.path.dirname(os.path.abspath(npz_path)), "meta.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path) as f:
        selections = json.load(f).get("selections")
    if not selections:
        return None
    sel_strs = list(selections.values()) if isinstance(selections, dict) else [selections]
    pair_types = set()
    for sel in sel_strs:
        if not isinstance(sel, str) or "|" in sel:
            return None
        found = set(map(int, re.findall(r"\(pairType == (\d+)\)", sel)))
        if len(found) != 1:
            return None
        pair_types |= found
    return pair_types.pop() if len(pair_types) == 1 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("npz", help="validation_predictions.npz or heldout_predictions.npz")
    parser.add_argument("--preset", default=None, choices=list(PRESETS),
                        help="category, channel and datacard binning of the HH node (overrides --node and the binning)")
    parser.add_argument("--node", default="HH", help="output node (class name)")
    parser.add_argument("--edges", default=None, help="comma separated bin edges (overrides --bins/--range)")
    parser.add_argument("--bins", type=int, default=40, help="number of equal-width bins")
    parser.add_argument("--range", nargs=2, type=float, default=(0.0, 1.0), help="score range")
    parser.add_argument("--phys-hh-pattern", default="ggHH_kl_1_kt_1_c2_0", help="HH samples used for phys weights")
    parser.add_argument("--output-dir", default=None, help="where to save plots (default: next to the npz)")
    parser.add_argument("--tag", default=None, help="suffix of the plot names")
    parser.add_argument("--ratio-thresholds", default="0.75,0.99",
                        help="low,high: print N(score >= high) / N(score >= low) per class (default: 0.75,0.99)")
    parser.add_argument("--detail-bins", type=int, default=1, help="print the class breakdown of the last N bins")
    args = parser.parse_args()

    d = np.load(args.npz)
    class_names = list(d["class_names"])

    # preset: node, binning and event selection
    preset = PRESETS[args.preset] if args.preset else None
    if preset:
        if args.edges:
            print("--preset and --edges cannot be combined")
            return 1
        args.node = preset["node"]
        args.edges = ",".join(repr(e) for e in preset["edges"])
    if args.node not in class_names:
        print(f"unknown node {args.node}, choose from {class_names}")
        return 1
    node = class_names.index(args.node)
    scores, label, sample = d["scores"][:, node], d["label"], d["sample"]
    sample_keys = list(d["sample_keys"])

    # event selection of the preset
    selected = np.ones(len(label), dtype=bool)
    if preset:
        # category and year from the sample keys (e.g. "2024_TTto2L2Nu_res1b")
        good = [
            i for i, k in enumerate(sample_keys)
            if k.startswith(f"{preset['year']}_") and k.endswith(f"_{preset['category']}")
        ]
        if not good:
            print(f"no sample of year {preset['year']} and category {preset['category']} in the npz")
            return 1
        selected &= np.isin(sample, good)
        # channel: the training must be restricted to the one of the preset
        pt = single_pair_type_from_meta(args.npz)
        if pt is None:
            print("the training selection (meta.json) is not restricted to a single pairType, presets need "
                  "single-channel trainings")
            return 1
        if pt != preset["pair_type"]:
            print(f"the training selection has pairType {pt}, but preset {args.preset} needs {preset['pair_type']}")
            return 1
        print(f"preset {args.preset}: HH node, category {preset['category']}, channel {preset['channel']} "
              f"(training selection pairType == {pt}), {len(preset['edges']) - 1} datacard bins")
        print(f"selected {selected.sum()} of {len(label)} events")
        if not selected.any():
            return 1

    edges = (
        np.array([float(e) for e in args.edges.split(",")])
        if args.edges else
        np.linspace(*args.range, args.bins + 1)
    )
    if np.any(np.diff(edges) <= 0):
        print("bin edges must be increasing")
        return 1
    # include the score 1.0 exactly in the last bin
    scores = np.where(scores == edges[-1], np.nextafter(edges[-1], 0), scores)

    # physical weights: only the selected HH samples
    w_phys = d["w_phys"].astype(np.float64).copy()
    hh = class_names.index("HH") if "HH" in class_names else None
    if hh is not None:
        used = [i for i, k in enumerate(sample_keys) if d["sample_labels"][i] == hh and args.phys_hh_pattern in k]
        if not used:
            print(f"no HH sample matches '{args.phys_hh_pattern}'")
            return 1
        drop = np.isin(sample, [i for i, l in enumerate(d["sample_labels"]) if l == hh and i not in used])
        w_phys[drop] = 0.0
        print(f"phys weights: HH from {[str(sample_keys[i]) for i in used]}")

    weightings = {"comp": d["w_comp"].astype(np.float64), "phys": w_phys, "raw": np.ones_like(w_phys)}
    n_bins = len(edges) - 1
    in_range = selected & (scores >= edges[0]) & (scores < edges[-1])

    # histograms per class and weighting: [weighting][class] -> (sum w, sum w^2)
    hists = {}
    for wname, w in weightings.items():
        hists[wname] = []
        for c in range(len(class_names)):
            m = in_range & (label == c)
            h, _ = np.histogram(scores[m], bins=edges, weights=w[m])
            h2, _ = np.histogram(scores[m], bins=edges, weights=w[m] ** 2)
            hists[wname].append((h, h2))

    # tables
    bin_labels = [f"{lo:.6g}-{hi:.6g}" for lo, hi in zip(edges[:-1], edges[1:])]
    for wname in weightings:
        total = sum(h.sum() for h, _ in hists[wname])
        print(f"\n=== {args.preset or ''} {args.node} node, weights: {wname}  (total in {edges[0]:.4g}-{edges[-1]:.4g}: {total:.5g}) ===")
        print(f"{'bin':>16s} " + " ".join(f"{c:>11s}" for c in class_names) + f" {'sum':>11s}")
        for b in range(n_bins):
            vals = [h[b] for h, _ in hists[wname]]
            print(f"{bin_labels[b]:>16s} " + " ".join(f"{v:11.4g}" for v in vals) + f" {sum(vals):11.4g}")

        # detailed breakdown of the last bins; "% of class (cut)" = fraction of the class at or above the bin's
        # lower edge (cumulative), i.e. the efficiency of a cut at that edge
        for b in range(n_bins - 1, n_bins - 1 - min(args.detail_bins, n_bins), -1):
            last = [(h[b], np.sqrt(h2[b])) for h, h2 in hists[wname]]
            last_sum = sum(v for v, _ in last)
            print(f"\nbin {bin_labels[b]}:")
            print(f"{'class':>10s} {'content':>12s} {'% of hist total':>16s} {'% of bin':>14s} "
                  f"{'% of class (cut)':>17s}")
            for c, (v, e) in enumerate(last):
                class_tot = hists[wname][c][0].sum()
                class_above = hists[wname][c][0][b:].sum()
                print(
                    f"{class_names[c]:>10s} {v:12.4g} {100 * v / total:15.3f}% "
                    f"{(100 * v / last_sum if last_sum else 0):13.2f}% "
                    f"{(100 * class_above / class_tot if class_tot else 0):16.2f}%"
                    f"   (+- {100 * e / total:.3f}% stat)"
                )
            print(f"{'sum':>10s} {last_sum:12.4g} {100 * last_sum / total:15.3f}%")

    # plots: bins shown with equal width, labelled by their edges
    out_dir = args.output_dir or os.path.dirname(os.path.abspath(args.npz))
    tag = (f"_{args.preset}" if preset else "") + (f"_{args.tag}" if args.tag else "")
    x = np.arange(n_bins + 1)
    for wname in ("comp", "phys"):
        fig, ax = plt.subplots(figsize=(10, 6))
        for c in range(len(class_names)):
            h, h2 = hists[wname][c]
            step = ax.stairs(h, x, lw=2, label=class_names[c])
            ax.errorbar(x[:-1] + 0.5 + 0.04 * (c - 2), h, yerr=np.sqrt(h2), fmt="none", color=step.get_edgecolor(), lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{e:.6g}" for e in edges], rotation=45)
        ax.set_xlabel(f"{args.node} output (bins shown with equal width)")
        ax.set_ylabel("Events" if wname == "phys" else "Weighted events (training composition)")
        ax.set_yscale("log")
        ax.set_title(f"{args.preset + ': ' if preset else ''}{args.node} node, {wname} weights")
        ax.legend()
        fig.tight_layout()
        path = os.path.join(out_dir, f"output_{args.node}_rebinned_{wname}{tag}.png")
        fig.savefig(path)
        plt.close(fig)
        print(f"saved {path}")

    # tail ratio of the node per true class, on the selected events (independent of the binning)
    thresholds = tuple(float(t) for t in args.ratio_thresholds.split(","))
    if len(thresholds) != 2 or thresholds[0] >= thresholds[1]:
        print("--ratio-thresholds must be low,high")
        return 1
    table = score_ratio_table(
        scores[selected], label[selected], class_names, {w: v[selected] for w, v in weightings.items()}, thresholds,
    )
    print("\n" + format_score_ratio_table(
        table, f"=== {args.preset or ''} {args.node} node, tail ratio (phys: HH from '{args.phys_hh_pattern}' only) ===",
        thresholds,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
