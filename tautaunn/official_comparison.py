# coding: utf-8

"""
Comparison of the HH score of a tautauNN model with the official network score stored in the skims (dnn_HHbbtt_*,
see CCLUB HHRun3DNN) on the same held-out events. Used at the end of train_combined.train() (option compare_official)
and by scripts/compare_official_score.py (for models trained before).

compare_official() writes into an output directory:
    HH_score_<class>.png    both HH scores of the events of one true class, shapes normalized to unit area
    HH_score_2d_<class>.png tautauNN HH score (x) vs the official one (y), per true class
    HH_score_all.png        all classes in one figure (one panel per class, both scores)
    confusion_matrix_official_{row,col}_normalized.png
                            confusion matrix of the official network made as in the training (argmax of the nodes,
                            composition weights, all HH samples, rows or columns normalized), to be compared with the
                            training's own confusion_matrix_*_normalized.png; the official network has only the nodes
                            HH, TT, DY, so its matrix is (true classes) x (HH, TT, DY)
    summary.txt             per class: events, fraction with a missing official score, correlation of the two scores;
                            the background left for fixed HH signal efficiencies, for each score and the combination
                            0.5 * tautauNN + 0.5 * official; the official confusion matrix as numbers
    <category>_<channel>/   the same for the events of one category (res1b, res2b, ...) and channel (etau, mutau,
                            tautau, from pairType); boosted tautau (pairType 6) is only in the inclusive outputs. The
                            composition weights are those of the whole fold, so the row-normalized confusion matrix has
                            the same meaning as the inclusive one, while the column-normalized one reflects the class mix
                            of the category

Weights of the score comparison: physical yields (absolute values); for the HH class only the SM samples (kl=1) are
used, as summing the kl benchmarks is not physical. Events whose official score is missing (-999) are counted in
summary.txt and left out.
"""

from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# official network outputs stored in the skims
OFFICIAL_NODES = ["dnn_HHbbtt_HH", "dnn_HHbbtt_TT", "dnn_HHbbtt_DY"]
# signal efficiencies at which the remaining background is compared
SIGNAL_EFFICIENCIES = [0.3, 0.5, 0.7, 0.9]
# channel -> pairType (checked on the skims, as in scripts/plot_outputs.py)
CHANNELS = {"etau": 1, "mutau": 0, "tautau": 2}
# pattern of the SM HH samples (substring of the sample key) used for the HH class in the physical comparison
SM_HH_PATTERN = "kl_1_kt_1_c2_0"


def background_left(sig_score, sig_w, bkg_score, bkg_w, efficiencies) -> list[float]:
    """
    For each signal efficiency, the threshold keeping that fraction of the (weighted) signal and the fraction of the
    (weighted) background above it.
    """
    order = np.argsort(sig_score)[::-1]
    cum = np.cumsum(sig_w[order]) / np.sum(sig_w)
    result = []
    for eff in efficiencies:
        threshold = sig_score[order][min(np.searchsorted(cum, eff), len(order) - 1)]
        result.append(float(np.sum(bkg_w[bkg_score >= threshold]) / np.sum(bkg_w)))
    return result


def plot_confusion_matrices(true_classes, pred_classes, weights, true_names, pred_names, name, output_dir) -> list[str]:
    """
    Confusion matrix as in train_combined.train() (sklearn confusion_matrix with sample weights, seaborn heatmap, rows
    and columns normalized), here also allowing fewer predicted than true classes. Returns text lines for the summary.
    """
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    n_labels = max(len(true_names), len(pred_names))
    conf_matrix = confusion_matrix(
        true_classes, pred_classes, labels=range(n_labels), sample_weight=weights,
    ).astype(float)[:len(true_names), :len(pred_names)]
    lines = []
    for axis, norm_name in [(1, "row"), (0, "col")]:
        norm = conf_matrix.sum(axis=axis, keepdims=True)
        cm = np.divide(conf_matrix, norm, out=np.zeros_like(conf_matrix), where=norm != 0)
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", ax=ax, xticklabels=pred_names, yticklabels=true_names)
        ax.set_xlabel(f"Predicted label ({name})")
        ax.set_ylabel("True label")
        ax.set_title(f"Confusion matrix {name} ({'rows' if axis == 1 else 'columns'} normalized, held-out fold)")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"confusion_matrix_{name}_{norm_name}_normalized.png"))
        plt.close(fig)
        lines.append(f"confusion matrix {name}, {'rows' if axis == 1 else 'columns'} normalized "
                     "(rows: true, columns: predicted)")
        lines.append(f"{'':10s} " + " ".join(f"{n:>8s}" for n in pred_names))
        for t, row in zip(true_names, cm):
            lines.append(f"{t:10s} " + " ".join(f"{x:8.3f}" for x in row))
        lines.append("")
    return lines


def analyze(
    output_dir: str,
    title: str,
    *,
    scores: np.ndarray,
    official: np.ndarray,
    label: np.ndarray,
    w_phys: np.ndarray,
    w_comp: np.ndarray,
    sm_hh: np.ndarray,
    class_names: list[str],
    header: list[str],
    bins: int = 50,
) -> None:
    """
    Writes the plots, the official confusion matrix and summary.txt for one set of events (per-event arrays: tautauNN
    scores (all nodes), official scores (OFFICIAL_NODES), true label, physical and composition weights, whether the
    event belongs to an SM HH sample) into *output_dir*.
    """
    os.makedirs(output_dir, exist_ok=True)

    # events of the score comparison: official score present, and for HH only the SM samples
    hh_label = class_names.index("HH")
    valid = official[:, 0] >= 0
    use = valid & ((label != hh_label) | sm_hh)
    yours_hh = scores[:, hh_label]
    off_hh = official[:, 0]
    w = np.abs(w_phys)

    lines = list(header) + [f"events: {title}", "weights: physical yields (absolute values); HH class: SM (kl=1) only",
                            ""]
    lines.append(f"{'class':10s} {'events':>9s} {'missing official':>17s} {'corr(yours, official)':>22s}")
    edges = np.linspace(0, 1, bins + 1)
    fig_all, axes = plt.subplots(1, len(class_names), figsize=(4 * len(class_names), 3.8), squeeze=False)
    for c, name in enumerate(class_names):
        in_class = label == c
        if c == hh_label:
            in_class &= sm_hh
        n = int(in_class.sum())
        missing = float(np.mean(~valid[in_class])) if n else 0.0
        sel = in_class & valid
        corr = float(np.corrcoef(yours_hh[sel], off_hh[sel])[0, 1]) if sel.sum() > 1 else float("nan")
        lines.append(f"{name:10s} {n:9d} {100 * missing:16.2f}% {corr:22.3f}")
        if not sel.sum():
            continue

        # 1D shapes, one figure per class and one panel of the combined figure
        for ax in [plt.subplots(figsize=(6, 4.5))[1], axes[0, c]]:
            ax.hist(yours_hh[sel], bins=edges, weights=w[sel], density=True, histtype="step", lw=1.5,
                    label="tautauNN HH")
            ax.hist(off_hh[sel], bins=edges, weights=w[sel], density=True, histtype="step", lw=1.5,
                    label="official dnn_HHbbtt_HH")
            ax.set_yscale("log")
            ax.set_xlabel("HH score")
            ax.set_title(f"true class {name}")
            ax.legend(fontsize=8)
            if ax is not axes[0, c]:
                ax.set_ylabel("normalized")
                ax.figure.tight_layout()
                ax.figure.savefig(os.path.join(output_dir, f"HH_score_{name}.png"))
                plt.close(ax.figure)

        # 2D
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        h = ax.hist2d(yours_hh[sel], off_hh[sel], bins=[edges, edges], weights=w[sel], cmin=1e-12,
                      norm=matplotlib.colors.LogNorm())
        fig.colorbar(h[3], ax=ax, label="expected events")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlabel("tautauNN HH score")
        ax.set_ylabel("official dnn_HHbbtt_HH")
        ax.set_title(f"true class {name}, corr {corr:.3f}")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"HH_score_2d_{name}.png"))
        plt.close(fig)
    fig_all.suptitle(title)
    fig_all.tight_layout()
    fig_all.savefig(os.path.join(output_dir, "HH_score_all.png"))
    plt.close(fig_all)

    # background left for fixed signal efficiencies (all backgrounds summed with their physical yields, and per class)
    sig = use & (label == hh_label)
    combos = {
        "tautauNN": yours_hh,
        "official": off_hh,
        "0.5 tautauNN + 0.5 official": 0.5 * yours_hh + 0.5 * off_hh,
    }
    lines += ["", "fraction of the background left above the HH-score threshold that keeps a given fraction of the "
              "HH signal (lower is better)"]
    lines.append(f"{'background':10s} {'score':30s} " + " ".join(f"{f'sig {int(100 * e)}%':>9s}"
                                                                for e in SIGNAL_EFFICIENCIES))
    bkg_groups = [("all", use & (label != hh_label))] + [
        (name, use & (label == c)) for c, name in enumerate(class_names) if c != hh_label
    ]
    for group_name, bkg in bkg_groups:
        if not bkg.sum() or not sig.sum():
            continue
        for combo_name, s in combos.items():
            left = background_left(s[sig], w[sig], s[bkg], w[bkg], SIGNAL_EFFICIENCIES)
            lines.append(f"{group_name:10s} {combo_name:30s} " + " ".join(f"{x:9.4f}" for x in left))
        lines.append("")

    # confusion matrix of the official network, as in the training: composition weights, all HH samples, argmax
    official_names = [n.replace("dnn_HHbbtt_", "") for n in OFFICIAL_NODES]
    official_to_label = np.array([class_names.index(n) for n in official_names])
    # the matrix keeps the first len(official_names) predicted columns, so these labels must be 0, 1, ...
    assert sorted(official_to_label) == list(range(len(official_names))), official_to_label
    lines += [f"confusion matrix of the official network on {int(valid.sum())} events with an official score "
              "(composition weights, all HH samples, as in the training)", ""]
    if valid.any():
        lines += plot_confusion_matrices(
            label[valid], official_to_label[np.argmax(official[valid], axis=1)], w_comp[valid], class_names,
            [class_names[i] for i in sorted(official_to_label)], "official", output_dir,
        )

    with open(os.path.join(output_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def compare_official(
    output_dir: str,
    *,
    scores: np.ndarray,
    official: np.ndarray,
    label: np.ndarray,
    w_phys: np.ndarray,
    w_comp: np.ndarray,
    sm_hh: np.ndarray,
    class_names: list[str],
    header: list[str],
    category: np.ndarray | None = None,
    pair_type: np.ndarray | None = None,
    bins: int = 50,
) -> None:
    """
    Runs analyze() on all events and, when *category* and *pair_type* (per event) are given, per category x channel in
    subfolders <category>_<channel>.
    """
    arrays = dict(scores=scores, official=official, label=label, w_phys=w_phys, w_comp=w_comp, sm_hh=sm_hh)
    common = dict(class_names=class_names, header=header, bins=bins)
    analyze(output_dir, "all held-out events", **arrays, **common)
    print(f"official comparison written to {output_dir}")
    if category is None or pair_type is None:
        return
    for cat in sorted(set(category.tolist())):
        for channel, pt in CHANNELS.items():
            m = (category == cat) & (pair_type == pt)
            if not m.any():
                continue
            analyze(
                os.path.join(output_dir, f"{cat}_{channel}"), f"held-out events, {cat} {channel}",
                **{k: v[m] for k, v in arrays.items()}, **common,
            )


def compare_official_eval_sets(
    output_dir: str,
    eval_sets: list[dict],
    class_names: list[str],
    header: list[str],
    bins: int = 50,
) -> None:
    """
    Entry point of train_combined.train(): *eval_sets* as given to write_heldout_categories() (one entry per sample
    and category with key, category, label, yield, batch weight and, per held-out event, the scores, pairType,
    genWeight * puWeight and the official scores under "official"). The weights are those of
    write_heldout_categories(): w_comp = batch weight / number of held-out events of the sample, w_phys = the yield
    shared according to genWeight * puWeight (uniformly without per-event weights). Samples without official scores
    are left out.
    """
    sets = [e for e in eval_sets if e.get("official") is not None and len(e["scores"])]
    if not sets:
        print("no official comparison: no held-out events with official scores")
        return
    n_per_sample = np.array([len(e["scores"]) for e in sets], dtype=np.int64)
    event_sample = np.repeat(np.arange(len(sets)), n_per_sample)
    bw = np.array([e["batch_weight"] for e in sets], dtype=np.float64)
    w_comp = (bw / np.maximum(n_per_sample, 1))[event_sample]
    w_phys = np.concatenate([
        (e["yield"] * e["phys_w"] / (e["phys_w"].sum() or 1.0)) if e["phys_w"] is not None else
        np.full(len(e["scores"]), e["yield"] / max(len(e["scores"]), 1))
        for e in sets
    ])
    hh_label = class_names.index("HH")
    sm_hh = np.array([e["label"] == hh_label and SM_HH_PATTERN in e["key"] for e in sets])[event_sample]
    compare_official(
        output_dir,
        scores=np.concatenate([e["scores"] for e in sets]).astype(np.float32),
        official=np.concatenate([e["official"] for e in sets]).astype(np.float32),
        label=np.array([e["label"] for e in sets], dtype=np.int8)[event_sample],
        w_phys=w_phys,
        w_comp=w_comp,
        sm_hh=sm_hh,
        class_names=class_names,
        header=list(header) + ["events: held-out fold in the evaluation categories (as heldout_categories/); "
                               f"HH samples of the physical comparison: *{SM_HH_PATTERN}*"],
        category=np.array([e["category"] for e in sets])[event_sample],
        pair_type=np.concatenate([e["pair_type"] for e in sets]),
        bins=bins,
    )
