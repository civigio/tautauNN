# coding: utf-8

"""
Compares the HH score of a trained tautauNN model with the official network score stored in the skims
(dnn_HHbbtt_HH, see CCLUB HHRun3DNN), on exactly the same events: the held-out fold of the model
(event % n_folds == fold_index), never seen in its training.

The samples, selection, input features and fold are all taken from the model's meta.json, and the events are loaded
with the same code as the training (load_sample_root + dynamic columns), so the inputs are identical. Both scores are
taken from the same rows, so no event matching is needed.

Since the official comparison is also made at the end of every training (train_combined.py, option
compare_official), this script is only needed for models trained before. The outputs, in --output-dir (default:
<model>/official_comparison), are those described in tautaunn/official_comparison.py (plots, official confusion matrix,
summary.txt, per category x channel subfolders unless --no-split), plus
    scores.npz              per event: yours (all nodes), official (HH, TT, DY), label, sample index, physical weight,
                            event number, pairType, for further checks

The HH samples of the physical comparison are those matching --hh-pattern (default: the SM point kl=1); the composition
weights of the confusion matrix use all HH samples, as in the training.

Run on lxplus in the tautauNN environment (source setup.sh), on CPU; it reads the nominal skims of all samples of the
training (about 1 hour for v1_test2_noHbb with the compact skims, mostly reading the TT and DY samples; run it as a
condor job, e.g. ~/tn_condor/cmp/cmp.sub, if the session may end before). Example:

    python scripts/compare_official_score.py \\
        $TN_DATA_DIR/store/Training/v1_test2_noHbb/hbt_PSbaseline_..._FI0_SD1
"""

from __future__ import annotations

import os
import re
import sys
import json
import fnmatch
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tautaunn without setup.sh


from tautaunn.official_comparison import OFFICIAL_NODES, compare_official  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir", help="model folder (with meta.json and the saved model)")
    parser.add_argument("--output-dir", default=None, help="default: <model_dir>/official_comparison")
    parser.add_argument("--hh-pattern", default="*ggHH_kl_1_kt_1*", help="HH samples used for the HH class "
                        "(fnmatch on the sample key), default: %(default)s")
    parser.add_argument("--bins", type=int, default=50, help="number of bins of the 1D histograms in [0, 1]")
    parser.add_argument("--max-events", type=int, default=-1,
                        help="stop reading a sample after the file in which this number of selected events is "
                        "exceeded (whole files are read, so for most samples this changes nothing; for tests)")
    parser.add_argument("--no-split", action="store_true", help="only the inclusive outputs, no subfolders per "
                        "category and channel")
    parser.add_argument("--batch-size", type=int, default=65536, help="batch size of the model evaluation")
    return parser.parse_args()


def find_samples(meta: dict) -> list:
    """
    Returns the Sample objects of the training (with labels), rebuilt from the config and the keys in meta.json.
    """
    from tautaunn.config import sample_sets, expand_samples

    sample_set = meta["task"]["sample_set"]
    by_key = {sample.key: sample for sample in expand_samples(sample_sets[sample_set])}
    samples = []
    for key in meta["loaded_sample_names"]:
        if key not in by_key:
            raise ValueError(f"sample {key} of meta.json is not in sample set {sample_set} of the current config")
        samples.append(by_key[key].with_label_and_loss_weight(meta["samples"][key]["label"], 1.0))
    return samples


def columns_and_dynamic(meta: dict) -> tuple[list[str], list[str], set[str], list[str]]:
    """
    Same column logic as train_combined.train(): inputs + selection columns + extra columns, with the dynamic
    columns expanded into the skim columns they need.
    """
    from tautaunn.config import dynamic_columns

    cont_names = list(meta["input_names"]["cont"])
    cat_names = list(meta["input_names"]["cat"])
    columns = set(cont_names) | set(cat_names)
    for selection in meta["selections"].values():
        if selection:
            columns |= set(re.findall(r"[a-zA-Z_][\w_]*", selection))
    columns |= {"event", "genWeight", "puWeight", "pairType"} | set(OFFICIAL_NODES)
    all_dyn = set(dynamic_columns)
    dyn_names = set()
    while (to_expand := columns & all_dyn):
        for name in to_expand:
            columns |= set(dynamic_columns[name][0])
        columns -= to_expand
        dyn_names |= to_expand
    dyn_names = sorted(dyn_names, key=list(dynamic_columns).index)
    return cont_names, cat_names, columns, dyn_names


def load_model(model_dir: str):
    import tensorflow as tf
    return tf.saved_model.load(model_dir)


def predict(model, cont: np.ndarray, cat: np.ndarray, batch_size: int) -> np.ndarray:
    import tensorflow as tf
    outputs = []
    for start in range(0, len(cont), batch_size):
        outputs.append(model(
            [tf.constant(cont[start:start + batch_size]), tf.constant(cat[start:start + batch_size])],
            training=False,
        ).numpy())
    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 0), dtype=np.float32)


def flatten_rec(rec: np.ndarray, dtype) -> np.ndarray:
    return rec.astype([(n, dtype) for n in rec.dtype.names], copy=False).view(dtype).reshape((-1, len(rec.dtype)))


def main() -> None:
    args = parse_args()

    from tautaunn.config import skim_dirs, precounter_dirs, luminosities
    from tautaunn.util import load_sample_root, calc_new_columns
    from tautaunn.config import dynamic_columns

    with open(os.path.join(args.model_dir, "meta.json")) as f:
        meta = json.load(f)
    output_dir = args.output_dir or os.path.join(args.model_dir, "official_comparison")
    os.makedirs(output_dir, exist_ok=True)

    class_names = [meta["class_names"][str(i)] for i in range(meta["n_classes"])]
    n_folds, fold_index = meta["n_folds"], meta["fold_index"]
    if meta["task"].get("parameterize_year") not in (None, False, "n", "no"):
        raise NotImplementedError("models with the year as input are not supported yet")
    samples = find_samples(meta)
    cont_names, cat_names, columns, dyn_names = columns_and_dynamic(meta)
    print(f"model: {meta['model_name']}")
    print(f"held-out fold: event % {n_folds} == {fold_index}, {len(samples)} samples, classes {class_names}")

    model = load_model(args.model_dir)

    # load the held-out events of each sample, score them and keep both scores
    per_sample = []
    for i, sample in enumerate(samples):
        rec = load_sample_root(
            skim_dirs[sample.year],
            precounter_dirs[sample.year],
            sample,
            sorted(columns),
            meta["selections"][sample.year],
            max_events=args.max_events,
        )
        held = (rec["event"].astype(np.int64) % n_folds) == fold_index
        rec = rec[held]
        if not len(rec):
            print(f"  {sample.key}: no held-out events")
            continue
        n_gen = float(rec["n_gen_events"][0])
        rec = calc_new_columns(rec, {name: dynamic_columns[name] for name in dyn_names})
        cont = flatten_rec(rec[cont_names], np.float32)
        cat = flatten_rec(rec[cat_names], np.int32)
        finite = np.isfinite(cont).all(axis=1)
        scores = predict(model, cont[finite], cat[finite], args.batch_size)
        per_sample.append({
            "key": sample.key,
            "index": i,
            "label": sample.label,
            "scores": scores,
            "official": flatten_rec(rec[OFFICIAL_NODES][finite], np.float32),
            "w_phys": (luminosities[sample.year] * rec["genWeight"].astype(np.float64) *
                       rec["puWeight"].astype(np.float64) / n_gen)[finite],
            "event": rec["event"][finite].astype(np.int64),
            "pair_type": rec["pairType"][finite].astype(np.int8),
        })
        print(f"  {sample.key}: {int(finite.sum())} held-out events scored")
        del rec, cont, cat

    # concatenate
    scores = np.concatenate([s["scores"] for s in per_sample])
    official = np.concatenate([s["official"] for s in per_sample])
    label = np.concatenate([np.full(len(s["scores"]), s["label"], dtype=np.int8) for s in per_sample])
    sample_index = np.concatenate([np.full(len(s["scores"]), s["index"], dtype=np.int16) for s in per_sample])
    w_phys = np.concatenate([s["w_phys"] for s in per_sample])
    event = np.concatenate([s["event"] for s in per_sample])
    pair_type = np.concatenate([s["pair_type"] for s in per_sample])
    keys = [samples[i].key for i in range(len(samples))]
    np.savez_compressed(
        os.path.join(output_dir, "scores.npz"),
        scores=scores, official=official, label=label, sample=sample_index, w_phys=w_phys, event=event,
        pair_type=pair_type,
        sample_keys=np.array(keys), class_names=np.array(class_names), official_nodes=np.array(OFFICIAL_NODES),
    )

    # composition weights (batch weight of the sample shared among its held-out events, i.e. the class composition
    # seen in the training) and the HH samples of the physical comparison
    batch_weights = np.array([meta["batch_weights"][k] for k in keys])
    n_per_sample = np.bincount(sample_index, minlength=len(keys)).astype(float)
    w_comp = batch_weights[sample_index] / n_per_sample[sample_index]
    sm_hh = np.array([fnmatch.fnmatch(k, args.hh_pattern) for k in keys])[sample_index]
    categories = np.array([samples[i].category for i in range(len(samples))])[sample_index]
    compare_official(
        output_dir,
        scores=scores, official=official, label=label, w_phys=w_phys, w_comp=w_comp, sm_hh=sm_hh,
        class_names=class_names,
        header=[f"model: {meta['model_name']}", f"held-out fold {fold_index} of {n_folds}; "
                f"HH samples of the physical comparison: {args.hh_pattern}"],
        category=None if args.no_split else categories,
        pair_type=None if args.no_split else pair_type,
        bins=args.bins,
    )
    print(f"outputs written to {output_dir}")


if __name__ == "__main__":
    main()
