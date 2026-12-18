#!/usr/bin/env python3
# coding: utf-8

"""
Submits a campaign of trainings (law task Training) to HTCondor at CERN as one DAG. Run it on lxplus from the checkout,
after `source setup.sh`.

- The code is frozen: a tarball of the checkout is sent to every job, so editing (or syncing) the code after the
  submission has no effect on queued or running jobs.
- Trainings that read the same samples (same sample set, selection, inputs, ...) share the caches on EOS
  ($TN_TRAINING_CACHE_DIR). One "prepare" job per such group loads the samples from ROOT first (DAG parent) and
  writes the per-sample caches (shared by all folds and seeds) and the dataset cache of its first training; the
  trainings of the group follow (DAG children) and read them, so the slow loading from ROOT happens once per group.
  Cache files are written atomically, so jobs that build the same file at the same time do not harm each other.
- An entry with "folds" and/or "seeds" (lists) expands into one training per fold and seed, all with the same
  version, as ExportEnsemble / ExportEnsembleWrapper need them.
- Every training is checked before the submission with the parameter parsing of law: unknown parameters or values are
  reported, and trainings whose output exists already are skipped.
- CERN batch enforces about 3 GB of memory per core: request_cpus follows the requested memory, and the number of
  TensorFlow threads follows request_cpus. Peak memory measured so far: ~13 GB for res1b+res2b, 20-27 GB for
  baseline_bResolved (including the res1b/res2b held-out evaluation).
- Outputs: $TN_STORE_DIR/Training/<version>/<model>/ (the normal store); job files and logs: <job-dir>/<campaign>/.

Campaign file (JSON):

    {
        "common": {<law parameter>: <value>, ...},
        "condor": {"memory_gb": 16, "max_runtime_h": 12, "gpu": false},
        "trainings": [
            {"version": "...", <law parameter overrides>, "condor": {"memory_gb": 30}},
            {"version": "...", "folds": [0, 1, 2, 3, 4], "seeds": [1, 2, 3, 4, 5]},
            ...
        ]
    }

Parameter names are the ones of `law run Training --help` with underscores (e.g. "sample_set", "units":
"128,128,256" or [128, 128, 256], "max_epochs": 100). The "condor" entries are optional (defaults above).

Examples:

    python scripts/condor/submit.py scripts/condor/campaigns/smoke.json --dry-run
    python scripts/condor/submit.py scripts/condor/campaigns/smoke.json
"""

from __future__ import annotations

import os
import re
import sys
import json
import itertools
import math
import shlex
import hashlib
import argparse
import tarfile
import subprocess

this_dir = os.path.dirname(os.path.abspath(__file__))
code_dir = os.path.dirname(os.path.dirname(this_dir))

# what is sent to the jobs (relative to the checkout)
code_entries = ["tautaunn", "scripts", "setup.sh", "law.cfg", "requirements.txt"]
excluded_parts = {"__pycache__", ".git", "data", ".law"}

# task parameters that determine the loaded samples (and therefore the shared per-sample cache files); fold and seed
# only change how the samples are split, so trainings of all folds and seeds share one prepare job
dataset_params = [
    "sample_set", "label_set", "selection_set", "cont_feature_set", "cat_feature_set", "lbn_set", "regression_set",
    "skip_official_comparison",  # changes the columns read, so the cache (loss weights, i.e. background_weight
    # and class_weights, are applied after loading and do not change the cache)
]

# environment of the submitting session that is forwarded to the jobs (the optional ones only when set)
forwarded_env = ["TN_CONDA_DIR", "TN_STORE_DIR", "TN_TRAINING_CACHE_DIR"]
forwarded_env_optional = ["TN_STORE_DIR_TRAINING", "TN_REG_MODEL_DIR"]

condor_defaults = {"memory_gb": 16.0, "max_runtime_h": 12.0, "gpu": False}

job_sh = r"""#!/usr/bin/env bash
# job.sh <prepare|train> <law args of Training ...>, written by scripts/condor/submit.py
set -e
mode="$1"; shift
echo "host $(hostname), start $(date), mode ${mode}, cpus ${REQUEST_CPUS}"
echo "args: $*"
scratch="${_CONDOR_SCRATCH_DIR:-$(mktemp -d)}"
mkdir -p "${scratch}/code"
tar xzf code.tgz -C "${scratch}/code"

# batch mode of setup.sh: nothing is installed, software and store are the ones of the submitting session
export TN_REMOTE_ENV="htcondor"
__EXPORTS__
# job-private data dir and law home (law index), so parallel jobs never write the same files
export TN_DATA_DIR="${scratch}/data"
export LAW_HOME="${scratch}/law_home"
# threads in line with request_cpus
export OMP_NUM_THREADS="${REQUEST_CPUS:-1}"
export TF_NUM_INTRAOP_THREADS="${REQUEST_CPUS:-1}"
export TF_NUM_INTEROP_THREADS="2"

source "${scratch}/code/setup.sh" ""
cd "${scratch}"
nvidia-smi -L 2> /dev/null || true

if [ "${mode}" = "prepare" ]; then
    python "${scratch}/code/scripts/condor/job_helper.py" prepare "$@"
else
    law run Training "$@" --skip-tensorboard || true
    # the job only succeeds if the model was written
    python "${scratch}/code/scripts/condor/job_helper.py" check "$@"
fi
echo "end $(date)"
"""


def law_args(params: dict) -> list[str]:
    args = []
    for key, value in params.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                args.append(flag)
            continue
        if isinstance(value, (list, tuple)):
            value = ",".join(map(str, value))
        args += [flag, str(value)]
    return args


def make_tarball(path: str) -> None:
    def filt(info):
        if excluded_parts & set(info.name.split("/")):
            return None
        return info
    with tarfile.open(path, "w:gz") as tar:
        for entry in code_entries:
            tar.add(os.path.join(code_dir, entry), arcname=entry, filter=filt)


def check_trainings(trainings: list[dict]) -> list[dict]:
    """
    Parses every training with law (as `law run Training` would), adds the dataset key (from the resolved parameter
    values, defaults included), the output path and whether it exists.
    """
    sys.path.insert(0, code_dir)
    import luigi.cmdline_parser
    import tautaunn.tasks.training  # noqa: F401, registers the Training task

    infos = []
    for t in trainings:
        params = {k: v for k, v in t.items() if k != "condor"}
        try:
            with luigi.cmdline_parser.CmdlineParser.global_instance(["Training"] + law_args(params)) as cp:
                task = cp.get_task_obj()
        except BaseException as e:  # argparse exits with SystemExit on unknown parameters
            raise ValueError(f"training {t.get('version')}: invalid parameters ({e!r}), see law run Training --help")
        resolved = {p: getattr(task, p) for p in dataset_params}
        key = hashlib.sha256(json.dumps(resolved, sort_keys=True, default=str).encode()).hexdigest()[:8]
        job_name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{task.version}__f{task.fold}_s{task.seed}")
        infos.append({
            "params": params,
            "job_name": job_name,
            "condor": {**t.get("condor", {})},
            "dataset": key,
            "output": task.output()["meta"].parent.path,
            "complete": task.complete(),
        })
    return infos


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("campaign", help="campaign json file")
    parser.add_argument("--name", help="campaign name (DAG batch name and job directory); default: file name")
    parser.add_argument("--job-dir", default=os.path.expanduser("~/tn_condor"),
                        help="base directory for job files and logs, on AFS; default: %(default)s")
    parser.add_argument("--gb-per-core", type=float, default=3.0, help="memory per core; default: %(default)s")
    parser.add_argument("--no-prepare", action="store_true", help="no prepare jobs (caches already filled)")
    parser.add_argument("--force", action="store_true",
                        help="submit again a campaign that was submitted before (e.g. after failures; done trainings "
                        "are skipped)")
    parser.add_argument("--dry-run", action="store_true", help="write the job files, do not submit")
    args = parser.parse_args()

    missing_env = [v for v in ["TN_CONDA_DIR", "TN_STORE_DIR", "TN_DATA_DIR"] if not os.getenv(v)]
    if missing_env:
        print(f"environment variables {missing_env} are not set, source setup.sh first")
        return 1
    os.environ.setdefault("TN_TRAINING_CACHE_DIR", os.path.join(os.environ["TN_DATA_DIR"], "training_cache"))
    if os.environ["TN_TRAINING_CACHE_DIR"].startswith(("/tmp", os.getenv("_CONDOR_SCRATCH_DIR") or "/nonexistent")):
        print(f"TN_TRAINING_CACHE_DIR {os.environ['TN_TRAINING_CACHE_DIR']} is not shared, the jobs need one on EOS")
        return 1

    with open(args.campaign) as f:
        campaign = json.load(f)
    name = args.name or os.path.splitext(os.path.basename(args.campaign))[0]
    common = campaign.get("common", {})
    condor_common = {**condor_defaults, **campaign.get("condor", {})}
    trainings = []
    for entry in campaign["trainings"]:
        entry = {**common, **entry}
        if not entry.get("version"):
            raise ValueError(f"every training needs a version: {entry}")
        folds = entry.pop("folds", None)
        seeds = entry.pop("seeds", None)
        for fold, seed in itertools.product(folds or [None], seeds or [None]):
            t = dict(entry)
            if fold is not None:
                t["fold"] = fold
            if seed is not None:
                t["seed"] = seed
            trainings.append(t)

    # parse and check all trainings with law
    infos = check_trainings(trainings)
    outputs = [info["output"] for info in infos]
    duplicates = sorted({o for o in outputs if outputs.count(o) > 1})
    if duplicates:
        raise ValueError(f"several trainings of the campaign write the same output: {duplicates}")
    for info in infos:
        info["condor"] = {**condor_common, **info["condor"]}
    todo = [info for info in infos if not info["complete"]]

    print(f"campaign {name}: {len(infos)} training(s), {len(infos) - len(todo)} already done")
    print(f"{'job (version__fold_seed)':<40s} {'dataset':<9s} {'mem':>5s} {'cpus':>4s}")
    for info in infos:
        mem = info["condor"]["memory_gb"]
        cpus = max(1, math.ceil(mem / args.gb_per_core))
        state = "  DONE, skipped" if info["complete"] else ""
        print(f"{info['job_name']:<40s} {info['dataset']:<9s} {mem:>4.0f}G {cpus:>4d}{state}")
    if not todo:
        print("nothing to submit")
        return 0

    # a job directory that was only written by a dry run is reused; one whose DAG was submitted (condor_submit_dag
    # leaves <dag>.condor.sub) keeps the logs of that submission and is only reused with --force
    job_dir = os.path.join(args.job_dir, name)
    submitted_before = os.path.exists(os.path.join(job_dir, f"{name}.dag.condor.sub"))
    if submitted_before and not args.force:
        print(f"campaign {name} was submitted before from {job_dir}: use --force to submit the trainings that are not "
              "done yet (the logs are kept and appended to), or another --name")
        return 1
    if os.path.exists(os.path.join(job_dir, f"{name}.dag")) and not submitted_before:
        print(f"rewriting the job files of an earlier dry run in {job_dir}")
    os.makedirs(os.path.join(job_dir, "logs"), exist_ok=True)
    make_tarball(os.path.join(job_dir, "code.tgz"))
    exports = "\n".join(
        f'export {v}="{os.environ[v]}"' for v in forwarded_env + [v for v in forwarded_env_optional if os.getenv(v)]
    )
    with open(os.path.join(job_dir, "job.sh"), "w") as f:
        f.write(job_sh.replace("__EXPORTS__", exports))
    os.chmod(os.path.join(job_dir, "job.sh"), 0o755)

    # submit files, memory and cpus are set per job via DAG variables
    gpu = any(info["condor"]["gpu"] for info in todo)
    max_runtime = int(max(info["condor"]["max_runtime_h"] for info in todo) * 3600)

    def submit_file(sub_name: str, with_gpu: bool) -> str:
        lines = [
            "executable     = job.sh",
            "arguments      = $(job_args)",
            "output         = logs/$(job_name).out",
            "error          = logs/$(job_name).err",
            "log            = logs/$(job_name).log",
            'MY.WantOS      = "el9"',
            "request_cpus   = $(cpus)",
            "request_memory = $(memory_mb)",
            'environment    = "REQUEST_CPUS=$(cpus)"',
            f"+MaxRuntime    = {max_runtime}",
            "transfer_input_files = code.tgz",
            "should_transfer_files = YES",
            "when_to_transfer_output = ON_EXIT",
        ]
        if with_gpu:
            lines.append("request_gpus   = 1")
        lines.append("queue")
        with open(os.path.join(job_dir, sub_name), "w") as f:
            f.write("\n".join(lines) + "\n")
        return sub_name

    prep_sub = submit_file("prepare.sub", False)
    train_sub = submit_file("train.sub", gpu)

    def node(job: str, sub: str, mode: str, params: dict, memory_gb: float) -> list[str]:
        cpus = max(1, math.ceil(memory_gb / args.gb_per_core))
        job_args = " ".join(map(shlex.quote, [mode] + law_args(params))).replace('"', '\\"')
        return [
            f"JOB {job} {sub}",
            f'VARS {job} job_name="{job}" job_args="{job_args}" cpus="{cpus}" '
            f'memory_mb="{int(math.ceil(memory_gb * 1024))}"',
            f"RETRY {job} 1",
        ]

    dag = []
    groups: dict[str, list[dict]] = {}
    for info in todo:
        groups.setdefault(info["dataset"], []).append(info)
    for key, group in groups.items():
        if not args.no_prepare:
            prep_params = {**group[0]["params"], "version": f"prep_{key}"}
            dag += node(f"prep_{key}", prep_sub, "prepare", prep_params, max(i["condor"]["memory_gb"] for i in group))
        for info in group:
            dag += node(info["job_name"], train_sub, "train", info["params"], info["condor"]["memory_gb"])
            if not args.no_prepare:
                dag.append(f"PARENT prep_{key} CHILD {info['job_name']}")
    dag_name = f"{name}.dag"
    with open(os.path.join(job_dir, dag_name), "w") as f:
        f.write("\n".join(dag) + "\n")

    print(f"{len(todo)} training(s) in {len(groups)} dataset group(s), {0 if args.no_prepare else len(groups)} "
          "prepare job(s)")
    print(f"job directory: {job_dir} (logs in logs/<job>.out|err|log)")
    print(f"outputs: {os.environ['TN_STORE_DIR']}/Training/<version>/, cache: {os.environ['TN_TRAINING_CACHE_DIR']}")
    if args.dry_run:
        print("dry run: to submit, run the same command without --dry-run")
        return 0
    # -f: overwrite the files of the earlier submission and run the new DAG instead of a rescue DAG of the old one
    subprocess.run(
        ["condor_submit_dag", "-batch-name", name] + (["-f"] if submitted_before else []) + [dag_name],
        cwd=job_dir, check=True,
    )
    print(f"submitted, follow with: condor_q -dag -nobatch   (or tail {job_dir}/{dag_name}.dagman.out)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
