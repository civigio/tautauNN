# coding: utf-8

"""
Copies merged skims (MergeCategorization) and merged precounters (MergePreCounter) of one era into a personal area.

Many of the original merged skims contain only a few events per basket, which makes reading them up to ~100x slower
(and the files larger) than necessary. Such files are rewritten with re-optimized baskets, and the rewritten file is
compared with the original value by value (every leaf of every event) before it is moved to its destination. Files that
are already well clustered (see --min-entries-per-basket) and empty files are copied as they are. All transfers are
verified with adler32 checksums.

Only nominal files (data_<N>.root) are copied, systematic variations (data_CMS_*.root) are skipped.
Existing destination files are skipped, so the script can be re-run to resume or to add samples/categories.

With --src-server / --dst-server, files are listed and transferred via xrootd instead of the eos mount, which is more
robust (the mount of a node can show an outdated state of directories that were changed via xrootd).

Requires ROOT and uproot, e.g. via
    source /cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc13-opt/setup.sh

Example (from the original location, which is the default --src):
    python3 compact_skims.py --era run3_2024_fullYear --prod Prod_26_04 --categories res1b res2b \
        --dst /eos/user/g/gcividin/HHbbtautau_compact --skip-precounters --dry-run
"""

from __future__ import annotations

import os
import re
import sys
import glob
import time
import shutil
import fnmatch
import argparse
import tempfile
import subprocess


SRC_BASE = "/eos/cms/store/group/phys_higgs/HHbbtautau"


def human_size(n: float) -> str:
    for unit in ["B", "kB", "MB", "GB", "TB"]:
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f}{unit}"
        n /= 1024.0


class MountStorage(object):
    """
    Access to files via the (eos) file system mount.
    """

    def listdir(self, path: str) -> list[str]:
        return os.listdir(path) if os.path.isdir(path) else []

    def size(self, path: str) -> int:
        return os.path.getsize(path)

    def exists(self, path: str) -> bool:
        return os.path.exists(path)

    def get(self, path: str, local: str) -> None:
        shutil.copy(path, local)
        if os.path.getsize(local) != self.size(path) or adler32(local) != adler32(path):
            raise Exception(f"checksum mismatch of local copy of {path}")

    def put(self, local: str, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        shutil.copy(local, path + ".part")
        if adler32(path + ".part") != adler32(local):
            raise Exception(f"checksum mismatch after copying to {path}.part")
        os.rename(path + ".part", path)


class XRootDStorage(object):
    """
    Access to files via xrootd (xrdfs / xrdcp), independent of the (possibly stale) state of the eos mount of a node.
    Transfers are verified with adler32 checksums by xrdcp.
    """

    def __init__(self, server: str) -> None:
        self.server = server

    def _run(self, *cmd: str, check: bool = True) -> subprocess.CompletedProcess:
        ret = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if check and ret.returncode != 0:
            raise Exception(f"command failed ({ret.returncode}): {' '.join(cmd)}\n{ret.stderr.strip()}")
        return ret

    def url(self, path: str) -> str:
        return f"root://{self.server}/{path}"

    def listdir(self, path: str) -> list[str]:
        ret = self._run("xrdfs", self.server, "ls", path, check=False)
        if ret.returncode != 0:
            return []
        return [os.path.basename(line.strip().rstrip("/")) for line in ret.stdout.splitlines() if line.strip()]

    def size(self, path: str) -> int:
        out = self._run("xrdfs", self.server, "stat", path).stdout
        return int(re.search(r"^Size:\s+(\d+)", out, re.M).group(1))

    def exists(self, path: str) -> bool:
        return self._run("xrdfs", self.server, "stat", path, check=False).returncode == 0

    def get(self, path: str, local: str) -> None:
        self._run("xrdcp", "-s", "-f", "--cksum", "adler32:source", self.url(path), local)

    def put(self, local: str, path: str) -> None:
        part = path + ".part"
        if self.exists(part):
            self._run("xrdfs", self.server, "rm", part)
        self._run("xrdcp", "-s", "-p", "--cksum", "adler32:source", local, self.url(part))
        self._run("xrdfs", self.server, "mv", part, path)


def nominal_files(storage, directory: str) -> list[str]:
    files = [f for f in storage.listdir(directory) if re.match(r"^data_\d+\.root$", f)]
    return [os.path.join(directory, f) for f in sorted(files, key=lambda f: int(f[5:-5]))]


def entries_per_basket(path: str, tree_name: str = "Events") -> float:
    """
    Returns the average number of entries per basket of the first branch, a measure for how well a tree is clustered.
    """
    import ROOT

    f = ROOT.TFile.Open(path)
    t = f.Get(tree_name)
    if not t or t.GetEntries() == 0 or t.GetListOfBranches().GetEntries() == 0:
        # empty tree (e.g. no events in a category), nothing to re-cluster
        f.Close()
        return float("inf")
    b = t.GetListOfBranches().At(0)
    n_baskets = max(b.GetWriteBasket(), 1)
    ret = t.GetEntries() / n_baskets
    f.Close()
    return ret


def adler32(path: str, chunk_size: int = 64 * 1024**2) -> int:
    import zlib

    value = 1
    with open(path, "rb") as f:
        while (chunk := f.read(chunk_size)):
            value = zlib.adler32(chunk, value)
    return value


def rewrite_tree(src: str, dst: str, tree_name: str = "Events") -> None:
    import ROOT

    fin = ROOT.TFile.Open(src)
    if not fin or fin.IsZombie():
        raise IOError(f"cannot open {src}")
    keys = [k.GetName() for k in fin.GetListOfKeys()]
    if keys != [tree_name]:
        raise Exception(f"unexpected content in {src}: {keys} (expected only '{tree_name}')")
    tin = fin.Get(tree_name)

    fout = ROOT.TFile(dst, "RECREATE")
    fout.SetCompressionSettings(fin.GetCompressionSettings())
    tout = tin.CloneTree(-1, "")
    tout.OptimizeBaskets()
    tout.Write()
    fout.Close()
    fin.Close()


_COMPARE_CPP = r"""
#include <string>
#include <vector>
#include <cmath>
#include "TFile.h"
#include "TTree.h"
#include "TLeaf.h"

// compares every value of every leaf in every entry of two trees;
// returns the number of differing values, or a negative code for structural differences
long long tn_compare_trees(const char* f1, const char* f2, const char* name) {
    TFile a(f1), b(f2);
    TTree* ta = (TTree*)a.Get(name);
    TTree* tb = (TTree*)b.Get(name);
    if (!ta || !tb) return -1;
    if (ta->GetEntries() != tb->GetEntries()) return -2;
    TObjArray* la = ta->GetListOfLeaves();
    TObjArray* lb = tb->GetListOfLeaves();
    int n = la->GetEntries();
    if (n != lb->GetEntries()) return -3;
    std::vector<TLeaf*> va, vb;
    for (int i = 0; i < n; i++) {
        TLeaf* x = (TLeaf*)la->At(i);
        TLeaf* y = (TLeaf*)lb->At(i);
        if (std::string(x->GetName()) != y->GetName() || std::string(x->GetTypeName()) != y->GetTypeName()) return -4;
        va.push_back(x);
        vb.push_back(y);
    }
    long long n_diff = 0;
    for (Long64_t e = 0; e < ta->GetEntries(); e++) {
        ta->GetEntry(e);
        tb->GetEntry(e);
        for (int i = 0; i < n; i++) {
            int len = va[i]->GetLen();
            if (len != vb[i]->GetLen()) { n_diff++; continue; }
            for (int j = 0; j < len; j++) {
                double p = va[i]->GetValue(j), q = vb[i]->GetValue(j);
                if (p != q && !(std::isnan(p) && std::isnan(q))) n_diff++;
            }
        }
    }
    return n_diff;
}
"""


def verify(src: str, dst: str, tree_name: str = "Events") -> None:
    """
    Full comparison: same entries, same leaves (names and types), and identical values for every leaf in every entry.
    """
    import ROOT

    if not hasattr(ROOT, "tn_compare_trees"):
        ROOT.gInterpreter.Declare(_COMPARE_CPP)
    ret = ROOT.tn_compare_trees(src, dst, tree_name)
    if ret != 0:
        reason = {-1: "tree missing", -2: "entry mismatch", -3: "leaf count mismatch", -4: "leaf name/type mismatch"}
        raise Exception(f"verification failed for {dst}: {reason.get(ret, f'{ret} differing values')}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--era", default="run3_2024_fullYear")
    parser.add_argument("--prod", default="Prod_26_04")
    parser.add_argument("--precounter-version", default="CentralNANOv15_v1")
    parser.add_argument("--categories", nargs="+", default=["res1b", "res2b"])
    parser.add_argument("--samples", nargs="+", default=["*"], help="sample name patterns; default: all")
    parser.add_argument("--exclude", nargs="*", default=[], help="sample name patterns to exclude")
    parser.add_argument("--dst", required=True, help="destination base directory")
    parser.add_argument("--src", default=SRC_BASE)
    parser.add_argument("--tmp", default=None, help="local tmp directory for rewriting; default: system tmp")
    parser.add_argument("--dry-run", action="store_true", help="only list what would be copied and the sizes")
    parser.add_argument("--skip-precounters", action="store_true", help="do not copy precounters")
    parser.add_argument(
        "--src-server", default=None,
        help="access the source via this xrootd server (e.g. eosuser.cern.ch) instead of the file system mount",
    )
    parser.add_argument(
        "--dst-server", default=None,
        help="access the destination via this xrootd server (e.g. eosuser.cern.ch) instead of the file system mount",
    )
    parser.add_argument(
        "--min-entries-per-basket", type=float, default=1000.0,
        help="files with at least this many entries per basket are already well clustered and copied byte by byte "
        "(verified with an adler32 checksum) instead of being rewritten; default: 1000",
    )
    args = parser.parse_args()

    src_skims = os.path.join(args.src, "MergeCategorization", args.era)
    src_pc = os.path.join(args.src, "MergePreCounter", args.era)
    dst_skims = os.path.join(args.dst, "MergeCategorization", args.era)
    dst_pc = os.path.join(args.dst, "MergePreCounter", args.era)

    src_storage = XRootDStorage(args.src_server) if args.src_server else MountStorage()
    dst_storage = XRootDStorage(args.dst_server) if args.dst_server else MountStorage()

    samples = sorted(
        s for s in src_storage.listdir(src_skims)
        if any(fnmatch.fnmatch(s, p) for p in args.samples) and not any(fnmatch.fnmatch(s, p) for p in args.exclude)
    )
    print(f"{len(samples)} sample(s) selected in {src_skims}")

    # collect jobs
    jobs, missing, total = [], [], 0
    for sample in samples:
        for cat in args.categories:
            d = os.path.join(src_skims, sample, f"cat_{cat}", args.prod)
            files = nominal_files(src_storage, d)
            if not files:
                missing.append(f"{sample}/cat_{cat}/{args.prod}")
            for f in files:
                size = src_storage.size(f)
                total += size
                jobs.append((sample, f, os.path.join(dst_skims, os.path.relpath(f, src_skims)), size))
        pc = os.path.join(src_pc, sample, args.precounter_version)
        if not args.skip_precounters and not os.path.isfile(os.path.join(pc, "stats.json")):
            missing.append(f"precounter {sample}/{args.precounter_version}/stats.json")

    print(f"{len(jobs)} skim file(s), {human_size(total)} in total (before compaction)")
    for m in missing:
        print(f"  missing: {m}")
    if args.dry_run:
        for sample, f, _, size in jobs:
            print(f"  {human_size(size):>9s}  {os.path.relpath(f, src_skims)}")
        return 0

    # precounters first (small)
    for sample in ([] if args.skip_precounters else samples):
        src = os.path.join(src_pc, sample, args.precounter_version)
        if not os.path.isdir(src):
            continue
        dst = os.path.join(dst_pc, sample, args.precounter_version)
        os.makedirs(dst, exist_ok=True)
        for f in glob.glob(os.path.join(src, "stats*.json")):
            if not os.path.exists(os.path.join(dst, os.path.basename(f))):
                shutil.copy2(f, dst)
    print("precounters copied")

    # skims
    tmp_dir = tempfile.mkdtemp(prefix="compact_skims_", dir=args.tmp)
    try:
        for i, (sample, src, dst, size) in enumerate(jobs, 1):
            prefix = f"[{i}/{len(jobs)}] {os.path.relpath(src, src_skims)}"
            if dst_storage.exists(dst):
                print(f"{prefix}: exists, skipped", flush=True)
                continue
            t0 = time.time()
            # work on a local copy (checksum verified), since many small reads through the eos mount are very slow
            local_in = os.path.join(tmp_dir, "in.root")
            tmp = os.path.join(tmp_dir, "out.root")
            src_storage.get(src, local_in)
            if os.path.getsize(local_in) != size:
                raise Exception(f"incomplete local copy of {src}")
            epb = entries_per_basket(local_in)
            if epb >= args.min_entries_per_basket:
                # already well clustered, copy as is
                os.rename(local_in, tmp)
                mode = "copied as is (empty tree)" if epb == float("inf") else f"copied as is ({epb:.0f} entries/basket)"
            else:
                rewrite_tree(local_in, tmp)
                verify(local_in, tmp)
                os.remove(local_in)
                mode = f"rewritten ({epb:.1f} entries/basket before), values verified"
            dst_storage.put(tmp, dst)
            new_size = os.path.getsize(tmp)
            os.remove(tmp)
            print(f"{prefix}: {human_size(size)} -> {human_size(new_size)} in {time.time() - t0:.0f}s, {mode}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
