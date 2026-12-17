#!/usr/bin/env python3
# coding: utf-8

"""
Helper for the HTCondor jobs of scripts/condor/submit.py; takes the same arguments as `law run Training`:

    python scripts/condor/job_helper.py prepare <law args>   build the caches of the training without training, by
                                                            calling train(cache_only=True) with exactly the keyword
                                                            arguments of the task, so the cache files match
    python scripts/condor/job_helper.py check <law args>     exit code 0 if the training output exists, 1 otherwise
"""

from __future__ import annotations

import sys


def get_task(law_args: list[str]):
    import luigi.cmdline_parser
    import tautaunn.tasks.training  # noqa: F401, registers the Training task

    # parse the command line exactly like "law run Training ..."
    with luigi.cmdline_parser.CmdlineParser.global_instance(["Training"] + law_args) as cp:
        return cp.get_task_obj()


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("prepare", "check"):
        print(__doc__)
        return 2
    mode, law_args = sys.argv[1], sys.argv[2:]
    task = get_task(law_args)

    if mode == "check":
        complete = task.complete()
        print(f"training output {'exists' if complete else 'is missing'}: {task.output()['meta'].path}")
        return 0 if complete else 1

    from tautaunn.train_combined import train
    kwargs = task.get_train_kwargs()
    kwargs["cache_only"] = True
    train(**kwargs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
