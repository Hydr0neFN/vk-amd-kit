#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize the output of harness/ab.sh.

Reads OUT/tg-<build>-r<round>.json (llama-bench -o json), builds "base" and
"test". Drops round 1 (warm-up). Prints the mean t/s per build, the delta in
percent, the delta of each round, and the sample sd of those per-round deltas.

usage: summarize.py OUT
       summarize.py --selftest
"""
import json
import os
import re
import statistics
import sys
import tempfile

NAME = re.compile(r"^tg-(base|test)-r(\d+)\.json$")


def load(out):
    """Return {build: {round: avg_ts}} with round 1 dropped."""
    runs = {"base": {}, "test": {}}
    for fn in sorted(os.listdir(out)):
        m = NAME.match(fn)
        if not m:
            continue
        with open(os.path.join(out, fn)) as f:
            data = json.load(f)
        rnd = int(m.group(2))
        if rnd > 1:
            runs[m.group(1)][rnd] = float(data[0]["avg_ts"])
    return runs


def summarize(out):
    runs = load(out)
    rounds = sorted(set(runs["base"]) & set(runs["test"]))
    if not rounds:
        raise SystemExit("no complete rounds (need rounds >= 2 for both builds)")
    base = [runs["base"][r] for r in rounds]
    test = [runs["test"][r] for r in rounds]
    deltas = [(t / b - 1) * 100 for b, t in zip(base, test)]
    mb, mt = statistics.mean(base), statistics.mean(test)
    sd = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
    return {
        "rounds": rounds,
        "base": mb,
        "test": mt,
        "delta": (mt / mb - 1) * 100,
        "deltas": deltas,
        "sd": sd,
    }


def report(s):
    print("rounds used: %s (round 1 dropped)" % ",".join(map(str, s["rounds"])))
    print("base mean: %.2f t/s" % s["base"])
    print("test mean: %.2f t/s" % s["test"])
    print("delta: %+.2f %%" % s["delta"])
    print("per-round delta %%: %s" % " ".join("%+.2f" % d for d in s["deltas"]))
    print("faster rounds: %d of %d" % (sum(d > 0 for d in s["deltas"]), len(s["deltas"])))
    print("sd of per-round delta: %.2f %%" % s["sd"])


def selftest():
    close = lambda a, b: abs(a - b) < 1e-9
    with tempfile.TemporaryDirectory() as out:
        # Round 1 is a cold outlier and must be ignored.
        base = {1: 50.0, 2: 100.0, 3: 100.0, 4: 100.0}
        test = {1: 10.0, 2: 101.0, 3: 102.0, 4: 100.0}
        for name, vals in (("base", base), ("test", test)):
            for r, v in vals.items():
                with open(os.path.join(out, "tg-%s-r%d.json" % (name, r)), "w") as f:
                    json.dump([{"avg_ts": v}], f)
        s = summarize(out)
    assert s["rounds"] == [2, 3, 4], s["rounds"]
    assert close(s["base"], 100.0), s["base"]
    assert close(s["test"], 101.0), s["test"]
    assert close(s["delta"], 1.0), s["delta"]
    assert all(close(a, b) for a, b in zip(s["deltas"], [1.0, 2.0, 0.0])), s["deltas"]
    assert close(s["sd"], 1.0), s["sd"]
    print("selftest ok")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
    elif len(sys.argv) == 2:
        report(summarize(sys.argv[1]))
    else:
        sys.exit(__doc__)
