#!/usr/bin/env python3
"""Vibration trend classification.

Reads every ``*.in`` JSON file in MAKEFUN_INPUT_DIR (default /input) holding
``timestamps`` and ``values`` arrays, classifies the vibration series and
writes ``{"label": ..., "onset_time": ...}`` to the matching ``*.out`` file in
MAKEFUN_OUTPUT_DIR (default /output).
"""

import json
import math
import os
import statistics


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _median(xs):
    return statistics.median(xs) if xs else float("nan")


def _qtile(xs, q):
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * (len(s) - 1)))]


def _active_indices(t, v):
    """Indices of active readings: drop sustained low/floor stretches.

    A reading is 'low' when it is at most 15% of the typical high level.
    Short low runs (isolated dips, glitches) stay active.
    """
    n = len(t)
    if n == 0:
        return []
    m = _median(v)
    upper = [x for x in v if x > m]
    ref = _median(upper) if upper else m
    cut = 0.15 * ref
    low = [v[i] <= cut for i in range(n)]
    act = []
    i = 0
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]:
                j += 1
            if (j - i) >= 3 or (t[j - 1] - t[i]) >= 3.0:
                i = j
                continue
            act.extend(range(i, j))
            i = j
        else:
            act.append(i)
            i += 1
    return act


def _profile(ta, y, k, q=0.8):
    """Local high-level profile: q-quantile of the k nearest-in-time readings.

    Neighbours are capped by a max time distance so readings across long gaps
    do not contaminate each other. Robust to recurring low 'off' readings.
    """
    m = len(ta)
    p = [0.0] * m
    if m == 0:
        return p
    gaps = sorted(ta[i + 1] - ta[i] for i in range(m - 1))
    mg = gaps[len(gaps) // 2] if gaps else 1.0
    maxd = max(3.0, 8.0 * mg)
    for i in range(m):
        l = r = i
        cnt = 1
        vals = [y[i]]
        while cnt < k:
            dl = ta[i] - ta[l - 1] if l > 0 else 1e18
            dr = ta[r + 1] - ta[i] if r < m - 1 else 1e18
            if min(dl, dr) > maxd:
                break
            if dl <= dr:
                l -= 1
                vals.append(y[l])
            else:
                r += 1
                vals.append(y[r])
            cnt += 1
        p[i] = _qtile(vals, q)
    return p


class _Fenwick:
    """Fenwick tree of counts over discretised profile values."""

    def __init__(self, n):
        self.n = n
        self.t = [0] * (n + 1)

    def add(self, i, d):
        i += 1
        n = self.n
        t = self.t
        while i <= n:
            t[i] += d
            i += i & -i

    def find(self, k):
        """Smallest index whose prefix count is >= k (1-based k)."""
        i = 0
        bit = 1
        n = self.n
        while bit * 2 <= n:
            bit *= 2
        t = self.t
        while bit:
            j = i + bit
            if j <= n and t[j] < k:
                i = j
                k -= t[j]
            bit //= 2
        return i


def _baseline(ta, p, W):
    """B[i] = median of p[j] over the trailing time window [ta[i]-W, ta[i]).

    Sliding median via a Fenwick tree over ~4096 bins: O(m log NB).
    """
    m = len(ta)
    B = [0.0] * m
    if m == 0:
        return B
    lo = min(p) - 1e-6
    hi = max(p) + 1e-6
    if hi - lo < 1e-9:
        hi = lo + 1e-9
    NB = 4096
    bw = (hi - lo) / NB

    def bini(x):
        return min(NB - 1, int((x - lo) / bw))

    fw = _Fenwick(NB)
    total = 0
    L = 0
    ptr = 0
    for i in range(m):
        while ptr < i:
            fw.add(bini(p[ptr]), 1)
            total += 1
            ptr += 1
        while L < i and ta[L] < ta[i] - W:
            fw.add(bini(p[L]), -1)
            total -= 1
            L += 1
        if total == 0:
            B[i] = p[i]
        else:
            B[i] = lo + (fw.find((total + 1) // 2) + 0.5) * bw
    return B


def _find_onset(ta, p, B, B0, m, start):
    """First sustained crossing of min(local baseline, early baseline) + margin.

    The early-baseline cap keeps a departure that began at the series start
    detectable (it then fails confirmation -> insufficient_data).
    """
    i = start
    while i < m:
        base = B[i] if B[i] < B0 else B0
        thr = base + 0.20
        if p[i] > thr:
            j = i + 1
            cnt = 1
            while j < m and j - i < 10:
                bj = B[j] if B[j] < B0 else B0
                if p[j] <= bj + 0.05:
                    break
                if p[j] > bj + 0.20:
                    cnt += 1
                j += 1
            if cnt >= 5:
                return (ta[max(0, i - 1)] + ta[i]) / 2.0, i
            i = j
        else:
            i += 1
    return None, None


# ---------------------------------------------------------------------------
# core classification on the active series
# ---------------------------------------------------------------------------

def _analyze(ta, va):
    """Return dict(label, onset, conf, peak) or None when nothing departs."""
    m = len(ta)
    y = [math.log(x) if x > 0 else -30.0 for x in va]
    k = max(5, min(9, m // 10))
    p = _profile(ta, y, k)
    W = 0.3 * (ta[-1] - ta[0])
    B = _baseline(ta, p, W)

    M_EXC = 0.13
    exc = [p[i] - B[i] for i in range(m)]
    regions = []
    i = 0
    while i < m:
        if exc[i] > M_EXC:
            j = i
            peak = exc[i]
            pk = i
            while j < m and exc[j] > M_EXC * 0.5:
                if exc[j] > peak:
                    peak = exc[j]
                    pk = j
                j += 1
            regions.append((i, j - 1, peak, pk))
            i = j
        else:
            i += 1

    infos = []
    for a, b, peak, pk in regions:
        pre = _median(p[max(0, a - 14):a]) if a > 0 else B[a]
        seg = sorted(p[a:b + 1])
        pklev = seg[int(0.66 * (len(seg) - 1))]
        post = p[b + 1:b + 13]
        postmed = _median(post) if len(post) >= 3 else None
        if postmed is None:
            kind = "pers"
        elif postmed < pklev - 0.22:
            kind = "temp"
        elif postmed > pre + 0.15:
            kind = "pers"
        else:
            kind = "temp"
        infos.append({
            "a": a, "b": b, "ta0": ta[a], "ta1": ta[b], "pre": pre,
            "post": postmed, "pklev": pklev, "peak": peak,
            "n": b - a + 1, "dur": ta[b] - ta[a], "kind": kind,
        })

    # a brief/lone excursion is a sensor glitch or restart transient, not a change
    infos = [r for r in infos
             if not (r["kind"] == "temp" and (r["n"] < 4 or r["dur"] < 2.0 or r["peak"] < 0.3))]

    if not infos:
        return None

    dom = max(infos, key=lambda r: r["peak"])
    pers = [r for r in infos if r["kind"] == "pers"]
    if pers and dom["kind"] == "temp" and max(r["peak"] for r in pers) >= 0.6 * dom["peak"]:
        dom = max(pers, key=lambda r: r["peak"])

    if dom["kind"] == "temp":
        # spike onset: walk back from the excursion while the profile stays
        # above the level just before it
        a = dom["a"]
        pre_r = _median(p[max(0, a - 14):a]) if a > 0 else B[a]
        thr_r = pre_r + 0.15
        oi = a
        while oi > 0 and p[oi - 1] > thr_r:
            oi -= 1
        onset = (ta[max(0, oi - 1)] + ta[min(m - 1, oi)]) / 2.0
    else:
        B0 = _qtile(p[:max(8, m // 5)], 0.9)
        start = max(0, dom["a"] - 15)
        onset, oi = _find_onset(ta, p, B, B0, m, start)
        if onset is None:
            oi = dom["a"]
            onset = (ta[max(0, oi - 1)] + ta[min(m - 1, oi)]) / 2.0

    postn = m - oi if oi is not None else m
    prespan = ta[oi] - ta[0] if oi else 0.0
    postspan = ta[-1] - ta[oi] if oi is not None else ta[-1] - ta[0]
    conf = postn >= 7 and postspan >= 14 and (oi or 0) + 1 >= 6 and prespan >= 10

    if dom["kind"] == "pers":
        post = p[oi:] if oi is not None else p
        n2 = len(post)
        late = _median(post[-max(3, n2 // 5):])
        mid = _median(post[n2 // 4:3 * n2 // 4]) if n2 > 8 else _median(post)
        label = "sustained_rise" if late - mid > 0.08 else "step_stable"
    else:
        label = "spike_recovery"

    return {"label": label, "onset": onset, "conf": conf, "peak": dom["peak"]}


# ---------------------------------------------------------------------------
# insufficient-data rule C: clear upward departure only at the very end
# ---------------------------------------------------------------------------

def _rule_c(ta, va):
    m = len(ta)
    y = [math.log(x) if x > 0 else -30.0 for x in va]
    base = _median(y[:max(3, m // 2)])
    thr = base + 0.22
    j = m - 1
    cnt = 0
    first = None
    while j >= 0 and y[j] > thr:
        cnt += 1
        first = j
        j -= 1
    if first is None or j < 0:
        return False
    if 2 <= cnt <= 5:
        mid = (ta[j] + ta[first]) / 2.0
        return (ta[-1] - mid) < 7.0
    # 6+ elevated tail readings cannot be confirmed -> ambiguous
    if cnt >= 6:
        return True
    return False


# ---------------------------------------------------------------------------
# public entry
# ---------------------------------------------------------------------------

def classify(timestamps, values):
    n = len(timestamps)
    if n < 2:
        return "insufficient_data", None
    act = _active_indices(timestamps, values)
    m = len(act)
    if m < 15:
        return "insufficient_data", None
    ta = [timestamps[i] for i in act]
    va = [values[i] for i in act]
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    res = _analyze(ta, va)
    if res is not None:
        if res["conf"]:
            onset = res["onset"]
            onset = min(max(onset, timestamps[0]), timestamps[-1])
            return res["label"], onset
        # a real departure that cannot be confirmed -> ambiguous
        return "insufficient_data", None
    if _rule_c(ta, va):
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        path = os.path.join(in_dir, name)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            t = data["timestamps"]
            v = data["values"]
        except Exception:
            continue
        label, onset = classify(t, v)
        out = {"label": label, "onset_time": onset}
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(out, separators=(",", ":")) + "\n")
        except OSError:
            pass


if __name__ == "__main__":
    main()
