"""Journey friction: find the group of shoppers and the step that lose the most orders, and size the test that would prove a fix."""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pandas as pd

from agent.intake import Clean, Column, DataError, listed, tidy

NAME = "Checkout Problem Finder"
EACH = 160                         # the sample holds 1 in 160 of about 680,000 visits a day
STEPS = ("view", "cart", "checkout", "payment", "order")
COLUMNS = (
    Column("session_id", what="A number or code for each visit", other=("session", "visit_id", "visit")),
    Column("furthest_step", "choice", "The last step the visit reached", options=STEPS, other=("step", "last_step", "event_name"),
           words={"page view": "view", "product view": "view", "view_item": "view", "add to cart": "cart", "basket": "cart", "begin_checkout": "checkout",
                  "add_payment_info": "payment", "purchase": "order", "ordered": "order", "bought": "order"}),
    Column("date", "date", "Day of the visit. Without it, the app asks how many weeks the file covers", needed=False, other=("day", "visit_date", "event_date")),
    Column("order_value", "number", "Value of the order, for visits that ended in one", needed=False, empty=True, other=("revenue", "order_total", "value")),
)
EXTRA = "Any other column with 2 to 12 different values, such as device or channel, is used to form groups of shoppers."
AT_LEAST, MOST_GROUPS, MOST_VALUES = 5_000, 6, 12
ORDER_VALUE = 100.0                                               # used only when neither the file nor a person gives one
# how the sample data is made
DIMENSIONS = {"device": ("phone", "computer"), "came_from": ("email", "search", "social"), "gets_it_by": ("delivery", "store pickup")}
SHARE = {"device": (0.7, 0.3), "came_from": (0.25, 0.45, 0.3), "gets_it_by": (0.7, 0.3)}
PASS = (0.08, 0.55, 0.74, 0.80)
DAYS = 28


def planted(seed: int) -> list[tuple[dict, int]]:
    """Two problem steps, different for each seed."""
    rng = np.random.default_rng(seed + 10_000)
    out = []
    for step in rng.choice(3, 2, replace=False):
        a, b = sorted(rng.choice(len(DIMENSIONS), 2, replace=False))
        names = list(DIMENSIONS)
        out.append(({names[i]: str(rng.choice(DIMENSIONS[names[i]])) for i in (a, b)}, int(step) + 1))
    return out


def generate(seed: int = 17, n: int = 120_000, friction: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({"session_id": np.arange(n), **{d: rng.choice(v, n, p=SHARE[d]) for d, v in DIMENSIONS.items()}})
    reached = np.zeros(n, dtype=int)
    alive = np.ones(n, dtype=bool)
    for step, rate in enumerate(PASS):
        p = np.full(n, rate)
        for segment, at in planted(seed) if friction else []:
            if at == step:
                mask = np.logical_and.reduce([(f[d] == v).to_numpy() for d, v in segment.items()])
                p[mask] *= 0.75
        alive &= rng.random(n) < p
        reached[alive] = step + 1
    f["furthest_step"] = [STEPS[i] for i in reached]
    f["date"] = pd.Timestamp("2026-03-02", tz="UTC") + pd.to_timedelta(rng.integers(0, DAYS, n), unit="D")
    f["order_value"] = np.where(reached == 4, rng.gamma(4, ORDER_VALUE / 4, n).round(2), np.nan)
    return f


def clean(frame: pd.DataFrame) -> Clean:
    """One row for each visit, with readable values. A visit listed several times counts once, with its furthest step."""
    done = tidy(frame, COLUMNS, at_least=AT_LEAST, extras=True)
    f, remarks = done.frame, done.remarks
    again = f["session_id"].duplicated(keep=False).to_numpy()
    if again.any():
        before = len(f)
        f = (f.assign(_at=f["furthest_step"].map({s: i for i, s in enumerate(STEPS)})).sort_values("_at", kind="stable")
             .drop_duplicates("session_id", keep="last").sort_index().drop(columns="_at").reset_index(drop=True))
        remarks.append(f"{before - len(f):,} rows belonged to a visit that was already in the file. Each visit counts once, with its furthest step.")
        if len(f) < AT_LEAST:
            raise DataError(f"At least {AT_LEAST:,} different visits are needed; this has {len(f):,}.")
    used, skipped = {}, []
    for c in [c for c in f.columns if c not in {x.name for x in COLUMNS}]:
        text = f[c].astype("string").fillna("").str.strip().replace("", "unknown")
        if 2 <= text.nunique() <= MOST_VALUES and len(used) < MOST_GROUPS:
            used[c] = text
        else:
            skipped.append(c)
    if not used:
        raise DataError("There is no column to form groups with. Add one with 2 to 12 different values, such as device or channel.")
    if skipped:
        remarks.append(f"Not used to form groups: {listed(skipped)}. A group column needs 2 to {MOST_VALUES} different values, and at most {MOST_GROUPS} are used.")
    return Clean(pd.concat([f[[x.name for x in COLUMNS if x.name in f]], pd.DataFrame(used)], axis=1), remarks)


def groups(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in {x.name for x in COLUMNS}]


def _sample_size(base: float, target: float) -> int:
    """Per group, 5% two-sided significance and 80% power."""
    pooled = (base + target) / 2
    top = 1.96 * math.sqrt(2 * pooled * (1 - pooled)) + 0.8416 * math.sqrt(base * (1 - base) + target * (1 - target))
    return math.ceil((top / (target - base)) ** 2)


class _Counts:
    """Visits and passes for every single group and every pair of groups, counted in one pass."""

    def __init__(self, f: pd.DataFrame, dims: list[str]):
        codes = {d: pd.factorize(f[d], sort=True) for d in dims}
        self.parts = []
        for size in (1, 2):
            for names in combinations(dims, size):
                code, labels = np.zeros(len(f), dtype=int), [{}]
                for d in names:
                    index, values = codes[d]
                    code = code * len(values) + index
                    labels = [{**label, d: str(v)} for label in labels for v in values]
                self.parts.append((code, labels))
        self.total = sum(len(labels) for _, labels in self.parts)

    def at(self, pool: np.ndarray, passed: np.ndarray):
        """(names, code, visits, passes) for each way of grouping, among the visits in `pool`."""
        for code, labels in self.parts:
            yield labels, code, np.bincount(code[pool], minlength=len(labels)), np.bincount(code[pool & passed], minlength=len(labels))


def _z(n1, k1, n0, k0):
    """How many standard errors the group lies behind everyone else."""
    with np.errstate(divide="ignore", invalid="ignore"):
        p1, p0, pooled = k1 / n1, k0 / n0, (k1 + k0) / (n1 + n0)
        return p1, p0, (p0 - p1) / np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))


def period(f: pd.DataFrame, weeks: float | None) -> tuple[float, str]:
    """How many weeks the file covers, and how we know."""
    if "date" in f:
        return ((f["date"].max() - f["date"].min()).days + 1) / 7, "dates"
    if weeks is None:
        return 4.0, "nobody"
    if not weeks > 0:
        raise DataError("The data must cover more than 0 weeks.")
    return float(weeks), "typed"


def worth(f: pd.DataFrame, typed: float | None) -> tuple[float, str]:
    """The value of one order, and how we know."""
    if typed is not None:
        return float(typed), "typed"
    if "order_value" in f:
        paid = pd.to_numeric(f.loc[f["furthest_step"] == "order", "order_value"], errors="coerce").dropna().astype(float)
        if len(paid) >= 30:
            return float(paid.mean()), "file"
    return ORDER_VALUE, "nobody"


def run(frame: pd.DataFrame, weeks: float | None = None, order_value: float | None = None, each: int = 1, min_gap: float = 0.08) -> dict:
    done = clean(frame)
    f, dims = done.frame, groups(done.frame)
    (weeks, weeks_from), (value, value_from) = period(f, weeks), worth(f, order_value)
    reached = f["furthest_step"].map({s: i for i, s in enumerate(STEPS)}).to_numpy(dtype=int)
    counts = _Counts(f, dims)
    used = [np.zeros(len(f), dtype=bool) for _ in PASS]          # visits already explained, per step
    tests = counts.total * len(PASS)
    findings = []
    while len(findings) < 5:
        best = None
        for step in range(len(PASS)):
            pool, passed = (reached >= step) & ~used[step], reached > step
            everyone, through = int(pool.sum()), int((pool & passed).sum())
            for labels, code, n1, k1 in counts.at(pool, passed):
                n0, k0 = everyone - n1, through - k1
                p1, p0, z = _z(n1, k1, n0, k0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ok = (np.minimum(n1, n0) >= 200) & (p0 > 0) & (p0 < 1) & ((p0 - p1) / p0 >= min_gap) & np.isfinite(z)
                for i in np.flatnonzero(ok):
                    if 0.5 * math.erfc(z[i] / math.sqrt(2)) * tests > 0.01:      # corrected for every group looked at
                        continue
                    # strongest evidence first: ranking by orders lost ties a narrow group with the broader ones that hold it
                    if best is None or z[i] > best[0]:
                        best = (float(z[i]), step, labels[i], code == i, float(p1[i]), float(p0[i]), int(n1[i]), int(n0[i]))
        if best is None:
            break
        z, step, segment, mask, p1, p0, n1, n0 = best
        onward = float(np.prod([(reached[reached >= s] > s).mean() for s in range(step + 1, len(PASS))])) if step + 1 < len(PASS) else 1.0
        used[step] |= mask
        # the largest of many gaps looks larger than it is, so the part that chance alone would give is taken off
        error = math.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
        gap = (p0 - p1) * max(0.0, 1 - (error / (p0 - p1)) ** 2)
        per_group = _sample_size(p1, p1 + gap / 2)
        findings.append({"segment": ", ".join(f"{k}: {v}" for k, v in segment.items()).replace("_", " "), "step": f"{STEPS[step]} to {STEPS[step + 1]}", "step_index": step, "filters": segment,
                         "pass_rate": p1, "others": p0, "gap": gap, "error": error, "visitors": n1, "other_visitors": n0, "onward": onward,
                         "lost_revenue_per_week": n1 * gap * onward * value / weeks * each, "test_visitors_per_group": per_group,
                         "test_weeks": max(2, math.ceil(2 * per_group / (n1 * each / weeks)))})      # never under two full weeks
    findings.sort(key=lambda x: -x["lost_revenue_per_week"])
    facts = [f"{len(findings)} problem step{'s' * (len(findings) != 1)} in {len(f) * each:,} visits over {weeks:.1f} weeks".replace(".0 weeks", " weeks")]
    facts += [f"{x['segment']}, from {x['step']}: {x['pass_rate']:.0%} continue against {x['others']:.0%} of others, about ${x['lost_revenue_per_week']:,.0f} of orders lost a week; "
              f"a test needs {x['test_visitors_per_group']:,} visitors in each group and {x['test_weeks']} weeks" for x in findings]
    return {"table": pd.DataFrame(findings), "findings": findings, "facts": facts, "frame": f, "groups": dims, "remarks": done.remarks, "weeks": weeks, "weeks_from": weeks_from,
            "value": value, "value_from": value_from, "visits_per_week": len(f) * each / weeks, "each": each, "looked_at": tests}


def gaps(f: pd.DataFrame) -> pd.DataFrame:
    """Each single group against everyone else, at every step. `sure` is false when the gap may be chance."""
    reached = f["furthest_step"].map({s: i for i, s in enumerate(STEPS)}).to_numpy(dtype=int)
    rows = []
    for d in groups(f):
        code, values = pd.factorize(f[d], sort=True)
        for step in range(len(PASS)):
            pool, passed = reached >= step, reached > step
            n1, k1 = np.bincount(code[pool], minlength=len(values)), np.bincount(code[pool & passed], minlength=len(values))
            p1, p0, z = _z(n1, k1, pool.sum() - n1, (pool & passed).sum() - k1)
            rows += [{"segment": f"{d}: {v}".replace("_", " "), "step": STEPS[step + 1], "gap": float(p1[i] - p0[i]), "visits": int(n1[i]), "sure": bool(abs(z[i]) >= 3.3 and n1[i] >= 200)}
                     for i, v in enumerate(values) if n1[i] and np.isfinite(z[i])]
    return pd.DataFrame(rows)


def _matches(finding: dict, truth) -> bool:
    segment, step = truth
    return finding["step_index"] == step and finding["filters"] == segment


def self_check() -> tuple[bool, str]:
    """Two problems are hidden in new sample data. Both must be found, and nothing else."""
    found, truth = run(generate(100, 60_000))["findings"], planted(100)
    hit = sum(any(_matches(x, t) for x in found) for t in truth)
    return hit == 2 and len(found) == 2, f"{hit} of 2 hidden problems found, {len(found) - hit} false"


def evaluate(seeds) -> list[tuple[str, str]]:
    hit = total = extra = quiet = 0
    off, seeds = [], list(seeds)
    for seed in seeds:
        r = run(generate(seed))
        for segment, step in planted(seed):
            total += 1
            mine = next((x for x in r["findings"] if _matches(x, (segment, step))), None)
            hit += mine is not None
            if mine:
                off.append(mine["gap"] / (0.25 * PASS[step]) - 1)
        extra += sum(not any(_matches(x, t) for t in planted(seed)) for x in r["findings"])
        quiet += not run(generate(seed, friction=False))["findings"]
    return [("Hidden problems found, exact group and step", f"{hit} of {total}"), ("Other findings reported", f"{extra} across {len(seeds)} runs"),
            ("Runs without a problem that stayed quiet", f"{quiet} of {len(seeds)}"), ("Size of the gap against the truth, on average", f"{100 * np.mean(off):+.0f}%, usually within {100 * np.quantile(np.abs(off), 0.8):.0f}%")]
