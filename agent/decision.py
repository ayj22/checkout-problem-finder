"""What to do about one problem step, sized from the visits that reached it."""
from __future__ import annotations

import numpy as np

from agent.decide import EDGE, Choice, Decision, Input, Test

TEST_COST, SHIP_COST, QUICK_COST = 7_500.0, 6_000.0, 1_500.0      # assumed cost of each piece of work


def build(finding: dict, result: dict) -> Decision:
    n1, n0, gap, weeks, value = finding["visitors"], finding["other_visitors"], finding["gap"], result["weeks"], result["value"]
    noise, each = EDGE * finding["error"], result["each"]
    size = max(1, each / 10)                                      # a larger shop has a larger site to change
    test_cost, ship_cost, quick_cost = TEST_COST * size, SHIP_COST * size, QUICK_COST * size
    length = finding["test_weeks"]
    horizon = max(12, length + 8)
    weekly = lambda d: each * n1 / weeks * d.gap * finding["onward"] * d.profit       # profit a week if the whole gap were closed
    # half the visitors see the redesign during the test; afterwards everyone does, but only if it helped
    after_test = lambda d: weekly(d) * d.closed * (0.5 * length + np.where(np.asarray(d.closed) > 0, horizon - length, 0)) - test_cost
    where, step = " ".join(finding["filters"].values()) + " shoppers", finding["step"]
    before, after = step.split(" to ")
    known = {"file": (f"Average order of ${value:,.2f} in your file, at a margin of 38% to 52%", 2), "typed": (f"Your order value of ${value:,.2f}, at a margin of 38% to 52%", 2),
             "nobody": (f"Assumed order value of ${value:,.0f}: replace it with your own", 1)}[result["value_from"]]
    caution = []
    if result["weeks_from"] != "dates":
        caution.append(f"The file has no dates, so it is taken to cover {weeks:g} weeks. That gives {result['visits_per_week']:,.0f} visits a week. If this does not sound right, change it under Settings.")
    elif weeks < 2:
        caution.append(f"The file covers {weeks * 7:.0f} days. One week can be unusual, so use at least two.")
    return Decision(
        f"funnel {where} {step}", f"What should we do about {where} lost between {before} and {after}?", "Head of Digital", "At the next release",
        f"over {horizon} weeks", "Win back lost orders without making the step worse for anyone",
        [Input("gap", "How far this group falls behind", max(0.0, gap - noise), gap, gap + noise, "share", f"{n1 + n0:,} visits that reached this step, corrected for chance", 3, ceiling=1.0),
         Input("closed", "Share of the gap a redesign closes", 0.10, 0.45, 0.80, "share", floor=-0.5, ceiling=1.0),
         Input("quick", "Share of the gap quick fixes close", 0.03, 0.15, 0.35, "share", ceiling=1.0),
         Input("profit", "Profit per order", 0.38 * value, 0.45 * value, 0.52 * value, "money", *known)],
        [Choice("keep", "Leave it", lambda d: 0.0),
         Choice("quick", "Fix known faults only: errors, speed, wording", lambda d: weekly(d) * d.quick * (horizon - 2) - quick_cost, quick_cost, 14, "Within a day"),
         Choice("test", f"Test a redesign on half of this group for {length} weeks", after_test, test_cost, 7 * length, "Within an hour"),
         Choice("ship", "Give everyone the redesign now", lambda d: weekly(d) * d.closed * (horizon - 2) - ship_cost, ship_cost, 28, "Within a day",
                "Changes must be tested first")],
        [Test("closed", "Watch 8 shoppers from this group use the new design", 1_200, 5), Test("quick", "Read the error log and page speed for this group", 200, 2)],
        [("The redesign makes it worse", {"closed": -2.4}), ("The gap is smaller than it looks", {"gap": -2.5}), ("Quick fixes do most of the work", {"quick": 2, "closed": -1}),
         ("Orders are worth more this season", {"profit": 2})],
        ["Quick fixes", "Redesign", "Who sees it"], ["Shoppers who pass this step", "Completed orders"], "Profit won back",
        ["Phone updates", "payment provider faults", "traffic mix"],
        ["A redesign is tested before everyone gets it", f"A test needs {finding['test_visitors_per_group']:,} visitors in each group", "Stop at once if other groups fall"],
        ["A test delays the full benefit until it ends.", "A gap shows where to look, not why it happens."],
        [f"Share of {where} going from {step}", "Errors at this step, every day"], caution)
