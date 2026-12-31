"""The decision about a problem step must agree with the loss it was found with."""
from types import SimpleNamespace

import pytest

from agent import core, decide, decision


@pytest.fixture(scope="module")
def result():
    return core.run(core.generate(7))


def test_closing_the_whole_gap_wins_back_exactly_the_reported_loss(result):
    for f in result["findings"]:
        d = decision.build(f, result)
        at = SimpleNamespace(gap=f["gap"], closed=1.0, quick=1.0, profit=result["value"])
        ship = next(c for c in d.choices if c.key == "ship")
        horizon = max(12, f["test_weeks"] + 8)
        assert ship.value(at) == pytest.approx(f["lost_revenue_per_week"] * (horizon - 2) - decision.SHIP_COST)


def test_an_untested_redesign_is_never_suggested(result):
    for f in result["findings"]:
        x = decide.solve(decision.build(f, result))
        assert x.best.choice.key != "ship" and next(r for r in x.rows if r.choice.key == "ship").choice.breaks


def test_a_failed_test_costs_less_than_a_failed_launch(result):
    choices = {c.key: c for c in decision.build(result["findings"][0], result).choices}
    bad = SimpleNamespace(gap=0.2, closed=-0.4, quick=0.0, profit=40.0)
    assert choices["ship"].value(bad) < choices["test"].value(bad) < 0


def test_a_file_without_dates_must_be_checked_first():
    """With 52 weeks instead of 4 the loss is a thirteenth, so the app may not act on a guess."""
    bare = core.generate(7).drop(columns=["date", "order_value"])
    for weeks in (4.0, 52.0):
        r = core.run(bare, weeks, each=40)
        x = decide.solve(decision.build(r["findings"][0], r))
        assert x.verdict == "Check first" and f"{40 * len(bare) / weeks:,.0f} visits a week" in x.decision.caution[0]
    assert next(i for i in x.decision.inputs if i.key == "profit").strength == 1


def test_a_few_days_are_not_enough():
    f = core.generate(7)
    r = core.run(f.assign(date=f["date"].min()))
    assert "covers 1 day" in decision.build(r["findings"][0], r).caution[0]
