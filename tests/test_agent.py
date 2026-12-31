"""Finding the group of shoppers that is stuck, from files as people send them."""
import numpy as np
import pandas as pd
import pytest

from agent import core
from agent.intake import DataError


@pytest.fixture(scope="module")
def visits():
    return core.generate(7, n=60_000)


def losses(frame, *settings):
    return [round(x["lost_revenue_per_week"]) for x in core.run(frame, *settings)["findings"]]


def test_planted_friction_is_found():
    found = core.run(core.generate(100))["findings"]
    assert all(any(f["filters"] == s and f["step_index"] == step for f in found) for s, step in core.planted(100))


def test_clean_data_gives_no_findings():
    assert not core.run(core.generate(7, friction=False))["findings"]


def test_the_sample_is_the_same_every_time():
    pd.testing.assert_frame_equal(core.generate(3, 6_000), core.generate(3, 6_000))


def test_a_file_sent_twice_gives_the_same_loss_and_says_so(visits):
    twice = core.run(pd.concat([visits, visits]))
    assert [round(x["lost_revenue_per_week"]) for x in twice["findings"]] == losses(visits)
    assert "60,000 rows belonged to a visit that was already in the file" in twice["remarks"][0]


def test_a_visit_listed_at_each_step_counts_once_with_its_furthest_step(visits):
    few = visits.head(8_000)
    events = pd.concat([few.assign(furthest_step="view"), few])
    assert core.clean(events).frame["furthest_step"].tolist() == few["furthest_step"].tolist()


def test_a_tablet_or_a_new_channel_does_not_stop_the_app(visits):
    devices = visits["device"].astype(object).copy()
    devices.iloc[:3_000] = "tablet"
    r = core.run(visits.assign(device=devices))
    assert r["findings"] and any(v == "device: tablet" for v in core.gaps(r["frame"])["segment"])


def test_groups_come_from_the_file(visits):
    mine = visits.rename(columns={"device": "Member"}).drop(columns=["gets_it_by"]).assign(note=np.arange(len(visits)).astype(str), only="one")
    r = core.run(mine)
    assert r["groups"] == ["member", "came_from"] and "note and only" in r["remarks"][-1]
    with pytest.raises(DataError, match="no column to form groups"):
        core.run(visits[["session_id", "furthest_step"]])


def test_the_event_names_of_google_analytics_are_understood(visits):
    names = {"view": "view_item", "cart": "add_to_cart", "checkout": "begin_checkout", "payment": "add_payment_info", "order": "purchase"}
    assert losses(visits.assign(furthest_step=visits["furthest_step"].map(names))) == losses(visits)


def test_the_weeks_and_the_order_value_are_read_from_the_file_or_asked(visits):
    r = core.run(visits)
    assert (r["weeks"], r["weeks_from"], r["value_from"]) == (4, "dates", "file") and 95 < r["value"] < 105
    bare = visits.drop(columns=["date", "order_value"])
    r = core.run(bare)
    assert (r["weeks_from"], r["value"], r["value_from"]) == ("nobody", core.ORDER_VALUE, "nobody")
    assert losses(bare, 8.0, 180.0)[0] == pytest.approx(losses(bare, 4.0, 90.0)[0], abs=1)


@pytest.mark.parametrize("change, said", [({"furthest_step": "done"}, "“done” is not known"), ({"session_id": ""}, "empty cells"), ({"date": "soon"}, "not a date")])
def test_what_is_wrong_is_said(visits, change, said):
    with pytest.raises(DataError, match=said):
        core.run(visits.assign(**change))
    with pytest.raises(DataError, match="At least 5,000"):
        core.run(visits.head(10))


def test_a_gap_is_not_reported_larger_than_it_is():
    """The largest of many gaps looks larger than it is. Over many runs the correction must take that away."""
    off = []
    for seed in range(200, 212):
        for f in core.run(core.generate(seed, 30_000))["findings"]:
            truth = next((step for segment, step in core.planted(seed) if (f["filters"], f["step_index"]) == (segment, step)), None)
            if truth is not None:
                off.append(f["gap"] / (0.25 * core.PASS[truth]) - 1)
    assert len(off) > 12 and abs(np.mean(off)) < 0.08


def test_only_gaps_beyond_chance_carry_a_figure(visits):
    cells = core.gaps(core.run(core.generate(7, 60_000, friction=False))["frame"])
    assert cells["sure"].mean() < 0.08
    assert core.gaps(core.run(visits)["frame"])["sure"].any()


def test_the_self_check_finds_the_hidden_problems():
    assert core.self_check() == (True, "2 of 2 hidden problems found, 0 false")
