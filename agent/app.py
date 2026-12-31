"""Streamlit app: `make app`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from agent import board, charts, core, decision, look, shell  # noqa: E402
from agent.notes import ABOUT, NOTES, PROBLEM, own, tip  # noqa: E402

APP = shell.App(core.NAME, "filter_alt", "Find the group of shoppers that is stuck, then plan the test that proves the fix.", PROBLEM, NOTES, ABOUT, core.COLUMNS, core.clean, core.AT_LEAST, core.EXTRA,
                ("What should we do?", "Where do we lose the most?", "How sure are you?", "How long must the test run?"))
shell.begin(APP)
sample = st.cache_data(core.generate)
run = shell.kept(core.run, "Comparing every group of shoppers…")


def settings(frame: pd.DataFrame, d: shell.Data) -> tuple[float | None, float | None, int]:
    """Asked only for what the file does not say."""
    with st.sidebar:
        each = shell.each(d, core.EACH)
        if "date" in frame:
            weeks = None
            st.caption(f"The file covers {core.period(frame, None)[0]:.1f} weeks, read from its dates.")
        else:
            weeks = st.number_input("Weeks the file covers", 0.5, 104.0, 4.0, 0.5, key="weeks", help=tip("Weeks the file covers"))
            st.caption(f"That is {len(frame) * each / weeks:,.0f} visits a week. Does this sound right?")
        read, source = core.worth(frame, None)
        value = st.number_input("Average order value ($)", 1.0, 100_000.0, round(read, 2), 5.0, key="value", help=tip("Average order value"))
        st.caption({"file": "Read from the orders in the file.", "nobody": "A starting assumption: put in your own."}[source] if abs(value - read) < 0.005 else "Your own value.")
    return weeks, value if abs(value - round(read, 2)) >= 0.005 else None, each


def decide(result: dict):
    """The Decide tab. Returns the solved decision and the problem step it is about."""
    found = result["findings"]
    if not found:
        st.success("No group of shoppers falls clearly behind, so there is nothing to decide.", icon=":material/check_circle:")
        return None, None
    names = [f"{x['segment']}  ·  {x['step']}" for x in found]
    chosen = found[st.selectbox("Decide about, largest loss first", range(len(names)), format_func=names.__getitem__, key="subject")]
    with top:
        look.cards([("Orders lost per week", f"${chosen['lost_revenue_per_week']:,.0f}", f"of {len(found)} problem step{'s' * (len(found) > 1)}, this is number {found.index(chosen) + 1}"),
                ("Continue today", f"{chosen['pass_rate']:.0%}", f"{chosen['others']:.0%} of other shoppers do"),
                ("Visitors per group", f"{chosen['test_visitors_per_group']:,}", "needed to test a fix"),
                ("Weeks of testing", f"{chosen['test_weeks']}", f"at {result['visits_per_week']:,.0f} visits a week")], tip)
    return board.board(decision.build(chosen, result)), chosen


def explore(result: dict, chosen: dict | None) -> None:
    f = result["frame"]
    reached = f["furthest_step"].map({s: i for i, s in enumerate(core.STEPS)})
    if chosen:
        inside = pd.Series(True, index=f.index)
        for key, value in chosen["filters"].items():
            inside &= f[key] == value
        this, others = "This group", "Everyone else"
        funnel = pd.DataFrame([{"step": step.capitalize(), "group": label, "share": float((reached[mask] >= i).mean())}
                               for label, mask in ((this, inside), (others, ~inside)) for i, step in enumerate(core.STEPS)])
        left, right = look.pair("explore", (3, 2))
        with left:
            st.header("How far each group gets", help=tip("How far each group gets"), anchor=False)
            st.caption(look.md(f"{chosen['segment']}, against everyone else"))
            look.legend((this, charts.ORANGE), (others, charts.GREY))
            base = alt.Chart(funnel).encode(
                y=alt.Y("step:N", sort=[s.capitalize() for s in core.STEPS], axis=charts.names(), scale=alt.Scale(paddingInner=0.3)), yOffset=alt.YOffset("group:N", sort=[this, others]),
                tooltip=[alt.Tooltip("group:N", title="Group"), alt.Tooltip("step:N", title="Step"), alt.Tooltip("share:Q", title="Reach it", format=".1%")])
            x = alt.X("share:Q", axis=charts.axis("Share of visits that reach the step", format=".0%", tickCount=5), scale=alt.Scale(domain=[0, 1.1], nice=False))
            st.altair_chart((base.mark_bar(cornerRadiusEnd=4).encode(x=x, color=alt.Color("group:N", scale=alt.Scale(domain=[this, others], range=[charts.ORANGE, charts.GREY]), legend=None))
                             + base.mark_text(align="left", dx=5, **charts.text(fontSize=12)).encode(x="share:Q", text=alt.Text("share:Q", format=".0%"))).properties(height=330), width="stretch",
                            alt="Share of visits that reach each step, for this group and for everyone else")
        with right, st.container(border=True):
            st.header("Experiment card", help=tip("Experiment card"), anchor=False)
            st.markdown(look.md(f"Split this group ({chosen['segment']}) in two for {chosen['test_weeks']} weeks. Change the step from {chosen['step']} for one half, and compare how many go on."))
            look.html(look.bullets([f"Visitors needed: {chosen['test_visitors_per_group']:,} in each half", f"Go on today: {chosen['pass_rate']:.1%}, against {chosen['others']:.1%} of the others",
                                    f"Worth finding: about ${chosen['lost_revenue_per_week']:,.0f} of orders a week"]))
            st.caption("A gap shows where to look, not why. The test shows whether a fix works.")
    st.header("Where every group stands", help=tip("Where every group stands"), anchor=False)
    cells = core.gaps(f)
    cells["said"] = [f"{g:+.0%}".replace("-", "−") if sure and round(g, 2) else "" for g, sure in zip(cells["gap"], cells["sure"])]
    cells["shown"] = cells["gap"].where(cells["sure"], 0.0)
    cells["note"] = ["Larger than chance" if s else "May be chance" for s in cells["sure"]]
    cells["step"] = cells["step"].str.capitalize()
    behind, ahead = "#ff8a66", "#9db4d6"
    look.legend(("Behind the others", behind), ("Ahead of the others", ahead), ("May be chance", "#ebe5e2"))
    span = max(0.05, float(cells["shown"].abs().max()))
    heat = alt.Chart(cells).encode(
        x=alt.X("step:N", sort=[s.capitalize() for s in core.STEPS[1:]], axis=charts.names(title="Goes on to", orient="top", labelOverlap=False, labelFontSize=12)), y=alt.Y("segment:N", axis=charts.names()),
        tooltip=[alt.Tooltip("segment:N", title="Group"), alt.Tooltip("step:N", title="Goes on to"), alt.Tooltip("gap:Q", title="Gap to others", format="+.1%"), alt.Tooltip("visits:Q", title="Visits", format=","), alt.Tooltip("note:N", title="Certainty")])
    colour = alt.Color("shown:Q", scale=alt.Scale(domain=[-span, 0, span], range=[behind, "#ebe5e2", ahead], interpolate="rgb"), legend=None)
    st.altair_chart((heat.mark_rect(stroke="white", strokeWidth=3, cornerRadius=6).encode(color=colour) + heat.mark_text(**charts.text(fontWeight=600)).encode(text="said:N"))
                    .properties(height=42 * cells["segment"].nunique() + 40), width="stretch", alt="Gap of every group to the other shoppers at every step")
    st.header("Brief", help=shell.md(shell.SHELL["Brief"]), anchor=False)
    shell.brief(result["facts"], [x["segment"] for x in result["findings"]])


row = st.container(horizontal=True, gap="small", vertical_alignment="bottom", key="frame")
data = shell.data(APP, sample)
result = solved = chosen = None
if data:
    with st.container():
        weeks, value, each = settings(data.frame, data)
    with shell.part("Find problem steps"):
        result = run(data, weeks, value, each)
top = st.container()
story, *tabs = st.tabs(["The story", "Decide", "Explore the data", "Your data"], on_change="rerun", key="tab")
with tabs[0]:
    if result:
        with shell.part("Decide"):
            solved, chosen = decide(result)
with tabs[1]:
    if tabs[1].open and result:
        with shell.part("Explore the data"):
            explore(result, chosen)
with tabs[2]:
    shell.data_tab(APP, data, tabs[2])
with tabs[2]:
    if tabs[2].open:
        with shell.part("Health"), st.expander("Is the app working?", icon=":material/monitor_heart:", expanded=shell.trouble()):
            shell.health_tab(data, st.cache_data(core.self_check, ttl=3600))
# the story comes last, because it tells the finished result
with story:
    if result:
        with shell.part("The story"):
            shell.story('Northgate Shoes updated its website. Total sales look almost normal, so nobody is worried. But seven in ten of the 680,000 daily visits come from phones, and something there is wrong.',
                        'Head of Digital: “Is it just a slow week, or did we break something?”',
                        f"Of the shoppers with {' and '.join(str(v) for v in chosen['filters'].values())}, {chosen['pass_rate']:.0%} go on from {chosen['step']}. Of everyone else, {chosen['others']:.0%} do. That costs about ${chosen['lost_revenue_per_week'] / 1e6:.2f}M of orders a week." if chosen else "No group of shoppers falls clearly behind.",
                        'A drop for one group of shoppers disappears in the total. Comparing every group at every step finds it, and a test proves the fix before everyone gets it.', solved, data.sample if data else True)
# end of the story
figures = {"Orders lost per week": f"${chosen['lost_revenue_per_week']:,.0f}", "Continue today": f"{chosen['pass_rate']:.0%}", "Visitors per group": f"{chosen['test_visitors_per_group']:,}",
           "Weeks of testing": chosen["test_weeks"]} if chosen else {}
if result:
    shell.ask_button(row, shell.page(APP, data, solved, figures, result["facts"], own(result, chosen), [x["segment"] for x in result["findings"]]))
shell.foot(APP, data)
