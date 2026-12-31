"""What each figure on the screen is, why it matters and how it helps, and the answers to questions about the app itself."""
from __future__ import annotations

from agent import shell
from agent.explain import md

PROBLEM = "A drop-off that affects one group of shoppers hides inside the overall conversion rate."

NOTES = {
    "Friction point": ("One group of shoppers that falls behind at one step.", "The overall rate hides it, because other groups make up for it.",
                       "Start with the first one. It loses the most orders."),
    "Experiment card": ("A ready plan for a test of a fix.", "A gap shows where people stop, not why.", "Hand it to your product team to run."),
    "Orders lost per week": ("Value of the orders this group would bring if it did as well as others.", "It turns a percentage into money.", "Compare it with the cost of the fix."),
    "Continue today": ("Share of this group that goes on to the next step.", "The gap to other shoppers is the room to improve.", "It is the number the fix must raise."),
    "Visitors per group": ("Visitors needed in each half of the test.", "With fewer, luck can look like success.", "Do not stop the test before you reach it."),
    "Weeks of testing": ("How long the test must run at today's number of visits, and never less than two weeks.", "Weekdays and weekends differ, so a short test can mislead.",
                         "Plan the release around it."),
    "Where every group stands": ("Each group's gap to other shoppers at each step. A figure stands only where the gap is larger than chance allows for.",
                                 "It shows whether a problem is in one group or everywhere.", "Look for the darkest orange cells."),
    "How far each group gets": ("The share of visits that reach each step, for this group and for everyone else.", "The step where the two bars part is where the group gets stuck.",
                                "Start the search for the cause at that step."),
    "Weeks the file covers": ("How many weeks of visits are in the file.", "Every weekly figure is divided by it, so a wrong number changes the size of the loss.",
                              "Add a date column and the app works it out by itself."),
    "Average order value": ("What one order is worth.", "It turns lost orders into money.", "It is read from the column order_value when your file has one."),
}
ABOUT = {
    "data": "It needs one row for each visit, with session_id and furthest_step (view, cart, checkout, payment or order). The columns date and order_value are optional. Any other column with 2 to 12 "
            "different values, such as device or channel, is used to form groups. The tab “Your data” has a sample file.",
    "method": "For each step and each group of shoppers, the app compares the share that goes on with the share of everyone else. A gap counts only when it is at least 8% and far larger than chance allows for, "
              "corrected for every group it looked at. The lost orders are the visits that stop too early, times the share that usually finishes, times the order value.",
    "accuracy": shell.accuracy("On generated visits with hidden problems, the scores are:"),
    "limits": "It shows where shoppers stop, not why. It looks at single groups and pairs of groups, and it needs about 5,000 visits. Only a test shows whether a fix works.",
    "tools": "Python, with pandas and NumPy for the method, Altair for the charts and Streamlit for the page. No machine learning service is needed.",
    "start": "Read the suggestion on the tab Decide, then “What could change the answer?” to see which number to check first. To use your own visits, open the tab “Your data”.",
}


def tip(name: str) -> str:
    """For the `help` of a Streamlit element."""
    return md(NOTES[name])


def own(result: dict, chosen: dict | None) -> list[tuple]:
    """Answers to questions only this app gets."""
    found = result["findings"]
    if not found:
        return [(r"which|where|worst|lose|stuck|behind|problem|friction", "No group of shoppers falls clearly behind at any step, so there is nothing to repair.")]
    said = lambda x: f"{x['segment']}, from {x['step']}: {x['pass_rate']:.0%} go on, against {x['others']:.0%} of the others. That is about ${x['lost_revenue_per_week']:,.0f} of orders a week"
    x = chosen or found[0]
    return [
        (r"(which|what|where|who).*(worst|los(e|es|ing)|stuck|behind|drop|stop|leave|biggest|most|problem|friction|struggl)|where.*(shoppers|customers|people)", f"The largest loss is {said(found[0])}." + (f" Next is {said(found[1])}." if len(found) > 1 else "")),
        (r"how many.*(friction|problem|groups?|points|issues)", f"{len(found)} problem step{'s' * (len(found) > 1)} were found. " + "; ".join(said(v) for v in found) + "."),
        (r"how (long|many weeks).*(test|run|experiment)|test.*(take|long|run|weeks)", f"The test needs {x['test_visitors_per_group']:,} visitors in each group. At today's number of visits that takes {x['test_weeks']} weeks."),
        (r"how many (visitors|visits|people|shoppers).*(need|test|group)|sample size", f"The test needs {x['test_visitors_per_group']:,} visitors in each of the two groups."),
        (r"\bchance\b|by luck|coincidence|\brandom\b|significan|false alarm", f"{result['looked_at']:,} comparisons were made. A gap is reported only when chance alone would give one like it in fewer than 1 of 100 whole searches, and its size is corrected for chance."),
        (r"how many (visits|sessions|visitors) (are|were|do|does|in)|how much data", f"The file has {len(result['frame']):,} visits over {result['weeks']:.1f} weeks, about {result['visits_per_week']:,.0f} a week."),
    ]
