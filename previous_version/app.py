"""Dashboard: Does Non-IID Data Break Fixed Clipping? (FLTDI course project)

Every result number on screen is computed from data/all_runs_summary.csv.
"""
import textwrap
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

DATA_FILE = Path(__file__).parent / "data" / "all_runs_summary.csv"
FOCUS_C = 1.25          # clip size shown on the "Main finding" page (a choice, not a result)
NOISE_Z_COMPARE = 0.5   # the only noise level that has adaptive runs and fixed runs
ACCENT = "#1F4E79"      # same as primaryColor in .streamlit/config.toml
GREY = "#262730"

# One fixed style per alpha (Okabe-Ito colours, safe for colour-blind readers).
# Line, marker and bar pattern also differ, so charts still work in black and white print.
STYLE = {100.0: dict(color="#0072B2", dash="solid", symbol="circle", pattern=""),
    1.0: dict(color="#009E73", dash="dash", symbol="square", pattern="/"),
    0.5: dict(color="#CC79A7", dash="dot", symbol="diamond", pattern="."),
    0.1: dict(color="#D55E00", dash="dashdot", symbol="triangle-up", pattern="x"),}
GROUP = ["alpha", "rule", "z", "m", "c_mult"]


# ---------------------------------------------------------------- data
@st.cache_data
def load_runs(path, modified):
    """Read the run table and keep only the full preset. `modified` refreshes the cache."""
    df = pd.read_csv(path)
    return df[df["preset"] == "full"].reset_index(drop=True)


def add_accuracy_loss(df):
    """Loss in points = mean no-clipping test accuracy (same alpha and m) minus this run."""
    ref = (df[df["rule"] == "none"].groupby(["alpha", "m"])["test_acc"]
           .mean().rename("ref_acc").reset_index())
    out = df.merge(ref, on=["alpha", "m"], how="left")
    out["acc_loss"] = (out["ref_acc"] - out["test_acc"]) * 100
    return out


def summarise(df):
    """Mean and standard deviation across seeds for each alpha, rule, z, m and c_mult."""
    cols = ["test_acc", "acc_loss", "clipped_frac_mean", "rel_bias_mean",
            "shrink_mean", "dir_err_mean", "epsilon"]
    if df.empty:
        names = [f"{c}_{s}" for c in cols for s in ("mean", "std")]
        return pd.DataFrame(columns=GROUP + names + ["seeds"])
    groups = df.groupby(GROUP)
    out = groups[cols].agg(["mean", "std"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    out["seeds"] = groups["seed"].nunique()
    return out.reset_index()


def pick(table, **where):
    """Rows of a table that match all the given column values."""
    for col, value in where.items():
        table = table[table[col] == value]
    return table


# ---------------------------------------------------------------- text and chart helpers
def alpha_name(a):
    return f"alpha {a:g}"


def alphas_in(table):
    """Alpha values present, from most IID (large) to most non-IID (small)."""
    return sorted(table["alpha"].unique(), reverse=True)


def count_text(values):
    """Text such as '3' or '2 to 3' for seed counts or client counts."""
    values = sorted({int(v) for v in values})
    if not values:
        return "0"
    return str(values[0]) if len(values) == 1 else f"{values[0]} to {values[-1]}"


def has_rows(table):
    """Show a short message and return False when there is nothing to plot."""
    if table.empty:
        st.info("No runs match this selection, so there is nothing to show.")
        return False
    return True


def run_note(rows, noise):
    """Label that says which kind of runs a chart uses."""
    kind = "Noise runs (z above 0)" if noise else "No noise (z = 0)"
    st.markdown(f"**{kind}, m = {count_text(rows['m'])} clients per round. "
                f"Seeds per point: {count_text(rows['seeds'])}.**")


def style_figure(fig, title, height=520):
    """Common white style with large fonts and a wrapped sentence title."""
    fig.update_layout(template="plotly_white", height=height, plot_bgcolor="white", paper_bgcolor="white",
        font=dict(size=18, color=GREY),
        title=dict(text="<br>".join(textwrap.wrap(title, 95)), y=0.97, yanchor="top", x=0, xref="paper",
                   font=dict(size=22, color=ACCENT)), margin=dict(l=80, r=30, t=130, b=110),
        legend=dict(orientation="h", y=-0.22, x=0, font=dict(size=18)))
    fig.update_xaxes(title_font_size=18, tickfont_size=16)
    fig.update_yaxes(title_font_size=18, tickfont_size=16)
    fig.update_annotations(font_size=19)
    return fig


def show(fig, how_to_read, seeds, key):
    st.plotly_chart(fig, use_container_width=True, theme=None, key=key)
    st.caption(f"How to read this chart: {how_to_read} Seeds per point: {count_text(seeds)}.")


def line_trace(rows, y, error, alpha, **extra):
    """One line for one alpha, with error bars of one standard deviation."""
    s = STYLE.get(alpha, dict(color=GREY, dash="solid", symbol="circle"))
    return go.Scatter(x=rows["c_mult"], y=rows[y], name=alpha_name(alpha), mode="lines+markers",
        line=dict(color=s["color"], dash=s["dash"], width=3),
        marker=dict(symbol=s["symbol"], size=11, color=s["color"]),
        error_y=dict(type="data", array=error, thickness=1.5, width=5), **extra)


def c_axis(fig, values, **where):
    fig.update_xaxes(title_text="C (multiple of the base norm)", tickmode="array",
                     tickvals=sorted(set(values)), **where)


def ends_at(table, c):
    """Rows for the most non-IID and most IID alpha at clip size c, or None."""
    at_c = table[table["c_mult"] == c].sort_values("alpha")
    return (at_c.iloc[0], at_c.iloc[-1]) if len(at_c) >= 2 else None


# ---------------------------------------------------------------- page 1
def round_diagram():
    """One FedAvg round as a small SVG: five boxes, with an arrow back to the server."""
    boxes = [("Server", "holds the model"), ("Clients", "train locally"), ("Clip", "each update to C"),
             ("Average", "clipped updates"), ("Add noise", "size set by z")]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 175" font-family="sans-serif" '
             f'font-size="19" fill="{GREY}" text-anchor="middle">']
    for i, (top, bottom) in enumerate(boxes):
        x = 5 + i * 228
        parts.append(f'<rect x="{x}" y="10" width="178" height="80" fill="white" stroke="#555"/>'
                     f'<text x="{x + 89}" y="43" font-weight="bold">{top}</text>'
                     f'<text x="{x + 89}" y="70">{bottom}</text>')
        if i < len(boxes) - 1:  # arrow to the next box
            parts.append(f'<path d="M{x + 178} 50 h42" stroke="#555" stroke-width="2"/>'
                         f'<path d="M{x + 228} 50 l-11 -6 v12 z"/>')
    parts.append('<path d="M1006 90 V135 H94 V101" fill="none" stroke="#555" stroke-width="2"/>'
                 '<path d="M94 90 l-6 11 h12 z"/><text x="550" y="162">new model</text></svg>')
    return "".join(parts)


def page_question(runs):
    st.header("The question")
    st.markdown("In **federated learning**, many clients train one shared model. Each client sends "
        "only a model **update**, not its data. With **differential privacy**, the server "
        "cuts every update to a maximum size **C** before it averages them.\n\n"
        "**Example: one bag weight limit at an airport.** Every passenger has the same "
        "limit (C). A bag over the limit is cut down to the limit. Clients with different "
        "data may send heavier bags, so more of their bags get cut. If many bags are cut, "
        "the average the server computes may no longer match the true average.\n\n"
        "**Question:** when client data is more different (non-IID), does one fixed limit "
        "cut more, and does that hurt the model?")
    st.subheader("One round of FedAvg")
    st.image(round_diagram(), use_container_width=True)
    if not runs.empty:
        st.caption(f"Setup: CIFAR-10 images, a small CNN, 100 clients with 450 images each, "
                   f"{count_text(runs['rounds'])} rounds per run, {count_text(runs['m'])} "
                   "clients per round. Only the label mix differs between clients.")
    st.subheader("Glossary")
    terms = [("alpha", "Dirichlet parameter. Small alpha means clients have more different data."),
        ("C", "Maximum allowed size (norm) of a client update. Shown as a multiple of a base "
              "norm: the median update size in a run without clipping at alpha 100, seed 0."),
        ("clipping", "Scaling an update down to size C if it is larger than C."),
        ("clipped share", "Fraction of client updates that were clipped (mean over rounds)."),
        ("relative bias", "Distance between the clipped average and the true average, "
                          "divided by the size of the true average."),
        ("shrink", "How much shorter the clipped average is than the true average."),
        ("direction error", "1 minus the cosine between the two averages. 0 means same direction."),
        ("z", "Noise multiplier. z = 0 means no noise. Larger z means more noise."),
        ("epsilon", "Privacy budget. Smaller means stronger privacy."),]
    st.markdown("| Term | Meaning |\n|---|---|\n" + "\n".join(f"| **{t}** | {d} |" for t, d in terms))


# ---------------------------------------------------------------- page 2
def page_finding(table):
    st.header("Main finding")
    base = pick(table, rule="fixed", z=0, c_mult=FOCUS_C).dropna(subset=["acc_loss_mean"])
    if not has_rows(base):
        return
    if len(base) < 2:
        st.info("This page needs at least two alpha values.")
        return
    run_note(base, noise=False)
    low, high = ends_at(base, FOCUS_C)          # most non-IID, most IID
    lo, hi = alpha_name(low["alpha"]), alpha_name(high["alpha"])
    col1, col2, col3 = st.columns(3)
    col1.metric(f"Clipped share, {lo} vs {hi}",
                f"{low['clipped_frac_mean_mean']:.1%} vs {high['clipped_frac_mean_mean']:.1%}")
    ratio = (low["rel_bias_mean_mean"] / high["rel_bias_mean_mean"]
             if high["rel_bias_mean_mean"] > 0 else None)
    col2.metric(f"Relative bias, {lo} divided by {hi}",
                "not defined" if ratio is None else f"{ratio:.1f} times")
    col3.metric(f"Accuracy loss in points, {lo} vs {hi}",
                f"{low['acc_loss_mean']:.2f} vs {high['acc_loss_mean']:.2f}")
    st.caption(f"All three at C = {FOCUS_C:g}x the base norm. Mean over "
               f"{count_text(base['seeds'])} seeds. Accuracy loss compares with no clipping "
               "at the same alpha and m.")
    st.subheader("Non-IID bends fixed clipping, it does not break it.")
    worst = base.loc[base["acc_loss_mean"].idxmax()]
    more = lambda col: "more" if low[col] > high[col] else "not more"
    st.markdown(f"- **Bends:** at the same C, {lo} has {more('clipped_frac_mean_mean')} clipping and "
        f"{more('rel_bias_mean_mean')} bias than {hi}.\n"
        f"- **Does not break:** the largest mean accuracy loss over all alphas at this C is "
        f"{worst['acc_loss_mean']:.2f} points ({alpha_name(worst['alpha'])}). Its seed "
        f"standard deviation is {worst['acc_loss_std']:.2f} points.\n" "- **Scope:** this is about C = "
        f"{FOCUS_C:g}x without noise. A much smaller C costs accuracy at every alpha "
        "(see the Accuracy tab).")
    ordered = base.sort_values("alpha", ascending=False)
    if not ordered["clipped_frac_mean_mean"].is_monotonic_increasing:
        parts = ", ".join(f"{alpha_name(r.alpha)}: {r.clipped_frac_mean_mean:.1%}"
                          for r in ordered.itertuples())
        st.markdown("- **Not a steady trend:** clipped share does not rise at every step "
                    f"as alpha gets smaller ({parts}).")
    st.subheader("Numbers behind this page")
    st.dataframe(pd.DataFrame({"alpha": [f"{a:g}" for a in ordered["alpha"]],
        "clipped share": [f"{v:.1%}" for v in ordered["clipped_frac_mean_mean"]],
        "relative bias": [f"{v:.4f}" for v in ordered["rel_bias_mean_mean"]],
        "accuracy loss, points (mean ± sd)": [
            f"{r.acc_loss_mean:.2f} ± {r.acc_loss_std:.2f}" for r in ordered.itertuples()],
        "test accuracy": [f"{v:.1%}" for v in ordered["test_acc_mean"]],
        "seeds": ordered["seeds"].astype(int),}), hide_index=True, use_container_width=True)


# ---------------------------------------------------------------- page 3
def chart_clipped_share(base):
    fig, pair = go.Figure(), ends_at(base, FOCUS_C)
    for a in alphas_in(base):
        r = pick(base, alpha=a).sort_values("c_mult")
        r = r.assign(pct=r["clipped_frac_mean_mean"] * 100)
        fig.add_trace(line_trace(r, "pct", r["clipped_frac_mean_std"] * 100, a))
    title = "Clipped share falls as the limit C gets larger"
    if pair:
        title = (f"At C = {FOCUS_C:g}x, {alpha_name(pair[0]['alpha'])} has "
                 f"{pair[0]['clipped_frac_mean_mean']:.1%} of updates clipped and "
                 f"{alpha_name(pair[1]['alpha'])} has {pair[1]['clipped_frac_mean_mean']:.1%}")
    c_axis(fig, base["c_mult"])
    fig.update_yaxes(title_text="Clipped share (% of client updates)")
    show(style_figure(fig, title),
         "Each line is one alpha. Higher means more updates were cut. Error bars are one "
         "standard deviation across seeds.", base["seeds"], "chart_a")


def chart_bias(base):
    # Where nothing was clipped, bias is only rounding error, so it is left out of the log axis.
    real = base[base["clipped_frac_mean_mean"] > 0]
    if not has_rows(real):
        return
    floor = real["rel_bias_mean_mean"].min() / 2
    fig, pair = go.Figure(), ends_at(base, FOCUS_C)
    for a in alphas_in(real):
        r = pick(real, alpha=a).sort_values("c_mult")
        trace = line_trace(r, "rel_bias_mean_mean", r["rel_bias_mean_std"], a)
        trace.error_y.update(symmetric=False, arrayminus=pd.concat(
            [r["rel_bias_mean_std"], r["rel_bias_mean_mean"] - floor], axis=1).min(axis=1))
        fig.add_trace(trace)
    title = "Relative bias falls quickly as C gets larger"
    if pair and pair[1]["rel_bias_mean_mean"] > 0:
        times = pair[0]["rel_bias_mean_mean"] / pair[1]["rel_bias_mean_mean"]
        title = (f"At C = {FOCUS_C:g}x, relative bias for {alpha_name(pair[0]['alpha'])} is "
                 f"{times:.1f} times that of {alpha_name(pair[1]['alpha'])}")
    c_axis(fig, base["c_mult"])
    fig.update_yaxes(title_text="Relative bias (ratio, log scale)", type="log",
                     exponentformat="power", dtick=1)
    show(style_figure(fig, title),
         "Each step on the vertical axis is 10 times larger. A missing point means no update "
         "was clipped. Lower error bars stop at the bottom of the data.", real["seeds"], "chart_b")


def chart_shrink_direction(base):
    if not has_rows(base):
        return
    options = sorted(base["c_mult"].unique())
    c = st.selectbox("Choose C for the shrink and direction error chart", options,
                     index=options.index(FOCUS_C) if FOCUS_C in options else 0,
                     format_func=lambda v: f"{v:g}x base norm")
    rows = base[base["c_mult"] == c].sort_values("alpha", ascending=False)
    if not has_rows(rows):
        return
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=("Shrink (% shorter)", "Direction error"))
    for r in rows.itertuples():
        s = STYLE.get(r.alpha, dict(color=GREY, pattern=""))
        for col, value, sd, scale in [(1, r.shrink_mean_mean, r.shrink_mean_std, 100),
                                      (2, r.dir_err_mean_mean, r.dir_err_mean_std, 1)]:
            fig.add_trace(go.Bar(x=[alpha_name(r.alpha)], y=[value * scale], name=alpha_name(r.alpha),
                error_y=dict(type="data", array=[sd * scale]), showlegend=False,
                marker=dict(color=s["color"], pattern_shape=s["pattern"])), row=1, col=col)
    fig.update_yaxes(title_text="Shrink (% of true length)", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(title_text="1 minus cosine (no unit)", rangemode="tozero",
                     exponentformat="power", row=1, col=2)
    top = rows.loc[rows["shrink_mean_mean"].idxmax()]
    if rows["clipped_frac_mean_mean"].max() == 0:
        title = f"At C = {c:g}x, no update is clipped, so both values are zero"
    else:
        title = (f"At C = {c:g}x, the largest shrink is {top['shrink_mean_mean']:.2%} "
                 f"({alpha_name(top['alpha'])}), with direction error " f"{top['dir_err_mean_mean']:.5f}")
    show(style_figure(fig, title, 500),
         "Left: the clipped average is shorter. Right: it points another way (0 is the same "
         "direction). The two panels use different units and scales, so do not compare bar "
         "heights between them. Check the axis numbers, because they change with C.",
         rows["seeds"], "chart_c")


def page_clipping(table):
    st.header("Clipping effect")
    base = pick(table, rule="fixed", z=0)
    if not has_rows(base):
        return
    run_note(base, noise=False)
    chart_clipped_share(base)
    chart_bias(base)
    chart_shrink_direction(base)


# ---------------------------------------------------------------- page 4
def page_accuracy(table):
    st.header("Accuracy")
    base = pick(table, rule="fixed", z=0).dropna(subset=["acc_loss_mean"])
    if not has_rows(base):
        return
    run_note(base, noise=False)
    # Typical seed spread: the median standard deviation over all z = 0 fixed and reference groups.
    spread_rows = table[(table["z"] == 0) & table["rule"].isin(["fixed", "none"])
                        & table["m"].isin(base["m"])]
    spread = spread_rows["acc_loss_std"].median()
    fig = go.Figure()
    fig.add_hrect(y0=-spread, y1=spread, fillcolor="#999999", opacity=0.18, line_width=0,
                  annotation_text="typical seed spread", annotation_position="bottom right")
    for a in alphas_in(base):
        r = pick(base, alpha=a).sort_values("c_mult")
        fig.add_trace(line_trace(r, "acc_loss_mean", r["acc_loss_std"], a))
    fig.add_hline(y=0, line_color="#555555", line_width=1)
    wide = base[base["c_mult"] >= FOCUS_C]
    title = "Accuracy loss is largest when C is small"
    if not wide.empty:
        title = (f"From C = {FOCUS_C:g}x upward, every alpha loses at most "
                 f"{wide['acc_loss_mean'].max():.2f} points on average")
    c_axis(fig, base["c_mult"])
    fig.update_yaxes(title_text="Accuracy loss (percentage points)")
    show(style_figure(fig, title, 560),
         "0 means as good as no clipping at the same alpha. Higher is worse. The grey band is "
         f"plus or minus {spread:.2f} points (median seed standard deviation).",
         base["seeds"], "chart_accuracy")
    by_alpha = spread_rows.groupby("alpha")["acc_loss_std"].median()
    per_alpha = ", ".join(f"{alpha_name(a)}: {by_alpha[a]:.2f}" for a in sorted(by_alpha.index, reverse=True))
    st.info("Differences under about 1 point are inside seed noise. The spread is not the "
            f"same for every alpha. Median seed standard deviation in points: {per_alpha}.")


# ---------------------------------------------------------------- page 5
def best_per_alpha(rows):
    """The c_mult with the highest mean test accuracy for each alpha."""
    return rows.loc[rows.groupby("alpha")["test_acc_mean"].idxmax()]


def page_noise(table):
    st.header("With DP noise")
    noisy = table[(table["rule"] == "fixed") & (table["z"] > 0)]
    if not has_rows(noisy):
        return
    run_note(noisy, noise=True)
    st.warning("These runs use more clients per round than the z = 0 runs. "
               "Do not compare them with the z = 0 runs.")
    refs = pick(table, rule="none")
    refs = refs[refs["m"].isin(noisy["m"])].set_index("alpha")
    zs = sorted(noisy["z"].unique())
    fig = make_subplots(rows=1, cols=len(zs), shared_yaxes=True, subplot_titles=[f"z = {z:g}" for z in zs])
    best_rows = []
    for col, z in enumerate(zs, start=1):
        part = noisy[noisy["z"] == z]
        for a in alphas_in(part):
            r = pick(part, alpha=a).sort_values("c_mult")
            r = r.assign(acc=r["test_acc_mean"] * 100)
            fig.add_trace(line_trace(r, "acc", r["test_acc_std"] * 100, a,
                                     legendgroup=str(a), showlegend=col == 1), row=1, col=col)
        for b in best_per_alpha(part).sort_values("alpha", ascending=False).itertuples():
            fig.add_trace(go.Scatter(
                x=[b.c_mult], y=[b.test_acc_mean * 100], mode="markers", showlegend=False,
                hovertext=f"Best C for {alpha_name(b.alpha)}",
                marker=dict(symbol="star-open", size=24, line=dict(width=2),
                            color=STYLE.get(b.alpha, {}).get("color", GREY))), row=1, col=col)
            ref = refs["test_acc_mean"].get(b.alpha, float("nan")) * 100
            others = pick(part, alpha=b.alpha).drop(index=b.Index)
            gap = (b.test_acc_mean - others["test_acc_mean"].max()) * 100
            best_rows.append({"z": f"{z:g}", "alpha": f"{b.alpha:g}", "best C": f"{b.c_mult:g}x",
                "accuracy at best C": f"{b.test_acc_mean * 100:.1f}%",
                "lead over second best (points)": f"{gap:.2f}", "no clipping, no noise": f"{ref:.1f}%",
                "gap to that (points)": ref - b.test_acc_mean * 100})
    best = pd.DataFrame(best_rows)
    c_axis(fig, noisy["c_mult"])
    fig.update_yaxes(title_text="Test accuracy (%)", row=1, col=1)
    title = "With noise, accuracy depends on the choice of C"
    if best["gap to that (points)"].notna().any():
        title = (f"With noise, even the best C is at least "
                 f"{best['gap to that (points)'].min():.1f} points below no clipping and no noise")
    show(style_figure(fig, title, 560),
         "Higher is better. A large open star marks the best C for each alpha and z "
         "(stars can sit close together). Error bars are one standard deviation.",
         noisy["seeds"], "chart_noise")
    st.subheader("Best C for each alpha")
    best["gap to that (points)"] = best["gap to that (points)"].map("{:.1f}".format)
    st.dataframe(best, hide_index=True, use_container_width=True)
    st.caption("Best C is picked by mean test accuracy among the tested values only. "
               "A small lead over the second best means the choice is not reliable. "
               f"Reference seeds: {count_text(refs['seeds'])}.")
    st.subheader("Privacy budget")
    eps = noisy.groupby(["z", "m"])["epsilon_mean"].agg(["min", "max"]).reset_index()
    st.dataframe(pd.DataFrame({"z": eps["z"].map("{:g}".format), "clients per round": eps["m"].astype(int),
        "epsilon": [f"{a:.1f}" if abs(a - b) < 0.05 else f"{a:.1f} to {b:.1f}"
                    for a, b in zip(eps["min"], eps["max"])]}), hide_index=True)
    st.caption("Epsilon is approximate and large; this is a stress test, not a real privacy " "guarantee.")


# ---------------------------------------------------------------- page 6
def chart_adaptive(table, z):
    """Grouped bars for one noise level: best fixed C and adaptive, for each alpha."""
    part = table[table["z"] == z]
    fixed, adaptive = pick(part, rule="fixed"), pick(part, rule="adaptive")
    if z == 0:  # adaptive and fixed must use the same number of clients
        st.subheader("No noise (z = 0)")
    else:
        st.subheader(f"With noise (z = {z:g})")
    if not has_rows(fixed) or not has_rows(adaptive):
        return
    best = best_per_alpha(fixed)
    both = best.merge(adaptive, on=["alpha", "m"], suffixes=("_fix", "_ada"))
    both = both.sort_values("alpha", ascending=False)
    if not has_rows(both):
        return
    st.markdown(f"**m = {count_text(both['m'])} clients per round. Seeds: best fixed "
                f"{count_text(both['seeds_fix'])}, adaptive {count_text(both['seeds_ada'])}.**")
    names = [alpha_name(a) for a in both["alpha"]]
    colors = [STYLE.get(a, {}).get("color", GREY) for a in both["alpha"]]
    fig = go.Figure()
    for suffix, label, pattern, labels in [
            ("fix", "Best fixed (solid)", "", [f"C {c:g}x" for c in both["c_mult_fix"]]),
            ("ada", "Adaptive (striped)", "/", ["adaptive"] * len(both))]:
        values = both[f"test_acc_mean_{suffix}"] * 100
        fig.add_trace(go.Bar(x=names, y=values, name=label,
            text=[f"{v:.1f}%<br>{t}" for v, t in zip(values, labels)],
            textposition="inside", insidetextanchor="middle", textfont=dict(size=16, color="black"),
            marker=dict(color=colors, opacity=0.55, line=dict(color=colors, width=2),
                        pattern=dict(shape=pattern, fgcolor=GREY, size=12, solidity=0.1)),
            error_y=dict(type="data", array=both[f"test_acc_std_{suffix}"] * 100)))
    diff = (both["test_acc_mean_ada"] - both["test_acc_mean_fix"]) * 100
    kind = "Without noise" if z == 0 else f"With noise z = {z:g}"
    title = (f"{kind}, adaptive minus best fixed ranges from {diff.min():+.1f} to "
             f"{diff.max():+.1f} points")
    fig.update_layout(barmode="group", showlegend=False)
    fig.update_xaxes(title_text="Data split (smaller alpha is more non-IID)")
    fig.update_yaxes(title_text="Test accuracy (%)", rangemode="tozero")
    show(style_figure(fig, title, 500),
         "For each alpha, the left bar is the best fixed C and the right striped bar is "
         "adaptive clipping. Taller is better. Error bars are one standard deviation.",
         pd.concat([both["seeds_fix"], both["seeds_ada"]]), f"chart_adaptive_{z}")


def page_adaptive(table):
    st.header("Adaptive vs fixed")
    st.markdown("**Adaptive clipping** changes C during training so that about half of the "
                "updates are clipped. **Best fixed** keeps one C for the whole run.")
    for z in (0.0, NOISE_Z_COMPARE):
        chart_adaptive(table, z)
    st.caption("The best fixed C was chosen using test accuracy, which favors fixed. The two "
               "charts use different numbers of clients, so do not compare one with the other.")


# ---------------------------------------------------------------- page 7
def page_explore(runs):
    st.header("Explore the runs")
    st.markdown("Remove values to narrow the table. Runs with different m are not directly " "comparable.")
    keys = ["alpha", "rule", "z", "m", "c_mult"]
    filtered = runs
    for column, key in zip(st.columns(len(keys)), keys):
        options = sorted(runs[key].unique())
        chosen = column.multiselect(key, options, default=options, key=f"filter_{key}")
        filtered = filtered[filtered[key].isin(chosen)]
    st.markdown(f"**{len(filtered)} of {len(runs)} runs shown**")
    if has_rows(filtered):
        st.dataframe(filtered, hide_index=True, use_container_width=True)
        st.caption("Accuracy columns are fractions. acc_loss is in points. epsilon = inf "
                   "means no noise. c_mult = 0 is used for runs without clipping.")
    st.download_button("Download filtered runs (CSV)", filtered.to_csv(index=False),
                       "filtered_runs.csv", "text/csv", disabled=filtered.empty)


# ---------------------------------------------------------------- page 8
def page_limits(runs):
    st.header("Limits and next steps")
    if not has_rows(runs):
        return
    noisy = runs[runs["z"] > 0]
    seeds_of = lambda d: count_text(d.groupby(GROUP)["seed"].nunique())
    ref = runs[(runs["rule"] == "none") & (runs["m"] == runs["m"].min())]
    acc = ref.groupby("alpha")["test_acc"].mean()
    reach = " and ".join(f"{acc[a]:.0%} at {alpha_name(a)}"
                         for a in sorted({acc.index.max(), acc.index.min()}, reverse=True)
                         ) if len(acc) else "an accuracy that these rows do not show"
    st.subheader("Limits")
    st.markdown(f"""
- **Few seeds:** {seeds_of(runs[(runs['z'] == 0) & (runs['m'] == runs['m'].min())])} seeds without noise at m = {runs['m'].min()}. Fixed clipping with noise has {seeds_of(noisy[noisy['rule'] == 'fixed'])} seeds, adaptive with noise has {seeds_of(noisy[noisy['rule'] == 'adaptive'])}.
- **Small model:** a small CNN. Without clipping it reaches {reach} (test accuracy).
- **Mild form of non-IID:** only the label mix differs. All clients have the same amount of data.
- **Approximate epsilon:** the accountant assumes random (Poisson) sampling, but the code picks a fixed number of clients.
- **C chosen on test accuracy:** every "best C" in this dashboard uses test accuracy, so it is optimistic.
- **Related work:** this overlaps with Zhang et al., ICML 2022, on clipping bias in federated learning. We do not claim a new theory.
""")
    st.subheader("What is not shown")
    st.markdown("""
- No results for other datasets, larger models, or other kinds of non-IID data.
- No real privacy guarantee.
- No proof that non-IID data never breaks fixed clipping. This covers the tested settings only.
- No statistical significance test.
""")
    st.subheader("Next steps")
    st.markdown("""
- Run more seeds, especially for the noise runs.
- Choose C with validation accuracy and report test accuracy.
- Test a second dataset with a natural client split, such as FEMNIST.
- Use a privacy accountant that matches how clients are sampled.
""")


# ---------------------------------------------------------------- app
def main():
    st.set_page_config(page_title="Non-IID and Fixed Clipping", layout="wide")
    st.markdown(f"""<style>
        h1, h2, h3 {{ color: {ACCENT} !important; }}
        [data-testid="stTab"] p, button[data-baseweb="tab"] p {{ font-size: 1.15rem !important; }}
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
            font-size: 1rem !important; color: #404040 !important; opacity: 1 !important; }}
    </style>""", unsafe_allow_html=True)
    st.title("Does Non-IID Data Break Fixed Clipping?")
    st.markdown("A study of clipping bias in DP-FedAvg. FLTDI course project.")
    if not DATA_FILE.exists():
        st.error("Data file not found: data/all_runs_summary.csv")
        return
    runs = add_accuracy_loss(load_runs(str(DATA_FILE), DATA_FILE.stat().st_mtime))
    table = summarise(runs)
    pages = {"1\\. The question": (page_question, runs), "2\\. Main finding": (page_finding, table),
        "3\\. Clipping effect": (page_clipping, table), "4\\. Accuracy": (page_accuracy, table),
        "5\\. With DP noise": (page_noise, table), "6\\. Adaptive vs fixed": (page_adaptive, table),
        "7\\. Explore": (page_explore, runs), "8\\. Limits": (page_limits, runs),}
    for tab, (draw, data) in zip(st.tabs(list(pages)), pages.values()):
        with tab:
            draw(data)


main()
