"""Does Non-IID Data Break Fixed Clipping? All result numbers are computed from the files in data/."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

DATA = Path(__file__).parent / "data"
SIMILAR = 100.0                        # alpha of the "similar clients" group
ORANGE, GREY, TEXT = "#E8720C", "#A7ADB4", "#262730"  # orange means "cut" and nothing else
# One colour, line style and marker per alpha on every chart: blue is similar, teals are different.
STYLE = {100.0: ("#1F5FBF", "solid", "circle"), 1.0: ("#5AAFA9", "dashdot", "square"),
         0.5: ("#23877F", "dot", "diamond"), 0.1: ("#004C4C", "dash", "triangle-up")}
KEYS = ["alpha", "rule", "z", "m", "c_mult"]


# --- data
@st.cache_data(show_spinner=False)  # a spinner would reset the open tab on first use
def load_runs(path):
    """Full preset only, with accuracy lost (points) against no clipping at the same alpha and m."""
    d = pd.read_csv(path)
    d = d[d["preset"] == "full"]
    ref = d[d["rule"] == "none"].groupby(["alpha", "m"])["test_acc"].mean().rename("ref").reset_index()
    d = d.merge(ref, on=["alpha", "m"], how="left")
    return d.assign(lost=(d["ref"] - d["test_acc"]) * 100)


@st.cache_data(show_spinner=False)  # a spinner would reset the open tab on first use
def summarise(d):
    """Mean over seeds, standard deviation across seeds, and seed count for every setting."""
    cols = ["test_acc", "lost", "clipped_frac_mean", "rel_bias_mean", "epsilon"]
    if d.empty:
        return pd.DataFrame(columns=KEYS + cols + ["test_acc_sd", "lost_sd", "seeds"])
    g = d.groupby(KEYS)
    out = g[cols].mean().join(g[["test_acc", "lost"]].std().add_suffix("_sd"))
    return out.assign(seeds=g["seed"].nunique()).reset_index()


@st.cache_data(show_spinner=False)  # a spinner would reset the open tab on first use
def dot_values(runs, folder):
    """For each (alpha, C): 100 dots, each standing for 1% of all measured update norms.

    The norms come from the runs trained with that C and are divided by the base norm.
    A setting is left out if any of its norm files is missing.
    """
    out = {}
    for key, g in runs[(runs["rule"] == "fixed") & (runs["z"] == 0)].groupby(["alpha", "c_mult"]):
        files = [Path(folder) / f"{r}.npy" for r in g["run_id"]]
        if all(f.exists() for f in files):
            base = g["C_start"].iloc[0] / key[1]
            values = np.sort(np.concatenate([np.load(f).ravel() for f in files])) / base
            out[key] = values[((np.arange(100) + 0.5) / 100 * len(values)).astype(int)]
    return out


@st.cache_data(show_spinner=False)  # a spinner would reset the open tab on first use
def round_curves(runs, folder):
    """Validation accuracy every few rounds, for fixed and adaptive runs that have a log file."""
    parts = []
    for r in runs[runs["rule"].isin(["fixed", "adaptive"])].itertuples():
        f = Path(folder) / f"{r.run_id}.csv"
        if f.exists():
            log = pd.read_csv(f, usecols=["round", "val_acc"]).dropna()
            parts.append(log.assign(alpha=r.alpha, rule=r.rule, z=r.z, c_mult=r.c_mult, seed=r.seed))
    return pd.concat(parts) if parts else pd.DataFrame(columns=["round", "val_acc", *KEYS, "seed"])


def pick(table, **where):
    for col, value in where.items():
        table = table[table[col] == value]
    return table


# --- chart helpers
def empty(table):
    """Show a short message instead of a chart when there are no rows."""
    if len(table) == 0:
        st.info("No runs for this choice.")
        return True
    return False


def group_name(a):
    return f"{'Similar' if a == SIMILAR else 'Different'} (alpha {a:g})"


def seed_text(counts):
    values = sorted({int(v) for v in counts})
    return " to ".join(str(v) for v in sorted({values[0], values[-1]})) if values else "0"


def finish(fig, title, height, key, **layout):
    """Shared white style and large fonts."""
    margin = layout.pop("margin", dict(l=80, r=30, t=100, b=80))
    fig.update_layout(template="plotly_white", plot_bgcolor="white", paper_bgcolor="white", height=height, margin=margin,
                      font=dict(size=18, color=TEXT), title=dict(text=title, font_size=23, x=0, y=1, yref="container", yanchor="top", pad_t=14),
                      hoverlabel=dict(font_size=17), **layout)
    fig.update_annotations(font_size=20)
    st.plotly_chart(fig, use_container_width=True, theme=None, key=key, config=dict(displayModeBar=False))


def line(rows, x, y, alpha, focus, sd=None, **extra):
    """One alpha line. The group chosen at the top is drawn thicker."""
    color, dash, symbol = STYLE[alpha]
    bars = None if sd is None else dict(type="data", array=rows[sd], thickness=1.5, width=6)
    return go.Scatter(x=rows[x], y=rows[y], name=group_name(alpha), mode="lines+markers", error_y=bars,
                      line=dict(color=color, dash=dash, width=5 if alpha == focus else 2.5),
                      marker=dict(color=color, symbol=symbol, size=13 if alpha == focus else 9), **extra)


def play_buttons(names, reset_to, speed, y):
    """Play, Pause and Reset buttons for a Plotly animation."""
    move = dict(frame=dict(duration=speed, redraw=False), transition=dict(duration=speed // 2))
    jump = dict(mode="immediate", frame=dict(duration=0, redraw=False), transition=dict(duration=0))
    buttons = [dict(label="Play", method="animate", args=[names, dict(mode="immediate", **move)]),
               dict(label="Pause", method="animate", args=[[None], jump]),
               dict(label="Reset", method="animate", args=[[reset_to], jump])]
    return [dict(type="buttons", direction="right", x=0, y=y, xanchor="left", yanchor="bottom",
                 buttons=buttons, showactive=False, bgcolor="white", bordercolor="#777")]


# --- tab 1: clipping
def dot_traces(c, share, values):
    """Dots, limit line and big label for one panel at one value of C."""
    if values is not None:                       # real update sizes, stacked like a histogram
        x = np.round(values / 0.05) * 0.05
        y = pd.Series(x).groupby(x).cumcount().to_numpy() + 1
        cut = values > c
        limit = go.Scatter(x=[c, c], y=[0, 23], mode="lines+text", line=dict(color=TEXT, width=3),
                           text=["", f"limit C = {c:g}x"], textposition="top center", hoverinfo="skip")
        label_x, hover = 1.75, "update size %{x:.2f}x base norm<extra></extra>"
    else:                                        # fallback: a 10 by 10 grid with the measured share
        x, y = np.arange(100) % 10, np.arange(100) // 10 * 2.4 + 1
        cut = np.arange(100) >= 100 - round(share * 100)
        limit = go.Scatter(x=[None], y=[None], mode="lines+text")
        label_x, hover = 4.5, "one of 100 dots<extra></extra>"
    dots = go.Scatter(x=x, y=y, mode="markers", hovertemplate=hover,
                      marker=dict(size=10, color=np.where(cut, ORANGE, GREY).tolist()))
    label = go.Scatter(x=[label_x], y=[29], mode="text", text=[f"<b>{share:.1%} of updates cut</b>"],
                       textfont=dict(size=30, color=ORANGE), hoverinfo="skip")
    return [dots, limit, label]


def clipping_animation(base, dots, c, other, focus):
    """Two dot panels and the cut share line chart in one figure, so Play moves them together."""
    pair = [SIMILAR, other]
    shares = base[base["alpha"].isin(pair)].pivot(index="c_mult", columns="alpha",
                                                  values="clipped_frac_mean").dropna()
    if empty(shares) or set(shares.columns) != set(pair) or c not in shares.index:
        return
    real = all((a, v) in dots for a in pair for v in shares.index)

    def state(v):      # everything that changes with C: 6 panel traces, 2 moving markers, 1 line
        out = []
        for a in pair:
            out += dot_traces(v, shares.loc[v, a], dots[(a, v)] if real else None)
        out += [go.Scatter(x=[v], y=[shares.loc[v, a] * 100], mode="markers", hoverinfo="skip",
                           marker=dict(size=22, symbol=STYLE[a][2], color=STYLE[a][0],
                                       line=dict(color=TEXT, width=2))) for a in pair]
        out.append(go.Scatter(x=[v, v], y=[0, 105], mode="lines", hoverinfo="skip",
                              line=dict(color=TEXT, width=1.5)))
        return [t.update(showlegend=False) for t in out]

    fig = make_subplots(rows=2, cols=2, specs=[[{}, {}], [{"colspan": 2}, None]],
                        row_heights=[0.56, 0.44], vertical_spacing=0.18,
                        subplot_titles=[f"<b>{group_name(a)} clients</b>" if a == focus else f"{group_name(a)} clients" for a in pair] + [
                            "Share of updates cut at each limit C"])
    now = state(c)
    for trace, (row, col) in zip(now, [(1, 1)] * 3 + [(1, 2)] * 3 + [(2, 1)] * 3):
        fig.add_trace(trace, row=row, col=col)
    for a in sorted(base["alpha"].unique(), reverse=True):
        rows = base[base["alpha"] == a].sort_values("c_mult")
        rows = rows.assign(pct=rows["clipped_frac_mean"] * 100)
        visible = True if a in pair else "legendonly"   # other alphas: click the legend to show
        fig.add_trace(line(rows, "c_mult", "pct", a, focus, visible=visible,
                           hovertemplate="C %{x}x: %{y:.1f}% cut<extra></extra>"), row=2, col=1)
    names = [f"{v:g}" for v in shares.index]
    fig.frames = [go.Frame(name=n, data=state(v), traces=list(range(len(now))))
                  for n, v in zip(names, shares.index)]
    for col in (1, 2):
        fig.update_xaxes(title_text="Update size (multiple of base norm)" if real else "",
                         range=[0.35, 3.15] if real else [-1, 10], showticklabels=real,
                         showgrid=False, row=1, col=col)
        fig.update_yaxes(range=[0, 32], visible=False, row=1, col=col)
    fig.update_xaxes(title_text="Limit C (multiple of base norm)", row=2, col=1, tickvals=list(shares.index))
    fig.update_yaxes(title_text="Updates cut (%)", range=[-4, 108], row=2, col=1)
    below = [min((v for v in shares.index if shares.loc[v, a] < 0.1), default=None) for a in pair]
    title = "A larger limit C cuts fewer updates"
    if None not in below:
        title = (f"The cut share first drops under 10% at C = {below[0]:g}x for similar clients "
                 f"and {below[1]:g}x for different clients")
    finish(fig, title, 780, "dots", margin=dict(l=80, r=30, t=145, b=120),
           updatemenus=play_buttons(names, f"{c:g}", 900, 1.1), legend=dict(orientation="h", y=-0.13))


def compare_text(different, similar, floor):
    """Arrow text such as '5.1 times bigger'. No ratio when one value is close to zero."""
    if max(different, similar) < floor:
        return "both near zero"
    if min(different, similar) < floor:
        return "one is near zero, so no ratio"
    ratio = different / similar
    if 0.95 <= ratio <= 1.05:
        return "about the same"
    return f"▲ {ratio:.1f} times bigger" if ratio > 1 else f"▼ {1 / ratio:.1f} times smaller"


def big_numbers(base, c, other, focus):
    """Cut share, bias and accuracy lost at the chosen C, as paired bars."""
    rows = base[(base["c_mult"] == c) & base["alpha"].isin([SIMILAR, other])]
    rows = rows.dropna(subset=["lost"]).sort_values("alpha", ascending=False)
    if empty(rows) or empty(rows.iloc[1:]):
        return
    s, d = rows.iloc[0], rows.iloc[1]
    gap = d["lost"] - s["lost"]
    inside = abs(gap) < max(s["lost_sd"], d["lost_sd"])
    verdicts = [compare_text(d["clipped_frac_mean"], s["clipped_frac_mean"], 0.01),
                compare_text(d["rel_bias_mean"], s["rel_bias_mean"], 0.001),
                f"gap {gap:+.2f} points: " + ("inside seed noise" if inside else "above seed spread")]
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=["Cut share", "Bias (relative)", "Accuracy lost (points)"])
    specs = [("clipped_frac_mean", "{:.1%}", None), ("rel_bias_mean", "{:.4f}", None),
             ("lost", "{:.2f}", "lost_sd")]
    for col, ((value, fmt, sd), verdict) in enumerate(zip(specs, verdicts), start=1):
        top = max(rows[value].max() + (rows[sd].max() if sd else 0), 1e-9)
        low = min((rows[value] - rows[sd]).min(), 0) if sd else 0
        for x, (_, r) in zip(["Similar", "Different"], rows.iterrows()):
            fig.add_trace(go.Bar(x=[x], y=[r[value]], hoverinfo="skip",
                error_y=dict(type="data", array=[r[sd]]) if sd else None,
                marker=dict(color=STYLE[r["alpha"]][0], pattern_shape="" if x == "Similar" else "/",
                            opacity=1 if r["alpha"] == focus else 0.7)), row=1, col=col)
            fig.add_annotation(x=x, y=max(r[value] + (r[sd] if sd else 0), 0), yshift=22, showarrow=False,
                               text=f"<b>{fmt.format(r[value])}</b>", row=1, col=col)
        axis = "x" if col == 1 else f"x{col}"
        fig.add_annotation(x=0.5, xref=f"{axis} domain", y=-0.3, yref="paper", showarrow=False, text=verdict)
        fig.update_yaxes(visible=False, range=[low * 1.1, top * 1.35], row=1, col=col)
    finish(fig, f"At C = {c:g}x: different clients (alpha {other:g}) next to similar clients",
           470, "numbers", showlegend=False, margin=dict(l=20, r=20, t=110, b=130))


def accuracy_chart(table, c, other, focus):
    noise_free = table[(table["z"] == 0) & table["rule"].isin(["fixed", "none"])]
    base = pick(noise_free, rule="fixed").dropna(subset=["lost"])
    base = base[base["alpha"].isin([SIMILAR, other])]
    if empty(base):
        return
    band = noise_free[noise_free["m"].isin(base["m"])]["lost_sd"].median()
    fig = go.Figure()
    fig.add_hrect(y0=-band, y1=band, fillcolor=GREY, opacity=0.25, line_width=0,
                  annotation_text="seed noise", annotation_position="bottom left")
    for a in sorted(base["alpha"].unique(), reverse=True):
        rows = base[base["alpha"] == a].sort_values("c_mult")
        fig.add_trace(line(rows, "c_mult", "lost", a, focus, "lost_sd",
                           hovertemplate="C %{x}x: %{y:.2f} points lost<extra></extra>"))
    fig.add_vline(x=c, line=dict(color=TEXT, width=1.5))
    wide = base[base["c_mult"] >= 1.25].pivot(index="c_mult", columns="alpha", values="lost").dropna()
    title = "Accuracy lost at each limit C"
    if wide.shape[1] == 2 and len(wide):
        title = (f"From C = 1.25x up, average accuracy lost differs by at most "
                 f"{(wide.iloc[:, 0] - wide.iloc[:, 1]).abs().max():.2f} points between the groups")
    fig.update_xaxes(title_text="Limit C (multiple of base norm)", tickvals=sorted(base["c_mult"].unique()))
    fig.update_yaxes(title_text="Accuracy lost (percentage points)")
    finish(fig, title, 500, "accuracy", legend=dict(orientation="h", x=1, xanchor="right", y=1.08))
    st.caption(f"Mean of {seed_text(base['seeds'])} seeds, bars show 1 standard deviation. The grey band is "
               f"the median spread (±{band:.2f} points); some groups vary more, as their bars show.")


def tab_clipping(runs, table, c, other, focus):
    base = pick(table, rule="fixed", z=0)
    if empty(base):
        return
    st.markdown("Each dot is 1% of all measured updates, and orange dots are longer than the limit.",
                help="Update sizes come from the runs trained with the chosen C, so dots also move "
                     "because training changes. Play moves this picture only. "
                     "The numbers below follow the C slider.")
    clipping_animation(base, dot_values(runs, str(DATA / "norms")), c, other, focus)
    st.caption(f"No noise, m = {seed_text(base['m'])} clients per round, "
               f"mean of {seed_text(base['seeds'])} seeds.")
    big_numbers(base, c, other, focus)
    accuracy_chart(table, c, other, focus)


# --- tab 2: noise
def tab_noise(table, c, focus):
    noisy = table[(table["rule"] == "fixed") & (table["z"] > 0)]
    if empty(noisy):
        return
    zs = sorted(noisy["z"].unique())
    z = st.radio("Noise level z", zs, format_func=lambda v: f"z = {v:g}", horizontal=True, key="noise_z",
                 help="A larger z adds more noise.")
    rows = noisy[noisy["z"] == z]
    rows = rows.assign(acc=rows["test_acc"] * 100, sd=rows["test_acc_sd"] * 100)
    if empty(rows):
        return
    fig, best = go.Figure(), rows.loc[rows.groupby("alpha")["acc"].idxmax()]
    for a in sorted(rows["alpha"].unique(), reverse=True):
        one = rows[rows["alpha"] == a].sort_values("c_mult")
        fig.add_trace(line(one, "c_mult", "acc", a, focus, "sd", customdata=one["epsilon"], hovertemplate=(
            "C %{x}x<br>accuracy %{y:.1f}%<br>epsilon about %{customdata:.0f}<extra></extra>")))
    for b in best.itertuples():
        fig.add_trace(go.Scatter(x=[b.c_mult], y=[b.acc], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(symbol="star-open", size=28, color=STYLE[b.alpha][0],
                                             line_width=2.5)))
    if c in set(rows["c_mult"]):
        fig.add_vline(x=c, line=dict(color=TEXT, width=1.5))
    picks = sorted(best["c_mult"].unique())
    title = (f"With z = {z:g}, every group does best at C = {picks[0]:g}x" if len(picks) == 1 else
             f"With z = {z:g}, the best C differs between groups ({', '.join(f'{v:g}x' for v in picks)})")
    fig.update_xaxes(title_text="Limit C (multiple of base norm)", tickvals=sorted(rows["c_mult"].unique()))
    fig.update_yaxes(title_text="Test accuracy (%)")
    finish(fig, title, 600, "noise", legend=dict(orientation="h", y=-0.25))
    note = "" if c in set(rows["c_mult"]) else f" There is no noise run at C = {c:g}x."
    st.caption(f"Star = best tested C. m = {seed_text(rows['m'])} clients per round, mean of "
               f"{seed_text(rows['seeds'])} seeds.{note}")
    st.badge(f"epsilon about {rows['epsilon'].mean():.0f}", color="gray")
    st.caption("Epsilon is approximate and large. This is a stress test, not a real privacy guarantee.",
               help="Epsilon is the privacy budget. Smaller means stronger privacy.")


# --- tab 3: adaptive
def adaptive_bars(fixed, adaptive, focus):
    """Best fixed C next to adaptive clipping for every alpha. Returns the matched rows."""
    if empty(fixed) or empty(adaptive):
        return None
    best = fixed.loc[fixed.groupby("alpha")["test_acc"].idxmax()]
    both = best.merge(adaptive, on=["alpha", "m"], suffixes=("_f", "_a")).sort_values("alpha", ascending=False)
    if empty(both):
        return None
    names = [f"alpha {a:g}" for a in both["alpha"]]
    colors = [STYLE[a][0] for a in both["alpha"]]
    fade = [1 if a == focus else 0.6 for a in both["alpha"]]
    fig = go.Figure()
    for end, label, pattern in [("f", "best fixed", ""), ("a", "adaptive", "/")]:
        y = both[f"test_acc_{end}"] * 100
        words = [f"C {v:g}x" for v in both["c_mult_f"]] if end == "f" else ["adaptive"] * len(both)
        fig.add_trace(go.Bar(
            x=names, y=y, name=label, text=[f"<b>{v:.1f}%</b><br>{w}" for v, w in zip(y, words)],
            textposition="inside", insidetextanchor="middle", textfont=dict(color="white", size=18),
            marker=dict(color=colors, opacity=fade, pattern_shape=pattern),
            error_y=dict(type="data", array=both[f"test_acc_sd_{end}"] * 100), hoverinfo="skip"))
    diff = (both["test_acc_a"] - both["test_acc_f"]) * 100
    tops = both[["test_acc_f", "test_acc_a"]].max(axis=1) * 100
    for name, value, top in zip(names, diff, tops):
        fig.add_annotation(x=name, y=top, yshift=24, showarrow=False, text=f"{value:+.1f} points")
    fig.update_yaxes(title_text="Test accuracy (%)", range=[0, tops.max() * 1.18])
    finish(fig, f"Adaptive minus best fixed ranges from {diff.min():+.1f} to {diff.max():+.1f} points",
           500, "bars", showlegend=False, barmode="group")
    st.caption(f"Solid = best fixed, striped = adaptive. m = {seed_text(both['m'])}. Seeds: fixed "
               f"{seed_text(both['seeds_f'])}, adaptive {seed_text(both['seeds_a'])}. "
               "The best fixed C was picked using test accuracy, which favors fixed.")
    return both


def rounds_animation(curves, both, c, z, focus):
    """Accuracy over training rounds for the chosen group, with a Play button."""
    match = both[both["alpha"] == focus]
    mine = pick(curves, alpha=focus, z=z)
    if empty(match) or empty(mine):
        return
    best_c, color = match["c_mult_f"].iloc[0], STYLE[focus][0]
    wanted = [("adaptive", pick(mine, rule="adaptive"), color, "solid"),
              (f"best fixed ({best_c:g}x)", pick(mine, rule="fixed", c_mult=best_c), color, "dash")]
    if c != best_c:
        wanted.append((f"fixed at your C ({c:g}x)", pick(mine, rule="fixed", c_mult=c), "#6B7178", "dot"))
    series = [(n, d.groupby("round")["val_acc"].mean() * 100, col, dash)
              for n, d, col, dash in wanted if len(d)]
    if empty(series):
        return
    steps = sorted(mine["round"].unique())

    def upto(last):
        return [go.Scatter(x=s[s.index <= last].index, y=s[s.index <= last], name=n, mode="lines+markers",
                           line=dict(color=col, dash=dash, width=4)) for n, s, col, dash in series]

    fig = go.Figure(upto(steps[-1]))
    fig.frames = [go.Frame(name=str(int(r)), data=upto(r)) for r in steps]
    ends = {n: s.iloc[-1] for n, s, *_ in series}
    title = f"{group_name(focus)}: accuracy over training rounds"
    if "adaptive" in ends and f"best fixed ({best_c:g}x)" in ends:
        gap = ends["adaptive"] - ends[f"best fixed ({best_c:g}x)"]
        words = (f"{abs(gap):.1f} points {'above' if gap > 0 else 'below'}" if round(abs(gap), 1) else
                 "level with")
        title = f"{group_name(focus)}: adaptive ends {words} the best fixed C"
    fig.update_xaxes(title_text="Training round", range=[0, steps[-1] + 3])
    fig.update_yaxes(title_text="Validation accuracy (%)",
                     range=[0, max(s.max() for _, s, *_ in series) * 1.1])
    finish(fig, title, 520, "rounds", margin=dict(l=80, r=30, t=150, b=80),
           updatemenus=play_buttons([f.name for f in fig.frames], str(int(steps[-1])), 250, 1.03),
           legend=dict(orientation="h", x=1, xanchor="right", y=1.12))
    shown = c == best_c or any(n.startswith("fixed at") for n, *_ in series)
    note = "" if shown else f" There is no fixed run at C = {c:g}x for this noise level."
    st.caption(f"Mean over seeds. This chart uses validation accuracy, so it differs from the bars.{note}")


def tab_adaptive(runs, table, c, focus):
    levels = {"No noise (z = 0)": 0.0, "With noise (z = 0.5)": 0.5}
    z = levels[st.radio("Noise", list(levels), horizontal=True, key="adaptive_z",
        help="Adaptive clipping changes C during training so that about half of the updates are cut.")]
    both = adaptive_bars(pick(table, rule="fixed", z=z), pick(table, rule="adaptive", z=z), focus)
    if both is not None:
        rounds_animation(round_curves(runs, str(DATA / "logs")), both, c, z, focus)


# --- page
def main():
    st.set_page_config(page_title="Non-IID and Fixed Clipping", layout="wide")
    st.markdown("""<style>
        .block-container { padding-top: 2.2rem; }
        h2 { font-size: 1.8rem !important; padding: 0 0 0.2rem 0 !important; }
        button[data-baseweb="tab"] p, [data-testid="stTab"] p { font-size: 1.3rem !important; }
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
            font-size: 0.95rem !important; color: #404040 !important; opacity: 1 !important; }
    </style>""", unsafe_allow_html=True)
    st.header("Different clients get cut more and the bias grows, but accuracy drops very little.", anchor=False)
    st.caption("Does Non-IID Data Break Fixed Clipping? A Study of Clipping Bias in DP-FedAvg. The sentence above "
               "is about alpha 0.1 vs 100, no noise, C = 1.25x. A much smaller C costs both groups more.")
    path = DATA / "all_runs_summary.csv"
    runs = load_runs(str(path)) if path.exists() else pd.DataFrame()
    table = summarise(runs)
    if empty(table):
        return
    values = sorted(pick(table, rule="fixed", z=0)["c_mult"].unique())
    others = sorted(a for a in table["alpha"].unique() if a != SIMILAR)
    if empty(values) or empty(others):
        return
    left, middle, right, help_col = st.columns([4.2, 1.6, 4, 0.7], vertical_alignment="bottom")
    other = middle.selectbox("Different means alpha", others, format_func=lambda a: f"{a:g}", key="other")
    labels = {"similar": f"Similar clients (alpha {SIMILAR:g})",
              "different": f"Different clients (alpha {other:g})"}
    kind = left.radio("Data type (highlighted on charts)", list(labels), index=1, format_func=labels.get,
                      horizontal=True)
    c = right.select_slider("Clipping limit C (multiple of base norm)", values, key="c",
                            value=1.25 if 1.25 in values else values[0], format_func=lambda v: f"{v:g}x",
                            help="The longest update the server accepts. Longer updates are cut to C.")
    with help_col.popover("?"):
        st.markdown("**alpha**: how alike client data is. Small alpha means more different clients.\n\n"
                    "**C**: the length limit for an update, as a multiple of the base norm "
                    "(median update size without clipping, alpha 100).\n\n"
                    "**Cut share**: share of client updates longer than C.\n\n"
                    "**Bias**: gap between the clipped and true average, divided by the true average's size.")
    focus = SIMILAR if kind == "similar" else other
    first, second, third = st.tabs(["Clipping", "With noise", "Adaptive"])
    with first:
        tab_clipping(runs, table, c, other, focus)
    with second:
        tab_noise(table, c, focus)
    with third:
        tab_adaptive(runs, table, c, focus)


main()
