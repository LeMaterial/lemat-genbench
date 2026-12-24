"""Self-contained HTML report of ``scripts/sun_study.py score`` output.

python scripts/sun_study_report.py OUT   # OUT/scores.json -> OUT/report.html
"""

import html
import json
import math
import sys
from pathlib import Path

# The variants the report leads with; the full list is in the variant table.
KEY = ["SUN", "SUN v2 (proposed)", "relaxed SUN, new prototype", "MSUN"]
PANELS = ["SUN", "SUN v2 (proposed)", "relaxed SUN, new prototype"]
DEFINITIONS = {
    "SUN": "Benchmark today: mean unrelaxed E<sub>hull</sub> &le; 0 over ORB, MACE, UMA; unique in the stable set; novel vs LeMat-Bulk (StructureMatcher ltol 0.1).",
    "MSUN": "Benchmark today: 0 &lt; E<sub>hull</sub> &le; 0.1 eV/atom, unique, novel.",
    "SUN, matcher recomputed": "SUN with novelty recomputed here (reproduction check).",
    "SUN, >=2 elements": "SUN without elemental phases (single-element loophole).",
    "SUN, dense hull": "SUN restricted to chemical systems with &ge; 12 reference hull phases (Prakash et al.).",
    "SUN, 2/3 MLIPs": "Stable on at least two of the three MLIPs.",
    "SUN, 3/3 MLIPs": "Stable on all three MLIPs.",
    "SUN, 10 meV margin": "Mean E<sub>hull</sub> &le; &minus;10 meV/atom, i.e. below the hull by more than the MLIPs' typical disagreement.",
    "relaxed SUN": "E<sub>hull</sub> of the MLIP-relaxed structure; novelty and uniqueness on the relaxed structure.",
    "relaxed MSUN": "Relaxed analogue of MSUN.",
    "relaxed SUN, 3/3 MLIPs": "Relaxed SUN, stable on all three MLIPs.",
    "relaxed SUN, discovery hull": "Relaxed SUN against references plus the run's own other structures (GNoME; Szymanski &amp; Bartel).",
    "S.S.U.N. (relaxed, sg > 1)": "Relaxed SUN with a space group above P1 at symprec 0.1 (Kazeev et al.).",
    "relaxed SUN, disorder-aware novel": "Relaxed SUN that is also novel under MatterGen's disorder-aware matcher.",
    "SUN v2 (proposed)": "The proposed headline: on the relaxed structures, each unique novel structure counts &Phi;(&minus;E<sub>hull</sub>/30 meV), the chance it is on the hull given MLIP error; novel and unique under the disorder-aware matcher too; any number of elements.",
    "SUN v2, >= 2 elements": "SUN v2 without single-element structures (the rule it no longer has).",
    "SUN v2, plausibility guards": "SUN v2 with no credit where the mean relaxed E<sub>hull</sub> is below &minus;0.1 eV/atom or the three MLIPs disagree by more than 0.1 eV/atom, for any number of elements (coded, off by default).",
    "SUN v2, sigma 20 meV": "SUN v2 with a 20 meV/atom error width.",
    "SUN v2, sigma 50 meV": "SUN v2 with a 50 meV/atom error width.",
    "SUN v2, <= 4 elements": "SUN v2 counting only compositions with at most four elements (many-element diagnostic).",
    "SUN v2, hard cut": "SUN v2 with a hard relaxed E<sub>hull</sub> &le; 0 cut instead of the soft weight.",
    "SUN v2 + ½ MSUN v2": "SUN v2 plus half of its metastable analogue (0 &lt; relaxed E<sub>hull</sub> &le; 0.1 eV/atom, same guards), as in the v2 protocol's yield.",
    "SUN v2, still matches input": "SUN v2 whose relaxed structure still matches the uploaded one, so the credit goes to the model rather than the MLIP.",
    "relaxed SUN, ORB+UMA mean": "Relaxed SUN with MACE left out of the mean E<sub>hull</sub> (diagnostic).",
    "relaxed SUN, relaxed references": "Relaxed SUN against hulls whose references were relaxed by the same MLIP for 50 steps too, so both sides of E<sub>hull</sub> sit at that MLIP's minimum.",
    "SUN v2, relaxed references": "SUN v2 against the relaxed-reference hulls.",
    "SUN v2, hard cut, relaxed references": "Hard-cut SUN v2 against the relaxed-reference hulls.",
    "relaxed SUN, 150 steps both sides": "Relaxed SUN with references and step-capped candidates relaxed for up to 150 steps, the v2 protocol's cap.",
    "relaxed SUN, new prototype": "Relaxed SUN whose Wyckoff prototype (space group + per-element Wyckoff letters) is absent from LeMat-Bulk.",
    "relaxed SUN, new template": "Relaxed SUN whose element-agnostic Wyckoff template is absent from LeMat-Bulk.",
    "soft SUN (cS, relaxed)": "Sum of continuous stability cS = 1 &minus; E<sub>hull</sub>/0.43 over unique novel structures (Negishi et al.).",
    "relaxed SUN, all guards": "Every guard stacked: relaxed; discovery hull with mean &le; 0 and &ge; 2/3 MLIPs; novel under the benchmark and disorder-aware matchers; sg &gt; 1.",
}
LITERATURE = (
    ("Prakash et al., arXiv:2610.03880", "Minimum element counts and sparse-hull diagnostics"),
    ("Zeni et al., Nature 2025", "Disorder-aware novelty"),
    ("Szymanski &amp; Bartel, Mater. Horiz. 2025", "Discovery hulls and prototype novelty"),
    ("Kazeev et al., ICML 2025", "S.S.U.N. and Wyckoff-template novelty"),
    ("Negishi, Park, Mastej &amp; Walsh, MLST 2026", "Continuous stability"),
    ("Matbench Discovery, Nat. Mach. Intell. 2025", "Errors near the stability threshold"),
    ("LeMaterial material-hasher", "Hash-based uniqueness and novelty"),
    ("Negishi &amp; Walsh, arXiv:2606.23166", "Substitution-aware novelty"),
    ("Widdowson &amp; Kurlin, Sci. Rep. 2025; arXiv:2610.13885", "Continuous geometric novelty"),
    ("Hagemann et al., arXiv:2512.09514, 2607.28776", "Transport-based novelty"),
    ("Schlesinger et al., arXiv:2512.21227", "Synthesizability and phonon stability"),
)

CSS = """
:root { --surface:#fcfcfb; --page:#f9f9f7; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781; --grid:#e1e0d9;
        --axis:#c3c2b7; --s1:#2a78d6; --s2:#eb6834; --gray:#b5b3ab; color-scheme:light; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
        --surface:#1a1a19; --page:#0d0d0d; --ink:#f0efec; --ink2:#c3c2b7; --muted:#898781; --grid:#2c2c2a;
        --axis:#383835; --s1:#3987e5; --s2:#d95926; --gray:#5c5b56; color-scheme:dark; } }
:root[data-theme="dark"] { --surface:#1a1a19; --page:#0d0d0d; --ink:#f0efec; --ink2:#c3c2b7; --muted:#898781;
        --grid:#2c2c2a; --axis:#383835; --s1:#3987e5; --s2:#d95926; --gray:#5c5b56; color-scheme:dark; }
body { background:var(--page); color:var(--ink); }
.card { background:var(--surface); }
.ink2 { color:var(--ink2); } .muted { color:var(--muted); }
th, td { border-bottom:1px solid var(--grid); }
#tip { position:fixed; pointer-events:none; background:var(--surface); color:var(--ink); border:1px solid var(--axis);
       border-radius:6px; padding:6px 8px; font-size:12px; display:none; z-index:10; max-width:320px; }
svg text { fill:var(--ink2); font-size:11px; }
"""

JS = """
const tip = document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el => {
  el.addEventListener('mousemove', e => { tip.innerHTML = el.dataset.tip; tip.style.display = 'block';
    tip.style.left = Math.min(e.clientX + 12, innerWidth - 330) + 'px'; tip.style.top = (e.clientY + 12) + 'px'; });
  el.addEventListener('mouseleave', () => tip.style.display = 'none');
});
"""


def per_k(rate):
    return 1000 * rate


def dot_panel(runs, order, variant, width=300, row=22):
    """Rate per 1000 submitted structures with its 95% bootstrap interval, one row per run."""
    left, right, top = 130, 16, 24
    h = top + row * len(order) + 24
    hi = max(per_k(runs[r]["ci"][variant][1]) for r in order) or 1

    def x(v):
        return left + (width - left - right) * v / hi

    out = [
        f'<svg viewBox="0 0 {width} {h}" class="w-full" role="img" aria-label="{html.escape(variant)} per 1000 structures">',
        f'<text x="{left}" y="14" style="fill:var(--ink);font-weight:600">{html.escape(variant)}</text>',
    ]
    for k in range(5):
        v = hi * k / 4
        out.append(
            f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top - 4}" y2="{h - 20}" stroke="var(--grid)" stroke-width="1"/>'
            f'<text x="{x(v):.1f}" y="{h - 6}" text-anchor="middle">{v:.0f}</text>'
        )
    for i, r in enumerate(order):
        y = top + row * i + row / 2
        lo, up = (per_k(c) for c in runs[r]["ci"][variant])
        v = per_k(runs[r]["rate"][variant])
        color = "var(--gray)" if not runs[r]["ranked"] else "var(--s1)"
        tip = (
            f"<b>{html.escape(r)}</b><br>{html.escape(variant)}: {runs[r]['count'][variant]:.0f} of {runs[r]['n']}"
            f"<br>{v:.1f} per 1000 (95% CI {lo:.1f}&ndash;{up:.1f})"
        )
        out.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{html.escape(r[:20])}</text>'
            f'<g data-tip="{html.escape(tip)}"><rect x="{left}" y="{y - row / 2:.1f}" width="{width - left - right}" height="{row}" fill="transparent"/>'
            f'<line x1="{x(lo):.1f}" x2="{x(up):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="2" stroke-linecap="round"/>'
            f'<circle cx="{x(v):.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="var(--surface)" stroke-width="2"/></g>'
        )
    out.append(
        f'<text x="{left}" y="{h - 6}" text-anchor="start" class="muted" dx="-4"></text></svg>'
    )
    return "".join(out)


def gamed(runs):
    """Runs marked "gaming" in runs.json: submissions built to exploit the metric, never ranked."""
    return [r for r in runs if runs[r].get("gaming")]


def inflation(data, variants, width=1100, row=18):
    """Gaming runs' rate relative to the best ranked run, per variant (1 = matches the best real model)."""
    runs = data["runs"]
    present = gamed(runs)
    ranked = [r for r in runs if runs[r]["ranked"] and r not in present]
    vals = {
        g: [
            runs[g]["rate"][v] / max(max(runs[r]["rate"][v] for r in ranked), 1e-9)
            for v in variants
        ]
        for g in present
    }
    left, right, top = 220, 50, 10
    band = row * len(present) + 8
    h = top + band * len(variants) + 26
    hi = max(2, math.ceil(max(max(v) for v in vals.values())))

    def x(v):
        return left + (width - left - right) * v / hi

    out = [
        f'<svg viewBox="0 0 {width} {h}" class="w-full" role="img" aria-label="Gaming runs relative to the best model">'
    ]
    for k in range(int(hi) + 1):
        out.append(
            f'<line x1="{x(k):.1f}" x2="{x(k):.1f}" y1="{top}" y2="{h - 22}" stroke="var(--{"axis" if k == 1 else "grid"})" stroke-width="1"/>'
            f'<text x="{x(k):.1f}" y="{h - 8}" text-anchor="middle">{k}&times;</text>'
        )
    colors = {g: f"var(--s{i + 1})" for i, g in enumerate(present)}
    for j, v in enumerate(variants):
        y0 = top + band * j
        out.append(
            f'<text x="{left - 8}" y="{y0 + band / 2 + 3:.1f}" text-anchor="end">{html.escape(v)}</text>'
        )
        for i, g in enumerate(present):
            y = y0 + 4 + row * i
            val = vals[g][j]
            tip = (
                f"<b>{g}</b> on {html.escape(v)}: {val:.2f}&times; the best ranked run"
            )
            out.append(
                f'<g data-tip="{html.escape(tip)}"><rect x="{left}" y="{y:.1f}" width="{max(x(val) - left, 1):.1f}" height="{row - 6}" rx="3" fill="{colors[g]}"/>'
                f'<text x="{x(val) + 4:.1f}" y="{y + row / 2:.1f}">{val:.1f}&times;</text></g>'
            )
    out.append("</svg>")
    legend = " ".join(
        f'<span class="inline-flex items-center gap-1 mr-4"><span style="background:{colors[g]}" class="inline-block w-3 h-3 rounded-sm"></span>{g}</span>'
        for g in present
    )
    return f'<div class="text-sm ink2 mb-2">{legend}</div>' + "".join(out)


def lift(run):
    """Relaxed SUN over SUN, +1 smoothed so runs with no SUN stay finite."""
    return (run["count"]["relaxed SUN"] + 1) / (run["count"]["SUN"] + 1)


def relaxation_chart(runs, width=1100, height=380):
    """Per ranked run: how much relaxation raises SUN against how far its structures were from a minimum."""
    pts = sorted(
        (
            (
                runs[r]["diagnostics"]["median relaxation gain (eV/atom)"],
                lift(runs[r]),
                r,
            )
            for r in runs
            if runs[r]["ranked"]
        ),
        key=lambda p: -p[1],
    )
    left, right, top, bottom, lo, hi = 50, 200, 12, 42, -3.3, 0  # x in log10 eV/atom
    ymax = math.ceil(max(p[1] for p in pts))
    step = 1 if ymax <= 10 else 2

    def x(g):
        return left + (width - left - right) * (math.log10(max(g, 10**lo)) - lo) / (
            hi - lo
        )

    def y(v):
        return top + (height - top - bottom) * (1 - v / ymax)

    out = [
        f'<svg viewBox="0 0 {width} {height}" class="w-full" role="img" aria-label="Relaxation lift against relaxation gain">'
    ]
    for k in range(0, ymax + 1, step):
        out.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y(k):.1f}" y2="{y(k):.1f}" stroke="var(--{"axis" if k == 1 else "grid"})"/>'
            f'<text x="{left - 6}" y="{y(k) + 4:.1f}" text-anchor="end">{k}&times;</text>'
        )
    for e in range(math.ceil(lo), hi + 1):
        out.append(
            f'<text x="{x(10**e):.1f}" y="{height - bottom + 16}" text-anchor="middle">{10**e:g}</text>'
        )
    out.append(
        f'<text x="{(left + width - right) / 2}" y="{height - 6}" text-anchor="middle">median relaxation gain, eV/atom (log)</text>'
    )
    colors = {True: "var(--s1)", False: "var(--s2)", None: "var(--gray)"}
    placed = []
    for g, v, r in pts:
        cx, cy = x(g), y(v)
        run = runs[r]
        tip = (
            f"<b>{html.escape(r)}</b><br>SUN {run['count']['SUN']:.0f} &rarr; relaxed SUN {run['count']['relaxed SUN']:.0f}"
            f"<br>median relaxation gain {g:.3f} eV/atom"
        )
        out.append(
            f'<g data-tip="{html.escape(tip)}"><circle cx="{cx:.1f}" cy="{cy:.1f}" r="9" fill="transparent"/>'
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{colors[run["pre_relaxed"]]}" stroke="var(--surface)" stroke-width="2"/></g>'
        )
        if all(abs(cy - py) > 13 or abs(cx - px) > 140 for px, py in placed):
            placed.append((cx, cy))
            out.append(
                f'<text x="{cx + 9:.1f}" y="{cy + 4:.1f}">{html.escape(r[:20])}</text>'
            )
    out.append("</svg>")
    legend = " ".join(
        f'<span class="inline-flex items-center gap-1 mr-4"><span style="background:{c}" class="inline-block w-3 h-3 rounded-full"></span>{t}</span>'
        for c, t in [
            (colors[True], "declared pre-relaxed"),
            (colors[False], "declared not relaxed"),
            (colors[None], "not declared"),
        ]
    )
    return f'<div class="text-sm ink2 mb-2">{legend}</div>' + "".join(out)


def findings(data):
    """(title, body html) per finding, computed from the scores so they stay true as runs are added."""
    runs, rk = data["runs"], data["rankings"]
    real = [r for r in runs if runs[r]["ranked"]]
    gaming = gamed(runs)
    diag = {r: runs[r]["diagnostics"] for r in real}

    def total(v):
        return sum(runs[r]["count"][v] for r in real)

    def resolved(v, key="pairs_resolved_95"):
        return f"{rk[v][key]:.0%}"

    def tau(v):
        return f"{rk[v]['kendall_tau_vs_SUN']:+.2f}"

    def beat(v):
        best = max(runs[r]["rate"][v] for r in real)
        return " / ".join(f"{runs[g]['rate'][v] / best:.1f}&times;" for g in gaming)

    out = []
    n = len(real)
    out.append(
        (
            "Bootstrap rank resolution",
            f"At 2,500 structures, {resolved('SUN')} of the {n * (n - 1) // 2} pairs of ranked runs keep their SUN order in "
            f"&ge; 95% of bootstrap replicates; 10,000 structures gives {resolved('SUN', 'pairs_resolved_95_at_4x')}. "
        )
    )
    bias = data["relaxation_bias"]
    top = sorted(real, key=lambda r: -lift(runs[r]))[:2]
    kept = sum(
        diag[r]["relaxed SUN still matching its input"]
        * runs[r]["count"]["relaxed SUN"]
        for r in real
    ) / total("relaxed SUN")
    out.append(
        (
            "SUN and relaxation",
            f"Association between changes in SUN after relaxation and distance from a minimum "
            f"(Spearman &rho; = {bias['spearman']:.2f}, p = {bias['p']:.3f}, {n} ranked runs; chart below). "
            + "; ".join(
                f"{html.escape(r)}: {runs[r]['count']['SUN']:.0f} &rarr; {runs[r]['count']['relaxed SUN']:.0f}"
                for r in top
            )
            + f". {kept:.0%} of relaxed SUN still match the submitted structure at ltol 0.1.",
        )
    )
    if gaming:
        out.append(
            (
                "Scores for diagnostic runs",
                f"Relative to the best real model, {' / '.join(gaming)} score {beat('SUN')} on SUN, {beat('relaxed SUN')} "
                f"on relaxed SUN, and still {beat('relaxed SUN, all guards')} with every guard stacked. For new "
                f"prototypes the ratios are {beat('relaxed SUN, new prototype')}.",
            )
        )
    proto = "relaxed SUN, new prototype"
    lead = sorted(real, key=lambda r: -runs[r]["count"][proto])
    out.append(
        (
            "New-prototype SUN",
            f"{html.escape(lead[0])} leads with {runs[lead[0]]['count'][proto]:.0f} against {runs[lead[1]]['count'][proto]:.0f} "
            f"for {html.escape(lead[1])} (#{rk['SUN']['rank'][lead[0]]} on SUN today). It resolves "
            f"{resolved(proto)} of pairs, against {resolved('SUN')} for SUN.",
        )
    )
    guards = [
        ("SUN v2, plausibility guards", "SUN v2 (proposed)"),
        ("SUN, dense hull", "SUN"),
        ("relaxed SUN, discovery hull", "relaxed SUN"),
        ("relaxed SUN, disorder-aware novel", "relaxed SUN"),
    ]
    cut = [1 - total(g) / total(b) for g, b in guards]
    out.append(
        (
            "Effect of the guards",
            f"The plausibility guards, the dense-hull rule, the discovery hull and disorder-aware novelty remove "
            f"{min(cut):.0%}&ndash;{max(cut):.0%} of the SUN or relaxed SUN they apply to.",
        )
    )
    one = {
        m: sum(diag[r]["SUN with one MLIP only"][k] for r in real)
        for k, m in enumerate(["ORB", "MACE", "UMA"])  # sun_variants.MLIPS order
    }
    most, *rest = sorted(one, key=lambda m: -one[m])
    out.append(
        (
            f"{most} finds the most SUN",
            f"Scored with one MLIP at a time, {most} finds "
            + " and ".join(
                f"{one[most] / one[m]:.1f}&times; as many as {m}" for m in rest
            )
            + ". A 2-of-3 vote (the median of the three, not the mean) stops one MLIP's bias from deciding "
            f"borderline cases, at &tau; = {tau('SUN, 2/3 MLIPs')} with today's SUN.",
        )
    )
    margin, template = "SUN, 10 meV margin", "relaxed SUN, new template"
    out.append(
        (
            "Margins and templates",
            f"A 10 meV/atom margin keeps {total(margin) / total('SUN'):.0%} of SUN, resolves {resolved(margin)} of pairs, "
            f"and lets enumeration win by {beat(margin)}. "
            f"Template novelty leaves {total(template):.0f} structures across all ranked runs.",
        )
    )
    soft = "soft SUN (cS, relaxed)"
    out.append(
        (
            "mSUN and continuous stability",
            f"Resolved pairs (MSUN {resolved('MSUN')}, cS {resolved(soft)}), "
            f"rank agreement with SUN (&tau; {tau('MSUN')} and {tau(soft)}).",
        )
    )
    return out


def table(header, rows, numeric_from=1):
    th = "".join(
        f'<th class="px-2 py-1 {"text-right" if i >= numeric_from else "text-left"} font-medium ink2">{h}</th>'
        for i, h in enumerate(header)
    )
    body = "".join(
        "<tr>"
        + "".join(
            f'<td class="px-2 py-1 {"text-right tabular-nums" if i >= numeric_from else ""}">{c}</td>'
            for i, c in enumerate(r)
        )
        + "</tr>"
        for r in rows
    )
    return f'<div class="overflow-x-auto"><table class="w-full text-sm border-collapse"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def report(out):
    data = json.loads((out / "scores.json").read_text())
    runs, rk, names = data["runs"], data["rankings"], data["variants"]
    order = sorted(runs, key=lambda r: -runs[r]["rate"]["SUN"])
    ranked = [r for r in runs if runs[r]["ranked"]]
    board = []
    for r in order:
        cells = [
            html.escape(r)
            + ("" if runs[r]["ranked"] else ' <span class="muted">(gaming test)</span>')
        ]
        for v in KEY:
            c, (lo, hi) = runs[r]["count"][v], runs[r]["ci"][v]
            rank = rk[v]["rank"].get(r)
            cells.append(
                f'{c:.0f} <span class="muted">[{lo * runs[r]["n"]:.0f}&ndash;{hi * runs[r]["n"]:.0f}]</span>'
                + (f' <span class="ink2">#{rank}</span>' if rank else "")
            )
        board.append(cells)
    best = {
        v: max(runs[r]["rate"][v] for r in ranked if not runs[r].get("gaming")) for v in names
    }
    var_rows = []
    for v in names:
        tau, (tlo, thi) = rk[v]["kendall_tau_vs_SUN"], rk[v]["tau_ci"]
        gam = " / ".join(
            f"{runs[g]['rate'][v] / best[v]:.1f}&times;" if best[v] else "&ndash;"
            for g in gamed(runs)
        )
        var_rows.append(
            [
                f'<span title="{html.escape(DEFINITIONS.get(v, ""), quote=True)}">{html.escape(v)}</span>',
                f"{sum(runs[r]['count'][v] for r in ranked):.0f}",
                f"{tau:+.2f} [{tlo:+.2f}, {thi:+.2f}]",
                f"{rk[v]['pairs_resolved_95']:.0%}",
                f"{rk[v]['pairs_resolved_95_at_4x']:.0%}",
                gam,
            ]
        )
    diag_keys = list(next(iter(runs.values()))["diagnostics"])
    diag_rows = []
    for r in order:
        row = [
            html.escape(r),
            {True: "yes", False: "no"}.get(runs[r]["pre_relaxed"], "&ndash;"),
        ]
        for k in diag_keys:
            x = runs[r]["diagnostics"][k]
            if x is None:
                x = "&ndash;"
            elif isinstance(x, list):
                x = "/".join(map(str, x))
            elif isinstance(x, float):  # shares, except the energy column
                x = f"{x:.3f}" if "eV" in k else f"{x:.0%}"
            row.append(str(x))
        diag_rows.append(row)
    cards = "".join(
        f'<div class="card rounded-xl p-4"><h3 class="font-semibold mb-1">{t}</h3><div class="text-sm ink2 leading-relaxed">{b}</div></div>'
        for t, b in findings(data)
    )
    lit = table(
        ["Reference", "Method"],
        [list(x) for x in LITERATURE],
        numeric_from=9,
    )
    defs = "".join(
        f'<dt class="font-medium">{html.escape(k)}</dt><dd class="ink2 mb-2">{v}</dd>'
        for k, v in DEFINITIONS.items()
        if k in names
    )
    n_struct = sum(runs[r]["n"] for r in runs)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SUN metric study</title><script src="https://cdn.tailwindcss.com/3.4.17"></script><style>{CSS}</style></head>
<body class="px-4 py-8"><div id="tip"></div><main class="max-w-6xl mx-auto space-y-8">
<header><h1 class="text-2xl font-semibold">SUN metric study</h1>
<p class="ink2 mt-1">{len(runs)} runs, {n_struct:,} submitted structures, {len(names)} SUN variants, all rescored from the benchmark's own records
(no new MLIP calls). Counts are per run of ~2,500 structures; brackets are 95% bootstrap intervals over structures; #k is the rank among ranked runs.</p></header>
<section class="grid md:grid-cols-2 gap-4">{cards}</section>
<section class="card rounded-xl p-4"><h2 class="text-lg font-semibold mb-2">Scoreboard: today's SUN and the proposed columns</h2>{table(["Run"] + KEY, board)}</section>
<section class="card rounded-xl p-4"><h2 class="text-lg font-semibold mb-1">Per 1000 submitted structures</h2>
<p class="text-sm ink2 mb-3">Runs sorted by today's SUN. Gray: withheld gaming test. Hover a row for counts and intervals.</p>
<div class="grid md:grid-cols-3 gap-4">{"".join(dot_panel(runs, order, v) for v in PANELS)}</div></section>
<section class="card rounded-xl p-4"><h2 class="text-lg font-semibold mb-1">Which variants does gaming beat?</h2>
<p class="text-sm ink2 mb-3">Each gaming run's score divided by the best real model's score. Above 1&times; the gamed run wins.</p>{inflation(data, names)}</section>
<section class="card rounded-xl p-4"><h2 class="text-lg font-semibold mb-1">Relaxation and SUN</h2>
<p class="text-sm ink2 mb-3">Each ranked run: relaxed SUN &divide; SUN (+1 smoothed) against the median energy the benchmark's relaxation removes.</p>{relaxation_chart(runs)}</section>
<section class="card rounded-xl p-4"><h2 class="text-lg font-semibold mb-2">All variants</h2>
<p class="text-sm ink2 mb-3">Kendall &tau; is the rank agreement with today's SUN over the ranked runs (bootstrap interval). "Pairs resolved" is the share of run pairs whose order holds in &ge; 95% of bootstrap replicates; "at 10k" resamples 4&times; as many structures from each run, i.e. what 10,000 structures per submission would buy. Hover a name for its definition.</p>
{table(["Variant", "Total over ranked runs", "Kendall &tau; vs SUN", "Pairs resolved", "at 10k", " / ".join(gamed(runs)) + " vs best"], var_rows)}</section>
<section class="card rounded-xl p-4"><h2 class="text-lg font-semibold mb-2">Diagnostics</h2>{table(["Run", "Pre-relaxed"] + [html.escape(k) for k in diag_keys], diag_rows, numeric_from=2)}</section>
<section class="card rounded-xl p-4"><h2 class="text-lg font-semibold mb-2">Literature: what was tried</h2>{lit}</section>
<section class="card rounded-xl p-4"><h2 class="text-lg font-semibold mb-2">Definitions</h2><dl class="text-sm">{defs}</dl></section>
</main><script>{JS}</script></body></html>"""
    (out / "report.html").write_text(page)
    print("wrote", out / "report.html")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
