"""Rebuild the five vector figures from the replay design and verified evidence."""
from argparse import ArgumentParser
import importlib.util
import json
from pathlib import Path
import re

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


WIDTH_MM = 165
DIAGRAM_UNITS = 17.4
INK = "#192836"
MUTED = "#516374"
RULE = "#CDD8E0"
PALE = "#F2F6F8"
WHITE = "#FFFFFF"
BLUE = "#246188"
SKY = "#E7F2F8"
ORANGE = "#9F4A1C"
PEACH = "#FCF0E7"
TEAL = "#166C60"
MINT = "#ECF6F2"
NEUTRAL = "#607486"

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.6,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": RULE,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "pdf.compression": 6,
    "svg.fonttype": "none",
    "svg.hashsalt": "tape-aligned-replay",
    "mathtext.fontset": "dejavusans",
    "savefig.facecolor": WHITE,
}

METHODS = (
    ("exact", "Exact repeat", NEUTRAL, "o"),
    ("cyc", "Cyclic", BLUE, "s"),
    ("single", "Single-target", ORANGE, "^"),
)


def read_json(evidence, relative):
    return json.loads((evidence / relative).read_text(encoding="utf-8"))


def figure(height_mm):
    return plt.figure(figsize=(WIDTH_MM / 25.4, height_mm / 25.4))


def diagram(height_mm):
    fig = figure(height_mm)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, DIAGRAM_UNITS), ylim=(0, height_mm / 10))
    ax.set_axis_off()
    return fig, ax


def arrow(ax, x0, y0, x1, y1, color=MUTED):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10,
                                 linewidth=0.9, shrinkA=0, shrinkB=0, color=color, zorder=3))


def line(ax, x0, x1, y, color=RULE):
    ax.plot([x0, x1], [y, y], color=color, linewidth=0.72, zorder=0)


def box(ax, x, y, w, h, *, fill=WHITE, edge=RULE, linestyle="-", linewidth=0.7, rounding=0.08):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                           edgecolor=edge, facecolor=fill, linewidth=linewidth,
                           linestyle=linestyle, zorder=1)
    ax.add_patch(patch)
    return patch


def label(ax, x, y, text, *, size=8.6, color=INK, weight="normal", align="left"):
    return ax.text(x, y, text, ha=align, va="center", fontsize=size,
                   color=color, fontweight=weight, zorder=5)


def motivation(evidence):
    data = read_json(evidence, "metal/results/followup/fresh-verified.json")
    case = next(row for row in data["cases"] if row["question"] == "GSM8K-test-0437" and row["batch"] == 0)
    shared, isolated = (case["views"][key] for key in ("shared", "isolated"))
    changed = [i for i, labels in enumerate(zip(shared["labels"], isolated["labels"])) if labels[0] != labels[1]]
    assert changed == [3]
    assert case["arm_repetitions"] == 2 and case["stable"] and case["case_supported_exact"]
    assert shared["state"]["state"] == "wrong_release" and isolated["state"]["state"] == "correct_release"
    assert shared["hits_by_slot"] == [0, 128, 128, 128, 128]
    assert isolated["hits_by_slot"] == [0, 0, 0, 0, 0]

    fig, ax = diagram(56)
    xs = (4.51, 6.18, 7.85, 9.52, 11.19)
    label(ax, 0.38, 5.22, "GSM8K 0437  /  batch 0", size=10.6, weight="bold")
    label(ax, 16.98, 5.22, "Two verified repeats per cache assignment", size=8.6,
          color=MUTED, align="right")
    line(ax, 0.37, 17.03, 4.83)
    for idx, x in enumerate(xs):
        label(ax, x, 4.36, f"Slot {idx + 1}", weight="bold" if idx in changed else "normal",
              color=ORANGE if idx in changed else MUTED, align="center")
    label(ax, 15.22, 4.36, "Strict vote", weight="bold", align="center")

    for data, title, y, accent, fill, outcome in (
        (shared, "Shared cache", 3.47, ORANGE, PEACH, "Incorrect release"),
        (isolated, "Isolated caches", 1.80, TEAL, MINT, "Correct release"),
    ):
        label(ax, 0.42, y + 0.02, title, weight="bold", size=9.8)
        label(ax, 0.42, y - 0.67, "Reused tokens", color=MUTED)
        for idx, (x, answer, hits) in enumerate(zip(xs, data["labels"], data["hits_by_slot"])):
            focal = idx in changed
            box(ax, x - 0.59, y - 0.33, 1.18, 0.66, fill=fill if focal else PALE,
                edge=accent if focal else RULE, linewidth=1.15 if focal else 0.7)
            label(ax, x, y, answer, size=11.1, color=accent if focal else INK,
                  weight="bold" if focal else "normal", align="center")
            label(ax, x, y - 0.67, str(hits), color=MUTED, align="center")
        arrow(ax, 12.03, y, 13.15, y)
        box(ax, 13.45, y - 0.55, 3.55, 1.10, fill=fill, edge=accent, linewidth=0.85)
        label(ax, 15.22, y + 0.17, outcome, size=8.5, color=accent, align="center")
        label(ax, 15.22, y - 0.22, data["state"]["answer"], size=12, color=accent,
              weight="bold", align="center")

    line(ax, 0.37, 17.03, 0.74)
    label(ax, 0.42, 0.42, "Prompt, seed tuple, and slot order held fixed", color=MUTED)
    label(ax, 16.98, 0.42, "Only slot 4 changes its parsed answer", color=ORANGE,
          weight="bold", align="right")
    return fig


def overview():
    """Two matched comparisons, one trace contract, two uses of the labels."""
    fig, ax = diagram(87)
    lane_centres = (4.36, 13.04)
    sources = (
        ("Configuration change", "APC off", "APC reset-on", "abc",
         "Compare two physical batches with the same tapes."),
        ("Companion replay", "Original batch", "Retain tape b", "pbq",
         "At fixed settings, assemble a same-slot reference."),
    )
    for centre, (title, original, followup, tapes, detail) in zip(lane_centres, sources):
        label(ax, centre, 8.22, title, size=10.4, weight="bold", align="center")
        for x, name, row in ((centre - 1.93, original, "abc"),
                             (centre + 1.93, followup, tapes)):
            label(ax, x, 7.58, name, size=8.6, align="center")
            for j, tape in enumerate(row):
                cell = x + (j - 1) * 0.91
                retained = tape == "abc"[j] and tapes[j] == tape
                box(ax, cell - 0.38, 6.58, 0.76, 0.64,
                    fill=SKY if retained else WHITE, edge=BLUE if retained else RULE,
                    linewidth=1.05 if retained else 0.75)
                label(ax, cell, 6.9, tape, align="center", size=9.6,
                      color=BLUE if retained else INK, weight="bold" if retained else "normal")
        arrow(ax, centre - 0.46, 6.9, centre + 0.46, 6.9)
        label(ax, centre, 6.10, detail, align="center", size=8.35)
        arrow(ax, centre, 5.79, centre, 5.30)
    ax.plot([8.70, 8.70], [6.00, 8.48], color=RULE, linewidth=0.72)

    box(ax, 0.35, 4.49, 16.70, 0.74, fill=INK, edge=INK)
    label(ax, 8.70, 4.86, "Verify the request, slot and tape for every compared output",
          color=WHITE, weight="bold", size=9.1, align="center")
    stages = (
        (2.98, "Terminal records", "Tokens, text and stop state"),
        (8.70, "Parsed labels", "d = number of changed labels"),
        (14.42, "Decisions", "Released answer or abstention"),
    )
    for centre, title, detail in stages:
        label(ax, centre, 3.91, title, weight="bold", size=9.3, align="center")
        label(ax, centre, 3.38, detail, size=8.6, color=MUTED, align="center")
    arrow(ax, 5.28, 3.68, 6.34, 3.68)
    arrow(ax, 11.06, 3.68, 12.12, 3.68)

    # The branch depends on the number of label changes, even if the two votes agree.
    label(ax, 8.70, 2.66, "Offline voter tests", weight="bold", size=8.6, align="center")
    line(ax, lane_centres[0], 7.12, 2.66, color=MUTED)
    line(ax, 10.28, lane_centres[1], 2.66, color=MUTED)
    for centre in lane_centres:
        arrow(ax, centre, 2.66, centre, 2.31)
    checks = (
        ("Minimum decision certificate", "Fix the fewest slot values needed to preserve",
         "one endpoint decision in every remaining mixture."),
        ("Additional voter inputs", "Two or more differing slots (d ≥ 2) yield new",
         "mixtures. Otherwise the endpoints suffice."),
    )
    for centre, (title, first, second) in zip(lane_centres, checks):
        box(ax, centre - 4.01, 0.30, 8.02, 1.93, fill=PALE, edge=RULE)
        label(ax, centre, 1.84, title, size=9.4, weight="bold", color=BLUE, align="center")
        label(ax, centre, 1.27, first, size=8.6, align="center")
        label(ax, centre, 0.80, second, size=8.6, align="center")
    return fig


def method():
    fig, ax = diagram(73)
    stage_title = (
        (0.4, "a", "Original schedule"),
        (6.1, "b", "Cyclic donor schedule"),
        (12.2, "c", "Reference assembly"),
    )
    for x, panel, title in stage_title:
        label(ax, x, 6.84, panel, size=10.5, weight="bold")
        label(ax, x + 0.43, 6.84, title, size=10.1, weight="bold")
    label(ax, 0.4, 6.22, "Three physical calls", color=MUTED)
    label(ax, 6.1, 6.22, "Three physical calls", color=MUTED)
    label(ax, 12.2, 6.22, "Select one output per donor", color=MUTED)

    row_ys = (4.89, 4.12, 3.35)
    orig_xs = (2.10, 3.29, 4.48)
    donor_xs = (8.01, 9.20, 10.39)
    left_anchor = set()
    moved_anchor = set()
    for columns, row_label_x, is_donor in ((orig_xs, 0.40, False), (donor_xs, 6.10, True)):
        for j, x in enumerate(columns):
            label(ax, x, 5.54, f"Slot {j}", color=MUTED, align="center")
        for row, y in enumerate(row_ys):
            row_id = f"Donor {row}" if is_donor else f"Row {row}"
            label(ax, row_label_x, y, row_id, weight="bold" if not is_donor and row == 0 else "normal")
            for j, x in enumerate(columns):
                src_row = (row - j) % len(columns) if is_donor else row
                retained = src_row == 0
                if retained:
                    (moved_anchor if is_donor else left_anchor).add((row, j))
                if src_row == 0:
                    fill = SKY
                elif src_row == 1:
                    fill = PALE
                else:
                    fill = WHITE
                box(ax, x - 0.505, y - 0.265, 1.01, 0.53,
                    fill=fill, edge=BLUE if retained else RULE, linewidth=1.02 if retained else 0.68)
                label(ax, x, y, f"U[{src_row},{j}]", size=9.1,
                      color=BLUE if retained else INK, align="center")
    assert left_anchor == {(0, 0), (0, 1), (0, 2)}
    assert moved_anchor == {(0, 0), (1, 1), (2, 2)}

    arrow(ax, 5.16, 4.12, 5.82, 4.12)
    arrow(ax, 11.04, 4.12, 11.88, 4.12)
    label(ax, 12.2, 5.54, "Reference for row 0", weight="bold")
    for j, x in enumerate((13.03, 14.63, 16.23)):
        label(ax, x, 4.98, f"Slot {j}", color=MUTED, align="center")
        box(ax, x - 0.61, 3.84, 1.22, 0.56, fill=SKY, edge=BLUE, linewidth=1.02)
        label(ax, x, 4.12, f"R[{j},{j}]", size=9.1, color=BLUE, align="center")
        label(ax, x, 3.37, f"Donor {j}", color=MUTED, align="center")
    label(ax, 0.44, 2.62, "Outlined cells follow the three tapes of original row 0", color=BLUE)
    label(ax, 12.22, 2.62, "Assembled vector", color=BLUE)

    box(ax, 0.36, 0.55, 16.68, 1.41, fill=PALE, edge=RULE)
    label(ax, 0.68, 1.50, "Aligned inputs", weight="bold")
    label(ax, 0.68, 0.92, "Original row 0 and its reference", color=MUTED, size=8.8)
    arrow(ax, 5.07, 1.24, 5.72, 1.24)
    label(ax, 6.03, 1.50, "Compare slot outputs", weight="bold")
    label(ax, 6.03, 0.92, "Terminal tokens and parsed labels", color=MUTED)
    arrow(ax, 11.02, 1.24, 11.67, 1.24)
    label(ax, 11.98, 1.50, "Apply the same voter", weight="bold")
    label(ax, 11.98, 0.92, "Record both release actions", color=MUTED)
    return fig


def budget_row(ax, y, name, color, marker, counts):
    ax.plot(0.16, y, marker=marker, markersize=5.15, color=color, linestyle="none")
    label(ax, 0.44, y, name, color=INK, size=8.55)

    for (count, denominator), x in zip(counts, (3.61, 6.09)):
        value = f"{count}/{denominator:,}"
        label(ax, x, y + 0.10, value, color=color if count else MUTED,
              weight="bold" if count else "normal", align="center", size=9.3)
        # One common rate scale for both panels and both outcomes.
        proportion = count / denominator
        assert 0 <= proportion <= .02
        y0, x0, width = y - .255, x - .75, 1.5
        ax.plot([x0, x0 + width], [y0, y0], color=RULE, linewidth=0.8)
        for tick in (0, .5, 1):
            ax.plot([x0 + width*tick] * 2, [y0-.059, y0+.059], color=MUTED, lw=.52)
        ax.plot(x0 + width * proportion/.02, y0, marker=marker,
                markersize=3.8, color=color, linestyle="none", zorder=3)


def equal_budget(evidence):
    raw = read_json(evidence, "metal/results/summary.json")
    fig = figure(84)
    grid = fig.add_gridspec(1, 2, left=0.04, right=0.978, top=0.956, bottom=0.168, wspace=0.12)
    titles = (("a", "Common anchors", "Same preselected anchor per question"),
              ("b", "All anchors reached", "All references available to each method"))
    for col, (panel, title, subtitle) in enumerate(titles):
        ax = fig.add_subplot(grid[0, col])
        ax.set_label(panel)
        ax.set(xlim=(0, 7.15), ylim=(0, 8.67))
        ax.set_axis_off()
        label(ax, 0.01, 8.39, panel, size=10.5, weight="bold")
        label(ax, 0.40, 8.39, title, size=10.3, weight="bold")
        label(ax, 0.01, 7.77, subtitle, color=MUTED)
        line(ax, 0.02, 7.09, 7.30)
        label(ax, 3.61, 6.96, "Terminal changes", weight="bold", align="center", size=8.4)
        label(ax, 6.09, 6.96, "Vote changes", weight="bold", align="center", size=8.4)

        for (profile, profile_title), band_y in zip((("off", "APC off"), ("reset", "APC reset-on")), (6.33, 3.09)):
            ax.add_patch(Rectangle((0.01, band_y - 0.230), 7.04, 0.46,
                                   edgecolor="none", facecolor=PALE, zorder=0))
            label(ax, 0.12, band_y, profile_title, weight="bold", size=8.45)
            for offset, (method_key, method_name, color, marker) in zip((0.78, 1.55, 2.32), METHODS):
                row = (raw["common_opportunity"][profile]["methods"][method_key] if col == 0
                       else raw["tests"][f"jss_{method_key}_{profile}"])
                votes = row["observed"]
                assert votes == (50 if col == 0 or method_key == "single" else 250)
                assert row["unknown"] == 0 and row["terminal_opportunities"] == 5 * votes
                budget_row(ax, band_y - offset, method_name, color, marker,
                           ((row["terminal_changes"], row["terminal_opportunities"]),
                            (row["decision_changes"], votes)))
    fig.text(0.04, 0.105, "Each scale runs from 0% to 2%, with a tick at 1%.", fontsize=8.7, fontweight="bold")
    fig.text(0.04, 0.055, "Five calls per question and method. Fractions give changed candidates or votes over all comparisons.",
             color=MUTED, fontsize=8.5)
    return fig


def series(ax, values, color, marker, linestyle):
    xs, ys = zip(*values)
    ax.plot(xs, ys, color=color, marker=marker, linestyle=linestyle, linewidth=1.35,
            markersize=4.7, markerfacecolor="none", markeredgewidth=1.05, clip_on=False)


def coverage_axes(ax, panel, title, ylabel, xmax, ymax, xticks, yticks):
    ax.set_label(panel)
    ax.set(xlim=(0, xmax), ylim=(0, ymax), xticks=xticks, yticks=yticks,
           xlabel="Additional voter inputs executed", ylabel=ylabel)
    ax.tick_params(axis="both", width=0.65, length=2.6, pad=2.4)
    ax.grid(axis="y", color=RULE, linewidth=0.6, alpha=0.66)
    ax.set_axisbelow(True)
    ax.text(-0.125, 1.34, panel, transform=ax.transAxes, fontsize=10.5,
            fontweight="bold", va="bottom")
    ax.text(0.0, 1.34, title, transform=ax.transAxes, fontsize=9.6,
            fontweight="bold", va="bottom")


def offline_coverage(evidence):
    data = read_json(evidence, "voter/prospective/apc/results.json")["experiments"]
    study = [row for row in data if row["stratum"] == "APC-50-off-reset"]
    baseline = next(row for row in study if row["extra_budget_per_pair"] == "0"
                    and row["test_selection"] == "endpoint_only")
    assert baseline["actual_unique_calls"] == 745 and baseline["mutant_pair_detections"] == 1201

    observed = read_json(evidence, "voter/inspect-ai/prospective-results.json")
    repair = observed["results"]["grade_projected"]
    assert repair["pairs"] == 500 and repair["with_differences_any_mix"] == 56
    assert repair["with_differences_at_endpoint"] == 52
    inspect_curves = repair["coverage"]
    inspect_base = inspect_curves["endpoint_only"]["2"]
    assert inspect_base["voter_inputs"] == 631 and inspect_base["detected_pairs"] == 52

    fig = figure(95)
    grid = fig.add_gridspec(1, 2, left=0.115, right=0.966, top=0.757, bottom=0.365, wspace=0.47)
    left, right = [fig.add_subplot(grid[0, index]) for index in range(2)]
    coverage_axes(left, "a", "Artificial voter variants", "Additional pair–variant hits",
                  336, 96, (0, 100, 200, 300), (0, 20, 40, 60, 80))
    coverage_axes(right, "b", "Historical Inspect change", "Additional grade pairs",
                  87, 4.75, (0, 20, 40, 60, 80), (0, 1, 2, 3, 4))

    for key, color, marker, linestyle in (
        ("first_change", NEUTRAL, "o", ":"),
        ("minimum_certificate", BLUE, "s", "-"),
        ("greedy_coverage", ORANGE, "^", "--"),
    ):
        selected = sorted((row for row in study if row["test_selection"] == key),
                          key=lambda row: int(row["extra_budget_per_pair"]))
        curve = [(row["actual_unique_calls"] - baseline["actual_unique_calls"],
                  row["endpoint_escape_pair_detections"]) for row in selected]
        series(left, curve, color, marker, linestyle)
    exhaustive = next(row for row in study if row["test_selection"] == "exhaustive")
    assert (exhaustive["actual_unique_calls"], exhaustive["endpoint_escape_pair_detections"]) == (1065, 88)
    left.scatter([exhaustive["actual_unique_calls"] - baseline["actual_unique_calls"]],
                 [exhaustive["endpoint_escape_pair_detections"]],
                 marker="D", color=INK, s=18, zorder=5, linewidth=0, clip_on=False)

    for key, color, marker, linestyle in (
        ("nearest_endpoints", NEUTRAL, "o", ":"),
        ("certificate_then_margin", BLUE, "s", "-"),
        ("threshold_margin", ORANGE, "^", "--"),
    ):
        selected = [row for _, row in sorted(inspect_curves[key].items(), key=lambda row: int(row[0]))]
        curve = [(row["voter_inputs"] - inspect_base["voter_inputs"],
                  row["detected_pairs"] - inspect_base["detected_pairs"]) for row in selected]
        series(right, curve, color, marker, linestyle)

    for axis, entries in [
        (left, ["First changed slot", "Minimum pins then coverage", "Greedy coverage", "Exhaustive"]),
        (right, ["Nearest endpoint", "Minimum pins then margin", "Majority margin"]),
    ]:
        keys = [(NEUTRAL, "o", ":"), (BLUE, "s", "-"), (ORANGE, "^", "--"), (INK, "D", "none")]
        handles = [Line2D([0], [0], color=color, marker=marker, linestyle=style, linewidth=1.2,
                          markersize=4.3, markerfacecolor=WHITE if marker != "D" else INK,
                          markeredgewidth=1.05, label=name)
                   for (color, marker, style), name in zip(keys, entries)]
        axis.legend(handles=handles, loc="upper left", bbox_to_anchor=(-.04, -.375),
                    handletextpad=.6, borderaxespad=0, labelspacing=.34,
                    fontsize=8.2, frameon=False)
    left.text(0.0, 1.18, "Baseline  1,201 at 745 inputs", transform=left.transAxes,
              fontsize=8.2, color=MUTED)
    right.text(0.0, 1.18, "Baseline  52 at 631 inputs", transform=right.transAxes,
               fontsize=8.2, color=MUTED)
    return fig


def load_alignment(qa_scripts):
    spec = importlib.util.spec_from_file_location("panel_alignment", qa_scripts / "audit_panel_alignment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.require_matplotlib_panel_alignment


def save_editable_svg(fig, destination):
    """Keep preview text in native viewBox units, with no external DTD."""
    fig.savefig(destination, metadata={"Date": None})
    document = destination.read_text(encoding="utf-8")
    document = re.sub(r'<!DOCTYPE svg PUBLIC [^>]+>\s*', '', document)
    # In Matplotlib's viewBox one user unit corresponds to one PDF point.
    document = re.sub(r'<text style="([^"]*?)font-size: ([\d.]+)px; ',
                      r'<text font-size="\2" style="\1', document)
    destination.write_text(document, encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--evidence", type=Path, default=here.parent / "data")
    parser.add_argument("--output", type=Path, default=here.parent / "rebuilt-figures")
    parser.add_argument("--qa-scripts", type=Path)
    parser.add_argument("--qa-dir", type=Path, help="Optional directory for alignment receipts and inspection PNGs")
    args = parser.parse_args()
    if args.qa_scripts is not None and args.qa_dir is None:
        parser.error("--qa-scripts requires --qa-dir")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.qa_dir is not None:
        args.qa_dir.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment = load_alignment(args.qa_scripts) if args.qa_scripts is not None else None

    with mpl.rc_context(STYLE):
        figures = (
            ("motivation", motivation(args.evidence)),
            ("overview", overview()),
            ("method", method()),
            ("equal_budget", equal_budget(args.evidence)),
            ("offline_coverage", offline_coverage(args.evidence)),
        )
        for name, fig in figures:
            fig.canvas.draw()
            if require_matplotlib_panel_alignment is not None and len(fig.axes) > 1:
                require_matplotlib_panel_alignment(fig, strict=True, json_out=args.qa_dir / f"{name}.alignment.json")
            fig.savefig(args.output / f"{name}.pdf", metadata={"Creator": "Matplotlib", "CreationDate": None})
            if args.qa_dir is not None:
                save_editable_svg(fig, args.qa_dir / f"{name}.svg")
                fig.savefig(args.qa_dir / f"{name}.png", dpi=300)
            plt.close(fig)


if __name__ == "__main__":
    main()
