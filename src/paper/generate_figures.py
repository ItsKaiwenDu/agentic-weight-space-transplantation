"""Generate publication figures directly from verified D015 Project AWST JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "paper" / "figures"

# Colorblind-safe Okabe-Ito derived palette
C_BLUE = "#0072B2"
C_LIGHT_BLUE = "#89BEDC"
C_ORANGE = "#D55E00"
C_LIGHT_ORANGE = "#F2A574"
C_PURPLE = "#7E57C2"
C_LIGHT_PURPLE = "#B39DDB"
C_TEAL = "#009E73"
C_LIGHT_TEAL = "#7FD1B9"
C_AMBER = "#E69F00"
C_RED = "#B91C1C"
C_GRAY = "#5C6670"
C_LIGHT_GRAY = "#CBD2D9"
C_DARK = "#1F2933"


def _load_json(rel_path: str) -> dict:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "figure.titlesize": 12.0,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 300,
        }
    )


def _save_both(fig: plt.Figure, stem: str) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [png_path, pdf_path]


def _arm_val_metrics(val: dict, key: str) -> tuple[float, float]:
    if key in val["baselines"]:
        obj = val["baselines"][key]
    else:
        obj = val["arms"][key]
    return (
        obj["gsm8k_val"]["pass_at_1"] * 100.0,
        obj["synthetic_val"]["by_subskill"]["carry_add_sub"]["pass_at_1"] * 100.0,
    )


def _arm_iso_metrics(iso: dict, key: str) -> tuple[float, float]:
    if key in iso["baselines"]:
        ds = iso["baselines"][key]["datasets"]
    else:
        ds = iso["arms"][key]["datasets"]
    return (
        ds["gsm8k_test_full"]["metrics"]["pass_at_1"] * 100.0,
        ds["carry_add_sub_full"]["metrics"]["pass_at_1"] * 100.0,
    )


def make_fig1_split_trajectory(val: dict, iso: dict) -> list[Path]:
    """Compare Stage A blinded validation vs. Stage B full isolated confirmatory accuracy."""
    arms_order = [
        ("C0_raw", "C0\nraw", "base"),
        ("C4_weights", "C4\nwts", "base"),
        ("C4_act", "C4\nact", "base"),
        ("H008_C1", "H008\nC1", "C1"),
        ("N001_C1", "N001\nC1", "C1"),
        ("H008_T1", "H008\nT1", "T1"),
        ("H009_T1", "H009\nT1", "T1"),
        ("N001_T1", "N001\nT1", "T1"),
        ("N002_T1", "N002\nT1", "T1"),
        ("H010_T2", "H010\nT2", "T2"),
        ("H011_T2", "H011\nT2", "T2"),
        ("N003_T2", "N003\nT2", "T2"),
        ("N004_T2", "N004\nT2", "T2"),
        ("Qwen3.5-2B", "Qwen\n2B", "donor"),
    ]

    val_data = {k: _arm_val_metrics(val, k) for k, _, _ in arms_order}
    iso_data = {k: _arm_iso_metrics(iso, k) for k, _, _ in arms_order}

    color_map = {
        "base": (C_LIGHT_GRAY, C_GRAY),
        "C1": (C_LIGHT_PURPLE, C_PURPLE),
        "T1": (C_LIGHT_BLUE, C_BLUE),
        "T2": (C_LIGHT_ORANGE, C_ORANGE),
        "donor": (C_LIGHT_TEAL, C_TEAL),
    }

    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.4), sharey=False)
    x = np.arange(len(arms_order))
    width = 0.38

    panels = [
        (
            axes[0],
            0,
            "A. GSM8K Exact-Answer Pass@1 (%)",
            "Blinded Validation (n=100) vs. Full Isolated Test (n=1,319)",
        ),
        (
            axes[1],
            1,
            "B. Carry/Borrow Arithmetic Pass@1 (%)",
            "Blinded Validation (n=50) vs. Full Isolated Test (n=100)",
        ),
    ]

    for ax, idx, title, subtitle in panels:
        val_vals = [val_data[k][idx] for k, _, _ in arms_order]
        iso_vals = [iso_data[k][idx] for k, _, _ in arms_order]
        val_colors = [color_map[grp][0] for _, _, grp in arms_order]
        iso_colors = [color_map[grp][1] for _, _, grp in arms_order]

        bars_v = ax.bar(
            x - width / 2,
            val_vals,
            width,
            color=val_colors,
            edgecolor="#333333",
            linewidth=0.55,
        )
        bars_t = ax.bar(
            x + width / 2,
            iso_vals,
            width,
            color=iso_colors,
            edgecolor="#333333",
            linewidth=0.55,
        )

        ax.axhline(val_vals[0], color="#88929B", linestyle=":", linewidth=1.0, zorder=1)
        ax.axhline(iso_vals[0], color=C_DARK, linestyle="--", linewidth=1.0, zorder=1)

        label_bbox = dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.80)
        for b in bars_v:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 1.2,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=6.6,
                color="#4B5563",
                bbox=label_bbox,
                zorder=5,
            )
        for b in bars_t:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 1.2,
                f"{h:.1f}" if idx == 0 else f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=6.6,
                fontweight="bold",
                color=C_DARK,
                bbox=label_bbox,
                zorder=5,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in arms_order], fontsize=7.5)
        ax.set_ylim(0, 96)
        ax.set_ylabel("Accuracy (% Pass@1)")
        ax.set_title(f"{title}\n{subtitle}", loc="left", pad=8)
        ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#9AA5B1")
        ax.set_axisbelow(True)

    legend_handles = [
        mpatches.Patch(facecolor=C_LIGHT_GRAY, edgecolor="#333333", label="Blinded Validation (lighter shade)"),
        mpatches.Patch(facecolor=C_GRAY, edgecolor="#333333", label="Isolated Test: Controls (C0, C4)"),
        mpatches.Patch(facecolor=C_PURPLE, edgecolor="#333333", label="Isolated Test: C1 (Donor-Free)"),
        mpatches.Patch(facecolor=C_BLUE, edgecolor="#333333", label="Isolated Test: T1 (Weights-Only)"),
        mpatches.Patch(facecolor=C_ORANGE, edgecolor="#333333", label="Isolated Test: T2 (Act-Assisted)"),
        mpatches.Patch(facecolor=C_TEAL, edgecolor="#333333", label="Isolated Test: Qwen3.5-2B Donor"),
    ]
    axes[0].legend(
        handles=legend_handles,
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#D1D5DB",
        fontsize=7.3,
    )

    h008_c1_carry = iso_data["H008_C1"][1]
    h008_t1_carry = iso_data["H008_T1"][1]
    axes[1].annotate(
        f"Both H008_C1 (0 donor B) & H008_T1\nreach {h008_c1_carry:.0f}% (+18 pp vs C0) via layout damping",
        xy=(4.1, max(h008_c1_carry, h008_t1_carry) + 4.5),
        xytext=(2.3, 76),
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F3E8FF", edgecolor=C_PURPLE, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.9),
    )

    fig.suptitle(
        "Balanced D015 Cross-Split Accuracy: Validation vs. Full Isolated Confirmatory Evaluation",
        y=1.02,
    )
    fig.tight_layout()
    return _save_both(fig, "fig1_split_trajectory")


def make_fig2_m3_forest_contrasts(iso: dict) -> list[Path]:
    """Plot D015 per-arm GSM8K deltas, unpooled track contrasts, and 3-seed C5 sensitivity."""
    pc = iso["paired_comparisons"]
    hts = iso["hierarchical_track_summaries"]
    ed = iso["editor_contrasts_astra63_vs_neon"]
    c5 = iso["c5_controls"]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.9))

    # Panel A: All 10 frozen D015 arms vs C0_raw on full GSM8K n=1,319
    ax_a = axes[0]
    arms_a = [
        ("H008_T1", "H008 T1 (Astra 6.3)", C_BLUE, "o"),
        ("H009_T1", "H009 T1 (Astra 6.3)", C_BLUE, "o"),
        ("N001_T1", "N001 T1 (Neon)", C_BLUE, "s"),
        ("N002_T1", "N002 T1 (Neon)", C_BLUE, "s"),
        ("H010_T2", "H010 T2 (Astra 6.3)", C_ORANGE, "o"),
        ("H011_T2", "H011 T2 (Astra 6.3)", C_ORANGE, "o"),
        ("N003_T2", "N003 T2 (Neon)", C_ORANGE, "s"),
        ("N004_T2", "N004 T2 (Neon)", C_ORANGE, "s"),
        ("H008_C1", "H008 C1 (Astra 6.3)", C_PURPLE, "o"),
        ("N001_C1", "N001 C1 (Neon)", C_PURPLE, "s"),
    ]
    y_a = np.array([10.5, 9.5, 8.5, 7.5, 6.0, 5.0, 4.0, 3.0, 1.5, 0.5])
    ax_a.axvline(0.0, color="#6B7280", linestyle="-", linewidth=1.0, zorder=1)
    ax_a.axvline(5.0, color=C_AMBER, linestyle="--", linewidth=1.2, zorder=1)
    ax_a.axhline(6.75, color="#D1D5DB", linestyle="-", linewidth=0.8)
    ax_a.axhline(2.25, color="#D1D5DB", linestyle="-", linewidth=0.8)

    for idx, (arm_id, _, color, marker) in enumerate(arms_a):
        y = y_a[idx]
        entry = pc[f"C0_raw_to_{arm_id}"]["gsm8k_test_full"]
        diff = entry["delta_pp"]
        lo, hi = entry["bootstrap_95ci_pp"]
        pval = entry["mcnemar_exact_p"]
        ax_a.errorbar(
            diff, y, xerr=[[diff - lo], [hi - diff]],
            fmt=marker, color=color, ecolor=color, elinewidth=1.7, capsize=3.2, markersize=5.8, zorder=3,
        )
        ax_a.text(
            6.5, y, f"{diff:+.2f} [{lo:+.2f}, {hi:+.2f}] p={pval:.3f}",
            va="center", ha="left", fontsize=7.1, color=C_DARK, clip_on=False,
        )
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([lbl for _, lbl, _, _ in arms_a], fontsize=7.9)
    ax_a.set_xlim(-5.5, 6.2)
    ax_a.set_ylim(-0.3, 11.3)
    ax_a.set_xlabel("GSM8K Pass@1 Diff vs. C0_raw (pp)")
    ax_a.set_title("A. All 10 Arms vs. C0_raw (n=1,319)", loc="left", pad=8)
    ax_a.text(4.85, 11.05, "+5 pp target", color="#B45309", fontsize=7.2, ha="right", va="top")
    ax_a.xaxis.grid(True, linestyle=":", alpha=0.45, color="#9AA5B1")
    ax_a.set_axisbelow(True)

    # Panel B: Unpooled Track & Editor Hierarchical Contrasts (n=1,319 GSM8K)
    ax_b = axes[1]
    specs_b = [
        ("T1 (N=4) - C0_raw", hts["T1_all"]["endpoints"]["gsm8k_test_full"]["vs_C0_raw"], C_BLUE, "o"),
        ("T1 (N=4) - C1_all", hts["T1_all"]["endpoints"]["gsm8k_test_full"]["vs_C1_all"], C_BLUE, "o"),
        ("T1 (N=4) - C4_weights", hts["T1_all"]["endpoints"]["gsm8k_test_full"]["vs_C4_weights"], C_BLUE, "o"),
        ("T1: Astra 6.3 - Neon", ed["T1"]["gsm8k_test_full"], C_TEAL, "D"),
        ("T2 (N=4) - C0_raw", hts["T2_all"]["endpoints"]["gsm8k_test_full"]["vs_C0_raw"], C_ORANGE, "s"),
        ("T2 (N=4) - C1_all", hts["T2_all"]["endpoints"]["gsm8k_test_full"]["vs_C1_all"], C_ORANGE, "s"),
        ("T2 (N=4) - C4_act", hts["T2_all"]["endpoints"]["gsm8k_test_full"]["vs_C4_act"], C_ORANGE, "s"),
        ("T2: Astra 6.3 - Neon", ed["T2"]["gsm8k_test_full"], C_TEAL, "D"),
        ("C1 (N=2) - C0_raw", hts["C1_all"]["endpoints"]["gsm8k_test_full"]["vs_C0_raw"], C_PURPLE, "^"),
    ]
    y_b = np.array([9.5, 8.5, 7.5, 6.5, 5.0, 4.0, 3.0, 2.0, 0.6])
    ax_b.axvline(0.0, color="#6B7280", linestyle="-", linewidth=1.0, zorder=1)
    ax_b.axvline(5.0, color=C_AMBER, linestyle="--", linewidth=1.2, zorder=1)
    ax_b.axhline(5.75, color="#D1D5DB", linestyle="-", linewidth=0.8)
    ax_b.axhline(1.3, color="#D1D5DB", linestyle="-", linewidth=0.8)

    for idx, (_, entry, color, marker) in enumerate(specs_b):
        y = y_b[idx]
        diff = entry["delta_pp"]
        lo, hi = entry["two_stage_hierarchical_95ci_pp"]
        hp = entry["hierarchical_boot_two_sided_p"]
        ax_b.errorbar(
            diff, y, xerr=[[diff - lo], [hi - diff]],
            fmt=marker, color=color, ecolor=color, elinewidth=1.7, capsize=3.2, markersize=5.8, zorder=3,
        )
        ax_b.text(
            6.5, y, f"{diff:+.2f} [{lo:+.2f}, {hi:+.2f}] hp={hp:.3f}",
            va="center", ha="left", fontsize=7.0, color=C_DARK, clip_on=False,
        )
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([lbl for lbl, _, _, _ in specs_b], fontsize=7.9)
    ax_b.set_xlim(-5.5, 6.2)
    ax_b.set_ylim(-0.3, 10.3)
    ax_b.set_xlabel("Hierarchical Bootstrap Diff (pp)")
    ax_b.set_title("B. Unpooled Track & Editor (n=1,319)", loc="left", pad=8)
    ax_b.xaxis.grid(True, linestyle=":", alpha=0.45, color="#9AA5B1")
    ax_b.set_axisbelow(True)

    # Panel C: 3-Seed C5 Scrambled-Donor Sensitivity (Arm - C5_mean)
    ax_c = axes[2]
    arms_c = [
        ("H008_T1", "H008 T1", C_BLUE),
        ("H009_T1", "H009 T1", C_BLUE),
        ("N001_T1", "N001 T1", C_BLUE),
        ("N002_T1", "N002 T1", C_BLUE),
        ("H010_T2", "H010 T2", C_ORANGE),
        ("H011_T2", "H011 T2", C_ORANGE),
        ("N003_T2", "N003 T2", C_ORANGE),
        ("N004_T2", "N004 T2", C_ORANGE),
    ]
    y_c = np.array([8.5, 7.5, 6.5, 5.5, 4.0, 3.0, 2.0, 1.0])
    ax_c.axvline(0.0, color="#6B7280", linestyle="-", linewidth=1.0, zorder=1)
    ax_c.axhline(4.75, color="#D1D5DB", linestyle="-", linewidth=0.8)

    for idx, (arm_id, _, color) in enumerate(arms_c):
        y = y_c[idx]
        g_entry = c5[arm_id]["arm_minus_c5_mean"]["gsm8k_test_m3"]
        c_entry = c5[arm_id]["arm_minus_c5_mean"]["carry_add_sub_full"]
        dg = g_entry["delta_pp"]
        glo, ghi = g_entry["item_cluster_95ci_pp"]
        dc = c_entry["delta_pp"]
        clo, chi = c_entry["item_cluster_95ci_pp"]

        ax_c.errorbar(
            dg, y + 0.14, xerr=[[dg - glo], [ghi - dg]],
            fmt="o", color=color, ecolor=color, elinewidth=1.5, capsize=2.8, markersize=5.2, zorder=4,
            label="GSM8K (n=200)" if idx == 0 else None,
        )
        ax_c.errorbar(
            dc, y - 0.14, xerr=[[dc - clo], [chi - dc]],
            fmt="o", color=color, mfc="white", ecolor=color, elinewidth=1.3, capsize=2.8, markersize=5.2, zorder=3,
            label="Carry (n=100)" if idx == 0 else None,
        )
        ax_c.text(
            71.0, y, f"G:{dg:+.1f} / C:{dc:+.1f}",
            va="center", ha="left", fontsize=7.0, color=C_DARK, clip_on=False,
        )

    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([lbl for _, lbl, _ in arms_c], fontsize=7.9)
    ax_c.set_xlim(-14.0, 69.0)
    ax_c.set_ylim(0.2, 9.3)
    ax_c.set_xlabel("Arm - 3-Seed C5 Mean (pp)")
    ax_c.set_title("C. 3-Seed C5 Alignment Sensitivity", loc="left", pad=8)
    ax_c.xaxis.grid(True, linestyle=":", alpha=0.45, color="#9AA5B1")
    ax_c.set_axisbelow(True)
    ax_c.legend(
        loc="center right",
        bbox_to_anchor=(0.98, 0.56),
        frameon=True,
        facecolor="white",
        edgecolor="#D1D5DB",
        fontsize=7.2,
    )

    fig.suptitle(
        "Stage B Isolated Confirmatory Contrasts: Full GSM8K (n=1,319), Hierarchical CIs, and 3-Seed C5 Controls",
        y=1.01,
    )
    fig.subplots_adjust(wspace=0.95, right=0.90)
    return _save_both(fig, "fig2_m3_forest_contrasts")


def make_fig3_edit_magnitude_vs_ood_ppl(iso: dict) -> list[Path]:
    """Plot edit magnitude (rel. Frobenius norm) vs. OOD accuracy and prose perplexity across D015 arms."""
    points = [
        ("H008_T1", "H008 T1 (9.2K)", C_BLUE, "o"),
        ("H008_C1", "H008 C1 (9.2K)", C_PURPLE, "^"),
        ("H009_T1", "H009 T1 (37K)", C_BLUE, "s"),
        ("H010_T2", "H010 T2 (1.5M)", C_ORANGE, "o"),
        ("H011_T2", "H011 T2 (17.5K)", C_ORANGE, "s"),
        ("N002_T1", "N002 T1 (13.9M)", C_BLUE, "D"),
        ("N001_T1", "N001 T1 (5.7M)", C_BLUE, "v"),
        ("N001_C1", "N001 C1 (11.8M)", C_PURPLE, "v"),
        ("N003_T2", "N003 T2 (41.2M)", C_ORANGE, "D"),
        ("N004_T2", "N004 T2 (578K)", C_ORANGE, "v"),
        ("C4_act", "C4 act (168.3M)", C_TEAL, "P"),
        ("C4_weights", "C4 wts (172.5M)", C_AMBER, "X"),
        ("C3", "C3 rand (173.2M)", C_RED, "*"),
    ]

    ood_offsets = {
        "H008_T1": (10, 16),
        "H008_C1": (10, -24),
        "H009_T1": (14, 14),
        "H010_T2": (-82, -16),
        "H011_T2": (-46, 16),
        "N002_T1": (-16, -28),
        "N001_T1": (-35, 16),
        "N001_C1": (-74, -22),
        "N003_T2": (-10, -24),
        "N004_T2": (12, 10),
        "C4_act": (-24, 18),
        "C4_weights": (-96, -8),
        "C3": (-92, -16),
    }
    ppl_offsets = {
        "H008_T1": (-6, 16),
        "H008_C1": (-6, 36),
        "H009_T1": (-64, -20),
        "H010_T2": (8, 18),
        "H011_T2": (-46, -22),
        "N002_T1": (12, 12),
        "N001_T1": (-58, -18),
        "N001_C1": (10, 18),
        "N003_T2": (12, -20),
        "N004_T2": (12, 6),
        "C4_act": (-16, 22),
        "C4_weights": (-94, -4),
        "C3": (-96, -14),
    }

    c0_ood = iso["baselines"]["C0_raw"]["datasets"]["synthetic_ood_test"]["metrics"]["pass_at_1"] * 100.0
    c0_ppl = iso["baselines"]["C0_raw"]["prose_perplexity"]["perplexity"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))

    for ax, metric_name, base_val, ylabel, ylim, title, offset_dict in [
        (
            ax1,
            "ood",
            c0_ood,
            "Synthetic OOD Accuracy (%, n=100)",
            (54, 88),
            "A. Isolated OOD Generalization vs. Edit Magnitude",
            ood_offsets,
        ),
        (
            ax2,
            "ppl",
            c0_ppl,
            "Held-Out Prose Perplexity (10 passages, lower = better)",
            (59.5, 83.0),
            "B. General Fluency Degradation (Perplexity) vs. Edit Magnitude",
            ppl_offsets,
        ),
    ]:
        ax.axhline(
            base_val,
            color=C_DARK,
            linestyle="--",
            linewidth=1.1,
            label=f"C0_raw unedited baseline ({base_val:.1f}{'%' if metric_name=='ood' else ''})",
        )

        for arm_key, label, color, marker in points:
            if arm_key in iso["baselines"]:
                arm_obj = iso["baselines"][arm_key]
                x_val = arm_obj["patch_invariants"]["overall_relative_frobenius_norm"]
            else:
                arm_obj = iso["arms"][arm_key]
                x_val = arm_obj["replay_verification"]["overall_relative_frobenius_norm"]

            if metric_name == "ood":
                y_val = arm_obj["datasets"]["synthetic_ood_test"]["metrics"]["pass_at_1"] * 100.0
            else:
                y_val = arm_obj["prose_perplexity"]["perplexity"]

            ms = 10.5 if marker == "*" else 6.8
            ax.plot(
                x_val,
                y_val,
                marker=marker,
                markersize=ms,
                color=color,
                markeredgecolor="#222222",
                markeredgewidth=0.6,
                linestyle="None",
                zorder=4,
            )
            ax.annotate(
                f"{label} ({y_val:.0f}{'%' if metric_name=='ood' else ''})"
                if metric_name == "ood"
                else f"{label} ({y_val:.1f})",
                xy=(x_val, y_val),
                xytext=offset_dict[arm_key],
                textcoords="offset points",
                fontsize=6.9,
                color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.84),
                arrowprops=dict(arrowstyle="-", color="#9AA5B1", lw=0.65),
                zorder=5,
            )

        ax.set_xscale("log")
        ax.set_xlim(1.8e-4, 2.2e-2)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Whole-Model Relative Frobenius Edit Norm (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=8)
        ax.grid(True, which="major", linestyle=":", alpha=0.45, color="#9AA5B1")
        ax.legend(
            loc="lower left" if metric_name == "ood" else "upper left",
            frameon=True,
            facecolor="white",
            edgecolor="#D1D5DB",
            fontsize=8.0,
        )

    c3_ood = iso["baselines"]["C3"]["datasets"]["synthetic_ood_test"]["metrics"]["pass_at_1"] * 100.0
    c3_norm = iso["baselines"]["C3"]["patch_invariants"]["overall_relative_frobenius_norm"]
    ax1.annotate(
        f"Unaligned OOD collapse: {c3_ood - c0_ood:+.1f} pp\n(p = 3.59e-5 vs C0)",
        xy=(c3_norm, c3_ood),
        xytext=(-148, 36),
        textcoords="offset points",
        fontsize=7.6,
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#DC2626", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=0.9),
    )

    fig.suptitle(
        "Edit Scale vs. OOD Robustness & Prose Fluency Across All 10 D015 Arms, C4, and Unaligned C3",
        y=1.02,
    )
    fig.tight_layout()
    return _save_both(fig, "fig3_edit_magnitude_vs_ood_ppl")


def main() -> int:
    _configure_style()
    val = _load_json("results/d015_blinded_validation.json")
    iso = _load_json("results/d015_isolated_confirmatory.json")

    paths: list[Path] = []
    paths.extend(make_fig1_split_trajectory(val, iso))
    paths.extend(make_fig2_m3_forest_contrasts(iso))
    paths.extend(make_fig3_edit_magnitude_vs_ood_ppl(iso))

    for p in paths:
        print(f"generated: {p.relative_to(ROOT)} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
