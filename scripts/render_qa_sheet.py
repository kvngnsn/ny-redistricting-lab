"""Render High-DPI Visual QA Sheets (Statewide + NYC/LI Zoom + Hudson Neck Zoom)
comparing Official Reference, Old v1 Statewide, and the 3 Clean-Uniform Pareto Tiers."""

from __future__ import annotations

import argparse
import json
import numpy as np
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shapely

from common import CACHE, ROOT
from validate_clean import audit_plan_full, load_projected_block_geoms
from scipy.sparse import load_npz

PAL26 = (
    list(plt.get_cmap("tab20").colors)
    + [
        (0.90, 0.72, 0.15),
        (0.18, 0.65, 0.55),
        (0.72, 0.30, 0.58),
        (0.45, 0.68, 0.25),
        (0.85, 0.42, 0.28),
        (0.32, 0.52, 0.78),
    ]
)


def _plot_plan_geoms(ax, d_geoms, title: str, subtitle: str, bounds=None, lw: float = 0.55) -> None:
    gdf = gpd.GeoDataFrame({"d": range(26), "geometry": d_geoms}, crs="EPSG:5070")
    gdf.plot(ax=ax, color=[PAL26[d] for d in range(26)], edgecolor="#141414", linewidth=lw, alpha=0.95)
    if bounds is not None:
        ax.set_xlim(bounds[0], bounds[2])
        ax.set_ylim(bounds[1], bounds[3])
    ax.set_title(f"{title}\n{subtitle}", fontsize=10.5, fontweight="bold", pad=6)
    ax.set_axis_off()


def render_qa_sheets(plan_specs: list[tuple[str, str]], out_prefix: str = "ny_clean_uniform") -> dict:
    """Audit and render Statewide, NYC+LI Zoom, and Hudson Neck Zoom PNGs for all plans."""
    blk = np.load(CACHE / "blocks.npz")
    votes = np.load(CACHE / "votes.npy")
    graph = load_npz(CACHE / "graph.npz")
    geom_npz = np.load(CACHE / "block_geom_5070.npz")
    edges = np.load(CACHE / "edges.npy")
    elections = json.loads((CACHE / "elections.json").read_text())
    e24_idx = next(i for i, e in enumerate(elections) if e["id"] == "24_PRES")
    block_geoms = load_projected_block_geoms()

    # Precompute zoom bounding boxes in EPSG:5070 from county FIPS
    fips = geom_npz["county_fips"][geom_npz["county"]]
    cx, cy = geom_npz["cx"], geom_npz["cy"]

    nyc_li_mask = np.isin(fips, ["36061", "36005", "36047", "36081", "36085", "36059", "36103", "36119", "36087"])
    nyc_li_bounds = (
        float(cx[nyc_li_mask].min()) - 8000,
        float(cy[nyc_li_mask].min()) - 10000,
        float(cx[nyc_li_mask].max()) + 12000,
        float(cy[nyc_li_mask].max()) + 12000,
    )

    hud_mask = np.isin(fips, ["36061", "36005", "36119", "36087", "36071", "36079", "36027", "36111", "36105", "36021", "36039"])
    hud_bounds = (
        float(cx[hud_mask].min()) - 15000,
        float(cy[hud_mask].min()) - 8000,
        float(cx[hud_mask].max()) + 15000,
        float(cy[hud_mask].max()) + 15000,
    )

    audits = {}
    geoms_map = {}
    for label, fname in plan_specs:
        a = blk["baseline"] if fname == "reference" else np.load(CACHE / fname)
        res, d_geoms = audit_plan_full(label, a, blk, votes, graph, geom_npz, edges, block_geoms, e24_idx)
        audits[label] = res
        geoms_map[label] = d_geoms
        print(
            f"[QA] {label:16s}: pass={res['constraints_pass']} pop_rng={res['population_range']} | "
            f"24={res['dem_leads_24']}/26 [{res['min_margin_24_pp']:+.2f}%, {res['max_margin_24_pp']:+.2f}%] rms={res['rms_err_24_pp']:.2f} | "
            f"PP={res['pp_mean']:.3f} (min {res['pp_min']:.3f}) | wig={res['wiggle_mean']:.2f} (max {res['wiggle_max']:.2f}) | "
            f"thk={res['thickness_mean']:.2f} (min {res['thickness_min']:.2f}) | holes={res['interior_holes']} | "
            f"cuts={res['block_cut_edges']:,} | cty={res['split_counties']}/62 | br={res['nyc_upstate_bridges']}",
            flush=True,
        )

    out_dir = ROOT / "research/qa"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. STATEWIDE 6-PANEL SHEET (5 maps + 1 margin-distribution & Pareto comparison chart)
    fig, axes = plt.subplots(2, 3, figsize=(22, 13), dpi=180)
    flat_ax = axes.ravel()
    for idx, (label, _) in enumerate(plan_specs[:5]):
        r = audits[label]
        sub = (
            f"24_PRES: {r['dem_leads_24']}-0 [{r['min_margin_24_pp']:+.1f}%..{r['max_margin_24_pp']:+.1f}%] (RMS {r['rms_err_24_pp']:.1f})\n"
            f"PP={r['pp_mean']:.3f} (min {r['pp_min']:.3f}) | Wig={r['wiggle_mean']:.2f} | Cuts={r['block_cut_edges']:,} | Cty={r['split_counties']}/62"
        )
        if r["dem_leads_24"] < 26:
            sub = sub.replace(f"{r['dem_leads_24']}-0", f"{r['dem_leads_24']}-{26-r['dem_leads_24']}")
        _plot_plan_geoms(flat_ax[idx], geoms_map[label], label, sub, bounds=None, lw=0.45)

    # Panel 6: Margin strip chart across all 26 districts for every plan
    ax_p = flat_ax[5]
    y_pos = np.arange(len(plan_specs))
    for idx, (label, _) in enumerate(plan_specs):
        r = audits[label]
        ms = sorted(d["margin_24_pp"] for d in r["districts"])
        c = "#666666" if idx == 0 else ("#d62728" if idx == 1 else ["#1f77b4", "#2ca02c", "#9467bd"][(idx - 2) % 3])
        ax_p.scatter(ms, np.full(26, idx) + np.linspace(-0.14, 0.14, 26), s=28, alpha=0.88, color=c, edgecolors="#111111", linewidths=0.3)
        ax_p.plot([min(ms), max(ms)], [idx, idx], color=c, alpha=0.35, linewidth=3.0)
    ax_p.axvline(12.68, color="#0b5394", linestyle="--", linewidth=1.6, label="NY 2024 Statewide (+12.68%)")
    ax_p.axvline(0.0, color="#990000", linestyle=":", linewidth=1.2, label="Flip Line (0.0%)")
    ax_p.set_yticks(y_pos)
    ax_p.set_yticklabels([lbl for lbl, _ in plan_specs], fontsize=9.5, fontweight="bold")
    ax_p.invert_yaxis()
    ax_p.set_xlabel("2024 Presidential Two-Party Margin (D - R, pp)", fontsize=10, fontweight="bold")
    ax_p.set_title("26-District Margin Compression vs Statewide +12.68%", fontsize=11, fontweight="bold", pad=8)
    ax_p.grid(axis="x", alpha=0.3)
    ax_p.legend(loc="lower right", fontsize=8.5)

    plt.suptitle("New York 26-0 Clean-Uniform Redistricting — Statewide Comparison (Exact EPSG:5070 Full-Block Unions)", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    p_state = out_dir / f"{out_prefix}_statewide.png"
    plt.savefig(p_state, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. NYC + LONG ISLAND + LOWER HUDSON ZOOM (5 maps)
    n_p = len(plan_specs)
    fig2, axes2 = plt.subplots(2, 3, figsize=(22, 13), dpi=180)
    f2 = axes2.ravel()
    for idx, (label, _) in enumerate(plan_specs[:5]):
        r = audits[label]
        sub = f"PP={r['pp_mean']:.3f} (min {r['pp_min']:.3f}) | Wig={r['wiggle_mean']:.2f} | Cuts={r['block_cut_edges']:,}"
        _plot_plan_geoms(f2[idx], geoms_map[label], f"{label} — NYC & Long Island", sub, bounds=nyc_li_bounds, lw=0.65)
    f2[5].set_axis_off()
    # Put clean scorecard text in panel 6
    lines = ["SUMMARY SCORECARD (Full-Block EPSG:5070)\n"]
    lines.append(f"{'Plan':16s} {'24_PRES':14s} {'PP':6s} {'MinPP':6s} {'Wig':5s} {'Cuts':7s} {'Cty':5s} {'VRA':4s}")
    lines.append("-" * 74)
    for label, _ in plan_specs:
        r = audits[label]
        rng_s = f"[{r['min_margin_24_pp']:+.1f},{r['max_margin_24_pp']:+.1f}]"
        lines.append(
            f"{label:16s} {rng_s:14s} {r['pp_mean']:.3f}  {r['pp_min']:.3f}  {r['wiggle_mean']:.2f}  {r['block_cut_edges']:7,d} {r['split_counties']:2d}/62  {r['vra_cvap']['maj_minority_50']:2d}"
        )
    f2[5].text(0.02, 0.85, "\n".join(lines), fontfamily="monospace", fontsize=9.5, va="top")

    plt.suptitle("NYC, Long Island & Lower Hudson Zoom — Border Cleanliness & Band Thickness QA", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    p_nyc = out_dir / f"{out_prefix}_nyc_li_zoom.png"
    plt.savefig(p_nyc, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig2)

    # 3. HUDSON VALLEY NECK ZOOM (focus on Westchester/Rockland/Orange/Putnam/Mid-Hudson)
    fig3, axes3 = plt.subplots(1, min(5, n_p), figsize=(22, 6.2), dpi=180)
    if n_p == 1:
        axes3 = [axes3]
    for idx, (label, _) in enumerate(plan_specs[:5]):
        r = audits[label]
        sub = f"Bridges={r['nyc_upstate_bridges']} | PP_min={r['pp_min']:.3f} | Thk_min={r['thickness_min']:.2f}"
        _plot_plan_geoms(axes3[idx], geoms_map[label], label, sub, bounds=hud_bounds, lw=0.6)
    plt.suptitle("Hudson Valley Bottleneck Zoom (NYC -> Westchester/Rockland -> Orange/Putnam -> Catskills)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    p_hud = out_dir / f"{out_prefix}_hudson_zoom.png"
    plt.savefig(p_hud, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig3)

    (out_dir / f"{out_prefix}_audit.json").write_text(json.dumps(audits, indent=2))
    print("Saved QA sheets:", p_state, p_nyc, p_hud, flush=True)
    return audits


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plans", nargs="+", required=True, help="Pairs of Label=filename_in_cache")
    p.add_argument("--prefix", default="ny_clean_uniform")
    args = p.parse_args()
    specs = [tuple(s.split("=", 1)) for s in args.plans]
    render_qa_sheets(specs, out_prefix=args.prefix)


if __name__ == "__main__":
    main()
