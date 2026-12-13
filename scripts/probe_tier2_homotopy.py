"""Tier-2 (VTD Strict Refinement of Tier-1) Corridor Push + Whole-Town-Snapping CA-2 Shape Lift.

Strategy:
  1. Project Stage-1B whole-town plan (`homotopy_s1b_t1.npy`, already 26-0 with 4 bridges at
     [+3.5%, +18.4%]) 100% losslessly onto `tier2_sub` (22,463 units, 23-unit wide Hudson neck).
  2. Run progressive high-power corridor push on `tier2_sub` to push 1-3 additional bold
     corridors through BOTH East Hudson (Westchester/Putnam) and West Hudson (Rockland/Orange)
     + Long Island, tightening margins toward D+12.68% (target [+8%, +17%] or tighter!).
  3. Run 3-tier Exact-PP + Perimeter + County + Whole-Town (`w_mcd`) Shape Lift directly on
     `tier2_sub` so rural towns snap back whole everywhere outside the neck while keeping
     bold, smooth CA-2 corridors and tight statewide-margin uniformity!
"""

from __future__ import annotations

import json
import time
import numpy as np
from scipy.sparse import load_npz

from common import CACHE
from equalize import trees as eq_trees, flips as eq_flips
from clean_uniform_core import (
    compute_district_state,
    recombine_mst,
    anneal_clean,
    smooth_constrained,
    summarize_state,
    verify_tier_connected,
)


def count_bridges(a: np.ndarray, t: dict, bg: dict) -> tuple[int, int]:
    """Return (nyc_to_upstate_bridges, west_rock_to_upstate_bridges)."""
    pop = t["pop"]
    fips = bg["county_fips"][t["county"]]
    nyc_m = np.isin(fips, ["36061", "36005", "36047", "36081", "36085"])
    wr_m = np.isin(fips, ["36119", "36087"])
    li_m = np.isin(fips, ["36059", "36103"])
    up_m = ~(nyc_m | wr_m | li_m)
    nb_nyc, nb_wr = 0, 0
    for k in range(26):
        m = a == k
        if pop[m & up_m].sum() > 20000:
            if pop[m & nyc_m].sum() > 20000:
                nb_nyc += 1
            elif pop[m & wr_m].sum() > 20000:
                nb_wr += 1
    return nb_nyc, nb_wr


def main() -> None:
    t0 = time.time()
    t2 = np.load(CACHE / "tier2_sub.npz")
    g2 = load_npz(CACHE / "tier2_sub-graph.npz")
    p_t1 = np.load(CACHE / "tier2_sub_parent_t1.npy")
    bg = np.load(CACHE / "block_geom_5070.npz")
    elections = json.loads((CACHE / "elections.json").read_text())
    e24 = next(i for i, e in enumerate(elections) if e["id"] == "24_PRES")

    d_arr = t2["votes"][:, e24, 0].astype(np.int64)
    r_arr = t2["votes"][:, e24, 1].astype(np.int64)
    pop = t2["pop"].astype(np.int64)
    area = t2["area"].astype(np.float64)
    ext_perim = t2["ext_perim"].astype(np.float64)
    cx = t2["cx"].astype(np.float64)
    cy = t2["cy"].astype(np.float64)
    county = t2["county"].astype(np.int32)
    mcd = t2["mcd"].astype(np.int32)
    edges = t2["edges"].astype(np.int32)
    edge_len = t2["edge_len"].astype(np.float64)
    n_c = int(county.max()) + 1
    n_m = int(mcd.max()) + 1
    med_l = float(np.median(edge_len[edge_len > 0]))

    # Reference perimeter per district (from Official Reference ~ 8644 km / 26)
    ref_perim_per_dist = 8644000.0 / 26.0

    # Lossless projection of Tier-1 S1B -> Tier-2
    a_t1 = np.load(CACHE / "homotopy_s1b_t1.npy")
    a = a_t1[p_t1].copy()
    ok, comps = verify_tier_connected(a, g2)
    assert ok, f"Initial T2 projection disconnected: {comps}"
    s0 = summarize_state(a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
    print(f"Initial T2 projection: br={count_bridges(a, t2, bg)} | {s0}", flush=True)

    # === STAGE 1-T2: Deep Corridor Breakthrough on Tier-2 (200 rounds) ===
    print("=== STAGE 1-T2: Deep Corridor Push on tier2_sub (200 rounds) ===", flush=True)
    best_a = a.copy()
    best_rms = 999.0
    n_rounds = 200
    for r in range(n_rounds):
        if r < 110:
            f1 = r / 109.0
            pwr = 1500.0 + 3500.0 * f1
            temp = 0.040 * ((0.006 / 0.040) ** f1)
            slack = 0.14 * (1.0 - f1) + 0.08 * f1
            w_pop = 20.0 * ((50.0 / 20.0) ** f1)
        else:
            f2 = (r - 110) / 89.0
            pwr = 5000.0
            temp = 0.008 * ((0.0001 / 0.008) ** f2)
            slack = 0.08 * (1.0 - f2) + 0.012 * f2
            w_pop = 50.0 * ((450.0 / 50.0) ** f2)

        a, acc_t = eq_trees(a, pop, d_arr, r_arr, g2.indptr, g2.indices, edges, 3500, 500000 + r, temp, w_pop, slack * 0.5, pwr)
        a, acc_f = eq_flips(a, pop, d_arr, r_arr, g2.indptr, g2.indices, edges, 1200000, 600000 + r, temp * 0.03, w_pop, slack, pwr, 0.0)

        if r % 25 == 0 or r == n_rounds - 1:
            s = summarize_state(a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
            br = count_bridges(a, t2, bg)
            print(
                f"  T2 R{r:03d} ({time.time()-t0:5.1f}s, br={br}, rec={acc_t:3d}, flp={acc_f:5d}): "
                f"26-0={s['dem_leads']:2d}/26 | [{s['min_margin_pp']:+6.2f}%, {s['max_margin_pp']:+6.2f}%] "
                f"maxErr={s['max_err_pp']:5.2f} rms={s['rms_err_pp']:5.2f} | PP={s['pp_mean']:.4f} (min {s['pp_min']:.4f}) | "
                f"perim={s['perim_km']:6.0f}km | cty={s['split_counties']:2d} | pop={s['pop_range']}",
                flush=True,
            )
            if s["pop_range"] < 25000 and s["rms_err_pp"] < best_rms:
                best_rms = s["rms_err_pp"]
                best_a = a.copy()

    s_end = summarize_state(a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
    if s_end["rms_err_pp"] <= best_rms + 0.25:
        best_a = a.copy()
    ok, comps = verify_tier_connected(best_a, g2)
    assert ok, f"Stage 1-T2 disconnected: {comps}"
    np.save(CACHE / "t2_s1_breakthrough.npy", best_a)
    dp, dd, rr, da, dper, _, _ = compute_district_state(best_a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
    print("Stage 1-T2 ALL 26 margins:", np.round(np.sort((dd - rr) / np.maximum(dd + rr, 1) * 100.0), 2).tolist(), flush=True)

    # === STAGE 2-T2: Whole-Town-Snapping CA-2 Shape Lift on Tier-2 (3 Tiers!) ===
    print("\n=== STAGE 2-T2: Whole-Town-Snapping CA-2 Shape Lift on tier2_sub ===", flush=True)
    for name, alpha, wpp, ppf, wpb, wper, wc, wmcd, wtooth, err_bud in [
        ("t2_tight", 6000.0, 0.00050, 0.10,  22.0, 0.0055, 0.00060, 0.00025, 0.0008, 0.055),
        ("t2_ca2",   4500.0, 0.00120, 0.13,  45.0, 0.0120, 0.00130, 0.00055, 0.0015, 0.070),
        ("t2_bold",  3000.0, 0.00240, 0.16,  75.0, 0.0220, 0.00240, 0.00100, 0.0025, 0.088),
    ]:
        a2 = best_a.copy()
        ts = time.time()
        for r in range(40):
            frac = r / 39.0
            temp = 0.012 * ((1.0 - frac) ** 2) + 2e-6
            slack = 0.025 * (1.0 - frac) + 0.008 * frac
            w_pop = 200.0 * (1.0 - frac) + 600.0 * frac
            ramp = 0.20 + 0.80 * min(1.0, frac * 1.4)
            a2, _ = recombine_mst(
                a2, pop, d_arr, r_arr, area, ext_perim, cx, cy, county, mcd, n_c, n_m,
                g2.indptr, g2.indices, g2.data, edges, edge_len, med_l, ref_perim_per_dist,
                attempts=2500, seed=71000 + r * 43, temp=temp, slack=slack,
                alpha_p4=alpha, w_margin=1.0, w_pp=wpp * ramp, pp_floor=ppf, w_pp_bar=wpb * ramp,
                w_perim=wper * ramp, w_county=wc * ramp, w_mcd=wmcd * ramp, w_pop=w_pop,
                county_aff=2.2, mcd_aff=1.4, dir_bias=2.0,
            )
            a2, _ = anneal_clean(
                a2, pop, d_arr, r_arr, area, ext_perim, county, mcd, n_c, n_m,
                g2.indptr, g2.indices, g2.data, edges, edge_len, ref_perim_per_dist,
                attempts=1800000, seed=81000 + r * 43, temp=temp * 0.06, slack=slack,
                alpha_p4=alpha, w_margin=1.0, w_pp=wpp * ramp, pp_floor=ppf, w_pp_bar=wpb * ramp,
                w_perim=wper * ramp, w_county=wc * ramp, w_mcd=wmcd * ramp, w_pop=w_pop,
                w_anti_tooth=wtooth * ramp,
            )
        a2, mv = smooth_constrained(
            a2, pop, d_arr, r_arr, area, ext_perim, county, mcd, n_c, n_m,
            g2.indptr, g2.indices, g2.data, edges, edge_len,
            max_err_budget=err_bud, slack=0.010, passes=30, seed=91000,
        )
        ok, comps = verify_tier_connected(a2, g2)
        assert ok, f"{name} disconnected: {comps}"
        np.save(CACHE / f"{name}.npy", a2)
        s2 = summarize_state(a2, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
        dp, dd, rr, da, dper, _, _ = compute_district_state(a2, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
        m = np.sort((dd - rr) / np.maximum(dd + rr, 1) * 100.0)
        pps = np.sort((4 * np.pi * da) / np.maximum(dper * dper, 1))
        print(
            f"  {name:10s} ({time.time()-ts:4.1f}s, br={count_bridges(a2,t2,bg)}, sm={mv:4d}): 26-0={s2['dem_leads']:2d}/26 | "
            f"[{s2['min_margin_pp']:+6.2f}%, {s2['max_margin_pp']:+6.2f}%] maxErr={s2['max_err_pp']:5.2f} rms={s2['rms_err_pp']:5.2f} | "
            f"PP={s2['pp_mean']:.4f} (min {s2['pp_min']:.4f}, med {s2['pp_med']:.4f}) | perim={s2['perim_km']:6.0f}km | cty={s2['split_counties']:2d} (+{s2['extra_county_pieces']}) mcd={s2['split_mcds']} | pop={s2['pop_range']}",
            flush=True,
        )
        print("     ALL 26 margins:", np.round(m, 2).tolist(), flush=True)
        print("     PP low8:       ", np.round(pps[:8], 3).tolist(), flush=True)


if __name__ == "__main__":
    main()
