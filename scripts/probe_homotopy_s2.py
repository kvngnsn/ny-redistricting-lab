"""Continue Stage-1 on whole-town tier1_mcd to push 1-2 more bold corridors across Hudson neck,
then run Stage-2 CA-2 Shape Lift & County Snapping across 3 Pareto tiers."""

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
    repair_connected_tier,
)


def count_bridges(a: np.ndarray, t1: dict, bg: dict) -> int:
    pop = t1["pop"]
    fips = bg["county_fips"][t1["county"]]
    nyc_m = np.isin(fips, ["36061", "36005", "36047", "36081", "36085"])
    wr_m = np.isin(fips, ["36119", "36087"])
    li_m = np.isin(fips, ["36059", "36103"])
    up_m = ~(nyc_m | wr_m | li_m)
    nb = 0
    for k in range(26):
        m = a == k
        if pop[m & nyc_m].sum() > 20000 and pop[m & up_m].sum() > 20000:
            nb += 1
    return nb


def main() -> None:
    t0 = time.time()
    t1 = np.load(CACHE / "tier1_mcd.npz")
    g1 = load_npz(CACHE / "tier1_mcd-graph.npz")
    bg = np.load(CACHE / "block_geom_5070.npz")
    elections = json.loads((CACHE / "elections.json").read_text())
    e24 = next(i for i, e in enumerate(elections) if e["id"] == "24_PRES")

    d_arr = t1["votes"][:, e24, 0].astype(np.int64)
    r_arr = t1["votes"][:, e24, 1].astype(np.int64)
    pop = t1["pop"].astype(np.int64)
    area = t1["area"].astype(np.float64)
    ext_perim = t1["ext_perim"].astype(np.float64)
    cx = t1["cx"].astype(np.float64)
    cy = t1["cy"].astype(np.float64)
    county = t1["county"].astype(np.int32)
    mcd = t1["mcd"].astype(np.int32)
    edges = t1["edges"].astype(np.int32)
    edge_len = t1["edge_len"].astype(np.float64)
    n_c = int(county.max()) + 1
    n_m = int(mcd.max()) + 1
    med_l = float(np.median(edge_len[edge_len > 0]))
    a_ref = repair_connected_tier(t1["baseline"], pop, g1)
    s_ref = summarize_state(a_ref, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
    ref_perim_per_dist = s_ref["perim_km"] * 1000.0 / 26.0

    a = np.load(CACHE / "homotopy_s1_t1.npy").copy()
    print("Loaded S1:", summarize_state(a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m), "bridges=", count_bridges(a, t1, bg), flush=True)

    # Push 1-2 more whole-town corridors across the Hudson neck with hotter temp & wide slack!
    print("=== STAGE 1B: Deep Corridor Push on Whole-Town tier1_mcd (240 rounds) ===", flush=True)
    best_a = a.copy()
    best_rms = 999.0
    for r in range(240):
        frac = r / 239.0
        # Two-stage pulse: hot exploratory push at power=2500 -> sharp cool at power=6000
        if r < 140:
            f1 = r / 139.0
            pwr = 1500.0 + 3500.0 * f1
            temp = 0.08 * ((0.008 / 0.08) ** f1)
            slack = 0.16 * (1.0 - f1) + 0.10 * f1
            w_pop = 15.0 * ((40.0 / 15.0) ** f1)
        else:
            f2 = (r - 140) / 99.0
            pwr = 5000.0
            temp = 0.012 * ((0.0002 / 0.012) ** f2)
            slack = 0.10 * (1.0 - f2) + 0.015 * f2
            w_pop = 40.0 * ((400.0 / 40.0) ** f2)
        a, acc_t = eq_trees(a, pop, d_arr, r_arr, g1.indptr, g1.indices, edges, 6000, 300000 + r, temp, w_pop, slack * 0.55, pwr)
        a, acc_f = eq_flips(a, pop, d_arr, r_arr, g1.indptr, g1.indices, edges, 700000, 400000 + r, temp * 0.04, w_pop, slack, pwr, 0.0)
        if r % 30 == 0 or r == 239:
            s = summarize_state(a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
            nb = count_bridges(a, t1, bg)
            print(
                f"  S1B R{r:03d} ({time.time()-t0:5.1f}s, br={nb}, rec={acc_t:3d}): "
                f"26-0={s['dem_leads']:2d}/26 | [{s['min_margin_pp']:+6.2f}%, {s['max_margin_pp']:+6.2f}%] "
                f"maxErr={s['max_err_pp']:5.2f} rms={s['rms_err_pp']:5.2f} | PP={s['pp_mean']:.4f} (min {s['pp_min']:.4f}) | "
                f"perim={s['perim_km']:6.0f}km | cty={s['split_counties']:2d} | pop={s['pop_range']}",
                flush=True,
            )
            if s["pop_range"] < 35000 and s["rms_err_pp"] < best_rms:
                best_rms = s["rms_err_pp"]
                best_a = a.copy()

    s_end = summarize_state(a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
    if s_end["rms_err_pp"] <= best_rms + 0.3:
        best_a = a.copy()
    np.save(CACHE / "homotopy_s1b_t1.npy", best_a)
    dp, dd, rr, da, dper, _, _ = compute_district_state(best_a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
    print("Stage 1B ALL 26 margins:", np.round(np.sort((dd - rr) / np.maximum(dd + rr, 1) * 100.0), 2).tolist(), flush=True)
    print("Stage 1B bridges:", count_bridges(best_a, t1, bg), flush=True)

    # === STAGE 2: CA-2 Corridor Straightening, Thickening & County Snapping (3 Tiers!) ===
    print("\n=== STAGE 2: CA-2 Shape Lift & County Snapping on Stage 1B ===", flush=True)
    for name, alpha, wpp, ppf, wpb, wper, wc, wtooth, err_bud in [
        ("v2_tight", 5000.0, 0.00030, 0.10,  15.0, 0.0035, 0.00040, 0.0005, 0.065),
        ("v2_ca2",   4000.0, 0.00070, 0.13,  30.0, 0.0080, 0.00090, 0.0010, 0.080),
        ("v2_bold",  2500.0, 0.00160, 0.16,  55.0, 0.0160, 0.00180, 0.0018, 0.100),
    ]:
        a2 = best_a.copy()
        ts = time.time()
        for r in range(50):
            frac = r / 49.0
            temp = 0.015 * ((1.0 - frac) ** 2) + 2e-6
            slack = 0.03 * (1.0 - frac) + 0.012 * frac
            w_pop = 150.0 * (1.0 - frac) + 450.0 * frac
            ramp = 0.20 + 0.80 * min(1.0, frac * 1.4)
            a2, _ = recombine_mst(
                a2, pop, d_arr, r_arr, area, ext_perim, cx, cy, county, mcd, n_c, n_m,
                g1.indptr, g1.indices, g1.data, edges, edge_len, med_l, ref_perim_per_dist,
                attempts=5000, seed=55000 + r * 43, temp=temp, slack=slack,
                alpha_p4=alpha, w_margin=1.0, w_pp=wpp * ramp, pp_floor=ppf, w_pp_bar=wpb * ramp,
                w_perim=wper * ramp, w_county=wc * ramp, w_mcd=wc * 0.25 * ramp, w_pop=w_pop,
                county_aff=2.2, mcd_aff=0.8, dir_bias=2.2,
            )
            a2, _ = anneal_clean(
                a2, pop, d_arr, r_arr, area, ext_perim, county, mcd, n_c, n_m,
                g1.indptr, g1.indices, g1.data, edges, edge_len, ref_perim_per_dist,
                attempts=1000000, seed=65000 + r * 43, temp=temp * 0.08, slack=slack,
                alpha_p4=alpha, w_margin=1.0, w_pp=wpp * ramp, pp_floor=ppf, w_pp_bar=wpb * ramp,
                w_perim=wper * ramp, w_county=wc * ramp, w_mcd=wc * 0.25 * ramp, w_pop=w_pop,
                w_anti_tooth=wtooth * ramp,
            )
        a2, mv = smooth_constrained(
            a2, pop, d_arr, r_arr, area, ext_perim, county, mcd, n_c, n_m,
            g1.indptr, g1.indices, g1.data, edges, edge_len,
            max_err_budget=err_bud, slack=0.015, passes=25, seed=75000,
        )
        ok, comps = verify_tier_connected(a2, g1)
        assert ok, f"{name} disconnected: {comps}"
        np.save(CACHE / f"homotopy_{name}_t1.npy", a2)
        s2 = summarize_state(a2, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
        dp, dd, rr, da, dper, _, _ = compute_district_state(a2, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
        m = np.sort((dd - rr) / np.maximum(dd + rr, 1) * 100.0)
        pps = np.sort((4 * np.pi * da) / np.maximum(dper * dper, 1))
        print(
            f"  {name:10s} ({time.time()-ts:4.1f}s, br={count_bridges(a2,t1,bg)}, sm={mv:3d}): 26-0={s2['dem_leads']:2d}/26 | "
            f"[{s2['min_margin_pp']:+6.2f}%, {s2['max_margin_pp']:+6.2f}%] maxErr={s2['max_err_pp']:5.2f} rms={s2['rms_err_pp']:5.2f} | "
            f"PP={s2['pp_mean']:.4f} (min {s2['pp_min']:.4f}, med {s2['pp_med']:.4f}) | perim={s2['perim_km']:6.0f}km | cty={s2['split_counties']:2d} (+{s2['extra_county_pieces']}) | pop={s2['pop_range']}",
            flush=True,
        )
        print("     ALL 26 margins:", np.round(m, 2).tolist(), flush=True)
        print("     PP low8:       ", np.round(pps[:8], 3).tolist(), flush=True)


if __name__ == "__main__":
    main()
