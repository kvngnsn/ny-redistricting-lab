"""Progressive-Power Homotopy (`power: 10 -> 300 -> 5000`, scaled temperature) on Whole-Town Tier 1
followed by Stage-2 CA-2 Shape Lift & County Snapping."""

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


def main() -> None:
    t0 = time.time()
    t1 = np.load(CACHE / "tier1_mcd.npz")
    g1 = load_npz(CACHE / "tier1_mcd-graph.npz")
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

    a = a_ref.copy()

    # === STAGE 1: 3-Phase Progressive Power Ramp on Whole-Town tier1_mcd ===
    phases = [
        # (label, rounds, power, t_start, t_end, slk_start, slk_end, wp_start, wp_end)
        ("P1A_p10",   70,   10.0, 0.015, 0.0010, 0.12, 0.08,  15.0,  30.0),
        ("P1B_p300", 120,  300.0, 0.030, 0.0020, 0.14, 0.08,  20.0,  40.0),
        ("P1C_p5000",180, 5000.0, 0.040, 0.0002, 0.14, 0.015, 25.0, 400.0),
    ]
    step_global = 0
    for pname, n_r, pwr, ts0, ts1, sl0, sl1, wp0, wp1 in phases:
        print(f"=== {pname} (rounds={n_r}, power={pwr}) ===", flush=True)
        for r in range(n_r):
            frac = r / max(1, n_r - 1)
            temp = ts0 * ((ts1 / ts0) ** frac)
            slack = sl0 * (1.0 - frac) + sl1 * frac
            w_pop = wp0 * ((wp1 / wp0) ** frac)
            a, acc_t = eq_trees(a, pop, d_arr, r_arr, g1.indptr, g1.indices, edges, 5000, 100000 + step_global, temp, w_pop, slack * 0.55, pwr)
            a, acc_f = eq_flips(a, pop, d_arr, r_arr, g1.indptr, g1.indices, edges, 600000, 200000 + step_global, temp * 0.05, w_pop, slack, pwr, 0.0)
            step_global += 1
            if r % 30 == 0 or r == n_r - 1:
                s = summarize_state(a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
                print(
                    f"  {pname} R{r:03d} ({time.time()-t0:5.1f}s, rec={acc_t:3d}, flp={acc_f:5d}): "
                    f"26-0={s['dem_leads']:2d}/26 | [{s['min_margin_pp']:+6.2f}%, {s['max_margin_pp']:+6.2f}%] "
                    f"maxErr={s['max_err_pp']:5.2f} rms={s['rms_err_pp']:5.2f} | PP={s['pp_mean']:.4f} (min {s['pp_min']:.4f}) | "
                    f"perim={s['perim_km']:6.0f}km | cty={s['split_counties']:2d} | pop={s['pop_range']}",
                    flush=True,
                )

    ok, comps = verify_tier_connected(a, g1)
    assert ok, f"Stage 1 disconnected: {comps}"
    np.save(CACHE / "homotopy_s1_t1.npy", a)
    dp, dd, rr, da, dper, _, _ = compute_district_state(a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
    print("Stage 1 ALL 26 margins:", np.round(np.sort((dd - rr) / np.maximum(dd + rr, 1) * 100.0), 2).tolist(), flush=True)
    print("Stage 1 ALL 26 PPs:    ", np.round(np.sort((4 * np.pi * da) / np.maximum(dper * dper, 1)), 3).tolist(), flush=True)


if __name__ == "__main__":
    main()
