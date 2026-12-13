"""End-to-End Clean-Uniform NY 26-0 Redistricting Pipeline (CA-District-2 Aesthetic Standard).

Produces 3 exact 1-person balanced, strictly validated, geographically relabeled NY 26-0 plans
spanning the Smoothness-vs-Uniformity Pareto frontier:
  1. `uniform_bold`  — Ultra-clean CA-2 whole-town geometry, safe 26-0 everywhere.
  2. `uniform_ca2`   — Hero balanced tier: bold CA-2 corridors + tight clustering around D+12.68%.
  3. `uniform_tight` — Maximum statewide-margin uniformity without fractal static/spaghetti.

Then runs full-resolution EPSG:5070 geometric + VRA CVAP audits and renders high-DPI visual QA
comparison sheets (`Statewide`, `NYC & Long Island Zoom`, `Hudson Valley Bottleneck Zoom`).
"""

from __future__ import annotations

import json
import time
import numpy as np
from scipy.sparse import load_npz

from common import CACHE, write_json
from equalize import trees as eq_trees, flips as eq_flips
from clean_uniform_core import (
    compute_district_state,
    recombine_mst,
    anneal_clean,
    smooth_constrained,
    summarize_state,
    verify_tier_connected,
)
from balance_clean import balance_assignment_clean
from validate import validate
from validate_clean import relabel_to_reference
from render_qa_sheet import render_qa_sheets


def count_bridges(a: np.ndarray, t: dict, bg: dict) -> tuple[int, int]:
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


def tighten_vtd_population(
    a: np.ndarray,
    t2: dict,
    g2,
    d_arr: np.ndarray,
    r_arr: np.ndarray,
    n_c: int,
    n_m: int,
    ref_perim_per_dist: float,
    alpha: float,
    wpp: float,
    ppf: float,
    wpb: float,
    wper: float,
    wc: float,
    wmcd: float,
    seed: int,
) -> np.ndarray:
    """Tighten Tier-2 (VTD) population range below ~1,500 BEFORE block balancing so block-level
    exact finishing touches < 300 blocks statewide and preserves >95% of clean geometry!"""
    a = a.copy()
    pop = t2["pop"].astype(np.int64)
    area = t2["area"].astype(np.float64)
    ext_perim = t2["ext_perim"].astype(np.float64)
    county = t2["county"].astype(np.int32)
    mcd = t2["mcd"].astype(np.int32)
    edges = t2["edges"].astype(np.int32)
    edge_len = t2["edge_len"].astype(np.float64)

    for step, (w_pop, slk, tmp) in enumerate([
        (2000.0, 0.008, 0.0004),
        (5000.0, 0.004, 0.00015),
        (12000.0, 0.0025, 0.00003),
        (25000.0, 0.0018, 0.000005),
    ]):
        a, _ = anneal_clean(
            a, pop, d_arr, r_arr, area, ext_perim, county, mcd, n_c, n_m,
            g2.indptr, g2.indices, g2.data, edges, edge_len, ref_perim_per_dist,
            attempts=1200000, seed=seed + step * 71, temp=tmp, slack=slk,
            alpha_p4=alpha, w_margin=1.0, w_pp=wpp, pp_floor=ppf, w_pp_bar=wpb,
            w_perim=wper, w_county=wc, w_mcd=wmcd, w_pop=w_pop, w_anti_tooth=0.0015,
        )
    ok, comps = verify_tier_connected(a, g2)
    assert ok, f"tighten_vtd_population disconnected: {comps}"
    return a


def main() -> None:
    t0 = time.time()
    t2 = np.load(CACHE / "tier2_sub.npz")
    g2 = load_npz(CACHE / "tier2_sub-graph.npz")
    p_t1 = np.load(CACHE / "tier2_sub_parent_t1.npy")
    bg = np.load(CACHE / "block_geom_5070.npz")
    blk = np.load(CACHE / "blocks.npz")
    votes = np.load(CACHE / "votes.npy")
    blk_graph = load_npz(CACHE / "graph.npz")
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
    ref_perim_per_dist = 8644000.0 / 26.0

    # =========================================================================
    # STAGE A: Deepen Tier-2 Breakthrough (lift the last 2 WNY outliers +4.5% -> +7%..+9%!)
    # =========================================================================
    print("=== STAGE A: Deepening Tier-2 Breakthrough on Western NY Outliers (160 rounds) ===", flush=True)
    a_s2 = np.load(CACHE / "t2_s1_breakthrough.npy").copy()
    best_s2 = a_s2.copy()
    best_score = 1e9
    for r in range(160):
        if r < 95:
            f1 = r / 94.0
            pwr = 6000.0 + 6000.0 * f1
            temp = 0.025 * ((0.004 / 0.025) ** f1)
            slack = 0.09 * (1.0 - f1) + 0.04 * f1
            w_pop = 35.0 * ((90.0 / 35.0) ** f1)
        else:
            f2 = (r - 95) / 64.0
            pwr = 12000.0
            temp = 0.005 * ((0.00008 / 0.005) ** f2)
            slack = 0.04 * (1.0 - f2) + 0.010 * f2
            w_pop = 90.0 * ((500.0 / 90.0) ** f2)

        a_s2, acc_t = eq_trees(a_s2, pop, d_arr, r_arr, g2.indptr, g2.indices, edges, 3500, 700000 + r, temp, w_pop, slack * 0.5, pwr)
        a_s2, acc_f = eq_flips(a_s2, pop, d_arr, r_arr, g2.indptr, g2.indices, edges, 1200000, 800000 + r, temp * 0.03, w_pop, slack, pwr, 0.0)

        if r % 20 == 0 or r == 159:
            s = summarize_state(a_s2, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
            br = count_bridges(a_s2, t2, bg)
            print(
                f"  S2 R{r:03d} ({time.time()-t0:5.1f}s, br={br}, rec={acc_t:3d}): "
                f"[{s['min_margin_pp']:+6.2f}%, {s['max_margin_pp']:+6.2f}%] maxErr={s['max_err_pp']:5.2f} rms={s['rms_err_pp']:5.2f} | "
                f"PP={s['pp_mean']:.4f} | perim={s['perim_km']:6.0f}km | pop={s['pop_range']}",
                flush=True,
            )
            sc = s["max_err_pp"] + 0.5 * s["rms_err_pp"]
            if s["pop_range"] < 25000 and sc < best_score:
                best_score = sc
                best_s2 = a_s2.copy()

    s_fin = summarize_state(a_s2, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
    if s_fin["max_err_pp"] + 0.5 * s_fin["rms_err_pp"] <= best_score + 0.3:
        best_s2 = a_s2.copy()
    ok, comps = verify_tier_connected(best_s2, g2)
    assert ok, f"Stage A disconnected: {comps}"
    np.save(CACHE / "t2_s2_breakthrough.npy", best_s2)
    dp, dd, rr, _, _, _, _ = compute_district_state(best_s2, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
    print("Stage A ALL 26 margins:", np.round(np.sort((dd - rr) / np.maximum(dd + rr, 1) * 100.0), 2).tolist(), flush=True)

    # =========================================================================
    # STAGE B: Polish All 3 Tiers on Tier-2 (Whole-Town Snapping + Exact-PP + Low-Pop-Range Finish)
    # =========================================================================
    print("\n=== STAGE B: Polishing 3 Final Pareto Tiers on tier2_sub ===", flush=True)

    # Seed for uniform_bold = our visually-verified razor-crisp whole-town `homotopy_v2_bold_t1.npy`!
    a_bold_init = np.load(CACHE / "homotopy_v2_bold_t1.npy")[p_t1].copy()

    tier_configs = [
        # (name, init_arr, rounds, alpha, wpp, ppf, wpb, wper, wc, wmcd, wtooth, err_bud, seed_base)
        ("uniform_bold",  a_bold_init, 35,  3000.0, 0.0026, 0.16, 85.0, 0.024, 0.0028, 0.0018, 0.0030, 0.095, 110000),
        ("uniform_ca2",   best_s2,     60,  7000.0, 0.0016, 0.14, 75.0, 0.016, 0.0018, 0.0012, 0.0022, 0.068, 220000),
        ("uniform_tight", best_s2,     60, 12000.0, 0.0008, 0.11, 45.0, 0.008, 0.0009, 0.0006, 0.0014, 0.052, 330000),
    ]

    for name, a_init, n_r, alpha, wpp, ppf, wpb, wper, wc, wmcd, wtooth, err_bud, sbase in tier_configs:
        ts = time.time()
        a_cur = a_init.copy()
        for r in range(n_r):
            frac = r / max(1, n_r - 1)
            temp = (0.006 if name == "uniform_bold" else 0.015) * ((1.0 - frac) ** 2) + 2e-6
            slack = 0.022 * (1.0 - frac) + 0.006 * frac
            w_pop = 250.0 * (1.0 - frac) + 900.0 * frac
            ramp = 1.0 if name == "uniform_bold" else (0.20 + 0.80 * min(1.0, frac * 1.35))
            a_cur, _ = recombine_mst(
                a_cur, pop, d_arr, r_arr, area, ext_perim, cx, cy, county, mcd, n_c, n_m,
                g2.indptr, g2.indices, g2.data, edges, edge_len, med_l, ref_perim_per_dist,
                attempts=2500, seed=sbase + r * 37, temp=temp, slack=slack,
                alpha_p4=alpha, w_margin=1.0, w_pp=wpp * ramp, pp_floor=ppf, w_pp_bar=wpb * ramp,
                w_perim=wper * ramp, w_county=wc * ramp, w_mcd=wmcd * ramp, w_pop=w_pop,
                county_aff=2.4, mcd_aff=1.8, dir_bias=2.0,
            )
            a_cur, _ = anneal_clean(
                a_cur, pop, d_arr, r_arr, area, ext_perim, county, mcd, n_c, n_m,
                g2.indptr, g2.indices, g2.data, edges, edge_len, ref_perim_per_dist,
                attempts=1800000, seed=sbase + 50000 + r * 37, temp=temp * 0.05, slack=slack,
                alpha_p4=alpha, w_margin=1.0, w_pp=wpp * ramp, pp_floor=ppf, w_pp_bar=wpb * ramp,
                w_perim=wper * ramp, w_county=wc * ramp, w_mcd=wmcd * ramp, w_pop=w_pop,
                w_anti_tooth=wtooth * ramp,
            )

        # Constrained border smoothing (snaps remaining teeth & county shards cleanly)
        a_cur, mv_sm = smooth_constrained(
            a_cur, pop, d_arr, r_arr, area, ext_perim, county, mcd, n_c, n_m,
            g2.indptr, g2.indices, g2.data, edges, edge_len,
            max_err_budget=err_bud, slack=0.008, passes=40, seed=sbase + 90000,
        )

        # Crucial Step: Tighten VTD population range down to <= ~1,500 BEFORE block-level balancing!
        a_cur = tighten_vtd_population(
            a_cur, t2, g2, d_arr, r_arr, n_c, n_m, ref_perim_per_dist,
            alpha, wpp, ppf, wpb, wper, wc, wmcd, seed=sbase + 95000,
        )
        ok, comps = verify_tier_connected(a_cur, g2)
        assert ok, f"{name} disconnected on tier2_sub: {comps}"
        np.save(CACHE / f"{name}_t2.npy", a_cur)

        s_t2 = summarize_state(a_cur, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
        print(
            f"  [{name:13s} T2-done {time.time()-ts:5.1f}s] 26-0={s_t2['dem_leads']}/26 | "
            f"[{s_t2['min_margin_pp']:+6.2f}%, {s_t2['max_margin_pp']:+6.2f}%] rms={s_t2['rms_err_pp']:5.2f} | "
            f"PP={s_t2['pp_mean']:.4f} (min {s_t2['pp_min']:.4f}, med {s_t2['pp_med']:.4f}) | "
            f"perim={s_t2['perim_km']:6.0f}km | cty={s_t2['split_counties']:2d} mcd={s_t2['split_mcds']:3d} | pop_rng={s_t2['pop_range']}",
            flush=True,
        )

        # =====================================================================
        # STAGE C: Zero-Shredding Exact 1-Person Block Balance + Relabeling + Validation
        # =====================================================================
        print(f"  [{name:13s}] Running zero-shredding exact 1-person balancer...", flush=True)
        a_blk_init = a_cur[t2["groups"]]
        a_bal, bal_rep = balance_assignment_clean(
            a_blk_init, blk, votes, blk_graph, bg, seed=sbase + 99000, rounds=50, verbose=True
        )
        a_bal = relabel_to_reference(a_bal, blk)
        audit = validate(a_bal, blk, votes, blk_graph)
        assert audit["constraints_pass"], f"{name} FAILED hard constraints after relabeling!"
        assert audit["democratic_leads_by_election"][e24] == 26, f"{name} lost 26-0 in 24_PRES!"
        np.save(CACHE / f"{name}.npy", a_bal)
        write_json(CACHE / f"balance-clean-{name}.json", bal_rep)
        print(
            f"  [{name:13s}] EXACT 1-PERSON PASS! pop_rng={audit['population_range']} "
            f"dp_blk_moves={bal_rep['dp_block_moves']} slide_pop={bal_rep['slide_pop_moves']} "
            f"zero_restored={bal_rep['post_zero_restored']}",
            flush=True,
        )

    # =========================================================================
    # STAGE D: Full-Resolution EPSG:5070 Audit & High-DPI Visual QA Sheets
    # =========================================================================
    print("\n=== STAGE D: Full-Resolution EPSG:5070 Audit & Visual QA Rendering ===", flush=True)
    render_qa_sheets(
        [
            ("Official Reference", "reference"),
            ("Old v1 Statewide", "statewide.npy"),
            ("uniform_bold", "uniform_bold.npy"),
            ("uniform_ca2", "uniform_ca2.npy"),
            ("uniform_tight", "uniform_tight.npy"),
        ],
        out_prefix="ny_clean_uniform",
    )
    print(f"\nALL DONE in {(time.time() - t0) / 60.0:.2f} minutes!", flush=True)


if __name__ == "__main__":
    main()
