"""Lock in D+7.0%+ across ALL 26 NY districts on both `uniform_ca2` and `uniform_tight`,
starting from `uniform_tight_7p_t2.npy` (already [+6.68%, +17.13%], PP=0.1074)."""

from __future__ import annotations

import json
import time
import numpy as np
from scipy.sparse import load_npz

from common import CACHE, write_json
from clean_uniform_core import compute_district_state, summarize_state, verify_tier_connected, smooth_constrained
from push_7plus import recombine_mst_floor, anneal_clean_floor
from balance_clean import balance_assignment_clean
from validate import validate
from validate_clean import relabel_to_reference
from render_qa_sheet import render_qa_sheets


def main() -> None:
    t0 = time.time()
    t2 = np.load(CACHE / "tier2_sub.npz")
    g2 = load_npz(CACHE / "tier2_sub-graph.npz")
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

    seed_arr = np.load(CACHE / "uniform_tight_7p_t2.npy").copy()
    print("Starting from uniform_tight_7p_t2:", summarize_state(seed_arr, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m), flush=True)

    # First push uniform_tight cleanly past +7.5% (m_floor=0.086, w_floor=1600), then branch uniform_ca2 from it with strong shape lift holding >= +7.1%!
    specs = [
        # (name, use_prev, rounds, alpha, m_floor, w_floor, wpp, ppf, wpb, wper, wc, wmcd, wtooth, err_bud, sbase)
        ("uniform_tight", False, 50, 11000.0, 0.086, 1600.0, 0.0011, 0.115,  60.0, 0.011, 0.0012, 0.0008, 0.0016, 0.048, 710000),
        ("uniform_ca2",   True,  55,  6000.0, 0.079, 1800.0, 0.0020, 0.140, 100.0, 0.019, 0.0022, 0.0015, 0.0026, 0.054, 810000),
    ]

    prev_t2 = seed_arr
    for name, use_prev, n_r, alpha, mfl, wfl, wpp, ppf, wpb, wper, wc, wmcd, wtooth, err_bud, sbase in specs:
        ts = time.time()
        a_cur = prev_t2.copy() if use_prev else seed_arr.copy()
        for r in range(n_r):
            frac = r / max(1, n_r - 1)
            temp = 0.010 * ((1.0 - frac) ** 2) + 2e-6
            slack = 0.022 * (1.0 - frac) + 0.005 * frac
            w_pop = 250.0 * (1.0 - frac) + 1200.0 * frac
            a_cur, _ = recombine_mst_floor(
                a_cur, pop, d_arr, r_arr, area, ext_perim, cx, cy, county, mcd, n_c, n_m,
                g2.indptr, g2.indices, g2.data, edges, edge_len, med_l, ref_perim_per_dist,
                2500, sbase + r * 37, temp, slack, alpha, mfl, wfl, wpp, ppf, wpb,
                wper, wc, wmcd, w_pop, 2.4, 1.8, 2.0,
            )
            a_cur, _ = anneal_clean_floor(
                a_cur, pop, d_arr, r_arr, area, ext_perim, county, mcd, n_c, n_m,
                g2.indptr, g2.indices, g2.data, edges, edge_len, ref_perim_per_dist,
                1800000, sbase + 50000 + r * 37, temp * 0.05, slack, alpha, mfl, wfl, wpp, ppf, wpb,
                wper, wc, wmcd, w_pop, wtooth,
            )

        # Constrained border smoothing (strictly holding D+7.0%+ via max_err_budget <= 0.054!)
        a_cur, _ = smooth_constrained(
            a_cur, pop, d_arr, r_arr, area, ext_perim, county, mcd, n_c, n_m,
            g2.indptr, g2.indices, g2.data, edges, edge_len,
            max_err_budget=err_bud, slack=0.007, passes=35, seed=sbase + 90000,
        )
        # VTD population tightening <= ~1,000 while strictly holding D+7%+ floor!
        for step, (w_pop, slk, tmp) in enumerate([(3000.0, 0.006, 0.0003), (8000.0, 0.0035, 0.0001), (18000.0, 0.0020, 0.00002), (35000.0, 0.0014, 0.000003)]):
            a_cur, _ = anneal_clean_floor(
                a_cur, pop, d_arr, r_arr, area, ext_perim, county, mcd, n_c, n_m,
                g2.indptr, g2.indices, g2.data, edges, edge_len, ref_perim_per_dist,
                1200000, sbase + 95000 + step * 71, tmp, slk, alpha, mfl, wfl, wpp, ppf, wpb,
                wper, wc, wmcd, w_pop, 0.0015,
            )
        ok, comps = verify_tier_connected(a_cur, g2)
        assert ok, f"{name} disconnected on T2: {comps}"
        np.save(CACHE / f"{name}_7p_final_t2.npy", a_cur)
        prev_t2 = a_cur.copy()

        s_t2 = summarize_state(a_cur, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
        dp, dd, rr, _, _, _, _ = compute_district_state(a_cur, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
        ms = np.sort((dd - rr) / np.maximum(dd + rr, 1) * 100.0)
        print(
            f"  [{name:13s} T2-LOCK {time.time()-ts:5.1f}s] 26-0={s_t2['dem_leads']}/26 | "
            f"[{s_t2['min_margin_pp']:+6.2f}%, {s_t2['max_margin_pp']:+6.2f}%] rms={s_t2['rms_err_pp']:5.2f} | "
            f"PP={s_t2['pp_mean']:.4f} (min {s_t2['pp_min']:.4f}, med {s_t2['pp_med']:.4f}) | "
            f"perim={s_t2['perim_km']:6.0f}km | cty={s_t2['split_counties']:2d} | pop_rng={s_t2['pop_range']}",
            flush=True,
        )
        print("     low6 margins:", np.round(ms[:6], 2).tolist(), "| high5:", np.round(ms[-5:], 2).tolist(), flush=True)

        # Save pre-balance block checkpoint for exact verify_release replay!
        a_blk_pre = a_cur[t2["groups"]].copy()
        a_bal, bal_rep = balance_assignment_clean(a_blk_pre, blk, votes, blk_graph, bg, seed=sbase + 99000, rounds=55, verbose=True)
        # Relabel BOTH pre-balance and final with the exact same permutation so checkpoint replay matches 100%!
        from scipy.optimize import linear_sum_assignment
        from validate import ISLAND_EXCEPTIONS
        overlap = np.zeros((26, 26), dtype=np.int64)
        np.add.at(overlap, (a_bal, blk["baseline"]), blk["pop"])
        old, new = linear_sum_assignment(-overlap)
        mapping = np.empty(26, dtype=np.int16)
        mapping[old] = new
        islands = np.isin(blk["ids"], ISLAND_EXCEPTIONS)
        a_bal_rel = mapping[a_bal]; a_bal_rel[islands] = blk["baseline"][islands]
        a_pre_rel = mapping[a_blk_pre]; a_pre_rel[islands] = blk["baseline"][islands]

        audit = validate(a_bal_rel, blk, votes, blk_graph)
        assert audit["constraints_pass"], f"{name} FAILED hard constraints!"
        assert audit["democratic_leads_by_election"][e24] == 26, f"{name} lost 26-0!"
        np.save(CACHE / f"{name}.npy", a_bal_rel)
        np.save(CACHE / f"{name}-before-balance.npy", a_pre_rel)
        write_json(CACHE / f"balance-clean-{name}.json", bal_rep)
        print(f"  [{name:13s}] EXACT 1-PERSON PASS! pop_rng={audit['population_range']}", flush=True)

    # Also save matching relabeled before-balance checkpoint for uniform_bold!
    a_b_pre = np.load(CACHE / "uniform_bold_t2.npy")[t2["groups"]]
    a_b_fin = np.load(CACHE / "uniform_bold.npy")
    from scipy.optimize import linear_sum_assignment
    from validate import ISLAND_EXCEPTIONS
    ov = np.zeros((26, 26), dtype=np.int64)
    np.add.at(ov, (a_b_pre, a_b_fin), blk["pop"])
    old, new = linear_sum_assignment(-ov)
    mp = np.empty(26, dtype=np.int16); mp[old] = new
    isl = np.isin(blk["ids"], ISLAND_EXCEPTIONS)
    a_b_pre_rel = mp[a_b_pre]; a_b_pre_rel[isl] = blk["baseline"][isl]
    np.save(CACHE / "uniform_bold-before-balance.npy", a_b_pre_rel)

    print("\n=== RE-RENDERING VISUAL QA SHEETS WITH 7+ PLANS ===", flush=True)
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
    print(f"DONE in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
