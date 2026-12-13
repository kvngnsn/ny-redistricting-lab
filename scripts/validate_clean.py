"""Full-Resolution Clean-Uniform Redistricting Validator & Beauty/VRA Scorecard.

Computes independent, exact EPSG:5070 (Conus Albers Equal-Area, meters) geometry metrics
directly from full Census block unions (`blocks.pkl`), never from simplified display files:
  1. Hard legal & mathematical constraints via official `validate.validate(...)`.
  2. Exact Polsby-Popper (4*pi*A/P^2) and Reock (A / Area(min_bounding_circle)).
  3. CA-District-2 Fractal Wiggle Ratio:
       Wiggle(D) = Perim_exact(D) / Perim(simplify(D, min(5000m, 0.12*sqrt(A))))
     Separates bold macro-corridors (low wiggle ~1.05-1.25) from micro-fractal spaghetti (>2.0).
  4. Morphological Opening Thickness Ratio:
       Thickness(D) = Area(D.buffer(-r).buffer(+r)) / Area(D),  r = 0.035 * sqrt(Area(D))
     Catches hairline wires & pinches even when macro-elongation is allowed.
  5. Topology cleanliness: interior holes (donuts), multi-seam borders, block cut edges,
     total perimeter (km), NYC<->Upstate corridor count.
  6. Political subdivision integrity: split counties (of 62 + extra pieces) & split MCDs/towns.
  7. 2024 ACS CVAP VRA Section 2 demographic audit (majority-Black / Hispanic / Asian /
     majority-minority CVAP districts vs Official Reference).
"""

from __future__ import annotations

import argparse
import json
import math
import time
import numpy as np
import pandas as pd
import shapely
from scipy.optimize import linear_sum_assignment
from scipy.sparse import load_npz

from common import CACHE, write_json
from validate import validate, ISLAND_EXCEPTIONS

PROJ_CRS = "EPSG:5070"


def relabel_to_reference(a: np.ndarray, blk: dict) -> np.ndarray:
    """Relabel district IDs 0..25 to maximize population overlap with Official 2024 Reference,
    preserving exact Island Exception pinning to District 10."""
    overlap = np.zeros((26, 26), dtype=np.int64)
    np.add.at(overlap, (a, blk["baseline"]), blk["pop"])
    old, new = linear_sum_assignment(-overlap)
    mapping = np.empty(26, dtype=np.int16)
    mapping[old] = new
    out = mapping[a]
    islands = np.isin(blk["ids"], ISLAND_EXCEPTIONS)
    out[islands] = blk["baseline"][islands]
    return out


def _count_holes(geom) -> int:
    if geom.is_empty:
        return 0
    gtype = geom.geom_type
    if gtype == "Polygon":
        return len(geom.interiors)
    if gtype == "MultiPolygon":
        return sum(len(p.interiors) for p in geom.geoms)
    return 0


def _geom_parts_count(geom) -> int:
    if geom.is_empty:
        return 0
    gtype = geom.geom_type
    if gtype in ("LineString", "LinearRing"):
        return 1
    if gtype == "MultiLineString":
        return len(geom.geoms)
    if gtype == "GeometryCollection":
        return sum(_geom_parts_count(g) for g in geom.geoms)
    return 0


def load_projected_block_geoms() -> np.ndarray:
    """Load or cache exact EPSG:5070 Shapely geometries for all 288,819 Census blocks."""
    cache_path = CACHE / "blocks_geoms_5070.pkl"
    if cache_path.exists():
        return pd.read_pickle(cache_path)["geometry"].to_numpy()
    gdf = pd.read_pickle(CACHE / "blocks.pkl")
    gdf_proj = gdf[["geometry"]].to_crs(PROJ_CRS)
    gdf_proj.to_pickle(cache_path)
    return gdf_proj["geometry"].to_numpy()


def audit_plan_full(
    name: str,
    a: np.ndarray,
    blk: dict,
    votes: np.ndarray,
    graph,
    geom_npz: dict,
    edges: np.ndarray,
    block_geoms: np.ndarray,
    e24_idx: int,
) -> tuple[dict, list]:
    """Run complete hard-constraint, exact-geometry, CA-2 beauty, and 2024 CVAP VRA audit."""
    t0 = time.time()
    base_val = validate(a, blk, votes, graph)

    pop = blk["pop"].astype(np.int64)
    d24 = votes[:, e24_idx, 0].astype(np.int64)
    r24 = votes[:, e24_idx, 1].astype(np.int64)
    target_m = float((d24.sum() - r24.sum()) / max(float(d24.sum() + r24.sum()), 1.0))

    county = geom_npz["county"]
    mcd = geom_npz["mcd"]
    cvap = geom_npz["cvap"]  # [Total, White, Hispanic, Black, Asian]
    fips = geom_npz["county_fips"][county]
    nyc_m = np.isin(fips, ["36061", "36005", "36047", "36081", "36085"])
    wr_m = np.isin(fips, ["36119", "36087"])
    li_m = np.isin(fips, ["36059", "36103"])
    up_m = ~(nyc_m | wr_m | li_m)
    exceptions = np.isin(blk["ids"], ISLAND_EXCEPTIONS)

    # Full-resolution exact Shapely unions per district (excluding 0-pop island exception slivers from geometric shape artifacts only? No: include full district union for exactness!)
    d_geoms = []
    d_metrics = []
    for d in range(26):
        mask = a == d
        u_geom = shapely.union_all(block_geoms[mask])
        d_geoms.append(u_geom)

        area_m2 = float(shapely.area(u_geom))
        perim_m = float(shapely.length(u_geom))
        pp = (4.0 * math.pi * area_m2) / max(perim_m * perim_m, 1.0)

        mbc = shapely.minimum_bounding_circle(u_geom)
        reock = area_m2 / max(float(shapely.area(mbc)), 1.0)

        # Adaptive CA-2 Fractal Wiggle Ratio: 5km for rural districts, scaled for tiny dense NYC districts
        scale_len = math.sqrt(max(area_m2, 1.0))
        tol_m = min(5000.0, 0.12 * scale_len)
        simp = shapely.simplify(u_geom, tolerance=tol_m, preserve_topology=True)
        simp_perim = max(float(shapely.length(simp)), 1.0)
        wiggle = perim_m / simp_perim

        # Morphological Opening Thickness Ratio (erode then dilate by r = 0.035 * sqrt(Area))
        r_erode = 0.035 * scale_len
        opened = u_geom.buffer(-r_erode).buffer(r_erode)
        thickness = float(shapely.area(opened)) / max(area_m2, 1.0)

        holes = _count_holes(u_geom)
        dv, rv = int(d24[mask].sum()), int(r24[mask].sum())
        margin_24 = (dv - rv) / max(float(dv + rv), 1.0)

        # 2024 ACS CVAP shares
        cv = cvap[mask].sum(axis=0)
        cv_tot = max(float(cv[0]), 1.0)
        sh_w, sh_h, sh_b, sh_a = float(cv[1] / cv_tot), float(cv[2] / cv_tot), float(cv[3] / cv_tot), float(cv[4] / cv_tot)

        is_nyc_up = bool(pop[mask & nyc_m].sum() > 20000 and pop[mask & up_m].sum() > 20000)

        d_metrics.append(
            {
                "district": d + 1,
                "population": int(pop[mask].sum()),
                "margin_24_pp": round(margin_24 * 100.0, 2),
                "err_24_pp": round((margin_24 - target_m) * 100.0, 2),
                "min_all_elections_pp": round(base_val["districts"][d]["minimum_margin"] * 100.0, 2),
                "area_km2": round(area_m2 / 1e6, 2),
                "perim_km": round(perim_m / 1e3, 2),
                "pp": round(pp, 4),
                "reock": round(reock, 4),
                "wiggle": round(wiggle, 3),
                "thickness": round(thickness, 3),
                "holes": int(holes),
                "nyc_upstate_bridge": is_nyc_up,
                "cvap_white_pct": round(sh_w * 100.0, 1),
                "cvap_black_pct": round(sh_b * 100.0, 1),
                "cvap_hisp_pct": round(sh_h * 100.0, 1),
                "cvap_asian_pct": round(sh_a * 100.0, 1),
            }
        )

    # Multi-seam border check (pairs of districts touching in >1 disconnected line seam)
    multi_seams = 0
    for i in range(26):
        for j in range(i + 1, 26):
            if d_geoms[i].bounds[2] < d_geoms[j].bounds[0] - 1.0 or d_geoms[j].bounds[2] < d_geoms[i].bounds[0] - 1.0:
                continue
            if d_geoms[i].bounds[3] < d_geoms[j].bounds[1] - 1.0 or d_geoms[j].bounds[3] < d_geoms[i].bounds[1] - 1.0:
                continue
            inter = shapely.intersection(d_geoms[i].boundary, d_geoms[j].boundary)
            if not inter.is_empty:
                merged = shapely.line_merge(inter)
                if _geom_parts_count(merged) > 1:
                    multi_seams += 1

    # County & MCD split counts
    n_c = int(county.max()) + 1
    n_m = int(mcd.max()) + 1
    c_tab = np.zeros((n_c, 26), dtype=np.int32)
    np.add.at(c_tab, (county[~exceptions], a[~exceptions]), 1)
    c_pieces = (c_tab > 0).sum(axis=1)
    split_counties = int((c_pieces > 1).sum())
    extra_c = int(np.maximum(0, c_pieces - 1).sum())

    m_tab = np.zeros((n_m, 26), dtype=np.int32)
    np.add.at(m_tab, (mcd[~exceptions], a[~exceptions]), 1)
    m_pieces = (m_tab > 0).sum(axis=1)
    split_mcds = int((m_pieces > 1).sum())
    extra_m = int(np.maximum(0, m_pieces - 1).sum())

    cut_edges = int((a[edges[:, 0]] != a[edges[:, 1]]).sum())

    m24_arr = np.array([x["margin_24_pp"] for x in d_metrics])
    err24_arr = np.array([abs(x["err_24_pp"]) for x in d_metrics])
    pp_arr = np.array([x["pp"] for x in d_metrics])
    rk_arr = np.array([x["reock"] for x in d_metrics])
    wig_arr = np.array([x["wiggle"] for x in d_metrics])
    thk_arr = np.array([x["thickness"] for x in d_metrics])

    summary = {
        "name": name,
        "constraints_pass": bool(base_val["constraints_pass"]),
        "population_range": int(base_val["population_range"]),
        "connected_districts": int(base_val["connected_districts"]),
        "dem_leads_24": int((m24_arr > 0).sum()),
        "robust_dem_all_13": int(base_val["robust_democratic_districts"]),
        "dem_leads_by_election": base_val["democratic_leads_by_election"],
        "statewide_24_pp": round(target_m * 100.0, 2),
        "min_margin_24_pp": round(float(m24_arr.min()), 2),
        "max_margin_24_pp": round(float(m24_arr.max()), 2),
        "max_err_24_pp": round(float(err24_arr.max()), 2),
        "rms_err_24_pp": round(float(np.sqrt(np.mean(err24_arr ** 2))), 2),
        "min_margin_all_elections_pp": round(float(base_val["minimum_margin"] * 100.0), 2),
        "pp_mean": round(float(pp_arr.mean()), 4),
        "pp_min": round(float(pp_arr.min()), 4),
        "pp_med": round(float(np.median(pp_arr)), 4),
        "reock_mean": round(float(rk_arr.mean()), 4),
        "reock_min": round(float(rk_arr.min()), 4),
        "wiggle_mean": round(float(wig_arr.mean()), 3),
        "wiggle_p90": round(float(np.percentile(wig_arr, 90)), 3),
        "wiggle_max": round(float(wig_arr.max()), 3),
        "thickness_mean": round(float(thk_arr.mean()), 3),
        "thickness_min": round(float(thk_arr.min()), 3),
        "interior_holes": int(sum(x["holes"] for x in d_metrics)),
        "multi_seams": int(multi_seams),
        "total_perim_km": round(float(sum(x["perim_km"] for x in d_metrics)), 1),
        "block_cut_edges": cut_edges,
        "split_counties": split_counties,
        "extra_county_pieces": extra_c,
        "split_mcds": split_mcds,
        "extra_mcd_pieces": extra_m,
        "nyc_upstate_bridges": int(sum(1 for x in d_metrics if x["nyc_upstate_bridge"])),
        "vra_cvap": {
            "maj_black_50": int(sum(1 for x in d_metrics if x["cvap_black_pct"] >= 50.0)),
            "maj_hisp_50": int(sum(1 for x in d_metrics if x["cvap_hisp_pct"] >= 50.0)),
            "maj_asian_50": int(sum(1 for x in d_metrics if x["cvap_asian_pct"] >= 50.0)),
            "maj_minority_50": int(sum(1 for x in d_metrics if x["cvap_white_pct"] < 50.0)),
            "opp_black_40": int(sum(1 for x in d_metrics if x["cvap_black_pct"] >= 40.0)),
            "opp_hisp_40": int(sum(1 for x in d_metrics if x["cvap_hisp_pct"] >= 40.0)),
            "opp_asian_40": int(sum(1 for x in d_metrics if x["cvap_asian_pct"] >= 40.0)),
        },
        "audit_seconds": round(time.time() - t0, 2),
        "districts": d_metrics,
    }
    return summary, d_geoms


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plans", nargs="+", required=True, help="Pairs of label:npy_filename_in_cache (or reference)")
    p.add_argument("--out", default="clean-audit.json")
    args = p.parse_args()

    blk = np.load(CACHE / "blocks.npz")
    votes = np.load(CACHE / "votes.npy")
    graph = load_npz(CACHE / "graph.npz")
    geom_npz = np.load(CACHE / "block_geom_5070.npz")
    edges = np.load(CACHE / "edges.npy")
    elections = json.loads((CACHE / "elections.json").read_text())
    e24_idx = next(i for i, e in enumerate(elections) if e["id"] == "24_PRES")
    block_geoms = load_projected_block_geoms()

    report = {}
    for spec in args.plans:
        if ":" in spec:
            label, fname = spec.split(":", 1)
            a = np.load(CACHE / fname)
        else:
            label = spec
            a = blk["baseline"] if spec == "reference" else np.load(CACHE / f"{spec}.npy")
        res, _ = audit_plan_full(label, a, blk, votes, graph, geom_npz, edges, block_geoms, e24_idx)
        report[label] = res
        brief = {k: v for k, v in res.items() if k not in ("districts", "dem_leads_by_election")}
        print(f"=== {label} ===\n{json.dumps(brief)}", flush=True)

    write_json(CACHE / args.out, report)


if __name__ == "__main__":
    main()
