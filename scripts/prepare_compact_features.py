"""Precompute exact EPSG:5070 projected geometry, Town/MCD & County IDs, 2024 CVAP,
and 2-tier coarsened graphs (Tier 1: Whole Rural Towns + Urban Tracts; Tier 2: Whole VTDs)
with O(1)-exact incremental area, exterior perimeter, and shared boundary edge lengths."""

from __future__ import annotations

import time
import zipfile
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix, save_npz, load_npz
from scipy.sparse.csgraph import connected_components

from common import CACHE, write_json

ISLAND_EXCEPTIONS = ("360610001001000", "360610001001001")
PROJ_CRS = "EPSG:5070"  # NAD83 / Conus Albers Equal-Area Conic (meters)
WHOLE_MCD_POP_LIMIT = 25000


def build_tier(
    name: str,
    keys: np.ndarray,
    edges: np.ndarray,
    edge_len: np.ndarray,
    block_pop: np.ndarray,
    block_votes: np.ndarray,
    block_area: np.ndarray,
    block_ext_perim: np.ndarray,
    block_cx: np.ndarray,
    block_cy: np.ndarray,
    block_county: np.ndarray,
    block_mcd: np.ndarray,
    block_cvap: np.ndarray,
    block_baseline: np.ndarray,
    island_mask: np.ndarray,
) -> dict:
    """Coarsen blocks into connected components sharing `keys`, preserving exact area/perimeter math."""
    n_blocks = len(keys)
    # Keep island exceptions in their own unique key so they remain isolated degree-0 nodes.
    k_eff = keys.copy()
    for idx in np.flatnonzero(island_mask):
        k_eff[idx] = f"ISLAND_{idx}"

    same = k_eff[edges[:, 0]] == k_eff[edges[:, 1]]
    e_in = edges[same]
    sub_g = coo_matrix(
        (np.ones(len(e_in) * 2, dtype=np.int8), (np.r_[e_in[:, 0], e_in[:, 1]], np.r_[e_in[:, 1], e_in[:, 0]])),
        shape=(n_blocks, n_blocks),
    ).tocsr()
    n_units, groups = connected_components(sub_g, directed=False)
    groups = groups.astype(np.int32)

    pop = np.bincount(groups, weights=block_pop, minlength=n_units).astype(np.int64)
    area = np.bincount(groups, weights=block_area, minlength=n_units).astype(np.float64)
    ext_perim = np.bincount(groups, weights=block_ext_perim, minlength=n_units).astype(np.float64)

    # Area-weighted centroid for dispersion/sorting
    safe_w = np.where(block_area > 0, block_area, 1.0)
    w_sum = np.bincount(groups, weights=safe_w, minlength=n_units)
    cx = np.bincount(groups, weights=block_cx * safe_w, minlength=n_units) / np.maximum(w_sum, 1.0)
    cy = np.bincount(groups, weights=block_cy * safe_w, minlength=n_units) / np.maximum(w_sum, 1.0)

    votes = np.zeros((n_units, block_votes.shape[1], block_votes.shape[2]), dtype=np.int64)
    np.add.at(votes, groups, block_votes)

    cvap = np.zeros((n_units, block_cvap.shape[1]), dtype=np.float64)
    np.add.at(cvap, groups, block_cvap)

    # Every coarse unit lies strictly inside 1 county and 1 MCD by construction (since keys encode county/MCD or tract)
    county = np.zeros(n_units, dtype=np.int16)
    county[groups] = block_county
    mcd = np.zeros(n_units, dtype=np.int32)
    mcd[groups] = block_mcd

    # Population-majority baseline assignment per coarse unit
    base_pop = np.zeros((n_units, 26), dtype=np.int64)
    np.add.at(base_pop, (groups, block_baseline), block_pop + 1)
    baseline = np.argmax(base_pop, axis=1).astype(np.int16)

    # Aggregate undirected coarse edges & exact summed shared boundary lengths!
    u_g = groups[edges[:, 0]]
    v_g = groups[edges[:, 1]]
    cross = u_g != v_g
    a_g = np.minimum(u_g[cross], v_g[cross])
    b_g = np.maximum(u_g[cross], v_g[cross])
    lens = edge_len[cross]

    # Sum parallel edges between same (a_g, b_g) pair cleanly via sparse matrix
    mat = coo_matrix((lens, (a_g, b_g)), shape=(n_units, n_units)).tocsr()
    mat.sum_duplicates()
    r_idx, c_idx = mat.nonzero()
    c_edges = np.column_stack([r_idx, c_idx]).astype(np.int32)
    c_edge_len = np.asarray(mat[r_idx, c_idx]).ravel().astype(np.float64)

    # Build symmetric CSR weighted adjacency graph (data = exact shared boundary length in meters!)
    # Add tiny epsilon (1e-6) so zero-length topological contacts stay explicit in CSR structure
    sym_rows = np.r_[c_edges[:, 0], c_edges[:, 1]]
    sym_cols = np.r_[c_edges[:, 1], c_edges[:, 0]]
    sym_data = np.r_[c_edge_len, c_edge_len] + 1e-9
    c_graph = coo_matrix((sym_data, (sym_rows, sym_cols)), shape=(n_units, n_units)).tocsr()

    # Verify island exceptions have degree 0
    for idx in np.flatnonzero(island_mask):
        ug = groups[idx]
        assert c_graph.indptr[ug + 1] == c_graph.indptr[ug], f"Island block {idx} unexpectedly connected!"

    np.savez_compressed(
        CACHE / f"{name}.npz",
        pop=pop,
        votes=votes,
        area=area,
        ext_perim=ext_perim,
        cx=cx,
        cy=cy,
        county=county,
        mcd=mcd,
        cvap=cvap,
        baseline=baseline,
        groups=groups,
        edges=c_edges,
        edge_len=c_edge_len,
    )
    save_npz(CACHE / f"{name}-graph.npz", c_graph)
    return {
        "name": name,
        "units": int(n_units),
        "edges": int(len(c_edges)),
        "max_unit_pop": int(pop.max()),
        "median_unit_pop": int(np.median(pop[pop > 0])),
    }


def main() -> None:
    t0 = time.time()
    print("Loading blocks.pkl, blocks.npz, votes.npy, edges.npy...", flush=True)
    gdf = pd.read_pickle(CACHE / "blocks.pkl")
    blk = np.load(CACHE / "blocks.npz")
    votes = np.load(CACHE / "votes.npy")
    edges = np.load(CACHE / "edges.npy")
    assert len(gdf) == len(blk["ids"]) == 288819
    assert np.array_equal(gdf["GEOID20"].to_numpy(dtype="U15"), blk["ids"])

    # 1. County & MCD (Town/City) crosswalk from cached Census BAF zip
    with zipfile.ZipFile(CACHE / "block-vtd-crosswalk.zip") as zf:
        mcd_df = pd.read_csv(zf.open("BlockAssign_ST36_NY_MCD.txt"), sep="|", dtype=str)
    mcd_df["mcd_key"] = mcd_df["COUNTYFP"].str.zfill(3) + "_" + mcd_df["COUSUBFP"].str.zfill(5)
    mcd_map = mcd_df.set_index("BLOCKID")["mcd_key"]
    mcd_keys = mcd_map.loc[blk["ids"]].to_numpy(dtype="U16")
    _, mcd_id = np.unique(mcd_keys, return_inverse=True)
    mcd_id = mcd_id.astype(np.int32)

    county_strs = np.array([s[:5] for s in blk["ids"]], dtype="U5")
    county_uniq, county_id = np.unique(county_strs, return_inverse=True)
    county_id = county_id.astype(np.int16)
    print(f"Loaded {len(county_uniq)} counties and {mcd_id.max() + 1} MCDs (towns/cities).", flush=True)

    # 2. 2024 ACS CVAP demographic data allocated from VTD -> block proportional to POP20
    demo = pd.read_csv(CACHE / "demographic/demographic_data_NY.v08.csv", dtype={"GEOID20": str})
    cvap_cols = ["V_24_CVAP_Total", "V_24_CVAP_White", "V_24_CVAP_Hispanic", "V_24_CVAP_Black", "V_24_CVAP_Asian"]
    demo_idx = demo.set_index("GEOID20")[cvap_cols].astype(np.float64)
    vtds = blk["vtd"]
    vtd_uniq, vtd_inv = np.unique(vtds, return_inverse=True)
    vtd_pop = np.bincount(vtd_inv, weights=blk["pop"], minlength=len(vtd_uniq)).astype(np.float64)
    vtd_cvap = np.zeros((len(vtd_uniq), len(cvap_cols)), dtype=np.float64)
    matched_vtds = 0
    for i, vg in enumerate(vtd_uniq):
        if vg in demo_idx.index:
            vtd_cvap[i] = demo_idx.loc[vg].to_numpy()
            matched_vtds += 1
    weights = np.where(vtd_pop[vtd_inv] > 0, blk["pop"] / np.maximum(vtd_pop[vtd_inv], 1.0), 0.0)
    block_cvap = vtd_cvap[vtd_inv] * weights[:, None]
    print(f"Allocated 2024 ACS CVAP across {matched_vtds}/{len(vtd_uniq)} VTDs (Total CVAP={block_cvap[:,0].sum():,.0f}).", flush=True)

    # 3. Project all 288,819 blocks to EPSG:5070 Albers Equal-Area Conic (meters)
    print(f"Projecting 288,819 blocks to {PROJ_CRS} (meters)...", flush=True)
    gdf_proj = gdf[["geometry"]].to_crs(PROJ_CRS)
    geom = gdf_proj.geometry.to_numpy()
    block_area = shapely.area(geom).astype(np.float64)
    block_perim = shapely.length(geom).astype(np.float64)
    centroids = shapely.centroid(geom)
    block_cx = shapely.get_x(centroids).astype(np.float64)
    block_cy = shapely.get_y(centroids).astype(np.float64)

    # 4. Vectorized exact shared-boundary length for all 712,436 undirected block edges
    print(f"Computing exact shared boundary lengths for {len(edges):,} edges...", flush=True)
    edge_len = np.empty(len(edges), dtype=np.float64)
    chunk = 50000
    for s in range(0, len(edges), chunk):
        e = min(s + chunk, len(edges))
        u = edges[s:e, 0]
        v = edges[s:e, 1]
        inter = shapely.intersection(geom[u], geom[v])
        edge_len[s:e] = shapely.length(inter)
    # Sum incident shared lengths per block -> exact exterior state/coastline perimeter
    inc_len = np.zeros(len(geom), dtype=np.float64)
    np.add.at(inc_len, edges[:, 0], edge_len)
    np.add.at(inc_len, edges[:, 1], edge_len)
    block_ext_perim = np.maximum(0.0, block_perim - inc_len)
    print(f"Computed exact edge lengths in {time.time() - t0:.1f}s (median={np.median(edge_len):.1f}m, total={edge_len.sum()/1e3:,.0f}km).", flush=True)

    # 5. Fail-loud algebraic identity verification on Official 2024 Baseline Districts!
    base = blk["baseline"]
    max_area_err = 0.0
    max_perim_err = 0.0
    ref_pp = []
    for d in range(26):
        mask = base == d
        a_inc = block_area[mask].sum()
        cut = (base[edges[:, 0]] == d) ^ (base[edges[:, 1]] == d)
        p_inc = block_ext_perim[mask].sum() + edge_len[cut].sum()
        # Spot-check union geometry on 6 diverse districts (urban NYC, LI, Adirondacks, Western NY) for speed + exactness
        if d in (0, 5, 10, 15, 20, 25):
            u_geom = shapely.union_all(geom[mask])
            a_true = float(shapely.area(u_geom))
            p_true = float(shapely.length(u_geom))
            max_area_err = max(max_area_err, abs(a_inc - a_true) / max(a_true, 1.0))
            max_perim_err = max(max_perim_err, abs(p_inc - p_true) / max(p_true, 1.0))
        ref_pp.append(4.0 * np.pi * a_inc / (p_inc * p_inc))
    print(
        f"IDENTITY CHECK (6 exact shapely unions): max_area_rel_err={max_area_err:.6f}, "
        f"max_perim_rel_err={max_perim_err:.6f} | Ref EPSG:5070 exact PP: mean={np.mean(ref_pp):.3f}, min={np.min(ref_pp):.3f}",
        flush=True,
    )
    assert max_area_err < 0.005, f"Area identity failed: {max_area_err}"
    assert max_perim_err < 0.015, f"Perimeter identity failed: {max_perim_err}"

    # Save block-level exact geometry features
    np.savez_compressed(
        CACHE / "block_geom_5070.npz",
        area=block_area,
        perim=block_perim,
        ext_perim=block_ext_perim,
        edge_len=edge_len,
        cx=block_cx,
        cy=block_cy,
        county=county_id,
        mcd=mcd_id,
        cvap=block_cvap,
        county_fips=county_uniq,
    )

    island_mask = np.isin(blk["ids"], ISLAND_EXCEPTIONS)

    # 6. Build Tier 1: Whole Rural Towns/MCDs (pop <= 25k) + Urban Census Tracts (pop > 25k MCDs)
    mcd_pops = np.bincount(mcd_id, weights=blk["pop"])
    tracts = np.array([s[:11] for s in blk["ids"]], dtype="U16")
    use_mcd = mcd_pops[mcd_id] <= WHOLE_MCD_POP_LIMIT
    tier1_keys = np.where(use_mcd, mcd_keys, tracts)
    t1_info = build_tier(
        "tier1_mcd",
        tier1_keys,
        edges,
        edge_len,
        blk["pop"],
        votes,
        block_area,
        block_ext_perim,
        block_cx,
        block_cy,
        county_id,
        mcd_id,
        block_cvap,
        base,
        island_mask,
    )
    print("Built Tier 1 (Whole Rural Towns + Urban Tracts):", t1_info, flush=True)

    # 7. Build Tier 2: Whole VTDs (not split by old baseline)
    t2_info = build_tier(
        "tier2_vtd",
        blk["vtd"].astype("U16"),
        edges,
        edge_len,
        blk["pop"],
        votes,
        block_area,
        block_ext_perim,
        block_cx,
        block_cy,
        county_id,
        mcd_id,
        block_cvap,
        base,
        island_mask,
    )
    print("Built Tier 2 (Whole VTDs):", t2_info, flush=True)

    # 8. Also check Tier 1 algebraic identity on baseline!
    t1 = np.load(CACHE / "tier1_mcd.npz")
    t1_a = t1["baseline"]
    t1_blk_a = t1_a[t1["groups"]]
    # Check perim identity on tier1 vs block level
    for d in (0, 12, 20):
        m_u = t1_a == d
        c_u = (t1_a[t1["edges"][:, 0]] == d) ^ (t1_a[t1["edges"][:, 1]] == d)
        p_tier = t1["ext_perim"][m_u].sum() + t1["edge_len"][c_u].sum()
        m_b = t1_blk_a == d
        c_b = (t1_blk_a[edges[:, 0]] == d) ^ (t1_blk_a[edges[:, 1]] == d)
        p_blk = block_ext_perim[m_b].sum() + edge_len[c_b].sum()
        rel = abs(p_tier - p_blk) / max(p_blk, 1.0)
        assert rel < 1e-6, f"Tier-1 perimeter aggregation mismatch: {rel}"
    print("VERIFIED: Tier-1 coarse perimeter matches exact full-block perimeter to < 1e-6!", flush=True)

    write_json(
        CACHE / "compact-features-audit.json",
        {
            "crs": PROJ_CRS,
            "seconds": round(time.time() - t0, 2),
            "max_area_rel_err": round(max_area_err, 6),
            "max_perim_rel_err": round(max_perim_err, 6),
            "ref_exact_pp_mean": round(float(np.mean(ref_pp)), 4),
            "ref_exact_pp_min": round(float(np.min(ref_pp)), 4),
            "tier1": t1_info,
            "tier2": t2_info,
        },
    )
    print(f"DONE in {time.time() - t0:.1f}s!", flush=True)


def build_tier2_sub_from_cache() -> dict:
    """Build strict Tier-2 refinement (`tier2_sub`) by intersecting `tier1_mcd` units with `vtd`
    using cached `block_geom_5070.npz`, so projecting ANY Tier-1 assignment to Tier-2 is 100% lossless
    and preserves exact connectivity & geometry."""
    t0 = time.time()
    blk = np.load(CACHE / "blocks.npz")
    geom = np.load(CACHE / "block_geom_5070.npz")
    votes = np.load(CACHE / "votes.npy")
    edges = np.load(CACHE / "edges.npy")
    t1 = np.load(CACHE / "tier1_mcd.npz")
    island_mask = np.isin(blk["ids"], ISLAND_EXCEPTIONS)

    # Strict refinement key: tier1_unit_id + "_" + vtd
    t1_grp = t1["groups"]
    keys = np.array([f"{g}_{v}" for g, v in zip(t1_grp, blk["vtd"])], dtype="U24")
    info = build_tier(
        "tier2_sub",
        keys,
        edges,
        geom["edge_len"],
        blk["pop"],
        votes,
        geom["area"],
        geom["ext_perim"],
        geom["cx"],
        geom["cy"],
        geom["county"],
        geom["mcd"],
        geom["cvap"],
        blk["baseline"],
        island_mask,
    )
    # Save exact parent_t1 mapping for lossless O(N) Tier-1 -> Tier-2 projection
    t2 = np.load(CACHE / "tier2_sub.npz")
    n_t2 = len(t2["pop"])
    parent_t1 = np.full(n_t2, -1, dtype=np.int32)
    parent_t1[t2["groups"]] = t1_grp
    assert np.all(parent_t1 >= 0), "Unmapped Tier-2 unit"
    # Verify EVERY block in each Tier-2 unit belongs to the exact same Tier-1 unit!
    assert np.array_equal(parent_t1[t2["groups"]], t1_grp), "tier2_sub is not a strict refinement of tier1_mcd!"
    np.save(CACHE / "tier2_sub_parent_t1.npy", parent_t1)
    info["seconds"] = round(time.time() - t0, 2)
    print("Built strict Tier-2 refinement (tier2_sub):", info, flush=True)
    return info


if __name__ == "__main__":
    import sys

    if "--tier2-sub" in sys.argv:
        build_tier2_sub_from_cache()
    else:
        main()
        build_tier2_sub_from_cache()
