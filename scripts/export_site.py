"""Publish compact explorer assets plus complete, reusable block assignments and EPSG:5070 beauty/VRA metrics."""
import argparse
import csv
import gzip
import json
import shutil
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import load_npz
from common import ROOT, CACHE, PUBLIC, write_json
from validate import validate
from validate_clean import audit_plan_full, load_projected_block_geoms


def geometry_export(blocks, assignment, name):
    features = []
    bboxes = {}
    for district in range(26):
        geometries = blocks.geometry.to_numpy()[assignment == district]
        shape = shapely.union_all(geometries)
        bbox = shapely.bounds(shape).tolist()
        bboxes[district + 1] = bbox
        # Display-only topology-preserving simplification. Exact block assignments
        # and full-resolution source geometry remain the analytical authority.
        simplified = shapely.simplify(shape, 0.00065, preserve_topology=True)
        features.append(
            {
                "type": "Feature",
                "id": district + 1,
                "properties": {"district": district + 1},
                "geometry": json.loads(shapely.to_geojson(simplified)),
            }
        )
        print("Export", name, district + 1, flush=True)
    write_json(
        PUBLIC / f"{name}.geojson",
        {"type": "FeatureCollection", "name": f"New York {name}; display simplification only", "features": features},
    )
    return bboxes


def write_checkpoint_diff(name: str, assignment: np.ndarray) -> None:
    """Save reproducible before-balance checkpoint + finish diff CSV for verify_release.py."""
    pre_path = CACHE / f"{name}-before-balance.npy"
    if not pre_path.exists():
        return
    pre = np.load(pre_path)
    ckpt_dir = ROOT / "research/checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    np.save(ckpt_dir / f"{name}-before-balance.npy", pre)
    with gzip.open(ckpt_dir / f"{name}-finish.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block_index", "district_zero_based"])
        w.writerows((int(i), int(assignment[i])) for i in np.flatnonzero(assignment != pre))
    bal_log = CACHE / f"balance-clean-{name}.json"
    if bal_log.exists():
        shutil.copyfile(bal_log, ROOT / f"research/balance-clean-{name}.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--units", action="store_true")
    parser.add_argument("--reuse-geometry", action="store_true")
    args = parser.parse_args()

    block = np.load(CACHE / "blocks.npz")
    blocks = pd.read_pickle(CACHE / "blocks.pkl")
    votes = np.load(CACHE / "votes.npy")
    graph = load_npz(CACHE / "graph.npz")
    geom_npz = np.load(CACHE / "block_geom_5070.npz")
    edges = np.load(CACHE / "edges.npy")
    block_geoms_5070 = load_projected_block_geoms()

    elections = json.loads((CACHE / "elections.json").read_text())
    e24_idx = next(i for i, e in enumerate(elections) if e["id"] == "24_PRES")
    coverage = json.loads((CACHE / "nyt-allocation-audit.json").read_text())

    plan_specs = []
    if (CACHE / "uniform_ca2.npy").exists():
        plan_specs.append(("uniform_ca2", "Clean Uniform · CA-2 (D+7.1%+)", np.load(CACHE / "uniform_ca2.npy")))
    if (CACHE / "uniform_bold.npy").exists():
        plan_specs.append(("uniform_bold", "Clean Uniform · Bold (Max PP)", np.load(CACHE / "uniform_bold.npy")))
    if (CACHE / "uniform_tight.npy").exists():
        plan_specs.append(("uniform_tight", "Clean Uniform · Tight (D+7.3%+)", np.load(CACHE / "uniform_tight.npy")))
    if (CACHE / "statewide.npy").exists():
        plan_specs.append(("statewide", "Statewide margin search", np.load(CACHE / "statewide.npy")))
    plan_specs.extend(
        [
            ("candidate", "2024 sweep", np.load(CACHE / "candidate.npy")),
            ("stress", "Historical stress search", np.load(CACHE / "stress.npy")),
            ("reference", "2024 adopted map", block["baseline"]),
        ]
    )

    descriptions = {
        "uniform_ca2": "Hero CA-2 clean-uniform plan: all 26 districts clear D+7.0% in 2024 while replacing fractal spaghetti with bold, whole-town-snapped corridors (18x higher Polsby-Popper and 80% fewer block cuts than the unconstrained v1 search).",
        "uniform_bold": "Cleanest CA-2 whole-town geometry (Polsby-Popper 0.166, 0 multi-seams, 87% fewer cut edges than v1) while achieving a 26–0 Democratic sweep in 2024.",
        "uniform_tight": "Maximum statewide-margin compression (D+7.25% to D+16.96%, RMS error 4.00 pp — tighter than unconstrained v1) while retaining bold, clean corridor boundaries (15x higher Polsby-Popper).",
        "statewide": "Legacy unconstrained v1 search targeting the statewide 2024 two-party margin without compactness or county-split regularization. Retained as a visual baseline.",
        "candidate": "Optimized for Democratic leads in all 26 districts in the modeled 2024 presidential vote. Earlier elections are stress tests, not guarantees.",
        "stress": "Optimized against each district’s weakest margin across all 13 elections. The displayed result is a finite search, not a proof of optimality.",
        "reference": "Official February 28, 2024 congressional block assignments, evaluated using the same historical election panel.",
    }

    previous = json.loads((PUBLIC / "summary.json").read_text()) if args.reuse_geometry else None
    plans = []
    audits = {}
    for name, title, assignment in plan_specs:
        audit = validate(assignment, block, votes, graph)
        audits[name] = audit
        if name.startswith("uniform_"):
            write_checkpoint_diff(name, assignment)

        # Exact full-resolution EPSG:5070 compactness, wiggle, thickness, county/town, and 2024 CVAP metrics
        clean_res, _ = audit_plan_full(name, assignment, block, votes, graph, geom_npz, edges, block_geoms_5070, e24_idx)

        old = next((p for p in previous["plans"] if p["id"] == name), None) if previous else None
        same = False
        if old and (PUBLIC / old["assignments"]).exists() and (PUBLIC / old["file"]).exists():
            with gzip.open(PUBLIC / old["assignments"], "rt") as f:
                existing = np.array([int(r["district"]) - 1 for r in csv.DictReader(f)], np.int16)
            same = np.array_equal(existing, assignment)
        bbox = {d["id"]: d["bbox"] for d in old["districts"]} if same else geometry_export(blocks, assignment, name)
        if not same:
            with gzip.open(PUBLIC / f"{name}-block-assignments.csv.gz", "wt", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["GEOID20", "district"])
                writer.writerows(zip(block["ids"], assignment + 1))

        districts = audit["districts"]
        for d, cm in zip(districts, clean_res["districts"]):
            d["bbox"] = bbox[d["id"]]
            d["pp"] = cm["pp"]
            d["wiggle"] = cm["wiggle"]
            d["thickness"] = cm["thickness"]
            d["cvap_white_pct"] = cm["cvap_white_pct"]
            d["cvap_black_pct"] = cm["cvap_black_pct"]
            d["cvap_hisp_pct"] = cm["cvap_hisp_pct"]
            d["cvap_asian_pct"] = cm["cvap_asian_pct"]

        geom_summary = {
            "pp_mean": clean_res["pp_mean"],
            "pp_min": clean_res["pp_min"],
            "pp_med": clean_res["pp_med"],
            "reock_mean": clean_res["reock_mean"],
            "wiggle_mean": clean_res["wiggle_mean"],
            "wiggle_max": clean_res["wiggle_max"],
            "thickness_mean": clean_res["thickness_mean"],
            "thickness_min": clean_res["thickness_min"],
            "interior_holes": clean_res["interior_holes"],
            "multi_seams": clean_res["multi_seams"],
            "total_perim_km": clean_res["total_perim_km"],
            "block_cut_edges": clean_res["block_cut_edges"],
            "split_counties": clean_res["split_counties"],
            "extra_county_pieces": clean_res["extra_county_pieces"],
            "split_mcds": clean_res["split_mcds"],
            "nyc_upstate_bridges": clean_res["nyc_upstate_bridges"],
            "vra_cvap": clean_res["vra_cvap"],
        }

        plans.append(
            {
                "id": name,
                "name": title,
                "description": descriptions[name],
                "file": f"{name}.geojson",
                "assignments": f"{name}-block-assignments.csv.gz",
                "validation": {k: v for k, v in audit.items() if k != "districts"},
                "geometry_metrics": geom_summary,
                "districts": districts,
            }
        )

    summary = {
        "schema_version": 2,
        "state": "New York",
        "built_date": "2026-12-13",
        "blocks": len(block["ids"]),
        "population": int(block["pop"].sum()),
        "district_count": 26,
        "elections": elections,
        "plans": plans,
        "coverage": coverage,
        "source_vtd_count": 14191,
        "source_precinct_count_2024": 12984,
        "data_notice": "MIT applies to software only. DRA-derived historical data: CC BY-SA 4.0 plus no sale. NYT 2024 data and derived results: C-UDA, noncommercial with attribution. See docs/DATA-LICENSES.md.",
    }
    write_json(PUBLIC / "summary.json", summary)
    write_json(PUBLIC / "validation.json", audits)

    if args.units or not (PUBLIC / "voting-units.geojson").exists():
        v = pd.read_pickle(CACHE / "vtd.pkl")
        index = {gid: i for i, gid in enumerate(v.GEOID20)}
        group = np.array([index[g] for g in block["vtd"]])
        totals = np.zeros((len(v), votes.shape[1], 3), np.int64)
        np.add.at(totals, group, votes)
        populations = np.bincount(group, weights=block["pop"]).astype(int)
        features = []
        for i, row in v.iterrows():
            props = {"geoid": row.GEOID20, "population": int(populations[i])}
            for e in range(votes.shape[1]):
                d, r = totals[i, e, :2]
                props[f"m{e}"] = round(100 * float(d - r) / (d + r), 3) if d + r else None
            features.append(
                {
                    "type": "Feature",
                    "properties": props,
                    "geometry": json.loads(shapely.to_geojson(shapely.simplify(row.geometry, 0.0008, preserve_topology=True))),
                }
            )
        write_json(PUBLIC / "voting-units.geojson", {"type": "FeatureCollection", "features": features})

    write_json(PUBLIC / "source-manifest.json", json.loads((CACHE / "downloads.json").read_text()))
    research = ROOT / "research"
    research.mkdir(exist_ok=True)
    for filename in ["recombination-log.json", "recombination-sweep-log.json", "balance-sweep-log.json", "balance-stress-log.json"]:
        if (CACHE / filename).exists():
            shutil.copyfile(CACHE / filename, research / filename)
    for filename in ["geometry-audit.json", "nyt-allocation-audit.json"]:
        if (CACHE / filename).exists():
            shutil.copyfile(CACHE / filename, research / filename)
    for path in sorted(PUBLIC.glob("*")):
        if path.is_file():
            print(path.name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
