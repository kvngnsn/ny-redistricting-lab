"""Compactness-Preserving Exact 1-Person Integer Balancer (Zero-Shredding).

3-step clean exact balancing pipeline:
  1. `smooth_zero_blocks`: Deterministically snaps 0-pop / 0-vote boundary spikes into their
     majority-neighbor district (strictly shortening perimeter).
  2. `slide_boundary_balance`: Smoothly slides borders between over-populated and under-populated
     districts using small populated blocks (and crossing 0-pop river/highway seams only where
     needed), preferring moves that preserve county lines and maintain/improve local smoothness
     (`deg_dst >= deg_src`), driving total population error down to < 300 people.
  3. Connected fixed-core + county/smoothness-ranked bidirectional subset-sum DP (`make_pool`
     + `subset`) finishes the final few hundred people to EXACT <= 1 person range (`23 x 776,971`
     + `3 x 776,972`), followed by a final vote-invariant `smooth_zero_blocks` polish and strict
     `validate.validate(...)` assertion.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict, deque
import numpy as np
from numba import njit
from scipy.sparse import load_npz

from common import CACHE, write_json
from connected_core import make_pool
from optimize import donor_connected
from balance import subset, shake_zeros
from validate import validate, ISLAND_EXCEPTIONS


@njit(cache=True)
def restore_zero_blocks(
    a: np.ndarray,
    a_orig: np.ndarray,
    pop: np.ndarray,
    zero_vote: np.ndarray,
    is_island: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    passes: int,
) -> int:
    """Restore moved 0-pop / 0-vote blocks back to their clean original Tier-1/Tier-2 assignment
    whenever connected, erasing 99%+ of zero-pop fuzz introduced during exact integer balancing."""
    n = len(a)
    visited = np.zeros(n, dtype=np.int64)
    queue = np.empty(n, dtype=np.int32)
    stamp = np.int64(1)
    total = 0
    for _ in range(passes):
        moved = 0
        for u in range(n):
            if pop[u] != 0 or not zero_vote[u] or is_island[u]:
                continue
            cur = int(a[u])
            orig = int(a_orig[u])
            if cur == orig:
                continue
            touches_orig = False
            for k in range(indptr[u], indptr[u + 1]):
                if int(a[indices[k]]) == orig:
                    touches_orig = True
                    break
            if not touches_orig:
                continue
            stamp += 1
            if donor_connected(u, cur, a, indptr, indices, visited, stamp, queue):
                a[u] = orig
                moved += 1
        total += moved
        if moved == 0:
            break
    return total


@njit(cache=True)
def smooth_zero_blocks(
    a: np.ndarray,
    pop: np.ndarray,
    zero_vote: np.ndarray,
    is_island: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    passes: int,
) -> int:
    """Deterministically smooth 0-pop, 0-vote boundary blocks strictly reducing jaggedness."""
    n = len(a)
    visited = np.zeros(n, dtype=np.int64)
    queue = np.empty(n, dtype=np.int32)
    stamp = np.int64(1)
    total_moved = 0

    for _ in range(passes):
        moved = 0
        for u in range(n):
            if pop[u] != 0 or not zero_vote[u] or is_island[u]:
                continue
            x = int(a[u])
            start = indptr[u]
            end = indptr[u + 1]
            if start == end:
                continue
            deg_x = 0
            has_other = False
            for k in range(start, end):
                aw = int(a[indices[k]])
                if aw == x:
                    deg_x += 1
                else:
                    has_other = True
            if not has_other:
                continue
            best_y = -1
            best_deg_y = 0
            for k in range(start, end):
                cy = int(a[indices[k]])
                if cy == x:
                    continue
                dy = 0
                for k2 in range(start, end):
                    if int(a[indices[k2]]) == cy:
                        dy += 1
                if dy > best_deg_y:
                    best_deg_y = dy
                    best_y = cy
            if best_y >= 0 and best_deg_y > deg_x:
                stamp += 1
                if donor_connected(u, x, a, indptr, indices, visited, stamp, queue):
                    a[u] = best_y
                    moved += 1
        total_moved += moved
        if moved == 0:
            break
    return total_moved


@njit(cache=True)
def slide_boundary_balance(
    a: np.ndarray,
    pop: np.ndarray,
    county: np.ndarray,
    is_island: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    edges: np.ndarray,
    target: np.ndarray,
    attempts: int,
    seed: int,
    allow_zero_bridge: bool,
) -> tuple[int, int]:
    """Smoothly slide district borders to reduce sum(|dp - target|) near zero while preferring
    smooth boundary shifts (`deg_dst >= deg_src`) and avoiding unnecessary county splits."""
    np.random.seed(seed)
    n = len(a)
    n_edges = len(edges)
    dp = np.zeros(26, dtype=np.int64)
    for i in range(n):
        dp[a[i]] += pop[i]

    visited = np.zeros(n, dtype=np.int64)
    queue = np.empty(n, dtype=np.int32)
    stamp = np.int64(1)
    moved_pop = 0
    moved_zero = 0

    for _ in range(attempts):
        e = np.random.randint(n_edges)
        u = edges[e, 0]
        v = edges[e, 1]
        if np.random.random() < 0.5:
            u, v = v, u
        x = int(a[u])
        y = int(a[v])
        if x == y or is_island[u]:
            continue

        ex = dp[x] - target[x]
        ey = dp[y] - target[y]
        pu = pop[u]

        if pu == 0:
            if not allow_zero_bridge:
                continue
            # Prefer smooth moves for 0-pop bridges
            deg_x = 0
            deg_y = 0
            for k in range(indptr[u], indptr[u + 1]):
                aw = int(a[indices[k]])
                if aw == x:
                    deg_x += 1
                elif aw == y:
                    deg_y += 1
            if deg_y + 1 < deg_x and np.random.random() < 0.70:
                continue
            stamp += 1
            if donor_connected(u, x, a, indptr, indices, visited, stamp, queue):
                a[u] = y
                moved_zero += 1
            continue

        # Populated block u moving x -> y: strictly reduce squared population error!
        old_sq = ex * ex + ey * ey
        nx = ex - pu
        ny = ey + pu
        new_sq = nx * nx + ny * ny
        if new_sq >= old_sq:
            continue

        # Local smoothness preference: reject jagged pokes unless error is still large
        deg_x = 0
        deg_y = 0
        same_c_y = 0
        for k in range(indptr[u], indptr[u + 1]):
            w = indices[k]
            aw = int(a[w])
            if aw == x:
                deg_x += 1
            elif aw == y:
                deg_y += 1
                if county[w] == county[u]:
                    same_c_y = 1

        # Strong smoothness & county preservation filter (gentle escape prob so we never deadlock)
        if deg_y < deg_x and np.random.random() < 0.78:
            continue
        if same_c_y == 0 and (ex - ey) < 2500 and np.random.random() < 0.85:
            continue

        stamp += 1
        if donor_connected(u, x, a, indptr, indices, visited, stamp, queue):
            a[u] = y
            dp[x] -= pu
            dp[y] += pu
            moved_pop += 1

    return moved_pop, moved_zero


def balance_assignment_clean(
    a_init: np.ndarray,
    blk: dict,
    votes: np.ndarray,
    graph,
    geom: dict,
    seed: int = 37000,
    rounds: int = 45,
    verbose: bool = True,
) -> tuple[np.ndarray, dict]:
    """Exactly balance a block-level assignment to <= 1 person range with minimal border distortion."""
    t0 = time.time()
    a = a_init.copy().astype(np.int16)
    a_orig = a.copy()
    pop = blk["pop"].astype(np.int64)
    county = geom["county"].astype(np.int16)
    mcd = geom["mcd"].astype(np.int32)
    edges = np.load(CACHE / "edges.npy")

    is_island = np.isin(blk["ids"], ISLAND_EXCEPTIONS)
    a[is_island] = blk["baseline"][is_island]
    zero_vote = votes.sum(axis=(1, 2)) == 0

    pre_zero = int(smooth_zero_blocks(a, pop, zero_vote, is_island, graph.indptr, graph.indices, passes=6))

    dp = np.bincount(a, weights=pop, minlength=26).astype(np.int64)
    initial = dp.copy()
    target = np.full(26, int(pop.sum() // 26), dtype=np.int64)
    target[np.argsort(-dp, kind="stable")[: int(pop.sum() % 26)]] += 1

    # Stage A: Only run smooth border-sliding if initial pop error is large (>2,500 total abs_err);
    # when Tier-2 already tightened pop_range <= ~2,000, go straight to low-footprint subset-sum DP!
    slide_pop_tot = 0
    slide_zero_tot = 0
    if int(np.abs(dp - target).sum()) > 2500:
        for sr in range(10):
            mp, mz = slide_boundary_balance(
                a, pop, county, is_island, graph.indptr, graph.indices, edges, target,
                attempts=1000000, seed=seed + 100 + sr * 31, allow_zero_bridge=(sr >= 3),
            )
            slide_pop_tot += int(mp)
            slide_zero_tot += int(mz)
            dp = np.bincount(a, weights=pop, minlength=26).astype(np.int64)
            abs_err = int(np.abs(dp - target).sum())
            if verbose and (sr % 3 == 0 or abs_err <= 2000):
                print(f"  [slide_balance] pass={sr:2d} abs_err={abs_err:6d} pop_range={int(dp.max()-dp.min()):5d} (pop_mv={mp}, z_mv={mz})", flush=True)
            if abs_err <= 2000:
                break

    # Recompute which 3 districts get the +1 (776,972) based on post-slide populations
    dp = np.bincount(a, weights=pop, minlength=26).astype(np.int64)
    target = np.full(26, int(pop.sum() // 26), dtype=np.int64)
    target[np.argsort(-dp, kind="stable")[: int(pop.sum() % 26)]] += 1

    # Stage B: Exact integer finishing via connected fixed-core + bidirectional subset-sum DP
    n_counties = int(county.max()) + 1
    c_cnt = np.zeros((n_counties, 26), dtype=np.int32)
    np.add.at(c_cnt, (county, a), 1)
    n_mcds = int(mcd.max()) + 1
    m_cnt = np.zeros((n_mcds, 26), dtype=np.int32)
    np.add.at(m_cnt, (mcd, a), 1)
    indptr = graph.indptr
    indices = graph.indices
    moves = []
    prev_err = int(np.abs(dp - target).sum())
    stall_cnt = 0
    rng_py = np.random.default_rng(seed + 777)

    for r in range(rounds):
        if r > 0:
            # Targeted zero-pop seam bridge whenever DP stalls across water/highway seams (re-smoothed cleanly after!)
            if stall_cnt >= 3:
                # Tiny 6-block populated micro-perturbation on nonzero-error districts to expose fresh odd/even block weights
                err_now = dp - target
                bad_d = set(int(d) for d in np.flatnonzero(err_now != 0))
                visited_p = np.zeros(len(a), dtype=np.int64)
                queue_p = np.empty(len(a), dtype=np.int32)
                st_p = 1
                pert = 0
                for _ in range(40000):
                    ei = int(rng_py.integers(len(edges)))
                    u, v = int(edges[ei, 0]), int(edges[ei, 1])
                    if rng_py.random() < 0.5:
                        u, v = v, u
                    x, y = int(a[u]), int(a[v])
                    if x == y or is_island[u]:
                        continue
                    if (x in bad_d or y in bad_d) and 0 < pop[u] <= 45:
                        st_p += 1
                        if donor_connected(u, x, a, indptr, indices, visited_p, st_p, queue_p):
                            a[u] = y
                            dp[x] -= pop[u]
                            dp[y] += pop[u]
                            pert += 1
                            if pert >= 6:
                                break
                shake_zeros(a, pop, indptr, indices, edges, seed + 90000 + r * 53)
                a[is_island] = blk["baseline"][is_island]
                stall_cnt = 0
            elif stall_cnt >= 1:
                shake_zeros(a, pop, indptr, indices, edges, seed + 90000 + r * 53)
                a[is_island] = blk["baseline"][is_island]
            else:
                mp, mz = slide_boundary_balance(
                    a, pop, county, is_island, graph.indptr, graph.indices, edges, target,
                    attempts=400000, seed=seed + 5000 + r * 47, allow_zero_bridge=True,
                )
                slide_pop_tot += int(mp)
                slide_zero_tot += int(mz)
            dp = np.bincount(a, weights=pop, minlength=26).astype(np.int64)
            c_cnt[:] = 0
            np.add.at(c_cnt, (county, a), 1)
            m_cnt[:] = 0
            np.add.at(m_cnt, (mcd, a), 1)

        core, pool = make_pool(a, indptr, indices, seed + 20000 + r * 97)
        pool[is_island] = False

        cand_idx = np.flatnonzero(pool & (pop > 0))
        allowed = {}
        for i in cand_idx:
            nbrs = indices[indptr[i] : indptr[i + 1]]
            tgts = set(int(core[j]) for j in nbrs if core[j] >= 0)
            if tgts:
                allowed[int(i)] = tgts

        prefer_county = r < 12
        prefer_smooth = r < 20

        for _step in range(1200):
            error = dp - target
            if not np.any(error):
                break
            boundary = defaultdict(list)
            for i, tgts in allowed.items():
                ai = int(a[i])
                for d in tgts:
                    if d != ai:
                        boundary[ai, d].append(i)
            adjacency = [set() for _ in range(26)]
            reverse = [set() for _ in range(26)]
            for (x, y), nds in boundary.items():
                if nds:
                    adjacency[x].add(y)
                    reverse[y].add(x)

            dist = np.full(26, 999)
            q = deque(np.flatnonzero(error < 0).tolist())
            for d in q:
                dist[d] = 0
            while q:
                x = q.popleft()
                for y in reverse[x]:
                    if dist[y] > dist[x] + 1:
                        dist[y] = dist[x] + 1
                        q.append(y)

            changed = False
            for x in sorted(np.flatnonzero(error > 0), key=lambda d: -error[d]):
                for y in sorted(adjacency[x], key=lambda d: (dist[d], error[d])):
                    if dist[y] >= dist[x]:
                        continue
                    amount = int(error[x])
                    if error[y] < 0:
                        amount = min(amount, int(-error[y]))
                    nodes = list(boundary[x, y]) + list(boundary[y, x])

                    def _move_key(i: int):
                        src = int(a[i])
                        dst = y if src == x else x
                        c_pen = 0
                        m_pen = 0
                        if prefer_county:
                            if c_cnt[int(county[i]), dst] == 0:
                                c_pen = 1
                            if m_cnt[int(mcd[i]), dst] == 0:
                                m_pen = 1
                        s_pen = 0
                        if prefer_smooth:
                            nbrs = indices[indptr[i] : indptr[i + 1]]
                            deg_src = int(np.sum(a[nbrs] == src))
                            deg_dst = int(np.sum(a[nbrs] == dst))
                            s_pen = 0 if deg_dst >= deg_src else 1
                        return (c_pen, m_pen, s_pen, int(pop[i]), i)

                    nodes.sort(key=_move_key)
                    weights = [int(pop[i]) * (1 if a[i] == x else -1) for i in nodes]
                    chosen = subset(weights, amount)
                    if chosen is None:
                        continue
                    chosen_idx, net_amt = chosen
                    for j in chosen_idx:
                        i = nodes[j]
                        old_d = int(a[i])
                        new_d = y if old_d == x else x
                        a[i] = new_d
                        ci = int(county[i])
                        c_cnt[ci, old_d] -= 1
                        c_cnt[ci, new_d] += 1
                        mi = int(mcd[i])
                        m_cnt[mi, old_d] -= 1
                        m_cnt[mi, new_d] += 1
                    dp[x] -= net_amt
                    dp[y] += net_amt
                    changed = True
                    moves.append({"from": int(x + 1), "to": int(y + 1), "net_people": int(net_amt), "blocks": len(chosen_idx), "round": r})
                    break
                if changed:
                    break
            if not changed:
                break

        abs_err = int(np.abs(dp - target).sum())
        if abs_err >= prev_err:
            stall_cnt += 1
        else:
            stall_cnt = 0
            prev_err = abs_err
        if verbose:
            print(f"  [balance_clean] round={r:2d} abs_err={abs_err:6d} dp_moves={len(moves):4d} pop_range={int(dp.max()-dp.min())}", flush=True)
        if np.array_equal(dp, target):
            restored = int(restore_zero_blocks(a, a_orig, pop, zero_vote, is_island, graph.indptr, graph.indices, passes=40))
            post_zero = int(smooth_zero_blocks(a, pop, zero_vote, is_island, graph.indptr, graph.indices, passes=20))
            a[is_island] = blk["baseline"][is_island]
            audit = validate(a, blk, votes, graph)
            assert audit["constraints_pass"], f"Post-balance validation FAILED: { {k: v for k, v in audit.items() if k != 'districts'} }"
            report = {
                "method": "smooth border-sliding + county/smoothness-ranked bidirectional subset-sum DP + zero-pop geometry restoration",
                "seed": seed,
                "rounds": r + 1,
                "initial_populations": initial.tolist(),
                "target_populations": target.tolist(),
                "final_populations": dp.tolist(),
                "population_range": int(dp.max() - dp.min()),
                "exact": True,
                "seconds": round(time.time() - t0, 3),
                "pre_zero_smooth_moves": pre_zero,
                "slide_pop_moves": slide_pop_tot,
                "slide_zero_bridge_moves": slide_zero_tot,
                "post_zero_restored": restored,
                "post_zero_smooth_moves": post_zero,
                "dp_block_moves": sum(m["blocks"] for m in moves),
                "dp_transfers": len(moves),
            }
            return a, report

    raise RuntimeError(f"balance_assignment_clean failed after {rounds} rounds (abs_err={int(np.abs(dp - target).sum())})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Input .npy file in .cache (block, tier2_sub, or tier1_mcd)")
    p.add_argument("--output", required=True, help="Output balanced block-level .npy name in .cache")
    p.add_argument("--seed", type=int, default=37000)
    p.add_argument("--rounds", type=int, default=30)
    args = p.parse_args()

    blk = np.load(CACHE / "blocks.npz")
    votes = np.load(CACHE / "votes.npy")
    graph = load_npz(CACHE / "graph.npz")
    geom = np.load(CACHE / "block_geom_5070.npz")
    raw = np.load(CACHE / args.input)

    if len(raw) == len(blk["ids"]):
        a_blk = raw.copy()
    else:
        t2 = np.load(CACHE / "tier2_sub.npz")
        t1 = np.load(CACHE / "tier1_mcd.npz")
        if len(raw) == len(t2["pop"]):
            a_blk = raw[t2["groups"]]
        elif len(raw) == len(t1["pop"]):
            a_blk = raw[t1["groups"]]
        else:
            raise ValueError(f"Unrecognized assignment length {len(raw)}")

    a_bal, report = balance_assignment_clean(a_blk, blk, votes, graph, geom, seed=args.seed, rounds=args.rounds)
    np.save(CACHE / args.output, a_bal)
    write_json(CACHE / f"balance-clean-{args.output.removesuffix('.npy')}.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
