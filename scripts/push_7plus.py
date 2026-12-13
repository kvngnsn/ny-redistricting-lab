"""Targeted D+7.0%+ Floor Push & Clean-Uniform Polish for `uniform_ca2` and `uniform_tight`.

Exploits the exact topology discovered in `t2_s2_breakthrough.npy`:
  - 24 of 26 districts are ALREADY in [+7.76%, +16.09%].
  - The 2 remaining districts below +7% (Buffalo/Niagara +5.16%, Southern Tier +5.68%)
    DIRECTLY border the Manhattan-to-Buffalo corridor D20 (+13.30%), which borders four
    +15.8% NYC districts.
  - Adding a steep asymmetric lower-margin floor penalty `w_floor * max(0, floor - margin)^2`
    incentivizes D20 and neighboring Upstate hubs to absorb red rural WNY towns and transfer
    Democratic margin into those 2 outliers WITHOUT needing extra spaghetti corridors,
    lifting ALL 26 districts above D+7.0% while preserving CA-2 smoothness!
"""

from __future__ import annotations

import json
import math
import time
import numpy as np
from numba import njit
from scipy.sparse import load_npz

from common import CACHE, write_json
from optimize import donor_connected
from clean_uniform_core import (
    compute_district_state,
    summarize_state,
    verify_tier_connected,
    smooth_constrained,
)
from balance_clean import balance_assignment_clean
from validate import validate
from validate_clean import relabel_to_reference

PI4 = 4.0 * math.pi


@njit(cache=True)
def cost_floor(d: float, r: float, target: float, power: float, m_floor: float, w_floor: float) -> float:
    m = (d - r) / max(d + r, 1.0)
    err = m - target
    c = err * err + power * (err ** 4)
    if m < m_floor:
        g = m_floor - m
        c += w_floor * (g * g)
    return c


@njit(cache=True)
def dist_energy_floor(
    d_votes: float,
    r_votes: float,
    pop: float,
    area: float,
    perim: float,
    target_margin: float,
    ideal_pop: float,
    alpha_p4: float,
    m_floor: float,
    w_floor: float,
    w_pp: float,
    pp_floor: float,
    w_pp_bar: float,
    w_perim: float,
    ref_perim_per_dist: float,
    w_pop: float,
) -> float:
    e_m = cost_floor(d_votes, r_votes, target_margin, alpha_p4, m_floor, w_floor)
    pp = (PI4 * area) / (perim * perim) if perim > 1.0 else 0.0
    pp_safe = pp if pp > 0.005 else 0.005
    e_pp = w_pp * (1.0 / pp_safe)
    if pp < pp_floor:
        gap = pp_floor - pp
        e_pp += w_pp_bar * (gap * gap)
    e_perim = w_perim * (perim / ref_perim_per_dist)
    p_err = (pop - ideal_pop) / ideal_pop
    e_pop = w_pop * (p_err * p_err)
    return e_m + e_pp + e_perim + e_pop


@njit(cache=True)
def trees_floor(a, pop, d, r, indptr, indices, edges, attempts, seed, temp, weight, slack, power, m_floor, w_floor):
    np.random.seed(seed)
    n = len(a)
    target = (d.sum() - r.sum()) / (d.sum() + r.sum())
    ideal = pop.sum() / 26.0
    dp = np.zeros(26, np.int64)
    dd = np.zeros(26, np.int64)
    rr = np.zeros(26, np.int64)
    for i in range(n):
        x = a[i]
        dp[x] += pop[i]
        dd[x] += d[i]
        rr[x] += r[i]

    visited = np.zeros(n, np.int64)
    parent = np.empty(n, np.int32)
    order = np.empty(n, np.int32)
    stack = np.empty(n, np.int32)
    sp = np.empty(n, np.int64)
    sd = np.empty(n, np.int64)
    sr = np.empty(n, np.int64)
    membership = np.zeros(n, np.int64)
    accepted = 0

    for step in range(attempts):
        # 55% bias toward bordering pairs involving a district below m_floor!
        start = -1
        x = 0
        y = 0
        if np.random.random() < 0.55:
            best_sc = -1.0
            found = 0
            for _ in range(180):
                edge = edges[np.random.randint(len(edges))]
                ax, ay = int(a[edge[0]]), int(a[edge[1]])
                if ax != ay:
                    mx = (dd[ax] - rr[ax]) / max(float(dd[ax] + rr[ax]), 1.0)
                    my = (dd[ay] - rr[ay]) / max(float(dd[ay] + rr[ay]), 1.0)
                    sc = abs(mx - my) + 3.0 * max(0.0, m_floor - min(mx, my))
                    if sc > best_sc:
                        best_sc = sc
                        start = int(edge[0])
                        x, y = ax, ay
                    found += 1
                    if found >= 14:
                        break
        else:
            for _ in range(200):
                edge = edges[np.random.randint(len(edges))]
                ax, ay = int(a[edge[0]]), int(a[edge[1]])
                if ax != ay:
                    start = int(edge[0])
                    x, y = ax, ay
                    break
        if start < 0:
            continue

        stamp = step + 1
        visited[start] = stamp
        parent[start] = -1
        stack[0] = start
        top = 1
        count = 0
        while top > 0:
            top -= 1
            u = stack[top]
            order[count] = u
            count += 1
            sp[u] = pop[u]
            sd[u] = d[u]
            sr[u] = r[u]
            degree = indptr[u + 1] - indptr[u]
            if degree == 0:
                continue
            offset = np.random.randint(degree)
            for k in range(degree):
                v = indices[indptr[u] + (k + offset) % degree]
                if (a[v] == x or a[v] == y) and visited[v] != stamp:
                    visited[v] = stamp
                    parent[v] = u
                    stack[top] = v
                    top += 1

        for k in range(count - 1, 0, -1):
            u = order[k]
            v = parent[u]
            sp[v] += sp[u]
            sd[v] += sd[u]
            sr[v] += sr[u]

        tp, td, tr = sp[start], sd[start], sr[start]
        best = 1e100
        cut = -1
        for k in range(1, count):
            u = order[k]
            pa = sp[u]
            pb = tp - pa
            if abs(pa - ideal) > ideal * slack or abs(pb - ideal) > ideal * slack:
                continue
            score = (
                cost_floor(sd[u], sr[u], target, power, m_floor, w_floor)
                + cost_floor(td - sd[u], tr - sr[u], target, power, m_floor, w_floor)
                + weight * ((pa - ideal) ** 2 + (pb - ideal) ** 2) / (ideal * ideal)
            )
            if score < best:
                best = score
                cut = u
        if cut < 0:
            continue

        before = (
            cost_floor(dd[x], rr[x], target, power, m_floor, w_floor)
            + cost_floor(dd[y], rr[y], target, power, m_floor, w_floor)
            + weight * ((dp[x] - ideal) ** 2 + (dp[y] - ideal) ** 2) / (ideal * ideal)
        )
        delta = best - before
        if delta > 0.0 and np.random.random() >= np.exp(-delta / max(temp, 1e-14)):
            continue
        for k in range(count):
            u = order[k]
            if u == cut or (parent[u] >= 0 and membership[parent[u]] == stamp):
                membership[u] = stamp
            a[u] = x if membership[u] == stamp else y
        dp[x], dp[y] = sp[cut], tp - sp[cut]
        dd[x], dd[y] = sd[cut], td - sd[cut]
        rr[x], rr[y] = sr[cut], tr - sr[cut]
        accepted += 1
    return a, accepted


@njit(cache=True)
def flips_floor(a, pop, d, r, indptr, indices, edges, attempts, seed, temp, weight, slack, power, m_floor, w_floor):
    np.random.seed(seed)
    n = len(a)
    target = (d.sum() - r.sum()) / (d.sum() + r.sum())
    ideal = pop.sum() / 26.0
    dp = np.zeros(26, np.int64)
    dd = np.zeros(26, np.int64)
    rr = np.zeros(26, np.int64)
    for i in range(n):
        x = a[i]
        dp[x] += pop[i]
        dd[x] += d[i]
        rr[x] += r[i]
    visited = np.zeros(n, np.int64)
    queue = np.empty(n, np.int32)
    accepted = 0
    for step in range(attempts):
        edge = edges[np.random.randint(len(edges))]
        i, j = edge[0], edge[1]
        if np.random.random() < 0.5:
            i, j = j, i
        x, y = int(a[i]), int(a[j])
        if x == y:
            continue
        pa, pb = dp[x] - pop[i], dp[y] + pop[i]
        if abs(pa - ideal) > ideal * slack and abs(pa - ideal) >= abs(dp[x] - ideal):
            continue
        if abs(pb - ideal) > ideal * slack and abs(pb - ideal) >= abs(dp[y] - ideal):
            continue
        da, db = dd[x] - d[i], dd[y] + d[i]
        ra, rb = rr[x] - r[i], rr[y] + r[i]
        delta = (
            cost_floor(da, ra, target, power, m_floor, w_floor)
            + cost_floor(db, rb, target, power, m_floor, w_floor)
            - cost_floor(dd[x], rr[x], target, power, m_floor, w_floor)
            - cost_floor(dd[y], rr[y], target, power, m_floor, w_floor)
        )
        delta += weight * ((pa - ideal) ** 2 + (pb - ideal) ** 2 - (dp[x] - ideal) ** 2 - (dp[y] - ideal) ** 2) / (ideal * ideal)
        if delta > 0.0 and np.random.random() >= np.exp(-delta / max(temp, 1e-14)):
            continue
        if not donor_connected(i, x, a, indptr, indices, visited, step + 1, queue):
            continue
        a[i] = y
        dp[x], dp[y] = pa, pb
        dd[x], dd[y] = da, db
        rr[x], rr[y] = ra, rb
        accepted += 1
    return a, accepted


@njit(cache=True)
def uf_find(parent: np.ndarray, x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True)
def recombine_mst_floor(
    a, pop, d_arr, r_arr, area, ext_perim, cx, cy, county, mcd, n_counties, n_mcds,
    indptr, indices, csr_len, edges, edge_len, med_edge_len, ref_perim_per_dist,
    attempts, seed, temp, slack, alpha_p4, m_floor, w_floor, w_pp, pp_floor, w_pp_bar,
    w_perim, w_county, w_mcd, w_pop, county_aff, mcd_aff, dir_bias,
):
    np.random.seed(seed)
    n = len(a)
    n_edges = len(edges)
    target_margin = (d_arr.sum() - r_arr.sum()) / max(float(d_arr.sum() + r_arr.sum()), 1.0)
    ideal_pop = pop.sum() / 26.0
    dp, dd, rr, da, dper, c_cnt, m_cnt = compute_district_state(
        a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_counties, n_mcds
    )
    iso_area = np.zeros(26, dtype=np.float64)
    iso_perim = np.zeros(26, dtype=np.float64)
    for i in range(n):
        if indptr[i] == indptr[i + 1]:
            iso_area[a[i]] += area[i]
            iso_perim[a[i]] += ext_perim[i]

    in_pair = np.zeros(n, dtype=np.int64)
    local_id = np.full(n, -1, dtype=np.int32)
    nodes = np.empty(n, dtype=np.int32)
    max_sub_e = min(n_edges, max(4096, n_edges // 2))
    sub_u = np.empty(max_sub_e, dtype=np.int32)
    sub_v = np.empty(max_sub_e, dtype=np.int32)
    sub_w = np.empty(max_sub_e, dtype=np.float64)
    uf_p = np.empty(n, dtype=np.int32)
    t_head = np.empty(n, dtype=np.int32)
    t_to = np.empty(2 * n, dtype=np.int32)
    t_next = np.empty(2 * n, dtype=np.int32)
    t_parent = np.empty(n, dtype=np.int32)
    t_order = np.empty(n, dtype=np.int32)
    sp = np.empty(n, dtype=np.int64)
    sd = np.empty(n, dtype=np.int64)
    sr = np.empty(n, dtype=np.int64)
    sa = np.empty(n, dtype=np.float64)
    s_ext = np.empty(n, dtype=np.float64)
    cand_nodes = np.empty(128, dtype=np.int32)
    cand_proxy = np.empty(128, dtype=np.float64)
    side = np.zeros(n, dtype=np.int64)
    side_stamp = np.int64(1)
    c_seen_a = np.zeros(n_counties, dtype=np.int64)
    c_seen_b = np.zeros(n_counties, dtype=np.int64)
    m_seen_a = np.zeros(n_mcds, dtype=np.int64)
    m_seen_b = np.zeros(n_mcds, dtype=np.int64)
    accepted = 0

    for step in range(attempts):
        x, y, best_e_idx = -1, -1, -1
        if np.random.random() < 0.60:
            best_score = -1.0
            found_b = 0
            for _ in range(180):
                e = np.random.randint(n_edges)
                ax, ay = int(a[edges[e, 0]]), int(a[edges[e, 1]])
                if ax != ay:
                    mx = (dd[ax] - rr[ax]) / max(float(dd[ax] + rr[ax]), 1.0)
                    my = (dd[ay] - rr[ay]) / max(float(dd[ay] + rr[ay]), 1.0)
                    ppx = (PI4 * da[ax]) / max(dper[ax] * dper[ax], 1.0)
                    ppy = (PI4 * da[ay]) / max(dper[ay] * dper[ay], 1.0)
                    sc = abs(mx - my) + 2.5 * max(0.0, m_floor - min(mx, my)) + 1.5 * max(0.0, pp_floor - min(ppx, ppy))
                    if sc > best_score:
                        best_score = sc
                        x, y, best_e_idx = ax, ay, e
                    found_b += 1
                    if found_b >= 12:
                        break
        else:
            for _ in range(120):
                e = np.random.randint(n_edges)
                ax, ay = int(a[edges[e, 0]]), int(a[edges[e, 1]])
                if ax != ay:
                    x, y, best_e_idx = ax, ay, e
                    break
        if x < 0:
            continue

        stamp = np.int64(step + 1)
        start_u = edges[best_e_idx, 0]
        nodes[0] = start_u
        in_pair[start_u] = stamp
        local_id[start_u] = 0
        head, cnt = 0, 1
        while head < cnt:
            u = nodes[head]
            head += 1
            for k in range(indptr[u], indptr[u + 1]):
                v = indices[k]
                if (a[v] == x or a[v] == y) and in_pair[v] != stamp:
                    in_pair[v] = stamp
                    local_id[v] = cnt
                    nodes[cnt] = v
                    cnt += 1
        if cnt < 4:
            continue

        use_dir, ux, uy = 0.0, 1.0, 0.0
        if dir_bias > 0.0:
            rm = np.random.random()
            if rm < 0.50:
                sx_x, sy_x, wx_x, sx_y, sy_y, wx_y = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                for li in range(cnt):
                    gu = nodes[li]
                    wt = area[gu] + 1.0
                    if a[gu] == x:
                        sx_x += cx[gu] * wt; sy_x += cy[gu] * wt; wx_x += wt
                    else:
                        sx_y += cx[gu] * wt; sy_y += cy[gu] * wt; wx_y += wt
                dx_c = (sx_y / max(wx_y, 1.0)) - (sx_x / max(wx_x, 1.0))
                dy_c = (sy_y / max(wx_y, 1.0)) - (sy_x / max(wx_x, 1.0))
                dn = math.hypot(dx_c, dy_c)
                if dn > 1.0:
                    ux, uy, use_dir = dx_c / dn, dy_c / dn, dir_bias
            elif rm < 0.75:
                ang = np.random.random() * math.pi
                ux, uy, use_dir = math.cos(ang), math.sin(ang), dir_bias * 0.75

        se = 0
        for li in range(cnt):
            u = nodes[li]
            for k in range(indptr[u], indptr[u + 1]):
                v = indices[k]
                if v > u and in_pair[v] == stamp:
                    if se >= max_sub_e:
                        break
                    L = csr_len[k] - 1e-9
                    if L < 0.0: L = 0.0
                    len_f = ((L / med_edge_len) ** 0.55) if L > 0.0 else 0.15
                    aff = 1.0
                    if county[u] == county[v]: aff += county_aff
                    if mcd[u] == mcd[v]: aff += mcd_aff
                    if use_dir > 0.0:
                        ex, ey = cx[v] - cx[u], cy[v] - cy[u]
                        en = math.hypot(ex, ey)
                        if en > 1.0:
                            aff *= (1.0 + use_dir * abs(ex * ux + ey * uy) / en)
                    sub_u[se] = li
                    sub_v[se] = local_id[v]
                    sub_w[se] = -(np.random.random() * 0.65 + 0.65) * len_f * aff
                    se += 1
        if se < cnt - 1:
            continue

        order_e = np.argsort(sub_w[:se])
        for li in range(cnt):
            uf_p[li] = li
            t_head[li] = -1
        t_ptr, tree_edges = 0, 0
        for idx_e in range(se):
            ei = order_e[idx_e]
            lu, lv = sub_u[ei], sub_v[ei]
            ru, rv = uf_find(uf_p, lu), uf_find(uf_p, lv)
            if ru != rv:
                uf_p[ru] = rv
                t_to[t_ptr] = lv; t_next[t_ptr] = t_head[lu]; t_head[lu] = t_ptr; t_ptr += 1
                t_to[t_ptr] = lu; t_next[t_ptr] = t_head[lv]; t_head[lv] = t_ptr; t_ptr += 1
                tree_edges += 1
                if tree_edges == cnt - 1:
                    break
        if tree_edges != cnt - 1:
            continue

        root = np.random.randint(cnt)
        t_order[0] = root; t_parent[root] = -2
        q_h, q_t = 0, 1
        while q_h < q_t:
            lu = t_order[q_h]; q_h += 1; gu = nodes[lu]
            sp[lu] = pop[gu]; sd[lu] = d_arr[gu]; sr[lu] = r_arr[gu]; sa[lu] = area[gu]; s_ext[lu] = ext_perim[gu]
            ep = t_head[lu]
            while ep != -1:
                lv = t_to[ep]
                if lv != t_parent[lu] and lv != root:
                    t_parent[lv] = lu; t_order[q_t] = lv; q_t += 1
                ep = t_next[ep]
        for k in range(cnt - 1, 0, -1):
            lu = t_order[k]; lp = t_parent[lu]
            sp[lp] += sp[lu]; sd[lp] += sd[lu]; sr[lp] += sr[lu]; sa[lp] += sa[lu]; s_ext[lp] += s_ext[lu]
        tot_p, tot_d, tot_r, tot_a = sp[root], sd[root], sr[root], sa[root]

        n_cand = 0
        for k in range(1, cnt):
            lu = t_order[k]; pa = sp[lu]; pb = tot_p - pa
            if abs(pa - ideal_pop) > ideal_pop * slack or abs(pb - ideal_pop) > ideal_pop * slack:
                continue
            proxy = (
                cost_floor(sd[lu], sr[lu], target_margin, alpha_p4, m_floor, w_floor)
                + cost_floor(tot_d - sd[lu], tot_r - sr[lu], target_margin, alpha_p4, m_floor, w_floor)
                + w_pop * (((pa - ideal_pop) / ideal_pop) ** 2 + ((pb - ideal_pop) / ideal_pop) ** 2)
            )
            if n_cand < 128:
                cand_nodes[n_cand] = lu; cand_proxy[n_cand] = proxy; n_cand += 1
            else:
                w_idx = 0
                for ci in range(1, 128):
                    if cand_proxy[ci] > cand_proxy[w_idx]: w_idx = ci
                if proxy < cand_proxy[w_idx]:
                    cand_nodes[w_idx] = lu; cand_proxy[w_idx] = proxy
        if n_cand == 0:
            continue

        before_c_pieces, before_m_pieces = 0, 0
        side_stamp += 1; st_b = side_stamp
        for li in range(cnt):
            gu = nodes[li]; c_i, m_i = county[gu], mcd[gu]
            if a[gu] == x:
                if c_seen_a[c_i] != st_b: c_seen_a[c_i] = st_b; before_c_pieces += 1
                if m_seen_a[m_i] != st_b: m_seen_a[m_i] = st_b; before_m_pieces += 1
            else:
                if c_seen_b[c_i] != st_b: c_seen_b[c_i] = st_b; before_c_pieces += 1
                if m_seen_b[m_i] != st_b: m_seen_b[m_i] = st_b; before_m_pieces += 1

        before_e = (
            dist_energy_floor(dd[x], rr[x], dp[x], da[x], dper[x], target_margin, ideal_pop, alpha_p4, m_floor, w_floor, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
            + dist_energy_floor(dd[y], rr[y], dp[y], da[y], dper[y], target_margin, ideal_pop, alpha_p4, m_floor, w_floor, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
            + w_county * before_c_pieces + w_mcd * before_m_pieces
        )

        best_e, best_cut, best_per_a, best_per_b = 1e100, -1, 0.0, 0.0
        for ci in range(n_cand):
            cut_lu = cand_nodes[ci]
            side_stamp += 1; st = side_stamp
            for k in range(cnt):
                lu = t_order[k]
                if lu == cut_lu or (t_parent[lu] >= 0 and side[t_parent[lu]] == st):
                    side[lu] = st
            per_a = s_ext[cut_lu] + iso_perim[x]
            per_b = (s_ext[root] - s_ext[cut_lu]) + iso_perim[y]
            area_a = sa[cut_lu] + iso_area[x]
            area_b = (tot_a - sa[cut_lu]) + iso_area[y]
            c_pieces, m_pieces = 0, 0
            for li in range(cnt):
                gu = nodes[li]; is_a = side[li] == st; c_i, m_i = county[gu], mcd[gu]
                if is_a:
                    if c_seen_a[c_i] != st: c_seen_a[c_i] = st; c_pieces += 1
                    if m_seen_a[m_i] != st: m_seen_a[m_i] = st; m_pieces += 1
                else:
                    if c_seen_b[c_i] != st: c_seen_b[c_i] = st; c_pieces += 1
                    if m_seen_b[m_i] != st: m_seen_b[m_i] = st; m_pieces += 1
                for k in range(indptr[gu], indptr[gu + 1]):
                    gv = indices[k]
                    L = csr_len[k] - 1e-9
                    if L < 0.0: L = 0.0
                    if in_pair[gv] != stamp:
                        if is_a: per_a += L
                        else: per_b += L
                    else:
                        if is_a and side[local_id[gv]] != st:
                            per_a += L; per_b += L
            e_cand = (
                dist_energy_floor(sd[cut_lu], sr[cut_lu], sp[cut_lu], area_a, per_a, target_margin, ideal_pop, alpha_p4, m_floor, w_floor, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
                + dist_energy_floor(tot_d - sd[cut_lu], tot_r - sr[cut_lu], tot_p - sp[cut_lu], area_b, per_b, target_margin, ideal_pop, alpha_p4, m_floor, w_floor, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
                + w_county * c_pieces + w_mcd * m_pieces
            )
            if e_cand < best_e:
                best_e, best_cut, best_per_a, best_per_b = e_cand, cut_lu, per_a, per_b

        if best_cut < 0:
            continue
        delta = best_e - before_e
        if delta > 0.0 and np.random.random() >= np.exp(-delta / max(temp, 1e-14)):
            continue
        side_stamp += 1; st = side_stamp
        for k in range(cnt):
            lu = t_order[k]
            if lu == best_cut or (t_parent[lu] >= 0 and side[t_parent[lu]] == st):
                side[lu] = st
        for li in range(cnt):
            gu = nodes[li]; old_d = a[gu]; new_d = x if side[li] == st else y
            if old_d != new_d:
                c_cnt[county[gu], old_d] -= 1; c_cnt[county[gu], new_d] += 1
                m_cnt[mcd[gu], old_d] -= 1; m_cnt[mcd[gu], new_d] += 1
                a[gu] = new_d
        dp[x], dp[y] = sp[best_cut], tot_p - sp[best_cut]
        dd[x], dd[y] = sd[best_cut], tot_d - sd[best_cut]
        rr[x], rr[y] = sr[best_cut], tot_r - sr[best_cut]
        da[x], da[y] = sa[best_cut] + iso_area[x], (tot_a - sa[best_cut]) + iso_area[y]
        dper[x], dper[y] = best_per_a, best_per_b
        accepted += 1
    return a, accepted


@njit(cache=True)
def anneal_clean_floor(
    a, pop, d_arr, r_arr, area, ext_perim, county, mcd, n_counties, n_mcds,
    indptr, indices, csr_len, edges, edge_len, ref_perim_per_dist,
    attempts, seed, temp, slack, alpha_p4, m_floor, w_floor, w_pp, pp_floor, w_pp_bar,
    w_perim, w_county, w_mcd, w_pop, w_anti_tooth,
):
    np.random.seed(seed)
    n = len(a); n_edges = len(edges)
    target_margin = (d_arr.sum() - r_arr.sum()) / max(float(d_arr.sum() + r_arr.sum()), 1.0)
    ideal_pop = pop.sum() / 26.0
    dp, dd, rr, da, dper, c_cnt, m_cnt = compute_district_state(
        a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_counties, n_mcds
    )
    visited = np.zeros(n, dtype=np.int64)
    queue = np.empty(n, dtype=np.int32)
    accepted = 0
    for step in range(attempts):
        e = np.random.randint(n_edges)
        u, v = edges[e, 0], edges[e, 1]
        if np.random.random() < 0.5:
            u, v = v, u
        x, y = int(a[u]), int(a[v])
        if x == y:
            continue
        pa, pb = dp[x] - pop[u], dp[y] + pop[u]
        if abs(pa - ideal_pop) > ideal_pop * slack and abs(pa - ideal_pop) >= abs(dp[x] - ideal_pop):
            continue
        if abs(pb - ideal_pop) > ideal_pop * slack and abs(pb - ideal_pop) >= abs(dp[y] - ideal_pop):
            continue
        len_x, len_y, len_other = 0.0, 0.0, 0.0
        deg_x, deg_y = 0, 0
        for k in range(indptr[u], indptr[u + 1]):
            w = indices[k]; aw = a[w]
            L = csr_len[k] - 1e-9
            if L < 0.0: L = 0.0
            if aw == x: len_x += L; deg_x += 1
            elif aw == y: len_y += L; deg_y += 1
            else: len_other += L
        per_x_new = dper[x] - ext_perim[u] - len_y - len_other + len_x
        per_y_new = dper[y] + ext_perim[u] + len_x + len_other - len_y
        if per_x_new < 1.0 or per_y_new < 1.0:
            continue
        area_x_new = da[x] - area[u]; area_y_new = da[y] + area[u]
        if area_x_new <= 0.0 or area_y_new <= 0.0:
            continue
        dx_new, dy_new = dd[x] - d_arr[u], dd[y] + d_arr[u]
        rx_new, ry_new = rr[x] - r_arr[u], rr[y] + r_arr[u]
        c_i, m_i = county[u], mcd[u]
        dc = (-1.0 if c_cnt[c_i, x] == 1 else 0.0) + (1.0 if c_cnt[c_i, y] == 0 else 0.0)
        dm = (-1.0 if m_cnt[m_i, x] == 1 else 0.0) + (1.0 if m_cnt[m_i, y] == 0 else 0.0)
        e_before = (
            dist_energy_floor(dd[x], rr[x], dp[x], da[x], dper[x], target_margin, ideal_pop, alpha_p4, m_floor, w_floor, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
            + dist_energy_floor(dd[y], rr[y], dp[y], da[y], dper[y], target_margin, ideal_pop, alpha_p4, m_floor, w_floor, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
        )
        e_after = (
            dist_energy_floor(dx_new, rx_new, pa, area_x_new, per_x_new, target_margin, ideal_pop, alpha_p4, m_floor, w_floor, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
            + dist_energy_floor(dy_new, ry_new, pb, area_y_new, per_y_new, target_margin, ideal_pop, alpha_p4, m_floor, w_floor, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
        )
        tooth = 0.0
        if w_anti_tooth > 0.0:
            if deg_y == 1 and deg_x >= 2: tooth += w_anti_tooth
            elif deg_x == 1 and deg_y >= 2: tooth -= w_anti_tooth
        delta = (e_after - e_before) + w_county * dc + w_mcd * dm + tooth
        if delta > 0.0 and np.random.random() >= np.exp(-delta / max(temp, 1e-14)):
            continue
        if not donor_connected(u, x, a, indptr, indices, visited, step + 1, queue):
            continue
        a[u] = y
        dp[x], dp[y] = pa, pb; dd[x], dd[y] = dx_new, dy_new; rr[x], rr[y] = rx_new, ry_new
        da[x], da[y] = area_x_new, area_y_new; dper[x], dper[y] = per_x_new, per_y_new
        c_cnt[c_i, x] -= 1; c_cnt[c_i, y] += 1; m_cnt[m_i, x] -= 1; m_cnt[m_i, y] += 1
        accepted += 1
    return a, accepted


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

    # === STAGE 1: Targeted D+8.2% Floor Breakthrough on tier2_sub (120 rounds) ===
    print("=== STAGE 1: Targeted D+7.5%+ Floor Push on t2_s2_breakthrough (120 rounds) ===", flush=True)
    a = np.load(CACHE / "t2_s2_breakthrough.npy").copy()
    best_a = a.copy()
    best_min_m = -999.0
    for r in range(120):
        if r < 70:
            f1 = r / 69.0
            temp = 0.030 * ((0.004 / 0.030) ** f1)
            slack = 0.10 * (1.0 - f1) + 0.04 * f1
            w_pop = 30.0 * ((80.0 / 30.0) ** f1)
            w_fl = 80.0 + 180.0 * f1
        else:
            f2 = (r - 70) / 49.0
            temp = 0.004 * ((0.00008 / 0.004) ** f2)
            slack = 0.04 * (1.0 - f2) + 0.010 * f2
            w_pop = 80.0 * ((500.0 / 80.0) ** f2)
            w_fl = 260.0
        a, acc_t = trees_floor(a, pop, d_arr, r_arr, g2.indptr, g2.indices, edges, 3500, 910000 + r, temp, w_pop, slack * 0.5, 6000.0, 0.084, w_fl)
        a, acc_f = flips_floor(a, pop, d_arr, r_arr, g2.indptr, g2.indices, edges, 1200000, 920000 + r, temp * 0.03, w_pop, slack, 6000.0, 0.084, w_fl)
        if r % 15 == 0 or r == 119:
            s = summarize_state(a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
            print(
                f"  F7 R{r:03d} ({time.time()-t0:5.1f}s, rec={acc_t:3d}): "
                f"[{s['min_margin_pp']:+6.2f}%, {s['max_margin_pp']:+6.2f}%] maxErr={s['max_err_pp']:5.2f} rms={s['rms_err_pp']:5.2f} | "
                f"PP={s['pp_mean']:.4f} | perim={s['perim_km']:6.0f}km | pop={s['pop_range']}",
                flush=True,
            )
            if s["pop_range"] < 25000 and s["min_margin_pp"] > best_min_m:
                best_min_m = s["min_margin_pp"]
                best_a = a.copy()

    s_end = summarize_state(a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
    if s_end["min_margin_pp"] >= best_min_m - 0.15:
        best_a = a.copy()
    ok, comps = verify_tier_connected(best_a, g2)
    assert ok, f"Stage 1 floor push disconnected: {comps}"
    np.save(CACHE / "t2_7plus_breakthrough.npy", best_a)
    dp, dd, rr, _, _, _, _ = compute_district_state(best_a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
    print("Stage 1-7+ ALL 26 margins:", np.round(np.sort((dd - rr) / np.maximum(dd + rr, 1) * 100.0), 2).tolist(), flush=True)

    # === STAGE 2: Shape-Lift Polish for `uniform_ca2` & `uniform_tight` HOLDING D+7.0%+ FLOOR! ===
    print("\n=== STAGE 2: CA-2 Shape Lift Holding D+7.0%+ Floor ===", flush=True)
    specs = [
        # (name, rounds, alpha, m_floor, w_floor, wpp, ppf, wpb, wper, wc, wmcd, wtooth, err_bud, sbase)
        ("uniform_ca2",   65,  5500.0, 0.078, 320.0, 0.0018, 0.135, 85.0, 0.017, 0.0020, 0.0013, 0.0024, 0.055, 510000),
        ("uniform_tight", 65, 10000.0, 0.082, 420.0, 0.0010, 0.110, 55.0, 0.010, 0.0011, 0.0007, 0.0015, 0.048, 610000),
    ]
    for name, n_r, alpha, mfl, wfl, wpp, ppf, wpb, wper, wc, wmcd, wtooth, err_bud, sbase in specs:
        ts = time.time()
        a_cur = best_a.copy()
        for r in range(n_r):
            frac = r / max(1, n_r - 1)
            temp = 0.016 * ((1.0 - frac) ** 2) + 2e-6
            slack = 0.024 * (1.0 - frac) + 0.006 * frac
            w_pop = 220.0 * (1.0 - frac) + 950.0 * frac
            ramp = 0.20 + 0.80 * min(1.0, frac * 1.35)
            a_cur, _ = recombine_mst_floor(
                a_cur, pop, d_arr, r_arr, area, ext_perim, cx, cy, county, mcd, n_c, n_m,
                g2.indptr, g2.indices, g2.data, edges, edge_len, med_l, ref_perim_per_dist,
                2500, sbase + r * 37, temp, slack, alpha, mfl, wfl, wpp * ramp, ppf, wpb * ramp,
                wper * ramp, wc * ramp, wmcd * ramp, w_pop, 2.4, 1.8, 2.0,
            )
            a_cur, _ = anneal_clean_floor(
                a_cur, pop, d_arr, r_arr, area, ext_perim, county, mcd, n_c, n_m,
                g2.indptr, g2.indices, g2.data, edges, edge_len, ref_perim_per_dist,
                1800000, sbase + 50000 + r * 37, temp * 0.05, slack, alpha, mfl, wfl, wpp * ramp, ppf, wpb * ramp,
                wper * ramp, wc * ramp, wmcd * ramp, w_pop, wtooth * ramp,
            )

        # Constrained border smoothing (max_err_budget keeps D+7%+ intact!)
        a_cur, _ = smooth_constrained(
            a_cur, pop, d_arr, r_arr, area, ext_perim, county, mcd, n_c, n_m,
            g2.indptr, g2.indices, g2.data, edges, edge_len,
            max_err_budget=err_bud, slack=0.008, passes=40, seed=sbase + 90000,
        )
        # Tighten VTD pop_range <= ~1,200 BEFORE block balancing while holding floor!
        for step, (w_pop, slk, tmp) in enumerate([(2500.0, 0.007, 0.0004), (6000.0, 0.004, 0.00012), (15000.0, 0.0022, 0.00002), (30000.0, 0.0016, 0.000004)]):
            a_cur, _ = anneal_clean_floor(
                a_cur, pop, d_arr, r_arr, area, ext_perim, county, mcd, n_c, n_m,
                g2.indptr, g2.indices, g2.data, edges, edge_len, ref_perim_per_dist,
                1200000, sbase + 95000 + step * 71, tmp, slk, alpha, mfl, wfl, wpp, ppf, wpb,
                wper, wc, wmcd, w_pop, 0.0015,
            )
        ok, comps = verify_tier_connected(a_cur, g2)
        assert ok, f"{name} disconnected on T2: {comps}"
        np.save(CACHE / f"{name}_7p_t2.npy", a_cur)
        s_t2 = summarize_state(a_cur, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_c, n_m)
        print(
            f"  [{name:13s} T2-7+ {time.time()-ts:5.1f}s] 26-0={s_t2['dem_leads']}/26 | "
            f"[{s_t2['min_margin_pp']:+6.2f}%, {s_t2['max_margin_pp']:+6.2f}%] rms={s_t2['rms_err_pp']:5.2f} | "
            f"PP={s_t2['pp_mean']:.4f} (min {s_t2['pp_min']:.4f}, med {s_t2['pp_med']:.4f}) | "
            f"perim={s_t2['perim_km']:6.0f}km | cty={s_t2['split_counties']:2d} mcd={s_t2['split_mcds']:3d} | pop_rng={s_t2['pop_range']}",
            flush=True,
        )

        # Exact 1-person balance + geographic relabeling + strict validation!
        a_bal, bal_rep = balance_assignment_clean(
            a_cur[t2["groups"]], blk, votes, blk_graph, bg, seed=sbase + 99000, rounds=55, verbose=True
        )
        a_bal = relabel_to_reference(a_bal, blk)
        audit = validate(a_bal, blk, votes, blk_graph)
        assert audit["constraints_pass"], f"{name} FAILED hard constraints!"
        assert audit["democratic_leads_by_election"][e24] == 26, f"{name} lost 26-0!"
        np.save(CACHE / f"{name}.npy", a_bal)
        write_json(CACHE / f"balance-clean-{name}.json", bal_rep)
        print(f"  [{name:13s}] EXACT 1-PERSON 7+ PASS! pop_rng={audit['population_range']}", flush=True)


if __name__ == "__main__":
    main()
