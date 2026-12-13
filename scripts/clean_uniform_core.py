"""Clean-Uniform Redistricting Core (CA-District-2 Aesthetic Standard).

Pure-core Numba-compiled optimization primitives implementing:
  1. Boundary- & County/Town-weighted Kruskal Maximum Spanning Tree ReCom
     (replaces DFS noodle trees with bold, county-aligned cuts).
  2. O(degree) exact EPSG:5070 Area, Perimeter, Polsby-Popper (4*pi*A/P^2),
     County-Split, Town/MCD-Split, and Statewide-Margin error updates.
  3. Zero Reock/circularity penalty (explicitly allows clean L-shapes and bold
     coastal/corridor strips like CA District 2 while banning micro-fractal mold).
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit
from optimize import donor_connected

PI4 = 4.0 * math.pi


@njit(cache=True)
def district_energy(
    d_votes: float,
    r_votes: float,
    pop: float,
    area: float,
    perim: float,
    target_margin: float,
    ideal_pop: float,
    alpha_p4: float,
    w_margin: float,
    w_pp: float,
    pp_floor: float,
    w_pp_bar: float,
    w_perim: float,
    ref_perim_per_dist: float,
    w_pop: float,
) -> float:
    tot_v = d_votes + r_votes
    margin = (d_votes - r_votes) / tot_v if tot_v > 0.0 else 0.0
    err = margin - target_margin
    e_margin = w_margin * (err * err + alpha_p4 * (err ** 4))

    pp = (PI4 * area) / (perim * perim) if perim > 1.0 else 0.0
    pp_safe = pp if pp > 0.005 else 0.005
    e_pp = w_pp * (1.0 / pp_safe)
    if pp < pp_floor:
        gap = pp_floor - pp
        e_pp += w_pp_bar * (gap * gap)

    e_perim = w_perim * (perim / ref_perim_per_dist)
    p_err = (pop - ideal_pop) / ideal_pop
    e_pop = w_pop * (p_err * p_err)
    return e_margin + e_pp + e_perim + e_pop


@njit(cache=True)
def compute_district_state(
    a: np.ndarray,
    pop: np.ndarray,
    d_arr: np.ndarray,
    r_arr: np.ndarray,
    area: np.ndarray,
    ext_perim: np.ndarray,
    edges: np.ndarray,
    edge_len: np.ndarray,
    county: np.ndarray,
    mcd: np.ndarray,
    n_counties: int,
    n_mcds: int,
):
    dp = np.zeros(26, dtype=np.int64)
    dd = np.zeros(26, dtype=np.int64)
    rr = np.zeros(26, dtype=np.int64)
    da = np.zeros(26, dtype=np.float64)
    dper = np.zeros(26, dtype=np.float64)
    c_cnt = np.zeros((n_counties, 26), dtype=np.int32)
    m_cnt = np.zeros((n_mcds, 26), dtype=np.int32)

    for i in range(len(a)):
        x = a[i]
        dp[x] += pop[i]
        dd[x] += d_arr[i]
        rr[x] += r_arr[i]
        da[x] += area[i]
        dper[x] += ext_perim[i]
        c_cnt[county[i], x] += 1
        m_cnt[mcd[i], x] += 1

    for e in range(len(edges)):
        u = edges[e, 0]
        v = edges[e, 1]
        au = a[u]
        av = a[v]
        if au != av:
            L = edge_len[e]
            dper[au] += L
            dper[av] += L

    return dp, dd, rr, da, dper, c_cnt, m_cnt


@njit(cache=True)
def uf_find(parent: np.ndarray, x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True)
def recombine_mst(
    a: np.ndarray,
    pop: np.ndarray,
    d_arr: np.ndarray,
    r_arr: np.ndarray,
    area: np.ndarray,
    ext_perim: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    county: np.ndarray,
    mcd: np.ndarray,
    n_counties: int,
    n_mcds: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    csr_len: np.ndarray,
    edges: np.ndarray,
    edge_len: np.ndarray,
    med_edge_len: float,
    ref_perim_per_dist: float,
    attempts: int,
    seed: int,
    temp: float,
    slack: float,
    alpha_p4: float,
    w_margin: float,
    w_pp: float,
    pp_floor: float,
    w_pp_bar: float,
    w_perim: float,
    w_county: float,
    w_mcd: float,
    w_pop: float,
    county_aff: float,
    mcd_aff: float,
    dir_bias: float,
):
    """Directional + County/Town-weighted Kruskal MST ReCom evaluating EXACT Polsby-Popper,
    County/Town splits, and statewide margin error on every balanced tree cut."""
    np.random.seed(seed)
    n = len(a)
    n_edges = len(edges)
    target_margin = (d_arr.sum() - r_arr.sum()) / max(float(d_arr.sum() + r_arr.sum()), 1.0)
    ideal_pop = pop.sum() / 26.0

    dp, dd, rr, da, dper, c_cnt, m_cnt = compute_district_state(
        a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_counties, n_mcds
    )

    # Track exact area/perimeter of isolated degree-0 island nodes (never visited by BFS)
    iso_area = np.zeros(26, dtype=np.float64)
    iso_perim = np.zeros(26, dtype=np.float64)
    for i in range(n):
        if indptr[i] == indptr[i + 1]:
            d_i = a[i]
            iso_area[d_i] += area[i]
            iso_perim[d_i] += ext_perim[i]

    # Scratch arrays for subgraph MST + BFS tree evaluation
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
        # 1. Pick bordering district pair (x, y): 60% contrast-focused, 40% uniform random
        x = -1
        y = -1
        best_e_idx = -1
        if np.random.random() < 0.60:
            best_score = -1.0
            found_b = 0
            for _ in range(180):
                e = np.random.randint(n_edges)
                ax = int(a[edges[e, 0]])
                ay = int(a[edges[e, 1]])
                if ax != ay:
                    mx = (dd[ax] - rr[ax]) / max(float(dd[ax] + rr[ax]), 1.0)
                    my = (dd[ay] - rr[ay]) / max(float(dd[ay] + rr[ay]), 1.0)
                    ppx = (PI4 * da[ax]) / max(dper[ax] * dper[ax], 1.0)
                    ppy = (PI4 * da[ay]) / max(dper[ay] * dper[ay], 1.0)
                    sc = abs(mx - my) + 0.35 * (abs(mx - target_margin) + abs(my - target_margin))
                    if ppx < pp_floor:
                        sc += 1.5 * (pp_floor - ppx)
                    if ppy < pp_floor:
                        sc += 1.5 * (pp_floor - ppy)
                    if sc > best_score:
                        best_score = sc
                        x, y = ax, ay
                        best_e_idx = e
                    found_b += 1
                    if found_b >= 12:
                        break
        else:
            for _ in range(120):
                e = np.random.randint(n_edges)
                ax = int(a[edges[e, 0]])
                ay = int(a[edges[e, 1]])
                if ax != ay:
                    x, y = ax, ay
                    best_e_idx = e
                    break
        if x < 0:
            continue

        stamp = np.int64(step + 1)
        start_u = edges[best_e_idx, 0]
        nodes[0] = start_u
        in_pair[start_u] = stamp
        local_id[start_u] = 0
        head = 0
        cnt = 1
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

        # Compute directional axis vector for clean parallel-corridor Kruskal MST splits
        use_dir = 0.0
        ux = 1.0
        uy = 0.0
        if dir_bias > 0.0:
            r_mode = np.random.random()
            if r_mode < 0.50:
                # Longitudinal axis between district x and district y centroids (proposes clean parallel bands!)
                sx_x = 0.0
                sy_x = 0.0
                wx_x = 0.0
                sx_y = 0.0
                sy_y = 0.0
                wx_y = 0.0
                for li in range(cnt):
                    gu = nodes[li]
                    wt = area[gu] + 1.0
                    if a[gu] == x:
                        sx_x += cx[gu] * wt
                        sy_x += cy[gu] * wt
                        wx_x += wt
                    else:
                        sx_y += cx[gu] * wt
                        sy_y += cy[gu] * wt
                        wx_y += wt
                dx_c = (sx_y / max(wx_y, 1.0)) - (sx_x / max(wx_x, 1.0))
                dy_c = (sy_y / max(wx_y, 1.0)) - (sy_x / max(wx_x, 1.0))
                dn = math.hypot(dx_c, dy_c)
                if dn > 1.0:
                    ux = dx_c / dn
                    uy = dy_c / dn
                    use_dir = dir_bias
            elif r_mode < 0.75:
                # Random straight angle (clean linear cuts at arbitrary orientation)
                ang = np.random.random() * math.pi
                ux = math.cos(ang)
                uy = math.sin(ang)
                use_dir = dir_bias * 0.75

        # Collect internal edges of x U y with directional + county/town/length affinity weights
        se = 0
        for li in range(cnt):
            u = nodes[li]
            for k in range(indptr[u], indptr[u + 1]):
                v = indices[k]
                if v > u and in_pair[v] == stamp:
                    if se >= max_sub_e:
                        break
                    L = csr_len[k] - 1e-9
                    if L < 0.0:
                        L = 0.0
                    len_f = ((L / med_edge_len) ** 0.55) if L > 0.0 else 0.15
                    aff = 1.0
                    if county[u] == county[v]:
                        aff += county_aff
                    if mcd[u] == mcd[v]:
                        aff += mcd_aff
                    if use_dir > 0.0:
                        ex = cx[v] - cx[u]
                        ey = cy[v] - cy[u]
                        en = math.hypot(ex, ey)
                        if en > 1.0:
                            align = abs(ex * ux + ey * uy) / en
                            aff *= (1.0 + use_dir * align)
                    sub_u[se] = li
                    sub_v[se] = local_id[v]
                    # Negate weight so argsort ascending builds Maximum Spanning Tree!
                    sub_w[se] = -(np.random.random() * 0.65 + 0.65) * len_f * aff
                    se += 1

        if se < cnt - 1:
            continue

        # 2. Kruskal Maximum Spanning Tree on local nodes 0..cnt-1
        order_e = np.argsort(sub_w[:se])
        for li in range(cnt):
            uf_p[li] = li
            t_head[li] = -1
        t_ptr = 0
        tree_edges = 0
        for idx_e in range(se):
            ei = order_e[idx_e]
            lu = sub_u[ei]
            lv = sub_v[ei]
            ru = uf_find(uf_p, lu)
            rv = uf_find(uf_p, lv)
            if ru != rv:
                uf_p[ru] = rv
                t_to[t_ptr] = lv
                t_next[t_ptr] = t_head[lu]
                t_head[lu] = t_ptr
                t_ptr += 1
                t_to[t_ptr] = lu
                t_next[t_ptr] = t_head[lv]
                t_head[lv] = t_ptr
                t_ptr += 1
                tree_edges += 1
                if tree_edges == cnt - 1:
                    break
        if tree_edges != cnt - 1:
            continue

        # 3. Root tree at random node & compute subtree sums bottom-up
        root = np.random.randint(cnt)
        t_order[0] = root
        t_parent[root] = -2
        q_h = 0
        q_t = 1
        while q_h < q_t:
            lu = t_order[q_h]
            q_h += 1
            gu = nodes[lu]
            sp[lu] = pop[gu]
            sd[lu] = d_arr[gu]
            sr[lu] = r_arr[gu]
            sa[lu] = area[gu]
            s_ext[lu] = ext_perim[gu]
            ep = t_head[lu]
            while ep != -1:
                lv = t_to[ep]
                if lv != t_parent[lu] and lv != root:
                    t_parent[lv] = lu
                    t_order[q_t] = lv
                    q_t += 1
                ep = t_next[ep]

        for k in range(cnt - 1, 0, -1):
            lu = t_order[k]
            lp = t_parent[lu]
            sp[lp] += sp[lu]
            sd[lp] += sd[lu]
            sr[lp] += sr[lu]
            sa[lp] += sa[lu]
            s_ext[lp] += s_ext[lu]

        tot_p = sp[root]
        tot_d = sd[root]
        tot_r = sr[root]
        tot_a = sa[root]

        # 4. Collect up to 128 best population-balanced candidate cuts (pre-ranked by margin+pop)
        n_cand = 0
        for k in range(1, cnt):
            lu = t_order[k]
            pa = sp[lu]
            pb = tot_p - pa
            if abs(pa - ideal_pop) > ideal_pop * slack or abs(pb - ideal_pop) > ideal_pop * slack:
                continue
            ma = (sd[lu] - sr[lu]) / max(float(sd[lu] + sr[lu]), 1.0) - target_margin
            mb = ((tot_d - sd[lu]) - (tot_r - sr[lu])) / max(float((tot_d - sd[lu]) + (tot_r - sr[lu])), 1.0) - target_margin
            proxy = w_margin * (ma * ma + alpha_p4 * ma ** 4 + mb * mb + alpha_p4 * mb ** 4)
            proxy += w_pop * (((pa - ideal_pop) / ideal_pop) ** 2 + ((pb - ideal_pop) / ideal_pop) ** 2)
            if n_cand < 128:
                cand_nodes[n_cand] = lu
                cand_proxy[n_cand] = proxy
                n_cand += 1
            else:
                # Replace worst if better
                w_idx = 0
                for ci in range(1, 128):
                    if cand_proxy[ci] > cand_proxy[w_idx]:
                        w_idx = ci
                if proxy < cand_proxy[w_idx]:
                    cand_nodes[w_idx] = lu
                    cand_proxy[w_idx] = proxy

        if n_cand == 0:
            continue

        # Compute BEFORE energy of pair (x, y), including exact county/mcd split contributions!
        # Count distinct counties & mcds currently in x and in y (split contribution = #districts - 1, so delta is exact!)
        before_c_pieces = 0
        before_m_pieces = 0
        side_stamp += 1
        st_b = side_stamp
        for li in range(cnt):
            gu = nodes[li]
            c_i = county[gu]
            m_i = mcd[gu]
            if a[gu] == x:
                if c_seen_a[c_i] != st_b:
                    c_seen_a[c_i] = st_b
                    before_c_pieces += 1
                if m_seen_a[m_i] != st_b:
                    m_seen_a[m_i] = st_b
                    before_m_pieces += 1
            else:
                if c_seen_b[c_i] != st_b:
                    c_seen_b[c_i] = st_b
                    before_c_pieces += 1
                if m_seen_b[m_i] != st_b:
                    m_seen_b[m_i] = st_b
                    before_m_pieces += 1

        before_e = (
            district_energy(dd[x], rr[x], dp[x], da[x], dper[x], target_margin, ideal_pop, alpha_p4, w_margin, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
            + district_energy(dd[y], rr[y], dp[y], da[y], dper[y], target_margin, ideal_pop, alpha_p4, w_margin, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
            + w_county * before_c_pieces
            + w_mcd * before_m_pieces
        )

        # 5. Evaluate EXACT full geometry (Area, Perim, PP, County/MCD splits) on each balanced candidate cut!
        best_e = 1e100
        best_cut = -1
        best_per_a = 0.0
        best_per_b = 0.0

        for ci in range(n_cand):
            cut_lu = cand_nodes[ci]
            side_stamp += 1
            st = side_stamp
            # Mark subtree rooted at cut_lu in parent-before-child t_order
            for k in range(cnt):
                lu = t_order[k]
                if lu == cut_lu or (t_parent[lu] >= 0 and side[t_parent[lu]] == st):
                    side[lu] = st

            # Exact perimeter of side A (==st -> x) and side B (!=st -> y) + isolated island terms
            per_a = s_ext[cut_lu] + iso_perim[x]
            per_b = (s_ext[root] - s_ext[cut_lu]) + iso_perim[y]
            area_a = sa[cut_lu] + iso_area[x]
            area_b = (tot_a - sa[cut_lu]) + iso_area[y]
            c_pieces = 0
            m_pieces = 0
            for li in range(cnt):
                gu = nodes[li]
                is_a = side[li] == st
                c_i = county[gu]
                m_i = mcd[gu]
                if is_a:
                    if c_seen_a[c_i] != st:
                        c_seen_a[c_i] = st
                        c_pieces += 1
                    if m_seen_a[m_i] != st:
                        m_seen_a[m_i] = st
                        m_pieces += 1
                else:
                    if c_seen_b[c_i] != st:
                        c_seen_b[c_i] = st
                        c_pieces += 1
                    if m_seen_b[m_i] != st:
                        m_seen_b[m_i] = st
                        m_pieces += 1

                for k in range(indptr[gu], indptr[gu + 1]):
                    gv = indices[k]
                    L = csr_len[k] - 1e-9
                    if L < 0.0:
                        L = 0.0
                    if in_pair[gv] != stamp:
                        # External border to another district
                        if is_a:
                            per_a += L
                        else:
                            per_b += L
                    else:
                        # Internal border between side A and side B
                        lv = local_id[gv]
                        if is_a and side[lv] != st:
                            per_a += L
                            per_b += L

            e_cand = (
                district_energy(sd[cut_lu], sr[cut_lu], sp[cut_lu], area_a, per_a, target_margin, ideal_pop, alpha_p4, w_margin, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
                + district_energy(tot_d - sd[cut_lu], tot_r - sr[cut_lu], tot_p - sp[cut_lu], area_b, per_b, target_margin, ideal_pop, alpha_p4, w_margin, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
                + w_county * c_pieces
                + w_mcd * m_pieces
            )
            if e_cand < best_e:
                best_e = e_cand
                best_cut = cut_lu
                best_per_a = per_a
                best_per_b = per_b

        if best_cut < 0:
            continue

        delta = best_e - before_e
        if delta > 0.0 and np.random.random() >= np.exp(-delta / max(temp, 1e-14)):
            continue

        # Accept move: update assignment and all district state arrays!
        side_stamp += 1
        st = side_stamp
        for k in range(cnt):
            lu = t_order[k]
            if lu == best_cut or (t_parent[lu] >= 0 and side[t_parent[lu]] == st):
                side[lu] = st

        for li in range(cnt):
            gu = nodes[li]
            old_d = a[gu]
            new_d = x if side[li] == st else y
            if old_d != new_d:
                c_cnt[county[gu], old_d] -= 1
                c_cnt[county[gu], new_d] += 1
                m_cnt[mcd[gu], old_d] -= 1
                m_cnt[mcd[gu], new_d] += 1
                a[gu] = new_d

        dp[x] = sp[best_cut]
        dp[y] = tot_p - sp[best_cut]
        dd[x] = sd[best_cut]
        dd[y] = tot_d - sd[best_cut]
        rr[x] = sr[best_cut]
        rr[y] = tot_r - sr[best_cut]
        da[x] = sa[best_cut] + iso_area[x]
        da[y] = (tot_a - sa[best_cut]) + iso_area[y]
        dper[x] = best_per_a
        dper[y] = best_per_b
        accepted += 1

    return a, accepted


@njit(cache=True)
def anneal_clean(
    a: np.ndarray,
    pop: np.ndarray,
    d_arr: np.ndarray,
    r_arr: np.ndarray,
    area: np.ndarray,
    ext_perim: np.ndarray,
    county: np.ndarray,
    mcd: np.ndarray,
    n_counties: int,
    n_mcds: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    csr_len: np.ndarray,
    edges: np.ndarray,
    edge_len: np.ndarray,
    ref_perim_per_dist: float,
    attempts: int,
    seed: int,
    temp: float,
    slack: float,
    alpha_p4: float,
    w_margin: float,
    w_pp: float,
    pp_floor: float,
    w_pp_bar: float,
    w_perim: float,
    w_county: float,
    w_mcd: float,
    w_pop: float,
    w_anti_tooth: float,
):
    """O(degree) exact Polsby-Popper + County/Town + Statewide-Margin boundary annealing."""
    np.random.seed(seed)
    n = len(a)
    n_edges = len(edges)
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
        u = edges[e, 0]
        v = edges[e, 1]
        if np.random.random() < 0.5:
            u, v = v, u
        x = int(a[u])
        y = int(a[v])
        if x == y:
            continue

        pa = dp[x] - pop[u]
        pb = dp[y] + pop[u]
        if abs(pa - ideal_pop) > ideal_pop * slack and abs(pa - ideal_pop) >= abs(dp[x] - ideal_pop):
            continue
        if abs(pb - ideal_pop) > ideal_pop * slack and abs(pb - ideal_pop) >= abs(dp[y] - ideal_pop):
            continue

        # O(degree) exact perimeter delta + local neighbor smoothing count
        len_x = 0.0
        len_y = 0.0
        len_other = 0.0
        deg_x = 0
        deg_y = 0
        for k in range(indptr[u], indptr[u + 1]):
            w = indices[k]
            aw = a[w]
            L = csr_len[k] - 1e-9
            if L < 0.0:
                L = 0.0
            if aw == x:
                len_x += L
                deg_x += 1
            elif aw == y:
                len_y += L
                deg_y += 1
            else:
                len_other += L

        # Anti-pinch: never leave donor with 0 neighbors of u if pop[u] would isolate a 1-node bridge (handled by donor_connected)
        per_x_new = dper[x] - ext_perim[u] - len_y - len_other + len_x
        per_y_new = dper[y] + ext_perim[u] + len_x + len_other - len_y
        if per_x_new < 1.0 or per_y_new < 1.0:
            continue

        area_x_new = da[x] - area[u]
        area_y_new = da[y] + area[u]
        if area_x_new <= 0.0 or area_y_new <= 0.0:
            continue

        dx_new = dd[x] - d_arr[u]
        dy_new = dd[y] + d_arr[u]
        rx_new = rr[x] - r_arr[u]
        ry_new = rr[y] + r_arr[u]

        c_i = county[u]
        m_i = mcd[u]
        dc_split = 0.0
        if c_cnt[c_i, x] == 1:
            dc_split -= 1.0
        if c_cnt[c_i, y] == 0:
            dc_split += 1.0

        dm_split = 0.0
        if m_cnt[m_i, x] == 1:
            dm_split -= 1.0
        if m_cnt[m_i, y] == 0:
            dm_split += 1.0

        e_before = (
            district_energy(dd[x], rr[x], dp[x], da[x], dper[x], target_margin, ideal_pop, alpha_p4, w_margin, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
            + district_energy(dd[y], rr[y], dp[y], da[y], dper[y], target_margin, ideal_pop, alpha_p4, w_margin, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
        )
        e_after = (
            district_energy(dx_new, rx_new, pa, area_x_new, per_x_new, target_margin, ideal_pop, alpha_p4, w_margin, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
            + district_energy(dy_new, ry_new, pb, area_y_new, per_y_new, target_margin, ideal_pop, alpha_p4, w_margin, w_pp, pp_floor, w_pp_bar, w_perim, ref_perim_per_dist, w_pop)
        )

        # Anti-tooth penalty: discourages creating 1-unit protruding fingers (deg_y == 1 while deg_x >= 3)
        tooth_delta = 0.0
        if w_anti_tooth > 0.0:
            if deg_y == 1 and deg_x >= 2:
                tooth_delta += w_anti_tooth
            elif deg_x == 1 and deg_y >= 2:
                tooth_delta -= w_anti_tooth

        delta = (e_after - e_before) + w_county * dc_split + w_mcd * dm_split + tooth_delta
        if delta > 0.0 and np.random.random() >= np.exp(-delta / max(temp, 1e-14)):
            continue
        if not donor_connected(u, x, a, indptr, indices, visited, step + 1, queue):
            continue

        a[u] = y
        dp[x], dp[y] = pa, pb
        dd[x], dd[y] = dx_new, dy_new
        rr[x], rr[y] = rx_new, ry_new
        da[x], da[y] = area_x_new, area_y_new
        dper[x], dper[y] = per_x_new, per_y_new
        c_cnt[c_i, x] -= 1
        c_cnt[c_i, y] += 1
        m_cnt[m_i, x] -= 1
        m_cnt[m_i, y] += 1
        accepted += 1

    return a, accepted


@njit(cache=True)
def smooth_constrained(
    a: np.ndarray,
    pop: np.ndarray,
    d_arr: np.ndarray,
    r_arr: np.ndarray,
    area: np.ndarray,
    ext_perim: np.ndarray,
    county: np.ndarray,
    mcd: np.ndarray,
    n_counties: int,
    n_mcds: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    csr_len: np.ndarray,
    edges: np.ndarray,
    edge_len: np.ndarray,
    max_err_budget: float,
    slack: float,
    passes: int,
    seed: int,
):
    """Greedy deterministic/randomized border smoothing: removes jagged teeth & county shards
    strictly reducing perimeter (or fixing county splits without increasing perimeter) while
    keeping max margin error from statewide <= max_err_budget."""
    np.random.seed(seed)
    n = len(a)
    target_margin = (d_arr.sum() - r_arr.sum()) / max(float(d_arr.sum() + r_arr.sum()), 1.0)
    ideal_pop = pop.sum() / 26.0

    dp, dd, rr, da, dper, c_cnt, m_cnt = compute_district_state(
        a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_counties, n_mcds
    )
    visited = np.zeros(n, dtype=np.int64)
    queue = np.empty(n, dtype=np.int32)
    stamp = np.int64(1)
    total_moved = 0

    for _ in range(passes):
        order = np.random.permutation(n)
        moved = 0
        for idx in range(n):
            u = order[idx]
            x = int(a[u])
            # Find neighboring district with longest shared border with u
            len_x = 0.0
            best_y = -1
            best_len_y = 0.0
            for k in range(indptr[u], indptr[u + 1]):
                w = indices[k]
                aw = int(a[w])
                L = max(0.0, csr_len[k] - 1e-9)
                if aw == x:
                    len_x += L
            # Accumulate per-neighbor-district border lengths (tiny degree, simple scan)
            for k in range(indptr[u], indptr[u + 1]):
                cand_y = int(a[indices[k]])
                if cand_y == x:
                    continue
                ly = 0.0
                for k2 in range(indptr[u], indptr[u + 1]):
                    if int(a[indices[k2]]) == cand_y:
                        ly += max(0.0, csr_len[k2] - 1e-9)
                if ly > best_len_y:
                    best_len_y = ly
                    best_y = cand_y

            if best_y < 0:
                continue
            y = best_y
            # Only move if it strictly shortens perimeter (len_y > len_x * 1.02) OR heals a 1-unit county shard cleanly!
            c_i = county[u]
            heals_county = (c_cnt[c_i, x] == 1 and c_cnt[c_i, y] > 0)
            if not (best_len_y > len_x * 1.02 or (heals_county and best_len_y >= len_x * 0.85)):
                continue

            pa = dp[x] - pop[u]
            pb = dp[y] + pop[u]
            if abs(pa - ideal_pop) > ideal_pop * slack or abs(pb - ideal_pop) > ideal_pop * slack:
                continue

            dx_new = dd[x] - d_arr[u]
            dy_new = dd[y] + d_arr[u]
            rx_new = rr[x] - r_arr[u]
            ry_new = rr[y] + r_arr[u]
            mx_old = abs((dd[x] - rr[x]) / max(float(dd[x] + rr[x]), 1.0) - target_margin)
            my_old = abs((dd[y] - rr[y]) / max(float(dd[y] + rr[y]), 1.0) - target_margin)
            mx_new = abs((dx_new - rx_new) / max(float(dx_new + rx_new), 1.0) - target_margin)
            my_new = abs((dy_new - ry_new) / max(float(dy_new + ry_new), 1.0) - target_margin)

            if max(mx_new, my_new) > max(max_err_budget, max(mx_old, my_old)):
                continue

            stamp += 1
            if not donor_connected(u, x, a, indptr, indices, visited, stamp, queue):
                continue

            a[u] = y
            dp[x], dp[y] = pa, pb
            dd[x], dd[y] = dx_new, dy_new
            rr[x], rr[y] = rx_new, ry_new
            c_cnt[c_i, x] -= 1
            c_cnt[c_i, y] += 1
            moved += 1

        total_moved += moved
        if moved == 0:
            break

    return a, total_moved


def summarize_state(
    a: np.ndarray,
    pop: np.ndarray,
    d_arr: np.ndarray,
    r_arr: np.ndarray,
    area: np.ndarray,
    ext_perim: np.ndarray,
    edges: np.ndarray,
    edge_len: np.ndarray,
    county: np.ndarray,
    mcd: np.ndarray,
    n_counties: int,
    n_mcds: int,
) -> dict:
    dp, dd, rr, da, dper, c_cnt, m_cnt = compute_district_state(
        a, pop, d_arr, r_arr, area, ext_perim, edges, edge_len, county, mcd, n_counties, n_mcds
    )
    target = float((d_arr.sum() - r_arr.sum()) / max(float(d_arr.sum() + r_arr.sum()), 1.0))
    margins = (dd - rr) / np.maximum(dd + rr, 1)
    errs_pp = np.abs(margins - target) * 100.0
    pps = (4.0 * np.pi * da) / np.maximum(dper * dper, 1.0)
    c_pieces = (c_cnt > 0).sum(axis=1)
    split_counties = int((c_pieces > 1).sum())
    extra_c = int(np.maximum(0, c_pieces - 1).sum())
    m_pieces = (m_cnt > 0).sum(axis=1)
    split_mcds = int((m_pieces > 1).sum())
    cut_edges = int((a[edges[:, 0]] != a[edges[:, 1]]).sum())
    return {
        "dem_leads": int((margins > 0).sum()),
        "min_margin_pp": round(float(margins.min() * 100.0), 2),
        "max_margin_pp": round(float(margins.max() * 100.0), 2),
        "max_err_pp": round(float(errs_pp.max()), 2),
        "rms_err_pp": round(float(np.sqrt(np.mean(errs_pp ** 2))), 2),
        "pp_mean": round(float(pps.mean()), 4),
        "pp_min": round(float(pps.min()), 4),
        "pp_med": round(float(np.median(pps)), 4),
        "perim_km": round(float(dper.sum() / 1000.0), 1),
        "cut_edges": cut_edges,
        "split_counties": split_counties,
        "extra_county_pieces": extra_c,
        "split_mcds": split_mcds,
        "pop_range": int(dp.max() - dp.min()),
    }


def verify_tier_connected(a: np.ndarray, graph) -> tuple[bool, list[int]]:
    """Return (all_single_component, component_counts) ignoring degree-0 island nodes."""
    from scipy.sparse.csgraph import connected_components

    deg = np.diff(graph.indptr)
    non_iso = deg > 0
    comps = []
    for d in range(26):
        nodes = np.flatnonzero((a == d) & non_iso)
        if len(nodes) == 0:
            comps.append(0)
        else:
            nc = int(connected_components(graph[nodes][:, nodes], directed=False, return_labels=False))
            comps.append(nc)
    return all(c == 1 for c in comps), comps


def repair_connected_tier(a: np.ndarray, pop: np.ndarray, graph, island_district: int = 9) -> np.ndarray:
    """Ensure every district is a single connected component on `graph`, pinning degree-0 islands to `island_district`."""
    from scipy.sparse.csgraph import connected_components

    out = a.copy().astype(np.int16)
    deg = np.diff(graph.indptr)
    iso = deg == 0
    out[iso] = island_district

    indptr = graph.indptr
    indices = graph.indices
    data = graph.data

    for _ in range(20):
        changed = False
        for d in range(26):
            nodes = np.flatnonzero((out == d) & (~iso))
            if len(nodes) == 0:
                continue
            nc, labels = connected_components(graph[nodes][:, nodes], directed=False)
            if nc <= 1:
                continue
            # Keep component with largest population (tie-break: largest count)
            comp_pops = np.bincount(labels, weights=pop[nodes] + 1e-3, minlength=nc)
            main_c = int(np.argmax(comp_pops))
            for c_id in range(nc):
                if c_id == main_c:
                    continue
                frag = nodes[labels == c_id]
                # Reassign entire fragment to bordering district with longest shared border
                nbr_len = {}
                for u in frag:
                    for k in range(indptr[u], indptr[u + 1]):
                        v = indices[k]
                        dv = int(out[v])
                        if dv != d:
                            nbr_len[dv] = nbr_len.get(dv, 0.0) + max(0.0, float(data[k]) - 1e-9) + 1e-3
                if nbr_len:
                    best_d = max(nbr_len.items(), key=lambda kv: kv[1])[0]
                    out[frag] = best_d
                    changed = True
        if not changed:
            break

    ok, comps = verify_tier_connected(out, graph)
    assert ok, f"repair_connected_tier failed to produce 26 single components: {comps}"
    return out


def make_mst_seed(
    pop: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    county: np.ndarray,
    mcd: np.ndarray,
    graph,
    seed: int = 101,
    radial_bias: float = 0.0,
    island_district: int = 9,
) -> np.ndarray:
    """Build a clean, smooth, connected 26-district balanced initial partition via weighted
    Kruskal Maximum Spanning Tree recursive bipartition (optionally biased radially from NYC)."""
    rng = np.random.default_rng(seed)
    n = len(pop)
    deg = np.diff(graph.indptr)
    non_iso = np.flatnonzero(deg > 0)
    ideal = pop.sum() / 26.0
    indptr = graph.indptr
    indices = graph.indices
    data = graph.data

    # NYC hub reference (population-weighted centroid of highest-density/southeastern cluster ~ Manhattan/Bronx)
    # Use Bronx/Manhattan median coords: in EPSG:5070, Manhattan/Bronx is roughly top-pop units in NYC
    # Specifically compute pop-weighted centroid of the dense southeastern cluster (Manhattan/Bronx)
    cx_n = cx[non_iso]
    cy_n = cy[non_iso]
    pop_n = pop[non_iso]
    nyc_mask = (cy_n < np.percentile(cy_n, 30)) & (cx_n < np.percentile(cx_n, 75))
    hub_x = float(np.average(cx_n[nyc_mask], weights=np.maximum(pop_n[nyc_mask], 1)))
    hub_y = float(np.average(cy_n[nyc_mask], weights=np.maximum(pop_n[nyc_mask], 1)))

    # Pre-extract undirected edge list among non-isolated nodes
    u_list, v_list, l_list = [], [], []
    for u in non_iso:
        for k in range(indptr[u], indptr[u + 1]):
            v = int(indices[k])
            if v > u:
                u_list.append(int(u))
                v_list.append(v)
                l_list.append(max(0.0, float(data[k]) - 1e-9))
    u_arr = np.array(u_list, dtype=np.int32)
    v_arr = np.array(v_list, dtype=np.int32)
    l_arr = np.array(l_list, dtype=np.float64)
    med_l = float(np.median(l_arr[l_arr > 0])) if np.any(l_arr > 0) else 1.0

    # Precompute radial alignment per edge (1.0 when edge connects radially out from NYC hub, 0.0 tangential)
    if radial_bias > 0.0:
        mx = 0.5 * (cx[u_arr] + cx[v_arr]) - hub_x
        my = 0.5 * (cy[u_arr] + cy[v_arr]) - hub_y
        r_norm = np.hypot(mx, my) + 1.0
        ex = cx[v_arr] - cx[u_arr]
        ey = cy[v_arr] - cy[u_arr]
        e_norm = np.hypot(ex, ey) + 1.0
        rad_align = np.abs((mx * ex + my * ey) / (r_norm * e_norm))
    else:
        rad_align = np.zeros(len(u_arr), dtype=np.float64)

    a = np.full(n, -1, dtype=np.int16)
    next_id = [0]

    def split_region(region_nodes: np.ndarray, k_seats: int, tol_base: float = 0.025) -> None:
        if k_seats == 1:
            a[region_nodes] = next_id[0]
            next_id[0] += 1
            return

        k1 = k_seats // 2
        k2 = k_seats - k1
        target1 = k1 * ideal
        target2 = k2 * ideal

        in_reg = np.zeros(n, dtype=np.bool_)
        in_reg[region_nodes] = True
        e_mask = in_reg[u_arr] & in_reg[v_arr]
        eu = u_arr[e_mask]
        ev = v_arr[e_mask]
        el = l_arr[e_mask]
        er = rad_align[e_mask]

        # Local indexing
        loc = np.full(n, -1, dtype=np.int32)
        loc[region_nodes] = np.arange(len(region_nodes), dtype=np.int32)
        lu = loc[eu]
        lv = loc[ev]
        same_c = (county[eu] == county[ev]).astype(np.float64)
        same_m = (mcd[eu] == mcd[ev]).astype(np.float64)
        len_f = np.where(el > 0.0, (el / med_l) ** 0.5, 0.15)

        best_cut_nodes = None
        best_err = 1e100
        # Try up to 40 randomized MSTs to find a clean balanced cut
        for attempt in range(40):
            tol = tol_base * (1.0 + 0.15 * max(0, attempt - 10))
            noise = rng.uniform(0.65, 1.35, size=len(eu))
            w = noise * len_f * (1.0 + 2.0 * same_c + 1.0 * same_m) * (1.0 + radial_bias * er)
            order = np.argsort(-w)
            m = len(region_nodes)
            parent = np.arange(m, dtype=np.int32)
            adj = [[] for _ in range(m)]
            added = 0
            for idx in order:
                a0, b0 = int(lu[idx]), int(lv[idx])
                ra, rb = a0, b0
                while parent[ra] != ra:
                    parent[ra] = parent[parent[ra]]
                    ra = parent[ra]
                while parent[rb] != rb:
                    parent[rb] = parent[parent[rb]]
                    rb = parent[rb]
                if ra != rb:
                    parent[ra] = rb
                    adj[a0].append(b0)
                    adj[b0].append(a0)
                    added += 1
                    if added == m - 1:
                        break
            if added != m - 1:
                continue

            # Root tree & compute subtree pops
            root = int(rng.integers(m))
            t_par = np.full(m, -1, dtype=np.int32)
            t_par[root] = -2
            t_ord = [root]
            for cur in t_ord:
                for nxt in adj[cur]:
                    if nxt != t_par[cur] and nxt != root:
                        t_par[nxt] = cur
                        t_ord.append(nxt)
            sub_p = pop[region_nodes].astype(np.int64).copy()
            for cur in reversed(t_ord[1:]):
                sub_p[t_par[cur]] += sub_p[cur]
            tot_p = int(sub_p[root])

            # Check every edge cut for either (k1, k2) or (k2, k1)
            for cur in t_ord[1:]:
                p1 = int(sub_p[cur])
                p2 = tot_p - p1
                # Orientation 1: cur subtree gets k1
                e1 = max(abs(p1 - target1) / target1, abs(p2 - target2) / target2)
                if e1 < best_err:
                    best_err = e1
                    best_cut_nodes = (cur, t_ord, t_par, True)
                # Orientation 2: cur subtree gets k2
                e2 = max(abs(p1 - target2) / target2, abs(p2 - target1) / target1)
                if e2 < best_err:
                    best_err = e2
                    best_cut_nodes = (cur, t_ord, t_par, False)
            if best_err <= tol:
                break

        assert best_cut_nodes is not None, f"Failed to bisect region of size {len(region_nodes)} into ({k1},{k2})"
        cut_node, t_ord, t_par, orient1 = best_cut_nodes
        in_sub = np.zeros(len(region_nodes), dtype=np.bool_)
        in_sub[cut_node] = True
        for cur in t_ord:
            if t_par[cur] >= 0 and in_sub[t_par[cur]]:
                in_sub[cur] = True
        part_a = region_nodes[in_sub]
        part_b = region_nodes[~in_sub]
        if orient1:
            split_region(part_a, k1, tol_base)
            split_region(part_b, k2, tol_base)
        else:
            split_region(part_a, k2, tol_base)
            split_region(part_b, k1, tol_base)

    split_region(non_iso, 26)
    a[deg == 0] = island_district
    ok, comps = verify_tier_connected(a, graph)
    assert ok, f"make_mst_seed produced disconnected components: {comps}"
    return a
