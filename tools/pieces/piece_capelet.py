"""Saturalia Belle Capelet (slot 46, the cloak slot): a short crimson-velvet shoulder cape, open in front from the throat,
falling over the shoulders and the top of the arms, longer behind; white faux fur all round its edge (collar, fronts and
hem) and an emerald satin bow at the throat whose long ties end in two white pompoms.

Rings round the body's vertical axis from the collar down to the hem, each on the convex hull of its slice of the body
(torso and arms: the cape spans the armpits) plus the cloth's ease, hanging a little outward below the shoulders. The
cloth follows the skin under it with smoothed weights (over the armpits it blends the arm into the chest and back)."""
import numpy as np

import mk_blend
import mk_fit
import mk_geom
import sb_shapes as S
from mk_parts import Part, solid_parts
from sb_shapes import hull_radius

STEM = "Capelet"
THICK = 0.08
COLS = 200
STEP = 0.2
EASE = (0.45, 0.85)     # off the body's hull at the collar and at the hem
TOP = [(0.0, 108.9), (0.6, 109.4), (1.57, 110.1), (2.4, 110.4), (np.pi, 110.5)]       # the collar line
HEM = [(0.0, 101.6), (0.9, 101.6), (1.3, 99.6), (1.75, 97.8), (2.4, 96.6), (np.pi, 96.2)]
OPEN = (0.2, 1.05)      # the front opening's half-angle at the collar and at the hem
SLOPE = 0.10            # how far out the cloth leans per unit it falls below the shoulders
FUR_R = (0.5, 0.62)
BOW_DROP = 0.9


def body_slices(proxy, zs, th):
    """Hull radius of every horizontal slab of the body (no hands, no head) round the axis at x 0, y cy(z)."""
    hands = proxy.mask_bones(("Hand", "Finger"))
    head = proxy.mask_bones(("Head",))
    pv = proxy.v[(hands < 0.2) & (head < 0.2)]
    # the axis: the middle of the central column's depth (mk_fit.torso_axis leaves out everything weighted to the
    # clavicles, i.e. the upper back at the shoulders: its axis slid to the front of the chest there and the hulls,
    # seen from outside, came out huge behind)
    cy = np.array([0.5 * (pv[m, 1].min() + pv[m, 1].max()) if m.sum() > 3 else np.nan
                   for m in (((np.abs(pv[:, 2] - z) < 0.4) & (np.abs(pv[:, 0]) < 4.0)) for z in zs)])
    good = np.isfinite(cy)
    cy = np.interp(zs, zs[good], cy[good])
    cy = np.convolve(np.pad(cy, 5, mode="edge"), np.ones(11) / 11, mode="valid")
    R = np.zeros((len(zs), len(th)))
    for r, z in enumerate(zs):
        sl = pv[np.abs(pv[:, 2] - z) < 0.3]
        R[r] = hull_radius(sl[:, 0], sl[:, 1] - cy[r], th)
    return R, cy


def cape_grid(proxy):
    top = mk_fit.sym_curve(TOP)
    hem = mk_fit.sym_curve(HEM)
    th = np.pi + 2 * np.pi * np.arange(COLS) / COLS          # column 0 at the back
    tha = np.abs(np.arctan2(np.sin(th), np.cos(th)))
    z0 = top(tha)
    z1 = hem(tha)
    n_rows = int(np.ceil((z0 - z1).max() / STEP)) + 1
    f = np.linspace(0, 1, n_rows)
    Z = z0[None, :] + (z1 - z0)[None, :] * f[:, None]
    zs = np.linspace(Z.min() - 0.5, Z.max() + 0.5, 90)
    Rs, cy = body_slices(proxy, zs, th)
    raw = Rs.copy()
    # smoothed hard down the body (the arms entering the slices made a ledge across the back), never more than 0.15
    # inside the real hull (the ease keeps the cloth off the skin)
    for _ in range(36):
        Rs[1:-1] = 0.25 * Rs[:-2] + 0.5 * Rs[1:-1] + 0.25 * Rs[2:]
        Rs = 0.25 * np.roll(Rs, 1, 1) + 0.5 * Rs + 0.25 * np.roll(Rs, -1, 1)
        Rs = np.maximum(Rs, raw - 0.15)
    R = np.zeros_like(Z)
    CY = np.interp(Z, zs, cy)
    for c in range(COLS):
        R[:, c] = np.interp(Z[:, c], zs, Rs[:, c])
    ease = EASE[0] + (EASE[1] - EASE[0]) * f[:, None]
    want = R + ease
    # below the widest point (the shoulders) the cape hangs: never closer in than the row above minus a little,
    # leaning out by SLOPE per unit of fall
    out = want.copy()
    for r in range(1, n_rows):
        dz = Z[r - 1] - Z[r]
        out[r] = np.maximum(want[r], out[r - 1] + SLOPE * dz - 0.02)
    # a soft fall (no ledge where the arms come into the slices): smoothed down the cloth, never inside the body
    for _ in range(420):
        sm = out.copy()
        sm[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
        out = np.maximum(want, sm)
    P = np.stack([np.sin(th)[None, :] * out, CY + np.cos(th)[None, :] * out, Z], -1)
    return P, th, tha, f


def build(body, proxy, log=print):
    grid, th, tha, frac = cape_grid(proxy)
    rows, cols = grid.shape[:2]
    p = grid.reshape(-1, 3)
    t = mk_geom.grid_tris(rows, cols, wrap=True)
    cen = p[t].mean(1)
    if (mk_geom.face_normals(p, t) * np.c_[cen[:, 0], cen[:, 1] - np.median(p[:, 1]), np.zeros(len(t))]).sum() < 0:
        t = t[:, ::-1].copy()
    pairs = mk_geom.neighbor_pairs(t, len(p))
    fixed = np.zeros(len(p), bool)
    fixed[:cols] = True
    p = mk_geom.taubin(p, pairs, iters=12, fixed=fixed)
    rr, cc = np.divmod(np.arange(len(p)), cols)
    g = p.reshape(rows, cols, 3)
    ring = np.linalg.norm(np.diff(np.concatenate([g, g[:, :1]], 1), axis=1), axis=2)
    S_ = np.concatenate([np.zeros((rows, 1)), np.cumsum(ring, 1)[:, :-1]], 1).ravel()
    down = np.concatenate([np.zeros((1, cols)), np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=2), 0)], 0).ravel()
    attrs = {"S": S_, "D": down, "f": frac[rr], "tha": tha[cc]}
    p, t, attrs = mk_geom.open_ring_seam(p, t, np.arange(rows) * cols, attrs, "S", np.cumsum(ring, 1)[:, -1])
    # the front opening, widening downward (round at the throat)
    half = OPEN[0] + (OPEN[1] - OPEN[0]) * attrs["f"] ** 0.9
    v, tt, a = mk_geom.iso_cut(p, t, attrs["tha"] - half, attrs)
    # crumbs at the opening's tip go (pieces counted on the welded surface: the texture seam down the back splits
    # the unwelded one into its two halves)
    wv0, wt0, first0, inv0 = mk_fit.welded(v, tt)
    e = mk_geom.unique_edges(wt0)
    lab = mk_geom.components(len(wv0), e[:, 0], e[:, 1])
    big = np.bincount(lab[wt0[:, 0]]).argmax()
    keep_t = lab[inv0[tt[:, 0]]] == big
    v, tt, _, used = mk_geom.compact(v, tt[keep_t])
    a = {k: x[used] for k, x in a.items()}
    v = S.smooth_boundary_welded(v, tt, iters=10, lam=0.45)
    log("capelet: %d rows x %d, %d verts after the front opening" % (rows, cols, len(v)))
    # weights and slider data of the skin under the cloth, smoothed well (the cape spans the armpits)
    w, D = mk_fit.transfer(v, proxy)[:2]
    wv_, wt_, first_, inv_ = mk_fit.welded(v, tt)
    pairs_w = mk_geom.neighbor_pairs(wt_, len(wv_))
    ww = mk_geom.smooth(w[first_], pairs_w, 24, 0.5)
    ww /= np.maximum(ww.sum(1, keepdims=True), 1e-9)
    Dw = mk_geom.smooth(D[first_].reshape(len(wv_), -1), pairs_w, 12, 0.5).reshape((len(wv_),) + D.shape[1:])
    w, D = ww[inv_], Dw[inv_]
    nrm = mk_geom.vertex_normals(wv_, wt_)[inv_]
    D = mk_fit.garment_conform(v, D.astype(np.float64), proxy, slack_margin=0.6, normals=nrm, smooth_tris=tt,
                               smooth_iters=60, min_cos=0.5)
    uv = np.stack([a["S"], a["D"]], 1)
    parts = solid_parts("capelet", STEM, v, tt, uv, w, D, THICK, ("capelet", "patch:lining", "patch:edge"),
                        ("velvet", "lining", "edge"), rim_segments=2, normals=nrm)
    # fur all round the edge (one closed loop: collar, the fronts and the hem)
    lp = max(mk_geom.boundary_loops(wt_), key=len)
    P = wv_[lp]
    # the cut's staircase smoothed out at a coarse spacing first, then resampled fine
    P = mk_geom.resample_polyline(P, max(60, int(S.arc_length(P, True)[-1] / 0.35)), closed=True)
    for _ in range(6):
        P = 0.5 * P + 0.25 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
    P = mk_geom.resample_polyline(P, max(80, int(S.arc_length(P, True)[-1] / 0.14)), closed=True)
    for _ in range(4):
        P = 0.5 * P + 0.25 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
    tree = mk_blend.bvh(wv_, wt_)
    loc, nn, face, _ = mk_blend.nearest(tree, P)
    axis_pt = np.c_[np.zeros(len(P)), np.full(len(P), np.median(wv_[:, 1])), P[:, 2]]
    nn = nn * np.sign(((P - axis_pt) * nn).sum(1, keepdims=True) + 1e-9)
    centre = P + nn * (FUR_R[0] - THICK * 0.5)
    tri = wt_[face]
    bc = mk_blend.barycentric(loc, wv_[tri[:, 0]], wv_[tri[:, 1]], wv_[tri[:, 2]])
    Wc = np.einsum("nk,nkb->nb", bc, ww[tri])
    Dc = np.einsum("nk,nksd->nsd", bc, Dw[tri])
    for q, src in S.fur_trim("fur_edge", STEM + "Fur", centre, nn, FUR_R[0], FUR_R[1], closed=True,
                             island="fur_capelet"):
        q.w, q.D = Wc[src], Dc[src]
        parts.append(q)
    # the bow at the throat (on the collar's fur where the fronts meet) with long ties and pompoms
    front = (wv_[:, 1] > np.median(wv_[:, 1])) & (np.abs(wv_[:, 0]) < 2.5)
    k = np.nonzero(front)[0]
    k = k[np.argmax(wv_[k, 2])]
    throat = np.array([0.0, wv_[k, 1], wv_[k, 2] - 0.6])
    # the front of the body at the throat's height (a ray from in front: the upper chest stands forward of the neck)
    o = np.array([0.0, 30.0, throat[2] - 0.45])
    loc2, n2, _, _ = mk_blend.raycast(proxy.tree, o[None], np.array([[0, -1.0, 0]]), 60.0)
    n0 = np.array([0.0, 1.0, -0.15])
    n0 /= np.linalg.norm(n0)
    # in front of the skin and of the collar's fur (the fur roll stands about a unit off the cloth)
    c = np.array([0.0, max(loc2[0][1], throat[1]) + 1.3, throat[2] - 0.45])
    wb, Db = mk_fit.transfer(c[None], proxy)[:2]
    for name, bv, bt, buv in S.bow(c, n0, np.array([0, 0, 1.0]), width=3.0, ribbon_w=0.62, tails=0.7):
        parts.append(S.rigid("throatbow_" + name, STEM + "Satin", bv, bt, buv, "satin_capelet", "satin", wb[0], Db[0]))
    # the ties: two ribbons from the knot down over the chest, a pompom at each end
    for side in (-1, 1):
        pts = []
        for s_ in np.linspace(0, 1, 18):
            pnt = c + np.array([side * (0.3 + 1.5 * s_), -0.3 * s_, -(0.25 + 5.6 * s_)])
            pts.append(pnt)
        pts = np.array(pts)
        pts = mk_fit.push_out(pts, proxy, 0.7, iters=3)
        tv, ttr, tuv = S.ribbon(pts, np.repeat(n0[None], len(pts), 0), 0.46, 0.07, 8)
        wtie, Dtie = mk_fit.transfer(pts[:1], proxy)[:2]
        parts.append(S.rigid("tie%d" % side, STEM + "Satin", tv, ttr, tuv, "satin_capelet_ties", "satin", wtie[0],
                             Dtie[0]))
        for q in S.pompom("tiepom%d" % side, STEM + "Fur", pts[-1] + np.array([0, 0.25, -0.6]), 0.7,
                          island="fur_pompom"):
            wpp, Dpp = mk_fit.transfer((pts[-1] + np.array([0, -0.4, 0]))[None], proxy)[:2]
            q.w = np.repeat(wpp, len(q.v), 0)
            q.D = np.repeat(Dpp, len(q.v), 0)
            parts.append(q)
    for p_ in parts:
        p_.bones = list(proxy.bones)
        p_.sliders = list(proxy.slider_names)
        if p_.mat == "satin":
            p_.shape = STEM + "Satin"
        elif p_.mat == "fur":
            p_.shape = STEM + "Fur"
        elif p_.mat == "furshell":
            p_.shape = STEM + "FurShell"
        elif p_.name.endswith("_in"):
            p_.shape = STEM + "Lining"
        else:
            p_.shape = STEM
    return {"parts": parts}
