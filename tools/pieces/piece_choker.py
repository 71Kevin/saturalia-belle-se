"""Saturalia Belle Choker (slot 45): a crimson-velvet ribbon round the middle of the neck, a little lower in front,
edged with fine gold piping, with a gold jingle bell hanging under a holly sprig at the front.

The ribbon is a band of its own round the neck, as a real one sits: a ring in a plane tilted down to the front (LEVEL),
over the neck's convex hull at every row (taut across the hollows) plus its ease, its section a straight line across
the ribbon (a cone, never a wavy cloth). The neck is the body's AND the head's: in UBE the front and the sides of the
neck above the body's seam (from z 110.65 in front, 113 behind) are the head mesh, which no body slider moves.
(The first ribbon was cast from the body alone round a V dipping to the body's edge in front: there the neck flares
into the chest and the rays past the body's edge found nothing, so the ribbon lay flat on the collarbones, folded over
itself and stood out at the sides.)
Weights and slider data: the skin under every point (body and head), smoothed round the ring; the bell and the holly
move with the ribbon's front."""
import os
import pickle

import numpy as np

import mk_blend
import mk_fit
import mk_geom
import sb_shapes as S
from mk_parts import Part, solid_parts

STEM = "Choker"
OFF = 0.15              # the ribbon's outer face off the neck's hull (its inner face THICK further in)
THICK = 0.09
HALF = 0.6              # half the ribbon's width (1.2 units, ~17 mm)
LEVEL = (112.35, 113.9)  # the ribbon's middle line in front and behind: halfway up the front of the neck (the head
#                          mesh from 110.65 to the jaw at ~114.4) and below the skull behind; the plane between them
#                          leans with the neck. Lower at the sides and behind, the ribbon's lower edge lay on the
#                          trapezius' ramp (hull radius 4.9 -> 4.1 from z 112.5 to 114 at 120 deg off the front), where
#                          the body's neck rises with the clavicles in the idle and met the edge
EDGE_EASE = 0.1         # more ease at the lower edge over the sides and the back (40-160 deg off the front)
ROWS = 9                # across the ribbon
COLS = 144              # round the neck
MAX_SLOPE = 0.5         # the most the ribbon's section may lean out (radius per unit across it)
PIPE_R = 0.06


def neck_skin(proxy, work):
    """The skin round the neck: the body proxy and UBE's head (welded; its weights on the body's bones, no slider
    data)."""
    h = pickle.load(open(os.path.join(work, "ref", "head.pkl"), "rb"))["shape"]
    hv, ht = np.asarray(h["v"], dtype=np.float64), np.asarray(h["t"])
    wv, wt, first, _ = mk_fit.welded(hv, ht)
    hw = np.zeros((len(wv), len(proxy.bones)))
    for j, b in enumerate(h["bones"]):
        if b in proxy.bones:
            hw[:, proxy.bones.index(b)] = np.asarray(h["w"])[first, j]
    hw /= np.maximum(hw.sum(1, keepdims=True), 1e-9)
    n = len(proxy.v)
    v = np.vstack([proxy.v, wv])
    t = np.vstack([proxy.t, wt + n])
    D = np.concatenate([proxy.D, np.zeros((len(wv),) + proxy.D.shape[1:], dtype=np.float32)])
    skin = mk_fit.layer_body(v, t, D)
    skin.w = np.vstack([proxy.w, hw])
    skin.bones = list(proxy.bones)
    skin.slider_names = list(proxy.slider_names)
    return skin


def ring_frame(skin):
    """The ribbon's plane: through the neck's middle at mean(LEVEL), lower in front by LEVEL[1] - LEVEL[0] across
    the neck's depth. Returns its centre, normal (up the neck, leaning forward), the across (x) and forward
    directions in it."""
    zm = 0.5 * (LEVEL[0] + LEVEL[1])
    p = skin.v[(np.abs(skin.v[:, 2] - zm) < 0.5) & (np.abs(skin.v[:, 0]) < 1.5) & (np.abs(skin.v[:, 1] + 2) < 6)]
    yf, yb = p[:, 1].max(), p[:, 1].min()
    slope = (LEVEL[1] - LEVEL[0]) / (yf - yb)
    c = np.array([0.0, 0.5 * (yf + yb), zm])
    n = mk_geom.normalize(np.array([0.0, slope, 1.0]))
    ex = np.array([1.0, 0.0, 0.0])
    ef = mk_geom.normalize(np.cross(n, ex))
    return c, n, ex, ef


def hull_rings(skin, c, n, ex, ef, ss, th):
    """The neck's convex-hull radius at every row s (offset along n) and angle th (0 = forward, toward +x): rays from
    the ring's axis out to the skin, the hull of their hits in the plane."""
    d = np.outer(np.sin(th), ex) + np.outer(np.cos(th), ef)
    R = np.zeros((len(ss), len(th)))
    for i, s in enumerate(ss):
        o = c + n * s
        _, _, _, dist = mk_blend.raycast(skin.tree, np.repeat(o[None], len(th), 0), d, 12.0)
        ok = np.isfinite(dist)
        if ok.sum() < len(th) // 2:
            raise ValueError("choker: the ring's rays miss the neck at row %.2f" % s)
        dist = np.interp(th, th[ok], dist[ok], period=2 * np.pi)
        hits = d * dist[:, None]
        R[i] = S.hull_radius(hits @ ex, hits @ ef, th)
    return R


def band_radius(R, ss, th):
    """Per column, a straight section across the ribbon (radius a + b s) at least OFF outside the hull at every row
    (EDGE_EASE more toward the lower edge over the sides and the back), smoothed round the ring (never back inside)."""
    sc = ss - ss.mean()
    b = ((R - R.mean(0)) * sc[:, None]).sum(0) / (sc ** 2).sum()
    b = np.clip(b, -MAX_SLOPE, MAX_SLOPE)
    aw = np.abs(np.arctan2(np.sin(th), np.cos(th)))
    k_side = np.clip((aw - np.radians(40)) / np.radians(25), 0, 1) * np.clip((np.radians(160) - aw) /
                                                                            np.radians(25), 0, 1)
    k_low = np.clip(-ss / HALF, 0, 1)
    need = R + OFF + EDGE_EASE * k_low[:, None] * k_side[None]
    for _ in range(40):
        b = 0.25 * np.roll(b, 1) + 0.5 * b + 0.25 * np.roll(b, -1)
        a = (need - b[None] * ss[:, None]).max(0)
        a = 0.25 * np.roll(a, 1) + 0.5 * a + 0.25 * np.roll(a, -1)
        a = np.maximum(a, (need - b[None] * ss[:, None]).max(0))
    return a, b


def build(body, proxy, log=print, work=None):
    work = work or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "cache")
    skin = neck_skin(proxy, work)
    c, n, ex, ef = ring_frame(skin)
    th = 2 * np.pi * np.arange(COLS) / COLS                  # column 0 in front
    ss = np.linspace(-HALF, HALF, ROWS)
    R = hull_rings(skin, c, n, ex, ef, np.linspace(-HALF - 0.15, HALF + 0.15, ROWS + 2), th)[1:-1]
    a, b = band_radius(R, ss, th)
    rad = a[None] + b[None] * ss[:, None]
    log("choker: ring %.2f (front) .. %.2f (back) high, radius %.2f..%.2f, section lean %.2f..%.2f"
        % (LEVEL[0], LEVEL[1], rad.min(), rad.max(), b.min(), b.max()))
    # the grid, its seam down the back (the column at th = pi duplicated for the texture)
    thc = np.concatenate([th + np.pi, [3 * np.pi]])            # from the back, round, to the back again
    radc = np.concatenate([np.roll(rad, -COLS // 2, 1), np.roll(rad, -COLS // 2, 1)[:, :1]], 1)
    d = np.outer(np.sin(thc), ex) + np.outer(np.cos(thc), ef)
    V = c[None, None] + n[None, None] * ss[:, None, None] + radc[..., None] * d[None]
    v = V.reshape(-1, 3)
    t = mk_geom.grid_tris(ROWS, COLS + 1)
    radial = v - (c + np.outer((v - c) @ n, n))
    if (mk_geom.face_normals(v, t) * radial[t].mean(1)).sum() < 0:
        t = t[:, ::-1].copy()
    # texture: u along the ribbon (arc length of its middle row), v across it
    mid = V[ROWS // 2]
    u = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))])
    uv = np.stack([np.tile(u, ROWS), np.repeat(ss - ss[0], COLS + 1)], 1)
    # weights and slider data of the skin under every point, smoothed round the ring only: each row keeps the skin's
    # own (the head's weights change fast up the neck, from Spine2 at its seam to Head under the jaw; smoothed across
    # the rows too, the lower edge took more Head than the skin under it and the skin came through it when the head
    # turned in the idle)
    w, D, _ = mk_fit.transfer(v, skin)
    W3 = w.reshape(ROWS, COLS + 1, -1)[:, :COLS]
    D3 = D.reshape(ROWS, COLS + 1, -1)[:, :COLS]
    for _ in range(4):
        W3 = 0.25 * np.roll(W3, 1, 1) + 0.5 * W3 + 0.25 * np.roll(W3, -1, 1)
        D3 = 0.25 * np.roll(D3, 1, 1) + 0.5 * D3 + 0.25 * np.roll(D3, -1, 1)
    w = np.concatenate([W3, W3[:, :1]], 1).reshape(len(v), -1)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-9)
    D = np.concatenate([D3, D3[:, :1]], 1).reshape(D.shape)
    wv, wt, first, inv = mk_fit.welded(v, t)
    nrm_w = mk_geom.vertex_normals(wv, wt)
    D = mk_fit.garment_conform(wv, D[first].astype(np.float64), skin, normals=nrm_w, smooth_tris=wt,
                               smooth_iters=30, min_cos=0.5)
    D, nrm = D[inv], nrm_w[inv]
    w, _ = mk_fit.limit_influences(w, t)
    parts = solid_parts("choker", STEM, v, t, uv, w, D, THICK, ("choker", "patch:lining", "patch:edge"),
                        ("velvet", "lining", "edge"), rim_segments=2, normals=nrm)
    # gold piping along both edges: a closed roll on each edge row, half over the velvet's edge
    tree = mk_blend.bvh(wv, wt)
    for k, row in enumerate((0, ROWS - 1)):
        P = V[row, :-1]
        out = d[:-1]
        path = P - out * THICK * 0.5
        pv, pt, puv, src = S.roll(path, out, PIPE_R + THICK * 0.5, PIPE_R, 8, closed=True)
        loc, _, f2, _ = mk_blend.nearest(tree, path)
        tri = wt[f2]
        bc = mk_blend.barycentric(loc, wv[tri[:, 0]], wv[tri[:, 1]], wv[tri[:, 2]])
        Wc = np.einsum("nk,nkb->nb", bc, w[first][tri])
        Dc = np.einsum("nk,nksd->nsd", bc, D[first][tri])
        parts.append(Part("chokerpipe%d" % k, STEM + "Gold", pv, pt, puv, "patch:gold", "gold", Wc[src], Dc[src]))
    # the holly and the bell at the front, below the ribbon's middle: rigid on the ribbon's front
    fdir = ef                                                # the ribbon's outward direction in front
    fc = c + n * (-0.25 * HALF) + fdir * (a[0] + b[0] * (-0.25 * HALF) + THICK * 0.5)
    loc, _, f3, _ = mk_blend.nearest(tree, fc[None])
    tri = wt[f3]
    bc = mk_blend.barycentric(loc, wv[tri[:, 0]], wv[tri[:, 1]], wv[tri[:, 2]])
    w0 = np.einsum("nk,nkb->nb", bc, w[first][tri])[0]
    D0 = np.einsum("nk,nksd->nsd", bc, D[first][tri])[0]
    fn = mk_geom.normalize(np.array([0.0, fdir[1], 0.25 * fdir[2]]))     # out, nearly level
    up = np.array([0, 0, 1.0])
    for name, hv, ht, huv, mat in S.holly(fc + fn * 0.14, fn, up, size=0.62, leaves=((-1, 20.0), (1, 20.0))):
        parts.append(S.rigid("choker" + name, STEM + "Gold", hv, ht, huv, "patch:" + mat, mat, w0, D0))
    bc_ = fc + fn * 0.42 - up * 0.95
    jv, jt, juv = S.ribbon(np.linspace(fc + fn * 0.25 - up * 0.2, bc_ + up * 0.55, 6),
                           np.repeat(fn[None], 6, 0), 0.06, 0.06, 6)
    parts.append(S.rigid("chokerbellstem", STEM + "Gold", jv, jt, juv, "patch:gold", "gold", w0, D0))
    for name, bv, bt, buv, mat in S.bell(bc_, fn, up, radius=0.4):
        parts.append(S.rigid("choker" + name, STEM + "Gold", bv, bt, buv,
                             "patch:bellinside" if mat == "bellinside" else "patch:gold", mat, w0, D0))
    for p in parts:
        p.bones = list(proxy.bones)
        p.sliders = list(proxy.slider_names)
        if p.mat in ("gold", "bellinside", "holly", "berry"):
            p.shape = STEM + "Gold"
        elif p.name.endswith("_in"):
            p.shape = STEM + "Lining"
        else:
            p.shape = STEM
    log("choker: %d parts, %d ribbon verts" % (len(parts), len(v)))
    return {"parts": parts}
