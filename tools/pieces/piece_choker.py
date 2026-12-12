"""Saturalia Belle Choker (slot 45): a crimson-velvet ribbon round the middle of the neck, a little lower in front,
edged with fine gold piping, with a gold jingle bell hanging under a holly sprig at the front."""
import numpy as np

import mk_blend
import mk_fit
import mk_geom
import sb_shapes as S
from ev_shapes import band
from mk_parts import Part

STEM = "Choker"
OFF = 0.12
THICK = 0.09
HALF = 0.55             # half the ribbon's width
CENTER = (110.1, 112.9)  # its middle line's height in front and behind: in front UBE's head mesh comes down to
#                          z 110.65 (the body's neck only reaches higher at the sides and the back), so the ribbon
#                          sits at the base of the neck there, on the body
PIPE_R = 0.06


def build(body, proxy, log=print):
    # the neck's axis: from the base of the neck to the body's top edge (the head is another mesh, from z 114.5)
    sl = proxy.v[(proxy.v[:, 2] > 108.5) & (proxy.v[:, 2] < 114.6) & (np.abs(proxy.v[:, 0]) < 4.5)]
    lo = sl[sl[:, 2] < 109.5]
    hi = sl[sl[:, 2] > 113.0]
    a = np.array([0.0, 0.5 * (lo[:, 1].min() + lo[:, 1].max()), 108.5])
    b = np.array([0.0, 0.5 * (hi[:, 1].min() + hi[:, 1].max()), 114.4])
    ax = mk_geom.normalize(b - a)

    def edge(s, th):
        # th 0 = the front; the ribbon's middle a little lower in front
        # round the neck at the sides and back, dipping to a V at the front (where the bell hangs)
        front = (0.5 * (1 + np.cos(th))) ** 3
        zc = CENTER[1] + (CENTER[0] - CENTER[1]) * front
        sc = (zc - a[2]) / ax[2]
        return HALF - np.abs(s - sc)
    parts, (v, t, w, D, attrs, fr) = band(proxy, "choker", STEM, a, b, 0.4, 5.4, OFF, THICK, "choker", "velvet",
                                          cols=120, step=0.08, iters=16, edge_fn=edge, body=body, radius=5.0)
    # gold piping along both edges
    wv_, wt_, first_, inv_ = mk_fit.welded(v, t)
    tree = (mk_blend.bvh(v, t), t)
    for k, lp in enumerate(sorted(mk_geom.boundary_loops(wt_), key=lambda l: wv_[l, 2].mean())[-2:]):
        P = wv_[lp]
        P = mk_geom.resample_polyline(P, max(60, int(S.arc_length(P, True)[-1] / 0.1)), closed=True)
        for _ in range(4):
            P = 0.5 * P + 0.25 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
        loc, nn, face, _ = mk_blend.nearest(proxy.tree, P)
        nn = nn * np.sign(((P - loc) * nn).sum(1, keepdims=True) + 1e-9)
        path = P - nn * THICK * 0.5
        pv, pt, puv, src = S.roll(path, nn, PIPE_R + THICK * 0.5, PIPE_R, 8, closed=True)
        loc2, _, f2, _ = mk_blend.nearest(tree[0], path)
        tri = t[f2]
        bc = mk_blend.barycentric(loc2, v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]])
        Wc = np.einsum("nk,nkb->nb", bc, w[tri])
        Dc = np.einsum("nk,nksd->nsd", bc, D[tri])
        parts.append(Part("chokerpipe%d" % k, STEM + "Gold", pv, pt, puv, "patch:gold", "gold", Wc[src], Dc[src]))
    # the bell and the holly at the front
    o = np.array([0.0, 20.0, CENTER[0]])
    loc, nrm, _, dist = mk_blend.raycast(tree[0], o[None], np.array([[0, -1.0, 0]]), 40.0)
    fc = loc[0]
    fn = mk_geom.normalize(nrm[0] * np.sign(nrm[0][1] + 1e-9))
    loc3, _, f3, _ = mk_blend.nearest(tree[0], fc[None])
    tri = t[f3]
    bc = mk_blend.barycentric(loc3, v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]])
    w0 = np.einsum("nk,nkb->nb", bc, w[tri])[0]
    D0 = np.einsum("nk,nksd->nsd", bc, D[tri])[0]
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
    log("choker: %d parts" % len(parts))
    return {"parts": parts}
