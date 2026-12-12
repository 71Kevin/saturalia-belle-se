"""Saturalia Belle Bodice (body slot 32): a strapless sweetheart bustier in crimson velvet.

Longline to a pointed front a little below the bust, a white faux-fur roll along the sweetheart neckline, gold piping
along the lower edge, a laced opening down the front (gold eyelets and a gold cord crossing over a sliver of skin)
under an emerald satin bow with a jingle bell. The UBE body is part of the item (slot 32), trimmed under the velvet.

The velvet spans the cleavage as a real bustier does: it is shaped on a copy of the body proxy whose cleavage valley
is filled (bodice_proxy), whose slider data there are the mean of the two breasts' motion."""
import numpy as np

import mk_blend
import mk_export
import mk_fit
import mk_geom
import mk_preset
import piece_wrap as W
import sb_shapes as S
from ev_shapes import facing_out, limb_grid
from mk_parts import Part, bind, solid_parts

STEM = "Bodice"
OFF = 0.2           # the velvet's outer face off the (filled) proxy
THICK = 0.1         # the lining is THICK under it
AXIS_Y = 1.6        # the fixed torso axis (x = 0, y = AXIS_Y) the edge curves are measured round
# the neckline (theta round the fixed axis: 0 front, +-pi/2 the sides, pi the back; symmetric): a V between the cups,
# the sweetheart arcs well over the nipples (UBE zeroed: theta 0.88, z 96.5; the NippleLength slider's centre), level
# under the arms and across the back
TOP = [(0.0, 94.4), (0.14, 96.4), (0.32, 98.5), (0.55, 99.5), (0.8, 99.7), (1.02, 99.3), (1.25, 98.3), (1.5, 97.1),
       (1.8, 95.9), (2.3, 94.9), (np.pi, 94.6)]
# the lower edge: a point at the front (split by the lacing), level round the back
BOTTOM = [(0.0, 84.0), (0.2, 84.9), (0.5, 85.7), (0.9, 86.0), (1.57, 86.1), (2.4, 85.9), (np.pi, 85.8)]
SLIT_TOP = 91.4     # the laced opening runs from the hem up to here
SLIT_W = (0.42, 0.62)   # its half-width at the top and at the hem
FUR_R = (0.55, 0.72)    # the fur roll: radius off the body, radius across
PIPE_R = 0.085          # gold piping along the hem and the opening
EYELETS = 5


def bodice_proxy(proxy):
    """The proxy with the cleavage valley filled (only moved outward) and its slider data there smoothed: the velvet
    bridges the breasts and follows their mean motion."""
    v = proxy.v
    k = (np.clip((3.6 - np.abs(v[:, 0])) / 1.6, 0, 1) * np.clip((v[:, 2] - 88.0) / 1.2, 0, 1) *
         np.clip((101.0 - v[:, 2]) / 1.5, 0, 1) * (v[:, 1] > 1.5))
    pv = mk_fit.fill_concave(v, proxy.t, k, iters=260, lam=0.5)
    pairs = mk_geom.sub_pairs(mk_geom.neighbor_pairs(proxy.t, len(v)), k > 0)
    rows = pairs[3]
    D = proxy.D.reshape(len(v), -1).astype(np.float64)
    for _ in range(80):
        D[rows] += 0.5 * k[rows, None] * mk_geom.laplacian(D, pairs)[rows]
    bp = object.__new__(type(proxy))
    bp.__dict__.update(proxy.__dict__)
    bp.v = pv
    bp.D = D.reshape(proxy.D.shape).astype(np.float32)
    bp.n = mk_geom.vertex_normals(pv, proxy.t)
    bp.tree = mk_blend.bvh(pv, proxy.t)
    return bp


def edges():
    top = mk_fit.sym_curve(TOP)
    bot = mk_fit.sym_curve(BOTTOM)
    return top, bot


def theta_of(p):
    """Angle round the fixed torso axis: 0 at the front, +pi/2 toward -x (the left side), pi at the back."""
    return np.arctan2(-p[:, 0], p[:, 1] - AXIS_Y)




def surface(bp):
    """The velvet's outer surface: rings round the torso axis between the hem and the neckline, cut by the edge
    curves and the laced opening; the texture seam runs down the back centre. Returns v, t, attrs (z, th) and the
    vertex normals of the closed surface (the seam's two sides share them)."""
    top, bot = edges()
    a = np.array([0.0, AXIS_Y, 82.0])
    b = np.array([0.0, AXIS_Y, 101.5])
    p, n, t, s, th, fr, rows, cols = limb_grid(bp, a, b, 0.0, 19.5, step=0.12, cols=240, reach=18.0, radius=11.0)
    p = p + n * OFF
    # stretched velvet: smoothed well (the ray grid left ripples across the bust), kept off the body
    p = mk_fit.drape(p, t, bp, OFF, iters=48, lam=0.45)
    # roll the columns so the ring opens at the back (column cols/2 = theta pi becomes the first)
    c0 = cols // 2
    idx = (np.arange(rows)[:, None] * cols + (np.arange(cols)[None, :] + c0) % cols).ravel()
    p = p[idx]
    t = mk_geom.grid_tris(rows, cols, wrap=True)[:, ::-1].copy()
    g = p.reshape(rows, cols, 3)
    ring = np.linalg.norm(np.diff(np.concatenate([g, g[:, :1]], 1), axis=1), axis=2)
    S_ = np.concatenate([np.zeros((rows, 1)), np.cumsum(ring, 1)[:, :-1]], 1).ravel()
    seam = np.zeros(len(p))
    seam[np.arange(rows) * cols] = 1.0
    attrs = {"S": S_, "z": p[:, 2].copy(), "seam": seam}
    p, t, attrs = mk_geom.open_ring_seam(p, t, np.arange(rows) * cols, attrs, "S", np.cumsum(ring, 1)[:, -1])
    thw = theta_of(p)
    z = attrs["z"]
    f = np.minimum(top(thw) - z, z - bot(thw))
    # the laced opening: distance from the front centre (|x| on the front) against its half-width, below SLIT_TOP
    # with a rounded top
    front = np.abs(thw) < np.pi / 2
    k = np.clip((SLIT_TOP - z) / (SLIT_TOP - 84.0), 0, 1)
    half = SLIT_W[0] + (SLIT_W[1] - SLIT_W[0]) * k
    above = np.clip(z - (SLIT_TOP - half), 0, None)
    slit = np.where(front, np.sqrt(p[:, 0] ** 2 + above ** 2) - half, 9.0)
    f = np.minimum(f, slit)
    attrs["thw"] = thw
    v, tt, attrs = mk_geom.iso_cut(p, t, f, attrs)
    # keep the main piece (crumbs at the cusps go)
    e = mk_geom.unique_edges(tt)
    lab = mk_geom.components(len(v), e[:, 0], e[:, 1])
    big = np.bincount(lab[tt[:, 0]]).argmax()
    v, tt, attrs, _ = _compact(v, tt[lab[tt[:, 0]] == big], attrs)
    v = S.smooth_boundary_welded(v, tt, iters=8, lam=0.4)
    v = mk_fit.push_out(v, bp, OFF, iters=2)
    tt = facing_out(v, tt, bp)
    # normals of the closed surface: the seam's duplicated vertices take the same normal
    wv, wt, first, inv = mk_fit.welded(v, tt)
    nrm = mk_geom.vertex_normals(wv, wt)[inv]
    return v, tt, attrs, nrm


def _compact(v, t, attrs):
    used = np.unique(t)
    remap = -np.ones(len(v), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return v[used], remap[t], {k: a[used] for k, a in attrs.items()}, used


def boundary_paths(v, t):
    """The surface's boundary split into the neckline (the loop's points above the bust's lower edge) and the rest
    (hem and opening), as ordered polylines."""
    loops = sorted(mk_geom.boundary_loops(t), key=len, reverse=True)
    return [np.asarray(lp) for lp in loops]


def edge_attach(points, gv, gw, gD, tree):
    """Weights and slider data of the garment surface under each point (nearest point of the surface)."""
    loc, nrm, face, dist = mk_blend.nearest(tree[0], points)
    tri = tree[1][face]
    bc = mk_blend.barycentric(loc, gv[tri[:, 0]], gv[tri[:, 1]], gv[tri[:, 2]])
    w = np.einsum("nk,nkb->nb", bc, gw[tri])
    D = np.einsum("nk,nksd->nsd", bc, gD[tri])
    return w / np.maximum(w.sum(1, keepdims=True), 1e-9), D


def edge_runs(v, t, seam):
    """The neckline and the hem (with the laced opening) as closed polylines: the boundary loop without the texture
    seam's vertices splits into two runs, each closing across the back where its ends meet at the seam."""
    lp = np.asarray(max(mk_geom.boundary_loops(t), key=len))
    free = ~seam[lp]
    start = int(np.argmin(free))           # a seam vertex
    order = np.roll(lp, -start)
    fr = np.roll(free, -start)
    runs, cur = [], []
    for i, f in zip(order, fr):
        if f:
            cur.append(i)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    runs = [np.array(r) for r in runs if len(r) > 8]
    runs.sort(key=lambda r: -v[r, 2].mean())
    return v[runs[0]], v[runs[1]]


def smooth_closed(path, iters):
    for _ in range(iters):
        path = 0.5 * path + 0.25 * (np.roll(path, 1, 0) + np.roll(path, -1, 0))
    return path


def fur_neckline(top_path, v, w, D, bp, tree):
    """The fur roll along the neckline (closed round the torso), sitting on the cut edge so it covers it."""
    path = mk_geom.resample_polyline(top_path, max(16, int(S.arc_length(top_path, True)[-1] / 0.14)), closed=True)
    path = smooth_closed(path, 10)
    loc, nrm, _, _ = mk_blend.nearest(bp.tree, path)
    nrm = nrm * np.sign(((path - loc) * nrm).sum(1, keepdims=True) + 1e-9)
    nrm = mk_geom.normalize(smooth_closed(nrm, 6))
    centre = loc + nrm * (FUR_R[0] + 0.06)
    centre[:, 2] += 0.1
    parts = []
    wv, Dv = edge_attach(centre, v, w, D, tree)
    for p, src in S.fur_trim("fur_neck", STEM + "Fur", centre, nrm, FUR_R[0], FUR_R[1], closed=True,
                             island="fur_bodice"):
        p.w, p.D = wv[src], Dv[src]
        parts.append(p)
    return parts, centre, nrm


def piping(bottom_path, v, w, D, tree, bp):
    """Gold piping along the hem and round the laced opening (one closed loop)."""
    L = S.arc_length(bottom_path, True)[-1]
    path = mk_geom.resample_polyline(bottom_path, max(8, int(L / 0.12)), closed=True)
    path = smooth_closed(path, 3)
    loc, nrm, _, _ = mk_blend.nearest(bp.tree, path)
    nrm = nrm * np.sign(((path - loc) * nrm).sum(1, keepdims=True) + 1e-9)
    centre = loc + nrm * (OFF - THICK * 0.5)
    pv, pt, puv, src = S.roll(centre, nrm, PIPE_R + THICK * 0.5, PIPE_R, 8, closed=True)
    wv, Dv = edge_attach(centre, v, w, D, tree)
    return [Part("piping", STEM + "Gold", pv, pt, puv, "patch:gold", "gold", wv[src], Dv[src])]


def opening_points(v, t):
    """The two sides of the laced opening: boundary points near the front centre below SLIT_TOP, per side, sorted by
    height."""
    sides = {}
    for lp in boundary_paths(v, t):
        P = v[lp]
        sel = (np.abs(P[:, 0]) < 2.2) & (P[:, 2] < SLIT_TOP + 0.2) & (P[:, 2] > 84.3) & (P[:, 1] > 2.0)
        for s in (-1, 1):
            q = P[sel & (np.sign(P[:, 0]) == s)]
            if len(q):
                sides[s] = q[np.argsort(q[:, 2])]
    return sides


def lacing(v, t, w, D, tree, bp, proxy):
    sides = opening_points(v, t)
    if len(sides) < 2:
        return []
    parts = []
    zs = np.linspace(84.9, SLIT_TOP - 0.45, EYELETS)
    holes = {}
    for s, q in sides.items():
        pts = []
        for z in zs:
            i = int(np.argmin(np.abs(q[:, 2] - z)))
            # the eyelet a little in from the edge (onto the velvet)
            pts.append(q[i] + np.array([s * 0.28, 0.0, 0.0]))
        holes[s] = np.array(pts)
    for s, pts in holes.items():
        loc, nrm, _, _ = mk_blend.nearest(bp.tree, pts)
        for k, (pnt, nn) in enumerate(zip(loc, nrm)):
            c = pnt + nn * (OFF + 0.02)
            ev, et, euv = W.torus(c, nn, np.array([0, 0, 1.0]), 0.15, 0.045, 16, 6)
            wv, Dv = edge_attach(c[None], v, w, D, tree)
            parts.append(S.rigid("eyelet%d%s" % (k, "L" if s < 0 else "R"), STEM + "Gold", ev, et, euv,
                                 "patch:gold", "gold", wv[0], Dv[0]))
            holes[s][k] = c
    # the cord: from each eyelet across to the next one up on the other side, lying just over the skin
    segs = []
    for k in range(EYELETS - 1):
        segs.append((holes[-1][k], holes[1][k + 1]))
        segs.append((holes[1][k], holes[-1][k + 1]))
    for k, (a, b) in enumerate(segs):
        path = np.linspace(a, b, 10)
        loc, nrm, _, _ = mk_blend.nearest(proxy.tree, path)
        nrm = nrm * np.sign(((path - loc) * nrm).sum(1, keepdims=True) + 1e-9)
        lift = np.maximum(((path - loc) * nrm).sum(1), 0.16 + 0.08 * (k % 2))
        path = loc + nrm * lift[:, None]
        cv, ct, cuv = S.ribbon(path, nrm, 0.11, 0.07, 6)
        wv, Dv = bind(cv, ct, proxy)
        parts.append(Part("cord%d" % k, STEM + "Gold", cv, ct, cuv, "patch:gold", "gold", wv, Dv))
    return parts


def bow_and_bell(fur_centre, fur_nrm, v, w, D, tree):
    """The emerald satin bow on the fur at the neckline's V (where the cups meet) and the jingle bell under it."""
    front = fur_centre[:, 1] > 0
    i = int(np.argmin(np.where(front, np.abs(fur_centre[:, 0]) + 0.02 * fur_centre[:, 2], 1e9)))
    n0 = mk_geom.normalize(fur_nrm[i] * np.array([0.0, 1.0, 0.3]))
    c = fur_centre[i] + n0 * (FUR_R[0] + 0.12) + np.array([0, 0, 0.35])
    wv, Dv = edge_attach(c[None], v, w, D, tree)
    parts = []
    for name, bv, bt, buv in S.bow(c, n0, np.array([0, 0, 1.0]), width=3.1, ribbon_w=0.66, tails=2.3):
        parts.append(S.rigid("bow_" + name, STEM + "Satin", bv, bt, buv, "satin_bodice", "satin", wv[0], Dv[0]))
    bc = c + n0 * 0.3 - np.array([0, 0, 1.0]) * 1.0
    for name, bv, bt, buv, mat in S.bell(bc, n0, np.array([0, 0, 1.0]), radius=0.46):
        isl = "patch:bellinside" if mat == "bellinside" else "patch:gold"
        parts.append(S.rigid("bow_" + name, STEM + "Gold", bv, bt, buv, isl, mat, wv[0], Dv[0]))
    return parts


def build(body, proxy=None, log=print, conform=True, corpus=None):
    import time
    t0 = time.time()
    proxy = proxy or W.make_proxy(body)
    bp = bodice_proxy(proxy)
    v, t, attrs, nrm = surface(bp)
    top_path, bottom_path = edge_runs(v, t, attrs["seam"] > 0.99)
    log("bodice surface: %d verts, %d tris %.1fs" % (len(v), len(t), time.time() - t0))
    w, D = bind(v, t, bp, smooth_iters=3, edge_body=body)
    D = mk_fit.garment_conform(v, mk_fit.normal_turn_diffs(v, D, bp), bp)
    # velvet stretched over the bust: away from the edges the slider data is smoothed at the scale of a nipple
    k = np.clip((mk_geom.edge_distance(v, t) - 0.8) / 1.2, 0, 1)[:, None, None]
    Ds = mk_geom.smooth(D.reshape(len(v), -1), mk_geom.neighbor_pairs(t, len(v)), 30, 0.5).reshape(D.shape)
    D = (D * (1 - k) + Ds * k).astype(np.float32)
    uv = mk_blend.unwrap(v, t)
    parts = solid_parts("bodice", STEM, v, t, uv, w, D, THICK, ("bodice", "patch:lining", "patch:edge"),
                        ("velvet", "lining", "edge"), rim_segments=2, normals=nrm)
    tree = (mk_blend.bvh(v, t), t)
    fur, fc, fn = fur_neckline(top_path, v, w, D, bp, tree)
    parts += fur
    parts += piping(bottom_path, v, w, D, tree, bp)
    parts += lacing(v, t, w, D, tree, bp, proxy)
    parts += bow_and_bell(fc, fn, v, w, D, tree)
    log("bodice trims %.1fs" % (time.time() - t0))
    for p in parts:
        p.bones = list(proxy.bones)
        p.sliders = list(proxy.slider_names)
    outer = [p for p in parts if p.mat == "velvet" and p.name == "bodice"]
    covered = W.covered_mask(body.v, body.n, outer)
    keep_tris = W.trim_body(body, covered)
    tri = body.inv[body.orig_t["BaseShape"]]
    kept = np.zeros(len(body.v), dtype=bool)
    kept[np.unique(tri[keep_tris])] = True
    under = np.nonzero(kept & covered)[0]
    log("trim: %d of %d skin triangles kept %.1fs" % (keep_tris.sum(), len(keep_tris), time.time() - t0))
    D_conf = body.D
    if conform:
        uv_names = {a["name"] for a in body.uv_attrs}
        D_conf, rows = mk_fit.conform_diffs(body, body.D, under, outer, uv_names)
        vs = np.concatenate([p.v for p in outer])
        ts = np.concatenate([p.t + o for p, o in zip(outer, np.cumsum([0] + [len(p.v) for p in outer[:-1]]))])
        _, _, _, dist = mk_blend.nearest(mk_blend.bvh(vs, ts), body.v)
        near = np.nonzero(kept & (dist < 1.2))[0]
        import mk_conform
        cov = mk_conform.covered(mk_conform.Skin(body.v, tri[keep_tris], body.D, body.slider_names), vs, ts)
        near = np.union1d(near, cov[kept[cov]])
        samples = [vals for _, vals in (corpus if corpus is not None else mk_preset.corpus(body.slider_attrs))]
        D_conf, hist = mk_conform.conform_skin(body, D_conf, tri[keep_tris], near, outer, samples,
                                               skip=mk_export.NO_GARMENT, rounds=24, log=log, label="bodice skin")
        hist = [h[1] / max(h[0], 1) for h in hist]
        under = np.union1d(under, near)
        log("conform %d skin verts over %d samples, pokes per sample %s %.1fs"
            % (len(under), len(samples), " ".join("%.1f" % h for h in hist), time.time() - t0))
    W.follow_skin(parts, body, tri[keep_tris], mats=("velvet", "lining", "edge"))
    for p in parts:
        if p.mat in ("gold", "bellinside"):
            p.shape = STEM + "Gold"
        elif p.mat == "satin":
            p.shape = STEM + "Satin"
        elif p.mat == "fur":
            p.shape = STEM + "Fur"
        elif p.mat == "furshell":
            p.shape = STEM + "FurShell"
        elif p.name.endswith("_in"):
            p.shape = STEM + "Lining"
        else:
            p.shape = STEM
    return {"parts": parts, "proxy": proxy, "keep_tris": keep_tris, "D_conf": D_conf, "under": under}
