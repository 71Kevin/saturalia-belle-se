"""Saturalia Belle Stockings (slot 37): thigh-high crimson velvet stocking boots on slim gold stiletto heels, a white
faux-fur cuff at mid-thigh and two white pompoms hanging from it on emerald cords.

The stocking is the skin's own surface moved out a little: the body's legs from mid-thigh to the ankle and UBE's feet
in the high-heel pose (the feet slider set's "HiHeelz_CBBE" at full, baked in), welded at the ankle seam. The feet are
not part of the item (the velvet covers them). A thin sole under the forefoot and a gold stiletto under the heel
reach the ground plane; RaceMenu lifts the character by the heel's height (SDTA, as the Sun Dancer's sandals)."""
import os
import pickle

import numpy as np

import mk_blend
import mk_fit
import mk_geom
import piece_wrap as W
import sb_shapes as S
from mk_parts import Part, solid_parts

STEM = "Stockings"
OFF = 0.13              # the velvet off the skin
THICK = 0.07
SEAM = (10.6, 11.4)     # UBE: feet mesh below, body mesh above
HH_SLIDER = "HiHeelz_CBBE"
HH_AMOUNT = 0.75        # of the slider: at full it is a 12 cm platform-less stiletto (8.6 units); 0.75 ~ 9 cm
TOP = (51.6, 50.4)      # the cuff's height on the outer and on the inner side of the thigh
FUR_R = (0.58, 0.68)
SOLE_T = 0.16
HEEL_R = (0.5, 0.11)    # the stiletto: radius at the top, at the tip
POM_R = 0.72


class Union:
    """Weights and slider data in the union of the body's and the feet's bones and sliders (piece_sandals.Union,
    without the feet's high-heels slider)."""

    def __init__(self, proxy, feet):
        self.bones = list(proxy.bones) + [b for b in feet.bones if b not in proxy.bones]
        fs = [s for s in feet.slider_names if s not in proxy.slider_names and not s.startswith("HiHeelz")]
        self.sliders = list(proxy.slider_names) + fs
        self.pb = [self.bones.index(b) for b in proxy.bones]
        self.fb = [self.bones.index(b) for b in feet.bones]
        self.ps = [self.sliders.index(s) for s in proxy.slider_names]
        self.fs_src = [k for k, s in enumerate(feet.slider_names) if s in self.sliders]
        self.fs = [self.sliders.index(feet.slider_names[k]) for k in self.fs_src]


def load_feet(work):
    fref = pickle.load(open(os.path.join(work, os.environ.get("MK_REF", "ref"), "feet.pkl"), "rb"))
    feet = mk_fit.Body(fref, shape_names=("Feet",))
    k = feet.slider_names.index(HH_SLIDER)
    hv = feet.v + HH_AMOUNT * feet.D[:, k].astype(np.float64)
    return feet, hv


def leg_submesh(proxy, side):
    """The proxy's triangles of one leg from 2 units above the cuff down to the ankle seam."""
    v, t = proxy.v, proxy.t
    legb = proxy.mask_bones(("Thigh", "Calf", "Foot", "Toe"))
    tv = v[t]
    keep = (tv[:, :, 2].max(1) < TOP[0] + 2.0) & (tv[:, :, 2].min(1) > SEAM[0] - 0.6) & \
           (np.sign(tv[:, :, 0]).sum(1) == 3 * side) & (legb[t].min(1) > 0.3)
    sv, st, _, used = mk_geom.compact(v, t[keep])
    e = mk_geom.unique_edges(st)
    lab = mk_geom.components(len(sv), e[:, 0], e[:, 1])
    big = np.bincount(lab[st[:, 0]]).argmax()
    sel = lab[st[:, 0]] == big
    sv, st, _, used2 = mk_geom.compact(sv, st[sel])
    return sv, st, used[used2]


def foot_submesh(feet, hv, side):
    t = feet.t
    keep = np.sign(hv[t][:, :, 0]).sum(1) == 3 * side
    sv, st, _, used = mk_geom.compact(hv, t[keep])
    return sv, st, used


def surface(proxy, feet, hv, side):
    """One stocking's skin surface (leg + high-heeled foot, welded at the seam), with the source of every vertex
    (0 = body proxy, 1 = feet) and its index there."""
    lv, lt, lidx = leg_submesh(proxy, side)
    fv, ft, fidx = foot_submesh(feet, hv, side)
    v = np.vstack([lv, fv])
    t = np.vstack([lt, ft + len(lv)])
    src = np.concatenate([np.zeros(len(lv), np.int64), np.ones(len(fv), np.int64)])
    sidx = np.concatenate([lidx, fidx])
    wv, wt, first, inv = mk_fit.welded(v, t, tol=2e-3)
    src, sidx = src[first], sidx[first]
    # the toenails are separate little meshes: only the largest piece stays
    e = mk_geom.unique_edges(wt)
    lab = mk_geom.components(len(wv), e[:, 0], e[:, 1])
    big = np.bincount(lab[wt[:, 0]]).argmax()
    wv, wt, _, used = mk_geom.compact(wv, wt[lab[wt[:, 0]] == big])
    src, sidx = src[used], sidx[used]
    # and the holes under them in the toes are closed (a fan from each hole's centre, taking its rim's first
    # vertex as its source); the top edge stays open
    extra_v, extra_src, extra_idx, fans = [], [], [], []
    for lp in mk_geom.boundary_loops(wt):
        lp = np.asarray(lp)
        if wv[lp, 2].mean() > 30.0:
            continue
        c = len(wv) + len(extra_v)
        extra_v.append(wv[lp].mean(0))
        extra_src.append(src[lp[0]])
        extra_idx.append(sidx[lp[0]])
        f = np.stack([lp, np.roll(lp, -1), np.full(len(lp), c)], 1)
        fans.append(f)
    if extra_v:
        wv = np.vstack([wv, np.array(extra_v)])
        nf = np.vstack(fans)
        # winding like the neighbouring skin
        fn = mk_geom.face_normals(wv, nf)
        out = wv[nf].mean(1) - wv[nf[:, 2]]
        wt = np.vstack([wt, nf])
        src = np.concatenate([src, extra_src])
        sidx = np.concatenate([sidx, extra_idx])
        del fn, out
    wt = _consistent(wv, wt)
    # outward: the signed volume round the surface's centre is positive (the open top is small)
    c = wv.mean(0)
    a, b, d = wv[wt[:, 0]] - c, wv[wt[:, 1]] - c, wv[wt[:, 2]] - c
    if (a * np.cross(b, d)).sum() < 0:
        wt = wt[:, ::-1].copy()
    loops = mk_geom.boundary_loops(wt)
    return wv, wt, src, sidx, loops


def _consistent(v, t):
    """Triangles wound like their neighbours (the hole fans were added with an arbitrary winding): flood fill over
    shared edges, then the whole surface turned outward."""
    from collections import defaultdict, deque
    edge_tris = defaultdict(list)
    for i, tri in enumerate(t):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge_tris[(min(a, b), max(a, b))].append(i)
    t = t.copy()
    seen = np.zeros(len(t), bool)
    for s in range(len(t)):
        if seen[s]:
            continue
        seen[s] = True
        dq = deque([s])
        while dq:
            i = dq.popleft()
            tri = t[i]
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                for j in edge_tris[(min(a, b), max(a, b))]:
                    if seen[j]:
                        continue
                    o = t[j]
                    # a consistent neighbour has the shared edge the other way round
                    same = any((o[k] == a and o[(k + 1) % 3] == b) for k in range(3))
                    if same:
                        t[j] = o[::-1]
                    seen[j] = True
                    dq.append(j)
    return t


AXIS_STEP = 0.25        # rings along the stocking's axis
AXIS_COLS = 56          # points round each ring


def axis_points(sv):
    """The stocking's axis through the skin: slab centroids down the leg (cuff to ankle), then slice centroids
    along the high-heeled foot (heel to toes), as a smooth polyline resampled every AXIS_STEP."""
    pts = []
    for z in (TOP[0] + 1.0, 46.0, 40.0, 34.0, 28.0, 22.0, 16.0, 12.5):
        m = np.abs(sv[:, 2] - z) < 0.6
        if m.sum() > 6:
            pts.append(sv[m].mean(0))
    foot = sv[sv[:, 2] < 10.0]
    y0, y1 = foot[:, 1].min(), foot[:, 1].max()
    L = y1 - y0
    for f in (0.32, 0.55, 0.74, 0.9):
        m = np.abs(foot[:, 1] - (y0 + f * L)) < 0.45
        if m.sum() > 4:
            c = foot[m].mean(0)
            pts.append(c)
    pts = np.array(pts)
    path = mk_geom.catmull_rom(pts, 10)
    total = S.arc_length(path)[-1]
    path = mk_geom.resample_polyline(path, int(total / AXIS_STEP) + 1)
    # a wide bend at the ankle: the rings on the inside of a tight bend crossed each other (a crease across the
    # front of the ankle)
    for _ in range(140):
        path[1:-1] = 0.5 * path[1:-1] + 0.25 * (path[:-2] + path[2:])
    path = mk_geom.resample_polyline(path, int(S.arc_length(path)[-1] / AXIS_STEP) + 1)
    # past the last centroid toward the tip of the toes (the cap closes the stocking there)
    tip_dir = mk_geom.normalize(path[-1] - path[-4])
    tip = foot[np.argmax(foot @ tip_dir)]
    reach = float((tip - path[-1]) @ tip_dir)
    ext = [path[-1] + tip_dir * d for d in np.arange(AXIS_STEP, max(reach - 0.05, AXIS_STEP), AXIS_STEP)]
    if ext:
        path = np.vstack([path, np.array(ext)])
    return path


def axis_grid(sv, side):
    """Rings round the axis: each skin vertex belongs to its nearest axis point; every ring takes the convex hull of
    its own and its neighbours' vertices (in the ring's plane) and lies OFF beyond it, so the cloth spans the hollows
    (back of the knee, between the toes) as stretched velvet does. The angles start at the back of the leg (pi from
    the front, under the foot on the foot) and the last rings round off the toe."""
    from sb_shapes import hull_radius
    path = axis_points(sv)
    tang, nrm, bnr = mk_geom.frames_along(path, up=(0, 1.0, 0))
    if np.dot(nrm[0], [0, 1.0, 0]) < 0:
        nrm, bnr = -nrm, -bnr
    m = len(path)
    near = np.empty(len(sv), np.int64)
    for a in range(0, len(sv), 2048):
        d = ((sv[a:a + 2048, None, :] - path[None]) ** 2).sum(2)
        near[a:a + 2048] = np.argmin(d, 1)
    th = np.pi + 2 * np.pi * np.arange(AXIS_COLS) / AXIS_COLS
    R = np.full((m, AXIS_COLS), np.nan)
    for j in range(m):
        sel = np.abs(near - j) <= 1
        if sel.sum() < 8:
            continue
        rel = sv[sel] - path[j]
        a = rel @ nrm[j]
        b = rel @ bnr[j]
        R[j] = hull_radius(b, a, np.arctan2(np.sin(th), np.cos(th)))     # (sin th, cos th) on (b, a)
    good = np.isfinite(R).all(1) & (R.min(1) > 0.05)
    last = int(np.nonzero(good)[0].max())
    for j in range(m):
        if not good[j]:
            k = np.nonzero(good)[0][np.argmin(np.abs(np.nonzero(good)[0] - j))]
            R[j] = R[k]
    # smooth along the axis (a slice's hull jumps with the vertices that fall in it) without shrinking under it
    hull = R.copy()
    for _ in range(4):
        R[1:-1] = np.maximum(hull[1:-1], 0.25 * R[:-2] + 0.5 * R[1:-1] + 0.25 * R[2:])
        R = 0.25 * np.roll(R, 1, 1) + 0.5 * R + 0.25 * np.roll(R, -1, 1)
    R = np.maximum(R, hull)
    # the toe: the rings past the last full slice close like a rounded cap
    rows = last + 1 + 4
    path = path[:rows] if rows <= m else np.vstack([path, path[-1] + tang[-1] * AXIS_STEP *
                                                    np.arange(1, rows - m + 1)[:, None]])
    if rows > m:
        nrm = np.vstack([nrm, np.repeat(nrm[-1:], rows - m, 0)])
        bnr = np.vstack([bnr, np.repeat(bnr[-1:], rows - m, 0)])
        R = np.vstack([R, np.repeat(R[-1:], rows - m, 0)])
        tang = np.vstack([tang, np.repeat(tang[-1:], rows - m, 0)])
    R = R[:rows]
    for k, f in enumerate((0.92, 0.75, 0.5, 0.18)):
        R[last + 1 + k] = R[last] * f
        path[last + 1 + k] = path[last] + tang[last] * AXIS_STEP * 0.8 * (k + 1)
    R = R + OFF
    grid = (path[:, None, :] + R[:, :, None] * (np.cos(th)[None, :, None] * nrm[:rows, None, :] +
                                                np.sin(th)[None, :, None] * bnr[:rows, None, :]))
    tip = path[rows - 1] + tang[min(last, len(tang) - 1)] * AXIS_STEP * 0.5
    return grid, rows, AXIS_COLS, tip


def top_field(v, side):
    """>= 0 below the cuff line: higher on the outer side of the thigh than on the inner."""
    # angle round the thigh from the outer side: the outer side is x*side > the thigh's middle
    cx = np.median(v[v[:, 2] > TOP[1] - 1.0, 0]) if (v[:, 2] > TOP[1] - 1.0).any() else side * 8.0
    outer = np.clip((v[:, 0] - cx) * side / 4.0, -1, 1)
    z_top = 0.5 * (TOP[0] + TOP[1]) + 0.5 * (TOP[0] - TOP[1]) * outer
    return z_top - v[:, 2]


def build(body, proxy, log=print, work=None):
    work = work or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "cache")
    feet, hv = load_feet(work)
    un = Union(proxy, feet)
    skel = pickle.load(open(os.path.join(work, "ref", "skeleton.pkl"), "rb"))
    parts = []
    lowest = []
    hh_moved = np.abs(hv - feet.v).max()
    log("stockings: high-heel pose moves the feet up to %.2f" % hh_moved)
    for side in (-1, 1):
        sv, st, src, sidx, loops = surface(proxy, feet, hv, side)
        log("stockings %d: skin %d verts, %d tris, %d boundary loop(s) %s" % (side, len(sv), len(st), len(loops),
                                                                              [len(l) for l in loops]))
        # weights and slider data from where each vertex came from
        n = len(sv)
        Wt = np.zeros((n, len(un.bones)))
        Dt = np.zeros((n, len(un.sliders), 3), dtype=np.float32)
        b = src == 0
        Wt[np.ix_(b, un.pb)] = proxy.w[sidx[b]]
        Dt[np.ix_(b, un.ps)] = proxy.D[sidx[b]]
        f = src == 1
        Wt[np.ix_(f, un.fb)] = feet.w[sidx[f]]
        Dt[np.ix_(np.nonzero(f)[0], un.fs)] = feet.D[sidx[f]][:, un.fs_src]
        skin = mk_fit.layer_body(sv, st, np.zeros((n, 1, 3), np.float32))
        # the stocking: a grid round a bent axis (cuff -> ankle -> toe), each ring on its slice's convex hull,
        # the texture seam down the back of the leg and under the foot
        tag = "L" if side < 0 else "R"
        grid, rows, cols, tip = axis_grid(sv, side)
        p = np.vstack([grid.reshape(-1, 3), tip[None]])
        t = mk_geom.grid_tris(rows, cols, wrap=True)
        last = (rows - 1) * cols
        # the cap over the toe: traverses the last ring's edges the other way round from the grid's triangles
        cap = np.array([[last + c, last + (c + 1) % cols, rows * cols] for c in range(cols)])
        t = np.vstack([t, cap])
        # outward winding
        if (mk_geom.face_normals(p, t) * (p[t].mean(1) - mk_blend.nearest(skin.tree, p[t].mean(1))[0])).sum() < 0:
            t = t[:, ::-1].copy()
        pairs = mk_geom.neighbor_pairs(t, len(p))
        p = mk_geom.taubin(p, pairs, iters=8)
        # the toe's last rings and the cap smoothed harder (small wrinkles where the rings close)
        toe = np.zeros(len(p), bool)
        toe[(rows - 10) * cols:] = True
        p = mk_geom.taubin(p, pairs, iters=30, fixed=~toe)
        p = mk_fit.push_out(p, skin, OFF, iters=3)
        ng = rows * cols
        rr, cc = np.divmod(np.arange(ng), cols)
        g = p[:ng].reshape(rows, cols, 3)
        ring = np.linalg.norm(np.diff(np.concatenate([g, g[:, :1]], 1), axis=1), axis=2)
        S_ = np.concatenate([np.zeros((rows, 1)), np.cumsum(ring, 1)[:, :-1]], 1).ravel()
        Lrow = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(g.mean(1), axis=0), axis=1))])
        tipL = Lrow[-1] + float(np.linalg.norm(p[ng] - g[-1].mean(0)))
        attrs = {"S": np.append(S_, 0.5 * ring[-1].sum()), "L": np.append(Lrow[rr], tipL),
                 "seam": np.append((cc == 0).astype(float), 0.0)}
        p, t, attrs = mk_geom.open_ring_seam(p, t, np.arange(rows) * cols, attrs, "S", np.cumsum(ring, 1)[:, -1])
        nrm_c = None
        fcut = top_field(p, side)
        v2, t2, a2 = mk_geom.iso_cut(p, t, fcut, attrs)
        v2 = S.smooth_boundary_welded(v2, t2, iters=6, lam=0.4)
        v2 = mk_fit.push_out(v2, skin, OFF, iters=2)
        # weights and slider data: barycentric from the skin under every vertex
        loc, _, face, _ = mk_blend.nearest(skin.tree, v2)
        tri = st[face]
        bc = mk_blend.barycentric(loc, sv[tri[:, 0]], sv[tri[:, 1]], sv[tri[:, 2]])
        W2 = np.einsum("nk,nkb->nb", bc, Wt[tri])
        D2 = np.einsum("nk,nksd->nsd", bc, Dt[tri])
        W2 = mk_geom.smooth(W2, mk_geom.neighbor_pairs(t2, len(v2)), 2, 0.5)
        W2 /= np.maximum(W2.sum(1, keepdims=True), 1e-9)
        # normals of the closed surface for both sides of the texture seam
        wv_, wt_, first_, inv_ = mk_fit.welded(v2, t2)
        nrm2 = mk_geom.vertex_normals(wv_, wt_)[inv_]
        uv = np.stack([a2["S"], a2["L"]], 1)
        del nrm_c
        sp = solid_parts("stocking" + tag, STEM, v2, t2, uv, W2, D2, THICK, ("stocking", "patch:lining", "patch:edge"),
                         ("velvet", "lining", "edge"), rim_segments=2, normals=nrm2)
        for q in sp:
            q.bones = list(un.bones)
            q.sliders = list(un.sliders)
        parts += sp
        # fur cuff on the top edge
        wv2, wt2, first2, inv2 = mk_fit.welded(v2, t2)
        top_loop = max(mk_geom.boundary_loops(wt2), key=lambda l: wv2[l, 2].mean())
        P = wv2[top_loop]
        P = mk_geom.resample_polyline(P, max(40, int(S.arc_length(P, True)[-1] / 0.13)), closed=True)
        P = 0.5 * P + 0.25 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
        loc, nn, _, _ = mk_blend.nearest(skin.tree, P)
        nn = nn * np.sign(((P - loc) * nn).sum(1, keepdims=True) + 1e-9)
        centre = loc + nn * (FUR_R[0] + 0.05) + np.array([0, 0, 0.12])
        treev = (mk_blend.bvh(v2, t2), t2)
        loc2, _, face2, _ = mk_blend.nearest(treev[0], centre)
        tri2 = t2[face2]
        bc2 = mk_blend.barycentric(loc2, v2[tri2[:, 0]], v2[tri2[:, 1]], v2[tri2[:, 2]])
        Wc = np.einsum("nk,nkb->nb", bc2, W2[tri2])
        Dc = np.einsum("nk,nksd->nsd", bc2, D2[tri2])
        for q, srcp in S.fur_trim("fur_cuff" + tag, STEM + "Fur", centre, nn, FUR_R[0], FUR_R[1], closed=True,
                                  island="fur_stocking"):
            q.w, q.D = Wc[srcp], Dc[srcp]
            q.bones = list(un.bones)
            q.sliders = list(un.sliders)
            parts.append(q)
        # two pompoms on emerald cords hanging from the outer side of the cuff
        outer_i = int(np.argmax(centre[:, 0] * side))
        oc, on = centre[outer_i], nn[outer_i]
        w0, D0 = Wc[outer_i], Dc[outer_i]
        for k, (dx, drop) in enumerate(((-0.45, 2.6), (0.5, 3.4))):
            down = np.array([0, 0, -1.0])
            across = mk_geom.normalize(np.cross(on, down))
            a0 = oc + on * (FUR_R[0] * 0.6) + across * dx * 0.4
            a1 = a0 + down * drop + across * dx * 0.5 + on * 0.25
            path = np.linspace(a0, a1, 12)
            path = mk_fit.push_out(path, skin, 0.4, iters=2)
            cv, ct, cuv = S.ribbon(path, np.repeat(on[None], len(path), 0), 0.2, 0.11, 6)
            parts.append(_rigid("pomcord%d%s" % (k, tag), STEM + "Satin", cv, ct, cuv, "satin_stocking", "satin",
                                w0, D0, un))
            for q in S.pompom("pompom%d%s" % (k, tag), STEM + "Fur", path[-1] + down * (POM_R * 0.8), POM_R,
                              island="fur_pompom"):
                q.w = np.repeat(w0[None], len(q.v), 0)
                q.D = np.repeat(D0[None], len(q.v), 0)
                q.bones, q.sliders = list(un.bones), list(un.sliders)
                q.shape = STEM + ("FurShell" if q.mat == "furshell" else "Fur")
                parts.append(q)
        # the sole under the forefoot and the gold stiletto under the heel
        footv = v2[v2[:, 2] < SEAM[1]]
        y0, y1 = footv[:, 1].min(), footv[:, 1].max()
        Lf = y1 - y0
        front = footv[footv[:, 1] > y0 + 0.55 * Lf]
        z_ball = front[:, 2].min()
        ground = z_ball - SOLE_T
        lowest.append(ground)
        sole = sole_parts(v2, t2, W2, D2, nrm2, y0, Lf, tag, un)
        parts += sole
        heel = footv[footv[:, 1] < y0 + 0.22 * Lf]
        hz = heel[:, 2].min()
        hc = heel[np.argmin(heel[:, 2])]
        hc = np.array([heel[:, 0].mean(), hc[1] + 0.8, hz])
        parts += heel_parts(hc, ground, W2, D2, v2, t2, tag, un)
    hh = round(max(0.0, -min(lowest)), 2)
    log("stockings: ground plane %.2f -> high-heels offset %.2f" % (min(lowest), hh))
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
        elif p.mat == "sole":
            p.shape = STEM + "Sole"
        else:
            p.shape = STEM
    return {"parts": parts, "bones": un.bones, "ref_body": feet,
            "extras": {STEM: [("SDTA", '[{"name":"NPC","pos":[0,0,%.2f]}]' % hh)]}, "hh": hh}


def _rigid(name, shape, v, t, uv, island, mat, w0, D0, un):
    p = Part(name, shape, v, t, uv, island, mat, np.repeat(np.asarray(w0)[None], len(v), 0),
             np.repeat(np.asarray(D0)[None], len(v), 0))
    p.bones, p.sliders = list(un.bones), list(un.sliders)
    return p


def sole_parts(v, t, Wv, Dv, nrm, y0, Lf, tag, un):
    """A thin sole under the forefoot: the stocking's downward-facing triangles in front of the arch, moved down by
    SOLE_T and closed round their edge (a slab)."""
    cen = v[t].mean(1)
    fn = mk_geom.face_normals(v, t)
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    sel = (cen[:, 2] < SEAM[0]) & (fn[:, 2] < -0.55) & (cen[:, 1] > y0 + 0.5 * Lf)
    if sel.sum() < 4:
        return []
    sv, st, _, used = mk_geom.compact(v, t[sel])
    e = mk_geom.unique_edges(st)
    lab = mk_geom.components(len(sv), e[:, 0], e[:, 1])
    big = np.bincount(lab[st[:, 0]]).argmax()
    st = st[lab[st[:, 0]] == big]
    sv, st, _, used2 = mk_geom.compact(sv, st)
    used = used[used2]
    sv = mk_geom.smooth_boundary(sv, st, iters=10, lam=0.5)
    zmin = sv[:, 2].min()
    base = sv.copy()
    base[:, 2] = np.minimum(base[:, 2], zmin + 0.25 * (base[:, 2] - zmin))     # flattened tread
    top = sv + np.array([0, 0, 0.02])
    bottom = base - np.array([0, 0, SOLE_T])
    nn = np.tile([0, 0, -1.0], (len(sv), 1))
    w = Wv[used]
    D = Dv[used]
    uv = sv[:, :2]
    vs = np.vstack([bottom, top])
    ts = [st[:, ::-1] * 0 + st, st[:, ::-1] + len(sv)]
    # bottom faces look down
    fb = mk_geom.face_normals(vs, st)
    if fb[:, 2].mean() > 0:
        ts[0] = st[:, ::-1]
        ts[1] = st + len(sv)
    rim = []
    for lp in mk_geom.boundary_loops(st):
        for i in range(len(lp)):
            a, b = lp[i], lp[(i + 1) % len(lp)]
            rim += [[a, b, b + len(sv)], [a, b + len(sv), a + len(sv)]]
    rim = np.array(rim)
    rc = vs[rim].mean(1)
    if ((rc - vs.mean(0)) * mk_geom.face_normals(vs, rim)).sum() < 0:
        rim = rim[:, ::-1]
    tt = np.vstack(ts + [rim])
    p = Part("sole" + tag, STEM + "Sole", vs, tt, np.vstack([uv, uv]), "patch:sole", "sole",
             np.vstack([w, w]), np.concatenate([D, D]))
    p.bones, p.sliders = list(un.bones), list(un.sliders)
    p.underside = float(bottom[:, 2].min())
    return [p]


def heel_parts(hc, ground, Wv, Dv, v, t, tag, un):
    """The gold stiletto: a tapered post from under the heel to the ground plane, its front a little concave, with
    a heel cap; it moves with the heel."""
    top_z = hc[2] - 0.02
    H = top_z - ground
    rows = 18
    seg = 14
    zz = np.linspace(top_z, ground + 0.12, rows)
    k = (top_z - zz) / max(H, 1e-6)
    r = HEEL_R[0] + (HEEL_R[1] - HEEL_R[0]) * k ** 0.7
    back = -0.18 * np.sin(np.pi * k) * 0.0
    ang = np.linspace(0, 2 * np.pi, seg + 1)
    ring = []
    for i in range(rows):
        c = hc + np.array([0, back[i] - 0.25 * k[i] ** 1.5, 0])
        c[2] = zz[i]
        squash = 1.0 + 0.25 * (1 - k[i])
        ring.append(c + np.stack([np.cos(ang) * r[i], np.sin(ang) * r[i] * squash, np.zeros_like(ang)], 1))
    hv_ = np.concatenate(ring)
    ht = mk_geom.grid_tris(rows, seg + 1)
    uv = np.stack([np.tile(ang * 0.3, rows), np.repeat(zz, seg + 1)], 1)
    # caps: top (under the heel) and the heel tip
    c0 = len(hv_)
    hv_ = np.vstack([hv_, [hc[0], hc[1], top_z], [hc[0], hc[1] - 0.25, ground + 0.12]])
    uv = np.vstack([uv, [0, 0], [0, 0]])
    caps = [[c0, i + 1, i] for i in range(seg)] + [[c0 + 1, (rows - 1) * (seg + 1) + i,
                                                     (rows - 1) * (seg + 1) + i + 1] for i in range(seg)]
    ht = np.vstack([ht, np.array(caps)])
    if ((hv_[ht].mean(1) - np.array([hc[0], hc[1] - 0.1, (top_z + ground) * 0.5])) *
            mk_geom.face_normals(hv_, ht)).sum() < 0:
        ht = ht[:, ::-1].copy()
    # it follows the heel (the foot bone), rigid
    tree = mk_blend.bvh(v, t)
    loc, _, face, _ = mk_blend.nearest(tree, hc[None])
    tri = t[face]
    bc = mk_blend.barycentric(loc, v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]])
    w0 = np.einsum("nk,nkb->nb", bc, Wv[tri])[0]
    D0 = np.einsum("nk,nksd->nsd", bc, Dv[tri])[0]
    parts = [_rigid("heel" + tag, STEM + "Gold", hv_, ht, uv, "patch:gold", "gold", w0, D0, un)]
    tip = S.sphere(np.array([hc[0], hc[1] - 0.25, ground + 0.06]), 1.0, 10, 6)
    tv = tip[0]
    cen = np.array([hc[0], hc[1] - 0.25, ground + 0.06])
    tv = cen + (tv - cen) * np.array([HEEL_R[1] * 1.15, HEEL_R[1] * 1.4, 0.06])
    parts.append(_rigid("heeltip" + tag, STEM + "Sole", tv, tip[1], tip[2], "patch:sole", "sole", w0, D0, un))
    return parts
