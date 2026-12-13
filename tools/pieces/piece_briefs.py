"""Saturalia Belle Briefs (slot 52): crimson-velvet briefs with a thong back, a roll of white faux fur all round the
waistband, white lace appliqued along the leg openings, and on each hip an emerald satin bow with a gold jingle bell.
The outfit's lower piece: they took the place of 1.0's skirt, whose cloth (on physics) crumpled and let the skin
through on full hips in game; they follow the body as the rest of the set does, with the fur its other pieces wear at
every edge (the waistband fur and the bows after the outfit's reference pictures of fur-trimmed velvet briefs).

(Adapted from the Sun Dancer's briefs, whose cut, fitting and slider envelope they keep; the notes below about the
loincloth refer to that outfit, where the same layering was worked out.)

The shape (round 5; the round-4 briefs read as an odd shape in game: a shallow, wavy-topped front sitting on the pubis,
the crotch spread over the inner thighs, an uneven trim):
- the waistband is low in front (WAIST, nine units under the navel) and rises over the hips (raised half a unit in
  front for Saturalia Belle, with the fur roll over its top edge, so a band of velvet shows under the fur);
- the legs are cut high along the groin creases down to a narrow gusset (about 2.6 wide under the crotch, GUSSET, on
  the part of the surface that faces down); (1.1, round 8) the back is a thong: the waistband runs on behind as a band
  (BACK_BAND) from ring to ring, and from under the rising sun at the middle of the waistband a small V narrows into a
  string down the cleft (THONG) that meets the gusset, narrowed behind to the same width. (Until round 7 the back was
  a cheeky cut across the buttocks, LEG_BACK, which now only places the rings);
- the sides are narrow bands, the waistband going on round the hips in one piece under the fur (the Sun Dancer's
  briefs ended them at a gold ring on each hip, the skin showing inside it);
- the cloth is shaped on a smooth envelope of the pelvis (vulva closed, cleft bridged), draped, stretched over its
  hollows away from the edges, then cut along those smooth curves (clean edges, no ripple);
- an even trim strip (TRIM_W) runs along every edge in texture islands of its own, laid out by arc length and distance
  from the edge (make_textures paints it as lace); the rest is velvet;
- the fur roll (sb_shapes.fur_trim) follows the waistband's top edge round the body, sewn over it (the edge inside the
  roll), with the weights and slider data of the cloth under each point; the bows and bells are rigid on the skin
  under them (FUR_R, BOW_TH).

Worn over the Wrap's whole lower body: every vertex takes the weights of the skin under it, blended across the midline
(the bridged cleft) and kept to 4 bones that fade out where one has to go (mk_fit.limit_influences); it stands OFF off
the envelope, a little more over the vulva, and stays in front of the body under every slider."""
import os

import numpy as np

import mk_blend
import mk_export
import mk_fit
import mk_geom
import piece_wrap as W
from mk_parts import Part, bind, solid_parts

OFF = 0.17
THICK = 0.1
TRIM_W = 0.46
Y_SPLIT = -3.5          # front and back texture islands; the axis the waist angle is measured round
FUR_R = (0.5, 0.62)     # the waistband's fur roll: radius off the body, radius across (the capelet's)
BOW_TH = 1.2            # the hip bows' place round the pelvis (radians from the front, both sides)
# waistband height by angle round the pelvis (0 = front, pi = back)
WAIST = [(0.0, 71.1), (0.4, 71.35), (0.8, 71.95), (1.2, 72.6), (1.57, 73.0), (2.0, 73.1), (2.6, 73.15), (np.pi, 73.2)]
# leg lines as drawn on the front and on the back view: height by |x|, z0 + c (|x| - x0)^p through (x1, z1), the
# side (under the ring) at x1. In front a high cut along the groin creases, steep into the crotch; behind a cheeky
# cut across the buttocks, flatter in the middle. The crotch itself is the gusset strip.
LEG_FRONT = (1.3, 64.4, 12.8, 72.0, 0.72)
LEG_BACK = (2.0, 65.6, 12.8, 72.0, 1.25)    # (round 8: only the rings' height at the sides; the back is THONG)
# (round 8) the thong at the back (the user's request: every briefs a "fio-dental", the Sun Dancer look kept): the
# waistband goes on round the back as a band BACK_BAND high (under the loincloth's belt, which spans 72.0-73.4
# there) and a strip runs down the middle, half width by height: a small V under the waistband's rising sun, then a
# string down the (bridged) cleft. Band and string are narrower than the two edges' trims together (2 TRIM_W), so
# they are all embroidered trim (a band 1.0 high left a broken sliver of plain linen along its middle); only the V
# keeps a little plain linen between its trims
BACK_BAND = 0.85
THONG = [(73.6, 2.15), (72.35, 2.0), (71.4, 1.5), (70.4, 0.85), (69.4, 0.52), (68.0, 0.42), (64.0, 0.41), (57.0, 0.41)]
# gusset: half width by y under the crotch (narrowest just behind the vulva, opening into the front; behind, round 8,
# it narrows into the thong's string)
GUSSET = [(-9.0, 0.41), (-7.0, 0.45), (-5.5, 0.68), (-4.0, 1.1), (-2.5, 1.26), (-1.0, 1.27), (1.0, 1.32), (2.5, 1.6),
          (4.0, 2.3), (6.0, 3.4)]
INTIMATE = W.INTIMATE
_CACHE = {}


# ---------------------------------------------------------------- outline
def smin(a, b, k):
    h = np.clip(k - np.abs(a - b), 0, None) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k):
    return -smin(-a, -b, k)


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def open_curve(ctrl, samples=24):
    dense = mk_geom.catmull_rom(np.array(sorted(ctrl), dtype=np.float64), samples)
    order = np.argsort(dense[:, 0])
    a, g = dense[order, 0], dense[order, 1]

    def f(x):
        return np.interp(np.asarray(x), a, g)
    return f


waist = mk_fit.sym_curve(WAIST)
if os.environ.get("MK_CHEEKY_BACK") == "1":       # development: the round-7 gusset, for comparisons
    GUSSET = [(-9.0, 2.2), (-7.0, 1.7), (-5.5, 1.48), (-4.0, 1.36)] + GUSSET[4:]
gusset = open_curve(GUSSET)
thong = open_curve(THONG)


def leg_curve(spec, dip=0.0):
    """z0 + c (|x| - x0)^p beyond x0; inside x0 the line keeps dipping (dip per unit squared) so that it runs into
    the gusset's sides instead of meeting them square."""
    x0, z0, x1, z1, p = spec
    c = (z1 - z0) / (x1 - x0) ** p

    def f(ax):
        u = np.asarray(ax) - x0
        return z0 + c * np.clip(u, 0, None) ** p - dip * np.clip(-u, 0, None) ** 2
    return f


leg_front = leg_curve(LEG_FRONT)
leg_back = leg_curve(LEG_BACK, dip=1.6)


def back_share(v):
    """0 on the front, 1 behind, blended over the sides (where the front's leg line and the back's band both reach the
    ring's band)."""
    th = np.arctan2(v[:, 0], v[:, 1] - Y_SPLIT)
    return smoothstep((np.abs(th) - (np.pi / 2 - 0.35)) / 0.7)


def leg_height(v):
    """Height of the leg line over each point (the round-7 cut): only places the rings at the sides now."""
    a = back_share(v)
    ax = np.abs(v[:, 0])
    return (1 - a) * leg_front(ax) + a * leg_back(ax)


def leg_field(v):
    """(round 8) >= 0 inside the leg lines: in front above the high-cut line; behind in the waistband's band or the
    thong's strip (rounded where they meet, so the V flows out of the band)."""
    th = np.arctan2(v[:, 0], v[:, 1] - Y_SPLIT)
    a = back_share(v)
    f_front = v[:, 2] - leg_front(np.abs(v[:, 0]))
    if os.environ.get("MK_CHEEKY_BACK") == "1":       # development: the round-7 cheeky back, for comparisons
        return v[:, 2] - leg_height(v), np.zeros(len(v))
    f_back = smax(v[:, 2] - (waist(th) - BACK_BAND), thong(v[:, 2]) - np.abs(v[:, 0]), 0.5)
    return (1 - a) * f_front + a * f_back, a


def soft_normals(v, t, iters=10):
    """Vertex normals relaxed over a few rings: the gusset's edge follows them, and raw normals made it wiggle."""
    n = mk_geom.vertex_normals(v, t)
    return mk_geom.normalize(mk_geom.smooth(n, mk_geom.neighbor_pairs(t, len(v)), iters, 0.5))


def outline(v, n):
    """Signed distance-like field of the briefs' outline (>= 0 inside) on a surface with vertex normals n."""
    th = np.arctan2(v[:, 0], v[:, 1] - Y_SPLIT)
    f_waist = waist(th) - v[:, 2]
    f_leg, a = leg_field(v)
    # the gusset: a strip under the crotch, on the surface that faces down (the inner thighs' faces stand about as far
    # from the midline as the strip is wide: a cut by height ran down them in slivers, or nipped the grooves beside
    # the perineum, where the crotch is lower than in the middle)
    f_gus = smin(gusset(v[:, 1]) - np.abs(v[:, 0]), 2.0 * (-n[:, 2] - 0.35), 0.6)
    # rounded joins: in front a wide one (the leg lines flow into the gusset); behind a tight one, which would widen
    # the thong's string by up to a quarter of its radius where string and gusset meet
    return smin(f_waist, smax(f_leg, f_gus, 2.4 * (1 - a) + 0.5 * a), 0.8)


# ---------------------------------------------------------------- surface
def biggest(v, t):
    e = mk_geom.unique_edges(t)
    lab = mk_geom.components(len(v), e[:, 0], e[:, 1])
    big = np.bincount(lab[t[:, 0]]).argmax()
    v, t, _, _ = mk_geom.compact(v, t[lab[t[:, 0]] == big])
    return v, t


def away_from_zero(f, eps=0.03):
    """Keeps the cut from passing right by a vertex (sliver triangles)."""
    return np.where(np.abs(f) < eps, np.where(f >= 0, eps, -eps), f)


def cloth_surface(env):
    """The cloth over the briefs' region (with a margin round it): draped off the envelope, smoothed, stretched over the
    hollows (the cleft fully, the rest gently, never at the edges where the elastic holds it to the skin)."""
    v, t = env.v, env.t
    keep = (v[t][:, :, 2].max(1) < 76.5) & (v[t][:, :, 2].min(1) > 60.0)
    v, t, _, _ = mk_geom.compact(v, t[keep])
    f = outline(v, soft_normals(v, t))
    v, t, _, _ = mk_geom.compact(v, t[(f[t] > -2.5).any(1)])
    v, t = biggest(v, t)
    rim = np.zeros(len(v), dtype=bool)
    rim[np.unique(mk_geom.boundary_edges(t))] = True
    pairs = mk_geom.neighbor_pairs(t, len(v))
    v = mk_fit.drape(v, t, env, OFF, iters=60, lam=0.45, fixed=rim)
    v = mk_geom.taubin(v, pairs, iters=12, fixed=rim)
    k_in = smoothstep(outline(v, soft_normals(v, t)) / 1.5)
    cm = cleft_mask(v)
    k = np.maximum(cm, 0.45 * k_in) * np.maximum(k_in, cm)
    v = mk_fit.fill_concave(v, t, k, iters=220)
    v = mk_fit.push_out(v, env, OFF, iters=2)
    return v, t


def cut_outline(v, t):
    tree = mk_blend.bvh(v, t)
    f = away_from_zero(outline(v, soft_normals(v, t)))
    v2, t2, _ = mk_geom.iso_cut(v, t, f)
    v2, t2 = biggest(v2, t2)
    for _ in range(3):
        v2 = mk_geom.smooth_boundary(v2, t2, iters=6, lam=0.5)
        loc, _, _, _ = mk_blend.nearest(tree, v2)
        v2 = loc
    return v2, t2


def edge_distance(v, t, step=0.02):
    """Distance of every vertex to the edge, measured to the boundary curves themselves (the graph distance along mesh
    edges zigzags, and the trim's inner line rippled with it)."""
    pts = []
    for loop in mk_geom.boundary_loops(t):
        p = v[np.append(loop, loop[0])]
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        s = np.arange(0, L[-1], step)
        pts.append(np.stack([np.interp(s, L, p[:, j]) for j in range(3)], 1))
    pts = np.vstack(pts)
    d = mk_geom.edge_distance(v, t)
    near = np.nonzero(d < 3 * TRIM_W)[0]
    j = nearest_sample(v[near], pts)
    d[near] = np.minimum(d[near], np.linalg.norm(v[near] - pts[j], axis=1))
    return d


def split_trim(v, t):
    """The trim strip (within TRIM_W of the edge) and the rest, cut apart along a smooth line but kept as one welded
    mesh. Returns v, t, the distance from the edge of every vertex and the trim flag of every triangle."""
    d = edge_distance(v, t)
    f = away_from_zero(TRIM_W - d)
    va, ta, aa = mk_geom.iso_cut(v, t, f, {"d": d})
    vb, tb, ab = mk_geom.iso_cut(v, t, -f, {"d": d})
    vv = np.vstack([va, vb])
    tt = np.vstack([ta, tb + len(va)])
    dd = np.concatenate([aa["d"], ab["d"]])
    flag = np.concatenate([np.ones(len(ta), dtype=bool), np.zeros(len(tb), dtype=bool)])
    # weld the two halves along the cut (the same interpolation made both copies of each cut vertex)
    q = np.round(vv / 1e-5).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    t2 = inv[tt]
    ok = (t2[:, 0] != t2[:, 1]) & (t2[:, 1] != t2[:, 2]) & (t2[:, 2] != t2[:, 0])
    return vv[first], t2[ok], dd[first], flag[ok]


# ---------------------------------------------------------------- texture islands
def boundary_segments(v, t):
    """The trim's islands: each boundary loop (the waistband, the two leg openings) opened at its backmost point."""
    segs = []
    for loop in mk_geom.boundary_loops(t):
        a = int(np.argmin(v[loop][:, 1]))
        segs.append(loop[np.arange(a, a + len(loop) + 1) % len(loop)])
    return segs


def sample_segments(v, segs, step=0.02):
    pts, sid, arc = [], [], []
    for k, idx in enumerate(segs):
        p = v[idx]
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        s = np.arange(0, L[-1] + 1e-9, step)
        pts.append(np.stack([np.interp(s, L, p[:, j]) for j in range(3)], 1))
        sid.append(np.full(len(s), k))
        arc.append(s)
    return np.vstack(pts), np.concatenate(sid), np.concatenate(arc)


def nearest_sample(q, pts, chunk=256):
    out = np.empty(len(q), dtype=np.int64)
    for a in range(0, len(q), chunk):
        d = ((q[a:a + chunk, None, :] - pts[None]) ** 2).sum(2)
        out[a:a + chunk] = np.argmin(d, 1)
    return out


def island_layout(v, t, d, trim):
    """Island name of every triangle and a uv function per island: the trim by (arc length, distance from the edge),
    the front and back by an unwrap."""
    segs = boundary_segments(v, t)
    pts, sid, arc = sample_segments(v, segs)
    labels = np.empty(len(t), dtype=object)
    cen = v[t].mean(1)
    tri_seg = sid[nearest_sample(cen[trim], pts)]
    labels[np.nonzero(trim)[0]] = ["brieftrim%d" % s for s in tri_seg]
    body = ~trim
    labels[body] = np.where(cen[body, 1] > Y_SPLIT, "briefs_0", "briefs_1")
    uv_of = {}
    for k in range(len(segs)):
        sel_pts = sid == k

        def f(ids, sel_pts=sel_pts):
            j = nearest_sample(v[ids], pts[sel_pts])
            return np.stack([arc[sel_pts][j], d[ids]], 1)
        uv_of["brieftrim%d" % k] = f
    method = unwrap_method()
    for name in ("briefs_0", "briefs_1"):
        def g(ids, name=name):
            sel = labels == name
            tt = t[sel]
            used = np.unique(tt)
            remap = -np.ones(len(v), dtype=np.int64)
            remap[used] = np.arange(len(used))
            uv = mk_blend.unwrap(v[used], remap[tt], method=method)
            return uv[remap[ids]]
        uv_of[name] = g
    return labels, uv_of


def unwrap_method():
    """Blender's minimum-stretch unwrap (4.3+) keeps areas as well as angles; the conformal one otherwise."""
    try:
        import bpy
        items = bpy.ops.uv.unwrap.get_rna_type().properties["method"].enum_items.keys()
        return "MINIMUM_STRETCH" if "MINIMUM_STRETCH" in items else "CONFORMAL"
    except Exception:
        return "CONFORMAL"


def island_splitter(labels, uv_of):
    def split(outer):
        out = []
        for name in sorted(set(labels)):
            sel = labels == name
            tt = outer.t[sel]
            used = np.unique(tt)
            remap = -np.ones(len(outer.v), dtype=np.int64)
            remap[used] = np.arange(len(used))
            p = Part("%s_%s" % (outer.name, name), outer.shape, outer.v[used], remap[tt], uv_of[name](used), name,
                     outer.mat, outer.w[used], outer.D[used])
            p.normals = mk_geom.normalize(outer.attrs["vn"][used])
            out.append(p)
        return out
    return split


# ---------------------------------------------------------------- weights and sliders
def cleft_mask(v, top=73.4):
    """The buttock cleft behind, bridged fully up to z 72.4 and less and less up to the waistband's top (the Wrap's
    old mask stopped at z 70.5: the back's top sagged 0.3-0.4 into the cleft, and the large bodies deepened it into a
    crease). The top of the waistband, under the loincloth's belt, dips a little into the cleft: bridged right up to
    the top, the middle came within 0.01-0.06 of the belt (which also spans the cleft) and crossed it in a crouch."""
    return np.clip((3.5 - np.abs(v[:, 0])) / 1.5, 0, 1) * np.clip((-3.0 - v[:, 1]) / 1.5, 0, 1) * \
        np.clip((top - v[:, 2]) / 1.0, 0, 1)


STRING_PROBE = 1.4      # how far out from the midline the string's slider data are read off each buttock


def string_on_cheeks(v, D, body):
    """(round 8) Slider data of the thong's string (the narrow back strip below the V, above the perineum): the mean
    of the skin's data on the two buttocks at x = +-STRING_PROBE, same height and depth, blended in over the string and
    out toward the V and the gusset."""
    k = smoothstep((70.6 - v[:, 2]) / 1.2) * smoothstep((v[:, 2] - 62.6) / 1.2) * \
        smoothstep((-4.5 - v[:, 1]) / 1.0) * smoothstep((1.9 - np.abs(v[:, 0])) / 0.6)
    idx = np.nonzero(k > 0)[0]
    if not len(idx):
        return D
    p = v[idx]
    left = np.c_[np.full(len(p), -STRING_PROBE), p[:, 1:]]
    right = np.c_[np.full(len(p), STRING_PROBE), p[:, 1:]]
    _, dl, _ = mk_fit.transfer(left, body)
    _, dr, _ = mk_fit.transfer(right, body)
    D = np.array(D, dtype=np.float64)
    kk = k[idx][:, None, None]
    D[idx] = D[idx] * (1 - kk) + 0.5 * (dl + dr) * kk
    return D


def bridged_proxy(proxy, iters=120):
    return W.bridged_proxy(proxy, iters)


def build_parts(body, proxy, log=print):
    env = W.pelvis_envelope(proxy)
    v, t = cloth_surface(env)
    v, t = cut_outline(v, t)
    # the vulva changes most under the body sliders (labia, mons): a little more room over the skin weighted to its
    # bones, fading out smoothly (one extreme preset pushed it 0.18 through the briefs)
    loc, _, face, _ = mk_blend.nearest(body.tree, v)
    tri = body.t[face]
    bc = mk_blend.barycentric(loc, body.v[tri[:, 0]], body.v[tri[:, 1]], body.v[tri[:, 2]])
    k = np.einsum("nk,nk->n", bc, body.mask_bones(INTIMATE)[tri])[:, None]
    k = mk_geom.smooth(np.clip(k / 0.25, 0, 1), mk_geom.neighbor_pairs(t, len(v)), 12, 0.5)[:, 0]
    v = v + mk_geom.vertex_normals(v, t) * (0.2 * k * k * (3 - 2 * k))[:, None]
    v, t, d, trim = split_trim(v, t)
    log("briefs: %d verts, %d tris (%d in the trim), %d boundary loop(s)"
        % (len(v), len(t), trim.sum(), len(mk_geom.boundary_loops(t))))
    # weights: the skin's under every vertex, the cleft bridged across the midline, at most 4 bones. The waistband (under
    # the fur roll; in the Sun Dancer, under the loincloth's belt) takes the proxy's smoothed weights: with the skin's
    # (the cleft's walls, the buttocks') it stood out over the belt at the back in a crouch
    w = mk_fit.beneath_weights(v, t, body, None, smooth_iters=3)
    wb, _, _ = mk_fit.transfer(v, proxy, t, 4)
    th = np.arctan2(v[:, 0], v[:, 1] - Y_SPLIT)
    kw = smoothstep((v[:, 2] - (waist(th) - 1.3)) / 0.8)
    w = w * (1 - kw)[:, None] + wb * kw[:, None]
    w = mk_fit.blend_midline(w, body.bones, v[:, 0], 1.4)
    w, rep = mk_fit.limit_influences(w, t)
    log("briefs weights: cut %.3f -> %.3f (%d steps), largest jump across an edge %.3f"
        % (rep["cut_before"], rep["cut_after"], rep["steps"], mk_fit.edge_jumps(w, t).max()))
    # slider data: from the proxy with the cleft and crotch bridged; near the edges from the real skin (the elastic
    # follows it), except over the cleft at the back, whose walls sink in as the buttocks grow and pulled the cloth
    # into a crease down the middle
    gb = W.garment_bones(proxy.bones)
    _, D = bind(v, t, W.bridged_proxy(proxy), smooth_iters=4, bone_mask=gb)
    _, De, _ = mk_fit.transfer(v, body, None, 0, bone_filter=gb)
    # (the gusset is narrow: there only its edges, in the grooves beside the crotch, follow the real skin)
    crotch = smoothstep((2.0 - np.abs(v[:, 0])) / 0.8) * smoothstep((66.0 - v[:, 2]) / 1.0)
    k = smoothstep(mk_geom.edge_distance(v, t) / (1.6 - 1.0 * crotch))
    k = np.maximum(k, smoothstep((2.2 - np.abs(v[:, 0])) / 1.2) * smoothstep((-4.0 - v[:, 1]) / 1.5))
    D = De * (1 - k)[:, None, None] + D * k[:, None, None]
    inner = np.clip((mk_geom.edge_distance(v, t) - 0.8) / 1.2, 0, 1)
    D, _ = mk_fit.fold_safe_diffs(v, t, D, proxy.slider_names, skip=mk_export.NO_GARMENT,
                                  damp=inner * inner * (3 - 2 * inner), samples=96, rounds=6)
    # across the cleft (down to the perineum) the cloth spans the buttocks: its slider data smoothed sideways there
    cm = smoothstep((2.5 - np.abs(v[:, 0])) / 1.5) * smoothstep((-2.0 - v[:, 1]) / 1.5)
    pairs = mk_geom.neighbor_pairs(t, len(v))
    rows = np.nonzero(cm > 0)[0]
    flat = D.reshape(len(v), -1).astype(np.float64)
    for _ in range(60):
        flat[rows] += 0.5 * cm[rows, None] * mk_geom.laplacian(flat, pairs)[rows]
    D = flat.reshape(D.shape)
    # (round 8) the thong's string spans the cleft between the buttocks: under the body sliders it rides on them, its
    # slider data the mean of the two cheeks' right beside it. With the bridged proxy's data (smoothed across the
    # cleft toward its floor) the string sank between growing buttocks, and the sample fit, pushing a strip narrower
    # than the gap between them, diverged (55 pokes before it, 2187 after)
    D = string_on_cheeks(v, D, body)
    # in front of the body under every slider. The pushes spread smoothly over the cloth (per vertex they left lumps
    # on large bodies) and go along the cloth's own normals (along the body's, which turn every way round the vulva,
    # the grooves beside it and the cleft, they crumpled the gusset and creased the middle); the real skin only counts
    # where the cloth lies on it (over the bridged cleft its walls pulled the cloth into a crease)
    # The intimate sliders (labia, vulva, clitoris, the mound's Nyl2) enter as an envelope (1.1): their own data on
    # the cloth are dropped and the conformation below moves the cloth out with the skin under it, along the cloth's
    # normals, never in or sideways. Transferred from the skin they crumpled the gusset (round 5), and left out (1.0)
    # most presets pushed the vulva through the briefs (Vagina_Fantasy alone at 1.0 went 1.5 through)
    intim = np.array([any(k in n for k in mk_export.NO_GARMENT) for n in proxy.slider_names])
    D = np.array(D, dtype=np.float64)
    D[:, intim] = 0.0
    bp = bridged_proxy(proxy)
    cn = soft_normals(v, t, 6)
    D = mk_fit.garment_conform(v, D, bp, normals=cn, smooth_tris=t, smooth_iters=40, min_cos=0.65)
    D = mk_fit.garment_conform(v, D, body, slack_margin=0.45, normals=cn, smooth_tris=t, smooth_iters=40,
                               min_cos=0.65)
    # the intimate sliders' envelope spread much wider: pushed out where each fold of the vulva rose, the gusset took
    # their shapes as lumps under the strong presets; spread, it rises as one smooth dome
    Di = np.zeros_like(D)
    Di = mk_fit.garment_conform(v, Di, bp, normals=cn, smooth_tris=t, smooth_iters=160, min_cos=0.65)
    Di = mk_fit.garment_conform(v, Di, body, slack_margin=0.45, normals=cn, smooth_tris=t, smooth_iters=160,
                                min_cos=0.65)
    D[:, intim] = Di[:, intim]
    labels, uv_of = island_layout(v, t, d, trim)
    parts = solid_parts("briefs", "Briefs", v, t, v[:, [0, 2]], w, D, THICK,
                        ("briefs", "patch:lining", "patch:edge"), ("velvet", "lining", "edge"), rim_segments=2,
                        split_outer=island_splitter(labels, uv_of))
    # (Saturalia Belle) the trim strip along every edge is white lace appliqued on the velvet (make_textures "lace";
    # along the waistband it is under the fur)
    for p in parts:
        if p.island.startswith("brieftrim"):
            p.mat = "lace"
    fur, centre, nrm = waist_fur(v, t, w, D, env)
    parts += fur
    parts += hip_bows(centre, nrm, env, proxy, intim)
    for p in parts:
        p.keep_all_sliders = True      # the envelope above (merge_parts drops these sliders otherwise)
    return parts, (v, t, labels)


def waist_fur(v, t, w, D, env):
    """The fur roll round the waistband's top edge (closed round the body), sewn over it: its centre FUR_R[0] + 0.07
    off the pelvis envelope (the roll's inside over the cloth's edge, which it hides), with the weights and slider data
    of the cloth at each point."""
    import sb_shapes as S
    loop = max(mk_geom.boundary_loops(t), key=lambda lp: v[np.asarray(lp), 2].mean())
    P = v[np.asarray(loop)]
    P = mk_geom.resample_polyline(P, max(60, int(S.arc_length(P, True)[-1] / 0.13)), closed=True)
    for _ in range(8):
        P = 0.5 * P + 0.25 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
    # the roll closes (its texture meets itself) under the right hip's bow, not wherever the edge's loop started (the
    # middle of the back: a step showed in the fur there)
    th = np.arctan2(P[:, 0], P[:, 1] - Y_SPLIT)
    P = np.roll(P, -int(np.argmin(np.abs(th - BOW_TH))), 0)
    loc, nrm, _, _ = mk_blend.nearest(env.tree, P)
    nrm = nrm * np.sign(((P - loc) * nrm).sum(1, keepdims=True) + 1e-9)
    for _ in range(6):
        nrm = mk_geom.normalize(0.5 * nrm + 0.25 * (np.roll(nrm, 1, 0) + np.roll(nrm, -1, 0)))
    centre = loc + nrm * (FUR_R[0] + 0.07)
    # the roll's line smoothed again over a span of a few units, never coming nearer the envelope: at the top of the
    # cleft the envelope is only partly bridged and the roll dipped into a notch in the middle of the back (20 rounds
    # reached a few tenths and left it); the smoothing bridges the dip, push_out restores the hips it draws in
    for _ in range(3):
        for _ in range(60):
            centre = 0.5 * centre + 0.25 * (np.roll(centre, 1, 0) + np.roll(centre, -1, 0))
        centre = mk_fit.push_out(centre, env, FUR_R[0] + 0.07, iters=2)
    # and the roll's outward direction (its elliptical section's axis) over the same span: the envelope's normal turns
    # sideways into the cleft and twisted the roll there
    for _ in range(180):
        nrm = 0.5 * nrm + 0.25 * (np.roll(nrm, 1, 0) + np.roll(nrm, -1, 0))
    nrm = mk_geom.normalize(nrm)
    tree = mk_blend.bvh(v, t)
    loc2, _, face, _ = mk_blend.nearest(tree, centre)
    tri = t[face]
    bc = mk_blend.barycentric(loc2, v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]])
    wc = np.einsum("nk,nkb->nb", bc, np.asarray(w)[tri])
    wc /= np.maximum(wc.sum(1, keepdims=True), 1e-9)
    # over the middle of the back the two buttocks' (and thighs') weights meet across the cleft within a unit or so:
    # in a contrapposto idle the roll kinked there. Spread along the roll over about two units each side
    k = np.clip((3.5 - np.abs(centre[:, 0])) / 1.5, 0, 1) * (centre[:, 1] < Y_SPLIT)
    k = (k * k * (3 - 2 * k))[:, None]
    for _ in range(400):
        wc = wc + k * (0.25 * (np.roll(wc, 1, 0) + np.roll(wc, -1, 0)) - 0.5 * wc)
    wc /= np.maximum(wc.sum(1, keepdims=True), 1e-9)
    Dc = np.einsum("nk,nksd->nsd", bc, np.asarray(D)[tri])
    out = []
    for q, src in S.fur_trim("fur_waist", "BriefsFur", centre, nrm, FUR_R[0], FUR_R[1], closed=True,
                             island="fur_briefs"):
        q.w, _ = mk_fit.limit_influences(wc[src], q.t)
        q.D = Dc[src]
        out.append(q)
    return out, centre, nrm


def hip_bows(centre, nrm, env, proxy, intim):
    """An emerald satin bow on the fur over each hip bone (BOW_TH round from the front), a gold jingle bell hanging
    from its knot (the outfit's bows: the bodice's, the capelet's): rigid on the skin under them."""
    import sb_shapes as S
    out = []
    th = np.arctan2(centre[:, 0], centre[:, 1] - Y_SPLIT)
    for k, side in enumerate((-1, 1)):
        i = int(np.argmin(np.abs(th - side * BOW_TH)))
        n0 = nrm[i]
        up = mk_geom.normalize(np.array([0, 0, 1.0]) - n0 * n0[2])
        c = centre[i] + n0 * (FUR_R[0] + 0.06)
        on_env, _, _, _ = mk_blend.nearest(env.tree, centre[i][None])
        rw, rD = W.rigid_bind(c[None], proxy, on_env[0])
        rD = np.array(rD, dtype=np.float64)
        rD[:, intim] = 0.0
        tag = "LR"[k]
        for name, bv, bt, buv in S.bow(c, n0, up, width=2.4, ribbon_w=0.55, tails=1.5, droop=0.22):
            out.append(S.rigid("hipbow_%s%s" % (name, tag), "BriefsSatin", bv, bt, buv, "satin_briefs", "satin",
                               rw[0], rD[0]))
        for name, bv, bt, buv, mat in S.bell(c + n0 * 0.32 - up * 0.9, n0, up, radius=0.33):
            out.append(S.rigid("hipbell_%s%s" % (name, tag), "BriefsGold", bv, bt, buv,
                               "patch:bellinside" if mat == "bellinside" else "patch:gold", mat, rw[0], rD[0]))
    return out


def parts(body, proxy, log=print):
    """The briefs' parts, built once per run."""
    key = id(proxy)
    if key not in _CACHE:
        out, _ = build_parts(body, proxy, log)
        for p in out:
            p.bones = list(proxy.bones)
            p.sliders = list(proxy.slider_names)
            if p.mat in ("gold", "gem", "bellinside"):
                p.shape = "BriefsGold"
            elif p.mat == "satin":
                p.shape = "BriefsSatin"
            elif p.mat == "fur":
                p.shape = "BriefsFur"
            elif p.mat == "furshell":
                p.shape = "BriefsFurShell"
            elif p.name.endswith("_in"):
                p.shape = "BriefsLining"
            else:
                p.shape = "Briefs"
        _CACHE[key] = out
    return _CACHE[key]


def build(body, proxy, log=print):
    out = parts(body, proxy, log)
    log("briefs: %d parts" % len(out))
    return {"parts": list(out)}
