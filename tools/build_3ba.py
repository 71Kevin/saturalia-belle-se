"""Carries the finished UBE pieces of Saturalia Belle over to CBBE 3BA (runs inside Blender).

  blender --background --factory-startup --python tools/build_3ba.py -- <work> <out> <parts.pkl>

<parts.pkl> is written by tools/build_meshes.py when MK_SAVE_PARTS names it: every piece fitted to UBE, with its
texture islands. The pieces are converted the way a conversion in Outfit Studio does it, with UBE's own conversion
reference ("3BA to UBE 2.0" from the UBE 2.0 page, in <work>\\refs\\ube_convref: UBE's topology, whose base shape is the
3BA body and whose slider "3ba" turns it into UBE):
- correspondence: each point of the UBE body has its place on the 3BA body (the reference's base under it);
- geometry: every garment vertex moves by the UBE->3BA displacement field (smooth in space, so layered pieces keep
  their gaps); rigid pieces (bells, bows, gold) move as a whole; the skirt's physics chains move with their cloth;
- bone weights: the garment's own weighting plus the difference between the 3BA and the UBE skin weights under it;
  at most 4 bones per vertex. As in UBE, the skirt's cloth lying on the body keeps the skin's thighs and its hanging
  cloth, fur hem and collider follow the pelvis (and the physics chains), never the thighs; the physics' share is
  capped again by the cloth's clearance to the CBBE/3BA bodies (limit_skirt_physics); where a piece rests on another
  (skirt on briefs, capelet on sleeves) it takes the inner one's converted weights again (layer_weights_3ba);
- slider data: 3BA's sliders from the 3BA body under each vertex, kept in front of the body slider by slider (the
  briefs' intimate sliders as an envelope), then fitted sample by sample to the installed CBBE/3BA presets;
- the Bodice's skin is the 3BA body itself (3BA, 3BA_Vagina, 3BA_Anus) trimmed under the velvet and pulled in where a
  preset would push it through; the Stockings keep their high-heeled foot (not part of the 3BA body: below the ankle
  the conversion fades out and the foot keeps no body sliders).
The islands and uvs are the UBE pieces' own: one set of textures serves both bodies.

Writes <out>\\data\\meshes\\Tinesh\\SaturaliaBelle (the 3BA meshes), <out>\\data\\CalienteTools\\BodySlide (ShapeData
"Saturalia Belle 3BA", projects "Saturalia Belle 3BA - ...", group "Saturalia Belle 3BA", also listed in "3BA" and
"CBBE") and "bodies": ["3ba", "ube"] into <out>\\meshes_report.json."""
import json
import os
import pickle
import sys
import time

import numpy as np

TOOLS = os.path.dirname(os.path.abspath(__file__))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))
_argv = sys.argv[sys.argv.index("--") + 1:]
WORK, OUT, PARTS = _argv[0], _argv[1], _argv[2]
sys.argv = sys.argv[:sys.argv.index("--") + 1] + [WORK, OUT]
import build_meshes as B  # noqa: E402
import mk_blend  # noqa: E402
import mk_bs  # noqa: E402
import mk_conform as MC  # noqa: E402
import mk_export  # noqa: E402
import mk_fit  # noqa: E402
import mk_geom  # noqa: E402
import mk_nif  # noqa: E402
import mk_preset  # noqa: E402
import piece_wrap  # noqa: E402
import mk_rigid as rigid  # noqa: E402

REF3 = os.path.join(WORK, "ref_3ba")
CONV = os.path.join(WORK, "refs", "ube_convref", "3BA to UBE 2.0")
BODY3 = ("3BA", "3BA_Vagina", "3BA_Anus")
MESH_REL = "Tinesh\\SaturaliaBelle"
MESH_DIR = os.path.join(OUT, "data", "meshes", "Tinesh", "SaturaliaBelle")
SHAPEDATA = os.path.join(B.BS_DIR, "ShapeData", "Saturalia Belle 3BA")
GROUP = "Saturalia Belle 3BA"
INTIMATE_ITEMS = ("briefs",)
CHAIN = "SB Skirt"
ANKLE = (8.5, 12.5)      # below this the stockings' foot keeps its UBE high-heel shape (fade from 12.5 down to 8.5)
log = B.log


# ---------------------------------------------------------------- correspondence
def correspondence(ube):
    """UBE->3BA displacement of every (welded) UBE body vertex, from UBE's conversion reference."""
    nif = mk_nif.NifFile(CONV + ".nif")
    sh = [mk_nif.read_shape(s) for s in nif.shapes if s.name == "3BA to UBE"][0]
    idx, d = mk_bs.read_osd(CONV + ".osd")["3BA to UBE3ba"]
    base = np.asarray(sh["v"], dtype=np.float64)
    us = base.copy()
    us[idx] += d
    t = np.asarray(sh["t"])
    loc, _, face, _ = mk_blend.nearest(mk_blend.bvh(us, t), ube.v)
    tri = t[face]
    bc = mk_blend.barycentric(loc, us[tri[:, 0]], us[tri[:, 1]], us[tri[:, 2]])
    p3 = np.einsum("nk,nkd->nd", bc, base[tri]) + (ube.v - loc)
    disp = p3 - ube.v
    disp = mk_geom.smooth(disp, mk_geom.neighbor_pairs(ube.t, len(ube.v)), 6, 0.5)
    log("correspondence: UBE->3BA displacement median %.2f, 99%% %.2f, max %.2f"
        % tuple(np.percentile(np.linalg.norm(disp, axis=1), [50, 99, 100])))
    return disp


class Field:
    """The UBE->3BA displacement as a smooth field in space (Gaussian-weighted mean of the body vertices' around a
    point): every item moves with the same field, so pieces worn over one another keep their gaps."""

    def __init__(self, ube, disp, sigma=1.2, k=48):
        from mathutils.kdtree import KDTree
        self.kd = KDTree(len(ube.v))
        for i, x in enumerate(ube.v.tolist()):
            self.kd.insert(x, i)
        self.kd.balance()
        self.disp, self.sigma, self.k = disp, sigma, k

    def __call__(self, pts):
        out = np.zeros((len(pts), 3))
        s2 = 2.0 * self.sigma ** 2
        for i, x in enumerate(np.asarray(pts, dtype=np.float64).tolist()):
            hits = self.kd.find_n(x, self.k)
            idx = np.array([h[1] for h in hits])
            d = np.array([h[2] for h in hits])
            w = np.exp(-(d - d.min()) ** 2 / s2)
            out[i] = (w[:, None] * self.disp[idx]).sum(0) / w.sum()
        return out


def body_attrs_at(ube, disp, b3):
    """3BA skin weights and slider data at the 3BA place of every UBE body vertex."""
    tri, bc, _, _, _ = b3.project(ube.v + disp)
    W = np.einsum("nk,nkb->nb", bc, b3.w[tri])
    D = np.einsum("nk,nksd->nsd", bc, b3.D[tri])
    return W, D


def thigh_free(bones):
    return np.array(["Thigh" in b or "Calf" in b for b in bones])


def ankle_fade(v):
    """1 above the ankle, 0 on the foot (the stockings' high-heeled foot keeps its shape and no body sliders)."""
    k = np.clip((v[:, 2] - ANKLE[0]) / (ANKLE[1] - ANKLE[0]), 0, 1)
    return k * k * (3 - 2 * k)


# ---------------------------------------------------------------- converting a piece
def convert_item(key, parts, ube, disp, b3, W3u, D3u, done, field):
    """Moves the parts of one item to the 3BA body and gives them 3BA weights and sliders (in place)."""
    todo = [p for p in parts if id(p) not in done and p.D is not None]
    if not todo:
        return
    allv = np.concatenate([p.v for p in todo])
    off = np.cumsum([0] + [len(p.v) for p in todo[:-1]])
    tri, bc, loc, nrm, dist = ube.project(allv)
    dv = field(allv)
    stock = key == "stockings"
    fade = ankle_fade(allv) if stock else np.ones(len(allv))
    dv = dv * fade[:, None]
    Wu = np.einsum("nk,nkb->nb", bc, ube.w[tri])
    W3 = np.einsum("nk,nkb->nb", bc, W3u[tri])
    D3 = np.einsum("nk,nksd->nsd", bc, D3u[tri])
    names3 = list(b3.slider_names)
    intim = np.array([any(k in n for k in mk_export.NO_GARMENT) for n in names3])
    allow_int = key in INTIMATE_ITEMS
    for p, o in zip(todo, off):
        sl = slice(o, o + len(p.v))
        rig = MC.is_rigid(p)
        d = dv[sl].mean(0, keepdims=True).repeat(len(p.v), 0) if rig else dv[sl]
        p.v = p.v + d
        if not p.shape.startswith("SB_PhysBody"):
            U = list(p.bones) + [b for b in b3.bones if b not in p.bones]
            W = np.zeros((len(p.v), len(U)))
            W[:, :len(p.bones)] = p.w
            dW = np.zeros_like(W)
            for j, b in enumerate(ube.bones):
                if b in U:
                    dW[:, U.index(b)] -= Wu[sl, j]
            for j, b in enumerate(b3.bones):
                dW[:, U.index(b)] += W3[sl, j]
            chain = np.array([b.startswith(CHAIN) for b in U])
            share = W[:, ~chain].sum(1) * np.clip((3.0 - dist[sl]) / 2.0, 0, 1) * fade[sl]
            W = np.clip(W + dW * share[:, None], 0, None)
            if key == "skirt" and (p.name.startswith("skirt") or p.shape.startswith("SB_PhysCloth")
                                   or p.name.startswith("fur_hem")):
                # as on UBE: the cloth lying on the body keeps the skin's thighs, the hanging cloth goes to the
                # pelvis (t2p, the share moved, per vertex; the fur hem and the collider: all of it)
                th = thigh_free(U)
                pel = U.index("NPC Pelvis [Pelv]")
                f = np.asarray(p.attrs.get("t2p", np.ones(len(p.v))), dtype=np.float64)
                W[:, pel] += f * W[:, th].sum(1)
                W[:, th] *= (1.0 - f)[:, None]
            W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
            if rig:
                W = np.repeat(W.mean(0, keepdims=True), len(W), 0)
            elif len(p.t):
                W, _ = mk_fit.limit_influences(W, p.t)
            used = W.max(0) > 1e-6
            used[[U.index(b) for b in p.bones if b.startswith(CHAIN)]] = True
            p.bones = [b for b, u in zip(U, used) if u]
            p.w = W[:, used]
        D = np.array(D3[sl], dtype=np.float64) * fade[sl, None, None]
        if rig:
            D = np.repeat(D.mean(0, keepdims=True), len(D), 0)
        D[:, intim] = 0.0       # (the briefs' intimate sliders are rebuilt below as an envelope)
        p.D = D.astype(np.float32)
        p.sliders = names3
    for p in todo:
        if MC.is_rigid(p) or p.mat == "collision" or len(p.t) == 0:
            continue
        n = mk_geom.normalize(mk_geom.smooth(mk_geom.vertex_normals(p.v, p.t),
                                             mk_geom.neighbor_pairs(p.t, len(p.v)), 6, 0.5))
        n = n * np.sign(((p.v - b3.project(p.v)[2]) * n).sum(1) + 1e-9)[:, None]
        hanging = key in ("skirt", "capelet") and not p.name.startswith(("band", "bandpipe"))
        D = mk_fit.garment_conform(p.v, p.D, b3, slack_margin=0.6 if hanging else 0.45, normals=n, smooth_tris=p.t,
                                   smooth_iters=120 if hanging else 40, along_normals=hanging, min_cos=0.65)
        if stock:
            D = D * ankle_fade(p.v)[:, None, None]
        if allow_int and getattr(p, "keep_all_sliders", False):
            Di = mk_fit.garment_conform(p.v, np.zeros_like(D), b3, slack_margin=0.45, normals=n, smooth_tris=p.t,
                                        smooth_iters=160, min_cos=0.65)
            D[:, intim] = Di[:, intim]
        else:
            D[:, intim] = 0.0
        p.D = D.astype(np.float32)
        p.keep_all_sliders = True
    done |= {id(p) for p in todo}


def layer_weights_3ba(built):
    """build_meshes.layer_weights again after the conversion, by bone name: where a garment rests on another (the skirt
    on the briefs, the capelet on the sleeves) it takes the inner one's converted weights, so the two layers move
    together. Each piece came over with its own share of the 3BA/UBE skin difference (less for cloth further off the
    body), and the layers that moved together on UBE parted: in a run the briefs' back came through the skirt by 1.0
    with CBBE Curvy. The physics chains' share is kept."""
    moved = {}
    for outer, inner, shapes, reach in B.LAYERS:
        if outer not in built or inner not in built:
            continue
        src = [p for p in built[inner] if p.shape in shapes and p.w is not None and len(p.t)]
        if not src:
            continue
        names = []
        for p in src:
            names += [b for b in p.bones if b not in names]
        off = np.cumsum([0] + [len(p.v) for p in src[:-1]])
        iv = np.concatenate([p.v for p in src])
        it = np.concatenate([p.t + o for p, o in zip(src, off)])
        iw = np.zeros((len(iv), len(names)))
        for p, o in zip(src, off):
            for j, b in enumerate(p.bones):
                iw[o:o + len(p.v), names.index(b)] = p.w[:, j]
        iw /= np.maximum(iw.sum(1, keepdims=True), 1e-9)
        tree = mk_blend.bvh(iv, it)
        count = 0
        for p in built[outer]:
            if p.w is None or p.mat == "collision" or MC.is_rigid(p) or p.shape.startswith("SB_") or not len(p.t):
                continue
            loc, _, face, dist = mk_blend.nearest(tree, p.v)
            f = np.clip((reach[1] - dist) / (reach[1] - reach[0]), 0, 1)
            if not (f > 0).any():
                continue
            tri = it[face]
            bc = mk_blend.barycentric(loc, iv[tri[:, 0]], iv[tri[:, 1]], iv[tri[:, 2]])
            Wi = np.einsum("nk,nkb->nb", bc, iw[tri])
            U = list(p.bones) + [b for b in names if b not in p.bones]
            W = np.zeros((len(p.v), len(U)))
            W[:, :len(p.bones)] = np.asarray(p.w, dtype=np.float64)
            W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
            chain = np.array([b.startswith(CHAIN) for b in U])
            body = W[:, ~chain].sum(1)
            WiU = np.zeros_like(W)
            for j, b in enumerate(names):
                WiU[:, U.index(b)] = Wi[:, j]
            WiU *= (body / np.maximum(WiU.sum(1), 1e-9))[:, None]
            W[:, ~chain] = W[:, ~chain] * (1 - f)[:, None] + WiU[:, ~chain] * f[:, None]
            W, _ = mk_fit.limit_influences(W, p.t)
            keep_b = W.max(0) > 1e-6
            keep_b |= chain
            p.bones = [b for b, k in zip(U, keep_b) if k]
            p.w = W[:, keep_b]
            count += int((f > 0).sum())
        moved["%s over %s" % (outer, inner)] = count
        log("3BA layers: %s over %s, %d vertices take its weights" % (outer, inner, count))
    return moved


def rest_clear(parts, b3, margin=0.1, rounds=4):
    """The velvet moved out where the 3BA body comes through it at rest (3BA's breasts and nipples under cloth
    shaped on UBE): the push spread smoothly along the cloth's outward normals; trims left as they are."""
    cloth = [p for p in parts if not MC.is_rigid(p) and p.mat in ("velvet", "lining")]
    if not cloth:
        return 0.0
    allv = np.concatenate([p.v for p in cloth])
    off = np.cumsum([0] + [len(p.v) for p in cloth[:-1]])
    allt = np.concatenate([p.t + o for p, o in zip(cloth, off)])
    wv, wt, first, inv = mk_fit.welded(allv, allt)
    v0 = wv.copy()
    pairs = mk_geom.neighbor_pairs(wt, len(wv))
    _, _, _, dist = mk_blend.nearest(MC.fast_bvh(wv, wt), b3.v)
    idx = np.nonzero(dist < 1.2)[0]
    if not len(idx):
        return 0.0
    skin = MC.Skin(b3.v, b3.t, b3.D, b3.slider_names).local(idx)
    x0 = np.zeros(len(b3.slider_names))
    for _ in range(rounds):
        ids, depth, hf, sn = MC.poke_test(skin, x0, MC.fast_bvh(wv, wt), exposed=False)
        ok = depth < 0.8
        ids, depth, hf, sn = ids[ok], depth[ok], hf[ok], sn[ok]
        if not len(ids):
            break
        need = np.zeros(len(wv))
        for c in range(3):
            np.maximum.at(need, wt[hf][:, c], depth + margin)
        g = need.copy()
        for _ in range(20):
            g = np.maximum(need, g + 0.5 * mk_geom.laplacian(g, pairs))
        n = mk_geom.normalize(mk_geom.smooth(mk_geom.vertex_normals(wv, wt), pairs, 8, 0.5))
        sd, loc, _, _ = b3.signed_distance(wv)
        n = n * np.where(((wv - loc) * n).sum(1) < 0, -1.0, 1.0)[:, None]
        wv = wv + n * g[:, None]
    dv = (wv - v0)[inv]
    for p, o in zip(cloth, off):
        p.v = p.v + dv[o:o + len(p.v)]
    return float(np.linalg.norm(wv - v0, axis=1).max())


def move_fx(fx, field):
    """The skirt's physics chain bones move with their cloth."""
    out = dict(fx)
    glob = {}
    names = list(fx["globals"])
    pos = np.array([fx["globals"][n][:3, 3] for n in names])
    d = field(pos)
    for n, dd in zip(names, d):
        m = np.array(fx["globals"][n], dtype=np.float64)
        if n.startswith(CHAIN):
            m[:3, 3] += dd
        glob[n] = m
    out["globals"] = glob
    return out


def bodice_skin(b3, outer):
    """Triangles of each 3BA body shape that stay under the Bodice: all but the skin covered by the velvet."""
    covered = piece_wrap.covered_mask(b3.v, b3.n, outer)
    pairs = mk_geom.neighbor_pairs(b3.t, len(b3.v))
    free = ~covered
    lab = mk_geom.components(len(b3.v), pairs[0], pairs[1], free)
    sizes = np.bincount(lab[free], minlength=len(b3.v))
    keep = free & (sizes[lab] >= 60)
    grow = keep.copy()
    np.logical_or.at(grow, pairs[0], keep[pairs[1]])
    keep = grow
    return {s: ~(~keep)[b3.inv[b3.orig_t[s]]].all(1) for s in BODY3}, covered


def fit_3ba(built, skins, b3, samples):
    hidden = MC.hidden_mask(b3.v, b3.tree, MC.pelvis_region(b3.v))
    body_skin = MC.Skin(b3.v, b3.t, b3.D, b3.slider_names, hidden)
    report = {}
    done = set()

    def nog(n):
        return any(k in n for k in mk_export.NO_GARMENT)

    def run(label, carriers, others, sk, intimate=False, parallel=False):
        names = list(carriers[0].sliders)
        carriers = [p for p in carriers if list(p.sliders) == names]
        allowed = [not nog(n) or (intimate and any(k in n for k in B.FIT_INTIMATE)) for n in names]
        # garment over garment: the layers met at a slant as the clipping test counts them (see build_meshes)
        rep = MC.conform_garment(carriers, sk, samples, names, allowed, rigid=[MC.is_rigid(p) for p in carriers],
                                 parallel=parallel, log=log, label=label, **({"min_cos": 0.5} if parallel else {}))
        rep["propagated_parts"] = MC.propagate(carriers, others, names)
        report[label] = rep

    def skin_of(parts):
        gv = np.concatenate([p.v for p in parts])
        off = np.cumsum([0] + [len(p.v) for p in parts[:-1]])
        gt = np.concatenate([p.t + o for p, o in zip(parts, off)])
        names = list(parts[0].sliders)
        gD = np.concatenate(MC.columns(parts, names))
        wv, wt, first, _ = mk_fit.welded(gv, gt)
        return MC.Skin(wv, wt, gD[first], names)

    for key in ("briefs", "skirt", "bodice", "stockings", "sleeves", "capelet", "choker"):
        if key not in built:
            continue
        parts = [p for p in built[key] if id(p) not in done and p.D is not None]
        if not parts:
            continue
        carriers = B.tested(parts)
        others = [p for p in parts if p not in carriers and not p.shape.startswith("SB_PhysBody")]
        if key == "bodice":
            keep, D_conf, _ = skins["bodice"]
            tri = np.concatenate([b3.inv[b3.orig_t[s]][keep[s]] for s in BODY3])
            run("3BA Bodice vs skin", carriers, others, [MC.Skin(b3.v, tri, D_conf, b3.slider_names)])
        else:
            run("3BA %s vs body" % key.capitalize(), carriers, others, [body_skin], intimate=key in INTIMATE_ITEMS)
            if key == "skirt" and "briefs" in built:
                briefs = [p for p in built["briefs"] if p.shape == "Briefs"]
                if briefs:
                    run("3BA Skirt vs briefs", carriers, others, [skin_of(briefs)], parallel=True)
            if key == "capelet" and "sleeves" in built:
                for shape in ("Sleeves", "SleevesFur"):          # the velvet and the fur roll round the top
                    sleeves = [p for p in built["sleeves"] if p.shape == shape]
                    if sleeves:
                        run("3BA Capelet vs %s" % shape, carriers, others, [skin_of(sleeves)], parallel=True)
        done |= {id(p) for p in parts}
    return report


def limit_skirt_physics(built, b3, samples):
    """The skirt's physics kept off the cloth that a CBBE/3BA body brings close to the skin, as on UBE
    (piece_skirt.FREE, mk_smp.min_clearance over the CBBE/3BA samples): the chains' share of every vertex is capped by
    its clearance (the cloth's grid row and column, carried from the UBE pieces, keep a column on the skeleton above
    its first freed row); the share taken off goes to the 3BA skin's own weights under the cloth, thighs included."""
    import mk_smp
    import piece_skirt as PS
    parts = built.get("skirt", [])
    outer = [p for p in parts if p.name == "skirt" and "row" in p.attrs]
    if not outer:
        return None
    p0 = outer[0]
    r = np.asarray(p0.attrs["row"]).astype(int)
    c = np.asarray(p0.attrs["col"]).astype(int)
    rows, cols = int(r.max()) + 1, int(c.max()) + 1
    sel = np.nonzero(((r % 2 == 0) | (r == rows - 1)) & (c % 2 == 0))[0]
    _, u = np.unique(r[sel] * cols + c[sel], return_index=True)
    sel = sel[u]
    names = list(p0.sliders)
    z0, z1 = p0.v[:, 2].min() - 3.0, p0.v[:, 2].max() + 2.0
    arm = b3.mask_bones(("UpperArm", "Forearm", "Hand", "Clavicle", "Finger"))
    keep = (b3.v[:, 2] > z0) & (b3.v[:, 2] < z1) & (arm < 0.05)
    bv, bt, _, used = mk_geom.compact(b3.v, b3.t[keep[b3.t].all(1)])
    targets = [(bv, bt, b3.D[used], list(b3.slider_names))]
    briefs = [p for p in built.get("briefs", []) if p.shape == "Briefs"]
    if briefs:
        off = np.cumsum([0] + [len(p.v) for p in briefs[:-1]])
        targets.append((np.concatenate([p.v for p in briefs]), np.concatenate([p.t + o for p, o in zip(briefs, off)]),
                        np.concatenate([p.D for p in briefs]), list(briefs[0].sliders)))
    cl = mk_smp.min_clearance(p0.v[sel], p0.D[sel], names, targets, samples, log)
    sub_r = np.unique(r[sel])
    sub_c = np.unique(c[sel])
    G = np.full((len(sub_r), len(sub_c)), np.inf)
    G[np.searchsorted(sub_r, r[sel]), np.searchsorted(sub_c, c[sel])] = cl
    G = np.where(np.isfinite(G), G, np.nanmin(np.where(np.isfinite(G), G, np.nan)))
    across = np.stack([np.interp(np.arange(cols), np.r_[sub_c, cols], np.r_[row, row[0]]) for row in G])
    full = np.stack([np.interp(np.arange(rows), sub_r, across[:, k]) for k in range(cols)], 1)
    cap = mk_smp.physics_share(full, PS.FREE, PS.STEP_FREE)
    outer_cap = cap[r, c]
    tree = mk_blend.bvh(p0.v, p0.t)
    capped, cut = 0, 0.0
    for p in parts:
        if p.w is None or p.shape.startswith("SB_") or MC.is_rigid(p):
            continue
        chain = np.array([b.startswith(CHAIN) for b in p.bones])
        if not chain.any():
            continue
        if "row" in p.attrs:
            cv = cap[np.asarray(p.attrs["row"]).astype(int), np.asarray(p.attrs["col"]).astype(int)]
        else:                       # the fur hem: the cap of the cloth it is sewn to
            _, _, face, _ = mk_blend.nearest(tree, p.v)
            cv = outer_cap[p0.t[face][:, 0]]
        W = np.array(p.w, dtype=np.float64)
        W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
        k = W[:, chain].sum(1)
        over = k > cv + 1e-6
        if not over.any():
            continue
        U = list(p.bones) + [b for b in b3.bones if b not in p.bones]
        Wn = np.zeros((len(W), len(U)))
        Wn[:, :len(p.bones)] = W
        tri, bc, _, _, _ = b3.project(p.v[over])
        Ws = np.einsum("nk,nkb->nb", bc, b3.w[tri])
        Ws /= np.maximum(Ws.sum(1, keepdims=True), 1e-9)
        sub = Wn[over]
        f = np.where(k[over] > 0, cv[over] / np.maximum(k[over], 1e-9), 0.0)
        chain_u = np.r_[chain, np.zeros(len(U) - len(p.bones), bool)]
        sub[:, chain_u] *= f[:, None]
        removed = k[over] - cv[over]
        for j, b in enumerate(b3.bones):
            sub[:, U.index(b)] += removed * Ws[:, j]
        Wn[over] = sub
        if len(p.t):
            Wn, _ = mk_fit.limit_influences(Wn, p.t)
        keep_b = Wn.max(0) > 1e-6
        keep_b[[U.index(b) for b in U if b.startswith(CHAIN)]] = True
        p.bones = [b for b, kb in zip(U, keep_b) if kb]
        p.w = Wn[:, keep_b]
        capped += int(over.sum())
        cut = max(cut, float(removed.max()))
    log("3BA skirt: physics kept off the cloth within %.1f of a 3BA body: %d vertices capped (share cut by up to %.2f)"
        % (PS.FREE[0], capped, cut))
    return {"capped": capped, "max_cut": cut, "clearance_min": float(full.min())}


def export_3ba(built, extra, skins, ref3, b3, skel):
    os.makedirs(MESH_DIR, exist_ok=True)
    os.makedirs(SHAPEDATA, exist_ok=True)
    B.MESH_DIR = MESH_DIR      # write_first_person writes there
    globals_ = B.bone_globals(skel, b3)
    for res in extra.values():
        if res.get("fx"):
            globals_.update(res["fx"]["globals"])
    report = {"items": {}}
    sets, names = [], []
    for key, stem, out_name, partition, bodyslide in B.ITEMS:
        if key not in built or not bodyslide:
            continue
        res = extra[key]
        ns = mk_export.NifSet(stem, out_name, partition, globals_)
        if res.get("fx"):
            ns.nodes = [(n, parent, globals_[n]) for n, parent in res["fx"]["hierarchy"]]
            ns.root_extras.append((B.SMP_KEY, "meshes\\%s\\%s.xml" % (MESH_REL, out_name)))
            with open(os.path.join(MESH_DIR, out_name + ".xml"), "w", encoding="utf-8", newline="\r\n") as f:
                f.write(res["fx"]["xml"])
        slider_attrs = list(b3.slider_attrs)
        if key == "bodice":
            keep, D_conf, under = skins[key]
            for s in BODY3:
                bdata, bsh = mk_export.body_shape_data(ref3, b3, keep[s], shape=s, D_weld=D_conf, changed=under)
                ns.add_shape(s, bdata, shader=bsh["shader"], textures=bsh["textures"], keep_all=True, partition=32)
                if s == "3BA":
                    full, fsh = mk_export.body_shape_data(ref3, b3, np.ones(len(ref3["shapes"][s]["t"]), bool), shape=s)
                    B.write_first_person(full, fsh, globals_)
            have = {a["name"] for a in slider_attrs}
            slider_attrs += [a for a in b3.uv_attrs if a["name"] not in have]
        for name, group in B.group_by_shape(built[key]):
            data = mk_export.merge_parts(group)
            data["w"], data["D"] = mk_fit.weld_attributes(data["v"], [data["w"], data["D"]])
            ns.add_shape(name, data, B.shader_for(group), extras=res.get("extras", {}).get(name, ()))
        ns.write_shapedata(SHAPEDATA)
        ns.write_meshes(MESH_DIR, "%s\\%s.tri" % (MESH_REL, out_name), slider_attrs)
        title = "Saturalia Belle 3BA - %s" % stem
        sets.append(ns.slider_set(title, GROUP, "meshes\\" + MESH_REL, slider_attrs))
        names.append(title)
        allv = np.concatenate([s["data"]["v"] for s in ns.shapes if s["name"] not in BODY3])
        report["items"][key] = {"shapes": {s["name"]: [len(s["data"]["v"]), len(s["data"]["t"])] for s in ns.shapes},
                                "sliders": {s["name"]: len(s["diffs"]) for s in ns.shapes},
                                "bounds": rigid.bounds(allv)}
        log("3BA %s exported" % key)
    if sets:
        mk_bs.write_osp(os.path.join(B.BS_DIR, "SliderSets", "Saturalia Belle 3BA.osp"), sets)
        mk_bs.write_groups(os.path.join(B.BS_DIR, "SliderGroups", "Saturalia Belle 3BA.xml"),
                           {GROUP: names, "3BA": names, "CBBE": names})
    path = os.path.join(OUT, "meshes_report.json")
    rep = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {"items": {}}
    rep["items_3ba"] = report["items"]
    rep["bodies"] = ["3ba", "ube"]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def main():
    t0 = time.time()
    ube = mk_fit.Body(pickle.load(open(os.path.join(B.REF, "body.pkl"), "rb")))
    ref3 = pickle.load(open(os.path.join(REF3, "body.pkl"), "rb"))
    b3 = mk_fit.Body(ref3, shape_names=BODY3)
    skel = pickle.load(open(os.path.join(B.REF, "skeleton.pkl"), "rb"))
    built, extra, layout = pickle.load(open(PARTS, "rb"))
    log("3BA body: %d verts, %d sliders, %d bones; %d items from %s"
        % (len(b3.v), len(b3.slider_names), len(b3.bones), len(built), PARTS))
    disp = correspondence(ube)
    W3u, D3u = body_attrs_at(ube, disp, b3)
    done = set()
    field = Field(ube, disp)
    for key in built:
        if key == "fascinator":          # on the head: one model for both bodies
            continue
        convert_item(key, built[key], ube, disp, b3, W3u, D3u, done, field)
        if key == "bodice":
            log("bodice: velvet moved out up to %.2f where the 3BA body came through at rest"
                % rest_clear(built[key], b3))
        if extra[key].get("fx"):
            extra[key] = dict(extra[key], fx=move_fx(extra[key]["fx"], field))
    log("converted %.0fs" % (time.time() - t0))
    layer_weights_3ba(built)
    real, synth, ends = mk_preset.fit_samples(list(b3.slider_attrs), WORK, set_filter="CBBE")   # CBBE and 3BA presets
    samples = [v for _, v in real + synth + ends]
    log("3BA body samples: %d (%d from presets, %d mixed, %d slider ends)" % (len(samples), len(real), len(synth),
                                                                             len(ends)))
    skins = {}
    if "bodice" in built:
        outer = [p for p in built["bodice"] if p.mat == "velvet" and p.name == "bodice"]
        keep, covered = bodice_skin(b3, outer)
        tri = np.concatenate([b3.inv[b3.orig_t[s]][keep[s]] for s in BODY3])
        kept = np.zeros(len(b3.v), dtype=bool)
        kept[np.unique(tri)] = True
        vs = np.concatenate([p.v for p in outer])
        ts = np.concatenate([p.t + o for p, o in zip(outer, np.cumsum([0] + [len(p.v) for p in outer[:-1]]))])
        cov = MC.covered(MC.Skin(b3.v, tri, b3.D, b3.slider_names), vs, ts)
        _, _, _, dist = mk_blend.nearest(mk_blend.bvh(vs, ts), b3.v)
        near = np.union1d(np.nonzero(kept & (dist < 1.2))[0], cov[kept[cov]])
        D_conf, _ = MC.conform_skin(b3, b3.D, tri, near, outer, samples, skip=mk_export.NO_GARMENT, rounds=24,
                                    log=log, label="3BA bodice skin")
        under = np.union1d(np.nonzero(kept & covered)[0], near)
        skins["bodice"] = (keep, D_conf, under)
    fit = fit_3ba(built, skins, b3, samples)
    fit["skirt physics"] = limit_skirt_physics(built, b3, samples)
    with open(os.path.join(OUT, "fit_report_3ba.json"), "w", encoding="utf-8") as f:
        json.dump(fit, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    export_3ba(built, extra, skins, ref3, b3, skel)
    log("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
