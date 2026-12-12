"""Saturalia Belle Sleeves (slot 34): detached crimson-velvet bell sleeves from the middle of the upper arm to the
wrist, flaring out below the elbow into a bell longer on the outer side, with a white faux-fur band at the top and a
deep faux-fur cuff round the bell's hem.

Each sleeve is a grid of rings round a bent axis (upper arm -> elbow -> wrist, through the arm's own cross-sections):
each ring lies on the convex hull of its slice of the arm plus the cloth's ease, and the bell's flare is added below
the elbow. The bell follows the forearm (and its twist bones) only, never the hand."""
import os
import pickle

import numpy as np

import mk_blend
import mk_fit
import mk_geom
import sb_shapes as S
from mk_parts import Part, solid_parts
from sb_shapes import hull_radius

STEM = "Sleeves"
OFF = 0.3               # ease round the arm
THICK = 0.07
TOP_F = 0.62            # the sleeve starts this far down the upper arm (shoulder joint 0, elbow 1): clear of the
#                         armpit, where the side of the torso comes close (at 0.5 the arms lowered from the bind pose
#                         pressed the sleeve's inner top into the torso in every walk frame, up to 1.8)
HEM_PAST = 0.6          # the hem this far past the wrist joint, on the inner side
HEM_OUTER = 1.3         # and this much longer on the outer side
FLARE = 2.4             # the bell's widening at the hem
STEP = 0.25
COLS = 56
FUR_TOP = (0.42, 0.5)
FUR_HEM = (0.6, 0.7)


def joints(skel, side):
    s = "L" if side < 0 else "R"
    ua = skel["NPC %s UpperArm [%sUar]" % (s, s)][:3, 3]
    fa = skel["NPC %s Forearm [%sLar]" % (s, s)][:3, 3]
    hd = skel["NPC %s Hand [%sHnd]" % (s, s)][:3, 3]
    return ua, fa, hd


def seg_dist(p, a, b):
    ab = b - a
    s = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - (a + s[:, None] * ab), axis=1)


def arm_skin(proxy, side, skel):
    """The arm's own skin: weighted to the arm and within a cylinder round the joint line (near the shoulder the
    side of the torso is weighted to the upper arm too, and widened the sleeve's top toward it)."""
    ua, fa, hd = joints(skel, side)
    arm = proxy.mask_bones(("UpperArm", "Forearm", "Hand"))
    v, t = proxy.v, proxy.t
    d = np.minimum(seg_dist(v, ua, fa), seg_dist(v, fa, hd))
    near_axis = d < 4.6
    keep = (arm[t].min(1) > 0.35) & (np.sign(v[t][:, :, 0]).sum(1) == 3 * side) & near_axis[t].all(1)
    sv, st, _, used = mk_geom.compact(v, t[keep])
    e = mk_geom.unique_edges(st)
    lab = mk_geom.components(len(sv), e[:, 0], e[:, 1])
    big = np.bincount(lab[st[:, 0]]).argmax()
    sv, st, _, used2 = mk_geom.compact(sv, st[lab[st[:, 0]] == big])
    return sv, st, used[used2]


def axis(skel, side, sv):
    """The arm's axis from the sleeve's top to the hem: the joint line (upper arm -> elbow -> wrist) moved to the
    centres of the arm's cross-sections, smoothed and resampled every STEP."""
    ua, fa, hd = joints(skel, side)
    a = ua + TOP_F * (fa - ua) - (fa - ua) * 0.08
    e = fa
    w = hd + mk_geom.normalize(hd - fa) * (HEM_PAST + HEM_OUTER + 0.6)
    ctrl = np.array([a, 0.5 * (a + e), e, 0.5 * (e + hd), hd, w])
    path = mk_geom.catmull_rom(ctrl, 10)
    path = mk_geom.resample_polyline(path, int(S.arc_length(path)[-1] / STEP) + 1)
    # move the axis to the cross-sections' centres (the joints lie off-centre in the limb)
    near = np.argmin(((sv[:, None, :] - path[None]) ** 2).sum(2), 1)
    cen = path.copy()
    for j in range(len(path)):
        m = np.abs(near - j) <= 2
        if m.sum() > 10:
            cen[j] = sv[m].mean(0)
    for _ in range(60):
        cen[1:-1] = 0.5 * cen[1:-1] + 0.25 * (cen[:-2] + cen[2:])
    # past the wrist (no skin there in the arm submesh) the axis goes straight on
    last_good = max(j for j in range(len(path)) if (np.abs(near - j) <= 2).sum() > 10)
    d = mk_geom.normalize(cen[last_good] - cen[max(last_good - 6, 0)])
    for j in range(last_good + 1, len(path)):
        cen[j] = cen[last_good] + d * STEP * (j - last_good)
    cen = mk_geom.resample_polyline(cen, len(cen))
    s_elbow = float(S.arc_length(cen)[np.argmin(np.linalg.norm(cen - e, axis=1))])
    s_wrist = float(S.arc_length(cen)[np.argmin(np.linalg.norm(cen - hd, axis=1))])
    return cen, s_elbow, s_wrist


def sleeve_grid(sv, cen, s_elbow, s_wrist):
    tang, nrm, bnr = mk_geom.frames_along(cen, up=(0, 0, 1.0))
    m = len(cen)
    L = S.arc_length(cen)
    near = np.argmin(((sv[:, None, :] - cen[None]) ** 2).sum(2), 1)
    th = np.pi + 2 * np.pi * np.arange(COLS) / COLS
    R = np.full((m, COLS), np.nan)
    for j in range(m):
        sel = np.abs(near - j) <= 1
        if sel.sum() < 8:
            continue
        rel = sv[sel] - cen[j]
        R[j] = hull_radius(rel @ bnr[j], rel @ nrm[j], np.arctan2(np.sin(th), np.cos(th)))
    # a ring is good when every angle meets its hull (near the skin's open ends a slice holds only one side of the
    # limb: rays miss the hull or meet it close to the axis on the other side)
    med = np.nanmedian(R, axis=1)
    good = np.isfinite(R).all(1) & (np.nanmin(R, axis=1) > 0.45 * np.where(np.isfinite(med), med, 1.0))
    good &= np.isfinite(med) & (med > 0.3)
    idx = np.nonzero(good)[0]
    for j in range(m):
        if not good[j]:
            R[j] = R[idx[np.argmin(np.abs(idx - j))]]
    hull = R.copy()
    for _ in range(4):
        R[1:-1] = np.maximum(hull[1:-1], 0.25 * R[:-2] + 0.5 * R[1:-1] + 0.25 * R[2:])
        R = 0.25 * np.roll(R, 1, 1) + 0.5 * R + 0.25 * np.roll(R, -1, 1)
    R = np.maximum(R, hull)
    # past the wrist the hand would widen the hull: the rings keep the wrist's size, then the bell
    jw = int(np.argmin(np.abs(L - s_wrist)))
    jw = int(idx[idx <= jw].max()) if (idx <= jw).any() else jw
    R[jw:] = R[jw]
    k = np.clip((L - (s_elbow + 1.0)) / max(L[-1] - (s_elbow + 1.0), 1e-6), 0, 1)
    flare = FLARE * k ** 1.8
    R = R + OFF + flare[:, None]
    grid = cen[:, None, :] + R[:, :, None] * (np.cos(th)[None, :, None] * nrm[:, None, :] +
                                              np.sin(th)[None, :, None] * bnr[:, None, :])
    return grid, L, th, (tang, nrm, bnr)


def build(body, proxy, log=print, work=None):
    work = work or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "cache")
    skel = pickle.load(open(os.path.join(work, "ref", "skeleton.pkl"), "rb"))
    parts = []
    for side in (-1, 1):
        tag = "L" if side < 0 else "R"
        sv, st, used = arm_skin(proxy, side, skel)
        Wsk, Dsk = proxy.w[used], proxy.D[used]
        skin = mk_fit.layer_body(sv, st, np.zeros((len(sv), 1, 3), np.float32))
        cen, s_elbow, s_wrist = axis(skel, side, sv)
        grid, L, th, (tang, nrm, bnr) = sleeve_grid(sv, cen, s_elbow, s_wrist)
        rows, cols = grid.shape[:2]
        p = grid.reshape(-1, 3)
        t = mk_geom.grid_tris(rows, cols, wrap=True)
        if (mk_geom.face_normals(p, t) * (p[t].mean(1) - np.repeat(cen, cols, 0)[t[:, 0]])).sum() < 0:
            t = t[:, ::-1].copy()
        pairs = mk_geom.neighbor_pairs(t, len(p))
        p = mk_geom.taubin(p, pairs, iters=8)
        rr, cc = np.divmod(np.arange(len(p)), cols)
        # kept off the skin only where the arm's skin goes on past both sides: near its open ends (the shoulder,
        # the wrist) the nearest skin point is on the rim, its side ambiguous, and pushing tore the rings open
        mid = (L[rr] > L[0] + 1.5) & (L[rr] < s_wrist - 1.0)
        p[mid] = mk_fit.push_out(p[mid], skin, OFF * 0.8, iters=2)
        g = p.reshape(rows, cols, 3)
        ring = np.linalg.norm(np.diff(np.concatenate([g, g[:, :1]], 1), axis=1), axis=2)
        S_ = np.concatenate([np.zeros((rows, 1)), np.cumsum(ring, 1)[:, :-1]], 1).ravel()
        Lr = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(g.mean(1), axis=0), axis=1))])
        # the outer side of the arm: the ring direction pointing away from the body (x * side)
        outer = np.cos(th) * (nrm[:, None, 0] * side) + np.sin(th) * (bnr[:, None, 0] * side)
        attrs = {"S": S_, "L": Lr[rr], "seam": (cc == 0).astype(float), "out": outer.ravel(),
                 "s": L[rr]}
        p, t, attrs = mk_geom.open_ring_seam(p, t, np.arange(rows) * cols, attrs, "S", np.cumsum(ring, 1)[:, -1])
        # top edge (TOP_F) and the hem: past the wrist, longer on the outer side
        s0 = L[0] + 0.6
        o = attrs["out"] / max(np.abs(attrs["out"]).max(), 1e-6)
        s_hem = s_wrist + HEM_PAST + HEM_OUTER * 0.5 * (1.0 + o)          # a smoothly angled hem
        f = np.minimum(attrs["s"] - s0, s_hem - attrs["s"])
        log("sleeve %s: axis %.1f long, elbow %.1f, wrist %.1f, hem %.1f..%.1f, out %.2f..%.2f, rows %d"
            % (tag, L[-1], s_elbow, s_wrist, s_hem.min(), s_hem.max(), attrs["out"].min(), attrs["out"].max(), rows))
        v2, t2, a2 = mk_geom.iso_cut(p, t, f, attrs)
        v2 = S.smooth_boundary_welded(v2, t2, iters=6, lam=0.4)
        # weights and slider data: the skin under each point; the bell (past the elbow + 1) the forearm's only
        loc, _, face, dist = mk_blend.nearest(skin.tree, v2)
        tri = st[face]
        bc = mk_blend.barycentric(loc, sv[tri[:, 0]], sv[tri[:, 1]], sv[tri[:, 2]])
        W2 = np.einsum("nk,nkb->nb", bc, Wsk[tri])
        D2 = np.einsum("nk,nksd->nsd", bc, Dsk[tri])
        hand = np.array(["Hand" in b or "Finger" in b for b in proxy.bones])
        fore = [k for k, b in enumerate(proxy.bones) if "Forearm" in b and tag + " " in b]
        if fore and hand.any():
            W2[:, fore[0]] += W2[:, hand].sum(1)
            W2[:, hand] = 0.0
        W2 = mk_geom.smooth(W2, mk_geom.neighbor_pairs(t2, len(v2)), 4, 0.5)
        W2 /= np.maximum(W2.sum(1, keepdims=True), 1e-9)
        # the bell's slider data: the arm's at its ring (spread round the flare, never inward)
        nrm2_ = mk_geom.vertex_normals(v2, t2)
        D2 = mk_fit.garment_conform(v2, D2, skin_body(sv, st, Dsk), slack_margin=0.5, normals=nrm2_,
                                    smooth_tris=t2, smooth_iters=60, min_cos=0.5)
        wv_, wt_, first_, inv_ = mk_fit.welded(v2, t2)
        nrm2 = mk_geom.vertex_normals(wv_, wt_)[inv_]
        uv = np.stack([a2["S"], a2["L"]], 1)
        sp = solid_parts("sleeve" + tag, STEM, v2, t2, uv, W2, D2, THICK, ("sleeve", "patch:lining", "patch:edge"),
                         ("velvet", "lining", "edge"), rim_segments=2, normals=nrm2)
        parts += sp
        # fur: a band round the top, the deep cuff round the hem
        tree = (mk_blend.bvh(v2, t2), t2)
        bl = mk_geom.boundary_loops(wt_)
        loops = sorted(bl, key=lambda lp: a2["s"][first_[lp]].mean())
        for name, lp, fr, out_s in (("top", loops[0], FUR_TOP, 0.0), ("hem", loops[-1], FUR_HEM, 1.0)):
            P = wv_[lp]
            P = mk_geom.resample_polyline(P, max(40, int(S.arc_length(P, True)[-1] / 0.13)), closed=True)
            P = 0.5 * P + 0.25 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
            locp, nn, _, _ = mk_blend.nearest(tree[0], P)
            ax_c = np.array([cen[np.argmin(np.linalg.norm(cen - q, axis=1))] for q in P])
            nn = mk_geom.normalize(P - ax_c - tang[0] * 0)
            centre = P + nn * (fr[0] - THICK * 0.5)
            loc3, _, face3, _ = mk_blend.nearest(tree[0], centre)
            tri3 = t2[face3]
            bc3 = mk_blend.barycentric(loc3, v2[tri3[:, 0]], v2[tri3[:, 1]], v2[tri3[:, 2]])
            Wc = np.einsum("nk,nkb->nb", bc3, W2[tri3])
            Dc = np.einsum("nk,nksd->nsd", bc3, D2[tri3])
            for q, src in S.fur_trim("fur_%s%s" % (name, tag), STEM + "Fur", centre, nn, fr[0], fr[1], closed=True,
                                     island="fur_sleeve_" + name):
                q.w, q.D = Wc[src], Dc[src]
                parts.append(q)
        log("sleeve %s: %d rows x %d" % (tag, rows, cols))
    for p in parts:
        p.bones = list(proxy.bones)
        p.sliders = list(proxy.slider_names)
        if p.mat == "fur":
            p.shape = STEM + "Fur"
        elif p.mat == "furshell":
            p.shape = STEM + "FurShell"
        elif p.name.endswith("_in"):
            p.shape = STEM + "Lining"
        else:
            p.shape = STEM
    return {"parts": parts}


def skin_body(v, t, D):
    return mk_fit.layer_body(v, t, D)
