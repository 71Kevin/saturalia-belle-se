"""Saturalia Belle Skirt (slot 49): a short flared velvet skirt on a velvet waistband, with a white faux-fur hem.

The waistband sits low on the hips (over the briefs' waistband, like the Sun Dancer's belt); the skirt falls from under
it, lying on the hips and the seat where the body is wider than the flare and hanging in soft godets below. The cloth
swings with SMP physics (FSMP): bone chains round the skirt, an invisible coarse copy of the hanging cloth colliding
with a decimated copy of the hips and legs (both private to the outfit), the fur hem moving with the cloth. The physics
only moves cloth that hangs clear of the body under every body the outfit is fitted to (FREE: its smallest clearance
over the installed presets, their mixes, the slider ends and the character's own body); cloth that any of them brings
close to the skin follows the skin under it, thighs included. (Placed on the zeroed body alone, the chains moved cloth
that wide hips pressed against, and in game the skin showed through the skirt on the hips and the seat.) The hanging
cloth follows the pelvis, never the thighs (the Sun Dancer's loincloth bent into an S when it followed them). An
emerald bow with a jingle bell and a holly sprig sits on the left hip; gold piping runs along both edges of the
waistband."""
import numpy as np

import mk_blend
import mk_export
import mk_fit
import mk_geom
import mk_smp
import piece_wrap as W
import sb_shapes as S
from sb_shapes import convex_hull_2d, hull_radius  # noqa: F401
from mk_parts import Part, bind, solid_parts

STEM = "Skirt"
BAND_CENTER = [(0.0, 71.3), (0.6, 72.0), (1.2, 73.1), (1.6, 73.6), (2.2, 73.5), (2.7, 73.2), (np.pi, 73.0)]
BAND_HALF = 0.78
BAND_OFF = 0.4          # over the briefs' waistband (0.17 + 0.1)
BAND_THICK = 0.14
TUCK = 0.35             # the skirt starts this far up under the waistband
HEM = [(0.0, 59.8), (0.7, 59.6), (1.57, 59.3), (2.4, 59.7), (np.pi, 60.1)]
FLARE = [(0.0, 0.50), (0.7, 0.55), (1.57, 0.58), (2.4, 0.48), (np.pi, 0.40)]   # outward per unit of drop
CLEAR = (0.36, 0.62)    # the cloth's distance off the body envelope: at the waistband, at the hem
FOLDS = 14
FOLD_A = 0.75           # godets: their depth at the hem
COLS = 192
ROW_STEP = 0.2
THICK = 0.08
CHAINS = 16
SEGS = 3
PREFIX = "SB Skirt"
# from the cloth's smallest clearance to the body (and the briefs) over every body sample: the cloth follows the skin
# under it (thighs included) within PELVIS[0] and goes over to the pelvis alone by PELVIS[1]; the physics' share is
# none within FREE[0] and all of it beyond FREE[1]. FSMP lets a chain bone swing 0.06 rad toward the body per joint
# (swing_in): about 0.6 at the hem of a 5-unit chain, so more than a unit of room is kept. The ramps rise at most
# STEP (pelvis) and STEP_FREE (physics) from one grid point to the next: a steeper change tore the weights apart between
# neighbours, and the physics' share multiplies with the chains' own ramp off their anchors (which follow the pelvis)
PELVIS = (0.9, 1.6)
FREE = (1.3, 2.3)
STEP = 0.1
STEP_FREE = 0.06
FUR_R = (0.62, 0.74)
PIPE_R = 0.08
PHYSICS = dict(mass=0.4, inertia=6.0, stiffness=9.0, swing=0.75, swing_in=0.06, side=0.32, side_stiffness=1.0,
               twist=0.08, lin_damp=0.5, ang_damp=0.6, gravity=1.0, margin=0.4, body_margin=0.3, wind=0.4, tag="sbskirt")


def smax(a, b, k):
    h = np.clip(k - np.abs(a - b), 0, None) / k
    return np.maximum(a, b) + h * h * k * 0.25


def envelope(proxy, layer, zs, th, cy):
    """Outer envelope of the body (and the briefs over it) per row: the convex hull of each horizontal slab, seen
    from the torso axis. rows x cols radii."""
    arm = proxy.mask_bones(("UpperArm", "Forearm", "Hand", "Clavicle", "Finger"))
    pv = proxy.v[arm < 0.05]
    lv = layer.v if layer is not None else np.zeros((0, 3))
    R = np.zeros((len(zs), len(th)))
    for r, z in enumerate(zs):
        sel = np.abs(pv[:, 2] - z) < 0.35
        pts = pv[sel]
        if layer is not None:
            pts = np.vstack([pts, lv[np.abs(lv[:, 2] - z) < 0.35]])
        R[r] = hull_radius(pts[:, 0], pts[:, 1] - cy[r], th)
    return R


def ring_rig(grid, contact, chain_cols, nsegs, prefix, parent="NPC Pelvis [Pelv]", blend_segs=0.6):
    """mk_smp.grid_rig for a closed ring of cloth (rows x cols, the last column next to the first): chains at the
    given columns; weights(rows_f, cols_f) blends between the two chains either side, across the seam too."""
    rows, cols = grid.shape[:2]
    chains, release = [], []
    for j, c in enumerate(chain_cols):
        free = np.nonzero(~contact[:, c])[0]
        rr = int(free[0]) if len(free) else rows - 2
        rr = min(max(rr, 1), rows - 2)
        stations = rr + (rows - 1 - rr) * np.arange(nsegs + 1) / nsegs
        P, N = [], []
        for s in stations:
            r0 = int(np.floor(s))
            r1 = min(r0 + 1, rows - 1)
            f = s - r0
            P.append(grid[r0, c] * (1 - f) + grid[r1, c] * f)
            down = grid[r1, c] - grid[max(r0 - 1, 0), c]
            across = grid[r0, (c + 1) % cols] - grid[r0, (c - 1) % cols]
            n = mk_geom.normalize(np.cross(across, down))
            radial = grid[r0, c] - grid[r0].mean(0)
            radial[2] = 0
            if np.dot(n, radial) < 0:
                n = -n
            N.append(n)
        names = ["%s%02d %02d" % (prefix, j + 1, k) for k in range(nsegs + 1)]
        chains.append(mk_smp.Chain(names, np.array(P), np.array(N), parent))
        release.append((rr, (rows - 1 - rr) / nsegs))
    nb = len(chains) * (nsegs + 1)
    cc = np.asarray(chain_cols, dtype=np.float64)

    def weights(rf, cf):
        rf = np.asarray(rf, dtype=np.float64)
        cf = np.mod(np.asarray(cf, dtype=np.float64), cols)
        W_ = np.zeros((len(rf), nb))
        K = np.zeros(len(rf))
        # chain either side (wrapping)
        j1 = np.searchsorted(cc, cf) % len(cc)
        j0 = (j1 - 1) % len(cc)
        span = np.mod(cc[j1] - cc[j0], cols)
        span[span == 0] = cols
        lat = np.clip(np.mod(cf - cc[j0], cols) / span, 0, 1)
        for js, wl in ((j0, 1 - lat), (j1, lat)):
            for i in range(len(rf)):
                j = int(js[i])
                rr, seg = release[j]
                p = np.clip((rf[i] - rr) / seg, 0, nsegs)
                k0 = int(min(np.floor(p), nsegs - 1))
                f = p - k0
                base = j * (nsegs + 1)
                W_[i, base + k0] += wl[i] * (1 - f)
                W_[i, base + k0 + 1] += wl[i] * f
                K[i] += wl[i] * np.clip((rf[i] - rr) / (blend_segs * seg), 0, 1)
        K = K * K * (3 - 2 * K)
        return K, W_ / np.maximum(W_.sum(1, keepdims=True), 1e-9)
    return chains, weights


def waistband(proxy, layer):
    """The velvet waistband (piece_loincloth.belt_parts' construction): rings round the hips cut to BAND_CENTER +-
    BAND_HALF, draped BAND_OFF off the body, kept off the briefs."""
    center = mk_fit.sym_curve(BAND_CENTER)
    zs = np.arange(69.0, 75.4, 0.12)
    cy = mk_fit.torso_axis(proxy, zs)
    cols = 220
    p, t, theta, zz = mk_fit.ring_grid(proxy, zs, cols, cy, theta0=np.pi)
    p = mk_fit.drape(p, t, proxy, BAND_OFF, iters=40, lam=0.45)
    p = mk_fit.push_out(mk_fit.fill_concave(p, t, np.ones(len(p)), iters=60), proxy, BAND_OFF, iters=2)
    rows = len(zs)
    g = p.reshape(rows, cols, 3)
    ring = np.linalg.norm(np.diff(np.concatenate([g, g[:, :1]], 1), axis=1), axis=2)
    S_ = np.concatenate([np.zeros((rows, 1)), np.cumsum(ring, 1)[:, :-1]], 1).ravel()
    th = np.arctan2(np.sin(theta), np.cos(theta))
    a = {"S": S_, "z0": zz, "theta": np.abs(th)}
    p, t, a = mk_geom.open_ring_seam(p, t, np.arange(rows) * cols, a, "S", np.cumsum(ring, 1)[:, -1])
    f = BAND_HALF - np.abs(a["z0"] - center(a["theta"]))
    v, tt, a = mk_geom.iso_cut(p, t, f, a)
    w, D = bind(v, tt, proxy, smooth_iters=4)
    D = mk_fit.garment_conform(v, D, proxy)
    if layer is not None:
        n = mk_geom.vertex_normals(v, tt)
        D = mk_fit.garment_conform(v, D, layer, slack_margin=0.5, normals=n, smooth_tris=tt, smooth_iters=60,
                                   min_cos=0.65)
    uv = np.stack([a["S"], a["z0"] - center(a["theta"]) + BAND_HALF], 1)
    from ev_shapes import island_splitter
    L = a["S"].max()
    parts = solid_parts("band", STEM, v, tt, uv, w, D, BAND_THICK, ("skirtband", "patch:lining", "patch:edge"),
                        ("velvet", "lining", "edge"), rim_segments=2, attrs={"S": a["S"]},
                        split_outer=island_splitter("S", [L / 2], "skirtband"))
    # gold piping along both edges: the band's boundary points at its top and bottom edge (the seam's vertices in
    # between left out), ordered round the hips, closed
    tree = (mk_blend.bvh(v, tt), tt)
    nv = mk_geom.vertex_normals(v, tt)
    off = a["z0"] - center(a["theta"])
    bidx = np.unique(mk_geom.boundary_edges(tt))
    for k, sg in enumerate((1, -1)):
        sel = bidx[(off[bidx] * sg) > BAND_HALF - 0.06]
        order = np.argsort(np.arctan2(v[sel, 0], v[sel, 1] - np.interp(v[sel, 2], zs, cy)))
        P = v[sel][order]
        P = mk_geom.resample_polyline(P, max(60, int(S.arc_length(P, True)[-1] / 0.12)), closed=True)
        for _ in range(3):
            P = 0.5 * P + 0.25 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
        loc, nrm, _, _ = mk_blend.nearest(tree[0], P)
        nrm = nrm * np.sign(((P - np.stack([np.zeros(len(P)), np.interp(P[:, 2], zs, cy), P[:, 2]], 1)) * nrm)
                            .sum(1, keepdims=True))
        path = loc - nrm * BAND_THICK * 0.5
        pv, pt, puv, src = S.roll(path, nrm, PIPE_R + BAND_THICK * 0.5, PIPE_R, 8, closed=True)
        wv, Dv = _attach(path, v, w, D, tree)
        parts.append(Part("bandpipe%d" % k, STEM + "Gold", pv, pt, puv, "patch:gold", "gold", wv[src], Dv[src]))
    del nv
    return parts, center, (v, tt, w, D, tree), zs, cy


def _attach(points, gv, gw, gD, tree):
    loc, nrm, face, dist = mk_blend.nearest(tree[0], points)
    tri = tree[1][face]
    bc = mk_blend.barycentric(loc, gv[tri[:, 0]], gv[tri[:, 1]], gv[tri[:, 2]])
    w = np.einsum("nk,nkb->nb", bc, gw[tri])
    D = np.einsum("nk,nksd->nsd", bc, gD[tri])
    return w / np.maximum(w.sum(1, keepdims=True), 1e-9), D


def skirt_grid(proxy, layer, center):
    """The skirt's rest shape: rows from under the waistband to the hem, columns round the hips from the back
    centre. Returns the grid (rows x cols x 3), the contact mask, the row heights per column and the angles."""
    hem = mk_fit.sym_curve(HEM)
    flare = mk_fit.sym_curve(FLARE)
    th = np.pi + 2 * np.pi * np.arange(COLS) / COLS
    tha = np.abs(np.arctan2(np.sin(th), np.cos(th)))
    z_top = center(tha) - BAND_HALF + TUCK
    z_hem = hem(tha)
    n_rows = int(np.ceil((z_top - z_hem).max() / ROW_STEP)) + 1
    f = np.linspace(0, 1, n_rows)
    Z = z_top[None, :] + (z_hem - z_top)[None, :] * f[:, None]          # rows x cols
    zs_env = np.linspace(Z.min() - 0.5, Z.max() + 0.5, 140)
    cy_env = mk_fit.torso_axis(proxy, zs_env)
    cy_env = np.convolve(np.pad(cy_env, 6, mode="edge"), np.ones(13) / 13, mode="valid")
    R_env = envelope(proxy, layer, zs_env, th, cy_env)                # rows_env x cols
    # the real surface (first hit from the axis) for the top: the convex hull bridges the belly's hollow between the
    # hip bones, and the skirt's top would stand out of the waistband there
    O = np.stack([np.zeros(len(zs_env) * COLS), np.repeat(cy_env, COLS), np.repeat(zs_env, COLS)], 1)
    Dd = np.stack([np.tile(np.sin(th), len(zs_env)), np.tile(np.cos(th), len(zs_env)), np.zeros(len(O))], 1)
    _, _, _, dist = mk_blend.raycast(proxy.tree, O, Dd, 40.0)
    R_ray = np.where(np.isfinite(dist), dist, np.nan).reshape(len(zs_env), COLS)
    R_ray = np.where(np.isfinite(R_ray), np.minimum(R_ray, R_env), R_env)
    # smooth both along the height (slab membership made the hull jitter row by row) and round the ring
    for _ in range(3):
        for A in (R_env, R_ray):
            A[1:-1] = 0.25 * A[:-2] + 0.5 * A[1:-1] + 0.25 * A[2:]
            A[:] = 0.25 * np.roll(A, 1, 1) + 0.5 * A + 0.25 * np.roll(A, -1, 1)
    Renv = np.zeros_like(Z)
    Rray = np.zeros_like(Z)
    CY = np.interp(Z, zs_env, cy_env)
    for c in range(COLS):
        Renv[:, c] = np.interp(Z[:, c], zs_env, R_env[:, c])
        Rray[:, c] = np.interp(Z[:, c], zs_env, R_ray[:, c])
    # from the real surface under the waistband to the hull 2.5 units further down
    kb = np.clip((z_top[None, :] - Z) / 2.5, 0, 1)
    kb = kb * kb * (3 - 2 * kb)
    Renv = Rray * (1 - kb) + np.maximum(Renv, Rray) * kb
    drop = z_top[None, :] - Z
    # under the waistband (the TUCK) the cloth lies 0.26 off the body, inside the band (BAND_OFF 0.4); below it
    # the clearance opens to CLEAR over 0.6 units and on to the hem
    clear = CLEAR[0] + (CLEAR[1] - CLEAR[0]) * f[:, None] ** 0.6
    k_out = np.clip((drop - TUCK) / 0.6, 0, 1)
    clear = 0.26 + (clear - 0.26) * (k_out * k_out * (3 - 2 * k_out))
    r_top = Renv[0] + 0.26
    # the flare starts at the band's lower edge, not under it
    r_flare = r_top[None, :] + np.clip(drop - TUCK, 0, None) * flare(tha)[None, :]
    fold = FOLD_A * (f[:, None] ** 1.3) * np.cos(FOLDS * th)[None, :]
    want = Renv + clear
    R = smax(want, r_flare + fold, 0.5)
    contact = (want >= r_flare + fold - 0.08)
    contact[0] = True
    # tension along the cloth: no ripples where it alternates between touching and hanging
    for _ in range(30):
        sm = R.copy()
        sm[1:-1] = 0.5 * (R[:-2] + R[2:])
        R = np.maximum(R, sm)
    P = np.stack([np.sin(th)[None, :] * R, CY + np.cos(th)[None, :] * R, Z], -1)
    return P, contact, Z, th


def cloth_clearance(grid, D, body, sliders, layer, corpus, log=print):
    """The cloth grid's smallest distance to the skin (and to the briefs under it) over the reference and every body
    sample of the fit (mk_smp.min_clearance), rows x cols; computed on every other row and column and interpolated
    (round the ring across the seam)."""
    rows, cols = grid.shape[:2]
    sub_r = np.unique(np.r_[np.arange(0, rows, 2), rows - 1])
    sub_c = np.arange(0, cols, 2)
    R_, C_ = np.meshgrid(sub_r, sub_c, indexing="ij")
    idx = (R_ * cols + C_).ravel()
    flat_D = np.asarray(D).reshape((rows * cols,) + np.asarray(D).shape[1:])
    z0, z1 = grid[..., 2].min() - 3.0, grid[..., 2].max() + 2.0
    arm = body.mask_bones(("UpperArm", "Forearm", "Hand", "Clavicle", "Finger"))
    keep = (body.v[:, 2] > z0) & (body.v[:, 2] < z1) & (arm < 0.05)
    bv, bt, _, used = mk_geom.compact(body.v, body.t[keep[body.t].all(1)])
    bpos = [list(body.slider_names).index(s) if s in body.slider_names else -1 for s in sliders]
    bD = np.zeros((len(bv), len(sliders), 3), dtype=np.float32)
    for j, k in enumerate(bpos):
        if k >= 0:
            bD[:, j] = body.D[used, k]
    targets = [(bv, bt, bD, list(sliders))]
    if layer is not None:
        targets.append((layer.v, layer.t, layer.D, list(sliders)))
    samples = [vals for _, vals in (corpus or [])]
    cl = mk_smp.min_clearance(grid.reshape(-1, 3)[idx], flat_D[idx], list(sliders), targets, samples, log)
    S_ = cl.reshape(len(sub_r), len(sub_c))
    across = np.stack([np.interp(np.arange(cols), np.r_[sub_c, cols], np.r_[row, row[0]]) for row in S_])
    full = np.stack([np.interp(np.arange(rows), sub_r, across[:, c]) for c in range(cols)], 1)
    log("skirt: clearance to the body over %d bodies: %.2f..%.2f" % (len(samples) + 1, full.min(), full.max()))
    return full


def collider(grid, chain_w, release_min, cols_n=2 * CHAINS):
    rows, cols = grid.shape[:2]
    rows_at = np.linspace(release_min + 0.35 * (rows - 1 - release_min) / SEGS, rows - 1, 3 * SEGS)
    cols_at = np.arange(cols_n) * cols / cols_n
    R_, C_ = np.meshgrid(rows_at, cols_at, indexing="ij")
    rf, cf = R_.ravel(), C_.ravel()
    r0 = np.floor(rf).astype(int).clip(0, rows - 1)
    r1 = (r0 + 1).clip(0, rows - 1)
    c0 = np.floor(cf).astype(int) % cols
    c1 = (c0 + 1) % cols
    fr, fc = (rf - r0)[:, None], (cf - np.floor(cf))[:, None]
    v = (grid[r0, c0] * (1 - fr) * (1 - fc) + grid[r1, c0] * fr * (1 - fc) + grid[r0, c1] * (1 - fr) * fc +
         grid[r1, c1] * fr * fc)
    t = mk_geom.grid_tris(len(rows_at), cols_n, wrap=True)
    _, Wc = chain_w(rf, cf)
    return v, t, Wc, r0, c0


def build(body, proxy, log=print, corpus=None):
    import piece_briefs
    import piece_loincloth as LC
    layer = None
    try:
        layer = LC.briefs_layer(body, proxy)
    except Exception as exc:          # the skirt can be shaped without the briefs (development)
        log("skirt: no briefs layer (%s)" % exc)
    parts, center, band, zs, cy = waistband(proxy, layer)
    log("skirt: waistband")
    grid, contact, Z, th = skirt_grid(proxy, layer, center)
    rows, cols = grid.shape[:2]
    pts = grid.reshape(-1, 3)
    t = mk_geom.grid_tris(rows, cols, wrap=True)
    # outward winding
    fn = mk_geom.face_normals(pts, t)
    cen = pts[t].mean(1)
    radial = cen.copy()
    radial[:, 1] -= np.interp(cen[:, 2], zs, cy) if len(zs) else 0
    radial[:, 2] = 0
    if (fn * radial).sum() < 0:
        t = t[:, ::-1].copy()
    pairs = mk_geom.neighbor_pairs(t, len(pts))
    fixed = np.zeros(len(pts), dtype=bool)
    fixed[:cols] = True
    pts = mk_geom.taubin(pts, pairs, iters=30, fixed=fixed)
    pts = mk_fit.push_out(pts, proxy, CLEAR[0] * 0.9, iters=2)
    grid = pts.reshape(rows, cols, 3)
    log("skirt: %d rows x %d columns, %d of %d grid points lying on the body" % (rows, cols, contact.sum(),
                                                                                contact.size))
    # weights and slider data of the skin under the cloth (the thighs' share to the pelvis), then the hanging cloth
    # from the last row lying on the body (ev_shapes.panel_bind, here round the whole ring)
    gb = W.garment_bones(proxy.bones)
    bpx = W.bridged_proxy(proxy)
    loc, nrm, face, dist = mk_blend.nearest(bpx.tree, pts)
    tri = bpx.t[face]
    bc = mk_blend.barycentric(loc, bpx.v[tri[:, 0]], bpx.v[tri[:, 1]], bpx.v[tri[:, 2]])
    Wb = np.einsum("nk,nkb->nb", bc, (bpx.w * gb[None, :])[tri])
    D = np.einsum("nk,nksd->nsd", bc, bpx.D[tri])
    thighs = np.array(["Thigh" in b or "Calf" in b for b in proxy.bones])
    pelvis_b = list(proxy.bones).index("NPC Pelvis [Pelv]")
    Wb = mk_fit.blend_midline(Wb, proxy.bones, pts[:, 0], 1.5)
    Wg = Wb.reshape(rows, cols, -1)
    Dg = D.reshape(rows, cols, D.shape[1], 3)
    top = np.cumprod(contact, axis=0).astype(bool)
    D = LC.grid_fill(Dg.reshape(rows, cols, -1), ~top).reshape(D.shape).astype(np.float32)
    # in front of the body (and the briefs) under every slider, pushed along the cloth's own outward normals
    pn = mk_geom.vertex_normals(pts, t)
    D = mk_fit.garment_conform(pts, D, proxy, slack_margin=0.6, normals=pn, smooth_tris=t, smooth_iters=120,
                               along_normals=True)
    if layer is not None:
        D = mk_fit.garment_conform(pts, D, layer, slack_margin=0.5, normals=pn, smooth_tris=t, smooth_iters=120,
                                   along_normals=True)
    # the physics' share of every grid point: none where any body of the fit comes within FREE[0] of the cloth
    clear = cloth_clearance(pts.reshape(rows, cols, 3), D, body, list(proxy.slider_names), layer, corpus, log)
    Kg = mk_smp.physics_share(clear, FREE, STEP_FREE)
    Pg = np.maximum(mk_smp.physics_share(clear, PELVIS, STEP), Kg)
    log("skirt: physics on %.0f%% of the cloth (all of it on %.0f%%); the freed cloth's clearance >= %.2f"
        % (100 * (Kg > 0.01).mean(), 100 * (Kg > 0.99).mean(), clear[Kg > 0.01].min() if (Kg > 0.01).any() else 0))
    # weights: the cloth near the skin (under any body sample) keeps the skin's own weights under it, thighs included:
    # it moves with the hips and the hip creases as the briefs under it do (pelvis-only cloth there let the briefs
    # and the thighs through when a leg lifted: up to 2.5 in the walk). As it hangs free (the physics' share grows) it
    # takes the weights of the row above instead (no thigh bending the hanging cloth) and its thighs' share goes to
    # the pelvis; t2p, that share, goes to the 3BA version
    # the skin's weights under the cloth smoothed over the grid first (round the ring and down it): the nearest skin
    # point of cloth standing off the body jumps between the thigh and the hip (edges with 0.55 of a bone's weight
    # on one end and not the other)
    Wg = Wg.copy()
    for _ in range(10):
        Wg[1:-1] = 0.25 * Wg[:-2] + 0.5 * Wg[1:-1] + 0.25 * Wg[2:]
        Wg = 0.25 * np.roll(Wg, 1, 1) + 0.5 * Wg + 0.25 * np.roll(Wg, -1, 1)
    for r in range(1, rows):
        h = Pg[r][:, None]
        Wg[r] = Wg[r] * (1.0 - h) + Wg[r - 1] * h
    Wb = Wg.reshape(len(pts), -1)
    # cloth off the skin under every body goes over to the pelvis alone (PELVIS) before the physics comes in (FREE):
    # with the thighs and the buttocks still on it as well as two chains' bones, a vertex needed six bones, and cutting
    # them to four tore steps into the weights
    t2p = Pg.ravel().copy()
    others = np.arange(Wb.shape[1]) != pelvis_b
    Wb[:, pelvis_b] += t2p * Wb[:, others].sum(1)
    Wb[:, others] *= (1.0 - t2p)[:, None]
    Wb /= np.maximum(Wb.sum(1, keepdims=True), 1e-9)
    del thighs
    chain_cols = [int(round((j + 0.5) * cols / CHAINS)) % cols for j in range(CHAINS)]
    held = Kg <= 0.01
    chains, chain_w = ring_rig(grid, held, chain_cols, SEGS, PREFIX)
    rr, cc = np.divmod(np.arange(rows * cols), cols)
    _, Wc = chain_w(rr.astype(float), cc.astype(float))
    K = Kg.ravel()
    bones = list(proxy.bones) + [n for ch in chains for n in ch.names]
    Wt = np.concatenate([Wb * (1 - K)[:, None], Wc * K[:, None]], 1)
    pelvis = bones.index("NPC Pelvis [Pelv]")
    for k, b in enumerate(bones):
        if b.endswith(" 00"):
            Wt[:, pelvis] += Wt[:, k]
            Wt[:, k] = 0.0
    # near full physics the last of the skin part goes over to the chains (two chains' two segments already fill the
    # four bones a vertex may have: the pelvis' small share was cut at one vertex and kept at the next, 0.3 of a bone
    # across an edge); this cloth is two units or more off every body
    nb = len(proxy.bones)
    f = np.clip((K - 0.7) / 0.25, 0, 1)
    f = f * f * (3 - 2 * f)
    body_part, chain_part = Wt[:, :nb].sum(1), Wt[:, nb:].sum(1)
    grow = np.where(chain_part > 1e-9, (chain_part + body_part * f) / np.maximum(chain_part, 1e-9), 1.0)
    Wt[:, nb:] *= grow[:, None]
    Wt[:, :nb] *= np.where(chain_part > 1e-9, 1.0 - f, 1.0)[:, None]
    Wt, rep = mk_fit.limit_influences(Wt, t)
    log("skirt weights: cut %.3f -> %.3f, largest jump across an edge %.3f"
        % (rep["cut_before"], rep["cut_after"], mk_fit.edge_jumps(Wt, t).max()))
    # the texture seam down the back (column 0), normals of the closed ring for both sides of it
    nrm_closed = mk_geom.vertex_normals(pts, t)
    g = grid
    ring = np.linalg.norm(np.diff(np.concatenate([g, g[:, :1]], 1), axis=1), axis=2)
    S_ = np.concatenate([np.zeros((rows, 1)), np.cumsum(ring, 1)[:, :-1]], 1).ravel()
    attrs = {"S": S_, "row": rr.astype(float), "col": cc.astype(float), "nx": nrm_closed[:, 0],
             "ny": nrm_closed[:, 1], "nz": nrm_closed[:, 2], "seamfix": np.zeros(len(pts))}
    first = np.arange(rows) * cols
    nb_all = len(pts)
    p2, t2, a2 = mk_geom.open_ring_seam(pts, t, first, attrs, "S", np.cumsum(ring, 1)[:, -1])
    W2 = np.vstack([Wt, Wt[first]])
    D2 = np.concatenate([D, D[first]])
    n2 = mk_geom.normalize(np.stack([a2["nx"], a2["ny"], a2["nz"]], 1))
    uv = mk_blend.unwrap(p2, t2)
    sk = solid_parts("skirt", STEM, p2, t2, uv, W2, D2, THICK, ("skirt", "patch:lining", "patch:edge"),
                     ("velvet", "lining", "edge"), rim_segments=2, normals=n2,
                     attrs={"t2p": np.concatenate([t2p, t2p[first]]),
                            "row": np.concatenate([rr, rr[first]]).astype(float),
                            "col": np.concatenate([cc, cc[first]]).astype(float),
                            "phys": np.concatenate([K, K[first]])})
    for p in sk:
        p.bones = bones
    parts += sk
    del nb_all
    # the fur hem: round the last row, swinging with it
    hem_idx = (rows - 1) * cols + np.arange(cols)
    hp = pts[hem_idx]
    hn = mk_geom.normalize(nrm_closed[hem_idx] * np.array([1, 1, 0.3]))
    centre = hp + hn * (FUR_R[0] - THICK * 0.5) - np.array([0, 0, 0.15])
    for p, src in S.fur_trim("fur_hem", STEM + "Fur", centre, hn, FUR_R[0], FUR_R[1], closed=True, island="fur_skirt"):
        p.w = Wt[hem_idx][src]
        p.D = D[hem_idx][src]
        p.bones = bones
        parts.append(p)
    # the bow on the left hip: on the waistband, with a jingle bell and a holly sprig
    bv_, bt_, bw_, bD_, btree = band
    th0 = -1.05            # toward -x: the character's left (x < 0)
    dvec = np.array([np.sin(th0), np.cos(th0), 0.0])
    zc = float(center(np.array([abs(th0)]))[0])
    o = np.array([0.0, float(np.interp(zc, zs, cy)), zc])
    loc, nrm, _, dist = mk_blend.raycast(btree[0], (o + dvec * 30)[None], -dvec[None], 40.0)
    n0 = mk_geom.normalize(nrm[0] * np.sign(np.dot(nrm[0], dvec)))
    c = loc[0] + n0 * 0.12
    wv, Dv = _attach(c[None], bv_, bw_, bD_, btree)
    for name, v_, t_, uv_ in S.bow(c, n0, np.array([0, 0, 1.0]), width=2.6, ribbon_w=0.56, tails=2.6):
        parts.append(S.rigid("hipbow_" + name, STEM + "Satin", v_, t_, uv_, "satin_skirt", "satin", wv[0], Dv[0]))
    for name, v_, t_, uv_, mat in S.holly(c + n0 * 0.25 + np.array([0, 0, 0.55]), n0, np.array([0, 0, 1.0]),
                                         size=0.85):
        parts.append(S.rigid("hipholly_" + name, STEM + "Gold", v_, t_, uv_, "patch:" + mat, mat, wv[0], Dv[0]))
    bc_ = c + n0 * 0.28 - np.array([0, 0, 1.05])
    for name, v_, t_, uv_, mat in S.bell(bc_, n0, np.array([0, 0, 1.0]), radius=0.42):
        isl = "patch:bellinside" if mat == "bellinside" else "patch:gold"
        parts.append(S.rigid("hipbell_" + name, STEM + "Gold", v_, t_, uv_, isl, mat, wv[0], Dv[0]))
    # physics: the collider (coarse hanging cloth) and the body it collides with
    release_min = min(int(np.nonzero(~held[:, c_])[0][0]) if (~held[:, c_]).any() else rows - 2
                      for c_ in chain_cols)
    cv, ct, cW, r0, c0 = collider(grid, chain_w, release_min)
    nrmc = nrm_closed[r0 * cols + c0]
    cv = cv - nrmc * 0.05
    col = Part("collider", "SB_PhysCloth", cv, ct, np.stack([cv[:, 0], cv[:, 2]], 1), "patch:edge", "collision",
               np.concatenate([np.zeros((len(cv), len(proxy.bones))), cW], 1), D[r0 * cols + c0])
    col.bones = bones
    pbody = LC.collision_body(proxy, 28.0, 80.0)
    pbody.shape = "SB_PhysBody"
    for p in parts:
        if getattr(p, "bones", None) is None or len(p.bones) != p.w.shape[1]:
            p.bones = list(proxy.bones)
        p.sliders = list(proxy.slider_names)
        if p.mat in ("gold", "bellinside", "holly", "berry"):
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
    col.sliders = list(proxy.slider_names)
    pbody.sliders = list(proxy.slider_names)
    parts += [col, pbody]
    skel = LC.skeleton()
    glob = {n: skel[n] for n in mk_smp.SKELETON_CHAIN}
    hierarchy = [(mk_smp.SKELETON_CHAIN[i], mk_smp.SKELETON_CHAIN[i - 1] if i else None)
                 for i in range(len(mk_smp.SKELETON_CHAIN))]
    for ch in chains:
        for n, m in zip(ch.names, ch.mats):
            glob[n] = m
        hierarchy += ch.hierarchy()
    kinematic = list(dict.fromkeys(pbody.bones))
    xml = mk_smp.system_xml(kinematic, chains, "SB_PhysBody", "SB_PhysCloth", **PHYSICS)
    xml = xml.replace("Tinesh's Sun Dancer: cloth panels", "Tinesh's Saturalia Belle: the skirt")
    log("skirt: %d parts, %d chains of %d bones" % (len(parts), len(chains), SEGS + 1))
    return {"parts": parts, "fx": {"globals": glob, "hierarchy": hierarchy, "xml": xml, "chains": chains}}
