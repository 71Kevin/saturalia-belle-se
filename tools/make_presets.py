"""Makes the two optional body presets, "TineshBody Belle - UBE" and "TineshBody Belle - CBBE 3BA" (runs in Blender).

  blender --background --factory-startup --python tools/make_presets.py -- <work> <out_dir> [<target presets xml>]

The silhouette: the author's own TineshBody preset (UBE, read from <target presets xml>; by default the installed
"Tinesh presets.xml") with a little more of an hourglass for this outfit's bustier and low briefs: the waist drawn in
(3.5%), the hips and seat a little fuller (2.5%), the bust and everything else as they are. Each preset is FITTED to
that silhouette: a chosen set of shape sliders (no detail sliders for nipples or genitals) solved by bounded least
squares on the reference body, with the Hollow Lantern presets' two rules enforced during the fit (the breasts never
cross the middle of the cleavage, the inner thighs never overlap), then rounded to whole slider values. No slider
value is copied from any preset.
- UBE: on UBE's own body and slider set ("UBE SE 2.0 Release Body"; the public reference, no add-on sliders).
- CBBE 3BA: the same silhouette carried onto the 3BA body with UBE's conversion reference ("3BA to UBE 2.0": UBE's
  topology with the 3BA body as its base), fitted with CBBE 3BA's sliders ("CBBE 3BBB Body Amazing").
Both keep one shape at every weight (as TineshBody does)."""
import os
import pickle
import re
import sys

import numpy as np

TOOLS = os.path.dirname(os.path.abspath(__file__))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))
import mk_blend  # noqa: E402
import mk_bs  # noqa: E402
import mk_fit  # noqa: E402
import mk_nif  # noqa: E402
import mk_paths  # noqa: E402
import mk_preset  # noqa: E402

UBE_SET = "UBE SE 2.0 Release Body"
SET_3BA = "CBBE 3BBB Body Amazing"
GROUPS_UBE = ("UBE", "Saturalia Belle")
GROUPS_3BA = ("CBBE", "3BA", "3BBB", "CBBE Bodies", "Saturalia Belle")
WAIST = (0.965, 72.0, 78.0, 86.0, 92.0)     # factor, from-z (falloff start), full from, full to, falloff end
HIPS = (1.025, 58.0, 63.0, 72.0, 76.0)
SKIP = ("Nipple", "Areola", "Labia", "Vagina", "Clit", "Anus", "Anal", "Pussy", "Penis", "Innie", "Cutepuffyness",
        "CBPC", "Normals_recalc", "Nyl2", "UV_fix", "Flex", "ArmBending", "Pregnancy", "crease", "Crease",
        "Fantasy", "lewd", "Hentai", "Necoco", "__HEAD", "Manly", "Trap", "Zero", "Skinny", "TBD", "Shy_",
        "Smol", "FFXIV", "Amazon", "MuscularBoobs", "Belly_button", "Navel", "Juicy", "Peachy", "Donaught",
        "SquarePeg", "Venus", "FitnessDetails", "Abs", "abs", "Muscl", "Rectus", "Vastus", "Hamstring",
        "Illotibial", "Trapezius", "Deltoid", "Biceps", "Triceps", "Pectoral", "Lats", "Spine", "Scapula",
        "Sacral", "Trochanter", "Gluteus", "Folds", "Asymmetry", "Aponeurosis", "Costal", "External",
        "Prominence", "Definition", "Knee", "Bowed", "Shin_Forward", "Clavicle")
BASIS_3BA = (
    "Breasts", "BreastsSmall", "BreastsNewSH", "BreastGravity2", "BreastPerkiness", "BreastHeight", "BreastWidth",
    "BreastCleavage", "BreastsTogether", "BreastTopSlope", "BreastFlatness", "BreastSideShape", "PushUp",
    "BigTorso", "ChestDepth", "ChestWidth", "Waist", "WaistHeight", "WideWaistLine", "ChubbyWaist", "Belly",
    "BigBelly", "TummyTuck", "BackArch", "Back", "ShoulderWidth", "ShoulderSmooth", "ShoulderTweak",
    "Arms", "ChubbyArms", "RibsProminance", "Hips", "HipBone", "HipForward", "HipUpperWidth", "HipCarved",
    "HipNarrow_v2", "Butt", "BigButt", "ButtClassic", "ButtShape2", "RoundAss", "AppleCheeks", "ButtSmall",
    "ChubbyButt", "ButtSaggy_v2", "ButtCrack", "Groin", "Thighs", "SlimThighs",
    "ThighOutsideThicc_v2", "ThighInsideThicc_v2", "ThighFBThicc_v2", "ChubbyLegs", "LegsThin", "KneeHeight",
    "KneeShape", "CalfSize", "CalfSmooth", "LegSpread_v2", "CrotchGap",
)


def smooth_band(z, a, b, c, d):
    k = np.zeros_like(z)
    up = (z >= a) & (z < b)
    k[up] = (z[up] - a) / (b - a)
    k[(z >= b) & (z <= c)] = 1.0
    dn = (z > c) & (z <= d)
    k[dn] = (d - z[dn]) / (d - c)
    return k * k * (3 - 2 * k)


def hourglass(v, w_arm):
    """The Belle's tweak on a shape: horizontal distances from the torso's axis scaled in the waist and hip bands
    (the arms left alone)."""
    out = v.copy()
    z = v[:, 2]
    mid = (np.abs(v[:, 0]) < 4.0)
    for factor, a, b, c, d in (WAIST, HIPS):
        k = smooth_band(z, a, b, c, d) * (1 - np.clip(w_arm, 0, 1))
        if not k.any():
            continue
        # axis: the middle of the slab's depth at each height
        zs = np.arange(a - 1, d + 1.01, 0.5)
        cy = []
        for zz in zs:
            m = mid & (np.abs(z - zz) < 0.4)
            cy.append(0.5 * (v[m, 1].min() + v[m, 1].max()) if m.sum() > 3 else np.nan)
        cy = np.array(cy)
        good = np.isfinite(cy)
        cyz = np.interp(z, zs[good], cy[good])
        s = 1.0 + (factor - 1.0) * k
        out[:, 0] = v[:, 0] * s
        out[:, 1] = cyz + (v[:, 1] - cyz) * s
        v = out.copy()
    return out


def regions(v):
    w = np.ones(len(v))
    crotch = (np.abs(v[:, 0]) < 2.6) & (v[:, 2] > 58) & (v[:, 2] < 70)
    w[crotch] = 0.15
    w[np.abs(v[:, 0]) > 16] = 0.5
    return w


GAPS = {"ube": (0.0, 0.1), "3ba": (0.18, 0.25)}   # breasts, inner thighs: least distance from the middle (UBE's
#                                                  cleavage floor lies on the middle by design: there the rule is
#                                                  only that the breasts never pass it)
BODY_KIND = ["ube"]


def crossing_rows(v, vals, D, B, breast_z, ids=False):
    """Linear rows keeping the left breast and the left inner thigh on their side of the middle (x < -gap).
    ids: also return the vertices and their limits (to rebuild the rows on another set of sliders)."""
    rows, rhs, verts = [], [], []
    gb, gt = GAPS[BODY_KIND[0]]
    zones = [((v[:, 0] < -0.05) & (v[:, 0] > -3.2) & (v[:, 2] > breast_z[0]) & (v[:, 2] < breast_z[1]) &
              (v[:, 1] > 3), gb),
             ((v[:, 0] < -0.05) & (v[:, 0] > -4.5) & (v[:, 2] > 48) & (v[:, 2] < 64) & (np.abs(v[:, 1]) < 4.5), gt)]
    for sel, gap in zones:
        idx = np.nonzero(sel)[0]
        x = v[idx, 0] + D[idx][:, B, 0] @ vals
        bad = idx[x > -gap]
        for i in bad:
            rows.append(D[i, B, 0])
            rhs.append(-gap - v[i, 0])
            verts.append((i, -gap - v[i, 0]))
    if ids:
        return np.array(rows), np.array(rhs), verts
    return np.array(rows), np.array(rhs)


def bounded_solve(M, y, lo, hi, iters=40):
    free = np.ones(len(y), dtype=bool)
    x = np.zeros(len(y))
    for _ in range(iters):
        rhs = y - M[:, ~free] @ x[~free]
        x[free] = np.linalg.solve(M[np.ix_(free, free)], rhs[free])
        out = free & ((x < lo) | (x > hi))
        if not out.any():
            break
        x[out] = np.clip(x, lo, hi)[out]
        free &= ~out
    return x


def fit(v, D, target, W, B, lo, hi, breast_z, lam=0.003, mu=300.0, rounds=30, start=()):
    """start: (vertex, limit) constraints carried over from an earlier pass (rebuilt on these sliders). Returns the
    slider values and every constraint used."""
    A = (np.sqrt(W)[:, None, None] * D[:, B, :]).transpose(0, 2, 1).reshape(-1, len(B))
    b = (np.sqrt(W)[:, None] * target).reshape(-1)
    AtA = A.T @ A + lam * np.eye(len(B)) * len(v)
    Atb = A.T @ b
    cons = list(start)
    EA = np.array([D[i, B, 0] for i, _ in cons]).reshape(-1, len(B))
    Eb = np.array([r - 0.03 for _, r in cons])
    x = bounded_solve(AtA + mu * EA.T @ EA, Atb + mu * EA.T @ Eb, lo, hi) if cons else bounded_solve(AtA, Atb, lo, hi)
    for _ in range(rounds):
        R, r, verts = crossing_rows(v, x, D, B, breast_z, ids=True)
        if len(R) == 0:
            break
        # rows a little past the limit, so the solution lands on the right side
        EA, Eb = np.vstack([EA, R]), np.concatenate([Eb, r - 0.03])
        cons += verts
        x = bounded_solve(AtA + mu * EA.T @ EA, Atb + mu * EA.T @ Eb, lo, hi)
    return x, cons


def solve(body, target, basis, breast_z, limits):
    """Two passes: all of the basis, then only the sliders that matter (|x| >= 0.06), refitted."""
    names = body.slider_names
    D = body.D.astype(np.float64)
    W = regions(body.v)
    B = [names.index(n) for n in basis]
    lo = np.array([limits(names[j])[0] for j in B])
    hi = np.array([limits(names[j])[1] for j in B])
    x, cons = fit(body.v, D, target, W, B, lo, hi, breast_z)
    keep = [k for k in range(len(B)) if abs(x[k]) >= 0.06]
    B2 = [B[k] for k in keep]
    x2, _ = fit(body.v, D, target, W, B2, lo[keep], hi[keep], breast_z, start=cons)
    got = np.einsum("k,nkd->nd", x2, D[:, B2, :])
    err = np.linalg.norm(got - target, axis=1)
    rms = np.sqrt((err ** 2 * W).sum() / W.sum())
    # crossing check on the result: vertices closer to the middle than the rule's gap, and how many of them pass the
    # middle itself (real crossings: the left side on the right)
    R, _ = crossing_rows(body.v, x2, D, B2, breast_z)
    left = body.v[:, 0] < -0.05
    zone = left & (((body.v[:, 2] > breast_z[0]) & (body.v[:, 2] < breast_z[1]) & (body.v[:, 1] > 3)) |
                   ((body.v[:, 2] > 48) & (body.v[:, 2] < 64) & (np.abs(body.v[:, 1]) < 4.5)))
    xs = body.v[zone, 0] + got[zone, 0]
    real = int((xs > 0).sum())
    base_close = int((body.v[zone, 0] > -GAPS[BODY_KIND[0]][0]).sum())
    print("   %s: %d inside the gap (the base body has %d there), %d past the middle, closest %.3f"
          % (BODY_KIND[0], len(R), base_close, real, xs.max()))
    return {names[j]: float(val) for j, val in zip(B2, x2)}, rms, float(np.percentile(err, 95)), real


def preset_xml(name, set_name, groups, attrs, values):
    lines = []
    for n in sorted(values, key=str.lower):
        a = attrs[n]
        applied = values[n]
        pv = int(round((1.0 - applied if a.get("invert") == "true" else applied) * 100))
        for size in ("small", "big"):
            default = int(round(float(a.get(size, 0))))
            if pv != default:
                lines.append('        <SetSlider name="%s" size="%s" value="%d"/>' % (n, size, pv))
    body = ['    <Preset name="%s" set="%s">' % (name, set_name)]
    body += ['        <Group name="%s"/>' % g for g in groups]
    body += lines + ["    </Preset>"]
    return '<?xml version="1.0" encoding="UTF-8"?>\n<SliderPresets>\n' + "\n".join(body) + "\n</SliderPresets>\n"


def main(work, out_dir, target_xml):
    os.makedirs(out_dir, exist_ok=True)
    report = []
    # ---- UBE
    ube = mk_fit.Body(pickle.load(open(os.path.join(work, "ref_ube", "body.pkl"), "rb")))
    attrs_u = {a["name"]: a for a in ube.slider_attrs}
    _, tvals = mk_preset.read_preset(target_xml, "TineshBody")
    sv = mk_preset.slider_values(ube.slider_attrs, tvals, 1.0)
    s = np.array([sv.get(n, 0.0) for n in ube.slider_names])
    base_t = ube.v + np.einsum("j,njd->nd", s, ube.D.astype(np.float64))
    w_arm = ube.mask_bones(("UpperArm", "Forearm", "Hand", "Clavicle", "Finger"))
    belle_u = hourglass(base_t, w_arm)
    target_u = belle_u - ube.v
    basis_u = [n for n in ube.slider_names if not any(k in n for k in SKIP)]

    def lim_u(n):
        return (-1.0, 2.0)
    BODY_KIND[0] = "ube"
    vals_u, rms, p95, cross = solve(ube, target_u, basis_u, (88, 101), lim_u)
    report.append("TineshBody Belle - UBE: %d of %d basis sliders, rms dev %.3f, p95 %.3f, crossing rows %d"
                  % (len(vals_u), len(basis_u), rms, p95, cross))
    xml = preset_xml("TineshBody Belle - UBE", UBE_SET, GROUPS_UBE, attrs_u, vals_u)
    with open(os.path.join(out_dir, "TineshBody Belle - UBE.xml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(xml)
    # ---- CBBE 3BA: the UBE silhouette carried onto the 3BA body
    ref3 = pickle.load(open(os.path.join(work, "ref_3ba", "body.pkl"), "rb"))
    b3 = mk_fit.Body(ref3, shape_names=("3BA",))
    attrs_3 = {a["name"]: a for a in b3.slider_attrs}
    conv = os.path.join(work, "refs", "ube_convref", "3BA to UBE 2.0")
    nif = mk_nif.NifFile(conv + ".nif")
    sh = [mk_nif.read_shape(x) for x in nif.shapes if x.name == "3BA to UBE"][0]
    idx, d = mk_bs.read_osd(conv + ".osd")["3BA to UBE3ba"]
    p3 = np.asarray(sh["v"], dtype=np.float64)          # the reference in 3BA's shape (UBE's topology)
    pu = p3.copy()
    pu[idx] += d                                        # ... and in UBE's
    t = np.asarray(sh["t"])
    # the Belle displacement at every point of the reference (UBE's body under it)
    loc, _, face, _ = mk_blend.nearest(ube.tree, pu)
    tri = ube.t[face]
    bc = mk_blend.barycentric(loc, ube.v[tri[:, 0]], ube.v[tri[:, 1]], ube.v[tri[:, 2]])
    belle_at_ref = np.einsum("nk,nkd->nd", bc, belle_u[tri]) + (pu - loc)
    # every 3BA vertex: its place on the reference's 3BA shape -> the Belle position there
    loc3, _, face3, _ = mk_blend.nearest(mk_blend.bvh(p3, t), b3.v)
    tri3 = t[face3]
    bc3 = mk_blend.barycentric(loc3, p3[tri3[:, 0]], p3[tri3[:, 1]], p3[tri3[:, 2]])
    target3_pos = np.einsum("nk,nkd->nd", bc3, belle_at_ref[tri3]) + (b3.v - loc3)
    target_3 = target3_pos - b3.v
    basis_3 = [n for n in BASIS_3BA if n in b3.slider_names]
    aux = ("Groin", "LegSpread_v2", "ThighInsideThicc_v2", "CrotchGap", "HipForward", "ButtCrack", "BreastsSmall",
           "BreastTopSlope", "BreastHeight", "BreastWidth", "BreastFlatness", "Arms", "ChestDepth", "Back", "HipBone",
           "HipCarved", "HipNarrow_v2", "LegsThin", "SlimThighs")

    def lim_3(n):
        return (-0.5, 0.8) if n in aux else (-1.0, 2.0)
    BODY_KIND[0] = "3ba"
    vals_3, rms3, p953, cross3 = solve(b3, target_3, basis_3, (88, 99), lim_3)
    report.append("TineshBody Belle - CBBE 3BA: %d of %d basis sliders, rms dev %.3f, p95 %.3f, crossing rows %d"
                  % (len(vals_3), len(basis_3), rms3, p953, cross3))
    xml3 = preset_xml("TineshBody Belle - CBBE 3BA", SET_3BA, GROUPS_3BA, attrs_3, vals_3)
    with open(os.path.join(out_dir, "TineshBody Belle - CBBE 3BA.xml"), "w", encoding="utf-8", newline="\n") as f:
        f.write(xml3)
    # how close the 3BA preset comes to the UBE preset's silhouette (cross-body check, in units)
    print("\n".join(report))
    with open(os.path.join(out_dir, "..", "..", "..", "fit_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    tx = argv[2] if len(argv) > 2 else os.path.join(mk_paths.install_folder("bodyslide_output_ube"),
                                                    "CalienteTools", "BodySlide", "SliderPresets", "Tinesh presets.xml")
    main(argv[0], argv[1], tx)
