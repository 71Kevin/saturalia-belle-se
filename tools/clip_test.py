"""Clipping test of the built outfit (runs inside Blender for the ray casts).

  blender -b --factory-startup --python tools/clip_test.py -- <work> <out_data> <report_dir> [--quick] [--static]

Reads exactly what BodySlide reads (ShapeData NIF + OSD of every project), applies each test preset at weight 0
and 100 to the garments and to the skin (the Bodice's own trimmed body for the Bodice, the full body for the other
pieces, the head too for the Choker), and counts skin vertices that end up outside a garment that covers them in the
reference shape ("pokes"), with their depth. Then the same in animation poses (walk, run, sprint, sneak, sitting; HKX
read by tools/lib/hkx_anim.py) with linear blend skinning (the arms' twist bones posed with their parents, see
twist_parent). Garment-on-garment checks: the skirt over the briefs, the capelet over the bodice and over the sleeves.
The skirt's cloth on physics chains is left out of the pose test (in game the physics moves it out of the way).

MK_BODY=3ba (with MK_REF=ref_3ba) reads the CBBE 3BA projects ("Saturalia Belle 3BA") and tests them on the
outfit's CBBE 3BA preset, BodySlide's CBBE Curvy and zeroed sliders (presets read from the mods folder)."""
import json
import os
import pickle
import sys
import time

import numpy as np

TOOLS = os.path.dirname(os.path.abspath(__file__))
for sub in ("lib", "pieces"):
    sys.path.insert(0, os.path.join(TOOLS, sub))
import mk_blend  # noqa: E402
import mk_bs  # noqa: E402
import mk_fit  # noqa: E402
import mk_geom  # noqa: E402
import mk_nif  # noqa: E402
import mk_preset  # noqa: E402
import mk_testpresets  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:]
WORK, DATA, OUT = argv[0], argv[1], argv[2]
QUICK = "--quick" in argv
BODY = os.environ.get("MK_BODY", "ube")
SD = os.path.join(DATA, "CalienteTools", "BodySlide", "ShapeData",
                  "Saturalia Belle 3BA" if BODY == "3ba" else "Saturalia Belle")
SKIN = ("3BA", "3BA_Vagina", "3BA_Anus") if BODY == "3ba" else ("BaseShape",)
STEMS = ("Bodice", "Skirt", "Briefs", "Capelet", "Sleeves", "Stockings", "Choker")
CHAIN = "SB "            # the skirt's physics chain bones ("SB Skirt ...")
PRESETS = mk_testpresets.TEST_PRESETS     # tools/presets.local.json, else UBE's zeroed sliders
# MK_BODY=3ba: CBBE/3BA presets read from the mods folder (the outfit's own preset, BodySlide's CBBE Curvy), if there
PRESETS_3BA = ["TineshBody Belle - CBBE 3BA", "CBBE Curvy", mk_testpresets.ZEROED]
ANIMS = [("mt_walkforward", 6), ("mt_runforward", 4), ("mt_sprintforward", 3), ("sneak_idle", 2),
         ("chair_idle", 3)]
POKE_MIN = 0.05
REF_NAME = os.environ.get("MK_REF", "ref")    # "ref_ube" for the public packages, "ref_3ba" with MK_BODY=3ba
t0 = time.time()


def log(m):
    print("[%6.1fs] %s" % (time.time() - t0, m), flush=True)


class Shape:
    def __init__(self, sh, diffs):
        self.name = sh["name"]
        self.v = np.asarray(sh["v"], dtype=np.float64)
        self.t = np.asarray(sh["t"])
        self.bones = sh["bones"]
        self.w = np.asarray(sh["w"])
        self.diffs = diffs
        # weight on the cloth physics bones (SMP chains): that cloth is moved by the physics in game
        ev = [j for j, b in enumerate(self.bones) if b.startswith(CHAIN)]
        self.dyn = self.w[:, ev].sum(1) if ev else np.zeros(len(self.v))

    def static_tris(self):
        """Triangles not moved by the cloth physics (the pose test skins with the skeleton only)."""
        return self.t[~(self.dyn[self.t] > 0.5).all(1)]

    def morphed(self, vals):
        v = self.v.copy()
        for s, (idx, d) in self.diffs.items():
            x = vals.get(s, 0.0)
            if x:
                v[idx] += d * x
        return v


def worn(name):
    """The shapes a test looks at: no linings (inside the velvet), fur shells (alpha cards over the fur rolls),
    physics proxies or the body's own skin."""
    return not (name.endswith("Lining") or name.endswith("FurShell") or name.startswith("SB_") or name in SKIN)


def load_project(stem):
    nif = mk_nif.NifFile(os.path.join(SD, stem + ".nif"))
    osd = mk_bs.read_osd(os.path.join(SD, stem + ".osd"))
    shapes = {}
    for s in nif.shapes:
        sh = mk_nif.read_shape(s)
        pre = sh["name"]
        diffs = {k[len(pre):]: v for k, v in osd.items() if k.startswith(pre)}
        shapes[pre] = Shape(sh, diffs)
    # longest shape-name prefix wins (Bodice vs BodiceFur / BodiceFurShell)
    for a in shapes:
        for b in shapes:
            if a != b and b.startswith(a):
                shapes[a].diffs = {k: v for k, v in shapes[a].diffs.items() if not k.startswith(b[len(a):])}
    return shapes


def skin_from_body(body, feet=None):
    v = body.v
    sh = {"name": "Body", "v": v, "t": body.t, "bones": body.bones, "w": body.w}
    diffs = {n: (np.arange(len(v)), body.D[:, k].astype(np.float64)) for k, n in enumerate(body.slider_names)}
    out = [Shape(sh, diffs)]
    if feet is not None:
        shf = {"name": "BodyFeet", "v": feet.v, "t": feet.t, "bones": feet.bones, "w": feet.w}
        dfs = {n: (np.arange(len(feet.v)), feet.D[:, k].astype(np.float64)) for k, n in enumerate(feet.slider_names)}
        out.append(Shape(shf, dfs))
    return out


def head_skin(work):
    """UBE's head (the front of the neck is the head mesh's, not the body's): static, no body sliders."""
    path = os.path.join(work, "ref", "head.pkl")
    if BODY == "3ba" or not os.path.exists(path):
        return None
    h = pickle.load(open(path, "rb"))["shape"]
    return Shape({"name": "Head", "v": h["v"], "t": h["t"], "bones": h["bones"], "w": h["w"]}, {})


def merge(meshes):
    vs, ts = [], []
    off = 0
    for v, t in meshes:
        vs.append(v)
        ts.append(t + off)
        off += len(v)
    return np.concatenate(vs), np.concatenate(ts)


def tests_for(projects, full_body, head=None):
    """(name, skin shapes, garment shapes, parallel): every piece on the skin it is worn over, then the layers."""
    out = []
    b = projects.get("Bodice")
    if b:
        out.append(("Bodice vs skin", [b[n] for n in SKIN if n in b], [s for n, s in b.items() if worn(n)], False))
    for stem in STEMS[1:]:
        pr = projects.get(stem)
        if not pr:
            continue
        skins = [full_body[0]] + ([head] if stem == "Choker" and head is not None else [])
        out.append(("%s vs body" % stem, skins, [s for n, s in pr.items() if worn(n)], False))
    sk, br = projects.get("Skirt"), projects.get("Briefs")
    if sk and br and "Briefs" in br:
        out.append(("Skirt vs briefs", [br["Briefs"]], [s for n, s in sk.items() if worn(n)], True))
    cp = projects.get("Capelet")
    if cp and b:
        out.append(("Capelet vs bodice", [b[n] for n in ("Bodice", "BodiceFur") if n in b],
                    [s for n, s in cp.items() if worn(n)], True))
    sl = projects.get("Sleeves")
    if cp and sl and "Sleeves" in sl:
        out.append(("Capelet vs sleeves", [sl[n] for n in ("Sleeves", "SleevesFur") if n in sl],
                    [s for n, s in cp.items() if worn(n)], True))
    return out


def welded_normals(v, t):
    """Vertex normals over the mesh welded by position, as the fitting computes them (a ShapeData shape repeats its
    vertices along uv seams and between texture islands: there each copy got a one-sided normal that swung round
    under a slider, and its ray escaped past a garment that still covered it: the briefs' lace edge under the skirt)."""
    q = np.round(np.asarray(v, dtype=np.float64) / 1e-4).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    return mk_geom.vertex_normals(np.asarray(v, dtype=np.float64)[first], inv[np.asarray(t)])[inv]


def candidates(skin_v, skin_t, garment_v, garment_t, reach=1.6, parallel=False):
    """Skin vertices covered by the garment in the reference shape (garment found outward within reach).
    parallel (a garment over another garment): only where the outer layer's face lies the same way as the inner one
    at rest (the inner garment's rims and fur rolls meet the outer layer at a slant; in a pose their rays slip past
    it and would count as pokes)."""
    n = welded_normals(skin_v, skin_t)
    tree = mk_blend.bvh(garment_v, garment_t)
    _, gn, face, dist = mk_blend.raycast(tree, skin_v + n * 0.005, n, reach)
    ok = np.isfinite(dist)   # any face: closed pieces (gold bands) have their inner face in the same shape
    if parallel:
        fn = mk_geom.face_normals(garment_v, garment_t)
        fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        dot = np.zeros(len(skin_v))
        dot[ok] = (fn[face[ok]] * n[ok]).sum(1)
        ok &= dot > 0.5
    else:
        # skin hidden in the body's own folds and cavities is never seen: the vulva's slit and canal, the anus,
        # the navel (mk_conform.hidden_mask)
        import mk_conform
        region = mk_conform.pelvis_region(skin_v) & ok
        if region.any():
            ok &= ~mk_conform.hidden_mask(skin_v, mk_conform.fast_bvh(skin_v, skin_t), region)
    return np.nonzero(ok)[0]


SELF_REACH = 1.0
_LOCAL = {}
TURNED = [0]     # pokes left out because the skin turned over there (counted by pokes() when rest_n is given)


def pokes(skin_v, skin_t, idx, garment_v, garment_t, reach=2.5, exposed=True, rest_n=None, normals=None):
    """Covered skin vertices that end up outside the garment (more than POKE_MIN). exposed: only those whose way out
    is not blocked by the skin itself within SELF_REACH (a fold of skin over them hides them). rest_n (the skin's
    normals at rest): skin whose normal turned more than ~73 degrees from rest is a fold of the body turning over
    under extreme sliders: counted in TURNED, not as clipping. normals: a second way out of each skin vertex (presets:
    its rest normal; poses: the rest normal turned by its bones); a poke must then show along both the surface's own
    normal and this one, with the smaller depth. Each alone read layers that moved together as clipping: where the
    surface folds or along a uv seam its own normal swings round and the ray escapes past the garment (the briefs'
    lace edge under the skirt's band with "7B Lower" on 3BA, the briefs' front with "CBBE Fetish v2", the hip crease
    in a stride), while where a preset reshapes a limb the rest normal no longer points out of it (sleeves). A real
    poke shows both ways."""
    if len(idx) == 0:
        return 0, 0.0, np.zeros(0, dtype=np.int64)
    n_now = welded_normals(skin_v, skin_t)[idx]
    n = n_now
    p = skin_v[idx]
    tree = mk_blend.bvh(garment_v, garment_t)
    poke, din = None, None
    for d in ([n_now] if normals is None else [n_now, normals[idx]]):
        _, _, _, dout = mk_blend.raycast(tree, p + d * 0.005, d, reach)
        _, gn2, _, di = mk_blend.raycast(tree, p + d * 0.005, -d, reach)
        pk = ~np.isfinite(dout) & np.isfinite(di) & ((gn2 * d).sum(1) > 0) & (di > POKE_MIN)
        di = np.where(pk, di, 0.0)
        poke = pk if poke is None else poke & pk
        din = di if din is None else np.minimum(din, di)
    if rest_n is not None and poke.any():
        turned = poke & ((n_now * rest_n[idx]).sum(1) < 0.3)
        TURNED[0] += int(turned.sum())
        poke &= ~turned
    if exposed and poke.any():
        key = (id(skin_t), len(skin_t), len(idx), int(idx[0]))
        if key not in _LOCAL:
            _LOCAL[key] = skin_t[np.isin(skin_t, idx).any(1)]
        sel = np.nonzero(poke)[0]
        _, _, _, dself = mk_blend.raycast(mk_blend.bvh(skin_v, _LOCAL[key]), p[sel] + n[sel] * 0.02, n[sel],
                                          SELF_REACH)
        poke[sel[np.isfinite(dself)]] = False
    depth = np.where(poke, din, 0.0)
    return int(poke.sum()), float(depth.max(initial=0.0)), idx[poke]


# ------------------------------------------------------------------ skinning
def qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def twist_parent(b):
    """The arms' twist bones are posed with their parent bone: the HKX reader decodes their tracks unreliably (in the
    walk, run and sprint animations the upper arm's twist bone came out turned 49 degrees about an axis across the
    arm in every frame). Skin and garments are posed the same way, so the test stays fair; only pure twist is not
    exercised."""
    for s in ("L", "R"):
        if b.startswith("NPC %s UpperarmTwist" % s):
            return "NPC %s UpperArm [%sUar]" % (s, s)
        if b.startswith("NPC %s ForearmTwist" % s):
            return "NPC %s Forearm [%sLar]" % (s, s)
    return b


def fallback_bone(b, index):
    b = twist_parent(b)
    if b in index:
        return b
    if b.startswith(CHAIN):    # the skirt's chains hang from the pelvis at rest
        return "NPC Pelvis [Pelv]"
    side = " L " if " L " in b else (" R " if " R " in b else None)
    bl = b.lower()
    if "breast" in bl or "spine2" in bl or "clavicle" in bl:
        t = "NPC Spine2 [Spn2]"
    elif "belly" in bl or "spine1" in bl:
        t = "NPC Spine1 [Spn1]"
    elif any(k in bl for k in ("butt", "pelvis", "pussy", "vagina", "clitoral", "anus")):
        t = "NPC Pelvis [Pelv]"
    elif "thigh" in bl and side:
        t = "NPC %s Thigh [%sThg]" % (side.strip(), side.strip())
    elif "calf" in bl and side:
        t = "NPC %s Calf [%sClf]" % (side.strip(), side.strip())
    else:
        t = "NPC Spine [Spn0]"
    return t if t in index else "NPC Pelvis [Pelv]"


class Poser:
    def __init__(self, skel_hkx):
        import hkx_anim as H
        self.H = H
        self.sk = H.Skeleton(skel_hkx)
        self.ref = H.world_pose(self.sk, [], None)

    def pose(self, anim_path, frame_frac):
        an = self.H.Animation(anim_path)
        f = frame_frac * (an.nframes - 1)
        return self.H.world_pose(self.sk, an.pose(f), an.track_to_bone)

    def skin(self, v, bones, w, pw, directions=False):
        """Linear blend skinning of positions, or (directions) of vectors such as normals (rotations only,
        renormalised)."""
        out = np.zeros_like(v)
        tot = np.zeros(len(v))
        for j, b in enumerate(bones):
            wj = w[:, j]
            sel = wj > 0
            if not sel.any():
                continue
            bi = self.sk.index[fallback_bone(b, self.sk.index)]
            pp, pq = pw[bi]
            rp, rq = self.ref[bi]
            R = qmat(pq) @ qmat(rq).T
            t = np.zeros(3) if directions else np.array(pp) - R @ np.array(rp)
            out[sel] += wj[sel, None] * (v[sel] @ R.T + t)
            tot[sel] += wj[sel]
        if directions:
            return mk_geom.normalize(out)
        tot[tot == 0] = 1
        return out / tot[:, None]


def load_all():
    """The reference body (UBE or 3BA) as a skin with its slider data, every project of the outfit, the tests."""
    ref = pickle.load(open(os.path.join(WORK, REF_NAME, "body.pkl"), "rb"))
    body = mk_fit.Body(ref, shape_names=SKIN) if BODY == "3ba" else mk_fit.Body(ref)
    feet = None
    if BODY != "3ba":
        feet = mk_fit.Body(pickle.load(open(os.path.join(WORK, REF_NAME, "feet.pkl"), "rb")), shape_names=("Feet",))
    attrs = list(body.slider_attrs) + ([a for a in feet.slider_attrs if a["name"] not in body.slider_names]
                                       if feet is not None else [])
    full_body = skin_from_body(body, feet)
    projects = {s: load_project(s) for s in STEMS if os.path.exists(os.path.join(SD, s + ".nif"))}
    return body, attrs, full_body, projects, tests_for(projects, full_body, head_skin(WORK))


def physics_clearance(projects, full_body, configs, vals, share=0.1):
    """The skirt's cloth that its physics chains move (chain weight above `share`): its smallest distance to the skin
    and to the briefs on every body configuration. The build keeps the chains off cloth within piece_skirt.FREE[0]
    of any body it fits (a swing of a few tenths pushes nearer cloth through the skin, as the first build did in game
    on wide hips); this checks the result as BodySlide builds it."""
    sk = projects.get("Skirt")
    if not sk:
        return {}
    cloth = [s for n, s in sk.items() if worn(n) and (s.dyn > share).any()]
    br = projects.get("Briefs", {}).get("Briefs")
    out = {}
    for (p, wgt) in configs:
        vv = vals[(p, wgt)]
        tg = [(s.morphed(vv), s.t) for s in full_body] + ([(br.morphed(vv), br.t)] if br is not None else [])
        tv, tt = merge(tg)
        tree = mk_blend.bvh(tv, tt)
        best, where = np.inf, None
        for s in cloth:
            sel = np.nonzero(s.dyn > share)[0][::2]
            pv = s.morphed(vv)[sel]
            _, _, _, d = mk_blend.nearest(tree, pv)
            k = int(np.argmin(d))
            if d[k] < best:
                best, where = float(d[k]), (np.round(s.v[sel[k]], 1).tolist(), round(float(s.dyn[sel[k]]), 2))
        out["%s @%d" % (p, int(wgt * 100))] = {"min_clearance": round(best, 3), "where": where}
    worst = min(out.items(), key=lambda kv: kv[1]["min_clearance"]) if out else None
    if worst:
        log("skirt physics cloth: closest to the body %.2f (%s)" % (worst[1]["min_clearance"], worst[0]))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    body, attrs, full_body, projects, tests = load_all()
    weights = (0.0, 1.0) if not QUICK else (1.0,)
    if BODY == "3ba":
        found = {}
        for w in weights:
            for name, v in mk_preset.corpus(attrs, weights=(w,), set_filter="CBBE"):
                found[(name, w)] = v
        names = [p for p in PRESETS_3BA if p == mk_testpresets.ZEROED or (p, weights[-1]) in found]
        configs = [(p, w) for p in names for w in weights]
        vals = {(p, w): found.get((p, w), mk_preset.slider_values(attrs, {}, w)) for p, w in configs}
        pose_names = names[:2]
    else:
        presets = pickle.load(open(os.path.join(WORK, REF_NAME, "presets.pkl"), "rb"))
        configs = [(p, w) for p in PRESETS for w in weights]
        vals = {(p, w): mk_preset.slider_values(attrs, presets.get(p, {}), w) for p, w in configs}
        pose_names = list(mk_testpresets.POSE_PRESETS)
        # extra bodies (e.g. the character's in-game body from the save: cache\extra_samples.json, not versioned)
        for name, v in mk_preset.extra_samples(WORK):
            configs.append((name, 1.0))
            vals[(name, 1.0)] = v
    log("%d projects, %d tests, %d preset configurations" % (len(projects), len(tests), len(configs)))
    results = {"body": BODY, "static": {}, "poses": {}}
    cand_cache = {}
    for name, skins, garments, parallel in tests:
        sv0, st0 = merge([(s.v, s.t) for s in skins])
        gv0, gt0 = merge([(g.v, g.t) for g in garments])
        idx = candidates(sv0, st0, gv0, gt0, parallel=parallel)
        cand_cache[name] = idx
        rest_n = welded_normals(sv0, st0)
        rows = {}
        for (p, wgt) in configs:
            vv = vals[(p, wgt)]
            sv, st = merge([(s.morphed(vv), s.t) for s in skins])
            gv, gt = merge([(g.morphed(vv), g.t) for g in garments])
            TURNED[0] = 0
            # skin turning over under a preset (a fold of the body) is counted apart, as in tools/clip_corpus.py
            n, dmax, which = pokes(sv, st, idx, gv, gt, rest_n=rest_n, normals=rest_n)
            rows["%s @%d" % (p, int(wgt * 100))] = {"pokes": n, "max_depth": round(dmax, 3), "turned": TURNED[0],
                                                     "where": np.round(sv0[which][:12], 1).tolist()}
        results["static"][name] = {"covered_skin_verts": int(len(idx)), "presets": rows}
        worst = max(rows.values(), key=lambda r: r["pokes"])
        log("%-22s covered %5d | worst %d pokes (max depth %.2f)" % (name, len(idx), worst["pokes"],
                                                                       worst["max_depth"]))
    results["physics"] = physics_clearance(projects, full_body, configs, vals)
    anim_dir = os.path.join(WORK, "refs", "anims")
    if "--static" not in argv and os.path.exists(os.path.join(anim_dir, "skeleton_female.hkx")):
        poser = Poser(os.path.join(anim_dir, "skeleton_female.hkx"))
        pose_presets = pose_names if not QUICK else pose_names[:1]
        for p in pose_presets:
            if (p, 1.0) not in vals:
                vals[(p, 1.0)] = mk_preset.slider_values(attrs, presets.get(p, {}), 1.0)
        # with the vanilla set, any animation copied into the work folder as extra_<name>.hkx (not versioned: e.g. the
        # idle, walk and run a player's animation mods give the character in game)
        extra = sorted(f[:-4] for f in os.listdir(anim_dir) if f.startswith("extra_") and f.endswith(".hkx"))
        for anim, nfr in ANIMS + [(e, 6) for e in extra]:
            path = os.path.join(anim_dir, anim + ".hkx")
            for k in range(nfr):
                frac = (k + 0.5) / nfr
                try:
                    pw = poser.pose(path, frac)
                except Exception as e:   # animation formats the reader does not handle
                    log("pose %s skipped: %s" % (anim, e))
                    break
                for p in pose_presets:
                    vv = vals[(p, 1.0)]
                    key = "%s %.2f | %s" % (anim, frac, p)
                    row = {}
                    for name, skins, garments, _ in tests:
                        idx = cand_cache[name]
                        rest = [(s.morphed(vv), s) for s in skins]
                        sv, st = merge([(poser.skin(v, s.bones, s.w, pw), s.t) for v, s in rest])
                        # the way out of each skin vertex: its normal at rest (on this preset) turned by its bones
                        sn = np.concatenate([poser.skin(welded_normals(v, s.t), s.bones, s.w, pw,
                                                        directions=True) for v, s in rest])
                        # the cloth on physics chains is left out (in game the physics moves it out of the way)
                        gv, gt = merge([(poser.skin(g.morphed(vv), g.bones, g.w, pw), g.static_tris())
                                        for g in garments])
                        n, dmax, which = pokes(sv, st, idx, gv, gt, normals=sn)
                        sv_ref, _ = merge([(s.morphed(vv), s.t) for s in skins])
                        row[name] = {"pokes": n, "max_depth": round(dmax, 3),
                                     "where": np.round(sv_ref[which][:8], 1).tolist()}
                    results["poses"][key] = row
                    log("pose %s: %s" % (key, ", ".join("%s %d/%.2f" % (n.split(" vs")[0], r["pokes"], r["max_depth"])
                                                        for n, r in row.items())))
    name = "clip_report_3ba.json" if BODY == "3ba" else "clip_report.json"
    json.dump(results, open(os.path.join(OUT, name), "w"), indent=1)
    log("report written")


if __name__ == "__main__":
    main()
