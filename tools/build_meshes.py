"""Builds the Saturalia Belle meshes (UBE), BodySlide projects, ground models, the SMP system of the skirt, the sword
Yulestar and the texture manifests (runs in Blender).

  blender --background --factory-startup --python tools/build_meshes.py -- <work> <out> [piece,piece,...]

<work> holds the reference data (tools/extract_refs.py) and the caches; <out>\\data receives the mod files and
<out>\\meshes_report.json the bounds, slider counts and collision data the plugin generator reads."""
import json
import os
import pickle
import sys
import time

import numpy as np

TOOLS = os.path.dirname(os.path.abspath(__file__))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))

import mk_atlas  # noqa: E402
import mk_blend  # noqa: E402
import mk_bs  # noqa: E402
import mk_export  # noqa: E402
import mk_fit  # noqa: E402
import mk_geom  # noqa: E402
import mk_preset  # noqa: E402
import mk_rigid as rigid  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
WORK = argv[0]
OUT = argv[1]
ONLY = argv[2].split(",") if len(argv) > 2 and argv[2] else None
# reference data folder in <work>: "ref" (the installed body sets, add-ons included) or "ref_ube" (UBE's own sets, for
# the public packages: build.ps1 -Public)
REF_NAME = os.environ.get("MK_REF", "ref")
REF = os.path.join(WORK, REF_NAME)
VANILLA = os.path.join(WORK, "refs", "vanilla", "meshes")
MOD_DIR = "Tinesh\\SaturaliaBelle"
MESH_REL = "!UBE\\" + MOD_DIR
MESH_DIR = os.path.join(OUT, "data", "meshes", "!UBE", "Tinesh", "SaturaliaBelle")
SHARED_DIR = os.path.join(OUT, "data", "meshes", "Tinesh", "SaturaliaBelle")
BS_DIR = os.path.join(OUT, "data", "CalienteTools", "BodySlide")
SHAPEDATA = os.path.join(BS_DIR, "ShapeData", "Saturalia Belle")
ATLAS = 8192
WEAPON_ATLAS = 4096 * 2
GROUP = "Saturalia Belle"
GND_TEMPLATE = os.path.join(VANILLA, "armor", "studded", "male", "body_go.nif")

# key, display stem, file name, partition (slot), BodySlide project (body-following pieces)
ITEMS = [
    ("bodice", "Bodice", "bodice", 32, True),
    ("skirt", "Skirt", "skirt", 49, True),
    ("briefs", "Briefs", "briefs", 52, True),
    ("capelet", "Capelet", "capelet", 46, True),
    ("sleeves", "Sleeves", "sleeves", 34, True),
    ("stockings", "Stockings", "stockings", 37, True),
    ("choker", "Choker", "choker", 45, True),
    ("fascinator", "Fascinator", "fascinator", 42, False),
]
SMP_KEY = "HDT Skinned Mesh Physics Object"
# pieces worn against the skin whose inner face is never seen (their edges are covered by fur, piping or lace): no
# lining shape (it doubled their triangles and morph data). The skirt, the bell sleeves and the capelet keep theirs.
NO_LINING = ("bodice", "briefs", "stockings", "choker")
t0 = time.time()


def log(msg):
    print("[%6.1fs] %s" % (time.time() - t0, msg), flush=True)


def shader_for(group):
    mats = {p.mat for p in group}
    if "collision" in mats:
        return "invisible"
    if "furshell" in mats:
        return "furshell"
    if mats <= {"fur"}:
        return "fur"
    if mats <= {"satin", "sole"}:
        return "satin"
    if mats & {"gold", "gem", "bellinside", "holly", "berry"} and not mats & {"velvet", "lining", "edge", "lace"}:
        return "gold"
    return "velvet"


def group_by_shape(parts):
    order = []
    for p in parts:
        if p.shape not in order:
            order.append(p.shape)
    return [(name, [p for p in parts if p.shape == name]) for name in order]


def lay_down(v):
    r = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    p = v @ r.T
    c = 0.5 * (p.min(0) + p.max(0))
    return p, r, c


def write_gnd(path, parts, mass, root_name):
    """Ground model: the item laid on its back, static shapes and a convex collision (template: vanilla body_go)."""
    from io_scene_nifly.pyn.pynifly import NifFile
    base = NifFile(GND_TEMPLATE)
    keep = [p for p in parts if p.mat != "collision"]
    allv = np.concatenate([p.v for p in keep])
    _, r, _ = lay_down(allv)
    lv = allv @ r.T
    c = 0.5 * (lv.min(0) + lv.max(0))
    zmin = lv[:, 2].min()
    nif = NifFile()
    nif.initialize("SKYRIMSE", path, root_type="BSFadeNode", root_name=root_name)
    root = nif.root
    rigid.copy_root_extra_data(base.root, nif, root)
    groups = []
    for name, group in group_by_shape(keep):
        data = mk_export.merge_parts(group)
        p = data["v"] @ r.T
        p[:, 0] -= c[0]
        p[:, 1] -= c[1]
        p[:, 2] -= zmin
        key = shader_for(group)
        groups.append((name, {"v": p, "t": data["t"], "uv": data["uv"], "n": data["n"] @ r.T}, key,
                       mk_export.FUR_ALPHA if key == "furshell" else None))
    mk_export.static_shapes(nif, groups, parent=root)
    pts = np.concatenate([g[1]["v"] for g in groups])
    cal = rigid.inertia_calibration(base.root.collision_object.body)
    info = rigid.add_convex_collision(root, pts, base.root.collision_object, mass, cal, 48)
    nif.save()
    return {"collision": info, "bounds": rigid.bounds(pts)}


def hemisphere(count, seed=7):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(count * 3, 3))
    d = d[d[:, 2] > 0.15][:count]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def compute_ao(parts, occluders, rays=14, reach=1.8):
    from mathutils import Vector
    vs, ts = [], []
    off = 0
    for v, t in occluders:
        vs.append(v)
        ts.append(t + off)
        off += len(v)
    tree = mk_blend.bvh(np.concatenate(vs), np.concatenate(ts))
    dirs = hemisphere(rays)
    for p in parts:
        n = p.normals if getattr(p, "normals", None) is not None else mk_geom.vertex_normals(p.v, p.t)
        a = np.where(np.abs(n[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
        tx = mk_geom.normalize(np.cross(n, a))
        ty = np.cross(n, tx)
        occ = np.zeros(len(p.v))
        for d in dirs:
            w = tx * d[0] + ty * d[1] + n * d[2]
            o = p.v + n * 0.03
            for i in range(len(o)):
                h = tree.ray_cast(Vector(o[i]), Vector(w[i]), reach)
                if h[0] is not None:
                    occ[i] += (1.0 - h[3] / reach) ** 0.5
        p.attrs["ao"] = 1.0 - occ / len(dirs)


def compute_worn_ao(built, skin_v, skin_t):
    """Ambient occlusion baked into the atlas: each part shaded by its own item, the other items and the skin (fur
    shells and the physics proxies shade nothing; patches take no baked shading)."""
    def shades(p):
        return p.mat not in ("collision", "furshell") and not p.island.startswith("patch:")
    occ = [(p.v, p.t) for parts in built.values() for p in parts if shades(p)]
    every = [p for parts in built.values() for p in parts
             if p.mat not in ("collision",) and not p.island.startswith("patch:")]
    compute_ao(every, occ + [(skin_v, skin_t)])


def manifest_entry(p):
    return {"name": p.name, "mat": p.mat, "island": p.island, "v": p.v.astype(np.float32), "t": p.t.astype(np.int32),
            "uv": p.uv_px.astype(np.float32),
            "n": (p.normals if getattr(p, "normals", None) is not None
                  else mk_geom.vertex_normals(p.v, p.t)).astype(np.float32),
            "shell": int(getattr(p, "shell", 0)),
            "attrs": {k: np.asarray(a, dtype=np.float32) for k, a in p.attrs.items()
                      if np.asarray(a).ndim == 1 and len(a) == len(p.v)}}


# ---------------------------------------------------------------- the sword
SWORD_GLOW = (1.0, 0.9, 0.7)
PULSE = [(0.0, 1.0), (0.8, 0.82), (1.6, 1.0), (2.4, 0.86), (3.2, 1.0)]


def sword_shader(name):
    if name == "YulestarBlade":
        return mk_export.shader("crystal", "Yulestar")
    if name == "YulestarGlow":
        sh, tex = mk_export.shader("glow", "Yulestar")
        return dict(sh, Emissive_Color=[SWORD_GLOW[0], SWORD_GLOW[1], SWORD_GLOW[2], 1.0]), tex
    if name == "Scb":
        return mk_export.shader("lacquer", "Yulestar")
    return mk_export.shader("hilt", "Yulestar")


def write_weapon(path, parts, template, collision_template, root_name, mass):
    from io_scene_nifly.pyn.pynifly import NifFile
    base = NifFile(template)
    coll = NifFile(collision_template)
    bsx = [int(ed.properties.integerData) for ed in base.root.extra_data() if ed.blockname == "BSXFlags"][0]
    nif = NifFile()
    nif.initialize("SKYRIMSE", path, root_type="BSFadeNode", root_name=root_name)
    root = nif.root
    rigid.copy_root_extra_data(base.root, nif, root, bsx_flags=bsx | 1)
    groups = []
    for name, group in group_by_shape(parts):
        data = mk_export.merge_parts(group)
        groups.append((name, {"v": data["v"], "t": data["t"], "uv": data["uv"], "n": data["n"]},
                       sword_shader(name), None))
    shapes = mk_export.static_shapes(nif, groups, parent=root)
    glowing = [s for s, g in zip(shapes, groups) if g[2][0]["Shader_Type"] == 2]
    if glowing:
        rigid.add_emissive_loop(nif, glowing[0], [(t, (SWORD_GLOW[0] * f, SWORD_GLOW[1] * f, SWORD_GLOW[2] * f))
                                                  for t, f in PULSE])
    pts = np.concatenate([g[1]["v"] for g in groups if g[0] != "Scb"])
    cal = rigid.inertia_calibration(coll.root.collision_object.body)
    info = rigid.add_convex_collision(root, pts, coll.root.collision_object, mass, cal, 48)
    nif.save()
    return {"collision": info, "bounds": rigid.bounds(pts)}


def build_sword(report):
    import piece_sword
    parts = piece_sword.build(log=log)["parts"]
    layout = mk_atlas.pack(parts, WEAPON_ATLAS)
    mk_atlas.apply(parts, layout)
    steel = os.path.join(VANILLA, "weapons", "steel")
    os.makedirs(SHARED_DIR, exist_ok=True)
    report["items"]["yulestar"] = write_weapon(os.path.join(SHARED_DIR, "yulestar.nif"), parts,
                                               os.path.join(steel, "steelsword.nif"),
                                               os.path.join(steel, "1stpersonsteelsword.nif"), "Yulestar", 9.0)
    compute_ao([p for p in parts if not p.island.startswith("patch:")], [(p.v, p.t) for p in parts])
    manifest = {"size": WEAPON_ATLAS, "layout": layout, "parts": [manifest_entry(p) for p in parts],
                "stem": "Yulestar"}
    with open(os.path.join(WORK, "texture_manifest_sword.pkl"), "wb") as f:
        pickle.dump(manifest, f)
    log("yulestar exported, atlas %.1f px/unit" % layout["scale"])


# ---------------------------------------------------------------- body pieces
ARM_KEYS = ("upperarm", "forearm", "hand", "finger")


def write_first_person(bdata, bsh, globals_, limit=0.5):
    """First-person model of the Bodice: only the arms of its UBE skin, as _0 and _1 for the weight slider."""
    bones = bdata["bones"]
    arm = np.array([any(k in b.lower() for k in ARM_KEYS) and "clavicle" not in b.lower() for b in bones])
    score = (bdata["w"][:, arm]).sum(1)
    keep = (score[bdata["t"]] >= limit).all(1)
    t = bdata["t"][keep]
    used = np.unique(t)
    remap = -np.ones(len(bdata["v"]), dtype=np.int64)
    remap[used] = np.arange(len(used))
    data = {k: bdata[k][used] for k in ("v", "uv", "n", "w")}
    data.update(t=remap[t], bones=bones, sliders=[], D=np.zeros((len(used), 0, 3), dtype=np.float32))
    ns = mk_export.NifSet("Bodice1st", "bodice_1st", 32, globals_)
    ns.add_shape("BaseShape", data, shader=bsh["shader"], textures=bsh["textures"])
    for suffix in ("_0", "_1"):
        ns.write_single(os.path.join(MESH_DIR, "bodice_1st%s.nif" % suffix))
    log("first-person arms: %d triangles" % len(t))


def load_body():
    import piece_wrap
    ref = pickle.load(open(os.path.join(REF, "body.pkl"), "rb"))
    body = mk_fit.Body(ref)
    path = os.path.join(WORK, "proxy.pkl" if REF_NAME == "ref" else "proxy_%s.pkl" % REF_NAME)
    if os.path.exists(path):
        proxy = pickle.load(open(path, "rb"))
        proxy.tree = mk_blend.bvh(proxy.v, proxy.t)
    else:
        proxy = piece_wrap.make_proxy(body)
        tree, proxy.tree = proxy.tree, None
        pickle.dump(proxy, open(path, "wb"))
        proxy.tree = tree
    return ref, body, proxy


def bone_globals(skel, *bodies):
    g = dict(skel)
    for b in bodies:
        for j, name in enumerate(b.bones):
            g[name] = np.linalg.inv(b.s2b[j])
    return g


def addon_sliders():
    """Sliders of an add-on to the UBE slider sets (body, feet, hands): their data belong to the add-on's author, so
    the public packages leave them out (MK_PUBLIC=1, build.ps1 -Public)."""
    out = set()
    for key in ("body", "feet", "hands"):
        ref = pickle.load(open(os.path.join(REF, key + ".pkl"), "rb"))
        own = ref["set"] + ".osd"
        files = [{d[2].split("\\")[0] for d in data} for _, data in ref["sliders"]]
        if not any(f and own not in f for f in files):
            continue
        out |= {attrs["name"] for (attrs, _), f in zip(ref["sliders"], files) if own in f}
    return out


FIT_INTIMATE = ("Labia", "Vagina", "Clit", "Anal", "Anus", "Pussy", "Penis", "Innie", "Cutepuffyness", "Nyl2")


def head_skin(slider_names):
    """UBE's head as a skin for the fitting: welded (its uv seams split vertices), static (no body slider data)."""
    import mk_conform as MC
    h = pickle.load(open(os.path.join(WORK, "ref", "head.pkl"), "rb"))["shape"]
    v = np.asarray(h["v"], dtype=np.float64)
    wv, wt, first, _ = mk_fit.welded(v, np.asarray(h["t"]))
    return MC.Skin(wv, wt, np.zeros((len(wv), len(slider_names), 3), dtype=np.float32), slider_names)
FIT_ORDER = [("briefs", True), ("skirt", False), ("bodice", False), ("stockings", False), ("sleeves", False),
             ("capelet", False), ("choker", False)]


# (outer item, inner item, the inner item's shapes the outer one rests on, reach): the outer garment copies the inner
# one's weights within reach[0] of it, none beyond reach[1]. The capelet's hem lies over the sleeves' fur-trimmed tops
# with a wider gap (0.9 to 1.3): with the arms lowered from the bind pose, a partial copy left the fur through the hem.
LAYERS = [("skirt", "briefs", ("Briefs",), (0.6, 1.4)), ("capelet", "sleeves", ("Sleeves", "SleevesFur"), (1.2, 2.2))]


def layer_weights(built, bones):
    """Where a garment rests on another, it takes the inner garment's bone weights, so the two layers move together.
    Each sampled its weights on its own nearest skin and they differed most near the joints: the briefs carried 0.19
    of a thigh under skirt cloth with 0.05, and the sleeves' fur-trimmed tops 0.95 of an upper arm under capelet cloth
    with 0.68 (with the arms lowered, the fur came through the capelet's hem by 1.9). Rigid parts keep their own; the
    skirt's thigh-to-pelvis share (t2p, for the 3BA version) shrinks with the copy. bones: the body's bones, the first
    columns of every part's weights (checked)."""
    import mk_conform as MC
    bones = list(bones)
    nb = len(bones)

    def ok(p):
        return p.w is not None and list(getattr(p, "bones", None) or [])[:nb] == bones

    for outer, inner, shapes, reach in LAYERS:
        if outer not in built or inner not in built:
            continue
        src = [p for p in built[inner] if p.shape in shapes and ok(p)]
        if not src:
            log("layers: %s has no %s parts on the body's bones" % (inner, shapes))
            continue
        iv = np.concatenate([p.v for p in src])
        off = np.cumsum([0] + [len(p.v) for p in src[:-1]])
        it = np.concatenate([p.t + o for p, o in zip(src, off)])
        iw = np.concatenate([np.asarray(p.w, dtype=np.float64)[:, :nb] for p in src])
        tree = mk_blend.bvh(iv, it)
        moved = 0
        for p in built[outer]:
            if not ok(p) or p.mat == "collision" or MC.is_rigid(p) or p.shape.startswith("SB_"):
                continue
            loc, _, face, dist = mk_blend.nearest(tree, p.v)
            f = np.clip((reach[1] - dist) / (reach[1] - reach[0]), 0, 1)
            if not (f > 0).any():
                continue
            tri = it[face]
            bc = mk_blend.barycentric(loc, iv[tri[:, 0]], iv[tri[:, 1]], iv[tri[:, 2]])
            Wi = np.einsum("nk,nkb->nb", bc, iw[tri])
            W = np.array(p.w, dtype=np.float64)
            body = W[:, :nb].sum(1)
            Wi = Wi / np.maximum(Wi.sum(1, keepdims=True), 1e-9) * body[:, None]
            W[:, :nb] = W[:, :nb] * (1 - f)[:, None] + Wi * f[:, None]
            if len(p.t):
                W, _ = mk_fit.limit_influences(W, p.t)
            p.w = W
            if "t2p" in p.attrs:
                p.attrs["t2p"] = np.asarray(p.attrs["t2p"]) * (1 - f)
            moved += int((f > 0).sum())
        log("layers: %s over %s, %d vertices take the %s's weights (fully within %.1f)"
            % (outer, inner, moved, inner, reach[0]))


def tested(parts):
    """The surfaces the clipping test looks at: no linings, physics proxies or fur shells."""
    return [p for p in parts if p.mat not in ("collision", "furshell") and not p.shape.endswith("Lining")
            and not p.shape.startswith("SB_")]


def fit_items(built, extra, body, samples):
    """Sample-based fitting of every item to the body samples (installed presets, mixes, slider ends; mk_conform),
    after the per-slider fitting each piece does. Returns a report per test."""
    import mk_conform as MC
    report = {}
    hidden = MC.hidden_mask(body.v, body.tree, MC.pelvis_region(body.v))
    log("fitting: %d skin verts hidden in folds and cavities (not tested)" % hidden.sum())
    body_skin = MC.Skin(body.v, body.t, body.D, body.slider_names, hidden)
    done = set()

    def nog(n):
        return any(k in n for k in mk_export.NO_GARMENT)

    def allowed_for(names, intimate):
        return [not nog(n) or (intimate and any(k in n for k in FIT_INTIMATE)) for n in names]

    def prepare(parts):
        for p in parts:
            if p.D is None or p.shape.startswith("SB_") or getattr(p, "keep_all_sliders", False):
                continue
            cols = [j for j, n in enumerate(p.sliders) if nog(n)]
            D = np.array(p.D, dtype=np.float64)
            D[:, cols] = 0.0
            p.D = D.astype(np.float32)
            p.keep_all_sliders = True

    def run(label, carriers, others, skins, intimate, parallel=False):
        names = list(carriers[0].sliders)
        carriers = [p for p in carriers if list(p.sliders) == names]
        # a garment over a garment: the layers met at a slant as tools/clip_test.py counts them (cos > 0.5; with the
        # default 0.65 the briefs' sides under the skirt's band were left out of the fit and poked in the test)
        rep = MC.conform_garment(carriers, skins, samples, names, allowed_for(names, intimate),
                                 rigid=[MC.is_rigid(p) for p in carriers], parallel=parallel, log=log, label=label,
                                 **({"min_cos": 0.5} if parallel else {}))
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

    for key, intimate in FIT_ORDER:
        if key not in built:
            continue
        parts = [p for p in built[key] if id(p) not in done and p.D is not None]
        if not parts:
            continue
        prepare(parts)
        carriers = tested(parts)
        others = [p for p in parts if p not in carriers and not p.shape.startswith("SB_")]
        if key == "bodice":
            tri = body.inv[body.orig_t["BaseShape"]][extra["bodice"]["keep_tris"]]
            skin = MC.Skin(body.v, tri, extra["bodice"]["D_conf"], body.slider_names)
            run("Bodice vs skin", carriers, others, [skin], False)
        elif key == "skirt":
            run("Skirt vs body", carriers, others, [body_skin], False)
            if "briefs" in built:
                briefs = [p for p in built["briefs"] if p.shape == "Briefs"]
                run("Skirt vs briefs", carriers, others, [skin_of(briefs)], False, parallel=True)
        elif key == "capelet":
            run("Capelet vs body", carriers, others, [body_skin], False)
            if "sleeves" in built:
                # the capelet's hem over the sleeves' tops at the back of the shoulders: the velvet and the fur roll
                # round the top, the part nearest the hem (fitting on the velvet alone left the fur through the hem
                # by up to 0.38 with muscular arms)
                for shape in ("Sleeves", "SleevesFur"):
                    sleeves = [p for p in built["sleeves"] if p.shape == shape]
                    if sleeves:
                        run("Capelet vs %s" % shape, carriers, others, [skin_of(sleeves)], False, parallel=True)
        elif key == "choker":
            # the front and sides of the neck above the body's seam are the head mesh, which no body slider moves:
            # the choker may not draw in through it where a preset (or weight 0) slims the body's neck
            run("Choker vs body", carriers, others, [body_skin, head_skin(body.slider_names)], False)
        else:
            run("%s vs body" % key.capitalize(), carriers, others, [body_skin], intimate)
        done |= {id(p) for p in parts}
    return report


def main():
    import importlib
    os.makedirs(OUT, exist_ok=True)
    if os.environ.get("MK_PUBLIC") == "1":
        mk_export.EXCLUDE_SLIDERS = addon_sliders()
        log("public build: %d add-on sliders left out of the BodySlide data" % len(mk_export.EXCLUDE_SLIDERS))
    report = {"items": {}}
    if ONLY == ["sword"]:
        build_sword(report)
        merge_report(report)
        return
    ref, body, proxy = load_body()
    skel = pickle.load(open(os.path.join(REF, "skeleton.pkl"), "rb"))
    feet_ref = pickle.load(open(os.path.join(REF, "feet.pkl"), "rb"))
    attrs = list(body.slider_attrs) + [a for a, _ in feet_ref["sliders"]
                                       if a["name"] not in body.slider_names and a.get("uv") != "true"]
    real, synth, ends = mk_preset.fit_samples(attrs, WORK)
    corpus = real + synth + ends
    log("references, %d body samples (%d from presets, %d mixed, %d slider ends)"
        % (len(corpus), len(real), len(synth), len(ends)))
    built, extra = {}, {}
    cache_parts = os.environ.get("MK_PARTS_CACHE")      # development: the pieces before fitting, built once
    if cache_parts and os.path.exists(cache_parts):
        built, extra = pickle.load(open(cache_parts, "rb"))
        if "stockings" in extra:       # the feet (their bones' places) are not kept in the cache: BVH trees don't pickle
            extra["stockings"]["ref_body"] = mk_fit.Body(feet_ref, shape_names=("Feet",))
        log("pieces from %s" % cache_parts)
    for key, stem, out_name, partition, _ in ITEMS:
        if (ONLY and key not in ONLY) or key in built:
            continue
        fn = getattr(importlib.import_module("piece_" + key), "build")
        res = fn(body, proxy, log, corpus=corpus) if key in ("bodice", "skirt") else fn(body, proxy, log)
        if key in NO_LINING:
            res["parts"] = [p for p in res["parts"] if not p.shape.endswith("Lining")]
        built[key] = res["parts"]
        extra[key] = res
        log("%s built" % key)
    if cache_parts and not os.path.exists(cache_parts):
        with open(cache_parts, "wb") as f:
            pickle.dump((built, {k: {kk: vv for kk, vv in r.items() if kk not in ("proxy", "ref_body")}
                                 for k, r in extra.items()}), f)
    layer_weights(built, proxy.bones)
    fit = {}
    if os.environ.get("MK_NOFIT") != "1":
        fit = fit_items(built, extra, body, [vals for _, vals in corpus])
        with open(os.path.join(OUT, "fit_report.json"), "w", encoding="utf-8") as f:
            json.dump(fit, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    every = [p for parts in built.values() for p in parts]
    layout = mk_atlas.pack(every, ATLAS)
    mk_atlas.apply(every, layout)
    log("atlas %.1f px/unit, %d islands" % (layout["scale"], len(layout["islands"])))
    if os.environ.get("MK_SAVE_PARTS"):
        # the finished UBE pieces (fitted, with their atlas uvs): tools/build_3ba.py converts them to CBBE 3BA
        with open(os.environ["MK_SAVE_PARTS"], "wb") as f:
            pickle.dump((built, {k: {kk: vv for kk, vv in r.items() if kk not in ("proxy", "ref_body")}
                                 for k, r in extra.items()}, layout), f)
        log("pieces saved for the 3BA conversion")
    others = [extra[k]["ref_body"] for k in extra if extra[k].get("ref_body") is not None]
    globals_ = bone_globals(skel, body, *others)
    for res in extra.values():
        if res.get("fx"):
            globals_.update(res["fx"]["globals"])     # physics bones (cloth chains) and their skeleton chain
    os.makedirs(MESH_DIR, exist_ok=True)
    os.makedirs(SHARED_DIR, exist_ok=True)
    os.makedirs(SHAPEDATA, exist_ok=True)
    report = {"atlas": {"size": ATLAS, "px_per_unit": layout["scale"]}, "items": {}}
    sets, names = [], []
    for key, stem, out_name, partition, bodyslide in ITEMS:
        if key not in built:
            continue
        res = extra[key]
        ns = mk_export.NifSet(stem, out_name, partition, globals_)
        if res.get("fx"):
            # SMP: the chain bones as nodes under the pelvis, the system file named on the root
            ns.nodes = [(n, parent, globals_[n]) for n, parent in res["fx"]["hierarchy"]]
            ns.root_extras.append((SMP_KEY, "meshes\\%s\\%s.xml" % (MESH_REL, out_name)))
            with open(os.path.join(MESH_DIR, out_name + ".xml"), "w", encoding="utf-8", newline="\r\n") as f:
                f.write(res["fx"]["xml"])
        slider_attrs = list(body.slider_attrs)
        if key == "stockings":
            slider_attrs += [a for a, _ in feet_ref["sliders"] if a["name"] not in body.slider_names
                             and a.get("uv") != "true" and not a["name"].startswith("HiHeelz")]
        if key == "bodice":
            bdata, bsh = mk_export.body_shape_data(ref, body, res["keep_tris"], D_weld=res["D_conf"],
                                                   changed=res["under"])
            # all of the kept skin in partition 32 (UBE puts the lower belly in 53, hidden when slot 53 is worn)
            ns.add_shape("BaseShape", bdata, shader=bsh["shader"], textures=bsh["textures"], keep_all=True,
                         partition=32)
            slider_attrs += list(body.uv_attrs)
            write_first_person(bdata, bsh, globals_)
        for name, group in group_by_shape(built[key]):
            bones = res.get("bones", body.bones)
            data = mk_export.merge_parts(group, bones)
            if data["D"].shape[1]:
                data["w"], data["D"] = mk_fit.weld_attributes(data["v"], [data["w"], data["D"]])
            else:
                data["w"] = mk_fit.weld_attributes(data["v"], [data["w"]])[0]
            ns.add_shape(name, data, shader_for(group), extras=res.get("extras", {}).get(name, ()))
        if bodyslide:
            ns.write_shapedata(SHAPEDATA)
            ns.write_meshes(MESH_DIR, "%s\\%s.tri" % (MESH_REL, out_name), slider_attrs)
            title = "Saturalia Belle - %s" % stem
            sets.append(ns.slider_set(title, GROUP, "meshes\\" + MESH_REL, slider_attrs))
            names.append(title)
        else:
            ns.write_single(os.path.join(SHARED_DIR, "%s.nif" % out_name))
        allv = np.concatenate([s["data"]["v"] for s in ns.shapes if s["name"] not in ("BaseShape",)])
        report["items"][key] = {"shapes": {s["name"]: [len(s["data"]["v"]), len(s["data"]["t"])] for s in ns.shapes},
                                "sliders": {s["name"]: len(s["diffs"]) for s in ns.shapes},
                                "bounds": rigid.bounds(allv)}
        if res.get("hh") is not None:
            report["items"][key]["hh"] = res["hh"]
        heavy = ("bodice", "skirt", "capelet")
        report["items"][key]["gnd"] = write_gnd(os.path.join(SHARED_DIR, "%s_gnd.nif" % out_name), built[key],
                                                1.5 if key in heavy else 0.8, "SaturaliaBelle%sGnd" % stem)
        log("%s exported" % key)
    if sets:
        mk_bs.write_osp(os.path.join(BS_DIR, "SliderSets", "Saturalia Belle.osp"), sets)
        mk_bs.write_groups(os.path.join(BS_DIR, "SliderGroups", "Saturalia Belle.xml"),
                           {GROUP: names, "UBE": names, "UBE Outfits": names})
    skin_t = body.t if "bodice" not in extra else body.inv[body.orig_t["BaseShape"]][extra["bodice"]["keep_tris"]]
    compute_worn_ao(built, body.v, skin_t)
    log("ambient occlusion")
    motifs = {}
    for p in every:
        motifs.update(getattr(p, "motifs", None) or {})
    manifest = {"size": ATLAS, "layout": layout, "parts": [manifest_entry(p) for p in every], "stem": mk_export.STEM,
                "motifs": motifs}
    with open(os.path.join(WORK, "texture_manifest.pkl"), "wb") as f:
        pickle.dump(manifest, f)
    if not ONLY or "sword" in ONLY:
        build_sword(report)
    merge_report(report)
    log("done")


def merge_report(report):
    path = os.path.join(OUT, "meshes_report.json")
    old = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {"items": {}}
    old.setdefault("items", {}).update(report["items"])
    for k, v in report.items():
        if k != "items":
            old[k] = v
    with open(path, "w", encoding="utf-8") as f:
        json.dump(old, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


if __name__ == "__main__":
    main()
