"""Checks the release packages of Saturalia Belle.

  python tools\\dev\\verify_packages.py [version] [dist folder] [resolutions, e.g. 2K,4K,8K]

Main archive "Saturalia Belle - <version>.7z" (FOMOD): archive integrity; the layout ("00 Core" for CBBE 3BA,
"01 Textures 2K/4K/8K", "02 UBE Patch", "fomod"); every folder the FOMOD installs is there and every folder there is
installed by the FOMOD; the plugins; every model path a plugin names exists in the folder it is installed with; DDS
sizes and mips per resolution (Yulestar's atlas one size smaller); the BodySlide data (UBE's own sliders all there,
no add-on sliders; the 3BA projects); no PBR files; no personal data in any text, plugin or mesh file.
Presets archive "Saturalia Belle - TineshBody Belle Presets - <version>.7z": the two presets, their slider sets."""
import hashlib
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools", "lib"))
import mk_paths  # noqa: E402

SEVENZIP = mk_paths.get("sevenzip")     # tools/paths.local.json or MK_7Z, else 7z on PATH
VERSION = sys.argv[1] if len(sys.argv) > 1 else "1.0"
DIST = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "dist")
SIZES = {"2K": 2048, "4K": 4096, "8K": 8192}
if len(sys.argv) > 3:
    SIZES = {k: v for k, v in SIZES.items() if k in sys.argv[3].split(",")}
# the sliders of an add-on to the UBE slider sets, when it is installed: none may reach a package
ADDON = (os.path.join(mk_paths.mod_folder("ube_addon"), r"CalienteTools\Bodyslide\SliderSets")
         if mk_paths.mod_folder("ube_addon") else "")
UBE_SETS = os.path.join(mk_paths.mod_folder("ube"), "CalienteTools", "BodySlide", "SliderSets")
UBE_OWN = ("FitnessDetails_2.0", "Hip_narrow", "Skinny2.0")
TEX = os.path.join("textures", "Tinesh", "SaturaliaBelle")
# (name, size as a fraction of the option's size)
TEXTURES = [("SaturaliaBelle.dds", 1), ("SaturaliaBelle_n.dds", 1), ("SaturaliaBelle_m.dds", 4),
            ("Yulestar.dds", 2), ("Yulestar_n.dds", 2), ("Yulestar_m.dds", 8), ("Yulestar_g.dds", 8)]
ITEMS = ("bodice", "briefs", "capelet", "sleeves", "stockings", "choker")
# pieces of 1.0's first build that left the set (the skirt and its SMP system, the fascinator hat): none of their
# files may reach a package
GONE = re.compile(r"(^|[\\/])(skirt|fascinator)[^\\/]*$|[\\/]meshes[\\/].*\.xml$", re.I)
# text that must never be in a package: local paths (the first folder of every path in tools/paths.local.json), the
# add-on, the personal test presets' names and any word listed under "private_words" in tools/presets.local.json (the
# local files are not tracked)
PRIVATE = [b"C:\\Users", b"Necoco"] + [r.encode("utf-8") for r in mk_paths.private_roots()]
try:
    import json
    import mk_testpresets
    PRIVATE += sorted({n.encode("utf-8") for n in mk_testpresets.TEST_PRESETS
                       if n not in ("TineshBody", mk_testpresets.ZEROED) and " - " in n})
    if os.path.exists(mk_testpresets.LOCAL):
        PRIVATE += [w.encode("utf-8") for w in json.load(open(mk_testpresets.LOCAL, encoding="utf-8"))
                    .get("private_words", [])]
except Exception:
    pass
problems = []


def bad(msg):
    problems.append(msg)
    print("PROBLEM:", msg)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dds_size(path):
    with open(path, "rb") as f:
        head = f.read(148)
    h, w = struct.unpack_from("<II", head, 12)
    mips = struct.unpack_from("<I", head, 28)[0]
    return w, h, mips


def addon_slider_names():
    """The add-on's own sliders: those of its slider sets that UBE's own sets do not have."""
    names = set()
    if not os.path.isdir(ADDON):
        return names
    for f in os.listdir(ADDON):
        for s in ET.parse(os.path.join(ADDON, f)).getroot().iter("Slider"):
            if any("Necoco" in (d.text or "") for d in s.iter("Data")):
                names.add(s.get("name"))
    if os.path.isdir(UBE_SETS):
        for f in os.listdir(UBE_SETS):
            if f.startswith("UBE SE 2.0 Release") and f.endswith(".osp"):
                names -= {s.get("name") for s in ET.parse(os.path.join(UBE_SETS, f)).getroot().iter("Slider")}
    return names


def osp_sliders(path):
    return {s.get("name") for s in ET.parse(path).getroot().iter("Slider")}


def check_private(root, name):
    for d, _, fs in os.walk(root):
        for f in fs:
            if not f.lower().endswith((".xml", ".osp", ".osd", ".json", ".esp", ".txt", ".ini", ".tri", ".nif",
                                       ".md")):
                continue
            data = open(os.path.join(d, f), "rb").read()
            for word in PRIVATE:
                if word in data:
                    bad("%s: %r in %s" % (name, word.decode(), os.path.relpath(os.path.join(d, f), root)))


def plugin_models(esp):
    """Model paths named in a plugin (MODL/MOD2/MOD3/MOD4... subrecords hold plain strings)."""
    data = open(esp, "rb").read()
    return sorted({m.decode("cp1252") for m in re.findall(rb"[ -~]+?\.nif", data, re.I)
                   if b"\\" in m and b"Tinesh" in m})


def extract(arc, out):
    t = subprocess.run([SEVENZIP, "t", arc], capture_output=True, text=True)
    if "Everything is Ok" not in t.stdout:
        bad("7z t failed: " + os.path.basename(arc))
    subprocess.run([SEVENZIP, "x", "-y", "-o" + out, arc], capture_output=True, check=True)
    return [os.path.relpath(os.path.join(d, f), out) for d, _, fs in os.walk(out) for f in fs]


def check_fomod(out):
    cfg = os.path.join(out, "fomod", "ModuleConfig.xml")
    info = os.path.join(out, "fomod", "info.xml")
    for p in (cfg, info):
        if not os.path.exists(p):
            bad("missing fomod\\" + os.path.basename(p))
            return set()
    root = ET.parse(cfg).getroot()
    sources = {e.get("source") for e in root.iter() if e.tag in ("folder", "file")}
    for s in sorted(sources):
        if not os.path.exists(os.path.join(out, s)):
            bad("FOMOD installs a missing source: " + s)
    v = ET.parse(info).getroot().findtext("Version")
    if v != VERSION:
        bad("fomod\\info.xml version %r" % v)
    return sources


def main():
    tmp = tempfile.mkdtemp(prefix="sb_pkg_")
    name = "Saturalia Belle - %s.7z" % VERSION
    arc = os.path.join(DIST, name)
    if not os.path.exists(arc):
        bad("missing " + name)
        return 1
    out = os.path.join(tmp, "main")
    files = extract(arc, out)
    check_private(out, name)
    tops = sorted({f.split(os.sep)[0] for f in files})
    want = sorted(["00 Core", "02 UBE Patch", "fomod"] + ["01 Textures %s" % r for r in ("2K", "4K", "8K")])
    if tops != want:
        bad("%s: top level %s" % (name, tops))
    sources = check_fomod(out)
    for t in tops:
        if t != "fomod" and t not in sources:
            bad("folder not installed by the FOMOD: " + t)
    if any(re.search(r"(_rmaos|_p)\.dds$|PBRNifPatcher|[\\/]pbr[\\/]", f, re.I) for f in files):
        bad("PBR files in the package")
    for f in files:
        if GONE.search(f):
            bad("%s: a file of a piece no longer in the set: %s" % (name, f))
    core, ube = os.path.join(out, "00 Core"), os.path.join(out, "02 UBE Patch")
    need = [os.path.join(core, "[Tinesh] Saturalia Belle.esp"), os.path.join(ube, "[Tinesh] Saturalia Belle UBE patch.esp")]
    shared = os.path.join(core, "meshes", "Tinesh", "SaturaliaBelle")
    need += [os.path.join(shared, "yulestar.nif")]
    need += [os.path.join(shared, "%s_gnd.nif" % k) for k in ITEMS]
    for k in ITEMS:
        for body, base in (("3ba", shared), ("ube", os.path.join(ube, "meshes", "!UBE", "Tinesh", "SaturaliaBelle"))):
            need += [os.path.join(base, "%s_%d.nif" % (k, w)) for w in (0, 1)] + [os.path.join(base, k + ".tri")]
    for p in need:
        if not os.path.exists(p):
            bad("%s: missing %s" % (name, os.path.relpath(p, out)))
    # every model a plugin names, in the folders installed with it (the UBE patch's ARMAs: core + patch)
    for esp, roots in ((need[0], [core]), (need[1], [core, ube])):
        if not os.path.exists(esp):
            continue
        models = plugin_models(esp)
        miss = [m for m in models if not any(os.path.exists(os.path.join(r, "meshes", m)) for r in roots)]
        for m in miss:
            bad("%s names a model not in the package: %s" % (os.path.basename(esp), m))
        print("%-46s %d model paths, all present: %s" % (os.path.basename(esp), len(models), not miss))
    # textures per option
    for res, px in SIZES.items():
        tex = os.path.join(out, "01 Textures " + res, TEX)
        for fname, frac in TEXTURES:
            p = os.path.join(tex, fname)
            if not os.path.exists(p):
                bad("%s: missing %s" % (res, fname))
                continue
            w, h, mips = dds_size(p)
            size = max(px // frac, 256)
            if (w, h) != (size, size) or mips != int(round(math.log2(max(w, h)))) + 1:
                bad("%s: %s is %dx%d with %d mips (want %d)" % (res, fname, w, h, mips, size))
        extra = sorted(set(os.listdir(tex)) - {f for f, _ in TEXTURES}) if os.path.isdir(tex) else []
        if extra:
            bad("%s: unexpected files %s" % (res, extra))
    # BodySlide data
    addon = addon_slider_names()
    ube_osp = os.path.join(ube, "CalienteTools", "BodySlide", "SliderSets", "Saturalia Belle.osp")
    osp3 = os.path.join(core, "CalienteTools", "BodySlide", "SliderSets", "Saturalia Belle 3BA.osp")
    for osp, label in ((ube_osp, "UBE"), (osp3, "3BA")):
        if not os.path.exists(osp):
            bad("missing %s slider set" % label)
            continue
        sl = osp_sliders(osp)
        sets = list(ET.parse(osp).getroot().iter("SliderSet"))
        sd = os.path.join(os.path.dirname(os.path.dirname(osp)), "ShapeData")
        for s in sets:
            src = s.findtext("SourceFile")
            folder = s.findtext("DataFolder")
            if not os.path.exists(os.path.join(sd, folder, src)):
                bad("%s project %s: missing ShapeData %s\\%s" % (label, s.get("name"), folder, src))
        if label == "UBE":
            if sl & addon:
                bad("add-on sliders in the UBE BodySlide data: %s" % sorted(sl & addon)[:10])
            missing = [s for s in UBE_OWN if s not in sl]
            if missing:
                bad("UBE sliders missing: %s" % missing)
        print("%-46s %d projects, %d sliders" % ("BodySlide " + label, len(sets), len(sl)))
    # the presets
    pname = "Saturalia Belle - TineshBody Belle Presets - %s.7z" % VERSION
    parc = os.path.join(DIST, pname)
    if not os.path.exists(parc):
        bad("missing " + pname)
    else:
        pout = os.path.join(tmp, "presets")
        pfiles = extract(parc, pout)
        check_private(pout, pname)
        sp = os.path.join("CalienteTools", "BodySlide", "SliderPresets")
        want = sorted([os.path.join(sp, "TineshBody Belle - CBBE 3BA.xml"), os.path.join(sp, "TineshBody Belle - UBE.xml"),
                       "README.txt"])
        if sorted(pfiles) != want:
            bad("%s: files %s" % (pname, sorted(pfiles)))
        for f in want[:-1]:
            if f in pfiles:
                pr = ET.parse(os.path.join(pout, f)).getroot()
                for p in pr.iter("Preset"):
                    print("%-46s set %r, %d sliders" % (p.get("name"), p.get("set"), len(list(p.iter("SetSlider")))))
    for a in (arc, parc):
        if os.path.exists(a):
            print("SHA-256 %s  %s (%.1f MB)" % (sha(a), os.path.basename(a), os.path.getsize(a) / 2 ** 20))
    print("PROBLEMS", len(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    tmp_root = tempfile.gettempdir()
    before = {d for d in os.listdir(tmp_root) if d.startswith("sb_pkg_")}
    try:
        code = main()
    finally:
        # the packages are extracted into a temporary folder: remove it
        import shutil
        for d in os.listdir(tmp_root):
            if d.startswith("sb_pkg_") and d not in before:
                shutil.rmtree(os.path.join(tmp_root, d), ignore_errors=True)
    sys.exit(code)
