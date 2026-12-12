"""Clipping test over every installed body preset (runs inside Blender for the ray casts).

  blender -b --factory-startup --python tools/clip_corpus.py -- <work> <out_data> <report_dir> [--sliders]

The static tests of tools/clip_test.py (same surfaces, same poke rule: a covered skin vertex that ends up more than
0.05 outside the garment), on three sets of bodies (mk_preset.fit_samples): every installed preset at weights 0,
0.5 and 1 plus the extra samples; mixes of those presets; each slider alone at the ends of the range the presets use.
UBE by default (UBE presets); MK_BODY=3ba with MK_REF=ref_3ba tests the CBBE 3BA projects on the CBBE/3BA presets.
--sliders also lists, per test, the sliders that poke on their own. Writes <report_dir>/clip_corpus[_3ba].json."""
import json
import os
import re
import sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
for sub in ("lib", "pieces", ""):
    sys.path.insert(0, os.path.join(TOOLS, sub))
import clip_test as C  # noqa: E402  (reads argv: <work> <data> <out>)
import mk_preset  # noqa: E402


def run(tests, sets):
    res = {}
    for name, skins, garments, parallel in tests:
        sv0, st0 = C.merge([(s.v, s.t) for s in skins])
        gv0, gt0 = C.merge([(g.v, g.t) for g in garments])
        idx = C.candidates(sv0, st0, gv0, gt0, parallel=parallel)
        rest_n = C.welded_normals(sv0, st0)
        row = {"covered": int(len(idx))}
        for set_name, samples in sets.items():
            bad, worst, presets, verts = 0, 0.0, set(), 0
            worst_name = ""
            C.TURNED[0] = 0
            for pname, vals in samples:
                sv, st = C.merge([(s.morphed(vals), s.t) for s in skins])
                gv, gt = C.merge([(g.morphed(vals), g.t) for g in garments])
                n, dmax, _ = C.pokes(sv, st, idx, gv, gt, rest_n=rest_n, normals=rest_n)
                if n:
                    bad += 1
                    verts += n
                    if dmax > worst:
                        worst, worst_name = dmax, pname
                    presets.add(re.sub(r" @\d+$", "", pname))
            row[set_name] = {"samples": len(samples), "with_pokes": bad, "presets": len(presets),
                             "poked_verts": verts, "worst": round(worst, 3), "worst_sample": worst_name,
                             "turned_over_skin_verts": C.TURNED[0]}
        res[name] = row
        C.log("%-22s %s" % (name, " | ".join("%s %d/%d (%d presets) worst %.2f [turned %d]" % (
            k, v["with_pokes"], v["samples"], v["presets"], v["worst"], v["turned_over_skin_verts"])
            for k, v in row.items() if k != "covered")))
    return res


def main():
    os.makedirs(C.OUT, exist_ok=True)
    body, attrs, full_body, projects, tests = C.load_all()
    real, synth, ends = mk_preset.fit_samples(attrs, C.WORK, set_filter="CBBE" if C.BODY == "3ba" else "UBE")
    # presets as named in their files (weights 0/50/100 kept apart)
    n_extra = len(mk_preset.extra_samples(C.WORK)) if C.BODY != "3ba" else 0
    if C.BODY == "3ba":
        real = [s for s in real if s[0] not in {n for n, _ in mk_preset.extra_samples(C.WORK)}]
    real = [("%s @%s" % (n, k % 3 * 50) if k < len(real) - n_extra else n, v) for k, (n, v) in enumerate(real)]
    C.log("%s: %d projects, %d tests; %d preset samples, %d mixed, %d slider ends"
          % (C.BODY, len(projects), len(tests), len(real), len(synth), len(ends)))
    out = {"body": C.BODY, "static": run(tests, {"presets": real, "mixed": synth, "slider_ends": ends})}
    if "--sliders" in sys.argv:
        per = {}
        for name, skins, garments, parallel in tests:
            sv0, st0 = C.merge([(s.v, s.t) for s in skins])
            gv0, gt0 = C.merge([(g.v, g.t) for g in garments])
            idx = C.candidates(sv0, st0, gv0, gt0, parallel=parallel)
            rest_n = C.welded_normals(sv0, st0)
            rows = []
            for pname, vals in ends:
                sv, st = C.merge([(s.morphed(vals), s.t) for s in skins])
                gv, gt = C.merge([(g.morphed(vals), g.t) for g in garments])
                k, dmax, _ = C.pokes(sv, st, idx, gv, gt, rest_n=rest_n, normals=rest_n)
                if k:
                    rows.append((round(dmax, 3), k, pname))
            rows.sort(reverse=True)
            per[name] = rows
            if rows:
                C.log("  %s: %s" % (name, "; ".join("%s -> %d (%.2f)" % (p, k, d) for d, k, p in rows[:8])))
        out["sliders"] = per
    name = "clip_corpus_3ba.json" if C.BODY == "3ba" else "clip_corpus.json"
    json.dump(out, open(os.path.join(C.OUT, name), "w"), indent=1)
    C.log("report written")


main()
