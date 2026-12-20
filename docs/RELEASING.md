# Releasing

1. **Version.** The first release is 1.0. For a later one, add a section to `CHANGELOG.md` and pass the version to the
   build: `.\build.ps1 -Public -Version <x.y>` (the plugin header, `fomod\info.xml` and the archive names take it;
   update `fomod\info.xml` too).
2. **Build.** `.\build.ps1 -Public -Out out_public` (UBE's own sliders only; about 20 minutes: meshes and fitting, the
   3BA conversion, textures, plugins, packages). `tools\paths.local.json` must give this machine's paths (start from
   `tools\paths.example.json`). `out_public` keeps the personal build in `out` apart; never run both builds at once
   (they share `cache\parts_ube.pkl`). The archives land in `dist\`:
   - `Saturalia Belle - <version>.7z` (FOMOD: `00 Core`, `01 Textures 2K/4K/8K`, `02 UBE Patch`, `fomod`);
   - `Saturalia Belle - TineshBody Belle Presets - <version>.7z` (`CalienteTools\BodySlide\SliderPresets`,
     `README.txt`).
3. **Check the packages.**

   ```powershell
   python tools\dev\verify_packages.py 1.0 dist          # must end with PROBLEMS 0
   ```

   It tests the archives, the FOMOD folders, every model path the plugins name, the texture sizes of each option, the
   BodySlide data (UBE's own sliders, no add-on sliders, every project's ShapeData) and that no local path or personal
   preset name is in any file.
   - `fomod\ModuleConfig.xml` validates against the FOMOD 5.0 schema (`ModConfig5.0.xsd`).
   - Install the archive in Mod Organizer 2 (with and without UBE 2.0) and check the installer's choices.
4. **QA on the public build** (`out_public\data`, `MK_REF=ref_ube`; see `docs/DEVELOPMENT.md` for the commands):
   `tools\clip_test.py` (presets and animation poses, UBE), `tools\clip_corpus.py` for UBE and for CBBE 3BA
   (`MK_BODY=3ba`, `MK_REF=ref_3ba`), `tools\check_nif.py` on every NIF (`PROBLEMS 0`), BodySlide batch builds of both
   groups and `tools\dev\verify_bodyslide.py` on the output. `tools\qa_report.py` writes `docs\QA.md` and
   `docs\QA-3BA.md`. The public build's fit can differ from a personal build with add-on sliders: test the packages.
5. **Test in game** (new save and an existing one):
   - crafting every piece and Yulestar at a forge without perks, tempering at a workbench and a grindstone;
   - every piece on a CBBE 3BA character and, with the patch, on a UBE character, in first and third person, after a
     BodySlide batch build with Build Morphs (several presets, weights 0 and 100);
   - the briefs' fur waistband and hip bows while walking, running, sprinting, sneaking and sitting;
   - the flats' soles on the ground (not floating or sunk), their bows, and the stockings above them;
   - the capelet with the bodice, the sleeves with the capelet, the choker on the neck;
   - the enchantments' texts and effects (the Stockings and Flats' Muffle, the Choker's shout recovery), and Spirit of
     Saturalia switching on with the sixth piece and off when one is removed;
   - Yulestar: the frost damage and the health absorb on every hit, the inventory showing no charge bar, the scabbard
     on the hip, the inventory preview and dropped items.
6. **Nexus Mods** ([page 204148](https://www.nexusmods.com/skyrimspecialedition/mods/204148)). Main file and optional
   file as in `docs/NEXUS.md`; update the version, the files and the changelog there. Images: in-game screenshots, no
   text or watermark on the cover.
7. **GitHub.** Push `main`, tag `v<x.y>` and attach both archives to the release with their SHA-256, under names
   without spaces (`Saturalia-Belle-<x.y>.7z`, `Saturalia-Belle-TineshBody-Belle-Presets-<x.y>.7z`; GitHub turns
   spaces into dots). Update the download table in the README.
