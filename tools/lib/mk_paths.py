"""Paths of the machine the build runs on: the game's Data folder, the Mod Organizer 2 mods folder and the folder
names of the mods the build reads (UBE 2.0, CBBE 3BA, CBBE, XP32 Maximum Skeleton Special Extended), the tools
(7-Zip, texconv, Blender's PyNifly) and the personal install folders (build.ps1 -Install and the development checks).

They are read from tools/paths.local.json, which is not versioned (start from tools/paths.example.json). An
environment variable wins over the file: MK_GAME, MK_MODS, MK_7Z, MK_TEXCONV, MK_PYNIFLY. Without either, the tools
are looked up on PATH and the mod folders take their usual names."""
import json
import os

LOCAL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paths.local.json")

_cfg = {}
if os.path.exists(LOCAL):
    with open(LOCAL, encoding="utf-8") as f:
        _cfg = json.load(f)

ENV = {"game_data": "MK_GAME", "mods": "MK_MODS", "sevenzip": "MK_7Z", "texconv": "MK_TEXCONV",
       "pynifly": "MK_PYNIFLY"}
DEFAULTS = {"sevenzip": "7z", "texconv": "texconv"}
# folder names in the mods folder; "ube_addon" is an optional add-on to UBE's slider sets (used by personal builds
# when installed, never by the release packages)
MOD_FOLDERS = {"ube": "UBE 2.0 - Ultimate Body Enhancer", "ube_addon": "",
               "xpmsse": "XP32 Maximum Skeleton Special Extended", "cbbe3ba": "CBBE 3BA",
               "cbbe": "Caliente's Beautiful Bodies Enhancer -CBBE-"}


def get(key, default=""):
    """A path or tool: its environment variable, else the local file, else the default."""
    env = ENV.get(key)
    if env and os.environ.get(env):
        return os.environ[env]
    return _cfg.get(key) or DEFAULTS.get(key) or default


MODS = get("mods")


def mod_folder(key):
    """The folder of a mod the build reads ("" for an optional mod that is not set)."""
    name = _cfg.get("mod_folders", {}).get(key, MOD_FOLDERS[key])
    return os.path.join(MODS, name) if name else ""


def install_folder(key):
    """A personal install folder in the mods folder ("outfit", "presets", "bodyslide_output_ube",
    "bodyslide_output_3ba"); "" when it is not set."""
    name = _cfg.get("install", {}).get(key, "")
    return os.path.join(MODS, name) if name else ""


def private_roots():
    """The first folder of every absolute path in the local file and the environment ("X:\\Folder"): text that must
    never reach a package."""
    values = [os.environ.get(e, "") for e in ENV.values()]

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, str):
            values.append(v)
    walk(_cfg)
    roots = set()
    for v in values:
        drive, rest = os.path.splitdrive(v)
        first = rest.replace("/", "\\").strip("\\").split("\\")[0]
        if drive and first:
            roots.add(drive + "\\" + first)
    return sorted(roots)
