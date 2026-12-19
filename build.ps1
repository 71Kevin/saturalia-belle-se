<#
.SYNOPSIS
    Builds Tinesh's Saturalia Belle for Skyrim SE/AE (CBBE 3BA and UBE) and packages it as one FOMOD archive with a
    choice of 2K, 4K or 8K textures, plus the optional body presets archive.

.DESCRIPTION
    1. Reference data (UBE body, feet, hands, head, sliders, test presets, skeleton; CBBE 3BA) from the Mod Organizer 2
       mods folder -> -Work\ref, ref_ube, ref_3ba (tools\extract_refs.py, only if missing).
    2. Meshes, BodySlide projects, ground models and Yulestar (tools\build_meshes.py,
       Blender); the CBBE 3BA version converted from the UBE pieces (tools\build_3ba.py).
    3. Texture atlases painted at 8192 px and reduced to 4096 and 2048 px (tools\make_textures.py; Yulestar's own
       atlas one size smaller in every option: its texel density matches the outfit's).
    4. Plugins "[Tinesh] Saturalia Belle.esp" and "[Tinesh] Saturalia Belle UBE patch.esp" (plugin\, Mutagen).
    5. Packages in -Packages:
         Saturalia Belle - <version>.7z                    FOMOD: core (CBBE 3BA) + 2K/4K/8K textures + UBE patch
         Saturalia Belle - TineshBody Belle Presets - <version>.7z   the two BodySlide presets (3BA and UBE)
    With -Install the chosen resolution (core + textures + UBE patch, what the installer does with UBE chosen) replaces
    the contents of the Mod Organizer 2 mod folder (meta.ini kept), and the presets go to their own mod folder; Mod
    Organizer 2 must be closed.
    With -Public the UBE BodySlide data carry only UBE's own sliders (an add-on's sliders, such as the Necoco
    add-on's, are left out: their data are not ours to redistribute). Release packages are always built with -Public.

    The paths of this machine (the game's Data folder, the Mod Organizer 2 mods folder and the mods' folder names, the
    tools, the -Install folders) come from tools\paths.local.json, which is not versioned (start from
    tools\paths.example.json); a parameter wins over the file. Tools that are not set are looked up on PATH.

.EXAMPLE
    .\build.ps1 -Public -Out out_public     # the release packages
    .\build.ps1 -Install                    # a personal build installed into the Mod Organizer 2 folders (8K)
#>
param(
    [string] $Version = "1.0",
    [string] $Work = "$PSScriptRoot\cache",
    [string] $Out = "$PSScriptRoot\out",
    [string] $Packages = "$PSScriptRoot\dist",
    [string] $Game = "",
    [string] $Mods = "",
    [string] $ModFolder = "",
    [string] $PresetsFolder = "",
    [string] $Blender = "",
    [string] $SevenZip = "",
    [string] $Dotnet = "",
    [ValidateSet("2K", "4K", "8K")] [string] $InstallResolution = "8K",
    [string[]] $Resolutions = @("2K", "4K", "8K"),
    [switch] $SkipMeshes,
    [switch] $SkipTextures,
    [switch] $SkipPackages,
    [switch] $Install,
    [switch] $Public,
    [switch] $NoCBBE3BA
)
$ErrorActionPreference = "Continue"
# relative folders are taken from the current folder; made absolute here, or 7-Zip stores them inside the archive
$Work, $Out, $Packages = foreach ($folder in @($Work, $Out, $Packages)) {
    $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($folder)
}
$localPaths = Join-Path $PSScriptRoot "tools\paths.local.json"
$paths = $(if (Test-Path -LiteralPath $localPaths) {
        Get-Content -LiteralPath $localPaths -Raw -Encoding UTF8 | ConvertFrom-Json })

function Get-ConfiguredPath([string] $Value, [string] $Key, [string] $Default = "") {
    # a parameter, else tools\paths.local.json, else the default
    if ($Value) { return $Value }
    if ($paths -and $paths.$Key) { return [string] $paths.$Key }
    return $Default
}

function Get-ModFolder([string] $Section, [string] $Key, [string] $Default = "") {
    # a folder name of tools\paths.local.json's mod_folders or install section, in the mods folder
    $name = $Default
    if ($paths -and $paths.$Section -and $paths.$Section.$Key) { $name = [string] $paths.$Section.$Key }
    if ($name) { return Join-Path $Mods $name }
    return ""
}

$Game = Get-ConfiguredPath $Game "game_data"
$Mods = Get-ConfiguredPath $Mods "mods"
$Blender = Get-ConfiguredPath $Blender "blender" "blender"
$SevenZip = Get-ConfiguredPath $SevenZip "sevenzip" "7z"
$Dotnet = Get-ConfiguredPath $Dotnet "dotnet" "dotnet"
if (-not $Game -or -not $Mods) {
    throw "Set game_data and mods in tools\paths.local.json (see tools\paths.example.json) or pass -Game and -Mods"
}
if ($Install) {
    if (-not $ModFolder) { $ModFolder = Get-ModFolder "install" "outfit" }
    if (-not $PresetsFolder) { $PresetsFolder = Get-ModFolder "install" "presets" }
    if (-not $ModFolder -or -not $PresetsFolder) {
        throw "Set install.outfit and install.presets in tools\paths.local.json or pass -ModFolder and -PresetsFolder"
    }
}
$env:MK_MODS = $Mods
$env:MK_PUBLIC = $(if ($Public) { "1" } else { "" })
$refName = $(if ($Public) { "ref_ube" } else { "ref" })
$env:MK_REF = $refName
if ([System.IO.Path]::IsPathRooted($Dotnet)) { $env:DOTNET_ROOT = Split-Path $Dotnet }
$env:DOTNET_CLI_TELEMETRY_OPTOUT = "1"
$data = Join-Path $Out "data"
$textureSets = Join-Path $Out "textures"
$report = Join-Path $Out "meshes_report.json"
$ube = Join-Path (Get-ModFolder "mod_folders" "ube" "UBE 2.0 - Ultimate Body Enhancer") "UBE_AllRace.esp"

foreach ($r in @("ref", $refName) | Select-Object -Unique) {
    if (-not (Test-Path (Join-Path $Work "$r\body.pkl"))) {
        $pure = $(if ($r -eq "ref_ube") { "--pure" } else { "" })
        & $Blender --background --factory-startup --python "$PSScriptRoot\tools\extract_refs.py" -- (Join-Path $Work $r) $pure |
            Select-String -Pattern "sliders|presets|Error|Traceback"
        if (-not (Test-Path (Join-Path $Work "$r\body.pkl"))) { throw "Reference extraction failed" }
    }
}
$vanilla = Join-Path $Work "refs\vanilla"
$needed = @("meshes\armor\studded\male\body_go.nif", "meshes\weapons\steel\steelsword.nif",
    "meshes\weapons\steel\1stpersonsteelsword.nif")
foreach ($bsa in @("Skyrim - Meshes0.bsa", "Skyrim - Meshes1.bsa")) {
    $missing = $needed | Where-Object { -not (Test-Path (Join-Path $vanilla $_)) }
    if ($missing) { python "$PSScriptRoot\tools\lib\bsa_get.py" "$Game\$bsa" $vanilla @missing | Out-Null }
}
if (-not (Test-Path (Join-Path $Work "refs\ube_convref\3BA to UBE 2.0.nif")) -and -not $NoCBBE3BA) {
    throw "UBE's conversion reference '3BA to UBE 2.0' (nif + osd, from the UBE 2.0 files) is needed in $Work\refs\ube_convref"
}

if (-not $SkipMeshes) {
    foreach ($generated in @("meshes", "CalienteTools")) {
        $path = Join-Path $data $generated
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Recurse -Force }
    }
    if (Test-Path $report) { Remove-Item $report }
    $parts = Join-Path $Work "parts_ube.pkl"
    $env:MK_SAVE_PARTS = $(if ($NoCBBE3BA) { "" } else { $parts })
    & $Blender --background --factory-startup --python "$PSScriptRoot\tools\build_meshes.py" -- $Work $Out |
        Select-String -Pattern "public build|built|exported|first-person| vs |done|Error|Traceback"
    $env:MK_SAVE_PARTS = ""
    if (-not (Test-Path $report)) { throw "Mesh build failed" }
    if (-not $NoCBBE3BA) {
        if (-not (Test-Path (Join-Path $Work "ref_3ba\body.pkl"))) {
            & $Blender --background --factory-startup --python "$PSScriptRoot\tools\extract_refs.py" -- (Join-Path $Work "ref_3ba") --body 3ba |
                Select-String -Pattern "sliders|Error|Traceback"
        }
        & $Blender --background --factory-startup --python "$PSScriptRoot\tools\build_3ba.py" -- $Work $Out $parts |
            Select-String -Pattern "3BA|correspondence|converted| vs |done|Error|Traceback"
        if (-not (Select-String -Path $report -Pattern '"3ba"' -Quiet)) { throw "3BA conversion failed" }
        Remove-Item $parts
    }
}
if (-not $SkipTextures) {
    if (Test-Path -LiteralPath $textureSets) { Remove-Item -LiteralPath $textureSets -Recurse -Force }
    python "$PSScriptRoot\tools\make_textures.py" $Work $textureSets --sets ($Resolutions -join ",") |
        Select-String -Pattern "compressed|Error|Traceback"
    if ($LASTEXITCODE) { throw "Texture build failed" }
}

& $Dotnet run -c Release --project "$PSScriptRoot\plugin" -- "$Game\Skyrim.esm" $ube $data $report $Version
if ($LASTEXITCODE) { throw "Plugin generation failed" }

# the presets (tools\make_presets.py writes them into presets\)
$presetXml = @("$PSScriptRoot\presets\CalienteTools\BodySlide\SliderPresets\TineshBody Belle - CBBE 3BA.xml",
               "$PSScriptRoot\presets\CalienteTools\BodySlide\SliderPresets\TineshBody Belle - UBE.xml")

$stage = Join-Path $Out "package\main"
$split = Select-String -Path $report -Pattern '"3ba"' -Quiet
if (-not $SkipPackages -or $Install) {
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
    $core = Join-Path $stage "00 Core"
    $ubeDir = Join-Path $stage "02 UBE Patch"
    New-Item -ItemType Directory -Force $core, $ubeDir | Out-Null
    # core: the base plugin, the CBBE 3BA meshes and every shared model (ground models, Yulestar), the 3BA BodySlide
    # group
    Copy-Item -LiteralPath (Join-Path $data "[Tinesh] Saturalia Belle.esp") $core
    New-Item -ItemType Directory -Force (Join-Path $core "meshes") | Out-Null
    Copy-Item -LiteralPath (Join-Path $data "meshes\Tinesh") (Join-Path $core "meshes") -Recurse
    if ($split) {
        Copy-Item -LiteralPath (Join-Path $data "[Tinesh] Saturalia Belle UBE patch.esp") $ubeDir
        New-Item -ItemType Directory -Force (Join-Path $ubeDir "meshes\!UBE") | Out-Null
        Copy-Item -LiteralPath (Join-Path $data "meshes\!UBE\Tinesh") (Join-Path $ubeDir "meshes\!UBE") -Recurse
    }
    $pairs = @()
    if ($split) { $pairs += , @($core, "Saturalia Belle 3BA") }
    $pairs += , @($(if ($split) { $ubeDir } else { $core }), "Saturalia Belle")
    foreach ($pair in $pairs) {
        $bs = Join-Path $pair[0] "CalienteTools\BodySlide"
        New-Item -ItemType Directory -Force (Join-Path $bs "SliderSets"), (Join-Path $bs "SliderGroups"), (Join-Path $bs "ShapeData") | Out-Null
        Copy-Item -LiteralPath (Join-Path $data "CalienteTools\BodySlide\SliderSets\$($pair[1]).osp") (Join-Path $bs "SliderSets")
        Copy-Item -LiteralPath (Join-Path $data "CalienteTools\BodySlide\SliderGroups\$($pair[1]).xml") (Join-Path $bs "SliderGroups")
        Copy-Item -LiteralPath (Join-Path $data "CalienteTools\BodySlide\ShapeData\$($pair[1])") (Join-Path $bs "ShapeData") -Recurse
    }
    foreach ($res in $Resolutions) {
        $tex = Join-Path $stage "01 Textures $res\textures\Tinesh\SaturaliaBelle"
        New-Item -ItemType Directory -Force $tex | Out-Null
        Copy-Item (Join-Path $textureSets "$res\*.dds") $tex
    }
    Copy-Item -Recurse "$PSScriptRoot\fomod" $stage
}
if (-not $SkipPackages) {
    New-Item -ItemType Directory -Force $Packages | Out-Null
    $archive = Join-Path $Packages "Saturalia Belle - $Version.7z"
    if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }
    & $SevenZip a -t7z -mx=9 -ms=on $archive "$stage\*" | Out-Null
    if ($LASTEXITCODE) { throw "Packaging failed" }
    "{0}  {1:N1} MB" -f $archive, ((Get-Item -LiteralPath $archive).Length / 1MB)
    if ($presetXml | Where-Object { Test-Path -LiteralPath $_ }) {
        $parch = Join-Path $Packages "Saturalia Belle - TineshBody Belle Presets - $Version.7z"
        if (Test-Path -LiteralPath $parch) { Remove-Item -LiteralPath $parch -Force }
        Push-Location "$PSScriptRoot\presets"
        & $SevenZip a -t7z -mx=9 $parch "CalienteTools" "README.txt" | Out-Null
        Pop-Location
        "{0}  {1:N1} MB" -f $parch, ((Get-Item -LiteralPath $parch).Length / 1MB)
    }
}

if ($Install) {
    if (Get-Process ModOrganizer -ErrorAction SilentlyContinue) { throw "Close Mod Organizer 2 before installing." }
    $merged = Join-Path $Out "package\installed\$InstallResolution"
    if (Test-Path -LiteralPath $merged) { Remove-Item -LiteralPath $merged -Recurse -Force }
    New-Item -ItemType Directory -Force $merged | Out-Null
    foreach ($part in @("00 Core", "01 Textures $InstallResolution", "02 UBE Patch")) {
        $src = Join-Path $stage $part
        if (Test-Path -LiteralPath $src) {
            Get-ChildItem -LiteralPath $src | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $merged -Recurse -Force }
        }
    }
    New-Item -ItemType Directory -Force -Path $ModFolder | Out-Null
    Get-ChildItem -LiteralPath $ModFolder | Where-Object { $_.Name -ne "meta.ini" } | Remove-Item -Recurse -Force
    Get-ChildItem -LiteralPath $merged | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $ModFolder -Recurse -Force }
    Write-Host "Installed $InstallResolution to $ModFolder"
    if ($presetXml | Where-Object { Test-Path -LiteralPath $_ }) {
        New-Item -ItemType Directory -Force -Path $PresetsFolder | Out-Null
        Get-ChildItem -LiteralPath $PresetsFolder | Where-Object { $_.Name -ne "meta.ini" } | Remove-Item -Recurse -Force
        Copy-Item -LiteralPath "$PSScriptRoot\presets\CalienteTools" -Destination $PresetsFolder -Recurse -Force
        Write-Host "Installed the presets to $PresetsFolder"
    }
}
