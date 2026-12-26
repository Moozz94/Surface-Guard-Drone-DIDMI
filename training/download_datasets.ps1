<#
.SYNOPSIS
  Resumable downloader for DIDMI Surface Guard external datasets.
  Keeps commercial-compatible and non-commercial datasets strictly separated under data/raw/.
#>
param(
  [ValidateSet("commercial", "non-commercial", "all", "tartanair-extra")]
  [string]$Set = "commercial",
  [string]$DataRoot = "data\raw"
)

$ErrorActionPreference = "Stop"

# Keep HF/xet cache off C: (put next to DataRoot on the larger drive)
$hfCache = Join-Path $DataRoot ".hf_cache"
New-Item -ItemType Directory -Force -Path $hfCache | Out-Null
$env:HF_HOME = $hfCache
$env:HF_XET_CACHE = Join-Path $hfCache "xet"

function Invoke-HFRepo($RepoId, $OutDir, $PatternsJson = "null") {
  New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
  $py = @"
from huggingface_hub import snapshot_download
patterns = $PatternsJson
kwargs = dict(repo_id='$RepoId', repo_type='dataset', local_dir=r'$OutDir')
if patterns:
    kwargs['allow_patterns'] = patterns
print('DONE:', snapshot_download(**kwargs))
"@
  uv run --no-project --with huggingface_hub python -c $py
}

if ($Set -in @("commercial", "all")) {
  # CC BY-SA 4.0 — 3,269 real UAV frames + masks (0.79 GB)
  Invoke-HFRepo "dronefreak/Aeroscapes" (Join-Path $DataRoot "commercial\aeroscapes")

  # CDLA-Permissive-1.0 — FloodNet EarthVision 2021 (~12.84 GB)
  New-Item -ItemType Directory -Force -Path (Join-Path $DataRoot "commercial\floodnet") | Out-Null
  uv run --no-project --with huggingface_hub python -c "from huggingface_hub import hf_hub_download; print('DONE:', hf_hub_download(repo_id='torchgeo/floodnet', repo_type='dataset', filename='floodnet.zip', local_dir=r'$(Join-Path $DataRoot 'commercial\floodnet')'))"

  # CC BY 4.0 — TartanAir V2 TerrainBlending downward camera RGB + Depth + Seg (5.51 GB)
  Invoke-HFRepo "theairlabcmu/tartanair2" (Join-Path $DataRoot "commercial\tartanair_v2") "['TerrainBlending/Data_easy/image_lcam_bottom.zip','TerrainBlending/Data_easy/depth_lcam_bottom.zip','TerrainBlending/Data_easy/seg_lcam_bottom.zip']"
}

if ($Set -eq "tartanair-extra") {
  # CC BY 4.0 — Optional heavier downward-camera envs: Ocean (9.71 GB), SeasonalForestSpring (14.8 GB), GreatMarsh (66.4 GB)
  Invoke-HFRepo "theairlabcmu/tartanair2" (Join-Path $DataRoot "commercial\tartanair_v2") "['Ocean/Data_easy/image_lcam_bottom.zip','Ocean/Data_easy/depth_lcam_bottom.zip','Ocean/Data_easy/seg_lcam_bottom.zip']"
}

if ($Set -in @("non-commercial", "all")) {
  # CC BY-NC-SA 4.0 — RESEARCH ONLY, DO NOT SHIP COMMERCIALLY (6.52 GB)
  Invoke-HFRepo "dronefreak/UAVid-2020" (Join-Path $DataRoot "non_commercial_research_only\UAVid-2020")
}

if ($Set -eq "all") {
  # OpenEarthMap (9.10 GB) — Zenodo tagged CC BY 4.0, mixed upstream source tile licenses!
  New-Item -ItemType Directory -Force -Path (Join-Path $DataRoot "verify_source_license") | Out-Null
  curl.exe -L -C - --retry 5 --retry-delay 5 -o (Join-Path $DataRoot "verify_source_license\OpenEarthMap.zip") "https://zenodo.org/records/7223446/files/OpenEarthMap.zip?download=1"
}
