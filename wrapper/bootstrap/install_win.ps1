# Optional Windows starter for the F5-TTS wrapper (SPEC §3).
# Used only when no Python is available to run bootstrap.py directly: it fetches
# uv, then runs bootstrap.py via uv's managed Python. Invoke hidden from C#:
#   powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File install_win.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
# Same pin as UV_VERSION/UV_ASSETS in bootstrap.py (uv >= 0.14 refuses AMD's ROCm wheels).
$uvVersion = "0.13.17"
$uvSha256 = "36f0b1614657755db8782842a627bc56f293a6275cfc5d14fa2d62b215646a55"
$uvDir = Join-Path (Join-Path $root ".uv") $uvVersion
$uv = Join-Path $uvDir "uv.exe"

if (-not (Test-Path $uv)) {
    $tmp = Join-Path (Join-Path $root ".uv") ("tmp-" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $tmp | Out-Null
    try {
        $candidate = Join-Path $tmp "uv.exe"
        $found = ""
        $existing = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($existing) {
            try {
                Copy-Item $existing.Source $candidate
                $found = "$(& $candidate --version)"
            } catch { $found = "" }
        }
        if (($found -split " ")[1] -ne $uvVersion) {
            $asset = "uv-x86_64-pc-windows-msvc.zip"
            $url = "https://github.com/astral-sh/uv/releases/download/$uvVersion/$asset"
            $zip = Join-Path $tmp $asset
            Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip
            $sha = [System.Security.Cryptography.SHA256]::Create()
            $stream = [System.IO.File]::OpenRead($zip)
            try { $hash = [BitConverter]::ToString($sha.ComputeHash($stream)).Replace("-", "").ToLower() }
            finally { $stream.Dispose(); $sha.Dispose() }
            if ($hash -ne $uvSha256) { throw "Checksum mismatch for ${url}: expected $uvSha256, got $hash" }
            # Its own folder: expanding over the rejected copy could leave that one in place.
            $extracted = Join-Path $tmp "extracted"
            Expand-Archive -Path $zip -DestinationPath $extracted -Force
            $candidate = Join-Path $extracted "uv.exe"
        }
        New-Item -ItemType Directory -Force -Path $uvDir | Out-Null
        Move-Item -Path $candidate -Destination $uv -Force
    } finally {
        Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# Run the bootstrap with uv's managed Python, forwarding all args (e.g. --start).
# --no-project is REQUIRED: this script's cwd may be the wrapper dir (which has a
# pyproject.toml). Without it, `uv run` treats that as a project and auto-creates
# AND syncs `.venv` from pyproject (f5-tts → torch 2.12+cpu + torchcodec from
# PyPI) *before* bootstrap.py runs — clobbering the carefully pinned torch
# (2.7.0+cu128, no torchcodec) that step_deps installs. bootstrap.py owns .venv.
& $uv run --no-project --python 3.11 python (Join-Path $PSScriptRoot "bootstrap.py") @args
exit $LASTEXITCODE
