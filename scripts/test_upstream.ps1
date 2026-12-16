# OpenCV imread on Windows can fail on a non-ASCII absolute checkout path.
# Stage tracked files only, and point the unchanged tests to the original dataset.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/..").Path
$repo = Join-Path $root 'external/SEM-FASTGym'
$py = Join-Path $root '.venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
$stage = Join-Path ([System.IO.Path]::GetTempPath()) ("sem-" + [guid]::NewGuid().ToString("N").Substring(0,8))
New-Item -ItemType Directory -Path $stage | Out-Null
if ($stage -match '[^\x00-\x7f]') { throw "Use an ASCII TEMP directory for the OpenCV tests." }
$revision = (git -C $repo rev-parse HEAD)
if ($LASTEXITCODE -ne 0 -or $revision -ne '95d5048c8623050ba747a8a16940952c23c87350') {
    throw 'Unexpected upstream revision.'
}
git -C $repo archive -o "$stage/source.zip" HEAD
if ($LASTEXITCODE -ne 0) { throw 'git archive failed' }
[System.IO.Compression.ZipFile]::ExtractToDirectory("$stage/source.zip", $stage)
New-Item -ItemType Junction -Path "$stage/data" -Target "$repo/data" | Out-Null
try {
    Write-Output "Testing $revision in $stage"
    & $py -m pytest -q -rs "$stage/tests" --tb=short
    if ($LASTEXITCODE -ne 0) { throw 'Upstream tests failed' }
} finally {
    $link = Get-Item -LiteralPath "$stage/data"
    if ($link.LinkType -eq 'Junction' -and $link.Target -eq (Join-Path $repo 'data')) {
        Remove-Item -LiteralPath $link.FullName
    }
}
