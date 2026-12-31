<#
  Manual, text-only benchmark weights. Requires PowerShell and curl.
  Ctrl+C keeps the partial file. Rerun with either mirror to resume.
  -Model 2B-Pair includes the 2B baseline. Existing files are verified.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateSet('2B', '2B-Pair', '27B')]
    [string]$Model,
    [ValidateSet('ModelScope', 'HuggingFace')]
    [string]$Source = 'ModelScope',
    [string]$Destination = (Join-Path (Split-Path -Parent $PSScriptRoot) 'models'),
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
if ($Model -eq '27B') {
    $repo = 'prism-ml/Ternary-Bonsai-2.5-27B-GGUF'
    $hf = '28a7093cc25bc151cc2b284c5570f12ce343fdcf'
    $files = @(
        @{
            Name = 'Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf'
            MS = '7d514b3e5efec2964456e23ddf012cc209b71ca8'
            Bytes = 6232818944
            SHA256 = 'e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431'
        }
    )
} else {
    $repo = 'prism-ml/Ternary-Bonsai-2-2B-gguf'
    $hf = 'a6032a5089ac27e96be3a80c7b42d1ad0bd89887'
    $files = @(
        @{
            Name = 'Ternary-Bonsai-2-2B-Q2_0.gguf'
            MS = 'e63a5ae2f23ecd158117aa1dbb93a5d13159936f'
            Bytes = 546689504
            SHA256 = 'c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650'
        }
        if ($Model -eq '2B-Pair') {
            @{
                Name = 'Ternary-Bonsai-2-2B-PTQ1_0.gguf'
                MS = 'e8000ab1c15de51e9d6d99bdf15b4d5e85caef41'
                Bytes = 429183456
                SHA256 = '36061ad406df8a4903a6db005be350c50fabfaf717f9ef0acf4b76adcd9929fa'
            }
        }
    )
}

$folder = Join-Path $Destination ($repo.Split('/')[1])
$folder = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($folder)
if (-not $DryRun) { [void][IO.Directory]::CreateDirectory($folder) }
foreach ($item in $files) {
    $name = $item.Name
    $target = Join-Path $folder $name
    $url = if ($Source -eq 'ModelScope') {
        "https://modelscope.cn/api/v1/models/$repo/repo?Revision=$($item.MS)&FilePath=$name"
    } else {
        "https://huggingface.co/$repo/resolve/$hf/${name}?download=true"
    }
    Write-Host "$Source | $($item.Bytes) bytes | $target"
    if ($DryRun) {
        Write-Output $url
        continue
    }

    $exists = Test-Path -LiteralPath $target -PathType Leaf
    $path = if ($exists) { $target } else { "$target.partial" }
    $offset = if (Test-Path -LiteralPath $path) { (Get-Item -LiteralPath $path).Length } else { 0 }
    if (-not $exists -and $offset -lt $item.Bytes) {
        $curl = if ($env:OS -eq 'Windows_NT') { 'curl.exe' } else { 'curl' }
        Write-Host "Starting at byte $offset. Ctrl+C to pause."
        & $curl -q --fail --location --proto '=https' --connect-timeout 20 --speed-limit 1024 --speed-time 120 `
            --progress-bar --continue-at - --output $path $url
        if ($LASTEXITCODE) { throw "curl exited with $LASTEXITCODE. Rerun to resume." }
    }
    if ((Get-Item -LiteralPath $path).Length -ne $item.Bytes) {
        throw "Unexpected size. Inspect the file before retrying: $path"
    }
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $item.SHA256) {
        throw "SHA256 mismatch. File retained. Move it aside before retrying: $path"
    }
    if (-not $exists) { Move-Item -LiteralPath $path -Destination $target }
    Write-Host "Verified SHA256: $name"
}
