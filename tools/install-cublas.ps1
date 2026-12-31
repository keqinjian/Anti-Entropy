#requires -Version 5.1
# Private runtime for the Windows CUDA 12 build. No driver or system changes.
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $Destination,
    [string] $Archive
)
$ErrorActionPreference = 'Stop'
$package = 'libcublas-windows-x86_64-12.8.4.1-archive'
# NVIDIA cuda/redist/redistrib_12.8.1.json, libcublas.windows-x86_64
$sha256 = '57a470112cec7e112c95253dde8b3c7184d795dbd92b0bde77a4cb7f8c94c8aa'
$url = "https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/$package.zip"
$target = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
$work = Join-Path $target ([IO.Path]::GetRandomFileName())
[void][IO.Directory]::CreateDirectory($work)
try {
    if (!$Archive) {
        $Archive = Join-Path $work "$package.zip"
        Write-Host "Downloading NVIDIA cuBLAS 12.8.4.1 (538 MiB) from $url"
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest -Uri $url -OutFile $Archive -UseBasicParsing -TimeoutSec 1200
    }
    if ((Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash -ne $sha256) {
        throw 'cuBLAS archive SHA-256 mismatch. Nothing was installed.'
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead((Get-Item -LiteralPath $Archive).FullName)
    try {
        # A retry must see an incomplete pair until the license and both DLLs are present.
        $files = [ordered]@{
            'cuBLAS-LICENSE.txt' = 'LICENSE'
            'cublasLt64_12.dll' = 'bin/cublasLt64_12.dll'
            'cublas64_12.dll'   = 'bin/cublas64_12.dll'
        }
        foreach ($name in $files.Keys) {
            $entry = $zip.GetEntry("$package/$($files[$name])")
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $work $name))
        }
    } finally {
        $zip.Dispose()
    }
    foreach ($name in $files.Keys) {
        $path = Join-Path $target $name
        if ((Test-Path -LiteralPath $path) -and
            (Get-FileHash -LiteralPath $path).Hash -ne (Get-FileHash -LiteralPath (Join-Path $work $name)).Hash) {
            throw "Different file already present at $path. Please use a clean installation folder."
        }
    }
    foreach ($name in $files.Keys) {
        $path = Join-Path $target $name
        if (!(Test-Path -LiteralPath $path)) { [IO.File]::Move((Join-Path $work $name), $path) }
    }
} finally {
    Get-ChildItem -LiteralPath $work -File | ForEach-Object { Remove-Item -LiteralPath $_.FullName }
    Remove-Item -LiteralPath $work
}
