#requires -Version 5.1
<#
.SYNOPSIS
从源码构建并启动本机 Studio。默认离线，按 Ctrl+C 退出。
.EXAMPLE
.\tools\start-studio.ps1 -DownloadDeps
.EXAMPLE
.\tools\start-studio.ps1 -Deps D:\headers -Architectures '70-real;89-real' -BuildOnly
.EXAMPLE
.\tools\start-studio.ps1 -Exe .\out\studio\ae.exe -Weights D:\models\qwen -NoOpen
.EXAMPLE
.\tools\start-studio.ps1 -Exe .\out\studio\ae.exe -Weights D:\models\Qwen4 -QuickTune
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string] $Deps,
    [string] $BuildDir,
    [ValidateRange(1, 256)] [int] $Jobs = 8,
    [string] $Architectures = 'native',
    [switch] $DownloadDeps,
    [switch] $BuildDesktop,
    [switch] $CheckHeaders,
    [switch] $BuildOnly,
    [string] $Exe,
    [string] $Python,
    [string] $State,
    [string] $Weights,
    [ValidateSet('fast', 'balanced', 'economy')] [string] $Recommend,
    [switch] $QuickTune,
    [ValidateRange(0, 255)] [int] $Gpu,
    [ValidateRange(257, 2147483647)] [int] $RamMiB,
    [ValidateRange(1, 2147483647)] [int] $PinnedMiB,
    [ValidateRange(1, 2147483647)] [int] $VramMiB,
    [ValidateRange(1, 2147483647)] [int] $Cores,
    [ValidateRange(0, 65535)] [int] $Port = 0,
    [switch] $NoOpen,
    [switch] $UseApiKey
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$paths = $ExecutionContext.SessionState.Path
# Windows PowerShell 5.1 binds parameter defaults before it sets PSScriptRoot.
if (-not $Deps) { $Deps = "$root\.local\deps" }
if (-not $BuildDir) { $BuildDir = "$root\out\studio" }
$saved = @{}
$buildLock = $null

function Set-StudioEnvironment($name, $value) {
    if (-not $saved.ContainsKey($name)) {
        $saved[$name] = [Environment]::GetEnvironmentVariable($name)
    }
    Set-Item -LiteralPath "Env:$name" -Value $value
}

function Find-StudioTools($name) {
    Get-Command $name -CommandType Application -All -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notmatch '\\Microsoft\\WindowsApps\\' } |
        Select-Object -ExpandProperty Source
}

function Find-StudioTool($name) {
    Find-StudioTools $name | Select-Object -First 1
}

function Get-CudaToolkitVersion([string] $compiler) {
    $prev = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $output = @(& $compiler --version)
        if ($LASTEXITCODE -ne 0) { return $null }
        $text = $output -join "`n"
        if ($text -match '\brelease\s+(\d+\.\d+)') { return [version]$Matches[1] }
    } catch { return $null }
    finally { $ErrorActionPreference = $prev }
    return $null
}

function Test-StudioNvccVolta([string] $compiler) {
    $prev = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $codes = @(& $compiler --list-gpu-code)
        return $LASTEXITCODE -eq 0 -and ($codes -contains 'sm_70')
    } catch { return $false }
    finally { $ErrorActionPreference = $prev }
}

# Explicit Pascal targets need both a CUDA 12.x toolkit and the requested
# native architecture support. Do not probe or infer native GPU selection.
function Test-StudioNvccPascal([string] $compiler, [string[]] $pascalTargets) {
    $prev = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $codes = @(& $compiler --list-gpu-code)
        if ($LASTEXITCODE -ne 0) { return $false }
        foreach ($target in $pascalTargets) {
            if ($codes -notcontains "sm_$target") { return $false }
        }
        return $true
    } catch { return $false }
    finally { $ErrorActionPreference = $prev }
}

function Test-StudioPython([string] $file, [string[]] $extra = @()) {
    if (-not $file -or -not [IO.File]::Exists($file)) { return $false }
    try { & $file @extra -B -I -S -c 'import sys; sys.exit(sys.version_info < (3, 10))' *> $null }
    catch { return $false }
    return $LASTEXITCODE -eq 0
}

function Find-StudioPython([string] $explicit) {
    if ($explicit) {
        $resolved = $paths.GetUnresolvedProviderPathFromPSPath($explicit)
        if (-not (Test-Path -LiteralPath $resolved -PathType Leaf)) {
            $resolved = (Get-Command $explicit -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
        }
        if (-not (Test-StudioPython $resolved)) {
            throw "需要 Python 3.10+。请检查 $explicit 或用 -Python 指定其他版本。"
        }
        return @{ Exe = $resolved; Args = @() }
    }
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    $candidates = @(
        Find-StudioTools python.exe
        foreach ($key in Get-ChildItem 'HKCU:\Software\Python\PythonCore','HKLM:\Software\Python\PythonCore' -ErrorAction SilentlyContinue) {
            [Microsoft.Win32.Registry]::GetValue("$($key.Name)\InstallPath", 'ExecutablePath', $null)
        }
    )
    foreach ($file in $candidates) {
        if (-not $file -or -not [IO.File]::Exists($file)) { continue }
        $full = [IO.Path]::GetFullPath($file)
        if (-not $seen.Add($full)) { continue }
        if (Test-StudioPython $full) { return @{ Exe = $full; Args = @() } }
    }
    $pyLauncher = Find-StudioTool py.exe
    if ($pyLauncher -and (Test-StudioPython $pyLauncher @('-3'))) {
        return @{ Exe = $pyLauncher; Args = @('-3') }
    }
    throw '需要 Python 3.10+。请用 -Python 指定 python.exe 路径。'
}

function Test-StudioNeedsVolta($compiler, $targets) {
    if ($targets -match '(^|;)70(-real|-virtual)?(;|$)') { return $true }
    if ($targets -ne 'native') { return $false }
    if ($compiler -and (Test-StudioNvccVolta $compiler)) { return $false }
    $smi = Find-StudioTool nvidia-smi.exe
    if (-not $smi) { return $false }
    $prev = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $caps = @(& $smi --query-gpu=compute_cap '--format=csv,noheader')
        return $LASTEXITCODE -eq 0 -and ($caps -contains '7.0')
    } catch { return $false }
    finally { $ErrorActionPreference = $prev }
}

function Resolve-StudioNvcc($compiler, $targets) {
    # For explicit Blackwell targets, reject an older toolkit before asking
    # CMake to discover the compiler. Keep native/all selectors and other
    # target syntax with CMake; do not add extra nvidia-smi probes.
    $pascalTargets = @($targets -split ';' | Where-Object { $_ -match '^(60|61)(-real|-virtual)?$' } |
        ForEach-Object { ($_ -split '-')[0] } | Select-Object -Unique)
    $pascalError = 'Pascal (SM60/61) 需要支持所选目标的 CUDA 12.x（建议 12.8 或 12.9）。请设置 CUDA_PATH 或 CUDACXX。'
    $blackwellFloor = $null
    if ($targets -match '(^|;)(103|121)(-real|-virtual)?(;|$)') { $blackwellFloor = [version]'12.9' }
    elseif ($targets -match '(^|;)(100|120)(-real|-virtual)?(;|$)') { $blackwellFloor = [version]'12.8' }
    $voltaHint = if ($blackwellFloor -eq [version]'12.9') { 'CUDA 12.9' } else { 'CUDA 12.8 或 12.9' }
    $hasExplicit = [bool]$env:CUDACXX
    $hasCompiler = $compiler -and [IO.File]::Exists($compiler)
    if ($hasExplicit) {
        if (-not $hasCompiler) { throw "请检查 CUDACXX 指向的编译器。$env:CUDACXX" }
        $version = Get-CudaToolkitVersion $compiler
        if (-not $version) { throw "无法识别 CUDACXX 指向的 CUDA 编译器版本。$compiler" }
        if ($version -lt [version]'12.0') {
            throw "CUDACXX 指向的 CUDA $($version.ToString(2)) 版本过旧。最低要求 CUDA 12.0（12.0–12.7 未逐一实测，已验证 12.8）。"
        }
        if ($blackwellFloor -and $version -lt $blackwellFloor) {
            throw "CUDACXX 指向的 CUDA $($version.ToString(2)) 无法编译所选 Blackwell 目标。至少需要 CUDA $($blackwellFloor.ToString(2))；请显式更换 CUDACXX。"
        }
        if ($pascalTargets.Count -gt 0 -and ($version -ge [version]'13.0' -or -not (Test-StudioNvccPascal $compiler $pascalTargets))) {
            throw $pascalError
        }
        if (-not (Test-StudioNvccVolta $compiler) -and (Test-StudioNeedsVolta $null $targets)) {
            throw "当前 nvcc 无法编译 Volta。请用 CUDACXX 指定 $voltaHint 的 nvcc.exe，或使用 Windows 预编译包。"
        }
        return [IO.Path]::GetFullPath($compiler)
    }

    $candidates = @(
        if ($compiler) { $compiler }
        if ($env:CUDA_PATH) { "$env:CUDA_PATH\bin\nvcc.exe" }
        Find-StudioTools nvcc.exe
        foreach ($toolkit in @($env:CUDA_PATH_V12_9, $env:CUDA_PATH_V12_8)) {
            if ($toolkit) { "$toolkit\bin\nvcc.exe" }
        }
    )
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    $needsVolta = $null
    $firstFull = if ($hasCompiler) { [IO.Path]::GetFullPath($compiler) } else { $null }
    $firstVersion = $null
    $legacyVersion = $null
    $sawNoVolta = $false
    $oldForBlackwell = $null
    $sawNoPascal = $false
    foreach ($candidate in $candidates) {
        if (-not $candidate -or -not [IO.File]::Exists($candidate)) { continue }
        $full = [IO.Path]::GetFullPath($candidate)
        if (-not $seen.Add($full)) { continue }
        $version = Get-CudaToolkitVersion $full
        if ($full -eq $firstFull) { $firstVersion = $version }
        if (-not $version) { continue }
        if ($version -lt [version]'12.0') {
            if (-not $legacyVersion) { $legacyVersion = $version }
            continue
        }
        if ($blackwellFloor -and $version -lt $blackwellFloor) {
            if (-not $oldForBlackwell) { $oldForBlackwell = $version }
            continue
        }
        if ($pascalTargets.Count -gt 0 -and ($version -ge [version]'13.0' -or -not (Test-StudioNvccPascal $full $pascalTargets))) {
            $sawNoPascal = $true
            continue
        }
        # Only probe nvidia-smi lazily when a >= 12.0 candidate actually lacks sm_70.
        if (-not (Test-StudioNvccVolta $full)) {
            if ($null -eq $needsVolta) { $needsVolta = Test-StudioNeedsVolta $null $targets }
            if ($needsVolta) {
                $sawNoVolta = $true
                continue
            }
        }
        if ($firstFull -and $full -ne $firstFull) {
            if (-not $firstVersion -or $firstVersion -lt [version]'12.0') {
                $reason = if ($firstVersion) { "CUDA $($firstVersion.ToString(2))" } else { '不可用 nvcc' }
                Write-Host "跳过 $reason，改用 CUDA $($version.ToString(2))  $full"
            } elseif ($blackwellFloor -and $firstVersion -lt $blackwellFloor) {
                Write-Host "为 Blackwell 选用 CUDA $($version.ToString(2))  $full"
            } elseif ($pascalTargets.Count -gt 0) {
                Write-Host "为 Pascal 选择支持所需目标的 CUDA $($version.ToString(2))  $full"
            } else {
                Write-Host "为 Volta 选择支持 sm_70 的编译器  $full"
            }
        } elseif (-not $firstFull) {
            if ($legacyVersion) {
                Write-Host "跳过 CUDA $($legacyVersion.ToString(2))，改用 CUDA $($version.ToString(2))  $full"
            } elseif ($oldForBlackwell) {
                Write-Host "跳过 CUDA $($oldForBlackwell.ToString(2))，为 Blackwell 选用 CUDA $($version.ToString(2))  $full"
            } else {
                Write-Host "使用 CUDA $($version.ToString(2))  $full"
            }
        }
        return $full
    }
    if ($sawNoPascal) { throw $pascalError }
    if ($sawNoVolta) {
        throw "当前 nvcc 无法编译 Volta。请用 CUDACXX 指定 $voltaHint 的 nvcc.exe，或使用 Windows 预编译包。"
    }
    if ($oldForBlackwell) {
        throw "CUDA $($oldForBlackwell.ToString(2)) 无法编译所选 Blackwell 目标。至少需要 CUDA $($blackwellFloor.ToString(2))；请设置 CUDA_PATH 或 CUDACXX。"
    }
    if ($legacyVersion) {
        throw "检测到 CUDA $($legacyVersion.ToString(2))，版本过旧。最低要求 CUDA 12.0（12.0–12.7 未逐一实测，已验证 12.8）。请用 CUDACXX 指定 CUDA 12.8+ 的 nvcc.exe，或设置 CUDA_PATH。"
    }
    if ($hasCompiler) {
        throw "无法识别当前 nvcc 版本。请设置 CUDA_PATH 或 CUDACXX 指向 CUDA 12.0+（已验证 12.8）。$compiler"
    }
    throw '需要含 nvcc 与 cuBLAS 的 CUDA Toolkit（最低 12.0，已验证 12.8）。请设置 CUDA_PATH、CUDA_PATH_V12_8 或将 nvcc.exe 加入 PATH。'
}

function Initialize-StudioCompiler {
    if (-not (Find-StudioTool cl.exe)) {
        $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
        if (Test-Path -LiteralPath $vswhere) {
            $query = @('-latest', '-products', '*', '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                       '-find', 'VC\Auxiliary\Build\vcvars64.bat')
            # Prefer VS 2022 for the tested CUDA 12.8 toolchain.
            $vcvars = & $vswhere -version '[17.0,18.0)' @query
            if (-not $vcvars) { $vcvars = & $vswhere @query }
            if ($vcvars) {
                $vars = & $env:ComSpec /d /c "call `"$vcvars`" >nul && set"
                if ($LASTEXITCODE) { throw "MSVC 初始化失败，请在 x64 Native Tools 终端重试。$vcvars" }
                foreach ($line in $vars) {
                    if ($line -match '^(Path|Include|Lib|LibPath|VCToolsInstallDir|WindowsSdkDir|WindowsSDKVersion|VSCMD_ARG_\w+)=(.*)$') {
                        Set-StudioEnvironment $Matches[1] $Matches[2]
                    }
                }
            }
        }
    }
    if (-not (Find-StudioTool cl.exe) -or ($env:VSCMD_ARG_TGT_ARCH -and $env:VSCMD_ARG_TGT_ARCH -ne 'x64')) {
        throw '需要支持 C++20 的 MSVC x64 与 Windows SDK。请安装 Visual Studio 的 C++ 桌面开发组件，或从 x64 Native Tools 终端运行。'
    }
    if (-not (Find-StudioTool cmake.exe) -or -not (Find-StudioTool ninja.exe)) {
        throw '请将 CMake 3.24+ 与 Ninja 加入 PATH，或安装 Visual Studio 的适用于 Windows 的 C++ CMake 工具。'
    }
}

function Initialize-StudioHeaders {
    $headers = @(
        @{
            Name = 'cpp-httplib 0.54.1'
            Path = 'cpp-httplib\httplib.h'
            Url = 'https://raw.githubusercontent.com/yhirose/cpp-httplib/v0.54.1/httplib.h'
            Hash = '5933C14B2D0F45212925ED18CA579841F5FCE717F431FC20CEC712423E905B10'
        }
        @{
            Name = 'nlohmann/json 3.12.0'
            Path = 'nlohmann\json.hpp'
            Url = 'https://raw.githubusercontent.com/nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp'
            Hash = 'AAF127C04CB31C406E5B04A63F1AE89369FCCDE6D8FA7CDDA1ED4F32DFC5DE63'
        }
    )
    $missing = foreach ($header in $headers) {
        $file = Join-Path $Deps $header.Path
        if (Test-Path -LiteralPath $file -PathType Leaf) {
            if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $header.Hash) {
                throw "$($header.Name) 校验失败，已有文件保留。请检查 $file 或用 -Deps 指向另一目录。预期 SHA-256 $($header.Hash)"
            }
        } else {
            $header
        }
    }
    if ($missing -and ($CheckHeaders -or -not $DownloadDeps)) {
        $list = foreach ($header in $missing) { "$($header.Name)  $(Join-Path $Deps $header.Path)" }
        throw "缺少以下头文件。请离线放好原文件、用 -Deps 指定已有目录，或加 -DownloadDeps 同意从 GitHub 下载。`n$($list -join [Environment]::NewLine)"
    }
    foreach ($header in $missing) {
        $file = Join-Path $Deps $header.Path
        [void][IO.Directory]::CreateDirectory((Split-Path -Parent $file))
        $temp = "$file.$([IO.Path]::GetRandomFileName())"
        try {
            Write-Host "正在下载 $($header.Name)  $($header.Url)"
            Invoke-WebRequest -Uri $header.Url -OutFile $temp -UseBasicParsing -TimeoutSec 90
            if ((Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash -ne $header.Hash) {
                throw "$($header.Name) 下载校验失败。预期 SHA-256 $($header.Hash)"
            }
            try {
                [IO.File]::Move($temp, $file)
            } catch [IO.IOException] {
                # Another build directory may share the same header cache.
                if (-not [IO.File]::Exists($file) -or (Get-FileHash -LiteralPath $file).Hash -ne $header.Hash) { throw }
            }
        } finally {
            [IO.File]::Delete($temp)
        }
    }
}

try {
    $preview = @()
    if ($QuickTune) {
        if ($BuildOnly -or $CheckHeaders -or $NoOpen) { throw '-QuickTune 只用于打开工作台并实测。' }
        if (-not $Weights -or -not (Test-Path -LiteralPath $Weights)) {
            throw '-QuickTune 需要用 -Weights 指定本机 GGUF 或分片目录。'
        }
        if (-not $Recommend) { $Recommend = 'fast' }
        $preview += '--quick-tune'
    }
    if ($Recommend) {
        if (-not $Weights -or $BuildOnly -or $CheckHeaders) { throw '-Recommend 需要 -Weights，且只能在打开工作台时使用。' }
        $preview += '--recommend', $Recommend.ToLowerInvariant()
    }
    $limits = [ordered]@{
        Gpu = '--recommend-gpu'; RamMiB = '--ram-mib'; PinnedMiB = '--pinned-mib'
        VramMiB = '--vram-mib'; Cores = '--cores'
    }
    foreach ($name in $limits.Keys) {
        if ($PSBoundParameters.ContainsKey($name)) {
            if (-not $Recommend) { throw "-$name 需要搭配 -Recommend 使用。" }
            $preview += $limits[$name], $PSBoundParameters[$name]
        }
    }
    if ($CheckHeaders) {
        $Deps = $paths.GetUnresolvedProviderPathFromPSPath($Deps)
        Initialize-StudioHeaders
        exit 0
    }
    $pauseGuard = "$PSScriptRoot\cuda-pause.ps1"
    if (-not [IO.File]::Exists($pauseGuard)) { throw '缺少 CUDA 暂停检查脚本，请完整解压安装包。' }
    . $pauseGuard
    $cudaBlock = Get-StudioCudaBlockReason $root
    if ($cudaBlock) { throw $cudaBlock }
    if ($UseApiKey -and -not $BuildOnly -and -not $env:AE_API_KEY) { throw '使用 -UseApiKey 前请先设置 AE_API_KEY。' }
    if ($Exe) {
        $Exe = $paths.GetUnresolvedProviderPathFromPSPath($Exe)
        if (-not (Test-Path -LiteralPath $Exe -PathType Leaf)) {
            throw "找不到 $Exe，请检查 -Exe 路径，或省略该参数从源码构建。"
        }
    } else {
        $mask = [Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity.ToInt64()
        if ($mask -and ($mask -band ($mask - 1)) -eq 0) {
            throw 'CUDA 配置需要至少两个可用的逻辑 CPU。请从未限制为单核的终端重试。'
        }
        $Deps = $paths.GetUnresolvedProviderPathFromPSPath($Deps)
        $BuildDir = $paths.GetUnresolvedProviderPathFromPSPath($BuildDir)
        [void][IO.Directory]::CreateDirectory($BuildDir)
        try {
            $buildLock = [IO.FileStream]::new("$BuildDir\.studio-build.lock", [IO.FileMode]::OpenOrCreate,
                [IO.FileAccess]::ReadWrite, [IO.FileShare]::None, 4096, [IO.FileOptions]::DeleteOnClose)
        } catch [IO.IOException] {
            throw "无法独占构建目录 $BuildDir。请检查另一个启动窗口是否在编译，或用 -BuildDir 指定其他目录。"
        }
        Initialize-StudioCompiler
    }

    if ($Exe) {
        $nvcc = $env:CUDACXX
        if (-not $nvcc -and $env:CUDA_PATH) { $nvcc = "$env:CUDA_PATH\bin\nvcc.exe" }
        if (-not $nvcc -or -not [IO.File]::Exists($nvcc)) { $nvcc = Find-StudioTool nvcc.exe }
    } else {
        $nvcc = $env:CUDACXX
        if (-not $nvcc -and $env:CUDA_PATH) {
            $candidate = "$env:CUDA_PATH\bin\nvcc.exe"
            if ([IO.File]::Exists($candidate)) { $nvcc = $candidate }
        }
        $cudaBlock = Get-StudioCudaBlockReason $root
        if ($cudaBlock) { throw $cudaBlock }
        $nvcc = Resolve-StudioNvcc $nvcc $Architectures
        Set-StudioEnvironment CUDA_PATH (Split-Path -Parent (Split-Path -Parent $nvcc))
        Initialize-StudioHeaders
    }
    $bins = @(
        if ($nvcc) { Split-Path -Parent $nvcc }
        if ($env:CUDA_PATH) { "$env:CUDA_PATH\bin" }
    ) | Select-Object -Unique
    if ($bins) {
        $cudaPath = foreach ($bin in $bins) { $bin; "$bin\x64" }
        Set-StudioEnvironment Path "$($cudaPath -join ';');$env:Path"
    }

    $pyArgs = @()
    if (-not $BuildOnly) {
        Set-StudioEnvironment PYTHON_MANAGER_AUTOMATIC_INSTALL 'false'
        $resolvedPython = Find-StudioPython $Python
        $Python = $resolvedPython.Exe
        $pyArgs = $resolvedPython.Args
    }

    if (-not $Exe) {
        $cudaBlock = Get-StudioCudaBlockReason $root
        if ($cudaBlock) { throw $cudaBlock }
        $config = @(
            '-S', $root, '-B', $BuildDir, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release'
            '-DAE_SERVER=ON', '-DAE_CUDA=ON', '-DAE_CUBLAS=ON', '-DBUILD_TESTING=ON'
            "-DCMAKE_CUDA_COMPILER:FILEPATH=$nvcc", "-DCMAKE_CUDA_ARCHITECTURES=$Architectures"
            "-DAE_DEPS:PATH=$Deps", '-UAE_HTTP_INCLUDE', '-UAE_JSON_INCLUDE'
        )
        $targets = @('ae', 'ae_calibrate', 'ae_opbench')
        if ($BuildDesktop) {
            $config += '-DAE_DESKTOP=ON'
            if ($env:AE_WEBVIEW2_SDK) { $config += "-DAE_WEBVIEW2_SDK:PATH=$env:AE_WEBVIEW2_SDK" }
            elseif (-not $DownloadDeps) { throw '离线构建桌面版请先设置 AE_WEBVIEW2_SDK 指向已解压的 WebView2 SDK。' }
            $targets += 'ae_desktop'
        } else { $config += '-DAE_DESKTOP=OFF' }
        & cmake.exe @config
        if ($LASTEXITCODE) { throw "CMake 配置失败。请检查上方日志，必要时用 -BuildDir 指定全新目录。$BuildDir" }
        & cmake.exe --build $BuildDir --parallel $Jobs --target @targets
        if ($LASTEXITCODE) { throw '构建失败。请检查上方编译错误，内存不足时可降低 -Jobs。' }
        $Exe = Join-Path $BuildDir 'ae.exe'
        $buildLock.Dispose()
        $buildLock = $null
    }
    if ($BuildOnly) {
        Write-Host "引擎已就绪  $Exe"
        exit 0
    }
    $options = @('--ae', $Exe, '--port', $Port) + $preview
    if ($State) { $options += '--state', $paths.GetUnresolvedProviderPathFromPSPath($State) }
    if ($Weights) { $options += '--weights', $paths.GetUnresolvedProviderPathFromPSPath($Weights) }
    if ($UseApiKey) { $options += '--use-api-key' }
    if (-not $NoOpen) { $options += '--open' }
    if ($QuickTune) {
        Write-Host "快速实测  |  $Recommend  |  将加载本机模型并使用显卡。关闭浏览器不会停止实测，按 Ctrl+C 退出。"
    }
    $cudaBlock = Get-StudioCudaBlockReason $root
    if ($cudaBlock) { throw $cudaBlock }
    & $Python @pyArgs -B "$PSScriptRoot\studio_server.py" @options
    exit $LASTEXITCODE
} finally {
    if ($buildLock) { $buildLock.Dispose() }
    foreach ($name in $saved.Keys) { Set-Item -LiteralPath "Env:$name" -Value $saved[$name] }
}
