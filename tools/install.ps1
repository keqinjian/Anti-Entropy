#requires -Version 5.1
<#
.SYNOPSIS
安装并打开逆熵工作台。优先使用现有工具和 bin\ae.exe，源码构建交给 start-studio.ps1。
.EXAMPLE
.\Install.cmd -Doctor -Report .\doctor.json
.EXAMPLE
.\Install.cmd -Recommend balanced -Weights D:\models\Qwen4 -VramMiB 12288
.EXAMPLE
.\Install.cmd -QuickTune -Weights D:\models\Qwen4
.EXAMPLE
.\Install.cmd -Benchmark q4-mapped-10 -Weights D:\models\Qwen4 -Report .\speed.json
.EXAMPLE
.\Install.cmd -CheckOnly
.EXAMPLE
.\Install.cmd -Shortcut
.EXAMPLE
.\Install.cmd -Offline -NoShortcut -Exe D:\ae\ae.exe -Python D:\py\python.exe
.EXAMPLE
.\Install.cmd -InstallBuildTools
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [switch] $Doctor,
    [string] $Report,
    [switch] $CheckOnly,
    [switch] $Offline,
    [switch] $Shortcut,
    [switch] $NoShortcut,
    [switch] $Desktop,
    [switch] $Browser,
    [switch] $NoOpen,
    [switch] $BuildOnly,
    [switch] $PrivatePython,
    [switch] $UseApiKey,
    [switch] $InstallBuildTools,
    [switch] $InstallCuBLAS,
    [switch] $Interactive,
    [string] $Benchmark,
    [switch] $Quality,
    [ValidateRange(1, 10)] [int] $Rounds = 1,
    [ValidateRange(1, 262144)] [int] $MaxTokens,
    [ValidateSet('off','low','high','xhigh')] [string] $Effort,
    [string] $Serve,
    [ValidateRange(1, 65535)] [int] $Port = 8080,
    [ValidateRange(0, 255)] [int] $Gpu = 0,
    [ValidateSet('fast', 'balanced', 'economy')] [string] $Recommend,
    [switch] $QuickTune,
    [ValidateRange(257, 2147483647)] [int] $RamMiB,
    [ValidateRange(1, 2147483647)] [int] $PinnedMiB,
    [ValidateRange(1, 2147483647)] [int] $VramMiB,
    [ValidateRange(1, 2147483647)] [int] $Cores,
    [int] $Helper = -1,
    [string] $Draft,
    [string] $Weights,
    [string] $Python,
    [string] $Exe
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$tools = "$root\.local\tools"
$launcher = "$PSScriptRoot\start-studio.ps1"
$pauseGuard = "$PSScriptRoot\cuda-pause.ps1"
if ([IO.File]::Exists($pauseGuard)) { . $pauseGuard }
else { function Get-StudioCudaBlockReason([string] $Root) { return '缺少 CUDA 暂停检查脚本，请完整解压安装包。' } }
$paths = $ExecutionContext.SessionState.Path
$oldPath = $env:Path
$oldCuda = $env:CUDA_PATH
$oldManager = $env:PYTHON_MANAGER_AUTOMATIC_INSTALL
$script:legacyCuda = $null

# SHA-256 from python.org release files, Scoop Main/cmake and WinGet Ninja-build.Ninja.
$py = @{
    Name = 'python-3.14.11'
    Url = 'https://www.python.org/ftp/python/3.14.11/python-3.14.11-embed-amd64.zip'
    Hash = '52b9775fe08eb7344068fb2ea161482cd78fdccbbe921603271cd60aaaec5964'
    File = 'python.exe'
}
$cmake = @{
    Name = 'cmake-4.5.2'
    Url = 'https://github.com/Kitware/CMake/releases/download/v4.5.2/cmake-4.5.2-windows-x86_64.zip'
    Hash = '146cb18047db605762c0ac1297fc52236d6d03ac0b866a40bbd680534d96d01d'
    File = 'cmake-4.5.2-windows-x86_64\bin\cmake.exe'
}
$ninja = @{
    Name = 'ninja-1.13.2'
    Url = 'https://github.com/ninja-build/ninja/releases/download/v1.13.2/ninja-win.zip'
    Hash = '07fc8261b42b20e71d1720b39068c2e14ffcee6396b76fb7a795fb460b78dc65'
    File = 'ninja.exe'
}

function Install-PrivateTool($package) {
    $dir = "$tools\$($package.Name)"
    $repair = [IO.Directory]::Exists($dir)
    Write-Host "正在下载 $($package.Url)"
    [void][IO.Directory]::CreateDirectory($tools)
    $stage = "$tools\$([IO.Path]::GetRandomFileName())"
    $zip = "$stage.zip"
    try {
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest -UseBasicParsing -Uri $package.Url -OutFile $zip -TimeoutSec 300
        if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $package.Hash) {
            throw "$($package.Name) SHA-256 校验失败，请检查网络后重试。"
        }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Compression.ZipFile]::ExtractToDirectory($zip, $stage)
        if (-not [IO.File]::Exists("$stage\$($package.File)")) { throw "安装包缺少 $($package.File)。" }
        if ($package.File -eq 'python.exe') {
            # Embedded Python ignores PYTHONPATH and the script directory, including in child processes.
            [IO.File]::AppendAllLines("$stage\python314._pth", [string[]]@('', '..\..\..\tools'))
            & "$stage\python.exe" -B -I -S -c 'import studio_server'
            if ($LASTEXITCODE) { throw '内置 Python 无法导入工作台。请完整解压安装包。' }
        }
        # Preserve an incomplete tool only after its replacement passed validation.
        if ($repair) {
            $backup = "$dir.previous-$([IO.Path]::GetRandomFileName())"
            [IO.Directory]::Move($dir, $backup)
            Write-Host "已保留原工具目录  $backup"
        }
        if (-not [IO.File]::Exists("$dir\$($package.File)")) { [IO.Directory]::Move($stage, $dir) }
    } finally {
        [IO.File]::Delete($zip)
        if ([IO.Directory]::Exists($stage) -and [IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($stage)) -eq $tools) {
            [IO.Directory]::Delete($stage, $true)
        }
    }
    return "$dir\$($package.File)"
}

function Find-Applications($name) {
    Get-Command $name -CommandType Application -All -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notmatch '\\Microsoft\\WindowsApps\\' } |
        Select-Object -ExpandProperty Source
}

function Find-StudioPython {
    if ($PrivatePython) {
        $candidates = @("$tools\$($py.Name)\python.exe")
    } elseif ($Python) {
        if ($Doctor -and -not (Test-Path -LiteralPath $Python -PathType Leaf -ErrorAction SilentlyContinue)) { return }
        $candidates = @($paths.GetUnresolvedProviderPathFromPSPath($Python))
    } else {
        $candidates = @(
            "$tools\$($py.Name)\python.exe"
            Find-Applications python.exe
            foreach ($key in Get-ChildItem 'HKCU:\Software\Python\PythonCore','HKLM:\Software\Python\PythonCore' -ErrorAction SilentlyContinue) {
                [Microsoft.Win32.Registry]::GetValue("$($key.Name)\InstallPath", 'ExecutablePath', $null)
            }
        )
    }
    foreach ($file in $candidates) {
        if (-not $file -or -not [IO.File]::Exists($file)) { continue }
        $probe = 'import sys; sys.exit(sys.version_info < (3, 10))'
        if (-not $Doctor -and $file -eq "$tools\$($py.Name)\python.exe") { $probe = 'import studio_server; ' + $probe }
        try { & $file -B -I -S -c $probe *> $null }
        catch {
            if (-not $Doctor) { Write-Warning "无法运行 $file。$($_.Exception.Message)" }
            continue
        }
        if ($LASTEXITCODE -eq 0) { return $file }
    }
    if ($Python -and -not $Doctor) { throw "需要 Python 3.10+，请检查 -Python 参数。$Python" }
}

function Write-BasicDiagnosis {
    $engines = if ($Exe) { $Exe } else { "$root\bin\ae.exe", "$root\out\studio\ae.exe", "$root\out\cuda\ae.exe" }
    $cudaBlock = Get-StudioCudaBlockReason $root
    $checks = @(
        @{ name='platform'; status='ok'; message="Windows / PowerShell $($PSVersionTable.PSVersion.ToString(2))" }
        if (-not $Python) {
            @{ name='python'; status='blocked'; message='未找到可用的 Python 3.10+。请用 -Python 指定解释器，或另行运行 Install.cmd 安装。' }
        }
        if (-not [IO.File]::Exists("$PSScriptRoot\doctor.py")) {
            @{ name='doctor'; status='blocked'; message='缺少诊断脚本，请重新完整解压。' }
        }
        if ($engines | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf -ErrorAction SilentlyContinue }) {
            @{ name='engine'; status='warning'; message='发现引擎文件，未运行设备探测。' }
        } else {
            @{ name='engine'; status='blocked'; message='未找到引擎，请核对 -Exe 或安装目录。' }
        }
        if ($cudaBlock) {
            # Basic diagnostics are shareable: do not expose local paths.
            @{ name='cuda'; status='blocked'; message='已暂停 CUDA 或无法确认升级来源。请检查 PAUSE-CUDA、UPDATE-SOURCE 和主机状态。' }
        }
        if ($Weights) {
            if (Test-Path -LiteralPath $Weights -ErrorAction SilentlyContinue) {
                @{ name='weights'; status='warning'; message='发现权重路径，尚未检查 GGUF 分片。' }
            } else {
                @{ name='weights'; status='blocked'; message='未找到指定的权重路径。' }
            }
        }
    )
    $json = [ordered]@{schema='anti-entropy.doctor.v1'; status='blocked'; checks=$checks} | ConvertTo-Json -Depth 4
    Write-Output $json
    if ($Report) {
        $file = $paths.GetUnresolvedProviderPathFromPSPath($Report)
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($file))
        $stream = [IO.File]::Open($file, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
        try {
            $bytes = [Text.Encoding]::UTF8.GetBytes($json + [Environment]::NewLine)
            $stream.Write($bytes, 0, $bytes.Length)
        } finally { $stream.Dispose() }
    }
}

function Find-VisualStudio {
    $where = [Environment]::GetFolderPath('ProgramFilesX86') + '\Microsoft Visual Studio\Installer\vswhere.exe'
    if ([IO.File]::Exists($where)) {
        & $where -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    }
}

function Get-CudaToolkitVersion([string] $Nvcc) {
    $prev = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $output = @(& $Nvcc --version)
        if ($LASTEXITCODE -ne 0) { return $null }
        $text = $output -join "`n"
        if ($text -match '\brelease\s+(\d+\.\d+)') { return [version]$Matches[1] }
    } catch { return $null }
    finally { $ErrorActionPreference = $prev }
    return $null
}

function Find-CudaCompiler {
    $script:legacyCuda = $null
    if ($env:CUDACXX) {
        if (-not [IO.File]::Exists($env:CUDACXX)) { throw "请检查 CUDACXX 指向的编译器。$env:CUDACXX" }
        $version = Get-CudaToolkitVersion $env:CUDACXX
        if (-not $version) { throw "无法识别 CUDACXX 指向的 CUDA 编译器版本。$env:CUDACXX" }
        if ($version -lt [version]'12.0') {
            throw "CUDACXX 指向的 CUDA $($version.ToString(2)) 版本过旧；最低要求 CUDA 12.0（12.0–12.7 未逐一实测，已验证 12.8）。$env:CUDACXX"
        }
        return $env:CUDACXX
    }
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    $candidates = @(
        if ($env:CUDA_PATH) { "$env:CUDA_PATH\bin\nvcc.exe" }
        Find-Applications nvcc.exe
        if ($env:CUDA_PATH_V12_9) { "$env:CUDA_PATH_V12_9\bin\nvcc.exe" }
        if ($env:CUDA_PATH_V12_8) { "$env:CUDA_PATH_V12_8\bin\nvcc.exe" }
    )
    foreach ($candidate in $candidates) {
        if (-not $candidate -or -not [IO.File]::Exists($candidate)) { continue }
        $full = [IO.Path]::GetFullPath($candidate)
        if (-not $seen.Add($full)) { continue }
        $version = Get-CudaToolkitVersion $full
        if (-not $version) { continue }
        if ($version -ge [version]'12.0') { return $full }
        if (-not $script:legacyCuda) { $script:legacyCuda = $version.ToString(2) }
    }
}

function Find-BuildTool($package, $bundled) {
    $name = Split-Path -Leaf $package.File
    $candidates = @(
        Find-Applications $name
        if ($vs) { "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\$bundled\$name" }
        "$tools\$($package.Name)\$($package.File)"
    )
    foreach ($file in $candidates) {
        if (-not [IO.File]::Exists($file)) { continue }
        # Select-Object -First can terminate a native process early on Windows PowerShell 5.1.
        try { $version = @(& $file --version)[0] }
        catch { Write-Warning "无法运行 $file。$($_.Exception.Message)"; continue }
        if (-not $version -or $LASTEXITCODE) { continue }
        if ($name -eq 'cmake.exe') {
            if ($version -notmatch 'cmake version (\d+\.\d+)' -or [version]$Matches[1] -lt [version]'3.24') { continue }
        }
        return $file
    }
}

function Install-SystemTool($id, $options, $version = '') {
    $extra = @()
    if ($version) { $extra = @('--version', $version) }
    & winget.exe install --source winget --exact --id $id --no-upgrade @extra --override $options
    if ($LASTEXITCODE) { throw "WinGet 安装 $id 返回 $LASTEXITCODE。请按上方提示完成安装后重开 Install.cmd。" }
}

function Get-CudaRuntimeFolders {
    $bins = @(
        if ($env:CUDACXX) { Split-Path -Parent $env:CUDACXX }
        if ($env:CUDA_PATH) { "$env:CUDA_PATH\bin" }
    ) | Select-Object -Unique
    foreach ($bin in $bins) { $bin; "$bin\x64" }
}

function Find-StudioDllDirectory($name) {
    foreach ($dir in $dllFolders) {
        if ($dir -and [IO.File]::Exists("$dir\$name")) { return $dir }
    }
}

function Test-StudioCuBLAS {
    $main = Find-StudioDllDirectory 'cublas64_12.dll'
    $lt = Find-StudioDllDirectory 'cublasLt64_12.dll'
    if ($main -and $lt -and $main -ne $lt) {
        Write-Warning "两份 cuBLAS DLL 分别来自 $main 和 $lt。请将同一套运行库放到 bin。"
    }
    return $main -and $main -eq $lt
}

function New-StudioShortcut([string] $application, [string] $arguments) {
    try {
        $choice = "$root\.local\desktop-shortcut"
        if (-not $Shortcut -and (Test-Path -LiteralPath $choice) -and
            [IO.File]::ReadAllText($choice) -eq 'skip') { return }
        $desktop = [Environment]::GetFolderPath('DesktopDirectory')
        $links = @((Join-Path $desktop '逆熵 Studio.lnk'))
        if ((Split-Path -Leaf $root) -match '^Anti-Entropy-(v\d+\.\d+\.\d+(?:-preview(?:\.\d+)?)?)$') {
            $links += Join-Path $desktop "逆熵 Studio $($Matches[1]).lnk"
        }
        $shell = New-Object -ComObject WScript.Shell
        $link = $null
        $owned = $false
        # 先找已有入口，避免用户删掉旧版快捷方式后重复创建新版。
        foreach ($candidate in $links) {
            if (-not (Test-Path -LiteralPath $candidate)) {
                if (-not $link) { $link = $candidate }
                continue
            }
            $existing = $shell.CreateShortcut($candidate)
            if ($existing.TargetPath -eq $application -and $existing.WorkingDirectory -eq $root -and
                $existing.Arguments -eq $arguments) {
                Write-Host "桌面快捷方式已就绪。$candidate"
                return
            }
            if ($existing.WorkingDirectory -eq $root -and $existing.TargetPath -eq "$root\Install.cmd" -and
                $existing.Arguments -eq $legacyArgs -and $application -eq $desktopExe) {
                $link = $candidate
                $owned = $true
                break
            }
        }
        if (-not $link) {
            Write-Warning '已保留同名的桌面快捷方式。请从当前目录双击 Install.cmd 启动。'
            return
        }
        if (-not $owned -and -not $Shortcut) {
            $answer = ([string](Read-Host '在桌面添加「逆熵 Studio」快捷方式吗？[Y/n]')).Trim()
            if ($answer -notin '', 'y', 'yes', '是') {
                [void][IO.Directory]::CreateDirectory("$root\.local")
                [IO.File]::WriteAllText($choice, 'skip')
                Write-Host '已跳过。以后可运行 Install.cmd -Shortcut 添加。'
                return
            }
        }
        $item = $shell.CreateShortcut($link)
        $item.TargetPath = $application
        $item.WorkingDirectory = $root
        $item.Arguments = $arguments
        $item.Description = 'Anti-Entropy'
        $item.Save()
        if ([IO.File]::Exists($choice)) { [IO.File]::WriteAllText($choice, 'installed') }
        Write-Host "桌面快捷方式已就绪。$link"
    } catch {
        Write-Warning "无法创建桌面快捷方式，可再次双击 Install.cmd。$($_.Exception.Message)"
    }
}

try {
    # Keep the benchmark default of GPU 0 separate from automatic Studio selection.
    $preview = @{}
    if ($Shortcut -and ($NoShortcut -or $UseApiKey -or $Browser -or $Doctor -or $CheckOnly -or
        $BuildOnly -or $Benchmark -or $Serve)) {
        throw '-Shortcut 用于安装并启动工作台。请勿与 -NoShortcut、单独检查、构建或其它启动模式混用。'
    }
    if ($Desktop -and ($Browser -or $NoOpen -or $UseApiKey -or $Weights -or $PSBoundParameters.ContainsKey('Port'))) {
        throw '桌面模式使用模型库和本机自动端口。自定义启动参数请用浏览器模式。'
    }
    foreach ($name in 'Recommend', 'RamMiB', 'PinnedMiB', 'VramMiB', 'Cores') {
        if ($PSBoundParameters.ContainsKey($name)) { $preview[$name] = $PSBoundParameters[$name] }
    }
    if ($QuickTune) { $preview.QuickTune = $true }
    if ($PSBoundParameters.ContainsKey('Gpu') -and -not ($Benchmark -or $Serve)) { $preview.Gpu = $Gpu }

    # Doctor must work on an incomplete extraction and never enter setup or launch.
    $env:PYTHON_MANAGER_AUTOMATIC_INSTALL = 'false'
    if ($Doctor) {
        $oldEncoding = [Console]::OutputEncoding
        [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
        if ($Benchmark -or $Serve -or $BuildOnly -or $CheckOnly -or $preview.Count) {
            [Console]::Error.WriteLine('-Doctor 不能同时执行推荐、实测、服务、构建或 -CheckOnly。')
            exit 2
        }
        if ($PrivatePython -and $Python) {
            [Console]::Error.WriteLine('-PrivatePython 与 -Python 只能选一项。')
            exit 2
        }
        $Python = Find-StudioPython
        if (-not $Python -or -not [IO.File]::Exists("$PSScriptRoot\doctor.py") -or -not [IO.File]::Exists($pauseGuard)) {
            Write-BasicDiagnosis
            exit 1
        }
        $options = @()
        if ($Exe) { $options += '--ae', $Exe }
        if ($Weights) { $options += '--weights', $Weights }
        if ($Report) { $options += '--report', $Report }
        & $Python -B -E -S -X utf8 "$PSScriptRoot\doctor.py" @options
        exit $LASTEXITCODE
    }
    Write-Host "逆熵 Studio  |  $root"
    if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64') { throw '请使用 Windows 10 / 11 的 x64 PowerShell。' }
    $required = @($launcher, "$PSScriptRoot\studio_server.py")
    if ($QuickTune) { $required += "$root\studio\index.html" }
    foreach ($file in $required) {
        if (-not [IO.File]::Exists($file)) { throw "请完整解压后重试。找不到 $file" }
    }
    $cudaBlock = Get-StudioCudaBlockReason $root
    if ($cudaBlock) { throw $cudaBlock }
    if ($Recommend -or $QuickTune) {
        $mode = if ($QuickTune) { '-QuickTune' } else { '-Recommend' }
        if (-not $Weights) { throw "$mode 需要用 -Weights 指定本机 GGUF 或分片目录。" }
        if ($QuickTune -and $NoOpen) { throw '-QuickTune 需打开工作台，请移除 -NoOpen。' }
        if ($Benchmark -or $Serve -or $BuildOnly -or $CheckOnly -or $Draft -or
            $PSBoundParameters.ContainsKey('Helper') -or $PSBoundParameters.ContainsKey('Rounds')) {
            throw "$mode 只用于启动工作台，不能与独立测速、服务、构建或检查模式混用。"
        }
    } elseif ($preview.Count) {
        throw '请用 -Recommend 指定推荐档位后再设置工作台的设备与预算。'
    }
    if ($Rounds -gt 1 -and (-not $Benchmark -or $Quality)) { throw '-Rounds 只用于速度测试。' }
    if ($MaxTokens -and -not ($Quality -or $Serve)) { throw '测速统一使用 1,024 输出上限。-MaxTokens 用于 -Quality 或 -Serve。' }
    if ($Effort -and -not ($Quality -or $Serve)) { throw '请在 -Quality 或 -Serve 下指定 -Effort。测速固定关闭思考。' }
    if ($Quality -and -not $Benchmark) { throw '请给 -Benchmark 指定配置名，再加 -Quality。' }
    if ($Benchmark -and $Serve) { throw '每次只能选择 -Benchmark 或 -Serve。' }
    if ($Report) {
        if (-not $Benchmark) { throw '-Report 仅用于 -Doctor 或 -Benchmark。' }
        $Report = $paths.GetUnresolvedProviderPathFromPSPath($Report)
        if ((Test-Path -LiteralPath $Report) -or $Report -eq "$root\out\measure\results.csv") {
            throw '请为 -Report 指定新文件名，已有报告会保留。'
        }
    }
    if (($Benchmark -or $Serve) -and (-not $Weights -or $BuildOnly -or $UseApiKey)) {
        throw '使用实测配置需指定 -Weights，不能同时指定 -BuildOnly 或 -UseApiKey。'
    }
    if ($Serve -and -not $env:AE_API_KEY) { throw '启动本地 API 前请先在当前终端设置 AE_API_KEY。' }
    if ($Weights) {
        $Weights = $paths.GetUnresolvedProviderPathFromPSPath($Weights)
        if (-not ([IO.Directory]::Exists($Weights) -or
                  ([IO.File]::Exists($Weights) -and [IO.Path]::GetExtension($Weights) -eq '.gguf'))) {
            throw '请拖入本机 GGUF 权重或分片目录。'
        }
    }
    if ($PrivatePython -and $Python) { throw '-PrivatePython 与 -Python 只能选一项。' }
    if ($UseApiKey -and -not $env:AE_API_KEY) { throw '请先在当前终端设置 AE_API_KEY，再用 -UseApiKey 启动。' }
    if ($CheckOnly) { $Offline = $true }
    if (-not $Offline) {
        Write-Host '仅在缺少依赖时联网。便携工具和源码头文件校验 SHA-256 后放在 .local，不下载模型。'
    }
    $missing = @()
    $cudaCompiler = $null
    if (-not $BuildOnly) {
        $Python = Find-StudioPython
        if ($Python) { Write-Host "Python  $Python" }
        elseif ($Offline) { $missing += 'Python 3.10+（可用 -Python 指定 python.exe）' }
    }

    if ($Exe) {
        $Exe = $paths.GetUnresolvedProviderPathFromPSPath($Exe)
        if (-not [IO.File]::Exists($Exe)) { throw "找不到 $Exe，请核对路径或重新运行 Install.cmd。" }
    } elseif ([IO.File]::Exists("$root\bin\ae.exe")) {
        $Exe = "$root\bin\ae.exe"
    }
    if ($Exe) {
        Write-Host "使用已有引擎  $Exe"
        if ($Exe -eq "$root\bin\ae.exe" -and -not $BuildOnly) {
            $dllFolders = @("$root\bin", [Environment]::SystemDirectory) + @(Get-CudaRuntimeFolders) + ($env:Path -split ';')
            $runtime = @('VCRUNTIME140.dll', 'VCRUNTIME140_1.dll', 'MSVCP140.dll', 'MSVCP140_ATOMIC_WAIT.dll') |
                Where-Object { -not (Find-StudioDllDirectory $_) }
            if ($runtime) {
                Write-Warning "未找到 $($runtime -join ', ')。动态链接版需要 Microsoft Visual C++ x64 运行库 https://aka.ms/vs/17/release/vc_redist.x64.exe"
            }
            if (-not (Test-StudioCuBLAS)) {
                Write-Host '缺少完整的 cuBLAS 12 运行库。可从 NVIDIA 下载约 538 MiB，校验后将两个 DLL 和许可文件放入 bin。'
                if (-not $Offline -and ($InstallCuBLAS -or ($Interactive -and (Read-Host '现在下载 cuBLAS 吗？[y/N]') -eq 'y'))) {
                    & "$PSScriptRoot\install-cublas.ps1" -Destination "$root\bin"
                    if (-not (Test-StudioCuBLAS)) {
                        throw 'cuBLAS 未就绪。请检查上方提示后重试。'
                    }
                } else {
                    $missing += 'cublas64_12.dll 和 cublasLt64_12.dll（放在 bin，或运行 Install.cmd -InstallCuBLAS）'
                }
            }
        }
    } else {
        Write-Host '源码构建  |  已验证 MSVC 19.39 和 CUDA 12.8。多个版本共存时请用 x64 Native Tools 终端和 CUDACXX 指定编译器。'
        $vs = Find-VisualStudio
        $needVC = -not ($vs -or (Find-Applications cl.exe))
        $cudaCompiler = Find-CudaCompiler
        $needCuda = -not $cudaCompiler
        if ($cudaCompiler -and $script:legacyCuda) {
            Write-Host "跳过旧版 CUDA $($script:legacyCuda)，改用 $cudaCompiler"
        }
        if ($needVC -or $needCuda) {
            if ($needVC) { Write-Host '缺少 Visual Studio 2022 C++ 桌面开发工具和 Windows SDK。https://aka.ms/vs/17/release/vs_BuildTools.exe' }
            if ($needCuda) {
                if ($script:legacyCuda) {
                    Write-Host "检测到 CUDA $($script:legacyCuda)，版本过旧；最低要求 CUDA 12.0（12.0–12.7 未逐一实测，已验证 12.8，需含 nvcc 和 cuBLAS）。https://developer.nvidia.com/cuda-12-8-1-download-archive"
                } else {
                    Write-Host '缺少 CUDA Toolkit（nvcc 和 cuBLAS）。https://developer.nvidia.com/cuda-12-8-1-download-archive'
                }
            }
            if (-not $Offline) {
                Write-Host '可用 WinGet 联网安装上述系统组件，下载数 GB，可能请求管理员权限。不会安装显卡驱动或自动重启。'
            }
            if (-not $Offline -and ($InstallBuildTools -or ($Interactive -and (Read-Host '安装缺少的系统组件吗？[y/N]') -eq 'y'))) {
                if (-not (Get-Command winget.exe -ErrorAction SilentlyContinue)) { throw '找不到 WinGet。请用上方官网安装，或从 Microsoft Store 安装“应用安装程序”后重试。' }
                if ($needVC) {
                    Install-SystemTool 'Microsoft.VisualStudio.2022.BuildTools' '--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'
                    $vs = Find-VisualStudio
                    if (-not $vs) { throw '未检测到 MSVC x64，请在 Visual Studio Installer 补选 C++ 桌面开发后重试。' }
                }
                if ($needCuda) {
                    Install-SystemTool 'Nvidia.CUDA' '-y -gm2 -s -n nvcc_12.8 cudart_12.8 cublas_12.8 cublas_dev_12.8 nvrtc_12.8 nvrtc_dev_12.8 thrust_12.8' '12.8'
                    $env:CUDA_PATH = [Environment]::GetEnvironmentVariable('CUDA_PATH_V12_8', 'Machine')
                    if (-not $env:CUDA_PATH) { $env:CUDA_PATH = "$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v12.8" }
                    $cudaCompiler = Find-CudaCompiler
                    if (-not $cudaCompiler) { throw '尚未找到可用的 CUDA 12.0+ nvcc.exe，请检查 CUDA_PATH 后重开 Install.cmd。' }
                }
            } else {
                $missing += '上述编译组件（手动安装，或运行 Install.cmd -InstallBuildTools）'
            }
        }
        $cmakeFile = Find-BuildTool $cmake 'CMake\bin'
        $ninjaFile = Find-BuildTool $ninja 'Ninja'
        if ($Offline) {
            if (-not $cmakeFile) { $missing += 'CMake 3.24+' }
            if (-not $ninjaFile) { $missing += 'Ninja' }
            if ($CheckOnly -or $missing) {
                try { & $launcher -CheckHeaders }
                catch { $missing += $_.Exception.Message }
            }
        }
    }

    if ($missing) { throw "还需要准备以下内容。$([Environment]::NewLine)  $($missing -join ([Environment]::NewLine + '  '))" }
    if ($CheckOnly) {
        Write-Host '未发现缺项。仅检查本地依赖，不编译、不启动，也不探测显卡。'
        exit 0
    }
    if (-not $BuildOnly -and -not $Python) { $Python = Install-PrivateTool $py }
    if (-not $Exe) {
        if ($cudaCompiler) {
            # Update CUDA_PATH only so start-studio.ps1 keeps its Volta CUDA 13 -> 12.x fallback.
            $env:CUDA_PATH = Split-Path -Parent (Split-Path -Parent $cudaCompiler)
        }
        if (-not $cmakeFile) { $cmakeFile = Install-PrivateTool $cmake }
        if (-not $ninjaFile) { $ninjaFile = Install-PrivateTool $ninja }
        $env:Path = "$(Split-Path -Parent $cmakeFile);$(Split-Path -Parent $ninjaFile);$env:Path"
        & $launcher -BuildOnly -DownloadDeps:(-not $Offline) -BuildDesktop:$Desktop
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
        $Exe = "$root\out\studio\ae.exe"
    }
    if ($BuildOnly) { exit 0 }
    if ($Benchmark -or $Serve) {
        $options = @('--ae', $Exe, '--weights', $Weights, '--gpu', $Gpu)
        if ($Serve) {
            $options += '--recipe', $Serve, '--serve-port', $Port
            Write-Host "本机服务  $Serve  |  GPU $Gpu  |  http://127.0.0.1:$Port/v1"
        } else {
            $dest = if ($Report) { $Report } else { "$root\out\measure\$(Get-Date -Format yyyyMMdd-HHmmss).json" }
            if ($Report) { [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($Report)) }
            [void][IO.Directory]::CreateDirectory("$root\out\measure")
            $options += '--recipe', $Benchmark, '--out', $dest, '--rounds', $Rounds, '--csv', "$root\out\measure\results.csv"
            if ($Quality) { $options += '--quality' }
            Write-Host "基准流程  $Benchmark  |  GPU $Gpu  |  $dest"
        }
        if ($MaxTokens) { $options += '--max-tokens', $MaxTokens }
        if ($Effort) { $options += '--effort', $Effort.ToLowerInvariant() }
        if ($Helper -ge 0) { $options += '--helper', $Helper }
        if ($Draft) { $options += '--draft', $paths.GetUnresolvedProviderPathFromPSPath($Draft) }
        $env:Path = (@(Get-CudaRuntimeFolders) + $env:Path) -join ';'
        $cudaBlock = Get-StudioCudaBlockReason $root
        if ($cudaBlock) { throw $cudaBlock }
        & $Python -B "$PSScriptRoot\preview_bench.py" @options
        exit $LASTEXITCODE
    }
    $desktopExe = Join-Path (Split-Path -Parent $Exe) 'AntiEntropy.exe'
    $legacyArgs = '-Interactive -Offline -NoShortcut -Exe "{0}" -Python "{1}"' -f $Exe, $Python
    $desktopArgs = '--python "{0}" --ae "{1}"' -f $Python, $Exe
    $hasDesktop = [IO.File]::Exists($desktopExe)
    if ($Desktop -and -not $hasDesktop) { throw '缺少 AntiEntropy.exe，请使用含桌面端的安装包，或从源码构建。' }
    if (($Shortcut -or ($Interactive -and -not $Weights)) -and -not $NoShortcut -and -not $UseApiKey -and -not $Browser) {
        if ($hasDesktop) { New-StudioShortcut $desktopExe $desktopArgs }
        else { New-StudioShortcut "$root\Install.cmd" $legacyArgs }
    }
    if ($hasDesktop -and -not ($Browser -or $NoOpen -or $UseApiKey -or $Weights -or $PSBoundParameters.ContainsKey('Port'))) {
        $env:Path = (@(Get-CudaRuntimeFolders) + $env:Path) -join ';'
        Start-Process -FilePath $desktopExe -ArgumentList $desktopArgs -WorkingDirectory $root
        exit 0
    }
    if (-not $QuickTune) { Write-Host '正在启动本机工作台。使用期间请保留本窗口，按 Ctrl+C 退出。' }
    $studioPort = if ($PSBoundParameters.ContainsKey('Port')) { $Port } else { 0 }
    & $launcher -Exe $Exe -Python $Python -Weights $Weights -Port $studioPort -NoOpen:$NoOpen -UseApiKey:$UseApiKey @preview
    exit $LASTEXITCODE
} catch {
    if ($Doctor) {
        [Console]::Error.WriteLine('诊断未完成，请检查参数并为 -Report 指定可写的新文件。')
        exit 2
    }
    Write-Host "未完成。$($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    if ($Doctor -and $oldEncoding) { [Console]::OutputEncoding = $oldEncoding }
    $env:Path = $oldPath
    $env:CUDA_PATH = $oldCuda
    $env:PYTHON_MANAGER_AUTOMATIC_INSTALL = $oldManager
}
