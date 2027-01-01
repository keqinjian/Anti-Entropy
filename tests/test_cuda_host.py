"""Offline Windows launch checks. No GPU children or affinity changes."""
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import cuda_pause, local_service, studio_runtime


class HostTests(unittest.TestCase):
    def test_linked_worktrees(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            main, a, b = base / "main", base / "a", base / "b"
            for checkout in (a, b):
                entry = main / ".git" / "worktrees" / checkout.name
                entry.mkdir(parents=True)
                checkout.mkdir()
                (checkout / ".git").write_text(f"gitdir: {entry}\n", encoding="utf8")
                (entry / "commondir").write_text("../..\n")
                (entry / "gitdir").write_text(f"{checkout / '.git'}\n", encoding="utf8")
            for start in (main, a):
                self.assertEqual(set(local_service._checkout_roots(start)), {main, a, b})
            (b / ".local").mkdir()
            (b / cuda_pause.MARKER).write_text("incident", encoding="utf-8")
            with (patch.object(local_service, "os", SimpleNamespace(name="nt")),
                  patch.object(local_service, "__file__", a / "tools" / "local_service.py"),
                  patch.object(local_service, "_process_mask") as mask):
                with self.assertRaisesRegex(RuntimeError, "PAUSE-CUDA"):
                    local_service.check_benchmark_host()
                mask.assert_not_called()

    def test_direct_update_predecessor_blocks_before_affinity(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            old, new, unrelated = (base / name for name in ("旧版", "新版", "独立安装"))
            for root in (old, new, unrelated):
                (root / ".local").mkdir(parents=True)
                (root / "tools").mkdir()
                (root / "Install.cmd").touch()
                (root / "tools/studio_update.py").touch()
            (new / cuda_pause.SOURCE).write_text(old.name, encoding="utf-8")
            (unrelated / cuda_pause.MARKER).touch()
            self.assertIsNone(cuda_pause.block_reason(new))
            (old / cuda_pause.MARKER).touch()
            with (patch.object(local_service, "os", SimpleNamespace(name="nt")),
                  patch.object(local_service, "_checkout_roots", return_value=[new]),
                  patch.object(local_service, "_process_mask") as mask):
                with self.assertRaisesRegex(RuntimeError, "PAUSE-CUDA"):
                    local_service.check_benchmark_host()
                mask.assert_not_called()
            self.assertFalse((new / cuda_pause.MARKER).exists())
            old.rename(base / "归档")
            self.assertIn("UPDATE-SOURCE", cuda_pause.block_reason(new))
            self.assertTrue((base / "归档" / cuda_pause.MARKER).is_file())
            self.assertEqual((new / cuda_pause.SOURCE).read_text(encoding="utf-8"), old.name)
            old.mkdir()  # Merely recreating the pathname is not recovery.
            self.assertIn("UPDATE-SOURCE", cuda_pause.block_reason(new))

    def test_invalid_or_linked_update_source_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "new"
            (root / ".local").mkdir(parents=True)
            record = root / cuda_pause.SOURCE
            for invalid in ("", "..", "../other", "..\\other", "C:\\old", "CON", "new", "other\n", "x" * 1025):
                record.write_text(invalid, encoding="utf-8")
                self.assertIn("UPDATE-SOURCE", cuda_pause.block_reason(root))
                self.assertEqual(record.read_text(encoding="utf-8"), invalid)
            (Path(folder) / "old").mkdir()
            link = Path(folder) / "alias"
            try:
                link.symlink_to(Path(folder) / "old", target_is_directory=True)
            except (OSError, NotImplementedError):
                return  # Windows accounts may not have symlink privileges.
            record.write_text(link.name, encoding="utf-8")
            self.assertIn("UPDATE-SOURCE", cuda_pause.block_reason(root))

    @unittest.skipUnless(os.name == "nt", "Windows PowerShell is required")
    def test_windows_powershell_guard_on_temporary_installations(self):
        # Only the guard script and synthetic directories; no GPU commands.
        helper = Path(__file__).resolve().parents[1] / "tools/cuda-pause.ps1"
        powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            old, new, unrelated = (base / name for name in ("旧版", "新版", "独立安装"))
            for root in (old, new, unrelated):
                (root / ".local").mkdir(parents=True)
                (root / "tools").mkdir()
                (root / "Install.cmd").touch()
                (root / "tools/studio_update.py").touch()
            env = dict(os.environ, AE_PAUSE_PROBE_HELPER=str(helper), AE_PAUSE_PROBE_ROOT=str(new))
            command = ('. $env:AE_PAUSE_PROBE_HELPER; '
                       '$reason = Get-StudioCudaBlockReason $env:AE_PAUSE_PROBE_ROOT; '
                       'if ($reason) { Write-Output "BLOCKED" } else { Write-Output "CLEAR" }')

            def probe(expected):
                completed = subprocess.run([str(powershell), "-NoLogo", "-NoProfile", "-NonInteractive",
                                            "-ExecutionPolicy", "Bypass", "-Command", command],
                                           env=env, capture_output=True, text=True, check=True, timeout=15)
                self.assertEqual(completed.stdout.strip(), expected)
                self.assertEqual(bool(cuda_pause.block_reason(new)), expected == "BLOCKED")

            (unrelated / cuda_pause.MARKER).touch()
            probe("CLEAR")
            record = new / cuda_pause.SOURCE
            record.write_text(old.name, encoding="utf-8")
            probe("CLEAR")
            (old / cuda_pause.MARKER).touch()
            probe("BLOCKED")
            old.rename(base / "归档")
            probe("BLOCKED")
            old.mkdir()
            probe("BLOCKED")
            record.write_text("../归档", encoding="utf-8")
            probe("BLOCKED")

    @unittest.skipUnless(os.name == "nt", "Windows PowerShell is required")
    def test_windows_powershell_cuda_and_python_helpers(self):
        repo = Path(__file__).resolve().parents[1]
        powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        script = r"""
$ErrorActionPreference = 'Stop'
$base = [IO.Path]::GetFullPath($env:AE_TEST_BASE)
$paths = $ExecutionContext.SessionState.Path
function Get-FunctionSources([string] $file, [string[]] $names) {
    $tokens = $null; $errors = $null
    $ast = [System.Management.Automation.Language.Parser]::ParseFile($file, [ref]$tokens, [ref]$errors)
    if ($errors) { throw ($errors -join "`n") }
    foreach ($name in $names) {
        $fn = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name }, $true)
        if (-not $fn) { throw "Missing function $name in $file" }
        $fn.Extent.Text
    }
}
function Assert-Eq($actual, $expected, $label) {
    if ($actual -ne $expected) { throw "$label : expected <$expected>, got <$actual>" }
}
function Assert-Throws([scriptblock] $action, [string] $pattern, $label) {
    try { & $action } catch {
        if ($_.Exception.Message -match $pattern) { return }
        throw "$label : unexpected error <$($_.Exception.Message)>"
    }
    throw "$label : expected error matching <$pattern>"
}

# 1. Verify Get-CudaToolkitVersion parses real stub output safely.
foreach ($code in Get-FunctionSources (Join-Path $env:AE_TEST_REPO 'tools\install.ps1') @('Find-Applications','Get-CudaToolkitVersion','Find-CudaCompiler')) {
    . ([scriptblock]::Create($code))
}
$stub11 = Join-Path $base 'stub11.cmd'
$stub12 = Join-Path $base 'stub12.cmd'
$stubBad = Join-Path $base 'stubBad.cmd'
[IO.File]::WriteAllText($stub11, "@echo off`r`necho Cuda compilation tools, release 11.6, V11.6.55`r`n")
[IO.File]::WriteAllText($stub12, "@echo off`r`necho Cuda compilation tools, release 12.8, V12.8.61`r`n")
[IO.File]::WriteAllText($stubBad, "@echo off`r`nexit /b 1`r`n")
Assert-Eq ((Get-CudaToolkitVersion $stub11).ToString(2)) '11.6' 'parse-11.6'
Assert-Eq ((Get-CudaToolkitVersion $stub12).ToString(2)) '12.8' 'parse-12.8'
Assert-Eq (Get-CudaToolkitVersion $stubBad) $null 'parse-fail'

# 2. Verify Find-CudaCompiler rejects 11.6, upgrades to V12_8, and never overrides CUDACXX.
$nvcc11 = Join-Path $base 'v11.6\bin\nvcc.exe'
$nvcc12 = Join-Path $base 'v12.8\bin\nvcc.exe'
$nvcc13 = Join-Path $base 'v13.0\bin\nvcc.exe'
foreach ($p in @($nvcc11, $nvcc12, $nvcc13)) {
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $p))
    [IO.File]::WriteAllBytes($p, [byte[]]@())
}
$versions = @{ $nvcc11 = [version]'11.6'; $nvcc12 = [version]'12.8'; $nvcc13 = [version]'13.0' }
function Get-CudaToolkitVersion([string] $Nvcc) { return $versions[$Nvcc] }
function Find-Applications($name) { return @() }
$env:CUDACXX = $null
$env:CUDA_PATH = (Join-Path $base 'v11.6') + '\'
$env:CUDA_PATH_V12_8 = $null
$env:CUDA_PATH_V12_9 = $null
Assert-Eq (Find-CudaCompiler) $null 'install-reject-11.6'
Assert-Eq $script:legacyCuda '11.6' 'install-record-legacy'
$env:CUDA_PATH_V12_8 = Join-Path $base 'v12.8'
Assert-Eq (Find-CudaCompiler) $nvcc12 'install-upgrade-12.8'
$env:CUDACXX = $nvcc11
Assert-Throws { Find-CudaCompiler } '11\.6' 'install-explicit-cudacxx-11.6'

# 3. Verify start-studio Resolve-StudioNvcc and Find-StudioPython.
foreach ($code in Get-FunctionSources (Join-Path $env:AE_TEST_REPO 'tools\start-studio.ps1') @('Find-StudioTools','Find-StudioTool','Test-StudioPython','Find-StudioPython','Resolve-StudioNvcc')) {
    . ([scriptblock]::Create($code))
}
function Test-StudioNvccVolta([string] $compiler) { return $compiler -ne $nvcc13 }
function Test-StudioNeedsVolta($compiler, $targets) { return ($targets -match '(^|;)70(-real|-virtual)?(;|$)') -or ($env:AE_FAKE_VOLTA -eq '1') }
$env:CUDACXX = $null
$env:AE_FAKE_VOLTA = '0'
$env:CUDA_PATH_V12_8 = $null
$env:CUDA_PATH_V12_9 = $null
Assert-Throws { Resolve-StudioNvcc $nvcc11 'native' } '11\.6' 'studio-reject-11.6'
$env:CUDA_PATH_V12_8 = Join-Path $base 'v12.8'
Assert-Eq (Resolve-StudioNvcc $nvcc11 'native') $nvcc12 'studio-upgrade-12.8'
$env:AE_FAKE_VOLTA = '1'
Assert-Eq (Resolve-StudioNvcc $nvcc13 'native') $nvcc12 'studio-volta-13-to-12.8'
$env:CUDACXX = $nvcc11
Assert-Throws { Resolve-StudioNvcc $nvcc11 'native' } '11\.6' 'studio-explicit-cudacxx-11.6'
$env:CUDACXX = $null
$pyOld = Join-Path $base 'old-python.exe'
$pyNew = Join-Path $base 'new-python.exe'
$pyLauncher = Join-Path $base 'py.exe'
foreach ($p in @($pyOld, $pyNew, $pyLauncher)) { [IO.File]::WriteAllBytes($p, [byte[]]@()) }
function Find-StudioTools($name) { if ($name -eq 'python.exe') { return @($pyOld, $pyNew) }; return @() }
function Test-StudioPython([string] $file, [string[]] $extra = @()) { return $file -eq $pyNew }
Assert-Eq (Find-StudioPython '').Exe $pyNew 'studio-skip-old-python'
function Find-StudioTools($name) { if ($name -eq 'py.exe') { return @($pyLauncher) }; return @() }
function Test-StudioPython([string] $file, [string[]] $extra = @()) { return ($file -eq $pyLauncher) -and ($extra -join ' ') -eq '-3' }
$fallback = Find-StudioPython ''
Assert-Eq $fallback.Exe $pyLauncher 'studio-py-launcher-fallback'
Assert-Eq ($fallback.Args -join ' ') '-3' 'studio-py-launcher-args'
function Test-StudioPython([string] $file, [string[]] $extra = @()) { return $false }
Assert-Throws { Find-StudioPython $pyOld } '3\.10' 'studio-explicit-old-python'
Write-Output 'OK'
"""
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, AE_TEST_REPO=str(repo), AE_TEST_BASE=folder)
            completed = subprocess.run([str(powershell), "-NoLogo", "-NoProfile", "-NonInteractive",
                                        "-ExecutionPolicy", "Bypass", "-Command", script],
                                       env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                       timeout=20)
            self.assertEqual(completed.returncode, 0, completed.stderr or completed.stdout)
            self.assertEqual(completed.stdout.strip().splitlines()[-1], "OK")

    @unittest.skipUnless(os.name == "nt", "Windows PowerShell is required")
    def test_windows_entrypoints_select_cuda_without_mocks(self):
        repo = Path(__file__).resolve().parents[1]
        powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        script = r"""
$ErrorActionPreference = 'Stop'
$base = [IO.Path]::GetFullPath($env:AE_TEST_BASE)
$repo = $env:AE_TEST_REPO
function New-StubExe([string] $path, [string] $body) {
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $path))
    $src = "using System; class Program { static int Main(string[] args) { $body } }"
    Add-Type -TypeDefinition $src -OutputAssembly $path -OutputType ConsoleApplication | Out-Null
}
function Invoke-Script([string] $file, [string[]] $arguments, [hashtable] $overrides) {
    $saved = @{}
    foreach ($k in $overrides.Keys) {
        $saved[$k] = [Environment]::GetEnvironmentVariable($k)
        Set-Item -LiteralPath "Env:$k" -Value $overrides[$k]
    }
    $prev = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        $out = @(& $env:AE_PS_EXE -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $file @arguments 2>&1)
        return @{ Code = $LASTEXITCODE; Text = ($out -join "`n") }
    } finally {
        $ErrorActionPreference = $prev
        foreach ($k in $saved.Keys) {
            if ($null -eq $saved[$k]) { Remove-Item -LiteralPath "Env:$k" -ErrorAction SilentlyContinue }
            else { Set-Item -LiteralPath "Env:$k" -Value $saved[$k] }
        }
    }
}
function Assert-True([bool] $cond, [string] $label, [string] $text) {
    if (-not $cond) { throw "$label FAILED:`n$text" }
}

$tools = Join-Path $base 'tools'
$nvcc11 = Join-Path $base 'v11.6\bin\nvcc.exe'
$nvcc12 = Join-Path $base 'v12.8\bin\nvcc.exe'
$nvcc13 = Join-Path $base 'v13.0\bin\nvcc.exe'
$nvcc127 = Join-Path $base 'v12.7\bin\nvcc.exe'
$nvcc129 = Join-Path $base 'v12.9\bin\nvcc.exe'
$smi = Join-Path $tools 'nvidia-smi.exe'
$smiLog = Join-Path $base 'smi-calls.log'
New-StubExe (Join-Path $tools 'cl.exe') 'Console.WriteLine("cl"); return 0;'
New-StubExe (Join-Path $tools 'cmake.exe') 'Console.WriteLine("cmake version 3.31.0"); return 0;'
New-StubExe (Join-Path $tools 'ninja.exe') 'Console.WriteLine("1.12.0"); return 0;'
New-StubExe $smi 'var log = Environment.GetEnvironmentVariable("AE_SMI_LOG"); if (!string.IsNullOrEmpty(log)) System.IO.File.AppendAllText(log, "hit\n"); Console.WriteLine("7.0"); return 0;'
New-StubExe $nvcc11 'if (args.Length > 0 && args[0] == "--list-gpu-code") { Console.WriteLine("sm_70"); } else { Console.WriteLine("Cuda compilation tools, release 11.6, V11.6.55"); } return 0;'
New-StubExe $nvcc12 'if (args.Length > 0 && args[0] == "--list-gpu-code") { Console.WriteLine("sm_60"); Console.WriteLine("sm_61"); Console.WriteLine("sm_70"); Console.WriteLine("sm_75"); } else { Console.WriteLine("Cuda compilation tools, release 12.8, V12.8.61"); } return 0;'
New-StubExe $nvcc13 'if (args.Length > 0 && args[0] == "--list-gpu-code") { Console.WriteLine("sm_75"); } else { Console.WriteLine("Cuda compilation tools, release 13.0, V13.0.88"); } return 0;'
New-StubExe $nvcc127 'if (args.Length > 0 && args[0] == "--list-gpu-code") { Console.WriteLine("sm_70"); } else { Console.WriteLine("Cuda compilation tools, release 12.7, V12.7.1"); } return 0;'
New-StubExe $nvcc129 'if (args.Length > 0 && args[0] == "--list-gpu-code") { Console.WriteLine("sm_60"); Console.WriteLine("sm_61"); Console.WriteLine("sm_70"); Console.WriteLine("sm_103"); Console.WriteLine("sm_121"); } else { Console.WriteLine("Cuda compilation tools, release 12.9, V12.9.86"); } return 0;'

$emptyDeps = Join-Path $base 'empty-deps'
$buildDir = Join-Path $base 'build'
[void][IO.Directory]::CreateDirectory($emptyDeps)
$sys32 = Join-Path $env:SystemRoot 'System32'
$install = Join-Path $repo 'tools\install.ps1'
$studio = Join-Path $repo 'tools\start-studio.ps1'
$clean = @{
    CUDACXX = $null; CUDA_PATH = $null; CUDA_PATH_V12_8 = $null; CUDA_PATH_V12_9 = $null
    VSCMD_ARG_TGT_ARCH = $null; PATH = "$tools;$sys32"; AE_SMI_LOG = $smiLog
}
function Reset-SmiLog { if ([IO.File]::Exists($smiLog)) { [IO.File]::Delete($smiLog) } }
function Get-SmiCalls { if ([IO.File]::Exists($smiLog)) { return ([IO.File]::ReadAllLines($smiLog)).Count }; return 0 }

# 1. install.ps1 -CheckOnly rejects sole CUDA 11.6 with clear version message.
$e1 = $clean.Clone(); $e1.CUDA_PATH = Join-Path $base 'v11.6'
$r1 = Invoke-Script $install @('-Offline', '-CheckOnly', '-BuildOnly') $e1
Assert-True ($r1.Code -ne 0 -and $r1.Text -match '11\.6') 'install-sole-11.6' $r1.Text

# 2. install.ps1 -CheckOnly skips CUDA 11.6 and picks V12_8 even with real executables.
$e2 = $clean.Clone(); $e2.CUDA_PATH = (Join-Path $base 'v11.6') + '\'; $e2.CUDA_PATH_V12_8 = Join-Path $base 'v12.8'
$r2 = Invoke-Script $install @('-Offline', '-CheckOnly', '-BuildOnly') $e2
Assert-True ($r2.Text -match '11\.6' -and $r2.Text.Contains($nvcc12)) 'install-upgrade-12.8' $r2.Text

# 3. start-studio.ps1 with NO CUDA_PATH and NO nvcc on PATH falls back to CUDA_PATH_V12_8 without calling nvidia-smi.
Reset-SmiLog
$e3 = $clean.Clone(); $e3.CUDA_PATH_V12_8 = Join-Path $base 'v12.8'
$r3 = Invoke-Script $studio @('-BuildOnly', '-BuildDir', $buildDir, '-Deps', $emptyDeps, '-Architectures', 'native') $e3
Assert-True ($r3.Text.Contains($nvcc12) -and $r3.Text -match 'cpp-httplib' -and (Get-SmiCalls) -eq 0) 'studio-empty-to-v12.8' "$($r3.Text)`nsmi_calls=$(Get-SmiCalls)"

# 4. start-studio.ps1 on real stub Volta (7.0) skips 11.6 AND 13.0, calling nvidia-smi once, selecting 12.8.
Reset-SmiLog
$e4 = $clean.Clone()
$e4.CUDA_PATH = Join-Path $base 'v11.6'
$e4.PATH = "$(Join-Path $base 'v13.0\bin');$tools;$sys32"
$e4.CUDA_PATH_V12_8 = Join-Path $base 'v12.8'
$r4 = Invoke-Script $studio @('-BuildOnly', '-BuildDir', $buildDir, '-Deps', $emptyDeps, '-Architectures', 'native') $e4
Assert-True ($r4.Text.Contains($nvcc12) -and -not $r4.Text.Contains($nvcc13) -and $r4.Text -match 'cpp-httplib' -and (Get-SmiCalls) -eq 1) 'studio-volta-11-and-13-to-12.8' "$($r4.Text)`nsmi_calls=$(Get-SmiCalls)"

# 5. start-studio.ps1 on Volta (7.0) upgrades CUDA 13.0 to 12.8, calling nvidia-smi once.
Reset-SmiLog
$e5 = $clean.Clone(); $e5.CUDA_PATH = Join-Path $base 'v13.0'; $e5.CUDA_PATH_V12_8 = Join-Path $base 'v12.8'
$r5 = Invoke-Script $studio @('-BuildOnly', '-BuildDir', $buildDir, '-Deps', $emptyDeps, '-Architectures', 'native') $e5
Assert-True ($r5.Text.Contains($nvcc12) -and $r5.Text -match 'Volta' -and $r5.Text -match 'cpp-httplib' -and (Get-SmiCalls) -eq 1) 'studio-volta-13-to-12.8' "$($r5.Text)`nsmi_calls=$(Get-SmiCalls)"

# 6. start-studio.ps1 never overrides explicit CUDACXX=11.6 and never probes nvidia-smi.
Reset-SmiLog
$e6 = $clean.Clone(); $e6.CUDACXX = $nvcc11; $e6.CUDA_PATH_V12_8 = Join-Path $base 'v12.8'
$r6 = Invoke-Script $studio @('-BuildOnly', '-BuildDir', $buildDir, '-Deps', $emptyDeps, '-Architectures', 'native') $e6
Assert-True ($r6.Code -ne 0 -and $r6.Text -match '11\.6' -and -not $r6.Text.Contains($nvcc12) -and (Get-SmiCalls) -eq 0) 'studio-explicit-cudacxx-11.6' "$($r6.Text)`nsmi_calls=$(Get-SmiCalls)"

# 7. start-studio.ps1 with PATH-only CUDA 12.8 selects it with zero nvidia-smi calls.
Reset-SmiLog
$e7 = $clean.Clone(); $e7.PATH = "$(Join-Path $base 'v12.8\bin');$tools;$sys32"
$r7 = Invoke-Script $studio @('-BuildOnly', '-BuildDir', $buildDir, '-Deps', $emptyDeps, '-Architectures', 'native') $e7
Assert-True ($r7.Text.Contains($nvcc12) -and $r7.Text -match 'cpp-httplib' -and (Get-SmiCalls) -eq 0) 'studio-path-only-12.8-no-smi' "$($r7.Text)`nsmi_calls=$(Get-SmiCalls)"

# 8. Explicit Blackwell targets never fall back to an incompatible CUDACXX.
Reset-SmiLog
$e8 = $clean.Clone(); $e8.CUDACXX = $nvcc127; $e8.CUDA_PATH_V12_8 = Join-Path $base 'v12.8'
$r8 = Invoke-Script $studio @('-BuildOnly', '-BuildDir', $buildDir, '-Deps', $emptyDeps, '-Architectures', '120-real') $e8
Assert-True ($r8.Code -ne 0 -and $r8.Text -match 'Blackwell' -and $r8.Text -match '12\.8' -and (Get-SmiCalls) -eq 0) 'studio-blackwell-explicit-old' $r8.Text

# 9. Automatic compiler discovery skips a toolkit below the requested floor.
Reset-SmiLog
$e9 = $clean.Clone(); $e9.CUDA_PATH = Join-Path $base 'v12.7'; $e9.CUDA_PATH_V12_8 = Join-Path $base 'v12.8'
$r9 = Invoke-Script $studio @('-BuildOnly', '-BuildDir', $buildDir, '-Deps', $emptyDeps, '-Architectures', '100-real;120-real') $e9
Assert-True ($r9.Text.Contains($nvcc12) -and $r9.Text -match 'Blackwell' -and $r9.Text -match 'cpp-httplib' -and (Get-SmiCalls) -eq 0) 'studio-blackwell-auto-12.8' $r9.Text

# 10. SM103/121 need 12.9; a Volta mix must also retain SM70 support.
Reset-SmiLog
$e10 = $clean.Clone(); $e10.CUDA_PATH = Join-Path $base 'v13.0'; $e10.CUDA_PATH_V12_8 = Join-Path $base 'v12.8'; $e10.CUDA_PATH_V12_9 = Join-Path $base 'v12.9'
$r10 = Invoke-Script $studio @('-BuildOnly', '-BuildDir', $buildDir, '-Deps', $emptyDeps, '-Architectures', '70-real;103-real;121-real') $e10
Assert-True ($r10.Text.Contains($nvcc129) -and $r10.Text -match 'Volta' -and $r10.Text -match 'cpp-httplib' -and (Get-SmiCalls) -eq 0) 'studio-mixed-70-103-121' $r10.Text

# 11. Missing a compatible compiler is an actionable error, not a CMake failure downstream.
Reset-SmiLog
$e11 = $clean.Clone(); $e11.CUDA_PATH = Join-Path $base 'v12.8'
$r11 = Invoke-Script $studio @('-BuildOnly', '-BuildDir', $buildDir, '-Deps', $emptyDeps, '-Architectures', '103;121') $e11
Assert-True ($r11.Code -ne 0 -and $r11.Text -match 'Blackwell' -and $r11.Text -match '12\.9' -and (Get-SmiCalls) -eq 0) 'studio-missing-12.9' $r11.Text

# 12. Explicit Pascal never selects CUDA 13 even on a mixed machine.
Reset-SmiLog
$e12 = $clean.Clone(); $e12.CUDACXX = $nvcc13; $e12.CUDA_PATH_V12_8 = Join-Path $base 'v12.8'
$r12 = Invoke-Script $studio @('-BuildOnly', '-BuildDir', $buildDir, '-Deps', $emptyDeps, '-Architectures', '60-real;61-real') $e12
Assert-True ($r12.Code -ne 0 -and $r12.Text -match 'Pascal' -and (Get-SmiCalls) -eq 0) 'studio-pascal-explicit-13' $r12.Text

# 13. Choose a CUDA 12.x compiler with *both* requested targets, not just SM70.
Reset-SmiLog
$e13 = $clean.Clone(); $e13.CUDA_PATH = Join-Path $base 'v12.7'; $e13.CUDA_PATH_V12_8 = Join-Path $base 'v12.8'
$r13 = Invoke-Script $studio @('-BuildOnly', '-BuildDir', $buildDir, '-Deps', $emptyDeps, '-Architectures', '60-real;61-real') $e13
Assert-True ($r13.Text.Contains($nvcc12) -and $r13.Text -match 'Pascal' -and $r13.Text -match 'cpp-httplib' -and (Get-SmiCalls) -eq 0) 'studio-pascal-fallback-12.8' $r13.Text

Write-Output 'OK'
"""
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, AE_TEST_REPO=str(repo), AE_TEST_BASE=folder, AE_PS_EXE=str(powershell))
            completed = subprocess.run([str(powershell), "-NoLogo", "-NoProfile", "-NonInteractive",
                                        "-ExecutionPolicy", "Bypass", "-Command", script],
                                       env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                       timeout=60)
            self.assertEqual(completed.returncode, 0, completed.stderr or completed.stdout)
            self.assertEqual(completed.stdout.strip().splitlines()[-1], "OK")

    def test_inherited_mask(self):
        with (patch.object(local_service, "os", SimpleNamespace(name="nt")),
              patch.object(local_service, "_checkout_roots", return_value=[]),
              patch.object(local_service, "_process_mask", side_effect=[0, 1 << 47, 1 << 47 | 8])):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "logical CPUs"):
                    local_service.check_benchmark_host()
            local_service.check_benchmark_host()

    def test_studio_pause_allows_control_and_cpu(self):
        with patch.object(local_service, "check_benchmark_host", side_effect=RuntimeError("paused")):
            for args in (["devices"], ["serve", "--gpu", "0"], ["control", "load"]):
                with self.assertRaisesRegex(studio_runtime.Error, "paused"):
                    studio_runtime.check_cuda_command(["ae", *args])
            for args in (["--version"], ["run", "--cpu"], ["control", "unload"], ["control", "status"]):
                studio_runtime.check_cuda_command(["ae", *args])
