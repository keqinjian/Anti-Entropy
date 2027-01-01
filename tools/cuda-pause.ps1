#requires -Version 5.1
# Shared side-by-side launcher guard. No GPU query or mutation is performed.
function Get-CudaPauseItem([string] $Path) {
    try { Get-Item -LiteralPath $Path -Force -ErrorAction Stop }
    catch [System.Management.Automation.ItemNotFoundException] { return $null }
}

function Get-StudioCudaBlockReason([string] $Root) {
    $unresolved = '无法确认升级来源的 CUDA 暂停状态。仅在手工确认主机正常、旧安装确实已不存在或已核实来源后，才可手动移走 .local\UPDATE-SOURCE 关联文件；不要自动清除 PAUSE-CUDA。'
    try {
        $hold = Join-Path $Root '.local\PAUSE-CUDA'
        if (Get-CudaPauseItem $hold) { return "本机已暂停 CUDA。请先检查主机状态和 $hold" }
        $record = Join-Path $Root '.local\UPDATE-SOURCE'
        $entry = Get-CudaPauseItem $record
        if (-not $entry) { return }
        $reparse = [IO.FileAttributes]::ReparsePoint
        foreach ($directory in @($Root, (Join-Path $Root '.local'))) {
            $item = Get-CudaPauseItem $directory
            if (-not $item -or -not $item.PSIsContainer -or ($item.Attributes -band $reparse)) { return $unresolved }
        }
        if ($entry.PSIsContainer -or ($entry.Attributes -band $reparse) -or $entry.Length -gt 1024) { return $unresolved }
        $stream = [IO.File]::OpenRead($record)
        try {
            $bytes = New-Object 'byte[]' 1025
            $count = 0
            while ($count -lt $bytes.Length) {
                $n = $stream.Read($bytes, $count, $bytes.Length - $count)
                if (-not $n) { break }
                $count += $n
            }
            if ($count -gt 1024) { return $unresolved }
            $name = ([Text.UTF8Encoding]::new($false, $true)).GetString($bytes, 0, $count)
        } finally { $stream.Dispose() }
        # Only a literal sibling basename can be recorded. Never resolve a
        # user-supplied absolute path, traverse a junction, or scan siblings.
        if ([string]::IsNullOrEmpty($name) -or $name.EndsWith(' ') -or $name.EndsWith('.') -or
            $name -eq (Split-Path -Leaf $Root) -or $name.IndexOfAny([IO.Path]::GetInvalidFileNameChars()) -ge 0 -or
            $name -match '[\x00-\x1f\x7f<>:"/\\|?*]' -or
            $name -match '^(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]|CONIN\$|CONOUT\$)(\.|$)') { return $unresolved }
        $previous = Join-Path (Split-Path -Parent $Root) $name
        $item = Get-CudaPauseItem $previous
        if (-not $item -or -not $item.PSIsContainer -or ($item.Attributes -band $reparse)) { return $unresolved }
        $local = Get-CudaPauseItem (Join-Path $previous '.local')
        if ($local -and (-not $local.PSIsContainer -or ($local.Attributes -band $reparse))) { return $unresolved }
        $hold = Join-Path $previous '.local\PAUSE-CUDA'
        if (Get-CudaPauseItem $hold) { return "升级来源已暂停 CUDA。请先检查主机状态和 $hold" }
        # A recreated empty directory is not a recovered installation.
        $tools = Get-CudaPauseItem (Join-Path $previous 'tools')
        if (-not $tools -or -not $tools.PSIsContainer -or ($tools.Attributes -band $reparse)) { return $unresolved }
        foreach ($name in 'Install.cmd', 'tools\studio_update.py') {
            $file = Get-CudaPauseItem (Join-Path $previous $name)
            if (-not $file -or $file.PSIsContainer -or ($file.Attributes -band $reparse)) { return $unresolved }
        }
    } catch { return $unresolved }
}
