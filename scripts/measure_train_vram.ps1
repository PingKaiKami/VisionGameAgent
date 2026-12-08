# RQ2: peak training VRAM per arm. Runs each arm for $Steps steps in WSL while sampling nvidia-smi once a second.
#   powershell -File scripts\measure_train_vram.ps1 [-Steps 20]
# Output: results\rq2_train_vram.csv (arm, baseline_mib, peak_mib, peak_minus_baseline_mib, seconds)
param([int]$Steps = 20)
$root = Split-Path $PSScriptRoot -Parent
$out = Join-Path $root 'results\rq2_train_vram.csv'
'arm,baseline_mib,peak_mib,peak_minus_baseline_mib,seconds' | Out-File $out -Encoding utf8
foreach ($arm in 'off', 'ui', 'rand') {
    $base = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    $cmd = "cd /mnt/d/VisionGameAgent && sed -i 's/\r$//' scripts/*.sh && STEPS=$Steps ACCUM=1 bash scripts/train_rq2.sh $arm > results/train_vram_$arm.log 2>&1"
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process wsl -ArgumentList '-e', 'bash', '-c', "`"$cmd`"" -PassThru -WindowStyle Hidden
    $peak = 0
    while (-not $p.HasExited) {
        $m = [int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
        if ($m -gt $peak) { $peak = $m }
        Start-Sleep -Milliseconds 1000
    }
    "$arm,$base,$peak,$($peak - $base),$([int]$sw.Elapsed.TotalSeconds)" | Out-File $out -Append -Encoding utf8
    "$arm done: baseline $base MiB, peak $peak MiB, exit $($p.ExitCode)"
}
