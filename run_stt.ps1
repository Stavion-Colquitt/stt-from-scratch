# Start the real STT run (detached, hidden, survives the helper job).
# GPU 0 = RTX 4060 only. GPU 1 (RTX 5070, LM 4) is never referenced.
$root = 'C:\Users\stavi\Projects\stt-scratch'
$code = Join-Path $root 'code'
$logs = Join-Path $root 'logs'
$runLog = Join-Path $logs 'train_stt_stdout.log'
$pidFile = Join-Path $logs 'stt_pids.txt'

if (Test-Path (Join-Path $root 'pause_stt.flag')) {
    "REFUSED $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'): pause_stt.flag present" | Out-File -FilePath $runLog -Append -Encoding utf8
    exit 1
}

$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
Set-Location $code

$pyArgs = @('-3.12', '-u', 'train_stt.py', '--sets', 'train-clean-100', '--epochs', '40', '--run-name', 'stt_v2')
"=== STT LAUNCH $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') py $($pyArgs -join ' ') (runner PID $PID)" | Out-File -FilePath $runLog -Append -Encoding utf8

$p = Start-Process -FilePath 'py' -ArgumentList $pyArgs -NoNewWindow -PassThru `
     -RedirectStandardOutput (Join-Path $logs 'train_stt_py.out') `
     -RedirectStandardError (Join-Path $logs 'train_stt_py.err')
"python pid=$($p.Id) start=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File -FilePath $pidFile -Append -Encoding utf8
$p.WaitForExit()
"python pid=$($p.Id) exited code=$($p.ExitCode) at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File -FilePath $pidFile -Append -Encoding utf8
"=== STT EXIT $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') code $($p.ExitCode)" | Out-File -FilePath $runLog -Append -Encoding utf8
