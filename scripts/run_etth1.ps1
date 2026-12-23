param(
    [ValidateSet('smoke', 'main', 'ablation', 'dlinear', 'all')]
    [string]$Stage = 'all',

    # 2021 is the official hard-coded seed and was already run on 2026-12-20.
    # Pass e.g. -Seeds 2022,2023 to run the additional seeds.
    [int[]]$Seeds = @(2021)
)

$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python = Join-Path $env:USERPROFILE '.conda\envs\timefilter\python.exe'
if (-not (Test-Path $Python)) {
    throw "Python env not found: $Python"
}

$LogDir = Join-Path $Root 'logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Invoke-Train {
    param(
        [string]$Name,
        [string[]]$TrainArgs
    )
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $log = Join-Path $LogDir "$Name`_$stamp.log"
    Write-Host "===== START $Name ====="
    Write-Host "log: $log"
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $Python -u run.py @TrainArgs 2>&1 | Tee-Object -FilePath $log
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
    }
    $sw.Stop()
    Write-Host ("===== END $Name elapsed_sec={0:N1} =====" -f $sw.Elapsed.TotalSeconds)
}

$common = @(
    '--task_name', 'long_term_forecast',
    '--is_training', '1',
    '--root_path', './data',
    '--data_path', 'ETTh1.csv',
    '--data', 'ETTh1',
    '--features', 'M',
    '--seq_len', '96',
    '--label_len', '48',
    '--e_layers', '2',
    '--d_layers', '1',
    '--factor', '3',
    '--enc_in', '7',
    '--dec_in', '7',
    '--c_out', '7',
    '--itr', '1',
    '--num_workers', '0',
    '--batch_size', '32',
    '--learning_rate', '0.0001'
)

if ($Stage -in @('smoke', 'all') -and ($Seeds -contains 2021)) {
    Invoke-Train -Name 'smoke_etth1_96' -TrainArgs ($common + @(
        '--model_id', 'ETTh1_96_96_smoke',
        '--model', 'TimeFilter',
        '--pred_len', '96',
        '--dropout', '0.8',
        '--patch_len', '2',
        '--pos', '0',
        '--train_epochs', '1',
        '--d_model', '128',
        '--d_ff', '256',
        '--fix_seed', '2021',
        '--des', 'Exp'
    ))
}

foreach ($seed in $Seeds) {
    # Seed 2021 keeps the original names (Exp) so the 2026-12-20 results stay identifiable.
    # Additional seeds get an explicit _s<seed> tag in the log name and setting string.
    $seedTag = ''
    $des = 'Exp'
    if ($seed -ne 2021) {
        $seedTag = "_s$seed"
        $des = "Exp_s$seed"
    }
    $seedArgs = @('--fix_seed', "$seed", '--des', $des)

    if ($Stage -in @('main', 'all')) {
        foreach ($pred in 96, 192) {
            Invoke-Train -Name "timefilter_etth1_$pred$seedTag" -TrainArgs ($common + $seedArgs + @(
                '--model_id', "ETTh1_96_$pred",
                '--model', 'TimeFilter',
                '--pred_len', "$pred",
                '--dropout', '0.8',
                '--patch_len', '2',
                '--pos', '0',
                '--train_epochs', '10',
                '--d_model', '128',
                '--d_ff', '256'
            ))
        }
    }

    if ($Stage -in @('ablation', 'all')) {
        foreach ($pred in 96, 192) {
            Invoke-Train -Name "wofilter_etth1_$pred$seedTag" -TrainArgs ($common + $seedArgs + @(
                '--model_id', "ETTh1_96_$pred`_woFilter",
                '--model', 'TimeFilter',
                '--pred_len', "$pred",
                '--dropout', '0.8',
                '--patch_len', '2',
                '--pos', '0',
                '--train_epochs', '10',
                '--d_model', '128',
                '--d_ff', '256',
                '--disable_filter', '1'
            ))
        }
    }

    if ($Stage -in @('dlinear', 'all')) {
        foreach ($pred in 96, 192) {
            Invoke-Train -Name "dlinear_etth1_$pred$seedTag" -TrainArgs ($common + $seedArgs + @(
                '--model_id', "ETTh1_96_$pred",
                '--model', 'DLinear',
                '--pred_len', "$pred",
                '--dropout', '0.0',
                '--train_epochs', '10',
                '--d_model', '128',
                '--d_ff', '256',
                '--moving_avg', '25'
            ))
        }
    }
}
