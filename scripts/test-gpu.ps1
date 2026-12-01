# GPUのテストだけを実行します。共通キューの gpu-training の中で呼びます。
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:FX_TRADER_TEST_GPU = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$tests = @(
    'tests/gpu'
    'tests/predict/test_analog.py::test_analog_gpu_matches_cpu'
    'tests/predict/test_sequence.py::test_fp16_matches_fp32_on_gpu'
)
& .venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=.pytest-tmp-gpu -rs @tests
exit $LASTEXITCODE
