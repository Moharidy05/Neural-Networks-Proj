@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"
set "FORCE_TRAIN=0"
set "FORCE_PREDICT=0"
set "NO_PAUSE=0"

for %%A in (%*) do (
    if /I "%%~A"=="--train" set "FORCE_TRAIN=1"
    if /I "%%~A"=="--predict" set "FORCE_PREDICT=1"
    if /I "%%~A"=="--no-pause" set "NO_PAUSE=1"
)

echo [NN] ============================================================
echo [NN] FCIS 2026 NN: Top-View Scene Classification Pipeline
echo [NN] Repo root: %CD%
echo [NN] ============================================================

rem detect python with torch (prefer aerial_dl conda env, else conda base, else PATH)
set "PY_EXE="
where conda >nul 2>nul
if !errorlevel! equ 0 (
    call conda activate aerial_dl >nul 2>nul
    python -c "import torch" >nul 2>nul
    if !errorlevel! equ 0 set "PY_EXE=python"
)

if not defined PY_EXE (
    for /f "delims=" %%I in ('where conda 2^>nul') do (
        set "CONDA_BIN=%%~dpI"
        if exist "!CONDA_BIN!..\python.exe" (
            "!CONDA_BIN!..\python.exe" -c "import torch" >nul 2>nul
            if !errorlevel! equ 0 set "PY_EXE=!CONDA_BIN!..\python.exe"
        )
    )
)

if not defined PY_EXE (
    python -c "import torch" >nul 2>nul
    if !errorlevel! equ 0 set "PY_EXE=python"
)

if not defined PY_EXE (
    echo [NN] FAIL: Could not find a Python environment with PyTorch installed.
    echo [NN] Run setup_env.bat or activate your conda environment first.
    set "EXIT_CODE=1"
    goto :finish
)

echo [NN] Using Python: !PY_EXE!

rem create outputs directory structure
for %%D in (outputs\checkpoints outputs\plots outputs\predictions outputs\submissions outputs\reports) do (
    if not exist "%%D" mkdir "%%D"
)

rem step 1: verify unified 80/20 split exists
if not exist "Data\preprocessing_outputs\train.csv" (
    echo [NN] Generating unified stratified 80/20 split...
    "!PY_EXE!" src\preprocessing\preprocessing.py
    if !errorlevel! neq 0 (
        echo [NN] FAIL: preprocessing.py failed.
        set "EXIT_CODE=1"
        goto :finish
    )
) else (
    echo [NN] Split verified: Data\preprocessing_outputs\train.csv and validation.csv exist.
)

rem step 2: train missing custom models (or all when --train is passed)
for %%M in (model1_resse model2_multiscale model3_densenet model4_convmixer) do (
    if "!FORCE_TRAIN!"=="1" (
        echo [NN] Training %%M ...
        "!PY_EXE!" src\train.py --model %%M --epochs 60 --batch-size 32 --grad-accum 2
        if !errorlevel! neq 0 (
            echo [NN] FAIL: training failed for %%M.
            set "EXIT_CODE=1"
            goto :finish
        )
    ) else if not exist "models\from_scratch\%%M\best.pth" (
        echo [NN] Missing checkpoint for %%M; training now...
        "!PY_EXE!" src\train.py --model %%M --epochs 60 --batch-size 32 --grad-accum 2
        if !errorlevel! neq 0 (
            echo [NN] FAIL: training failed for %%M.
            set "EXIT_CODE=1"
            goto :finish
        )
    ) else (
        echo [NN] Found trained checkpoint for %%M ^(use --train to retrain^).
    )
)

rem step 3: run 8-view d4 tta inference for any missing predictions (or when --predict/--train)
for %%M in (model1_resse model2_multiscale model3_densenet model4_convmixer) do (
    set "NEED_PRED=0"
    if "!FORCE_TRAIN!"=="1" set "NEED_PRED=1"
    if "!FORCE_PREDICT!"=="1" set "NEED_PRED=1"
    if not exist "models\from_scratch\%%M\test_probs_tta.npy" set "NEED_PRED=1"
    if not exist "models\from_scratch\%%M\submission.csv" set "NEED_PRED=1"
    if "!NEED_PRED!"=="1" (
        echo [NN] Running 8-view D4 TTA inference for %%M...
        "!PY_EXE!" src\predict.py --model %%M --batch-size 32
        if !errorlevel! neq 0 (
            echo [NN] FAIL: inference failed for %%M.
            set "EXIT_CODE=1"
            goto :finish
        )
    )
)

rem step 4: build calibrated multi-model ensemble
echo [NN] Running calibrated multi-model ensemble...
"!PY_EXE!" src\ensemble.py
if !errorlevel! neq 0 (
    echo [NN] FAIL: ensemble.py failed.
    set "EXIT_CODE=1"
    goto :finish
)

rem step 5: sync deliverables to outputs/ and run [NN] validation suite
echo [NN] Running [NN] compliance and submission validator...
"!PY_EXE!" src\validate_nn.py
if !errorlevel! neq 0 (
    echo [NN] FAIL: one or more [NN] validation checks failed.
    set "EXIT_CODE=1"
    goto :finish
)

rem step 6: generate final documentation pdf and cover letter
echo [NN] Generating final documentation PDF and cover letter...
"!PY_EXE!" src\generate_reports.py
if !errorlevel! neq 0 (
    echo [NN] FAIL: report generation failed.
    set "EXIT_CODE=1"
    goto :finish
)

echo.
echo [NN] ============================================================
echo [NN] ALL PIPELINE AND VALIDATION CHECKS PASSED!
echo [NN] Primary submission: outputs\submissions\submission_ensemble.csv
echo [NN] Summary report    : outputs\nn_validation_summary.md
echo [NN] Documentation PDF : outputs\reports\final_project_documentation.pdf
echo [NN] Cover letter      : outputs\reports\cover_letter.pdf
echo [NN] ============================================================
set "EXIT_CODE=0"

:finish
if "!NO_PAUSE!"=="0" pause
exit /b !EXIT_CODE!
