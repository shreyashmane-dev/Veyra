@echo off
cd /d "%~dp0"
echo ======================================================================
echo   VEYRA-LM: NVIDIA GPU TRAINING LAUNCHER
echo ======================================================================
echo.

python -c "import torch; assert torch.cuda.is_available(), 'CUDA NOT FOUND!'" >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] CUDA is not active in your Python environment.
    echo Install a CUDA-enabled PyTorch build, or train on Kaggle/Colab instead.
    echo.
    pause
    exit /b 1
)

echo [OK] NVIDIA GPU detected.
python -c "import torch; print('  Device:', torch.cuda.get_device_name(0)); print('  VRAM  :', round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1), 'GB')"
echo.

echo Launching VEYRA-LM 125M training...
python scripts/run_kaggle_pipeline.py --model 125m --steps 2500 --batch-size 4 --save-interval 250 --max-to-keep 2

echo.
echo Training command finished. Check output logs / checkpoints directory.
pause
