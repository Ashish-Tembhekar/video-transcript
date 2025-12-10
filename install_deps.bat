@echo off
if not exist venv (
    echo Creating venv...
    python -m venv venv
)
call venv\Scripts\activate
echo Installing PyTorch (CPU)...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

echo Installing Dependencies...
pip install flask openai-whisper
echo Done.
