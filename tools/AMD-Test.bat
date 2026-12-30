@echo off
rem AMD test kit: lies at the kit root next to wrapper\ and tools\ (build-release-zip.py --amd-test-kit).
rem Installs and tests every engine in this folder, then leaves test-result.zip next to this file.
rem Runs every engine with the rocm_win defaults, plus two contrast runs with torch's own
rem settings (+miopen, +noaotriton: windows-test-all.ps1) to see whether ROCm 7.14 still needs them.
title EchokrauTTS AMD test
echo EchokrauTTS AMD test
echo.
echo Installs every TTS engine into this folder and tests it on your graphics card,
echo two of them a second time with the old speed settings for comparison.
echo This can take one to two hours and needs roughly 60 GB of free space on this drive.
echo If you ran an older test kit, extract this one over the same folder: the models are reused,
echo the engines are rebuilt once for the new ROCm version (about 2 GB of downloads).
echo Leave your monitors connected the way you normally use them, also on the mainboard.
echo Close the game first, so the test has the graphics card to itself.
echo When it is done, test-result.zip appears next to this file: please send it back.
echo It holds the test logs and your system details (Windows, CPU, RAM, graphics card);
echo folder paths in the logs can contain your Windows user name.
echo It is updated after every engine, so you can also send it if you stop early.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\windows-test-all.ps1" -ExpectBackend rocm_win -Pack ^
    -Engines "xtts,f5,moss,pocket,qwen-0.6b,qwen-1.7b,omnivoice,xtts+miopen,f5+noaotriton"
echo.
pause
