@echo off
rem Build PrismML llama.cpp + BasinKV CUDA core (MSVC 2022 + Ninja + portable CUDA 13.5, sm_120a-real).
rem Requires cmake and ninja on PATH, and Visual Studio 2022 Build Tools.
setlocal
set ROOT=%~dp0..
set CUDA_PATH=%ROOT%\toolchain\cuda-13.5
set PATH=%CUDA_PATH%\bin;%PATH%
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul || exit /b 1
cmake -S "%ROOT%\llama.cpp\src" -B "%ROOT%\llama.cpp\build-basinkv" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU=OFF -DGGML_CUDA=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=120a-real -DCUDAToolkit_ROOT="%CUDA_PATH%" -DCMAKE_CUDA_COMPILER="%CUDA_PATH%\bin\nvcc.exe" ^
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF || exit /b 1
cmake --build "%ROOT%\llama.cpp\build-basinkv" --config Release -j 15 --target ggml-base ggml-cuda llama llama-server llama-bench || exit /b 1
robocopy "%ROOT%\llama.cpp\prism-b12232" "%ROOT%\llama.cpp\bin-basinkv" /E /NFL /NDL /NJH /NJS >nul
copy /Y "%ROOT%\llama.cpp\build-basinkv\bin\*.dll" "%ROOT%\llama.cpp\bin-basinkv\" || exit /b 1
copy /Y "%ROOT%\llama.cpp\build-basinkv\bin\llama-server.exe" "%ROOT%\llama.cpp\bin-basinkv\" || exit /b 1
copy /Y "%ROOT%\llama.cpp\build-basinkv\bin\llama-bench.exe" "%ROOT%\llama.cpp\bin-basinkv\" || exit /b 1
echo BUILD OK: %ROOT%\llama.cpp\bin-basinkv
