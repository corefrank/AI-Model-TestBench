# Dot-source from the repo root. Only this shell's environment changes.
$trt = (Resolve-Path .research/v2/TensorRT-10.8.0.43).Path
$cv = (Resolve-Path .research/v2/sdk/opencv/build).Path
$py = (Resolve-Path .venv-gpu/Scripts/python.exe).Path
$env:PATH = "$trt\bin;$trt\lib;$PWD\.venv-gpu\Lib\site-packages\torch\lib;$cv\x64\vc16\bin;$env:PATH"
$env:PYTHONPATH = "$PWD\src"
$cm = (Get-Command cmake.exe -ErrorAction SilentlyContinue).Source
if (!$cm) {
    $vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products '*' -property installationPath
    $cm = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
}
