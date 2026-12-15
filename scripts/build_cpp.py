"""Fetch the official Windows x64 ORT archive and build with Visual Studio 2022."""

from pathlib import Path
import os
import shutil
import subprocess
import zipfile
from urllib.request import urlopen
from ai_model_testbench.io_utils import verify

NAME = "onnxruntime-win-x64-1.23.2"
SHA = "0b38df9af21834e41e73d602d90db5cb06dbd1ca618948b8f1d66d607ac9f3cd"


def main() -> None:
    archive = Path(".research/ort.zip")
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        with urlopen(
            f"https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/{NAME}.zip",
            timeout=120,
        ) as response:
            archive.write_bytes(response.read())
    verify(archive, SHA)
    with zipfile.ZipFile(archive) as z:
        z.extractall(archive.parent, [i for i in z.namelist() if not i.endswith(".pdb")])
    sdk = (archive.parent / NAME).resolve()
    cmake = shutil.which("cmake")
    if not cmake:
        vswhere = (
            Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        )
        vs = subprocess.check_output(
            [
                vswhere,
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            text=True,
        ).strip()
        cmake = Path(vs) / "Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe"
    subprocess.run(
        [
            cmake,
            "-S",
            "cpp",
            "-B",
            "build",
            "-G",
            "Visual Studio 17 2022",
            "-A",
            "x64",
            f"-DORT_ROOT={sdk}",
        ],
        check=True,
    )
    subprocess.run([cmake, "--build", "build", "--config", "Release"], check=True)


if __name__ == "__main__":
    main()
