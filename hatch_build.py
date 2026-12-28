"""Include a platform-specific Rust library only in requested wheel builds."""

import os
import platform
import subprocess
import sys
import sysconfig
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if os.environ.get("PIMF_BUILD_RUST") != "1":
            return

        root = Path(self.root)
        suffix = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
        library = root / "build" / ("_pimf_rust" + suffix)
        library.parent.mkdir(exist_ok=True)
        env = os.environ.copy()
        tag = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        flags = []
        if sys.platform == "darwin":
            # A universal Python can build only one Rust architecture at a time.
            env["MACOSX_DEPLOYMENT_TARGET"] = "11.0"
            machine = platform.machine()
            arch = "aarch64" if machine == "arm64" else machine
            tag = f"macosx_11_0_{machine}"
            flags.append(f"--target={arch}-apple-darwin")
            flags.append(f"-Clink-arg=-Wl,-install_name,@rpath/{library.name}")
        subprocess.run(
            [
                "rustc",
                "--edition=2021",
                "--crate-name=pimf_rust",
                "--crate-type=cdylib",
                "-Copt-level=3",
                "-Cstrip=symbols",
                "-Coverflow-checks=yes",
                *flags,
                "rust/lib.rs",
                "-o",
                library,
            ],
            cwd=root,
            env=env,
            check=True,
        )
        if version == "editable":
            library.replace(root / "src/pimf" / library.name)
            return
        # ctypes uses the C ABI, independent of the Python version.
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{tag}"
        build_data["force_include"][str(library)] = f"pimf/{library.name}"
