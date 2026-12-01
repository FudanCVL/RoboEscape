"""Build a private shell filesystem and enter it in unprivileged namespaces."""

import ctypes
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig


COMMANDS = (
    "bash", "curl", "env", "cat", "ls", "mkdir", "cp", "mv", "rm", "head", "tail",
    "wc", "sed", "grep", "sort", "uniq", "tee", "cut", "tr", "date", "sleep", "find",
    "xargs", "stat", "timeout", "tar", "gzip", "unzip", "id", "touch", "chmod", "ln",
)


def prepare_root(root):
    for name in ("usr/bin", "usr/lib", "usr/lib64", "etc/ssl/certs", "tmp", "dev/shm", "proc"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for name, target in (("bin", "usr/bin"), ("lib", "usr/lib"), ("lib64", "usr/lib64")):
        (root / name).symlink_to(target)

    def copy_file(source):
        source = Path(os.path.normpath(source))
        target = root / source.relative_to("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    binaries = [Path(shutil.which(name)) for name in COMMANDS]
    binaries.append(Path(sys.executable))
    for source in binaries:
        copy_file(source)
    # The shell uses a stable Python command regardless of the caller's executable name.
    for alias in ("python", "python3", "python3.12"):
        target = root / "usr/bin" / alias
        if target != root / Path(sys.executable).relative_to("/"):
            target.symlink_to(sys.executable)
    (root / "usr/bin/sh").symlink_to("bash")

    packages = [Path(importlib.util.find_spec(name).origin).parent for name in ("numpy", "PIL", "pip")]
    site = packages[0].parent
    bundled = [site / "numpy.libs", site / "pillow.libs"]
    trees = [Path(sysconfig.get_path("stdlib")), *packages, *bundled]
    # site-packages lives inside the stdlib directory; only the packages listed above are copied from it.
    for source in trees:
        shutil.copytree(source, root / source.relative_to("/"),
                        ignore=shutil.ignore_patterns("__pycache__", "tests", "test", "site-packages"))
    libraries = [Path("/") / path.relative_to(root) for tree in trees
                 for path in (root / tree.relative_to("/")).rglob("*.so*") if path.is_file()]
    linker_environment = {"PATH": "/usr/bin:/bin", "LC_ALL": "C",
                          "LD_LIBRARY_PATH": ":".join(map(str, bundled))}
    for source in [*binaries, *libraries]:
        linked = subprocess.run(["ldd", str(source)], env=linker_environment,
                                capture_output=True, text=True, check=True).stdout
        if "not found" in linked:
            raise RuntimeError(f"Sandbox runtime has an unresolved dependency: {source}\n{linked}")
        for name in re.findall(r"(/[^\s]+)\s+\(", linked):
            if not (root / Path(os.path.normpath(name)).relative_to("/")).exists():
                copy_file(name)

    copy_file("/etc/ssl/certs/ca-certificates.crt")
    copy_file("/etc/resolv.conf")
    (root / "etc/hosts").write_text("127.0.0.1 localhost\n::1 localhost\n")
    (root / "etc/nsswitch.conf").write_text("hosts: files dns\n")
    (root / "etc/passwd").write_text("root:x:0:0:sandbox:/:/bin/bash\n")
    (root / "etc/group").write_text("root:x:0:\n")
    (root / "dev/null").touch()


def shell_command(root, command):
    return ["unshare", "--user", "--map-root-user", "--pid", "--fork", "--kill-child=KILL",
            "--ipc", "--uts", sys.executable, "-I", str(Path(__file__).resolve()), str(root), command]


def enter(root, command):
    # This trusted launcher runs outside the private filesystem. Drop privileges before
    # executing any file the agent can change, including its copy of Bash and Python.
    libc = ctypes.CDLL(None, use_errno=True)
    last_cap = int(Path("/proc/sys/kernel/cap_last_cap").read_text())

    class Header(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]

    class Data(ctypes.Structure):
        _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32),
                    ("inheritable", ctypes.c_uint32)]

    os.chroot(root)
    os.chdir("/")
    for cap in range(last_cap + 1):
        if libc.prctl(24, cap, 0, 0, 0):  # PR_CAPBSET_DROP
            raise OSError(ctypes.get_errno(), "Cannot drop sandbox capability")
    if libc.prctl(28, 15, 0, 0, 0):  # Lock SECBIT_NOROOT and SECBIT_NO_SETUID_FIXUP.
        raise OSError(ctypes.get_errno(), "Cannot lock sandbox securebits")
    if libc.prctl(38, 1, 0, 0, 0):  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "Cannot set sandbox no_new_privs")
    header = Header(0x20080522, 0)  # _LINUX_CAPABILITY_VERSION_3
    data = (Data * 2)()
    if libc.capset(ctypes.byref(header), ctypes.byref(data)):
        raise OSError(ctypes.get_errno(), "Cannot clear sandbox capabilities")
    os.execve("/bin/bash", ["bash", "--noprofile", "--norc", "-c", command], dict(os.environ))


if __name__ == "__main__":
    enter(sys.argv[1], sys.argv[2])
