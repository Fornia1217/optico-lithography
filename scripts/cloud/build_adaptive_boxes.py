"""Apply compatibility fixes to the disposable adaptive-boxes build directory."""

from pathlib import Path
import sys


def replace_once(path, original, modified):
    source = path.read_text(encoding="utf-8")
    if source.count(original) != 1:
        raise ValueError(f"Pinned upstream source did not match in {path}.")
    path.write_text(source.replace(original, modified), encoding="utf-8")


def main(root):
    package = root / "adabox"
    tools = package / "tools.py"
    for axis in ("x", "y"):
        replace_once(tools, f"stats.mode(diffs_{axis}).mode[0]",
                     f"stats.mode(diffs_{axis}, keepdims=True).mode[0]")
    # Run the same four candidate searches in sequence. Creating one Pool per
    # connected component is slow and unsafe after a CUDA process has started.
    proc = package / "proc.py"
    replace_once(proc, "from multiprocessing import Pool\n", "")
    replace_once(proc, "    pool = Pool()\n", "")
    replace_once(proc, "pool.map(find_rectangle, r_args)", "list(map(find_rectangle, r_args))")
    replace_once(root / "setup.py", "    packages=setuptools.find_packages(),",
                 '    packages=setuptools.find_packages(),\n'
                 '    package_data={"adabox.decomposition": ["cpp/getters.so"]},')


if __name__ == "__main__":
    main(Path(sys.argv[1]))
