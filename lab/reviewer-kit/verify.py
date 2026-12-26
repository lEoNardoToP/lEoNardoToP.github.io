#!/usr/bin/env python3
"""Build and run the reviewer extracts in a fresh temporary directory.
Only trusted, bundled Python fixtures are executed; this is not a sandbox.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PROJECTS = ("tensorforge", "infermesh", "nanoexchange", "agentforge")


def run(argv, cwd, *, env=None, timeout=120):
    print("$ " + shlex.join(str(x) for x in argv), flush=True)
    return subprocess.run(argv, cwd=cwd, env=env, timeout=timeout, check=True)


def verify_manifest():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for item in manifest["files"]:
        path = ROOT / item["path"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != item["sha256"]:
            raise RuntimeError(f"Digest mismatch: {item['path']}")
    print(f"Verified {len(manifest['files'])} file digests", flush=True)


def cpp(project, root, work):
    src = root / project
    cxx = shlex.split(os.environ.get("CXX", "c++"))
    if not cxx or not shutil.which(cxx[0]):
        raise RuntimeError("C++20 compiler required; set CXX if needed")
    flags = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-pthread", "-I", str(src / "include")]
    objects = []
    for path in sorted((src / "src").glob("*.cpp")):
        obj = work / (path.stem + ".o")
        run([*cxx, *flags, "-c", str(path), "-o", str(obj)], work)
        objects.append(str(obj))
    targets = sorted((src / "tests").glob("*.cpp")) + sorted((src / "examples").glob("*.cpp"))
    for path in targets:
        exe = work / path.stem
        run([*cxx, *flags, str(path), *objects, "-o", str(exe)], work)
        run([str(exe)], work, timeout=60)


def infermesh(root, work):
    src = root / "infermesh"
    env = {**os.environ, "PYTHONPATH": str(src / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    run([sys.executable, "-m", "unittest", "discover", "-s", str(src / "tests"), "-v"], work, env=env)
    run([sys.executable, "-m", "infermesh.demo"], work, env=env)


def agentforge(root, work):
    task = root / "agentforge/tasks/interval_union"
    contract = json.loads((task / "task.json").read_text())
    for name in ("oracle", "baseline"):
        dest = work / name
        dest.mkdir()
        shutil.copyfile(task / name / "candidate.py", dest / "candidate.py")
        result = subprocess.run([sys.executable, "-I", str(task / "verify.py")],
                                cwd=dest, capture_output=True, text=True,
                                timeout=contract["timeout_seconds"])
        print(result.stderr, end="")
        print(result.stdout, end="")
        lines = [line for line in result.stdout.splitlines() if line.startswith("AGENTFORGE_RESULT=")]
        if len(lines) != 1:
            raise RuntimeError(f"{name}: missing or duplicate result footer")
        grade = json.loads(lines[0].split("=", 1)[1])
        if grade["total"] != 7:
            raise RuntimeError(f"{name}: unexpected verifier test count")
        if name == "oracle":
            if not (result.returncode == 0 and grade["passed"] == 7 and grade["failures"] == []):
                raise RuntimeError("oracle did not pass all checks")
        else:
            if not (result.returncode == 1 and 0 <= grade["passed"] < 7 and grade["failures"]):
                raise RuntimeError("baseline was not rejected as expected")
        print(f"{name}: expected result verified ({grade['passed']}/7)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", nargs="?", choices=(*PROJECTS, "all"), default="all")
    args = parser.parse_args()
    verify_manifest()
    selected = PROJECTS if args.project == "all" else (args.project,)
    with tempfile.TemporaryDirectory(prefix="lab-review-") as tmp:
        base = Path(tmp)
        for project in selected:
            print(f"\n=== {project} ===", flush=True)
            work = base / project
            work.mkdir()
            if project in ("tensorforge", "nanoexchange"):
                cpp(project, ROOT, work)
            elif project == "infermesh":
                infermesh(ROOT, work)
            else:
                agentforge(ROOT, work)
            print(f"PASS {project}", flush=True)
    print(f"PASS: {len(selected)}/{len(selected)} reviewer extracts", flush=True)


if __name__ == "__main__":
    main()
