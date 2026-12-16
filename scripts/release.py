# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface-hub>=0.26"]
# ///
"""Cut a combined data + package release.

    uv run scripts/release.py 0.3.0                 # data tag 0.3.0, minor package bump
    uv run scripts/release.py 0.3.0 --bump patch
    uv run scripts/release.py 0.3.0 --dry-run       # show what would happen, change nothing

Steps:
  1. Pin the current `main` commit of the HF dataset, read sha256 of every
     registry file at that commit, and tag that commit on HF as <data_version>.
  2. Rewrite the registry hashes and `version=` in src/disfor/io.py.
  3. Bump the package version (uv version --bump), commit, tag v<version>, push.
     Pushing the tag triggers .github/workflows/publish.yml -> PyPI.

Requires `hf auth login` (write access to JR-DIGITAL/DISFOR) beforehand.
"""

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "JR-DIGITAL/DISFOR"
ROOT = Path(__file__).resolve().parent.parent
IO_PY = ROOT / "src" / "disfor" / "io.py"
TAR_RE = re.compile(r"disfor-(\d+)-(\d+)\.tar\.zst")


def run(*cmd: str, capture: bool = False) -> str:
    print("  $", " ".join(cmd))
    res = subprocess.run(cmd, cwd=ROOT, check=True, text=True, capture_output=capture)
    return res.stdout.strip() if capture else ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def current_registry_keys(src: str) -> list[str]:
    block = re.search(r"registry = \{(.*?)\n\}", src, re.S).group(1)
    return re.findall(r'"([^"]+)":', block)


def remote_hashes(api: HfApi, revision: str, keys: list[str]) -> dict[str, str]:
    """sha256 per file at `revision`. LFS files report it directly; others are downloaded."""
    infos = {
        i.path: i
        for i in api.get_paths_info(
            REPO_ID, keys, revision=revision, repo_type="dataset"
        )
    }
    missing = [k for k in keys if k not in infos]
    if missing:
        sys.exit(f"Files missing on HF at {revision}: {missing}")
    out = {}
    for k in keys:
        lfs = getattr(infos[k], "lfs", None)
        if lfs is not None:
            out[k] = lfs.sha256
        else:
            p = hf_hub_download(REPO_ID, k, revision=revision, repo_type="dataset")
            out[k] = sha256_file(Path(p))
    return out


def render_registry(hashes: dict[str, str]) -> str:
    lines = "".join(f'    "{k}": "{v}",\n' for k, v in hashes.items())
    return "registry = {\n" + lines + "}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_version", help="HF tag for the dataset, e.g. 0.3.0 (no 'v')")
    ap.add_argument("--bump", default="minor", choices=["major", "minor", "patch"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-push", action="store_true", help="commit + tag locally only")
    ap.add_argument("-y", "--yes", action="store_true", help="skip confirmation")
    args = ap.parse_args()
    dv = args.data_version.removeprefix("v")

    # --- preflight -------------------------------------------------------
    dirty = run(
        "git",
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--ignore-submodules=all",
        capture=True,
    )
    if dirty:
        sys.exit(
            f"Tracked files have uncommitted changes, commit or stash first:\n{dirty}"
        )
    if run("git", "branch", "--show-current", capture=True) != "main":
        sys.exit("Not on main.")

    api = HfApi()
    refs = api.list_repo_refs(REPO_ID, repo_type="dataset")
    if dv in {t.name for t in refs.tags}:
        sys.exit(f"HF tag {dv} already exists.")
    main_sha = next(b.target_commit for b in refs.branches if b.name == "main")
    print(f"HF {REPO_ID}@main = {main_sha}")

    # --- hashes ----------------------------------------------------------
    src = IO_PY.read_text(encoding="utf-8")
    remote_files = [
        f for f in api.list_repo_files(REPO_ID, revision=main_sha, repo_type="dataset")
    ]
    tars = sorted(
        (f for f in remote_files if TAR_RE.fullmatch(f)),
        key=lambda f: int(TAR_RE.fullmatch(f)[1]),
    )
    keys = [k for k in current_registry_keys(src) if not TAR_RE.fullmatch(k)] + tars
    hashes = remote_hashes(api, main_sha, keys)

    # Sanity check against the local submodule checkout (skip the multi-GB tars).
    for k, h in hashes.items():
        local = ROOT / "data" / k
        if TAR_RE.fullmatch(k) or not local.exists():
            continue
        # core.autocrlf may have added CRLF on checkout of text files
        local_h = (
            hashlib.sha256(local.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            if k.endswith(".json")
            else sha256_file(local)
        )
        if local_h != h:
            print(f"  WARNING: local data/{k} differs from HF (not uploaded yet?)")

    new_src = re.sub(
        r"registry = \{.*?\n\}",
        lambda _: render_registry(hashes),
        src,
        count=1,
        flags=re.S,
    )
    new_src = re.sub(r'(\n    version=)"[^"]*"', rf'\1"{dv}"', new_src, count=1)

    old_ver = run("uv", "version", "--short", capture=True)
    new_ver = run(
        "uv", "version", "--short", "--bump", args.bump, "--dry-run", capture=True
    )

    changed = [k for k in keys if f'"{k}": "{hashes[k]}"' not in src]
    print(f"\nPlan:\n  HF tag        {dv}  ->  {main_sha[:10]}")
    print(f"  io.py         version={dv}, changed hashes: {changed or 'none'}")
    print(
        f"  package       {old_ver} -> {new_ver}  (git tag v{new_ver}{'' if args.no_push else ', pushed'})"
    )
    if args.dry_run:
        return
    if not args.yes and input("\nProceed? [y/N] ").strip().lower() != "y":
        sys.exit("Aborted.")

    # --- 1. tag HF at the exact commit the hashes came from ---------------
    api.create_tag(
        REPO_ID,
        tag=dv,
        revision=main_sha,
        repo_type="dataset",
        tag_message=f"Data release {dv}",
    )

    # --- 2. io.py ---------------------------------------------------------
    IO_PY.write_text(new_src, encoding="utf-8", newline="\n")

    # --- 3. package version, commit, tag, push -----------------------------
    run("uv", "version", "--bump", args.bump)  # updates pyproject.toml + uv.lock
    to_add = ["src/disfor/io.py", "pyproject.toml", "uv.lock"]
    # Move the data submodule pointer to the tagged commit if it is checked out there.
    sub_head = run("git", "-C", "data", "rev-parse", "HEAD", capture=True)
    if sub_head == main_sha:
        to_add.append("data")
    else:
        print(
            f"  NOTE: data submodule HEAD ({sub_head[:10]}) != tagged commit, pointer not updated"
        )
    run("git", "add", *to_add)
    run("git", "commit", "-m", f"Release v{new_ver} (data {dv})")
    run("git", "tag", "-a", f"v{new_ver}", "-m", f"v{new_ver} (data {dv})")
    if not args.no_push:
        run("git", "push", "origin", "main")
        run("git", "push", "origin", f"v{new_ver}")
    print(f"\nDone: data {dv}, package v{new_ver}.")


if __name__ == "__main__":
    main()
