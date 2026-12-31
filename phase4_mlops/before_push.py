"""Get the BDA CW folder ready for GitHub, then check it. Nothing is uploaded.

Run from the BDA CW folder: python phase4_mlops/before_push.py
It adds .gitignore lines, looks for keys in every file Git would upload, then runs the same
lint and tests as .github/workflows/evaluate.yml. A key's value is never printed.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values

IGNORE = [".env", ".env.*", ".venv/", "__pycache__/", ".pytest_cache/", ".ruff_cache/", ".DS_Store",
          "local.settings.json", "alert_function.zip", ".python_packages/", "data/automl/",
          "*.mov", "*.mp4"]
# Files downloaded into phase4_mlops that belong somewhere else.
MOVES = {"test_phase4.py": "phase4_mlops/tests", "evaluate.yml": ".github/workflows", "ruff.toml": "."}
MAX_MB = 50

KEY_PATTERNS = {
    "Storage or Cosmos DB key": r"[A-Za-z0-9+/]{86}==",
    "Event Hub key": r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{43}=(?!=)",
    "Foundry key": r"(?<![A-Za-z0-9])[A-Za-z0-9]{84}(?![A-Za-z0-9])",
    "GitHub token": r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{30,}",
    "Databricks token": r"\bdapi[0-9a-f]{32}\b",
}


def place_files():
    for name, folder in MOVES.items():
        source = Path("phase4_mlops") / name
        if source.exists():
            Path(folder).mkdir(parents=True, exist_ok=True)
            shutil.move(source, Path(folder) / name)
            print(f"moved {name} to {folder}")


def update_gitignore():
    path = Path(".gitignore")
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    lines += [line for line in IGNORE if line not in lines]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def files_to_upload():
    """List tracked and new files, leaving out everything in .gitignore."""
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                         capture_output=True, text=True, check=True).stdout
    return [Path(name) for name in out.split("\0") if name and Path(name).is_file()]


def saved_secrets():
    """The real key values in .env, so an exact copy is found whatever its format."""
    found = {}
    for name, value in dotenv_values(".env").items():
        if value and re.search("KEY|CONN|SECRET|TOKEN|PASS|SAS", name.upper()) and len(value) >= 16:
            found[f"{name} from .env"] = value
            inner = re.search(r"(?:Shared)?(?:Access|Account)Key=([^;]+)", value)
            if inner:
                found[f"key inside {name} from .env"] = inner.group(1)
    return found


def find_keys(files, secrets):
    """Return 'file, line, kind' for each possible key, without the key itself."""
    problems = []
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").split("\n"), 1):
            kinds = [k for k, pattern in KEY_PATTERNS.items() if re.search(pattern, line)]
            kinds += [k for k, value in secrets.items() if value in line]
            problems += [f"{path}, line {number}: {kind}" for kind in kinds]
    return problems


def main():
    if not Path("phase4_mlops").is_dir():
        sys.exit("Run this from the BDA CW folder.")
    place_files()
    update_gitignore()
    if not Path(".git").exists():
        subprocess.run(["git", "init", "-q", "-b", "main"], check=True)

    files = files_to_upload()
    print(f"\n{len(files)} files would be uploaded:")
    for path in files:
        print(f"  {path}")
    images = {".png", ".jpg", ".jpeg", ".pdf", ".docx"}
    problems = find_keys([f for f in files if f.suffix.lower() not in images], saved_secrets())
    problems += [f"{f}: bigger than {MAX_MB} MB" for f in files if f.stat().st_size > MAX_MB * 1e6]
    unread = [str(f) for f in files if f.suffix.lower() in images | {".zip"}]
    if unread:
        print(f"\nThis check can't see keys inside these, so look at them yourself: {unread}")
    print("\n1. Key and size check:", "PASSED" if not problems else "FAILED")
    for problem in problems:
        print(f"   {problem}")

    if problems:
        sys.exit("\nDO NOT PUSH YET. Fix the lines above first, then run this again.")

    results = [True]
    for title, command in (("2. Lint (ruff)", ["ruff", "check", "."]),
                           ("3. Unit tests", ["pytest", "phase4_mlops/tests", "-q"])):
        done = subprocess.run([sys.executable, "-m", *command], capture_output=True, text=True)
        results.append(done.returncode == 0)
        print(f"{title}:", "PASSED" if results[-1] else f"FAILED\n{done.stdout}{done.stderr}")
    print("\nREADY TO PUSH" if all(results) else "\nDO NOT PUSH YET")


if __name__ == "__main__":
    main()
