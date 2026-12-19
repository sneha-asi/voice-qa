"""Local prerequisite checks. No keys are printed and no paid call is made."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VOICE = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "DEEPGRAM_API_KEY")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also check the Docker daemon and Compose")
    parser.add_argument("--voice", action="store_true", help="Also check for voice configuration in Compose")
    args = parser.parse_args()
    problems = []

    def check(name, ok):
        print("PASS" if ok else "FAIL", name)
        if not ok:
            problems.append(name)
        return ok

    check("Python 3.10+", sys.version_info >= (3, 10))
    try:
        import sqlite3
        db = sqlite3.connect(":memory:")
        db.execute("SELECT 1")
        db.close()
        check("Python SQLite support", True)
    except (ImportError, RuntimeError):
        check("Python SQLite support", False)
    check("Project files", all((ROOT / path).is_file() for path in (
        "start.py", "demo/index.html", "backend/src/api/costing.py", "frontend/package-lock.json",
        "compose.yaml", ".env.example", "docs/BRD.md", "docs/PRD.md", "docs/LLD.md",
    )))
    if args.full or args.voice:
        if not check("Docker command", bool(shutil.which("docker"))):
            return 1
        try:
            def docker(*command):
                return subprocess.run(["docker", *command], cwd=ROOT, capture_output=True, timeout=20)

            check("Docker engine available", docker("info").returncode == 0)
            result = docker("compose", "config", "--format", "json")
            if not check("Compose configuration", result.returncode == 0):
                return 1
            env = json.loads(result.stdout)["services"]["qa"]["environment"]
            if env.get("APP_ENV") != "development" or env.get("QA_API_KEY") or env.get("QA_WORKSPACE_PASSWORD"):
                for name in ("QA_API_KEY", "QA_WORKSPACE_PASSWORD"):
                    check(name + " configured", bool((env.get(name) or "").strip()))
                check("Separate workspace and CLI secrets", env.get("QA_API_KEY") != env.get("QA_WORKSPACE_PASSWORD"))
            if args.voice:
                for name in VOICE:
                    check(name + " configured", bool((env.get(name) or "").strip()))
                print("Presence only. Connection, quota and worker registration require a live check.")
        except (OSError, subprocess.SubprocessError, KeyError, TypeError, ValueError):
            check("Read Docker Compose configuration", False)
    print("Resolve the checks above before starting." if problems else "Requested prerequisites are available.")
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main())
