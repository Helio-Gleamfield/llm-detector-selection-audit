"""Verify frozen inputs and rerun the offline manuscript evidence."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/replay_full.json")
    output = parser.parse_args().output.resolve()
    for name in (output, output.with_name("numeric_claims.csv")):
        if name.exists():
            parser.error(f"Choose a fresh output directory, since {name.name} already exists.")
    bundle = ROOT / "data/historical"
    for line in (bundle / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines():
        expected, relative = line.split("  ", 1)
        path = ROOT / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Frozen file checksum mismatch: {relative}")
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "src/replay_full.py"),
         "--data-dir", str(bundle), "--output", str(output)],
        check=True,
    )


if __name__ == "__main__":
    main()
