"""Offline Blood CLI benchmark using temporary synthetic SQLite data."""
import argparse
import gzip
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import statistics
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "bin/transcripts"
URL = "https://www.youtube.com/watch?v=sample00000"


def seed_database(path, env):
    # Initialize the production schema outside the timed portion.
    path.touch(exist_ok=False)
    subprocess.run([BINARY, "--search", "quartzneedle"], cwd=path.parent,
                   env=dict(env, TRANSCRIPTS_DB=str(path)), capture_output=True,
                   check=True, timeout=30)
    with sqlite3.connect(path) as db:
        db.executemany(
            "INSERT INTO content(content_id,content_type,title,transcript,summary) VALUES(?,'youtube',?,?,?)",
            ((f"sample{i:05}", f"Synthetic {i}",
              gzip.compress((("quartzneedle " if i == 0 else "") +
                             " ".join(f"word{(i * 13 + j * 17) % 947}" for j in range(5000))).encode()),
              f"## Main Points\n- Sample conclusion {i}") for i in range(100)))


def benchmark(tmp, rounds):
    seed = tmp / "seed.sqlite"
    work = tmp / "work"
    work.mkdir()
    database = work / "transcripts.sqlite"
    env = dict(PATH=os.environ["PATH"], HOME=str(tmp), TRANSCRIPTS_DB=str(database),
               OPENAI_API_KEY="", NO_COLOR="1", YTDLP_BIN=str(tmp / "disabled"),
               HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1")
    seed_database(seed, env)
    shutil.copyfile(seed, database)
    cases = [
        ("help", ["--help"], "--search"),
        ("first index + FTS", ["--search", "quartzneedle"], "[quartzneedle]"),
        ("indexed FTS", ["--search", "quartzneedle"], "[quartzneedle]"),
        ("saved session", [URL], "Sample conclusion 0"),
        ("offline find", ["--find", "quartzneedle"], "Sample conclusion 0"),
        ("raw export", [URL, "--export-transcript", "--out-dir", str(tmp / "exports")], "Transcript saved:"),
    ]
    print(platform.platform(), platform.machine())
    print("100 sessions × 5,000 words plus one unique marker. Median ms over", rounds, "runs")
    for label, args, marker in cases:
        times = []
        for _ in range(rounds):
            if label == "first index + FTS":
                shutil.copyfile(seed, database)
            start = time.perf_counter()
            result = subprocess.run([BINARY, *args], cwd=work, env=env, stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, timeout=300)
            times.append((time.perf_counter() - start) * 1000)
            if result.returncode or marker not in result.stdout:
                raise RuntimeError(f"{label} failed: {result.stderr[:500]} {result.stdout[:500]}")
            if label == "raw export":
                text = Path(result.stdout.split("Transcript saved: ")[-1].strip()).read_text()
                assert len(text.split()) == 5001 and text.startswith("quartzneedle ")
        print(f"{label:20s} {statistics.median(times):8.2f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    options = parser.parse_args()
    if options.rounds < 1:
        parser.error("--rounds must be positive")
    with tempfile.TemporaryDirectory() as directory:
        benchmark(Path(directory), options.rounds)
