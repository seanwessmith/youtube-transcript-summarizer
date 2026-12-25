"""Offline CLI comparison. All inputs, build artifacts and databases are temporary."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
URL = "https://www.youtube.com/watch?v=sample00000"


def run(command, cwd, env):
    start = time.perf_counter()
    result = subprocess.run(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=300)
    elapsed = (time.perf_counter() - start) * 1000
    if result.returncode:
        raise RuntimeError(f"{command} failed: {result.stderr[:500]}")
    return elapsed, result.stdout


def benchmark(tmp, rounds, cold):
    env = {**os.environ, "OPENAI_API_KEY": "", "NO_COLOR": "1"}
    print(platform.platform(), platform.machine(), "Bun", run(["bun", "--version"], tmp, env)[1].strip(),
          run(["go", "version"], tmp, env)[1].strip(), flush=True)
    binary = tmp / "transcripts"
    build = ["go", "build", "-ldflags=-s -w", "-o", str(binary), "./cmd/transcripts"]
    if cold:
        print("Go empty compiler cache (ms)", round(run(build, ROOT, dict(env, GOCACHE=str(tmp / "cache")))[0], 1), flush=True)
    run(build, ROOT, env)
    print("Go binary bytes", binary.stat().st_size)
    builds = {"Go cached build": build, "Bun bundle": ["bun", "build", "src/youtube.ts",
              "--target=bun", "--outfile=" + str(tmp / "bundle.js")],
              "Bun typecheck": ["bun", "run", "typecheck"]}
    for name, command in builds.items():
        print(name, "median ms", round(statistics.median(run(command, ROOT, env)[0] for _ in range(rounds)), 1))
    # Change help text through an overlay so the CLI package must recompile and
    # relink without touching the checkout or invalidating the dependency cache.
    original = ROOT / "internal/cli/cli.go"
    overlay = tmp / "overlay.json"
    patched = tmp / "cli.go"
    overlay.write_text(json.dumps({"Replace": {str(original): str(patched)}}))
    timings = []
    for i in range(rounds):
        patched.write_text(original.read_text().replace("Usage: transcripts", f"Usage {time.time_ns()}: transcripts"))
        timings.append(run(build[:2] + ["-overlay=" + str(overlay)] + build[2:], ROOT, env)[0])
    print("Go edited CLI median ms", round(statistics.median(timings), 1), flush=True)
    run(build, ROOT, env)

    compare(tmp, rounds, env, {"Bun": ["bun", "run", str(ROOT / "src/youtube.ts")], "Go": [str(binary)]})


def compare(tmp, rounds, env, commands):
    seed = tmp / "seed.sqlite"
    source = """
    import {openDatabase,encodeTranscript} from %s;
    const {db}=openDatabase(process.argv[2]);
    const insert=db.query("INSERT INTO content(content_id,content_type,title,transcript,summary) VALUES(?,'youtube',?,?,?)");
    db.transaction(()=>{
      for(let i=0;i<100;i++){
        const text=(i===0?"quartzneedle ":"")+Array.from({length:5000},(_,j)=>"word"+((i*13+j*17)%%947)).join(" ");
        insert.run("sample"+String(i).padStart(5,"0"),"Synthetic "+i,encodeTranscript(text),"## Main Points\\n- Sample conclusion "+i);
      }
    })();
    db.close();
    """ % json.dumps(str(ROOT / "src/database.ts"))
    fixture = tmp / "seed.ts"
    fixture.write_text(source)
    run(["bun", str(fixture), str(seed)], tmp, env)
    paths = {}
    for key in commands:
        work = tmp / key
        work.mkdir()
        paths[key] = work / "transcripts.sqlite"
        shutil.copyfile(seed, paths[key])
    cases = [
        ("help", ["--help"], "--search"),
        ("first index + FTS", ["--search", "quartzneedle"], "[quartzneedle]"),
        ("indexed FTS", ["--search", "quartzneedle"], "[quartzneedle]"),
        ("saved session", [URL], "Sample conclusion 0"),
        ("offline find", ["--find", "quartzneedle"], "Sample conclusion 0"),
        ("raw export", [URL, "--export-transcript", "--out-dir", str(tmp / "exports")], "Transcript saved:"),
    ]
    print("100 sessions × 5,000 words plus one unique marker. Median ms over", rounds, "runs")
    for label, args, marker in cases:
        times = {k: [] for k in commands}
        for i in range(rounds):
            order = list(commands)
            shift = i % len(order)
            for key in order[shift:] + order[:shift]:
                db = paths[key]
                if label.startswith("first"):
                    shutil.copyfile(seed, db)
                ms, stdout = run(commands[key] + args, db.parent, dict(env, TRANSCRIPTS_DB=str(db)))
                if marker not in stdout:
                    raise RuntimeError(f"{key} {label} missing {marker!r}")
                if label == "raw export":
                    text = Path(stdout.split("Transcript saved: ")[-1].strip()).read_text()
                    assert len(text.split()) == 5001 and text.startswith("quartzneedle ")
                times[key].append(ms)
        if len(commands) > 2:
            print(f"{label:20s}", " ".join(f"{k} {statistics.median(times[k]):8.2f}" for k in commands), flush=True)
            continue
        first, second = commands
        a, b = (statistics.median(times[k]) for k in commands)
        print(f"{label:20s} {first} {a:8.2f} {second} {b:8.2f} ratio {a/b:5.2f}x", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--cold", action="store_true", help="also build with an empty Go compiler cache")
    parser.add_argument("--blood", action="store_true", help="compare existing Go and Blood binaries")
    parser.add_argument("--baseline", type=Path, help="previous compiled Blood binary for --blood")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        if options.blood:
            env = dict(PATH=os.environ["PATH"], HOME=directory, OPENAI_API_KEY="", NO_COLOR="1",
                       YTDLP_BIN=str(Path(directory) / "disabled"), HTTPS_PROXY="http://127.0.0.1:1")
            commands = {"Go": [str(ROOT / "bin/transcripts")], "Blood": [str(ROOT / "bin/transcripts-blood")]}
            if options.baseline:
                commands["Previous"] = [str(options.baseline.resolve())]
            compare(Path(directory), options.rounds, env, commands)
        else:
            benchmark(Path(directory), options.rounds, options.cold)
