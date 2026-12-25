"""Exercise the selected CLI offline with synthetic Bun data and temp files."""
import json
import os
from pathlib import Path
import pty
import select
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "bin" / os.environ.get("TRANSCRIPT_TEST_BINARY", "transcripts")
SYNTHETIC_URL = "https://www.youtube.com/watch?v=sample00000"


def test_environment(directory):
    # Do not inherit API credentials, media settings, or project .env files.
    return dict(PATH=os.environ["PATH"], HOME=str(directory),
                TRANSCRIPTS_DB=str(directory / "sessions.sqlite"),
                OPENAI_API_KEY="", NO_COLOR="1",
                YTDLP_BIN=str(directory / "no-remote-downloader"),
                HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1")


def run_cli(directory, env, *args, check=True):
    return subprocess.run([str(BINARY), *args], cwd=directory, env=env,
                          capture_output=True, timeout=15, check=check)


def test_offline_commands(directory, env):
    source = directory / "source.txt"
    source.write_text("Synthetic local transcript.\nMoss grows here.\n", encoding="utf-8")
    output = directory / "local-export"
    run_cli(directory, env, SYNTHETIC_URL, "--export-transcript", "--transcript-file",
            str(source), "--out-dir", str(output))
    exported = list(output.glob("transcript-*.txt"))
    assert len(exported) == 1 and exported[0].read_bytes() == source.read_bytes()

    cached = directory / "cached-export"
    run_cli(directory, env, "--export-transcript", SYNTHETIC_URL, "--out-dir", str(cached))
    exported = list(cached.glob("transcript-*.txt"))
    assert len(exported) == 1 and exported[0].read_text(encoding="utf-8") == "Forest and moss"

    # Cached sessions open without a key; new summaries and forced reruns need one.
    result = run_cli(directory, env, SYNTHETIC_URL)
    assert b"Saved summary" in result.stdout
    for args in (("https://www.youtube.com/watch?v=missing0000",),
                 ("--rerun", SYNTHETIC_URL)):
        result = run_cli(directory, env, *args, check=False)
        assert result.returncode != 0 and b"OPENAI_API_KEY" in result.stderr

    audit_dir = directory / "failed-audit"
    result = run_cli(directory, env, SYNTHETIC_URL, "--audit", "moss", "--transcript-file",
                     str(source), "--out-dir", str(audit_dir), check=False)
    assert result.returncode != 0 and b"OPENAI_API_KEY" in result.stderr
    exported = list(audit_dir.glob("transcript-*.txt"))
    assert len(exported) == 1 and exported[0].read_bytes() == source.read_bytes()


def test_terminal(directory):
    db = directory / "sessions.sqlite"
    env = test_environment(directory)
    seed = """
    import {openDatabase,encodeTranscript} from %s;
    const {db} = openDatabase(process.argv[1]);
    db.run("INSERT INTO content(content_id,content_type,title,transcript,summary) VALUES(?,?,?,?,?)",
      ["sample00000","youtube","Synthetic forest",encodeTranscript("Forest and moss"),"## Main Points\\n- Saved summary"]);
    db.run("INSERT INTO qa(content_id,question,answer) VALUES(?,?,?)",["sample00000","What grows?","Moss grows."]);
    db.close();
    """ % json.dumps(str(ROOT / "src/database.ts"))
    subprocess.run(["bun", "-e", seed, str(db)], env=env, cwd=directory, check=True)
    test_offline_commands(directory, env)
    result = run_cli(directory, env, "--search", "moss")
    assert b"[moss]" in result.stdout, result.stdout
    master, slave = pty.openpty()
    proc = subprocess.Popen([str(BINARY)], env=env, cwd=directory,
                            stdin=slave, stdout=slave, stderr=slave)
    os.close(slave)
    pending = b""

    def expect(text, keys=None):
        nonlocal pending
        end = time.monotonic() + 10
        while text not in pending:
            if not select.select([master], [], [], max(0, end - time.monotonic()))[0]:
                raise AssertionError((text, pending[-500:]))
            chunk = os.read(master, 8192)
            if not chunk:
                raise AssertionError((text, pending[-500:]))
            pending += chunk
        pending = pending.split(text, 1)[1]
        if keys:
            os.write(master, keys)

    try:
        expect(b"Start new session", b"moss")
        expect(b"Search by meaning: moss", b"\r")
        expect(b"Saved summary")
        expect(b"> ", b"p\n")
        expect(b"Question number:", b"1\n")
        expect(b"Moss grows.")
        expect(b"> ", b"e\n")
        expect(b"md/json", b"json\n")
        expect(b"Saved:")
        expect(b"> ", b"d\n")
        expect(b"[y/N]", b"n\n")
        expect(b"> ", b"d\n")
        expect(b"[y/N]", b"y\n")
        expect(b"Deleted sample00000")
        assert proc.wait(timeout=5) == 0
        exported = next(directory.glob("*_qa_*.json"))
        assert json.loads(exported.read_text())["qa"][0]["answer"] == "Moss grows."
        # Confirm deletion only for the synthetic session in this temporary DB.
        result = run_cli(directory, env, "--search", "moss")
        assert b"No matching passages" in result.stdout
        result = run_cli(directory, env, "--delete", SYNTHETIC_URL)
        assert b"No entry found" in result.stdout
    finally:
        os.close(master)
        if proc.poll() is None:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_terminal(Path(tmp))
    print("Offline commands, interactive picker, Q&A export and confirmed deletion passed")
