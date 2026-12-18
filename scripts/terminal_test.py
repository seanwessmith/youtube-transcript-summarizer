"""Exercise the actual Go picker and session menu with synthetic Bun data."""
import json
import os
from pathlib import Path
import pty
import select
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def test_terminal(directory):
    db = directory / "sessions.sqlite"
    env = dict(os.environ, HOME=str(directory), TRANSCRIPTS_DB=str(db),
               OPENAI_API_KEY="", NO_COLOR="1")
    seed = """
    import {openDatabase,encodeTranscript} from %s;
    const {db} = openDatabase(process.argv[1]);
    db.run("INSERT INTO content(content_id,content_type,title,transcript,summary) VALUES(?,?,?,?,?)",
      ["sample00000","youtube","Synthetic forest",encodeTranscript("Forest and moss"),"## Main Points\\n- Saved summary"]);
    db.run("INSERT INTO qa(content_id,question,answer) VALUES(?,?,?)",["sample00000","What grows?","Moss grows."]);
    db.close();
    """ % json.dumps(str(ROOT / "src/database.ts"))
    subprocess.run(["bun", "-e", seed, str(db)], env=env, cwd=directory, check=True)
    master, slave = pty.openpty()
    proc = subprocess.Popen([str(ROOT / "bin/transcripts")], env=env, cwd=directory,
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
        expect(b"> ", b"x\n")
        assert proc.wait(timeout=5) == 0
        exported = next(directory.glob("*_qa_*.json"))
        assert json.loads(exported.read_text())["qa"][0]["answer"] == "Moss grows."
        result = subprocess.run([str(ROOT / "bin/transcripts"), "--search", "moss"], cwd=directory,
                       env=env, capture_output=True, check=True)
        assert b"[moss]" in result.stdout
    finally:
        os.close(master)
        if proc.poll() is None:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_terminal(Path(tmp))
    print("Interactive picker, Q&A history, export, deletion cancellation and exit passed")
