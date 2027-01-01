"""Offline end-to-end Blood acquisition, model fallback and SQLite storage."""
import gzip
from pathlib import Path
import sqlite3
import subprocess
import tempfile

from terminal_test import ROOT, SYNTHETIC_URL, test_environment as environment


def exercise_search(work):
    """Exercise the native index against an independently created v1 database."""
    work.mkdir()
    env = environment(work)
    database = Path(env["TRANSCRIPTS_DB"])

    def run(*args, check=True):
        return subprocess.run([ROOT / "bin/transcripts", *args], cwd=work,
                              env=env, capture_output=True, text=True, encoding="utf-8",
                              timeout=30, check=check)

    assert "No saved transcript database" in run("--search", "moss").stdout
    assert not database.exists()
    words = ["padding"] * 1800
    words[360:362] = ["café", "naïve"]
    words[730:732] = ["日本語", "森林"]
    words[1400:1402] = ["O'Brien", "substrate"]
    # Whitespace and SQL quoting must survive decoding and indexing.
    plain = " ".join(words).replace("café naïve", "café\nnaïve") + "\n"
    compressed = "A second café\nwith basalt and a 'quoted' phrase. 🌲"
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE content(content_id TEXT PRIMARY KEY, content_type TEXT NOT NULL,
              title TEXT, author TEXT, audio_url TEXT, transcript BLOB, summary TEXT,
              created_at DATETIME DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE qa(id INTEGER PRIMARY KEY, content_id TEXT NOT NULL,
              question TEXT NOT NULL, answer TEXT NOT NULL, created_at DATETIME);
            PRAGMA user_version=1;
        """)
        db.executemany("INSERT INTO content(content_id,content_type,title,author,transcript,summary) VALUES(?,?,?,?,?,?)", [
            ("sample00000", "youtube", "O'Brien\n森林", "Zoë", plain, "Original summary"),
            ("sample00001", "youtube", "Compressed", "", gzip.compress(compressed.encode()), "Other summary"),
            ("sample00002", "youtube", "Empty", "", None, "Empty summary"),
        ])

    hit = run("--search", '"café naïve"').stdout
    snapshots = list((work / "db_backups").glob("sessions.*.sqlite"))
    assert len(snapshots) == 1
    with sqlite3.connect(snapshots[0]) as copy:
        assert copy.execute("PRAGMA user_version").fetchone() == (1,)
        assert copy.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    assert "Words 1-400:" in hit and "Words 341-740:" in hit, hit
    assert "[café naïve]" in hit and "Zoë" in hit, hit
    hit = run("--search", '"日本語 森林"').stdout
    assert "Words 681-1080:" in hit and "[日本語 森林]" in hit, hit
    hit = run("--search", '"O\'Brien substrate"').stdout
    assert "Words 1361-1760:" in hit and "substrate" in hit, hit
    assert "[basalt]" in run("--search", "basalt").stdout
    assert "No matching passages" in run("--search", "unfindableword").stdout
    invalid = run("--search", '"unterminated', check=False)
    assert invalid.returncode and "Could not search transcripts" in invalid.stderr
    with sqlite3.connect(database) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (3,)
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        windows = db.execute("SELECT start_word,end_word FROM transcript_search WHERE content_id='sample00000' ORDER BY chunk_index").fetchall()
        assert windows == [(0, 400), (340, 740), (680, 1080), (1020, 1420), (1360, 1760), (1700, 1800)], windows
        assert db.execute("SELECT count(*) FROM transcript_search WHERE content_id='sample00002'").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM transcript_search_indexed").fetchone() == (3,)

    # Exporting an existing transcript must preserve its exact original bytes and database.
    before = database.read_bytes()
    for video_id, expected in (("sample00000", plain), ("sample00001", compressed)):
        destination = work / ("export-" + video_id)
        run("--export-transcript", "https://www.youtube.com/watch?v=" + video_id, "--out-dir", str(destination))
        files = list(destination.glob("transcript-*.txt"))
        assert len(files) == 1 and files[0].read_bytes() == expected.encode()
    assert database.read_bytes() == before

    # Index invalidation must follow edits and deletes by another SQLite client.
    with sqlite3.connect(database) as db:
        db.execute("UPDATE content SET transcript=? WHERE content_id='sample00001'", ("new granite",))
        db.execute("DELETE FROM content WHERE content_id='sample00000'")
    assert "[granite]" in run("--search", "granite").stdout
    assert "No matching passages" in run("--search", "substrate").stdout


    # A bad source must roll back the entire batch, including prior valid rows.
    with sqlite3.connect(database) as db:
        db.executemany("INSERT INTO content(content_id,content_type,transcript) VALUES(?,'youtube',?)",
                       [("sample00003", "quartz'); DROP TABLE qa; --"), ("sample00004", b"\x1f\x8bcorrupt")])
    assert run("--search", "quartz", check=False).returncode != 0
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT count(*) FROM transcript_search WHERE content_id='sample00003'").fetchone() == (0,)
        db.execute("UPDATE content SET transcript=? WHERE content_id='sample00004'", ("fixed",))
    assert "[quartz]" in run("--search", "quartz").stdout
    assert list((work / "db_backups").glob("sessions.*.sqlite")) == snapshots
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT count(*) FROM qa").fetchone() == (0,)


def exercise_failed_migration(work):
    work.mkdir()
    env = environment(work)
    database = Path(env["TRANSCRIPTS_DB"])
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE content(content_id TEXT PRIMARY KEY, summary_model TEXT, transcript TEXT);
            CREATE TABLE qa(id INTEGER PRIMARY KEY);
            INSERT INTO content VALUES('saved','existing','untouched');
            PRAGMA user_version=1;
        """)
    result = subprocess.run([ROOT / "bin/transcripts", "--search", "moss"], cwd=work,
                            env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode and "Could not open or back up" in result.stderr
    with sqlite3.connect(database) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (1,)
        assert db.execute("SELECT * FROM content").fetchall() == [("saved", "existing", "untouched")]
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    assert len(list((work / "db_backups").glob("sessions.*.sqlite"))) == 1


def exercise(work):
    env = environment(work)
    env.update(OPENAI_API_KEY="synthetic", PATH=f"{work}:/usr/bin:/bin",
               YTDLP_BIN=str(work / "yt-dlp"))
    for name, source in {
        "yt-dlp": r"""
case "$*" in
  *--dump-single-json*) printf '%s\n' '{"subtitles":{"en":[{"ext":"vtt"}]}}' ;;
  *--write-sub*)
    while [ "$1" != "-o" ]; do shift; done
    printf 'WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nForest café and moss\n' > "$(dirname "$2")/sample.en.vtt" ;;
  *) exit 1 ;;
esac
""",
        "curl": r"""
case "$*" in
  *oembed*) printf '%s\n' '{"title":"Synthetic forest"}' ;;
  */responses*)
    grep -q 'Authorization: Bearer synthetic' || exit 1
    if [ -f fail ]; then printf '%s\n' '{"status":"incomplete"}'; exit 0; fi
    if [ ! -f retried ]; then
        touch retried
        printf '%s\n' '{"error":{"message":"maximum context length exceeded"}}'
        exit 0
    fi
    printf '%s\n' '{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"## Main Points\n- Synthetic summary\n## Exact Quotes\n- Forest café\n- invented"}]}],"usage":{"input_tokens":25,"output_tokens":8}}' ;;
  *) exit 1 ;;
esac
""",
    }.items():
        tool = work / name
        tool.write_text("#!/bin/sh\nset -eu\n" + source)
        tool.chmod(0o700)

    def run(*args, check=True):
        result = subprocess.run([ROOT / "bin/transcripts", *args], env=env, cwd=work,
                              capture_output=True, text=True, timeout=15, check=False)
        if check and result.returncode:
            raise AssertionError(result.stderr)
        return result

    result = run(SYNTHETIC_URL)
    backups = work / "db_backups"
    assert not backups.exists()
    assert "Synthetic summary" in result.stdout and "invented" not in result.stdout
    with sqlite3.connect(env["TRANSCRIPTS_DB"]) as db:
        row = db.execute("SELECT title,transcript,summary,summary_model,summary_input_tokens FROM content").fetchone()
        assert row[0] == "Synthetic forest" and gzip.decompress(row[1]).decode() == "Forest café and moss"
        assert "Forest café" in row[2] and "invented" not in row[2] and row[3] == "gpt-6-luna"
        assert row[4] == 50, row[4]
        db.execute("INSERT INTO qa(content_id,question,answer) VALUES('sample00000','Q','A')")
    offline = dict(env, OPENAI_API_KEY="")
    found = subprocess.run([ROOT / "bin/transcripts", "--find", "video about forest moss?"],
                           cwd=work, env=offline, check=True, capture_output=True, text=True, timeout=15)
    assert "Synthetic summary" in found.stdout
    assert not backups.exists()
    (work / "fail").touch()
    assert run("--rerun", SYNTHETIC_URL, check=False).returncode != 0
    assert "Synthetic summary" in run(SYNTHETIC_URL).stdout
    assert "[moss]" in run("--search", "moss").stdout
    assert not backups.exists()
    with sqlite3.connect(env["TRANSCRIPTS_DB"]) as db:
        assert db.execute("SELECT answer FROM qa").fetchone() == ("A",)
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    (work / "fail").unlink()
    run("--rerun", SYNTHETIC_URL)
    assert len(list(backups.glob("sessions.*.sqlite"))) == 1
    with sqlite3.connect(env["TRANSCRIPTS_DB"]) as db:
        assert db.execute("SELECT count(*) FROM qa").fetchone() == (0,)
    manual = backups / "sessions.manual.sqlite"
    manual.write_bytes(b"preserve")
    with sqlite3.connect(env["TRANSCRIPTS_DB"]) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        db.execute("PRAGMA wal_autocheckpoint=0")
        db.execute("UPDATE content SET title='Committed in WAL'")
        db.commit()
        assert Path(env["TRANSCRIPTS_DB"] + "-wal").stat().st_size > 0
        initial = set(backups.glob("sessions.*.sqlite"))
        for _ in range(11):
            assert "Committed in WAL" in run(SYNTHETIC_URL).stdout
        assert set(backups.glob("sessions.*.sqlite")) == initial
        run("--rerun", SYNTHETIC_URL)
        wal_snapshot, = set(backups.glob("sessions.*.sqlite")) - initial
        with sqlite3.connect(wal_snapshot) as copy:
            assert copy.execute("SELECT title FROM content").fetchone() == ("Committed in WAL",)
            assert copy.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        for _ in range(10):
            run("--rerun", SYNTHETIC_URL)
        snapshots = sorted(path for path in backups.glob("sessions.*.sqlite") if path != manual)
        assert len(snapshots) == 10 and manual.read_bytes() == b"preserve"
        # A failed backup must prevent deletion while leaving reads available.
        saved_backups = work / "saved-backups"
        backups.rename(saved_backups)
        backups.write_text("blocked")
        assert "Synthetic summary" in run(SYNTHETIC_URL).stdout
        assert run("--delete", SYNTHETIC_URL, check=False).returncode != 0
        assert db.execute("SELECT count(*) FROM content").fetchone() == (1,)
        backups.unlink()
        saved_backups.rename(backups)
        db.execute("PRAGMA user_version=100")
        db.commit()
        assert run("--delete", SYNTHETIC_URL, check=False).returncode != 0
        assert db.execute("SELECT count(*) FROM content").fetchone() == (1,)
        assert db.execute("PRAGMA user_version").fetchone() == (100,)
        db.execute("PRAGMA user_version=3")
        db.commit()
        before_delete = set(backups.glob("sessions.*.sqlite"))
        run("--delete", SYNTHETIC_URL)
        assert db.execute("SELECT count(*) FROM content").fetchone() == (0,)
        delete_snapshot, = set(backups.glob("sessions.*.sqlite")) - before_delete
        with sqlite3.connect(delete_snapshot) as copy:
            assert copy.execute("SELECT count(*) FROM content").fetchone() == (1,)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        exercise(root)
        exercise_search(root / "search")
        exercise_failed_migration(root / "migration")
    print("Blood fallback, interoperability, backups, schema protection, search and exports passed")
