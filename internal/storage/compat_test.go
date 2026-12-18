package storage

import (
	"os/exec"
	"path/filepath"
	"testing"
)

func TestBunCompatibility(t *testing.T) {
	bun, err := exec.LookPath("bun")
	if err != nil {
		t.Skip("Bun unavailable")
	}
	root, err := filepath.Abs("../..")
	if err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(t.TempDir(), "compat.sqlite")
	run := func(script string) {
		t.Helper()
		cmd := exec.Command(bun, "-e", script, p)
		cmd.Dir = root
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("Bun: %v: %s", err, out)
		}
	}
	run(`import {openDatabase,encodeTranscript} from "./src/database.ts";
 import {searchTranscripts} from "./src/transcript-search.ts";
 const h=openDatabase(process.argv[1]); const d=h.db;
 d.run("INSERT INTO content(content_id,content_type,title,transcript,summary) VALUES(?,?,?,?,?)",["bun","youtube","Forest",encodeTranscript("moss grows"),"summary"]);
 d.run("INSERT INTO qa(content_id,question,answer,model,input_tokens) VALUES(?,?,?,?,?)",["bun","why","because","test",12]);
 d.run("INSERT INTO content_embeddings(content_id,embedding_kind,model,source_text,embedding) VALUES(?,?,?,?,?)",["bun","find_summary","test","summary","[1,2]"]);
 if(!searchTranscripts(d,"moss").length) throw Error("missing search");
 d.close();`)
	s, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	v, err := s.Get("bun")
	if err != nil || v == nil || v.Transcript != "moss grows" {
		t.Fatalf("Bun session: %+v %v", v, err)
	}
	qa, err := s.ListQA("bun")
	if err != nil || len(qa) != 1 || qa[0].Metrics.InputTokens != 12 {
		t.Fatalf("Bun QA: %v %v", qa, err)
	}
	_, _, found, err := s.GetContentEmbedding("bun", "find_summary", "test")
	if err != nil || !found {
		t.Fatalf("Bun embedding: %v", err)
	}
	mustSave(t, s, Session{ID: "go", Type: "vimeo", Title: "Ocean", Transcript: "blue waves"})
	if err = s.AddQA(QA{ContentID: "go", Question: "what", Answer: "waves", Metrics: &Metrics{Model: "test", InputTokens: 9}}); err != nil {
		t.Fatal(err)
	}
	if err = s.PutContentEmbedding("go", "find_summary", "test", "Ocean", []float64{1, 2}); err != nil {
		t.Fatal(err)
	}
	if hits, err := s.Search("waves", 10, "", false); err != nil || len(hits) != 1 {
		t.Fatalf("index: %v %v", hits, err)
	}
	if err = s.Close(); err != nil {
		t.Fatal(err)
	}
	run(`import {Database} from "bun:sqlite"; import {decodeTranscript} from "./src/database.ts";
 const d=new Database(process.argv[1],{readonly:true});
 const row=d.query("SELECT transcript FROM content WHERE content_id='go'").get();
 if(decodeTranscript(row.transcript)!=="blue waves") throw Error("Go transcript incompatible");
 if(d.query("SELECT input_tokens FROM qa WHERE content_id='go'").get()?.input_tokens!==9) throw Error("Go QA incompatible");
 if(d.query("SELECT embedding FROM content_embeddings WHERE content_id='go'").get()?.embedding!=="[1,2]") throw Error("Go embedding incompatible");
 if(d.query("SELECT content_id FROM transcript_search WHERE transcript_search MATCH 'waves'").get()?.content_id!=="go") throw Error("Go FTS incompatible");
 if(d.query("PRAGMA integrity_check").get().integrity_check!=="ok") throw Error("integrity");
 d.close();`)
}
