package media

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestConcurrentFragments(t *testing.T) {
	for raw, want := range map[string]int{"": 8, "0": 8, "-2": 8, "12": 12, "100": 16, "12abc": 12} {
		if got := GetConcurrentFragments(raw); got != want {
			t.Errorf("%q: %d", raw, got)
		}
	}
}

func TestTranscribeWithSyntheticTools(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("MEDIA_TEST_DIR", dir)
	ytdlp := writeScript(t, dir, "yt-dlp", `
case " $* " in
  *" --version "*) echo test; exit 0 ;;
esac
while [ "$1" != "-o" ]; do shift; done
shift
out=$(printf '%s' "$1" | sed 's/%(ext)s/m4a/')
printf audio > "$out"
echo download >> "$MEDIA_TEST_DIR/calls"
`)
	ffmpeg := writeScript(t, dir, "ffmpeg", `
case " $* " in
  *" -version "*) echo test; exit 0 ;;
  *" -f segment "*)
    for arg do out="$arg"; done
    first=$(printf '%s' "$out" | sed 's/%03d/000/')
    second=$(printf '%s' "$out" | sed 's/%03d/001/')
    printf first > "$first"
    printf second > "$second"
    ;;
  *)
    while [ "$1" != "-i" ]; do shift; done
    shift
    input="$1"
    for arg do out="$arg"; done
    cp "$input" "$out"
    ;;
esac
`)
	whisper := writeScript(t, dir, "whisper", `
while [ "$1" != "--output-file" ]; do shift; done
shift
output="$1"
while [ "$1" != "--file" ]; do shift; done
shift
text=$(cat "$1")
echo "$text" >> "$MEDIA_TEST_DIR/calls"
if [ "$text" = "second" ] && [ ! -e "$MEDIA_TEST_DIR/fail-once" ]; then
  touch "$MEDIA_TEST_DIR/fail-once"
  echo "temporary failure" >&2
  exit 1
fi
printf '%s\n' "$text" > "$output.txt"
`)
	model := filepath.Join(dir, "model.bin")
	if err := os.WriteFile(model, []byte("synthetic model"), 0600); err != nil {
		t.Fatal(err)
	}
	c := Config{YTDLP: ytdlp, FFmpeg: ffmpeg, WhisperCLI: whisper, WhisperModel: model, Language: "en", CacheDir: filepath.Join(dir, "cache")}
	checks := c.Doctor(context.Background())
	for _, check := range checks {
		if !check.OK {
			t.Errorf("doctor: %+v", check)
		}
	}
	if _, err := c.Transcribe(context.Background(), "https://example.invalid/synthetic", nil); err == nil || !strings.Contains(err.Error(), "Whisper transcription failed for chunk 2") {
		t.Fatal(err)
	}
	result, err := c.Transcribe(context.Background(), "https://example.invalid/synthetic", nil)
	if err != nil || result.Text != "first\n\nsecond" {
		t.Fatal(result, err)
	}
	calls, err := os.ReadFile(filepath.Join(dir, "calls"))
	if err != nil || !reflect.DeepEqual(strings.Fields(string(calls)), []string{"download", "first", "second", "second"}) {
		t.Fatal(string(calls), err)
	}
	if _, err = c.Transcribe(context.Background(), "https://example.invalid/synthetic", nil); err != nil {
		t.Fatal(err)
	}
	if err = result.Acknowledge(); err != nil {
		t.Fatal(err)
	}
}

func TestCanceledMediaOperations(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	c := Config{YTDLP: "missing-tool", Language: "en"}
	if _, err := c.FetchCaptions(ctx, "https://example.invalid", "id"); err != context.Canceled {
		t.Fatalf("captions: %v", err)
	}
	if _, err := c.Transcribe(ctx, "https://example.invalid", nil); err != context.Canceled {
		t.Fatalf("transcription: %v", err)
	}
}
