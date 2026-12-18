package media

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// Config contains the local tool paths and settings used for media extraction.
// Constructing a Config never executes a subprocess.
type Config struct {
	YTDLP               string
	FFmpeg              string
	WhisperCLI          string
	WhisperModel        string
	Language            string
	CacheDir            string
	CookiesFromBrowser  string
	CookiesFile         string
	ConcurrentFragments int
}

func envOr(name, fallback string) string {
	if value := strings.TrimSpace(os.Getenv(name)); value != "" {
		return value
	}
	return fallback
}

var leadingInteger = regexp.MustCompile(`^[+-]?[0-9]+`)

// GetConcurrentFragments applies the same default and upper bound as the CLI.
func GetConcurrentFragments(raw string) int {
	n, err := strconv.Atoi(leadingInteger.FindString(strings.TrimSpace(raw)))
	if err != nil || n < 1 {
		return 8
	}
	if n > 16 {
		return 16
	}
	return n
}

func ConfigFromEnv() Config {
	home, _ := os.UserHomeDir()
	return Config{
		YTDLP:               envOr("YTDLP_BIN", "yt-dlp"),
		FFmpeg:              envOr("FFMPEG_BIN", "ffmpeg"),
		WhisperCLI:          envOr("WHISPER_CLI_BIN", "./whisper.cpp/build/bin/whisper-cli"),
		WhisperModel:        envOr("WHISPER_MODEL_PATH", "./whisper.cpp/models/ggml-large-v3-turbo.bin"),
		Language:            envOr("TRANSCRIPT_LANGUAGE", "en"),
		CacheDir:            envOr("TRANSCRIPTION_CACHE_DIR", filepath.Join(home, ".cache", "youtube-transcript-summarizer", "transcriptions")),
		CookiesFromBrowser:  strings.TrimSpace(os.Getenv("YTDLP_COOKIES_FROM_BROWSER")),
		CookiesFile:         strings.TrimSpace(os.Getenv("YTDLP_COOKIES_FILE")),
		ConcurrentFragments: GetConcurrentFragments(os.Getenv("YTDLP_CONCURRENT_FRAGMENTS")),
	}
}

func (c Config) authArgs() ([]string, error) {
	browser, file := strings.TrimSpace(c.CookiesFromBrowser), strings.TrimSpace(c.CookiesFile)
	if browser != "" && file != "" {
		return nil, &configError{"Set only one of YTDLP_COOKIES_FROM_BROWSER or YTDLP_COOKIES_FILE."}
	}
	if browser != "" {
		return []string{"--cookies-from-browser", browser}, nil
	}
	if file != "" {
		return []string{"--cookies", file}, nil
	}
	return nil, nil
}

type configError struct{ message string }

func (e *configError) Error() string { return e.message }

// resolveTool supports explicit paths, PATH, and the macOS fallback locations
// used by the existing CLI. It does not run the tool.
func resolveTool(name string) string {
	if name == "" || strings.ContainsAny(name, `/\`) {
		return name
	}
	if path, err := exec.LookPath(name); err == nil {
		return path
	}
	home, _ := os.UserHomeDir()
	for _, dir := range []string{filepath.Join(home, ".darkbloom", "bin"), "/opt/homebrew/bin", "/usr/local/bin"} {
		path := filepath.Join(dir, name)
		if info, err := os.Stat(path); err == nil && info.Mode().IsRegular() && info.Mode().Perm()&0111 != 0 {
			return path
		}
	}
	return name
}

// Check is one local dependency check for the doctor command.
type Check struct {
	Label  string
	OK     bool
	Detail string
}

func executableCheck(ctx context.Context, label, binary string, args ...string) Check {
	binary = resolveTool(binary)
	check := Check{Label: label, Detail: binary}
	if binary == "" {
		return check
	}
	if strings.ContainsAny(binary, `/\`) {
		info, err := os.Stat(binary)
		if err != nil || !info.Mode().IsRegular() || info.Mode().Perm()&0111 == 0 {
			return check
		}
	} else {
		return check
	}
	if len(args) == 0 {
		check.OK = true
		return check
	}
	timed, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	check.OK = exec.CommandContext(timed, binary, args...).Run() == nil
	return check
}

// Doctor checks local media tools and the model without contacting any service.
func (c Config) Doctor(ctx context.Context) []Check {
	info, err := os.Stat(c.WhisperModel)
	return []Check{
		executableCheck(ctx, "yt-dlp", c.YTDLP, "--version"),
		executableCheck(ctx, "ffmpeg", c.FFmpeg, "-version"),
		executableCheck(ctx, "Whisper CLI", c.WhisperCLI),
		{Label: "Whisper model", OK: err == nil && info.Mode().IsRegular(), Detail: c.WhisperModel},
	}
}
