package media

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
)

// CaptionTrack identifies one available provided or automatically generated track.
type CaptionTrack struct {
	Language  string
	Automatic bool
}

type captionMetadata struct {
	Subtitles         map[string]json.RawMessage `json:"subtitles"`
	AutomaticCaptions map[string]json.RawMessage `json:"automatic_captions"`
}

// SelectCaptionTracks prefers provided subtitles, then automatic captions.
// A regional language selection is exact. A base language also selects its regions.
func SelectCaptionTracks(subtitles, automatic map[string]json.RawMessage, language string) []CaptionTrack {
	var tracks []CaptionTrack
	for i, available := range []map[string]json.RawMessage{subtitles, automatic} {
		var keys []string
		for key, raw := range available {
			if key != language && (strings.Contains(language, "-") || !strings.HasPrefix(key, language+"-")) {
				continue
			}
			var values []json.RawMessage
			if json.Unmarshal(raw, &values) == nil && len(values) > 0 {
				keys = append(keys, key)
			}
		}
		sort.Slice(keys, func(i, j int) bool {
			if keys[i] == language {
				return true
			}
			if keys[j] == language {
				return false
			}
			return keys[i] < keys[j]
		})
		for _, key := range keys {
			tracks = append(tracks, CaptionTrack{key, i == 1})
		}
	}
	return tracks
}

var (
	vttTag       = regexp.MustCompile(`<[^>]+>`)
	rollingCue   = regexp.MustCompile(`<[0-9]{2}:[0-9]{2}(?::[0-9]{2})?\.[0-9]{3}>`)
	cueSeparator = regexp.MustCompile(`\n{2,}`)
)

// ExtractVTTText strips VTT metadata and merges overlapping rolling captions.
func ExtractVTTText(raw string) string {
	raw = strings.ReplaceAll(raw, "\r", "")
	rolling := rollingCue.MatchString(raw)
	var words []string
	for _, block := range cueSeparator.Split(raw, -1) {
		lines := strings.Split(block, "\n")
		for i, line := range lines {
			if !strings.Contains(line, "-->") {
				continue
			}
			text := vttTag.ReplaceAllString(strings.Join(lines[i+1:], " "), " ")
			cue := strings.Fields(text)
			overlap := 0
			if rolling {
				max := len(cue)
				if len(words) < max {
					max = len(words)
				}
				for n := max; n > 0; n-- {
					match := true
					for j := 0; j < n; j++ {
						if words[len(words)-n+j] != cue[j] {
							match = false
							break
						}
					}
					if match {
						overlap = n
						break
					}
				}
			}
			words = append(words, cue[overlap:]...)
			break
		}
	}
	return strings.Join(words, " ")
}

var (
	subtitleFailure = regexp.MustCompile(`(?i)unable to download video subtitles`)
	http429         = regexp.MustCompile(`(?i)HTTP Error 429\b`)
	botChallenge    = regexp.MustCompile(`(?i)sign in to confirm you[’']re not a bot`)
	noCaption       = regexp.MustCompile(`(?i)there are no subtitles|has no subtitles|requested subtitles.*not available|requested languages?.*not available|no automatic captions|subtitles are not available|video doesn't have subtitles`)
)

// IsCaptionRateLimit distinguishes subtitle rate limiting from webpage challenges.
func IsCaptionRateLimit(detail string) bool {
	for _, line := range strings.Split(detail, "\n") {
		if subtitleFailure.MatchString(line) && http429.MatchString(line) {
			return true
		}
	}
	return false
}

func describeYTDLPFailure(detail string) string {
	if botChallenge.MatchString(detail) {
		return "YouTube requires browser verification. Open the video in your browser and complete its sign-in or verification prompt, then retry with YTDLP_COOKIES_FROM_BROWSER set to that browser (for example: chrome). Alternatively, set YTDLP_COOKIES_FILE to a Netscape-format cookie file. If already configured, refresh that browser session or cookie file and retry."
	}
	return detail
}

type toolError struct {
	err    error
	output string
}

func (e *toolError) Error() string {
	if e.output != "" {
		return e.output
	}
	return e.err.Error()
}
func (e *toolError) Unwrap() error { return e.err }

func runTool(ctx context.Context, binary string, args ...string) ([]byte, error) {
	cmd := exec.CommandContext(ctx, resolveTool(binary), args...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		output := strings.TrimSpace(stderr.String() + "\n" + stdout.String())
		return nil, &toolError{err, output}
	}
	return stdout.Bytes(), nil
}

func failureText(err error) string {
	if err == nil {
		return ""
	}
	return strings.TrimSpace(err.Error())
}

func firstLine(text string) string {
	for _, line := range strings.Split(text, "\n") {
		if s := strings.Join(strings.Fields(line), " "); s != "" {
			return s
		}
	}
	return "unknown process failure"
}

func matchingFiles(dir string, accept func(string) bool) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var files []string
	for _, entry := range entries {
		if !entry.IsDir() && accept(entry.Name()) {
			files = append(files, filepath.Join(dir, entry.Name()))
		}
	}
	sort.Strings(files)
	return files, nil
}

// FetchCaptions returns an empty string when no usable captions are available.
// Network, authentication and other fatal failures are returned to the caller.
func (c Config) FetchCaptions(ctx context.Context, videoURL, sourceID string) (string, error) {
	auth, err := c.authArgs()
	if err != nil {
		return "", err
	}
	tmp, err := os.MkdirTemp("", "yt-captions-")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(tmp)
	args := append(append([]string{}, auth...), "--no-warnings", "--skip-download", "--dump-single-json", "--", videoURL)
	raw, err := runTool(ctx, c.YTDLP, args...)
	if err == nil {
		var metadata captionMetadata
		if err = json.Unmarshal(raw, &metadata); err != nil {
			return "", fmt.Errorf("invalid yt-dlp metadata: %w", err)
		}
		for _, track := range SelectCaptionTracks(metadata.Subtitles, metadata.AutomaticCaptions, c.Language) {
			files, listErr := matchingFiles(tmp, func(string) bool { return true })
			if listErr != nil {
				return "", listErr
			}
			for _, file := range files {
				if removeErr := os.Remove(file); removeErr != nil {
					return "", removeErr
				}
			}
			flags := []string{"--write-sub", "--no-write-auto-sub"}
			if track.Automatic {
				flags = []string{"--write-auto-sub", "--no-write-sub"}
			}
			args = append(append([]string{}, auth...), "--no-warnings", "--skip-download")
			args = append(args, flags...)
			args = append(args, "--sub-lang", regexp.QuoteMeta(track.Language), "--sub-format", "vtt", "-o", filepath.Join(tmp, "%(id)s.%(ext)s"), "--", videoURL)
			_, err = runTool(ctx, c.YTDLP, args...)
			if err != nil {
				detail := failureText(err)
				if IsCaptionRateLimit(detail) || noCaption.MatchString(detail) {
					err = nil
					continue
				}
				break
			}
			files, listErr = matchingFiles(tmp, func(name string) bool { return strings.HasSuffix(name, ".vtt") })
			if listErr != nil {
				return "", listErr
			}
			if len(files) > 0 {
				file := files[0]
				for _, candidate := range files {
					if strings.HasPrefix(filepath.Base(candidate), sourceID) {
						file = candidate
						break
					}
				}
				data, readErr := os.ReadFile(file)
				if readErr != nil {
					return "", readErr
				}
				if text := ExtractVTTText(string(data)); text != "" {
					return text, nil
				}
			}
		}
	}
	if ctx.Err() != nil {
		return "", ctx.Err()
	}
	if err == nil {
		return "", nil
	}
	detail := failureText(err)
	switch {
	case strings.Contains(strings.ToLower(detail), "live event will begin"):
		return "", errors.New("Cannot process upcoming live streams. Wait until the stream has finished.")
	case strings.Contains(strings.ToLower(detail), "this video is unavailable"):
		return "", errors.New("Video is unavailable or private.")
	case IsCaptionRateLimit(detail), noCaption.MatchString(detail):
		return "", nil
	}
	return "", fmt.Errorf("yt-dlp caption fetch failed: %s", describeYTDLPFailure(firstLine(detail)))
}

// FetchTitle retrieves an oEmbed title when available and falls back to a stable label.
func (c Config) FetchTitle(ctx context.Context, content Content) string {
	return fetchTitle(ctx, &http.Client{Timeout: 10 * time.Second}, content)
}

func fetchTitle(ctx context.Context, client *http.Client, content Content) string {
	label := providerLabel(content.ContentType)
	fallback := label + " video " + content.SourceID
	if content.ContentType == "ispot" {
		return label + " ad " + content.SourceID
	}
	var endpoint string
	switch content.ContentType {
	case "youtube":
		endpoint = "https://www.youtube.com/oembed?url=" + url.QueryEscape(content.CanonicalURL) + "&format=json"
	case "vimeo":
		endpoint = "https://vimeo.com/api/oembed.json?url=" + url.QueryEscape(content.CanonicalURL)
	case "x":
		endpoint = "https://publish.twitter.com/oembed?url=" + url.QueryEscape(content.CanonicalURL)
	default:
		return fallback
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return fallback
	}
	resp, err := client.Do(req)
	if err != nil {
		return fallback
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fallback
	}
	var data struct {
		Title  string `json:"title"`
		Author string `json:"author_name"`
	}
	if json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&data) != nil {
		return fallback
	}
	if s := strings.TrimSpace(data.Title); s != "" {
		return s
	}
	if s := strings.TrimSpace(data.Author); s != "" {
		return s
	}
	return fallback
}
