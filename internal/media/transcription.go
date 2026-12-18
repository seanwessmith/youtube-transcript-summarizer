package media

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

const WhisperAudioFormatSelector = "bestaudio[abr<=80]/bestaudio/best"

var audioFile = regexp.MustCompile(`(?i)^audio\.[a-z0-9]+$`)
var manyNewlines = regexp.MustCompile(`\n{3,}`)

func requireFile(name, description string, executable bool) (string, error) {
	if executable {
		name = resolveTool(name)
	}
	candidate := name
	if executable && !strings.ContainsAny(name, `/\`) {
		return "", fmt.Errorf("%s not found: %s", description, name)
	}
	info, err := os.Stat(candidate)
	if err != nil || !info.Mode().IsRegular() || (executable && info.Mode().Perm()&0111 == 0) {
		return "", fmt.Errorf("%s not found: %s", description, name)
	}
	return name, nil
}

func normalizeTranscript(text string) string {
	return strings.TrimSpace(manyNewlines.ReplaceAllString(strings.ReplaceAll(text, "\r", ""), "\n\n"))
}

// Transcribe downloads audio and transcribes 10-minute chunks with the local
// Whisper CLI. Finished chunks survive failures and can be resumed on retry.
func (c Config) Transcribe(ctx context.Context, videoURL string, progress func(completed, total int)) (*Transcript, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	auth, err := c.authArgs()
	if err != nil {
		return nil, err
	}
	ytdlp, err := requireFile(c.YTDLP, "yt-dlp binary", true)
	if err != nil {
		return nil, err
	}
	ffmpeg, err := requireFile(c.FFmpeg, "ffmpeg binary", true)
	if err != nil {
		return nil, err
	}
	whisper, err := requireFile(c.WhisperCLI, "Whisper CLI binary", true)
	if err != nil {
		return nil, err
	}
	if _, err = requireFile(c.WhisperModel, "Whisper model", false); err != nil {
		return nil, err
	}
	info, err := os.Stat(whisper)
	if err != nil {
		return nil, err
	}
	absoluteWhisper, err := filepath.Abs(whisper)
	if err != nil {
		return nil, err
	}
	mtime := info.ModTime()
	mtimeMs := float64(mtime.Unix())*1000 + float64(mtime.Nanosecond())/1e6
	toolVersion := absoluteWhisper + ":" + strconv.FormatInt(info.Size(), 10) + ":" + strconv.FormatFloat(mtimeMs, 'f', -1, 64)
	modelHash, err := hashFile(c.WhisperModel)
	if err != nil {
		return nil, fmt.Errorf("hash Whisper model: %w", err)
	}

	job := transcriptionJob{
		CacheRoot: c.CacheDir,
		Identity:  transcriptionIdentity{videoURL, c.Language, modelHash, toolVersion, WhisperAudioFormatSelector},
		Progress:  progress,
		Prepare: func(downloadDir, chunksDir string) ([]string, error) {
			files, err := matchingFiles(downloadDir, audioFile.MatchString)
			if err != nil {
				return nil, err
			}
			if len(files) == 0 {
				args := append(append([]string{}, auth...), "--no-warnings", "--concurrent-fragments",
					strconv.Itoa(GetConcurrentFragments(strconv.Itoa(c.ConcurrentFragments))), "-f", WhisperAudioFormatSelector,
					"-o", filepath.Join(downloadDir, "audio.%(ext)s"), "--", videoURL)
				if _, err = runTool(ctx, ytdlp, args...); err != nil {
					if ctx.Err() != nil {
						return nil, ctx.Err()
					}
					return nil, fmt.Errorf("yt-dlp audio download failed: %s", describeYTDLPFailure(firstLine(failureText(err))))
				}
				files, err = matchingFiles(downloadDir, audioFile.MatchString)
				if err != nil {
					return nil, err
				}
			}
			if len(files) == 0 {
				return nil, errors.New("yt-dlp did not produce an audio file for transcription.")
			}
			ext := filepath.Ext(files[0])
			template := filepath.Join(chunksDir, "chunk_%03d"+ext)
			if _, err = runTool(ctx, ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", files[0],
				"-map", "0:a:0", "-vn", "-f", "segment", "-segment_time", "600", "-c:a", "copy", template); err != nil {
				if ctx.Err() != nil {
					return nil, ctx.Err()
				}
				return nil, fmt.Errorf("ffmpeg audio segmentation failed: %s", firstLine(failureText(err)))
			}
			chunks, err := matchingFiles(chunksDir, func(name string) bool {
				return strings.HasPrefix(name, "chunk_") && filepath.Ext(name) == ext
			})
			if err != nil {
				return nil, err
			}
			names := make([]string, 0, len(chunks))
			for _, path := range chunks {
				names = append(names, filepath.Base(path))
			}
			return names, nil
		},
		Transcribe: func(chunkPath, workDir string, index, total int) (string, error) {
			if err := ctx.Err(); err != nil {
				return "", err
			}
			wavPath := filepath.Join(workDir, "audio.wav")
			outputBase := filepath.Join(workDir, "transcript")
			if _, err := runTool(ctx, ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", chunkPath,
				"-ar", "16000", "-ac", "1", wavPath); err != nil {
				if ctx.Err() != nil {
					return "", ctx.Err()
				}
				return "", fmt.Errorf("ffmpeg WAV conversion failed for chunk %d: %s", index+1, firstLine(failureText(err)))
			}
			if _, err := runTool(ctx, whisper, "--flash-attn", "--no-prints", "--output-txt", "--output-file", outputBase,
				"--language", c.Language, "--model", c.WhisperModel, "--file", wavPath); err != nil {
				if ctx.Err() != nil {
					return "", ctx.Err()
				}
				return "", fmt.Errorf("Whisper transcription failed for chunk %d: %s", index+1, firstLine(failureText(err)))
			}
			text, err := os.ReadFile(outputBase + ".txt")
			if errors.Is(err, os.ErrNotExist) {
				return "", errors.New("Whisper did not produce a chunk transcript.")
			}
			if err != nil {
				return "", err
			}
			return normalizeTranscript(string(text)), nil
		},
	}
	return transcribeResumably(job)
}
