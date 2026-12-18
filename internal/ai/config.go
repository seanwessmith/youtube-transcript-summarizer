package ai

import (
	"os"
	"strconv"
	"strings"
)

type TaskProfile struct {
	Model           string `json:"model"`
	ReasoningEffort string `json:"reasoningEffort"`
	Verbosity       string `json:"verbosity"`
}

type Config struct {
	ModelProfile       string
	Summary            TaskProfile
	QA                 TaskProfile
	EmbeddingModel     string
	TranscriptLanguage string
}

func ConfigFromEnv(getenv func(string) string) Config {
	profile := strings.ToLower(strings.TrimSpace(getenv("MODEL_PROFILE")))
	if profile != "cheap" && profile != "balanced" && profile != "quality" {
		profile = "cheap"
	}
	summary := TaskProfile{"gpt-6-luna", "low", "medium"}
	qa := TaskProfile{"gpt-6-luna", "low", "low"}
	if profile == "balanced" || profile == "quality" {
		summary.Model = "gpt-6-sol"
	}
	if profile == "quality" {
		summary.ReasoningEffort = "medium"
	}
	if value := strings.TrimSpace(getenv("SUMMARY_MODEL")); value != "" {
		summary.Model = value
	}
	if value := strings.TrimSpace(getenv("QA_MODEL")); value != "" {
		qa.Model = value
	}
	embedding := strings.TrimSpace(getenv("EMBEDDING_MODEL"))
	if embedding == "" {
		embedding = "text-embedding-3-small"
	}
	language := strings.TrimSpace(getenv("TRANSCRIPT_LANGUAGE"))
	if language == "" {
		language = "en"
	}
	return Config{profile, summary, qa, embedding, language}
}

func LoadConfig() Config { return ConfigFromEnv(os.Getenv) }

func SummaryChunkConcurrency() int {
	raw := strings.TrimSpace(os.Getenv("SUMMARY_CHUNK_CONCURRENCY"))
	// Match the leading decimal integer accepted by JavaScript's parseInt.
	end := 0
	for end < len(raw) && raw[end] >= '0' && raw[end] <= '9' {
		end++
	}
	if end == 0 {
		return 3
	}
	value, err := strconv.Atoi(raw[:end])
	if err != nil || value < 1 {
		return 3
	}
	if value > 8 {
		return 8
	}
	return value
}
