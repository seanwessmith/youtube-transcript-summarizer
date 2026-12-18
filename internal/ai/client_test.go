package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestConfigAndPrices(t *testing.T) {
	env := map[string]string{"MODEL_PROFILE": " QUALITY ", "SUMMARY_MODEL": " custom ", "QA_MODEL": "qa", "EMBEDDING_MODEL": "embedding", "TRANSCRIPT_LANGUAGE": " de "}
	c := ConfigFromEnv(func(key string) string { return env[key] })
	if c.ModelProfile != "quality" || c.Summary != (TaskProfile{"custom", "medium", "medium"}) || c.QA != (TaskProfile{"qa", "low", "low"}) || c.EmbeddingModel != "embedding" || c.TranscriptLanguage != "de" {
		t.Fatalf("unexpected config: %+v", c)
	}
	c = ConfigFromEnv(func(string) string { return "" })
	if c.Summary.Model != "gpt-6-luna" || c.QA.Model != "gpt-6-luna" || c.EmbeddingModel != "text-embedding-3-small" {
		t.Fatalf("defaults: %+v", c)
	}
	cost := EstimateCostMicrousd("gpt-6-luna", TokenUsage{10000, 4000, 500})
	if cost == nil || *cost != 890 || FormatEstimatedCost(cost) != "$0.000890" {
		t.Fatalf("cost %v", cost)
	}
	if EstimateCostMicrousd("custom", TokenUsage{}) != nil {
		t.Fatal("unknown model should have unknown cost")
	}
	aggregate := AggregateMetrics("m", []Metrics{{Model: "m", InputTokens: 3, DurationMS: 10, EstimatedCostMicrousd: cost}, {Model: "m", InputTokens: 4, DurationMS: 20}})
	if aggregate.InputTokens != 7 || aggregate.DurationMS != 30 || aggregate.EstimatedCostMicrousd != nil {
		t.Fatalf("aggregate: %+v", aggregate)
	}
	t.Setenv("SUMMARY_CHUNK_CONCURRENCY", "99")
	if SummaryChunkConcurrency() != 8 {
		t.Fatal("concurrency cap")
	}
	t.Setenv("SUMMARY_CHUNK_CONCURRENCY", "0")
	if SummaryChunkConcurrency() != 3 {
		t.Fatal("concurrency default")
	}
}

func TestResponsesAndRetry(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/responses" || r.Header.Get("Authorization") != "Bearer test-key" {
			t.Errorf("bad request %s %s", r.URL.Path, r.Header.Get("Authorization"))
		}
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		if body["model"] != "gpt-6-luna" || body["store"] != false || body["instructions"] != "system" || body["input"] != "prompt" || body["reasoning"].(map[string]any)["effort"] != "low" || body["text"].(map[string]any)["verbosity"] != "medium" {
			t.Errorf("unexpected body: %+v", body)
		}
		if calls.Add(1) == 1 {
			w.WriteHeader(429)
			fmt.Fprint(w, `{"error":{"message":"Rate limit exceeded","code":"rate_limit_exceeded"}}`)
			return
		}
		fmt.Fprint(w, `{"output":[{"type":"reasoning"},{"type":"message","content":[{"type":"output_text","text":" hello "},{"type":"output_text","text":"world "}]}],"usage":{"input_tokens":10000,"input_tokens_details":{"cached_tokens":4000},"output_tokens":500}}`)
	}))
	defer server.Close()
	client := NewClient("test-key")
	client.BaseURL = server.URL + "/v1"
	client.HTTPClient = server.Client()
	var sleeps int
	client.Sleep = func(ctx context.Context, d time.Duration) error {
		sleeps++
		if d < 5*time.Second || d >= 6*time.Second {
			t.Errorf("delay %v", d)
		}
		return nil
	}
	got, err := client.Complete(context.Background(), TaskProfile{"gpt-6-luna", "low", "medium"}, "system", "prompt")
	if err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 2 || sleeps != 1 || got.Text != "hello world" || got.Metrics.InputTokens != 10000 || got.Metrics.CachedInputTokens != 4000 || got.Metrics.OutputTokens != 500 || got.Metrics.EstimatedCostMicrousd == nil || *got.Metrics.EstimatedCostMicrousd != 890 {
		t.Fatalf("result %+v, calls %d sleeps %d", got, calls.Load(), sleeps)
	}
}

func TestQuotaAndSizeErrorsAreNotRetried(t *testing.T) {
	for _, tc := range []struct {
		status   int
		body     string
		tooLarge bool
	}{
		{429, `{"error":{"code":"insufficient_quota","message":"quota"}}`, false},
		{400, `{"error":{"message":"maximum context length"}}`, true},
		{431, `{"error":{"code":"request_headers_too_large","message":"headers"}}`, true},
	} {
		t.Run(fmt.Sprint(tc.status), func(t *testing.T) {
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				w.Header().Set("x-request-id", "request-id")
				w.WriteHeader(tc.status)
				fmt.Fprint(w, tc.body)
			}))
			defer server.Close()
			client := NewClient("key")
			client.BaseURL = server.URL
			client.HTTPClient = server.Client()
			client.Sleep = func(context.Context, time.Duration) error { t.Error("unexpected retry"); return nil }
			_, err := client.Complete(context.Background(), TaskProfile{}, "", "")
			if err == nil || IsRequestTooLarge(err) != tc.tooLarge || !strings.Contains(err.Error(), "request_id=request-id") || calls.Load() != 1 {
				t.Fatalf("error: %v", err)
			}
		})
	}
}

func TestEmbeddingsBatchesAndIndexes(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var body struct {
			Model string   `json:"model"`
			Input []string `json:"input"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		if body.Model != "embed" || len(body.Input) > 16 {
			t.Errorf("bad batch %+v", body)
		}
		var data []map[string]any
		for i := len(body.Input) - 1; i >= 0; i-- {
			data = append(data, map[string]any{"index": i, "embedding": []float64{float64(len(body.Input[i]))}})
		}
		json.NewEncoder(w).Encode(map[string]any{"data": data})
	}))
	defer server.Close()
	client := NewClient("key")
	client.BaseURL = server.URL
	client.HTTPClient = server.Client()
	inputs := []string{" "}
	for i := 0; i < 17; i++ {
		inputs = append(inputs, strings.Repeat("x", i+1))
	}
	got, err := client.Embeddings(context.Background(), "embed", inputs)
	if err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 2 || len(got) != 18 || len(got[0]) != 0 {
		t.Fatalf("bad batch: %v", got)
	}
	for i := 1; i < 18; i++ {
		if !reflect.DeepEqual(got[i], []float64{float64(i)}) {
			t.Fatalf("index %d: %v", i, got[i])
		}
	}
}

func TestRequestCancellationAndMissingKey(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	client := NewClient("key")
	if _, err := client.Complete(ctx, TaskProfile{}, "", ""); err != context.Canceled {
		t.Fatalf("cancellation: %v", err)
	}
	if err := NewClient("").Models(context.Background()); err == nil {
		t.Fatal("missing key accepted")
	}
}

func TestIncompleteAndEmptyResponsesFail(t *testing.T) {
	for _, body := range []string{
		`{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output_text":"partial summary"}`,
		`{"status":"failed","output_text":"partial summary"}`,
		`{"status":"completed","output":[{"type":"message","content":[{"type":"refusal","text":"refused"}]}]}`,
	} {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, body) }))
		client := NewClient("key")
		client.BaseURL = server.URL
		client.HTTPClient = server.Client()
		_, err := client.Complete(context.Background(), TaskProfile{}, "", "")
		server.Close()
		if err == nil {
			t.Fatalf("accepted incomplete response %s", body)
		}
	}
}
