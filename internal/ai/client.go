package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"net"
	"net/http"
	"strings"
	"time"
)

type RequestError struct {
	Status    int
	Code      string
	Type      string
	Message   string
	RequestID string
}

func (e *RequestError) Error() string {
	parts := []string{strings.TrimSpace(e.Message)}
	if e.Code != "" {
		parts = append(parts, "code="+e.Code)
	}
	if e.Type != "" {
		parts = append(parts, "type="+e.Type)
	}
	if e.Status != 0 {
		parts = append(parts, fmt.Sprintf("status=%d", e.Status))
	}
	if e.RequestID != "" {
		parts = append(parts, "request_id="+e.RequestID)
	}
	return "OpenAI API Error: " + strings.Join(parts, " | ")
}

func IsRequestTooLarge(err error) bool {
	var e *RequestError
	if !errors.As(err, &e) {
		return false
	}
	message := strings.ToLower(e.Message)
	return e.Status == 431 || e.Code == "request_headers_too_large" ||
		strings.Contains(message, "too large") || strings.Contains(message, "context length") ||
		strings.Contains(message, "too many tokens") || strings.Contains(message, "maximum context")
}

type Client struct {
	APIKey     string
	BaseURL    string
	HTTPClient *http.Client
	// Sleep is injectable for deterministic retry tests. A nil value uses a cancellable timer.
	Sleep func(context.Context, time.Duration) error
}

func NewClient(apiKey string) *Client {
	return &Client{APIKey: strings.TrimSpace(apiKey), BaseURL: "https://api.openai.com/v1", HTTPClient: &http.Client{Timeout: 10 * time.Minute}}
}

func sleepContext(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

func retryable(err error) bool {
	var e *RequestError
	if errors.As(err, &e) {
		if e.Code == "insufficient_quota" || e.Type == "insufficient_quota" || strings.Contains(strings.ToLower(e.Message), "insufficient_quota") {
			return false
		}
		m := strings.ToLower(e.Message)
		return e.Status == 429 || e.Code == "rate_limit_exceeded" || strings.Contains(m, "rate limit") ||
			strings.Contains(m, "too many requests") || strings.Contains(m, "timeout") || strings.Contains(m, "aborterror")
	}
	var n net.Error
	return errors.As(err, &n) && n.Timeout() || strings.Contains(strings.ToLower(err.Error()), "timeout")
}

func (c *Client) request(ctx context.Context, method, endpoint string, body any, out any) error {
	if strings.TrimSpace(c.APIKey) == "" {
		return errors.New("OPENAI_API_KEY is required for this action")
	}
	var payload []byte
	var err error
	if body != nil {
		payload, err = json.Marshal(body)
		if err != nil {
			return err
		}
	}
	base := strings.TrimRight(c.BaseURL, "/")
	if base == "" {
		base = "https://api.openai.com/v1"
	}
	client := c.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}
	sleep := c.Sleep
	if sleep == nil {
		sleep = sleepContext
	}
	for attempt := 0; attempt < 6; attempt++ {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		req, err := http.NewRequestWithContext(ctx, method, base+endpoint, bytes.NewReader(payload))
		if err != nil {
			return err
		}
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
		if body != nil {
			req.Header.Set("Content-Type", "application/json")
		}
		resp, callErr := client.Do(req)
		if callErr == nil {
			data, readErr := io.ReadAll(resp.Body)
			resp.Body.Close()
			if readErr != nil {
				callErr = readErr
			} else if resp.StatusCode < 200 || resp.StatusCode >= 300 {
				var envelope struct {
					Error struct {
						Message string `json:"message"`
						Code    string `json:"code"`
						Type    string `json:"type"`
					} `json:"error"`
				}
				_ = json.Unmarshal(data, &envelope)
				message := envelope.Error.Message
				if message == "" {
					message = http.StatusText(resp.StatusCode)
				}
				callErr = &RequestError{Status: resp.StatusCode, Code: envelope.Error.Code, Type: envelope.Error.Type, Message: message, RequestID: resp.Header.Get("x-request-id")}
			} else {
				if out == nil {
					return nil
				}
				if err := json.Unmarshal(data, out); err != nil {
					return fmt.Errorf("invalid OpenAI response: %w", err)
				}
				return nil
			}
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if attempt == 5 || !retryable(callErr) {
			var requestErr *RequestError
			if errors.As(callErr, &requestErr) {
				return requestErr
			}
			return &RequestError{Message: callErr.Error()}
		}
		delay := time.Duration(5000*(1<<attempt)+rand.Intn(1000)) * time.Millisecond
		if err := sleep(ctx, delay); err != nil {
			return err
		}
	}
	return errors.New("OpenAI request failed")
}

func (c *Client) Complete(ctx context.Context, profile TaskProfile, instructions, prompt string) (CompletionResult, error) {
	started := time.Now()
	request := map[string]any{
		"model": profile.Model, "instructions": instructions, "input": prompt,
		"reasoning": map[string]string{"effort": profile.ReasoningEffort},
		"text":      map[string]string{"verbosity": profile.Verbosity}, "store": false,
	}
	var response struct {
		Status            string `json:"status"`
		IncompleteDetails struct {
			Reason string `json:"reason"`
		} `json:"incomplete_details"`
		OutputText string `json:"output_text"`
		Output     []struct {
			Type    string `json:"type"`
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
		} `json:"output"`
		Usage struct {
			Input   int `json:"input_tokens"`
			Output  int `json:"output_tokens"`
			Details struct {
				Cached int `json:"cached_tokens"`
			} `json:"input_tokens_details"`
		} `json:"usage"`
	}
	if err := c.request(ctx, http.MethodPost, "/responses", request, &response); err != nil {
		return CompletionResult{}, err
	}
	if response.Status != "" && response.Status != "completed" {
		return CompletionResult{}, fmt.Errorf("OpenAI response was %s (%s); no complete result was produced", response.Status, response.IncompleteDetails.Reason)
	}
	text := response.OutputText
	if text == "" {
		var b strings.Builder
		for _, output := range response.Output {
			if output.Type != "" && output.Type != "message" {
				continue
			}
			for _, content := range output.Content {
				if content.Type == "output_text" {
					b.WriteString(content.Text)
				}
			}
		}
		text = b.String()
	}
	if strings.TrimSpace(text) == "" {
		return CompletionResult{}, errors.New("OpenAI returned no output text")
	}
	usage := TokenUsage{max(0, response.Usage.Input), max(0, response.Usage.Details.Cached), max(0, response.Usage.Output)}
	return CompletionResult{Text: strings.TrimSpace(text), Metrics: Metrics{
		Model: profile.Model, InputTokens: usage.InputTokens, CachedInputTokens: usage.CachedInputTokens, OutputTokens: usage.OutputTokens,
		DurationMS: int(time.Since(started).Milliseconds()), EstimatedCostMicrousd: EstimateCostMicrousd(profile.Model, usage),
	}}, nil
}

func (c *Client) Embeddings(ctx context.Context, model string, texts []string) ([][]float64, error) {
	result := make([][]float64, len(texts))
	type input struct {
		index int
		text  string
	}
	var nonempty []input
	for i, text := range texts {
		if text = strings.TrimSpace(text); text != "" {
			nonempty = append(nonempty, input{i, text})
		}
	}
	for start := 0; start < len(nonempty); start += 16 {
		batch := nonempty[start:min(start+16, len(nonempty))]
		words := make([]string, len(batch))
		for i, item := range batch {
			words[i] = item.text
		}
		var response struct {
			Data []struct {
				Embedding []float64 `json:"embedding"`
				Index     *int      `json:"index"`
			} `json:"data"`
		}
		if err := c.request(ctx, http.MethodPost, "/embeddings", map[string]any{"model": model, "input": words}, &response); err != nil {
			return nil, err
		}
		if len(response.Data) != len(batch) {
			return nil, fmt.Errorf("Expected %d embeddings, received %d.", len(batch), len(response.Data))
		}
		seen := make([]bool, len(batch))
		for i, item := range response.Data {
			index := i
			if item.Index != nil {
				index = *item.Index
			}
			if index < 0 || index >= len(batch) || seen[index] {
				return nil, errors.New("Invalid embedding response index")
			}
			seen[index] = true
			result[batch[index].index] = item.Embedding
		}
	}
	return result, nil
}

func (c *Client) Models(ctx context.Context) error {
	return c.request(ctx, http.MethodGet, "/models", nil, nil)
}
