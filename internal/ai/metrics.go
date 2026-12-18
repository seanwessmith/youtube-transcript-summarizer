package ai

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

const PricingEffectiveDate = "2026-09-22"

type ModelTokenPricing struct {
	Input, CachedInput, Output float64
}

// Prices are USD per million tokens. Multiplying by token counts yields microdollars.
var ModelTokenPricingTable = map[string]ModelTokenPricing{
	"gpt-6-luna":    {0.1, 0.01, 0.5},
	"gpt-6-sol":     {2, 0.2, 10},
	"gpt-5.6-luna":  {0.2, 0.02, 1.2},
	"gpt-5.6-terra": {2, 0.2, 12},
	"gpt-5.6-sol":   {5, 0.5, 30},
}

type TokenUsage struct {
	InputTokens       int `json:"inputTokens"`
	CachedInputTokens int `json:"cachedInputTokens"`
	OutputTokens      int `json:"outputTokens"`
}

type Metrics struct {
	Model                 string `json:"model"`
	InputTokens           int    `json:"inputTokens"`
	CachedInputTokens     int    `json:"cachedInputTokens"`
	OutputTokens          int    `json:"outputTokens"`
	DurationMS            int    `json:"durationMs"`
	EstimatedCostMicrousd *int   `json:"estimatedCostMicrousd"`
}

type CompletionResult struct {
	Text    string  `json:"text"`
	Metrics Metrics `json:"metrics"`
}

func EstimateCostMicrousd(model string, usage TokenUsage) *int {
	p, ok := ModelTokenPricingTable[model]
	if !ok {
		return nil
	}
	cached := min(max(usage.CachedInputTokens, 0), max(usage.InputTokens, 0))
	uncached := max(0, usage.InputTokens-cached)
	cost := int(math.Round(float64(uncached)*p.Input + float64(cached)*p.CachedInput + float64(max(usage.OutputTokens, 0))*p.Output))
	return &cost
}

func AggregateMetrics(model string, items []Metrics) Metrics {
	result := Metrics{Model: model}
	cost := 0
	known := true
	for _, item := range items {
		result.InputTokens += item.InputTokens
		result.CachedInputTokens += item.CachedInputTokens
		result.OutputTokens += item.OutputTokens
		result.DurationMS += item.DurationMS
		if item.EstimatedCostMicrousd == nil {
			known = false
		} else {
			cost += *item.EstimatedCostMicrousd
		}
	}
	if known {
		result.EstimatedCostMicrousd = &cost
	}
	return result
}

func FormatEstimatedCost(cost *int) string {
	if cost == nil {
		return "unavailable"
	}
	return fmt.Sprintf("$%.6f", float64(*cost)/1_000_000)
}

func commaNumber(n int) string {
	s := strconv.Itoa(n)
	if strings.HasPrefix(s, "-") {
		return "-" + commaNumber(-n)
	}
	for i := len(s) - 3; i > 0; i -= 3 {
		s = s[:i] + "," + s[i:]
	}
	return s
}

func FormatRequestMetrics(m Metrics) string {
	cached := ""
	if m.CachedInputTokens != 0 {
		cached = " (" + commaNumber(m.CachedInputTokens) + " cached)"
	}
	return fmt.Sprintf("%s: %s input%s + %s output tokens | %s estimated | %.1fs", m.Model, commaNumber(m.InputTokens), cached, commaNumber(m.OutputTokens), FormatEstimatedCost(m.EstimatedCostMicrousd), float64(m.DurationMS)/1000)
}
