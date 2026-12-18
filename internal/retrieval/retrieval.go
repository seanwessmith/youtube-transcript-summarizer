// Package retrieval combines local SQLite search and semantic matches. The
// picker uses only Local so typing never transmits a query or incurs a charge.
package retrieval

import (
	"context"
	"errors"
	"math"
	"regexp"
	"slices"
	"strings"

	"golang.org/x/text/unicode/norm"
	"transcripts/internal/ai"
	"transcripts/internal/storage"
)

type Engine struct {
	DB    *storage.Store
	Model string
	Embed func(context.Context, string, []string) ([][]float64, error)
}

var words = regexp.MustCompile(`[\pL\pN_]+`)
var stop = strings.Fields(`a an the and or but if then of in on at to for from by with
about into as is are was were be been being do does did have has had can could
would should will may might i me my we our you your he she it its they their them
this that these those what which who when where why how tell say said says explain
please find search video videos transcript transcripts session sessions saved`)

func keywords(text, join string) string {
	var terms []string
	for _, token := range words.FindAllString(strings.ToLower(norm.NFKC.String(text)), -1) {
		if slices.Contains(stop, token) || slices.Contains(terms, token) {
			continue
		}
		terms = append(terms, token)
		if len(terms) == 24 {
			break
		}
	}
	if len(terms) == 0 {
		return ""
	}
	return `"` + strings.Join(terms, `" `+join+` "`) + `"`
}

// Reciprocal rank fusion gives each distinct result a single vote per list.
func fuse[T comparable](lists ...[]T) []T {
	scores := map[T]float64{}
	var ids []T
	for _, list := range lists {
		seen := map[T]bool{}
		for _, id := range list {
			if seen[id] {
				continue
			}
			seen[id] = true
			if _, ok := scores[id]; !ok {
				ids = append(ids, id)
			}
			scores[id] += 1 / float64(60+len(seen))
		}
	}
	slices.SortStableFunc(ids, func(i, j T) int { return compare(scores[i], scores[j]) })
	return ids
}
func compare(a, b float64) int {
	if a > b {
		return -1
	}
	if a < b {
		return 1
	}
	return 0
}

func (e Engine) Local(rows []storage.SessionInfo, text string) []string {
	if strings.TrimSpace(text) == "" {
		return nil
	}
	var titles, hits []string
	allowed := map[string]bool{}
	for _, r := range rows {
		allowed[r.ID] = true
		if strings.Contains(strings.ToLower(r.Title), strings.ToLower(text)) {
			titles = append(titles, r.ID)
		}
	}
	if q := keywords(text, "AND"); q != "" {
		matches, _ := e.DB.Search(q, 100, "", false)
		for _, m := range matches {
			if allowed[m.ContentID] {
				hits = append(hits, m.ContentID)
			}
		}
	}
	return fuse(titles, hits)
}

func cosine(a, b []float64) float64 {
	if len(a) != len(b) {
		return 0
	}
	var dot, x, y float64
	for i, v := range a {
		dot += v * b[i]
		x += v * v
		y += b[i] * b[i]
	}
	if x*y == 0 {
		return 0
	}
	return dot / math.Sqrt(x*y)
}

func (e Engine) vectors(ctx context.Context, texts []string) ([][]float64, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	v, err := e.Embed(ctx, e.Model, texts)
	if err != nil {
		return nil, err
	}
	if len(v) != len(texts) {
		return nil, errors.New("unexpected embedding count")
	}
	for _, vec := range v {
		if len(vec) == 0 {
			return nil, errors.New("empty embedding")
		}
	}
	return v, nil
}

func (e Engine) rankSessions(ctx context.Context, rows []storage.SessionInfo, text string) ([]string, error) {
	query, err := e.vectors(ctx, []string{text})
	if err != nil {
		return nil, err
	}
	const kind = "find_summary"
	var missing, texts []string
	scores := map[string]float64{}
	for _, row := range rows {
		source := strings.TrimSpace(row.Summary)
		if source == "" {
			source = row.Title
		}
		if source == "" {
			source = row.ID
		}
		prev, v, ok, err := e.DB.GetContentEmbedding(row.ID, kind, e.Model)
		if err != nil {
			return nil, err
		}
		if ok && prev == source && len(v) > 0 {
			scores[row.ID] = cosine(query[0], v)
			continue
		}
		missing = append(missing, row.ID)
		texts = append(texts, source)
	}
	fresh, err := e.vectors(ctx, texts)
	if err != nil {
		return nil, err
	}
	for i, id := range missing {
		if err := e.DB.PutContentEmbedding(id, kind, e.Model, texts[i], fresh[i]); err != nil {
			return nil, err
		}
		scores[id] = cosine(query[0], fresh[i])
	}
	var ids []string
	for _, r := range rows {
		if scores[r.ID] >= 0.8 {
			ids = append(ids, r.ID)
		}
	}
	slices.SortStableFunc(ids, func(a, b string) int { return compare(scores[a], scores[b]) })
	return ids, nil
}

func (e Engine) Find(ctx context.Context, text string) (*storage.Session, error) {
	if strings.TrimSpace(text) == "" {
		return nil, errors.New("enter a search term")
	}
	rows, err := e.DB.List()
	if err != nil {
		return nil, err
	}
	if len(rows) == 0 {
		return nil, errors.New("no video sessions saved")
	}
	local := e.Local(rows, text)
	semantic, err := e.rankSessions(ctx, rows, text)
	if err != nil && len(local) == 0 {
		return nil, err
	}
	ids := fuse(semantic, local)
	if len(ids) == 0 {
		return nil, errors.New("no close match found")
	}
	return e.DB.Get(ids[0])
}

func (e Engine) rankChunks(ctx context.Context, id, question string, chunks []ai.Chunk) ([]int, error) {
	cache, err := e.DB.GetChunkEmbeddings(id, e.Model)
	if err != nil {
		return nil, err
	}
	valid := len(cache) == len(chunks)
	for i, c := range chunks {
		if !valid {
			break
		}
		row := cache[i]
		valid = row.Index == i && row.StartWord == c.StartWord && row.EndWord == c.EndWord && row.Text == c.Text && len(row.Embedding) > 0
	}
	if !valid {
		texts := make([]string, len(chunks))
		for i, c := range chunks {
			texts[i] = c.Text
		}
		vs, err := e.vectors(ctx, texts)
		if err != nil {
			return nil, err
		}
		cache = make([]storage.ChunkEmbedding, len(chunks))
		for i, c := range chunks {
			cache[i] = storage.ChunkEmbedding{Index: i, StartWord: c.StartWord, EndWord: c.EndWord, Text: c.Text, Embedding: vs[i]}
		}
		if err := e.DB.PutChunkEmbeddings(id, e.Model, cache); err != nil {
			return nil, err
		}
	}
	q, err := e.vectors(ctx, []string{question})
	if err != nil {
		return nil, err
	}
	scores := make([]float64, len(chunks))
	var ids []int
	for i, c := range cache {
		scores[i] = cosine(q[0], c.Embedding)
		if scores[i] >= 0.2 {
			ids = append(ids, i)
		}
	}
	slices.SortStableFunc(ids, func(a, b int) int { return compare(scores[a], scores[b]) })
	return ids[:min(4, len(ids))], nil
}

func (e Engine) Excerpts(ctx context.Context, s *storage.Session, question string) ([]ai.Chunk, error) {
	if ai.ShouldUseDirectContext(s.Transcript) {
		return nil, nil
	}
	chunks := ai.ChunkText(s.Transcript, 1200, 150)
	var lexical []int
	if q := keywords(question, "OR"); q != "" {
		hits, _ := e.DB.Search(q, 20, s.ID, true)
		for _, h := range hits {
			best, size := -1, 0
			for i, c := range chunks {
				overlap := min(c.EndWord, h.EndWord) - max(c.StartWord, h.StartWord-1)
				if overlap > size {
					best, size = i, overlap
				}
			}
			if best >= 0 {
				lexical = append(lexical, best)
			}
		}
	}
	semantic, err := e.rankChunks(ctx, s.ID, question, chunks)
	if err != nil && len(lexical) == 0 {
		return nil, err
	}
	ids := fuse(semantic, lexical)
	ids = ids[:min(4, len(ids))]
	slices.Sort(ids)
	var out []ai.Chunk
	for _, i := range ids {
		out = append(out, chunks[i])
	}
	return out, nil
}
