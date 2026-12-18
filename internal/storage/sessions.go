package storage

import (
	"database/sql"
	"errors"
	"fmt"
	"time"
)

type Metrics struct {
	Model                                                    string
	InputTokens, CachedInputTokens, OutputTokens, DurationMS int64
	CostMicrousd                                             *int64
}

type Session struct {
	ID, Type, Title, Author, URL, Transcript, Summary, CreatedAt string
	SummaryMetrics                                               *Metrics
}

type SessionInfo struct {
	ID, Type, Title, Author, Summary, CreatedAt string
}

type QA struct {
	ID                                     int64
	ContentID, Question, Answer, CreatedAt string
	Metrics                                *Metrics
}

type DeleteResult struct{ QAChanges, ContentChanges int64 }

func asString(v any) string {
	switch x := v.(type) {
	case nil:
		return ""
	case string:
		return x
	case []byte:
		return string(x)
	case time.Time:
		return x.UTC().Format("2006-01-02 15:04:05")
	default:
		return fmt.Sprint(x)
	}
}
func asInt(v any) int64 {
	switch x := v.(type) {
	case int64:
		return x
	case int:
		return int64(x)
	case float64:
		return int64(x)
	default:
		var n int64
		fmt.Sscan(asString(x), &n)
		return n
	}
}
func storedMetrics(row map[string]any, prefix string) *Metrics {
	model := asString(row[prefix+"model"])
	if model == "" {
		return nil
	}
	m := &Metrics{Model: model, InputTokens: asInt(row[prefix+"input_tokens"]),
		CachedInputTokens: asInt(row[prefix+"cached_input_tokens"]),
		OutputTokens:      asInt(row[prefix+"output_tokens"]), DurationMS: asInt(row[prefix+"duration_ms"])}
	if cost := row[prefix+"cost_microusd"]; cost != nil {
		n := asInt(cost)
		m.CostMicrousd = &n
	}
	return m
}
func metricValues(m *Metrics) []any {
	if m == nil {
		return []any{nil, nil, nil, nil, nil, nil}
	}
	return []any{m.Model, m.InputTokens, m.CachedInputTokens, m.OutputTokens, m.DurationMS, m.CostMicrousd}
}

// readRow supports databases that predate the nullable metrics columns.
func readRow(rows *sql.Rows) (map[string]any, error) {
	cols, err := rows.Columns()
	if err != nil {
		return nil, err
	}
	values := make([]any, len(cols))
	ptrs := make([]any, len(cols))
	for i := range values {
		ptrs[i] = &values[i]
	}
	if err := rows.Scan(ptrs...); err != nil {
		return nil, err
	}
	row := make(map[string]any, len(cols))
	for i, col := range cols {
		row[col] = values[i]
	}
	return row, nil
}

// Get returns nil when the session is absent.
func (s *Store) Get(id string) (*Session, error) {
	rows, err := s.db.Query("SELECT * FROM content WHERE content_id = ?", id)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	if !rows.Next() {
		return nil, rows.Err()
	}
	r, err := readRow(rows)
	if err != nil {
		return nil, err
	}
	return &Session{ID: asString(r["content_id"]), Type: asString(r["content_type"]), Title: asString(r["title"]),
		Author: asString(r["author"]), URL: asString(r["audio_url"]), Transcript: DecodeTranscript(r["transcript"]),
		Summary: asString(r["summary"]), CreatedAt: asString(r["created_at"]), SummaryMetrics: storedMetrics(r, "summary_")}, nil
}

// List returns metadata without decompressing transcripts.
func (s *Store) List() ([]SessionInfo, error) {
	rows, err := s.db.Query(`SELECT content_id,content_type,title,author,summary,CAST(created_at AS TEXT)
		FROM content WHERE content_type IN ('youtube','vimeo','x','ispot') ORDER BY created_at DESC, content_id`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	result := []SessionInfo{}
	for rows.Next() {
		var id, typ, title, author, summary, created sql.NullString
		if err = rows.Scan(&id, &typ, &title, &author, &summary, &created); err != nil {
			return nil, err
		}
		result = append(result, SessionInfo{ID: id.String, Type: typ.String, Title: title.String, Author: author.String, Summary: summary.String, CreatedAt: created.String})
	}
	return result, rows.Err()
}

func (s *Store) writable() error {
	if s.readOnly {
		return errors.New("database is read-only")
	}
	return nil
}
func clearEmbeddings(tx *sql.Tx, id string) error {
	if _, err := tx.Exec("DELETE FROM content_embeddings WHERE content_id = ?", id); err != nil {
		return err
	}
	_, err := tx.Exec("DELETE FROM transcript_chunk_embeddings WHERE content_id = ?", id)
	return err
}

// Save replaces a session atomically. Replacing clears its Q&A and embedding
// caches, as these depend on the previous transcript.
func (s *Store) Save(session Session) error {
	return s.save(session, true)
}

// Insert creates a session only if its ID is absent. A concurrent insertion
// can fail this operation, but can never cause an existing session to be replaced.
func (s *Store) Insert(session Session) error {
	return s.save(session, false)
}

func (s *Store) save(session Session, replace bool) error {
	if err := s.writable(); err != nil {
		return err
	}
	if session.ID == "" || session.Type == "" {
		return errors.New("session ID and type are required")
	}
	encoded, err := EncodeTranscript(session.Transcript)
	if err != nil {
		return err
	}
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	var existingType string
	err = tx.QueryRow("SELECT content_type FROM content WHERE content_id = ?", session.ID).Scan(&existingType)
	if err != nil && err != sql.ErrNoRows {
		return err
	}
	exists := err == nil
	if exists && !replace {
		return fmt.Errorf("session %q already exists", session.ID)
	}
	if exists && existingType != session.Type {
		return fmt.Errorf("session ID %q belongs to type %q", session.ID, existingType)
	}
	if err == nil {
		if _, err = tx.Exec("DELETE FROM qa WHERE content_id = ?", session.ID); err != nil {
			return err
		}
		if err = clearEmbeddings(tx, session.ID); err != nil {
			return err
		}
	}
	values := []any{session.ID, session.Type, session.Title, session.Author, session.URL, encoded, session.Summary}
	values = append(values, metricValues(session.SummaryMetrics)...)
	// Avoid INSERT OR REPLACE, which has different foreign-key and trigger behavior.
	if exists {
		args := []any{session.Title, session.Author, session.URL, encoded, session.Summary}
		args = append(args, metricValues(session.SummaryMetrics)...)
		args = append(args, session.ID)
		_, err = tx.Exec(`UPDATE content SET title=?,author=?,audio_url=?,transcript=?,summary=?,
			summary_model=?,summary_input_tokens=?,summary_cached_input_tokens=?,summary_output_tokens=?,
			summary_duration_ms=?,summary_cost_microusd=?,created_at=CURRENT_TIMESTAMP WHERE content_id=?`, args...)
	} else {
		created := session.CreatedAt
		if created == "" {
			values = append(values, nil)
		} else {
			values = append(values, created)
		}
		_, err = tx.Exec(`INSERT INTO content(content_id,content_type,title,author,audio_url,transcript,summary,
			summary_model,summary_input_tokens,summary_cached_input_tokens,summary_output_tokens,
			summary_duration_ms,summary_cost_microusd,created_at)
			VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,COALESCE(?,CURRENT_TIMESTAMP))`, values...)
	}
	if err != nil {
		return err
	}
	return tx.Commit()
}

func (s *Store) Delete(id string) (DeleteResult, error) {
	var result DeleteResult
	if err := s.writable(); err != nil {
		return result, err
	}
	tx, err := s.db.Begin()
	if err != nil {
		return result, err
	}
	defer tx.Rollback()
	res, err := tx.Exec("DELETE FROM qa WHERE content_id = ?", id)
	if err != nil {
		return result, err
	}
	result.QAChanges, _ = res.RowsAffected()
	if err = clearEmbeddings(tx, id); err != nil {
		return result, err
	}
	res, err = tx.Exec("DELETE FROM content WHERE content_id = ?", id)
	if err != nil {
		return result, err
	}
	result.ContentChanges, _ = res.RowsAffected()
	return result, tx.Commit()
}

func (s *Store) AddQA(q QA) error {
	if err := s.writable(); err != nil {
		return err
	}
	args := []any{q.ContentID, q.Question, q.Answer}
	args = append(args, metricValues(q.Metrics)...)
	args = append(args, q.CreatedAt)
	_, err := s.db.Exec(`INSERT INTO qa(content_id,question,answer,model,input_tokens,cached_input_tokens,
		output_tokens,duration_ms,cost_microusd,created_at) VALUES(?,?,?,?,?,?,?,?,?,COALESCE(NULLIF(?,''),CURRENT_TIMESTAMP))`, args...)
	return err
}

func (s *Store) ListQA(id string) ([]QA, error) {
	rows, err := s.db.Query("SELECT * FROM qa WHERE content_id = ? ORDER BY created_at ASC, id ASC", id)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	result := []QA{}
	for rows.Next() {
		r, err := readRow(rows)
		if err != nil {
			return nil, err
		}
		result = append(result, QA{ID: asInt(r["id"]), ContentID: asString(r["content_id"]), Question: asString(r["question"]),
			Answer: asString(r["answer"]), CreatedAt: asString(r["created_at"]), Metrics: storedMetrics(r, "")})
	}
	return result, rows.Err()
}
