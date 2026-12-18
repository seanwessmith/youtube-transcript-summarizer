package storage

import (
	"database/sql"
	"errors"
	"fmt"
	"strings"
)

type SearchResult struct {
	ContentID, ContentType, Title, Author string
	StartWord, EndWord                    int
	Excerpt                               string
}

func (s *Store) prepareSearch(tx *sql.Tx) error {
	if s.readOnly {
		// Build a connection-local index without changing the source database.
		_, err := tx.Exec(`
CREATE VIRTUAL TABLE IF NOT EXISTS temp.transcript_search USING fts5(
 content_id UNINDEXED, chunk_index UNINDEXED, start_word UNINDEXED, end_word UNINDEXED,
 title, author, text, tokenize = 'unicode61'
);
CREATE TABLE IF NOT EXISTS temp.transcript_search_indexed (content_id TEXT PRIMARY KEY);
`)
		if err != nil {
			return err
		}
	}
	rows, err := tx.Query(`SELECT content_id,title,author,transcript FROM content
		WHERE NOT EXISTS (SELECT 1 FROM transcript_search_indexed i WHERE i.content_id=content.content_id)`)
	if err != nil {
		return err
	}
	type pending struct{ id, title, author, transcript string }
	var pendingRows []pending
	for rows.Next() {
		var id, title, author, transcript any
		if err = rows.Scan(&id, &title, &author, &transcript); err != nil {
			rows.Close()
			return err
		}
		pendingRows = append(pendingRows, pending{asString(id), asString(title), asString(author), DecodeTranscript(transcript)})
	}
	err = rows.Err()
	rows.Close()
	if err != nil {
		return err
	}
	for _, row := range pendingRows {
		words := strings.Fields(row.transcript)
		index, start := 0, 0
		for start < len(words) {
			end := min(start+400, len(words))
			if _, err = tx.Exec(`INSERT INTO transcript_search(content_id,chunk_index,start_word,end_word,title,author,text)
				VALUES(?,?,?,?,?,?,?)`, row.id, index, start, end, row.title, row.author, strings.Join(words[start:end], " ")); err != nil {
				return err
			}
			if end == len(words) {
				break
			}
			start = end - 60
			index++
		}
		if _, err = tx.Exec("INSERT INTO transcript_search_indexed(content_id) VALUES(?)", row.id); err != nil {
			return err
		}
	}
	return nil
}

// Search uses SQLite FTS5 syntax. Word ranges are one-based and inclusive.
// When textOnly is set the expression is restricted to transcript text.
func (s *Store) Search(query string, limit int, contentID string, textOnly bool) ([]SearchResult, error) {
	if strings.TrimSpace(query) == "" {
		return nil, errors.New("enter a keyword or FTS5 expression to search")
	}
	if limit < 1 || limit > 100 {
		return nil, errors.New("search limit must be an integer from 1 to 100")
	}
	tx, err := s.db.Begin()
	if err != nil {
		return nil, err
	}
	defer tx.Rollback()
	if err = s.prepareSearch(tx); err != nil {
		return nil, fmt.Errorf("index transcripts: %w", err)
	}
	if textOnly {
		query = "text : (" + query + ")"
	}
	var id any
	if contentID != "" {
		id = contentID
	}
	rows, err := tx.Query(`
SELECT s.content_id,c.content_type,s.title,s.author,s.start_word+1,s.end_word,
 snippet(transcript_search,6,'[',']',' … ',48)
FROM transcript_search s JOIN content c ON c.content_id=s.content_id
WHERE transcript_search MATCH ? AND (? IS NULL OR s.content_id=?)
ORDER BY bm25(transcript_search,0,0,0,0,2,1,1),s.content_id,s.chunk_index LIMIT ?`, query, id, id, limit)
	if err != nil {
		return nil, fmt.Errorf("could not search transcripts; use keywords, a quoted phrase, or an FTS5 expression: %w", err)
	}
	result := []SearchResult{}
	for rows.Next() {
		var hit SearchResult
		if err = rows.Scan(&hit.ContentID, &hit.ContentType, &hit.Title, &hit.Author, &hit.StartWord, &hit.EndWord, &hit.Excerpt); err != nil {
			rows.Close()
			return nil, err
		}
		result = append(result, hit)
	}
	err = rows.Err()
	rows.Close()
	if err != nil {
		return nil, fmt.Errorf("could not search transcripts: %w", err)
	}
	if err = tx.Commit(); err != nil {
		return nil, err
	}
	return result, nil
}
