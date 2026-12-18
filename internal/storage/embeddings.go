package storage

import (
	"database/sql"
	"encoding/json"
	"fmt"
	"math"
)

type ChunkEmbedding struct {
	Index, StartWord, EndWord int
	Text                      string
	Embedding                 []float64
}

func encodeEmbedding(v []float64) (string, error) {
	for _, n := range v {
		if math.IsNaN(n) || math.IsInf(n, 0) {
			return "", fmt.Errorf("embedding contains non-finite value")
		}
	}
	data, err := json.Marshal(v)
	return string(data), err
}
func decodeEmbedding(v string) []float64 {
	var result []float64
	if json.Unmarshal([]byte(v), &result) != nil {
		return nil
	}
	return result
}

func (s *Store) GetContentEmbedding(id, kind, model string) (source string, embedding []float64, found bool, err error) {
	var encoded string
	err = s.db.QueryRow(`SELECT source_text,embedding FROM content_embeddings
		WHERE content_id=? AND embedding_kind=? AND model=?`, id, kind, model).Scan(&source, &encoded)
	if err == sql.ErrNoRows {
		return "", nil, false, nil
	}
	if err != nil {
		return "", nil, false, err
	}
	embedding = decodeEmbedding(encoded)
	return source, embedding, len(embedding) > 0, nil
}
func (s *Store) PutContentEmbedding(id, kind, model, source string, embedding []float64) error {
	if err := s.writable(); err != nil {
		return err
	}
	encoded, err := encodeEmbedding(embedding)
	if err != nil {
		return err
	}
	_, err = s.db.Exec(`INSERT INTO content_embeddings(content_id,embedding_kind,model,source_text,embedding,updated_at)
		VALUES(?,?,?,?,?,CURRENT_TIMESTAMP) ON CONFLICT(content_id,embedding_kind,model)
		DO UPDATE SET source_text=excluded.source_text,embedding=excluded.embedding,updated_at=CURRENT_TIMESTAMP`,
		id, kind, model, source, encoded)
	return err
}
func (s *Store) GetChunkEmbeddings(id, model string) ([]ChunkEmbedding, error) {
	rows, err := s.db.Query(`SELECT chunk_index,start_word,end_word,text,embedding FROM transcript_chunk_embeddings
		WHERE content_id=? AND model=? ORDER BY chunk_index`, id, model)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	result := []ChunkEmbedding{}
	for rows.Next() {
		var entry ChunkEmbedding
		var encoded string
		if err = rows.Scan(&entry.Index, &entry.StartWord, &entry.EndWord, &entry.Text, &encoded); err != nil {
			return nil, err
		}
		entry.Embedding = decodeEmbedding(encoded)
		result = append(result, entry)
	}
	return result, rows.Err()
}
func (s *Store) PutChunkEmbeddings(id, model string, chunks []ChunkEmbedding) error {
	if err := s.writable(); err != nil {
		return err
	}
	tx, err := s.db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if _, err = tx.Exec("DELETE FROM transcript_chunk_embeddings WHERE content_id=? AND model=?", id, model); err != nil {
		return err
	}
	for _, chunk := range chunks {
		encoded, err := encodeEmbedding(chunk.Embedding)
		if err != nil {
			return err
		}
		_, err = tx.Exec(`INSERT INTO transcript_chunk_embeddings(content_id,model,chunk_index,start_word,end_word,text,embedding)
			VALUES(?,?,?,?,?,?,?)`, id, model, chunk.Index, chunk.StartWord, chunk.EndWord, chunk.Text, encoded)
		if err != nil {
			return err
		}
	}
	return tx.Commit()
}
