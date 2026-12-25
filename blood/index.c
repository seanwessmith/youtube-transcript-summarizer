#include <sqlite3.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

extern sqlite3 *yt_db_handle(void);

/* Match the Unicode whitespace recognized by Go's strings.Fields. */
static size_t whitespace(const uint8_t *s, size_t n) {
    if (!n) return 0;
    if (s[0] == 0x20 || (s[0] >= 9 && s[0] <= 13)) return 1;
    if (n >= 2 && s[0] == 0xc2 && (s[1] == 0x85 || s[1] == 0xa0)) return 2;
    if (n < 3) return 0;
    if ((s[0] == 0xe1 && s[1] == 0x9a && s[2] == 0x80) ||
        (s[0] == 0xe2 && s[1] == 0x80 &&
         ((s[2] >= 0x80 && s[2] <= 0x8a) || s[2] == 0xa8 || s[2] == 0xa9 || s[2] == 0xaf)) ||
        (s[0] == 0xe2 && s[1] == 0x81 && s[2] == 0x9f) ||
        (s[0] == 0xe3 && s[1] == 0x80 && s[2] == 0x80)) return 3;
    return 0;
}

static int insert_passage(sqlite3_stmt *stmt, const uint8_t *id, size_t idn,
                          const uint8_t *title, size_t titlen,
                          const uint8_t *author, size_t authorn,
                          size_t index, size_t start, size_t end,
                          const uint8_t *text, size_t textn) {
    if (textn > INT_MAX) return SQLITE_TOOBIG;
    int rc = sqlite3_bind_text(stmt,1,(const char *)id,(int)idn,SQLITE_TRANSIENT);
    if (rc == SQLITE_OK) rc = sqlite3_bind_int64(stmt,2,(sqlite3_int64)index);
    if (rc == SQLITE_OK) rc = sqlite3_bind_int64(stmt,3,(sqlite3_int64)start);
    if (rc == SQLITE_OK) rc = sqlite3_bind_int64(stmt,4,(sqlite3_int64)end);
    if (rc == SQLITE_OK) rc = sqlite3_bind_text(stmt,5,(const char *)(titlen ? title : (const uint8_t *)""),(int)titlen,SQLITE_TRANSIENT);
    if (rc == SQLITE_OK) rc = sqlite3_bind_text(stmt,6,(const char *)(authorn ? author : (const uint8_t *)""),(int)authorn,SQLITE_TRANSIENT);
    if (rc == SQLITE_OK) rc = sqlite3_bind_text(stmt,7,(const char *)text,(int)textn,SQLITE_TRANSIENT);
    if (rc == SQLITE_OK) { rc = sqlite3_step(stmt); if (rc == SQLITE_DONE) rc = SQLITE_OK; }
    int reset = sqlite3_reset(stmt);
    sqlite3_clear_bindings(stmt);
    return rc == SQLITE_OK ? reset : rc;
}

/* The caller owns the transaction. All statements are finalized on every path. */
int32_t yt_index_add(const uint8_t *id, size_t idn, const uint8_t *title, size_t titlen,
                     const uint8_t *author, size_t authorn, const uint8_t *text, size_t textn) {
    sqlite3 *db = yt_db_handle();
    sqlite3_stmt *insert = NULL, *mark = NULL;
    uint8_t *normalized = NULL;
    int rc = SQLITE_ERROR;
    if (!db || !idn || idn > INT_MAX || titlen > INT_MAX || authorn > INT_MAX || textn >= INT_MAX) goto done;
    normalized = malloc(textn + 1);
    if (!normalized) goto done;
    rc = sqlite3_prepare_v2(db,"INSERT INTO transcript_search(content_id,chunk_index,start_word,end_word,title,author,text) VALUES(?,?,?,?,?,?,?)",-1,&insert,NULL);
    if (rc != SQLITE_OK) goto done;
    size_t starts[400], ends[400], count = 0, pos = 0, used = 0, index = 0, start = 0;
    while (pos < textn) {
        size_t space = whitespace(text+pos,textn-pos);
        if (space) { pos += space; continue; }
        if (count == 400) {
            rc = insert_passage(insert,id,idn,title,titlen,author,authorn,index,start,start+400,
                                normalized+starts[0],ends[399]-starts[0]);
            if (rc != SQLITE_OK) goto done;
            memmove(starts,starts+340,60*sizeof(*starts));
            memmove(ends,ends+340,60*sizeof(*ends));
            count = 60; start += 340; index++;
        }
        if (used) normalized[used++] = ' ';
        starts[count] = used;
        while (pos < textn && !whitespace(text+pos,textn-pos)) normalized[used++] = text[pos++];
        ends[count++] = used;
    }
    if (count) {
        rc = insert_passage(insert,id,idn,title,titlen,author,authorn,index,start,start+count,
                            normalized+starts[0],ends[count-1]-starts[0]);
        if (rc != SQLITE_OK) goto done;
    }
    rc = sqlite3_prepare_v2(db,"INSERT INTO transcript_search_indexed(content_id) VALUES(?)",-1,&mark,NULL);
    if (rc != SQLITE_OK) goto done;
    rc = sqlite3_bind_text(mark,1,(const char *)id,(int)idn,SQLITE_TRANSIENT);
    if (rc != SQLITE_OK) goto done;
    rc = sqlite3_step(mark);
    if (rc == SQLITE_DONE) rc = SQLITE_OK;
done:
    sqlite3_finalize(insert);
    sqlite3_finalize(mark);
    free(normalized);
    return rc == SQLITE_OK ? 0 : -1;
}
