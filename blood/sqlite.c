#include <sqlite3.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <limits.h>

static sqlite3 *connection;
static char *connection_path;
static int connection_readonly;
static unsigned char *result;
static size_t result_len, result_cap;

static void clear_result(void) { result_len = 0; }
static int append_result(const void *p, size_t n) {
    if (!n) return 1;
    if (!p || n > SIZE_MAX - result_len) return 0;
    size_t need = result_len + n;
    if (need > result_cap) {
        size_t cap = result_cap ? result_cap : 4096;
        while (cap < need) {
            if (cap > SIZE_MAX / 2) { cap = need; break; }
            cap *= 2;
        }
        void *next = realloc(result, cap);
        if (!next) return 0;
        result = next;
        result_cap = cap;
    }
    memcpy(result + result_len, p, n);
    result_len += n;
    return 1;
}

void yt_sql_close(void) {
    if (connection) sqlite3_close_v2(connection);
    connection = NULL;
    free(connection_path);
    connection_path = NULL;
    free(result);
    result = NULL;
    result_len = result_cap = 0;
}
sqlite3 *yt_db_handle(void) { return connection; }

int32_t yt_sql_open(const uint8_t *path, size_t length, int32_t readonly) {
    if (!path || !length || length == SIZE_MAX || memchr(path, 0, length)) return 0;
    if (connection && connection_path && strlen(connection_path) == length &&
        !memcmp(connection_path, path, length) && (readonly || !connection_readonly)) return 1;
    yt_sql_close();
    char *name = malloc(length + 1);
    if (!name) return 0;
    memcpy(name, path, length);
    name[length] = 0;
    sqlite3 *db = NULL;
    int flags = readonly ? SQLITE_OPEN_READONLY : SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE;
    if (sqlite3_open_v2(name, &db, flags, NULL) != SQLITE_OK) {
        if (db) sqlite3_close_v2(db);
        free(name);
        return 0;
    }
    sqlite3_busy_timeout(db, 5000);
    if (sqlite3_exec(db, "PRAGMA foreign_keys=ON", NULL, NULL, NULL) != SQLITE_OK) {
        sqlite3_close_v2(db);
        free(name);
        return 0;
    }
    connection = db;
    connection_path = name;
    connection_readonly = readonly;
    return 1;
}

static void abort_execution(sqlite3 *db) {
    clear_result();
    if (!db) return;
    if (!sqlite3_get_autocommit(db)) sqlite3_exec(db, "ROLLBACK", NULL, NULL, NULL);
    sqlite3_exec(db, "DROP TABLE IF EXISTS temp.guard", NULL, NULL, NULL);
}

/* Execute all statements, respecting SQLite's parser for triggers and quoted
   semicolons. Results use the sqlite3 shell's default no-header list format. */
static int execute(sqlite3 *db, const uint8_t *sql, size_t length,
                   const uint8_t *blob, size_t blob_len, int bind_blob) {
    clear_result();
    if (!db || length > INT_MAX || (length && (!sql || memchr(sql, 0, length)))) {
        abort_execution(db);
        return 0;
    }
    if (!length) {
        if (bind_blob) abort_execution(db);
        return !bind_blob;
    }
    const char *p = (const char *)sql, *end = p + length;
    int bound = 0, ok = 1;
    while (p < end) {
        sqlite3_stmt *stmt = NULL;
        const char *tail = NULL;
        int rc = sqlite3_prepare_v2(db, p, (int)(end - p), &stmt, &tail);
        if (rc != SQLITE_OK || !tail || tail <= p) {
            if (stmt) sqlite3_finalize(stmt);
            ok = 0;
            break;
        }
        p = tail;
        if (!stmt) continue;
        if (bind_blob) {
            int index = sqlite3_bind_parameter_index(stmt, ":transcript");
            if (index) {
                rc = blob_len ? sqlite3_bind_blob64(stmt, index, blob, blob_len, SQLITE_TRANSIENT)
                              : sqlite3_bind_zeroblob(stmt, index, 0);
                if (rc != SQLITE_OK) { sqlite3_finalize(stmt); ok = 0; break; }
                bound = 1;
            }
        }
        while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
            int count = sqlite3_column_count(stmt);
            for (int i = 0; i < count; i++) {
                if (i && !append_result("|", 1)) { ok = 0; break; }
                const unsigned char *value = sqlite3_column_text(stmt, i);
                int n = sqlite3_column_bytes(stmt, i);
                if (n > 0 && !append_result(value, (size_t)n)) { ok = 0; break; }
            }
            if (!ok || !append_result("\n", 1)) { ok = 0; break; }
        }
        int final_rc = sqlite3_finalize(stmt);
        if (!ok || rc != SQLITE_DONE || final_rc != SQLITE_OK) { ok = 0; break; }
    }
    if (bind_blob && !bound) ok = 0;
    if (!ok) abort_execution(db);
    return ok;
}
int32_t yt_sql_exec(const uint8_t *sql, size_t length) {
    return execute(connection, sql, length, NULL, 0, 0);
}
int32_t yt_sql_bind(const uint8_t *sql, size_t length, const uint8_t *blob, size_t blob_len) {
    return execute(connection, sql, length, blob, blob_len, 1);
}
int32_t yt_sql_memory(const uint8_t *sql, size_t length) {
    sqlite3 *db = NULL;
    if (sqlite3_open(":memory:", &db) != SQLITE_OK) {
        if (db) sqlite3_close(db);
        clear_result();
        return 0;
    }
    int ok = execute(db, sql, length, NULL, 0, 0);
    sqlite3_close(db);
    return ok;
}
int32_t yt_sql_blob(const uint8_t *id, size_t length) {
    clear_result();
    if (!connection || length > INT_MAX) return 0;
    sqlite3_stmt *stmt = NULL;
    int rc = sqlite3_prepare_v2(connection, "SELECT transcript FROM content WHERE content_id=?1", -1, &stmt, NULL);
    if (rc == SQLITE_OK) rc = sqlite3_bind_text(stmt, 1, (const char *)(id ? id : (const uint8_t *)""), (int)length, SQLITE_TRANSIENT);
    if (rc == SQLITE_OK) rc = sqlite3_step(stmt);
    int ok = 0;
    if (rc == SQLITE_ROW) {
        const void *p = sqlite3_column_blob(stmt, 0);
        int n = sqlite3_column_bytes(stmt, 0);
        ok = append_result(p, (size_t)n);
    }
    if (stmt) sqlite3_finalize(stmt);
    if (!ok) clear_result();
    return ok;
}
uint64_t yt_sql_result_len(void) { return (uint64_t)result_len; }
int32_t yt_sql_result_copy(uint8_t *out, size_t length) {
    if (length != result_len || (length && !out)) return 0;
    if (length) memcpy(out, result, length);
    return 1;
}
