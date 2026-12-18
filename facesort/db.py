"""SQLite storage for FaceSort.

One database file per library (a scanned photo root). Face fingerprints are
stored as raw float32 bytes (512 values, L2-normalised) in the faces table.
All access goes through the Database class; it is safe to use from one thread
at a time. The UI and the scan worker each open their own Database object on
the same file (WAL mode makes that safe).
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence

import numpy as np

EMBED_DIM = 512

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS photos (
    id          INTEGER PRIMARY KEY,
    path        TEXT NOT NULL UNIQUE,      -- absolute path
    size        INTEGER NOT NULL,
    mtime       REAL NOT NULL,
    hash        TEXT,                       -- quick content hash, for duplicates
    width       INTEGER,
    height      INTEGER,
    status      TEXT NOT NULL DEFAULT 'pending', -- pending | done | error | duplicate
    error       TEXT,
    face_count  INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_photos_status ON photos(status);
CREATE INDEX IF NOT EXISTS idx_photos_hash ON photos(hash);

CREATE TABLE IF NOT EXISTS people (
    id          INTEGER PRIMARY KEY,
    name        TEXT,                       -- NULL = unnamed group
    created_at  REAL NOT NULL,
    hidden      INTEGER NOT NULL DEFAULT 0, -- 1 = "not a person I care about"
    centroid    BLOB                        -- float32[512], mean of member faces, normalised
);

CREATE TABLE IF NOT EXISTS faces (
    id          INTEGER PRIMARY KEY,
    photo_id    INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL, -- pixels in the upright image
    score       REAL NOT NULL,              -- detector confidence
    landmarks   BLOB,                       -- float32[5,2]
    embedding   BLOB NOT NULL,              -- float32[512], L2-normalised
    person_id   INTEGER REFERENCES people(id) ON DELETE SET NULL,
    locked      INTEGER NOT NULL DEFAULT 0, -- 1 = user confirmed this assignment; clustering must not move it
    rejected_person_id INTEGER              -- user said "not this person"; never reassign there
);
CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id);
CREATE INDEX IF NOT EXISTS idx_faces_photo ON faces(photo_id);
"""


@dataclass
class Photo:
    id: int
    path: str
    size: int
    mtime: float
    hash: Optional[str]
    width: Optional[int]
    height: Optional[int]
    status: str
    error: Optional[str]
    face_count: int


@dataclass
class Face:
    id: int
    photo_id: int
    box: tuple[float, float, float, float]
    score: float
    person_id: Optional[int]
    locked: bool


@dataclass
class Person:
    id: int
    name: Optional[str]
    hidden: bool
    face_count: int
    photo_count: int

    @property
    def display_name(self) -> str:
        return self.name or f"Unnamed #{self.id}"


def emb_to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).reshape(-1).tobytes()


def blob_to_emb(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32)


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=30, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ---- meta -------------------------------------------------------------
    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        r = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r[0] if r else default

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (key, value))
        self.conn.commit()

    # ---- photos -----------------------------------------------------------
    def upsert_photo(self, path: str, size: int, mtime: float) -> tuple[int, bool]:
        """Insert a photo or reset it to pending if size/mtime changed.
        Returns (photo_id, needs_processing)."""
        r = self.conn.execute("SELECT id,size,mtime,status FROM photos WHERE path=?", (path,)).fetchone()
        if r is None:
            cur = self.conn.execute(
                "INSERT INTO photos(path,size,mtime) VALUES(?,?,?)", (path, size, mtime))
            return cur.lastrowid, True
        if r["size"] != size or abs(r["mtime"] - mtime) > 1e-3:
            self.conn.execute("DELETE FROM faces WHERE photo_id=?", (r["id"],))
            self.conn.execute(
                "UPDATE photos SET size=?,mtime=?,status='pending',error=NULL,face_count=0 WHERE id=?",
                (size, mtime, r["id"]))
            return r["id"], True
        return r["id"], r["status"] == "pending"

    def set_photo_hash(self, photo_id: int, h: str) -> Optional[int]:
        """Store hash. Returns the id of an earlier photo with the same hash, if any."""
        dup = self.conn.execute(
            "SELECT id FROM photos WHERE hash=? AND id<>? AND status<>'duplicate' ORDER BY id LIMIT 1",
            (h, photo_id)).fetchone()
        self.conn.execute("UPDATE photos SET hash=? WHERE id=?", (h, photo_id))
        return dup[0] if dup else None

    def mark_photo(self, photo_id: int, status: str, *, width: int | None = None,
                   height: int | None = None, error: str | None = None) -> None:
        self.conn.execute(
            "UPDATE photos SET status=?, width=COALESCE(?,width), height=COALESCE(?,height), error=? WHERE id=?",
            (status, width, height, error, photo_id))

    def pending_photos(self) -> list[Photo]:
        rows = self.conn.execute("SELECT * FROM photos WHERE status='pending' ORDER BY id").fetchall()
        return [Photo(**dict(r)) for r in rows]

    def get_photo(self, photo_id: int) -> Optional[Photo]:
        r = self.conn.execute("SELECT * FROM photos WHERE id=?", (photo_id,)).fetchone()
        return Photo(**dict(r)) if r else None

    def photo_counts(self) -> dict[str, int]:
        out = {"total": 0, "pending": 0, "done": 0, "error": 0, "duplicate": 0, "no_face": 0}
        for r in self.conn.execute("SELECT status, COUNT(*) FROM photos GROUP BY status"):
            out[r[0]] = r[1]
            out["total"] += r[1]
        out["no_face"] = self.conn.execute(
            "SELECT COUNT(*) FROM photos WHERE status='done' AND face_count=0").fetchone()[0]
        return out

    def photos_without_faces(self) -> list[Photo]:
        rows = self.conn.execute(
            "SELECT * FROM photos WHERE status='done' AND face_count=0 ORDER BY path").fetchall()
        return [Photo(**dict(r)) for r in rows]

    # ---- faces ------------------------------------------------------------
    def add_faces(self, photo_id: int, boxes: np.ndarray, scores: np.ndarray,
                  landmarks: Optional[np.ndarray], embeddings: np.ndarray) -> list[int]:
        ids = []
        for i in range(len(boxes)):
            x1, y1, x2, y2 = (float(v) for v in boxes[i][:4])
            lm = emb_to_blob(landmarks[i]) if landmarks is not None else None
            cur = self.conn.execute(
                "INSERT INTO faces(photo_id,x1,y1,x2,y2,score,landmarks,embedding) VALUES(?,?,?,?,?,?,?,?)",
                (photo_id, x1, y1, x2, y2, float(scores[i]), lm, emb_to_blob(embeddings[i])))
            ids.append(cur.lastrowid)
        self.conn.execute("UPDATE photos SET face_count=? WHERE id=?", (len(ids), photo_id))
        return ids

    def commit(self) -> None:
        self.conn.commit()

    def all_embeddings(self) -> tuple[np.ndarray, np.ndarray]:
        """Returns (face_ids int64[N], embeddings float32[N,512])."""
        rows = self.conn.execute("SELECT id, embedding FROM faces ORDER BY id").fetchall()
        if not rows:
            return np.zeros(0, np.int64), np.zeros((0, EMBED_DIM), np.float32)
        ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
        embs = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), EMBED_DIM)
        return ids, embs

    def face_rows(self, where: str = "1", params: Sequence = ()) -> list[sqlite3.Row]:
        return self.conn.execute(
            f"SELECT id,photo_id,person_id,locked,rejected_person_id FROM faces WHERE {where}", params).fetchall()

    def get_face(self, face_id: int) -> Optional[Face]:
        r = self.conn.execute("SELECT * FROM faces WHERE id=?", (face_id,)).fetchone()
        if not r:
            return None
        return Face(r["id"], r["photo_id"], (r["x1"], r["y1"], r["x2"], r["y2"]), r["score"],
                    r["person_id"], bool(r["locked"]))

    def faces_of_person(self, person_id: int, limit: int | None = None) -> list[Face]:
        q = "SELECT * FROM faces WHERE person_id=? ORDER BY locked DESC, score DESC"
        if limit:
            q += f" LIMIT {int(limit)}"
        return [Face(r["id"], r["photo_id"], (r["x1"], r["y1"], r["x2"], r["y2"]), r["score"],
                     r["person_id"], bool(r["locked"])) for r in self.conn.execute(q, (person_id,))]

    def unassigned_faces(self, limit: int | None = None) -> list[Face]:
        q = "SELECT * FROM faces WHERE person_id IS NULL ORDER BY score DESC"
        if limit:
            q += f" LIMIT {int(limit)}"
        return [Face(r["id"], r["photo_id"], (r["x1"], r["y1"], r["x2"], r["y2"]), r["score"],
                     r["person_id"], bool(r["locked"])) for r in self.conn.execute(q)]

    def assign_faces(self, face_ids: Iterable[int], person_id: Optional[int], locked: bool = False) -> None:
        self.conn.executemany(
            "UPDATE faces SET person_id=?, locked=? WHERE id=?",
            [(person_id, int(locked), int(f)) for f in face_ids])

    def reject_face(self, face_id: int) -> None:
        """User says this face is not the person it is assigned to."""
        self.conn.execute(
            "UPDATE faces SET rejected_person_id=person_id, person_id=NULL, locked=0 WHERE id=?", (face_id,))

    # ---- people -----------------------------------------------------------
    def create_person(self, name: Optional[str] = None) -> int:
        cur = self.conn.execute("INSERT INTO people(name,created_at) VALUES(?,?)", (name, time.time()))
        return cur.lastrowid

    def rename_person(self, person_id: int, name: Optional[str]) -> None:
        self.conn.execute("UPDATE people SET name=? WHERE id=?", (name or None, person_id))
        self.conn.commit()

    def set_person_hidden(self, person_id: int, hidden: bool) -> None:
        self.conn.execute("UPDATE people SET hidden=? WHERE id=?", (int(hidden), person_id))
        self.conn.commit()

    def delete_person(self, person_id: int) -> None:
        self.conn.execute("DELETE FROM people WHERE id=?", (person_id,))

    def set_centroid(self, person_id: int, centroid: Optional[np.ndarray]) -> None:
        self.conn.execute("UPDATE people SET centroid=? WHERE id=?",
                          (emb_to_blob(centroid) if centroid is not None else None, person_id))

    def centroids(self, named_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
        q = "SELECT id, centroid FROM people WHERE centroid IS NOT NULL"
        if named_only:
            q += " AND name IS NOT NULL"
        rows = self.conn.execute(q).fetchall()
        if not rows:
            return np.zeros(0, np.int64), np.zeros((0, EMBED_DIM), np.float32)
        return (np.array([r[0] for r in rows], np.int64),
                np.stack([blob_to_emb(r[1]) for r in rows]).astype(np.float32))

    def list_people(self, include_hidden: bool = False, min_photos: int = 0) -> list[Person]:
        q = """
        SELECT p.id, p.name, p.hidden,
               COUNT(f.id) AS face_count, COUNT(DISTINCT f.photo_id) AS photo_count
        FROM people p LEFT JOIN faces f ON f.person_id = p.id
        {where}
        GROUP BY p.id
        HAVING photo_count >= ?
        ORDER BY photo_count DESC, p.id
        """.format(where="" if include_hidden else "WHERE p.hidden = 0")
        return [Person(r["id"], r["name"], bool(r["hidden"]), r["face_count"], r["photo_count"])
                for r in self.conn.execute(q, (min_photos,))]

    def get_person(self, person_id: int) -> Optional[Person]:
        r = self.conn.execute("""
            SELECT p.id, p.name, p.hidden, COUNT(f.id) AS face_count, COUNT(DISTINCT f.photo_id) AS photo_count
            FROM people p LEFT JOIN faces f ON f.person_id=p.id WHERE p.id=? GROUP BY p.id""",
                              (person_id,)).fetchone()
        return Person(r["id"], r["name"], bool(r["hidden"]), r["face_count"], r["photo_count"]) if r else None

    def photos_of_person(self, person_id: int) -> list[Photo]:
        rows = self.conn.execute("""
            SELECT DISTINCT ph.* FROM photos ph JOIN faces f ON f.photo_id=ph.id
            WHERE f.person_id=? ORDER BY ph.path""", (person_id,)).fetchall()
        return [Photo(**dict(r)) for r in rows]

    def iter_person_photo_paths(self) -> Iterator[tuple[int, str]]:
        """(person_id, photo path) for every assigned face, de-duplicated."""
        yield from self.conn.execute("""
            SELECT DISTINCT f.person_id, ph.path FROM faces f JOIN photos ph ON ph.id=f.photo_id
            WHERE f.person_id IS NOT NULL""")
