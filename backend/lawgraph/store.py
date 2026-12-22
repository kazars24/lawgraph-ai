import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import numpy as np

from .extract import chunks
from .inference import EMBEDDING, embeddings
from .terms import CODE, words

SCHEMA = """
CREATE TABLE IF NOT EXISTS doc(
 id TEXT PRIMARY KEY, title TEXT NOT NULL, acl INTEGER NOT NULL CHECK(acl IN (0,1)),
 fingerprint TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS chunk(
 id TEXT PRIMARY KEY, doc TEXT NOT NULL REFERENCES doc(id), acl INTEGER NOT NULL,
 page INTEGER, method TEXT, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS embedding(
 chunk TEXT NOT NULL REFERENCES chunk(id), model TEXT NOT NULL, vector BLOB NOT NULL,
 PRIMARY KEY(chunk,model));
CREATE TABLE IF NOT EXISTS entity(
 id INTEGER PRIMARY KEY, label TEXT NOT NULL, acl INTEGER NOT NULL, UNIQUE(label,acl));
CREATE TABLE IF NOT EXISTS edge(
 chunk TEXT NOT NULL REFERENCES chunk(id), entity INTEGER NOT NULL REFERENCES entity(id),
 acl INTEGER NOT NULL, kind TEXT NOT NULL, PRIMARY KEY(chunk,entity,kind));
CREATE INDEX IF NOT EXISTS by_entity ON edge(entity);
"""

# Both sides of a graph traversal must resolve to authorized rows.
VISIBLE = """
WITH visible AS (
 SELECT c.id,c.doc,d.title,c.page,c.method,c.body,c.acl
 FROM chunk c JOIN doc d ON d.id=c.doc WHERE c.acl<=:level AND d.acl<=:level
), links AS (
 SELECT l.chunk,e.label,l.kind FROM edge l JOIN entity e ON e.id=l.entity
 JOIN visible v ON v.id=l.chunk WHERE l.acl<=:level AND e.acl<=:level
)
"""


def evidence(row):
    return {key: row[key] for key in dict(row) if key not in ("vector", "doc", "acl")}


class Store:
    def __init__(self, path, encoder=None):
        self.path, self.encoder = path, encoder
        with closing(self.connect()) as db:
            db.executescript("PRAGMA journal_mode=WAL;" + SCHEMA)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def add(self, title, level, parts, nd=None):
        fingerprint = hashlib.sha256(
            json.dumps([title, level, parts, nd]).encode()
        ).hexdigest()
        with closing(self.connect()) as db, db:
            if db.execute(
                "SELECT id FROM doc WHERE fingerprint=?", (fingerprint,)
            ).fetchone():
                return 0
            doc = uuid4().hex
            db.execute(
                "INSERT INTO doc VALUES (?,?,?,?)", (doc, title, level, fingerprint)
            )
            for page, method, body in parts:
                cid = uuid4().hex
                db.execute(
                    "INSERT INTO chunk VALUES (?,?,?,?,?,?)",
                    (cid, doc, level, page, method, body),
                )
                links = {(code, "MENTIONS") for code in CODE.findall(body.upper())}
                if nd:
                    links.add(("НД-" + nd, "PART_OF"))
                for label, kind in sorted(links):
                    db.execute(
                        "INSERT OR IGNORE INTO entity(label,acl) VALUES (?,?)",
                        (label, level),
                    )
                    db.execute(
                        """INSERT INTO edge SELECT ?,id,?,? FROM entity
                                  WHERE label=? AND acl=?""",
                        (cid, level, kind, label, level),
                    )
            return len(parts)

    def seed(self, folder: Path):
        rows = json.loads((folder / "ruslawod.json").read_text())
        restricted = "608031771"
        # Retire only old built-in records. Uploaded TXT documents keep their ACLs.
        with closing(self.connect()) as db, db:
            db.execute("CREATE TEMP TABLE retired(id TEXT PRIMARY KEY)")
            db.execute(
                """INSERT INTO retired SELECT DISTINCT c.doc FROM chunk c
                   LEFT JOIN edge l ON l.chunk=c.id LEFT JOIN entity e ON e.id=l.entity
                   WHERE c.method='demo' OR (c.method='RusLawOD' AND c.acl=0
                   AND l.kind='PART_OF' AND e.label=?)""",
                ("НД-" + restricted,),
            )
            for table in ("embedding", "edge"):
                db.execute(
                    f"DELETE FROM {table} WHERE chunk IN "
                    "(SELECT id FROM chunk WHERE doc IN retired)"
                )
            db.execute("DELETE FROM chunk WHERE doc IN retired")
            db.execute("DELETE FROM doc WHERE id IN retired")
            db.execute("DELETE FROM entity WHERE id NOT IN (SELECT entity FROM edge)")
        for row in rows:
            title = (
                f"{row['issuedByIPS']} от {row['docdateIPS']} № {row['docNumberIPS']}"
            )
            text = re.sub(r'<ref nd="(\d+)">', r" [НД-\1] ", row["textIPS"]).replace(
                "</ref>", ""
            )
            nd = row["pravogovruNd"]
            self.add(title, int(nd == restricted), chunks([(text, "RusLawOD")]), nd)

    def search(self, question, level):
        terms = words(question)
        codes = set(CODE.findall(question.upper()))
        ranked = []
        with closing(self.connect()) as db:
            for row in db.execute(VISIBLE + "SELECT * FROM visible", {"level": level}):
                text = row["body"] + " " + row["title"]
                if codes and not codes.issubset(CODE.findall(text.upper())):
                    continue
                overlap = len(terms & words(text)) / max(1, len(terms))
                if not codes and overlap < 0.6:
                    continue
                ranked.append((overlap, evidence(row)))
        if not ranked:
            return []
        semantic = self.encoder is not None
        if semantic:
            ranked = self.rerank(question, ranked)
        ranked.sort(key=lambda hit: hit[0], reverse=True)
        return [
            dict(
                hit,
                score=round(score, 4),
                retrieval=EMBEDDING if semantic else "lexical",
            )
            for score, hit in ranked[:2]
        ]

    def rerank(self, question, ranked):
        ids = [hit["id"] for _, hit in ranked]
        with closing(self.connect()) as db:
            cached = {
                row["chunk"]: np.frombuffer(row["vector"], dtype=np.float32)
                for row in db.execute(
                    """SELECT chunk,vector FROM embedding WHERE model=?
                        AND chunk IN (SELECT value FROM json_each(?))""",
                    (EMBEDDING, json.dumps(ids)),
                )
            }
        missing = [hit for _, hit in ranked if hit["id"] not in cached]
        # Cache document vectors by chunk and model. Questions never enter SQLite.
        for start in range(0, len(missing), 16):
            batch = missing[start : start + 16]
            vectors = embeddings(
                self.encoder, ["passage: " + hit["body"] for hit in batch]
            )
            with closing(self.connect()) as db, db:
                for hit, vec in zip(batch, vectors, strict=True):
                    cached[hit["id"]] = vec
                    db.execute(
                        "INSERT OR IGNORE INTO embedding VALUES (?,?,?)",
                        (hit["id"], EMBEDDING, vec.tobytes()),
                    )
        query = embeddings(self.encoder, ["query: " + question])[0]
        return [
            (float(query @ cached[hit["id"]]) + 0.32 * score, hit)
            for score, hit in ranked
        ]

    def expand(self, ids, level, question):
        sql = (
            VISIBLE
            + """
        SELECT DISTINCT v.*,a.chunk AS origin,a.label AS via,a.kind AS outgoing,b.kind AS incoming
        FROM links a JOIN links b ON a.label=b.label JOIN visible v ON v.id=b.chunk
        WHERE a.chunk IN (SELECT value FROM json_each(:ids))
        AND b.chunk NOT IN (SELECT value FROM json_each(:ids))
        ORDER BY v.title,v.body LIMIT 300"""
        )
        with closing(self.connect()) as db:
            rows = db.execute(sql, {"ids": json.dumps(ids), "level": level})
            terms = words(question)
            unique = {}
            for row in rows:
                unique.setdefault(row["id"], evidence(row))
            return sorted(
                unique.values(),
                key=lambda x: len(terms & words(x["body"])),
                reverse=True,
            )[:5]
