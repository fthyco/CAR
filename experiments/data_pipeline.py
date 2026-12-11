"""Recover development game groups from PlyAttention and label complete positions.

The published packed arrays do not contain complete UCI history or scalar
engine values. Reuse the original game groups, NOT purported exact old rows.
Old train/validation/test groups cannot constitute independent confirmation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import heapq
import io
import json
import math
import multiprocessing as mp
from multiprocessing.util import Finalize
from pathlib import Path
import shutil
import sqlite3
import tempfile
import urllib.request
import zipfile

import chess
import chess.engine
import numpy as np

from car_v2.contracts import Position
from car_v2.training import TrainingExample

SOURCE = "mcmcmcmc/maia3-training-data"
REVISION = "5d60cb475b0dc3646d8e78a867266ae40b5f3219"
RAW_PATH = "allie_data/2022-test-annotated.jsonl"
RAW_SHA = "a6014de8ef861b2ee23a84d7ce824e644390577a000350fad06bd995bcddab0d"
RELEASE = "https://github.com/fthyco/PlyAttention/releases/download/1.0.0/PlyAttention_Experimental_Data.zip"
RELEASE_SHA = "3c5c0e61778f1d16203f37765d3f6670786a297e3110127c69d3333725bed33a"
INNER_SHA = "a8fcd379b1a80c77915e228d54af3389146c731b4a2f1d9bfbe6960a0a870c26"
TARGETS = {
    "train": "6a571c9a765c76a2db348ccd271e3289491a4186e4b4be29f244272453792c80",
    "val": "28bbb1efc3fb851ec30cce6d48e261c193759228ef8010e5fd94a94939c1b5b3",
    "test": "9c43c91b98eb077c148f45ad9bcce98c179d796009003d1e3105fed4223205ea",
}
ENGINE = None
NODES = None


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verified(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Source checksum mismatch: {path}")
    return Path(path)


def download_release(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            name = Path(tmp.name)
            try:
                with urllib.request.urlopen(RELEASE, timeout=120) as src:
                    shutil.copyfileobj(src, tmp)
                tmp.flush()
                verified(name, RELEASE_SHA)
                name.replace(path)
            finally:
                name.unlink(missing_ok=True)
    return verified(path, RELEASE_SHA)


def recover_groups(archive):
    """Read only the three verified target NPZ files; never unpickle or extract."""
    verified(archive, RELEASE_SHA)
    groups = {}
    with zipfile.ZipFile(archive) as outer:
        content = outer.read("cloud-input.zip")
    if sha256(content).hexdigest() != INNER_SHA:
        raise ValueError("Original input archive checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(content)) as inner:
        for split, expected in TARGETS.items():
            content = inner.read(f"data/{split}/targets.npz")
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"Original {split} targets checksum mismatch")
            with np.load(io.BytesIO(content), allow_pickle=False) as arr:
                games, ids = arr["games"], arr["ids"]
                if games.ndim != 1 or ids.shape != games.shape or len(set(ids.tolist())) != len(ids):
                    raise ValueError("Invalid original split identity")
                groups[split] = set(map(int, games))
    names = tuple(groups)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            if groups[a] & groups[b]:
                raise ValueError("Original game group overlap")
    return groups


def position_key(board):
    # Conservative deduplication ignoring clocks and history.
    return " ".join(board.fen(en_passant="legal").split()[:4])


def select(raw, groups, split, size, seed, excluded=frozenset()):
    """Deterministic bounded priority sample of distinct positions from known games.

    Group identity is the original nonblank JSONL row index. Full prefixes are
    retained. This resamples positions, rather than reproducing old parquet rows.
    """
    if size < 1:
        raise ValueError("Positive sample count required")
    wanted = groups[split]
    seen_games = set()
    names = set()
    heap, retained = [], {}
    raw_index = -1
    with Path(raw).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw_index += 1
            if raw_index not in wanted:
                continue
            game = json.loads(line)
            game_id = str(game["game-id"])
            if not game_id or game_id in names:
                raise ValueError("Duplicate or empty game identifier")
            names.add(game_id)
            seen_games.add(raw_index)
            moves = game["moves-uci"].split()
            board = chess.Board()
            for ply, uci in enumerate(moves):
                move = chess.Move.from_uci(uci)
                if move not in board.legal_moves:
                    raise ValueError(f"Illegal source move: {game_id}:{ply}")
                if ply >= 7 and not board.is_game_over(claim_draw=True) and board.legal_moves.count() > 1:
                    key = position_key(board)
                    if key not in excluded:
                        rank = int.from_bytes(sha256(f"{seed}:{split}:{game_id}:{ply}".encode()).digest(), "big")
                        previous = retained.get(key)
                        if previous is None or rank < previous[0]:
                            if previous is not None or len(retained) < size or rank < -heap[0][0]:
                                row = {"sample_id": f"{game_id}:{ply}", "game_id": game_id,
                                       "raw_game_index": raw_index, "ply": ply,
                                       "initial_fen": chess.STARTING_FEN, "moves": moves[:ply],
                                       "fen": board.fen(en_passant="fen"), "position_key": key,
                                       "human_action": uci}
                                retained[key] = (rank, row)
                                heapq.heappush(heap, (-rank, key))
                                while heap and retained.get(heap[0][1], (None,))[0] != -heap[0][0]:
                                    heapq.heappop(heap)
                                if len(retained) > size:
                                    neg, old = heapq.heappop(heap)
                                    del retained[old]
                                    while heap and retained.get(heap[0][1], (None,))[0] != -heap[0][0]:
                                        heapq.heappop(heap)
                board.push(move)
    if seen_games != wanted:
        raise ValueError("Missing source game groups")
    if len(retained) != size:
        raise ValueError(f"Insufficient distinct positions in {split}: {len(retained)}/{size}")
    return [row for _,row in sorted(retained.values(), key=lambda item: (item[0], item[1]["sample_id"]))]


def init_engine(path, nodes):
    global ENGINE, NODES
    ENGINE = chess.engine.SimpleEngine.popen_uci(path)
    ENGINE.configure({"Threads": 1, "Hash": 32})
    NODES = nodes
    Finalize(ENGINE, ENGINE.quit, exitpriority=10)


def annotate(row):
    board = Position(row["initial_fen"], tuple(row["moves"])).board()
    if board.fen(en_passant="fen") != row["fen"]:
        raise ValueError("Reconstructed FEN mismatch")
    info = ENGINE.analyse(board, chess.engine.Limit(nodes=NODES), game=object())
    pv = info.get("pv")
    if not pv or pv[0] not in board.legal_moves or "score" not in info:
        raise ValueError("Missing/illegal engine target")
    score = info["score"].pov(board.turn)
    value = 2 * score.wdl(model="sf", ply=board.ply()).expectation() - 1
    if not math.isfinite(value) or not -1 <= value <= 1:
        raise ValueError("Invalid engine value")
    result = {**row, "target_action": pv[0].uci(), "target_value": value,
              "score_cp": score.score(), "mate": score.mate(),
              "actual_nodes": int(info.get("nodes", 0)), "depth": int(info.get("depth", 0))}
    if result["actual_nodes"] <= 0 or result["depth"] <= 0:
        raise ValueError("Missing engine search telemetry")
    TrainingExample(result["sample_id"], result["game_id"],
                    Position(result["initial_fen"], tuple(result["moves"])),
                    result["target_action"], result["target_value"]).validate()
    return result


def engine_identity(path, nodes):
    with chess.engine.SimpleEngine.popen_uci(str(path)) as engine:
        identity = dict(engine.id)
    return {"binary_sha256": digest(path), "uci": identity, "nodes": nodes,
            "threads": 1, "hash_mib": 32, "python_chess": chess.__version__,
            "value": "2*Score.wdl(model=sf,ply=root_ply).expectation()-1; side to move"}


def write_atomic(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as f:
        name = Path(f.name)
        f.write(data)
    name.replace(path)


def prepare(raw, groups, out, train, val, seed, engine, nodes, workers, provenance):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = {"schema": 1, "purpose": "development_only", "provenance": provenance,
              "train": train, "val": val, "seed": seed, "engine": engine_identity(engine,nodes),
              "selection": "priority sample, full UCI prefixes, original group reuse, val-first FEN dedup"}
    manifest = out / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Configuration changed; use a new output directory")
    if not manifest.exists():
        write_atomic(manifest, canonical(config)+"\n")
    selected = {}
    print("selecting validation positions", val, flush=True)
    selected["val"] = select(raw,groups,"val",val,seed)
    print("selected validation; selecting training positions", train, flush=True)
    selected["train"] = select(raw,groups,"train",train,seed,
                                {r["position_key"] for r in selected["val"]})
    print("selected both splits", {k:len(v) for k,v in selected.items()}, flush=True)
    if {r["game_id"] for r in selected["val"]} & {r["game_id"] for r in selected["train"]}:
        raise ValueError("Cross-split game overlap")
    with sqlite3.connect(out / "annotations.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS labels (key TEXT PRIMARY KEY, result TEXT NOT NULL)")
        summary = {}
        for split, rows in selected.items():
            keys = [sha256(canonical({"row":r,"engine":config["engine"]}).encode()).hexdigest() for r in rows]
            cached = {}
            missing = []
            for k,row in zip(keys,rows):
                hit = db.execute("SELECT result FROM labels WHERE key=?", (k,)).fetchone()
                if hit:
                    cached[k] = json.loads(hit[0])
                else:
                    missing.append((k,row))
            print("annotation", split, "cached", len(cached), "remaining", len(missing), flush=True)
            if missing:
                with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                         initializer=init_engine, initargs=(str(engine),nodes)) as pool:
                    for (k,_), result in zip(missing,pool.map(annotate,(r for _,r in missing),chunksize=8)):
                        db.execute("INSERT INTO labels VALUES (?,?)",(k,canonical(result)))
                        db.commit()
                        cached[k] = result
                        if len(cached) % 500 == 0 or len(cached) == len(rows):
                            print("annotation",split,len(cached),"/",len(rows),flush=True)
            results = [cached[k] for k in keys]
            target = out / f"{split}.jsonl"
            write_atomic(target, "".join(canonical(r)+"\n" for r in results))
            summary[split] = {"rows":len(results),"games":len({r["game_id"] for r in results}),
                              "sha256":digest(target),"mean_value":sum(r["target_value"] for r in results)/len(results),
                              "human_engine_agreement":sum(r["human_action"]==r["target_action"] for r in results)/len(results)}
            print(split, summary[split], flush=True)
    write_atomic(out / "manifest.json", canonical({"config":config,"splits":summary})+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stockfish", type=Path, required=True)
    p.add_argument("--train", type=int, default=50000)
    p.add_argument("--val", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--nodes", type=int, default=8000)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if min(a.train,a.val,a.nodes,a.workers) < 1:
        p.error("Positive counts required")
    print("resolving pinned raw dataset", REVISION, flush=True)
    if a.raw is None:
        from huggingface_hub import hf_hub_download
        a.raw = Path(hf_hub_download(SOURCE,RAW_PATH,repo_type="dataset",revision=REVISION))
    raw = verified(a.raw,RAW_SHA)
    print("raw dataset checksum verified; retrieving release", flush=True)
    archive = download_release(a.release)
    groups = recover_groups(archive)
    print("original game groups verified", {k:len(v) for k,v in groups.items()}, flush=True)
    prepare(raw,groups,a.out,a.train,a.val,a.seed,a.stockfish.resolve(strict=True),a.nodes,a.workers,
            {"dataset":SOURCE,"revision":REVISION,"raw_sha256":RAW_SHA,"release_sha256":RELEASE_SHA,
             "excluded_old_test_groups":len(groups["test"])})


if __name__ == "__main__":
    main()
