"""Real-time NIDS backend.   Run:  uvicorn app:app --host 127.0.0.1 --port 8000
Models are loaded from ./models (set NIDS_MODEL_DIR to change)."""
import os, json, time, queue, threading, asyncio, sqlite3
from collections import Counter, deque
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

import nids

HERE = os.path.dirname(os.path.abspath(__file__))
nids.MODEL_DIR = os.environ.get("NIDS_MODEL_DIR", os.path.join(HERE, "models"))
PORT = int(os.environ.get("PORT", 8000))

Q = queue.Queue(maxsize=300)
CLIENTS, RECENT = set(), deque(maxlen=200)
ENS, ST, LOCK = {}, {}, threading.Lock()
SRC = {"mode": None, "stop": threading.Event(), "cap": None}
LOOP, DB = None, None
CAL = {"on": False, "rows": []}


def reset_stats():
    ST.clear()
    ST.update(total=0, malicious=0, per_model={n: 0 for n in ENS.get("names", [])},
              tp=0, fp=0, tn=0, fn=0, labeled=0, by_src=Counter())
    RECENT.clear()


def snapshot():
    s = dict(ST)
    s["per_model"] = dict(ST["per_model"])
    s["by_src"] = ST["by_src"].most_common(5)
    s["source"] = SRC["mode"]
    return s


# ---------------------------------------------------------------- websocket push
async def _send(msg):
    for ws in list(CLIENTS):
        try:
            await ws.send_json(msg)
        except Exception:
            CLIENTS.discard(ws)


def push(msg):
    if LOOP is not None:
        asyncio.run_coroutine_threadsafe(_send(msg), LOOP)


# ---------------------------------------------------------------- core: classify + broadcast
def process(df, metas):
    scalers = ENS["scalers"]
    if SRC["mode"] == "live" and "live" in scalers:       # calibrated to this network
        scalers = dict(scalers, cic=scalers["live"])
    with LOCK:
        res = nids.ensemble_predict(df.reset_index(drop=True), ENS["names"], ENS["models"], scalers)
        events = []
        for i, m in enumerate(metas):
            votes = {n: int(res.at[i, n]) for n in ENS["names"]}
            n_mal = int(res.at[i, "votes_malicious"])
            ev = dict(m, t=round(time.time(), 3), votes=votes, n_mal=n_mal, malicious=n_mal >= 2)
            ST["total"] += 1
            ST["malicious"] += int(ev["malicious"])
            for n, v in votes.items():
                ST["per_model"][n] += v
            lab = m.get("label")
            if lab is not None:
                ST["labeled"] += 1
                key = ("tp" if ev["malicious"] else "fn") if lab == 1 else ("fp" if ev["malicious"] else "tn")
                ST[key] += 1
            if ev["malicious"] and "dport" in m and DB is not None:   # real network alert -> log it
                ST["by_src"][m["src"]] += 1
                DB.execute("INSERT INTO alerts VALUES (?,?,?,?,?,?,?,?)",
                           (ev["t"], m["src"], m.get("sport", 0), m.get("dst", ""), m["dport"], m.get("proto", ""),
                            n_mal, json.dumps(votes)))
            RECENT.append(ev)
            events.append(ev)
        if DB is not None:
            DB.commit()
    push({"type": "batch", "events": events, "stats": snapshot()})
    return events


def predictor_loop():
    while True:
        try:
            items = [Q.get()]
            t0 = time.time()
            while time.time() - t0 < 0.2 and len(items) < 60:
                try:
                    items.append(Q.get(timeout=0.05))
                except queue.Empty:
                    break
            df = pd.concat([i[0] for i in items], ignore_index=True)
            process(df, [m for i in items for m in i[1]])
        except Exception as e:                      # never let the thread die
            print("[predictor] error:", repr(e))


def put(item, stop):
    while not stop.is_set():
        try:
            Q.put(item, timeout=0.5)
            return
        except queue.Full:
            pass


# ---------------------------------------------------------------- sources
def replay_worker(path, rate, stop):
    """Replays a dataset file/folder (CIC or UNSW) as a live stream. Labels are used only to
    show live accuracy on the dashboard; the models never see them."""
    rate = max(1, int(rate))
    step, n = max(1, rate // 5), 0
    files = nids.find_files(path)
    while not stop.is_set() and files:
        for f in files:
            for chunk in nids.iter_chunks(f, 5000):
                chunk.columns = chunk.columns.astype(str).str.strip().str.lower()
                schema = nids.detect_schema(chunk.columns)
                try:
                    labels = np.asarray(nids.get_labels(chunk, schema).values, dtype=object)
                except Exception:
                    labels = np.array([None] * len(chunk), dtype=object)
                perm = np.random.permutation(len(chunk))       # mix attack/benign rows
                chunk, labels = chunk.iloc[perm].reset_index(drop=True), labels[perm]
                for s in range(0, len(chunk), step):
                    if stop.is_set():
                        return
                    piece = chunk.iloc[s:s + step]
                    metas = [dict(id=n + j, src="replay", label=None if labels[s + j] is None
                                  else int(labels[s + j])) for j in range(len(piece))]
                    put((piece, metas), stop)
                    n += len(piece)
                    time.sleep(len(piece) / rate)


def stop_source():
    SRC["stop"].set()
    if SRC["cap"] is not None:
        SRC["cap"].stop()
    SRC.update(mode=None, cap=None)


# ---------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app):
    global LOOP, DB
    LOOP = asyncio.get_running_loop()
    try:
        names, models, scalers = nids.load_ensemble()
    except Exception as e:
        raise RuntimeError(f"Could not load models from {nids.MODEL_DIR}. Copy your trained "
                           f"'models' folder next to app.py (needs best3.json, scalers.joblib "
                           f"and the model files). Error: {e}")
    live_sc = os.path.join(nids.MODEL_DIR, "scaler_live.joblib")
    if os.path.exists(live_sc):
        scalers["live"] = joblib.load(live_sc)
        print("Loaded saved network calibration (scaler_live.joblib)")
    ENS.update(names=names, models=models, scalers=scalers)
    DB = sqlite3.connect(os.path.join(HERE, "alerts.db"), check_same_thread=False)
    DB.execute("CREATE TABLE IF NOT EXISTS alerts(ts REAL, src TEXT, sport INT, dst TEXT, "
               "dport INT, proto TEXT, votes INT, detail TEXT)")
    reset_stats()
    threading.Thread(target=predictor_loop, daemon=True).start()
    print("Loaded models:", names)
    yield
    stop_source()


app = FastAPI(title="Real-time NIDS", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/api/status")
def status():
    return {"models": ENS["names"], "source": SRC["mode"], "stats": snapshot()}


@app.post("/api/start")
def start(cfg: dict = Body(...)):
    stop_source()
    while not Q.empty():
        Q.get_nowait()
    reset_stats()
    SRC["stop"] = threading.Event()
    mode = cfg.get("mode")
    if mode == "replay":
        path = cfg.get("path", "")
        if not path or not nids.find_files(path):
            raise HTTPException(400, f"No CSV/Parquet file found at '{path}' (path on the server machine).")
        threading.Thread(target=replay_worker, args=(path, cfg.get("rate", 50), SRC["stop"]),
                         daemon=True).start()
    elif mode == "live":
        try:
            from capture import FlowBuilder
            cap = FlowBuilder(lambda row, meta: _emit_live(row, meta), exclude_port=PORT)
            cap.start(iface=cfg.get("iface") or None)
        except Exception as e:
            raise HTTPException(400, f"Live capture failed: {e}")
        SRC["cap"] = cap
    else:
        raise HTTPException(400, "mode must be 'replay' or 'live'")
    SRC["mode"] = mode
    return {"started": mode}


def _emit_live(row, meta):
    if CAL["on"]:
        CAL["rows"].append(row)
    try:
        Q.put_nowait((pd.DataFrame([row]), [meta]))
    except queue.Full:
        pass                                          # drop under overload


@app.post("/api/stop")
def stop():
    stop_source()
    return {"stopped": True}


@app.post("/api/predict")
def api_predict(flows: list[dict] = Body(...)):
    """Classify flows sent by any client. Each flow = dict with CIC- or UNSW-style columns."""
    if not flows:
        return []
    metas = []
    for i, f in enumerate(flows):                    # optional extras: src, sport, dst, dport, proto, _label
        m = dict(id=i, src="api", label=f.get("_label"))
        m.update({k: f[k] for k in ("src", "sport", "dst", "dport", "proto") if k in f})
        metas.append(m)
    events = process(pd.DataFrame(flows), metas)
    return [dict(verdict="MALICIOUS" if e["malicious"] else "BENIGN", votes=e["votes"],
                 n_mal=e["n_mal"]) for e in events]


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    CLIENTS.add(ws)
    await ws.send_json({"type": "hello", "names": ENS["names"], "recent": list(RECENT)[-100:],
                        "stats": snapshot()})
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        CLIENTS.discard(ws)


@app.get("/api/interfaces")
def interfaces():
    try:
        from scapy.all import conf
        out = [dict(name=i.name, description=getattr(i, "description", "") or i.name,
                    ip=getattr(i, "ip", "") or "") for i in conf.ifaces.values()]
        return sorted(out, key=lambda x: not x["ip"])
    except Exception:
        return []


@app.post("/api/calibrate")
def calibrate(cfg: dict = Body(default={})):
    """Learn what NORMAL traffic on this network looks like (no labels needed)."""
    if SRC["mode"] != "live":
        raise HTTPException(400, "Start live capture first, then calibrate while using the network normally.")
    if CAL["on"]:
        raise HTTPException(400, "Calibration is already running.")
    secs = int(cfg.get("seconds", 60))
    CAL.update(on=True, rows=[])
    threading.Thread(target=_calibrate, args=(secs,), daemon=True).start()
    return {"calibrating": secs}


def _calibrate(secs):
    time.sleep(secs)
    CAL["on"] = False
    rows = CAL["rows"]
    if len(rows) < 30:
        push({"type": "info", "error": True, "text": f"Calibration failed: only {len(rows)} flows seen. "
              "Browse or stream for a minute, then try again."})
        return
    from sklearn.preprocessing import StandardScaler
    X = nids.log_squash(nids.to_common(pd.DataFrame(rows), "cic").values)
    sc = StandardScaler().fit(X)
    ENS["scalers"]["live"] = sc
    joblib.dump(sc, os.path.join(nids.MODEL_DIR, "scaler_live.joblib"))
    push({"type": "info", "text": f"Calibrated on {len(rows)} normal flows. Detection now tuned to this network."})


@app.get("/api/alerts")
def alerts(limit: int = 100):
    with LOCK:
        cur = DB.execute("SELECT ts,src,sport,dst,dport,proto,votes FROM alerts ORDER BY ts DESC LIMIT ?", (limit,))
        return [dict(zip(("time", "src", "sport", "dst", "dport", "proto", "votes"), r)) for r in cur]
