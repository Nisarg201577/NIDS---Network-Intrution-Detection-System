"""Send ARTIFICIAL attack + normal flows to your running NIDS server and see if they are caught.
Nothing touches your network: it only posts JSON to http://127.0.0.1:8000.
Keep the dashboard open (Replay/Live source can be stopped) to watch alerts appear.

  python test_attacks.py --file "C:\\path\\CICIDS2017_merged.csv" --n 40     (real attack rows from CIC)
  python test_attacks.py --synthetic                                         (hand-made attack-like flows)
"""
import argparse, json, time, random, urllib.request
import numpy as np
import nids

ATTACKER, VICTIM, USER = "10.9.9.9", "192.168.1.10", "192.168.1.20"


def post(flows, url):
    req = urllib.request.Request(url + "/api/predict", json.dumps(flows).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())


def from_file(path, n):
    """Pick n real attack rows and n normal rows from a CIC file."""
    att, ben = [], []
    for chunk in nids.iter_chunks(path, 20000):
        chunk.columns = chunk.columns.astype(str).str.strip().str.lower()
        y = nids.get_labels(chunk, "cic").values
        chunk = chunk.replace([np.inf, -np.inf], np.nan).fillna(0)
        for lab, store in ((1, att), (0, ben)):
            rows = chunk[y == lab].sample(min(n, int((y == lab).sum())), random_state=1) if (y == lab).any() else chunk.iloc[:0]
            store += rows.to_dict("records")
        if len(att) >= n and len(ben) >= n:
            break
    out = []
    for lab, rows in ((1, att[:n]), (0, ben[:n])):
        for r in rows:
            r.pop("label", None)
            r.update(_label=lab, src=ATTACKER if lab else USER, sport=random.randint(30000, 60000),
                     dst=VICTIM, dport=random.choice([22, 80, 443]) if lab else 443, proto="TEST")
            out.append(r)
    random.shuffle(out)
    return out


def synthetic(n):
    out = []
    for _ in range(n):   # port-scan like: tiny flows, 1-2 packets, no payload, huge packet rate
        d = random.uniform(20, 400)
        out.append({"flow duration": d, "total fwd packets": random.randint(1, 2), "total backward packets": random.randint(0, 1),
                    "total length of fwd packets": 0, "total length of bwd packets": 0, "flow bytes/s": 0,
                    "flow packets/s": 2e6 / d, "fwd packet length mean": 0, "bwd packet length mean": 0,
                    "fwd iat mean": d, "bwd iat mean": 0, "_label": 1, "src": ATTACKER, "sport": 40000,
                    "dst": VICTIM, "dport": random.randint(1, 1024), "proto": "TEST"})
        out.append({"flow duration": random.uniform(5e5, 5e6), "total fwd packets": random.randint(5, 40),   # normal browsing like
                    "total backward packets": random.randint(5, 60), "total length of fwd packets": random.randint(400, 3000),
                    "total length of bwd packets": random.randint(5000, 90000), "flow bytes/s": random.uniform(2e3, 3e5),
                    "flow packets/s": random.uniform(10, 120), "fwd packet length mean": random.uniform(40, 200),
                    "bwd packet length mean": random.uniform(300, 1200), "fwd iat mean": random.uniform(1e4, 2e5),
                    "bwd iat mean": random.uniform(1e4, 2e5), "_label": 0, "src": USER, "sport": random.randint(30000, 60000),
                    "dst": VICTIM, "dport": 443, "proto": "TEST"})
    random.shuffle(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file"); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--delay", type=float, default=0.15)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    a = ap.parse_args()
    flows = from_file(a.file, a.n) if a.file else synthetic(a.n)
    tp = fn = fp = tn = 0
    for f in flows:
        r = post([f], a.url)[0]
        mal, lab = r["verdict"] == "MALICIOUS", f["_label"]
        tp += mal and lab; fn += (not mal) and lab; fp += mal and not lab; tn += (not mal) and not lab
        print(f"{'ATTACK' if lab else 'normal':7} -> {r['verdict']:9} votes {r['n_mal']}/3 {'ok' if mal == bool(lab) else 'WRONG'}")
        time.sleep(a.delay)
    print(f"\nAttacks caught: {tp}/{tp+fn}   False alarms on normal flows: {fp}/{fp+tn}")
