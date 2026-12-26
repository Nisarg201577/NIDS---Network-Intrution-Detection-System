"""Live packet capture -> bidirectional flows -> CIC-style feature rows.
Needs Administrator/root (and Npcap on Windows). Uses scapy."""
import time, threading
from scapy.all import AsyncSniffer, IP, TCP, UDP


class FlowBuilder:
    def __init__(self, emit, idle=5.0, active=15.0, exclude_port=None):
        self.emit, self.idle, self.active = emit, idle, active
        self.exclude_port = exclude_port        # ignore our own dashboard traffic
        self.flows, self.closed, self.lock = {}, {}, threading.Lock()
        self.sniffer, self.alive = None, False

    # ---- packet handler -------------------------------------------------
    def on_packet(self, pkt):
        if IP not in pkt:
            return
        ip = pkt[IP]
        l4 = pkt[TCP] if TCP in pkt else (pkt[UDP] if UDP in pkt else None)
        sp, dp = (l4.sport, l4.dport) if l4 is not None else (0, 0)
        if self.exclude_port in (sp, dp):
            return
        a, b = (ip.src, sp), (ip.dst, dp)
        key = (ip.proto,) + ((a, b) if a <= b else (b, a))
        now = float(pkt.time)
        size = len(l4.payload) if l4 is not None else len(ip.payload)
        done = None
        with self.lock:
            ct = self.closed.get(key)
            if ct is not None and now - ct < 3:       # leftover ACK/FIN of a finished flow
                return
            f = self.flows.get(key)
            if f is None:
                f = self.flows[key] = dict(src=ip.src, dst=ip.dst, sport=sp, dport=dp,
                                           proto=ip.proto, start=now, last=now, n=[0, 0],
                                           b=[0, 0], lt=[None, None], iat=[0.0, 0.0], win=[-1, -1])
            d = 0 if (ip.src, sp) == (f["src"], f["sport"]) else 1
            f["n"][d] += 1
            f["b"][d] += size
            if f["lt"][d] is not None:
                f["iat"][d] += now - f["lt"][d]
            f["lt"][d] = now
            f["last"] = now
            if f["win"][d] == -1 and TCP in pkt:
                f["win"][d] = int(pkt[TCP].window)
            if TCP in pkt and int(pkt[TCP].flags) & 0x05:      # FIN or RST ends the flow
                done = self.flows.pop(key)
                self.closed[key] = now
        if done:
            self._emit(done)

    # ---- flow -> feature row (same column names as CIC-IDS2017) --------
    def _emit(self, f):
        dur = f["last"] - f["start"]
        n0, n1, b0, b1 = f["n"][0], f["n"][1], f["b"][0], f["b"][1]
        row = {
            "flow duration": dur * 1e6,
            "total fwd packets": n0, "total backward packets": n1,
            "total length of fwd packets": b0, "total length of bwd packets": b1,
            "flow bytes/s": (b0 + b1) / dur if dur > 0 else 0,
            "flow packets/s": (n0 + n1) / dur if dur > 0 else 0,
            "fwd packet length mean": b0 / n0 if n0 else 0,
            "bwd packet length mean": b1 / n1 if n1 else 0,
            "fwd iat mean": f["iat"][0] / (n0 - 1) * 1e6 if n0 > 1 else 0,
            "bwd iat mean": f["iat"][1] / (n1 - 1) * 1e6 if n1 > 1 else 0,
            "init_win_bytes_forward": f["win"][0], "init_win_bytes_backward": f["win"][1],
        }
        meta = dict(src=f["src"], sport=f["sport"], dst=f["dst"], dport=f["dport"],
                    proto={6: "TCP", 17: "UDP"}.get(f["proto"], str(f["proto"])), label=None)
        self.emit(row, meta)

    def flush_all(self):
        with self.lock:
            old, self.flows = list(self.flows.values()), {}
        for f in old:
            self._emit(f)

    def _sweeper(self):
        while self.alive:
            time.sleep(1)
            now, expired = time.time(), []
            with self.lock:
                for k, t in list(self.closed.items()):
                    if time.time() - t > 10:
                        del self.closed[k]
                for k, f in list(self.flows.items()):
                    if now - f["last"] > self.idle or f["last"] - f["start"] > self.active:
                        expired.append(self.flows.pop(k))
            for f in expired:
                self._emit(f)

    # ---- control ---------------------------------------------------------
    def start(self, iface=None):
        self.alive = True
        self.sniffer = AsyncSniffer(iface=iface or None, prn=self.on_packet, store=False)
        self.sniffer.start()
        threading.Thread(target=self._sweeper, daemon=True).start()
        time.sleep(0.6)
        if not (self.sniffer.running and self.sniffer.thread.is_alive()):
            self.alive = False
            raise RuntimeError("Capture did not start. Run as Administrator/root, install Npcap "
                               "(Windows), and check the interface name.")

    def stop(self):
        self.alive = False
        try:
            if self.sniffer is not None and self.sniffer.running:
                self.sniffer.stop()
        except Exception:
            pass
        self.flush_all()
