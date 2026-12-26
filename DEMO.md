# Demo guide for your presentation

## 1. What to say (60 seconds)
"This is a network intrusion detection system. It captures live packets from the network card, groups them into flows, and extracts 13 flow features. Three machine-learning models (chosen as the best of six, trained on CIC-IDS2017 and validated on UNSW-NB15) each vote on every flow. If at least 2 of 3 vote malicious, the flow is flagged, an alert is shown and saved to a database."

Pipeline: `network card -> scapy -> flow builder -> 13 features -> 3 models -> 2-of-3 vote -> dashboard + alert database`

## 2. Setup before the demo (do this the day before)
1. Run as Administrator/root with Npcap installed (Windows). Start: `uvicorn app:app --host 127.0.0.1 --port 8000`
2. Open http://127.0.0.1:8000, choose **Capture live traffic**, pick your Wi-Fi/Ethernet adapter (the one with your IP), press **Start**.
3. Press **Calibrate to this network** and browse YouTube/Google for 60 s. This teaches the system what normal traffic looks like on this network (no labels needed). It is saved, so you only repeat it on a new network.
4. You need a second device on the same network as the "attacker": a second laptop, a Kali/Ubuntu VM in bridged mode, or a phone with an nmap app. Own devices only.

## 3. Live demo script (5 minutes)
1. **Normal traffic.** Browse a website. Show the flows appearing in green/benign, the 3 model dots per flow, and the chart.
2. **Attack.** From the second device run a port scan against your laptop's IP:
   `nmap -sS -p 1-1000 <your-laptop-ip>`
   (CIC-IDS2017 contains this attack type, PortScan.) Watch the red banner, the sound alert, the malicious flows, and the scanner's IP rising to the top of "Most suspicious sources".
3. **Evidence.** Open http://127.0.0.1:8000/api/alerts to show the saved alert log (source, destination, port, time).
4. **Explain voting.** Point at a flow where only 1 of 3 models flagged it and say it was NOT raised as an alert; that is how the 2-of-3 rule reduces false alarms.

## 4. Be honest and prepare for questions
- Rehearse the attack at least twice. Detection of real traffic is not guaranteed because the models were trained on a 2017 lab dataset; calibration helps, but some false alarms or missed attacks can still happen. Say this yourself before you are asked.
- Cross-dataset (CIC to UNSW) results were weak: this is domain shift, a known research problem. Show the results table and explain it.
- Fallback if live detection is weak on the day: use **Replay a dataset file** with a CIC attack file. Tell the audience it is a replay.
- Likely questions: Why 2 of 3? (majority vote reduces single-model errors.) Why class weights? (benign traffic is about 80% of CIC.) Why calibrate? (different networks have different normal traffic.) Future work: more datasets, CICFlowMeter-exact features, auto-blocking the source IP, e-mail/Telegram alerts.

## 5. Artificial attack test (no network attack needed)
With the server running (the dashboard open in the browser):
```
python test_attacks.py --file "C:\path\CICIDS2017_merged.csv" --n 40
python test_attacks.py --synthetic
```
`--file` sends real attack and normal flows from the CIC file one by one, `--synthetic` sends hand-made attack-like flows. Watch the red banner, "Most suspicious sources" (10.9.9.9 is the fake attacker) and the live table. The script prints how many attacks were caught and how many normal flows were wrongly flagged. Use `--file` for the demo: `--synthetic` is only an approximation and may not be caught.
