# Real-time NIDS (FastAPI backend + live dashboard)

See **DEMO.md** for the presentation script and live-attack demo steps.

```
nids_realtime/
  nids.py          training code + feature mapping + 2-of-3 voting (your trained pipeline)
  app.py           backend: REST API, WebSocket stream, replay + live sources
  capture.py       live packets -> flows -> CIC-style features (scapy)
  static/index.html  dashboard
  models/          <- COPY YOUR TRAINED FOLDER HERE (from Colab/Drive)
```

## 1. Setup
1. Download the `models` folder that training saved (`best3.json`, `scalers.joblib`, the 3 model files) and put it inside `nids_realtime/`.
2. Use the same scikit-learn version as Colab, or the models may not load. In Colab run `import sklearn; print(sklearn.__version__)`, then locally `pip install scikit-learn==<that version>`.
3. `pip install -r requirements.txt` (add `tensorflow` only if NeuralNet_MLP is in your best 3).

## 2. Run
```
uvicorn app:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000

## 3. Test in real time (3 ways)
**A. Replay (no admin rights needed, best for the demo).** Source = "Replay a dataset file", give the path of a UNSW parquet/CSV or CIC CSV file, press Start. Flows stream live, and because the file has labels the dashboard shows live accuracy and attacks caught.

**B. Live capture.** Source = "Capture live traffic". Needs Administrator/root, plus Npcap on Windows. Pick your adapter from the interface list, press Start, then press **Calibrate to this network** while browsing normally. Browse the web, ping, download files and watch the flows appear. Only capture and test on your own machine or a lab network you own.

**C. API.** Send flows from any program:
```
curl -X POST http://127.0.0.1:8000/api/predict -H "Content-Type: application/json" \
  -d "[{\"flow duration\":120000,\"total fwd packets\":3,\"total backward packets\":2,\"total length of fwd packets\":100,\"total length of bwd packets\":500}]"
```
Columns can be CIC-style or UNSW-style (auto-detected). Missing columns are filled with 0.

## Notes (put these in your report)
- A flow is MALICIOUS when 2 of the 3 saved models say malicious.
- Models were trained on CIC-IDS2017 flows. The live capture rebuilds similar flow features itself, so it is an approximation of CICFlowMeter. Expect some false alarms on live traffic, and the cross-dataset UNSW scores were weak, so say this honestly.
- Live flows are emitted when a flow ends (FIN/RST), after 5 s idle, or after 15 s active, so alerts appear a few seconds after the traffic.

## Training with UNSW fine-tuning (nids.py, run in Colab)
- `FINE_TUNE = True` (default): models are pre-trained on CIC-IDS2017, then fine-tuned on the UNSW **training** split and evaluated on the official UNSW **testing** split. The UNSW folder must contain both files; their names must contain `train` and `test`.
- Neural net: real fine-tuning (low learning rate, up to 150 epochs, with a small CIC replay to avoid forgetting). Tree models and logistic regression cannot be fine-tuned step by step, so they are re-fit on CIC + UNSW with UNSW rows weighted by `UNSW_TRAIN_WEIGHT`.
- `FINE_TUNE = False`: pure cross-dataset test (CIC only, no UNSW training).
- The results table shows UNSW balanced accuracy BEFORE and AFTER fine-tuning, and the CIC score, so you can show the improvement and that CIC performance is kept.
- After retraining, copy the new `models/` folder to your PC (live CIC-style traffic still works: UNSW-only features are set to 0 for it).
