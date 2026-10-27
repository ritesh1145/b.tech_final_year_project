# Graph evidence speed-up and edge-importance cost (27 Oct 2026)

Tasks 1 and 2 from the 27 Oct status report (Pareekshit). Graph evidence was the slowest stage of a
full-context check (15 ms mean in `docs/results_latency.md`) because `build_evidence()` filtered the whole
transaction table on every request.

## 1. Indexed graph evidence - same output, ~35x faster
`ml/graph/evidence.py` now has `EventIndex`: built once when the API starts, it keeps the row positions of every
payee, device and user in time order. A check finds "earlier rows of this payee / device / user" by binary search
and computes the few counts with numpy, instead of filtering 15,000-30,000 rows with pandas.
The old pandas version stays as `build_evidence()` (the reference), and `backend/services/graph_service.py` uses
`EventIndex.build()`.

Check: `python ml/evaluation/evidence_parity.py` (add `UPI_CONFIG=config_v3.yaml` for v3) builds the evidence both
ways for every test-period transaction and fails if any output differs.

| dataset | test txns | identical | index build | full scan mean / p95 | indexed mean / p95 |
|---|---|---|---|---|---|
| v2 (15,000 rows) | 2,419 | 2,419 | 0.14 s | 28.9 / 37.1 ms | **0.88 / 2.28 ms** |
| v3 (30,000 rows) | 4,998 | 4,998 | 0.27 s | 45.6 / 56.9 ms | **1.08 / 3.40 ms** |

Target from the report (<= 3 ms mean) is met. Machine: this laptop (4 CPUs, Windows 10, Python 3.12, venv312);
the full scan is slower here than on the machine in `results_latency.md` (15 ms), so compare within a row.

**One deliberate change.** When two accounts have exactly the same timestamp (e.g. two people paid `swiggy@icici` at
14:33:36), the old code listed them in whatever order pandas' quicksort produced, which is not defined for ties.
Both versions now list equal times in id order (`kind="stable"`). Against the old committed code this changes the
order of tied items in 4 of 2,419 (v2) and 17 of 4,998 (v3) test checks, and in 1 / 3 of them which tied payee is
shown at the "top 5" cut-off; the summary numbers and the plain-language notes are identical on every transaction.

## 2. GraphSAGE edge importance in the API
`ml/graph/edge_importance.py` (gradient saliency on edge masks, guide 8.6) is now in the repo, and `torch`,
`torch_geometric`, `pyyaml` and `redis` are in `requirements.txt`. The backend turns importance on when torch and
`graphsage.pt` are present. 300 random test-period checks, v2 model, one at a time:

| graph stage of `/api/analyze-txn` | mean | p50 | p95 | max |
|---|---|---|---|---|
| evidence only (indexed) | 0.8 ms | 0.6 ms | 2.1 ms | 4.1 ms |
| evidence + edge importance | 37.0 ms | 29.3 ms | 79.0 ms | 340 ms |

One-off cost: importing torch at API start-up and ~0.8 s for the first importance call (loads the graph and model).

**Decision.** With the full-context stage sum at ~37 ms p95 (`results_latency.md`), adding importance gives roughly
80-120 ms p95 for a single check, still under the 200 ms target, so it stays **on by default**. It roughly doubles the
CPU time per full-context check, so under load one worker saturates at about half the request rate measured in
`results_latency.md`. Set `GRAPH_IMPORTANCE=0` before starting uvicorn to turn it off; `/api/health` then reports
`graph_importance: false` with the reason in `graph_importance_error`. That field also shows the import error if
torch is installed but broken (before, a failed import silently turned importance off).

To do after merging upstream `main` (Aditi's `latency_test.py` is not on this branch yet): re-run
`python ml/evaluation/latency_test.py` with importance on and off and update `docs/results_latency.md`.
