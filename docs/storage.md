# Storage and feedback (Phase 6)

Every check made through the API is saved in MongoDB (`backend/services/storage.py`), so it can be
reviewed, labelled and later used for retraining.

## Run
```
docker compose up -d                 # MongoDB on 27017 (and Redis on 6379 for later)
set HASH_SALT=<any long secret>      # PowerShell: $env:HASH_SALT="<secret>"
cd backend && uvicorn main:app --reload
```
If MongoDB is not running, the API falls back to an in-memory database and keeps working
(data is lost on restart). `GET /api/health` -> `storage.backend` shows which one is in use.

## Collections
| Collection | Key fields | Notes |
|---|---|---|
| predictions | pred_id, created_at, mode, stage, txn_id, user_hash, payee_hash, **features** (snapshot), scores, risk_level, severity, category, suggestions_shown, model_version, playbook_version, latency_ms, user_action, feedback_label | the feature snapshot is what retraining uses |
| explanations | pred_id, shap_values, base_value, graph_reasons | graph summary numbers only, no raw ids |
| feedback | pred_id, source, label, true_category, confidence, suggestion_followed, outcome | |
| entities | entity_id (hashed VPA), payers, fan_in, checks, reports, confirmed_fraud, reputation, category_counts | reputation = 1 - 0.15 x reports - 0.35 x confirmed fraud |
| raw_sms | pred_id, user_hash, sms_text, response | **deleted automatically after 7 days** (TTL index) |

## Endpoints
| Method | Path | Does |
|---|---|---|
| POST | `/api/analyze-sms`, GET `/api/analyze-txn/{txn_id}` | score and store; the response `id` is the pred_id |
| POST | `/api/feedback` | label a prediction (fraud / not_fraud, true C-type, confidence) |
| POST | `/api/report-vpa` | report a payee; its reputation drops for every user straight away |
| GET | `/api/entity/{vpa}/risk` | reputation and category history of a payee |
| PATCH | `/api/predictions/{pred_id}/action` | what the user did (cancelled, paid_anyway, ...) |
| GET | `/api/predictions/{pred_id}` | stored prediction + explanation + feedback |
| GET | `/api/history?level=&unlabelled=&category=&date_from=&date_to=&mode=` | recent checks (for history / review queue); filters in `docs/dashboard.md` |
| DELETE | `/api/users/{user_id}/data` | "delete my data" |
| GET | `/api/stats` | counts by risk level and feedback label |
| GET | `/api/trends?days=30` | per-day counts by risk level, fraud type and feedback label (dashboard) |
| GET | `/api/models` | offline model metrics from `docs/results_*` + stored predictions per model version |
| WS | `/ws/alerts` | live push of every Medium / High / Critical check |

## Privacy decisions
- User ids and VPAs are stored only as salted HMAC-SHA256 hashes; the salt (`HASH_SALT`) lives in an
  environment variable, never in the database.
- Raw SMS text is kept for 7 days only, then MongoDB deletes it; parsed fields stay.
- The payee's reputation is shown to the user as a warning but does not change the model score yet
  (the model was not trained with it). Adding it as a feature is future work.
- Deleting a user's data removes their predictions, explanations, feedback and SMS, but a payee's
  confirmed-fraud count stays, since it protects other users.
