# Storage and feedback (Phase 6)

Every check made through the API is saved in MongoDB (`backend/services/storage.py`), so it can be
reviewed, labelled and later used for retraining.

## Run
MongoDB Community 9.0 is installed on the laptop as the Windows service `MongoDB` (port 27017, starts with Windows):
```powershell
winget install --id MongoDB.Server -e      # once
Get-Service MongoDB                        # should be Running
$env:HASH_SALT="<any long secret>"
cd backend; ..\venv312\Scripts\python.exe -m uvicorn main:app --port 8000
```
Docker alternative: `docker compose up -d` (MongoDB 7.0 and Redis 7.4); stop the service first, both use 27017.
Database name `upi_fraud` (`MONGO_DB`), server `MONGO_URL`.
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
| PATCH / POST | `/api/predictions/{pred_id}/action` | what the user did (cancelled, paid_anyway, ...); own checks only |
| GET | `/api/predictions/{pred_id}` | stored prediction + explanation + feedback |
| GET | `/api/history?level=&unlabelled=&category=&date_from=&date_to=&mode=` | recent checks (for history / review queue); filters in `docs/dashboard.md` |
| DELETE | `/api/users/{user_id}/data` | delete a dataset user's data (admin); a signed-in user deletes their own account and data with `DELETE /api/auth/me` |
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

## Accounts (added 11 Dec 2026, `backend/services/auth.py`)
Same database, three more collections:

| Collection | Fields | Notes |
|---|---|---|
| `users` | account_id, email (unique), name, password_hash, role, upi_user_id, device_id, active, created_at, last_login | password as Argon2id hash only |
| `sessions` | token_hash, account_id, created_at, expires_at, client | token as SHA-256 only; TTL index on expires_at |
| `login_attempts` | email, created_at | TTL 15 min; 5 failures lock the email for 15 min |

Every check in `predictions` (and its `raw_sms`) now stores `account_id`. Users see only their own checks
(`GET /api/history`, `/api/history/{id}`, feedback, actions); analysts and admins see all. `DELETE /api/auth/me`
removes the account, its sessions and every check, explanation, feedback and SMS stored for it.
Endpoints: `POST /api/auth/register`, `/login`, `/logout`, `/password`; `GET/PATCH /api/auth/me`;
`GET /api/admin/users`, `PATCH /api/admin/users/{id}`. The live alerts WebSocket takes the token as `?token=`.

