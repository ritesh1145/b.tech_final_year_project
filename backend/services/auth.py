"""
auth.py - user accounts, sign-in sessions and roles, stored in the same MongoDB as every check.

Collections (in storage.DB)
  users           account_id, email (unique), name, password_hash (Argon2id), role, upi_user_id, device_id,
                  active, created_at, last_login
  sessions        token_hash (SHA-256 of the sign-in token), account_id, created_at, expires_at (TTL index),
                  client - the token itself is never stored, so a copy of the database cannot sign anyone in
  login_attempts  email, created_at (TTL 15 min) - failed sign-ins, for the lockout

Roles
  user     checks payments and SMS, sees and labels only their own checks, reports payees
  analyst  also sees every check: live alerts, review queue, graph view, trends, replays
  admin    also manages accounts (role, active)
The first account ever created becomes admin; later sign-ups are users. An admin promotes analysts.

Config (environment variables)
  AUTH            "on" (default) or "off" (no sign-in; for the offline experiment scripts)
  SESSION_DAYS    how long a sign-in lasts, default 30
"""
import hashlib
import os
import re
import secrets
import uuid
from datetime import timedelta
from typing import Optional

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import Depends, Header, HTTPException, Query

from services import storage

ENABLED = os.environ.get("AUTH", "on").lower() not in ("off", "0", "false", "no")
SESSION_DAYS = int(os.environ.get("SESSION_DAYS", "30"))
ROLES = ("user", "analyst", "admin")
RANK = {r: i for i, r in enumerate(ROLES)}
MAX_FAILED = 5                                       # failed sign-ins per email ...
LOCK_MINUTES = 15                                    # ... within this window lock the account for the window
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

_ph = PasswordHasher()                               # Argon2id with the library's recommended cost
DB = storage.DB


def setup():
    DB.users.create_index("account_id", unique=True)
    DB.users.create_index("email", unique=True)
    DB.sessions.create_index("token_hash", unique=True)
    DB.sessions.create_index("account_id")
    DB.sessions.create_index("expires_at", expireAfterSeconds=0)              # expired sessions removed
    DB.login_attempts.create_index("created_at", expireAfterSeconds=LOCK_MINUTES * 60)
    DB.login_attempts.create_index("email")


setup()


# ---------------- helpers ----------------
def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def public(u: dict) -> dict:
    """What the API returns about an account (never the password hash)."""
    return {"account_id": u["account_id"], "email": u["email"], "name": u.get("name") or "",
            "role": u["role"], "upi_user_id": u.get("upi_user_id") or "", "device_id": u.get("device_id") or "",
            "active": u.get("active", True),
            "created_at": u["created_at"].isoformat() if u.get("created_at") else None,
            "last_login": u["last_login"].isoformat() if u.get("last_login") else None}


def _check_password(pw: str):
    if len(pw) < 8 or not re.search(r"[A-Za-z]", pw) or not re.search(r"\d", pw):
        raise HTTPException(400, "Password must have at least 8 characters, with letters and numbers.")


def _new_session(account_id: str, client: Optional[str]) -> dict:
    token = secrets.token_urlsafe(32)
    t = storage.now()
    exp = t + timedelta(days=SESSION_DAYS)
    DB.sessions.insert_one({"token_hash": _token_hash(token), "account_id": account_id, "created_at": t,
                            "expires_at": exp, "client": (client or "")[:40]})
    return {"token": token, "expires_at": exp.isoformat()}


# ---------------- accounts ----------------
def register(email: str, password: str, name: str = "", upi_user_id: str = "", device_id: str = "",
             client: Optional[str] = None) -> dict:
    email = email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(400, "Enter a valid email address.")
    _check_password(password)
    if DB.users.find_one({"email": email}):
        raise HTTPException(409, "An account with this email already exists. Sign in instead.")
    first = DB.users.count_documents({}) == 0
    u = {"account_id": "A" + uuid.uuid4().hex[:11], "email": email, "name": name.strip()[:60],
         "password_hash": _ph.hash(password), "role": "admin" if first else "user",
         "upi_user_id": upi_user_id.strip()[:20], "device_id": device_id.strip()[:20],
         "active": True, "created_at": storage.now(), "last_login": storage.now()}
    DB.users.insert_one(dict(u))
    return {"user": public(u), **_new_session(u["account_id"], client)}


def login(email: str, password: str, client: Optional[str] = None) -> dict:
    email = email.strip().lower()
    since = storage.now() - timedelta(minutes=LOCK_MINUTES)
    if DB.login_attempts.count_documents({"email": email, "created_at": {"$gte": since}}) >= MAX_FAILED:
        raise HTTPException(429, f"Too many wrong passwords. Try again in {LOCK_MINUTES} minutes.")
    u = DB.users.find_one({"email": email})
    ok = False
    if u:
        try:
            ok = _ph.verify(u["password_hash"], password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            ok = False
    if not ok:
        DB.login_attempts.insert_one({"email": email, "created_at": storage.now()})
        raise HTTPException(401, "Wrong email or password.")
    if not u.get("active", True):
        raise HTTPException(403, "This account is disabled. Ask an admin.")
    DB.login_attempts.delete_many({"email": email})
    upd = {"last_login": storage.now()}
    if _ph.check_needs_rehash(u["password_hash"]):
        upd["password_hash"] = _ph.hash(password)
    DB.users.update_one({"account_id": u["account_id"]}, {"$set": upd})
    u.update(upd)
    return {"user": public(u), **_new_session(u["account_id"], client)}


def logout(token: str):
    DB.sessions.delete_one({"token_hash": _token_hash(token)})


def update_profile(u: dict, name=None, upi_user_id=None, device_id=None) -> dict:
    upd = {k: v.strip()[:60 if k == "name" else 20] for k, v in
           (("name", name), ("upi_user_id", upi_user_id), ("device_id", device_id)) if v is not None}
    if upd:
        DB.users.update_one({"account_id": u["account_id"]}, {"$set": upd})
        u.update(upd)
    return public(u)


def change_password(u: dict, old: str, new: str, keep_token: str):
    try:
        _ph.verify(u["password_hash"], old)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        raise HTTPException(401, "The current password is wrong.")
    _check_password(new)
    DB.users.update_one({"account_id": u["account_id"]}, {"$set": {"password_hash": _ph.hash(new)}})
    # sign out every other device
    DB.sessions.delete_many({"account_id": u["account_id"], "token_hash": {"$ne": _token_hash(keep_token)}})


def delete_account(u: dict) -> dict:
    removed = storage.delete_account_data(u["account_id"], u.get("upi_user_id"))
    DB.sessions.delete_many({"account_id": u["account_id"]})
    DB.users.delete_one({"account_id": u["account_id"]})
    return removed


def list_users() -> list:
    return [public(u) for u in DB.users.find({}, {"_id": 0}).sort("created_at", 1)]


def admin_update(account_id: str, role: Optional[str], active: Optional[bool], me: dict) -> dict:
    u = DB.users.find_one({"account_id": account_id})
    if not u:
        raise HTTPException(404, "No such account")
    if account_id == me["account_id"] and (role not in (None, "admin") or active is False):
        raise HTTPException(400, "You cannot remove your own admin rights or disable yourself.")
    upd = {}
    if role is not None:
        if role not in ROLES:
            raise HTTPException(400, f"role must be one of {ROLES}")
        upd["role"] = role
    if active is not None:
        upd["active"] = bool(active)
    if upd:
        DB.users.update_one({"account_id": account_id}, {"$set": upd})
        u.update(upd)
        if upd.get("active") is False:
            DB.sessions.delete_many({"account_id": account_id})
    return public(u)


def info() -> dict:
    return {"enabled": ENABLED, "accounts": DB.users.count_documents({}),
            "active_sessions": DB.sessions.count_documents({"expires_at": {"$gt": storage.now()}})}


# ---------------- FastAPI dependencies ----------------
# With AUTH=off every request acts as this built-in admin (offline experiments, load tests).
OPEN_ACCOUNT = {"account_id": None, "email": "auth-off@local", "name": "AUTH=off", "role": "admin",
                "upi_user_id": "", "device_id": "", "active": True, "created_at": None, "last_login": None}


def account_for_token(token: Optional[str]) -> Optional[dict]:
    if not token:
        return None
    s = DB.sessions.find_one({"token_hash": _token_hash(token)})
    if not s or s["expires_at"] < storage.now():
        return None
    u = DB.users.find_one({"account_id": s["account_id"]}, {"_id": 0})
    return u if u and u.get("active", True) else None


def bearer(authorization: Optional[str] = Header(None)) -> Optional[str]:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def current_account(token: Optional[str] = Depends(bearer)) -> dict:
    if not ENABLED:
        return OPEN_ACCOUNT
    u = account_for_token(token)
    if not u:
        raise HTTPException(401, "Please sign in.", headers={"WWW-Authenticate": "Bearer"})
    return u


def require(role: str):
    """Dependency: signed in with at least this role (user < analyst < admin)."""
    def dep(u: dict = Depends(current_account)) -> dict:
        if RANK[u["role"]] < RANK[role]:
            raise HTTPException(403, f"This needs the {role} role.")
        return u
    return dep


def ws_account(token: Optional[str] = Query(None)) -> Optional[dict]:
    """WebSocket sign-in: browsers cannot set headers on a WebSocket, so the token comes as ?token=."""
    return OPEN_ACCOUNT if not ENABLED else account_for_token(token)


def is_staff(u: dict) -> bool:
    return RANK[u["role"]] >= RANK["analyst"]
