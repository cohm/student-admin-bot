"""Capability-URL token gate + HTTP Basic Auth.

Two-factor by design:
1. The user must visit a URL containing the secret access token
   (`?access=<WEB_ACCESS_TOKEN>`). On success, a signed session cookie
   (the `granted` flag) is set so the user doesn't need the token again
   until idle timeout.
2. Every chat / docs / stats endpoint then requires HTTP Basic Auth
   against credentials from `data/web_users` (or another `users_file`).

When `web.auth_enabled` is false, both gates are bypassed — appropriate for
a localhost-only deployment.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from fastapi import HTTPException, Request, status

from student_bot.config import Config
from student_bot.web.sso_config import SSOConfig

log = logging.getLogger(__name__)

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32


# --- password hashing (stdlib only) ---


def hash_password(password: str) -> str:
    """Returns a passwd-style record body: 'scrypt:<salt_b64>:<hash_b64>'."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    return f"scrypt:{base64.b64encode(salt).decode()}:{base64.b64encode(digest).decode()}"


def verify_password(password: str, record: str) -> bool:
    try:
        scheme, salt_b64, hash_b64 = record.split(":")
    except ValueError:
        return False
    if scheme != "scrypt":
        return False
    try:
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(hash_b64)
    except Exception:
        return False
    actual = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    return hmac.compare_digest(actual, expected)


def list_usernames(cfg: Config) -> list[str]:
    """Return registered web usernames (sorted), or [] if no file configured."""
    if not cfg.web.users_file:
        return []
    users_path = cfg.absolute(Path(cfg.web.users_file))
    return sorted(load_users_file(users_path).keys())


class UserRecord(NamedTuple):
    """One parsed line of `data/web_users`.

    `record` is always the 3-field scrypt blob `scheme:salt_b64:hash_b64`
    (what `verify_password` expects). `is_admin` is True when the optional
    4th field on the line equals `admin`.
    """

    record: str
    is_admin: bool = False


def load_users_file(path: Path) -> dict[str, UserRecord]:
    """Parse '<user>:<password_record>[:admin]' per line.

    Lines starting with # are ignored. Lines with fewer than 3 record
    fields (after the username) are skipped silently so a malformed line
    doesn't lock everyone out.
    """
    users: dict[str, UserRecord] = {}
    if not path.exists():
        return users
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        username, _, rest = line.partition(":")
        if not username or not rest:
            continue
        # rest = scheme:salt_b64:hash_b64[:admin]
        parts = rest.split(":")
        if len(parts) < 3:
            continue
        record = ":".join(parts[:3])
        is_admin = len(parts) >= 4 and parts[3].strip().lower() == "admin"
        users[username] = UserRecord(record=record, is_admin=is_admin)
    return users


# --- KTH accounts recorded while the whitelist is off (`data/web_users_sso`) ---

# Only names that cannot carry a newline, comment marker or separator are written.
_SSO_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
# The web app runs as one uvicorn process, so a thread lock serialises the appends.
_SSO_USERS_LOCK = threading.Lock()


def _sso_users_path(cfg: Config) -> Path | None:
    if not cfg.web.sso_users_file:
        return None
    return cfg.absolute(Path(cfg.web.sso_users_file))


def _parse_sso_users(text: str) -> set[str]:
    names = set()
    # Split on "\n" only (splitlines() would also split on \f, \v, U+2028 etc.);
    # read_text() has already turned CRLF and a bare CR into "\n".
    for line in text.split("\n"):
        # Text from the first # on is a comment or note (`<kthid> # <username>`).
        name = line.split("#", 1)[0].strip()
        if name:
            names.add(name)
    return names


def load_sso_users_file(path: Path) -> set[str]:
    """One account per line; text from the first # on and blank lines are ignored.

    The names only ever grant plain access: no password, no admin flag.
    """
    if not path.exists():
        return set()
    # A damaged (non-UTF-8) line then matches nobody instead of failing the request.
    return _parse_sso_users(path.read_text(encoding="utf-8-sig", errors="replace"))


def is_sso_enrolled(cfg: Config, *names: str | None) -> bool:
    """True if any non-empty candidate (username, kthid) is in `web.sso_users_file`.

    Read on every call, so removing a line revokes the account on its next request.
    An unreadable file counts as empty (logged, without the names).
    """
    path = _sso_users_path(cfg)
    if path is None:
        return False
    try:
        enrolled = load_sso_users_file(path)
    except OSError as exc:
        log.warning("could not read the KTH SSO account list %s: %s", path, exc)
        return False
    return any(name and name in enrolled for name in names)


def enrol_sso_user(cfg: Config, *, kthid: str | None, username: str | None) -> None:
    """Append one line for the account to `web.sso_users_file`: `<kthid> # <username>`.

    Only the kthid is matched; the username after # is a note for the reader. The base64
    guess in kth_oidc.py can turn one username into another's, but never a `u1...` id.
    Without a recordable kthid the line is the username alone; a username that is not
    recordable is left out. Recordable means [A-Za-z0-9._-]{1,64}; with neither id
    recordable, nothing is written. Nothing is written if either id already matches a line.
    Failures are logged (without the names) and never raised: they must not block a login.
    """
    path = _sso_users_path(cfg)
    if path is None:
        return
    kthid_ok = bool(kthid and _SSO_NAME_RE.fullmatch(kthid))
    username_ok = bool(username and _SSO_NAME_RE.fullmatch(username))
    if kthid_ok:
        line = f"{kthid} # {username}" if username_ok else kthid
    elif username_ok:
        line = username
    else:
        log.warning(
            "a KTH SSO account was let in but could not be recorded in %s "
            "(no recordable name); it loses access when the list is required again",
            path,
        )
        return
    with _SSO_USERS_LOCK:
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace") if path.exists() else ""
            # Either id already matched means the account is recorded: one line each.
            recorded = _parse_sso_users(text)
            if any(n and n in recorded for n in (kthid, username)):
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            # A hand-edited file may lack the final newline; never merge two lines.
            prefix = "\n" if text and not text.endswith("\n") else ""
            with path.open("a", encoding="utf-8") as f:
                f.write(f"{prefix}{line}\n")
        except OSError as exc:
            log.warning("could not record a KTH SSO account in %s: %s", path, exc)


# --- request gates ---


@dataclass
class AuthContext:
    enabled: bool
    user: str | None  # HTTP Basic username, if authenticated
    granted: bool  # token-cookie granted
    name: str | None  # user-supplied display name
    is_admin: bool = False  # set from the optional `:admin` 4th field


def _expected_token() -> str | None:
    return os.environ.get("WEB_ACCESS_TOKEN")


def check_token_grant(request: Request, cfg: Config) -> bool:
    """Returns True if the request has a valid session-grant cookie, an active
    KTH SSO session, OR presents a valid `?access=<token>` query param."""
    if not cfg.web.auth_enabled:
        return True

    sess = request.session
    kth_user = sess.get("kth_user")
    granted_at = sess.get("granted_at", 0)
    idle = cfg.web.session_idle_minutes * 60

    if granted_at and (time.time() - granted_at) <= idle:
        # Refresh sliding window on each successful gate check.
        sess["granted_at"] = time.time()
        return True
    elif granted_at and (time.time() - granted_at) > idle:
        # Session expired
        sess.pop("kth_user", None)
        sess.pop("granted_at", None)

    expected = _expected_token()
    if not expected and not kth_user:
        # Auth enabled but no token configured and no SSO session — fail closed.
        return False

    token = request.query_params.get("access", "")
    if expected and token and hmac.compare_digest(token, expected):
        sess["granted_at"] = time.time()
        return True

    return False


def basic_auth(request: Request, cfg: Config) -> tuple[str, bool] | None:
    """Validates HTTP Basic credentials.

    Returns (username, is_admin) on success, or None on missing/bad creds.
    When `cfg.web.auth_enabled` is False, returns ("anonymous", False).
    """
    if not cfg.web.auth_enabled:
        return ("anonymous", False)

    auth = request.headers.get("Authorization", "")
    if not auth.lower().startswith("basic "):
        return None
    try:
        raw = base64.b64decode(auth[6:]).decode("utf-8")
        username, _, password = raw.partition(":")
    except Exception:
        return None
    if not username:
        return None

    users_path = cfg.absolute(Path(cfg.web.users_file))
    users = load_users_file(users_path)
    info = users.get(username)
    if info is None:
        return None
    if not verify_password(password, info.record):
        return None
    return (username, info.is_admin)


def require_access(request: Request, cfg: Config) -> AuthContext:
    """Enforce both gates. Raises HTTPException on failure."""
    # Check for active KTH SSO session
    kth_user = request.session.get("kth_user")
    if isinstance(kth_user, dict):
        kth_name = kth_user.get("username") or kth_user.get("kthid") or "sso_user"
        user_id_str = f"kth:{kth_name}"
        is_admin = False
        if cfg.web.users_file:
            users_path = cfg.absolute(Path(cfg.web.users_file))
            users = load_users_file(users_path)
            info = users.get(kth_name) or users.get(kth_user.get("kthid", ""))
            if (
                not info
                and SSOConfig.from_env().require_whitelist
                and not is_sso_enrolled(cfg, kth_user.get("username"), kth_user.get("kthid"))
            ):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Åtkomst nekad: KTH-kontot '{kth_name}' finns inte i listan över tillåtna användare.",
                )
            is_admin = info.is_admin if info else False
        return AuthContext(True, user_id_str, True, request.session.get("name"), is_admin)

    if not cfg.web.auth_enabled:
        return AuthContext(False, "anonymous", True, request.session.get("name"), False)

    if not check_token_grant(request, cfg):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Missing or invalid access token. Use the link you were given.",
        )

    auth_info = basic_auth(request, cfg)
    if not auth_info:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": 'Basic realm="student-bot"'},
        )
    user, is_admin = auth_info
    return AuthContext(True, user, True, request.session.get("name"), is_admin)


__all__ = [
    "AuthContext",
    "UserRecord",
    "hash_password",
    "verify_password",
    "load_users_file",
    "load_sso_users_file",
    "is_sso_enrolled",
    "enrol_sso_user",
    "list_usernames",
    "check_token_grant",
    "basic_auth",
    "require_access",
]
