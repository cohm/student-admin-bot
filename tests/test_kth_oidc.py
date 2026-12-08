"""Unit tests for KTH SSO / OIDC authentication module."""

import base64
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from student_bot.web.app import create_app
from student_bot.web.kth_oidc import (
    build_authorization_url,
    extract_user_identity,
    parse_jwt_payload_unverified,
)
from student_bot.web.sso_config import SSOConfig


@pytest.fixture(autouse=True)
def mock_oidc_discovery(monkeypatch):
    """Prevent unit tests from making live network calls to KTH ADFS."""

    async def mock_fetch_metadata(config):
        return {
            "authorization_endpoint": f"{config.issuer.rstrip('/')}/oauth2/authorize",
            "token_endpoint": f"{config.issuer.rstrip('/')}/oauth2/token",
            "jwks_uri": f"{config.issuer.rstrip('/')}/discovery/keys",
        }

    monkeypatch.setattr("student_bot.web.kth_oidc.fetch_oidc_metadata", mock_fetch_metadata)


@pytest.fixture(autouse=True)
def sso_users_path(tmp_path, monkeypatch):
    """Keep every test from writing `data/web_users_sso` in the repo.

    The callback tests run the real app on `get_config()`, so load a copy of
    config.yaml (via CONFIG_FILE) whose only change is `web.sso_users_file`.
    """
    import yaml

    from student_bot.config import PROJECT_ROOT, get_config

    sso_dir = tmp_path / "sso"
    raw = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["web"]["sso_users_file"] = str(sso_dir / "web_users_sso")
    config_file = tmp_path / "config-sso-test.yaml"
    config_file.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    monkeypatch.setenv("CONFIG_FILE", str(config_file))
    get_config.cache_clear()
    yield sso_dir / "web_users_sso"
    get_config.cache_clear()


def test_sso_config_from_env(monkeypatch):
    monkeypatch.setenv("KTH_OIDC_ENABLED", "true")
    monkeypatch.setenv("KTH_OIDC_CLIENT_ID", "my-app-id")
    monkeypatch.setenv("KTH_OIDC_CLIENT_SECRET", "secret-key")
    monkeypatch.delenv("KTH_OIDC_ISSUER", raising=False)
    monkeypatch.delenv("KTH_OIDC_TOKEN_AUTH_METHOD", raising=False)

    cfg = SSOConfig.from_env()
    assert cfg.enabled is True
    assert cfg.client_id == "my-app-id"
    assert cfg.client_secret == "secret-key"
    assert cfg.issuer == "https://login.ug.kth.se/adfs"
    assert cfg.scope == "openid"
    assert cfg.token_auth_method == "client_secret_basic"

    # Custom auth method from env
    monkeypatch.setenv("KTH_OIDC_TOKEN_AUTH_METHOD", "client_secret_post")
    cfg2 = SSOConfig.from_env()
    assert cfg2.token_auth_method == "client_secret_post"


def test_sso_config_require_whitelist_from_env(monkeypatch):
    monkeypatch.delenv("KTH_OIDC_REQUIRE_WHITELIST", raising=False)
    assert SSOConfig.from_env().require_whitelist is True

    for value in ("false", "0", "off", "no", "FALSE", "false ", " false"):
        monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", value)
        assert SSOConfig.from_env().require_whitelist is False, value

    # Fail closed: empty or unrecognised values keep the whitelist on.
    # Values that only start like an "off" value: matching is exact, not by prefix.
    for value in ("true", "1", "", "flase", "false;", "none", "0.0", "off!"):
        monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", value)
        assert SSOConfig.from_env().require_whitelist is True, value


def test_extract_user_identity_privacy_scope():
    """Verify that ONLY kthid and username are extracted, ignoring all personal data."""
    raw_claims = {
        "kthid": "u100001",
        "username": "studentuser",
        "email": "studentuser@kth.se",
        "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/name": "Student User",
        "affiliation": "student",
        "memberOf": ["group1", "group2"],
    }

    identity = extract_user_identity(raw_claims)
    assert identity == {"kthid": "u100001", "username": "studentuser"}
    assert "email" not in identity
    assert "displayName" not in identity
    assert "affiliation" not in identity
    assert "memberOf" not in identity


def test_extract_user_identity_fallback_sub():
    raw_claims = {"sub": "u100002"}
    identity = extract_user_identity(raw_claims)
    assert identity == {"username": "u100002"}


def test_build_authorization_url():
    import asyncio

    cfg = SSOConfig(
        enabled=True,
        client_id="test-client",
        redirect_uri="http://localhost:8000/auth/kth/callback",
    )
    url = asyncio.run(build_authorization_url(cfg, state="random-state", nonce="test-nonce"))
    assert "https://login.ug.kth.se/adfs/oauth2/authorize" in url
    assert "client_id=test-client" in url
    assert "redirect_uri=http%3A%2F%2Flocalhost%3A8000%2Fauth%2Fkth%2Fcallback" in url
    assert "state=random-state" in url
    assert "response_type=code" in url
    assert "nonce=test-nonce" in url


def test_parse_jwt_payload_unverified():
    header = base64.urlsafe_b64encode(b'{"alg":"RS256"}').decode("utf-8").rstrip("=")
    payload = (
        base64.urlsafe_b64encode(b'{"kthid":"u999","username":"testuser"}')
        .decode("utf-8")
        .rstrip("=")
    )
    jwt = f"{header}.{payload}.signature"

    claims = parse_jwt_payload_unverified(jwt)
    assert claims == {"kthid": "u999", "username": "testuser"}


def test_sso_routes_disabled_by_default(monkeypatch):
    monkeypatch.setenv("KTH_OIDC_ENABLED", "false")
    app = create_app()
    client = TestClient(app)

    resp = client.get("/auth/kth/login")
    assert resp.status_code == 400
    assert "disabled" in resp.json()["detail"]


def test_sso_login_route_redirect(monkeypatch):
    monkeypatch.setenv("KTH_OIDC_ENABLED", "true")
    monkeypatch.setenv("KTH_OIDC_ISSUER", "https://login.ug.kth.se/adfs")
    monkeypatch.setenv("KTH_OIDC_CLIENT_ID", "my-client")

    app = create_app()
    client = TestClient(app)

    resp = client.get("/auth/kth/login", follow_redirects=False)
    assert resp.status_code == 307
    assert "https://login.ug.kth.se/adfs/oauth2/authorize" in resp.headers["location"]


def test_extract_user_identity_adfs_xml_schema_and_upn():
    raw_claims = {
        "http://schemas.kth.se/2012/01/kthid": "u100003",
        "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/upn": "studentuser@kth.se",
    }
    identity = extract_user_identity(raw_claims)
    assert identity == {"kthid": "u100003", "username": "studentuser"}


def test_callback_csrf_protection_rejects_missing_or_mismatched_state(monkeypatch):
    monkeypatch.setenv("KTH_OIDC_ENABLED", "true")
    monkeypatch.setenv("KTH_OIDC_CLIENT_ID", "my-client")

    app = create_app()
    client = TestClient(app)

    # 1. Missing authorization code
    resp = client.get("/auth/kth/callback?state=somestate")
    assert resp.status_code == 400
    assert "code" in resp.json()["detail"].lower()

    # 2. Missing state parameter
    resp = client.get("/auth/kth/callback?code=somecode")
    assert resp.status_code == 400
    assert "state" in resp.json()["detail"].lower()

    # 3. State mismatch (saved vs query)
    client.get("/auth/kth/login", follow_redirects=False)
    resp = client.get("/auth/kth/callback?code=somecode&state=wrongstate")
    assert resp.status_code == 400
    assert "state" in resp.json()["detail"].lower()


def test_sso_callback_grants_access_and_session(monkeypatch):
    monkeypatch.setenv("KTH_OIDC_ENABLED", "true")
    monkeypatch.setenv("KTH_OIDC_CLIENT_ID", "my-client")
    monkeypatch.setenv("WEB_AUTH_ENABLED", "true")
    monkeypatch.setenv("WEB_ACCESS_TOKEN", "secretaccess")
    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")

    from student_bot.web import auth, sso_routes

    async def mock_exchange(code, config, expected_nonce=None):
        return {"kthid": "u100001", "username": "teststudent"}

    monkeypatch.setattr(sso_routes, "exchange_code_for_identity", mock_exchange)
    # Mock whitelist to include teststudent
    monkeypatch.setattr(
        sso_routes,
        "load_users_file",
        lambda path: {"teststudent": auth.UserRecord(record="dummy", is_admin=False)},
    )
    monkeypatch.setattr(
        auth,
        "load_users_file",
        lambda path: {"teststudent": auth.UserRecord(record="dummy", is_admin=False)},
    )

    app = create_app()
    client = TestClient(app)

    # Trigger login to set oidc_state in session
    login_resp = client.get("/auth/kth/login", follow_redirects=False)
    assert login_resp.status_code == 307
    location = login_resp.headers["location"]
    from urllib.parse import parse_qs, urlparse

    parsed = urlparse(location)
    qs = parse_qs(parsed.query)
    state = qs["state"][0]

    # Callback with valid code and matching state
    cb_resp = client.get(f"/auth/kth/callback?code=testcode&state={state}", follow_redirects=False)
    assert cb_resp.status_code == 303

    # Verify protected endpoint accepts the SSO session without Basic Auth or ?access=
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"


def test_sso_callback_rejects_unauthorized_user(monkeypatch):
    """Verify that a user not present in web_users is denied access with 403."""
    from student_bot.config import get_config

    monkeypatch.setenv("KTH_OIDC_ENABLED", "true")
    monkeypatch.setenv("KTH_OIDC_CLIENT_ID", "my-client")
    monkeypatch.setenv("WEB_AUTH_ENABLED", "true")
    monkeypatch.setenv("WEB_ACCESS_TOKEN", "secretaccess")
    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    get_config.cache_clear()

    from student_bot.web import auth, sso_routes

    async def mock_exchange(code, config, expected_nonce=None):
        return {"kthid": "u999999", "username": "unauthorized_user"}

    monkeypatch.setattr(sso_routes, "exchange_code_for_identity", mock_exchange)
    # Whitelist does NOT contain unauthorized_user
    monkeypatch.setattr(
        sso_routes,
        "load_users_file",
        lambda path: {"allowed_user": auth.UserRecord(record="dummy", is_admin=False)},
    )

    app = create_app()
    client = TestClient(app)

    login_resp = client.get("/auth/kth/login", follow_redirects=False)
    state = parse_qs(urlparse(login_resp.headers["location"]).query)["state"][0]

    cb_resp = client.get(f"/auth/kth/callback?code=testcode&state={state}", follow_redirects=False)
    assert cb_resp.status_code == 403
    assert "Åtkomst nekad" in cb_resp.text
    assert "unauthorized_user" in cb_resp.text

    # Verify that session is not authorized for index (redirected to login)
    index_resp = client.get("/", follow_redirects=False)
    assert index_resp.status_code == 307

    # Verify that session is not authorized for protected endpoints
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 403


def test_sso_callback_admits_unlisted_user_when_whitelist_off(monkeypatch):
    """With KTH_OIDC_REQUIRE_WHITELIST=false, any SSO-authenticated account gets in."""
    from student_bot.config import get_config

    monkeypatch.setenv("KTH_OIDC_ENABLED", "true")
    monkeypatch.setenv("KTH_OIDC_CLIENT_ID", "my-client")
    monkeypatch.setenv("WEB_AUTH_ENABLED", "true")
    monkeypatch.setenv("WEB_ACCESS_TOKEN", "secretaccess")
    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    get_config.cache_clear()

    from student_bot.web import auth, sso_routes

    async def mock_exchange(code, config, expected_nonce=None):
        return {"kthid": "u999999", "username": "unauthorized_user"}

    monkeypatch.setattr(sso_routes, "exchange_code_for_identity", mock_exchange)
    # Whitelist does NOT contain unauthorized_user
    users = {"allowed_user": auth.UserRecord(record="dummy", is_admin=False)}
    monkeypatch.setattr(sso_routes, "load_users_file", lambda path: users)
    monkeypatch.setattr(auth, "load_users_file", lambda path: users)

    app = create_app()
    client = TestClient(app)

    login_resp = client.get("/auth/kth/login", follow_redirects=False)
    state = parse_qs(urlparse(login_resp.headers["location"]).query)["state"][0]

    cb_resp = client.get(f"/auth/kth/callback?code=testcode&state={state}", follow_redirects=False)
    assert cb_resp.status_code == 303

    # Session is set: protected endpoint accepts it without Basic Auth or ?access=
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200

    # The switch gives nothing to a client that has not been through SSO.
    assert TestClient(app).get("/api/health").status_code == 403


def test_sso_callback_allows_match_by_kthid(monkeypatch):
    """Verify that matching against web_users works when kthid is used instead of username."""
    monkeypatch.setenv("KTH_OIDC_ENABLED", "true")
    monkeypatch.setenv("KTH_OIDC_CLIENT_ID", "my-client")
    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")

    from student_bot.web import auth, sso_routes

    async def mock_exchange(code, config, expected_nonce=None):
        return {"kthid": "u100042", "username": "some_other_alias"}

    monkeypatch.setattr(sso_routes, "exchange_code_for_identity", mock_exchange)
    # Whitelist has u100042 (kthid)
    monkeypatch.setattr(
        sso_routes,
        "load_users_file",
        lambda path: {"u100042": auth.UserRecord(record="dummy", is_admin=False)},
    )

    app = create_app()
    client = TestClient(app)

    login_resp = client.get("/auth/kth/login", follow_redirects=False)
    state = parse_qs(urlparse(login_resp.headers["location"]).query)["state"][0]

    cb_resp = client.get(f"/auth/kth/callback?code=testcode&state={state}", follow_redirects=False)
    assert cb_resp.status_code == 303


def test_require_access_enforces_whitelist_for_kth_session(monkeypatch):
    """Verify require_access rejects kth_user if removed from web_users."""
    from unittest.mock import MagicMock, patch
    from fastapi import HTTPException
    from student_bot.web.auth import UserRecord, require_access

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")

    cfg = MagicMock()
    cfg.web.auth_enabled = True
    cfg.web.users_file = "data/web_users"
    cfg.absolute.return_value = Path("/nonexistent/data/web_users")

    # Request with kth_user in session
    req = MagicMock()
    req.session = {"kth_user": {"username": "revoked_user", "kthid": "u12345"}}

    # Mock load_users_file returning empty dict (user revoked or missing)
    with patch("student_bot.web.auth.load_users_file", return_value={}):
        with pytest.raises(HTTPException) as exc_info:
            require_access(req, cfg)
        assert exc_info.value.status_code == 403
        assert "Åtkomst nekad" in exc_info.value.detail

    # Mock load_users_file returning user
    with patch(
        "student_bot.web.auth.load_users_file",
        return_value={"revoked_user": UserRecord(record="dummy", is_admin=True)},
    ):
        ctx = require_access(req, cfg)
        assert ctx.enabled is True
        assert ctx.user == "kth:revoked_user"
        assert ctx.is_admin is True


def test_require_access_whitelist_off_admits_unlisted_and_keeps_admin_flag(monkeypatch):
    """With the whitelist off, web_users only marks admins; unlisted accounts are plain users."""
    from unittest.mock import MagicMock, patch

    from fastapi import HTTPException

    from student_bot.web.auth import UserRecord, require_access

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")

    cfg = MagicMock()
    cfg.web.auth_enabled = True
    cfg.web.users_file = "data/web_users"
    cfg.absolute.return_value = Path("/nonexistent/data/web_users")

    req = MagicMock()
    req.session = {"kth_user": {"username": "someone", "kthid": "u12345"}}

    users = {
        "admin_user": UserRecord(record="dummy", is_admin=True),
        "plain_user": UserRecord(record="dummy", is_admin=False),
        "u777": UserRecord(record="dummy", is_admin=True),
    }
    with patch("student_bot.web.auth.load_users_file", return_value=users):
        ctx = require_access(req, cfg)
        assert ctx.user == "kth:someone"
        assert ctx.is_admin is False

        req.session = {"kth_user": {"username": "admin_user", "kthid": "u1"}}
        assert require_access(req, cfg).is_admin is True

        req.session = {"kth_user": {"username": "plain_user", "kthid": "u2"}}
        assert require_access(req, cfg).is_admin is False

        # Admin listed by kthid only (username not in the file).
        req.session = {"kth_user": {"username": "alias_admin", "kthid": "u777"}}
        assert require_access(req, cfg).is_admin is True

        # Switching the whitelist back on revokes the same unlisted live session.
        monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
        req.session = {"kth_user": {"username": "someone", "kthid": "u12345"}}
        with pytest.raises(HTTPException) as exc_info:
            require_access(req, cfg)
        assert exc_info.value.status_code == 403


def test_extract_user_identity_base64_encoded_attributes():
    """Verify that base64-encoded claim values from KTH ADFS are correctly decoded."""
    # "u100001" in base64 is "dTEwMDAwMQ=="
    raw_claims = {
        "kthid": base64.b64encode(b"u100001").decode("utf-8"),
        "username": base64.b64encode(b"studentuser").decode("utf-8"),
    }
    identity = extract_user_identity(raw_claims)
    assert identity == {"kthid": "u100001", "username": "studentuser"}


def test_validate_id_token_claims():
    """Verify exp, aud, iss, and nonce validation for ID tokens."""
    import time

    from student_bot.web.kth_oidc import validate_id_token_claims

    cfg = SSOConfig(client_id="my-client-id", issuer="https://login.ug.kth.se/adfs")
    now = time.time()

    # Valid claims
    claims = {
        "aud": "my-client-id",
        "iss": "https://login.ug.kth.se/adfs",
        "sub": "u100001",
        "iat": int(now),
        "exp": now + 3600,
        "nonce": "nonce123",
    }
    assert validate_id_token_claims(claims, cfg, expected_nonce="nonce123") is True

    # Valid claims with ADFS default userinfo audience
    userinfo_aud_claims = {
        "aud": "urn:microsoft:userinfo",
        "iss": "https://login.ug.kth.se/adfs",
        "sub": "u100001",
        "iat": int(now),
        "exp": now + 3600,
    }
    assert validate_id_token_claims(userinfo_aud_claims, cfg) is True

    # Valid claims with ADFS access_token issuer format (http + /services/trust)
    adfs_iss_claims = {
        "aud": "my-client-id",
        "iss": "http://login.ug.kth.se/adfs/services/trust",
        "sub": "u100001",
        "iat": int(now),
        "exp": now + 3600,
    }
    assert validate_id_token_claims(adfs_iss_claims, cfg) is True

    # Valid auth_time claim
    auth_time_claims = {
        "aud": "my-client-id",
        "iss": "https://login.ug.kth.se/adfs",
        "sub": "u100001",
        "iat": int(now),
        "exp": now + 3600,
        "auth_time": int(now) - 60,
    }
    assert validate_id_token_claims(auth_time_claims, cfg) is True

    # Invalid non-numeric auth_time claim
    bad_auth_time_claims = {
        "aud": "my-client-id",
        "iss": "https://login.ug.kth.se/adfs",
        "sub": "u100001",
        "iat": int(now),
        "exp": now + 3600,
        "auth_time": "not-a-timestamp",
    }
    assert validate_id_token_claims(bad_auth_time_claims, cfg) is False

    # Expired token
    expired_claims = {
        "aud": "my-client-id",
        "iss": "https://login.ug.kth.se/adfs",
        "sub": "u100001",
        "iat": int(now),
        "exp": now - 3600,
    }
    assert validate_id_token_claims(expired_claims, cfg) is False

    # Audience mismatch
    bad_aud_claims = {
        "aud": "wrong-client",
        "iss": "https://login.ug.kth.se/adfs",
        "sub": "u100001",
        "iat": int(now),
        "exp": now + 3600,
    }
    assert validate_id_token_claims(bad_aud_claims, cfg) is False

    # Nonce mismatch
    bad_nonce_claims = {
        "aud": "my-client-id",
        "iss": "https://login.ug.kth.se/adfs",
        "sub": "u100001",
        "iat": int(now),
        "exp": now + 3600,
        "nonce": "wrongnonce",
    }
    assert validate_id_token_claims(bad_nonce_claims, cfg, expected_nonce="nonce123") is False

    # Missing nonce when expected_nonce is passed: logs a warning but succeeds (ADFS access_token compatibility)
    missing_nonce_claims = {
        "aud": "my-client-id",
        "iss": "https://login.ug.kth.se/adfs",
        "sub": "u100001",
        "iat": int(now),
        "exp": now + 3600,
    }
    assert validate_id_token_claims(missing_nonce_claims, cfg, expected_nonce="nonce123") is True

    # Missing exp claim (OIDC Core 1.0 §2: exp is mandatory)
    no_exp_claims = {
        "aud": "my-client-id",
        "iss": "https://login.ug.kth.se/adfs",
        "sub": "u100001",
        "iat": int(now),
    }
    assert validate_id_token_claims(no_exp_claims, cfg) is False

    # Missing aud claim (OIDC Core 1.0 §2: aud is mandatory)
    no_aud_claims = {
        "iss": "https://login.ug.kth.se/adfs",
        "sub": "u100001",
        "iat": int(now),
        "exp": now + 3600,
    }
    assert validate_id_token_claims(no_aud_claims, cfg) is False

    # Missing iss claim (OIDC Core 1.0 §2: iss is mandatory)
    no_iss_claims = {
        "aud": "my-client-id",
        "sub": "u100001",
        "iat": int(now),
        "exp": now + 3600,
    }
    assert validate_id_token_claims(no_iss_claims, cfg) is False

    # Missing sub claim
    no_sub_claims = {
        "aud": "my-client-id",
        "iss": "https://login.ug.kth.se/adfs",
        "iat": int(now),
        "exp": now + 3600,
    }
    assert validate_id_token_claims(no_sub_claims, cfg) is False

    # Missing iat claim
    no_iat_claims = {
        "aud": "my-client-id",
        "iss": "https://login.ug.kth.se/adfs",
        "sub": "u100001",
        "exp": now + 3600,
    }
    assert validate_id_token_claims(no_iat_claims, cfg) is False


def test_decode_and_verify_id_token_rs256_signature():
    """Verify RS256 signature verification with standard joserfc JWKS."""
    import time

    from joserfc import jwt
    from joserfc.jwk import RSAKey

    from student_bot.web.kth_oidc import decode_and_verify_id_token

    cfg = SSOConfig(client_id="test-client", issuer="https://login.ug.kth.se/adfs")

    # Generate RSA Key Pair
    priv_key = RSAKey.generate_key(2048, {"kid": "key1"})
    pub_jwk = priv_key.as_dict()
    jwks_data = {"keys": [pub_jwk]}

    now = int(time.time())
    payload = {
        "iss": "https://login.ug.kth.se/adfs",
        "aud": "test-client",
        "sub": "u100099",
        "iat": now,
        "exp": now + 3600,
        "kthid": "u100099",
        "username": "teststudent",
    }
    signed_jwt = jwt.encode({"alg": "RS256", "kid": "key1"}, payload, priv_key)

    # 1. Verification with matching JWKS key set succeeds
    verified_claims = decode_and_verify_id_token(signed_jwt, cfg, jwks_data=jwks_data)
    assert verified_claims is not None
    assert verified_claims["kthid"] == "u100099"
    assert verified_claims["username"] == "teststudent"

    # 2. Forged signature (tampered payload or wrong key) is strictly rejected
    other_priv_key = RSAKey.generate_key(2048, {"kid": "key1"})
    forged_jwt = jwt.encode({"alg": "RS256", "kid": "key1"}, payload, other_priv_key)
    rejected_claims = decode_and_verify_id_token(forged_jwt, cfg, jwks_data=jwks_data)
    assert rejected_claims is None

    # 3. Missing or invalid JWKS data is fail-closed (returns None)
    assert decode_and_verify_id_token(signed_jwt, cfg, jwks_data=None) is None
    assert decode_and_verify_id_token(signed_jwt, cfg, jwks_data={}) is None


def test_algorithm_confusion_rejected_by_keyset():
    """Prove that joserfc rejects algorithm confusion attacks via key type enforcement.

    Background: A classic JWT attack is to forge a token with alg:"none" (skip
    verification) or alg:"HS256" (use the RSA public key as an HMAC secret).
    Naive implementations that trust the JWT header's `alg` field are vulnerable.

    joserfc's KeySet.import_key_set + jwt.decode is NOT vulnerable because it
    selects the verification algorithm based on the *key material* (RSA keys
    can only verify RSA algorithms), not the attacker-controlled JWT header.
    This test proves that behaviour, making manual header-parsing unnecessary.
    """
    import base64
    import hashlib
    import hmac
    import json
    import time

    from joserfc.jwk import RSAKey

    from student_bot.web.kth_oidc import decode_and_verify_id_token

    cfg = SSOConfig(client_id="test-client", issuer="https://login.ug.kth.se/adfs")

    # Set up a legitimate RSA key pair and JWKS
    priv_key = RSAKey.generate_key(2048, {"kid": "key1"})
    pub_jwk = priv_key.as_dict()
    jwks_data = {"keys": [pub_jwk]}

    now = int(time.time())
    payload = {
        "iss": "https://login.ug.kth.se/adfs",
        "aud": "test-client",
        "exp": now + 3600,
        "kthid": "u100099",
        "username": "attacker",
    }
    payload_json = json.dumps(payload, separators=(",", ":"))

    def b64url(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")

    # --- Attack 1: alg:"none" ---
    # An attacker crafts a token claiming no signature is needed.
    none_header = b64url(json.dumps({"alg": "none", "kid": "key1"}).encode())
    none_payload = b64url(payload_json.encode())
    none_token = f"{none_header}.{none_payload}."

    result = decode_and_verify_id_token(none_token, cfg, jwks_data=jwks_data)
    assert result is None, "alg:none token must be rejected"

    # --- Attack 2: alg:"HS256" with RSA public key as HMAC secret ---
    # The attacker takes the public RSA key (available via JWKS) and uses it
    # as the shared secret for HMAC-SHA256, hoping the verifier will trust
    # the alg header and verify with the same public key bytes.
    hs256_header = b64url(json.dumps({"alg": "HS256", "kid": "key1"}).encode())
    hs256_payload = b64url(payload_json.encode())
    signing_input = f"{hs256_header}.{hs256_payload}".encode()

    # Use the raw public key JSON as the HMAC secret (standard confusion attack)
    pub_key_bytes = json.dumps(pub_jwk, separators=(",", ":")).encode()
    sig = hmac.new(pub_key_bytes, signing_input, hashlib.sha256).digest()
    hs256_token = f"{hs256_header}.{hs256_payload}.{b64url(sig)}"

    result = decode_and_verify_id_token(hs256_token, cfg, jwks_data=jwks_data)
    assert result is None, "alg:HS256 token forged with RSA public key must be rejected"

    # --- Attack 3: alg:"HS256" with empty signature ---
    empty_sig_token = f"{hs256_header}.{hs256_payload}.{b64url(b'')}"

    result = decode_and_verify_id_token(empty_sig_token, cfg, jwks_data=jwks_data)
    assert result is None, "alg:HS256 token with empty signature must be rejected"


def test_exchange_code_for_identity_authlib_client(monkeypatch):
    """Verify exchange_code_for_identity using Authlib AsyncOAuth2Client."""
    import asyncio
    import time

    from authlib.integrations.httpx_client import AsyncOAuth2Client
    from joserfc import jwt
    from joserfc.jwk import RSAKey

    from student_bot.web import kth_oidc

    cfg = SSOConfig(
        enabled=True,
        client_id="test-client",
        client_secret="test-secret",
        redirect_uri="http://localhost:8000/auth/kth/callback",
        issuer="https://login.ug.kth.se/adfs",
    )

    priv_key = RSAKey.generate_key(2048, {"kid": "key1"})
    pub_jwk = priv_key.as_dict()
    jwks_data = {"keys": [pub_jwk]}

    now = int(time.time())
    payload = {
        "iss": "https://login.ug.kth.se/adfs",
        "aud": "test-client",
        "sub": "u100088",
        "iat": now,
        "exp": now + 3600,
        "kthid": "u100088",
        "username": "authlibuser",
    }
    id_token = jwt.encode({"alg": "RS256", "kid": "key1"}, payload, priv_key)

    async def mock_fetch_metadata(c):
        return {
            "token_endpoint": "https://login.ug.kth.se/adfs/oauth2/token",
            "jwks_uri": "https://login.ug.kth.se/adfs/discovery/keys",
        }

    async def mock_fetch_jwks(uri):
        return jwks_data

    monkeypatch.setattr(kth_oidc, "fetch_oidc_metadata", mock_fetch_metadata)
    monkeypatch.setattr(kth_oidc, "fetch_jwks", mock_fetch_jwks)

    async def mock_fetch_token(self, url, code=None, grant_type=None, **kwargs):
        return {"id_token": id_token, "access_token": "acc123", "token_type": "Bearer"}

    monkeypatch.setattr(AsyncOAuth2Client, "fetch_token", mock_fetch_token)

    identity = asyncio.run(kth_oidc.exchange_code_for_identity("testcode", cfg))
    assert identity == {"kthid": "u100088", "username": "authlibuser"}


def test_exchange_code_for_identity_custom_auth_method(monkeypatch):
    """Verify exchange_code_for_identity respects configured token_auth_method."""
    import asyncio
    import time

    from authlib.integrations.httpx_client import AsyncOAuth2Client
    from joserfc import jwt
    from joserfc.jwk import RSAKey

    from student_bot.web import kth_oidc

    captured_kwargs = {}
    original_init = AsyncOAuth2Client.__init__

    def wrapped_init(self, *args, **kwargs):
        captured_kwargs.update(kwargs)
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(AsyncOAuth2Client, "__init__", wrapped_init)

    cfg = SSOConfig(
        enabled=True,
        client_id="test-client",
        client_secret="test-secret",
        token_auth_method="client_secret_post",
        issuer="https://login.ug.kth.se/adfs",
    )

    priv_key = RSAKey.generate_key(2048, {"kid": "key1"})
    pub_jwk = priv_key.as_dict()
    jwks_data = {"keys": [pub_jwk]}

    now = int(time.time())
    payload = {
        "iss": "https://login.ug.kth.se/adfs",
        "aud": "test-client",
        "sub": "u100088",
        "iat": now,
        "exp": now + 3600,
        "kthid": "u100088",
        "username": "authlibuser",
    }
    id_token = jwt.encode({"alg": "RS256", "kid": "key1"}, payload, priv_key)

    async def mock_fetch_metadata(c):
        return {
            "token_endpoint": "https://login.ug.kth.se/adfs/oauth2/token",
            "jwks_uri": "https://login.ug.kth.se/adfs/discovery/keys",
        }

    async def mock_fetch_jwks(uri):
        return jwks_data

    monkeypatch.setattr(kth_oidc, "fetch_oidc_metadata", mock_fetch_metadata)
    monkeypatch.setattr(kth_oidc, "fetch_jwks", mock_fetch_jwks)

    async def mock_fetch_token(self, url, code=None, grant_type=None, **kwargs):
        return {"id_token": id_token, "access_token": "acc123", "token_type": "Bearer"}

    monkeypatch.setattr(AsyncOAuth2Client, "fetch_token", mock_fetch_token)

    asyncio.run(kth_oidc.exchange_code_for_identity("testcode", cfg))
    assert captured_kwargs.get("token_endpoint_auth_method") == "client_secret_post"


def test_exchange_code_fallback_to_access_token(monkeypatch):
    """Verify exchange_code_for_identity extracts claims from access_token if id_token is omitted (ADFS mode)."""
    import asyncio
    import time

    from authlib.integrations.httpx_client import AsyncOAuth2Client
    from joserfc import jwt
    from joserfc.jwk import RSAKey

    from student_bot.web import kth_oidc

    cfg = SSOConfig(
        enabled=True,
        client_id="test-client",
        client_secret="test-secret",
        redirect_uri="http://localhost:8000/auth/kth/callback",
        issuer="https://login.ug.kth.se/adfs",
    )

    priv_key = RSAKey.generate_key(2048, {"kid": "key1"})
    pub_jwk = priv_key.as_dict()
    jwks_data = {"keys": [pub_jwk]}

    now = int(time.time())
    payload = {
        "iss": "https://login.ug.kth.se/adfs",
        "aud": "urn:microsoft:userinfo",
        "sub": "u100077",
        "iat": now,
        "exp": now + 3600,
        "kthid": "u100077",
        "username": "adfsuser",
    }
    access_token_jwt = jwt.encode({"alg": "RS256", "kid": "key1"}, payload, priv_key)

    async def mock_fetch_metadata(c):
        return {
            "token_endpoint": "https://login.ug.kth.se/adfs/oauth2/token",
            "jwks_uri": "https://login.ug.kth.se/adfs/discovery/keys",
        }

    async def mock_fetch_jwks(uri):
        return jwks_data

    monkeypatch.setattr(kth_oidc, "fetch_oidc_metadata", mock_fetch_metadata)
    monkeypatch.setattr(kth_oidc, "fetch_jwks", mock_fetch_jwks)

    # Simulate KTH ADFS returning ONLY access_token and no id_token
    async def mock_fetch_token(self, url, code=None, grant_type=None, **kwargs):
        return {"access_token": access_token_jwt, "token_type": "Bearer"}

    monkeypatch.setattr(AsyncOAuth2Client, "fetch_token", mock_fetch_token)

    identity = asyncio.run(kth_oidc.exchange_code_for_identity("testcode", cfg))
    assert identity == {"kthid": "u100077", "username": "adfsuser"}


_NO_LIST_LINE = (
    "KTH SSO enabled. no account list is checked: web.users_file is empty, "
    "so any KTH account that passes SSO is let in"
)


_SSO_NOWHERE = "nowhere (web.sso_users_file is empty)"


@pytest.mark.parametrize(
    ("sso", "whitelist", "users_file", "sso_file_empty", "expected"),
    [
        (
            "true",
            "true",
            "data/web_users",
            False,
            "whitelist required: accounts must be listed in ",
        ),
        (
            "true",
            "false",
            "data/web_users",
            False,
            "whitelist off (KTH_OIDC_REQUIRE_WHITELIST is off): "
            "any KTH account that passes SSO is let in; accounts not in ",
        ),
        (
            "true",
            "0",
            "data/web_users",
            False,
            "whitelist off (KTH_OIDC_REQUIRE_WHITELIST is off): ",
        ),
        ("true", "true", "", False, _NO_LIST_LINE),
        ("true", "false", "", False, _NO_LIST_LINE),
        ("false", "false", "data/web_users", False, None),
        ("true", "true", "data/web_users", True, "whitelist required: "),
        ("true", "false", "data/web_users", True, "whitelist off "),
    ],
    ids=[
        "required",
        "off",
        "off-zero",
        "no-users-file",
        "no-users-file-off",
        "sso-disabled",
        "required-no-sso-file",
        "off-no-sso-file",
    ],
)
def test_main_logs_sso_whitelist_mode(
    monkeypatch, caplog, sso_users_path, sso, whitelist, users_file, sso_file_empty, expected
):
    """The startup log states whether SSO requires the lists, and names both files."""
    import logging
    import os

    import yaml

    from student_bot.config import get_config
    from student_bot.web import app as web_app

    config_file = Path(os.environ["CONFIG_FILE"])
    raw = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    raw["web"]["users_file"] = users_file
    if sso_file_empty:
        raw["web"]["sso_users_file"] = ""
    config_file.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    monkeypatch.setenv("KTH_OIDC_ENABLED", sso)
    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", whitelist)
    monkeypatch.setenv("WEB_AUTH_ENABLED", "false")
    monkeypatch.setattr(web_app.uvicorn, "run", lambda *a, **k: None)
    # main() adds filters to this logger; keep them from piling up across tests.
    monkeypatch.setattr(logging.getLogger("uvicorn.access"), "filters", [])
    get_config.cache_clear()
    try:
        with caplog.at_level(logging.INFO, logger=web_app.log.name):
            web_app.main.callback(host=None, port=None, reload=False)
    finally:
        get_config.cache_clear()

    sso_lines = [r.getMessage() for r in caplog.records if "KTH SSO" in r.getMessage()]
    if expected is None:
        assert sso_lines == []
    elif not users_file:
        assert sso_lines == [expected]
    else:
        sso_target = _SSO_NOWHERE if sso_file_empty else str(sso_users_path)
        assert len(sso_lines) == 1 and expected in sso_lines[0]
        assert sso_lines[0].endswith(sso_target)
        users_file = get_config().absolute(Path(get_config().web.users_file))
        if whitelist == "true":
            assert f"{users_file} or {sso_target}" in sso_lines[0]
        else:
            assert f"accounts not in {users_file} are recorded in {sso_target}" in sso_lines[0]


# --- data/web_users_sso: accounts let in while the whitelist is off ---


def _sso_login(monkeypatch, identity, users):
    """Run login + callback on a fresh app/client; returns (client, callback response)."""
    from student_bot.config import get_config
    from student_bot.web import auth, sso_routes

    monkeypatch.setenv("KTH_OIDC_ENABLED", "true")
    monkeypatch.setenv("KTH_OIDC_CLIENT_ID", "my-client")
    monkeypatch.setenv("WEB_AUTH_ENABLED", "true")
    monkeypatch.setenv("WEB_ACCESS_TOKEN", "secretaccess")
    get_config.cache_clear()

    async def mock_exchange(code, config, expected_nonce=None):
        return dict(identity)

    monkeypatch.setattr(sso_routes, "exchange_code_for_identity", mock_exchange)
    monkeypatch.setattr(sso_routes, "load_users_file", lambda path: users)
    monkeypatch.setattr(auth, "load_users_file", lambda path: users)

    client = TestClient(create_app())
    login_resp = client.get("/auth/kth/login", follow_redirects=False)
    state = parse_qs(urlparse(login_resp.headers["location"]).query)["state"][0]
    cb_resp = client.get(f"/auth/kth/callback?code=testcode&state={state}", follow_redirects=False)
    return client, cb_resp


def _kth_request(username, kthid):
    from types import SimpleNamespace

    return SimpleNamespace(session={"kth_user": {"username": username, "kthid": kthid}})


def _web_cfg(sso_users_file):
    from student_bot.config import get_config

    cfg = get_config().model_copy(deep=True)
    cfg.web.auth_enabled = True
    cfg.web.sso_users_file = str(sso_users_file)
    return cfg


def test_whitelist_off_records_unlisted_account_once(monkeypatch, sso_users_path):
    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    identity = {"kthid": "u1newbie", "username": "newstudent"}

    client, cb_resp = _sso_login(monkeypatch, identity, {})
    assert cb_resp.status_code == 303
    assert client.get("/api/health").status_code == 200
    assert sso_users_path.read_text(encoding="utf-8") == "u1newbie # newstudent\n"

    _, cb_resp = _sso_login(monkeypatch, identity, {})
    assert cb_resp.status_code == 303
    assert sso_users_path.read_text(encoding="utf-8") == "u1newbie # newstudent\n"


def test_whitelist_off_records_username_when_no_kthid(monkeypatch, sso_users_path):
    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    _, cb_resp = _sso_login(monkeypatch, {"kthid": "", "username": "nameonly"}, {})
    assert cb_resp.status_code == 303
    assert sso_users_path.read_text(encoding="utf-8") == "nameonly\n"


def test_whitelist_off_does_not_record_web_users_account(monkeypatch, sso_users_path):
    from student_bot.web.auth import UserRecord

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    users = {
        "listed_user": UserRecord(record="dummy", is_admin=False),
        "u1listed": UserRecord(record="dummy", is_admin=False),
    }
    for identity in (
        {"kthid": "u1other", "username": "listed_user"},  # listed by username
        {"kthid": "u1listed", "username": "alias"},  # listed by kthid
    ):
        _, cb_resp = _sso_login(monkeypatch, identity, users)
        assert cb_resp.status_code == 303
    assert not sso_users_path.exists()


def test_recorded_account_keeps_access_when_whitelist_back_on(monkeypatch, sso_users_path):
    from fastapi import HTTPException

    from student_bot.config import get_config
    from student_bot.web.auth import require_access

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    _, cb_resp = _sso_login(monkeypatch, {"kthid": "u1rec", "username": "recorded"}, {})
    assert cb_resp.status_code == 303
    assert sso_users_path.read_text(encoding="utf-8") == "u1rec # recorded\n"

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    client, cb_resp = _sso_login(monkeypatch, {"kthid": "u1rec", "username": "recorded"}, {})
    assert cb_resp.status_code == 303
    assert client.get("/api/health").status_code == 200
    ctx = require_access(_kth_request("recorded", "u1rec"), get_config())
    assert ctx.user == "kth:recorded"
    assert ctx.is_admin is False

    # An account in neither file: same 403 as before, and nothing is written.
    client, cb_resp = _sso_login(monkeypatch, {"kthid": "u1stranger", "username": "stranger"}, {})
    assert cb_resp.status_code == 403
    assert "Åtkomst nekad" in cb_resp.text and "stranger" in cb_resp.text
    assert client.get("/api/health").status_code == 403
    with pytest.raises(HTTPException) as exc_info:
        require_access(_kth_request("stranger", "u1stranger"), get_config())
    assert exc_info.value.status_code == 403
    assert exc_info.value.detail == (
        "Åtkomst nekad: KTH-kontot 'stranger' finns inte i listan över tillåtna användare."
    )
    assert sso_users_path.read_text(encoding="utf-8") == "u1rec # recorded\n"


def test_sso_users_file_never_grants_admin_or_basic_login(monkeypatch, tmp_path):
    import base64 as b64
    from types import SimpleNamespace

    from fastapi import HTTPException

    from student_bot.web.auth import basic_auth, hash_password, require_access

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    monkeypatch.setenv("WEB_ACCESS_TOKEN", "tok")
    record = hash_password("pw")
    line = f"someone:{record}:admin"
    sso_file = tmp_path / "web_users_sso"
    sso_file.write_text(line + "\n", encoding="utf-8")
    (tmp_path / "web_users").write_text("", encoding="utf-8")
    cfg = _web_cfg(sso_file)
    cfg.web.users_file = str(tmp_path / "web_users")

    # Only the exact line text matches, never the part before the first colon.
    with pytest.raises(HTTPException) as exc_info:
        require_access(_kth_request("someone", "u1someone"), cfg)
    assert exc_info.value.status_code == 403
    ctx = require_access(_kth_request(line, ""), cfg)
    assert ctx.is_admin is False

    auth_header = "Basic " + b64.b64encode(b"someone:pw").decode()
    request = SimpleNamespace(headers={"Authorization": auth_header})
    assert basic_auth(request, cfg) is None


def test_removing_line_revokes_account(monkeypatch, tmp_path):
    from fastapi import HTTPException

    from student_bot.web.auth import require_access

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    monkeypatch.setattr("student_bot.web.auth.load_users_file", lambda path: {})
    sso_file = tmp_path / "web_users_sso"
    sso_file.write_text("alpha\nbeta\n", encoding="utf-8")
    cfg = _web_cfg(sso_file)

    assert require_access(_kth_request("alpha", "u1alpha"), cfg).user == "kth:alpha"
    sso_file.write_text("beta\n", encoding="utf-8")
    with pytest.raises(HTTPException) as exc_info:
        require_access(_kth_request("alpha", "u1alpha"), cfg)
    assert exc_info.value.status_code == 403
    # Matching by kthid works the same way.
    sso_file.write_text("u1alpha\n", encoding="utf-8")
    assert require_access(_kth_request("alpha", "u1alpha"), cfg).user == "kth:alpha"


@pytest.mark.parametrize(
    "bad_name",
    [
        "bad:name",
        "bad\nname",
        "#comment",
        "has space",
        "a" * 65,
        "",
        "abc\n",
        "åsa",
        "u１２３",
    ],
)
def test_invalid_names_are_not_recorded(monkeypatch, sso_users_path, bad_name):
    from student_bot.config import get_config
    from student_bot.web.auth import enrol_sso_user

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    client, cb_resp = _sso_login(monkeypatch, {"kthid": "", "username": bad_name}, {})
    assert cb_resp.status_code == 303
    assert client.get("/api/health").status_code == 200
    enrol_sso_user(get_config(), kthid=bad_name, username=bad_name)
    assert not sso_users_path.exists()

    # The 64-character boundary is still accepted.
    enrol_sso_user(get_config(), kthid="a" * 64, username=None)
    assert sso_users_path.read_text(encoding="utf-8") == "a" * 64 + "\n"


def test_enrol_starts_new_line_after_file_without_trailing_newline(monkeypatch, tmp_path):
    from student_bot.web.auth import enrol_sso_user, load_sso_users_file

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    sso_file = tmp_path / "web_users_sso"
    sso_file.write_text("alpha", encoding="utf-8")
    enrol_sso_user(_web_cfg(sso_file), kthid=None, username="beta")
    assert sso_file.read_text(encoding="utf-8") == "alpha\nbeta\n"
    assert load_sso_users_file(sso_file) == {"alpha", "beta"}


def test_unwritable_sso_users_file_does_not_block_login(monkeypatch, caplog, sso_users_path):
    import logging

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    sso_users_path.parent.write_text("a regular file, not a directory", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="student_bot.web.auth"):
        client, cb_resp = _sso_login(
            monkeypatch, {"kthid": "u1zz", "username": "unwritable_student"}, {}
        )
    assert cb_resp.status_code == 303
    assert client.get("/api/health").status_code == 200
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "could not record a KTH SSO account" in warnings[0].getMessage()
    assert "unwritable_student" not in warnings[0].getMessage()
    assert "u1zz" not in warnings[0].getMessage()


def test_load_sso_users_file_ignores_comments_and_blank_lines(tmp_path):
    from student_bot.web.auth import load_sso_users_file

    sso_file = tmp_path / "web_users_sso"
    assert load_sso_users_file(sso_file) == set()
    sso_file.write_text("# header\n\n  alpha  \n#beta\n\tgamma\n   \n", encoding="utf-8")
    assert load_sso_users_file(sso_file) == {"alpha", "gamma"}


def test_empty_sso_users_file_disables_recording_and_matching(monkeypatch, caplog, tmp_path):
    import logging

    from fastapi import HTTPException

    from student_bot.web import auth
    from student_bot.web.auth import enrol_sso_user, is_sso_enrolled, require_access

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    monkeypatch.setattr(auth, "load_users_file", lambda path: {})
    read_paths = []
    monkeypatch.setattr(auth, "load_sso_users_file", lambda path: read_paths.append(path) or set())
    cfg = _web_cfg("")

    with caplog.at_level(logging.WARNING, logger="student_bot.web.auth"):
        enrol_sso_user(cfg, kthid="u1beta", username="beta")
    assert caplog.records == []
    assert is_sso_enrolled(cfg, "beta", "u1beta") is False
    with pytest.raises(HTTPException):
        require_access(_kth_request("beta", "u1beta"), cfg)
    assert read_paths == []


def test_sso_session_without_identity_does_not_match_fallback_name(monkeypatch, tmp_path):
    from fastapi import HTTPException

    from student_bot.web.auth import require_access

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    monkeypatch.setattr("student_bot.web.auth.load_users_file", lambda path: {})
    sso_file = tmp_path / "web_users_sso"
    sso_file.write_text("sso_user\n", encoding="utf-8")
    with pytest.raises(HTTPException):
        require_access(_kth_request("", ""), _web_cfg(sso_file))


def test_concurrent_enrolment_writes_each_name_once(tmp_path):
    import threading

    from student_bot.web.auth import enrol_sso_user

    sso_file = tmp_path / "nested" / "web_users_sso"
    cfg = _web_cfg(sso_file)
    names = [f"shared{i % 3}" for i in range(30)] + [f"own{i}" for i in range(30)]
    barrier = threading.Barrier(len(names))

    def worker(name):
        barrier.wait()
        enrol_sso_user(cfg, kthid=name, username=None)

    threads = [threading.Thread(target=worker, args=(n,)) for n in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    lines = sso_file.read_text(encoding="utf-8").splitlines()
    assert sorted(lines) == sorted(set(names))


@pytest.mark.parametrize("other", ["bobby", "bo", "Bob", "BOB"])
def test_sso_file_match_is_exact_and_case_sensitive(monkeypatch, sso_users_path, other):
    from fastapi import HTTPException

    from student_bot.config import get_config
    from student_bot.web.auth import require_access

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    sso_users_path.parent.mkdir(parents=True)
    sso_users_path.write_text("bob\n", encoding="utf-8")

    _, cb_resp = _sso_login(monkeypatch, {"kthid": "u1bob", "username": "bob"}, {})
    assert cb_resp.status_code == 303
    _, cb_resp = _sso_login(monkeypatch, {"kthid": "u1other", "username": other}, {})
    assert cb_resp.status_code == 403
    with pytest.raises(HTTPException) as exc_info:
        require_access(_kth_request(other, "u1other"), get_config())
    assert exc_info.value.status_code == 403


def test_callback_matches_kthid_in_sso_file(monkeypatch, sso_users_path):
    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    sso_users_path.parent.mkdir(parents=True)
    sso_users_path.write_text("u1kthsso\n", encoding="utf-8")

    client, cb_resp = _sso_login(monkeypatch, {"kthid": "u1kthsso", "username": "notlisted"}, {})
    assert cb_resp.status_code == 303
    assert client.get("/api/health").status_code == 200
    # Nothing is written while the list is required.
    assert sso_users_path.read_bytes() == b"u1kthsso\n"


def test_non_utf8_sso_file_still_works(monkeypatch, sso_users_path):
    from fastapi import HTTPException

    from student_bot.config import get_config
    from student_bot.web.auth import is_sso_enrolled, require_access

    sso_users_path.parent.mkdir(parents=True)
    sso_users_path.write_bytes(b"# tillf\xe4lligt\nbob\n")

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    _, cb_resp = _sso_login(monkeypatch, {"kthid": "u1new", "username": "newcomer"}, {})
    assert cb_resp.status_code == 303
    assert sso_users_path.read_bytes() == b"# tillf\xe4lligt\nbob\nu1new # newcomer\n"
    assert is_sso_enrolled(get_config(), "bob") is True

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    client, cb_resp = _sso_login(monkeypatch, {"kthid": "u1bob", "username": "bob"}, {})
    assert cb_resp.status_code == 303
    assert client.get("/api/health").status_code == 200
    _, cb_resp = _sso_login(monkeypatch, {"kthid": "u1stranger", "username": "stranger"}, {})
    assert cb_resp.status_code == 403
    with pytest.raises(HTTPException) as exc_info:
        require_access(_kth_request("stranger", "u1stranger"), get_config())
    assert exc_info.value.status_code == 403


def test_sso_file_with_utf8_bom_matches_first_name(monkeypatch, tmp_path):
    from student_bot.web.auth import enrol_sso_user, load_sso_users_file, require_access

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    monkeypatch.setattr("student_bot.web.auth.load_users_file", lambda path: {})
    sso_file = tmp_path / "web_users_sso"
    sso_file.write_bytes(b"\xef\xbb\xbfalpha\nbeta\n")
    cfg = _web_cfg(sso_file)

    assert load_sso_users_file(sso_file) == {"alpha", "beta"}
    assert require_access(_kth_request("alpha", "u1alpha"), cfg).user == "kth:alpha"
    enrol_sso_user(cfg, kthid="alpha", username=None)
    assert sso_file.read_bytes() == b"\xef\xbb\xbfalpha\nbeta\n"


def test_directory_in_place_of_sso_file_gives_403(monkeypatch, caplog, sso_users_path):
    import logging

    from fastapi import HTTPException

    from student_bot.config import get_config
    from student_bot.web.auth import require_access

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    sso_users_path.mkdir(parents=True)

    with caplog.at_level(logging.WARNING, logger="student_bot.web.auth"):
        _, cb_resp = _sso_login(monkeypatch, {"kthid": "u1dir", "username": "dir_student"}, {})
        assert cb_resp.status_code == 403
        with pytest.raises(HTTPException) as exc_info:
            require_access(_kth_request("dir_student", "u1dir"), get_config())
        assert exc_info.value.status_code == 403
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings and all("could not read the KTH SSO account list" in w for w in warnings)
    assert not any("dir_student" in w or "u1dir" in w for w in warnings)


def test_username_recorded_when_kthid_is_unrecordable(monkeypatch, sso_users_path):
    from student_bot.config import get_config
    from student_bot.web.auth import require_access

    identity = {"kthid": "bad:kthid", "username": "abc123"}
    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    _, cb_resp = _sso_login(monkeypatch, identity, {})
    assert cb_resp.status_code == 303
    assert sso_users_path.read_text(encoding="utf-8") == "abc123\n"

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    client, cb_resp = _sso_login(monkeypatch, identity, {})
    assert cb_resp.status_code == 303
    assert client.get("/api/health").status_code == 200
    assert require_access(_kth_request("abc123", "bad:kthid"), get_config()).is_admin is False


def test_unrecordable_account_is_let_in_and_warned_once(monkeypatch, caplog, sso_users_path):
    import logging

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    with caplog.at_level(logging.WARNING, logger="student_bot.web.auth"):
        _, cb_resp = _sso_login(monkeypatch, {"kthid": "bad kthid", "username": "bad:name"}, {})
    assert cb_resp.status_code == 303
    assert not sso_users_path.exists()
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "let in but could not be recorded" in warnings[0]
    assert "bad:name" not in warnings[0] and "bad kthid" not in warnings[0]


def test_sso_file_bare_name_never_grants_basic_login(monkeypatch, tmp_path):
    import base64 as b64
    from types import SimpleNamespace

    from student_bot.web.auth import basic_auth

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    monkeypatch.setenv("WEB_ACCESS_TOKEN", "tok")
    sso_file = tmp_path / "web_users_sso"
    sso_file.write_text("bobby\n", encoding="utf-8")
    (tmp_path / "web_users").write_text("", encoding="utf-8")
    cfg = _web_cfg(sso_file)
    cfg.web.users_file = str(tmp_path / "web_users")

    for password in ("", "pw", "bobby"):
        auth_header = "Basic " + b64.b64encode(f"bobby:{password}".encode()).decode()
        request = SimpleNamespace(headers={"Authorization": auth_header})
        assert basic_auth(request, cfg) is None, password


def test_damaged_byte_inside_name_matches_nobody(monkeypatch, sso_users_path):
    from fastapi import HTTPException

    from student_bot.config import get_config
    from student_bot.web.auth import require_access

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    sso_users_path.parent.mkdir(parents=True)
    sso_users_path.write_bytes(b"b\xffob\n")

    _, cb_resp = _sso_login(monkeypatch, {"kthid": "u1bob", "username": "bob"}, {})
    assert cb_resp.status_code == 403
    with pytest.raises(HTTPException) as exc_info:
        require_access(_kth_request("bob", "u1bob"), get_config())
    assert exc_info.value.status_code == 403


@pytest.mark.parametrize("name", ["alice", "bob"])
def test_only_newline_separates_names(monkeypatch, sso_users_path, name):
    from fastapi import HTTPException

    from student_bot.config import get_config
    from student_bot.web.auth import require_access

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    sso_users_path.parent.mkdir(parents=True)
    # A form feed (also \v, U+2028 ...) inside a line does not start a new name.
    sso_users_path.write_bytes(b"alice\x0cbob\n")

    _, cb_resp = _sso_login(monkeypatch, {"kthid": f"u1{name}", "username": name}, {})
    assert cb_resp.status_code == 403
    with pytest.raises(HTTPException) as exc_info:
        require_access(_kth_request(name, f"u1{name}"), get_config())
    assert exc_info.value.status_code == 403


def test_name_punctuation_is_recorded_unchanged(monkeypatch, sso_users_path):
    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    _, cb_resp = _sso_login(monkeypatch, {"kthid": "", "username": "a.b_c-d"}, {})
    assert cb_resp.status_code == 303
    assert sso_users_path.read_text(encoding="utf-8") == "a.b_c-d\n"


@pytest.mark.parametrize("recorded", ["u1abc9zz", "bobby"], ids=["kthid", "username"])
def test_account_recorded_under_either_name_is_not_added_again(
    monkeypatch, sso_users_path, recorded
):
    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    sso_users_path.parent.mkdir(parents=True)
    sso_users_path.write_text(f"{recorded}\n", encoding="utf-8")

    _, cb_resp = _sso_login(monkeypatch, {"kthid": "u1abc9zz", "username": "bobby"}, {})
    assert cb_resp.status_code == 303
    assert sso_users_path.read_text(encoding="utf-8") == f"{recorded}\n"


def test_kthid_is_recorded_because_base64_guess_can_alter_a_username(monkeypatch, sso_users_path):
    """The base64 guess turns the username `amhh` into `jha`; a `u1...` kthid never changes."""
    from fastapi import HTTPException

    from student_bot.config import get_config
    from student_bot.web.auth import require_access
    from student_bot.web.kth_oidc import extract_user_identity

    first = extract_user_identity({"username": "amhh", "kthid": "u1bbbbbb"})
    assert first == {"kthid": "u1bbbbbb", "username": "jha"}

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    _, cb_resp = _sso_login(monkeypatch, first, {})
    assert cb_resp.status_code == 303
    # The kthid is matched; `jha` is only a note.
    assert sso_users_path.read_text(encoding="utf-8") == "u1bbbbbb # jha\n"

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    other = extract_user_identity({"username": "jha", "kthid": "u1aaaaaa"})
    assert other == {"kthid": "u1aaaaaa", "username": "jha"}
    _, cb_resp = _sso_login(monkeypatch, other, {})
    assert cb_resp.status_code == 403
    with pytest.raises(HTTPException) as exc_info:
        require_access(_kth_request("jha", "u1aaaaaa"), get_config())
    assert exc_info.value.status_code == 403
    client, cb_resp = _sso_login(monkeypatch, first, {})
    assert cb_resp.status_code == 303
    assert client.get("/api/health").status_code == 200


def test_kthid_alone_when_username_is_unrecordable(monkeypatch, sso_users_path):
    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    _, cb_resp = _sso_login(monkeypatch, {"kthid": "u1abc123", "username": "bad # name"}, {})
    assert cb_resp.status_code == 303
    assert sso_users_path.read_text(encoding="utf-8") == "u1abc123\n"


@pytest.mark.parametrize(
    ("content", "admitted", "refused"),
    [
        ("bob # the new TA\n", ["bob"], ["the", "TA", "the new TA", "bob # the new TA"]),
        ("# bob\n", [], ["bob"]),
        ("bob junk\n", [], ["bob", "junk"]),
        ("bob # a # b\n", ["bob"], ["a", "b", "bob # a", "a # b"]),
    ],
    ids=["note", "comment", "two-words", "two-hashes"],
)
def test_hand_written_lines_match_only_text_before_hash(
    monkeypatch, tmp_path, content, admitted, refused
):
    from fastapi import HTTPException

    from student_bot.web.auth import require_access

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    monkeypatch.setattr("student_bot.web.auth.load_users_file", lambda path: {})
    sso_file = tmp_path / "web_users_sso"
    sso_file.write_text(content, encoding="utf-8")
    cfg = _web_cfg(sso_file)

    for name in admitted:
        assert require_access(_kth_request(name, ""), cfg).user == f"kth:{name}"
    for name in refused:
        with pytest.raises(HTTPException) as exc_info:
            require_access(_kth_request(name, ""), cfg)
        assert exc_info.value.status_code == 403, name


def test_line_with_two_hashes_is_cut_at_the_first(monkeypatch, sso_users_path):
    """`u1abc123 # note # bob` lists only u1abc123; `bob` after the second # is note text."""
    from fastapi import HTTPException

    from student_bot.config import get_config
    from student_bot.web.auth import require_access

    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "true")
    sso_users_path.parent.mkdir(parents=True)
    sso_users_path.write_text("u1abc123 # note # bob\n", encoding="utf-8")

    _, cb_resp = _sso_login(monkeypatch, {"kthid": "u1zzzzzz", "username": "bob"}, {})
    assert cb_resp.status_code == 403
    with pytest.raises(HTTPException) as exc_info:
        require_access(_kth_request("bob", "u1zzzzzz"), get_config())
    assert exc_info.value.status_code == 403
    _, cb_resp = _sso_login(monkeypatch, {"kthid": "u1abc123", "username": "other"}, {})
    assert cb_resp.status_code == 303


def test_username_in_a_note_is_not_already_recorded(monkeypatch, sso_users_path):
    monkeypatch.setenv("KTH_OIDC_REQUIRE_WHITELIST", "false")
    sso_users_path.parent.mkdir(parents=True)
    sso_users_path.write_text("u1abc9zz # bobby\n", encoding="utf-8")

    _, cb_resp = _sso_login(monkeypatch, {"kthid": "", "username": "bobby"}, {})
    assert cb_resp.status_code == 303
    assert sso_users_path.read_text(encoding="utf-8") == "u1abc9zz # bobby\nbobby\n"
