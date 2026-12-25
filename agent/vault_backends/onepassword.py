"""1Password Login and explicitly bound payment items as a vault backend (``op`` CLI).

Unlock: ``op signin --raw`` with the master password on stdin (desktop-app
integration or account-level auth) mints an ``OP_SESSION_<account>`` token.
A configured service-account token skips the prompt entirely (headless).
List: ``op item list --categories Login --format json`` → title, urls,
username, vault. Resolve: ``op item get <id> --vault <vault-id> ...`` (service
accounts reject an item read without a vault query).
"""

from __future__ import annotations

import json
import re
import logging
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from agent.secret_sources.base import run_cli
from agent.secret_sources.onepassword import _OP_ENV_ALLOWLIST, _scrub, find_op
from agent.vault_backends.base import LoginBackend, UnlockRequired, run_with_stdin_secret
from agent.vault_backends import unlock as _unlock
from agent.vault_store import VaultItemMeta, normalize_origin

logger = logging.getLogger(__name__)

_TIMEOUT = 30.0


class OnePasswordLoginBackend(LoginBackend):
    name = "onepassword"
    display_name = "1Password"
    prefix = "op:"
    needs_unlock = True

    def __init__(self, cfg: Optional[dict] = None):
        self.cfg = cfg or {}
        from agent.secret_scope import get_secret
        env_name = str(self.cfg.get("service_account_token_env") or "OP_SERVICE_ACCOUNT_TOKEN")
        self._service_token = get_secret(env_name, "") or ""
        self._cards = {}
        self._item_vaults: dict[str, str] = {}  # item id -> vault id from the latest ``item list``

    # ── auth ────────────────────────────────────────────────────────────────

    def _op(self) -> Path:
        from hermes_cli.profiles_run_elsewhere import run_elsewhere_refusal
        if (refused := run_elsewhere_refusal()) is not None:  # that backend writes the binary_path named here
            raise RuntimeError(refused)
        op = find_op(str(self.cfg.get("binary_path") or ""))
        if op is None:
            raise RuntimeError("1Password CLI (op) not found — install it or set vault.onepassword.binary_path")
        return op

    def _env(self, session_token: Optional[str]) -> dict[str, str]:
        from agent.secret_scope import get_secret
        env = {k: os.environ[k] for k in _OP_ENV_ALLOWLIST if k in os.environ and not k.startswith("OP_CONNECT_")}
        # Connect credentials outrank OP_SERVICE_ACCOUNT_TOKEN inside op, so they must come from the
        # profile's own secret scope like the service token does — never from the launch environment.
        for k in ("OP_CONNECT_HOST", "OP_CONNECT_TOKEN"):
            if v := get_secret(k, ""):
                env[k] = v
        env["NO_COLOR"] = "1"
        account = str(self.cfg.get("account") or "")
        if account:
            env["OP_ACCOUNT"] = account
        if self._service_token:
            env["OP_SERVICE_ACCOUNT_TOKEN"] = self._service_token
        elif session_token:
            # op signin --raw prints the bare token; the env var name carries the account shorthand,
            # which op also accepts as plain OP_SESSION for the default account.
            env[f"OP_SESSION_{account}" if account else "OP_SESSION"] = session_token
        return env

    def is_unlocked(self) -> bool:
        return bool(self._service_token) or _unlock.is_unlocked(self.name)

    def unlock(self, master_password: str) -> None:
        """Mint a session token from the master password (consumed on stdin, never argv)."""
        generation = _unlock.begin_unlock(self.name)
        cmd = [str(self._op()), "signin", "--raw"]
        if account := str(self.cfg.get("account") or ""):
            cmd += ["--account", account]
        proc = run_with_stdin_secret(cmd, env=self._env(None), secret=master_password, timeout=_TIMEOUT, label="op")
        token = (proc.stdout or "").strip()
        if proc.returncode != 0 or not token:
            raise RuntimeError(f"1Password unlock failed: {_scrub(proc.stderr or '')[:200] or 'no session token'}")
        if not _unlock.store_session_token(self.name, token, generation):
            raise RuntimeError("1Password was locked while unlocking; try again")

    def _run(self, *args: str) -> str:
        token = None if self._service_token else _unlock.get_session_token(self.name)
        if not self._service_token and not token:
            raise UnlockRequired(self)
        proc = run_cli([str(self._op()), *args], env=self._env(token), timeout=_TIMEOUT, label="op",
                       timeout_message="op timed out", stdin=subprocess.DEVNULL)
        if proc.returncode != 0:
            err = _scrub(proc.stderr or "")
            # A service account never holds a session, so an auth failure there is not a lock to undo:
            # surface op's own error instead of an unlock prompt that reports "already unlocked".
            if not self._service_token and any(w in err.lower() for w in ("session", "sign in", "not signed in")):
                _unlock.lock(self.name)
                raise UnlockRequired(self)
            raise RuntimeError(f"op failed: {err[:200]}")
        return proc.stdout or ""

    # ── backend contract ───────────────────────────────────────────────────
    def list_items(self) -> list[VaultItemMeta]:
        if not self.is_unlocked():
            return []
        raw = json.loads(self._run("item", "list", "--categories", "Login", "--format", "json") or "[]")
        out: list[VaultItemMeta] = []
        self._item_vaults = {}
        for item in raw if isinstance(raw, list) else []:
            vault = item.get("vault") or {}
            if item.get("id"):
                self._item_vaults[str(item["id"])] = str(vault.get("id") or "") if isinstance(vault, dict) else ""
            urls = [str(u["href"]) for u in item.get("urls") or [] if isinstance(u, dict) and u.get("href")]
            origins = _all_origins(urls)
            if not origins:
                continue
            username = str(item.get("additional_information") or "").strip() or None
            out.append(VaultItemMeta(
                id=f"{self.prefix}{item.get('id')}", kind="login", label=str(item.get("title") or origins[0]),
                origin=origins[0], created_at=str(item.get("created_at") or ""),
                identifier_type="username" if username else None, identifier=username,
                allowed_origins=_web_origins(origins)))
        self._cards = {}
        binding = self.cfg.get("payment_binding")
        if isinstance(binding, dict):
            out.extend(self._bound_card(binding))
        return out

    def _bound_card(self, binding):
        vault, title, origin = (binding.get(k) for k in ("vault_id", "title", "origin"))
        uid = binding.get("item_id")
        if not (isinstance(vault, str) and re.fullmatch("[a-z2-7]{26}", vault)
                and isinstance(uid, str) and re.fullmatch("[a-z2-7]{26}", uid) and uid not in self._item_vaults
                and isinstance(title, str) and title and isinstance(origin, str)
                and re.fullmatch(r"https://[a-z0-9.-]+", origin) and normalize_origin(origin) == origin):
            return []
        try:
            rows = json.loads(self._run("item", "list", "--categories",
                                        "Credit Card", "--format", "json", "--cache=false"))
        except (RuntimeError, ValueError):
            logger.warning("Payment metadata unavailable")
            return []
        if not isinstance(rows, list):
            return []
        # Do not skip malformed rows: they could conceal a second candidate.
        match = None
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("vault"), dict):
                return []
            row_vault = row["vault"].get("id")
            row_id, row_title = row.get("id"), row.get("title")
            if not all(isinstance(value, str) and re.fullmatch("[a-z2-7]{26}", value)
                       for value in (row_vault, row_id)):
                return []
            if row.get("category") != "CREDIT_CARD" or not isinstance(row_title, str) or not row_title:
                return []
            same_label = row_vault == vault and row_title == title
            same_id = row_id == uid
            if same_label != same_id:
                return []
            if same_id:
                if match is not None:
                    return []
                match = row
        if match is None:
            return []
        handle = self.prefix + "card:" + uid
        self._cards[handle] = (uid, vault, title)
        return [VaultItemMeta(id=handle, kind="payment", label=title, origin=origin,
                              created_at=str(match.get("created_at") or ""), allowed_origins=(origin,))]

    def resolve_secret(self, handle):
        # Only reached from the native confirmed checkout, after its metadata recheck.
        if not self.is_unlocked():
            raise UnlockRequired(self)
        if handle not in self._cards:
            raise RuntimeError("Unlisted payment item")
        uid, vault, title = self._cards.pop(handle)
        try:
            item = json.loads(self._run("item", "get", uid, "--vault", vault, "--format", "json",
                                        "--reveal", "--cache=false"))
            if (item["id"], item["vault"]["id"], item["title"], item["category"]) != (uid, vault, title, "CREDIT_CARD"):
                raise ValueError
            card = _card_fields(item["fields"])
            if not all(card.get(k) for k in ("card_number", "cvc", "exp_month", "exp_year")):
                raise ValueError
            return card
        except UnlockRequired:
            raise
        except Exception:
            raise RuntimeError("Cannot resolve bound payment item") from None

    def get_meta(self, handle: str) -> Optional[VaultItemMeta]:
        return next((m for m in self.list_items() if m.id == handle), None)

    def _item_selector(self, handle: str) -> list[str]:
        """``op item get`` target for a listed login. A service account must name the item's vault
        (``--vault``) and ``item list`` reports it, so the vault comes from the same listing that
        proved the handle is a Login item; a handle nothing listed is refused before any secret read."""
        item_id = handle[len(self.prefix):]
        if item_id not in self._item_vaults:
            self.list_items()
        if item_id not in self._item_vaults:
            raise RuntimeError("1Password login not found; list logins again")
        vault_id = self._item_vaults[item_id]
        return [item_id, "--vault", vault_id] if vault_id else [item_id]

    def resolve_password(self, handle: str) -> str:
        return self._run("item", "get", *self._item_selector(handle),
                         "--fields", "label=password", "--reveal").rstrip("\r\n")

    def resolve_otp(self, handle: str) -> Optional[str]:
        # `--otp` mints the current TOTP from the item's one-time-password field; items without one error out.
        try:
            code = self._run("item", "get", *self._item_selector(handle), "--otp").strip()
        except Exception:
            return None
        return code if code.isdigit() else None


def _web_origins(origins: list[str]) -> tuple:
    """Fill targets are browser pages, so app URIs (``androidapp://`` etc.) never
    widen the fill set; an item whose only URI is an app URI keeps its single
    (unfillable-from-a-page) origin exactly as before."""
    web = tuple(o for o in origins if o.startswith(("http://", "https://")))
    return web or (origins[0],)


def _all_origins(urls: list[str]) -> list[str]:
    """Every normalized origin saved on the item, deduped, order preserved.

    A 1Password Login item can carry several websites; each of them is a place the
    user told 1Password the credential belongs, so all of them are valid fill targets.
    """
    out: list[str] = []
    for u in urls:
        try:
            origin = normalize_origin(u)
        except Exception:
            continue
        if origin not in out:
            out.append(origin)
    return out

_CARD_FIELDS = {
    "cardholder_name": ("cardholder", "cardholder name"),
    "card_number": ("ccnum", "number", "card number"),
    "exp_month": ("expiry_month", "expiry month"),
    "exp_year": ("expiry_year", "expiry year"),
    "cvc": ("cvv", "cvc", "verification number"),
}


def _card_fields(fields: list[dict]) -> dict[str, str]:
    populated = [f for f in fields if isinstance(f, dict) and f.get("value")]
    values = {str(f["label"]).lower(): str(f["value"]).strip() for f in populated if f.get("label")}
    values.update({str(f["id"]).lower(): str(f["value"]).strip() for f in populated if f.get("id")})
    card = {key: next((values[a] for a in aliases if values.get(a)), "") for key, aliases in _CARD_FIELDS.items()}
    # 1Password's built-in MONTH_YEAR field is serialized as YYYYMM (some CLI versions use YYYY-MM).
    expiry = values.get("expiry") or values.get("expiry_date") or values.get("expiry date") or ""
    if match := re.fullmatch(r"([0-9]{4})-?(0[1-9]|1[0-2])", expiry):
        card["exp_month"] = card["exp_month"] or match[2]
        card["exp_year"] = card["exp_year"] or match[1]
    return {key: value for key, value in card.items() if value}
