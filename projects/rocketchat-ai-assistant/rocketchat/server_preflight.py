"""Read-only checks before company-server deployment; not a production approval."""
from __future__ import annotations

import argparse
import ipaddress
from pathlib import Path
from urllib.parse import urlparse

REQUIRED = (
    "ROCKETCHAT_PUBLIC_URL", "REVIEW_PUBLIC_URL", "RC_BIND_ADDRESS",
    "REVIEW_BIND_ADDRESS", "RC_ADMIN_USERNAME", "RC_ADMIN_EMAIL",
    "RC_ADMIN_PASSWORD", "REPORT_DB_PASSWORD", "OLLAMA_BASE_URL",
)


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"Invalid environment line {number}")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def check(values: dict[str, str]) -> list[str]:
    errors = [f"Missing {key}" for key in REQUIRED if not values.get(key)]
    for key in ("ROCKETCHAT_PUBLIC_URL", "REVIEW_PUBLIC_URL"):
        parsed = urlparse(values.get(key, ""))
        if parsed.scheme != "https" or not parsed.hostname or parsed.path not in ("", "/"):
            errors.append(f"{key} must be an HTTPS origin without a path")
        if parsed.hostname and (parsed.hostname.endswith(".example.com") or parsed.hostname in {"localhost", "127.0.0.1"}):
            errors.append(f"{key} must use the real company domain")
    if values.get("ROCKETCHAT_PUBLIC_URL") == values.get("REVIEW_PUBLIC_URL"):
        errors.append("Chat and review URLs must be distinct origins")
    for key in ("RC_BIND_ADDRESS", "REVIEW_BIND_ADDRESS"):
        try:
            if not ipaddress.ip_address(values.get(key, "")).is_loopback:
                errors.append(f"{key} must bind to loopback behind the HTTPS proxy")
        except ValueError:
            errors.append(f"{key} must be a loopback IP address")
    for key in ("RC_PORT", "REVIEW_PORT"):
        if key in values and (not values[key].isdigit() or not 1 <= int(values[key]) <= 65535):
            errors.append(f"{key} must be a valid TCP port")
    if values.get("RC_PORT", "3000") == values.get("REVIEW_PORT", "8003"):
        errors.append("Chat and review bind ports must differ")
    if values.get("RC_ADMIN_USERNAME", "").startswith("poc-") or "replace-" in values.get("RC_ADMIN_USERNAME", ""):
        errors.append("RC_ADMIN_USERNAME must be a non-demo company account")
    email = values.get("RC_ADMIN_EMAIL", "")
    if "@" not in email or email.endswith(("example.com", "example.invalid")) or "replace-" in email:
        errors.append("RC_ADMIN_EMAIL must be a real company mailbox")
    for key in ("RC_ADMIN_PASSWORD", "REPORT_DB_PASSWORD"):
        value = values.get(key, "")
        if len(value) < 24 or value.startswith("replace-"):
            errors.append(f"{key} needs an independent random value of at least 24 characters")
    if values.get("RC_ADMIN_PASSWORD") and values.get("RC_ADMIN_PASSWORD") == values.get("REPORT_DB_PASSWORD"):
        errors.append("Administrator and database passwords must differ")
    ollama = urlparse(values.get("OLLAMA_BASE_URL", ""))
    if ollama.scheme not in {"http", "https"} or not ollama.hostname:
        errors.append("OLLAMA_BASE_URL must be a reachable HTTP(S) origin")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("env_file", type=Path, help="private Docker Compose env file")
    args = parser.parse_args()
    values = read_env(args.env_file)
    errors = check(values)
    for error in errors:
        print("FAIL:", error)
    if errors:
        print(f"Preflight failed: {len(errors)} configuration issue(s). No secret values were printed.")
        return 1
    print("Configuration checks passed. This does not approve production deployment.")
    print("Still required: TLS proxy, DNS, real account/team provisioning, MongoDB security, backups, access policy, and load test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
