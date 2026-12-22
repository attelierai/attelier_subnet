"""SN126 light validator; publishes weights by default, --dry-run simulates only."""

from __future__ import annotations

import argparse
import atexit
import contextlib
import fcntl
import hashlib
import json
import os
import sqlite3
import time
import urllib.parse
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from forge.inference.light_io import (
    MAX_RESPONSE_BYTES,
    STATUS_SCHEMA,
    LightError,
    _atomic_write,
    _burn_only_sequence,
    _outage_burn_sequence,
    _raw_public_key,
    _strict_json,
    _verify_ed25519,
    default_public_key,
    fetch_feed,
    final_allocation_public_key,
)
from forge.inference.light_registry import (
    ARCHIVE_URL,
    FINNEY_URL,
    RegistryError,
    verify_finalized_registry,
)
from forge.inference.prelaunch import DAY_MS, GENESIS, HOUR_MS, canonical, digest, simulate
from forge.inference.primary_follow import API_ALLOCATION_PUBLIC_KEY, PRIMARY_HOTKEY

DEFAULT_URL = "https://inference.attelier.ai/v1/subnet/126/light/latest"
DEFAULT_FINAL_ALLOCATION_URL = "https://inference.attelier.ai/v1/subnet/126/final-allocation/latest"
ENVELOPE_SCHEMA = "attelier/light-feed/v1"
BODY_SCHEMA = "attelier/light-input/v1"
DOMAIN = b"attelier/light-input/v1\0"
ENVELOPE_SCHEMA_V2 = "attelier/light-feed/v2"
BODY_SCHEMA_V2 = "attelier/light-input/v2"
DOMAIN_V2 = b"attelier/light-input/v2\0"
ENVELOPE_SCHEMA_V3 = "attelier/light-feed/v3"
BODY_SCHEMA_V3 = "attelier/light-input/v3"
DOMAIN_V3 = b"attelier/light-input/v3\0"
ENVELOPE_SCHEMA_V4 = "attelier/light-feed/v4"
BODY_SCHEMA_V4 = "attelier/light-input/v4"
DOMAIN_V4 = b"attelier/light-input/v4\0"
ENVELOPE_SCHEMA_V5 = "attelier/light-feed/v5"
BODY_SCHEMA_V5 = "attelier/light-input/v5"
DOMAIN_V5 = b"attelier/light-input/v5\0"
MAX_BUDGET_BPS = 1_000


def verify_feed(
    raw: bytes,
    public_key: str,
    *,
    now_ms: int | None = None,
    allow_live: bool = False,
) -> dict[str, Any]:
    """Authenticate and bind a gateway feed to one fresh SN126 M0 window."""
    if len(raw) > MAX_RESPONSE_BYTES:
        raise LightError("light_feed_too_large")
    envelope = _strict_json(raw)
    schema = envelope.get("schema")
    if set(envelope) != {"schema", "keyId", "body", "digest", "signature"} or schema not in {
        ENVELOPE_SCHEMA,
        ENVELOPE_SCHEMA_V2,
        ENVELOPE_SCHEMA_V3,
        ENVELOPE_SCHEMA_V4,
        ENVELOPE_SCHEMA_V5,
    }:
        raise LightError("light_envelope_schema")
    body = envelope.get("body")
    if not isinstance(body, dict):
        raise LightError("light_body_schema")
    required = {
        "schema",
        "network",
        "genesis",
        "netuid",
        "mechanism",
        "mode",
        "issuedAtMs",
        "expiresAtMs",
        "policy",
        "ledger",
        "registry",
    }
    expected_body = (
        BODY_SCHEMA_V5
        if schema == ENVELOPE_SCHEMA_V5
        else BODY_SCHEMA_V4
        if schema == ENVELOPE_SCHEMA_V4
        else BODY_SCHEMA_V3
        if schema == ENVELOPE_SCHEMA_V3
        else BODY_SCHEMA_V2
        if schema == ENVELOPE_SCHEMA_V2
        else BODY_SCHEMA
    )
    domain = (
        DOMAIN_V5
        if schema == ENVELOPE_SCHEMA_V5
        else DOMAIN_V4
        if schema == ENVELOPE_SCHEMA_V4
        else DOMAIN_V3
        if schema == ENVELOPE_SCHEMA_V3
        else DOMAIN_V2
        if schema == ENVELOPE_SCHEMA_V2
        else DOMAIN
    )
    if set(body) != required or body.get("schema") != expected_body:
        raise LightError("light_body_schema")
    if (
        body.get("network") != "finney"
        or body.get("genesis") != GENESIS
        or body.get("netuid") != 126
        or body.get("mechanism") != 0
    ):
        raise LightError("light_namespace")
    if body.get("mode") not in {"shadow", "live"} or (body["mode"] == "live" and not allow_live):
        raise LightError("light_mode")
    if any(not isinstance(body[key], dict) for key in ("policy", "ledger", "registry")):
        raise LightError("light_input_schema")
    if schema == ENVELOPE_SCHEMA_V5 and (
        body["policy"].get("schema") != "attelier/prelaunch-policy/v5"
        or body["ledger"].get("schema") != "attelier/prelaunch-ledger/v5"
    ):
        raise LightError("light_v5_input_schema")
    key = _raw_public_key(public_key)
    if envelope.get("keyId") != hashlib.sha256(key).hexdigest() or envelope.get("digest") != digest(
        body
    ):
        raise LightError("light_digest_or_key")
    if not isinstance(envelope.get("signature"), str) or not _verify_ed25519(
        key, domain + canonical(body), envelope["signature"]
    ):
        raise LightError("light_signature")
    issued, expires = body.get("issuedAtMs"), body.get("expiresAtMs")
    if type(issued) is not int or type(expires) is not int or issued < 0 or expires <= issued:
        raise LightError("light_timing")
    ledger, policy = body["ledger"], body["policy"]
    simulation = policy.get("simulation") if isinstance(policy, dict) else None
    window = ledger.get("window") if isinstance(ledger, dict) else None
    window_ms = policy.get("windowMs", DAY_MS) if isinstance(policy, dict) else None
    if (
        not isinstance(window, dict)
        or type(window_ms) is not int
        or set(window) != {"startMs", "endMs"}
        or type(window.get("startMs")) is not int
        or type(window.get("endMs")) is not int
    ):
        raise LightError("light_timing")
    if window_ms not in {HOUR_MS, DAY_MS}:
        raise LightError("light_window")
    # Hourly accounting is the live rollout contract.  Retain daily shadow
    # receipts so historical review artifacts remain readable, but do not let a
    # daily live feed silently change the actual publication cadence.
    if body["mode"] == "live" and window_ms != HOUR_MS:
        raise LightError("light_live_window")
    if body["mode"] == "live" and simulation.get("serviceBudgetBps") != 500:
        raise LightError("light_live_budget")
    if issued != ledger.get("closedAtMs") or issued < window.get("endMs"):
        raise LightError("light_timing")
    if expires != window["endMs"] + window_ms or issued < window["endMs"]:
        raise LightError("light_timing")
    current = int(time.time() * 1000) if now_ms is None else now_ms
    if current < issued or current >= expires:
        raise LightError("light_expired_or_not_yet_valid")
    if (
        not isinstance(simulation, dict)
        or type(simulation.get("serviceBudgetBps")) is not int
        or not 0 < simulation["serviceBudgetBps"] <= MAX_BUDGET_BPS
    ):
        raise LightError("light_budget")
    if simulation.get("allocationMode", "target") != "fixed":
        raise LightError("light_policy_mode")
    return body


class LightRunner:
    """Stateful processor that only produces the existing unsigned simulation."""

    def __init__(
        self,
        state_dir: Path,
        public_key: str,
        *,
        registry_verifier: Callable[[dict[str, Any]], None] = verify_finalized_registry,
        allow_live: bool = False,
        writer_lock: bool = False,
    ) -> None:
        _raw_public_key(public_key)
        self.state_dir, self.public_key, self.registry_verifier, self.allow_live = (
            state_dir,
            public_key,
            registry_verifier,
            allow_live,
        )
        state_dir.mkdir(parents=True, exist_ok=True)
        self._lock = None
        if writer_lock:
            # Own this state directory for the process lifetime. The CLI also
            # takes this lock in dry-run so its review cannot advance a live
            # writer's accepted-feed state.
            self._lock = (state_dir / "light.lock").open("a+", encoding="utf8")
            try:
                fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                self._lock.close()
                raise LightError("light_writer_active") from error
        self.database = state_dir / "light.sqlite3"
        schema = (
            "CREATE TABLE IF NOT EXISTS feed ("
            "sequence INTEGER PRIMARY KEY, digest TEXT NOT NULL UNIQUE, "
            "raw BLOB NOT NULL, artifact BLOB NOT NULL)"
        )
        with sqlite3.connect(self.database) as connection:
            connection.execute(schema)
        self._rebuild_latest()

    def _connection(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database, timeout=30, isolation_level=None)

    def _latest(self, connection: sqlite3.Connection) -> tuple[int, str, bytes] | None:
        return connection.execute(
            "SELECT sequence, digest, artifact FROM feed ORDER BY sequence DESC LIMIT 1"
        ).fetchone()

    def _rebuild_latest(self) -> None:
        """Restore the cached file from durable state after an interrupted write."""
        try:
            with self._connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                latest = self._latest(connection)
                if latest is None:
                    connection.execute("COMMIT")
                    return
                artifact = json.loads(latest[2])
                path = self.state_dir / "latest-artifact.json"
                expected = canonical(artifact) + b"\n"
                if not path.is_file() or path.read_bytes() != expected:
                    _atomic_write(path, artifact)
                connection.execute("COMMIT")
        except (OSError, sqlite3.Error, json.JSONDecodeError, ValueError) as error:
            raise LightError("light_state_unavailable") from error

    def unavailable(self, reason: str) -> None:
        """Expose current unavailability without treating an old artifact as fresh."""
        status = {"schema": STATUS_SCHEMA, "status": "unavailable", "reason": reason}
        with contextlib.suppress(LightError):
            _atomic_write(self.state_dir / "status.json", status)

    def _ready(self, sequence: int, feed_digest: str) -> None:
        # A second process may have committed a newer window since this one
        # processed its input. Publish only the current durable head.
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            latest = self._latest(connection)
            if latest is not None and (sequence, feed_digest) == latest[:2]:
                _atomic_write(
                    self.state_dir / "status.json",
                    {
                        "schema": STATUS_SCHEMA,
                        "status": "ready",
                        "sequence": sequence,
                        "digest": feed_digest,
                    },
                )
            connection.execute("COMMIT")

    def process(self, raw: bytes, *, now_ms: int | None = None) -> dict[str, Any]:
        body = verify_feed(raw, self.public_key, now_ms=now_ms, allow_live=self.allow_live)
        sequence, feed_digest = body["ledger"]["sequence"], digest(body)
        try:
            # Strict input validation is deliberately complete before any RPC.
            artifact = simulate(body["ledger"], body["policy"], body["registry"])
        except (TypeError, ValueError, KeyError) as error:
            raise LightError("light_simulation_input") from error
        if (
            artifact.get("simulationOnly") is not True
            or artifact.get("publishable") is not False
            or artifact.get("chainCalls") != []
        ):
            raise LightError("light_unsigned_invariant")
        try:
            with self._connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                latest = self._latest(connection)
                if latest is not None:
                    if sequence < latest[0] or (sequence == latest[0] and feed_digest != latest[1]):
                        raise LightError("light_replay_or_rollback")
                    if sequence == latest[0]:
                        connection.execute("COMMIT")
                        self._ready(sequence, feed_digest)
                        return json.loads(latest[2])
                try:
                    self.registry_verifier(body["registry"])
                except (RegistryError, OSError, RuntimeError, ValueError, KeyError) as error:
                    raise LightError("light_registry_unavailable") from error
                encoded = canonical(artifact)
                _atomic_write(self.state_dir / "latest-artifact.json", artifact)
                connection.execute(
                    "INSERT INTO feed(sequence, digest, raw, artifact) VALUES (?, ?, ?, ?)",
                    (sequence, feed_digest, raw, encoded),
                )
                connection.execute("COMMIT")
        except LightError:
            raise
        except (OSError, sqlite3.Error, ValueError) as error:
            raise LightError("light_state_unavailable") from error
        self._ready(sequence, feed_digest)
        return artifact


def _network(value: str) -> str:
    if value == "finney":
        return value
    try:
        parsed = urllib.parse.urlparse(value)
        valid = (
            value.startswith(("ws://", "wss://"))
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
            and not parsed.fragment
            and not any(character.isspace() for character in value)
        )
        # Accessing port also rejects malformed or out-of-range ports.
        if valid and (parsed.port is None or parsed.port > 0):
            return value
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("use finney or an absolute ws:// or wss:// Finney RPC URL")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=Path(os.environ.get("STATE_DIR") or "/var/lib/attelier-light"),
    )
    parser.add_argument("--url", help="MiniMax gateway receipt URL")
    parser.add_argument(
        "--final-allocation-url",
        metavar="URL",
        default=os.environ.get("FINAL_ALLOCATION_URL") or None,
        help="Signed API-miner allocation endpoint",
    )
    parser.add_argument(
        "--final-allocation-public-key-file",
        type=Path,
        metavar="PATH",
        help="Pinned Ed25519 verifier key, raw base64 or public PEM",
    )
    parser.add_argument(
        "--role",
        "--api-role",
        dest="role",
        choices=["primary", "validator", "light"],
        default=os.environ.get("VALIDATOR_ROLE") or None,
        help=(
            "validator verifies the signed gateway feed directly (zero lag); "
            "primary is pinned to the primary hotkey; "
            "light copies finalized primary weights on chain."
        ),
    )
    parser.add_argument(
        "--im",
        choices=["minimax", "api"],
        default=os.environ.get("VALIDATOR_IM") or None,
        help="Select the incentive mechanism (api for SN126 Private API TEE; minimax for H3 GPU)",
    )
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=int(os.environ.get("INTERVAL_SECONDS") or "60"),
    )
    parser.add_argument(
        "--observe-api-allocation",
        metavar="URL",
        help="Check API allocations internally while continuing burn-only publication",
    )
    parser.add_argument(
        "--observe-api-public-key-file",
        type=Path,
        metavar="PATH",
        help="Pinned verifier key for the read-only API allocation observer",
    )
    parser.add_argument(
        "--continuity-max-hours",
        type=int,
        choices=[0, 2, 6],
        help="Bounded historical allocation for currently healthy workers; 0 disables",
    )
    parser.add_argument(
        "--burn-only",
        action="store_true",
        help="Publish only owner burn while authenticating and journalling feeds",
    )
    parser.add_argument("--once", action="store_true")
    parser.add_argument(
        "--network",
        "--subtensor-endpoint",
        type=_network,
        default=os.environ.get("BITTENSOR_NETWORK") or "finney",
        metavar="FINNEY_OR_WS_URL",
        help="Finney (default) or a custom WebSocket RPC used for all chain reads and publication",
    )
    # Existing service commands may still pass --live. Publication is now the
    # default; --dry-run always opts out, including with the old flag present.
    parser.add_argument("--live", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate only: do not load a wallet or publish weights",
    )
    parser.add_argument(
        "--wallet.name",
        "--wallet",
        dest="wallet",
        metavar="NAME",
        default=os.environ.get("WALLET_NAME") or None,
        help="Bittensor wallet name (or WALLET_NAME env); required unless --dry-run",
    )
    parser.add_argument(
        "--wallet.hotkey",
        "--hotkey",
        dest="hotkey",
        metavar="NAME",
        default=os.environ.get("WALLET_HOTKEY") or None,
        help="Bittensor hotkey name (or WALLET_HOTKEY env); required unless --dry-run",
    )
    parser.add_argument(
        "--wallet.path",
        "--wallet-path",
        dest="wallet_path",
        metavar="PATH",
        default=os.environ.get("WALLET_PATH") or None,
        help="Optional wallet directory (or WALLET_PATH env; default: ~/.bittensor/wallets)",
    )
    parser.add_argument(
        "--lock-dir",
        type=Path,
        default=Path(os.environ["LOCK_DIR"]) if os.environ.get("LOCK_DIR") else None,
        help=(
            "Optional publisher lock directory "
            "(default: /var/lib/attelier-light/publisher-locks for default state-dir, "
            "else <state-dir>/publisher-locks)"
        ),
    )
    parser.add_argument("--allow-http-fixture", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.interval_seconds <= 0:
        parser.error("--interval-seconds must be positive")
    if args.allow_http_fixture and os.environ.get("PYTEST_CURRENT_TEST") is None:
        parser.error("--allow-http-fixture is restricted to an explicit test fixture")
    if args.burn_only and args.dry_run:
        parser.error("--burn-only requires live publication")
    if (args.observe_api_allocation or args.observe_api_public_key_file) and not (
        args.burn_only and args.observe_api_allocation and args.observe_api_public_key_file
    ):
        parser.error("API observation requires --burn-only, an observer URL and verifier key")
    # Existing MiniMax services can select their receipt URL or continuity policy.
    # A new community installation needs only its own wallet.
    if args.role is None and args.im is not None:
        args.role = "primary"
    if (
        args.role is None
        and not args.burn_only
        and not args.final_allocation_url
        and args.url is None
        and args.continuity_max_hours is None
    ):
        args.role = "light"
    if args.role == "light" and (args.url is not None or args.continuity_max_hours is not None):
        parser.error(
            "light follows finalized primary weights without a gateway URL or H3 continuity"
        )
    args.url = args.url or DEFAULT_URL
    if args.continuity_max_hours is None:
        args.continuity_max_hours = 2
    if args.role == "light" and (
        args.im
        or args.final_allocation_url
        or args.final_allocation_public_key_file
        or args.burn_only
    ):
        parser.error("light follows the primary on chain and takes no gateway or burn options")
    if args.im == "minimax" and (
        args.final_allocation_url or args.final_allocation_public_key_file
    ):
        parser.error("MiniMax uses the H3 receipt feed")
    if args.role == "validator" and args.im is None and not args.final_allocation_url:
        args.im = "api"
    if args.im == "api":
        args.final_allocation_url = args.final_allocation_url or DEFAULT_FINAL_ALLOCATION_URL
    if args.burn_only and args.final_allocation_url:
        parser.error("use --burn-only by itself to run the dedicated burn publisher")
    if args.final_allocation_url and not args.dry_run and args.role not in {"primary", "validator"}:
        parser.error("live API allocation requires --role validator or --role primary")
    if args.final_allocation_public_key_file and not args.final_allocation_url:
        parser.error("an allocation key requires the API mechanism")
    if not args.dry_run and (not args.wallet or not args.hotkey):
        parser.error("--wallet.name and --wallet.hotkey are required unless --dry-run")
    private_rpc = (
        args.network
        if args.network != "finney"
        else str(os.environ.get("SUBTENSOR_PRIVATE_URL") or "").strip()
    )
    if private_rpc:
        registry_primary = private_rpc
        registry_fallbacks: tuple[str, ...] = (FINNEY_URL, ARCHIVE_URL)
    else:
        registry_primary = FINNEY_URL
        registry_fallbacks = (ARCHIVE_URL,)

    try:
        # Dry-run must not advance a running writer's local state. Each CLI
        # process owns its state directory; only publication loads a wallet.
        if args.final_allocation_url:
            from forge.inference.final_allocation import FinalAllocationRunner

            runner = FinalAllocationRunner(
                args.state_dir,
                (
                    final_allocation_public_key(args.final_allocation_public_key_file)
                    if args.final_allocation_public_key_file
                    else API_ALLOCATION_PUBLIC_KEY
                ),
                registry_verifier=partial(
                    verify_finalized_registry,
                    network=registry_primary,
                    fallback_networks=registry_fallbacks,
                ),
            )
        else:
            runner = LightRunner(
                args.state_dir,
                default_public_key(),
                allow_live=True,
                writer_lock=True,
                registry_verifier=partial(
                    verify_finalized_registry,
                    network=registry_primary,
                    fallback_networks=registry_fallbacks,
                ),
            )
    except (LightError, RegistryError, OSError, sqlite3.Error, ValueError) as error:
        reason = (
            str(error) if isinstance(error, (LightError, RegistryError)) else "light_unavailable"
        )
        print(reason, flush=True)
        raise SystemExit(1) from error
    publisher = None
    if not args.dry_run or args.role == "light":
        try:
            import bittensor as bt

            from forge.chain import BittensorChain
            from forge.inference.light_publication import LiveJournal, LivePublisher, SdkM0Publisher

            if not args.dry_run:
                wallet = bt.Wallet(
                    name=args.wallet,
                    hotkey=args.hotkey,
                    path=str(Path(args.wallet_path or "~/.bittensor/wallets").expanduser()),
                )
                if args.role == "primary" and wallet.hotkey.ss58_address != PRIMARY_HOTKEY:
                    raise LightError("light_primary_signer_mismatch")
                if args.role == "light" and wallet.hotkey.ss58_address == PRIMARY_HOTKEY:
                    raise LightError("light_requires_independent_wallet")
            chain = BittensorChain(
                "finney", 126, endpoint=None if args.network == "finney" else args.network
            )
            if not args.dry_run:
                lock_dir = (
                    args.lock_dir
                    if args.lock_dir is not None
                    else (
                        Path("/var/lib/attelier-light/publisher-locks")
                        if args.state_dir == Path("/var/lib/attelier-light")
                        else args.state_dir / "publisher-locks"
                    )
                )
                publisher = LivePublisher(
                    LiveJournal(args.state_dir / "light.sqlite3"),
                    SdkM0Publisher(
                        chain,
                        wallet,
                        wallet.hotkey.ss58_address,
                        lock_dir=lock_dir,
                    ),
                )
        except Exception as error:
            runner.unavailable("light_live_initialization")
            raise SystemExit(1) from error
    if args.role == "light":
        from forge.inference.primary_follow import follow_primary

        try:
            follow_primary(chain, runner, publisher, once=args.once, interval=args.interval_seconds)
        finally:
            chain.close()
        return
    if args.observe_api_allocation:
        from forge.inference.allocation_observer import start_allocation_observer

        observer, observer_stop = start_allocation_observer(
            args.state_dir / "api-observation",
            args.observe_api_allocation,
            args.observe_api_public_key_file,
            network=registry_primary,
            interval=args.interval_seconds,
            once=args.once,
            allow_http_fixture=args.allow_http_fixture,
        )
        atexit.register(observer_stop.set)
        if args.once:
            observer.join(timeout=30)
    missing_path = args.state_dir / "live-feed-missing.json"
    try:
        outage_state = _strict_json(missing_path.read_bytes()) if missing_path.exists() else {}
    except (OSError, LightError):
        outage_state = {}
    missing = outage_state.get("missingSinceMs")
    if type(missing) is not int:
        missing = None

    def continuity(now: int) -> tuple[dict[str, Any], dict[str, Any]] | None:
        if not args.continuity_max_hours:
            return None
        from forge.inference.light_continuity import select_continuity

        url = args.url.rsplit("/", 1)[0] + "/availability"
        return select_continuity(
            runner,
            fetch_feed(
                url,
                availability=True,
                allow_http_fixture=args.allow_http_fixture,
            ),
            now=now,
            max_hours=args.continuity_max_hours,
        )

    while True:
        try:
            if args.final_allocation_url:
                raw = fetch_feed(
                    args.final_allocation_url,
                    # At rollover the gateway waits up to 45s for finality.
                    # Keep the shorter timeout for all other requests.
                    timeout_seconds=55,
                    allow_http_fixture=args.allow_http_fixture,
                    production_path="/v1/subnet/126/final-allocation/latest",
                )
                body = runner.process(raw)
                if args.role == "primary" and body["primaryValidatorHotkey"] != PRIMARY_HOTKEY:
                    raise LightError("light_primary_signer_mismatch")
                artifact = None
            else:
                raw = fetch_feed(args.url, allow_http_fixture=args.allow_http_fixture)
                body = verify_feed(raw, default_public_key(), allow_live=True)
                if not args.dry_run and body["mode"] != "live":
                    raise LightError("light_live_feed_required")
                artifact = runner.process(raw)
        except (
            LightError,
            RegistryError,
            OSError,
            RuntimeError,
            sqlite3.Error,
            ValueError,
        ) as error:
            reason = (
                str(error)
                if isinstance(error, (LightError, RegistryError))
                else "light_unavailable"
            )
            runner.unavailable(reason)
            print(reason, flush=True)
            # Only a failed fetch/authentication/registry stage starts the
            # outage clock. A live SDK rate-limit or RPC issue is not a missing
            # closed feed and must never select a burn vector.
            now_ms = int(time.time() * 1000)
            selected = None
            # Transport and age failures can preserve availability payments.
            # Bad signatures, replay, identities and corrupt state cannot.
            if (
                not args.final_allocation_url
                and not args.burn_only
                and args.continuity_max_hours
                and reason
                in {
                    "light_feed_fetch",
                    "light_expired_or_not_yet_valid",
                }
            ):
                try:
                    selected = continuity(now_ms)
                except Exception:
                    print("light_continuity_unavailable", flush=True)
            if selected is not None:
                try:
                    if publisher is not None:
                        publisher.process(*selected)
                except Exception:
                    runner.unavailable("light_publication_unavailable")
                    print("light_publication_unavailable", flush=True)
                    if args.once:
                        raise SystemExit(1) from None
                if args.once:
                    return
                time.sleep(args.interval_seconds)
                continue
            if not args.final_allocation_url and args.continuity_max_hours:
                from forge.inference.light_continuity import clear_continuity

                clear_continuity(runner, reset_selection=False)
            if not args.dry_run and not args.final_allocation_url:
                if missing is None:
                    missing = now_ms
                    _atomic_write(
                        missing_path,
                        {
                            "schema": "attelier/light-feed-missing/v1",
                            "missingSinceMs": missing,
                            "burnedThroughEndMs": outage_state.get("burnedThroughEndMs"),
                        },
                    )
                from forge.inference.light_continuity import (
                    continuity_pending_stop,
                    stop_continuity,
                )

                stop_due = args.continuity_max_hours and continuity_pending_stop(runner)
                if (now_ms - missing >= 600_000 or stop_due) and publisher is not None:
                    from forge.inference.light_publication import BURN_OWNER_COLDKEY

                    hour = now_ms // HOUR_MS
                    outage = {
                        "ledger": {
                            "sequence": _outage_burn_sequence(hour),
                            "window": {"startMs": (hour - 1) * HOUR_MS, "endMs": hour * HOUR_MS},
                        },
                        "registry": {"subnetOwnerColdkey": BURN_OWNER_COLDKEY, "miners": []},
                    }
                    if stop_due:
                        outage = stop_continuity(runner, outage)
                    # SDK ChainError inherits directly from Exception. Both
                    # preflight failures and reconciliation RPC errors must
                    # leave the journal intact for the next polling cycle.
                    try:
                        burned = publisher.process(outage, {"miners": []})
                        if burned["status"] in {"COMMITTED", "REVEAL_PENDING", "REVEALED"}:
                            outage_state = {
                                "schema": "attelier/light-feed-missing/v1",
                                "missingSinceMs": missing,
                                "burnedThroughEndMs": outage["ledger"]["window"]["endMs"],
                            }
                            _atomic_write(missing_path, outage_state)
                    except Exception:
                        runner.unavailable("light_publication_unavailable")
                        print("light_publication_unavailable", flush=True)
            if args.once:
                raise SystemExit(1) from error
        else:
            missing = None
            if not args.dry_run:
                outage_state = {
                    "schema": "attelier/light-feed-missing/v1",
                    "missingSinceMs": None,
                    "burnedThroughEndMs": outage_state.get("burnedThroughEndMs"),
                }
                _atomic_write(missing_path, outage_state)
            try:
                if (
                    not args.final_allocation_url
                    and not args.burn_only
                    and args.continuity_max_hours
                ):
                    from forge.inference.light_continuity import clear_continuity, stop_continuity
                    from forge.inference.light_publication import publication_weights

                    selected = None
                    if set(publication_weights(body, artifact)) == {0}:
                        try:
                            selected = continuity(int(time.time() * 1000))
                        except Exception:
                            print("light_continuity_unavailable", flush=True)
                    if selected is not None:
                        body, artifact = selected
                    else:
                        if set(publication_weights(body, artifact)) == {0}:
                            body = stop_continuity(runner, body)
                            clear_continuity(runner, reset_selection=False)
                        else:
                            clear_continuity(runner)
                if args.dry_run:
                    if args.final_allocation_url:
                        from forge.inference.final_allocation import onchain_weights

                        relative = onchain_weights(body)
                    else:
                        from forge.inference.light_publication import publication_weights

                        relative = publication_weights(body, artifact)

                    _atomic_write(
                        args.state_dir / "live-dry-run.json",
                        {
                            "bodyDigest": digest(body),
                            "allocationShares": (
                                [[row["uid"], row["weight"]] for row in body["weights"]]
                                if args.final_allocation_url
                                else None
                            ),
                            "relativeWeights": [
                                [uid, weight] for uid, weight in sorted(relative.items())
                            ],
                        },
                    )
                else:
                    # A fallback burn marks a missing/invalid feed, not an
                    # irrevocable verdict on a later authenticated receipt for
                    # that hour. This fresh W+1 publication is prospective;
                    # it never compensates the outage or rewrites the burn.
                    assert publisher is not None
                    if args.final_allocation_url and args.role in {"primary", "validator"}:
                        from forge.inference.final_allocation import onchain_weights

                        if args.role == "primary" and (
                            not publisher.publisher.validator_hotkey
                            == body["primaryValidatorHotkey"]
                            == PRIMARY_HOTKEY
                        ):
                            raise LightError("light_primary_signer_mismatch")
                        api_body = {
                            "ledger": {"sequence": body["sequence"], "window": body["window"]},
                            "registry": {
                                "subnetOwnerColdkey": body["registry"]["subnetOwnerColdkey"],
                                "miners": [row for row in body["weights"] if row["uid"] != 0],
                            },
                        }
                        publisher.process(
                            api_body, {"miners": []}, forced_weights=onchain_weights(body)
                        )
                    elif args.burn_only:
                        hour = body["ledger"]["window"]["endMs"] // HOUR_MS
                        burn_body = {
                            **body,
                            "ledger": {**body["ledger"], "sequence": _burn_only_sequence(hour)},
                        }
                        publisher.process_burn_only(burn_body, artifact)
                    else:
                        publisher.process(body, artifact)
            except Exception as error:
                # The SDK raises ChainError (not RuntimeError) for rate limits
                # and RPC failures. Retry via the durable publisher on the
                # next poll: PREPARED can retry; uncertain sends reconcile.
                runner.unavailable("light_publication_unavailable")
                print("light_publication_unavailable", flush=True)
                if args.once:
                    raise SystemExit(1) from error
        if args.once:
            return
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
