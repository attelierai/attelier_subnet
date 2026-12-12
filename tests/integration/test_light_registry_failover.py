"""Tests for SN126 light registry RPC failover (private -> Finney -> archive) and recovery."""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

from forge.inference.final_allocation import (
    DOMAIN,
    SCHEMA,
    FinalAllocationRunner,
    canonical,
    digest,
)
from forge.inference.light_registry import (
    ARCHIVE_URL,
    FINNEY_URL,
    RegistryError,
    verify_finalized_registry,
)
from forge.inference.prelaunch import GENESIS


class _FakeStorage:
    class SubtensorModule:
        SubnetOwner = "SubnetOwner"
        MechanismCountCurrent = "MechanismCountCurrent"


class _FakeAt:
    def __init__(self, owner: str, mech: int) -> None:
        self._owner = owner
        self._mech = mech

    def query(self, key: str, _params: list[int]) -> object:
        if key == "SubnetOwner":
            return self._owner
        if key == "MechanismCountCurrent":
            return self._mech
        raise KeyError(key)


class _FakeChain:
    def __init__(
        self,
        *,
        height: int = 9699600,
        block_hash: str = "a" * 64,
        genesis: str = GENESIS,
        owner: str = "5Owner",
        mech: int = 1,
        delay: float = 0.0,
        fail: Exception | None = None,
    ) -> None:
        self._height = height
        self._block_hash = block_hash
        self._genesis = genesis
        self._owner = owner
        self._mech = mech
        self._delay = delay
        self._fail = fail
        self.closed = False

        raw = types.SimpleNamespace(get_block_hash=lambda _n: self._genesis)
        self.subtensor = types.SimpleNamespace(
            _client=types.SimpleNamespace(_substrate=types.SimpleNamespace(raw=raw)),
            _call=lambda x: x,
            at=lambda _b: _FakeAt(self._owner, self._mech),
        )

    def finalized_height(self) -> int:
        if self._delay:
            time.sleep(self._delay)
        if self._fail is not None:
            raise self._fail
        return self._height

    def finalized_block_hash(self, _block: int) -> str:
        return "0x" + self._block_hash

    def owner_snapshot(self, _block: int) -> dict[int, tuple[str, str]]:
        return {0: ("5Owner", "5Owner")}

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def _stub_bittensor_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bt = types.ModuleType("bittensor")
    fake_bt.storage = _FakeStorage
    monkeypatch.setitem(sys.modules, "bittensor", fake_bt)


def _registry() -> dict[str, object]:
    return {
        "finalizedBlock": 9699449,
        "finalizedBlockHash": "a" * 64,
        "subnetOwnerColdkey": "5Owner",
        "mechanism": 0,
        "miners": [{"uid": 0, "hotkey": "5Owner", "coldkey": "5Owner"}],
    }


def test_private_healthy_used_first_and_restored_after_recovery() -> None:
    private_url = "ws://rpc.example.invalid:9944"
    state = {"private_mode": "healthy"}
    calls: list[str] = []

    def factory(url: str, _netuid: int) -> _FakeChain:
        calls.append(url)
        if url == private_url:
            if state["private_mode"] == "down":
                raise ConnectionError("connection refused")
            if state["private_mode"] == "lagging":
                return _FakeChain(height=9699000)
            return _FakeChain(height=9699600)
        if url == FINNEY_URL:
            return _FakeChain(height=9699600)
        return _FakeChain(height=9697000)

    # 1. Private healthy -> uses private only
    verify_finalized_registry(
        _registry(),
        network=private_url,
        fallback_networks=(FINNEY_URL, ARCHIVE_URL),
        chain_factory=factory,
    )
    assert calls == [private_url]

    # 2. Private down -> fails over to Finney
    calls.clear()
    state["private_mode"] = "down"
    verify_finalized_registry(
        _registry(),
        network=private_url,
        fallback_networks=(FINNEY_URL, ARCHIVE_URL),
        chain_factory=factory,
    )
    assert calls == [private_url, FINNEY_URL]

    # 3. Private lagging -> fails over to Finney
    calls.clear()
    state["private_mode"] = "lagging"
    verify_finalized_registry(
        _registry(),
        network=private_url,
        fallback_networks=(FINNEY_URL, ARCHIVE_URL),
        chain_factory=factory,
    )
    assert calls == [private_url, FINNEY_URL]

    # 4. Private recovers -> automatically returns to private
    calls.clear()
    state["private_mode"] = "healthy"
    verify_finalized_registry(
        _registry(),
        network=private_url,
        fallback_networks=(FINNEY_URL, ARCHIVE_URL),
        chain_factory=factory,
    )
    assert calls == [private_url]


def test_timeout_triggers_fallback_and_mismatch_fails_closed() -> None:
    private_url = "ws://rpc.example.invalid:9944"
    calls: list[str] = []

    def timeout_factory(url: str, _netuid: int) -> _FakeChain:
        calls.append(url)
        if url == private_url:
            return _FakeChain(delay=0.3)
        return _FakeChain(height=9699600)

    verify_finalized_registry(
        _registry(),
        network=private_url,
        fallback_networks=(FINNEY_URL,),
        timeout_seconds=0.05,
        chain_factory=timeout_factory,
    )
    assert calls == [private_url, FINNEY_URL]

    # Wrong genesis must NEVER fall back
    calls.clear()

    def wrong_chain_factory(url: str, _netuid: int) -> _FakeChain:
        calls.append(url)
        return _FakeChain(genesis="0x" + "9" * 64)

    with pytest.raises(RegistryError, match="light_registry_genesis"):
        verify_finalized_registry(
            _registry(),
            network=private_url,
            fallback_networks=(FINNEY_URL,),
            chain_factory=wrong_chain_factory,
        )
    assert calls == [private_url]


def test_final_allocation_skips_redundant_registry_rpc_for_accepted_sequence(
    tmp_path: Path,
) -> None:
    priv_path = tmp_path / "key.pem"
    subprocess.run(
        ["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(priv_path)], check=True
    )
    pub_der = subprocess.run(
        ["openssl", "pkey", "-in", str(priv_path), "-pubout", "-outform", "DER"],
        check=True,
        capture_output=True,
    ).stdout
    pub_raw = pub_der[-32:]
    pub_b64 = base64.b64encode(pub_raw).decode("ascii")
    key_id = hashlib.sha256(pub_raw).hexdigest()
    window_end = 1_796_997_600_000
    now_ms = window_end + 60_000
    body = {
        "schema": "attelier/final-allocation/v1",
        "network": "finney",
        "netuid": 126,
        "mechanism": 0,
        "genesis": GENESIS,
        "policyHash": "b" * 64,
        "primaryValidatorHotkey": "test-primary",
        "sequence": 430,
        "issuedAtMs": window_end + 30_000,
        "expiresAtMs": window_end + 3_600_000,
        "window": {"startMs": window_end - 3_600_000, "endMs": window_end},
        "registry": {
            "finalizedBlock": 9699449,
            "finalizedBlockHash": "a" * 64,
            "finalizedAtMs": window_end,
            "subnetOwnerColdkey": "test-owner",
        },
        "weights": [
            {
                "uid": 0,
                "hotkey": "test-owner",
                "coldkey": "test-owner",
                "weight": 65535,
            }
        ],
    }
    body["allocationHash"] = digest({"registry": body["registry"], "weights": body["weights"]})
    msg_path = tmp_path / "msg.bin"
    msg_path.write_bytes(DOMAIN + canonical(body))
    sig_bytes = subprocess.run(
        ["openssl", "pkeyutl", "-sign", "-inkey", str(priv_path), "-rawin", "-in", str(msg_path)],
        check=True,
        capture_output=True,
    ).stdout
    sig = base64.b64encode(sig_bytes).decode("ascii")
    raw = json.dumps(
        {"schema": SCHEMA, "keyId": key_id, "digest": digest(body), "signature": sig, "body": body}
    ).encode("utf-8")

    rpc_calls = 0

    def verifier(_reg: dict[str, object]) -> None:
        nonlocal rpc_calls
        rpc_calls += 1

    runner = FinalAllocationRunner(tmp_path / "state", pub_b64, registry_verifier=verifier)
    runner.process(raw, now_ms=now_ms)
    runner.process(raw, now_ms=now_ms + 60_000)
    assert rpc_calls == 1

    runner._lock.close()
    reopened = FinalAllocationRunner(tmp_path / "state", pub_b64, registry_verifier=verifier)
    reopened.process(raw, now_ms=now_ms + 90_000)
    assert rpc_calls == 2


def test_empty_registry_endpoint_cannot_accept_an_unverified_feed() -> None:
    with pytest.raises(RegistryError, match="light_registry_unavailable"):
        verify_finalized_registry(_registry(), network=" ", fallback_networks=())
