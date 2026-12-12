"""Read-only finalized registry verification for the SN126 light validator."""

from __future__ import annotations

import concurrent.futures
import contextlib
import threading
from collections.abc import Callable, Sequence
from typing import Any

from forge.chain import BittensorChain
from forge.inference.prelaunch import GENESIS

FINNEY_URL = "wss://entrypoint-finney.opentensor.ai:443"
ARCHIVE_URL = "wss://archive.chain.opentensor.ai:443"
DEFAULT_REGISTRY_TIMEOUT_SECONDS = 20.0
# A timed-out transport may still be inside a blocking SDK call. Keep room
# for other endpoints without spawning an unbounded number of RPC threads.
_PENDING = threading.BoundedSemaphore(6)

_FAILOVER_REASONS = frozenset(
    {
        "light_registry_not_finalized",
        "light_registry_unavailable",
        "light_registry_timeout",
    }
)


class RegistryError(ValueError):
    """The signed registry did not match an immutable, finalized chain read."""


def _value(value: Any) -> Any:
    return getattr(value, "value", value)


def _verify_against_endpoint(
    registry: dict[str, Any],
    *,
    network: str,
    block: int,
    expected_hash: str,
    expected_netuid: int,
    expected_genesis: str,
    expected_mechanism_count: int | None,
    chain_factory: Callable[[str, int], Any],
) -> None:
    chain = None
    try:
        chain = chain_factory(network, expected_netuid)
        if block > chain.finalized_height():
            raise RegistryError("light_registry_not_finalized")
        actual_hash = chain.finalized_block_hash(block).removeprefix("0x")
        if actual_hash != expected_hash.removeprefix("0x"):
            raise RegistryError("light_registry_block_hash")
        raw = chain.subtensor._client._substrate.raw
        genesis = str(chain.subtensor._call(raw.get_block_hash(0)))
        if genesis != expected_genesis:
            raise RegistryError("light_registry_genesis")
        from bittensor import storage

        at = chain.subtensor.at(block)

        def query(name: str) -> Any:
            return _value(at.query(getattr(storage.SubtensorModule, name), [expected_netuid]))

        if str(query("SubnetOwner")) != registry.get("subnetOwnerColdkey"):
            raise RegistryError("light_registry_owner")
        mech_count = int(query("MechanismCountCurrent"))
        if (
            registry.get("mechanism") != 0
            or mech_count < 1
            or (expected_mechanism_count is not None and mech_count != expected_mechanism_count)
        ):
            raise RegistryError("light_registry_mechanism")
        owners = chain.owner_snapshot(block)
        for miner in registry.get("miners", []):
            observed = owners.get(miner.get("uid")) if isinstance(miner, dict) else None
            if not isinstance(miner, dict) or observed != (
                miner.get("hotkey"),
                miner.get("coldkey"),
            ):
                raise RegistryError("light_registry_identity")
    except RegistryError:
        raise
    except Exception as error:
        raise RegistryError("light_registry_unavailable") from error
    finally:
        if chain is not None:
            with contextlib.suppress(Exception):
                chain.close()


def _verify_with_timeout(
    fn: Callable[[], None],
    *,
    timeout_seconds: float | None,
) -> None:
    if timeout_seconds is None or timeout_seconds <= 0:
        fn()
        return
    if not _PENDING.acquire(blocking=False):
        raise RegistryError("light_registry_unavailable")
    result: concurrent.futures.Future[None] = concurrent.futures.Future()

    def verify() -> None:
        try:
            fn()
        except Exception as error:
            result.set_exception(error)
        else:
            result.set_result(None)
        finally:
            _PENDING.release()

    try:
        threading.Thread(target=verify, name="light-reg", daemon=True).start()
    except RuntimeError as error:
        _PENDING.release()
        raise RegistryError("light_registry_unavailable") from error
    try:
        result.result(timeout=timeout_seconds)
    except TimeoutError as error:
        raise RegistryError("light_registry_timeout") from error


def verify_finalized_registry(
    registry: dict[str, Any],
    *,
    network: str = FINNEY_URL,
    fallback_networks: Sequence[str] | None = None,
    timeout_seconds: float | None = DEFAULT_REGISTRY_TIMEOUT_SECONDS,
    expected_netuid: int = 126,
    expected_genesis: str = GENESIS,
    expected_mechanism_count: int | None = 1,
    chain_factory: Callable[[str, int], Any] = BittensorChain,
) -> None:
    """Match hash, identities, owner and mechanism against one final block.

    Tries ``network`` first (e.g. private Subtensor when configured) and falls
    back to ``fallback_networks`` only on transport, timeout, or lag errors
    (``light_registry_not_finalized``, ``light_registry_unavailable``,
    ``light_registry_timeout``). Cryptographic/chain mismatches always fail
    closed immediately. Because every verification starts with ``network``,
    recovery of the primary node automatically restores priority to it.
    """
    if not isinstance(registry, dict):
        raise RegistryError("light_registry_schema")
    block = registry.get("finalizedBlock")
    expected_hash = registry.get("finalizedBlockHash")
    if type(block) is not int or block <= 0 or not isinstance(expected_hash, str):
        raise RegistryError("light_registry_schema")

    if fallback_networks is None:
        fallbacks: tuple[str, ...] = (ARCHIVE_URL,) if network == FINNEY_URL else ()
    else:
        fallbacks = tuple(fallback_networks)

    candidates: list[str] = []
    for candidate in (network, *fallbacks):
        ep = str(candidate or "").strip()
        if ep and ep not in candidates:
            candidates.append(ep)

    if not candidates:
        raise RegistryError("light_registry_unavailable")
    for idx, endpoint in enumerate(candidates):
        try:
            _verify_with_timeout(
                lambda ep=endpoint: _verify_against_endpoint(
                    registry,
                    network=ep,
                    block=block,
                    expected_hash=expected_hash,
                    expected_netuid=expected_netuid,
                    expected_genesis=expected_genesis,
                    expected_mechanism_count=expected_mechanism_count,
                    chain_factory=chain_factory,
                ),
                timeout_seconds=timeout_seconds,
            )
            return
        except RegistryError as error:
            if str(error) not in _FAILOVER_REASONS or idx == len(candidates) - 1:
                raise
