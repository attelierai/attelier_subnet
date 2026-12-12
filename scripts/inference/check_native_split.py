"""Read-only Finney check for API (0) and Open Models (1). Never signs or trims UIDs."""

import json

from bittensor import storage

from forge.chain import BittensorChain
from forge.inference.prelaunch import GENESIS

NETUID = 126
TARGET = [62258, 3277]  # closest 95:5 partition of u16::MAX


def main() -> int:
    chain = BittensorChain("wss://archive.chain.opentensor.ai:443", NETUID)
    try:
        block = chain.finalized_height()
        block_hash = chain.finalized_block_hash(block)
        raw = chain.subtensor._client._substrate.raw
        call = chain.subtensor._call
        if str(call(raw.get_block_hash(0))) != GENESIS:
            raise ValueError("wrong_genesis")
        at = chain.subtensor.at(block)

        def read(name: str):
            return at.query(getattr(storage.SubtensorModule, name), [NETUID])

        runtime = call(raw.rpc_request("state_getRuntimeVersion", [block_hash]))
        consensus = str(
            call(raw.query("SubtensorModule", "SubnetEpochConsensus", [NETUID], block_hash))
        )
        if consensus != "Yuma":
            raise ValueError("unsupported_epoch_consensus")
        # Read the runtime's default for an absent MaxAllowedUids key. Do not
        # mistake the per-netuid value for the budget across all mechanisms.
        if int(at.query(storage.SubtensorModule.SubnetworkN, [4095])) != 0:
            raise ValueError("default_probe_netuid_in_use")
        budget = int(at.query(storage.SubtensorModule.MaxAllowedUids, [4095]))
        registered, capacity = int(read("SubnetworkN")), int(read("MaxAllowedUids"))
        mechanisms, split = int(read("MechanismCountCurrent")), read("MechanismEmissionSplit")
        blockers = []
        if registered * 2 > budget:
            blockers.append("registered_uids_exceed_dual_yuma_capacity")
        if capacity * 2 > budget:
            blockers.append("configured_capacity_exceeds_dual_yuma_budget")
        if mechanisms != 2 or list(split or []) != TARGET:
            blockers.append("native_split_not_active")
        print(
            json.dumps(
                {
                    "block": block,
                    "hash": block_hash,
                    "spec": runtime["specVersion"],
                    "consensus": consensus,
                    "registered": registered,
                    "capacity": capacity,
                    "yumaBudget": budget,
                    "dualCapacity": budget // 2,
                    "mechanisms": mechanisms,
                    "split": split,
                    "target": TARGET,
                    "blockers": blockers,
                    "publicationChecked": False,
                }
            )
        )
        return 2 if blockers else 0
    finally:
        chain.close()


if __name__ == "__main__":
    raise SystemExit(main())
