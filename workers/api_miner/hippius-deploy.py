"""Prepare, launch and verify the official SN126 miner on Hippius App Engine."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import secrets
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TEMPLATE = json.loads((ROOT / "hippius.example.json").read_text())
compose = runpy.run_path(str(ROOT / "hippius-compose.py"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_new(path, data):
    with path.open("x", encoding="utf-8") as file:
        file.write(data)


def hip(*args, stdin=None):
    process = subprocess.run(["hippius", "--json", "compute", "app-engine", *args],
                             input=stdin, capture_output=True)
    if process.returncode:
        # Never echo raw CLI errors, logs, owner material or request bodies.
        raise ValueError(f"Hippius {args[0]} {args[1]} failed. Check CLI login, project and VM state.")
    return json.loads(process.stdout)


def public_key(directory):
    der = subprocess.check_output(["openssl", "pkey", "-in", directory / "owner.pem",
                                   "-pubout", "-outform", "DER"])
    require(len(der) == 44 and der[:12].hex() == "302a300506032b6570032100", "Expected Ed25519")
    return "ed25519:" + der[12:].hex()


def init(directory):
    require(not directory.is_relative_to(ROOT.parents[1]), "Use a private directory outside the checkout")
    directory.mkdir(mode=0o700)
    subprocess.run(["openssl", "genpkey", "-algorithm", "ed25519", "-out", directory / "owner.pem"],
                   check=True)
    config = dict(TEMPLATE, ownerPublicKey=public_key(directory))
    write_new(directory / "public.json", json.dumps(config, indent=2) + "\n")
    write_new(directory / "values.json", json.dumps({"APP_MASTER_SEED": secrets.token_hex(32)}, indent=2) + "\n")
    print("Edit public.json with the assigned IDs and approved offers. Keep owner.pem and values.json private.")


def prepare(directory):
    config = json.loads((directory / "public.json").read_bytes())
    for key in ("image", "coordinator"):
        require(config[key] == TEMPLATE[key], f"Use the official {key} for this release")
    for key in ("minerId", "workerId", "ownerPublicKey"):
        require(config[key] != TEMPLATE[key], f"Replace the example {key}")
    require(config["ownerPublicKey"] == public_key(directory), "Owner key mismatch")
    content = compose["render"](config).encode()
    names, _ = compose["validate"](config)
    path = directory / "worker.yaml"
    if path.exists():
        require(path.read_bytes() == content, "Compose changed. Preserve deployed bytes. See upgrade instructions.")
    digest = hashlib.sha256(content).hexdigest()
    result = hip("validate", "--compose-file", "-", stdin=content)
    require(result.get("issues") == [] and result["compose_sha256"] == digest
            and result["secrets_source"] == "owner" and result["secrets_persistence"] == "sealed"
            and result["services"] == [{"name": "worker", "image": config["image"]}],
            "Unexpected App Engine validation. Inspect the public Compose with hippius compute app-engine validate.")
    if not path.exists():
        write_new(path, content.decode())
    print("Compose SHA-256", digest, "\nRequired provider fields in values.json:", *names)
    return path, digest, names


def check_values(path, names):
    values = json.loads(path.read_bytes())
    require(set(values) == {"APP_MASTER_SEED", *names}
            and all(isinstance(s, str) and s.strip() for s in values.values())
            and re.fullmatch("[0-9a-f]{64}", values["APP_MASTER_SEED"]),
            "Check secret names, nonempty provider values and APP_MASTER_SEED")


def launch(directory, name, region):
    require(name and re.fullmatch("[a-z0-9][a-z0-9-]{0,62}", name), "Supply a unique lowercase --name")
    path, digest, names = prepare(directory)
    check_values(directory / "values.json", names)
    # Reserve the launch before calling create. A timeout may already have incurred charges.
    record = directory / "vm-id"
    write_new(record, "")
    result = hip("apps", "create", "--name", name, "--region", region, "--flavor", "small",
                 "--compose-file", path, "--no-wait", "--yes")
    vm = result["vm_id"]
    record.write_text(vm + "\n")
    print("VM", vm, "is billable until deleted.", flush=True)
    require(result["compose_sha256"] == digest, "Unexpected VM measurement")
    hip("apps", "push-secrets", vm, "--compose-file", path, "--owner-key-file", directory / "owner.pem",
        "--secrets-file", directory / "values.json", "--yes")


def verify(directory):
    vm = (directory / "vm-id").read_text().strip()
    require(re.fullmatch("[a-z0-9-]{1,64}", vm), "Check the VM ID with hippius compute app-engine apps list")
    path = directory / "worker.yaml"
    config = json.loads((directory / "public.json").read_bytes())
    require(config["image"] == TEMPLATE["image"] and config["coordinator"] == TEMPLATE["coordinator"]
            and path.read_bytes() == compose["render"](config).encode(), "Unexpected release or Compose")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    verdict = hip("apps", "verify", vm, "--compose-file", path)
    check_verdict(verdict, vm, digest)
    logs = hip("apps", "logs", vm, "--compose-file", path, "--owner-key-file", directory / "owner.pem",
               "--service", "worker")
    keys = set(re.findall(r"signingPublicKey=([a-zA-Z0-9_-]+)", logs["logs"]))
    require(len(keys) == 1 and re.fullmatch(r"MCowBQYDK2VwAyEA[A-Za-z0-9_-]{43}", next(iter(keys))),
            "Expected one Ed25519 control public key. Wait for startup and run verify again.")
    print(json.dumps({"vmId": vm, "minerId": config["minerId"], "workerId": config["workerId"],
                      "publicKey": keys.pop(), "composeSha256": digest,
                      "workloadSha256": config["image"].split("@sha256:")[1]}, indent=2))


def check_verdict(verdict, vm, digest):
    facts = verdict["facts"]
    obs = facts["observation"]
    require(verdict["format"] == "hippius.app-verdict.v1" and verdict["level"] == "running"
            and facts["channel_bound"] is True and facts["manifest_trust"] == "index"
            and facts["vm_id"] == vm and facts["compose_sha256"] == digest
            and obs["state"] == "running" and obs["foreign"] == 0
            and obs["services"] == [{"name": "worker", "status": "running",
                                     "image_digest": TEMPLATE["image"].split("@")[1]}],
            "Unexpected attestation, workload or running services")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["init", "check", "launch", "verify"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--region", default="FR")
    parser.add_argument("--yes", action="store_true", help="launch a billable Small VM with IPv4")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.command == "init":
        return init(directory)
    for path in [directory, directory / "owner.pem", directory / "values.json"]:
        require(not path.is_symlink() and path.stat().st_uid == os.getuid() and not path.stat().st_mode & 0o077,
                "Use a private directory (0700) and private files (0600)")
    if args.command == "check":
        return prepare(directory)
    if args.command == "launch":
        require(args.yes, "Launching a Small VM with IPv4 costs money. Review first, then supply --yes.")
        launch(directory, args.name, args.region)
    verify(directory)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as error:
        print(str(error) if type(error) is ValueError else "Check your files, CLI and JSON formats.", file=sys.stderr)
        sys.exit("If launch was attempted, check apps list before retrying. An existing VM keeps billing.")
