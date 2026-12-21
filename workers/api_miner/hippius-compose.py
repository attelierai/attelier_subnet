"""Render App Engine grammar v1. Read only public deployment fields."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


def validate(config):
    required = {"image", "ownerPublicKey", "coordinator", "minerId", "workerId", "offers"}
    if set(config) != required:
        raise ValueError("use only the fields in hippius.example.json")
    image = config["image"]
    if not re.fullmatch(r"[a-z0-9._/-]+@sha256:[a-f0-9]{64}", image):
        raise ValueError("pin the registry image by digest")
    if not re.fullmatch(r"ed25519:[0-9a-f]{64}", config["ownerPublicKey"]):
        raise ValueError("ownerPublicKey must be a public ed25519 key")
    url = urlsplit(config["coordinator"])
    if url.scheme != "https" or not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("expected an HTTPS gateway")
    if not re.fullmatch(r"[-A-Za-z0-9]{36}", config["workerId"]):
        raise ValueError("invalid workerId")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", config["minerId"]):
        raise ValueError("invalid minerId")
    offers = config["offers"]
    if not isinstance(offers, list) or not offers:
        raise ValueError("at least one reviewed offer is required")
    public_fields = {"provider", "model", "modality", "quoteMicrousd",
                     "quoteMicrousdPerSecond", "quotesByDuration"}
    seen = set()

    def valid_price(value):
        return type(value) is int and 1 <= value <= 9007199254740991

    for offer in offers:
        if not isinstance(offer, dict) or set(offer) - public_fields:
            raise ValueError("unexpected offer fields")
        if not {"provider", "model", "modality"} <= set(offer):
            raise ValueError("specify provider, model and modality")
        provider, model, modality = (offer[k] for k in ("provider", "model", "modality"))
        if (not isinstance(provider, str) or not isinstance(model, str)
                or not 1 <= len(model.encode()) <= 160 or not model.isprintable()
                or modality not in ("text-to-video", "image-to-video", "text-to-image", "image-to-image")
                or (provider, model, modality) in seen):
            raise ValueError("invalid or duplicate offer")
        seen.add((provider, model, modality))
        prices = [offer[k] for k in ("quoteMicrousd", "quoteMicrousdPerSecond") if k in offer]
        if "quotesByDuration" in offer:
            rates = offer["quotesByDuration"]
            if (not isinstance(rates, dict) or not rates
                    or not set(rates) <= {str(i) for i in range(1, 31)}):
                raise ValueError("invalid duration rates")
            prices.extend(rates.values())
        if not prices or not all(map(valid_price, prices)):
            raise ValueError("expected a positive quote in micro-USD")
    secrets = {
        "atlascloud": ["ATLASCLOUD_API_KEY"], "byteplus": ["BYTEPLUS_API_KEY"],
        "fal": ["FAL_KEY"], "kie": ["KIE_API_KEY"], "higgsfield": ["HIGGSFIELD_API_KEY"],
        "kling": ["KLING_ACCESS_KEY", "KLING_SECRET_KEY"],
        "google-cloud": ["GOOGLE_CLOUD_ACCESS_TOKEN", "GOOGLE_CLOUD_PROJECT",
                         "GOOGLE_CLOUD_LOCATION", "GOOGLE_CLOUD_OUTPUT_BUCKET"],
    }
    providers = sorted({offer["provider"] for offer in offers})
    if set(providers) - secrets.keys():
        raise ValueError("unsupported provider")
    names = [name for provider in providers for name in secrets[provider]]
    return names, providers


def render(config, previous=None):
    names, providers = validate(config)
    image, offers = config["image"], config["offers"]
    env = {
        "ATTELIER_TEE_PROVIDER": "hippius-app", "ATTELIER_MINER_STATE_DIR": "/tmp/attelier",
        "ATTELIER_COORDINATOR_URL": config["coordinator"], "ATTELIER_WORKER_ID": config["workerId"],
        "ATTELIER_MINER_ID": config["minerId"], "ATTELIER_PROVIDERS": ",".join(providers),
        "ATTELIER_MINER_OFFERS": json.dumps(offers, sort_keys=True, separators=(",", ":")),
    }
    if any("$" in value or "\n" in value for value in env.values()):
        raise ValueError("interpolation or multiple lines are not allowed")
    lines = ["x-hippius:", "  version: 1"]
    if previous is not None:
        lines.extend(["  upgrade_from:", f'    - "{hashlib.sha256(previous).hexdigest()}"'])
    lines.extend(['  logs: "owner"', '  secrets_source: "owner"', '  secrets_persistence: "sealed"',
                  "  owner_keys:",
                  '    - "' + config["ownerPublicKey"] + '"', "  secrets:"])
    lines.extend(f'    - "{name}"' for name in names)
    lines.extend([
        '    - "APP_MASTER_SEED"',
        "  guest_socket:", "    worker:", "      quote: true", "      derive_key: true",
        "services:", "  worker:", f'    image: "{image}"', '    user: "10001:10001"',
        '    restart: "unless-stopped"', '    read_only: true', "    tmpfs:", '      - "/tmp"',
        "    command:", '      - "run"', '    secrets:',
    ])
    lines.extend(f'      - "{name}"' for name in names)
    lines.append("    environment:")
    lines.extend(f'      {name}: {json.dumps(value)}' for name, value in env.items())
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--previous", type=Path, help="exact bytes of the active compose file")
    args = parser.parse_args()
    print(render(json.loads(args.config.read_text()), args.previous.read_bytes() if args.previous else None), end="")
