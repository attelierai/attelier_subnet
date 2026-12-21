<p align="center">
  <a href="https://attelier.ai"><img src="assets/attelier-banner.jpg" alt="Attelier" width="100%" /></a>
</p>

# Attelier Subnet (Bittensor SN126)

<p align="center">
  <a href="https://attelier.ai">Website</a> ·
  <a href="https://providers.attelier.ai">Providers Dashboard</a> ·
  <a href="https://console.attelier.ai/manage">Provider Console</a> ·
  <a href="https://docs.attelier.ai">Docs</a> ·
  <a href="https://x.com/attelier_ai">X</a>
</p>

**Attelier (Subnet 126 on Bittensor Finney)** powers decentralized generative video inference behind one unified USD API (`https://inference.attelier.ai`), with passwordless Bittensor hotkey onboarding and TAO / SN126 Gamma billing.

## Dual Incentive Mechanism (Finney M0)

SN126 ships **two incentive mechanisms** on Finney Mechanism 0. The primary validator selects one active weight source (or runs in `--burn-only` observer mode during rollouts); community **light validators** automatically copy the primary's finalized on-chain weights across mechanism switches.

| Mechanism | Status | Miner provides | Pricing & Competition | Eligible work |
| --- | --- | --- | --- | --- |
| **Private API TEE** (`--im api`) | **Active** | Rust worker on **Phala Intel TDX** or **[Hippius App Engine](workers/api_miner/README.md#hippius-app-engine)** (AMD SEV-SNP) proxying approved provider APIs | Signed reverse-auction quotes (`quoteMicrousd`, `quoteMicrousdPerSecond`, or exact `quotesByDuration`) with configurable `ATTELIER_MAX_CONCURRENCY` | Completed, settled organic requests with a quote-bound Ed25519 receipt |
| **MiniMax H3 GPU** (`--im minimax`) | **Paused** | Public HTTPS GPU worker serving a pinned checkpoint and exact video profiles | Frozen remuneration bids (`0.0001`–`1.0000`) within the 5% service ceiling | Deliveries accepted under the signed H3 gateway policy |

Key invariants:
- **Zero-work burn**: an empty API window allocates zero to miners (100% owner burn). Operator trials and synthetic simulations never earn organic rewards.
- **Reverse-auction fairness**: the gateway selects the lowest compatible available offer per request (comparing miners and direct routes) and credits merit without penalizing cost savings.
- **Hardware attestation**: API miners authenticate with Intel TDX DCAP quotes or Hippius AMD SEV-SNP workload quotes bound to fresh runtime keys (`Ed25519` + `X25519`). Review the [Hippius beta trust limits](workers/api_miner/README.md#hippius-app-engine) before choosing a host.
- **Rollout safety**: a `--burn-only` primary publisher can keep renewing 100% owner burn while running `--observe-api-allocation` in the same process to verify sealed hourly API allocations in dry-run.

## Quick Start — Run a Validator (3 steps)

No GPU, no API keys, no provider secrets. Verifies Attelier's Ed25519-signed 6h rolling cap-and-burn allocation directly in the same tempo.

**Without Docker (Python 3.12+ with PM2 or systemd):**

```bash
git clone https://github.com/attelierai/attelier_subnet.git && cd attelier_subnet
./scripts/install-validator.sh                   # installs .venv, creates .env, runs dry-run
# edit .env -> set WALLET_NAME and WALLET_HOTKEY
pm2 start ./scripts/run-validator.sh --name attelier-sn126-validator   # or: sudo ./scripts/install-systemd-validator.sh
```

**With Docker Compose:**

```bash
git clone https://github.com/attelierai/attelier_subnet.git && cd attelier_subnet
cp .env.validator.example .env                   # set WALLET_NAME and WALLET_HOTKEY
docker compose -f docker-compose.validator.yml up -d --build
```

Full guide (autoupdate, custom RPC, status checks): **[docs/validator.md](docs/validator.md)**.

## Quick Links

- **[Validator Guide](docs/validator.md)** — 3-step Docker Compose, PM2/systemd, autoupdate, custom RPC, and status checks.
- **[Miner Guide](docs/miner.md)** — Set up a Private API miner on Phala or Hippius or review H3 GPU worker requirements.
- **[API Miner Worker Runbook](workers/api_miner/README.md)** — Official image, Hippius App Engine and Phala Cloud setup, enrollment and recovery.
- **[H3 Policy & Prelaunch Contract](docs/INFERENCE_PRELAUNCH.md)** — Exact H3 worker, ledger, and eligibility contract.
- **[H3 Gateway Architecture](docs/INFERENCE.md)** — Gateway routing and verification architecture.
- **[TAO, Gamma & AI Agent Docs](https://docs.attelier.ai/tao-gamma/)** — Use SN126 from the CLI or an AI agent with TAO or SN126 Gamma.

## Local Verification

```bash
# Python validator / core checks
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev,chain,vision]'
.venv/bin/python -m pytest -q
.venv/bin/ruff check .

# Rust Private API TEE worker checks
cargo test --manifest-path workers/api_miner/Cargo.toml
```

These commands verify local code only; they do not activate a worker, publish weights, or touch the chain.

<p align="center">
  <a href="https://attelier.ai"><img src="assets/attelier-mark.svg" alt="Attelier" width="56" /></a>
</p>
