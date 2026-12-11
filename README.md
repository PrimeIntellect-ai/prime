<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="https://github.com/user-attachments/assets/40c36e38-c5bd-4c5a-9cb3-f7b902cd155d">
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/user-attachments/assets/6414bc9b-126b-41ca-9307-9e982430cde8">
    <img alt="Prime Intellect" src="https://github.com/user-attachments/assets/6414bc9b-126b-41ca-9307-9e982430cde8" width="312" style="max-width: 100%;">
  </picture>
</p>

---

<h3 align="center">
Prime Intellect CLI & SDKs
</h3>

---

<div align="center">

[![PyPI version](https://img.shields.io/pypi/v/prime?cacheSeconds=60)](https://pypi.org/project/prime/)
[![Python versions](https://img.shields.io/pypi/pyversions/prime?cacheSeconds=60)](https://pypi.org/project/prime/)
[![Downloads](https://img.shields.io/pypi/dm/prime)](https://pypi.org/project/prime/)

Command line interface and SDKs for Hosted Training, hosted evaluations, GPU resources, sandboxes, and environments.
</div>

## Quick Start

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install prime
uv tool install prime

# Authenticate
prime login

# See available Hosted Training models, then GPU types with rates and availability
prime train models
prime train gpus

# Launch a prime-rl config as a Hosted Training run
prime train rl.toml

# Browse verified environments
prime env list

# List available GPU resources
prime availability list
```

## Features

- **Hosted Training** - Train models against verifiers environments and inspect runs, logs, metrics, and checkpoints
- **Environments** - Access hundreds of verified environments on our community hub
- **Evaluations** - Run hosted evaluations and push and manage results
- **GPU Resource Management** - Query and filter available GPU resources
- **Pod Management** - Create, monitor, and terminate compute pods
- **Sandboxes** - Easily run AI-generated code in the cloud
- **SSH Access** - Direct SSH access to running pods
- **Team Support** - Manage resources across team environments

## Installation

### Using uv (recommended)

First, install uv if you haven't already:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then install prime:

```bash
uv tool install prime
```

### Using pip

```bash
pip install prime
```

### Sandboxes SDK Only

If you only need the sandboxes SDK (lightweight, ~50KB):

```bash
uv pip install prime-sandboxes
```

See [prime-sandboxes documentation](./packages/prime-sandboxes/) for SDK usage.

## Usage

### Configuration

#### API Key Setup

```bash
# Interactive mode (recommended - hides input)
prime config set-api-key

# Non-interactive mode (for automation)
prime config set-api-key YOUR_API_KEY

# Environment variable (most secure for scripts)
export PRIME_API_KEY="your-api-key-here"
```

#### Other Configuration

```bash
# Configure SSH key for pod access
prime config set-ssh-key-path

# View current configuration
prime config view
```

**Security Note**: When using non-interactive mode, the API key may be visible in your shell history. For enhanced security, use interactive mode or environment variables.

### Environments Hub

Access hundreds of verified environments on our community hub with deep integrations with sandboxes, training, and evaluation stack.

```bash
# Browse available environments
prime env list

# View environment details
prime env info <environment-name>

# Inspect environment source without downloading the archive
prime env inspect <environment-name>

# Install an environment locally
prime env install <environment-name>

# Push your own environment (scaffold one with verifiers' `vf-init`)
prime env push my-environment
```

### Hosted Training

Build and evaluate environments with [verifiers](https://github.com/PrimeIntellect-ai/verifiers) (`uv add verifiers`). Use `prime train models` to choose a Hosted Training model and `prime train gpus` to choose a GPU type by rate and availability. Hosted Training runs take [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl) configs as-is; its [`examples/`](https://github.com/PrimeIntellect-ai/prime-rl/tree/main/examples) are good starting points.

```bash
# List the pre-cached models and the GPU types each is warm on
prime train models

# List GPU types with on-demand rates and availability, plus your team's
# dedicated clusters (if any) that --cluster-id can pin a run to
prime train gpus

# Launch a prime-rl config on a dedicated cluster; its top-level `mode`
# ("rl", "sft" or "pretrain") picks the run kind
prime train rl.toml

# Inspect and manage Hosted Training runs
prime train list              # Your runs
prime train list --all-users  # Include teammates' runs
prime train logs <run-id> -f
prime train metrics <run-id>
prime train checkpoints <run-id>

# Download a checkpoint to ./<run-id>/step_<N> (resumable; rerun to continue).
# Full-finetune checkpoints are raw torch DCP shards for prime-rl; no Hugging
# Face conversion is included. Omit --step for the latest READY step.
prime train checkpoints download <run-id> --step <N> [--out <dir>]

# Serve a checkpoint as an OpenAI-compatible endpoint
prime train deploy <run-id> --step <N> --wait
```

### Inference Deployments

```bash
# List deployable models and your team's clusters that can serve them
prime inference catalog

# Deploy a catalog model (on Prime's on-demand pool unless --cluster is set)
prime inference deploy <model-catalog-id> --name my-endpoint --replicas 1 --wait

# Deploy a training checkpoint, then check a deployment's status and endpoint
prime inference deploy-checkpoint <run-id> --step <N> --wait
prime inference deployments get <deployment-id>

# List the selected account's deployments, and change a replica count
prime inference deployments list [--team <team-id> | --personal]
prime inference deployments scale <deployment-id> --replicas 2

# Delete a deployment (asks for confirmation; --yes skips it)
prime inference deployments delete <deployment-id>
```

### GPU Resources

```bash
# List all available GPUs
prime availability list

# Filter by GPU type
prime availability list --gpu-type H100_80GB

# Show available GPU types
prime availability gpu-types
```

### Pod Management

```bash
# List your pods
prime pods list

# Create a pod
prime pods create
prime pods create --id <ID>     # With specific GPU config
prime pods create --name my-pod # With custom name

# Monitor and manage pods
prime pods status <pod-id>
prime pods terminate <pod-id>
prime pods ssh <pod-id>
```

### Evaluations

Push and manage evaluation results to the Environments Hub.

```bash
# Auto-discover and push evaluations from current directory
prime eval push

# Push specific eval directory (verifiers format)
prime eval push outputs/evals/gsm8k--gpt-4/abc123

# Push a public evaluation (default is private)
prime eval push --public

# List all evaluations
prime eval list

# Get evaluation details
prime eval get <eval-id>

# View evaluation samples
prime eval samples <eval-id>
```

### Team Management

```bash
# List teams
prime teams list

# Switch context
prime switch
prime switch personal
prime switch <team-slug>
```

## Development

```bash
# Clone the repository
git clone https://github.com/PrimeIntellect-ai/prime
cd prime

# Set up workspace (installs all packages in editable mode)
uv sync

# Install CLI globally in editable mode
uv tool install -e packages/prime

# Now you can use the CLI directly
prime --help

# Run tests
uv run pytest packages/prime/tests
uv run pytest packages/prime-sandboxes/tests
```

All workspace packages (`prime`, `prime-sandboxes`, `prime-evals`, `prime-hub`, `prime-tunnel`) are installed in editable mode. Changes to code are immediately reflected.

### Releasing

This monorepo contains independently versioned packages: `prime` (CLI + full SDK), `prime-sandboxes`, `prime-evals`, `prime-hub`, and `prime-tunnel` (lightweight SDKs).

Versions are single-sourced from each package's `__init__.py` file:
- **prime**: `packages/prime/src/prime_cli/__init__.py`
- **prime-sandboxes**: `packages/prime-sandboxes/src/prime_sandboxes/__init__.py`
- **prime-evals**: `packages/prime-evals/src/prime_evals/__init__.py`
- **prime-hub**: `packages/prime-hub/src/prime_hub/__init__.py`
- **prime-tunnel**: `packages/prime-tunnel/src/prime_tunnel/__init__.py`

#### To release a new version:

1. Update the `__version__` string in the appropriate `__init__.py` file
2. Commit and push the change

Tagging and publishing to PyPI is handled automatically by CI.

#### Version sync considerations:

When releasing `prime`, consider whether `prime-sandboxes` or `prime-tunnel` should also be bumped, as `prime` depends on both. The packages can be released independently or together depending on what changed.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Links

- [Website](https://primeintellect.ai)
- [Dashboard](https://app.primeintellect.ai)
- [API Docs](https://api.primeintellect.ai/docs)
- [Discord Community](https://discord.gg/primeintellect)
