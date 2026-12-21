# Prime CLI container image
# This image packages the released Prime CLI together with uv so it can be used in
# automation scenarios.

ARG PYTHON_VERSION=3.11

# Base images are pinned by multi-arch index digest so a re-pushed tag cannot change
# what gets published. Bump the tag and digest together.
FROM python:3.11-slim@sha256:d53230baf257e695b3d3096b8bfe47bb24ebde171eb74b9d3c5164cf017849cf AS base-3.11
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS base-3.12
FROM python:3.13-slim@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534 AS base-3.13

FROM base-${PYTHON_VERSION} AS runtime

ARG PRIME_VERSION
ENV PRIME_VERSION=${PRIME_VERSION}
ENV PATH="/root/.local/bin:/root/.cargo/bin:${PATH}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        bash \
        git \
        build-essential \
        gcc \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

# uv comes from the digest-pinned official image instead of the live installer
# script, so a compromised installer or delivery cannot run in this image.
COPY --from=ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 /uv /uvx /usr/local/bin/

# The release workflow exports requirements.txt (third-party packages, with hashes)
# and sdks.txt (first-party SDK names) from uv.lock at the released commit.
# Third-party packages must be locked wheels, verified against the locked hashes.
# gitignore-parser publishes only an sdist; it is built without build isolation
# against the hash-locked setuptools in image-build-requirements.txt, so pip does
# not fetch an unpinned build backend. The CLI wheel and the SDKs (published from
# this repository) install as wheels without dependency resolution, and pip check
# fails the build if the lock does not cover their dependencies.
COPY image-build-requirements.txt requirements.txt sdks.txt /tmp/requirements/
COPY dist/ /tmp/dist/
RUN pip install --no-cache-dir --require-hashes --no-deps --only-binary :all: \
        -r /tmp/requirements/image-build-requirements.txt \
    && pip install --no-cache-dir --require-hashes --no-deps --no-build-isolation \
        --only-binary :all: --no-binary gitignore-parser \
        -r /tmp/requirements/requirements.txt \
    && pip install --no-cache-dir --no-deps --only-binary :all: \
        /tmp/dist/*.whl -r /tmp/requirements/sdks.txt \
    && pip check \
    && rm -rf /tmp/dist /tmp/requirements

RUN prime --version

WORKDIR /workspace

CMD ["prime", "--help"]
