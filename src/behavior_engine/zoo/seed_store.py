"""Where the secret zoo seed lives: the secret directory or an environment variable.

The repository holds **no** zoo seed. The build gets it from, in this order:

* ``$BAE_ZOO_SEED`` (a non-negative decimal integer), or
* ``<secret_dir>/zoo_seed.json`` (``{"zoo_seed": <int>}``, mode 0600).

If both are present they must agree. If neither is, ``load_zoo_seed`` raises
``MissingZooSeedError``; a new zoo is started with ``create_zoo_seed``, which draws the seed
from the OS CSPRNG (``secrets.randbits``) and writes it only to the secret directory. Nothing
here prints or logs the seed.
"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

SEED_ENV_VAR = "BAE_ZOO_SEED"
SEED_FILE_NAME = "zoo_seed.json"
SEED_BITS = 62


class MissingZooSeedError(RuntimeError):
    """No zoo seed in the environment or the secret directory."""


def seed_file(secret_dir: str | Path) -> Path:
    """``<secret_dir>/zoo_seed.json``."""
    return Path(secret_dir) / SEED_FILE_NAME


def _parse_seed(value: object, where: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"zoo seed in {where} must be a non-negative integer")
    if isinstance(value, str):
        value = value.strip()
        if not value.isdigit():
            raise ValueError(f"zoo seed in {where} must be a non-negative integer")
        value = int(value)
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"zoo seed in {where} must be a non-negative integer")
    return value


def _read_seed_file(path: Path) -> int:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ValueError(f"{path} is not valid JSON") from e
    if not isinstance(data, dict) or "zoo_seed" not in data:
        raise ValueError(f"{path} must hold an object with key 'zoo_seed'")
    return _parse_seed(data["zoo_seed"], str(path))


def load_zoo_seed(secret_dir: str | Path, env: dict[str, str] | None = None) -> int:
    """The zoo seed from ``$BAE_ZOO_SEED`` and/or ``<secret_dir>/zoo_seed.json``.

    ``env`` defaults to ``os.environ``. Raises ``MissingZooSeedError`` when neither source is
    set, ``ValueError`` when a source is malformed or the two disagree. The error messages
    never contain the seed.
    """
    env = os.environ if env is None else env
    from_env = env.get(SEED_ENV_VAR)
    path = seed_file(secret_dir)
    env_seed = _parse_seed(from_env, f"${SEED_ENV_VAR}") if from_env not in (None, "") else None
    file_seed = _read_seed_file(path) if path.is_file() else None
    if env_seed is not None and file_seed is not None and env_seed != file_seed:
        raise ValueError(f"${SEED_ENV_VAR} and {path} hold different zoo seeds")
    seed = env_seed if env_seed is not None else file_seed
    if seed is None:
        raise MissingZooSeedError(
            f"no zoo seed: set ${SEED_ENV_VAR} or create {path} "
            "(scripts/build_zoo.py --new-seed draws a fresh random seed there). "
            "The repository deliberately has no default seed."
        )
    return seed


def create_zoo_seed(secret_dir: str | Path) -> int:
    """Draw a fresh ``SEED_BITS``-bit seed with ``secrets.randbits`` and store it.

    Writes ``<secret_dir>/zoo_seed.json`` with mode 0600 (the directory is created with mode
    0700). Refuses (``FileExistsError``) if a seed file already exists, so an existing zoo's
    seed is never overwritten. Returns the seed; callers must not print it.
    """
    secret_dir = Path(secret_dir)
    secret_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(secret_dir, 0o700)
    path = seed_file(secret_dir)
    seed = secrets.randbits(SEED_BITS)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"zoo_seed": seed}, f)
        f.write("\n")
    return seed
