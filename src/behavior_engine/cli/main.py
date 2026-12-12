"""``bae`` command line interface."""

from __future__ import annotations

import contextlib
import json
import sys
import traceback
from pathlib import Path
from typing import Annotated, Any

import typer

from ..core.config import ConfigError, RunConfig
from .config_io import EngineSettings, load_config, settings_with_store

app = typer.Typer(
    name="bae", help="Behavior analysis engine.", no_args_is_help=True, add_completion=False
)
runs_app = typer.Typer(help="Inspect and manage stored runs.", no_args_is_help=True)
probes_app = typer.Typer(help="Manage probe sets.", no_args_is_help=True)
app.add_typer(runs_app, name="runs")
app.add_typer(probes_app, name="probes")

StoreOpt = Annotated[Path | None, typer.Option("--store", help="Activation store directory.")]
ProbesOpt = Annotated[Path | None, typer.Option("--probes", help="Probe library directory.")]
SetOpt = Annotated[
    list[str] | None,
    typer.Option("--set", help="Override a config value: key.sub=value (repeatable)."),
]
DebugOpt = Annotated[bool, typer.Option("--debug", help="Show tracebacks on error.")]

_DEFAULT_STORE = Path("./store")
_DEFAULT_PROBES = Path("./probes")


@app.callback()
def _main(
    ctx: typer.Context,
    store: StoreOpt = None,
    debug: DebugOpt = False,
) -> None:
    """Global options (--store applies to every command unless given again)."""
    ctx.obj = {"store": store, "debug": debug}


def _global(ctx: typer.Context, key: str) -> Any:
    return (ctx.obj or {}).get(key)


def _fail(ctx: typer.Context, exc: BaseException, debug: bool = False) -> typer.Exit:
    """Print a concise error (traceback only with --debug) and return Exit(1)."""
    if debug or _global(ctx, "debug"):
        traceback.print_exception(exc, file=sys.stderr)
    msg = str(exc) or type(exc).__name__
    if not isinstance(exc, ConfigError | KeyError | ValueError | OSError):
        msg = f"{type(exc).__name__}: {msg}"
    typer.echo(f"error: {msg}", err=True)
    return typer.Exit(1)


def _store_path(ctx: typer.Context, store: Path | None) -> Path:
    return store or _global(ctx, "store") or _DEFAULT_STORE


def _load(
    ctx: typer.Context,
    config: Path,
    overrides: list[str] | None,
    store: Path | None,
    probes: Path | None = None,
    tracker: str | None = None,
    debug: bool = False,
) -> tuple[RunConfig, EngineSettings]:
    try:
        cfg, settings = load_config(config, overrides or [])
    except Exception as e:
        raise _fail(ctx, e, debug) from None
    chosen = store or _global(ctx, "store")
    if chosen is not None:
        settings = settings_with_store(settings, chosen)
    if probes is not None:
        settings = _replace(settings, probes=probes)
    if tracker is not None:
        if tracker not in ("local", "mlflow", "none"):
            typer.echo(f"error: --tracker must be local, mlflow or none, got {tracker!r}", err=True)
            raise typer.Exit(1)
        settings = _replace(settings, tracker=tracker)
    return cfg, settings


def _replace(settings: EngineSettings, **kw: Any) -> EngineSettings:
    from dataclasses import replace

    return replace(settings, **kw)


def _progress_printer():
    """Return a progress callback printing ~10 updates to stderr."""
    state = {"last": -1}

    def cb(done: int, total: int) -> None:
        step = max(total // 10, 1)
        bucket = done // step
        if done >= total or bucket != state["last"]:
            state["last"] = bucket
            typer.echo(f"progress: {done}/{total} inputs", err=True)

    return cb


class _RunSeen:
    """Tracker wrapper that remembers whether ``log_run`` was called (a manifest existed)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.seen = False

    def log_run(self, manifest: Any, metrics: dict[str, float] | None = None) -> None:
        """Forward to the wrapped tracker and remember that a run was logged."""
        self.seen = True
        self._inner.log_run(manifest, metrics)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@app.command()
def run(
    ctx: typer.Context,
    config: Annotated[Path, typer.Argument(help="Run config (YAML or JSON).")],
    set_: SetOpt = None,
    store: StoreOpt = None,
    probes: ProbesOpt = None,
    tracker: Annotated[str | None, typer.Option(help="local, mlflow or none.")] = None,
    quiet: Annotated[bool, typer.Option("--quiet", help="No progress output.")] = False,
    debug: DebugOpt = False,
) -> None:
    """Execute a run; the last stdout line is the run id."""
    cfg, settings = _load(ctx, config, set_, store, probes, tracker, debug)
    trk = None
    try:
        from ..harness.pipeline import execute_run
        from ..probes import ProbeLibrary
        from ..store import ActivationStore
        from ..tracking import make_tracker

        kwargs = {"path": settings.tracking_path} if settings.tracker == "local" else {}
        trk = _RunSeen(make_tracker(settings.tracker, **kwargs))
        run_id = execute_run(
            cfg,
            store=ActivationStore(settings.store),
            probes=ProbeLibrary(settings.probes),
            tracker=trk,
            progress=None if quiet else _progress_printer(),
        )
    except Exception as e:
        if trk is not None and not trk.seen:
            # failure before a manifest existed: leave a trace in the tracker
            with contextlib.suppress(Exception):
                trk.log_failure(cfg.to_dict(), f"{type(e).__name__}: {e}")
        raise _fail(ctx, e, debug) from None
    typer.echo(run_id)


@app.command()
def validate(
    ctx: typer.Context,
    config: Annotated[Path, typer.Argument(help="Run config (YAML or JSON).")],
    set_: SetOpt = None,
    debug: DebugOpt = False,
) -> None:
    """Validate a config and print its hash."""
    cfg, _ = _load(ctx, config, set_, None, debug=debug)
    typer.echo(cfg.config_hash())


def _open_store(ctx: typer.Context, store: Path | None):
    from ..store import ActivationStore

    return ActivationStore(_store_path(ctx, store))


@runs_app.command("list")
def runs_list(
    ctx: typer.Context,
    status: Annotated[str | None, typer.Option(help="Only runs with this status.")] = None,
    store: StoreOpt = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print manifests as JSON.")] = False,
    debug: DebugOpt = False,
) -> None:
    """List runs in the store."""
    try:
        manifests = _open_store(ctx, store).list_runs(status)
    except Exception as e:
        raise _fail(ctx, e, debug) from None
    if as_json:
        from dataclasses import asdict

        typer.echo(json.dumps([asdict(m) for m in manifests], indent=2))
        return
    rows = [
        (
            m.run_id,
            m.status,
            str(m.config.get("model", {}).get("name_or_path", "")),
            f"{m.probe_set_name}@{m.probe_set_version}",
            str(m.n_inputs),
            m.created_at,
        )
        for m in manifests
    ]
    header = ("run_id", "status", "model", "probe_set", "n_inputs", "created_at")
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    for r in [header, *rows]:
        typer.echo("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip())


@runs_app.command("show")
def runs_show(
    ctx: typer.Context,
    run_id: str,
    store: StoreOpt = None,
    debug: DebugOpt = False,
) -> None:
    """Print a run manifest as JSON."""
    from dataclasses import asdict

    try:
        handle = _open_store(ctx, store).open(run_id, allow_incomplete=True)
        typer.echo(json.dumps(asdict(handle.manifest), indent=2))
    except Exception as e:
        raise _fail(ctx, e, debug) from None


@runs_app.command("delete")
def runs_delete(
    ctx: typer.Context,
    run_id: str,
    store: StoreOpt = None,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
    debug: DebugOpt = False,
) -> None:
    """Delete a run from the store."""
    st = _open_store(ctx, store)
    if not st.exists(run_id):
        raise _fail(ctx, KeyError(f"run {run_id!r} not found in {st.root}"), debug)
    if not yes and not typer.confirm(f"Delete run {run_id}?"):
        typer.echo("aborted", err=True)
        raise typer.Exit(1)
    try:
        st.delete_run(run_id)
    except Exception as e:
        raise _fail(ctx, e, debug) from None
    typer.echo(f"deleted {run_id}")


def _library(ctx: typer.Context, probes: Path | None):
    from ..probes import ProbeLibrary

    return ProbeLibrary(probes or _DEFAULT_PROBES)


@probes_app.command("list")
def probes_list(ctx: typer.Context, probes: ProbesOpt = None, debug: DebugOpt = False) -> None:
    """List probe sets as name@version."""
    try:
        for name, version in _library(ctx, probes).list():
            typer.echo(f"{name}@{version}")
    except Exception as e:
        raise _fail(ctx, e, debug) from None


@probes_app.command("init")
def probes_init(ctx: typer.Context, probes: ProbesOpt = None, debug: DebugOpt = False) -> None:
    """Register the builtin probe sets."""
    try:
        from ..probes import register_builtins

        for name, version in register_builtins(_library(ctx, probes)):
            typer.echo(f"registered {name}@{version}")
    except Exception as e:
        raise _fail(ctx, e, debug) from None


@probes_app.command("import")
def probes_import(
    ctx: typer.Context,
    file: Annotated[Path, typer.Argument(help=".jsonl or .csv file.")],
    name: Annotated[str, typer.Option(help="Probe set name.")],
    version: Annotated[str, typer.Option(help="Probe set version.")],
    kind: Annotated[str, typer.Option(help="reference, stress, paired or other.")] = "other",
    probes: ProbesOpt = None,
    debug: DebugOpt = False,
) -> None:
    """Import a probe set from a JSONL or CSV file."""
    try:
        from ..probes import from_csv, from_jsonl

        suffix = file.suffix.lower()
        if suffix == ".jsonl":
            ps = from_jsonl(file, name, version, kind=kind)
        elif suffix == ".csv":
            ps = from_csv(file, name, version, kind=kind)
        else:
            raise ValueError(f"{file.name}: unsupported extension {suffix!r}; use .jsonl or .csv")
        _library(ctx, probes).save(ps)
    except Exception as e:
        raise _fail(ctx, e, debug) from None
    typer.echo(f"imported {name}@{version} ({len(ps)} items)")


if __name__ == "__main__":  # pragma: no cover
    app()
