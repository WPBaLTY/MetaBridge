"""Tool discovery, evidence receipts and guarded external-process execution."""

import csv
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SERVER_INPUT = Path("/data1/proj2026/metabridge_server_validation")
SERVER_OUTPUT = Path("/data1/proj2026/metabridge_v38_upgrade")
GIB = 1024**3


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dump(path, data):
    scratch = path.with_suffix(path.suffix + ".tmp")
    with scratch.open("w", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    scratch.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_tools(required, inventory):
    """An explicit inventory is authoritative, so a missing entry is an error."""
    entries = {}
    if inventory:
        with Path(inventory).open(encoding="utf-8-sig", newline="") as fh:
            if Path(inventory).suffix.lower() == ".json":
                rows = json.load(fh)
                if isinstance(rows, dict):
                    rows = [dict(tool=k, absolute_path=v) for k, v in rows.items()]
            else:
                rows = csv.DictReader(fh, delimiter="\t")
            for row in rows:
                if (
                    not isinstance(row, dict)
                    or not {"tool", "absolute_path"} <= row.keys()
                ):
                    raise ValueError("Inventory requires tool and absolute_path")
                name, path = row["tool"], row["absolute_path"]
                if name in entries:
                    raise ValueError(f"Duplicate inventory entry: {name}")
                entries[name] = path
    tools = {}
    for name in required:
        value = entries.get(name) if inventory else shutil.which(name)
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"Missing absolute executable for {name}")
        path = Path(value)
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"Not an executable for {name}: {path}")
        # Preserve the registered spelling. Multi-call binaries may inspect argv[0].
        tools[name] = str(path)
    return tools


def server_mode():
    return os.name == "posix" and SERVER_INPUT.is_dir()


def validate_destination(target, threads):
    if threads < 1:
        raise ValueError("--threads must be positive")
    protected = [
        Path("/work/metabridge_mvp/benchmark_30"),
        Path("/work/iv_plant"),
        *(Path(f"/work/cami_work/open_rerun_s{i}") for i in range(10)),
    ]
    if os.name == "nt":
        home = Path("H:/work")
        protected += [
            home / "experiments" / d for d in ("zymo_ref_fix_v36", "server_validation")
        ]
        protected.extend(
            (home / "paper/MetaBridge_统一工作区/03_交付文件").glob(
                "20261127_MetaBridge_v36_*"
            )
        )
    elif Path("/mnt/h/work").is_dir():
        home = Path("/mnt/h/work")
        protected += [
            home / "experiments" / d for d in ("zymo_ref_fix_v36", "server_validation")
        ]
        protected.extend(
            (home / "paper/MetaBridge_统一工作区/03_交付文件").glob(
                "20261127_MetaBridge_v36_*"
            )
        )
    if any(target.is_relative_to(p.resolve()) for p in protected):
        raise ValueError(f"Protected output location: {target}")
    if server_mode():
        if SERVER_OUTPUT.resolve() not in target.parents or threads != 16:
            raise ValueError(
                f"work-server requires --threads 16 and output beneath {SERVER_OUTPUT}"
            )
        core_python = SERVER_INPUT / "env/core_py311/bin/python"
        prefixes = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}
        if core_python.parents[1].resolve() not in prefixes:
            raise ValueError(f"work-server requires {core_python}")


def server_space():
    """GNU df rounds -BG upwards; compare available bytes separately."""
    display = subprocess.check_output(["df", "-BG", "/data1"], text=True)
    return dict(
        utc=stamp(),
        command=["df", "-BG", "/data1"],
        stdout=display,
        free_bytes=shutil.disk_usage("/data1").free,
    )


class SpacePause(RuntimeError):
    pass


def ensure_space(free):
    if free < 80 * GIB:
        raise SpacePause(
            f"Paused: /data1 has {free} bytes available (80 GiB threshold)"
        )


@contextmanager
def cpu_budget(threads):
    """Bound concurrent Linux pipeline workers to the requested CPU allocation."""
    if not hasattr(os, "sched_getaffinity"):
        yield None
        return
    available = os.sched_getaffinity(0)
    selected = sorted(available)[:threads]
    restricted = len(selected) < len(available)
    if restricted:
        os.sched_setaffinity(0, selected)
    try:
        yield selected
    finally:
        if restricted:
            os.sched_setaffinity(0, available)


@contextmanager
def lock(path):
    """The OS releases the advisory lock even on abrupt process termination."""
    with path.open("a+b") as fh:
        try:
            if os.name == "nt":
                import msvcrt

                if fh.seek(0, os.SEEK_END) == 0:
                    fh.write(b"\0")
                    fh.flush()
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another workflow owns {path}") from exc
        yield fh.fileno()


class Executor:
    def __init__(self, root, server, threads, lock_fds=()):
        self.root, self.server, self.threads = root, server, threads
        self.last_check = 0.0
        self.lock_fds = tuple(lock_fds) if os.name == "posix" else ()

    def log(self, event, **values):
        with (self.root / "events.jsonl").open("a", encoding="utf-8") as handle:
            print(json.dumps({"utc": stamp(), "event": event, **values}), file=handle)

    def space(self, phase):
        if self.server:
            snapshot = server_space()
            self.log("disk", phase=phase, **snapshot)
            ensure_space(snapshot["free_bytes"])

    def tick(self):
        if self.server and time.monotonic() >= self.last_check + 0.25:
            self.last_check = time.monotonic()
            ensure_space(shutil.disk_usage("/data1").free)

    def command(self, name, pipeline, work, output=None):
        """Run a pipeline without a shell. Check every member, including upstream."""
        from contextlib import ExitStack

        pipeline = [[str(x) for x in argv] for argv in pipeline]
        self.space(name + ":start")
        self.log("start", step=name, pipeline=pipeline, cwd=str(work))
        env = dict(
            os.environ,
            TMPDIR=str(work),
            TEMP=str(work),
            TMP=str(work),
            PYTHONDONTWRITEBYTECODE="1",
            LC_ALL="C",
            PYTHONPATH=os.pathsep.join(
                filter(
                    None,
                    [
                        str(Path(__file__).resolve().parents[1]),
                        os.environ.get("PYTHONPATH"),
                    ],
                )
            ),
            OMP_NUM_THREADS=str(self.threads),
            OPENBLAS_NUM_THREADS=str(self.threads),
            MKL_NUM_THREADS=str(self.threads),
        )
        procs = []
        try:
            with ExitStack() as stack:
                log = stack.enter_context((self.root / "tools.log").open("ab"))
                prev = None
                for i, argv in enumerate(pipeline):
                    dst = subprocess.PIPE
                    if i + 1 == len(pipeline):
                        dst = stack.enter_context(output.open("wb")) if output else log
                    tool_env = dict(
                        env,
                        PATH=str(Path(argv[0]).parent)
                        + os.pathsep
                        + env.get("PATH", ""),
                    )
                    proc = subprocess.Popen(
                        argv,
                        cwd=work,
                        env=tool_env,
                        stdin=prev or subprocess.DEVNULL,
                        stdout=dst,
                        stderr=log,
                        start_new_session=(os.name == "posix"),
                        pass_fds=self.lock_fds,
                    )
                    procs.append(proc)
                    if prev is not None:
                        prev.close()
                    prev = proc.stdout
                while any(p.poll() is None for p in procs):
                    self.tick()
                    if any(p.returncode not in (None, 0) for p in procs):
                        break
                    time.sleep(0.10)
                if any(p.returncode != 0 for p in procs):
                    raise RuntimeError(
                        f"{name} failed; inspect {self.root / 'tools.log'}"
                    )
        finally:
            for proc in procs:
                if proc.stdout:
                    proc.stdout.close()
                if os.name == "posix":
                    # Shell launchers may leave workers alive when their parent exits.
                    if proc.poll() != 0:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                elif proc.poll() is None:
                    proc.kill()
            self.log("end", step=name, exit_codes=[p.wait() for p in procs])

    def environment(self, cpus=None):
        self.log(
            "environment",
            host=platform.node(),
            platform=platform.platform(),
            python=sys.executable,
            python_version=platform.python_version(),
            python_prefix=sys.prefix,
            python_base_prefix=sys.base_prefix,
            cpu_affinity=cpus,
            threads=self.threads,
        )
