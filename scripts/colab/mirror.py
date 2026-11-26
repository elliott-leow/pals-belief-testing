"""Persistence for the Colab driver: one interface, two stores. Standard library only at import time (HfMirror
imports huggingface_hub lazily; Colab's system python has it).

    store layout (a private Hugging Face repo, or a local directory in tests):
        bundle/    code.tar.gz, data.tar, MANIFEST.sha256, judge/{cache.jsonl, qop_calibration.*}   (laptop push)
        mirror/    results/info_model (incl. ckpt dirs), results/info_rl/eval, logs                (driver)
        state/     ledger.json, state.json, knobs.json, STATUS.md, events.jsonl, LOCK.json, supervisor_notes.jsonl,
                   vm_age.json, driver_exit.json                                                    (driver)
        commands/  <name>.json from the supervisor; commands/done/<nonce>.json, commands/deferred/<nonce>  (both)

Two kinds of data:
  * control files (state/, commands/) live in a local CONTROL directory (`ctrl`) that the driver, its step hooks and
    supervision.py read and write as plain files. LocalDirMirror: ctrl IS the store. HfMirror: ctrl is a local
    working copy; `pull_ctrl()` fetches it, `commit()` pushes every changed control file (and deletes the command
    files that were consumed) in the same atomic commit as the staged data.
  * data under mirror/ is staged with put_file / put_bytes / delete and written by `commit()`: ONE commit per call.
    On the Hub a commit is atomic (a checkpoint directory lands whole or not at all; `_COMPLETE.json` stays as belt
    and braces); the local store writes each file via a temp name + rename and `_COMPLETE.json` last.
  * `files(prefix)` lists the STORE (rel -> size), never local intentions: a failed commit leaves staged data
    staged (retried by the next commit) and the listing unchanged, so a failed sync never looks like a success.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

CTRL_PREFIXES = ("state/", "commands/")


def _utc(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if t is None else t))


@contextlib.contextmanager
def _flock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


class Mirror:
    """Interface. Subclasses implement _files, _read_bytes, _apply (one atomic commit), _download."""
    kind = "abstract"

    def __init__(self, ctrl: Path, local: Path):
        self.ctrl = Path(ctrl)             # control working directory: ctrl/state, ctrl/commands
        self.local = Path(local)           # per-VM scratch (locks, index, staging)
        self.local.mkdir(parents=True, exist_ok=True)
        self.ctrl.mkdir(parents=True, exist_ok=True)
        self._puts: dict[str, tuple[str, object]] = {}   # rel -> ("file", path) | ("bytes", bytes)
        self._dels: set[str] = set()
        self._lock = threading.Lock()
        self.notes: list[str] = []                    # non-fatal commit notes (staged files that vanished locally)
        self.last_ok_utc: str | None = None
        self.last_error: str | None = None

    # ---- staging
    def put_file(self, rel: str, src: Path) -> None:
        with self._lock:
            self._dels.discard(rel)
            self._puts[rel] = ("file", str(src))

    def put_bytes(self, rel: str, data: bytes) -> None:
        with self._lock:
            self._dels.discard(rel)
            self._puts[rel] = ("bytes", bytes(data))

    def put_dir(self, rel_dir: str, src_dir: Path, skip=lambda p: False) -> list[str]:
        out = []
        for f in sorted(Path(src_dir).iterdir()):
            if f.is_file() and not skip(f):
                self.put_file(f"{rel_dir}/{f.name}", f)
                out.append(f"{rel_dir}/{f.name}")
        return out

    def delete(self, rel: str) -> None:
        """A file or a folder (everything under rel/)."""
        with self._lock:
            self._puts = {k: v for k, v in self._puts.items() if k != rel and not k.startswith(rel.rstrip("/") + "/")}
            self._dels.add(rel.rstrip("/"))

    def pending(self) -> bool:
        return bool(self._puts or self._dels)

    # ---- reading the store
    def files(self, prefix: str = "") -> dict[str, int]:
        return {k: v for k, v in self._files().items() if k.startswith(prefix)}

    def exists(self, rel: str) -> bool:
        f = self._files()
        return rel in f or any(k.startswith(rel.rstrip("/") + "/") for k in f)

    def read_text(self, rel: str) -> str | None:
        b = self._read_bytes(rel)
        return None if b is None else b.decode("utf-8", errors="replace")

    def read_json(self, rel: str, default=None):
        t = self.read_text(rel)
        try:
            return json.loads(t) if t is not None else default
        except ValueError:
            return default

    def download(self, rels: list[str], dest: Path, strip: str = "") -> int:
        """Copy store files to dest/<rel minus `strip`>; files already present locally are left alone."""
        todo = [r for r in rels if not (Path(dest) / r[len(strip):]).exists()]
        if todo:
            self._download(todo, Path(dest), strip)
        return len(todo)

    # ---- commit
    def commit(self, message: str) -> bool:
        """Push everything staged plus the changed control files in ONE commit. True on success (or nothing to do)."""
        with _flock(self.local / "commit.lock"):
            with self._lock:
                puts, dels = dict(self._puts), set(self._dels)
            cputs, cdels = self._ctrl_changes()
            puts.update(cputs)
            dels |= cdels
            gone = sorted(k for k, (kind, src) in puts.items() if kind == "file" and not Path(src).exists())
            if gone:                                 # a staged file removed locally since: skip it, do not fail all
                for k in gone:
                    del puts[k]
                with self._lock:
                    for k in gone:
                        if self._puts.get(k, ("", ""))[0] == "file" and not Path(self._puts[k][1]).exists():
                            del self._puts[k]
                self.notes.append(f"{_utc()} {message}: skipped {len(gone)} staged file(s) missing locally: "
                                  + ", ".join(gone[:5]))
                print(f"[mirror] {self.notes[-1]}", file=sys.stderr, flush=True)
            if not puts and not dels:
                return True
            try:
                self._apply(puts, dels, message)
            except Exception as e:                   # the caller sees False; staged data stays staged
                self.last_error = f"{_utc()} {message}: {type(e).__name__}: {str(e)[:300]}"
                return False
            with self._lock:
                for k, v in puts.items():
                    if self._puts.get(k) == v:
                        del self._puts[k]
                self._dels -= dels
            self._ctrl_committed(cputs, cdels)
            self.last_ok_utc, self.last_error = _utc(), None
            return True

    # ---- control directory sync (no-ops for the local store, where ctrl is the store)
    def pull_ctrl(self, what=("state/", "commands/")) -> int:
        return 0

    def _ctrl_changes(self) -> tuple[dict, set]:
        return {}, set()

    def _ctrl_committed(self, puts: dict, dels: set) -> None:
        pass

    def verify_write(self) -> None:
        """Fail fast when the store cannot be written."""
        self.put_bytes("state/write_check.json", json.dumps({"utc": _utc(), "pid": os.getpid()}).encode())
        if not self.commit("write check"):
            raise PermissionError(f"cannot write to the store: {self.last_error}")

    def describe(self) -> str:
        return self.kind

    # ---- implementation hooks
    def _files(self) -> dict[str, int]:
        raise NotImplementedError

    def _read_bytes(self, rel: str) -> bytes | None:
        raise NotImplementedError

    def _apply(self, puts: dict, dels: set, message: str) -> None:
        raise NotImplementedError

    def _download(self, rels: list[str], dest: Path, strip: str) -> None:
        raise NotImplementedError


class LocalDirMirror(Mirror):
    """A directory as the store (tests, and the old Drive layout). The control directory IS the store."""
    kind = "local"

    def __init__(self, root: Path, local: Path | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        super().__init__(self.root, Path(local) if local else self.root / ".local")

    def describe(self) -> str:
        return f"local:{self.root}"

    def _files(self) -> dict[str, int]:
        out = {}
        for dp, dn, fn in os.walk(self.root):
            dn[:] = [d for d in dn if not d.startswith(".")]
            for f in fn:
                if f.startswith("."):
                    continue
                p = Path(dp) / f
                try:
                    out[str(p.relative_to(self.root))] = p.stat().st_size
                except OSError:
                    pass
        return out

    def _read_bytes(self, rel: str) -> bytes | None:
        try:
            return (self.root / rel).read_bytes()
        except OSError:
            return None

    def _apply(self, puts: dict, dels: set, message: str) -> None:
        # deletions first, then every file via temp + rename, `_COMPLETE.json` files last
        for rel in dels:
            p = self.root / rel
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.exists():
                p.unlink()
        order = sorted(puts, key=lambda r: (r.endswith("_COMPLETE.json"), r.endswith("/latest"), r))
        for rel in order:
            kind, src = puts[rel]
            dst = self.root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.tmp{os.getpid()}_{threading.get_ident()}")
            if kind == "file":
                shutil.copyfile(src, tmp)
            else:
                tmp.write_bytes(src)
            os.replace(tmp, dst)

    def _download(self, rels: list[str], dest: Path, strip: str) -> None:
        for rel in rels:
            out = dest / rel[len(strip):]
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(f".{out.name}.restore{os.getpid()}")
            shutil.copyfile(self.root / rel, tmp)
            os.replace(tmp, out)


class HfMirror(Mirror):
    """A private Hugging Face repo as the store. One `create_commit` per commit() (atomic); LFS for large files
    is automatic. 429 / 5xx / connection errors are retried with backoff (up to `max_wait_s`); anything else fails
    the commit (the caller records it; staged data stays staged). The control directory is a local working copy:
    pull_ctrl() downloads state/ and new command files; commit() pushes changed control files and deletes the
    command files that were consumed locally."""
    kind = "hf"

    def __init__(self, repo_id: str, token: str | None, local: Path, api=None, max_wait_s: float = 600.0,
                 sleep=time.sleep, create: bool = True):
        self.repo_id, self.token = repo_id, token
        self.max_wait_s, self.sleep = max_wait_s, sleep
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
        self.api = api
        super().__init__(Path(local) / "hub_ctrl", Path(local))
        if create:
            self._retry(lambda: self.api.create_repo(repo_id, private=True, repo_type="model", exist_ok=True))
        self._listing: dict[str, int] | None = None
        self._index_path = self.local / "hub_ctrl_index.json"     # control files as last pushed / pulled

    def describe(self) -> str:
        return f"hf:{self.repo_id}"

    # ---- retry
    def _retry(self, fn):
        t0, wait = time.time(), 5.0
        while True:
            try:
                return fn()
            except Exception as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                transient = status in (408, 409, 429, 500, 502, 503, 504) or type(e).__name__ in (
                    "ConnectionError", "Timeout", "ReadTimeout", "ConnectTimeout", "RemoteDisconnected")
                if not transient or time.time() - t0 + wait > self.max_wait_s:
                    raise
                self.sleep(wait)
                wait = min(wait * 2, 120.0)

    # ---- store listing (cached per process; refreshed after failures and on demand)
    def _files(self) -> dict[str, int]:
        if self._listing is None:
            self.refresh()
        return dict(self._listing or {})

    def refresh(self, prefix: str | None = None) -> dict[str, int]:
        """List the store (or one folder of it). The Hub has no empty directories, so a folder that does not exist
        (commands/ on a fresh repo or after every drained command, mirror/ before the first sync, a new run dir)
        answers 404: that is an EMPTY listing for that prefix. A 404 on the whole repo (prefix None) still raises."""
        if self._listing is None:
            prefix = None                                  # never cache a partial listing as the whole store
        try:
            entries = self._retry(lambda: list(self.api.list_repo_tree(self.repo_id, path_in_repo=prefix,
                                                                       recursive=True)))
        except Exception as e:
            if prefix is None or not _entry_not_found(e):
                raise
            entries = []
        found = {}
        for e in entries:
            size = getattr(e, "size", None)
            if size is not None and not getattr(e, "tree_id", None):           # files only (RepoFile has size)
                found[e.path] = int(size)
        if prefix is None:
            self._listing = found
        else:
            pre = prefix.rstrip("/")
            self._listing = {k: v for k, v in self._listing.items() if k != pre and not k.startswith(pre + "/")}
            self._listing.update(found)
        return found

    def _read_bytes(self, rel: str) -> bytes | None:
        if rel not in self._files():
            return None
        from huggingface_hub import hf_hub_download
        try:
            p = self._retry(lambda: hf_hub_download(self.repo_id, rel, token=self.token,
                                                    local_dir=str(self.local / "dl"), force_download=True))
        except Exception as e:                      # deleted since the listing (e.g. a consumed command): absent
            if not _entry_not_found(e):
                raise
            self._listing = None
            return None
        return Path(p).read_bytes()

    def _download(self, rels: list[str], dest: Path, strip: str) -> None:
        from huggingface_hub import snapshot_download
        stage = self.local / "dl"
        for b in range(0, len(rels), 200):
            chunk = rels[b: b + 200]
            self._retry(lambda: snapshot_download(self.repo_id, token=self.token, allow_patterns=chunk,
                                                  local_dir=str(stage)))
            for rel in chunk:
                src = stage / rel
                if not src.exists():                # gone since the listing (snapshot_download skips no-match
                    self._listing = None            # patterns silently): absent, the next listing tells
                    continue
                out = dest / rel[len(strip):]
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_name(f".{out.name}.restore{os.getpid()}")
                shutil.copyfile(src, tmp)
                os.replace(tmp, out)

    def _apply(self, puts: dict, dels: set, message: str, _retried: bool = False) -> None:
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        if dels:
            # Another process (a step hook, the laptop) may have committed what we now delete since this process
            # last listed: re-list the parent folder of every deletion so it is not dropped as "not in the store".
            parents = {rel.rsplit("/", 1)[0] if "/" in rel else None for rel in dels}
            if None in parents or self._listing is None:
                self.refresh()
            else:
                for par in sorted(parents):
                    if not any(par.startswith(q + "/") for q in parents if q != par):   # covered by an ancestor
                        self.refresh(par)
        listing = self._files()
        ops = []
        for rel in sorted(dels):                       # only what exists in the store (a delete of nothing is an error)
            if rel in listing:
                ops.append(CommitOperationDelete(path_in_repo=rel))
            elif any(k.startswith(rel + "/") for k in listing):
                ops.append(CommitOperationDelete(path_in_repo=rel + "/", is_folder=True))
        for rel in sorted(puts, key=lambda r: (r.endswith("_COMPLETE.json"), r)):
            kind, src = puts[rel]
            ops.append(CommitOperationAdd(path_in_repo=rel, path_or_fileobj=src if kind == "file" else bytes(src)))
        if not ops:
            return
        try:
            self._retry(lambda: self.api.create_commit(self.repo_id, operations=ops, commit_message=message[:200]))
        except Exception as e:
            self._listing = None                       # re-list next time: the store state is uncertain
            if dels and not _retried and _entry_not_found(e):
                # a path deleted by someone else between our listing and the commit: re-list, drop it, retry once
                return self._apply(puts, dels, message, _retried=True)
            raise
        for rel in dels:
            self._listing = {k: v for k, v in self._listing.items() if k != rel and not k.startswith(rel + "/")}
        for rel, (kind, src) in puts.items():
            try:
                self._listing[rel] = Path(src).stat().st_size if kind == "file" else len(src)
            except OSError:
                self._listing = None
                break

    # ---- control working copy
    def _index(self) -> dict:
        try:
            return json.loads(self._index_path.read_text())
        except (OSError, ValueError):
            return {}

    def _save_index(self, idx: dict) -> None:
        tmp = self._index_path.with_name(f".{self._index_path.name}.tmp{os.getpid()}")
        tmp.write_text(json.dumps(idx))
        os.replace(tmp, self._index_path)

    def _scan_ctrl(self) -> dict[str, list]:
        out = {}
        for pre in CTRL_PREFIXES:
            base = self.ctrl / pre
            if not base.exists():
                continue
            for dp, dn, fn in os.walk(base):
                for f in fn:
                    if f.startswith("."):
                        continue
                    p = Path(dp) / f
                    st = p.stat()
                    out[str(p.relative_to(self.ctrl))] = [st.st_size, st.st_mtime_ns]
        return out

    def _ctrl_changes(self) -> tuple[dict, set]:
        idx, now = self._index(), self._scan_ctrl()
        puts = {rel: ("file", str(self.ctrl / rel)) for rel, sig in now.items() if idx.get(rel) != sig}
        dels = {rel for rel in idx if rel not in now}           # e.g. a command file consumed by the driver
        return puts, dels

    def _ctrl_committed(self, puts: dict, dels: set) -> None:
        idx = self._index()
        for rel in puts:
            p = self.ctrl / rel
            if p.exists():
                st = p.stat()
                idx[rel] = [st.st_size, st.st_mtime_ns]
        for rel in dels:
            idx.pop(rel, None)
        self._save_index(idx)

    def pull_ctrl(self, what=("state/", "commands/")) -> int:
        """Fetch control files from the store that are missing or newer there: state/ at session start, new
        command files at every poll (files consumed locally are never fetched again: their delete is pending or
        committed)."""
        listing = {}
        for pre in what:
            found = self.refresh(pre.rstrip("/"))
            listing.update({k: v for k, v in found.items() if k.startswith(pre)})
        idx = self._index()
        # a file this VM already has, or consumed (in the index but deleted here: its delete is pending or done),
        # is never fetched again; everything else is (a new VM fetches all of state/ and commands/)
        todo = [rel for rel in listing if not (self.ctrl / rel).exists() and rel not in idx]
        if todo:
            self._download(todo, self.ctrl, "")
            todo = [rel for rel in todo if (self.ctrl / rel).exists()]     # vanished since the listing: absent
            for rel in todo:
                st = (self.ctrl / rel).stat()
                idx[rel] = [st.st_size, st.st_mtime_ns]
            self._save_index(idx)
        return len(todo)


def _entry_not_found(e: Exception) -> bool:
    """A missing file / folder on the Hub (not a missing repo, revision or permission problem)."""
    try:
        from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError
    except ImportError:                                    # pragma: no cover
        return False
    if isinstance(e, (RepositoryNotFoundError, RevisionNotFoundError)):
        return False
    if isinstance(e, EntryNotFoundError):                  # includes RemoteEntryNotFoundError
        return True
    from huggingface_hub.errors import HfHubHTTPError
    status = getattr(getattr(e, "response", None), "status_code", None)
    return isinstance(e, HfHubHTTPError) and status == 404     # a plain 404 from the tree / file endpoint


def make_mirror(spec: str | None, local: Path, token: str | None = None) -> Mirror:
    """`local:<dir>` (tests) or `hf:<user>/<repo>` / `<user>/<repo>` (a private Hugging Face repo)."""
    if not spec:
        raise ValueError("no store configured: set HF_RUN_REPO (<user>/<repo>) or PALS_MIRROR=local:<dir>")
    if spec.startswith("local:"):
        return LocalDirMirror(Path(spec[len("local:"):]), local)
    repo = spec[3:] if spec.startswith("hf:") else spec
    return HfMirror(repo, token or os.environ.get("HF_TOKEN"), local)
