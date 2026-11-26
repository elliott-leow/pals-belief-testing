"""HfMirror against a fake HfApi (no network): one create_commit per commit (atomic batches), delete operations only
for what exists, the optimizer prune policy through sync_to_mirror, 429 / 5xx backoff, a failed commit leaving data
staged, and the control-copy round trip (state pushed, a supervisor command pulled, consumed and deleted)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

hub = pytest.importorskip("huggingface_hub")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "colab"))
import colab_lib as L  # noqa: E402
import mirror as Mr  # noqa: E402


class HTTPErr(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.response = SimpleNamespace(status_code=status)


def _hub_404(cls, msg):
    """The real huggingface_hub exception the Hub raises (built on a real 404 response)."""
    import httpx2
    from huggingface_hub import errors as E
    r = httpx2.Response(404, request=httpx2.Request("GET", "https://huggingface.co/api/models/me/run/tree/main"))
    return getattr(E, cls)(msg, response=r)


class FakeApi:
    """Behaves like the Hub where it matters: no empty folders, so listing a folder with no files is a 404
    (RemoteEntryNotFoundError, "<path> does not exist on main"); a missing repo is RepositoryNotFoundError."""
    def __init__(self):
        self.files, self.commits, self.fail = {}, [], []
        self.tree_error = "RemoteEntryNotFoundError"
        self.repo_missing = False

    def create_repo(self, repo_id, private, repo_type, exist_ok):
        assert private is True
        self.created = repo_id

    def create_commit(self, repo_id, operations, commit_message):
        if self.fail:
            raise self.fail.pop(0)
        new = dict(self.files)
        for op in operations:
            if isinstance(op, hub.CommitOperationDelete):
                p = op.path_in_repo.rstrip("/")
                hit = [k for k in new if k == p or k.startswith(p + "/")]
                assert hit, f"delete of a missing path {p}"
                for k in hit:
                    del new[k]
            else:
                src = op.path_or_fileobj
                new[op.path_in_repo] = Path(src).read_bytes() if isinstance(src, str) else bytes(src)
        self.files = new                                          # atomic: all or nothing
        self.commits.append((commit_message, [type(o).__name__ for o in operations]))

    def list_repo_tree(self, repo_id, path_in_repo=None, recursive=True):
        if self.repo_missing:
            raise _hub_404("RepositoryNotFoundError", "404 Client Error. Repository Not Found")
        pre = (path_in_repo or "").rstrip("/")
        out = [SimpleNamespace(path=k, size=len(v), tree_id=None) for k, v in self.files.items()
               if not pre or k == pre or k.startswith(pre + "/")]
        if pre and not out:
            raise _hub_404(self.tree_error, f"404 Client Error. {pre} does not exist on main")
        return out


@pytest.fixture
def fake(tmp_path, monkeypatch):
    api = FakeApi()

    def dl(repo_id, filename, token=None, local_dir=None, force_download=False):
        if filename not in api.files:
            raise _hub_404("RemoteEntryNotFoundError", f"404 Client Error. {filename} does not exist on main")
        out = Path(local_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(api.files[filename])
        return str(out)

    def snap(repo_id, token=None, allow_patterns=None, local_dir=None):
        for k in allow_patterns:                                  # a pattern that matches nothing is skipped
            if k in api.files:
                dl(repo_id, k, local_dir=local_dir)

    monkeypatch.setattr(hub, "hf_hub_download", dl)
    monkeypatch.setattr(hub, "snapshot_download", snap)
    m = Mr.HfMirror("me/run", "tok", tmp_path / "local", api=api, sleep=lambda s: None)
    return api, m


def test_one_commit_per_sync_and_deletes_only_existing(fake, tmp_path):
    api, m = fake
    a = tmp_path / "a.bin"
    a.write_bytes(b"x" * 10)
    m.put_file("mirror/a.bin", a)
    m.put_bytes("mirror/b.txt", b"hello")
    m.delete("mirror/never-existed")
    assert m.commit("first") and len(api.commits) == 1
    assert api.commits[0][1] == ["CommitOperationAdd", "CommitOperationAdd"]      # the missing delete is dropped
    m.delete("mirror/a.bin")
    m.put_bytes("mirror/c.txt", b"c")
    assert m.commit("second") and api.commits[1][1] == ["CommitOperationDelete", "CommitOperationAdd"]
    assert set(api.files) == {"mirror/b.txt", "mirror/c.txt", "state/write_check.json"} - {"state/write_check.json"}
    assert m.files("mirror/") == {"mirror/b.txt": 5, "mirror/c.txt": 1}


def test_backoff_on_429_and_5xx_then_failure_keeps_data_staged(fake):
    api, m = fake
    api.fail = [HTTPErr(429), HTTPErr(503)]
    m.put_bytes("mirror/x.txt", b"x")
    assert m.commit("retried") and api.files["mirror/x.txt"] == b"x"               # two transient errors absorbed
    api.fail = [HTTPErr(403)]                                                       # not transient: fails now
    m.put_bytes("mirror/y.txt", b"y")
    assert m.commit("denied") is False and "403" in m.last_error and m.pending()
    assert "mirror/y.txt" not in api.files and "mirror/y.txt" not in m.files("mirror/")
    assert m.commit("again") and api.files["mirror/y.txt"] == b"y" and m.last_error is None


def test_backoff_gives_up_after_max_wait(fake):
    api, m = fake
    m.max_wait_s = 30
    api.fail = [HTTPErr(429)] * 50
    m.put_bytes("mirror/z.txt", b"z")
    assert m.commit("throttled") is False and "429" in m.last_error


def _ckpt(d: Path, opt=True):
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_bytes(b"w" * 20)
    (d / "adapter_config.json").write_text("{}")
    (d / "trainer_state.json").write_text("{}")
    if opt:
        (d / "optimizer.pt").write_bytes(b"o" * 50)


def test_sync_prunes_old_optimizers_and_restore_takes_the_newest(fake, tmp_path):
    api, m = fake
    repo = tmp_path / "repo"
    run = repo / "results" / "info_model" / "dpo_noq"
    for s in (100, 200, 300):
        _ckpt(run / f"ckpt_{s:05d}")
    (run / "latest").write_text("ckpt_00300")
    st = L.sync_to_mirror(repo, m, L.SyncState(tmp_path / "s.json"), keep_opt=2)
    assert st["committed"] and len(api.commits) == 1                     # one atomic commit for 3 checkpoints
    base = "mirror/results/info_model/dpo_noq"
    assert f"{base}/ckpt_00100/optimizer.pt" not in api.files and f"{base}/ckpt_00300/optimizer.pt" in api.files
    assert api.files[f"{base}/latest"] == b"ckpt_00300"
    _ckpt(run / "ckpt_00400")
    (run / "latest").write_text("ckpt_00400")
    st = L.sync_to_mirror(repo, m, L.SyncState(tmp_path / "s.json"), keep_opt=2)
    assert st["pruned"] == 1 and f"{base}/ckpt_00200/optimizer.pt" not in api.files
    assert "optimizer.pt" not in json.loads(api.files[f"{base}/ckpt_00200/_COMPLETE.json"])["files"]
    assert L.ckpt_valid(m, f"{base}/ckpt_00200") and L.ckpt_valid(m, f"{base}/ckpt_00400")
    # a new VM: only the newest checkpoint comes back, with its optimizer
    m2 = Mr.HfMirror("me/run", "tok", tmp_path / "local2", api=api, sleep=lambda s: None, create=False)
    fresh = tmp_path / "fresh"
    r = L.restore_from_mirror(m2, fresh)
    loc = fresh / "results" / "info_model" / "dpo_noq"
    assert (loc / "latest").read_text() == "ckpt_00400" and (loc / "ckpt_00400" / "optimizer.pt").exists()
    assert not (loc / "ckpt_00300").exists() and r["ckpts"] == 1


def test_control_copy_round_trip(fake, tmp_path):
    """state/ files ride on commits; a supervisor command is pulled, consumed locally and deleted on the Hub."""
    api, m = fake
    (m.ctrl / "state").mkdir(parents=True, exist_ok=True)
    (m.ctrl / "state" / "ledger.json").write_text('{"v": 1}')
    assert m.commit("heartbeat") and api.files["state/ledger.json"] == b'{"v": 1}'
    assert m.commit("nothing changed") and len(api.commits) == 1                  # no empty commits
    api.files["commands/x.json"] = b'{"nonce": "n-123456", "cmd": "resume"}'        # the laptop uploads it
    assert m.pull_ctrl(("commands/",)) == 1 and (m.ctrl / "commands" / "x.json").exists()
    (m.ctrl / "commands" / "x.json").unlink()                                      # consumed by the driver
    (m.ctrl / "commands" / "done").mkdir(parents=True)
    (m.ctrl / "commands" / "done" / "n-123456.json").write_text('{"ok": true}')
    assert m.pull_ctrl(("commands/",)) == 0                                        # never fetched twice
    assert m.commit("commands")
    assert "commands/x.json" not in api.files and "commands/done/n-123456.json" in api.files
    # a new VM fetches the state
    m2 = Mr.HfMirror("me/run", "tok", tmp_path / "local2", api=api, sleep=lambda s: None, create=False)
    assert m2.pull_ctrl() >= 2 and (m2.ctrl / "state" / "ledger.json").read_text() == '{"v": 1}'


def test_verify_write_fails_fast(fake):
    api, m = fake
    api.fail = [HTTPErr(403)]
    with pytest.raises(PermissionError):
        m.verify_write()


def test_laptop_supervise_send_reaches_the_driver(fake, tmp_path, monkeypatch):
    """scripts/colab/supervise.py `send` -> commands/<nonce>.json on the Hub -> the driver's pull_ctrl sees it."""
    import supervise as SUP
    api, m = fake
    monkeypatch.setattr(SUP, "store", lambda repo: Mr.HfMirror(repo, None, tmp_path / "laptop", api=api,
                                                               sleep=lambda s: None, create=False))
    assert SUP.main(["send", "knob", "RL_STEPS=220", "--reason", "fit", "--repo", "me/run"]) == 0
    sent = [k for k in api.files if k.startswith("commands/")]
    assert len(sent) == 1 and json.loads(api.files[sent[0]])["value"] == "220"
    assert m.pull_ctrl(("commands/",)) == 1
    with pytest.raises(SystemExit):
        SUP.main(["send", "resume", "extra", "--repo", "me/run"])


# ---- the Hub has no empty folders: a missing prefix is an empty listing, never a crash or a sync failure

def test_fresh_repo_missing_folders_are_empty(fake, tmp_path):
    api, m = fake
    assert m.pull_ctrl() == 0                                         # fresh repo: no state/, no commands/
    assert m.refresh("commands") == {} and m.files("commands/") == {} and m.files("mirror/") == {}
    assert m.exists("state/LOCK.json") is False and m.read_json("state/ledger.json", {"d": 1}) == {"d": 1}
    assert m.read_text("state/STATUS.md") is None
    assert L.restore_from_mirror(m, tmp_path / "fresh")["ckpts"] == 0   # nothing under mirror/ yet
    m.verify_write()                                                  # the first commit still works
    assert "state/write_check.json" in api.files


def test_drained_commands_folder_polls_cleanly(fake):
    """After the only command is consumed and its delete committed, commands/ no longer exists on the Hub."""
    api, m = fake
    api.files["commands/a.json"] = b'{"nonce": "n-1", "cmd": "resume"}'
    assert m.pull_ctrl(("commands/",)) == 1
    (m.ctrl / "commands" / "a.json").unlink()
    assert m.commit("drained") and not any(k.startswith("commands/") for k in api.files)
    for _ in range(3):                                                 # every later poll: empty, no exception
        assert m.pull_ctrl(("commands/",)) == 0
    assert m.files("commands/") == {}
    api.files["commands/b.json"] = b'{"nonce": "n-2", "cmd": "stop"}'  # and the next command still arrives
    assert m.pull_ctrl(("commands/",)) == 1


def test_plain_404_on_a_prefix_is_empty_but_not_on_the_repo(fake):
    api, m = fake
    api.files["state/x.json"] = b"{}"
    m.refresh()
    api.tree_error = "HfHubHTTPError"                                  # a generic 404 from the tree endpoint
    assert m.refresh("commands/done") == {} and "state/x.json" in m.files()   # rest of the cache kept
    api.repo_missing = True                                            # the repo itself is gone / not visible
    with pytest.raises(hub.errors.RepositoryNotFoundError):
        m.refresh("commands")
    m._listing = None
    with pytest.raises(hub.errors.RepositoryNotFoundError):
        m.refresh()                                                    # prefix None: always raises
    api.repo_missing = False
    api.files.clear()
    api.tree_error = "RemoteEntryNotFoundError"
    m._listing = None
    assert m.refresh() == {}                                           # an empty repo root lists as []


def test_supervise_on_an_empty_repo(fake, tmp_path, monkeypatch, capsys):
    import supervise as SUP
    api, m = fake
    monkeypatch.setattr(SUP, "store", lambda repo: Mr.HfMirror(repo, None, tmp_path / "laptop", api=api,
                                                               sleep=lambda s: None, create=False))
    for what in ("status", "events", "results"):
        assert SUP.main([what, "--repo", "me/run"]) == 0
    assert "no state/STATUS.md yet" in capsys.readouterr().out


def test_file_deleted_after_listing_reads_as_absent(fake):
    """A command consumed by the driver between the laptop's listing and its download: absent, not an error."""
    api, m = fake
    api.files["commands/done/n-1.json"] = b'{"ok": true}'
    api.files["commands/c.json"] = b"{}"
    m.refresh()
    del api.files["commands/done/n-1.json"], api.files["commands/c.json"]
    assert m.read_json("commands/done/n-1.json") is None
    assert m.pull_ctrl(("commands/",)) == 0                            # the re-list sees it gone
    m._listing = {"commands/c.json": 2}                                # stale listing straight into a download
    m.download(["commands/c.json"], m.local / "out")
    assert not (m.local / "out" / "commands" / "c.json").exists()


# ---- reviewer round: deletions of files another process committed; vanished staged files; mid-staging commits

def _second(api, tmp_path, name):
    return Mr.HfMirror("me/run", "tok", tmp_path / name, api=api, sleep=lambda s: None, create=False)


def test_driver_deletes_a_marker_a_hook_committed(fake, tmp_path):
    """The driver lists at session start; a step hook (own process, own HfMirror) commits a marker; the driver's
    later deletion (reset_preflight / pin_judge / resume clearing health.json) must reach the Hub."""
    api, driver = fake
    api.files["state/ledger.json"] = b"{}"
    driver.refresh()                                                     # session-start listing
    hook = _second(api, tmp_path, "hook")
    hook.put_bytes("mirror/results/info_model/markers/preflight_rl.json", b'{"ok": 1}')
    hook.put_bytes("mirror/results/info_model/judge/health.json", b'{"down": 1}')
    assert hook.commit("hook marker")
    assert "mirror/results/info_model/judge/health.json" not in driver.files()      # driver's cache is stale
    driver.delete("mirror/results/info_model/markers/preflight_rl.json")
    driver.delete("mirror/results/info_model/judge")                               # a folder delete too
    assert driver.commit("reset") and not driver.pending()
    assert not any(k.startswith("mirror/results/info_model/") for k in api.files)  # gone from the Hub
    assert _second(api, tmp_path, "fresh").files("mirror/") == {}                  # a restore cannot revive them


def test_two_processes_with_different_cached_listings(fake, tmp_path):
    api, a = fake
    b = _second(api, tmp_path, "b")
    a.put_bytes("x/one.txt", b"1")
    assert a.commit("a1")
    b.refresh()                                                          # b sees one.txt
    b.put_bytes("x/two.txt", b"2")
    assert b.commit("b1")                                                # a does not know two.txt
    a.delete("x/two.txt")                                                # a deletes what b wrote
    b.delete("x/one.txt")                                                # b deletes what a wrote
    assert a.commit("a2") and "x/two.txt" not in api.files
    assert b.commit("b2") and "x/one.txt" not in api.files
    a.delete("x/one.txt")                                                # already gone (b): no failed commit
    assert a.commit("a3") and a.last_error is None
    assert a.files("x/") == {} and b.files("x/") == {}


def test_delete_raced_by_another_deleter_retries_once(fake, tmp_path):
    """Listed, then removed by someone else before our commit: the Hub answers 404; re-list, drop it, retry."""
    api, m = fake
    api.files["commands/a.json"] = b"{}"
    real = api.create_commit

    def racy(repo_id, operations, commit_message):
        if api.files.pop("commands/a.json", None) is not None:             # the other deleter wins the race
            raise Mr_404()
        return real(repo_id, operations, commit_message)
    Mr_404 = lambda: _hub_404("RemoteEntryNotFoundError", "404 Client Error. commands/a.json does not exist")  # noqa
    api.create_commit = racy
    m.delete("commands/a.json")
    m.put_bytes("state/s.json", b"{}")
    assert m.commit("race") and api.files["state/s.json"] == b"{}"


def test_staged_file_missing_locally_is_skipped_not_fatal(fake, tmp_path):
    api, m = fake
    keep, gone = tmp_path / "keep.txt", tmp_path / "gone.txt"
    keep.write_text("k")
    gone.write_text("g")
    m.put_file("mirror/keep.txt", keep)
    m.put_file("mirror/gone.txt", gone)
    gone.unlink()                                                        # e.g. a log rotated before the commit
    assert m.commit("partial") and api.files["mirror/keep.txt"] == b"k" and "mirror/gone.txt" not in api.files
    assert not m.pending() and "gone.txt" in m.notes[-1]


def test_commit_mid_staging_never_stores_an_inconsistent_checkpoint(fake, tmp_path):
    """A heartbeat commit from another thread after EVERY staging call of sync_to_mirror: no Hub snapshot may have a
    `latest` naming a checkpoint without its _COMPLETE.json, or a _COMPLETE.json naming a file not stored."""
    import threading
    api, m = fake
    snaps = []
    real = api.create_commit

    def recording(repo_id, operations, commit_message):
        real(repo_id, operations, commit_message)
        snaps.append(dict(api.files))
    api.create_commit = recording

    def beat_after(fn):
        def wrapped(*a, **k):
            fn(*a, **k)
            t = threading.Thread(target=m.commit, args=("heartbeat",))
            t.start()
            t.join()
        return wrapped
    for name in ("put_file", "put_bytes", "delete"):
        setattr(m, name, beat_after(getattr(m, name)))

    repo = tmp_path / "repo"
    run = repo / "results" / "info_model" / "rl_info"
    for s in (100, 200, 300, 400):
        _ckpt(run / f"ckpt_{s:05d}")
        (run / "latest").write_text(f"ckpt_{s:05d}")
        assert L.sync_to_mirror(repo, m, L.SyncState(tmp_path / "s.json"), keep_opt=2)["committed"]
    assert len(snaps) > 20
    base = "mirror/results/info_model/rl_info"
    for snap in snaps:
        if f"{base}/latest" in snap:
            name = snap[f"{base}/latest"].decode()
            assert f"{base}/{name}/_COMPLETE.json" in snap
        for k, v in snap.items():
            if k.endswith("/_COMPLETE.json"):
                d = k.rsplit("/", 1)[0]
                for n, sz in json.loads(v)["files"].items():
                    assert len(snap.get(f"{d}/{n}", b"")) == sz and f"{d}/{n}" in snap, (k, n)
    assert f"{base}/ckpt_00200/optimizer.pt" not in api.files and f"{base}/ckpt_00400/optimizer.pt" in api.files
