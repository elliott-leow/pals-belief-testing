# Running the section-22 GPU experiment on Colab

This is how the run of 2026-11-13 was actually done, with what went wrong fixed (docs/BELIEF_REBUILD.md 22.4 to 22.6).
Colab is compute only. Repository on the laptop: `/Users/elliottleow/Projects/social_acc_test`.

## 1. Rules that are never broken

1. **No Google Drive.** No mount, no "Save a copy in Drive", no access granted to Drive. Nothing is stored there.
2. **No credentials typed by an agent.** The one token this route needs is entered by the author as a Colab secret.
3. **No test worlds, no worlds of the two held-out subreddits** leave the laptop; the bundle builder removes them.
4. **Rules are fixed before results.** A change to the code after a run has started means a new bundle and a new run.
   A change made after seeing data is written down as a deviation (as in 22.4).
5. **One cell is always executing.** Colab reclaims a runtime whose notebook runs nothing ("disconnected due to
   inactivity"), even while the background run is busy. Do not reload or close the tab.

## 2. What is prepared

| | |
|---|---|
| Bundle | `data/belief/private/colab_bundle/policy_wm_bundle.tar.gz`, built by `python scripts/prelim/policy_wm_bundle.py`. Rebuild after any change to a bundled file; snapshots of an older bundle are refused |
| Model | `allenai/Olmo-3-7B-Instruct` at the revision named in the manifest, downloaded by Colab from Hugging Face |
| Driver | `scripts/colab_belief/policy_wm_colab.py` (`setup`, `start`, `watch` on Colab; `unpack` on the laptop) |
| Uploader | `scripts/colab_belief/policy_wm_push.py` (status and snapshots to a private GitHub repository) |
| Transfer repository | private, `elliott-leow/pals-colab-transfer`; one release per bundle (`bundle-<id>`: the bundle) and per run (`run-<id>`: status and snapshots) |

## 3. Route B: through a private GitHub repository (the route used)

Use this when the browser cannot upload or download files (the desktop app's built-in browser cannot).

**Once, by the author:** create a fine-grained GitHub token with "Contents: read and write" on the transfer repository
only, and store it in Colab (key icon, "Secrets") under the name `GH_PUSH` with notebook access on. Revoke it after the run.

**On the laptop:**

```bash
cd /Users/elliottleow/Projects/social_acc_test
.venv/bin/python scripts/prelim/policy_wm_bundle.py                      # prints the bundle id and sha256
gh release create bundle-<id> --repo elliott-leow/pals-colab-transfer --target master --title bundle-<id> --notes "" \
  data/belief/private/colab_bundle/policy_wm_bundle.tar.gz
caffeinate -ims &                                                        # the laptop stays awake to monitor
```

A release asset of a private repository is fetched in Colab through a signed link that lives about five minutes:
`curl -s -o /dev/null -w '%{redirect_url}' -H "Authorization: Bearer $(gh auth token)" -H "Accept: application/octet-stream" https://api.github.com/repos/elliott-leow/pals-colab-transfer/releases/assets/<asset id>`.
The link goes into the cell; the token never does.

**In Colab** (`https://colab.research.google.com/notebooks/empty.ipynb`, the scratch notebook, which is not saved to
Drive; Runtime, "Change runtime type": A100 GPU, High-RAM; check after connecting that the status bar says A100, because
a new session can come back as CPU). One cell does everything and then keeps the notebook busy:

```python
import hashlib, os, subprocess, tarfile, urllib.request
from google.colab import userdata
os.chdir("/content"); os.environ["PWM_NO_BROWSER_DL"] = "1"
for name, url, sha in [("policy_wm_bundle.tar.gz", "<signed link>", "<sha256>")]:      # when continuing: add the newest snapshot
    urllib.request.urlretrieve(url, name); assert hashlib.sha256(open(name, "rb").read()).hexdigest() == sha, name
tarfile.open("policy_wm_bundle.tar.gz").extractall("/content", filter="data")
%run /content/pals/scripts/colab_belief/policy_wm_colab.py setup
%run /content/pals/scripts/colab_belief/policy_wm_colab.py start
subprocess.Popen("nohup python /content/pals/scripts/colab_belief/policy_wm_push.py >> /content/push.log 2>&1 &", shell=True,
                 env=dict(os.environ, GH_PUSH=userdata.get("GH_PUSH")), start_new_session=True)
%run /content/pals/scripts/colab_belief/policy_wm_colab.py watch
```

`setup` checks the GPU and the bundle, restores a snapshot of the same bundle if one is in `/content`, installs pinned
packages, downloads the model, runs the tests and a short trial; it ends with `SETUP DONE` or stops with `STOP:`.
`watch` prints a line every five minutes until the run ends; it is the cell that keeps the runtime alive.

**On the laptop, while it runs:** the release `run-<id>` carries one status line (time, running, exit code, GPU,
finished steps, last log line), renewed every two minutes, and the snapshots.

```bash
gh release view run-<id> --repo elliott-leow/pals-colab-transfer --json body -q .body
gh release download run-<id> --repo elliott-leow/pals-colab-transfer -p '<snapshot name>' -D data/belief/private/v71/gpu_results/incoming
.venv/bin/python scripts/colab_belief/policy_wm_colab.py unpack data/belief/private/v71/gpu_results/incoming/<snapshot name>
```

`unpack` must print `0 hash mismatches` and `the current local bundle`.

## 4. Check each result when it lands, not after the run

The first run found its problems only at the end (22.5). For every finished step, on the laptop, before the next one
is far along:

- **Step 1 (preview):** does the read-out agree with the writer's tables at all (cell agreement well above chance,
  split-half at least 0.7)? If not, switch the read-out now and write it down.
- **Each arm:** read the report's four lines. The arm must beat the best single rule and the question-type prior (the
  baselines that need no model); its value on training worlds shows whether it has fitted them; the curve shows
  whether the first-move value was still rising at the last pass (too few passes) or fell on the select worlds while
  rising on training worlds (too little data). If an arm is level with the type prior, the remaining arms of the same
  kind will be too: stop and change the method instead of running them.
- **Status older than ten minutes:** the session is lost. Reconnect, check the runtime type, run the cell again with
  the newest snapshot added to the list. Finished steps are skipped; a training arm continues after its last finished
  pass; the base read-out continues from the worlds already read.

## 5. Route A: browser upload and download

Only with a browser that can upload and download files (ordinary Chrome). First cell: `from google.colab import files;
files.upload()` for the bundle (and the newest snapshot when continuing), unpack as above, then `setup`, `start` and
`watch` in three cells, without `PWM_NO_BROWSER_DL`. `watch` then downloads a snapshot to `~/Downloads` after every step
(allow multiple downloads for colab.research.google.com). This route was not exercised.

## 6. The end

- **Success:** the status says `running False | exit 0` and a `policy_wm_results_*.tar.gz` asset appears (it holds the
  trained weights of every arm). Download and `unpack` it, then in Colab: Runtime, "Disconnect and delete runtime".
- **Error:** the status carries the log's tail and a snapshot is pushed. Fix the cause on the laptop, rebuild the bundle
  (a new id, so the run starts again), or, if the fault was Colab's, continue from the snapshot.
- The author revokes the `GH_PUSH` token.
