# Recommended repository settings

These settings live in GitHub, not in the code, so a maintainer applies them once. Re-check them after milestones
that change CI job names (M1 changes the test matrix).

## 1. General (Settings → General)
* **Pull Requests:** allow **squash merging** only, with the default message set to "Pull request title and
  description". Turn on **Always suggest updating pull request branches** and **Automatically delete head
  branches**.
* **Features:** turn on Issues. Turn on Discussions if you want a place for usage questions.

## 2. Protect `main` (Settings → Rules → Rulesets → New branch ruleset)
* Name `main`, enforcement **Active**, target the **default branch**.
* Turn on:
  * **Restrict deletions** and **Block force pushes**.
  * **Require a pull request before merging**. Set **Required approvals: 0** while there is one maintainer: GitHub
    doesn't let you approve your own pull request, so 1 would block every merge. Raise it to 1 when a second
    maintainer joins. Also turn on **Dismiss stale pull request approvals when new commits are pushed** and
    **Require conversation resolution before merging**.
  * **Require status checks to pass**, with **Require branches to be up to date before merging**. Add `lint`,
    the nine `test (<os>, py<version>)` jobs, `test (lowest supported versions)` and
    `test (end-to-end, pretrained model)`. They only appear in the picker after they have run once, for example
    on the M1 pull request.

## 3. Security (Settings → Advanced Security / Code security)
* Turn on **Private vulnerability reporting** (needed for [`SECURITY.md`](../SECURITY.md)).
* Turn on **Dependabot alerts** and **Dependabot security updates**.
* Turn on **Secret scanning** and **Push protection**.
* CodeQL code scanning arrives with M6.

## 4. Labels and milestones
With the [GitHub CLI](https://cli.github.com/), run these from the repository root.

Create or update every label in [`.github/labels.yml`](../.github/labels.yml):

```bash
pip install pyyaml
python - <<'PY'
import subprocess, yaml
for label in yaml.safe_load(open(".github/labels.yml")):
    subprocess.run(["gh", "label", "create", label["name"], "--color", label["color"],
                    "--description", label["description"], "--force"], check=True)
PY
```

Create the Phase A milestones:

```bash
for m in "M1: Modernise (v0.4.0)" "M2: Any backbone (v0.5.0)" "M3: Data (v0.6.0)" \
         "M4: Training engine (v0.7.0)" "M5: Evaluation and export (v0.8.0)" "M6: Hardening and release (v1.0.0)"; do
  gh api repos/{owner}/{repo}/milestones -f title="$m"
done
```

## 5. Before the first PyPI release (M6)
* Create the `peftkit` project on PyPI and add a **trusted publisher** for this repository (workflow
  `release.yml`, environment `pypi`).
* Create a GitHub **environment** named `pypi` (Settings → Environments). Require your approval on it, so nothing is
  published without you.
