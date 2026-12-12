# Release checklist

Follow this for every release. Versions follow [Semantic Versioning](https://semver.org/)
([ADR 0008](adr/0008-delivery-workflow.md)).

## 1. Prepare (in a pull request)
- [ ] Every pull request for the milestone is merged, and CI on `main` is green, including the nightly
      latest-dependency job.
- [ ] `__version__` in `src/peftkit/__init__.py` is bumped.
- [ ] In `CHANGELOG.md`, **Unreleased** is renamed to the new version and dated. Breaking changes are listed first
      and marked **Breaking**, with migration notes.
- [ ] The README and examples match the new behaviour, and every command shown in the README has been run once.
- [ ] Any new decisions have ADRs, and the [roadmap](roadmap.md) status is updated.

## 2. Verify
- [ ] Clean install in a fresh virtual environment: `pip install .`, then `peftkit --version`.
- [ ] A short real training run on a small public dataset, then `predict` on a few images.
- [ ] `pytest`, `ruff check .` and `ruff format --check .` pass locally.

## 3. Publish
- [ ] Merge the release pull request.
- [ ] Tag the merge commit: `git tag -a vX.Y.Z -m "vX.Y.Z"`, then `git push origin vX.Y.Z`.
- [ ] Create the GitHub Release from the tag, using the changelog section as the notes. Mark 0.x releases as
      pre-releases.
- [ ] From M6: the release workflow publishes to PyPI. Approve the `pypi` environment when prompted.

## 4. After release
- [ ] `pip install peftkit==X.Y.Z` works in a fresh environment.
- [ ] Close the GitHub milestone, and move any unfinished issues to the next one.
- [ ] Add an empty **Unreleased** section to `CHANGELOG.md`.
