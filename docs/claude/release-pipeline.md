# Release pipeline (GitLab CI)

How a wrapper tag becomes a GitHub release and the plugin's `RemoteUrls.json` bump. Jobs in
`.gitlab-ci.yml`; the GitHub release comes from the shared echotools template
`ci/asset-release.gitlab-ci.yml` and its release tool (echotools `README.md` > Asset release template).
Plan: `docs/plans/archive/2026-12-27-release-pipeline.md`.

**Only the release owner starts the manual jobs. Claude never starts a release pipeline or a release job**
(`github-release`, `plugin-bump`, echokraut `wrapper-bump`); it only reads pipelines and their logs.

## Jobs (tag pipelines, tag = four numbers `X.Y.Z.W`)

| Job | Stage | Start | What |
|---|---|---|---|
| `privacy-gate`, `mirror-to-github` | privacy, mirror | automatic | tag mirrored to GitHub (shared templates of `private/claude`) |
| `release-build` | release | automatic, `needs: []` | wrapper suite; `tools/release/check_release.py --tag`; fails when `wrapper/` differs from the tag after the tests (`git status --porcelain --untracked-files=all`, since `build-release-zip.py` packs untracked files too); builds the zip twice and fails unless both SHA-256 match; artifact `wrapper/EchokrauTTS.zip` (30 days), SHA-256 in the log |
| `github-release` | release | manual, release owner | extends `.asset-github-release`: needs `release-build` + `mirror-to-github`, creates or finishes "EchokrauTTS - v.<tag>" with `EchokrauTTS.zip` and the `## <tag>` section of `docs/RELEASE_NOTES.md`, publishes it as Latest. Never makes an older tag Latest, never replaces a published asset, a rerun finishes a half-done draft |
| `plugin-bump` | release | manual, after `github-release` | bridge job: triggers a pipeline on echotools/echokraut `main` with `WRAPPER_TAG=<tag>`, `strategy: depend`, `inherit: variables: false` |

`check_release.py`: tag has four numbers; `engines.json` `version` 1 and no `minVersion` newer than the tag;
`docs/RELEASE_NOTES.md` has a non-blank `## <tag>` section and an empty `## Unreleased`. The ids of
`engines.json` against `KNOWN_BACKENDS` are a unit test of the suite (`test_engine.py`).

- `ECHOTOOLS_REF` and the include `ref:` are the same full echotools SHA (the template checks it). Moving to a
  newer template or tool: change both in one commit, after that echotools commit is on GitLab.
- `github-release` sets no `needs:` of its own (that would replace the inherited list).
- `plugin-bump` without `inherit: variables: false` would pass this repo's `ECHOTOOLS_REF` into echokraut and
  break echokraut's own `echotools-ref-check`.
- `allow_failure: true` on the manual jobs keeps the tag pipeline from waiting on them. Side effect: a failed
  `github-release` still lets `plugin-bump` start, so echokraut's `wrapper-bump` checks the release itself.

## Contract of echokraut's `wrapper-bump` job

Built in echokraut (`.gitlab-ci.yml` there); runs only when `WRAPPER_TAG` is set. Before changing anything:
tag has four numbers, the starting user is `RELEASE_ALLOWED_USER`, the GitHub release of the tag is published
(not a draft) with `EchokrauTTS.zip`, the download URL answers 200, `engines.json` at the tag answers 200, the
tag is newer than the current `echokrauTtsVersion`. Then it sets `echokrauTtsVersion` and `echokrauTtsUrl` in
`Echokraut/Resources/RemoteUrls.json`, commits to `main` with `CI_JOB_TOKEN` and starts a new echokraut `main`
pipeline without `WRAPPER_TAG` through the trigger API (a push by the job token creates no pipeline, so the
GitHub mirror, which the clients read, would not get it). Fallback when the trigger is refused: the developer
runs the echokraut `main` pipeline in the web UI. `strategy: depend` turns `plugin-bump` red when that
pipeline fails, but not when `wrapper-bump` is missing from it: the last step below reads the file.

## One-time setup (done 2026-12-27)

- echotools job token allowlist contains the group `echotools` (the release job clones the tool).
- echokraut: "Allow Git push requests to the repository" for the job token.
- Protected tags `*` in echokrautts (protected variables `GITHUB_PAT`, `RELEASE_ALLOWED_USER` reach tag pipelines).
- `.github/about.json` names the GitHub repository.

## Release order (the developer runs it)

1. Notes: move the `Unreleased` entries under `## <tag>`; `engines.json` `minVersion` of a new engine = this
   tag (CLAUDE.md > engines.json). Check the release test plan (echokraut
   `docs/pre-release-ingame-checklist.md`) for this tag.
2. Commit on `main` published to GitLab; its `main` pipeline green (mirror done). A tag whose commit is not
   on GitLab `main` fails `mirror-to-github`, and the mirror never moves a tag: then a new tag number is needed.
3. echokraut's `wrapper-bump` job is on echokraut `main`.
4. Tag `<tag>` on that commit and publish the tag; `release-build` turns green.
5. Start `github-release`. From now on every plugin user is offered the version (`releases/latest`), and
   GitHub starts the Docker build (`docker-release.yml`, `latest` and the per-engine images).
6. Start `plugin-bump`.
7. Read `RemoteUrls.json` on echokraut `main` on GitLab and on GitHub: `echokrauTtsVersion` = the tag.

## Pitfalls

- A tag pipeline reads `.gitlab-ci.yml` at the tag commit: a tag made before a job existed never gets it.
  That is why 0.0.4.0 (tagged before this pipeline) was released as 0.0.4.1 (same wrapper code).
- The zip packs `wrapper/tests/` too; `tools/` stays outside, so `test_check_release.py` skips in an
  installed wrapper.
- `glab ci lint` does not evaluate rules; the tag regex is copied literally from the echotools template.
