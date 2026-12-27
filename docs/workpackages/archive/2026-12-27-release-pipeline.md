# GitLab release pipeline: release-build on tags, manual GitHub release and plugin bump

Implementation plan: [2026-12-27-release-pipeline](../plans/2026-12-27-release-pipeline.md)

## Goal

Release the wrapper from GitLab instead of by hand: every wrapper tag builds, tests and checks the
release zip on its own, and the developer starts the GitHub release and the plugin's `RemoteUrls.json`
bump as manual jobs. Claude never starts a release pipeline or a release job.

## Starting point

- Releases were made by hand: `build-release-zip.py`, `gh release create`, a hand edit of
  `RemoteUrls.json` in echokraut. `.gitlab-ci.yml` has `test` (branches only), `privacy-gate`,
  `mirror-to-github` and `github-about` from the shared templates of `private/claude`.
- Tag `0.0.4.0` (d4b22ab) exists on GitLab and GitHub without a release. A tag pipeline reads
  `.gitlab-ci.yml` at the tag commit, so that tag never gets the new jobs; the first pipeline release is a
  new tag `0.0.4.1` on the merged `main` (wrapper runtime code unchanged; the zip differs from the tested
  0.0.4.0 zip only by the new test file `wrapper/tests/test_check_release.py`, which the wrapper never loads).
- Depends on the echotools plan `2026-12-27-asset-release` (ReleaseTool `--asset-name`,
  `--changelog-section`, template `ci/asset-release.gitlab-ci.yml`): merged and on the GitLab remote
  first; its commit SHA becomes `ECHOTOOLS_REF` here.
- The echokraut side is a separate small change in that repo (job `wrapper-bump`, contract below).

## Scope

- `release-build` (stage `release`, rule four-number tag, `needs: []`, `python:3.12-slim` plus git from
  apt): wrapper suite (`cd wrapper && python -m pytest -q`, which includes the new check tests), then
  `tools/release/check_release.py --tag "$CI_COMMIT_TAG"`, then fail when
  `git status --porcelain --untracked-files=all -- wrapper` is not empty (a file the tests created or
  changed would be packed); the tag rule regex is literally the one of the echotools template,
  then build the zip twice (`build-release-zip.py`, second build with `-o /tmp/second.zip`) and fail unless
  both SHA-256 are equal; artifact `wrapper/EchokrauTTS.zip` (30 days), SHA-256 printed.
- `tools/release/check_release.py` (standard library only): tag is four numbers; `engines.json` has
  `version` 1 and every `minVersion` <= tag (numeric compare); `docs/RELEASE_NOTES.md` has a non-blank
  `## <tag>` section and an empty `## Unreleased` section. One line per check, exit 1 on the first failure
  with the reason. (`engines.json` ids == `KNOWN_BACKENDS` is already a unit test of the suite.)
- `github-release`: extends `.asset-github-release` from echotools (include with `ref:` = full SHA,
  `ECHOTOOLS_REF` the same) and sets no `needs:` of its own; `RELEASE_TITLE=EchokrauTTS`,
  `RELEASE_ASSET=wrapper/EchokrauTTS.zip`, `RELEASE_ASSET_NAME=EchokrauTTS.zip`,
  `RELEASE_CHANGELOG_ARGS=--changelog-section docs/RELEASE_NOTES.md`.
- `plugin-bump`: manual bridge job, rule four-number tag + `when: manual`, `allow_failure: true`,
  `needs: [github-release]`, `trigger: project: echotools/echokraut, branch: main, strategy: depend`,
  `variables: WRAPPER_TAG: $CI_COMMIT_TAG`, `inherit: variables: false` (otherwise the global
  `ECHOTOOLS_REF` of this repo would override echokraut's own and break its `echotools-ref-check`).
  With `strategy: depend` it is red when the downstream pipeline fails; it stays green when
  `wrapper-bump` is missing from that pipeline, so the release order ends with reading `RemoteUrls.json`
  on echokraut `main`. A failed `github-release` (allowed to fail) still lets it start, so the echokraut
  job itself refuses a bump without a published release (contract below).
- Contract for the echokraut `wrapper-bump` job (built in echokraut, documented here): runs only when
  `WRAPPER_TAG` is set (pipeline source `pipeline`); echokraut's own jobs that must not run then
  (`sonarqube`, its release jobs) get a first rule `$WRAPPER_TAG` -> `when: never`, while template jobs and
  the `gitleaks` -> `privacy-gate` -> `mirror-to-github` chain stay as they are (they only mirror the commit
  that is already mirrored). Before changing anything it checks: tag is four numbers, the starting user is
  `RELEASE_ALLOWED_USER`, the GitHub release of the tag is published (not a draft) and has
  `EchokrauTTS.zip`, the download URL answers 200, `engines.json` at the tag answers 200, the tag is newer
  than the current `echokrauTtsVersion`; then it sets `echokrauTtsVersion` and `echokrauTtsUrl`, commits
  to `main` with `CI_JOB_TOKEN` (echokraut setting "Allow Git push requests to the repository"), and
  starts a new echokraut `main` pipeline without `WRAPPER_TAG` through the trigger API (a push authorised
  by the job token creates no pipeline, so the GitHub mirror would not get it). That the trigger API
  accepts the job token for its own project is not documented: the echokraut change proves it in its
  first run; fallback documented here: the developer runs the echokraut `main` pipeline in the web UI.
- Existing jobs: `test` stays on branches; nothing else changes.
- `docs/RELEASE_NOTES.md`: heading `## 0.0.4.0` becomes `## 0.0.4.1`; the header text describes the pipeline.
- `build-release-zip.py`: docstring and final print name the pipeline instead of the hand release.
- `docs/claude/release-pipeline.md`: jobs, variables, one-time setup, the release order below, pitfalls
  (a tag whose commit is not on GitLab `main` fails `mirror-to-github` and needs a new tag number; a
  published GitHub release is offered to every plugin user at once through `releases/latest` and starts
  the Docker build; the release test plan in echokraut is checked before the tag).
- `CLAUDE.md`: the "Release-Asset bauen" and CI sections describe the pipeline.
- Release order (documented, run by the developer): commit on `main` published to GitLab, `main`
  pipeline green (mirror done) -> echokraut `wrapper-bump` job present on echokraut `main` -> tag ->
  `release-build` green -> start `github-release` -> Docker build on GitHub -> start `plugin-bump` -> read
  `RemoteUrls.json` on echokraut `main` (GitLab and GitHub) for the new version.

## Out of scope

- The echotools tool and template (own plan) and the echokraut `wrapper-bump` job (own small change,
  contract above).
- Extending the release lock hook in `private/claude` to the job names `plugin-bump` and `wrapper-bump`
  (proposed to the developer separately).
- GitLab settings: echotools job token allowlist entry for echokrautts, echokraut job token write access
  to its repository, `RELEASE_ALLOWED_USER` and `GITHUB_PAT` visible to tag pipelines: the developer sets them.
- Docker builds (still `docker-release.yml` on GitHub, started by the published release).
- Plugin code (`EngineStorageMinWrapperVersion`) and the installer.

## Acceptance criteria

- [x] `check_release.py` fails with a named reason for: tag `0.0.4` and `v0.0.4.1`, a `minVersion` above
  the tag, `engines.json` version 2, a missing `## <tag>` section, a blank section, only `## 0.0.4.10` for
  tag `0.0.4.1`, a non-empty `Unreleased`; and passes for a valid fixture (tests in `wrapper/tests/`).
- [x] `.gitlab-ci.yml` passes `glab ci lint`; by reading, `release-build` and `github-release` run only on
  four-number tags (regex identical to the template's), `plugin-bump` only after `github-release`, with
  `strategy: depend` and `inherit: variables: false`, `test` unchanged.
- [x] The include `ref:` and `ECHOTOOLS_REF` are the same full SHA of the merged echotools commit.
- [x] `docs/RELEASE_NOTES.md` has `## 0.0.4.1` with the 0.0.4.0 notes and an empty `Unreleased`.
- [x] `docs/claude/release-pipeline.md`, `CLAUDE.md` and `build-release-zip.py` describe the pipeline,
  the release order, the one-time setup, the echokraut contract and that Claude never starts release jobs.
- [x] `VERIFY_LEVEL=quick node .claude/verify.js` green on the final tree, including the new tests.

## Post-merge checks

- The `main` pipeline is green after the developer publishes the commit; the developer tags `0.0.4.1`;
  its tag pipeline runs `release-build` green, `github-release` shows as manual and `plugin-bump` as
  skipped until `github-release` has run (Claude only reads the pipeline, never starts a job).
- The zip SHA-256 printed by `release-build` equals a local `build-release-zip.py` build of the same tree.

## Open questions

None.
