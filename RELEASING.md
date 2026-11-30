# Release Process

This document describes how to release a new version of `doc_parse_convert` to PyPI.

## Automated Publishing Setup

Publishing a GitHub release triggers `.github/workflows/publish-to-pypi.yml`, which builds the
package with a hash-locked toolchain and uploads it using
[PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/) (OpenID Connect).
No PyPI API token is stored in the repository, and each upload carries PEP 740 attestations.

### One-Time Setup

1. **PyPI trusted publisher** at https://pypi.org/manage/project/doc_parse_convert/settings/publishing/
   - Owner: `Guthman`, Repository: `doc-parse-convert`
   - Workflow: `publish-to-pypi.yml`, Environment: `pypi`

2. **TestPyPI trusted publisher** (pending publisher, since the project is not on TestPyPI yet)
   at https://test.pypi.org/manage/account/publishing/
   - Project name: `doc_parse_convert`, Owner: `Guthman`, Repository: `doc-parse-convert`
   - Workflow: `publish-to-test-pypi.yml`, Environment: `testpypi`

3. **GitHub environments** `pypi` (deployable from `v*` tags and `master`) and `testpypi`
   (deployable from `master` and `develop`), under Settings → Environments.

## Release Workflow

`master` is protected: changes, including version bumps, go through a pull request.

### 1. Prepare the Release

```bash
git checkout master
git pull origin master
git checkout -b release/v0.8.0

# Run tests to ensure everything works
pytest
```

Bump `__version__` in `doc_parse_convert/__init__.py` (the package version is read from it).

### 2. Update Changelog

Move the `[Unreleased]` entries in `CHANGELOG.md` under a new version heading:
```markdown
## [0.8.0] - 2026-XX-XX
```

### 3. Merge the Version Bump

```bash
git add doc_parse_convert/__init__.py CHANGELOG.md
git commit -m "chore: release 0.8.0"
git push -u origin release/v0.8.0
gh pr create --fill
# Merge once the required checks pass
```

### 4. Create the GitHub Release

Creating the release also creates the tag:

```bash
git checkout master && git pull
gh release create v0.8.0 --target master \
  --title "Release 0.8.0" \
  --notes "See CHANGELOG.md"
```

Or via the web interface: Releases → Draft a new release → new tag `v0.8.0` on `master` → Publish.

### 5. Automatic Publishing

Once the release is published, the "Publish to PyPI" workflow builds the distributions and
uploads them. Check progress in the Actions tab.

### 6. Verify Publication

```bash
# Wait a few minutes, then verify
pip install --upgrade doc_parse_convert

# Check version
python -c "import doc_parse_convert; print(doc_parse_convert.__version__)"
```

## Testing Releases (TestPyPI)

Before publishing to PyPI, dry-run the release on TestPyPI:

```bash
# Run the TestPyPI workflow from master (or push to a develop branch)
gh workflow run publish-to-test-pypi.yml --ref master
```

A version can only be uploaded once; re-running an unchanged version is skipped, not an error.

Install from TestPyPI:
```bash
pip install --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple/ \
  doc_parse_convert
```

Note: `--extra-index-url` is needed because dependencies come from PyPI.

## Release Toolchain

The build tools are locked with hashes in `requirements/release.txt` and installed with
`--require-hashes`; the build runs with `--no-isolation`, so every package that touches the
release artifacts is pinned. Dependabot keeps the lock up to date. To regenerate it manually
(Python 3.12):

```bash
pip install pip-tools
pip-compile --generate-hashes --allow-unsafe --strip-extras --no-emit-index-url requirements/release.in
```

The "Build package" CI job runs the same build on every pull request.

## Versioning Guidelines

Follow Semantic Versioning (semver):
- **MAJOR** (X.0.0): Breaking changes
- **MINOR** (0.X.0): New features, backward compatible
- **PATCH** (0.0.X): Bug fixes, backward compatible

Examples:
- `0.5.4` → `0.5.5`: Bug fix
- `0.5.5` → `0.6.0`: New feature
- `0.6.0` → `1.0.0`: Breaking change

## Troubleshooting

**Publish fails with "invalid-publisher" / 403**
- The trusted publisher on PyPI must match exactly: owner, repository, workflow file name and
  environment name (`pypi`)
- Renaming the workflow file or environment requires updating the PyPI publisher

**Deployment to `pypi` is rejected**
- The environment only allows `v*` tags and `master`; publish from a release tag

**Package already exists**
- You cannot re-upload the same version
- Increment version number and try again

**Import error after installation**
- The "Build package" CI job smoke-tests the wheel; check its log
- Test in a clean virtual environment: `python -m build && pip install dist/*.whl`

## Pre-Release Checklist

- [ ] All tests pass (`pytest`; optionally `pytest -m integration`)
- [ ] `__version__` bumped in `doc_parse_convert/__init__.py`
- [ ] CHANGELOG.md updated
- [ ] Version bump merged to `master` via pull request
- [ ] GitHub release created (tag `vX.Y.Z` on `master`)
- [ ] "Publish to PyPI" workflow completed successfully
- [ ] Package installable: `pip install doc_parse_convert`
- [ ] Version correct: Check on https://pypi.org/project/doc_parse_convert/

## Rollback

If you need to remove a bad release:
1. PyPI doesn't allow deletion of releases (prevents dependency breakage)
2. Instead, publish a new patch version with fixes
3. Mark the bad version as "yanked" on PyPI (prevents new installs but allows existing)
