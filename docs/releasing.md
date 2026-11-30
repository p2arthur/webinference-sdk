# Releasing WebInference SDK

## Set up trusted publishing once

Open the [npm package settings](https://www.npmjs.com/package/@p2arthur/webinference-sdk/access) as a package maintainer. In **Trusted Publishers**, add a **GitHub Actions** publisher with these values.

| Field | Value |
| --- | --- |
| Organization or user | `p2arthur` |
| Repository | `webinference-sdk` |
| Workflow filename | `publish.yml` |
| Environment | Leave blank |
| Allowed actions | Allow `npm publish` |

GitHub-hosted runners authenticate with OpenID Connect and npm attaches provenance to the public package. See [npm Trusted Publishing](https://docs.npmjs.com/trusted-publishers/) for the account setup.

## Cut a release

1. Update the version in `package.json` and `package-lock.json` with `npm version <version> --no-git-tag-version`. Update the changelog and merge the release changes into `main`.
2. Tag the tested commit with the exact package version prefixed by `v` and push the tag. Publish a [GitHub Release](https://github.com/p2arthur/webinference-sdk/releases) for that tag. For a version such as `0.2.0-rc.1`, mark the release as a prerelease.
3. Check the [Publish to npm workflow](https://github.com/p2arthur/webinference-sdk/actions/workflows/publish.yml). It builds and tests the tagged code and publishes its tarball under `latest` for stable releases or `next` for prereleases.
4. Check that the published version and npm distribution tag are visible with `npm view @p2arthur/webinference-sdk dist-tags`.

To publish an existing GitHub Release after an interrupted run or the initial setup, first check whether its version is already on npm. If it is still missing, run the workflow from `main` with that release tag.

```sh
gh workflow run publish.yml --ref main -f tag=v0.1.1
```
