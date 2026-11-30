# Contributing to WebInference SDK

Start with an existing [issue](https://github.com/p2arthur/webinference-sdk/issues) or open one for a bug or a proposed change. Documentation fixes and small corrections can go straight to a pull request.

## Run the SDK locally

Use Node.js 24 and npm. From a fork or local clone, run:

```sh
npm ci
npm test
npm run examples:build
npm run examples
```

Open the URL printed by Vite in a browser with WebGPU enabled. See the [examples](examples/) for workload-specific instructions.

For browser or model issues, include your browser, OS, model URL or file format, adapter, and the steps to reproduce. Use a sample prompt and public or synthetic data so maintainers can reproduce the problem.

## Open a pull request

Open the PR against `main` and describe the user-visible change and how you verified it. Link the issue when there is one. If a change affects a public API, update the TypeScript declarations and relevant examples or documentation. For device-specific changes, include the browser and model you tested. GitHub Actions runs the SDK tests and build on pull requests.

Maintainers can follow the [release instructions](docs/releasing.md) to publish to npm.
