# Changelog

## 0.2.0

- Export a cached LiteRT checkpoint with `getCachedModelFile()`. The SDK incrementally checks the pinned SHA-256 and returns a file-backed snapshot suitable for a browser download.
- Open local or cached model descriptors with `allowWeightDownload: false`. Missing-weight reports identify the affected files. Remember and reconnect selected file handles when supported.
- Stop a streamed LiteRT chat and reuse the loaded engine. Recovery metadata reports worker and conversation state and whether output was emitted.
- Share a loaded chat session between independent conversation handles. Inspect token budgets where the adapter provides them.
- Script load progress, streaming, cancellation and GPU loss using the new `@p2arthur/webinference-sdk/testing` entry point.

Verified in Chrome with Gemma 4 E2B. The exported 2.01 GB checkpoint matched its pinned digest, and the next prompt after Stop ran on the same worker. Runtime JavaScript and WASM can still require a network connection.

## 0.1.1

- Added chat output limits, optional finish events, and conversation reset with instructions and history.
- Added model cache policies, cache outcomes, and structured load errors.
- Added `preflightModel()` for cache coverage and device requirements before loading weights.

- Added `scanLocalModels()` for user-selected folders and files. The SDK discovers compatible ONNX and LiteRT-LM exports and reports missing or incompatible assets.
- Updated `openModel()` to read a selected export from disk. Local model weights bypass Hub downloads and browser weight caches. Runtime files may still download on first use.
- Added TypeScript declarations for local descriptors, sessions, and `read` progress events.
- Added `npm run benchmark` for contributors to measure package size, model startup, inference speed, and basic output checks for SmolLM2, Laya, and SD-Turbo. The Playwright harness runs from a source checkout.
- Added five runnable browser examples covering chat, images, routing, repository inspection, and local model loading.
- Fixed catalog and inspection results so every Hub candidate retains its repository and pinned revision.

## 0.1.0

- Initial release with browser workers for chat, image generation, and text classification, plus a pinned model catalog and Hugging Face inspection.
