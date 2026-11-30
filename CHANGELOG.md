# Changelog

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
