# WebInference SDK

[![npm version](https://img.shields.io/npm/v/%40p2arthur%2Fwebinference-sdk?label=npm)](https://www.npmjs.com/package/@p2arthur/webinference-sdk)
[![GitHub CI](https://github.com/p2arthur/webinference-sdk/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/p2arthur/webinference-sdk/actions/workflows/ci.yml)
[![DevLoot demo coming soon](https://img.shields.io/badge/DevLoot_demo-coming_soon-64748b)](https://devloot.xyz/demos/web-inference)

[Quickstart](#quickstart) · [Examples](examples/) · [Benchmark](#browser-benchmark) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

Run browser-ready models for chat, image generation, and text classification. The SDK selects a runtime for the model, checks device requirements, loads weights from disk or the Hub, and runs inference in a browser worker.

For document-grounded agents, the [Browser Agent ADK](https://github.com/p2arthur/browser-agent-adk) adds IndexedDB memory, page citations, and typed tools on top of this SDK. Its [PDF reader example](https://github.com/p2arthur/browser-agent-adk/tree/v0.1.0/examples/reader) shows how a local model can navigate to the page behind an answer.

## Quickstart

The first chat uses SmolLM2 135M Q4, which downloads about 184 MB. Use a browser with WebGPU enabled and serve the app on HTTPS or localhost. The SDK is an ES module with TypeScript declarations.

In a new app directory, install WebInference SDK and Vite.

```sh
npm init -y
npm install @p2arthur/webinference-sdk
npm install -D vite
```

Save this as `index.html`.

```html
<!doctype html>
<html lang="en">
  <meta charset="utf-8">
  <title>WebInference SDK quickstart</title>
  <button type="button">Run local chat</button>
  <pre aria-live="polite"></pre>
  <script type="module">
    import { openModel } from '@p2arthur/webinference-sdk'

    const button = document.querySelector('button')
    const output = document.querySelector('pre')
    button.onclick = async () => {
      button.disabled = true
      let model
      try {
        model = await openModel('https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct', {
          task: 'chat',
          onProgress: ({ stage, loadedBytes, totalBytes }) => {
            output.textContent = stage === 'download'
              ? `Downloading ${Math.round(100 * loadedBytes / totalBytes)}%`
              : stage
          },
        })
        output.textContent = ''
        await model.chat('Write one sentence greeting a new developer.', {
          onToken: (text) => { output.textContent += text },
        })
      } catch (error) {
        output.textContent = error.message
      } finally {
        model?.dispose()
        button.disabled = false
      }
    }
  </script>
</html>
```

Run `npx vite`, open the localhost URL, and click **Run local chat**.

## Runnable examples

The [examples directory](examples/) has browser apps for streaming chat with Gemma 4 or SmolLM2, SD-Turbo image generation, Laya decision routing, Hugging Face inspection, and loading models from disk. Run `npm ci` and `npm run examples` from this checkout.

## Inspect or select a model

```js
import { inspectModel, listModels, openModel } from '@p2arthur/webinference-sdk'

const report = await inspectModel('https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct')
console.log(report.status, report.issues, report.alternatives)

const [candidate] = await listModels({ task: 'chat', search: 'SmolLM2-135M', maxDownloadBytes: 500e6 })
const model = await openModel(candidate)
try {
  console.log(await model.chat('Say hello.'))
} finally {
  model.dispose()
}
```

`listModels({ task, search, maxDownloadBytes })` returns matching entries in the 100-repository catalog. `bytes` is the size of the chosen model files. `getDeviceInfo()` reports WebGPU features, available browser storage, and browser-reported RAM when present. Actual fit is established by loading the export.

`inspectModel(url, { signal, findRelated })` reads repository metadata and small configuration files. It returns a status, pinned compatible descriptors, explanations, and any related public exports it finds. Supported URLs include repository, revision, and file links. The exported `HUGGING_FACE_BROWSE_URL` opens a filtered Hugging Face search for more ONNX chat exports.

`openModel(urlOrDescriptor, { task, signal, onProgress })` loads an exact descriptor or selects the first compatible export at the URL. To pick a quantization or a related repository, pass its descriptor from the inspection report. Public repositories can be inspected and loaded without a Hugging Face account.

## Find models already on disk

Pass a user-selected directory to `scanLocalModels()` to search for compatible exports in that directory and its subfolders. Give the user a directory picker or pass an iterable of selected `File` objects. Use the returned descriptors in the same model picker as the Hub catalog.

```html
<label>Pick a models folder <input type="file" webkitdirectory></label>
<script type="module">
  import { scanLocalModels, openModel } from '@p2arthur/webinference-sdk'

  document.querySelector('input').onchange = async ({ target }) => {
    const { models, issues } = await scanLocalModels(target.files, { task: 'chat' })
    console.log(issues)
    const [candidate] = models
    if (!candidate) return

    const session = await openModel(candidate)
    try {
      console.log(await session.chat('Hello from the model on disk.'))
    } finally {
      session.dispose()
    }
  }
</script>
```

An app can also call `showDirectoryPicker({ mode: 'read' })` from a button and pass the resulting `FileSystemDirectoryHandle` to `scanLocalModels`. To reuse the folder on a later visit, the app can store the handle in IndexedDB, check or request read permission, and scan it again. A local descriptor carries access for the current page through the SDK instance that created it. Save the directory handle for later use.

Keep each ONNX export’s graph, configuration, tokenizer, and any external weight files in their original folders. A WebGPU-ready LiteRT-LM export can be selected as a single `.litertlm` file through a regular file input. Janus and Laya use their supported Hub export layouts. For the supported SD-Turbo export, include the CLIP `tokenizer.json` and `tokenizer_config.json` from `Xenova/clip-vit-base-patch32` in `tokenizer/` next to `text_encoder/`, `unet/`, and `vae_decoder/`. GGUF, SafeTensors, and Ollama blobs require another runtime or a compatible export.

Local weights are read from the selected files without a model download or a second weight copy in browser storage. The WebAssembly runtime may still need to download its own files on first use. Adapters that report local bytes read use `stage: 'read'`. The scan checks layout and model configuration. Loading still verifies whether the model can actually run on the device.

## Run a task

- **Chat** — `model.chat(prompt, { onToken, signal })` returns the complete reply. `onToken` receives text chunks as they become available. A session keeps conversation history. Call `model.reset()` to clear it.
- **Images** — `model.generateImage(prompt, { seed, signal, onProgress })` returns a PNG `blob`, width, and height. SD-Turbo accepts an optional unsigned 32-bit seed and returns the seed used. Janus chooses its own seed.
- **Classification** — `model.classify(texts, choices, { question, signal, onProgress })` accepts three to five English choices as label strings or `{ label, description }` objects. It returns the predicted label, choice index, scores, and truncation flag for each text. Results follow input order. Progress reports how many texts have been processed.

```js
const model = await openModel('https://huggingface.co/onnx-community/laya-ONNX', { task: 'classification' })
try {
  const predictions = await model.classify(
    ['I was charged twice.', 'I forgot my password and cannot sign in to my account.'],
    [
      { label: 'Billing', description: 'Payments, invoices, refunds, or duplicate charges.' },
      { label: 'Account access', description: 'Sign-in, password resets, or locked accounts.' },
      { label: 'Technical issue', description: 'An existing product feature crashes or loses data.' },
    ],
    { question: 'Which support team should handle this message?' },
  )
  console.log(predictions)
} finally {
  model.dispose()
}
```

Each loaded model handles one operation at a time. Call `dispose()` to release its worker and GPU resources. Aborting an in-flight load or operation closes the session. A signal already aborted before an operation rejects that call.

## Control startup and chat

```js
import { listModels, openModel, preflightModel } from '@p2arthur/webinference-sdk'

const [descriptor] = await listModels({ task: 'chat', search: 'SmolLM2-135M-Instruct' })
const plan = await preflightModel(descriptor)
console.log(plan.downloadBytes, plan.blockers)
if (!plan.blockers.length) {
  const model = await openModel(descriptor, { cache: 'prefer', maxOutputTokens: 128 })
  try {
    console.log(model.cache, model.chatSettings)
    await model.reset({ instructions: 'Give short explanations with one example.' })
    const reply = await model.chat('How does browser inference work?', {
      onToken: (text) => { /* Append text to the UI */ },
      onFinish: ({ finishReason, effectiveMaxOutputTokens }) => {
        console.log(finishReason, effectiveMaxOutputTokens)
      },
    })
    console.log(reply)
  } finally {
    model.dispose()
  }
}
```

`preflightModel()` accepts a catalog, Hub inspection, or local descriptor. It reports known device requirements and blockers, cache state for each declared file, and remaining bytes in the model manifest. `downloadBytes` is `null` if a cache entry cannot be checked without reading its body. `knownDownloadBytes` counts the files confirmed to need downloading. Runtime assets and optional files requested by a runtime can add network traffic. Preflight does not allocate GPU buffers. A passing preflight still needs a model load.

`openModel()` accepts three model cache policies.

| Policy | Behavior |
| --- | --- |
| `prefer` (default) | Reuse compatible cached assets and try to persist fresh downloads. When storage fails, continue with the validated data if the browser can materialize it. |
| `require` | Open only after the adapter has cached or reused the remote model assets. A cache failure rejects the load. |
| `memory-only` | Skip persistent model cache reads and writes for this load. Runtime files have a separate download path. The browser can use transient storage while materializing large blobs. |

`model.cache` reports cache hits, writes, bypassed assets, and a warning when storage fails under `prefer`. User-selected checkpoints are read directly and report `status: 'local'` under all policies. A successful model-cache write does not guarantee the browser will keep the file indefinitely.

`maxOutputTokens` is a positive integer for chat models. Omit it to retain the default budget. `model.chatSettings` reports the requested ceiling and the ceiling allowed by the loaded model. ONNX may use a smaller per-turn budget when the current prompt or history occupies its context window. `onFinish` fires once after the last visible chunk on a successful turn and reports that turn's effective ceiling. A confirmed end token is `stop`, a confirmed budget or context stop is `length`, and missing or ambiguous information is `unknown`. The current LiteRT-LM browser stream can report `unknown` even when the reply reaches its cap. Canceling or failing a turn rejects the promise. A follow-up asking the model to continue is a new turn.

`model.reset({ instructions, history })` starts a new conversation using the same loaded weights. History is optional and consists of complete user/assistant pairs. Instruction support depends on the selected chat template. One operation may run at a time. On both ONNX and LiteRT-LM, aborting active generation still closes the worker and loses its conversation.

## Errors and hosting

`ModelError` has a stable `code`, a readable message, and the operation and repository when available. Useful cases include `ACCESS_REQUIRED` for gated models, `UNSUPPORTED_MODEL` for an unmatched export, `DEVICE_UNSUPPORTED` for missing browser features, `LOAD_FAILED` for download or initialization failures, and `ABORTED` for cancellation.

Load errors also expose `details` where the worker can identify a failure. It includes the stage, asset path when known, a retry hint, and the HTTP status when available. Check `details.kind` for quota, interrupted transfer, or integrity failures. Opaque runtime initialization failures can remain generic. The worker sends the available underlying error name and message as the cause.

The SDK loads the relevant runtime worker on demand. If your app sets a Content Security Policy, allow blob workers and the downloads from Hugging Face and the runtime CDN. Model downloads and runtime assets are fetched on first use. Prompts and classification input are processed in the browser.

The adapter set covers LiteRT-LM browser exports, compatible Transformers.js causal ONNX models, Janus and SD-Turbo image exports, and the English Laya choice layout. The SDK’s model inspection, catalog, and device probe are available independently of loading an inference session.

## Build and maintain the package

Run `npm ci`, `npm test`, and `npm pack` from the SDK checkout. To try a local build, install the resulting `p2arthur-webinference-sdk-*.tgz` in your app. Run `npm run refresh:catalog` to regenerate the pinned catalog using the same model checks as the public importer.

Bundled dependency licenses are included in `third-party-licenses/`.

## Browser benchmark

Run `npm run benchmark` with Google Chrome installed. Playwright loads the built SDK and runs pinned SmolLM2 Q4, Laya FP16, and SD-Turbo exports. The first run provisions about 3.5 GB of fixtures in `node_modules/.cache/webinference-bench`. Model fixtures and runtime assets may need network access. Local model trials block Hugging Face in Chrome.

For a quick check, run `npm run benchmark -- --tasks chat --loads 1 --hub-loads 0`. Use `--fixtures /path/to/cache` to reuse fixtures across checkouts, `--headed` to use a visible browser, or `--output /path/to/results.json` to save a separate run. Use the same machine, Chrome version, fixture revisions, and launch settings for comparisons.

The JSON includes package and gzip chunk sizes, local folder scan and model-open times, and cold and cached Hub opens for SmolLM2. Startup timing starts at `openModel` and ends when the session is ready. It measures a fresh browser context for a cold run and a second tab in the same context for a cached run. Cold Hub startup includes the observed network time.

Chat timing starts after the session reset, and first visible text is the first non-whitespace stream update. Output throughput retokenizes the visible text with the pinned tokenizer and uses the time from the first visible update until completion. Laya accuracy uses 24 synthetic tickets, and throughput uses three 1,024-message batches repeated from those cases. SD-Turbo records one initial render and four more seeded renders and checks the PNG signature and dimensions. These checks measure speed and basic behavior on this workload. Model quality and peak RAM or GPU memory need separate measurements.

### Reuse downloaded weights

Pass `allowWeightDownload: false` to `openModel(descriptor, options)` to run from a selected file or a cache snapshot. On failure, `WEIGHTS_UNAVAILABLE` includes `missingFiles` with paths, expected sizes, available bytes and cache states. A model descriptor is required in this mode. Runtime JavaScript and WASM may still need a connection.

For a catalog LiteRT checkpoint, `await getCachedModelFile(descriptor, { signal })` returns its file-backed OPFS snapshot after incrementally verifying the pinned SHA-256. Use the manifest filename when saving it. A download link can use `URL.createObjectURL(file)`. For a save picker, obtain the destination in the click handler, then pipe `file.stream()` into its writable stream. Both paths avoid buffering a second copy of the weights.

Use `rememberModelFile(handle, key)` to persist a user-selected file handle in IndexedDB. On a later visit, `reconnectModelFile(key)` returns `ready` with a local descriptor, `needs-permission` with the handle, or `select-again`. Request permission from a user gesture. For browsers with only a file input, use `scanLocalModels(input.files)` each visit. `forgetModelFile(key)` removes the saved handle.

### Chat lifecycle

Aborting a running LiteRT chat stops the stream and replaces the interrupted conversation on the loaded engine. Await rejection before sending another prompt. The error’s `recovery` reports worker usability, conversation state and whether output was emitted. A successful cancellation reports `usable` and `reset`. Other adapters currently close on an in-flight abort. Ambiguous inference failures report `unknown`.

For independent project histories, make one `createConversation(session, { instructions })` handle per project and call `handle.chat(prompt, options)`. Handles on the same session serialize operations and restore only their completed turns. The application owns session disposal.

Call `session.budget(prompt)` before generation. ONNX chat runs its tokenizer and history-trimming logic to report input tokens and available reply tokens. LiteRT reports the context limit and existing conversation token count. Its public runtime lacks a tokenizer for an unsent prompt, so the two prompt-dependent fields are `null`.

### Testing chat integrations

```js
import { createTestChatAdapter } from '@p2arthur/webinference-sdk/testing'

const adapter = createTestChatAdapter({
  turns: [
    async ({ token }) => { token('Hello'); token(' there') },
    ({ loseDevice }) => loseDevice(),
  ],
})
const session = await adapter.openModel(chatDescriptor)
```

The optional `load` callback can wait or emit load progress. Turn scripts receive the prompt, a cancellation signal and streaming callbacks. The fake uses the SDK’s chat session and worker transport. Its `openCount` lets tests verify reuse.
