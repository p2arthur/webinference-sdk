# WebInference SDK

Run browser-ready Hugging Face models for chat, image generation, and text classification. The SDK selects a runtime for the model, checks device requirements, downloads weights on first use, and runs inference in a browser worker.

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

## Errors and hosting

`ModelError` has a stable `code`, a readable message, and the operation and repository when available. Useful cases include `ACCESS_REQUIRED` for gated models, `UNSUPPORTED_MODEL` for an unmatched export, `DEVICE_UNSUPPORTED` for missing browser features, `LOAD_FAILED` for download or initialization failures, and `ABORTED` for cancellation.

The SDK loads the relevant runtime worker on demand. If your app sets a Content Security Policy, allow blob workers and the downloads from Hugging Face and the runtime CDN. Model downloads and runtime assets are fetched on first use. Prompts and classification input are processed in the browser.

The adapter set covers LiteRT-LM browser exports, compatible Transformers.js causal ONNX models, Janus and SD-Turbo image exports, and the English Laya choice layout. The SDK’s model inspection, catalog, and device probe are available independently of loading an inference session.

## Build and maintain the package

Run `npm ci`, `npm test`, and `npm pack` from the SDK checkout. To try a local build, install the resulting `p2arthur-webinference-sdk-*.tgz` in your app. Run `npm run refresh:catalog` to regenerate the pinned catalog using the same model checks as the public importer.

Bundled dependency licenses are included in `third-party-licenses/`.
