# WebInference SDK examples

These vanilla JavaScript examples import the SDK from the current checkout. Run them from the repository root.

```sh
npm ci
npm run examples
```

Open the localhost URL printed by Vite. Use a browser with WebGPU enabled for inference. The model inspector can run without WebGPU.

| Example | SDK calls | Files on first model load |
| --- | --- | --- |
| [Streaming chat](chat/) | `listModels()`, `openModel()`, `chat()`, `reset()` | SmolLM2 135M Q4 (~184 MB) or Gemma 4 E2B (~2.01 GB) |
| [Image generation](image-generation/) | `generateImage()`, seeded SD-Turbo output and PNG download | ~2.51 GB |
| [Decision routing](decision-routing/) | `classify()` with a batch of messages and three labeled choices | Laya FP16 (~851 MB) |
| [Model inspector](model-inspector/) | `inspectModel()` and `HUGGING_FACE_BROWSE_URL` | Repository metadata and small configuration files |
| [Local models](local-models/) | `scanLocalModels()` and `openModel()` with a local descriptor | Files already on disk |

The image and decision examples let you choose an existing model folder instead of downloading the catalog export. This is useful when the browser cannot cache a large download. The local-model example also accepts a single browser-ready `.litertlm` checkpoint. Keep the ONNX graphs, configuration, tokenizer, and any external weights together. For SD-Turbo, include the CLIP tokenizer files in the [documented layout](../README.md#find-models-already-on-disk).

The first model load may also fetch WebAssembly runtime files. Chat keeps one session for follow-up messages. The other inference examples dispose their model session after each run, and the SDK can reuse cached Hub files on subsequent runs. Canceling closes an active model session.

To create a static site for HTTPS hosting, run `npm run examples:build` from the repository root and serve `dist-examples/`. Each example’s `main.js` shows the SDK calls next to the UI code. To copy an example into another app, install `@p2arthur/webinference-sdk` and copy its HTML and JavaScript along with `shared.js` and `style.css`.
