const imageWorker = () => import('./image.worker.js?worker&inline')

export const workerFactories = {
  'litert-chat': () => import('./inference.worker.js?worker&inline'),
  'onnx-chat': () => import('./onnx-chat.worker.js?worker&inline'),
  'laya-choice': () => import('./laya.worker.js?worker&inline'),
  'janus-image': imageWorker,
  'sd-turbo': imageWorker,
}
