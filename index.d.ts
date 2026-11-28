export type ModelTask = 'chat' | 'image' | 'classification'

type AdapterByTask = {
  chat: 'litert-chat' | 'onnx-chat'
  image: 'janus-image' | 'sd-turbo'
  classification: 'laya-choice'
}

export type ModelAdapter = AdapterByTask[ModelTask]
export type OnnxVariant = 'q4' | 'q4f16' | 'q8' | 'fp16' | 'fp32'

export interface ModelAsset {
  readonly path: string
  readonly size: number
  readonly sha256?: string
}

export interface ModelRegistration<T extends ModelTask = ModelTask> {
  readonly version: 1
  readonly adapter: AdapterByTask[T]
  readonly repo: string
  readonly revision: string
  readonly files: readonly ModelAsset[]
}

export interface ModelDescriptor<T extends ModelTask = ModelTask> extends ModelRegistration<T> {
  readonly id: string
  readonly name: string
  readonly bytes: number
  readonly task: T
  readonly variant: OnnxVariant | undefined
  readonly requiresFp16: boolean
}

export interface InspectOptions {
  signal?: AbortSignal
  findRelated?: boolean
}

export interface InspectReport {
  repo: string
  revision: string
  status: 'ready' | 'access-required' | 'unsupported'
  models: ModelDescriptor[]
  issues: string[]
  alternatives: InspectReport[]
}

export interface DeviceInfo {
  webgpu: boolean
  shaderFp16: boolean
  subgroups: boolean
  maxBufferBytes: number | null
  deviceMemoryGiB: number | null
  storageAvailableBytes: number | null
}

export interface LoadProgress {
  stage: 'download' | 'initialize' | 'ready'
  loadedBytes: number
  totalBytes: number
}

export interface OperationOptions {
  signal?: AbortSignal
}

export interface OpenModelOptions<T extends ModelTask = ModelTask> extends OperationOptions {
  task?: T
  onProgress?: (progress: LoadProgress) => void
}

export interface ChatOptions extends OperationOptions {
  onToken?: (text: string) => void
}

export interface ImageOptions extends OperationOptions {
  seed?: number
  onProgress?: (progress: { fraction: number; label: string }) => void
}

export interface ImageResult {
  blob: Blob
  width: number
  height: number
  seed?: number
}

export interface ClassificationOptions extends OperationOptions {
  question?: string
  onProgress?: (progress: { completed: number; total: number }) => void
}

export interface ClassificationResult {
  index: number
  label: string
  scores: number[]
  truncated: boolean
}

export type ClassificationChoice = string | { readonly label: string; readonly description?: string }

interface Session<T extends ModelTask> {
  readonly task: T
  readonly model: ModelDescriptor<T>
  dispose(): void
}

export interface ChatSession extends Session<'chat'> {
  chat(prompt: string, options?: ChatOptions): Promise<string>
  reset(options?: OperationOptions): Promise<void>
}

export interface ImageSession extends Session<'image'> {
  generateImage(prompt: string, options?: ImageOptions): Promise<ImageResult>
}

export interface ClassificationSession extends Session<'classification'> {
  classify(texts: readonly string[], choices: readonly ClassificationChoice[], options?: ClassificationOptions): Promise<ClassificationResult[]>
}

type SessionByTask = {
  chat: ChatSession
  image: ImageSession
  classification: ClassificationSession
}

export type ModelSession<T extends ModelTask = ModelTask> = SessionByTask[T]

export type ModelErrorCode =
  | 'INVALID_MODEL' | 'INVALID_ARGUMENT' | 'HUB_REQUEST_FAILED' | 'ACCESS_REQUIRED'
  | 'UNSUPPORTED_MODEL' | 'DEVICE_UNSUPPORTED' | 'WORKER_FAILED' | 'LOAD_FAILED'
  | 'INFERENCE_FAILED' | 'BUSY' | 'DISPOSED' | 'ABORTED' | 'CALLBACK_FAILED'

export class ModelError extends Error {
  constructor(code: ModelErrorCode, message: string, context?: { operation?: string; repo?: string; cause?: unknown })
  readonly code: ModelErrorCode
  readonly operation?: string
  readonly repo?: string
}

export const HUGGING_FACE_BROWSE_URL: string

export function listModels<T extends ModelTask = ModelTask>(filter?: {
  task?: T
  search?: string
  maxDownloadBytes?: number
}): Promise<ModelDescriptor<T>[]>

export function inspectModel(url: string, options?: InspectOptions): Promise<InspectReport>
export function getDeviceInfo(): Promise<DeviceInfo>

export function openModel<T extends ModelTask>(
  input: string | ModelRegistration, options: OpenModelOptions<T> & { task: T },
): Promise<ModelSession<T>>
export function openModel<T extends ModelTask>(
  input: ModelDescriptor<T>, options?: OpenModelOptions<T>,
): Promise<ModelSession<T>>
export function openModel(
  input: string | ModelRegistration, options?: OpenModelOptions,
): Promise<ModelSession>
