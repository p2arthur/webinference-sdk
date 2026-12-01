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

export interface LocalModelDescriptor<T extends ModelTask = ModelTask> extends Omit<ModelDescriptor<T>, 'repo' | 'revision'> {
  readonly source: 'local'
  readonly folder: string
}

export interface LocalModelReport<T extends ModelTask = ModelTask> {
  models: LocalModelDescriptor<T>[]
  issues: string[]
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
  stage: 'download' | 'read' | 'initialize' | 'ready'
  loadedBytes: number
  totalBytes: number
}

export interface OperationOptions {
  signal?: AbortSignal
}

export type CachePolicy = 'prefer' | 'require' | 'memory-only'

export interface LoadErrorDetails {
  kind: 'cache' | 'quota' | 'download-interrupted' | 'download-http' | 'integrity'
    | 'local-file' | 'device' | 'gpu-allocation' | 'initialize'
  stage: 'preflight' | 'cache-read' | 'cache-write' | 'download' | 'verify' | 'read' | 'initialize'
  file?: string
  retryable: boolean
  httpStatus?: number
}

export interface CacheResult {
  readonly policy: CachePolicy
  readonly status: 'local' | 'cached' | 'memory' | 'mixed'
  readonly hits: number
  readonly writes: number
  readonly bypassed: number
  readonly warning?: LoadErrorDetails & { message: string }
}

export interface PreflightReport {
  device: DeviceInfo
  requirements: {
    secureContext: boolean
    webgpu: boolean
    webassembly: boolean
    worker: boolean
    shaderFp16: boolean
    offscreenCanvas: boolean
    persistentCache: boolean
  }
  blockers: { code: string; message: string }[]
  files: { path: string; size: number; state: 'cached' | 'missing' | 'unknown' | 'local' | 'bypassed' }[]
  totalBytes: number
  downloadBytes: number | null
  knownDownloadBytes: number
}

export interface OpenModelOptions<T extends ModelTask = ModelTask> extends OperationOptions {
  task?: T
  allowWeightDownload?: boolean
  cache?: CachePolicy
  maxOutputTokens?: T extends 'chat' ? number : never
  onProgress?: (progress: LoadProgress) => void
}

export interface ChatSettings {
  readonly requestedMaxOutputTokens: number
  readonly effectiveMaxOutputTokens: number
}

export interface ChatFinish extends ChatSettings {
  finishReason: 'stop' | 'length' | 'unknown'
}

export interface ChatOptions extends OperationOptions {
  onToken?: (text: string) => void
  onFinish?: (event: ChatFinish) => void
}

export interface ResetChatOptions extends OperationOptions {
  instructions?: string
  history?: readonly { role: 'user' | 'assistant'; content: string }[]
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
  readonly cache: CacheResult
  dispose(): void
}

export interface ChatSession extends Session<'chat'> {
  readonly chatSettings: ChatSettings
  budget(prompt: string, options?: OperationOptions): Promise<TokenBudget>
  chat(prompt: string, options?: ChatOptions): Promise<string>
  reset(options?: ResetChatOptions): Promise<void>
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
type LocalSessionByTask = {
  [T in ModelTask]: Omit<SessionByTask[T], 'model'> & { readonly model: LocalModelDescriptor<T> }
}
export type LocalModelSession<T extends ModelTask = ModelTask> = LocalSessionByTask[T]

export type ModelErrorCode =
  | 'INVALID_MODEL' | 'INVALID_ARGUMENT' | 'HUB_REQUEST_FAILED' | 'ACCESS_REQUIRED'
  | 'UNSUPPORTED_MODEL' | 'DEVICE_UNSUPPORTED' | 'WORKER_FAILED' | 'WEIGHTS_UNAVAILABLE' | 'LOAD_FAILED'
  | 'INFERENCE_FAILED' | 'LOCAL_READ_FAILED' | 'BUSY' | 'DISPOSED' | 'ABORTED' | 'CALLBACK_FAILED'

export class ModelError extends Error {
  constructor(code: ModelErrorCode, message: string, context?: { operation?: string; repo?: string; cause?: unknown; details?: LoadErrorDetails })
  readonly missingFiles?: readonly { path: string; size: number; availableBytes: number; state: 'missing' | 'unknown' | 'bypassed' }[]
  readonly recovery?: { worker: 'usable' | 'closed' | 'unknown'; conversation: 'reset' | 'lost' | 'unknown'; outputEmitted: boolean }
  readonly code: ModelErrorCode
  readonly operation?: string
  readonly repo?: string
  readonly details?: LoadErrorDetails
}

export const HUGGING_FACE_BROWSE_URL: string

export function listModels<T extends ModelTask = ModelTask>(filter?: {
  task?: T
  search?: string
  maxDownloadBytes?: number
}): Promise<ModelDescriptor<T>[]>

export function inspectModel(url: string, options?: InspectOptions): Promise<InspectReport>
export function scanLocalModels<T extends ModelTask = ModelTask>(
  input: FileSystemDirectoryHandle | FileList | Iterable<File>, options?: OperationOptions & { task?: T },
): Promise<LocalModelReport<T>>
export function getCachedModelFile(model: ModelRegistration, options?: OperationOptions): Promise<File>
export function getDeviceInfo(): Promise<DeviceInfo>
export function preflightModel(
  input: ModelRegistration | LocalModelDescriptor, options?: OperationOptions & { cache?: CachePolicy },
): Promise<PreflightReport>

export function openModel<T extends ModelTask>(
  input: LocalModelDescriptor, options: OpenModelOptions<T> & { task: T },
): Promise<LocalModelSession<T>>
export function openModel<T extends ModelTask>(
  input: LocalModelDescriptor<T>, options?: OpenModelOptions<T>,
): Promise<LocalModelSession<T>>
export function openModel<T extends ModelTask>(
  input: string | ModelRegistration, options: OpenModelOptions<T> & { task: T },
): Promise<ModelSession<T>>
export function openModel<T extends ModelTask>(
  input: ModelDescriptor<T>, options?: OpenModelOptions<T>,
): Promise<ModelSession<T>>
export function openModel(
  input: string | ModelRegistration, options?: OpenModelOptions,
): Promise<ModelSession>
export function openModel<T extends ModelTask>(
  input: ModelDescriptor<T> | LocalModelDescriptor<T>, options?: OpenModelOptions<T>,
): Promise<ModelSession<T> | LocalModelSession<T>>

export interface TokenBudget {
  contextLimit: number
  historyTokens: number | null
  inputTokens: number | null
  availableReplyTokens: number | null
}
export function createConversation(session: Pick<ChatSession, 'chat' | 'reset'>, options?: { instructions?: string }): {
  chat(prompt: string, options?: ChatOptions): Promise<string>
  getHistory(): { role: 'user' | 'assistant'; content: string }[]
}
export interface ModelFileHandle extends FileSystemFileHandle {
  queryPermission(options: {mode: 'read'}): Promise<PermissionState>
  requestPermission(options: {mode: 'read'}): Promise<PermissionState>
}
export function rememberModelFile(handle: FileSystemFileHandle, key?: string): Promise<void>
export function forgetModelFile(key?: string): Promise<void>
export function reconnectModelFile(key?: string): Promise<
  { state: 'select-again' } | { state: 'needs-permission'; handle: ModelFileHandle } |
  { state: 'ready'; handle: ModelFileHandle; model: LocalModelDescriptor<'chat'> }
>
