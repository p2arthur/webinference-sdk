import type { ChatSession, ModelDescriptor, OpenModelOptions, LoadProgress } from './index.js'
export function createTestChatAdapter(options?: {
  load?: (context: { signal?: AbortSignal; onProgress?: (event: LoadProgress) => void }) => void | Promise<void>
  turns?: ((context: { prompt: string; signal: AbortSignal; token(text: string): void; loseDevice(): void }) => void | Promise<void>)[]
}): { readonly openCount: number; openModel(model: ModelDescriptor<'chat'>, options?: OpenModelOptions<'chat'>): Promise<ChatSession> }
