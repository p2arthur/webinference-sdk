import { hubAsset, isRegistration } from './model-registry.js'

export const OUTPUT_TOKENS = 256

const gemmaContextByHash = new Map([
  ['3a08e8d94e23b814ae5414469c370c503813949acb8ceaa17e4ebf8a35af35b5', 4096],
  ['3904d826d5dddd25ea173e85204caec09e68ba038116e9b992b69cbdc94f57a0', 4096],
  ['d37f9392b4f093b470b50b72624c9a752cc0b288ed549b769037cbbd04024449', 4096],
  ['4523b2de695a7f22dc675b716253ba9a8512ca9f4852fb6a682fe4c2eb859c16', 1280],
  ['5131b21f70265632e7545abe21dc6b52ff6a690779033eef48d368957374035b', 1280],
])

export function liteRtModel(registration) {
  if (!isRegistration(registration) || registration.adapter !== 'litert-chat') {
    throw new Error('Choose a compatible LiteRT-LM browser export.')
  }
  const { path, size, sha256 } = registration.files[0]
  return {
    url: registration.source === 'local' ? undefined : hubAsset(registration.repo, registration.revision, path),
    size,
    path,
    sha256,
    contextTokens: gemmaContextByHash.get(sha256) ?? 1024,
    disableThinking: /gemma-4/i.test(registration.repo),
  }
}

export function chatSettings(contextLimit, requested) {
  return {
    requestedMaxOutputTokens: requested ?? OUTPUT_TOKENS,
    effectiveMaxOutputTokens: requested === undefined
      ? Math.min(OUTPUT_TOKENS, Math.max(1, Math.floor(contextLimit / 4)))
      : Math.min(requested, Math.max(1, contextLimit - 1)),
  }
}

export function chatPreface({ instructions, history = [] }) {
  return [...(instructions ? [{ role: 'system', content: instructions }] : []), ...history]
}
