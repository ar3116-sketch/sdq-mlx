import type { Context, Volatile } from '@deepseek-ai/cordis'
import { LlmAdapter } from '@deepseek-ai/dsh-llm'

export declare const name = 'sdq-mlx'
export declare const inject: string[]
export declare const PROVIDER_ID = 'sdq-mlx'
export declare const PROVIDER_DISPLAY_NAME = 'Apple Silicon (SDQ-MLX)'
export declare const DEFAULT_LOCAL_MODEL = 'mlx-community/Qwen3.5-0.8B-4bit'

export interface SdqMlxPluginConfig {
  experienceMode: Volatile<'guided' | 'studio'> | 'guided' | 'studio'
  defaultModel: Volatile<string> | string
  preloadOnStart: Volatile<boolean> | boolean
  deltaPrefill: Volatile<boolean> | boolean
  speculativeDecode: Volatile<boolean> | boolean
  zeroSkipGemv: Volatile<boolean> | boolean
  bestOf4ToolVerifier: Volatile<boolean> | boolean
  bonjourMesh: Volatile<boolean> | boolean
  pythonPath?: Volatile<string | undefined> | string | undefined
  sdqMlxPath?: Volatile<string | undefined> | string | undefined
}

export declare const Config: unknown
export declare class SdqWorkerGateway {
  constructor(ctx: Context, config: SdqMlxPluginConfig)
  dispose(): void
}
export declare class SdqMlxLlmAdapter extends LlmAdapter {
  constructor(gateway: SdqWorkerGateway, config: SdqMlxPluginConfig)
}
export declare function apply(ctx: Context, config: SdqMlxPluginConfig): void
declare const pluginDefault: {
  name: typeof name
  inject: typeof inject
  Config: typeof Config
  apply: typeof apply
}
export default pluginDefault
