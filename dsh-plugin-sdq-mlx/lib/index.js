/**
 * Apple Silicon Metal & SDQ local inference plugin for DeepSeek Harness (`@deepseek-ai/dsh`).
 *
 * Uses 100% of DeepSeek Harness's built-in Web, TUI, and Headless surfaces by integrating
 * cleanly through Cordis capability seams (`ctx.llm`, `ctx.commands`, `ctx.tools`, and `Volatile<T>` settings).
 */

import { spawn } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import { existsSync, realpathSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'

import { brandString } from '@deepseek-ai/dsh-brand'
import { LlmAdapter, LlmError } from '@deepseek-ai/dsh-llm'
import { defineTool } from '@deepseek-ai/dsh-tools'
import z from '@deepseek-ai/schemastery'

export const name = 'sdq-mlx'
export const inject = ['llm']

export const PROVIDER_ID = 'sdq-mlx'
export const PROVIDER_DISPLAY_NAME = 'Apple Silicon (SDQ-MLX)'
export const DEFAULT_LOCAL_MODEL = 'mlx-community/Qwen3.5-0.8B-4bit'

export const Config = z.object({
  experienceMode: z
    .union([
      z.const('guided').description('Guided (RAM-safe models that never trigger macOS SSD swap)'),
      z.const('studio').description('Studio (full December 2026 MLX & Multi-Mac RDMA Mesh catalog)'),
    ])
    .default('guided')
    .description('Model catalog safety preset shown in the DeepSeek Harness model picker.')
    .volatile(),
  defaultModel: z
    .string()
    .default(DEFAULT_LOCAL_MODEL)
    .description('Initial Hugging Face MLX model repository preselected by the local worker.')
    .volatile(),
  preloadOnStart: z
    .boolean()
    .default(false)
    .description('Warm the default MLX model in the background when the worker launches.')
    .volatile(),
  deltaPrefill: z
    .boolean()
    .default(true)
    .description('Enable Delta-Prefill prefix KV reuse and O(1) Delta-RoPE suffix shifting.')
    .volatile(),
  speculativeDecode: z
    .boolean()
    .default(true)
    .description('Enable Zero-RAM Prompt-Lookup N-gram speculative decoding on deterministic turns.')
    .volatile(),
  zeroSkipGemv: z
    .boolean()
    .default(true)
    .description('Enable custom Metal group-64 zero-skipping 4-bit GEMV kernels.')
    .volatile(),
  bestOf4ToolVerifier: z
    .boolean()
    .default(true)
    .description('Repair malformed tool-call JSON across 4 parallel Metal decode branches.')
    .volatile(),
  bonjourMesh: z
    .boolean()
    .default(false)
    .description('Enable opt-in Multi-Mac _alloy-mlx._tcp Bonjour & Thunderbolt Bridge RDMA discovery.')
    .volatile(),
  pythonPath: z
    .string()
    .description('Optional explicit path to a Python 3.11+ interpreter with mlx, mlx-lm, and sdq-mlx.')
    .volatile(),
  sdqMlxPath: z
    .string()
    .description('Optional explicit path to an sdq-mlx source checkout.')
    .volatile(),
})

function readSetting(field, fallback) {
  if (field !== null && typeof field === 'object' && 'get' in field && typeof field.get === 'function') {
    const val = field.get()
    return val ?? fallback
  }
  return field ?? fallback
}

function resolvePackageRoot() {
  const here = fileURLToPath(import.meta.url)
  const realHere = existsSync(here) ? realpathSync(here) : here
  const dir = dirname(realHere)
  return resolve(dir, '..')
}

function resolvePythonAndSdqPaths(config) {
  const pkgRoot = resolvePackageRoot()
  const workerScript = join(pkgRoot, 'python', 'sdq_dsh_worker.py')

  const explicitSdq = (readSetting(config?.sdqMlxPath, '') || process.env.SDQ_MLX_PATH || '').trim()
  const sdqCandidates = [
    explicitSdq ? resolve(explicitSdq) : '',
    resolve(pkgRoot, '..', 'sdq-mlx'),
    join(pkgRoot, 'sdq-mlx'),
  ].filter(Boolean)
  const sdqMlxRoot = sdqCandidates.find(candidate => existsSync(join(candidate, 'sdq_mlx', '__init__.py')))

  const explicitPy = (readSetting(config?.pythonPath, '') || process.env.SDQ_MLX_PYTHON || '').trim()
  const pyCandidates = [
    explicitPy,
    sdqMlxRoot ? join(sdqMlxRoot, '.venv', 'bin', 'python') : '',
    join(homedir(), '.local', 'share', 'dsh-plugin-sdq-mlx', '.venv', 'bin', 'python'),
    join(pkgRoot, '.venv', 'bin', 'python'),
  ].filter(Boolean)
  const pythonBin = pyCandidates.find(candidate => existsSync(candidate)) ?? 'python3'

  return {
    pythonBin,
    workerScript,
    ...(sdqMlxRoot === undefined ? {} : { sdqMlxRoot }),
  }
}

const STATIC_FALLBACK_CATALOG = Object.freeze([
  {
    id: DEFAULT_LOCAL_MODEL,
    name: 'Qwen3.5 0.8B Hybrid (Instant Local)',
    description: '0.8B GatedDeltaNet hybrid · 0.7 GB Unified Memory · 229 tok/s on M5.',
    ram_gb: 0.7,
    context_window: 32768,
    max_tokens: 4096,
    badge_text: 'Local • 0.7 GB',
    badge_tone: 'success',
  },
  {
    id: 'mlx-community/gemma-4-E2B-it-qat-mobile',
    name: 'Gemma 4 E2B QAT (Fast Everyday)',
    description: 'H2 2026 Gemma 4 E2B QAT · 2.5 GB Unified Memory.',
    ram_gb: 2.5,
    context_window: 32768,
    max_tokens: 4096,
    badge_text: 'Fits 8 GB+ • 2.5 GB',
    badge_tone: 'info',
  },
  {
    id: 'mlx-community/MiMo-V2.6-Distill-Qwen-9B-OptiQ-4bit',
    name: 'MiMo-V2.6 9B OptiQ (16 GB Sweet Spot)',
    description: 'RL-distilled 9B coding & reasoning · OptiQ mixed-precision 4-bit (7.0 GB).',
    ram_gb: 7.0,
    context_window: 65536,
    max_tokens: 8192,
    badge_text: 'Fits 16 GB • 7.0 GB',
    badge_tone: 'info',
  },
])

export class SdqWorkerGateway {
  child = null
  startPromise = null
  readyInfo = null
  token = randomBytes(32).toString('hex')
  disposed = false
  lastMeshSetting = false
  lastKnownCatalog = new Map(STATIC_FALLBACK_CATALOG.map(entry => [entry.id, entry]))

  constructor(ctx, config) {
    this.ctx = ctx
    this.config = config
  }

  async ensureStarted() {
    if (this.disposed) {
      throw new LlmError('SDQ-MLX worker gateway has been disposed.', 'REGISTRATION_DISPOSED')
    }
    if (this.readyInfo !== null && this.child !== null && this.child.exitCode === null) {
      await this.syncLiveMeshToggle()
      return this.readyInfo
    }
    if (this.startPromise !== null) {
      return this.startPromise
    }

    this.startPromise = new Promise((resolveStart, rejectStart) => {
      const { pythonBin, workerScript, sdqMlxRoot } = resolvePythonAndSdqPaths(this.config)
      if (!existsSync(workerScript)) {
        this.startPromise = null
        rejectStart(new LlmError(`Missing worker script at ${workerScript}`, 'SERVER'))
        return
      }

      const defaultModel = readSetting(this.config?.defaultModel, DEFAULT_LOCAL_MODEL)
      const preload = readSetting(this.config?.preloadOnStart, false)
      const args = [workerScript, '--port', '0', '--model', defaultModel]
      if (preload) args.push('--preload')
      if (sdqMlxRoot) args.push('--sdq-mlx-path', sdqMlxRoot)

      const child = spawn(pythonBin, args, {
        stdio: ['ignore', 'pipe', 'pipe'],
        env: {
          ...process.env,
          SDQ_WORKER_TOKEN: this.token,
          ...(sdqMlxRoot === undefined ? {} : { SDQ_MLX_PATH: sdqMlxRoot }),
        },
      })
      this.child = child

      let stderrTail = ''
      let settled = false
      const startupTimer = setTimeout(() => {
        if (!settled) {
          settled = true
          this.startPromise = null
          child.kill('SIGTERM')
          rejectStart(
            new LlmError(
              `Timed out starting sdq-mlx Python worker (${pythonBin}). ${stderrTail}`.trim(),
              'TIMEOUT',
            ),
          )
        }
      }, 20000)

      child.stderr?.setEncoding('utf8')
      child.stderr?.on('data', (chunk) => {
        stderrTail = (stderrTail + chunk).slice(-2000)
      })

      if (child.stdout) {
        const rl = createInterface({ input: child.stdout })
        rl.on('line', (line) => {
          if (!settled && line.startsWith('SDQ_WORKER_READY ')) {
            try {
              const info = JSON.parse(line.slice('SDQ_WORKER_READY '.length))
              settled = true
              clearTimeout(startupTimer)
              this.readyInfo = info
              void this.syncLiveMeshToggle()
              resolveStart(info)
            } catch (err) {
              settled = true
              clearTimeout(startupTimer)
              this.startPromise = null
              rejectStart(
                new LlmError(
                  `Malformed SDQ_WORKER_READY payload: ${err instanceof Error ? err.message : String(err)}`,
                  'SERVER',
                ),
              )
            }
          }
        })
      }

      child.once('error', (err) => {
        if (!settled) {
          settled = true
          clearTimeout(startupTimer)
          this.startPromise = null
          rejectStart(
            new LlmError(
              `Failed to spawn sdq-mlx Python worker (${pythonBin}): ${err.message}`,
              'TRANSPORT',
              { cause: err },
            ),
          )
        }
      })

      child.once('exit', (code, signal) => {
        this.readyInfo = null
        this.child = null
        this.startPromise = null
        if (!settled) {
          settled = true
          clearTimeout(startupTimer)
          rejectStart(
            new LlmError(
              `sdq-mlx worker exited during startup (code=${String(code)}, signal=${String(signal)}): ${stderrTail}`.trim(),
              'SERVER',
            ),
          )
        }
      })
    })

    return this.startPromise
  }

  async syncLiveMeshToggle() {
    const desired = Boolean(readSetting(this.config?.bonjourMesh, false))
    if (desired === this.lastMeshSetting || this.readyInfo === null) return
    this.lastMeshSetting = desired
    try {
      await this.requestJson('/mesh', {
        method: 'POST',
        body: { action: desired ? 'on' : 'off' },
      })
    } catch {
      // Non-fatal background sync
    }
  }

  async requestJson(path, options) {
    const info = await this.ensureStarted()
    const res = await fetch(`http://${info.host}:${info.port}${path}`, {
      method: options?.method ?? 'GET',
      headers: {
        Authorization: `Bearer ${this.token}`,
        ...(options?.body === undefined ? {} : { 'Content-Type': 'application/json' }),
      },
      ...(options?.body === undefined ? {} : { body: JSON.stringify(options.body) }),
      ...(options?.signal === undefined ? {} : { signal: options.signal }),
    })
    const text = await res.text()
    let parsed = {}
    try {
      parsed = text ? JSON.parse(text) : {}
    } catch {
      parsed = { error: text }
    }
    if (!res.ok) {
      const msg =
        typeof parsed === 'object' && parsed !== null && 'error' in parsed
          ? String(parsed.error)
          : `Worker HTTP ${res.status}`
      throw new LlmError(msg, 'SERVER', { status: res.status })
    }
    return parsed
  }

  async openStream(body, signal) {
    const info = await this.ensureStarted()
    const res = await fetch(`http://${info.host}:${info.port}/stream`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${this.token}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(body),
      ...(signal === undefined ? {} : { signal }),
    })
    if (!res.ok || res.body === null) {
      const errText = await res.text().catch(() => '')
      throw new LlmError(
        errText || `sdq-mlx stream endpoint failed with HTTP ${res.status}`,
        'SERVER',
        { status: res.status },
      )
    }
    return res
  }

  async fetchCatalog(query = '', signal) {
    const mode = readSetting(this.config?.experienceMode, 'guided')
    const qs = new URLSearchParams({ mode })
    if (query.trim()) qs.set('query', query.trim())
    const data = await this.requestJson(`/catalog?${qs.toString()}`, signal === undefined ? undefined : { signal })
    for (const m of data.models) {
      this.lastKnownCatalog.set(m.id, m)
    }
    return data
  }

  lookupCachedModelMeta(modelId) {
    return this.lastKnownCatalog.get(modelId)
  }

  notifyCatalogChanged() {
    try {
      this.ctx.emit('llm/models-updated', PROVIDER_ID)
    } catch {
      // Ignore observer errors
    }
  }

  dispose() {
    this.disposed = true
    this.readyInfo = null
    this.startPromise = null
    const proc = this.child
    this.child = null
    if (proc !== null && proc.exitCode === null) {
      proc.kill('SIGTERM')
      const killTimer = setTimeout(() => {
        if (proc.exitCode === null) proc.kill('SIGKILL')
      }, 1500)
      killTimer.unref()
    }
  }
}

function serializeMessagesForWorker(messages) {
  const callIdToToolName = new Map()
  const out = []

  for (const msg of messages) {
    if (msg.role === 'assistant') {
      const textParts = []
      const toolCalls = []
      for (const block of msg.content) {
        if (block.type === 'text') {
          textParts.push(block.text)
        } else if (block.type === 'tool-call') {
          const idStr = String(block.id)
          callIdToToolName.set(idStr, block.name)
          toolCalls.push({
            id: idStr,
            name: block.name,
            arguments: block.arguments,
          })
        }
      }
      out.push({
        role: 'assistant',
        content: textParts.join(''),
        ...(toolCalls.length > 0 ? { tool_calls: toolCalls } : {}),
      })
    } else if (msg.role === 'tool') {
      const callId = 'source' in msg && msg.source?.kind === 'tool' ? String(msg.source.callId) : ''
      const toolText = msg.content
        .filter(b => b.type === 'text')
        .map(b => b.text)
        .join('\n')
      out.push({
        role: 'tool',
        tool_call_id: callId,
        name: callIdToToolName.get(callId) ?? 'tool',
        content: toolText,
      })
    } else {
      const text = msg.content
        .map((block) => {
          if (block.type === 'text') return block.text
          if (block.type === 'image') return '[image attachment]'
          return ''
        })
        .filter(Boolean)
        .join('\n')
      if (text.length > 0 || msg.role === 'user') {
        out.push({
          role: msg.role === 'developer' ? 'system' : msg.role,
          content: text,
        })
      }
    }
  }
  return out
}

const EFFORT_OFF = brandString('off')
const EFFORT_THINK = brandString('medium')

export class SdqMlxLlmAdapter extends LlmAdapter {
  constructor(gateway, config) {
    super()
    this.gateway = gateway
    this.config = config
  }

  providerInfo(provider) {
    return {
      id: provider,
      name: PROVIDER_DISPLAY_NAME,
    }
  }

  async listModels(provider) {
    try {
      const cat = await this.gateway.fetchCatalog()
      return cat.models.map(m => ({
        provider,
        id: m.id,
        name: m.name,
        ...(m.description === undefined ? {} : { description: m.description }),
        inputModalities: ['text'],
        ...(m.badge_text === undefined
          ? {}
          : {
              badge: {
                text: m.badge_text,
                tone: m.badge_tone ?? 'info',
              },
            }),
      }))
    } catch {
      return STATIC_FALLBACK_CATALOG.map(m => ({
        provider,
        id: m.id,
        name: m.name,
        ...(m.description === undefined ? {} : { description: m.description }),
        inputModalities: ['text'],
        ...(m.badge_text === undefined
          ? {}
          : {
              badge: {
                text: m.badge_text,
                tone: m.badge_tone ?? 'info',
              },
            }),
      }))
    }
  }

  async resolveModel(provider, model, _signal) {
    const known = this.gateway.lookupCachedModelMeta(model)
    return {
      provider,
      id: model,
      name: known?.name ?? model.split('/').pop() ?? model,
      ...(known?.description === undefined ? {} : { description: known.description }),
      inputModalities: ['text'],
      context: {
        contextWindow: known?.context_window ?? 32768,
      },
      defaultMaxTokens: known?.max_tokens ?? 4096,
      reasoning: {
        efforts: [
          {
            id: EFFORT_OFF,
            name: 'Direct (Fast)',
            description: 'Disable <think> chain-of-thought for lowest latency and highest tok/s.',
          },
          {
            id: EFFORT_THINK,
            name: 'Thinking (<think>)',
            description: 'Enable local <think> reasoning streamed into collapsible reasoning blocks.',
          },
        ],
        defaultEffort: EFFORT_OFF,
      },
    }
  }

  async *stream(options) {
    if (options.signal?.aborted) {
      throw options.signal.reason instanceof Error
        ? options.signal.reason
        : new DOMException('The operation was aborted.', 'AbortError')
    }

    const requestBody = {
      model: options.model,
      ...(options.system === undefined ? {} : { system: options.system }),
      ...(options.reasoningEffort === undefined ? {} : { reasoning_effort: String(options.reasoningEffort) }),
      messages: serializeMessagesForWorker(options.messages),
      ...(options.tools === undefined || options.tools.length === 0 ? {} : { tools: options.tools }),
      ...(options.temperature === undefined ? {} : { temperature: options.temperature }),
      ...(options.maxTokens === undefined ? {} : { max_tokens: options.maxTokens }),
      ...(options.stop === undefined ? {} : { stop: options.stop }),
      ...(options.sessionId === undefined ? {} : { session_id: String(options.sessionId) }),
      sdq_config: {
        delta_prefill: Boolean(readSetting(this.config?.deltaPrefill, true)),
        speculative_decode: Boolean(readSetting(this.config?.speculativeDecode, true)),
        zero_skip_gemv: Boolean(readSetting(this.config?.zeroSkipGemv, true)),
        best_of_4_tools: Boolean(readSetting(this.config?.bestOf4ToolVerifier, true)),
      },
    }

    const response = await this.gateway.openStream(requestBody, options.signal)
    const reader = response.body.getReader()
    const decoder = new TextDecoder()

    let nextBlockIndex = 0
    let activeKind = null
    let activeIndex = -1
    let activeBuffer = ''
    let emittedBlocks = 0
    let sawTerminalDone = false

    const closeOpenBlock = function* () {
      if (activeKind === null) return
      const block =
        activeKind === 'reasoning'
          ? { type: 'reasoning', text: activeBuffer }
          : { type: 'text', text: activeBuffer }
      yield { type: 'block-end', index: activeIndex, block }
      activeKind = null
      activeIndex = -1
      activeBuffer = ''
    }

    let lineBuffer = ''
    try {
      while (true) {
        const { value, done } = await reader.read()
        if (value !== undefined) {
          lineBuffer += decoder.decode(value, { stream: !done })
        } else if (done) {
          lineBuffer += decoder.decode()
        }

        let newlineIdx = lineBuffer.indexOf('\n')
        while (newlineIdx >= 0) {
          const rawLine = lineBuffer.slice(0, newlineIdx).trim()
          lineBuffer = lineBuffer.slice(newlineIdx + 1)
          newlineIdx = lineBuffer.indexOf('\n')
          if (!rawLine) continue

          const evt = JSON.parse(rawLine)
          const evtType = String(evt.type ?? '')

          if (evtType === 'reasoning') {
            const text = String(evt.text ?? '')
            if (!text) continue
            if (activeKind !== 'reasoning') {
              yield* closeOpenBlock()
              activeKind = 'reasoning'
              activeIndex = nextBlockIndex++
              activeBuffer = ''
              emittedBlocks++
              yield { type: 'block-start', index: activeIndex, blockType: 'reasoning' }
            }
            activeBuffer += text
            yield { type: 'reasoning-delta', index: activeIndex, text }
          } else if (evtType === 'text') {
            const text = String(evt.text ?? '')
            if (!text) continue
            if (activeKind !== 'text') {
              yield* closeOpenBlock()
              activeKind = 'text'
              activeIndex = nextBlockIndex++
              activeBuffer = ''
              emittedBlocks++
              yield { type: 'block-start', index: activeIndex, blockType: 'text' }
            }
            activeBuffer += text
            yield { type: 'text-delta', index: activeIndex, text }
          } else if (evtType === 'tool_call') {
            yield* closeOpenBlock()
            const tcIndex = nextBlockIndex++
            const callId = brandString(String(evt.id ?? `call_${tcIndex}`))
            const fnName = String(evt.name ?? '')
            const argsJson = String(evt.arguments ?? '{}')
            emittedBlocks++
            yield { type: 'block-start', index: tcIndex, blockType: 'tool-call' }
            yield { type: 'tool-call-delta', index: tcIndex, id: callId, name: fnName, argumentsDelta: argsJson }
            yield {
              type: 'block-end',
              index: tcIndex,
              block: {
                type: 'tool-call',
                id: callId,
                name: fnName,
                arguments: argsJson,
              },
            }
          } else if (evtType === 'error') {
            throw new LlmError(String(evt.message ?? 'Unknown sdq-mlx worker failure.'), 'SERVER')
          } else if (evtType === 'done') {
            yield* closeOpenBlock()
            if (emittedBlocks === 0) {
              throw new LlmError('Local MLX model returned an empty completion.', 'EMPTY_RESPONSE')
            }
            const usageObj = evt.usage ?? {}
            const inputTokens = Math.max(0, Number(usageObj.input_tokens ?? 0))
            const cacheReadTokens = Math.max(0, Number(usageObj.cache_read_tokens ?? 0))
            const outputTokens = Math.max(0, Number(usageObj.output_tokens ?? 0))
            const totalTokens = Math.max(
              inputTokens + cacheReadTokens + outputTokens,
              Number(usageObj.total_tokens ?? 0),
            )

            yield {
              type: 'usage',
              usage: {
                inputTokens,
                outputTokens,
                totalTokens,
                ...(cacheReadTokens > 0 ? { cacheReadTokens } : {}),
              },
            }

            const rawReason = String(evt.finish_reason ?? 'stop')
            const reason =
              rawReason === 'tool-calls'
                ? { kind: 'tool-calls' }
                : rawReason === 'max-tokens'
                  ? { kind: 'max-tokens' }
                  : { kind: 'stop' }
            sawTerminalDone = true
            yield { type: 'finish', reason }
            return
          }
        }

        if (done) break
      }

      if (!sawTerminalDone) {
        yield* closeOpenBlock()
        if (emittedBlocks === 0) {
          throw new LlmError('sdq-mlx stream closed before producing content.', 'STREAM_CLOSED')
        }
        yield { type: 'usage', usage: { inputTokens: 0, outputTokens: 0 } }
        yield { type: 'finish', reason: { kind: 'stop' } }
      }
    } finally {
      reader.releaseLock()
    }
  }
}

function formatStatusPlain(health, mode) {
  const telem = health.telemetry ?? {}
  const mesh = health.mesh ?? {}
  const carts = Array.isArray(health.cartridges) ? health.cartridges : []
  const activeCarts = carts.filter(c => Boolean(c.active))
  return [
    `SDQ-MLX Apple Silicon Engine — ${String(health.chip ?? 'Apple Silicon')} (${String(health.ram_gb ?? '?')} GB Unified Memory)`,
    '──────────────────────────────────────────────────────────────────────────────────────────',
    `Active Model     : ${String(health.active_model ?? DEFAULT_LOCAL_MODEL)} (${health.engine_ready ? `loaded · ${String(telem.active_mem_mb ?? 0)} MB GPU RAM` : 'lazy-standby'})`,
    `Catalog Mode     : ${mode} (toggle live via: /sdq mode guided | /sdq mode studio)`,
    `Runtime          : MLX v${String(health.mlx_version ?? '?')} · ${String(health.compiled_blocks ?? 0)} compiled decoder blocks`,
    `Last Telemetry   : ${String(telem.tok_per_s ?? 0)} tok/s · TTFT ${String(telem.last_ttft_ms ?? 0)} ms · Delta-Prefill ${String(telem.delta_skip_pct ?? 0)}% (${String(telem.cached_prefix_tokens ?? 0)} tok) · Sharpness ${String(telem.sharpness ?? 0)}`,
    `Pupil Cartridges : ${activeCarts.map(c => `Slot ${String(c.slot)} "${String(c.name)}" (w=${String(c.weight)})`).join(', ') || 'Slot 0 Base'}`,
    `Multi-Mac Mesh   : ${mesh.enabled ? `ON (${String(mesh.node_count)} Mac(s), ${String(mesh.pooled_ram_gb)} GB pooled)` : 'OFF (opt-in via /sdq-mesh on)'}`,
    '──────────────────────────────────────────────────────────────────────────────────────────',
    'Subcommands: /sdq mode <guided|studio> · /sdq models [query] · /sdq switch <repo> · /sdq-bench · /sdq-cartridge · /sdq-mesh',
  ].join('\n')
}

function formatStatusMarkdown(health, mode) {
  const telem = health.telemetry ?? {}
  const mesh = health.mesh ?? {}
  const carts = Array.isArray(health.cartridges) ? health.cartridges : []
  const activeCarts = carts.filter(c => Boolean(c.active))
  return [
    `### SDQ-MLX Apple Silicon Engine — ${String(health.chip ?? 'Apple Silicon')} (${String(health.ram_gb ?? '?')} GB)`,
    '',
    `- **Active Local Model**: \`${String(health.active_model ?? DEFAULT_LOCAL_MODEL)}\` (${health.engine_ready ? `loaded · ${String(telem.active_mem_mb ?? 0)} MB GPU RAM` : 'lazy-standby'})`,
    `- **Catalog Preset**: \`${mode}\` · **MLX**: \`v${String(health.mlx_version ?? '?')}\` · **Compiled Blocks**: \`${String(health.compiled_blocks ?? 0)}\``,
    `- **Last Turn Telemetry**: \`${String(telem.tok_per_s ?? 0)} tok/s\` · TTFT \`${String(telem.last_ttft_ms ?? 0)} ms\` · Delta-Prefill reused \`${String(telem.delta_skip_pct ?? 0)}%\` (\`${String(telem.cached_prefix_tokens ?? 0)}\` tokens) · Sharpness \`${String(telem.sharpness ?? 0)}\``,
    `- **5-Slot Pupil Cartridges**: ${activeCarts.map(c => `Slot ${String(c.slot)} *${String(c.name)}* (w=${String(c.weight)})`).join(', ') || 'Slot 0 Base'}`,
    `- **Multi-Mac RDMA Mesh**: \`${mesh.enabled ? `ON (${String(mesh.node_count)} Mac(s), ${String(mesh.pooled_ram_gb)} GB pooled)` : 'OFF (opt-in via /sdq-mesh on)'}\``,
  ].join('\n')
}

export function apply(ctx, config) {
  let runtimeModeOverride = null
  const effectiveMode = () => runtimeModeOverride ?? readSetting(config?.experienceMode, 'guided')
  const gateway = new SdqWorkerGateway(ctx, config)
  gateway.fetchCatalog = async (query = '', signal) => {
    const mode = effectiveMode()
    const qs = new URLSearchParams({ mode })
    if (query.trim()) qs.set('query', query.trim())
    const data = await gateway.requestJson(`/catalog?${qs.toString()}`, signal === undefined ? undefined : { signal })
    for (const m of data.models) {
      gateway.lastKnownCatalog.set(m.id, m)
    }
    return data
  }

  ctx.effect(() => () => {
    gateway.dispose()
  })

  ctx.on('loader/volatile-update', () => {
    runtimeModeOverride = null
    gateway.notifyCatalogChanged()
    void gateway.syncLiveMeshToggle()
  })

  if (readSetting(config?.preloadOnStart, false) || readSetting(config?.bonjourMesh, false)) {
    void gateway.ensureStarted().catch((err) => {
      ctx.logger.warn(`sdq-mlx background warmup failed: ${err instanceof Error ? err.message : String(err)}`)
    })
  }

  const adapter = new SdqMlxLlmAdapter(gateway, config)
  ctx.llm.registerAdapter([PROVIDER_ID], adapter)

  ctx.inject(['commands'], (cmdCtx) => {
    cmdCtx.commands.register({
      name: 'sdq',
      description: 'Inspect or control the local Apple Silicon SDQ-MLX engine, catalog preset, models, benchmarks, cartridges, and RDMA mesh.',
      input: {
        hint: 'status | mode <guided|studio> | models [query] | switch <hf-repo> | bench',
      },
      async handler({ rawInput, signal }) {
        const parts = rawInput.trim().split(/\s+/).filter(Boolean)
        const sub = (parts[0] ?? 'status').toLowerCase()
        const rest = parts.slice(1).join(' ').trim()

        if (sub === 'status') {
          const health = await gateway.requestJson('/health', { signal })
          return {
            kind: 'success',
            text: formatStatusPlain(health, effectiveMode()),
          }
        }

        if (sub === 'mode') {
          const nextMode = rest.toLowerCase()
          if (nextMode !== 'guided' && nextMode !== 'studio') {
            return { kind: 'error', text: 'Usage: /sdq mode <guided|studio>' }
          }
          runtimeModeOverride = nextMode
          const entry = ctx.fiber?.entry
          const editor = ctx.get?.('configEditor')
          if (entry !== undefined && editor !== undefined && typeof editor.edit === 'function') {
            try {
              await editor.edit(entry, prev => ({ ...(prev ?? {}), experienceMode: nextMode }))
            } catch {
              // Keep live in-memory override if profile patch is read-only
            }
          }
          const cat = await gateway.fetchCatalog('', signal)
          gateway.notifyCatalogChanged()
          return {
            kind: 'success',
            text: `Switched SDQ-MLX catalog preset to "${nextMode}" (${cat.models.length} models now visible in /model and the composer picker).`,
          }
        }

        if (sub === 'models' || sub === 'catalog' || sub === 'search') {
          const cat = await gateway.fetchCatalog(rest, signal)
          const lines = [
            `Apple Silicon MLX Catalog (${cat.mode} mode · ${cat.chip} ${cat.ram_gb} GB)`,
            '──────────────────────────────────────────────────────────────────────────────────────────',
            ...cat.models.map(
              m =>
                `• ${m.name.padEnd(44)} [${m.badge_text ?? `${m.ram_gb} GB`}]${m.active ? ' (ACTIVE)' : ''}\n    ${m.id}`,
            ),
          ]
          if (cat.hub_search && cat.hub_search.length > 0) {
            lines.push('', `Live Hugging Face mlx-community matches for "${rest}":`)
            for (const item of cat.hub_search) {
              if (item.error) {
                lines.push(`  ! Hub search warning: ${item.error}`)
              } else {
                lines.push(
                  `  • ${item.id} (${item.created_at ?? '2026'} · ${Number(item.downloads ?? 0).toLocaleString()} downloads${item.cached ? ' · cached' : ''})`,
                )
              }
            }
          }
          lines.push('', 'Tip: Pick any listed model in /model, switch preset via /sdq mode studio, or preload via /sdq switch <repo-id>.')
          return { kind: 'success', text: lines.join('\n') }
        }

        if (sub === 'switch' || sub === 'pull' || sub === 'load') {
          if (!rest) {
            return { kind: 'error', text: 'Usage: /sdq switch <mlx-community/model-repo>' }
          }
          const res = await gateway.requestJson('/switch', {
            method: 'POST',
            body: { model: rest },
            signal,
          })
          gateway.notifyCatalogChanged()
          return {
            kind: 'success',
            text: `Loaded local MLX model ${String(res.model_id)} on Apple Silicon (${String(res.active_mem_mb ?? '?')} MB GPU RAM${res.load_ms ? `, ${String(res.load_ms)} ms` : ''}). Select it under "${PROVIDER_DISPLAY_NAME}" in /model.`,
          }
        }

        if (sub === 'bench') {
          const bench = await gateway.requestJson('/bench', {
            method: 'POST',
            body: {},
            signal,
          })
          return { kind: 'success', text: bench.plain_table ?? bench.markdown }
        }

        return {
          kind: 'error',
          text: `Unknown /sdq subcommand "${sub}". Use: status, mode <guided|studio>, models [query], switch <repo>, or bench.`,
        }
      },
    })

    cmdCtx.commands.register({
      name: 'sdq-bench',
      description: 'Run live Apple Silicon Metal & Pre-Log Linear-STFT microbenchmarks on this Mac.',
      async handler({ signal }) {
        const bench = await gateway.requestJson('/bench', {
          method: 'POST',
          body: {},
          signal,
        })
        return { kind: 'success', text: bench.plain_table ?? bench.markdown }
      },
    })

    cmdCtx.commands.register({
      name: 'sdq-cartridge',
      description: 'List, distill (O(1)-depth INT4 SDQ), or blend 5-slot Continuous Pupil LoRA Memory Cartridges.',
      input: {
        hint: 'list | distill [workspace-path] | blend <w0 w1 w2 w3 w4>',
      },
      async handler({ rawInput, signal }) {
        const parts = rawInput.trim().split(/\s+/).filter(Boolean)
        const action = (parts[0] ?? 'list').toLowerCase()

        if (action === 'list') {
          const res = await gateway.requestJson('/cartridges', { signal })
          const rows = res.cartridges.map(
            c =>
              `• Slot ${String(c.slot)}  ${String(c.name).padEnd(24)} weight=${String(c.weight).padEnd(6)} ${c.trained ? `trained (${String(c.size_kb)} KB · loss=${String(c.loss)})` : 'dormant (B=0)'}`,
          )
          return {
            kind: 'success',
            text: ['5-Slot Continuous "Pupil" LoRA Cartridge Bank', '──────────────────────────────────────────────────────────────────────────', ...rows].join('\n'),
          }
        }

        if (action === 'distill') {
          const targetPath = parts.slice(1).join(' ').trim() || process.cwd()
          const res = await gateway.requestJson('/cartridges/distill', {
            method: 'POST',
            body: { path: targetPath, steps: 6 },
            signal,
          })
          return {
            kind: 'success',
            text: [
              `Distilled Workspace Memory Cartridge -> Slot ${String(res.slot)}`,
              '──────────────────────────────────────────────────────────────────────────',
              `Artifact         : ${String(res.path)} (${String(res.size_kb)} KB)`,
              `SDQ O(1) Loss    : ${String(res.initial_loss)} -> ${String(res.final_loss)} in ${String(res.elapsed_ms)} ms`,
              `Peak Step Memory : +${String(res.peak_delta_mb)} MB (Mahalanobis z=${String(res.mahalanobis_z)})`,
            ].join('\n'),
          }
        }

        if (action === 'blend') {
          const weights = parts.slice(1).map(Number).filter(n => Number.isFinite(n))
          if (weights.length === 0) {
            return { kind: 'error', text: 'Usage: /sdq-cartridge blend <w0> [w1] [w2] [w3] [w4]' }
          }
          const res = await gateway.requestJson('/cartridges/blend', {
            method: 'POST',
            body: { weights },
            signal,
          })
          return {
            kind: 'success',
            text: `Updated single-W0-read 5-slot Continuous Pupil LoRA mixture weights: [${res.weights.join(', ')}].`,
          }
        }

        return {
          kind: 'error',
          text: `Unknown /sdq-cartridge action "${action}". Use: list, distill [path], or blend <w0..w4>.`,
        }
      },
    })

    cmdCtx.commands.register({
      name: 'sdq-mesh',
      description: 'Inspect or toggle Multi-Mac Bonjour (_alloy-mlx._tcp) & Thunderbolt Bridge RDMA memory pooling.',
      input: {
        hint: 'status | on | off | pair <peer-ip>',
      },
      async handler({ rawInput, signal }) {
        const parts = rawInput.trim().split(/\s+/).filter(Boolean)
        const action = (parts[0] ?? 'status').toLowerCase()
        const peer = parts[1]?.trim()

        const res = await gateway.requestJson('/mesh', {
          method: 'POST',
          body: { action, ...(peer === undefined ? {} : { peer }) },
          signal,
        })
        gateway.notifyCatalogChanged()
        const nodes = Array.isArray(res.nodes) ? res.nodes : []
        const lines = [
          `Multi-Mac RDMA Compute Mesh — ${res.enabled ? 'ENABLED' : 'DISABLED (Zero-Socket Idle)'}`,
          '──────────────────────────────────────────────────────────────────────────',
          `Bonjour Service : ${String(res.bonjour_service)}`,
          `Pooled Memory   : ${String(res.pooled_ram_gb)} GB across ${String(res.node_count)} Mac(s)`,
          ...(res.hostfile_path ? [`Hostfile        : ${String(res.hostfile_path)}`] : []),
          '',
          ...nodes.map(
            n =>
              `• ${String(n.name)} (${String(n.ip)}) — ${String(n.chip)} · ${String(n.ram_gb)} GB · ${String(n.role)} · ${String(n.transport)}`,
          ),
        ]
        return { kind: 'success', text: lines.join('\n') }
      },
    })

    cmdCtx.commands.register({
      name: 'sdq-engram',
      description: 'Run the live SDQ Split-Residual Engram / PLE (2.45-bit RAM + Gate-Filtered F_NOCACHE NVMe SSD) benchmark.',
      async handler({ signal }) {
        const res = await gateway.requestJson('/engram/bench', {
          method: 'POST',
          body: {},
          signal,
        })
        return { kind: 'success', text: String(res.plain_table ?? JSON.stringify(res, null, 2)) }
      },
    })

    cmdCtx.commands.register({
      name: 'sdq-report',
      description: 'Generate a 100%-offline, zero-network, PII-scrubbed hardware & bug report to inspect and paste on GitHub or r/LocalLLaMA.',
      input: {
        hint: '[tell the author what worked, broke, or what Mac / cluster hardware you tested]',
      },
      async handler({ rawInput, signal }) {
        const res = await gateway.requestJson('/report', {
          method: 'POST',
          body: { note: rawInput.trim() },
          signal,
        })
        return { kind: 'success', text: String(res.plain_report ?? res.markdown ?? '') }
      },
    })
  })

  ctx.inject(['tools'], (toolCtx) => {
    toolCtx.tools.register(
      defineTool({
        name: 'sdq_generate_offline_report',
        description:
          'Generate a 100%-offline, zero-network, PII-scrubbed hardware & bug report Markdown block (zero telemetry; user inspects and copies manually).',
        parameters: {
          note: {
            type: 'string',
            description: 'Optional user description of what worked, failed, or which Mac / multi-Mac setup was tested.',
          },
        },
        output: {
          schema: {
            type: 'object',
            additionalProperties: true,
            properties: {
              network_calls_made: { type: 'number', required: true },
              chip: { type: 'string', required: true },
              ram_gb: { type: 'number', required: true },
              markdown: { type: 'string', required: true },
            },
          },
          render: (_args, value) => [{ type: 'text', text: value.markdown }],
        },
        async execute(args, exec) {
          const res = await gateway.requestJson('/report', {
            method: 'POST',
            body: { note: args.note ?? '' },
            signal: exec.signal,
          })
          return {
            network_calls_made: Number(res.network_calls_made ?? 0),
            chip: String(res.chip ?? 'Apple Silicon'),
            ram_gb: Number(res.ram_gb ?? 16),
            markdown: String(res.markdown ?? ''),
          }
        },
      }),
    )
    toolCtx.tools.register(
      defineTool({
        name: 'sdq_apple_silicon_status',
        description:
          'Inspect local Apple Silicon Unified Memory, active SDQ-MLX model, Delta-Prefill cache reuse telemetry, 5-slot LoRA cartridges, and Multi-Mac RDMA mesh nodes.',
        parameters: {},
        output: {
          schema: {
            type: 'object',
            additionalProperties: true,
            properties: {
              chip: { type: 'string', required: true },
              ram_gb: { type: 'number', required: true },
              active_model: { type: 'string', required: true },
              engine_ready: { type: 'boolean', required: true },
              summary_markdown: { type: 'string', required: true },
            },
          },
          render: (_args, value) => [{ type: 'text', text: value.summary_markdown }],
        },
        async execute(_args, exec) {
          const health = await gateway.requestJson('/health', {
            signal: exec.signal,
          })
          return {
            chip: String(health.chip ?? 'Apple Silicon'),
            ram_gb: Number(health.ram_gb ?? 16),
            active_model: String(health.active_model ?? DEFAULT_LOCAL_MODEL),
            engine_ready: Boolean(health.engine_ready),
            summary_markdown: formatStatusMarkdown(health, readSetting(config?.experienceMode, 'guided')),
          }
        },
      }),
    )

    toolCtx.tools.register(
      defineTool({
        name: 'sdq_run_benchmarks',
        description:
          'Run live reproducible Apple Silicon Metal (Matrix Crossover, Group-64 Zero-Skip Q4 GEMV, 3-Slice Outlier-Free INT8) and Pre-Log Linear-STFT audio benchmarks on this Mac.',
        parameters: {},
        output: {
          schema: {
            type: 'object',
            additionalProperties: true,
            properties: {
              chip: { type: 'string', required: true },
              zero_skip_speedup_x: { type: 'number', required: true },
              audio_snr_gain_db: { type: 'number', required: true },
              markdown: { type: 'string', required: true },
            },
          },
          render: (_args, value) => [{ type: 'text', text: value.markdown }],
        },
        async execute(_args, exec) {
          const bench = await gateway.requestJson('/bench', {
            method: 'POST',
            body: {},
            signal: exec.signal,
          })
          return {
            chip: bench.chip,
            zero_skip_speedup_x: Number(bench.zero_skip_gemv.speedup_x),
            audio_snr_gain_db: Number(bench.pre_log_audio.snr_gain_db),
            markdown: bench.markdown,
          }
        },
      }),
    )

    toolCtx.tools.register(
      defineTool({
        name: 'sdq_distill_cartridge',
        description:
          'Distill a workspace directory or file into a hot-swappable .safetensors LoRA Memory Cartridge on Apple Silicon using O(1)-depth INT4 Split-Displacement Quantization (SDQ).',
        parameters: {
          path: {
            type: 'string',
            required: true,
            description: 'Workspace directory or file path to distill into a local LoRA cartridge.',
          },
          steps: {
            type: 'number',
            description: 'Number of SDQ optimization steps (1 to 24, default 6).',
          },
          name: {
            type: 'string',
            description: 'Optional human-readable label for the distilled cartridge.',
          },
        },
        output: {
          schema: {
            type: 'object',
            additionalProperties: true,
            properties: {
              slot: { type: 'number', required: true },
              path: { type: 'string', required: true },
              size_kb: { type: 'number', required: true },
              initial_loss: { type: 'number', required: true },
              final_loss: { type: 'number', required: true },
              peak_delta_mb: { type: 'number', required: true },
            },
          },
          render: (_args, value) => [
            {
              type: 'text',
              text: `Distilled Memory Cartridge into Slot ${value.slot}: ${value.path} (${value.size_kb} KB, loss ${value.initial_loss} -> ${value.final_loss}, peak delta +${value.peak_delta_mb} MB).`,
            },
          ],
        },
        async execute(args, exec) {
          const res = await gateway.requestJson('/cartridges/distill', {
            method: 'POST',
            body: {
              path: args.path,
              steps: args.steps ?? 6,
              ...(args.name === undefined ? {} : { name: args.name }),
            },
            signal: exec.signal,
          })
          return {
            slot: res.slot,
            path: res.path,
            size_kb: res.size_kb,
            initial_loss: res.initial_loss,
            final_loss: res.final_loss,
            peak_delta_mb: res.peak_delta_mb,
          }
        },
      }),
    )
  })
}

export default {
  name,
  inject,
  Config,
  apply,
}
