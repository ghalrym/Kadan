import {
  downloadModelV1ModelsModelIdDownloadPost,
  listModelsV1ModelsGet,
  updateSettings,
} from './generated/sdk.gen'
import type { CheckpointStatus } from './generated/types.gen'
import { capabilities, type Capability } from '../data/models'
import { ApiError } from '../../kadan/api'
import { PlainError } from '../../kadan/problem'

export type { CheckpointStatus }
export type LlmModelId =
  | 'inkling-2-mini-iq4-nl'
  | 'inkling-2-mini-q8-0'
  | 'inkling-2-mini-abliterated-iq4-nl'
  | 'inkling-2-mini-abliterated-q8-0'
  | 'qwen4-35b-q2-engram-q4'
  | 'qwen4-35b-q2-engram-q8'
  | 'qwen4-35b-q4-engram-q4'
  | 'qwen4-35b-q4-engram-q8'
  | 'qwen4-35b-q8-engram-q4'
  | 'qwen4-35b-q8-engram-q8'
export type LlmFamily = 'inkling-2-mini' | 'qwen4-35b'
export type LlmQuant = 'q4' | 'q8'
export type Qwen4Size = 'q2' | 'q4' | 'q8'
export type Qwen4MemoryDetail = 'q4' | 'q8'

export function isQwen4ModelId(modelId: string | null | undefined): boolean {
  return typeof modelId === 'string' && modelId.startsWith('qwen4-35b-')
}

export function llmFamily(modelId: string | null | undefined): LlmFamily {
  return isQwen4ModelId(modelId) ? 'qwen4-35b' : 'inkling-2-mini'
}

export function llmVariantParts(modelId: string): { quant: LlmQuant; abliterated: boolean } {
  return {
    quant: modelId.endsWith('-q8-0') ? 'q8' : 'q4',
    abliterated: modelId.includes('-abliterated-'),
  }
}

export function llmModelId(quant: LlmQuant, abliterated: boolean): LlmModelId {
  if (quant === 'q8') {
    return abliterated ? 'inkling-2-mini-abliterated-q8-0' : 'inkling-2-mini-q8-0'
  }
  return abliterated ? 'inkling-2-mini-abliterated-iq4-nl' : 'inkling-2-mini-iq4-nl'
}

export function qwen4Parts(modelId: string): { size: Qwen4Size; memoryDetail: Qwen4MemoryDetail } {
  const size: Qwen4Size = modelId.includes('-q2-')
    ? 'q2'
    : modelId.includes('-q8-')
      ? 'q8'
      : 'q4'
  const memoryDetail: Qwen4MemoryDetail = modelId.endsWith('-engram-q8') ? 'q8' : 'q4'
  return { size, memoryDetail }
}

export function qwen4ModelId(size: Qwen4Size, memoryDetail: Qwen4MemoryDetail): LlmModelId {
  return `qwen4-35b-${size}-engram-${memoryDetail}`
}

export function remainingDownloadBytes(model: CheckpointStatus | null): number {
  if (!model || model.status === 'complete') return 0
  if (typeof model.remaining_download_bytes === 'number') return model.remaining_download_bytes
  return model.total_bytes || model.estimated_bytes
}
export type DownloadState =
  | 'unavailable'
  | 'not_downloaded'
  | 'queued'
  | 'downloading'
  | 'complete'
  | 'failed'

/** One capability and its checkpoint; null while the worker does not report it. */
export interface CapabilityModel {
  capability: Capability
  model: CheckpointStatus | null
}

/** Hikari's API is served under /hikari; generated paths start at /v1. */
const HIKARI_BASE_URL = '/hikari'

/**
 * Turn a missing or rejected response into an actionable Settings error,
 * preferring the API's own detail.
 */
function settingsError(response: Response | undefined, error: unknown): Error {
  const detail = (error as { detail?: unknown } | undefined)?.detail
  if (!response) return new ApiError(typeof detail === 'string' ? detail : 'Cannot reach the settings API', 0, 'network')
  if (response.ok) return new ApiError('Unexpected response from the AI models service', response.status)
  return new ApiError(typeof detail === 'string' ? detail : `Settings request failed (HTTP ${response.status})`, response.status)
}

/** Pair each capability with its checkpoint from a model snapshot. */
export function capabilityModels(
  models: CheckpointStatus[],
  selectedModelId?: string | null,
): CapabilityModel[] {
  return capabilities.map((capability) => ({
    capability,
    model:
      'kind' in capability
        ? (models.find((model) => model.id === selectedModelId) ??
          models.find((model) => model.kind === capability.kind) ??
          null)
        : (models.find((model) => model.id === capability.id) ?? null),
  }))
}

/** Read each capability's checkpoint and download state. */
export async function fetchModels(
  signal: AbortSignal,
  baseUrl: string = HIKARI_BASE_URL,
): Promise<CapabilityModel[]> {
  const result = await listModelsV1ModelsGet({ baseUrl, signal })
  if (!result.response?.ok || !Array.isArray(result.data?.models)) throw settingsError(result.response, result.error)
  return capabilityModels(result.data.models, result.data.selected_model_id)
}

/** Switch the active local language model (Inkling 2 Mini or Qwen 4 35B variant). */
export async function updateLlmModel(
  modelId: LlmModelId,
  signal: AbortSignal,
  baseUrl: string = HIKARI_BASE_URL,
): Promise<CapabilityModel[]> {
  const result = await updateSettings({ baseUrl, body: { llm_model: modelId }, signal })
  if (!result.response?.ok || !Array.isArray(result.data?.models)) throw settingsError(result.response, result.error)
  return capabilityModels(result.data.models, result.data.defaults?.llm)
}

/**
 * Queue the selected incomplete, idle checkpoints in order. The caller has shown the
 * license notices and obtained explicit acknowledgement.
 */
export async function downloadModels(
  rows: CapabilityModel[],
  acknowledged: boolean,
  signal: AbortSignal,
  baseUrl: string = HIKARI_BASE_URL,
): Promise<CapabilityModel[]> {
  if (!acknowledged) throw new PlainError('Review and acknowledge the model licenses before downloading.')
  let current = rows
  for (const { model } of rows) {
    if (!model || !canDownload(model)) continue
    const result = await downloadModelV1ModelsModelIdDownloadPost({
      baseUrl, path: { model_id: model.id }, body: { license_acknowledged: true }, signal,
    })
    if (!result.response?.ok || !Array.isArray(result.data?.models)) throw settingsError(result.response, result.error)
    current = capabilityModels(result.data.models, result.data.selected_model_id)
  }
  return current
}

/**
 * A queued download has no observed size yet; cancelling still occupies the
 * queue until the worker confirms.
 */
export function downloadState(model: CheckpointStatus | null): DownloadState {
  if (!model) return 'unavailable'
  if (model.status === 'complete') return 'complete'
  if (model.status === 'failed' || model.status === 'cancelled') return 'failed'
  if (model.status === 'not_downloaded') return 'not_downloaded'
  return model.total_bytes > 0 ? 'downloading' : 'queued'
}

function canDownload(model: CheckpointStatus): boolean {
  const state = downloadState(model)
  return state === 'not_downloaded' || state === 'failed'
}

/** Reported checkpoints, deduplicated when capabilities share one. */
function reported(rows: CapabilityModel[]): CheckpointStatus[] {
  const models = new Map<string, CheckpointStatus>()
  for (const { model } of rows) if (model) models.set(model.id, model)
  return [...models.values()]
}

export function modelsDownloading(rows: CapabilityModel[]): boolean {
  return reported(rows).some((model) => {
    const state = downloadState(model)
    return state === 'queued' || state === 'downloading'
  })
}

export function modelsCanDownload(rows: CapabilityModel[]): boolean {
  return reported(rows).some(canDownload)
}

export function modelsComplete(rows: CapabilityModel[]): boolean {
  return rows.every(({ model }) => model?.status === 'complete')
}

/**
 * Overall progress in percent, weighting each checkpoint by its catalog
 * estimate until the worker reports the exact size.
 */
export function modelsProgress(rows: CapabilityModel[]): number {
  let done = 0
  let total = 0
  for (const model of reported(rows)) {
    const size = model.total_bytes || model.estimated_bytes
    total += size
    done += model.status === 'complete' ? size : Math.min(model.downloaded_bytes, size)
  }
  return total ? Math.floor((done / total) * 100) : 0
}

/** License notices the user must read before downloads start. */
export function licenseNotices(rows: CapabilityModel[]): CheckpointStatus[] {
  return reported(rows).filter((model) => model.license_notice && model.status !== 'complete')
}
