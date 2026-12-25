import { isRecord } from '../graph/serialization';
import type { GraphDocument } from '../types/graph';

const API_BASE = (
  (import.meta.env.VITE_API_URL as string | undefined) ?? 'http://localhost:8000'
).replace(/\/$/, '');

const REQUEST_TIMEOUT_MS = 15_000;

export type ValidationIssueDto = {
  code: string;
  message: string;
  nodeId?: string;
  edgeId?: string;
};

export type ValidateResponseDto = {
  valid: boolean;
  errors: ValidationIssueDto[];
  shapes: Record<string, number[]>;
  nodeErrors: Record<string, string>;
};

export type GenerateResponseDto = {
  valid: boolean;
  errors: ValidationIssueDto[];
  code: string | null;
  className: string | null;
};

function isResult(data: unknown): data is Record<string, unknown> {
  return isRecord(data) && typeof data.valid === 'boolean' && Array.isArray(data.errors);
}

function isValidateResponse(data: unknown): data is ValidateResponseDto {
  return (
    isResult(data) &&
    isRecord(data.shapes) &&
    Object.values(data.shapes).every(Array.isArray) &&
    isRecord(data.nodeErrors)
  );
}

function isGenerateResponse(data: unknown): data is GenerateResponseDto {
  return isResult(data) && (typeof data.code === 'string' || data.code === null);
}

/** FastAPI sends `detail` as text or as a list of `{ loc, msg }` items. */
function describeDetail(data: unknown): string | null {
  const detail = isRecord(data) ? data.detail : null;
  if (typeof detail === 'string') return detail;
  if (!Array.isArray(detail)) return null;
  const issues = detail.filter(isRecord).map(({ loc, msg }) =>
    Array.isArray(loc) ? `${loc.join('.')}: ${String(msg)}` : String(msg),
  );
  return issues.length > 0 ? issues.join('; ') : null;
}

async function postJson<T>(
  path: string,
  body: unknown,
  isExpected: (data: unknown) => data is T,
): Promise<T> {
  const signal = AbortSignal.timeout(REQUEST_TIMEOUT_MS);
  let response: Response;
  let text: string;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    });
    text = await response.text();
  } catch (error) {
    if (signal.aborted) {
      throw new Error(
        `The backend at ${API_BASE} did not answer in ${REQUEST_TIMEOUT_MS / 1000} s.`,
      );
    }
    throw new Error(
      `Backend unreachable at ${API_BASE}. Is the FastAPI server running? (${
        error instanceof Error ? error.message : String(error)
      })`,
    );
  }

  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    data = null;
  }

  if (!response.ok) {
    const message =
      describeDetail(data) ?? `${response.status} ${response.statusText}`;
    throw new Error(`Backend rejected the request: ${message}`);
  }

  if (!isExpected(data)) {
    throw new Error(`The backend at ${API_BASE} sent an unexpected response.`);
  }

  return data;
}

export function validateGraph(
  document: GraphDocument,
): Promise<ValidateResponseDto> {
  return postJson('/api/validate', { document }, isValidateResponse);
}

export function generateModel(
  document: GraphDocument,
  className = 'TorchFlowModel',
): Promise<GenerateResponseDto> {
  return postJson('/api/generate', { document, className }, isGenerateResponse);
}

export async function checkHealth(): Promise<{ status: string; version: string }> {
  const response = await fetch(`${API_BASE}/api/health`);
  if (!response.ok) throw new Error(`Health check failed: ${response.status}`);
  return (await response.json()) as { status: string; version: string };
}
