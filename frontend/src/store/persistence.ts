import type { GraphDocument } from '../types/graph';
import type { GraphStore } from './graphStore';
import { parseDocument, serializeDocument } from '../graph/serialization';

const STORAGE_KEY = 'torchflow-studio.graph.v1';
export const BACKUP_KEY = `${STORAGE_KEY}.backup`;

export type StoredGraph =
  | { status: 'empty' }
  | { status: 'ok'; document: GraphDocument }
  /** `backupKey` is null when the rejected graph could not be copied. */
  | { status: 'invalid'; error: string; backupKey: string | null };

/** Persists the graph so it is restored on the next page load. */
export function saveToLocalStorage(document: GraphDocument): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, serializeDocument(document));
  } catch {
    // Storage can be unavailable (private mode, quota). Autosave is best-effort.
  }
}

/**
 * Reads the autosaved graph. A graph this build rejects is copied to a
 * backup key first, because the next autosave overwrites the original.
 */
export function loadFromLocalStorage(): StoredGraph {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return { status: 'empty' };
    const result = parseDocument(raw);
    if (result.ok) return { status: 'ok', document: result.document };
    return { status: 'invalid', error: result.error, backupKey: backUp(raw) };
  } catch {
    return { status: 'empty' };
  }
}

/** Returns the key that holds `raw`. Earlier backups are never overwritten. */
function backUp(raw: string): string | null {
  try {
    let key = BACKUP_KEY;
    for (let copy = 2; ; copy += 1) {
      const existing = window.localStorage.getItem(key);
      if (existing === raw) return key;
      if (existing === null) break;
      key = `${BACKUP_KEY}.${copy}`;
    }
    window.localStorage.setItem(key, raw);
    return key;
  } catch {
    return null;
  }
}

/**
 * Opens the previous session. Returns whether autosave may run: it must not
 * when it would overwrite the only copy of a graph this build cannot open.
 */
export function restoreSession({
  loadDocument,
  notify,
}: Pick<GraphStore, 'loadDocument' | 'notify'>): boolean {
  const stored = loadFromLocalStorage();
  if (stored.status === 'ok') loadDocument(stored.document, { silent: true });
  if (stored.status !== 'invalid') return true;
  const outcome = stored.backupKey
    ? `A backup was kept in localStorage as "${stored.backupKey}".`
    : 'It could not be backed up, so autosave is off to keep it.';
  notify({
    kind: 'error',
    message: `Saved graph could not be opened: ${stored.error} ${outcome}`,
  });
  return stored.backupKey !== null;
}

export function clearLocalStorage(): void {
  try {
    window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    // ignore
  }
}

export function suggestFilename(graphName: string): string {
  const base =
    graphName
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'graph';
  return `${base}.torchflow.json`;
}

export function downloadGraphJson(
  filename: string,
  graph: GraphDocument,
): void {
  downloadJson(filename, serializeDocument(graph));
}

/** Downloads the autosaved text as it is, even when this build cannot open it. */
export function downloadSavedSession(): void {
  const raw = window.localStorage.getItem(STORAGE_KEY) ?? '';
  downloadJson('saved-session.torchflow.json', raw);
}

function downloadJson(filename: string, json: string): void {
  const blob = new Blob([json], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = 'noopener';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

export function readFileAsText(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ''));
    reader.onerror = () => reject(new Error('Could not read the selected file.'));
    reader.readAsText(file);
  });
}
