import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { EXAMPLES } from '../graph/examples';
import {
  BACKUP_KEY,
  downloadSavedSession,
  loadFromLocalStorage,
  restoreSession,
  saveToLocalStorage,
} from './persistence';

const STORAGE_KEY = 'torchflow-studio.graph.v1';
const document = EXAMPLES[0].document;

let entries: Map<string, string>;

beforeEach(() => {
  entries = new Map();
  vi.stubGlobal('window', {
    localStorage: {
      getItem: (key: string) => entries.get(key) ?? null,
      setItem: (key: string, value: string) => void entries.set(key, value),
    },
  });
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('loadFromLocalStorage', () => {
  it('reports an empty store', () => {
    expect(loadFromLocalStorage()).toEqual({ status: 'empty' });
  });

  it('restores what was saved', () => {
    saveToLocalStorage(document);
    expect(loadFromLocalStorage()).toEqual({ status: 'ok', document });
    expect(entries.has(BACKUP_KEY)).toBe(false);
  });

  it.each([
    ['a newer schema', { ...document, schemaVersion: 2 }, /schemaVersion 2/],
    [
      'an unknown node type',
      { ...document, nodes: [{ ...document.nodes[0], type: 'conv9d' }], edges: [] },
      /"conv9d" is not supported/,
    ],
    [
      'a size above the current limit',
      {
        ...document,
        nodes: [{ ...document.nodes[0], params: { features: 3_000_000_000 } }],
        edges: [],
      },
      /features must be <= 2147483647/,
    ],
  ])('backs up a graph rejected for %s', (_, saved, reason) => {
    const raw = JSON.stringify(saved);
    entries.set(STORAGE_KEY, raw);

    const result = loadFromLocalStorage();

    expect(result).toMatchObject({ status: 'invalid', backupKey: BACKUP_KEY });
    expect(result.status === 'invalid' && result.error).toMatch(reason);
    saveToLocalStorage(document);
    expect(entries.get(BACKUP_KEY)).toBe(raw);
  });

  it('keeps the first backup when a second graph is rejected', () => {
    const reject = (raw: string) => {
      entries.set(STORAGE_KEY, raw);
      const result = loadFromLocalStorage();
      return result.status === 'invalid' ? result.backupKey : undefined;
    };
    const first = reject('{ first');
    const second = reject('{ second');

    expect(first).toBe(BACKUP_KEY);
    expect(entries.get(first!)).toBe('{ first');
    expect(entries.get(second!)).toBe('{ second');

    const size = entries.size;
    expect(reject('{ second')).toBe(second); // a reload does not pile up copies
    expect(entries.size).toBe(size);
  });

  it('reports when the rejected graph could not be backed up', () => {
    entries.set(STORAGE_KEY, '{ truncated');
    vi.spyOn(window.localStorage, 'setItem').mockImplementation(() => {
      throw new Error('QuotaExceededError');
    });
    expect(loadFromLocalStorage()).toMatchObject({
      status: 'invalid',
      backupKey: null,
    });
  });

  it('treats unavailable storage as empty', () => {
    vi.spyOn(window.localStorage, 'getItem').mockImplementation(() => {
      throw new Error('SecurityError');
    });
    expect(loadFromLocalStorage()).toEqual({ status: 'empty' });
  });
});

describe('restoreSession', () => {
  const run = () => {
    const actions = { loadDocument: vi.fn(), notify: vi.fn() };
    return { ...actions, autosave: restoreSession(actions) };
  };

  it('opens the saved graph', () => {
    saveToLocalStorage(document);
    const { autosave, loadDocument, notify } = run();
    expect(autosave).toBe(true);
    expect(loadDocument).toHaveBeenCalledWith(document, { silent: true });
    expect(notify).not.toHaveBeenCalled();
  });

  it('names the backup of a graph it cannot open', () => {
    entries.set(STORAGE_KEY, '{ truncated');
    const { autosave, loadDocument, notify } = run();
    expect(autosave).toBe(true);
    expect(loadDocument).not.toHaveBeenCalled();
    expect(notify.mock.calls[0][0]).toMatchObject({
      kind: 'error', message: expect.stringContaining(`"${BACKUP_KEY}"`),
    });
  });

  it('names the key of a second backup', () => {
    entries.set(BACKUP_KEY, '{ earlier');
    entries.set(STORAGE_KEY, '{ truncated');
    expect(run().notify.mock.calls[0][0].message).toContain(`"${BACKUP_KEY}.2"`);
  });

  it('keeps autosave off when the only copy could not be backed up', () => {
    entries.set(STORAGE_KEY, '{ truncated');
    vi.spyOn(window.localStorage, 'setItem').mockImplementation(() => {
      throw new Error('QuotaExceededError');
    });
    const { autosave, notify } = run();
    expect(autosave).toBe(false);
    expect(notify.mock.calls[0][0].message).toContain('autosave is off');
  });
});

it('downloads a saved graph that cannot be opened exactly as it is stored', async () => {
  entries.set(STORAGE_KEY, '{ truncated');
  const anchor = { click: vi.fn(), remove: vi.fn(), download: '' };
  vi.stubGlobal('document', { createElement: () => anchor, body: { appendChild: vi.fn() } });
  Object.assign(window, { setTimeout: vi.fn() });
  const createObjectURL = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:x');

  downloadSavedSession();

  expect(await (createObjectURL.mock.calls[0][0] as Blob).text()).toBe('{ truncated');
  expect(anchor.download).toMatch(/\.json$/);
  expect(anchor.click).toHaveBeenCalledTimes(1);
  expect(entries.get(STORAGE_KEY)).toBe('{ truncated');
});
