import { afterEach, describe, expect, it, vi } from 'vitest';
import { EXAMPLES } from '../graph/examples';
import { generateModel, validateGraph } from './client';

const document = EXAMPLES[0].document;

function respondWith(body: unknown, init?: ResponseInit) {
  vi.stubGlobal('fetch', vi.fn(async () => Response.json(body, init)));
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('backend requests', () => {
  it('returns a well-formed answer', async () => {
    const answer = { valid: true, errors: [], shapes: { a: [10] }, nodeErrors: {} };
    respondWith(answer);
    await expect(validateGraph(document)).resolves.toEqual(answer);
  });

  it.each(['the response', 'the response body'])('gives up when %s never arrives', async (stage) => {
    const controller = new AbortController();
    const timeout = vi.spyOn(AbortSignal, 'timeout').mockReturnValue(controller.signal);
    vi.stubGlobal('fetch', vi.fn(async (_url: string, init: RequestInit) => {
      const hang = new Promise<never>((_, reject) => {
        init.signal?.addEventListener('abort', () => reject(init.signal?.reason));
      });
      return stage === 'the response'
        ? hang
        : { ok: true, status: 200, json: () => hang, text: () => hang };
    }));

    const pending = validateGraph(document);
    setTimeout(() => controller.abort(new DOMException('Timed out', 'TimeoutError')));

    await expect(pending).rejects.toThrow(/did not answer in 15 s/);
    expect(timeout).toHaveBeenCalledWith(15_000);
  });

  it('reports an unreachable backend', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch'); }));
    await expect(validateGraph(document)).rejects.toThrow(/Backend unreachable.*Failed to fetch/);
  });

  it('turns FastAPI 422 details into readable text', async () => {
    respondWith(
      {
        detail: [
          { type: 'missing', loc: ['body', 'document', 'nodes', 0, 'id'], msg: 'Field required' },
          { type: 'value_error', loc: ['body', 'className'], msg: 'Bad name' },
        ],
      },
      { status: 422 },
    );
    await expect(generateModel(document)).rejects.toThrow(
      'Backend rejected the request: body.document.nodes.0.id: Field required; body.className: Bad name',
    );
  });

  it('passes a plain text detail through', async () => {
    respondWith({ detail: 'Too many nodes.' }, { status: 422 });
    await expect(validateGraph(document)).rejects.toThrow(
      /^Backend rejected the request: Too many nodes\.$/,
    );
  });

  it('falls back to the HTTP status when there is no detail', async () => {
    vi.stubGlobal('fetch', vi.fn(async () =>
      new Response('<html>', { status: 502, statusText: 'Bad Gateway' }),
    ));
    await expect(validateGraph(document)).rejects.toThrow(
      'Backend rejected the request: 502 Bad Gateway',
    );
  });

  it.each([
    ['an empty object', {}],
    ['null', null],
    ['shapes that are not lists', { valid: true, errors: [], shapes: { a: 1 }, nodeErrors: {} }],
    ['no node errors', { valid: false, errors: [], shapes: {} }],
  ])('refuses a validation answer with %s', async (_, body) => {
    respondWith(body);
    await expect(validateGraph(document)).rejects.toThrow(/unexpected response/);
  });

  it('refuses a generation answer without code or with an HTML page', async () => {
    respondWith({ valid: true, errors: [], className: 'Net' });
    await expect(generateModel(document)).rejects.toThrow(/unexpected response/);
    vi.stubGlobal('fetch', vi.fn(async () => new Response('<!doctype html>')));
    await expect(generateModel(document)).rejects.toThrow(/unexpected response/);
  });
});
