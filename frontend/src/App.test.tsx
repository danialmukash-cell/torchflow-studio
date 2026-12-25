/**
 * There is no DOM in this suite. Components render on the server, and their
 * handlers are called through the element tree.
 */
import type { ReactElement, ReactNode } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { ReactFlow, ReactFlowProvider, type Edge, type NodeChange } from '@xyflow/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App from './App';
import { AutosaveOffBar } from './components/AutosaveOffBar';
import { GraphCanvas } from './components/GraphCanvas';
import { Inspector } from './components/Inspector';
import type { LayerFlowNode } from './components/LayerNode';
import { NoticeBanner } from './components/NoticeBanner';
import { Toolbar } from './components/Toolbar';
import { EXAMPLES } from './graph/examples';
import { serializeDocument } from './graph/serialization';
import { useGraphStore, type GraphStore } from './store/graphStore';

// On the server the real hook returns the initial state instead of the live one.
vi.mock('./store/graphStore', async (importOriginal) => {
  const { useGraphStore: store } = await importOriginal<typeof import('./store/graphStore')>();
  const useLiveState = <T,>(selector: (state: GraphStore) => T) => selector(store.getState());
  return { useGraphStore: Object.assign(useLiveState, store) };
});

vi.mock('./store/persistence', async (importOriginal) => ({
  ...(await importOriginal<typeof import('./store/persistence')>()),
  readFileAsText: (file: File) => file.text(),
}));

type Props = Record<string, any>;
type Element = ReactElement<Props>;

/**
 * Returns the element tree of `component`. `act` runs once during rendering,
 * so the tree reflects the state updates it makes.
 */
function renderTree(component: () => ReactNode, act?: (tree: ReactNode) => void): ReactNode {
  let tree: ReactNode;
  let pending = act;
  function Probe() {
    tree = component();
    const run = pending;
    pending = undefined;
    run?.(tree);
    return null;
  }
  renderToStaticMarkup(<ReactFlowProvider><Probe /></ReactFlowProvider>);
  return tree;
}

function find(node: ReactNode, matches: (element: Element) => boolean): Element {
  const queue = [node];
  while (queue.length > 0) {
    const current = queue.shift();
    if (Array.isArray(current)) queue.push(...(current as ReactNode[]));
    else if (current && typeof current === 'object' && 'props' in current) {
      const element = current as Element;
      if (matches(element)) return element;
      queue.push(element.props.children as ReactNode);
    }
  }
  throw new Error('No matching element.');
}

const store = () => useGraphStore.getState();

beforeEach(() => {
  useGraphStore.setState(useGraphStore.getInitialState(), true);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('canvas', () => {
  const canvas = (GraphCanvas() as Element).props.children.type as () => ReactNode;
  const flow = (tree: ReactNode) => find(tree, (element) => element.type === ReactFlow);
  const change = (changes: NodeChange<LayerFlowNode>[]) => (tree: ReactNode) =>
    flow(tree).props.onNodesChange(changes);

  beforeEach(() => store().loadExample('mlp-classifier'));

  it('draws every node in the minimap once React Flow has measured it', () => {
    const measure = store().nodes.map(({ id }) => ({
      id, type: 'dimensions' as const, dimensions: { width: 176, height: 60 },
    }));
    const markup = renderToStaticMarkup(flow(renderTree(canvas, change(measure))));
    expect(markup.match(/class="react-flow__minimap-node/g)).toHaveLength(8);
  });

  it('follows the selection React Flow makes from the keyboard', () => {
    renderTree(canvas, change([{ id: 'mlp-relu-1', type: 'select', selected: true }]));
    expect(store().selectedNodeId).toBe('mlp-relu-1');

    renderTree(canvas, change([
      { id: 'mlp-input', type: 'select', selected: true },
      { id: 'mlp-relu-1', type: 'select', selected: false },
    ]));
    expect(store().selectedNodeId).toBe('mlp-input');

    renderTree(canvas, change([{ id: 'mlp-input', type: 'select', selected: false }]));
    expect(store().selectedNodeId).toBeNull();
  });

  it('keeps a selected connection when the previous node is deselected', () => {
    store().selectEdge('mlp-edge-1');
    renderTree(canvas, change([{ id: 'mlp-input', type: 'select', selected: false }]));
    expect(store().selectedEdgeId).toBe('mlp-edge-1');
  });

  it('keeps the connection picked with the keyboard whatever the order of changes', () => {
    renderTree(canvas, (tree) => flow(tree).props.onEdgesChange([
      { id: 'mlp-edge-2', type: 'select', selected: true },
      { id: 'mlp-edge-1', type: 'select', selected: false },
    ]));
    expect(store().selectedEdgeId).toBe('mlp-edge-2');
  });

  it('has no box selection, because only one element can be selected', () => {
    // A box around a node also reports its connections, and Delete would remove one of them.
    expect(flow(renderTree(canvas)).props.selectionKeyCode).toBeNull();
  });

  describe('Delete key', () => {
    /** Does what React Flow does: adds the connections of a node, asks, then reports connections before nodes. */
    const pressDelete = async (selected: string) => {
      const props = flow(renderTree(canvas)).props;
      const found = {
        nodes: (props.nodes as LayerFlowNode[]).filter(({ id }) => id === selected),
        edges: (props.edges as Edge[]).filter((edge) => [edge.id, edge.source, edge.target].includes(selected)),
      };
      const { nodes, edges }: typeof found = (await props.onBeforeDelete?.(found)) ?? found;
      const removal = ({ id }: { id: string }) => ({ id, type: 'remove' as const });
      if (edges.length > 0) props.onEdgesChange(edges.map(removal));
      if (nodes.length > 0) props.onNodesChange(nodes.map(removal));
    };

    it('removes a node with its connections in one undo step', async () => {
      const original = structuredClone(store().getDocument());
      await pressDelete('mlp-relu-1');
      const deleted = structuredClone(store().getDocument());
      expect(deleted.nodes).toHaveLength(original.nodes.length - 1);
      expect(deleted.edges).toHaveLength(original.edges.length - 2);

      store().undo();
      expect(store().getDocument()).toEqual(original);
      store().redo();
      expect(store().getDocument()).toEqual(deleted);
    });

    it('removes only the selected connection', async () => {
      const original = structuredClone(store().getDocument());
      await pressDelete('mlp-edge-2');
      expect(store().getDocument()).toEqual({
        ...original, edges: original.edges.filter(({ id }) => id !== 'mlp-edge-2'),
      });
      store().undo();
      expect(store().getDocument()).toEqual(original);
    });
  });

  it('names each node for screen readers', () => {
    const labels = flow(renderTree(canvas)).props.nodes.map((node: LayerFlowNode) => node.ariaLabel);
    expect(labels.slice(0, 3)).toEqual([
      'Input, features: 784', 'Linear, out: 128', 'ReLU, element-wise',
    ]);
  });
});

describe('replacing the current graph', () => {
  const text = serializeDocument({ ...EXAMPLES[0].document, name: 'From file' });
  const actions: [string, string, (toolbar: ReactNode) => void][] = [
    ['an example', 'MLP classifier', (toolbar) =>
      find(toolbar, ({ type }) => type === 'select').props.onChange({ target: { value: 'mlp-classifier' } })],
    ['a file', 'From file', (toolbar) =>
      find(toolbar, ({ props }) => props.type === 'file').props.onChange({
        target: { files: [new File([text], 'graph.json')], value: '' },
      })],
    ['New', 'Untitled network', (toolbar) =>
      find(toolbar, ({ props }) => props.children === 'New').props.onClick()],
  ];

  it.each(actions)('asks before %s discards a graph', async (_, name, replace) => {
    const confirm = vi.fn(() => false);
    vi.stubGlobal('window', { confirm });
    store().loadExample('binary-classifier');

    replace(renderTree(Toolbar));
    await vi.waitFor(() => expect(confirm).toHaveBeenCalledTimes(1));
    await new Promise((resolve) => setTimeout(resolve));
    expect(store().graphName).toBe('Binary classifier');

    confirm.mockReturnValue(true);
    replace(renderTree(Toolbar));
    await vi.waitFor(() => expect(store().graphName).toBe(name));
  });

  it.each(actions)('does not ask before %s on an empty canvas', async (_, name, replace) => {
    const confirm = vi.fn(() => false);
    vi.stubGlobal('window', { confirm });
    useGraphStore.setState({ graphName: 'Empty' });

    replace(renderTree(Toolbar));
    await vi.waitFor(() => expect(store().graphName).toBe(name));
    expect(confirm).not.toHaveBeenCalled();
  });
});

it('never replaces the saved graph by the click that downloads it', () => {
  // The page cannot see whether the browser refused the download or the user cancelled it.
  const onDownload = vi.fn();
  const onResume = vi.fn();
  const bar = AutosaveOffBar({ onDownload, onResume });
  const press = (label: string) => find(bar, ({ props }) => props.children === label).props.onClick();
  expect(renderToStaticMarkup(bar)).toMatch(/Autosave is off.*replaces it/);
  press('Download saved graph');
  expect(onDownload).toHaveBeenCalledTimes(1);
  expect(onResume).not.toHaveBeenCalled();
  press('Turn autosave on');
  expect(onResume).toHaveBeenCalledTimes(1);
});

describe('accessibility', () => {
  const tab = (tree: ReactNode, label: string) => find(tree, ({ props }) => props.children === label);

  it('exposes the side panel as tabs', () => {
    const markup = renderToStaticMarkup(<App />);
    expect(markup).toContain('role="tablist"');
    expect(markup.match(/role="tab"[^>]*aria-selected="(true|false)"/g)).toHaveLength(4);
    expect(markup.match(/aria-selected="true"/g)).toHaveLength(1);
    const panel = /role="tabpanel"[^>]*/.exec(markup)?.[0];
    expect(panel).toContain('id="side-panel"');
    expect(panel).toContain('aria-labelledby="tab-inspector"');
    expect(markup).toContain('aria-controls="side-panel"');
    expect(markup).toContain('id="tab-inspector"');
  });

  it.each([
    ['ArrowRight', 'Validation'],
    ['ArrowLeft', 'Graph JSON'],
    ['End', 'Graph JSON'],
    ['Home', 'Inspector'],
  ])('moves between tabs with %s', (key, label) => {
    const focus = vi.fn();
    vi.stubGlobal('document', { getElementById: vi.fn(() => ({ focus })) });
    const tree = renderTree(App, (first) => {
      find(first, ({ props }) => props.role === 'tablist').props.onKeyDown({
        key, preventDefault: () => undefined,
      });
    });
    expect(tab(tree, label).props.active).toBe(true);
    expect(focus).toHaveBeenCalledTimes(1);
  });

  it.each(['altKey', 'ctrlKey', 'metaKey'])('leaves arrow shortcuts with %s to the browser', (modifier) => {
    const preventDefault = vi.fn();
    const tree = renderTree(App, (first) => {
      find(first, ({ props }) => props.role === 'tablist').props.onKeyDown({
        key: 'ArrowLeft', [modifier]: true, preventDefault,
      });
    });
    expect(tab(tree, 'Inspector').props.active).toBe(true);
    expect(preventDefault).not.toHaveBeenCalled();
  });

  it('labels the example picker', () => {
    expect(renderToStaticMarkup(<Toolbar />)).toContain('<select aria-label="Example network"');
  });

  it('announces notices in live regions that are always mounted', () => {
    const regions = () => {
      const markup = renderToStaticMarkup(<NoticeBanner />);
      return [/role="status"[^>]*>(.*?)<div role="alert"/, /role="alert"[^>]*>(.*)/]
        .map((region) => region.exec(markup)?.[1]);
    };
    expect(regions()).toEqual(['</div>', '</div></div>']);

    store().notify({ kind: 'info', message: 'Saved.' });
    expect(regions()).toEqual([expect.stringContaining('Saved.'), '</div></div>']);

    store().notify({ kind: 'error', message: 'Broken.' });
    expect(regions()).toEqual(['</div>', expect.stringContaining('Broken.')]);
  });

  it('keeps small text at a readable contrast', () => {
    const lowContrast = /[^:]text-slate-[5-9]00/;
    expect(renderToStaticMarkup(<App />)).not.toMatch(lowContrast);
    store().loadExample('mlp-classifier');
    for (const { id } of store().nodes) {
      store().selectNode(id);
      expect(renderToStaticMarkup(<Inspector />)).not.toMatch(lowContrast);
    }
  });
});
