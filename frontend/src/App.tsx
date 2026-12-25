import { useEffect, useState } from 'react';
import { AutosaveOffBar } from './components/AutosaveOffBar';
import { GraphCanvas } from './components/GraphCanvas';
import { Inspector } from './components/Inspector';
import { JsonPanel } from './components/JsonPanel';
import { NodePalette } from './components/NodePalette';
import { NoticeBanner } from './components/NoticeBanner';
import { Toolbar } from './components/Toolbar';
import { ValidationPanel } from './components/ValidationPanel';
import { CodePanel } from './components/CodePanel';
import { useGraphStore } from './store/graphStore';
import {
  downloadSavedSession,
  restoreSession,
  saveToLocalStorage,
} from './store/persistence';

type RightTab = 'inspector' | 'validation' | 'code' | 'json';

const RIGHT_TABS: { id: RightTab; label: string }[] = [
  { id: 'inspector', label: 'Inspector' },
  { id: 'validation', label: 'Validation' },
  { id: 'code', label: 'PyTorch' },
  { id: 'json', label: 'Graph JSON' },
];

export default function App() {
  const [autosave, setAutosave] = useState<'pending' | 'on' | 'off'>('pending');
  const [rightTab, setRightTab] = useState<RightTab>('inspector');

  const graphName = useGraphStore((state) => state.graphName);
  const nodes = useGraphStore((state) => state.nodes);
  const edges = useGraphStore((state) => state.edges);
  const loadDocument = useGraphStore((state) => state.loadDocument);
  const getDocument = useGraphStore((state) => state.getDocument);
  const notify = useGraphStore((state) => state.notify);

  // Restore the previous editing session (once).
  useEffect(() => {
    setAutosave(restoreSession({ loadDocument, notify }) ? 'on' : 'off');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Debounced autosave.
  useEffect(() => {
    if (autosave !== 'on') return;
    const timer = window.setTimeout(() => {
      saveToLocalStorage(getDocument());
    }, 400);
    return () => window.clearTimeout(timer);
  }, [autosave, graphName, nodes, edges, getDocument]);

  const resumeAutosave = () => {
    setAutosave('on');
    notify({ kind: 'info', message: 'Autosave is on.' }); // replaces the notice that says it is off
  };

  const handleTabKey = (event: React.KeyboardEvent) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const last = RIGHT_TABS.length - 1;
    const index = RIGHT_TABS.findIndex((tab) => tab.id === rightTab);
    let next: number;
    if (event.key === 'ArrowRight') next = index === last ? 0 : index + 1;
    else if (event.key === 'ArrowLeft') next = index === 0 ? last : index - 1;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = last;
    else return;
    event.preventDefault();
    setRightTab(RIGHT_TABS[next].id);
    document.getElementById(`tab-${RIGHT_TABS[next].id}`)?.focus();
  };

  return (
    <div className="flex h-full flex-col bg-slate-950 text-slate-200">
      <Toolbar />
      {autosave === 'off' && (
        <AutosaveOffBar onDownload={downloadSavedSession} onResume={resumeAutosave} />
      )}

      <main className="grid min-h-0 flex-1 grid-cols-[220px_minmax(0,1fr)_340px] overflow-hidden">
        <NodePalette />

        <section className="relative min-h-0 min-w-0">
          <GraphCanvas />
        </section>

        <aside className="flex min-h-0 flex-col border-l border-slate-800 bg-slate-950">
          <div
            role="tablist"
            aria-label="Side panel"
            onKeyDown={handleTabKey}
            className="flex shrink-0 border-b border-slate-800"
          >
            {RIGHT_TABS.map((tab) => (
              <TabButton
                key={tab.id}
                id={`tab-${tab.id}`}
                active={rightTab === tab.id}
                onClick={() => setRightTab(tab.id)}
              >
                {tab.label}
              </TabButton>
            ))}
          </div>
          <div
            role="tabpanel"
            id="side-panel"
            aria-labelledby={`tab-${rightTab}`}
            className="min-h-0 flex-1"
          >
            {rightTab === 'inspector' ? <Inspector /> : rightTab === 'validation' ? <ValidationPanel /> : rightTab === 'code' ? <CodePanel /> : <JsonPanel />}
          </div>
        </aside>
      </main>

      <NoticeBanner />
    </div>
  );
}

function TabButton({
  id,
  active,
  onClick,
  children,
}: {
  id: string;
  active: boolean;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      role="tab"
      id={id}
      aria-selected={active}
      aria-controls="side-panel"
      tabIndex={active ? 0 : -1}
      onClick={onClick}
      className={`flex-1 px-3 py-2 text-[11px] font-medium uppercase tracking-wide transition ${
        active
          ? 'border-b-2 border-sky-500 text-slate-100'
          : 'border-b-2 border-transparent text-slate-400 hover:text-slate-300'
      }`}
    >
      {children}
    </button>
  );
}
