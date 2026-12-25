interface AutosaveOffBarProps {
  onDownload: () => void;
  onResume: () => void;
}

/** Shown while autosave would overwrite the only copy of a graph this build cannot open. */
export function AutosaveOffBar({ onDownload, onResume }: AutosaveOffBarProps) {
  const button =
    'rounded border border-amber-700 px-2 py-1 font-medium transition hover:bg-amber-900';
  return (
    <div className="flex shrink-0 items-center gap-3 border-b border-amber-800 bg-amber-950 px-4 py-2 text-xs text-amber-100">
      <span className="flex-1">
        Autosave is off: the saved graph could not be opened, and the browser had no room for a
        backup. Turning autosave on replaces it, so download it first.
      </span>
      <button type="button" onClick={onDownload} className={button}>
        Download saved graph
      </button>
      <button type="button" onClick={onResume} className={button}>
        Turn autosave on
      </button>
    </div>
  );
}
