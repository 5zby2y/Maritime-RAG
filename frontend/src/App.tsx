import { useState } from 'react';
import CopilotDrawer from './components/CopilotDrawer';
import ConfirmDialog, { type Confirmation } from './components/ConfirmDialog';
import VtsWorkspace from './components/vts/VtsWorkspace';
import { useChat } from './lib/chat';
import { useVtsStore, vtsStore } from './lib/vtsStore';
import type { MapContextChip } from './types/vts';
import './App.css';

export default function App() {
  const { chat, state } = useChat();
  const vtsState = useVtsStore();
  const [confirmation, setConfirmation] = useState<Confirmation | null>(null);
  const active = !!state.job;

  function handleAskNow(prompt: string, ctx?: MapContextChip | null) {
    vtsStore.openCopilot();
    chat.askNow(prompt, ctx);
  }

  return (
    <div
      className={`workstation-shell${vtsState.copilotOpen ? ' copilot-open' : ''}`}
    >
      <main className="workstation-map-main">
        <VtsWorkspace sessionId={state.session} copilotBusy={active} onAskNow={handleAskNow} />
      </main>

      {vtsState.copilotOpen && <CopilotDrawer state={state} chat={chat} onConfirm={setConfirmation} />}

      <ConfirmDialog confirmation={confirmation} onClose={() => setConfirmation(null)} />
    </div>
  );
}
