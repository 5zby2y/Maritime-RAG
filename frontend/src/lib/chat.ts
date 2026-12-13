import { useEffect, useState, useSyncExternalStore } from 'react';
import { api, storage } from './api';
import { createChat } from './chatStore';

export type { ChatActions } from './chatStore';

export function useChat() {
  const [chat] = useState(() => createChat(api, storage));
  const state = useSyncExternalStore(chat.subscribe, chat.snapshot);
  useEffect(() => { void chat.initialize(); return chat.dispose; }, [chat]);
  return {chat, state};
}
