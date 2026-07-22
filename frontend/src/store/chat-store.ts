"use client";

import { create } from "zustand";
import { persist } from "zustand/middleware";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: import("@/lib/types").Citation[];
  pending?: boolean;
}

interface ChatState {
  conversationId: string;
  messages: ChatMessage[];
  selectedDocumentIds: string[];
  addMessage: (message: ChatMessage) => void;
  updateLast: (patch: Partial<ChatMessage>) => void;
  setSelectedDocuments: (ids: string[]) => void;
  reset: () => void;
}

function newConversationId(): string {
  return `conv-${Math.random().toString(36).slice(2, 10)}`;
}

export const useChatStore = create<ChatState>()(
  persist(
    (set) => ({
      conversationId: newConversationId(),
      messages: [],
      selectedDocumentIds: [],
      addMessage: (message) => set((s) => ({ messages: [...s.messages, message] })),
      updateLast: (patch) =>
        set((s) => {
          const messages = [...s.messages];
          if (messages.length) messages[messages.length - 1] = { ...messages[messages.length - 1], ...patch };
          return { messages };
        }),
      setSelectedDocuments: (ids) => set({ selectedDocumentIds: ids }),
      reset: () => set({ conversationId: newConversationId(), messages: [] }),
    }),
    { name: "rag-chat", partialize: (s) => ({ conversationId: s.conversationId }) },
  ),
);
