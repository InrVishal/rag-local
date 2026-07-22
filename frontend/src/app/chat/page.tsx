"use client";

import { Loader2, Send, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { Citations } from "@/components/chat/citations";
import { Markdown } from "@/components/chat/markdown";
import { PageHeader } from "@/components/layout/page-header";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/primitives";
import { useChatStore } from "@/store/chat-store";
import { streamChat } from "@/lib/streaming";
import { cn } from "@/lib/utils";

export default function ChatPage() {
  const { conversationId, messages, addMessage, updateLast, reset } = useChatStore();
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages]);

  async function send() {
    const question = input.trim();
    if (!question || streaming) return;
    setInput("");
    setStreaming(true);

    addMessage({ id: `u-${Date.now()}`, role: "user", content: question });
    addMessage({ id: `a-${Date.now()}`, role: "assistant", content: "", pending: true });

    const controller = new AbortController();
    abortRef.current = controller;

    await streamChat(
      { question, conversation_id: conversationId },
      {
        onCitations: (citations) => updateLast({ citations }),
        onToken: (token) =>
          updateLast({
            content: (useChatStore.getState().messages.at(-1)?.content ?? "") + token,
          }),
        onDone: (answer) => updateLast({ content: answer, pending: false }),
        onError: (message) =>
          updateLast({ content: `⚠️ ${message}`, pending: false }),
      },
      controller.signal,
    ).catch((e) => updateLast({ content: `⚠️ ${String(e)}`, pending: false }));

    setStreaming(false);
    abortRef.current = null;
  }

  return (
    <div className="flex h-[calc(100vh-4rem)] flex-col">
      <PageHeader
        title="Chat"
        description="Ask questions grounded in your indexed documents."
        action={
          <Button variant="outline" size="sm" onClick={reset} disabled={streaming}>
            <Trash2 className="h-4 w-4" />
            New chat
          </Button>
        }
      />

      <div ref={scrollRef} className="flex-1 space-y-4 overflow-y-auto pb-4">
        {messages.length === 0 && (
          <div className="mt-20 text-center text-sm text-muted-foreground">
            Start by asking a question about your documents.
          </div>
        )}
        {messages.map((m) => (
          <div
            key={m.id}
            className={cn("flex", m.role === "user" ? "justify-end" : "justify-start")}
          >
            <div
              className={cn(
                "max-w-[80%] rounded-lg px-4 py-3",
                m.role === "user"
                  ? "bg-primary text-primary-foreground"
                  : "border bg-card text-card-foreground",
              )}
            >
              {m.role === "assistant" ? (
                m.content ? (
                  <Markdown content={m.content} />
                ) : (
                  <Loader2 className="h-4 w-4 animate-spin" />
                )
              ) : (
                <p className="whitespace-pre-wrap text-sm">{m.content}</p>
              )}
              {m.role === "assistant" && m.citations && <Citations citations={m.citations} />}
            </div>
          </div>
        ))}
      </div>

      <form
        className="flex items-end gap-2 border-t pt-4"
        onSubmit={(e) => {
          e.preventDefault();
          send();
        }}
      >
        <Textarea
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              send();
            }
          }}
          placeholder="Ask a question…  (Enter to send, Shift+Enter for newline)"
          className="min-h-[52px] flex-1 resize-none"
          disabled={streaming}
        />
        <Button type="submit" disabled={streaming || !input.trim()} className="h-[52px]">
          {streaming ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
        </Button>
      </form>
    </div>
  );
}
