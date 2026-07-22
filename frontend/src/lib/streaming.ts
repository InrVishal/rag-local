import { API_URL, WS_URL } from "./api";
import type { Citation, ProgressEvent } from "./types";

/**
 * Stream a chat answer via the SSE endpoint using fetch + a manual SSE parser.
 * (EventSource can't POST a body, so we parse the text/event-stream ourselves.)
 */
export interface ChatStreamHandlers {
  onCitations?: (citations: Citation[], retrievalMs: number) => void;
  onToken?: (token: string) => void;
  onDone?: (answer: string, generationMs: number) => void;
  onError?: (message: string) => void;
}

export async function streamChat(
  body: { question: string; conversation_id?: string; top_k?: number; document_ids?: string[] },
  handlers: ChatStreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_URL}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) {
    handlers.onError?.(`Request failed (${res.status})`);
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // SSE frames are separated by a blank line. Accept both LF and CRLF line
    // endings (sse-starlette emits CRLF, per the EventSource spec).
    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      let event = "message";
      let data = "";
      for (const line of frame.split(/\r?\n/)) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      if (!data) continue;
      const payload = JSON.parse(data);
      if (event === "citations") handlers.onCitations?.(payload.citations, payload.retrieval_latency_ms);
      else if (event === "token") handlers.onToken?.(payload.token);
      else if (event === "done") handlers.onDone?.(payload.answer, payload.generation_latency_ms);
      else if (event === "error") handlers.onError?.(payload.message ?? "Generation error");
    }
  }
}

/** Subscribe to indexing progress for a job over a WebSocket. Returns a closer. */
export function subscribeProgress(
  jobId: string,
  onEvent: (event: ProgressEvent) => void,
  onClose?: () => void,
): () => void {
  const ws = new WebSocket(`${WS_URL}/index/progress/${jobId}`);
  ws.onmessage = (msg) => {
    try {
      onEvent(JSON.parse(msg.data) as ProgressEvent);
    } catch {
      /* ignore malformed frame */
    }
  };
  ws.onclose = () => onClose?.();
  ws.onerror = () => ws.close();
  return () => ws.close();
}
