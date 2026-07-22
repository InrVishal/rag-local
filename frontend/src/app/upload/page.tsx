"use client";

import { AlertCircle, CheckCircle2, FileUp, Loader2, UploadCloud } from "lucide-react";
import { useCallback, useRef, useState } from "react";

import { PageHeader } from "@/components/layout/page-header";
import { Card, CardContent } from "@/components/ui/card";
import { Progress } from "@/components/ui/primitives";
import { api, ApiError } from "@/lib/api";
import { useInvalidateDocuments } from "@/lib/hooks";
import { subscribeProgress } from "@/lib/streaming";
import type { IndexStage } from "@/lib/types";
import { cn, formatBytes } from "@/lib/utils";

interface UploadItem {
  id: string;
  filename: string;
  size: number;
  progress: number;
  stage: IndexStage | "uploading";
  message: string;
  error?: string;
  done: boolean;
}

const STAGE_LABELS: Record<string, string> = {
  uploading: "Uploading…",
  extracting: "Extracting text…",
  ocr: "Running OCR…",
  chunking: "Chunking…",
  embedding: "Generating embeddings…",
  storing: "Saving to vector database…",
  completed: "Completed",
  failed: "Failed",
};

export default function UploadPage() {
  const [items, setItems] = useState<UploadItem[]>([]);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const invalidate = useInvalidateDocuments();

  const update = useCallback((id: string, patch: Partial<UploadItem>) => {
    setItems((prev) => prev.map((it) => (it.id === id ? { ...it, ...patch } : it)));
  }, []);

  const handleFiles = useCallback(
    async (files: FileList | File[]) => {
      for (const file of Array.from(files)) {
        const localId = `${file.name}-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
        setItems((prev) => [
          {
            id: localId,
            filename: file.name,
            size: file.size,
            progress: 2,
            stage: "uploading",
            message: STAGE_LABELS.uploading,
            done: false,
          },
          ...prev,
        ]);

        try {
          const res = await api.uploadDocument(file);
          update(localId, { progress: 5, message: "Indexing started…" });
          subscribeProgress(
            res.job_id,
            (ev) => {
              update(localId, {
                stage: ev.stage,
                progress: ev.progress,
                message: ev.error ?? STAGE_LABELS[ev.stage] ?? ev.message,
                error: ev.error ?? undefined,
                done: ev.stage === "completed" || ev.stage === "failed",
              });
              if (ev.stage === "completed" || ev.stage === "failed") invalidate();
            },
            () => invalidate(),
          );
        } catch (err) {
          const message = err instanceof ApiError ? err.message : "Upload failed";
          update(localId, { stage: "failed", error: message, message, done: true });
        }
      }
    },
    [invalidate, update],
  );

  return (
    <div>
      <PageHeader
        title="Upload"
        description="Drag & drop PDF, DOCX, TXT, or Markdown files. Indexing runs locally with live progress."
      />

      <Card
        className={cn(
          "cursor-pointer border-2 border-dashed transition-colors",
          dragging ? "border-primary bg-accent" : "border-border",
        )}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          if (e.dataTransfer.files.length) handleFiles(e.dataTransfer.files);
        }}
      >
        <CardContent className="flex flex-col items-center justify-center gap-3 py-14 text-center">
          <div className="flex h-14 w-14 items-center justify-center rounded-full bg-accent">
            <UploadCloud className="h-7 w-7 text-primary" />
          </div>
          <div className="text-sm font-medium">Click to browse or drop files here</div>
          <div className="text-xs text-muted-foreground">PDF · DOCX · TXT · Markdown</div>
          <input
            ref={inputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.txt,.md,.markdown"
            className="hidden"
            onChange={(e) => e.target.files && handleFiles(e.target.files)}
          />
        </CardContent>
      </Card>

      {items.length > 0 && (
        <div className="mt-6 space-y-3">
          {items.map((item) => (
            <Card key={item.id}>
              <CardContent className="p-4">
                <div className="mb-2 flex items-center gap-3">
                  <FileUp className="h-4 w-4 shrink-0 text-muted-foreground" />
                  <span className="truncate text-sm font-medium">{item.filename}</span>
                  <span className="ml-auto text-xs text-muted-foreground">
                    {formatBytes(item.size)}
                  </span>
                  {item.done && !item.error && (
                    <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                  )}
                  {item.error && <AlertCircle className="h-4 w-4 text-destructive" />}
                  {!item.done && <Loader2 className="h-4 w-4 animate-spin text-primary" />}
                </div>
                <Progress value={item.progress} />
                <div
                  className={cn(
                    "mt-2 text-xs",
                    item.error ? "text-destructive" : "text-muted-foreground",
                  )}
                >
                  {item.message}
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}
