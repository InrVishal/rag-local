"use client";

import { Info, Loader2, RefreshCw, Trash2, X } from "lucide-react";
import { useState } from "react";

import { StatusBadge } from "@/components/documents/status-badge";
import { PageHeader } from "@/components/layout/page-header";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { useDeleteDocument, useDocuments, useReindexDocument } from "@/lib/hooks";
import type { DocumentRecord } from "@/lib/types";
import { formatBytes, formatDate } from "@/lib/utils";

export default function DocumentsPage() {
  const { data, isLoading, isError } = useDocuments();
  const del = useDeleteDocument();
  const reindex = useReindexDocument();
  const [details, setDetails] = useState<DocumentRecord | null>(null);

  return (
    <div>
      <PageHeader title="Documents" description="Manage your indexed documents." />

      {isError && (
        <Card className="border-destructive">
          <CardContent className="p-5 text-sm text-destructive">
            Failed to load documents. Is the backend running?
          </CardContent>
        </Card>
      )}

      {isLoading ? (
        <div className="flex items-center gap-2 text-sm text-muted-foreground">
          <Loader2 className="h-4 w-4 animate-spin" /> Loading…
        </div>
      ) : data && data.count > 0 ? (
        <Card>
          <CardContent className="p-0">
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead className="border-b text-left text-muted-foreground">
                  <tr>
                    <th className="p-4">Filename</th>
                    <th className="p-4">Status</th>
                    <th className="p-4">Pages</th>
                    <th className="p-4">Chunks</th>
                    <th className="p-4">Uploaded</th>
                    <th className="p-4 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {data.documents.map((doc) => (
                    <tr key={doc.id} className="border-b last:border-0">
                      <td className="max-w-[240px] truncate p-4 font-medium">{doc.filename}</td>
                      <td className="p-4">
                        <StatusBadge status={doc.status} />
                      </td>
                      <td className="p-4">{doc.page_count}</td>
                      <td className="p-4">{doc.chunk_count}</td>
                      <td className="p-4 text-muted-foreground">{formatDate(doc.created_at)}</td>
                      <td className="p-4">
                        <div className="flex items-center justify-end gap-1">
                          <Button variant="ghost" size="icon" title="Metadata" onClick={() => setDetails(doc)}>
                            <Info className="h-4 w-4" />
                          </Button>
                          <Button
                            variant="ghost"
                            size="icon"
                            title="Re-index"
                            disabled={reindex.isPending}
                            onClick={() => reindex.mutate(doc.id)}
                          >
                            <RefreshCw className="h-4 w-4" />
                          </Button>
                          <Button
                            variant="ghost"
                            size="icon"
                            title="Delete"
                            disabled={del.isPending}
                            onClick={() => {
                              if (confirm(`Delete "${doc.filename}"? This removes its vectors too.`))
                                del.mutate(doc.id);
                            }}
                          >
                            <Trash2 className="h-4 w-4 text-destructive" />
                          </Button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      ) : (
        <Card>
          <CardContent className="p-10 text-center text-sm text-muted-foreground">
            No documents yet. Upload one to get started.
          </CardContent>
        </Card>
      )}

      {details && <MetadataDialog doc={details} onClose={() => setDetails(null)} />}
    </div>
  );
}

function MetadataDialog({ doc, onClose }: { doc: DocumentRecord; onClose: () => void }) {
  const rows: [string, React.ReactNode][] = [
    ["ID", doc.id],
    ["Filename", doc.filename],
    ["Type", doc.file_type],
    ["Size", formatBytes(doc.size_bytes)],
    ["Status", doc.status],
    ["Pages", doc.page_count],
    ["Chunks", doc.chunk_count],
    ["OCR used", doc.ocr_used ? "yes" : "no"],
    ["Embedding model", doc.embedding_model ?? "—"],
    ["Created", formatDate(doc.created_at)],
    ["Updated", formatDate(doc.updated_at)],
  ];
  if (doc.error) rows.push(["Error", doc.error]);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4" onClick={onClose}>
      <Card className="w-full max-w-lg" onClick={(e) => e.stopPropagation()}>
        <CardContent className="p-5">
          <div className="mb-4 flex items-center justify-between">
            <h3 className="font-semibold">Document metadata</h3>
            <Button variant="ghost" size="icon" onClick={onClose}>
              <X className="h-4 w-4" />
            </Button>
          </div>
          <dl className="space-y-2 text-sm">
            {rows.map(([k, v]) => (
              <div key={k} className="flex gap-4">
                <dt className="w-40 shrink-0 text-muted-foreground">{k}</dt>
                <dd className="break-all">{v}</dd>
              </div>
            ))}
          </dl>
        </CardContent>
      </Card>
    </div>
  );
}
