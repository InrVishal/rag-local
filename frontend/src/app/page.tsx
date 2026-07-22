"use client";

import {
  Boxes,
  Cpu,
  Database,
  FileText,
  Layers,
  Sparkles,
} from "lucide-react";
import Link from "next/link";

import { PageHeader } from "@/components/layout/page-header";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useDashboard, useMetrics } from "@/lib/hooks";

function Stat({
  icon: Icon,
  label,
  value,
  hint,
}: {
  icon: React.ComponentType<{ className?: string }>;
  label: string;
  value: React.ReactNode;
  hint?: string;
}) {
  return (
    <Card>
      <CardContent className="flex items-center gap-4 p-5">
        <div className="flex h-11 w-11 items-center justify-center rounded-lg bg-accent text-accent-foreground">
          <Icon className="h-5 w-5" />
        </div>
        <div className="min-w-0">
          <div className="text-sm text-muted-foreground">{label}</div>
          <div className="truncate text-xl font-semibold">{value}</div>
          {hint && <div className="truncate text-xs text-muted-foreground">{hint}</div>}
        </div>
      </CardContent>
    </Card>
  );
}

export default function DashboardPage() {
  const { data, isLoading, isError } = useDashboard();
  const metrics = useMetrics();

  return (
    <div>
      <PageHeader
        title="Dashboard"
        description="Overview of your local knowledge base and models."
        action={
          <Link href="/upload">
            <Button>
              <FileText className="h-4 w-4" />
              Upload document
            </Button>
          </Link>
        }
      />

      {isError && (
        <Card className="mb-6 border-destructive">
          <CardContent className="p-5 text-sm text-destructive">
            Could not reach the backend. Make sure the API is running at{" "}
            <code>{process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000/api"}</code>.
          </CardContent>
        </Card>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <Stat icon={FileText} label="Documents" value={isLoading ? "…" : data?.document_count ?? 0} />
        <Stat icon={Layers} label="Chunks" value={isLoading ? "…" : data?.chunk_count ?? 0} />
        <Stat icon={Database} label="Vectors" value={isLoading ? "…" : data?.vector_count ?? 0} />
        <Stat
          icon={Sparkles}
          label="Embedding model"
          value={data?.embedding_model ?? "—"}
          hint={data ? `dim ${data.embedding_dimension}` : undefined}
        />
        <Stat icon={Cpu} label="LLM (Ollama)" value={data?.llm_model ?? "—"} />
        <Stat
          icon={Boxes}
          label="Chat requests"
          value={metrics.data?.counters?.chat_requests ?? 0}
        />
      </div>

      <Card className="mt-6">
        <CardHeader>
          <CardTitle>Latency (recent)</CardTitle>
        </CardHeader>
        <CardContent>
          {metrics.data && Object.keys(metrics.data.latency_ms).length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead className="text-left text-muted-foreground">
                  <tr>
                    <th className="py-2">Stage</th>
                    <th className="py-2">avg</th>
                    <th className="py-2">p50</th>
                    <th className="py-2">p95</th>
                    <th className="py-2">max</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(metrics.data.latency_ms).map(([stage, s]) => (
                    <tr key={stage} className="border-t">
                      <td className="py-2 font-medium">{stage}</td>
                      <td className="py-2">{s.avg} ms</td>
                      <td className="py-2">{s.p50} ms</td>
                      <td className="py-2">{s.p95} ms</td>
                      <td className="py-2">{s.max} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-sm text-muted-foreground">
              No activity yet. Upload a document and ask a question to see metrics.
            </p>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
