import { Badge } from "@/components/ui/primitives";
import type { DocumentStatus } from "@/lib/types";

const map: Record<DocumentStatus, { tone: "default" | "success" | "warning" | "destructive" | "muted"; label: string }> = {
  pending: { tone: "muted", label: "Pending" },
  processing: { tone: "warning", label: "Processing" },
  indexing: { tone: "warning", label: "Indexing" },
  completed: { tone: "success", label: "Indexed" },
  failed: { tone: "destructive", label: "Failed" },
};

export function StatusBadge({ status }: { status: DocumentStatus }) {
  const { tone, label } = map[status] ?? map.pending;
  return <Badge tone={tone}>{label}</Badge>;
}
