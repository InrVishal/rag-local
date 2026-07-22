"use client";

import { ChevronDown, FileText } from "lucide-react";
import { useState } from "react";

import { Badge } from "@/components/ui/primitives";
import type { Citation } from "@/lib/types";
import { cn } from "@/lib/utils";

export function Citations({ citations }: { citations: Citation[] }) {
  const [open, setOpen] = useState(false);
  if (!citations.length) return null;

  return (
    <div className="mt-3 rounded-md border bg-background/50">
      <button
        className="flex w-full items-center gap-2 px-3 py-2 text-xs font-medium text-muted-foreground"
        onClick={() => setOpen((o) => !o)}
      >
        <FileText className="h-3.5 w-3.5" />
        {citations.length} source{citations.length > 1 ? "s" : ""}
        <ChevronDown className={cn("ml-auto h-4 w-4 transition-transform", open && "rotate-180")} />
      </button>
      {open && (
        <div className="space-y-2 border-t p-3">
          {citations.map((c) => (
            <div key={c.index} className="rounded-md bg-muted p-2 text-xs">
              <div className="mb-1 flex items-center gap-2">
                <Badge tone="default">[{c.index}]</Badge>
                <span className="truncate font-medium">{c.filename}</span>
                <span className="text-muted-foreground">p.{c.page_number}</span>
                <span className="ml-auto text-muted-foreground">
                  score {c.score.toFixed(3)}
                </span>
              </div>
              <p className="text-muted-foreground">{c.snippet}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
