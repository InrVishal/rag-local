"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { Loader2, Save } from "lucide-react";
import { useEffect } from "react";
import { useForm } from "react-hook-form";
import { z } from "zod";

import { PageHeader } from "@/components/layout/page-header";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge, Input, Label } from "@/components/ui/primitives";
import { useModels, useSettings, useUpdateSettings } from "@/lib/hooks";

const schema = z.object({
  ollama_base_url: z.string().url("Must be a valid URL"),
  llm_model: z.string().min(1),
  embedding_model: z.string().min(1),
  chunk_size: z.coerce.number().int().min(100).max(8000),
  chunk_overlap: z.coerce.number().int().min(0).max(2000),
  top_k: z.coerce.number().int().min(1).max(50),
  fetch_k: z.coerce.number().int().min(1).max(200),
  temperature: z.coerce.number().min(0).max(2),
  max_tokens: z.coerce.number().int().min(16).max(32768),
});

type FormValues = z.infer<typeof schema>;

export default function SettingsPage() {
  const { data, isLoading } = useSettings();
  const models = useModels();
  const update = useUpdateSettings();

  const form = useForm<FormValues>({ resolver: zodResolver(schema) });
  const { register, handleSubmit, reset, formState } = form;

  useEffect(() => {
    if (data) reset(data.values as FormValues);
  }, [data, reset]);

  const requiresRestart = data?.requires_restart ?? {};

  async function onSubmit(values: FormValues) {
    if (values.chunk_overlap >= values.chunk_size) {
      form.setError("chunk_overlap", { message: "Must be smaller than chunk size" });
      return;
    }
    await update.mutateAsync(values);
  }

  if (isLoading || !data) {
    return (
      <div className="flex items-center gap-2 text-sm text-muted-foreground">
        <Loader2 className="h-4 w-4 animate-spin" /> Loading settings…
      </div>
    );
  }

  return (
    <div>
      <PageHeader title="Settings" description="Tune retrieval and generation. Changes are persisted." />

      <form onSubmit={handleSubmit(onSubmit)} className="space-y-6">
        <Card>
          <CardHeader>
            <CardTitle>Language model (Ollama)</CardTitle>
          </CardHeader>
          <CardContent className="grid gap-4 sm:grid-cols-2">
            <Field label="Ollama URL" restart={requiresRestart.ollama_base_url} error={formState.errors.ollama_base_url?.message}>
              <Input {...register("ollama_base_url")} />
            </Field>
            <Field label="Model" restart={requiresRestart.llm_model}>
              <Input list="model-list" {...register("llm_model")} />
              <datalist id="model-list">
                {(models.data?.models ?? []).map((m) => (
                  <option key={m} value={m} />
                ))}
              </datalist>
            </Field>
            <Field label="Temperature" error={formState.errors.temperature?.message}>
              <Input type="number" step="0.1" {...register("temperature")} />
            </Field>
            <Field label="Max tokens" error={formState.errors.max_tokens?.message}>
              <Input type="number" {...register("max_tokens")} />
            </Field>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Embeddings & chunking</CardTitle>
          </CardHeader>
          <CardContent className="grid gap-4 sm:grid-cols-2">
            <Field label="Embedding model" restart={requiresRestart.embedding_model}>
              <Input {...register("embedding_model")} />
            </Field>
            <div />
            <Field label="Chunk size" error={formState.errors.chunk_size?.message}>
              <Input type="number" {...register("chunk_size")} />
            </Field>
            <Field label="Chunk overlap" error={formState.errors.chunk_overlap?.message}>
              <Input type="number" {...register("chunk_overlap")} />
            </Field>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Retrieval</CardTitle>
          </CardHeader>
          <CardContent className="grid gap-4 sm:grid-cols-2">
            <Field label="Top-K (returned)" error={formState.errors.top_k?.message}>
              <Input type="number" {...register("top_k")} />
            </Field>
            <Field label="Fetch-K (candidate pool)" error={formState.errors.fetch_k?.message}>
              <Input type="number" {...register("fetch_k")} />
            </Field>
          </CardContent>
        </Card>

        <div className="flex items-center gap-3">
          <Button type="submit" disabled={update.isPending}>
            {update.isPending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Save className="h-4 w-4" />}
            Save settings
          </Button>
          {update.isSuccess && <span className="text-sm text-emerald-600">Saved.</span>}
          {update.isError && <span className="text-sm text-destructive">Save failed.</span>}
        </div>
      </form>
    </div>
  );
}

function Field({
  label,
  children,
  error,
  restart,
}: {
  label: string;
  children: React.ReactNode;
  error?: string;
  restart?: boolean;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center gap-2">
        <Label>{label}</Label>
        {restart && <Badge tone="warning">restart</Badge>}
      </div>
      {children}
      {error && <p className="text-xs text-destructive">{error}</p>}
    </div>
  );
}
