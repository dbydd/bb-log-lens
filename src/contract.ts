// Shared host RPC contract. Imported by both the server entry (client side)
// and the host entry (handler side); the schemas are the wire boundary.
import { defineRpcContract } from "@get-bb/plugin-sdk";
import { z } from "zod";

export const SOURCE_KINDS = [
  "colab_status",
  "live_json",
  "protocol_jsonl",
  "train_log",
  "results_json",
] as const;

const sourceKindSchema = z.enum(SOURCE_KINDS);

export const hostContract = defineRpcContract({
  discover: {
    input: z.object({
      workspace: z.string().min(1),
      extraRoots: z.array(z.string().min(1)).max(16).optional(),
      maxFiles: z.number().int().min(1).max(500).optional(),
    }),
    output: z.object({
      workspace: z.string(),
      sources: z.array(z.unknown()),
    }),
  },
  readSource: {
    input: z.object({
      path: z.string().min(1),
      kind: sourceKindSchema.optional(),
      statusPath: z.string().min(1).nullable().optional(),
      cursor: z.number().nonnegative().optional(),
      maxBytes: z.number().int().positive().max(64 * 1024 * 1024).optional(),
    }),
    output: z.object({ snapshot: z.unknown(), rev: z.string() }),
  },
  readArtifact: {
    input: z.object({
      path: z.string().min(1),
      maxBytes: z.number().int().positive().max(16 * 1024 * 1024).optional(),
    }),
    output: z.object({
      ok: z.boolean(),
      mime: z.string().optional(),
      base64: z.string().optional(),
      sizeBytes: z.number().optional(),
      error: z.string().optional(),
    }),
  },
});

export type HostContract = typeof hostContract;
