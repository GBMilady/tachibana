// Shared TanStack Query client for typed RPC data fetching, caching, deduplication,
// and SSE-driven cache invalidation across platform views (Cluster, Harness, Security, Schedules).

import { QueryClient } from "@tanstack/react-query";
import { listen, listenGap } from "./events";
import { TOPIC } from "../types/events";

export const QKEY = {
  clusterNodes: ["cluster", "nodes"] as const,
  harnessRuns: ["harness", "runs"] as const,
  artifacts: ["harness", "artifacts"] as const,
  authWhoami: ["security", "whoami"] as const,
  authUsers: ["security", "users"] as const,
  authKeys: ["security", "keys"] as const,
  auditLog: (deniedOnly: boolean) => ["security", "audit", deniedOnly] as const,
  schedules: ["lab", "schedules"] as const,
  workflows: ["lab", "workflows"] as const,
  notebooks: ["lab", "notebooks"] as const,
};

export function createTachibanaQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 15_000,
        gcTime: 5 * 60_000,
        retry: 1,
        refetchOnWindowFocus: false,
      },
    },
  });
}

export const queryClient = createTachibanaQueryClient();

/** Invalidate relevant TanStack Query caches when a live SSE topic fires. */
export function invalidateFromTopic(topic: string): void {
  if (topic.startsWith(TOPIC.job) || topic.startsWith(TOPIC.workflow)) {
    void queryClient.invalidateQueries({ queryKey: QKEY.harnessRuns });
    void queryClient.invalidateQueries({ queryKey: QKEY.artifacts });
    void queryClient.invalidateQueries({ queryKey: QKEY.schedules });
    void queryClient.invalidateQueries({ queryKey: QKEY.workflows });
  } else if (topic === TOPIC.models || topic === TOPIC.resources) {
    void queryClient.invalidateQueries({ queryKey: QKEY.clusterNodes });
  } else if (topic === TOPIC.settings) {
    void queryClient.invalidateQueries({ queryKey: QKEY.authWhoami });
  }
}

/** Subscribe TanStack Query cache invalidation to the window's shared SSE event bus. */
export function followQueryCache(): () => void {
  const offs = [
    listen(TOPIC.job, (e) => invalidateFromTopic(e.topic)),
    listen(TOPIC.workflow, (e) => invalidateFromTopic(e.topic)),
    listen(TOPIC.models, (e) => invalidateFromTopic(e.topic)),
    listen(TOPIC.resources, (e) => invalidateFromTopic(e.topic)),
    listen(TOPIC.settings, (e) => invalidateFromTopic(e.topic)),
    listenGap(() => {
      void queryClient.invalidateQueries();
    }),
  ];
  return () => {
    offs.forEach((off) => off());
  };
}
