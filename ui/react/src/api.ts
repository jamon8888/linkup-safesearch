// Local server API client. The per-run token is injected by serve.rs into
// window.__TOKEN__; every request carries it in the X-Linkup-SafeSearch-Token header.
declare global {
  interface Window {
    __TOKEN__?: string;
  }
}

export const TOKEN: string = window.__TOKEN__ ?? '';

export type Json = Record<string, unknown>;

export async function api(path: string, opts: {json?: Json; method?: string} = {}): Promise<any> {
  const headers: Record<string, string> = {'X-Linkup-SafeSearch-Token': TOKEN};
  const init: RequestInit = {method: opts.method ?? (opts.json ? 'POST' : 'GET'), headers};
  if (opts.json) {
    headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(opts.json);
  }
  const res = await fetch(`/api${path}`, init);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      msg = body.error || body.message || msg;
    } catch {
      /* non-JSON error */
    }
    throw new Error(msg);
  }
  return res.json();
}

export async function pollJob(
  id: string,
  onProgress?: (job: any) => void,
): Promise<any> {
  for (;;) {
    const job = await api(`/jobs/${encodeURIComponent(id)}`);
    onProgress?.(job);
    if (job.status === 'done' || job.status === 'failed' || job.status === 'stale') return job;
    await new Promise((r) => setTimeout(r, 700));
  }
}

export interface Status {
  version: string;
  unlocked: boolean;
  vault_exists: boolean;
  vault_entries: number | null;
  detector: string | null;
  linkup_key_configured: boolean;
  mock_linkup: boolean;
  embedder: {kind: string; model: string; fingerprint: string; dims: number; multilingual: boolean; semantic: boolean; note: string};
  index_restore?: {state: string; restored: boolean; vectors: number; diagnostic: string | null};
  corpus: {docs: Array<{id: string; source: string; chars: number}>; index: any; startup_restore?: {state: string; restored: boolean; vectors: number; diagnostic: string | null}};
  ocr_built: boolean;
  layers: any;
}

export async function getStatus(): Promise<Status> {
  return api('/status');
}
