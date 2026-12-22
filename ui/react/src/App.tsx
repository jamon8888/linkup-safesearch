import {useCallback, useEffect, useState} from 'react';
import type {ReactNode} from 'react';

// Astryx prebuilt CSS (order matters: fonts -> reset -> components -> theme).
import '@astryxdesign/theme-neutral/fonts.css';
import '@astryxdesign/core/reset.css';
import '@astryxdesign/core/astryx.css';
import '@astryxdesign/theme-neutral/theme.css';

import {Theme} from '@astryxdesign/core/theme';
import {neutralTheme} from '@astryxdesign/theme-neutral/built';
import {Button} from '@astryxdesign/core/Button';
import {IconButton} from '@astryxdesign/core/IconButton';
import {Badge} from '@astryxdesign/core/Badge';
import {Card} from '@astryxdesign/core/Card';
import {TabList, Tab} from '@astryxdesign/core/TabList';
import {Table} from '@astryxdesign/core/Table';
import {ProgressBar} from '@astryxdesign/core/ProgressBar';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {Tooltip} from '@astryxdesign/core/Tooltip';
import {EmptyState} from '@astryxdesign/core/EmptyState';
import {CodeBlock} from '@astryxdesign/core/CodeBlock';
import {MetadataList, MetadataListItem} from '@astryxdesign/core/MetadataList';
import {TextInput} from '@astryxdesign/core/TextInput';
import {TextArea} from '@astryxdesign/core/TextArea';
import {CheckboxInput} from '@astryxdesign/core/CheckboxInput';
import {FileInput} from '@astryxdesign/core/FileInput';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {Banner} from '@astryxdesign/core/Banner';
import {Heading} from '@astryxdesign/core/Heading';
import {Text} from '@astryxdesign/core/Text';
import {HStack, VStack} from '@astryxdesign/core/Stack';
import {Divider} from '@astryxdesign/core/Divider';
import {useToast, ToastViewport} from '@astryxdesign/core/Toast';

import {api, getStatus, pollJob, type Status} from './api';

type TabKey = 'workspace' | 'dossier' | 'search' | 'vault' | 'citations' | 'lab';
const TABS: Array<{key: TabKey; label: string; icon: string}> = [
  {key: 'workspace', label: 'Workspace', icon: '✦'},
  {key: 'dossier', label: 'Dossier', icon: '▤'},
  {key: 'search', label: 'Search', icon: '⌕'},
  {key: 'vault', label: 'Vault', icon: '⚿'},
  {key: 'citations', label: 'Citations', icon: '§'},
  {key: 'lab', label: 'Research lab', icon: '⚗'},
];

const LINKUP_OPS = [
  'search', 'fetch', 'research', 'research_get', 'research_list',
  'tasks', 'task_get', 'tasks_list', 'extract', 'extract_get',
  'extract_list', 'rewind_search', 'rewind_fetch', 'responses', 'credits',
] as const;

const LINKUP_DEFAULTS: Record<string, unknown> = {
  search: {q: 'article 1240 du Code civil', depth: 'standard', outputType: 'sourcedAnswer'},
  fetch: {url: 'https://www.legifrance.gouv.fr/'},
  research: {q: 'Conditions de la rupture brutale de relations commerciales', mode: 'answer', reasoningDepth: 'S', outputType: 'sourcedAnswer'},
  tasks: [{type: 'search', input: {q: 'article 1240 du Code civil', depth: 'flash', outputType: 'searchResults'}}, {type: 'fetch', input: {url: 'https://www.legifrance.gouv.fr/'}}],
  extract: {q: 'decisions citing article 1240', url: 'https://www.courdecassation.fr/'},
  rewind_search: {q: 'article 1240 du Code civil', asOf: '2024-01-01', maxResults: 10},
  rewind_fetch: {url: 'https://www.legifrance.gouv.fr/', asOf: '2024-01-01'},
  responses: {model: 'linkup-search', input: 'What does article 1240 of the Civil Code provide?'},
};

function Section({title, children, aside}: {title: string; children: ReactNode; aside?: ReactNode}) {
  return (
    <Card>
      <VStack gap={4}>
        <HStack gap={2} hAlign="center">
          <Heading level={3}>{title}</Heading>
          {aside}
        </HStack>
        {children}
      </VStack>
    </Card>
  );
}

function KV({label, value}: {label: string; value: ReactNode}) {
  return <MetadataListItem label={label}>{value}</MetadataListItem>;
}

function AppInner() {
  const toast = useToast();
  const [status, setStatus] = useState<Status | null>(null);
  const [tab, setTab] = useState<TabKey>('workspace');
  const [passphrase, setPassphrase] = useState('');
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [result, setResult] = useState<any>(null);
  const [query, setQuery] = useState("Que dit l'article 1240 du Code civil sur la responsabilité délictuelle ?");
  const [files, setFiles] = useState<File[]>([]);
  const [confirmErase, setConfirmErase] = useState(false);
  const [terms, setTerms] = useState('');
  const [linkupApiKey, setLinkupApiKey] = useState('');
  const [linkupDepth, setLinkupDepth] = useState('standard');
  const [linkupOutput, setLinkupOutput] = useState('sourcedAnswer');
  const [linkupOfficialOnly, setLinkupOfficialOnly] = useState(false);
  const [linkupGround, setLinkupGround] = useState(true);
  const [linkupVerify, setLinkupVerify] = useState(false);
  const [linkupBudget, setLinkupBudget] = useState('0.50');
  const [linkupOverride, setLinkupOverride] = useState('');
  const [apiOp, setApiOp] = useState<string>('search');
  const [apiId, setApiId] = useState('');
  const [apiBody, setApiBody] = useState(() => JSON.stringify(LINKUP_DEFAULTS.search, null, 2));
  const [apiQuery, setApiQuery] = useState('');
  const [apiResult, setApiResult] = useState<any>(null);

  const refresh = useCallback(async () => {
    try {
      setStatus(await getStatus());
    } catch (e) {
      toast({type: 'error', body: String((e as Error).message)});
    }
  }, [toast]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  async function unlock() {
    try {
      await api('/unlock', {json: {passphrase}});
      setPassphrase('');
      await refresh();
    } catch (e) {
      toast({type: 'error', body: (e as Error).message});
    }
  }

  async function withBusy(fn: () => Promise<void>) {
    setBusy(true);
    try {
      await fn();
    } catch (e) {
      toast({type: 'error', body: (e as Error).message});
    } finally {
      setBusy(false);
      setProgress(null);
      await refresh();
    }
  }

  async function loadSample() {
    await withBusy(async () => {
      setProgress(2);
      const ing = await api('/ingest-sample', {json: {}});
      setResult(ing);
      setProgress(50);
      const job = await api('/index', {json: {}});
      const finished = await pollJob(job.id, (j) => {
        if (j.total) setProgress(50 + Math.round((j.done / j.total) * 50));
      });
      if (finished.status !== 'done') throw new Error(finished.error || 'index failed');
      setProgress(100);
      toast({type: 'info', body: 'Sample dossier indexed.'});
    });
  }

  async function buildIndex() {
    await withBusy(async () => {
      const job = await api('/index', {json: {}});
      const finished = await pollJob(job.id, (j) => {
        if (j.total) setProgress(Math.round((j.done / j.total) * 100));
      });
      if (finished.status !== 'done') throw new Error(finished.error || 'index failed');
    });
  }

  async function ask() {
    await withBusy(async () => {
      const rawBudget = linkupBudget.trim();
      let budgetUsd: number | undefined;
      if (rawBudget) {
        budgetUsd = Number(rawBudget);
        if (!Number.isFinite(budgetUsd) || budgetUsd <= 0) {
          throw new Error('Budget guard (USD) must be a positive number.');
        }
      }
      setResult(await api('/ask', {json: {
        query,
        k: 6,
        depth: linkupDepth,
        output_type: linkupOutput,
        official_only: linkupOfficialOnly,
        ground_query: linkupGround,
        verify_authorities: linkupVerify,
        ...(budgetUsd !== undefined ? {budget_usd: budgetUsd} : {}),
        linkup_query: linkupOverride.trim() || undefined,
        linkup_api_key: linkupApiKey.trim() || undefined,
      }}));
    });
  }

  async function sendLinkupOperation() {
    await withBusy(async () => {
      let body: unknown;
      if (apiBody.trim()) {
        try {
          body = JSON.parse(apiBody);
        } catch {
          throw new Error('Le corps JSON de Linkup est invalide.');
        }
      }
      let query: unknown;
      if (apiQuery.trim()) {
        try {
          query = JSON.parse(apiQuery);
        } catch {
          throw new Error('Les query params JSON de Linkup sont invalides.');
        }
      }
      setApiResult(await api('/linkup/call', {json: {
        op: apiOp,
        id: apiId.trim() || undefined,
        body,
        query,
        linkup_api_key: linkupApiKey.trim() || undefined,
      }}));
    });
  }

  function selectLinkupOperation(next: string) {
    setApiOp(next);
    setApiId('');
    setApiQuery('');
    setApiBody(LINKUP_DEFAULTS[next] === undefined ? '' : JSON.stringify(LINKUP_DEFAULTS[next], null, 2));
  }

  async function uploadFiles() {
    if (!files.length) return;
    await withBusy(async () => {
      const fd = new FormData();
      fd.append('terms', terms);
      for (const f of files) fd.append('file', f, f.name);
      const res = await fetch('/api/ingest', {
        method: 'POST',
        headers: {'X-Linkup-SafeSearch-Token': (window as any).__TOKEN__ ?? ''},
        body: fd,
      });
      if (!res.ok) throw new Error(await res.text());
      setResult(await res.json());
    });
  }

  const ix = status?.corpus?.index;
  const hasCorpus = (status?.corpus?.docs?.length ?? 0) > 0;
  const live = !status?.mock_linkup;

  return (
    <Theme theme={neutralTheme}>
      <VStack gap={6} style={{maxWidth: 1240, margin: '0 auto', padding: '24px'}}>
        <HStack gap={4} hAlign="center">
          <Heading level={1}>Linkup SafeSearch</Heading>
          <Badge label={status?.version ?? '…'} variant="neutral" />
          <span style={{flex: 1}} />
          <Tooltip content="Local RAG × live Linkup, with an encrypted vault">
            <StatusDot variant={status?.unlocked ? 'success' : 'warning'} label={status?.unlocked ? 'vault unlocked' : 'vault locked'} isPulsing={busy} />
          </Tooltip>
          <Badge label={live ? 'Live Linkup API' : 'Mock Linkup'} variant={live ? 'success' : 'warning'} />
          {status && (
            <Badge
              label={status.detector ?? 'no ML'}
              variant={status.detector ? 'success' : 'warning'}
            />
          )}
          {status?.embedder && (
            <Badge label={`${status.embedder.model} · ${status.embedder.dims}d`} variant="info" />
          )}
        </HStack>

        {!status?.unlocked && (
          <VStack gap={4}>
            <Banner status="warning" title="Vault locked" description="Unlock the encrypted vault to load a dossier. The passphrase stays in server memory only." />
            <Card>
              <HStack gap={2} hAlign="center">
                <TextInput value={passphrase} onChange={(v: string) => setPassphrase(v)} placeholder="Passphrase (12+ characters)" type="password" label="Passphrase" />
                <Button label="Unlock" variant="primary" onClick={unlock} isDisabled={!passphrase} />
              </HStack>
            </Card>
          </VStack>
        )}

        <TabList value={tab} onChange={(v) => setTab(v as TabKey)}>
          {TABS.map((t) => <Tab key={t.key} value={t.key} label={`${t.icon} ${t.label}`} />)}
        </TabList>

        {busy && progress !== null && <ProgressBar label="Working" value={progress} />}

        {tab === 'workspace' && (
          <VStack gap={6}>
            <Section title="Combined research" aside={<Badge label="on-device + Linkup" variant="purple" />}>
              <VStack gap={4}>
                <TextArea value={query} onChange={(v: string) => setQuery(v)} label="Question" rows={3} />
                <HStack gap={2}>
                  <Button label={busy ? 'Working…' : 'Ask local + Linkup'} variant="primary" onClick={ask} isDisabled={busy || !ix} />
                  <Button label="Load sample dossier + index" variant="secondary" onClick={loadSample} isDisabled={busy || !status?.unlocked} />
                  <Button label="Build index" variant="secondary" onClick={buildIndex} isDisabled={busy || !status?.unlocked || !status?.corpus?.docs?.length} />
                </HStack>
                {!ix && <EmptyState title="No index yet" description="Load the sample dossier or build an index to start asking questions." />}
              </VStack>
            </Section>
            <Section title="Linkup settings">
              <VStack gap={3}>
                <TextInput value={linkupApiKey} onChange={(v: string) => setLinkupApiKey(v)} type="password" label="Linkup API key (optional)" placeholder="Uses LINKUP_API_KEY from .env when empty" />
                <label>Search depth <select value={linkupDepth} onChange={(e) => setLinkupDepth(e.target.value)}><option value="flash">flash</option><option value="fast">fast</option><option value="standard">standard</option><option value="deep">deep</option></select></label>
                <label>Output type <select value={linkupOutput} onChange={(e) => setLinkupOutput(e.target.value)}><option value="sourcedAnswer">sourcedAnswer</option><option value="searchResults">searchResults</option><option value="structured">structured</option></select></label>
                <label><input type="checkbox" checked={linkupOfficialOnly} onChange={(e) => setLinkupOfficialOnly(e.target.checked)} /> Restrict to official legal domains</label>
                <label><input type="checkbox" checked={linkupGround} onChange={(e) => setLinkupGround(e.target.checked)} /> Ground with local public references</label>
                <label><input type="checkbox" checked={linkupVerify} onChange={(e) => setLinkupVerify(e.target.checked)} /> Verify local authorities through Linkup</label>
                <TextInput value={linkupBudget} onChange={(v: string) => setLinkupBudget(v)} label="Budget guard (USD)" />
                <TextArea value={linkupOverride} onChange={(v: string) => setLinkupOverride(v)} label="Public Linkup query override (optional)" rows={2} />
                <Text>La clé saisie reste en mémoire dans cette page et n’est jamais enregistrée. Si elle est vide, le serveur utilise `LINKUP_API_KEY`.</Text>
              </VStack>
            </Section>
            {result?.local && (
              <Section title="Local RAG">
                <VStack gap={2}>
                  {(result.local.answer?.sentences ?? []).map((s: any, i: number) => (
                    <Text key={i}>{s.text} <Badge label={`[${s.citation}]`} variant="neutral" /></Text>
                  ))}
                  {(result.authorities ?? []).length > 0 && (
                    <HStack gap={1}>
                      {result.authorities.map((a: string, i: number) => <Badge key={i} label={a} variant="info" />)}
                    </HStack>
                  )}
                </VStack>
              </Section>
            )}
            {result?.linkup && (
              <Section title="Linkup · live web" aside={<Badge label={result.linkup.ok ? `HTTP ${result.linkup.status}` : 'blocked'} variant={result.linkup.ok ? 'success' : 'error'} />}>
                <VStack gap={2}>
                  {result.linkup.egress_blocked ? (
                    <Banner status="error" title="Egress blocked" description={result.linkup.error} />
                  ) : (
                    <>
                      <Text>{result.linkup.answer}</Text>
                      {(result.linkup.sources ?? []).map((s: any, i: number) => (
                        <HStack key={i} gap={2}><Badge label={`[${i + 1}]`} variant="neutral" /><a href={s.url} target="_blank" rel="noreferrer">{s.title || s.url}</a></HStack>
                      ))}
                    </>
                  )}
                  <CodeBlock code={JSON.stringify(result.linkup.sent?.body ?? {}, null, 2)} language="json" title="Exact outbound request" />
                </VStack>
              </Section>
            )}
          </VStack>
        )}

        {tab === 'dossier' && (
          <VStack gap={6}>
            <Section title="Pseudonymize files">
              <VStack gap={4}>
                <FileInput label="Dossier files" value={files} isMultiple onChange={(list: File | File[] | null) => setFiles(Array.isArray(list) ? list : list ? [list] : [])} />
                <TextInput value={terms} onChange={(v: string) => setTerms(v)} label="Known parties (one per line)" />
                <HStack gap={2}>
                  <Button label="Pseudonymize" variant="primary" onClick={uploadFiles} isDisabled={busy || !files.length || !status?.unlocked} />
                  <Button label="Try the sample dossier" variant="secondary" onClick={loadSample} isDisabled={busy || !status?.unlocked} />
                </HStack>
                <CheckboxInput label="ML detection (GLiNER2)" value={true} onChange={() => {}} />
                <CheckboxInput label="Known parties" value={true} onChange={() => {}} />
                <CheckboxInput label="French patterns" value={true} onChange={() => {}} />
              </VStack>
            </Section>
            {(status?.corpus?.docs?.length ?? 0) > 0 && (
              <Section title="Corpus">
                <MetadataList columns="multi">
                  <KV label="Documents" value={status!.corpus.docs.length} />
                  <KV label="Chunks" value={ix?.chunks ?? 0} />
                  <KV label="Dense" value={String(ix?.dense ?? false)} />
                  <KV label="Detector" value={status!.detector ?? 'none'} />
                </MetadataList>
              </Section>
            )}
          </VStack>
        )}

        {tab === 'search' && (
          <Section title="Corpus search" aside={ix ? <Badge label="indexed" variant="success" /> : hasCorpus ? <Badge label="lexical fallback" variant="warning" /> : <Badge label="not indexed" variant="warning" />}>
            {ix || hasCorpus ? (
              <VStack gap={2}>
                {!ix && <Text>Persisted corpus ready: lexical search works now. Build index for semantic ranking, citations and answers.</Text>}
                <TextInput value={query} onChange={(v: string) => setQuery(v)} label="Query" />
                <Button label="Search" variant="primary" onClick={async () => withBusy(async () => setResult(await api('/search', {json: {query, k: 6, mode: 'hybrid'}})))} isDisabled={busy} />
                {result?.results && (
                  <Table
                    data={result.results}
                    idKey="doc_id"
                    columns={[
                      {key: 'doc_id', header: 'Document', renderCell: (r: any) => String(r.doc_id)},
                      {key: 'score', header: 'Score', renderCell: (r: any) => Number(r.score).toFixed(3)},
                      {key: 'source', header: 'Source', renderCell: (r: any) => String(r.source)},
                    ]}
                  />
                )}
              </VStack>
            ) : <EmptyState title="No index" description="Build the index first." />}
          </Section>
        )}

        {tab === 'vault' && (
          <Section title="Find / forget a person">
            <VStack gap={4}>
              <TextInput value={terms} onChange={(v: string) => setTerms(v)} label="Identifiers (one per line)" />
              <HStack gap={2}>
                <Button label="Find" variant="secondary" onClick={async () => withBusy(async () => setResult(await api('/vault/find', {json: {queries: terms.split('\n')}})))} isDisabled={busy} />
                <Button label="Erase matches…" variant="destructive" onClick={() => setConfirmErase(true)} isDisabled={busy} />
              </HStack>
              <Divider />
              <Text>Rehydration: paste a model answer containing [TOKEN] values to restore them locally.</Text>
              <Button label="Rehydrate" variant="secondary" onClick={async () => withBusy(async () => setResult(await api('/rehydrate', {json: {text: query}})))} isDisabled={busy} />
              {result?.segments && <CodeBlock code={JSON.stringify(result.segments, null, 2)} language="json" title="Rehydrated" />}
            </VStack>
            <Dialog isOpen={confirmErase} onOpenChange={setConfirmErase} width={440}>
              <DialogHeader title="Erase matching tokens?" subtitle="This leaves tombstones; erased token numbers are never reused." onOpenChange={setConfirmErase} />
              <VStack gap={4}>
                <HStack gap={2}>
                  <Button label="Cancel" variant="secondary" onClick={() => setConfirmErase(false)} />
                  <Button label="Erase" variant="destructive" onClick={async () => {setConfirmErase(false); await withBusy(async () => setResult(await api('/vault/forget', {json: {queries: terms.split('\n'), confirm: true}})));}} />
                </HStack>
              </VStack>
            </Dialog>
          </Section>
        )}

        {tab === 'citations' && (
          <Section title="Citation check">
            <VStack gap={2}>
              <TextInput value={query} onChange={(v: string) => setQuery(v)} label="Legal citation" />
              <TextInput value={linkupApiKey} onChange={(v: string) => setLinkupApiKey(v)} type="password" label="Linkup API key (optional)" placeholder="Uses LINKUP_API_KEY from .env when empty" />
              <Button label="Verify" variant="primary" onClick={async () => withBusy(async () => setResult(await api('/cite', {json: {text: query, linkup_api_key: linkupApiKey.trim() || undefined}})))} isDisabled={busy} />
              {result && <CodeBlock code={JSON.stringify(result, null, 2)} language="json" />}
            </VStack>
          </Section>
        )}

        {tab === 'lab' && (
          <VStack gap={6}>
            <Section title="Retrieval evaluation">
              <Button label="Run search eval" variant="secondary" onClick={async () => withBusy(async () => setResult(await api('/search/eval', {method: 'GET'})))} isDisabled={busy} />
              {result?.rows && <CodeBlock code={JSON.stringify(result.rows, null, 2)} language="json" />}
            </Section>
            <Section title="Linkup API explorer">
              <VStack gap={3}>
                <Text>Accès aux opérations publiques disponibles : Search, Fetch, Research, Tasks, Extract, Rewind, Responses et Credits. Le corps est envoyé après validation locale et contrôle d’egress.</Text>
                <TextInput value={linkupApiKey} onChange={(v: string) => setLinkupApiKey(v)} type="password" label="Linkup API key (optional)" placeholder="Uses LINKUP_API_KEY from .env when empty" />
                <label>Operation <select value={apiOp} onChange={(e) => selectLinkupOperation(e.target.value)}>{LINKUP_OPS.map((op) => <option key={op} value={op}>{op}</option>)}</select></label>
                {apiOp.endsWith('_get') && <TextInput value={apiId} onChange={(v: string) => setApiId(v)} label="Operation id" placeholder="research-... / task-... / extract-..." />}
                <TextArea value={apiBody} onChange={(v: string) => setApiBody(v)} label="JSON body (empty for GET/list/credits)" rows={10} />
                {(apiOp.endsWith('_list') || apiOp === 'tasks_list') && <TextArea value={apiQuery} onChange={(v: string) => setApiQuery(v)} label="JSON query params (optional)" placeholder={'{"page":1,"pageSize":10,"status":["pending","processing"]}'} rows={3} />}
                <Button label={busy ? 'Calling…' : 'Call Linkup'} variant="primary" onClick={sendLinkupOperation} isDisabled={busy || (apiOp.endsWith('_get') && !apiId.trim())} />
                {apiResult && <CodeBlock code={JSON.stringify(apiResult, null, 2)} language="json" title="Linkup response" />}
              </VStack>
            </Section>
            <Section title="System status">
              <MetadataList columns="multi">
                <KV label="Version" value={status?.version ?? '…'} />
                <KV label="Detector" value={status?.detector ?? 'none'} />
                <KV label="Embeddings" value={status?.embedder?.model ?? 'none'} />
                <KV label="Dims" value={status?.embedder?.dims ?? 0} />
                <KV label="Multilingual" value={String(status?.embedder?.multilingual ?? false)} />
                <KV label="Semantic" value={String(status?.embedder?.semantic ?? false)} />
                <KV label="OCR" value={String(status?.ocr_built ?? false)} />
                <KV label="Linkup key" value={String(status?.linkup_key_configured ?? false)} />
              </MetadataList>
            </Section>
          </VStack>
        )}
      </VStack>
    </Theme>
  );
}

export default function App() {
  return <><AppInner /><ToastViewport position="bottomEnd" maxVisible={3} /></>;
}
