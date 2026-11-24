import {
  type FormEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import {
  LayoutContent,
  VStack,
  HStack,
  StackItem,
} from '@astryxdesign/core/Layout';
import {Center} from '@astryxdesign/core/Center';
import {Heading, Text} from '@astryxdesign/core/Text';
import {Card} from '@astryxdesign/core/Card';
import {Banner} from '@astryxdesign/core/Banner';
import {Badge} from '@astryxdesign/core/Badge';
import {Table, proportional, type TableColumn} from '@astryxdesign/core/Table';
import {TextInput} from '@astryxdesign/core/TextInput';
import {Selector} from '@astryxdesign/core/Selector';
import {Switch} from '@astryxdesign/core/Switch';
import {
  ToggleButton,
  ToggleButtonGroup,
} from '@astryxdesign/core/ToggleButton';
import {Button} from '@astryxdesign/core/Button';
import {IconButton} from '@astryxdesign/core/IconButton';
import {Icon} from '@astryxdesign/core/Icon';
import {Divider} from '@astryxdesign/core/Divider';
import {useAnnounce} from '@astryxdesign/core/hooks';
import {
  ArrowPathIcon,
  BeakerIcon,
  MagnifyingGlassIcon,
  PencilSquareIcon,
  PlusIcon,
  TrashIcon,
} from '@heroicons/react/24/outline';
import type {
  GoogleSheetWorkbookConfig,
  UserRole,
  VerifiedKnowledgeEntry,
} from '../data/clinicalData';
import {ConfirmDialog} from './ConfirmDialog';
import type {TeachCorrectionDraft} from './TeachCorrectionDialog';

export interface KnowledgeMemoryViewProps {
  workbooks: GoogleSheetWorkbookConfig[];
  refreshToken: number;
  onRequestOpenTeach: (draft: TeachCorrectionDraft) => void;
  onKnowledgeCountChange?: (count: number) => void;
}

interface KnowledgeTestResult {
  pinned: VerifiedKnowledgeEntry[];
  matched: Array<{score: number; entry: VerifiedKnowledgeEntry}>;
}

export function KnowledgeMemoryView({
  workbooks,
  refreshToken,
  onRequestOpenTeach,
  onKnowledgeCountChange,
}: KnowledgeMemoryViewProps) {
  const announce = useAnnounce();
  const [entries, setEntries] = useState<VerifiedKnowledgeEntry[]>([]);
  const [summary, setSummary] = useState<{
    total: number;
    active: number;
    pinned: number;
    total_hits: number;
  }>({total: 0, active: 0, pinned: 0, total_hits: 0});
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [busyIds, setBusyIds] = useState<ReadonlySet<string>>(
    () => new Set<string>(),
  );
  const [searchText, setSearchText] = useState<string>('');
  const [filterMode, setFilterMode] = useState<
    'all' | 'fact' | 'rule' | 'pinned' | 'paused'
  >('all');
  const [statusBanner, setStatusBanner] = useState<
    {type: 'success' | 'warning' | 'error'; message: string} | undefined
  >(undefined);
  const [entryPendingDelete, setEntryPendingDelete] =
    useState<VerifiedKnowledgeEntry | null>(null);

  const [testQuery, setTestQuery] = useState<string>('');
  const [testRole, setTestRole] = useState<UserRole>('user');
  const [testWorkbook, setTestWorkbook] = useState<string>('');
  const [isTesting, setIsTesting] = useState<boolean>(false);
  const [testError, setTestError] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<KnowledgeTestResult | null>(null);

  const onKnowledgeCountChangeRef = useRef(onKnowledgeCountChange);
  useEffect(() => {
    onKnowledgeCountChangeRef.current = onKnowledgeCountChange;
  }, [onKnowledgeCountChange]);

  const fetchAbortRef = useRef<AbortController | null>(null);
  const testAbortRef = useRef<AbortController | null>(null);

  const markBusy = useCallback((id: string, busy: boolean) => {
    setBusyIds(prev => {
      const next = new Set(prev);
      if (busy) {
        next.add(id);
      } else {
        next.delete(id);
      }
      return next;
    });
  }, []);

  const fetchEntries = useCallback(async (signal?: AbortSignal) => {
    setIsLoading(true);
    try {
      const res = await fetch('/api/admin/knowledge', {
        credentials: 'include',
        signal,
      });
      if (signal?.aborted) {
        return;
      }
      if (!res.ok) {
        const err = (await res.json().catch(() => ({}))) as {detail?: string};
        if (signal?.aborted) {
          return;
        }
        const msg =
          err.detail ?? `Failed to load HAMAKA memory (HTTP ${res.status}).`;
        setStatusBanner({type: 'error', message: msg});
        announce(msg);
        return;
      }
      const data = (await res.json()) as {
        entries?: VerifiedKnowledgeEntry[];
        summary?: {
          total: number;
          active: number;
          pinned: number;
          total_hits: number;
        };
      };
      if (signal?.aborted) {
        return;
      }
      if (Array.isArray(data.entries)) {
        setEntries(data.entries);
      }
      if (data.summary) {
        setSummary(data.summary);
        onKnowledgeCountChangeRef.current?.(data.summary.active);
      }
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        const msg = 'Unable to reach server to load verified knowledge.';
        setStatusBanner({type: 'error', message: msg});
        announce(msg);
      }
    } finally {
      if (!signal?.aborted) {
        setIsLoading(false);
      }
    }
  }, [announce]);

  const reloadEntries = useCallback(() => {
    fetchAbortRef.current?.abort();
    const controller = new AbortController();
    fetchAbortRef.current = controller;
    void fetchEntries(controller.signal);
  }, [fetchEntries]);

  useEffect(() => {
    const controller = new AbortController();
    fetchAbortRef.current = controller;
    void fetchEntries(controller.signal);
    return () => {
      fetchAbortRef.current?.abort();
      testAbortRef.current?.abort();
    };
  }, [fetchEntries, refreshToken]);

  const handleToggleField = async (
    entry: VerifiedKnowledgeEntry,
    field: 'is_active' | 'is_pinned',
    nextVal: boolean,
  ) => {
    if (busyIds.has(entry.id)) {
      return;
    }
    markBusy(entry.id, true);
    setStatusBanner(undefined);
    try {
      const res = await fetch(
        `/api/admin/knowledge/${encodeURIComponent(entry.id)}`,
        {
          method: 'PATCH',
          credentials: 'include',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({[field]: nextVal}),
        },
      );
      if (!res.ok) {
        const err = (await res.json().catch(() => ({}))) as {detail?: string};
        const msg = err.detail ?? 'Could not update rule status.';
        setStatusBanner({type: 'error', message: msg});
        announce(msg);
        return;
      }
      announce(`${entry.title} ${nextVal ? 'enabled' : 'paused'}`);
      reloadEntries();
    } catch {
      const msg = 'Network error while updating rule.';
      setStatusBanner({type: 'error', message: msg});
      announce(msg);
    } finally {
      markBusy(entry.id, false);
    }
  };

  const handleDeleteEntry = async (target: VerifiedKnowledgeEntry) => {
    if (busyIds.has(target.id)) {
      return;
    }
    markBusy(target.id, true);
    setStatusBanner(undefined);
    try {
      const res = await fetch(
        `/api/admin/knowledge/${encodeURIComponent(target.id)}`,
        {
          method: 'DELETE',
          credentials: 'include',
        },
      );
      if (!res.ok) {
        const err = (await res.json().catch(() => ({}))) as {detail?: string};
        const msg = err.detail ?? 'Could not delete rule.';
        setStatusBanner({type: 'error', message: msg});
        announce(msg);
        return;
      }
      const msg = `Removed "${target.title}" from HAMAKA memory.`;
      setStatusBanner({type: 'success', message: msg});
      announce(msg);
      setEntryPendingDelete(null);
      reloadEntries();
    } catch {
      const msg = 'Network error while deleting rule.';
      setStatusBanner({type: 'error', message: msg});
      announce(msg);
    } finally {
      markBusy(target.id, false);
    }
  };

  const handleRunTestMatch = async (event?: FormEvent<HTMLFormElement>) => {
    event?.preventDefault();
    if (!testQuery.trim()) {
      return;
    }
    testAbortRef.current?.abort();
    const controller = new AbortController();
    testAbortRef.current = controller;
    setIsTesting(true);
    setTestError(null);
    try {
      const res = await fetch('/api/admin/knowledge/test', {
        method: 'POST',
        credentials: 'include',
        headers: {'Content-Type': 'application/json'},
        signal: controller.signal,
        body: JSON.stringify({
          query: testQuery.trim(),
          role: testRole,
          workbook_keys: testWorkbook ? [testWorkbook] : [],
        }),
      });
      if (controller.signal.aborted) {
        return;
      }
      if (!res.ok) {
        const err = (await res.json().catch(() => ({}))) as {detail?: string};
        const msg = err.detail ?? `Test match failed (HTTP ${res.status}).`;
        setTestError(msg);
        setTestResult(null);
        announce(msg);
        return;
      }
      const data = (await res.json()) as KnowledgeTestResult;
      if (!controller.signal.aborted) {
        setTestResult(data);
        announce(
          `${data.pinned.length} pinned and ${data.matched.length} matched rules`,
        );
      }
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        const msg = 'Network error while running test match.';
        setTestError(msg);
        setTestResult(null);
        announce(msg);
      }
    } finally {
      if (!controller.signal.aborted) {
        setIsTesting(false);
      }
    }
  };

  const filteredEntries = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    return entries.filter(item => {
      if (filterMode === 'fact' && item.entry_type !== 'fact') return false;
      if (filterMode === 'rule' && item.entry_type !== 'rule') return false;
      if (filterMode === 'pinned' && !item.is_pinned) return false;
      if (filterMode === 'paused' && item.is_active && !item.is_expired)
        return false;
      if (!q) return true;
      const hay = `${item.title} ${item.question_pattern} ${item.verified_answer} ${item.workbook_scope}`.toLowerCase();
      return hay.includes(q);
    });
  }, [entries, filterMode, searchText]);

  const columns: TableColumn<VerifiedKnowledgeEntry>[] = [
    {
      key: 'title',
      header: 'Verified Rule / Answer',
      width: proportional(1.9),
      renderCell: row => (
        <VStack gap={0.5}>
          <HStack gap={1.5} vAlign="center" wrap="wrap">
            <Text type="label" weight="semibold">
              {row.title}
            </Text>
            <Text type="supporting" color="secondary">
              {row.entry_type === 'rule' ? '· Rule' : '· Fact'}
            </Text>
            {row.is_pinned ? <Badge label="Pinned" variant="teal" /> : null}
            {row.is_expired ? (
              <Badge label="Expired" variant="warning" />
            ) : null}
          </HStack>
          <Text type="supporting" color="secondary">
            {row.verified_answer.length > 130
              ? `${row.verified_answer.slice(0, 130)}…`
              : row.verified_answer}
          </Text>
          {row.question_pattern ? (
            <Text type="supporting" color="secondary">
              {`Trigger: ${row.question_pattern.slice(0, 90)}`}
            </Text>
          ) : null}
        </VStack>
      ),
    },
    {
      key: 'scope',
      header: 'Scope & RBAC',
      width: proportional(0.95),
      renderCell: row => (
        <VStack gap={0.5}>
          <Text type="supporting" weight="semibold">
            {row.workbook_scope ? `@${row.workbook_scope}` : 'Global'}
          </Text>
          <Text type="supporting" color="secondary">
            {row.access_scope === 'admin'
              ? 'Admin Only'
              : row.access_scope === 'staff'
                ? 'Staff & Admin'
                : 'All Roles'}
          </Text>
          {row.expires_at ? (
            <Text type="supporting" color="secondary">
              {`Exp: ${row.expires_at.slice(0, 10)}`}
            </Text>
          ) : null}
        </VStack>
      ),
    },
    {
      key: 'usage',
      header: 'Usage',
      width: proportional(0.6),
      renderCell: row => (
        <VStack gap={0.5}>
          <Text type="supporting" weight="semibold" hasTabularNumbers>
            {`${row.usage_count} hit(s)`}
          </Text>
          <Text type="supporting" color="secondary">
            {row.updated_by || row.created_by || 'Admin'}
          </Text>
        </VStack>
      ),
    },
    {
      key: 'active',
      header: 'Active',
      width: proportional(0.55),
      renderCell: row => (
        <Switch
          label={`Toggle ${row.title} active`}
          isLabelHidden
          size="sm"
          value={row.is_active}
          isDisabled={busyIds.has(row.id)}
          onChange={checked => {
            void handleToggleField(row, 'is_active', checked);
          }}
        />
      ),
    },
    {
      key: 'actions',
      header: 'Actions',
      width: proportional(0.6),
      renderCell: row => (
        <HStack gap={1} vAlign="center">
          <IconButton
            label={`Edit ${row.title}`}
            tooltip="Edit rule"
            variant="ghost"
            size="sm"
            icon={<Icon icon={PencilSquareIcon} size="sm" />}
            isDisabled={busyIds.has(row.id)}
            onClick={() =>
              onRequestOpenTeach({
                draftKey: `edit-${row.id}-${Date.now()}`,
                existingId: row.id,
                title: row.title,
                entryType: row.entry_type,
                questionPattern: row.question_pattern,
                wrongAnswer: row.wrong_answer,
                verifiedAnswer: row.verified_answer,
                workbookScope: row.workbook_scope,
                accessScope: row.access_scope,
                isPinned: row.is_pinned,
                isActive: row.is_active,
                expiresAt: row.expires_at ?? '',
                allowReAnswer: false,
              })
            }
          />
          <IconButton
            label={`Delete ${row.title}`}
            tooltip="Delete rule"
            variant="ghost"
            size="sm"
            icon={<Icon icon={TrashIcon} size="sm" />}
            isDisabled={busyIds.has(row.id)}
            onClick={() => setEntryPendingDelete(row)}
          />
        </HStack>
      ),
    },
  ];

  const isDeletingTarget =
    entryPendingDelete != null && busyIds.has(entryPendingDelete.id);

  return (
    <LayoutContent padding={6}>
      <Center width="100%">
        <VStack gap={5} width="100%" maxWidth={1080}>
          <HStack gap={3} hAlign="between" vAlign="center" wrap="wrap" width="100%">
            <VStack gap={0.5}>
              <Heading level={2}>Learned Rules & Corrections</Heading>
              <Text type="supporting" color="secondary">
                Admin-verified facts, corrections, and interpretation rules applied across chats without breaking prefix caching.
              </Text>
            </VStack>
            <HStack gap={2} vAlign="center">
              <Button
                label="Refresh"
                variant="ghost"
                size="sm"
                icon={<Icon icon={ArrowPathIcon} size="sm" />}
                isLoading={isLoading}
                onClick={reloadEntries}
              />
              <Button
                label="Add Verified Rule"
                variant="primary"
                size="sm"
                icon={<Icon icon={PlusIcon} size="sm" />}
                onClick={() =>
                  onRequestOpenTeach({
                    draftKey: `new-${Date.now()}`,
                    questionPattern: '',
                    entryType: 'rule',
                    accessScope: 'user',
                    isActive: true,
                    allowReAnswer: false,
                  })
                }
              />
            </HStack>
          </HStack>

          {statusBanner ? (
            <Banner
              status={statusBanner.type}
              title={statusBanner.message}
              isDismissable
              collapsible={false}
              onDismiss={() => setStatusBanner(undefined)}
            />
          ) : null}

          <HStack gap={3} wrap="wrap" width="100%">
            <StackItem size="fill">
              <Card variant="muted" padding={4}>
                <VStack gap={0.5}>
                  <Text type="supporting" color="secondary">
                    Total Learned
                  </Text>
                  <Text type="large" weight="semibold" hasTabularNumbers>
                    {String(summary.total)}
                  </Text>
                </VStack>
              </Card>
            </StackItem>
            <StackItem size="fill">
              <Card variant="muted" padding={4}>
                <VStack gap={0.5}>
                  <Text type="supporting" color="secondary">
                    Active Rules
                  </Text>
                  <Text type="large" weight="semibold" hasTabularNumbers>
                    {String(summary.active)}
                  </Text>
                </VStack>
              </Card>
            </StackItem>
            <StackItem size="fill">
              <Card variant="muted" padding={4}>
                <VStack gap={0.5}>
                  <Text type="supporting" color="secondary">
                    Pinned (Always On)
                  </Text>
                  <Text type="large" weight="semibold" hasTabularNumbers>
                    {String(summary.pinned)}
                  </Text>
                </VStack>
              </Card>
            </StackItem>
            <StackItem size="fill">
              <Card variant="muted" padding={4}>
                <VStack gap={0.5}>
                  <Text type="supporting" color="secondary">
                    Total Prompt Hits
                  </Text>
                  <Text type="large" weight="semibold" hasTabularNumbers>
                    {String(summary.total_hits)}
                  </Text>
                </VStack>
              </Card>
            </StackItem>
          </HStack>

          <HStack gap={3} hAlign="between" vAlign="center" wrap="wrap" width="100%">
            <StackItem size="fill">
              <TextInput
                label="Search rules"
                isLabelHidden
                value={searchText}
                onChange={setSearchText}
                placeholder="Search title, trigger, answer, or @Workbook…"
                startIcon={MagnifyingGlassIcon}
                hasClear
                width="100%"
              />
            </StackItem>
            <ToggleButtonGroup
              label="Filter learned rules"
              type="single"
              size="sm"
              value={filterMode}
              onChange={next => {
                if (
                  next === 'all' ||
                  next === 'fact' ||
                  next === 'rule' ||
                  next === 'pinned' ||
                  next === 'paused'
                ) {
                  setFilterMode(next);
                }
              }}>
              <ToggleButton value="all" label="All">
                All
              </ToggleButton>
              <ToggleButton value="fact" label="Facts">
                Facts
              </ToggleButton>
              <ToggleButton value="rule" label="Rules">
                Rules
              </ToggleButton>
              <ToggleButton value="pinned" label="Pinned">
                Pinned
              </ToggleButton>
              <ToggleButton value="paused" label="Paused / Expired">
                Paused
              </ToggleButton>
            </ToggleButtonGroup>
          </HStack>

          {filteredEntries.length === 0 ? (
            <Card variant="muted" padding={5}>
              <VStack gap={1.5} hAlign="center" width="100%">
                <Text type="body" color="secondary">
                  No verified rules match this filter yet.
                </Text>
                <Text type="supporting" color="secondary">
                  Click &quot;Correct &amp; Teach&quot; under any HAMAKA chat reply or click &quot;Add Verified Rule&quot; above.
                </Text>
              </VStack>
            </Card>
          ) : (
            <Table data={filteredEntries} columns={columns} idKey="id" />
          )}

          <Divider />

          <Card variant="muted" padding={4}>
            <form
              onSubmit={e => {
                void handleRunTestMatch(e);
              }}>
              <VStack gap={3} width="100%">
                <HStack gap={2} vAlign="center">
                  <Icon icon={BeakerIcon} size="sm" color="accent" />
                  <Heading level={3}>Test Match Simulator (0 API Tokens)</Heading>
                </HStack>
                <Text type="supporting" color="secondary">
                  Preview which pinned and semantically matched rules fire for any role and question before going live.
                </Text>
                {testError ? (
                  <Banner status="error" title={testError} collapsible={false} />
                ) : null}
                <HStack gap={3} vAlign="end" wrap="wrap" width="100%">
                  <StackItem size="fill">
                    <TextInput
                      label="Sample Question"
                      value={testQuery}
                      onChange={setTestQuery}
                      placeholder="e.g., How much is formal rehab or what are Residential enrollees called?"
                      width="100%"
                    />
                  </StackItem>
                  <Selector
                    label="Simulate Role"
                    value={testRole}
                    options={[
                      {value: 'user', label: 'User (Level 1)'},
                      {value: 'staff', label: 'Staff (Level 2)'},
                      {value: 'admin', label: 'Admin (Level 3)'},
                    ]}
                    onChange={next => {
                      if (
                        next === 'user' ||
                        next === 'staff' ||
                        next === 'admin'
                      ) {
                        setTestRole(next);
                      }
                    }}
                    width={175}
                  />
                  <Selector
                    label="Active @Workbook"
                    value={testWorkbook}
                    options={[
                      {value: '', label: 'None (Global)'},
                      ...workbooks.map(wb => ({
                        value: wb.mentionKey,
                        label: `@${wb.mentionKey}`,
                      })),
                    ]}
                    onChange={next => setTestWorkbook(next ?? '')}
                    width={200}
                  />
                  <Button
                    label="Test Match"
                    variant="primary"
                    size="md"
                    isLoading={isTesting}
                    onClick={() => {
                      void handleRunTestMatch();
                    }}
                  />
                </HStack>

                {testResult ? (
                  <VStack gap={2} width="100%">
                    <Text type="supporting" weight="semibold">
                      {`Pinned in Static Prefix (${testResult.pinned.length}) · Dynamic Matches (${testResult.matched.length})`}
                    </Text>
                    {testResult.pinned.map(item => (
                      <Text key={`pin-${item.id}`} type="supporting">
                        {`[PINNED · ${item.access_scope.toUpperCase()}] ${item.title} => ${item.verified_answer}`}
                      </Text>
                    ))}
                    {testResult.matched.map(hit => (
                      <Text key={`hit-${hit.entry.id}`} type="supporting">
                        {`[MATCH ${hit.score} · ${hit.entry.access_scope.toUpperCase()}] ${hit.entry.title} => ${hit.entry.verified_answer}`}
                      </Text>
                    ))}
                    {testResult.pinned.length === 0 &&
                    testResult.matched.length === 0 ? (
                      <Text type="supporting" color="secondary">
                        No verified rules fired for this query and role.
                      </Text>
                    ) : null}
                  </VStack>
                ) : null}
              </VStack>
            </form>
          </Card>

          <ConfirmDialog
            isOpen={entryPendingDelete != null}
            onOpenChange={open => {
              if (!open && !isDeletingTarget) {
                setEntryPendingDelete(null);
              }
            }}
            title="Delete verified rule?"
            subtitle={entryPendingDelete?.title}
            description="HAMAKA will stop using this verified answer or interpretation rule in future chats."
            confirmLabel="Delete Rule"
            isDestructive
            isLoading={isDeletingTarget}
            onConfirm={async () => {
              if (entryPendingDelete) {
                await handleDeleteEntry(entryPendingDelete);
              }
            }}
          />
        </VStack>
      </Center>
    </LayoutContent>
  );
}
