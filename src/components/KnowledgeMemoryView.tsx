import {useCallback, useEffect, useMemo, useRef, useState} from 'react';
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
import {Token} from '@astryxdesign/core/Token';
import {Table, proportional, type TableColumn} from '@astryxdesign/core/Table';
import {TextInput} from '@astryxdesign/core/TextInput';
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
  ArrowDownTrayIcon,
  ArrowPathIcon,
  ArrowUpTrayIcon,
  BookmarkIcon as BookmarkOutlineIcon,
  DocumentDuplicateIcon,
  MagnifyingGlassIcon,
  PencilSquareIcon,
  PlusIcon,
  TrashIcon,
} from '@heroicons/react/24/outline';
import {BookmarkIcon as BookmarkSolidIcon} from '@heroicons/react/24/solid';
import type {
  GoogleSheetWorkbookConfig,
  VerifiedKnowledgeEntry,
} from '../data/clinicalData';
import {AdminTelemetryPulseCard} from './AdminTelemetryPulseCard';
import {ConfirmDialog} from './ConfirmDialog';
import {FeedbackLearningPanel} from './FeedbackLearningPanel';
import {KnowledgeImportDialog} from './KnowledgeImportDialog';
import {KnowledgeTestSimulator} from './KnowledgeTestSimulator';
import {ReferenceDocsManager} from './ReferenceDocsManager';
import type {TeachCorrectionDraft} from './TeachCorrectionDialog';

export interface KnowledgeMemoryViewProps {
  workbooks: GoogleSheetWorkbookConfig[];
  refreshToken: number;
  onRequestOpenTeach: (draft: TeachCorrectionDraft) => void;
  onKnowledgeCountChange?: (count: number) => void;
  onRunPromptInChat?: (prompt: string) => void;
}

interface KnowledgeSummary {
  total: number;
  active: number;
  pinned: number;
  max_pinned: number;
  expired: number;
  unused: number;
  total_hits: number;
}

const DEFAULT_SUMMARY: KnowledgeSummary = {
  total: 0,
  active: 0,
  pinned: 0,
  max_pinned: 10,
  expired: 0,
  unused: 0,
  total_hits: 0,
};

type RuleFilterMode =
  | 'all'
  | 'fact'
  | 'rule'
  | 'pinned'
  | 'expired'
  | 'unused'
  | 'paused';

export function KnowledgeMemoryView({
  workbooks,
  refreshToken,
  onRequestOpenTeach,
  onKnowledgeCountChange,
  onRunPromptInChat,
}: KnowledgeMemoryViewProps) {
  const announce = useAnnounce();
  const [entries, setEntries] = useState<VerifiedKnowledgeEntry[]>([]);
  const [summary, setSummary] = useState<KnowledgeSummary>(DEFAULT_SUMMARY);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [busyIds, setBusyIds] = useState<ReadonlySet<string>>(
    () => new Set<string>(),
  );
  const [activeSection, setActiveSection] = useState<
    'rules' | 'feedback' | 'docs'
  >('rules');
  const [openTriageCount, setOpenTriageCount] = useState<number>(0);
  const [searchText, setSearchText] = useState<string>('');
  const [filterMode, setFilterMode] = useState<RuleFilterMode>('all');
  const [statusBanner, setStatusBanner] = useState<
    {type: 'success' | 'warning' | 'error'; message: string} | undefined
  >(undefined);
  const [entryPendingDelete, setEntryPendingDelete] =
    useState<VerifiedKnowledgeEntry | null>(null);
  const [isImportOpen, setIsImportOpen] = useState<boolean>(false);

  const onKnowledgeCountChangeRef = useRef(onKnowledgeCountChange);
  useEffect(() => {
    onKnowledgeCountChangeRef.current = onKnowledgeCountChange;
  }, [onKnowledgeCountChange]);

  const fetchAbortRef = useRef<AbortController | null>(null);
  const feedbackBadgeAbortRef = useRef<AbortController | null>(null);
  const actionAbortRef = useRef<AbortController | null>(null);
  const busyIdsRef = useRef<Set<string>>(new Set());

  const markBusy = useCallback((id: string, busy: boolean) => {
    if (busy) {
      busyIdsRef.current.add(id);
    } else {
      busyIdsRef.current.delete(id);
    }
    setBusyIds(new Set(busyIdsRef.current));
  }, []);

  const fetchEntries = useCallback(
    async (signal?: AbortSignal) => {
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
          summary?: Partial<KnowledgeSummary>;
        };
        if (signal?.aborted) {
          return;
        }
        setStatusBanner(prev => (prev?.type === 'error' ? undefined : prev));
        if (Array.isArray(data.entries)) {
          setEntries(data.entries);
        }
        if (data.summary) {
          const merged: KnowledgeSummary = {
            ...DEFAULT_SUMMARY,
            ...data.summary,
          };
          setSummary(merged);
          onKnowledgeCountChangeRef.current?.(merged.active);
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
    },
    [announce],
  );

  const reloadEntries = useCallback(() => {
    fetchAbortRef.current?.abort();
    const controller = new AbortController();
    fetchAbortRef.current = controller;
    void fetchEntries(controller.signal);
  }, [fetchEntries]);

  useEffect(() => {
    const controller = new AbortController();
    fetchAbortRef.current = controller;
    actionAbortRef.current = new AbortController();
    void fetchEntries(controller.signal);
    return () => {
      fetchAbortRef.current?.abort();
      actionAbortRef.current?.abort();
    };
  }, [fetchEntries, refreshToken]);

  useEffect(() => {
    if (activeSection === 'feedback') {
      return;
    }
    feedbackBadgeAbortRef.current?.abort();
    const badgeCtrl = new AbortController();
    feedbackBadgeAbortRef.current = badgeCtrl;
    void fetch('/api/admin/feedback', {
      credentials: 'include',
      signal: badgeCtrl.signal,
    })
      .then(res => (res.ok ? res.json() : null))
      .then(
        (data: {summary?: {open_triage_count?: number}} | null) => {
          if (
            !badgeCtrl.signal.aborted &&
            typeof data?.summary?.open_triage_count === 'number'
          ) {
            setOpenTriageCount(data.summary.open_triage_count);
          }
        },
      )
      .catch(() => {
        // Ignore transient badge fetch errors
      });
    return () => {
      badgeCtrl.abort();
    };
  }, [activeSection, refreshToken]);

  const handleToggleField = useCallback(
    async (
      entry: VerifiedKnowledgeEntry,
      field: 'is_active' | 'is_pinned',
      nextVal: boolean,
    ) => {
      if (busyIdsRef.current.has(entry.id)) {
        return;
      }
      const actionSignal = actionAbortRef.current?.signal;
      if (actionSignal?.aborted) {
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
            signal: actionSignal,
            body: JSON.stringify({[field]: nextVal}),
          },
        );
        if (actionSignal?.aborted) {
          return;
        }
        if (!res.ok) {
          const err = (await res.json().catch(() => ({}))) as {detail?: string};
          const msg = err.detail ?? 'Could not update rule status.';
          setStatusBanner({type: 'error', message: msg});
          announce(msg);
          return;
        }
        const verb =
          field === 'is_pinned'
            ? nextVal
              ? 'pinned'
              : 'unpinned'
            : nextVal
              ? 'enabled'
              : 'paused';
        announce(`${entry.title} ${verb}`);
        reloadEntries();
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          const msg = 'Network error while updating rule.';
          setStatusBanner({type: 'error', message: msg});
          announce(msg);
        }
      } finally {
        if (!actionSignal?.aborted) {
          markBusy(entry.id, false);
        }
      }
    },
    [announce, markBusy, reloadEntries],
  );

  const handleDeleteEntry = useCallback(
    async (target: VerifiedKnowledgeEntry) => {
      if (busyIdsRef.current.has(target.id)) {
        return;
      }
      const actionSignal = actionAbortRef.current?.signal;
      if (actionSignal?.aborted) {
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
            signal: actionSignal,
          },
        );
        if (actionSignal?.aborted) {
          return;
        }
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
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          const msg = 'Network error while deleting rule.';
          setStatusBanner({type: 'error', message: msg});
          announce(msg);
        }
      } finally {
        if (!actionSignal?.aborted) {
          markBusy(target.id, false);
        }
      }
    },
    [announce, markBusy, reloadEntries],
  );

  const handleExportJson = useCallback(() => {
    const payload = {
      exported_at: new Date().toISOString(),
      entries: entries.map(item => ({
        title: item.title,
        entry_type: item.entry_type,
        question_pattern: item.question_pattern,
        wrong_answer: item.wrong_answer,
        verified_answer: item.verified_answer,
        workbook_scope: item.workbook_scope,
        access_scope: item.access_scope,
        is_pinned: item.is_pinned,
        is_active: item.is_active,
        expires_at: item.expires_at,
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `hamaka-verified-rules-${new Date().toISOString().slice(0, 10)}.json`;
    link.click();
    URL.revokeObjectURL(url);
    const msg = `Exported ${entries.length} rule(s) to JSON backup.`;
    setStatusBanner({type: 'success', message: msg});
    announce(msg);
  }, [announce, entries]);

  const openEditEntry = useCallback(
    (row: VerifiedKnowledgeEntry) => {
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
      });
    },
    [onRequestOpenTeach],
  );

  const openDuplicateEntry = useCallback(
    (row: VerifiedKnowledgeEntry) => {
      onRequestOpenTeach({
        draftKey: `dup-${row.id}-${Date.now()}`,
        title: `${row.title} (Copy)`,
        entryType: row.entry_type,
        questionPattern: row.question_pattern,
        wrongAnswer: '',
        verifiedAnswer: row.verified_answer,
        workbookScope: row.workbook_scope,
        accessScope: row.access_scope,
        isPinned: false,
        isActive: true,
        expiresAt: row.expires_at ?? '',
        allowReAnswer: false,
      });
    },
    [onRequestOpenTeach],
  );

  const filteredEntries = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    return entries.filter(item => {
      if (filterMode === 'fact' && item.entry_type !== 'fact') return false;
      if (filterMode === 'rule' && item.entry_type !== 'rule') return false;
      if (filterMode === 'pinned' && !item.is_pinned) return false;
      if (filterMode === 'expired' && !item.is_expired) return false;
      if (
        filterMode === 'unused' &&
        (!item.is_active || item.is_expired || item.usage_count > 0)
      ) {
        return false;
      }
      if (filterMode === 'paused' && item.is_active && !item.is_expired) {
        return false;
      }
      if (!q) return true;
      const hay = `${item.title} ${item.question_pattern} ${item.verified_answer} ${item.workbook_scope}`.toLowerCase();
      return hay.includes(q);
    });
  }, [entries, filterMode, searchText]);

  const columns: TableColumn<VerifiedKnowledgeEntry>[] = useMemo(
    () => [
      {
        key: 'title',
        header: 'Verified Rule / Answer',
        width: proportional(1.85),
        renderCell: row => (
          <VStack gap={0.5}>
            <HStack gap={1.5} vAlign="center" wrap="wrap">
              <Text type="label" weight="semibold">
                {row.title}
              </Text>
              <Text type="supporting" color="secondary">
                {row.entry_type === 'rule' ? '· Rule' : '· Fact'}
              </Text>
              {row.is_pinned ? (
                <Token size="sm" color="teal" label="Pinned" />
              ) : null}
              {row.is_expired ? (
                <Token size="sm" color="orange" label="Expired" />
              ) : null}
            </HStack>
            <Text type="supporting" color="secondary" maxLines={2}>
              {row.verified_answer}
            </Text>
            {row.question_pattern ? (
              <Text type="supporting" color="secondary" maxLines={1}>
                {`Trigger: ${row.question_pattern}`}
              </Text>
            ) : null}
          </VStack>
        ),
      },
      {
        key: 'scope',
        header: 'Scope & Visibility',
        width: proportional(0.9),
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
        width: proportional(0.55),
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
        width: proportional(0.45),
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
        width: proportional(0.9),
        renderCell: row => (
          <HStack gap={1} vAlign="center">
            <IconButton
              label={row.is_pinned ? `Unpin ${row.title}` : `Pin ${row.title}`}
              tooltip={row.is_pinned ? 'Unpin rule' : 'Pin rule (always on)'}
              variant="ghost"
              size="sm"
              icon={
                <Icon
                  icon={row.is_pinned ? BookmarkSolidIcon : BookmarkOutlineIcon}
                  size="sm"
                  color={row.is_pinned ? 'accent' : undefined}
                />
              }
              isDisabled={busyIds.has(row.id)}
              onClick={() => {
                void handleToggleField(row, 'is_pinned', !row.is_pinned);
              }}
            />
            <IconButton
              label={`Edit ${row.title}`}
              tooltip="Edit rule"
              variant="ghost"
              size="sm"
              icon={<Icon icon={PencilSquareIcon} size="sm" />}
              isDisabled={busyIds.has(row.id)}
              onClick={() => openEditEntry(row)}
            />
            <IconButton
              label={`Duplicate ${row.title}`}
              tooltip="Duplicate rule"
              variant="ghost"
              size="sm"
              icon={<Icon icon={DocumentDuplicateIcon} size="sm" />}
              isDisabled={busyIds.has(row.id)}
              onClick={() => openDuplicateEntry(row)}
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
    ],
    [busyIds, handleToggleField, openDuplicateEntry, openEditEntry],
  );

  const isDeletingTarget =
    entryPendingDelete != null && busyIds.has(entryPendingDelete.id);
  const atPinCapacity = summary.pinned >= (summary.max_pinned || 10);

  return (
    <LayoutContent padding={6}>
      <Center width="100%">
        <VStack gap={5} width="100%" maxWidth={1080}>
          <HStack
            gap={3}
            hAlign="between"
            vAlign="center"
            wrap="wrap"
            width="100%">
            <ToggleButtonGroup
              label="HAMAKA memory section"
              type="single"
              size="sm"
              value={activeSection}
              onChange={next => {
                if (next === 'rules' || next === 'feedback' || next === 'docs') {
                  setActiveSection(next);
                }
              }}>
              <ToggleButton
                value="rules"
                label={`Verified Rules (${summary.active})`}
              />
              <ToggleButton
                value="feedback"
                label={
                  openTriageCount > 0
                    ? `Feedback & AI Learning (${openTriageCount})`
                    : 'Feedback & AI Learning'
                }
              />
              <ToggleButton value="docs" label="Reference Docs (PDF/DOCX)" />
            </ToggleButtonGroup>
          </HStack>

          <AdminTelemetryPulseCard
            refreshToken={refreshToken}
            onRunPromptInChat={onRunPromptInChat}
          />

          {activeSection === 'feedback' ? (
            <FeedbackLearningPanel
              workbooks={workbooks}
              refreshToken={refreshToken}
              onRequestOpenTeach={onRequestOpenTeach}
              onOpenTriageCountChange={setOpenTriageCount}
            />
          ) : activeSection === 'docs' ? (
            <ReferenceDocsManager refreshToken={refreshToken} />
          ) : (
            <>
              <HStack
                gap={3}
                hAlign="between"
                vAlign="center"
                wrap="wrap"
                width="100%">
                <VStack gap={0.5}>
                  <Heading level={2}>Learned Rules & Corrections</Heading>
                  <Text type="supporting" color="secondary">
                    Admin-verified facts, policies, and sheet rules applied across chats with strict role and sheet boundaries.
                  </Text>
                </VStack>
                <HStack gap={2} vAlign="center" wrap="wrap">
                  <Button
                    label="Export JSON"
                    variant="ghost"
                    size="sm"
                    icon={<Icon icon={ArrowDownTrayIcon} size="sm" />}
                    isDisabled={entries.length === 0}
                    onClick={handleExportJson}
                  />
                  <Button
                    label="Import JSON"
                    variant="ghost"
                    size="sm"
                    icon={<Icon icon={ArrowUpTrayIcon} size="sm" />}
                    onClick={() => setIsImportOpen(true)}
                  />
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

              {atPinCapacity ? (
                <Banner
                  status="warning"
                  title={`Pinned Rule Cap Reached (${summary.pinned} / ${summary.max_pinned})`}
                  description="HAMAKA includes up to 10 pinned rules in every prompt. Unpin older or rarely used rules so new pinned rules are guaranteed to fire."
                  collapsible={false}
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
                        Pinned Capacity
                      </Text>
                      <Text type="large" weight="semibold" hasTabularNumbers>
                        {`${summary.pinned} / ${summary.max_pinned}`}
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

              <HStack
                gap={3}
                hAlign="between"
                vAlign="center"
                wrap="wrap"
                width="100%">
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
                      next === 'expired' ||
                      next === 'unused' ||
                      next === 'paused'
                    ) {
                      setFilterMode(next);
                    }
                  }}>
                  <ToggleButton value="all" label="All" />
                  <ToggleButton value="fact" label="Facts" />
                  <ToggleButton value="rule" label="Rules" />
                  <ToggleButton value="pinned" label="Pinned" />
                  <ToggleButton
                    value="expired"
                    label={
                      summary.expired > 0
                        ? `Expired (${summary.expired})`
                        : 'Expired'
                    }
                  />
                  <ToggleButton
                    value="unused"
                    label={
                      summary.unused > 0
                        ? `Unused (${summary.unused})`
                        : 'Unused'
                    }
                  />
                  <ToggleButton value="paused" label="Paused" />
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

              <KnowledgeTestSimulator
                workbooks={workbooks}
                onEditEntry={openEditEntry}
              />

              <KnowledgeImportDialog
                isOpen={isImportOpen}
                onOpenChange={setIsImportOpen}
                onImported={({importedCount, skippedCount}) => {
                  const msg = `Imported ${importedCount} verified rule(s)${skippedCount > 0 ? ` (${skippedCount} duplicate(s) skipped)` : ''}.`;
                  setStatusBanner({type: 'success', message: msg});
                  reloadEntries();
                }}
              />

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
            </>
          )}
        </VStack>
      </Center>
    </LayoutContent>
  );
}
