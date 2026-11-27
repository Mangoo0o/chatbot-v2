import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { VStack, HStack, StackItem } from '@astryxdesign/core/Layout';
import { Heading, Text } from '@astryxdesign/core/Text';
import { Card } from '@astryxdesign/core/Card';
import { Banner } from '@astryxdesign/core/Banner';
import { Token } from '@astryxdesign/core/Token';
import { Table, proportional, type TableColumn } from '@astryxdesign/core/Table';
import { TextInput } from '@astryxdesign/core/TextInput';
import { Selector } from '@astryxdesign/core/Selector';
import {
  ToggleButton,
  ToggleButtonGroup,
} from '@astryxdesign/core/ToggleButton';
import { Button } from '@astryxdesign/core/Button';
import { IconButton } from '@astryxdesign/core/IconButton';
import { Icon } from '@astryxdesign/core/Icon';
import { useAnnounce } from '@astryxdesign/core/hooks';
import {
  AcademicCapIcon,
  ArrowPathIcon,
  ArrowUturnLeftIcon,
  CheckIcon,
  EyeIcon,
  FireIcon,
  MagnifyingGlassIcon,
  XMarkIcon,
} from '@heroicons/react/24/outline';
import type {
  FeedbackModelSummary,
  FeedbackQueueItem,
  GoogleSheetWorkbookConfig,
  RecurringFeedbackCluster,
} from '../data/clinicalData';
import { ConfirmDialog } from './ConfirmDialog';
import { FeedbackMlControlsCard } from './FeedbackMlControlsCard';
import { FeedbackReviewDialog } from './FeedbackReviewDialog';
import type { TeachCorrectionDraft } from './TeachCorrectionDialog';

export interface FeedbackLearningPanelProps {
  workbooks: GoogleSheetWorkbookConfig[];
  refreshToken: number;
  onRequestOpenTeach: (draft: TeachCorrectionDraft) => void;
  onOpenTriageCountChange?: (count: number) => void;
}

const DEFAULT_SUMMARY: FeedbackModelSummary = {
  total: 0,
  total_likes: 0,
  explicit_dislikes: 0,
  implicit_triggers: 0,
  open_triage_count: 0,
  satisfaction_rate: 100,
  sgd_training_samples: 0,
  top_learned_triggers: [],
  corpus_bandit_weights: [],
  recurring_issues: [],
};

function formatReasonLabel(reasonTag: string): string {
  switch (reasonTag) {
    case 'wrong_count':
      return 'Wrong Count';
    case 'wrong_sheet':
      return 'Wrong Sheet';
    case 'wrong_definition':
      return 'Wrong Definition';
    case 'incomplete':
      return 'Incomplete';
    case 'too_verbose':
      return 'Too Verbose';
    case 'implicit_dissatisfaction':
      return 'Auto-Detected';
    case 'general':
      return 'General Issue';
    default:
      return '';
  }
}

function summarizeQuestionForA11y(questionText: string): string {
  const clean = questionText.trim();
  if (!clean) {
    return 'general chat reply';
  }
  return clean.length > 48 ? `${clean.slice(0, 47).trim()}…` : clean;
}

export function FeedbackLearningPanel({
  workbooks,
  refreshToken,
  onRequestOpenTeach,
  onOpenTriageCountChange,
}: FeedbackLearningPanelProps) {
  const announce = useAnnounce();
  const [items, setItems] = useState<FeedbackQueueItem[]>([]);
  const [summary, setSummary] = useState<FeedbackModelSummary>(DEFAULT_SUMMARY);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [busyIds, setBusyIds] = useState<ReadonlySet<string>>(
    () => new Set<string>(),
  );
  const [filterMode, setFilterMode] = useState<
    'open' | 'implicit' | 'down' | 'up' | 'all'
  >('open');
  const [searchText, setSearchText] = useState<string>('');
  const [workbookFilter, setWorkbookFilter] = useState<string>('__all__');
  const [statusBanner, setStatusBanner] = useState<
    { type: 'success' | 'warning' | 'error'; message: string } | undefined
  >(undefined);
  const [reviewingItem, setReviewingItem] = useState<FeedbackQueueItem | null>(
    null,
  );
  const [isBulkDismissOpen, setIsBulkDismissOpen] = useState<boolean>(false);
  const [isBulkUpdating, setIsBulkUpdating] = useState<boolean>(false);

  const fetchAbortRef = useRef<AbortController | null>(null);
  const actionAbortRef = useRef<AbortController | null>(null);
  const busyIdsRef = useRef<Set<string>>(new Set());
  const onOpenTriageCountRef = useRef(onOpenTriageCountChange);
  useEffect(() => {
    onOpenTriageCountRef.current = onOpenTriageCountChange;
  }, [onOpenTriageCountChange]);

  const markBusy = useCallback((id: string, busy: boolean) => {
    if (busy) {
      busyIdsRef.current.add(id);
    } else {
      busyIdsRef.current.delete(id);
    }
    setBusyIds(new Set(busyIdsRef.current));
  }, []);

  const fetchFeedback = useCallback(
    async (signal?: AbortSignal) => {
      setIsLoading(true);
      try {
        const res = await fetch('/api/admin/feedback', {
          credentials: 'include',
          signal,
        });
        if (signal?.aborted) {
          return;
        }
        if (!res.ok) {
          const err = (await res.json().catch(() => ({}))) as { detail?: string };
          if (signal?.aborted) {
            return;
          }
          const msg =
            err.detail ?? `Failed to load feedback queue (HTTP ${res.status}).`;
          setStatusBanner({ type: 'error', message: msg });
          announce(msg);
          return;
        }
        const data = (await res.json()) as {
          summary?: FeedbackModelSummary;
          items?: FeedbackQueueItem[];
        };
        if (signal?.aborted) {
          return;
        }
        setStatusBanner(prev => (prev?.type === 'error' ? undefined : prev));
        if (Array.isArray(data.items)) {
          setItems(data.items);
        }
        if (data.summary) {
          setSummary({ ...DEFAULT_SUMMARY, ...data.summary });
          onOpenTriageCountRef.current?.(data.summary.open_triage_count);
        }
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          const msg = 'Unable to reach server to load feedback telemetry.';
          setStatusBanner({ type: 'error', message: msg });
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

  const reloadFeedback = useCallback(() => {
    fetchAbortRef.current?.abort();
    const controller = new AbortController();
    fetchAbortRef.current = controller;
    void fetchFeedback(controller.signal);
  }, [fetchFeedback]);

  useEffect(() => {
    const controller = new AbortController();
    fetchAbortRef.current = controller;
    actionAbortRef.current = new AbortController();
    void fetchFeedback(controller.signal);
    return () => {
      fetchAbortRef.current?.abort();
      actionAbortRef.current?.abort();
    };
  }, [fetchFeedback, refreshToken]);

  const openTeachFromFeedback = useCallback(
    (row: FeedbackQueueItem, extraResolveIds?: string[]) => {
      const matchedWb = workbooks.find(
        wb =>
          wb.mentionKey.toLowerCase() ===
          (row.workbook_scope || '').toLowerCase(),
      );
      onRequestOpenTeach({
        draftKey: `fb-${row.id}-${Date.now()}`,
        sourceFeedbackId: row.id,
        resolveFeedbackIds: extraResolveIds,
        questionPattern: row.question_text,
        wrongAnswer: row.rating === 'down' ? row.answer_text : '',
        verifiedAnswer: row.rating === 'up' ? row.answer_text : '',
        workbookScope: matchedWb?.mentionKey ?? '',
        accessScope: row.user_role,
        allowReAnswer: false,
      });
    },
    [onRequestOpenTeach, workbooks],
  );

  const handleReviewStatus = useCallback(
    async (
      target: FeedbackQueueItem,
      nextStatus: 'open' | 'resolved' | 'dismissed',
    ) => {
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
          `/api/admin/feedback/${encodeURIComponent(target.id)}`,
          {
            method: 'PATCH',
            credentials: 'include',
            headers: { 'Content-Type': 'application/json' },
            signal: actionSignal,
            body: JSON.stringify({ review_status: nextStatus }),
          },
        );
        if (actionSignal?.aborted) {
          return;
        }
        if (!res.ok) {
          const err = (await res.json().catch(() => ({}))) as { detail?: string };
          if (actionSignal?.aborted) {
            return;
          }
          const msg = err.detail ?? 'Could not update feedback review status.';
          setStatusBanner({ type: 'error', message: msg });
          announce(msg);
          return;
        }
        const actionMsg =
          nextStatus === 'open'
            ? 'Reopened feedback report for review.'
            : nextStatus === 'dismissed'
              ? target.signal_source === 'implicit_trigger'
                ? 'Marked as false alarm — HAMAKA will be less likely to flag this phrase.'
                : 'Dismissed feedback report from active queue.'
              : 'Confirmed issue and updated HAMAKA priority weights.';
        setStatusBanner({ type: 'success', message: actionMsg });
        announce(actionMsg);
        setReviewingItem(prev => (prev?.id === target.id ? null : prev));
        reloadFeedback();
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          const msg = 'Network error while updating feedback review status.';
          setStatusBanner({ type: 'error', message: msg });
          announce(msg);
        }
      } finally {
        if (!actionSignal?.aborted) {
          markBusy(target.id, false);
        }
      }
    },
    [announce, markBusy, reloadFeedback],
  );

  const workbookFilterOptions = useMemo(() => {
    const seen = new Set<string>();
    const opts = [
      { value: '__all__', label: 'All Sheets' },
      { value: '__global__', label: 'Global Chat Only' },
    ];
    for (const wb of workbooks) {
      if (!seen.has(wb.mentionKey.toLowerCase())) {
        seen.add(wb.mentionKey.toLowerCase());
        opts.push({ value: wb.mentionKey, label: `@${wb.mentionKey}` });
      }
    }
    for (const item of items) {
      const scope = (item.workbook_scope || '').trim();
      if (scope && !seen.has(scope.toLowerCase())) {
        seen.add(scope.toLowerCase());
        opts.push({ value: scope, label: `@${scope}` });
      }
    }
    return opts;
  }, [items, workbooks]);

  const filteredItems = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    return items.filter(item => {
      if (filterMode === 'open') {
        if (!(item.rating === 'down' && item.review_status === 'open')) {
          return false;
        }
      } else if (filterMode === 'implicit') {
        if (item.signal_source !== 'implicit_trigger') return false;
      } else if (filterMode === 'down') {
        if (item.rating !== 'down') return false;
      } else if (filterMode === 'up') {
        if (item.rating !== 'up') return false;
      }

      if (workbookFilter === '__global__') {
        if (item.workbook_scope) return false;
      } else if (workbookFilter !== '__all__') {
        if (
          (item.workbook_scope || '').toLowerCase() !==
          workbookFilter.toLowerCase()
        ) {
          return false;
        }
      }

      if (!q) return true;
      const hay = `${item.question_text} ${item.answer_text} ${item.comment} ${item.workbook_scope} ${item.reason_tag}`.toLowerCase();
      return hay.includes(q);
    });
  }, [items, filterMode, searchText, workbookFilter]);

  const visibleOpenIds = useMemo(
    () =>
      filteredItems
        .filter(item => item.rating === 'down' && item.review_status === 'open')
        .map(item => item.id)
        .slice(0, 50),
    [filteredItems],
  );

  const handleBulkDismissVisible = async () => {
    if (visibleOpenIds.length === 0 || isBulkUpdating) {
      return;
    }
    setIsBulkUpdating(true);
    setStatusBanner(undefined);
    try {
      const res = await fetch('/api/admin/feedback/bulk-review', {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          feedback_ids: visibleOpenIds,
          review_status: 'dismissed',
        }),
      });
      const data = (await res.json().catch(() => ({}))) as {
        updated_count?: number;
        detail?: string;
      };
      if (!res.ok) {
        const msg =
          data.detail ?? `Bulk dismiss failed (HTTP ${res.status}).`;
        setStatusBanner({ type: 'error', message: msg });
        announce(msg);
        return;
      }
      const count = data.updated_count ?? visibleOpenIds.length;
      const msg = `Dismissed ${count} open report(s) and updated AI sensitivity.`;
      setStatusBanner({ type: 'success', message: msg });
      announce(msg);
      setIsBulkDismissOpen(false);
      reloadFeedback();
    } catch {
      const msg = 'Network error while dismissing feedback reports.';
      setStatusBanner({ type: 'error', message: msg });
      announce(msg);
    } finally {
      setIsBulkUpdating(false);
    }
  };

  const handleFixRecurringCluster = useCallback(
    (cluster: RecurringFeedbackCluster) => {
      const matchedWb = workbooks.find(
        wb =>
          wb.mentionKey.toLowerCase() ===
          (cluster.workbook_scope || '').toLowerCase(),
      );
      const representative = items.find(i =>
        cluster.feedback_ids.includes(i.id),
      );
      onRequestOpenTeach({
        draftKey: `cluster-${cluster.key}-${Date.now()}`,
        sourceFeedbackId: cluster.feedback_ids[0],
        resolveFeedbackIds: cluster.feedback_ids,
        questionPattern:
          representative?.question_text || cluster.sample_question,
        wrongAnswer: representative?.answer_text || '',
        verifiedAnswer: '',
        workbookScope: matchedWb?.mentionKey ?? cluster.workbook_scope,
        accessScope: representative?.user_role ?? 'user',
        allowReAnswer: false,
      });
    },
    [items, onRequestOpenTeach, workbooks],
  );

  const columns: TableColumn<FeedbackQueueItem>[] = useMemo(
    () => [
      {
        key: 'signal',
        header: 'Feedback & Conversation Turn',
        width: proportional(2.0),
        renderCell: row => {
          const reasonLabel = formatReasonLabel(row.reason_tag);
          return (
            <VStack gap={0.5}>
              <HStack gap={1} vAlign="center" wrap="wrap">
                <Token
                  size="sm"
                  color={
                    row.rating === 'up'
                      ? 'green'
                      : row.signal_source === 'implicit_trigger'
                        ? 'orange'
                        : 'red'
                  }
                  label={
                    row.rating === 'up'
                      ? 'Helpful'
                      : row.signal_source === 'implicit_trigger'
                        ? `Auto-Detected (${row.trigger_confidence}%)`
                        : 'Disliked'
                  }
                />
                {reasonLabel ? (
                  <Token size="sm" color="gray" label={reasonLabel} />
                ) : null}
                {row.review_status === 'dismissed' ? (
                  <Token size="sm" color="gray" label="False Alarm" />
                ) : row.review_status === 'resolved' &&
                  row.rating === 'down' ? (
                  <Token size="sm" color="teal" label="Resolved" />
                ) : null}
              </HStack>
              <Text type="label" weight="semibold" maxLines={2}>
                {row.question_text || 'General turn'}
              </Text>
              <Text type="supporting" color="secondary" maxLines={2}>
                {row.answer_text}
              </Text>
              {row.comment ? (
                <Text type="supporting" color="secondary" maxLines={2}>
                  {row.comment}
                </Text>
              ) : null}
            </VStack>
          );
        },
      },
      {
        key: 'scope',
        header: 'Role & Sheet',
        width: proportional(0.8),
        renderCell: row => (
          <VStack gap={0.5}>
            <Text type="supporting" weight="semibold">
              {row.workbook_scope ? `@${row.workbook_scope}` : 'Global'}
            </Text>
            <Text type="supporting" color="secondary">
              {`Role: ${row.user_role.toUpperCase()}`}
            </Text>
            {row.updated_at ? (
              <Text type="supporting" color="secondary">
                {row.updated_at.slice(0, 10)}
              </Text>
            ) : null}
          </VStack>
        ),
      },
      {
        key: 'actions',
        header: 'Admin Actions',
        width: proportional(1.05),
        renderCell: row => {
          const qSummary = summarizeQuestionForA11y(row.question_text);
          const isRowBusy = busyIds.has(row.id);
          return (
            <HStack gap={1} vAlign="center" wrap="wrap">
              <IconButton
                label={`View full conversation for "${qSummary}"`}
                tooltip="View full question & reply"
                variant="ghost"
                size="sm"
                icon={<Icon icon={EyeIcon} size="sm" />}
                onClick={() => setReviewingItem(row)}
              />
              <IconButton
                label={`Teach fix for "${qSummary}"`}
                tooltip="Teach Fix (Create Rule)"
                variant="ghost"
                size="sm"
                icon={<Icon icon={AcademicCapIcon} size="sm" />}
                isDisabled={isRowBusy}
                onClick={() => openTeachFromFeedback(row)}
              />
              {row.review_status !== 'resolved' ? (
                <IconButton
                  label={`Confirm issue for "${qSummary}"`}
                  tooltip="Confirm issue"
                  variant="ghost"
                  size="sm"
                  icon={<Icon icon={CheckIcon} size="sm" />}
                  isDisabled={isRowBusy}
                  onClick={() => {
                    void handleReviewStatus(row, 'resolved');
                  }}
                />
              ) : null}
              {row.rating === 'down' && row.review_status !== 'dismissed' ? (
                <IconButton
                  label={`Mark false alarm for "${qSummary}"`}
                  tooltip="False alarm (ignore)"
                  variant="ghost"
                  size="sm"
                  icon={<Icon icon={XMarkIcon} size="sm" />}
                  isDisabled={isRowBusy}
                  onClick={() => {
                    void handleReviewStatus(row, 'dismissed');
                  }}
                />
              ) : null}
              {row.review_status !== 'open' ? (
                <IconButton
                  label={`Reopen feedback for "${qSummary}"`}
                  tooltip="Reopen / Undo"
                  variant="ghost"
                  size="sm"
                  icon={<Icon icon={ArrowUturnLeftIcon} size="sm" />}
                  isDisabled={isRowBusy}
                  onClick={() => {
                    void handleReviewStatus(row, 'open');
                  }}
                />
              ) : null}
            </HStack>
          );
        },
      },
    ],
    [busyIds, handleReviewStatus, openTeachFromFeedback],
  );

  const recurringIssues = summary.recurring_issues ?? [];

  return (
    <VStack gap={5} width="100%">
      <HStack
        gap={3}
        hAlign="between"
        vAlign="center"
        wrap="wrap"
        width="100%">
        <VStack gap={0.5}>
          <Heading level={2}>Feedback & AI Learning Queue</Heading>
          <Text type="supporting" color="secondary">
            Review user ratings and auto-detected complaints, turn recurring issues into Verified Rules, and tune AI sensitivity.
          </Text>
        </VStack>
        <Button
          label="Refresh"
          variant="ghost"
          size="sm"
          icon={<Icon icon={ArrowPathIcon} size="sm" />}
          isLoading={isLoading}
          onClick={reloadFeedback}
        />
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
                Satisfaction Rate
              </Text>
              <Text type="large" weight="semibold" hasTabularNumbers>
                {`${summary.satisfaction_rate}%`}
              </Text>
            </VStack>
          </Card>
        </StackItem>
        <StackItem size="fill">
          <Card variant="muted" padding={4}>
            <VStack gap={0.5}>
              <Text type="supporting" color="secondary">
                Helpful / Disliked
              </Text>
              <Text type="large" weight="semibold" hasTabularNumbers>
                {`${summary.total_likes} / ${summary.explicit_dislikes}`}
              </Text>
            </VStack>
          </Card>
        </StackItem>
        <StackItem size="fill">
          <Card variant="muted" padding={4}>
            <VStack gap={0.5}>
              <Text type="supporting" color="secondary">
                Auto-Detected Complaints
              </Text>
              <Text type="large" weight="semibold" hasTabularNumbers>
                {String(summary.implicit_triggers)}
              </Text>
            </VStack>
          </Card>
        </StackItem>
        <StackItem size="fill">
          <Card variant="muted" padding={4}>
            <VStack gap={0.5}>
              <Text type="supporting" color="secondary">
                Needs Admin Review
              </Text>
              <Text type="large" weight="semibold" hasTabularNumbers>
                {String(summary.open_triage_count)}
              </Text>
            </VStack>
          </Card>
        </StackItem>
      </HStack>

      {recurringIssues.length > 0 ? (
        <Card variant="muted" padding={4}>
          <VStack gap={3} width="100%">
            <HStack gap={2} vAlign="center">
              <Icon icon={FireIcon} size="sm" color="accent" />
              <Heading level={3}>Top Recurring Open Issues</Heading>
            </HStack>
            <Text type="supporting" color="secondary">
              Open reports grouped by sheet and issue type. Fix an entire group with one Verified Rule.
            </Text>
            <VStack gap={2} width="100%">
              {recurringIssues.map(cluster => (
                <Card key={cluster.key} variant="default" padding={3}>
                  <HStack
                    gap={2}
                    hAlign="between"
                    vAlign="center"
                    wrap="wrap"
                    width="100%">
                    <StackItem size="fill">
                      <VStack gap={0.5}>
                        <HStack gap={1.5} vAlign="center" wrap="wrap">
                          <Token
                            size="sm"
                            color="red"
                            label={`${cluster.count} open report${cluster.count === 1 ? '' : 's'}`}
                          />
                          <Text type="label" weight="semibold">
                            {cluster.workbook_scope
                              ? `@${cluster.workbook_scope}`
                              : 'Global Chat'}
                          </Text>
                          <Text type="supporting" color="secondary">
                            {`· ${formatReasonLabel(cluster.reason_tag) || 'General Issue'}`}
                          </Text>
                        </HStack>
                        {cluster.sample_question ? (
                          <Text
                            type="supporting"
                            color="secondary"
                            maxLines={1}>
                            {`Sample: ${cluster.sample_question}`}
                          </Text>
                        ) : null}
                      </VStack>
                    </StackItem>
                    <HStack gap={1.5} vAlign="center">
                      <Button
                        label="Filter"
                        variant="ghost"
                        size="sm"
                        onClick={() => {
                          setFilterMode('open');
                          setWorkbookFilter(
                            cluster.workbook_scope
                              ? cluster.workbook_scope
                              : '__global__',
                          );
                        }}
                      />
                      <Button
                        label={`Teach & Resolve All (${cluster.count})`}
                        variant="secondary"
                        size="sm"
                        icon={<Icon icon={AcademicCapIcon} size="sm" />}
                        onClick={() => handleFixRecurringCluster(cluster)}
                      />
                    </HStack>
                  </HStack>
                </Card>
              ))}
            </VStack>
          </VStack>
        </Card>
      ) : null}

      <FeedbackMlControlsCard
        summary={summary}
        onModelChanged={msg => {
          setStatusBanner({ type: 'success', message: msg });
          reloadFeedback();
        }}
      />

      <VStack gap={2} width="100%">
        <HStack
          gap={3}
          hAlign="between"
          vAlign="center"
          wrap="wrap"
          width="100%">
          <StackItem size="fill">
            <TextInput
              label="Search feedback queue"
              isLabelHidden
              value={searchText}
              onChange={setSearchText}
              placeholder="Search question, answer, comment, or @Workbook…"
              startIcon={MagnifyingGlassIcon}
              hasClear
              width="100%"
            />
          </StackItem>
          <Selector
            label="Filter by sheet"
            isLabelHidden
            value={workbookFilter}
            options={workbookFilterOptions}
            onChange={next => setWorkbookFilter(next ?? '__all__')}
            width={210}
          />
          {visibleOpenIds.length > 1 ? (
            <Button
              label={`Dismiss Visible (${visibleOpenIds.length})`}
              variant="ghost"
              size="sm"
              icon={<Icon icon={XMarkIcon} size="sm" />}
              isDisabled={isBulkUpdating}
              onClick={() => setIsBulkDismissOpen(true)}
            />
          ) : null}
        </HStack>

        <HStack
          gap={3}
          hAlign="between"
          vAlign="center"
          wrap="wrap"
          width="100%">
          <Text type="supporting" color="secondary">
            Only Admin-approved reviews update permanent rules and AI weights. Click the eye icon to inspect full text.
          </Text>
          <ToggleButtonGroup
            label="Filter feedback queue"
            type="single"
            size="sm"
            value={filterMode}
            onChange={next => {
              if (
                next === 'open' ||
                next === 'implicit' ||
                next === 'down' ||
                next === 'up' ||
                next === 'all'
              ) {
                setFilterMode(next);
              }
            }}>
            <ToggleButton
              value="open"
              label={`Open (${summary.open_triage_count})`}
            />
            <ToggleButton value="implicit" label="Auto-Detected" />
            <ToggleButton value="down" label="Disliked" />
            <ToggleButton value="up" label="Helpful" />
            <ToggleButton value="all" label="All" />
          </ToggleButtonGroup>
        </HStack>
      </VStack>

      {filteredItems.length === 0 ? (
        <Card variant="muted" padding={5}>
          <VStack gap={1.5} hAlign="center" width="100%">
            <Text type="body" color="secondary">
              No feedback items match this filter right now.
            </Text>
            <Text type="supporting" color="secondary">
              Thumb ratings under chat replies and auto-detected dissatisfaction follow-ups appear here for Admin review.
            </Text>
          </VStack>
        </Card>
      ) : (
        <Table data={filteredItems} columns={columns} idKey="id" />
      )}

      <FeedbackReviewDialog
        item={reviewingItem}
        reasonLabel={
          reviewingItem ? formatReasonLabel(reviewingItem.reason_tag) : ''
        }
        isBusy={reviewingItem != null && busyIds.has(reviewingItem.id)}
        onClose={() => setReviewingItem(null)}
        onTeachFix={item => openTeachFromFeedback(item)}
        onUpdateStatus={(item, nextStatus) => {
          void handleReviewStatus(item, nextStatus);
        }}
      />

      <ConfirmDialog
        isOpen={isBulkDismissOpen}
        onOpenChange={open => {
          if (!isBulkUpdating) {
            setIsBulkDismissOpen(open);
          }
        }}
        title={`Dismiss ${visibleOpenIds.length} open feedback report(s)?`}
        description="These open reports will be marked as false alarms and removed from the active queue. You can reopen any item later from the All tab."
        confirmLabel="Dismiss All Visible"
        isDestructive
        isLoading={isBulkUpdating}
        onConfirm={handleBulkDismissVisible}
      />
    </VStack>
  );
}
