import {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import {VStack, HStack, StackItem} from '@astryxdesign/core/Layout';
import {Heading, Text} from '@astryxdesign/core/Text';
import {Card} from '@astryxdesign/core/Card';
import {Banner} from '@astryxdesign/core/Banner';
import {Token} from '@astryxdesign/core/Token';
import {Table, proportional, type TableColumn} from '@astryxdesign/core/Table';
import {
  ToggleButton,
  ToggleButtonGroup,
} from '@astryxdesign/core/ToggleButton';
import {Button} from '@astryxdesign/core/Button';
import {IconButton} from '@astryxdesign/core/IconButton';
import {Icon} from '@astryxdesign/core/Icon';
import {useAnnounce} from '@astryxdesign/core/hooks';
import {
  AcademicCapIcon,
  ArrowPathIcon,
  CheckIcon,
  SparklesIcon,
  XMarkIcon,
} from '@heroicons/react/24/outline';
import type {
  FeedbackModelSummary,
  FeedbackQueueItem,
  GoogleSheetWorkbookConfig,
} from '../data/clinicalData';
import type {TeachCorrectionDraft} from './TeachCorrectionDialog';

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
      return 'Trigger Phrase';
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
  const [statusBanner, setStatusBanner] = useState<
    {type: 'success' | 'warning' | 'error'; message: string} | undefined
  >(undefined);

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
          const err = (await res.json().catch(() => ({}))) as {detail?: string};
          if (signal?.aborted) {
            return;
          }
          const msg =
            err.detail ?? `Failed to load ML feedback (HTTP ${res.status}).`;
          setStatusBanner({type: 'error', message: msg});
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
          setSummary(data.summary);
          onOpenTriageCountRef.current?.(data.summary.open_triage_count);
        }
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          const msg = 'Unable to reach server to load ML feedback telemetry.';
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

  const handleReviewStatus = useCallback(
    async (target: FeedbackQueueItem, nextStatus: 'resolved' | 'dismissed') => {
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
            headers: {'Content-Type': 'application/json'},
            signal: actionSignal,
            body: JSON.stringify({review_status: nextStatus}),
          },
        );
        if (actionSignal?.aborted) {
          return;
        }
        if (!res.ok) {
          const err = (await res.json().catch(() => ({}))) as {detail?: string};
          if (actionSignal?.aborted) {
            return;
          }
          const msg = err.detail ?? 'Could not update feedback review status.';
          setStatusBanner({type: 'error', message: msg});
          announce(msg);
          return;
        }
        const actionMsg =
          nextStatus === 'dismissed'
            ? target.signal_source === 'implicit_trigger'
              ? 'Dismissed false alarm and trained Online SGD weights.'
              : 'Dismissed feedback item from active triage.'
            : target.signal_source === 'implicit_trigger'
              ? 'Confirmed trigger cue and updated Online SGD & Bandit weights.'
              : 'Confirmed feedback item and updated Bayesian Bandit weights.';
        setStatusBanner({type: 'success', message: actionMsg});
        announce(actionMsg);
        reloadFeedback();
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          const msg = 'Network error while updating feedback review status.';
          setStatusBanner({type: 'error', message: msg});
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

  const filteredItems = useMemo(
    () =>
      items.filter(item => {
        if (filterMode === 'open') {
          return item.rating === 'down' && item.review_status === 'open';
        }
        if (filterMode === 'implicit') {
          return item.signal_source === 'implicit_trigger';
        }
        if (filterMode === 'down') {
          return item.rating === 'down';
        }
        if (filterMode === 'up') {
          return item.rating === 'up';
        }
        return true;
      }),
    [items, filterMode],
  );

  const columns: TableColumn<FeedbackQueueItem>[] = useMemo(
    () => [
      {
        key: 'signal',
        header: 'Signal & Conversation Turn',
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
                        ? `Auto-Trigger (${row.trigger_confidence}%)`
                        : 'Disliked'
                  }
                />
                {reasonLabel ? (
                  <Token size="sm" color="gray" label={reasonLabel} />
                ) : null}
                {row.review_status === 'dismissed' ? (
                  <Token size="sm" color="gray" label="Dismissed" />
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
        header: 'Role & Scope',
        width: proportional(0.85),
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
        header: 'Admin Triage',
        width: proportional(0.9),
        renderCell: row => {
          const matchedWb = workbooks.find(
            wb =>
              wb.mentionKey.toLowerCase() ===
              (row.workbook_scope || '').toLowerCase(),
          );
          const qSummary = summarizeQuestionForA11y(row.question_text);
          const isRowBusy = busyIds.has(row.id);
          return (
            <HStack gap={1} vAlign="center">
              <IconButton
                label={`Promote "${qSummary}" to verified rule`}
                tooltip="Promote to Verified Rule"
                variant="ghost"
                size="sm"
                icon={<Icon icon={AcademicCapIcon} size="sm" />}
                isDisabled={isRowBusy}
                onClick={() =>
                  onRequestOpenTeach({
                    draftKey: `fb-${row.id}-${Date.now()}`,
                    sourceFeedbackId: row.id,
                    questionPattern: row.question_text,
                    wrongAnswer: row.rating === 'down' ? row.answer_text : '',
                    verifiedAnswer: row.rating === 'up' ? row.answer_text : '',
                    workbookScope: matchedWb?.mentionKey ?? '',
                    accessScope: row.user_role,
                    allowReAnswer: false,
                  })
                }
              />
              {row.review_status !== 'resolved' ? (
                <IconButton
                  label={`Confirm feedback for "${qSummary}"`}
                  tooltip="Confirm & mark resolved"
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
                  label={`Dismiss false alarm for "${qSummary}"`}
                  tooltip="Dismiss false alarm"
                  variant="ghost"
                  size="sm"
                  icon={<Icon icon={XMarkIcon} size="sm" />}
                  isDisabled={isRowBusy}
                  onClick={() => {
                    void handleReviewStatus(row, 'dismissed');
                  }}
                />
              ) : null}
            </HStack>
          );
        },
      },
    ],
    [busyIds, handleReviewStatus, onRequestOpenTeach, workbooks],
  );

  return (
    <VStack gap={5} width="100%">
      <HStack gap={3} hAlign="between" vAlign="center" wrap="wrap" width="100%">
        <VStack gap={0.5}>
          <Heading level={2}>Online ML Feedback & Triage Queue</Heading>
          <Text type="supporting" color="secondary">
            Admin-gated Bayesian Bandit chunk reranking, bilingual trigger-word detection, and anti-poisoning triage.
          </Text>
        </VStack>
        <Button
          label="Refresh Telemetry"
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
                Auto-Trigger Cues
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
                Open Triage Queue
              </Text>
              <Text type="large" weight="semibold" hasTabularNumbers>
                {String(summary.open_triage_count)}
              </Text>
            </VStack>
          </Card>
        </StackItem>
      </HStack>

      <Card variant="muted" padding={4}>
        <VStack gap={3} width="100%">
          <HStack gap={2} vAlign="center" hAlign="between" wrap="wrap">
            <HStack gap={2} vAlign="center">
              <Icon icon={SparklesIcon} size="sm" color="accent" />
              <Heading level={3}>Active Online ML Weights</Heading>
            </HStack>
            <Text type="supporting" color="secondary" hasTabularNumbers>
              {`${summary.sgd_training_samples} Online SGD update(s)`}
            </Text>
          </HStack>
          <VStack gap={1.5} width="100%">
            <Text type="supporting" color="secondary">
              Learned Trigger Phrases (Online L2 Logistic SGD + Bilingual Seed Priors):
            </Text>
            {summary.top_learned_triggers.length > 0 ? (
              <HStack gap={1} wrap="wrap">
                {summary.top_learned_triggers.map(item => (
                  <Token
                    key={item.feature}
                    size="sm"
                    color="orange"
                    label={`${item.feature} (+${item.weight})`}
                  />
                ))}
              </HStack>
            ) : (
              <Text type="supporting" color="secondary">
                Using calibrated English/Tagalog dissatisfaction priors (e.g., &quot;wrong answer&quot;, &quot;recheck&quot;, &quot;mali yung sagot mo&quot;, &quot;bilangin mo ulit&quot;). Admin confirmation or dismissal updates SGD weights live.
              </Text>
            )}
          </VStack>

          {summary.corpus_bandit_weights.length > 0 ? (
            <VStack gap={1.5} width="100%">
              <Text type="supporting" color="secondary">
                Bayesian Bandit Reference Section Multipliers:
              </Text>
              <HStack gap={1} wrap="wrap">
                {summary.corpus_bandit_weights.map(item => (
                  <Token
                    key={item.section_id}
                    size="sm"
                    color={item.multiplier >= 1 ? 'teal' : 'red'}
                    label={`${item.section_id} (${item.multiplier}x)`}
                  />
                ))}
              </HStack>
            </VStack>
          ) : null}
        </VStack>
      </Card>

      <HStack gap={3} hAlign="between" vAlign="center" wrap="wrap" width="100%">
        <Text type="supporting" color="secondary">
          Only Admin-approved signals update permanent Verified Memory, Online SGD, and global Bandit weights.
        </Text>
        <ToggleButtonGroup
          label="Filter ML feedback queue"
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
          <ToggleButton value="implicit" label="Auto-Triggered" />
          <ToggleButton value="down" label="Disliked" />
          <ToggleButton value="up" label="Helpful" />
          <ToggleButton value="all" label="All" />
        </ToggleButtonGroup>
      </HStack>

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
    </VStack>
  );
}
