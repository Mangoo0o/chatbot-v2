import { type FormEvent, useEffect, useMemo, useRef, useState } from 'react';
import { Dialog, DialogHeader } from '@astryxdesign/core/Dialog';
import {
  Layout,
  LayoutContent,
  VStack,
  HStack,
  StackItem,
} from '@astryxdesign/core/Layout';
import { Text } from '@astryxdesign/core/Text';
import { TextInput } from '@astryxdesign/core/TextInput';
import { TextArea } from '@astryxdesign/core/TextArea';
import { Selector } from '@astryxdesign/core/Selector';
import { Switch } from '@astryxdesign/core/Switch';
import { Banner } from '@astryxdesign/core/Banner';
import { Card } from '@astryxdesign/core/Card';
import { Divider } from '@astryxdesign/core/Divider';
import { Button } from '@astryxdesign/core/Button';
import { Icon } from '@astryxdesign/core/Icon';
import {
  ToggleButton,
  ToggleButtonGroup,
} from '@astryxdesign/core/ToggleButton';
import { useAnnounce } from '@astryxdesign/core/hooks';
import {
  ChevronDownIcon,
  ChevronUpIcon,
  SparklesIcon,
} from '@heroicons/react/24/outline';
import type {
  GoogleSheetWorkbookConfig,
  KnowledgeConflictCandidate,
  SmartRuleDraftResponse,
  UserRole,
  VerifiedKnowledgeEntry,
} from '../data/clinicalData';

export interface TeachCorrectionDraft {
  draftKey?: string;
  existingId?: string;
  sourceFeedbackId?: string;
  resolveFeedbackIds?: string[];
  title?: string;
  entryType?: 'fact' | 'rule';
  questionPattern: string;
  wrongAnswer?: string;
  verifiedAnswer?: string;
  workbookScope?: string;
  accessScope?: UserRole;
  isPinned?: boolean;
  isActive?: boolean;
  expiresAt?: string;
  allowReAnswer?: boolean;
}

export interface TeachCorrectionDialogProps {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  draft: TeachCorrectionDraft | null;
  workbooks: GoogleSheetWorkbookConfig[];
  onSaved: (
    entry: VerifiedKnowledgeEntry,
    options: {
      reAnswerQuestion?: string;
      workbookScope?: string;
      sourceFeedbackId?: string;
      resolveFeedbackIds?: string[];
    },
  ) => void;
}

const LIVE_COUNT_PATTERN =
  /\b(?:how\s+many|count|total|sum|average|rows?|patients?|clients?|census|today|this\s+month|202\d)\b/i;

function suggestTitleFromQuestion(question: string): string {
  const cleaned = question.replace(/@[a-zA-Z0-9_-]+/g, '').trim();
  if (!cleaned) {
    return 'Verified Institutional Rule';
  }
  return cleaned.length > 72 ? `${cleaned.slice(0, 71).trim()}…` : cleaned;
}

function toDateInputValue(iso: string | null | undefined): string {
  if (!iso) {
    return '';
  }
  return iso.slice(0, 10);
}

function computeFutureDateIso(daysAhead: number): string {
  const target = new Date();
  target.setDate(target.getDate() + daysAhead);
  return target.toISOString().slice(0, 10);
}

interface RuleStarterTemplate {
  id: string;
  label: string;
  title: string;
  entryType: 'fact' | 'rule';
  questionPattern: string;
  verifiedAnswer: string;
  isPinned: boolean;
  daysUntilExpiry?: number;
}

const RULE_STARTER_TEMPLATES: readonly RuleStarterTemplate[] = [
  {
    id: 'terminology',
    label: 'Terminology Rule',
    title: 'Patients vs. Clients Terminology',
    entryType: 'rule',
    questionPattern: 'patients, clients, residential, meddetox, outpatient',
    verifiedAnswer:
      'Always refer to Residential and Medical Detoxification (MedDetox) enrollees as Patients, and refer to all other TRC service enrollees (OPD, DDE, ACP, ABIP, KONSULTA, DFW, Patient Navigation) as Clients.',
    isPinned: true,
  },
  {
    id: 'sheet_calc',
    label: 'Sheet Calculation',
    title: 'Exclude Blank / Template Rows from Sheet Counts',
    entryType: 'rule',
    questionPattern: 'count, total, active, census, rows, tally',
    verifiedAnswer:
      'When counting records in this workbook, exclude blank rows, placeholder 1899-12-30 dates, and summary footer rows. Count only encoded individual records.',
    isPinned: false,
  },
  {
    id: 'fee_policy',
    label: 'Fee / Policy Fact',
    title: 'Official TRC Fee / Program Policy',
    entryType: 'fact',
    questionPattern: 'fee, cost, rate, schedule, requirement, policy',
    verifiedAnswer:
      'State the exact official DOH-TRCLU fee, schedule, or admission requirement here.',
    isPinned: false,
  },
  {
    id: 'temp_advisory',
    label: '30-Day Advisory',
    title: 'Temporary Operational Advisory',
    entryType: 'fact',
    questionPattern: 'advisory, notice, memo, schedule, temporary, holiday',
    verifiedAnswer:
      'Enter the temporary schedule change or facility notice here. This rule will automatically expire after 30 days.',
    isPinned: false,
    daysUntilExpiry: 30,
  },
];

interface TeachCorrectionFormProps {
  draft: TeachCorrectionDraft;
  workbooks: GoogleSheetWorkbookConfig[];
  onClose: () => void;
  onSaved: TeachCorrectionDialogProps['onSaved'];
  onBusyChange: (busy: boolean) => void;
}

function TeachCorrectionForm({
  draft,
  workbooks,
  onClose,
  onSaved,
  onBusyChange,
}: TeachCorrectionFormProps) {
  const announce = useAnnounce();
  const initialWb = useMemo(() => {
    const raw = (draft.workbookScope ?? '').replace(/^@/, '');
    const match = workbooks.find(
      wb => wb.mentionKey.toLowerCase() === raw.toLowerCase(),
    );
    return match ? match.mentionKey : '';
  }, [draft.workbookScope, workbooks]);

  const initialAccessScope: UserRole = useMemo(() => {
    if (draft.accessScope) {
      return draft.accessScope;
    }
    if (initialWb) {
      const match = workbooks.find(wb => wb.mentionKey === initialWb);
      return match?.accessScope ?? 'admin';
    }
    return 'user';
  }, [draft.accessScope, initialWb, workbooks]);

  const [editingId, setEditingId] = useState<string | undefined>(
    () => draft.existingId,
  );
  const [title, setTitle] = useState<string>(
    () => draft.title?.trim() || suggestTitleFromQuestion(draft.questionPattern),
  );
  const [entryType, setEntryType] = useState<'fact' | 'rule'>(() => {
    if (draft.entryType) {
      return draft.entryType;
    }
    const looksLikeSheetCount =
      Boolean(initialWb) && LIVE_COUNT_PATTERN.test(draft.questionPattern || '');
    return looksLikeSheetCount ? 'rule' : 'fact';
  });
  const [questionPattern, setQuestionPattern] = useState<string>(
    () => draft.questionPattern || '',
  );
  const [wrongAnswer] = useState<string>(() => draft.wrongAnswer || '');
  const [verifiedAnswer, setVerifiedAnswer] = useState<string>(
    () => draft.verifiedAnswer || '',
  );
  const [workbookScope, setWorkbookScope] = useState<string>(() => initialWb);
  const [accessScope, setAccessScope] = useState<UserRole>(
    () => initialAccessScope,
  );
  const [isPinned, setIsPinned] = useState<boolean>(() =>
    Boolean(draft.isPinned),
  );
  const [isActive, setIsActive] = useState<boolean>(
    () => draft.isActive ?? true,
  );
  const [expiresAt, setExpiresAt] = useState<string>(() =>
    toDateInputValue(draft.expiresAt),
  );
  const [showAdvanced, setShowAdvanced] = useState<boolean>(() =>
    Boolean(
      draft.existingId ||
      draft.isPinned ||
      draft.expiresAt ||
      draft.isActive === false,
    ),
  );
  const [resolveAllRelated, setResolveAllRelated] = useState<boolean>(true);
  const [quickNote, setQuickNote] = useState<string>('');
  const [isAutoDrafting, setIsAutoDrafting] = useState<boolean>(false);
  const [draftRationale, setDraftRationale] = useState<string | null>(null);
  const [isSaving, setIsSaving] = useState<boolean>(false);
  const [conflicts, setConflicts] = useState<KnowledgeConflictCandidate[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const saveAbortRef = useRef<AbortController | null>(null);
  const draftAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      saveAbortRef.current?.abort();
      draftAbortRef.current?.abort();
      onBusyChange(false);
    };
  }, [onBusyChange]);

  useEffect(() => {
    const probeLen =
      title.trim().length +
      questionPattern.trim().length +
      verifiedAnswer.trim().length;
    if (probeLen < 8) {
      setConflicts([]);
      return;
    }
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      void fetch('/api/admin/knowledge/check-conflicts', {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          title: title.trim(),
          question_pattern: questionPattern.trim(),
          verified_answer: verifiedAnswer.trim(),
          workbook_scope: workbookScope,
          exclude_id: editingId ?? null,
        }),
      })
        .then(async res => {
          if (!res.ok) {
            if (!controller.signal.aborted) {
              setConflicts([]);
            }
            return;
          }
          const data = (await res.json()) as {
            similar_entries?: KnowledgeConflictCandidate[];
          };
          if (
            !controller.signal.aborted &&
            Array.isArray(data.similar_entries)
          ) {
            setConflicts(data.similar_entries);
          }
        })
        .catch(() => {
          // Ignore aborted/transient conflict checks
        });
    }, 350);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [title, questionPattern, verifiedAnswer, workbookScope, editingId]);

  const showStaleCountWarning = useMemo(
    () =>
      Boolean(workbookScope) &&
      entryType === 'fact' &&
      LIVE_COUNT_PATTERN.test(questionPattern),
    [workbookScope, entryType, questionPattern],
  );

  const workbookOptions = useMemo(
    () => [
      {
        value: '',
        label: 'Global (All Chats)',
        description: 'Applies across general, policy, and sheet chats',
      },
      ...workbooks.map(wb => ({
        value: wb.mentionKey,
        label: `@${wb.mentionKey}`,
        description: wb.workbookTitle,
      })),
    ],
    [workbooks],
  );

  const scopeOptions = useMemo(
    () => [
      {
        value: 'user',
        label: 'All Roles (User, Staff, Admin)',
        description: 'Visible to everyone — avoid internal/admin-only data',
      },
      {
        value: 'staff',
        label: 'Staff & Admin (Level 2+)',
        description: 'Hidden from Level 1 public/guest users',
      },
      {
        value: 'admin',
        label: 'Admin Only (Level 3)',
        description: 'Strictly isolated to Admin sessions',
      },
    ],
    [],
  );

  const handleApplyTemplate = (tpl: RuleStarterTemplate) => {
    setTitle(tpl.title);
    setEntryType(tpl.entryType);
    setQuestionPattern(tpl.questionPattern);
    setVerifiedAnswer(tpl.verifiedAnswer);
    setIsPinned(tpl.isPinned);
    if (tpl.daysUntilExpiry) {
      setExpiresAt(computeFutureDateIso(tpl.daysUntilExpiry));
      setShowAdvanced(true);
    } else {
      setExpiresAt('');
    }
    setDraftRationale(`Applied "${tpl.label}" starter template. Customize the text below before saving.`);
    announce(`Applied ${tpl.label} template`);
  };

  const handleSmartAutoFill = async () => {
    const cleanNote = quickNote.trim();
    if (cleanNote.length < 2 || isAutoDrafting) {
      return;
    }
    draftAbortRef.current?.abort();
    const controller = new AbortController();
    draftAbortRef.current = controller;
    setIsAutoDrafting(true);
    setErrorMsg(null);
    try {
      const res = await fetch('/api/admin/knowledge/draft', {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          note: cleanNote,
          question: questionPattern.trim(),
          wrong_answer: wrongAnswer.trim(),
          workbook_scope: workbookScope,
        }),
      });
      const data = (await res.json().catch(() => ({}))) as Partial<
        SmartRuleDraftResponse
      > & { detail?: string };
      if (controller.signal.aborted) {
        return;
      }
      if (!res.ok || !data.title || !data.verified_answer) {
        const msg =
          data.detail ?? `Could not auto-fill rule (HTTP ${res.status}).`;
        setErrorMsg(msg);
        announce(msg);
        return;
      }
      setTitle(data.title);
      if (data.entry_type === 'fact' || data.entry_type === 'rule') {
        setEntryType(data.entry_type);
      }
      if (typeof data.question_pattern === 'string') {
        setQuestionPattern(data.question_pattern);
      }
      setVerifiedAnswer(data.verified_answer);
      if (typeof data.workbook_scope === 'string') {
        setWorkbookScope(data.workbook_scope);
      }
      if (
        data.access_scope === 'user' ||
        data.access_scope === 'staff' ||
        data.access_scope === 'admin'
      ) {
        setAccessScope(data.access_scope);
      }
      if (typeof data.is_pinned === 'boolean') {
        setIsPinned(data.is_pinned);
      }
      setDraftRationale(data.rationale ?? 'Auto-filled rule fields from your plain-English note.');
      announce('Auto-filled rule fields from note');
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        const msg = 'Network error while auto-filling rule.';
        setErrorMsg(msg);
        announce(msg);
      }
    } finally {
      if (!controller.signal.aborted) {
        setIsAutoDrafting(false);
      }
    }
  };

  const handleLoadConflictForUpdate = (candidate: KnowledgeConflictCandidate) => {
    setEditingId(candidate.id);
    setTitle(candidate.title);
    setEntryType(candidate.entry_type);
    setQuestionPattern(candidate.question_pattern);
    setWorkbookScope(candidate.workbook_scope);
    setAccessScope(candidate.access_scope);
    setIsPinned(candidate.is_pinned);
    setExpiresAt(toDateInputValue(candidate.expires_at));
    if (!verifiedAnswer.trim()) {
      setVerifiedAnswer(candidate.verified_answer);
    }
    setConflicts([]);
    setShowAdvanced(true);
    announce(`Loaded existing rule ${candidate.title} for update`);
  };

  const handleSave = async (reAnswerAfterSave: boolean) => {
    if (isSaving) {
      return;
    }
    const cleanTitle = title.trim();
    const cleanAnswer = verifiedAnswer.trim();
    if (cleanTitle.length < 2 || cleanAnswer.length < 2) {
      const msg =
        'Please enter both a short title and the verified answer or rule.';
      setErrorMsg(msg);
      announce(msg);
      return;
    }

    saveAbortRef.current?.abort();
    const controller = new AbortController();
    saveAbortRef.current = controller;

    setIsSaving(true);
    onBusyChange(true);
    setErrorMsg(null);
    try {
      const endpoint = editingId
        ? `/api/admin/knowledge/${encodeURIComponent(editingId)}`
        : '/api/admin/knowledge';
      const method = editingId ? 'PATCH' : 'POST';
      const res = await fetch(endpoint, {
        method,
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          title: cleanTitle,
          entry_type: entryType,
          question_pattern: questionPattern.trim(),
          wrong_answer: wrongAnswer.trim(),
          verified_answer: cleanAnswer,
          workbook_scope: workbookScope,
          access_scope: accessScope,
          is_pinned: isPinned,
          is_active: isActive,
          expires_at: expiresAt.trim() || null,
        }),
      });
      const data = (await res.json().catch(() => ({}))) as {
        entry?: VerifiedKnowledgeEntry;
        detail?: string;
      };
      if (controller.signal.aborted) {
        return;
      }
      if (!res.ok || !data.entry) {
        const msg =
          data.detail ?? `Could not save verified rule (HTTP ${res.status}).`;
        setErrorMsg(msg);
        announce(msg);
        return;
      }
      announce(`Saved verified rule ${data.entry.title}`);
      onClose();
      const idsToResolve =
        resolveAllRelated &&
          Array.isArray(draft.resolveFeedbackIds) &&
          draft.resolveFeedbackIds.length > 0
          ? draft.resolveFeedbackIds
          : undefined;
      onSaved(data.entry, {
        reAnswerQuestion:
          reAnswerAfterSave && questionPattern.trim()
            ? questionPattern.trim()
            : undefined,
        workbookScope,
        sourceFeedbackId: draft.sourceFeedbackId,
        resolveFeedbackIds: idsToResolve,
      });
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        const msg = 'Network error while saving to HAMAKA memory.';
        setErrorMsg(msg);
        announce(msg);
      }
    } finally {
      if (!controller.signal.aborted) {
        setIsSaving(false);
        onBusyChange(false);
      }
    }
  };

  const handleFormSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void handleSave(Boolean(draft.allowReAnswer));
  };

  const relatedCount = draft.resolveFeedbackIds?.length ?? 0;

  return (
    <Layout
      header={
        <DialogHeader
          title={
            editingId
              ? 'Update Admin-Verified Rule'
              : 'Teach HAMAKA a Rule or Fact'
          }
          subtitle="Saved immediately · Applied across future chats within its role & sheet scope"
          onOpenChange={open => {
            if (!open && !isSaving) {
              onClose();
            }
          }}
        />
      }
      content={
        <LayoutContent padding={5}>
          <form onSubmit={handleFormSubmit}>
            <VStack gap={4} width="100%">
              {errorMsg ? (
                <Banner status="error" title={errorMsg} collapsible={false} />
              ) : null}

              {!editingId ? (
                <Card variant="muted" padding={3}>
                  <VStack gap={2} width="100%">
                    <HStack gap={1.5} vAlign="center">
                      <Icon icon={SparklesIcon} size="sm" color="accent" />
                      <Text type="label" weight="semibold">
                        Quick Start — Auto-Fill or Pick a Template (0 API Tokens)
                      </Text>
                    </HStack>
                    <HStack gap={2} vAlign="end" wrap="wrap" width="100%">
                      <StackItem size="fill">
                        <TextInput
                          label="Describe what HAMAKA should always remember"
                          value={quickNote}
                          onChange={setQuickNote}
                          placeholder='e.g., "In @Form_4_Residential always exclude 1899-12-30 placeholder rows from patient count"'
                          width="100%"
                        />
                      </StackItem>
                      <Button
                        label="Auto-Fill"
                        variant="secondary"
                        size="md"
                        icon={<Icon icon={SparklesIcon} size="sm" />}
                        isLoading={isAutoDrafting}
                        isDisabled={quickNote.trim().length < 2}
                        onClick={() => {
                          void handleSmartAutoFill();
                        }}
                      />
                    </HStack>
                    <HStack gap={1.5} wrap="wrap" width="100%">
                      {RULE_STARTER_TEMPLATES.map(tpl => (
                        <Button
                          key={tpl.id}
                          label={tpl.label}
                          variant="ghost"
                          size="sm"
                          onClick={() => handleApplyTemplate(tpl)}
                        />
                      ))}
                    </HStack>
                  </VStack>
                </Card>
              ) : null}

              {draftRationale ? (
                <Banner
                  status="info"
                  title={draftRationale}
                  isDismissable
                  collapsible={false}
                  onDismiss={() => setDraftRationale(null)}
                />
              ) : null}

              <VStack gap={1.5} width="100%">
                <Text type="label" weight="semibold">
                  What are you teaching HAMAKA?
                </Text>
                <ToggleButtonGroup
                  label="Knowledge entry type"
                  type="single"
                  size="sm"
                  value={entryType}
                  onChange={next => {
                    if (next === 'fact' || next === 'rule') {
                      setEntryType(next);
                    }
                  }}>
                  <ToggleButton value="fact" label="Official Fact / Answer">
                    Official Fact / Answer
                  </ToggleButton>
                  <ToggleButton
                    value="rule"
                    label="Sheet / Interpretation Rule">
                    Sheet / Interpretation Rule
                  </ToggleButton>
                </ToggleButtonGroup>
              </VStack>

              {showStaleCountWarning ? (
                <Banner
                  status="warning"
                  title="Live Sheet Count Tip"
                  description="For live Google Sheet census counts, switch to 'Sheet / Interpretation Rule' and teach how to classify or calculate instead of saving a fixed number so tomorrow's sheet updates stay accurate."
                  collapsible={false}
                />
              ) : null}

              {conflicts.length > 0 ? (
                <Card variant="muted" padding={3}>
                  <VStack gap={2} width="100%">
                    <Text type="label" weight="semibold">
                      {`Possible overlap with existing rule (${conflicts[0].similarity}% match)`}
                    </Text>
                    <Text type="supporting" color="secondary">
                      {`${conflicts[0].title}: ${conflicts[0].verified_answer.slice(0, 140)}`}
                    </Text>
                    <HStack gap={2} vAlign="center">
                      <Button
                        label="Update Existing Rule Instead"
                        variant="secondary"
                        size="sm"
                        onClick={() => handleLoadConflictForUpdate(conflicts[0])}
                      />
                    </HStack>
                  </VStack>
                </Card>
              ) : null}

              <TextInput
                label="Short Rule / Topic Title"
                value={title}
                onChange={setTitle}
                placeholder="e.g., MedDetox & Residential = Patients (not Clients)"
                isRequired
                width="100%"
              />

              {wrongAnswer ? (
                <Card variant="muted" padding={3}>
                  <VStack gap={1} width="100%">
                    <Text type="supporting" weight="semibold" color="secondary">
                      Previous HAMAKA reply (saved for audit only)
                    </Text>
                    <Text type="supporting" color="secondary">
                      {wrongAnswer.length > 220
                        ? `${wrongAnswer.slice(0, 220)}…`
                        : wrongAnswer}
                    </Text>
                  </VStack>
                </Card>
              ) : null}

              <TextArea
                label={
                  entryType === 'rule'
                    ? 'What should HAMAKA always do?'
                    : 'Verified Official Answer'
                }
                description={
                  entryType === 'rule'
                    ? 'Write a clear rule HAMAKA must follow when reading sheets or answering questions.'
                    : 'Write the exact authoritative answer HAMAKA should give.'
                }
                value={verifiedAnswer}
                onChange={setVerifiedAnswer}
                placeholder={
                  entryType === 'rule'
                    ? 'e.g., Always classify Residential and MedDetox enrollees as Patients; classify OPD/ACP/ABIP/PCSU enrollees as Clients.'
                    : 'e.g., Formal Rehabilitation costs ₱17,500.00/month inclusive of board, lodging, utilities, and admission kit.'
                }
                isRequired
                width="100%"
              />

              <HStack gap={3} wrap="wrap" width="100%">
                <StackItem size="fill">
                  <Selector
                    label="Applies To (Sheet Scope)"
                    options={workbookOptions}
                    value={workbookScope}
                    onChange={nextVal => {
                      const cleanVal = nextVal ?? '';
                      setWorkbookScope(cleanVal);
                      if (!editingId) {
                        const wb = workbooks.find(
                          item => item.mentionKey === cleanVal,
                        );
                        setAccessScope(
                          cleanVal ? wb?.accessScope ?? 'admin' : 'user',
                        );
                      }
                    }}
                    width="100%"
                  />
                </StackItem>
                <StackItem size="fill">
                  <Selector
                    label="Who Can See This Rule?"
                    options={scopeOptions}
                    value={accessScope}
                    onChange={nextVal => {
                      if (
                        nextVal === 'user' ||
                        nextVal === 'staff' ||
                        nextVal === 'admin'
                      ) {
                        setAccessScope(nextVal);
                      }
                    }}
                    width="100%"
                  />
                </StackItem>
              </HStack>

              {relatedCount > 1 ? (
                <Card variant="muted" padding={3}>
                  <Switch
                    label={`Also mark all ${relatedCount} matching open feedback reports as resolved`}
                    description="Closes every open report in this recurring cluster once this rule is saved."
                    value={resolveAllRelated}
                    onChange={setResolveAllRelated}
                  />
                </Card>
              ) : null}

              <HStack hAlign="between" vAlign="center" width="100%">
                <Button
                  label={
                    showAdvanced
                      ? 'Hide Advanced Options'
                      : 'Advanced Options (Trigger Keywords, Pin, Expiry)'
                  }
                  variant="ghost"
                  size="sm"
                  icon={
                    <Icon
                      icon={showAdvanced ? ChevronUpIcon : ChevronDownIcon}
                      size="sm"
                    />
                  }
                  onClick={() => setShowAdvanced(prev => !prev)}
                />
                {!showAdvanced && (isPinned || expiresAt) ? (
                  <Text type="supporting" color="secondary">
                    {[
                      isPinned ? 'Pinned' : '',
                      expiresAt ? `Expires ${expiresAt}` : '',
                    ]
                      .filter(Boolean)
                      .join(' · ')}
                  </Text>
                ) : null}
              </HStack>

              {showAdvanced ? (
                <Card variant="muted" padding={3}>
                  <VStack gap={3} width="100%">
                    <TextInput
                      label="Question Pattern / Trigger Keywords"
                      description="Keywords or sample questions that help HAMAKA find this rule automatically"
                      value={questionPattern}
                      onChange={setQuestionPattern}
                      placeholder="e.g., Formal Rehab fee, difference between Clients and Patients"
                      width="100%"
                    />

                    <HStack gap={4} vAlign="center" wrap="wrap" width="100%">
                      <StackItem size="fill">
                        <VStack gap={2} width="100%">
                          <Switch
                            label="Pin Rule (Always On — max 10 active)"
                            description="Always included in every permitted chat without waiting for a keyword match."
                            value={isPinned}
                            onChange={setIsPinned}
                          />
                          {editingId ? (
                            <Switch
                              label="Rule Active"
                              description="Pause without deleting to temporarily stop HAMAKA from using this rule."
                              value={isActive}
                              onChange={setIsActive}
                            />
                          ) : null}
                        </VStack>
                      </StackItem>
                      <StackItem size="static">
                        <TextInput
                          label="Auto-Expire Date (Optional)"
                          description="YYYY-MM-DD for temporary advisories"
                          value={expiresAt}
                          onChange={setExpiresAt}
                          placeholder="2026-12-31"
                          isOptional
                          width={190}
                        />
                      </StackItem>
                    </HStack>
                  </VStack>
                </Card>
              ) : null}

              <Divider />

              <HStack
                gap={2}
                hAlign="end"
                vAlign="center"
                wrap="wrap"
                width="100%">
                <Button
                  label="Cancel"
                  variant="ghost"
                  size="md"
                  isDisabled={isSaving}
                  onClick={onClose}
                />
                <Button
                  label={editingId ? 'Save Changes' : 'Save Rule'}
                  variant={draft.allowReAnswer ? 'secondary' : 'primary'}
                  size="md"
                  isLoading={isSaving}
                  onClick={() => {
                    void handleSave(false);
                  }}
                />
                {draft.allowReAnswer ? (
                  <Button
                    label="Save & Re-Answer Now"
                    variant="primary"
                    size="md"
                    isLoading={isSaving}
                    onClick={() => {
                      void handleSave(true);
                    }}
                  />
                ) : null}
              </HStack>
            </VStack>
          </form>
        </LayoutContent>
      }
    />
  );
}

export function TeachCorrectionDialog({
  isOpen,
  onOpenChange,
  draft,
  workbooks,
  onSaved,
}: TeachCorrectionDialogProps) {
  const [isBusy, setIsBusy] = useState<boolean>(false);
  const formKey = draft
    ? draft.draftKey ?? `${draft.existingId ?? 'new'}-${draft.questionPattern}`
    : 'closed';

  return (
    <Dialog
      isOpen={isOpen && draft != null}
      onOpenChange={open => {
        if (!isBusy) {
          onOpenChange(open);
        }
      }}
      width={660}
      purpose="form">
      {draft != null ? (
        <TeachCorrectionForm
          key={formKey}
          draft={draft}
          workbooks={workbooks}
          onClose={() => onOpenChange(false)}
          onSaved={onSaved}
          onBusyChange={setIsBusy}
        />
      ) : null}
    </Dialog>
  );
}
