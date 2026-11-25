import {type FormEvent, useEffect, useMemo, useRef, useState} from 'react';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {
  Layout,
  LayoutContent,
  VStack,
  HStack,
  StackItem,
} from '@astryxdesign/core/Layout';
import {Text} from '@astryxdesign/core/Text';
import {TextInput} from '@astryxdesign/core/TextInput';
import {TextArea} from '@astryxdesign/core/TextArea';
import {Selector} from '@astryxdesign/core/Selector';
import {Switch} from '@astryxdesign/core/Switch';
import {Banner} from '@astryxdesign/core/Banner';
import {Card} from '@astryxdesign/core/Card';
import {Divider} from '@astryxdesign/core/Divider';
import {Button} from '@astryxdesign/core/Button';
import {
  ToggleButton,
  ToggleButtonGroup,
} from '@astryxdesign/core/ToggleButton';
import {useAnnounce} from '@astryxdesign/core/hooks';
import type {
  GoogleSheetWorkbookConfig,
  KnowledgeConflictCandidate,
  UserRole,
  VerifiedKnowledgeEntry,
} from '../data/clinicalData';

export interface TeachCorrectionDraft {
  draftKey?: string;
  existingId?: string;
  sourceFeedbackId?: string;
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
  const [isSaving, setIsSaving] = useState<boolean>(false);
  const [conflicts, setConflicts] = useState<KnowledgeConflictCandidate[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const saveAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      saveAbortRef.current?.abort();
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
        headers: {'Content-Type': 'application/json'},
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
          if (!controller.signal.aborted && Array.isArray(data.similar_entries)) {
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
        headers: {'Content-Type': 'application/json'},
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
      onSaved(data.entry, {
        reAnswerQuestion:
          reAnswerAfterSave && questionPattern.trim()
            ? questionPattern.trim()
            : undefined,
        workbookScope,
        sourceFeedbackId: draft.sourceFeedbackId,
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

  return (
    <Layout
      header={
        <DialogHeader
          title={
            editingId
              ? 'Update Admin-Verified Knowledge'
              : 'Correct & Teach HAMAKA'
          }
          subtitle="Admin-only persistent memory · Immediately applied across future chats"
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

              <VStack gap={1.5} width="100%">
                <Text type="label" weight="semibold">
                  Knowledge Type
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
                  <ToggleButton value="fact" label="Fact / Verified Answer">
                    Fact / Verified Answer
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

              <TextInput
                label="Question Pattern / Trigger Keywords"
                description="Original question or keywords that should activate this verified rule"
                value={questionPattern}
                onChange={setQuestionPattern}
                placeholder="e.g., Formal Rehab fee, difference between Clients and Patients"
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
                    ? 'Verified Interpretation Rule'
                    : 'Verified Answer / Official Fact'
                }
                description={
                  entryType === 'rule'
                    ? 'State the exact rule HAMAKA must always follow when interpreting sheets or policies.'
                    : 'State the authoritative answer HAMAKA should use.'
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
                    label="Workbook Scope"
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
                    label="RBAC Visibility Scope"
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

              <HStack gap={4} vAlign="center" wrap="wrap" width="100%">
                <StackItem size="fill">
                  <VStack gap={2} width="100%">
                    <Switch
                      label="Pin Rule (Always Apply)"
                      description="Embeds directly in the cached static prefix for every permitted chat."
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

              <Divider />

              <HStack gap={2} hAlign="end" vAlign="center" wrap="wrap" width="100%">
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
      width={620}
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
