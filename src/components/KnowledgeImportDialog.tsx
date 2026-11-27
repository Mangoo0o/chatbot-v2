import {useEffect, useRef, useState} from 'react';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {
  Layout,
  LayoutContent,
  VStack,
  HStack,
} from '@astryxdesign/core/Layout';
import {Text} from '@astryxdesign/core/Text';
import {TextArea} from '@astryxdesign/core/TextArea';
import {Banner} from '@astryxdesign/core/Banner';
import {Divider} from '@astryxdesign/core/Divider';
import {Button} from '@astryxdesign/core/Button';
import {useAnnounce} from '@astryxdesign/core/hooks';

export interface KnowledgeImportDialogProps {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  onImported: (result: {importedCount: number; skippedCount: number}) => void;
}

interface RawImportItem {
  title?: unknown;
  entry_type?: unknown;
  question_pattern?: unknown;
  wrong_answer?: unknown;
  verified_answer?: unknown;
  workbook_scope?: unknown;
  access_scope?: unknown;
  is_pinned?: unknown;
  is_active?: unknown;
  expires_at?: unknown;
}

function normalizeImportPayload(rawJson: string): {
  entries?: Array<Record<string, unknown>>;
  error?: string;
} {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch {
    return {error: 'Invalid JSON format. Please paste a valid rules backup JSON.'};
  }

  const candidateList: unknown = Array.isArray(parsed)
    ? parsed
    : parsed && typeof parsed === 'object' && 'entries' in parsed
      ? (parsed as {entries?: unknown}).entries
      : null;

  if (!Array.isArray(candidateList) || candidateList.length === 0) {
    return {
      error:
        'JSON must be a non-empty array of rules or an object containing an "entries" array.',
    };
  }

  if (candidateList.length > 50) {
    return {
      error: 'You can import up to 50 rules at once. Please split larger backups.',
    };
  }

  const normalized: Array<Record<string, unknown>> = [];
  for (let i = 0; i < candidateList.length; i += 1) {
    const raw = candidateList[i] as RawImportItem;
    if (!raw || typeof raw !== 'object') {
      return {error: `Item #${i + 1} is not a valid rule object.`};
    }
    const title = typeof raw.title === 'string' ? raw.title.trim() : '';
    const verifiedAnswer =
      typeof raw.verified_answer === 'string' ? raw.verified_answer.trim() : '';
    if (title.length < 2 || verifiedAnswer.length < 2) {
      return {
        error: `Item #${i + 1} must include both "title" and "verified_answer" (at least 2 characters each).`,
      };
    }
    const entryType = raw.entry_type === 'rule' ? 'rule' : 'fact';
    const scopeRaw =
      typeof raw.access_scope === 'string'
        ? raw.access_scope.trim().toLowerCase()
        : '';
    if (scopeRaw !== 'user' && scopeRaw !== 'staff' && scopeRaw !== 'admin') {
      return {
        error: `Item #${i + 1} must set "access_scope" to "user", "staff", or "admin" so visibility is never widened by accident.`,
      };
    }
    const accessScope = scopeRaw;
    normalized.push({
      title,
      entry_type: entryType,
      question_pattern:
        typeof raw.question_pattern === 'string' ? raw.question_pattern : '',
      wrong_answer:
        typeof raw.wrong_answer === 'string' ? raw.wrong_answer : '',
      verified_answer: verifiedAnswer,
      workbook_scope:
        typeof raw.workbook_scope === 'string' ? raw.workbook_scope : '',
      access_scope: accessScope,
      is_pinned: Boolean(raw.is_pinned),
      is_active: raw.is_active === undefined ? true : Boolean(raw.is_active),
      expires_at: typeof raw.expires_at === 'string' ? raw.expires_at : null,
    });
  }

  return {entries: normalized};
}

function KnowledgeImportBody({
  onClose,
  onImported,
  onBusyChange,
}: {
  onClose: () => void;
  onImported: KnowledgeImportDialogProps['onImported'];
  onBusyChange: (busy: boolean) => void;
}) {
  const announce = useAnnounce();
  const [jsonText, setJsonText] = useState<string>('');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [isImporting, setIsImporting] = useState<boolean>(false);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(
    () => () => {
      abortRef.current?.abort();
      onBusyChange(false);
    },
    [onBusyChange],
  );

  const handleImport = async () => {
    if (isImporting) {
      return;
    }
    const check = normalizeImportPayload(jsonText.trim());
    if (check.error || !check.entries) {
      setErrorMsg(check.error ?? 'Could not parse rules JSON.');
      announce(check.error ?? 'Could not parse rules JSON.');
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setIsImporting(true);
    onBusyChange(true);
    setErrorMsg(null);

    try {
      const res = await fetch('/api/admin/knowledge/import', {
        method: 'POST',
        credentials: 'include',
        headers: {'Content-Type': 'application/json'},
        signal: controller.signal,
        body: JSON.stringify({entries: check.entries}),
      });
      const data = (await res.json().catch(() => ({}))) as {
        imported_count?: number;
        skipped_count?: number;
        detail?: unknown;
      };
      if (controller.signal.aborted) {
        return;
      }
      if (!res.ok) {
        const msg =
          typeof data.detail === 'string'
            ? data.detail
            : `Failed to import rules (HTTP ${res.status}). Check that every field is within its allowed length.`;
        setErrorMsg(msg);
        announce(msg);
        return;
      }
      const importedCount = data.imported_count ?? 0;
      const skippedCount = data.skipped_count ?? 0;
      announce(
        `Imported ${importedCount} rules and skipped ${skippedCount} duplicates`,
      );
      onClose();
      onImported({importedCount, skippedCount});
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        const msg = 'Network error while importing rules.';
        setErrorMsg(msg);
        announce(msg);
      }
    } finally {
      if (!controller.signal.aborted) {
        setIsImporting(false);
        onBusyChange(false);
      }
    }
  };

  return (
    <Layout
      header={
        <DialogHeader
          title="Import Verified Rules (JSON Backup)"
          subtitle="Paste an exported HAMAKA rules JSON file. Exact duplicates are skipped automatically."
          onOpenChange={open => {
            if (!open && !isImporting) {
              onClose();
            }
          }}
        />
      }
      content={
        <LayoutContent padding={5}>
          <VStack gap={4} width="100%">
            {errorMsg ? (
              <Banner status="error" title={errorMsg} collapsible={false} />
            ) : null}

            <Text type="supporting" color="secondary">
              Use the &quot;Export JSON&quot; button to back up your rules, or paste up to 50 rules below to restore or migrate across environments.
            </Text>

            <TextArea
              label="Rules JSON Payload"
              value={jsonText}
              onChange={setJsonText}
              placeholder='{"entries": [{"title": "Residential = Patients", "entry_type": "rule", "verified_answer": "Always refer to Residential and MedDetox enrollees as Patients.", "access_scope": "user"}]}'
              isRequired
              width="100%"
            />

            <Divider />

            <HStack gap={2} hAlign="end" vAlign="center" width="100%">
              <Button
                label="Cancel"
                variant="ghost"
                size="md"
                isDisabled={isImporting}
                onClick={onClose}
              />
              <Button
                label="Import Rules"
                variant="primary"
                size="md"
                isLoading={isImporting}
                isDisabled={!jsonText.trim()}
                onClick={() => {
                  void handleImport();
                }}
              />
            </HStack>
          </VStack>
        </LayoutContent>
      }
    />
  );
}

export function KnowledgeImportDialog({
  isOpen,
  onOpenChange,
  onImported,
}: KnowledgeImportDialogProps) {
  const [isBusy, setIsBusy] = useState<boolean>(false);

  return (
    <Dialog
      isOpen={isOpen}
      onOpenChange={open => {
        if (!isBusy) {
          onOpenChange(open);
        }
      }}
      width={600}
      purpose="form">
      {isOpen ? (
        <KnowledgeImportBody
          onClose={() => onOpenChange(false)}
          onImported={onImported}
          onBusyChange={setIsBusy}
        />
      ) : null}
    </Dialog>
  );
}
