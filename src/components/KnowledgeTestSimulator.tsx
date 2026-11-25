import {type FormEvent, useEffect, useRef, useState} from 'react';
import {VStack, HStack, StackItem} from '@astryxdesign/core/Layout';
import {Heading, Text} from '@astryxdesign/core/Text';
import {Card} from '@astryxdesign/core/Card';
import {Banner} from '@astryxdesign/core/Banner';
import {TextInput} from '@astryxdesign/core/TextInput';
import {Selector} from '@astryxdesign/core/Selector';
import {Button} from '@astryxdesign/core/Button';
import {Icon} from '@astryxdesign/core/Icon';
import {useAnnounce} from '@astryxdesign/core/hooks';
import {BeakerIcon} from '@heroicons/react/24/outline';
import type {
  GoogleSheetWorkbookConfig,
  UserRole,
  VerifiedKnowledgeEntry,
} from '../data/clinicalData';

interface KnowledgeTestResult {
  pinned: VerifiedKnowledgeEntry[];
  matched: Array<{score: number; entry: VerifiedKnowledgeEntry}>;
}

export interface KnowledgeTestSimulatorProps {
  workbooks: GoogleSheetWorkbookConfig[];
}

export function KnowledgeTestSimulator({
  workbooks,
}: KnowledgeTestSimulatorProps) {
  const announce = useAnnounce();
  const [testQuery, setTestQuery] = useState<string>('');
  const [testRole, setTestRole] = useState<UserRole>('user');
  const [testWorkbook, setTestWorkbook] = useState<string>('');
  const [isTesting, setIsTesting] = useState<boolean>(false);
  const [testError, setTestError] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<KnowledgeTestResult | null>(
    null,
  );
  const testAbortRef = useRef<AbortController | null>(null);

  useEffect(() => () => testAbortRef.current?.abort(), []);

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

  return (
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
  );
}
