import {type FormEvent, useEffect, useRef, useState} from 'react';
import {VStack, HStack, StackItem} from '@astryxdesign/core/Layout';
import {Heading, Text} from '@astryxdesign/core/Text';
import {Card} from '@astryxdesign/core/Card';
import {Banner} from '@astryxdesign/core/Banner';
import {Token} from '@astryxdesign/core/Token';
import {TextInput} from '@astryxdesign/core/TextInput';
import {Selector} from '@astryxdesign/core/Selector';
import {Button} from '@astryxdesign/core/Button';
import {Icon} from '@astryxdesign/core/Icon';
import {Divider} from '@astryxdesign/core/Divider';
import {useAnnounce} from '@astryxdesign/core/hooks';
import {BeakerIcon, PencilSquareIcon} from '@heroicons/react/24/outline';
import type {
  GoogleSheetWorkbookConfig,
  KnowledgeTestDiagnostic,
  UserRole,
  VerifiedKnowledgeEntry,
} from '../data/clinicalData';

interface KnowledgeTestResult {
  pinned: VerifiedKnowledgeEntry[];
  matched: Array<{score: number; entry: VerifiedKnowledgeEntry}>;
  near_misses?: KnowledgeTestDiagnostic[];
}

export interface KnowledgeTestSimulatorProps {
  workbooks: GoogleSheetWorkbookConfig[];
  onEditEntry?: (entry: VerifiedKnowledgeEntry) => void;
}

function getReasonBadge(reasonCode: string): {
  label: string;
  color: 'orange' | 'red' | 'gray' | 'purple';
} {
  switch (reasonCode) {
    case 'paused':
      return {label: 'Paused', color: 'gray'};
    case 'expired':
      return {label: 'Expired', color: 'orange'};
    case 'rbac_blocked':
      return {label: 'Role Blocked', color: 'red'};
    case 'workbook_scope':
      return {label: 'Different Sheet', color: 'purple'};
    case 'pin_limit':
      return {label: 'Pin Cap (10)', color: 'orange'};
    default:
      return {label: 'Low Match', color: 'gray'};
  }
}

export function KnowledgeTestSimulator({
  workbooks,
  onEditEntry,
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
        const nearCount = data.near_misses?.length ?? 0;
        announce(
          `${data.pinned.length} pinned, ${data.matched.length} matched, and ${nearCount} blocked or near-miss rules`,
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

  const nearMisses = testResult?.near_misses ?? [];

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
            Preview which rules fire for any user role and question — and see exact reasons why other rules did not fire.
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
            <VStack gap={3} width="100%">
              <VStack gap={2} width="100%">
                <Text type="label" weight="semibold">
                  {`Rules That Will Fire · Pinned (${testResult.pinned.length}) · Matched (${testResult.matched.length})`}
                </Text>
                {testResult.pinned.map(item => (
                  <Card key={`pin-${item.id}`} variant="default" padding={3}>
                    <HStack gap={2} hAlign="between" vAlign="start" wrap="wrap">
                      <StackItem size="fill">
                        <VStack gap={0.5}>
                          <HStack gap={1.5} vAlign="center" wrap="wrap">
                            <Token size="sm" color="teal" label="Pinned" />
                            <Text type="label" weight="semibold">
                              {item.title}
                            </Text>
                            <Text type="supporting" color="secondary">
                              {`· ${item.access_scope.toUpperCase()}`}
                            </Text>
                          </HStack>
                          <Text type="supporting" color="secondary">
                            {item.verified_answer}
                          </Text>
                        </VStack>
                      </StackItem>
                      {onEditEntry ? (
                        <Button
                          label="Edit"
                          variant="ghost"
                          size="sm"
                          icon={<Icon icon={PencilSquareIcon} size="sm" />}
                          onClick={() => onEditEntry(item)}
                        />
                      ) : null}
                    </HStack>
                  </Card>
                ))}
                {testResult.matched.map(hit => (
                  <Card
                    key={`hit-${hit.entry.id}`}
                    variant="default"
                    padding={3}>
                    <HStack gap={2} hAlign="between" vAlign="start" wrap="wrap">
                      <StackItem size="fill">
                        <VStack gap={0.5}>
                          <HStack gap={1.5} vAlign="center" wrap="wrap">
                            <Token
                              size="sm"
                              color="green"
                              label={`Match ${hit.score}`}
                            />
                            <Text type="label" weight="semibold">
                              {hit.entry.title}
                            </Text>
                            <Text type="supporting" color="secondary">
                              {`· ${hit.entry.access_scope.toUpperCase()}`}
                            </Text>
                          </HStack>
                          <Text type="supporting" color="secondary">
                            {hit.entry.verified_answer}
                          </Text>
                        </VStack>
                      </StackItem>
                      {onEditEntry ? (
                        <Button
                          label="Edit"
                          variant="ghost"
                          size="sm"
                          icon={<Icon icon={PencilSquareIcon} size="sm" />}
                          onClick={() => onEditEntry(hit.entry)}
                        />
                      ) : null}
                    </HStack>
                  </Card>
                ))}
                {testResult.pinned.length === 0 &&
                testResult.matched.length === 0 ? (
                  <Text type="supporting" color="secondary">
                    No verified rules fired for this query and role.
                  </Text>
                ) : null}
              </VStack>

              {nearMisses.length > 0 ? (
                <>
                  <Divider />
                  <VStack gap={2} width="100%">
                    <Text type="label" weight="semibold">
                      {`Why Didn't Other Rules Fire? (${nearMisses.length})`}
                    </Text>
                    {nearMisses.map(diag => {
                      const badge = getReasonBadge(diag.reason_code);
                      return (
                        <Card
                          key={`miss-${diag.entry.id}`}
                          variant="default"
                          padding={3}>
                          <HStack
                            gap={2}
                            hAlign="between"
                            vAlign="start"
                            wrap="wrap">
                            <StackItem size="fill">
                              <VStack gap={0.5}>
                                <HStack gap={1.5} vAlign="center" wrap="wrap">
                                  <Token
                                    size="sm"
                                    color={badge.color}
                                    label={badge.label}
                                  />
                                  <Text type="label" weight="semibold">
                                    {diag.entry.title}
                                  </Text>
                                  {diag.score > 0 ? (
                                    <Text type="supporting" color="secondary">
                                      {`· Score ${diag.score}`}
                                    </Text>
                                  ) : null}
                                </HStack>
                                <Text type="supporting" color="secondary">
                                  {diag.reason}
                                </Text>
                              </VStack>
                            </StackItem>
                            {onEditEntry ? (
                              <Button
                                label="Edit Rule"
                                variant="secondary"
                                size="sm"
                                icon={
                                  <Icon icon={PencilSquareIcon} size="sm" />
                                }
                                onClick={() => onEditEntry(diag.entry)}
                              />
                            ) : null}
                          </HStack>
                        </Card>
                      );
                    })}
                  </VStack>
                </>
              ) : null}
            </VStack>
          ) : null}
        </VStack>
      </form>
    </Card>
  );
}
