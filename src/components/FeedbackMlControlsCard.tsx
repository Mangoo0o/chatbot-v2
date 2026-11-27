import { useEffect, useRef, useState } from 'react';
import { VStack, HStack, StackItem } from '@astryxdesign/core/Layout';
import { Heading, Text } from '@astryxdesign/core/Text';
import { Card } from '@astryxdesign/core/Card';
import { Banner } from '@astryxdesign/core/Banner';
import { Token } from '@astryxdesign/core/Token';
import { TextInput } from '@astryxdesign/core/TextInput';
import { Button } from '@astryxdesign/core/Button';
import { IconButton } from '@astryxdesign/core/IconButton';
import { Icon } from '@astryxdesign/core/Icon';
import { Divider } from '@astryxdesign/core/Divider';
import { useAnnounce } from '@astryxdesign/core/hooks';
import {
  ArrowPathIcon,
  BeakerIcon,
  PlusIcon,
  SparklesIcon,
  XMarkIcon,
} from '@heroicons/react/24/outline';
import type {
  FeedbackModelSummary,
  FeedbackTriggerTestResult,
} from '../data/clinicalData';
import { ConfirmDialog } from './ConfirmDialog';

export interface FeedbackMlControlsCardProps {
  summary: FeedbackModelSummary;
  onModelChanged: (message: string) => void;
}

function humanizeSectionId(rawId: string): string {
  const cleaned = rawId
    .replace(/^doc[_:-]/i, '')
    .replace(/[_-]+/g, ' ')
    .trim();
  if (!cleaned) {
    return rawId;
  }
  return cleaned.replace(/\b\w/g, char => char.toUpperCase());
}

function formatPriorityDelta(multiplier: number): string {
  const pct = Math.round((multiplier - 1) * 100);
  if (pct > 0) {
    return `+${pct}% higher priority`;
  }
  if (pct < 0) {
    return `${pct}% lower priority`;
  }
  return 'neutral';
}

function formatTriggerWeight(weight: number): string {
  if (weight >= 0) {
    return `+${weight.toFixed(2)}`;
  }
  return `${weight.toFixed(2)} (suppressed)`;
}

export function FeedbackMlControlsCard({
  summary,
  onModelChanged,
}: FeedbackMlControlsCardProps) {
  const announce = useAnnounce();
  const [customPhrase, setCustomPhrase] = useState<string>('');
  const [isUpdatingPhrase, setIsUpdatingPhrase] = useState<boolean>(false);
  const [removingKey, setRemovingKey] = useState<string | null>(null);
  const [testPhrase, setTestPhrase] = useState<string>('');
  const [isTestingPhrase, setIsTestingPhrase] = useState<boolean>(false);
  const [testResult, setTestResult] =
    useState<FeedbackTriggerTestResult | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);
  const [isResetConfirmOpen, setIsResetConfirmOpen] = useState<boolean>(false);
  const [isResetting, setIsResetting] = useState<boolean>(false);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  const handleManagePhrase = async (action: 'add' | 'suppress') => {
    const clean = customPhrase.trim();
    if (clean.length < 2 || isUpdatingPhrase) {
      return;
    }
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setIsUpdatingPhrase(true);
    setLocalError(null);
    try {
      const res = await fetch('/api/admin/feedback/triggers', {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({ phrase: clean, action }),
      });
      const data = (await res.json().catch(() => ({}))) as { detail?: string };
      if (controller.signal.aborted) {
        return;
      }
      if (!res.ok) {
        const msg =
          data.detail ?? `Could not update complaint phrase (HTTP ${res.status}).`;
        setLocalError(msg);
        announce(msg);
        return;
      }
      setCustomPhrase('');
      const msg =
        action === 'add'
          ? `Added "${clean}" to auto-detected complaint phrases.`
          : `Suppressed "${clean}" so it won't trigger false alarms.`;
      announce(msg);
      onModelChanged(msg);
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        const msg = 'Network error while updating complaint phrase.';
        setLocalError(msg);
        announce(msg);
      }
    } finally {
      if (!controller.signal.aborted) {
        setIsUpdatingPhrase(false);
      }
    }
  };

  const handleRemoveLearnedFeature = async (
    rawKey: string,
    displayLabel: string,
  ) => {
    if (removingKey) {
      return;
    }
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setRemovingKey(rawKey);
    setLocalError(null);
    try {
      const res = await fetch('/api/admin/feedback/triggers/remove', {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({ feature_key: rawKey }),
      });
      const data = (await res.json().catch(() => ({}))) as { detail?: string };
      if (controller.signal.aborted) {
        return;
      }
      if (!res.ok) {
        const msg =
          data.detail ?? `Could not remove phrase "${displayLabel}".`;
        setLocalError(msg);
        announce(msg);
        return;
      }
      const msg = `Removed learned weight for "${displayLabel}".`;
      announce(msg);
      onModelChanged(msg);
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        const msg = 'Network error while removing phrase.';
        setLocalError(msg);
        announce(msg);
      }
    } finally {
      if (!controller.signal.aborted) {
        setRemovingKey(null);
      }
    }
  };

  const handleTestPhrase = async () => {
    const clean = testPhrase.trim();
    if (!clean || isTestingPhrase) {
      return;
    }
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setIsTestingPhrase(true);
    setLocalError(null);
    try {
      const res = await fetch('/api/admin/feedback/test-trigger', {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({ followup_message: clean }),
      });
      const data = (await res.json().catch(() => ({}))) as Partial<
        FeedbackTriggerTestResult
      > & { detail?: string };
      if (controller.signal.aborted) {
        return;
      }
      if (!res.ok || typeof data.triggered !== 'boolean') {
        const msg =
          data.detail ?? `Could not test phrase (HTTP ${res.status}).`;
        setLocalError(msg);
        announce(msg);
        return;
      }
      const typedResult: FeedbackTriggerTestResult = {
        triggered: data.triggered,
        probability: data.probability ?? 0,
        confidence: data.confidence ?? 0,
        trigger_phrase: data.trigger_phrase ?? '',
        bias: data.bias ?? 0,
        matched_features: data.matched_features ?? [],
      };
      setTestResult(typedResult);
      announce(
        typedResult.triggered
          ? `Would auto-flag at ${typedResult.confidence}% confidence`
          : `Not flagged (${typedResult.confidence}% score)`,
      );
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        const msg = 'Network error while testing phrase.';
        setLocalError(msg);
        announce(msg);
      }
    } finally {
      if (!controller.signal.aborted) {
        setIsTestingPhrase(false);
      }
    }
  };

  const handleResetModel = async () => {
    if (isResetting) {
      return;
    }
    setIsResetting(true);
    setLocalError(null);
    try {
      const res = await fetch('/api/admin/feedback/reset-model', {
        method: 'POST',
        credentials: 'include',
      });
      if (!res.ok) {
        const err = (await res.json().catch(() => ({}))) as { detail?: string };
        const msg = err.detail ?? 'Could not reset learned AI weights.';
        setLocalError(msg);
        announce(msg);
        return;
      }
      setTestResult(null);
      setIsResetConfirmOpen(false);
      const msg =
        'Reset learned auto-detection weights back to calibrated defaults.';
      announce(msg);
      onModelChanged(msg);
    } catch {
      const msg = 'Network error while resetting AI weights.';
      setLocalError(msg);
      announce(msg);
    } finally {
      setIsResetting(false);
    }
  };

  return (
    <Card variant="muted" padding={4}>
      <VStack gap={3} width="100%">
        <HStack gap={2} vAlign="center" hAlign="between" wrap="wrap">
          <HStack gap={2} vAlign="center">
            <Icon icon={SparklesIcon} size="sm" color="accent" />
            <Heading level={3}>AI Auto-Detection & Sensitivity Controls</Heading>
          </HStack>
          <HStack gap={2} vAlign="center">
            <Text type="supporting" color="secondary" hasTabularNumbers>
              {`${summary.sgd_training_samples} Admin review(s) learned`}
            </Text>
            <Button
              label="Reset AI Weights"
              variant="ghost"
              size="sm"
              icon={<Icon icon={ArrowPathIcon} size="sm" />}
              isDisabled={isResetting}
              onClick={() => setIsResetConfirmOpen(true)}
            />
          </HStack>
        </HStack>

        {localError ? (
          <Banner
            status="error"
            title={localError}
            isDismissable
            collapsible={false}
            onDismiss={() => setLocalError(null)}
          />
        ) : null}

        <VStack gap={2} width="100%">
          <Text type="label" weight="semibold">
            Custom & Learned Complaint Phrases (English, Tagalog, Ilocano)
          </Text>
          <Text type="supporting" color="secondary">
            When a user replies with these phrases after an answer, HAMAKA automatically flags the reply for Admin review. Add regional phrases (e.g., &quot;madi daytoy&quot;, &quot;saan a husto&quot;) or suppress words that cause false alarms.
          </Text>

          <HStack gap={2} vAlign="end" wrap="wrap" width="100%">
            <StackItem size="fill">
              <TextInput
                label="Add or suppress a complaint phrase"
                isLabelHidden
                value={customPhrase}
                onChange={setCustomPhrase}
                placeholder='e.g., "madi daytoy", "saan a husto", "kulang yung bilang"'
                width="100%"
              />
            </StackItem>
            <Button
              label="Add Phrase"
              variant="secondary"
              size="md"
              icon={<Icon icon={PlusIcon} size="sm" />}
              isLoading={isUpdatingPhrase}
              isDisabled={customPhrase.trim().length < 2}
              onClick={() => {
                void handleManagePhrase('add');
              }}
            />
            <Button
              label="Suppress Phrase"
              variant="ghost"
              size="md"
              isDisabled={isUpdatingPhrase || customPhrase.trim().length < 2}
              onClick={() => {
                void handleManagePhrase('suppress');
              }}
            />
          </HStack>

          {summary.top_learned_triggers.length > 0 ? (
            <HStack gap={1.5} wrap="wrap">
              {summary.top_learned_triggers.map(item => {
                const featureKey = item.raw_key || item.feature;
                return (
                  <HStack key={featureKey} gap={0.5} vAlign="center">
                    <Token
                      size="sm"
                      color={item.weight >= 0 ? 'orange' : 'gray'}
                      label={`"${item.feature}" (${formatTriggerWeight(item.weight)})`}
                    />
                    <IconButton
                      label={`Remove learned weight for ${item.feature}`}
                      tooltip="Remove custom weight"
                      variant="ghost"
                      size="sm"
                      icon={<Icon icon={XMarkIcon} size="sm" />}
                      isDisabled={removingKey === featureKey}
                      onClick={() => {
                        void handleRemoveLearnedFeature(
                          featureKey,
                          item.feature,
                        );
                      }}
                    />
                  </HStack>
                );
              })}
            </HStack>
          ) : (
            <Text type="supporting" color="secondary">
              Using built-in English &amp; Tagalog complaint defaults (e.g., &quot;wrong answer&quot;, &quot;recheck&quot;, &quot;mali yung sagot mo&quot;, &quot;bilangin mo ulit&quot;).
            </Text>
          )}
        </VStack>

        <Divider />

        <VStack gap={2} width="100%">
          <HStack gap={1.5} vAlign="center">
            <Icon icon={BeakerIcon} size="sm" color="accent" />
            <Text type="label" weight="semibold">
              Test a User Follow-Up Phrase (0 API Tokens)
            </Text>
          </HStack>
          <HStack gap={2} vAlign="end" wrap="wrap" width="100%">
            <StackItem size="fill">
              <TextInput
                label="Sample user follow-up message"
                isLabelHidden
                value={testPhrase}
                onChange={setTestPhrase}
                placeholder='Type a sample reply, e.g., "madi daytoy bilang mo" or "thanks, check OPD next"'
                width="100%"
              />
            </StackItem>
            <Button
              label="Test Phrase"
              variant="secondary"
              size="md"
              isLoading={isTestingPhrase}
              isDisabled={!testPhrase.trim()}
              onClick={() => {
                void handleTestPhrase();
              }}
            />
          </HStack>
          {testResult ? (
            <HStack gap={2} vAlign="center" wrap="wrap">
              <Token
                size="sm"
                color={testResult.triggered ? 'orange' : 'green'}
                label={
                  testResult.triggered
                    ? `Would Auto-Flag (${testResult.confidence}% confidence)`
                    : `Normal Follow-Up (${testResult.confidence}% score)`
                }
              />
              {testResult.trigger_phrase ? (
                <Text type="supporting" color="secondary">
                  {`Matched: "${testResult.trigger_phrase}"`}
                </Text>
              ) : null}
              {testResult.matched_features.slice(0, 3).map(feat => (
                <Token
                  key={`tf-${feat.raw_key || feat.feature}`}
                  size="sm"
                  color="gray"
                  label={`"${feat.feature}" (${feat.weight >= 0 ? '+' : ''}${feat.weight})`}
                />
              ))}
            </HStack>
          ) : null}
        </VStack>

        {summary.corpus_bandit_weights.length > 0 ? (
          <>
            <Divider />
            <VStack gap={1.5} width="100%">
              <Text type="label" weight="semibold">
                Reference Document Priority Boosts
              </Text>
              <Text type="supporting" color="secondary">
                Sections that Admins confirmed as helpful are ranked higher; sections tied to confirmed issues are ranked lower.
              </Text>
              <HStack gap={1.5} wrap="wrap">
                {summary.corpus_bandit_weights.map(item => (
                  <Token
                    key={item.section_id}
                    size="sm"
                    color={item.multiplier >= 1 ? 'teal' : 'red'}
                    label={`${humanizeSectionId(item.section_id)} (${formatPriorityDelta(item.multiplier)})`}
                  />
                ))}
              </HStack>
            </VStack>
          </>
        ) : null}
      </VStack>

      <ConfirmDialog
        isOpen={isResetConfirmOpen}
        onOpenChange={open => {
          if (!isResetting) {
            setIsResetConfirmOpen(open);
          }
        }}
        title="Reset learned AI detection weights?"
        description="This clears custom phrases and resets auto-detection sensitivity back to HAMAKA's calibrated English and Tagalog defaults. Your saved Verified Rules will not be affected."
        confirmLabel="Reset Weights"
        isDestructive
        isLoading={isResetting}
        onConfirm={handleResetModel}
      />
    </Card>
  );
}
