import {useCallback, useEffect, useRef, useState} from 'react';
import {VStack, HStack, StackItem} from '@astryxdesign/core/Layout';
import {Heading, Text} from '@astryxdesign/core/Text';
import {Card} from '@astryxdesign/core/Card';
import {Token} from '@astryxdesign/core/Token';
import {Button} from '@astryxdesign/core/Button';
import {Icon} from '@astryxdesign/core/Icon';
import {Divider} from '@astryxdesign/core/Divider';
import {
  ArrowPathIcon,
  BoltIcon,
  ChatBubbleLeftRightIcon,
  HeartIcon,
} from '@heroicons/react/24/outline';
import type {
  ClinicalPulseAlert,
  RuntimeTelemetrySummary,
} from '../data/clinicalData';

export interface AdminTelemetryPulseCardProps {
  refreshToken: number;
  onRunPromptInChat?: (prompt: string) => void;
}

const DEFAULT_TELEMETRY: RuntimeTelemetrySummary = {
  total_turns: 0,
  zero_token_turns: 0,
  fast_path_turns: 0,
  cache_hit_turns: 0,
  live_gemini_turns: 0,
  zero_token_rate: 0,
  avg_latency_ms: 0,
  fast_avg_latency_ms: 0,
  live_avg_latency_ms: 0,
  grounding_checked: 0,
  grounding_passed: 0,
  grounding_pass_rate: 100,
  auto_corrected_turns: 0,
  python_tool_calls: 0,
  model_breakdown: {},
  fast_path_breakdown: {},
};

export function AdminTelemetryPulseCard({
  refreshToken,
  onRunPromptInChat,
}: AdminTelemetryPulseCardProps) {
  const [telemetry, setTelemetry] =
    useState<RuntimeTelemetrySummary>(DEFAULT_TELEMETRY);
  const [alerts, setAlerts] = useState<ClinicalPulseAlert[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const abortRef = useRef<AbortController | null>(null);

  const loadTelemetry = useCallback(async (signal?: AbortSignal) => {
    setIsLoading(true);
    try {
      const res = await fetch('/api/admin/telemetry', {
        credentials: 'include',
        signal,
      });
      if (!res.ok || signal?.aborted) {
        return;
      }
      const data = (await res.json()) as {
        telemetry?: Partial<RuntimeTelemetrySummary>;
        pulse_alerts?: ClinicalPulseAlert[];
      };
      if (signal?.aborted) {
        return;
      }
      if (data.telemetry) {
        setTelemetry({...DEFAULT_TELEMETRY, ...data.telemetry});
      }
      if (Array.isArray(data.pulse_alerts)) {
        setAlerts(data.pulse_alerts);
      }
    } catch {
      // Ignore transient telemetry fetch errors
    } finally {
      if (!signal?.aborted) {
        setIsLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    void loadTelemetry(controller.signal);
    return () => controller.abort();
  }, [loadTelemetry, refreshToken]);

  const handleRefresh = () => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    void loadTelemetry(controller.signal);
  };

  return (
    <Card variant="muted" padding={4}>
      <VStack gap={3} width="100%">
        <HStack gap={2} hAlign="between" vAlign="center" wrap="wrap">
          <HStack gap={2} vAlign="center">
            <Icon icon={BoltIcon} size="sm" color="accent" />
            <Heading level={3}>Speed, Accuracy & Daily Clinical Pulse</Heading>
          </HStack>
          <Button
            label="Refresh Pulse"
            variant="ghost"
            size="sm"
            icon={<Icon icon={ArrowPathIcon} size="sm" />}
            isLoading={isLoading}
            onClick={handleRefresh}
          />
        </HStack>

        <HStack gap={3} wrap="wrap" width="100%">
          <StackItem size="fill">
            <Card variant="default" padding={3}>
              <VStack gap={0.5}>
                <Text type="supporting" color="secondary">
                  0-Token Instant Rate
                </Text>
                <Text type="large" weight="semibold" hasTabularNumbers>
                  {`${telemetry.zero_token_rate}%`}
                </Text>
                <Text type="supporting" color="secondary">
                  {`${telemetry.zero_token_turns} of ${telemetry.total_turns} turns (${telemetry.cache_hit_turns} cached)`}
                </Text>
              </VStack>
            </Card>
          </StackItem>
          <StackItem size="fill">
            <Card variant="default" padding={3}>
              <VStack gap={0.5}>
                <Text type="supporting" color="secondary">
                  Avg Response Speed
                </Text>
                <Text type="large" weight="semibold" hasTabularNumbers>
                  {`${telemetry.avg_latency_ms} ms`}
                </Text>
                <Text type="supporting" color="secondary">
                  {`Instant: ${telemetry.fast_avg_latency_ms} ms · Live AI: ${telemetry.live_avg_latency_ms} ms`}
                </Text>
              </VStack>
            </Card>
          </StackItem>
          <StackItem size="fill">
            <Card variant="default" padding={3}>
              <VStack gap={0.5}>
                <Text type="supporting" color="secondary">
                  Numeric Grounding Pass
                </Text>
                <Text type="large" weight="semibold" hasTabularNumbers>
                  {`${telemetry.grounding_pass_rate}%`}
                </Text>
                <Text type="supporting" color="secondary">
                  {`${telemetry.grounding_passed}/${telemetry.grounding_checked} verified · ${telemetry.python_tool_calls} Python tool call(s)`}
                </Text>
              </VStack>
            </Card>
          </StackItem>
        </HStack>

        {alerts.length > 0 ? (
          <>
            <Divider />
            <VStack gap={2} width="100%">
              <HStack gap={1.5} vAlign="center">
                <Icon icon={HeartIcon} size="sm" color="accent" />
                <Text type="label" weight="semibold">
                  Daily Clinical Pulse (Live Sheet Alerts · 0 API Tokens)
                </Text>
              </HStack>
              {alerts.map(alert => (
                <Card key={alert.id} variant="default" padding={3}>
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
                            color={
                              alert.severity === 'error'
                                ? 'red'
                                : alert.severity === 'warning'
                                  ? 'orange'
                                  : 'teal'
                            }
                            label={
                              alert.severity === 'warning'
                                ? 'Attention'
                                : alert.severity === 'error'
                                  ? 'Critical'
                                  : 'Live Pulse'
                            }
                          />
                          <Text type="label" weight="semibold">
                            {alert.title}
                          </Text>
                        </HStack>
                        <Text type="supporting" color="secondary">
                          {alert.detail}
                        </Text>
                      </VStack>
                    </StackItem>
                    {alert.suggested_prompt && onRunPromptInChat ? (
                      <Button
                        label="Investigate in Chat"
                        variant="secondary"
                        size="sm"
                        icon={<Icon icon={ChatBubbleLeftRightIcon} size="sm" />}
                        onClick={() => onRunPromptInChat(alert.suggested_prompt)}
                      />
                    ) : null}
                  </HStack>
                </Card>
              ))}
            </VStack>
          </>
        ) : null}
      </VStack>
    </Card>
  );
}
