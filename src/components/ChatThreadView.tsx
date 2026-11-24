import type { ReactNode } from 'react';
import {
  LayoutContent,
  VStack,
  HStack,
  Stack,
  StackItem,
} from '@astryxdesign/core/Layout';
import { Center } from '@astryxdesign/core/Center';
import { Text } from '@astryxdesign/core/Text';
import {
  ChatLayout,
  ChatMessage,
  ChatMessageBubble,
  ChatMessageList,
  ChatMessageMetadata,
  ChatSystemMessage,
} from '@astryxdesign/core/Chat';
import {
  ToggleButton,
  ToggleButtonGroup,
} from '@astryxdesign/core/ToggleButton';
import { List, ListItem } from '@astryxdesign/core/List';
import { StatusDot } from '@astryxdesign/core/StatusDot';
import { Token } from '@astryxdesign/core/Token';
import { Icon, type IconType } from '@astryxdesign/core/Icon';
import { ClickableCard } from '@astryxdesign/core/ClickableCard';
import { Markdown } from '@astryxdesign/core/Markdown';
import { Timestamp } from '@astryxdesign/core/Timestamp';
import {Button} from '@astryxdesign/core/Button';
import {
  AcademicCapIcon,
  BeakerIcon,
  ChevronRightIcon,
  ClipboardDocumentCheckIcon,
  HeartIcon,
  ShieldCheckIcon,
  TableCellsIcon,
} from '@heroicons/react/24/outline';
import type {
  ChatTurn,
  ClinicalMode,
  ClinicalThread,
  ModeSuggestion,
  UserRole,
} from '../data/clinicalData';
import {
  ChatChartCard,
  ChartLoadingCard,
  parseAssistantSegments,
} from './ChatChartCard';

function getSuggestionIcon(
  iconName: 'triage' | 'dosing' | 'sheet' | 'protocol' | 'shield',
): IconType {
  switch (iconName) {
    case 'triage':
      return HeartIcon;
    case 'dosing':
      return BeakerIcon;
    case 'sheet':
      return TableCellsIcon;
    case 'shield':
      return ShieldCheckIcon;
    case 'protocol':
    default:
      return ClipboardDocumentCheckIcon;
  }
}

export interface ChatThreadViewProps {
  role: UserRole;
  isZeroStateLanding: boolean;
  clinicalMode: ClinicalMode;
  onChangeClinicalMode: (nextMode: ClinicalMode) => void;
  activeSuggestions: ModeSuggestion[];
  activeThread: ClinicalThread | null;
  isStreaming: boolean;
  connectedSheetCount: number;
  totalLiveRows: number;
  thinkingLabel: string | null;
  composer: ReactNode;
  onSubmitPrompt: (prompt: string) => void;
  onSelectCitation: (citation: ChatTurn['sheetCitation'] | null) => void;
  onAdminDoubleCheck?: (payload: {
    question: string;
    previousAnswer: string;
    attachedTokens: string[];
  }) => void;
  onAdminCorrectAnswer?: (payload: {
    question: string;
    wrongAnswer: string;
    attachedTokens: string[];
  }) => void;
}

export function ChatThreadView({
  role,
  isZeroStateLanding,
  clinicalMode,
  onChangeClinicalMode,
  activeSuggestions,
  activeThread,
  isStreaming,
  connectedSheetCount,
  totalLiveRows,
  thinkingLabel,
  composer,
  onSubmitPrompt,
  onSelectCitation,
  onAdminDoubleCheck,
  onAdminCorrectAnswer,
}: ChatThreadViewProps) {
  if (isZeroStateLanding) {
    return (
      <LayoutContent padding={6}>
        <Center width="100%" height="100%">
          <Center width="100%" maxWidth={680}>
            <VStack gap={6} vAlign="center" hAlign="center" width="100%">
              <VStack gap={1.5} hAlign="center">
                <Text type="display-2" as="h1" justify="center">
                  Where should we start?
                </Text>
              </VStack>

              <Stack width="100%">{composer}</Stack>

              <VStack gap={4} hAlign="center" width="100%">
                <ToggleButtonGroup
                  label="Workspace mode"
                  type="single"
                  size="sm"
                  value={clinicalMode}
                  onChange={nextValue => {
                    if (typeof nextValue === 'string' && nextValue) {
                      onChangeClinicalMode(nextValue as ClinicalMode);
                    }
                  }}>
                  <ToggleButton value="consult" label="Consult">
                    Consult
                  </ToggleButton>
                  <ToggleButton value="protocol" label="Protocol">
                    Protocol
                  </ToggleButton>
                  <ToggleButton value="sheet" label="Sheet Lookup">
                    Sheet Lookup
                  </ToggleButton>
                </ToggleButtonGroup>

                <Stack width="100%">
                  <List edge="flush">
                    {activeSuggestions.map(suggestion => (
                      <ListItem
                        key={suggestion.id}
                        itemKey={suggestion.id}
                        label={<Text>{suggestion.label}</Text>}
                        startContent={
                          <Icon
                            icon={getSuggestionIcon(suggestion.iconName)}
                            size="sm"
                            color="secondary"
                          />
                        }
                        onClick={() => onSubmitPrompt(suggestion.prompt)}
                      />
                    ))}
                  </List>
                </Stack>
              </VStack>
            </VStack>
          </Center>
        </Center>
      </LayoutContent>
    );
  }

  return (
    <LayoutContent padding={0} isScrollable={false}>
      <VStack height="100%" width="100%">
        <ChatLayout density="spacious" composer={composer}>
          <ChatMessageList isStreaming={isStreaming}>
            <ChatSystemMessage variant="divider">
              {connectedSheetCount > 0
                ? `${connectedSheetCount} Live Google Sheet(s) Connected · ${totalLiveRows} rows`
                : 'No Google Sheets connected yet'}
            </ChatSystemMessage>

            {(activeThread?.messages ?? []).map((turn, turnIdx, allTurns) => {
              let precedingUserTurn: ChatTurn | undefined;
              if (turn.sender === 'assistant') {
                for (let idx = turnIdx - 1; idx >= 0; idx -= 1) {
                  if (allTurns[idx].sender === 'user') {
                    precedingUserTurn = allTurns[idx];
                    break;
                  }
                }
              }
              const rawQuestion = (precedingUserTurn?.text ?? '').replace(
                /^\[Double-check\]\s*/i,
                '',
              );
              const attachedTokens = precedingUserTurn?.attachedTokens ?? [];

              return (
              <ChatMessage key={turn.id} sender={turn.sender}>
                {turn.attachedTokens && turn.attachedTokens.length > 0 ? (
                  <HStack gap={1} wrap="wrap">
                    {turn.attachedTokens.map(tok => (
                      <Token key={tok} label={tok} color="blue" />
                    ))}
                  </HStack>
                ) : null}

                <ChatMessageBubble
                  variant={turn.sender === 'assistant' ? 'ghost' : 'filled'}
                  metadata={
                    <ChatMessageMetadata
                      timestamp={
                        <Timestamp value={turn.timestamp} format="time" />
                      }
                    />
                  }>
                  {turn.sender === 'assistant' ? (
                    <VStack gap={3} width="100%">
                      {parseAssistantSegments(
                        turn.text,
                        isStreaming && turnIdx === allTurns.length - 1,
                      ).map(
                        (segment, segIdx) =>
                          segment.type === 'chart' ? (
                            <ChatChartCard
                              key={`${turn.id}-chart-${segIdx}`}
                              spec={segment.spec}
                            />
                          ) : segment.type === 'chart-loading' ? (
                            <ChartLoadingCard
                              key={`${turn.id}-chart-loading-${segIdx}`}
                            />
                          ) : (
                            <Markdown
                              key={`${turn.id}-md-${segIdx}`}
                              headingLevelStart={2}>
                              {segment.content}
                            </Markdown>
                          ),
                      )}
                    </VStack>
                  ) : (
                    <Text>{turn.text}</Text>
                  )}
                </ChatMessageBubble>

                {role === 'admin' &&
                turn.sender === 'assistant' &&
                !isStreaming &&
                turn.text.trim().length > 0 &&
                rawQuestion.trim().length > 0 ? (
                  <HStack gap={1} vAlign="center" wrap="wrap">
                    {onAdminDoubleCheck ? (
                      <Button
                        label="Double-check"
                        variant="ghost"
                        size="sm"
                        icon={<Icon icon={ShieldCheckIcon} size="sm" />}
                        onClick={() =>
                          onAdminDoubleCheck({
                            question: rawQuestion,
                            previousAnswer: turn.text,
                            attachedTokens,
                          })
                        }
                      />
                    ) : null}
                    {onAdminCorrectAnswer ? (
                      <Button
                        label="Correct & Teach"
                        variant="ghost"
                        size="sm"
                        icon={<Icon icon={AcademicCapIcon} size="sm" />}
                        onClick={() =>
                          onAdminCorrectAnswer({
                            question: rawQuestion,
                            wrongAnswer: turn.text,
                            attachedTokens,
                          })
                        }
                      />
                    ) : null}
                  </HStack>
                ) : null}

                {turn.sheetCitation ? (
                  <ClickableCard
                    label={`Open ${turn.sheetCitation.title}`}
                    variant="muted"
                    padding={3}
                    maxWidth={420}
                    onClick={() =>
                      onSelectCitation(turn.sheetCitation ?? null)
                    }>
                    <HStack gap={3} vAlign="center" width="100%">
                      <Icon
                        icon={TableCellsIcon}
                        size="md"
                        color="accent"
                      />
                      <StackItem size="fill">
                        <VStack gap={0.5}>
                          <Text type="label" weight="semibold">
                            {turn.sheetCitation.title}
                          </Text>
                          <Text type="supporting" color="secondary">
                            {turn.sheetCitation.tabName} ·{' '}
                            {turn.sheetCitation.rowsCited}
                          </Text>
                        </VStack>
                      </StackItem>
                      <Icon
                        icon={ChevronRightIcon}
                        size="sm"
                        color="secondary"
                      />
                    </HStack>
                  </ClickableCard>
                ) : null}
              </ChatMessage>
              );
            })}

            {thinkingLabel ? (
              <ChatMessage sender="assistant">
                <ChatMessageBubble variant="ghost">
                  <HStack
                    gap={1.5}
                    paddingBlock={1.5}
                    vAlign="center"
                    role="status"
                    aria-label={thinkingLabel}
                    data-thinking-indicator="true">
                    <StatusDot
                      variant="accent"
                      label="HAMAKA is generating a response"
                      aria-hidden="true"
                    />
                    <StatusDot
                      variant="accent"
                      label="Thinking step 2"
                      aria-hidden="true"
                    />
                    <StatusDot
                      variant="accent"
                      label="Thinking step 3"
                      aria-hidden="true"
                    />
                  </HStack>
                </ChatMessageBubble>
              </ChatMessage>
            ) : null}
          </ChatMessageList>
        </ChatLayout>
      </VStack>
    </LayoutContent>
  );
}
