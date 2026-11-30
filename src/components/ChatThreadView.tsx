import { memo, useMemo, useState, type ReactNode } from 'react';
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
import { Button } from '@astryxdesign/core/Button';
import { IconButton } from '@astryxdesign/core/IconButton';
import {
  AcademicCapIcon,
  BeakerIcon,
  CheckIcon,
  ChevronRightIcon,
  ClipboardDocumentCheckIcon,
  ClipboardDocumentIcon,
  HandThumbDownIcon,
  HandThumbUpIcon,
  HeartIcon,
  PencilIcon,
  ShieldCheckIcon,
  SparklesIcon,
  TableCellsIcon,
} from '@heroicons/react/24/outline';
import type {
  ChatTurn,
  ClinicalMode,
  ClinicalThread,
  FeedbackReasonTag,
  ModeSuggestion,
  UserRole,
} from '../data/clinicalData';
import {
  ChatChartCard,
  ChartLoadingCard,
  parseAssistantSegments,
} from './ChatChartCard';
import {
  ChatDashboardCard,
  DashboardLoadingCard,
} from './ChatDashboardCard';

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

const DISLIKE_REASON_OPTIONS: ReadonlyArray<{
  tag: FeedbackReasonTag;
  label: string;
}> = [
    { tag: 'wrong_count', label: 'Wrong Count' },
    { tag: 'wrong_sheet', label: 'Wrong Sheet' },
    { tag: 'wrong_definition', label: 'Wrong Definition' },
    { tag: 'incomplete', label: 'Incomplete' },
    { tag: 'too_verbose', label: 'Too Verbose' },
  ];

const AssistantMessageContent = memo(function AssistantMessageContent({
  turnKey,
  text,
  isTurnStreaming,
}: {
  turnKey: string;
  text: string;
  isTurnStreaming: boolean;
}) {
  const segments = useMemo(
    () => parseAssistantSegments(text, isTurnStreaming),
    [text, isTurnStreaming],
  );
  return (
    <VStack gap={3} width="100%">
      {segments.map((segment, segIdx) =>
        segment.type === 'dashboard' ? (
          <ChatDashboardCard
            key={`${turnKey}-dashboard-${segIdx}`}
            spec={segment.spec}
          />
        ) : segment.type === 'dashboard-loading' ? (
          <DashboardLoadingCard
            key={`${turnKey}-dashboard-loading-${segIdx}`}
          />
        ) : segment.type === 'chart' ? (
          <ChatChartCard
            key={`${turnKey}-chart-${segIdx}`}
            spec={segment.spec}
          />
        ) : segment.type === 'chart-loading' ? (
          <ChartLoadingCard key={`${turnKey}-chart-loading-${segIdx}`} />
        ) : (
          <Markdown key={`${turnKey}-md-${segIdx}`} headingLevelStart={2}>
            {segment.content}
          </Markdown>
        ),
      )}
    </VStack>
  );
});

function stripVisualFencesForCopy(markdown: string): string {
  return markdown
    .replace(/```(?:chart|dashboard)\b[\s\S]*?```/gi, '')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function extractMarkdownTableTsv(
  markdown: string,
  allowLargeTable: boolean,
): string | null {
  const cleaned = stripVisualFencesForCopy(markdown);
  const lines = cleaned.split(/\r?\n/);
  const tableRows: string[][] = [];
  for (let i = 0; i < lines.length; i += 1) {
    const raw = lines[i].trim();
    if (!raw.startsWith('|') || !raw.endsWith('|')) {
      if (tableRows.length >= 2) {
        break;
      }
      tableRows.length = 0;
      continue;
    }
    const cells = raw
      .slice(1, -1)
      .split('|')
      .map(c => c.replace(/\*\*/g, '').trim());
    if (cells.every(c => /^:?-{2,}:?$/.test(c))) {
      continue;
    }
    tableRows.push(cells);
  }
  if (tableRows.length < 2) {
    return null;
  }
  // Enforce RA 10173 20-row cap for non-admin table copy
  if (!allowLargeTable && tableRows.length - 1 > 20) {
    return null;
  }
  return tableRows.map(r => r.join('\t')).join('\n');
}

export interface ChatThreadViewProps {
  role: UserRole;
  isAuthenticated: boolean;
  isZeroStateLanding: boolean;
  clinicalMode: ClinicalMode;
  onChangeClinicalMode: (nextMode: ClinicalMode) => void;
  activeSuggestions: ModeSuggestion[];
  activeThread: ClinicalThread | null;
  isStreaming: boolean;
  connectedSheetCount: number;
  totalLiveRows: number;
  thinkingLabel: string | null;
  pendingRatingIds?: ReadonlySet<string>;
  composer: ReactNode;
  onSubmitPrompt: (prompt: string) => void;
  onEditPrompt?: (prompt: string, attachedTokens?: string[]) => void;
  onSelectCitation: (citation: ChatTurn['sheetCitation'] | null) => void;
  onRateTurn?: (payload: {
    messageId: string;
    rating: 'up' | 'down' | null;
    reasonTag?: FeedbackReasonTag;
  }) => void;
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
  isAuthenticated,
  isZeroStateLanding,
  clinicalMode,
  onChangeClinicalMode,
  activeSuggestions,
  activeThread,
  isStreaming,
  connectedSheetCount,
  totalLiveRows,
  thinkingLabel,
  pendingRatingIds,
  composer,
  onSubmitPrompt,
  onEditPrompt,
  onSelectCitation,
  onRateTurn,
  onAdminDoubleCheck,
  onAdminCorrectAnswer,
}: ChatThreadViewProps) {
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const handleCopyText = (key: string, textToCopy: string) => {
    if (!textToCopy || typeof navigator === 'undefined' || !navigator.clipboard) {
      return;
    }
    void navigator.clipboard.writeText(textToCopy).then(() => {
      setCopiedKey(key);
      window.setTimeout(() => {
        setCopiedKey(prev => (prev === key ? null : prev));
      }, 1800);
    });
  };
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
                <ChatMessage key={turn.clientKey ?? turn.id} sender={turn.sender}>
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
                      <AssistantMessageContent
                        turnKey={turn.clientKey ?? turn.id}
                        text={turn.text}
                        isTurnStreaming={
                          isStreaming && turnIdx === allTurns.length - 1
                        }
                      />
                    ) : (
                      <Text>{turn.text}</Text>
                    )}
                  </ChatMessageBubble>

                  {turn.sender === 'user' && !isStreaming && onEditPrompt ? (
                    <HStack gap={1} vAlign="center" hAlign="end">
                      <IconButton
                        label="Edit and resend prompt"
                        tooltip="Edit & resend"
                        variant="ghost"
                        size="sm"
                        icon={<Icon icon={PencilIcon} size="sm" />}
                        onClick={() =>
                          onEditPrompt(turn.text, turn.attachedTokens)
                        }
                      />
                    </HStack>
                  ) : null}

                  {(() => {
                    const isTurnStreaming =
                      isStreaming && turnIdx === allTurns.length - 1;
                    const hasReplyText =
                      turn.sender === 'assistant' &&
                      !isTurnStreaming &&
                      turn.text.trim().length > 0;
                    const canRateTurn =
                      hasReplyText &&
                      isAuthenticated &&
                      onRateTurn != null &&
                      !turn.id.startsWith('assistant-');
                    const showAdminTools =
                      hasReplyText &&
                      role === 'admin' &&
                      rawQuestion.trim().length > 0;
                    const copyableAnswer = hasReplyText
                      ? stripVisualFencesForCopy(turn.text)
                      : '';
                    const copyableTableTsv = hasReplyText
                      ? extractMarkdownTableTsv(turn.text, role === 'admin')
                      : null;

                    const isLatestAssistant =
                      hasReplyText && turnIdx === allTurns.length - 1;
                    const hasBadges =
                      hasReplyText &&
                      Boolean(
                        turn.numericGrounding ||
                          turn.privacyScope ||
                          turn.sourceGrounding ||
                          turn.fastPath ||
                          turn.cacheHit ||
                          turn.implicitFlagged,
                      );
                    const hasFollowUps =
                      isLatestAssistant &&
                      !isStreaming &&
                      Array.isArray(turn.followUps) &&
                      turn.followUps.length > 0;

                    if (
                      !hasReplyText &&
                      !canRateTurn &&
                      !showAdminTools &&
                      !hasBadges &&
                      !hasFollowUps
                    ) {
                      return null;
                    }

                    const isRatingBusy = Boolean(pendingRatingIds?.has(turn.id));
                    const copyTextKey = `copy-txt-${turn.id}`;
                    const copyTableKey = `copy-tbl-${turn.id}`;
                    return (
                      <VStack gap={1}>
                        <HStack gap={1} vAlign="center" wrap="wrap">
                          {copyableAnswer ? (
                            <IconButton
                              label={
                                copiedKey === copyTextKey
                                  ? 'Copied answer'
                                  : 'Copy answer'
                              }
                              tooltip={
                                copiedKey === copyTextKey
                                  ? 'Copied!'
                                  : 'Copy answer'
                              }
                              variant="ghost"
                              size="sm"
                              icon={
                                <Icon
                                  icon={
                                    copiedKey === copyTextKey
                                      ? CheckIcon
                                      : ClipboardDocumentIcon
                                  }
                                  size="sm"
                                />
                              }
                              onClick={() =>
                                handleCopyText(copyTextKey, copyableAnswer)
                              }
                            />
                          ) : null}

                          {copyableTableTsv ? (
                            <Button
                              label={
                                copiedKey === copyTableKey
                                  ? 'Table Copied'
                                  : 'Copy Table'
                              }
                              variant="ghost"
                              size="sm"
                              icon={
                                <Icon
                                  icon={
                                    copiedKey === copyTableKey
                                      ? CheckIcon
                                      : TableCellsIcon
                                  }
                                  size="sm"
                                />
                              }
                              onClick={() =>
                                handleCopyText(copyTableKey, copyableTableTsv)
                              }
                            />
                          ) : null}

                          {canRateTurn ? (
                            <>
                              <ToggleButton
                                label="Helpful answer"
                                isIconOnly
                                size="sm"
                                isPressed={turn.userFeedback === 'up'}
                                isDisabled={isRatingBusy}
                                icon={<Icon icon={HandThumbUpIcon} size="sm" />}
                                onPressedChange={nextPressed =>
                                  onRateTurn({
                                    messageId: turn.id,
                                    rating: nextPressed ? 'up' : null,
                                  })
                                }
                              />
                              <ToggleButton
                                label="Not helpful"
                                isIconOnly
                                size="sm"
                                isPressed={turn.userFeedback === 'down'}
                                isDisabled={isRatingBusy}
                                icon={<Icon icon={HandThumbDownIcon} size="sm" />}
                                onPressedChange={nextPressed =>
                                  onRateTurn({
                                    messageId: turn.id,
                                    rating: nextPressed ? 'down' : null,
                                  })
                                }
                              />
                            </>
                          ) : null}

                          {turn.sourceGrounding ? (
                            <Token
                              label={turn.sourceGrounding.label}
                              size="sm"
                              icon={<Icon icon={TableCellsIcon} size="sm" />}
                              color="teal"
                            />
                          ) : null}

                          {turn.numericGrounding ? (
                            <Token
                              label={
                                turn.numericGrounding.verified
                                  ? 'Verified from Live Sheet'
                                  : `Needs Double-Check (${turn.numericGrounding.ungrounded_claims.length})`
                              }
                              size="sm"
                              color={
                                turn.numericGrounding.verified ? 'teal' : 'orange'
                              }
                            />
                          ) : null}

                          {turn.privacyScope ? (
                            <Token
                              label={turn.privacyScope.label}
                              size="sm"
                              icon={<Icon icon={ShieldCheckIcon} size="sm" />}
                              color={
                                turn.privacyScope.mode === 'aggregate_only'
                                  ? 'blue'
                                  : turn.privacyScope.mode === 'names_only'
                                    ? 'orange'
                                    : turn.privacyScope.mode === 'mixed'
                                      ? 'purple'
                                      : 'gray'
                              }
                            />
                          ) : null}

                          {turn.fastPath || turn.cacheHit ? (
                            <Token
                              label={
                                turn.cacheHit
                                  ? 'Cached · 0 Tokens'
                                  : 'Instant · 0 Tokens'
                              }
                              size="sm"
                              color="green"
                            />
                          ) : null}

                          {turn.implicitFlagged ? (
                            <Token
                              label="Auto-rechecked"
                              size="sm"
                              color="orange"
                            />
                          ) : null}

                          {turn.numericGrounding &&
                          !turn.numericGrounding.verified &&
                          !showAdminTools &&
                          rawQuestion.trim().length > 0 ? (
                            <Button
                              label="Re-verify numbers"
                              variant="ghost"
                              size="sm"
                              icon={<Icon icon={ShieldCheckIcon} size="sm" />}
                              onClick={() =>
                                onSubmitPrompt(
                                  `Please double-check the exact figures for: ${rawQuestion}`,
                                )
                              }
                            />
                          ) : null}

                          {showAdminTools && onAdminDoubleCheck ? (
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
                          {showAdminTools && onAdminCorrectAnswer ? (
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

                        {canRateTurn && turn.userFeedback === 'down' ? (
                          <HStack gap={1.5} vAlign="center" wrap="wrap">
                            <Text type="supporting" color="secondary">
                              What went wrong?
                            </Text>
                            <ToggleButtonGroup
                              label="Select issue with this answer"
                              type="single"
                              size="sm"
                              isDisabled={isRatingBusy}
                              value={turn.userReasonTag || ''}
                              onChange={next => {
                                const cleanTag =
                                  typeof next === 'string' && next
                                    ? (next as FeedbackReasonTag)
                                    : ('' as FeedbackReasonTag);
                                onRateTurn({
                                  messageId: turn.id,
                                  rating: 'down',
                                  reasonTag: cleanTag,
                                });
                              }}>
                              {DISLIKE_REASON_OPTIONS.map(opt => (
                                <ToggleButton
                                  key={opt.tag}
                                  value={opt.tag}
                                  label={opt.label}
                                />
                              ))}
                            </ToggleButtonGroup>
                          </HStack>
                        ) : null}
                        {hasFollowUps && turn.followUps ? (
                          <HStack gap={1.5} vAlign="center" wrap="wrap">
                            {turn.followUps.map(chip => (
                              <Button
                                key={`fu-${turn.id}-${chip}`}
                                label={chip}
                                variant="ghost"
                                size="sm"
                                icon={<Icon icon={SparklesIcon} size="sm" />}
                                onClick={() => onSubmitPrompt(chip)}
                              />
                            ))}
                          </HStack>
                        ) : null}
                      </VStack>
                    );
                  })()}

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
