import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {
  Layout,
  LayoutContent,
  VStack,
  HStack,
} from '@astryxdesign/core/Layout';
import {Text} from '@astryxdesign/core/Text';
import {Card} from '@astryxdesign/core/Card';
import {Token} from '@astryxdesign/core/Token';
import {Divider} from '@astryxdesign/core/Divider';
import {Button} from '@astryxdesign/core/Button';
import {Icon} from '@astryxdesign/core/Icon';
import {
  AcademicCapIcon,
  ArrowUturnLeftIcon,
  CheckIcon,
  XMarkIcon,
} from '@heroicons/react/24/outline';
import type {FeedbackQueueItem} from '../data/clinicalData';

export interface FeedbackReviewDialogProps {
  item: FeedbackQueueItem | null;
  reasonLabel: string;
  isBusy: boolean;
  onClose: () => void;
  onTeachFix: (item: FeedbackQueueItem) => void;
  onUpdateStatus: (
    item: FeedbackQueueItem,
    nextStatus: 'open' | 'resolved' | 'dismissed',
  ) => void;
}

export function FeedbackReviewDialog({
  item,
  reasonLabel,
  isBusy,
  onClose,
  onTeachFix,
  onUpdateStatus,
}: FeedbackReviewDialogProps) {
  return (
    <Dialog
      isOpen={item != null}
      onOpenChange={open => {
        if (!open && !isBusy) {
          onClose();
        }
      }}
      width={680}
      purpose="form">
      {item != null ? (
        <Layout
          header={
            <DialogHeader
              title="Review User Feedback"
              subtitle={`${item.workbook_scope ? `@${item.workbook_scope}` : 'Global Chat'} · Role: ${item.user_role.toUpperCase()}${item.updated_at ? ` · ${item.updated_at.slice(0, 10)}` : ''}`}
              onOpenChange={open => {
                if (!open && !isBusy) {
                  onClose();
                }
              }}
            />
          }
          content={
            <LayoutContent padding={5}>
              <VStack gap={4} width="100%">
                <HStack gap={1.5} vAlign="center" wrap="wrap">
                  <Token
                    size="sm"
                    color={
                      item.rating === 'up'
                        ? 'green'
                        : item.signal_source === 'implicit_trigger'
                          ? 'orange'
                          : 'red'
                    }
                    label={
                      item.rating === 'up'
                        ? 'Helpful Rating'
                        : item.signal_source === 'implicit_trigger'
                          ? `Auto-Detected Complaint (${item.trigger_confidence}%)`
                          : 'User Disliked'
                    }
                  />
                  {reasonLabel ? (
                    <Token size="sm" color="gray" label={reasonLabel} />
                  ) : null}
                  <Token
                    size="sm"
                    color={
                      item.review_status === 'resolved'
                        ? 'teal'
                        : item.review_status === 'dismissed'
                          ? 'gray'
                          : 'orange'
                    }
                    label={
                      item.review_status === 'resolved'
                        ? 'Resolved'
                        : item.review_status === 'dismissed'
                          ? 'Dismissed (False Alarm)'
                          : 'Open for Review'
                    }
                  />
                </HStack>

                <Card variant="muted" padding={3}>
                  <VStack gap={1} width="100%">
                    <Text type="label" weight="semibold">
                      User Question
                    </Text>
                    <Text type="body">
                      {item.question_text || 'General conversation turn'}
                    </Text>
                  </VStack>
                </Card>

                <Card variant="muted" padding={3}>
                  <VStack gap={1} width="100%">
                    <Text type="label" weight="semibold">
                      HAMAKA Reply
                    </Text>
                    <Text type="supporting" color="secondary">
                      {item.answer_text || 'No saved reply text.'}
                    </Text>
                  </VStack>
                </Card>

                {item.comment ? (
                  <Card variant="muted" padding={3}>
                    <VStack gap={1} width="100%">
                      <Text type="label" weight="semibold">
                        {item.signal_source === 'implicit_trigger'
                          ? 'User Follow-Up Message (Auto-Flagged)'
                          : 'User Comment'}
                      </Text>
                      <Text type="body">{item.comment}</Text>
                    </VStack>
                  </Card>
                ) : null}

                <Divider />

                <HStack
                  gap={2}
                  hAlign="between"
                  vAlign="center"
                  wrap="wrap"
                  width="100%">
                  <HStack gap={2} vAlign="center" wrap="wrap">
                    {item.review_status !== 'open' ? (
                      <Button
                        label="Reopen / Undo"
                        variant="ghost"
                        size="sm"
                        icon={<Icon icon={ArrowUturnLeftIcon} size="sm" />}
                        isDisabled={isBusy}
                        onClick={() => onUpdateStatus(item, 'open')}
                      />
                    ) : null}
                    {item.rating === 'down' &&
                    item.review_status !== 'dismissed' ? (
                      <Button
                        label="False Alarm"
                        variant="ghost"
                        size="sm"
                        icon={<Icon icon={XMarkIcon} size="sm" />}
                        isDisabled={isBusy}
                        onClick={() => onUpdateStatus(item, 'dismissed')}
                      />
                    ) : null}
                    {item.review_status !== 'resolved' ? (
                      <Button
                        label="Confirm Issue"
                        variant="secondary"
                        size="sm"
                        icon={<Icon icon={CheckIcon} size="sm" />}
                        isDisabled={isBusy}
                        onClick={() => onUpdateStatus(item, 'resolved')}
                      />
                    ) : null}
                  </HStack>

                  <HStack gap={2} vAlign="center">
                    <Button
                      label="Close"
                      variant="ghost"
                      size="sm"
                      isDisabled={isBusy}
                      onClick={onClose}
                    />
                    <Button
                      label="Teach Fix (Create Rule)"
                      variant="primary"
                      size="sm"
                      icon={<Icon icon={AcademicCapIcon} size="sm" />}
                      isDisabled={isBusy}
                      onClick={() => {
                        onClose();
                        onTeachFix(item);
                      }}
                    />
                  </HStack>
                </HStack>
              </VStack>
            </LayoutContent>
          }
        />
      ) : null}
    </Dialog>
  );
}
