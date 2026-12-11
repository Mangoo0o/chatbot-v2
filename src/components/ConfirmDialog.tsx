import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {
  Layout,
  LayoutContent,
  LayoutFooter,
  HStack,
  StackItem,
} from '@astryxdesign/core/Layout';
import {Text} from '@astryxdesign/core/Text';
import {Button} from '@astryxdesign/core/Button';

export interface ConfirmDialogProps {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  subtitle?: string;
  description: string;
  confirmLabel: string;
  cancelLabel?: string;
  isDestructive?: boolean;
  isLoading?: boolean;
  onConfirm: () => void | Promise<void>;
}

export function ConfirmDialog({
  isOpen,
  onOpenChange,
  title,
  subtitle,
  description,
  confirmLabel,
  cancelLabel = 'Cancel',
  isDestructive = false,
  isLoading = false,
  onConfirm,
}: ConfirmDialogProps) {
  return (
    <Dialog
      isOpen={isOpen}
      onOpenChange={open => {
        if (!isLoading) {
          onOpenChange(open);
        }
      }}
      width={440}
      maxHeight="85dvh"
      purpose="required">
      <Layout
        header={
          <DialogHeader
            title={title}
            subtitle={subtitle}
            onOpenChange={open => {
              if (!isLoading) {
                onOpenChange(open);
              }
            }}
          />
        }
        content={
          <LayoutContent label="Confirmation details">
            <Text type="body" color="secondary">
              {description}
            </Text>
          </LayoutContent>
        }
        footer={
          <LayoutFooter hasDivider>
            <HStack gap={2} hAlign="end" vAlign="center" width="100%">
              <StackItem size="static">
                <Button
                  label={cancelLabel}
                  variant="ghost"
                  size="md"
                  isDisabled={isLoading}
                  onClick={() => onOpenChange(false)}
                />
              </StackItem>
              <Button
                label={confirmLabel}
                variant={isDestructive ? 'destructive' : 'primary'}
                size="md"
                isLoading={isLoading}
                onClick={() => {
                  void onConfirm();
                }}
              />
            </HStack>
          </LayoutFooter>
        }
      />
    </Dialog>
  );
}
