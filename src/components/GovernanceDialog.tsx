import {useState} from 'react';
import {
  Layout,
  LayoutContent,
  VStack,
  HStack,
  StackItem,
} from '@astryxdesign/core/Layout';
import {Heading, Text} from '@astryxdesign/core/Text';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {Card} from '@astryxdesign/core/Card';
import {Banner} from '@astryxdesign/core/Banner';
import {TextInput} from '@astryxdesign/core/TextInput';
import {Table, proportional, type TableColumn} from '@astryxdesign/core/Table';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {Button} from '@astryxdesign/core/Button';
import {IconButton} from '@astryxdesign/core/IconButton';
import {Icon} from '@astryxdesign/core/Icon';
import {
  ArrowPathIcon,
  ArrowTopRightOnSquareIcon,
  LinkIcon,
  TrashIcon,
} from '@heroicons/react/24/outline';
import {
  extractSpreadsheetIdFromUrl,
  toSafeGoogleSheetUrl,
  type GoogleSheetWorkbookConfig,
  type UserRole,
} from '../data/clinicalData';

function formatCompactSpreadsheetId(rawId: string): string {
  if (rawId.length <= 18) {
    return rawId;
  }
  return `${rawId.slice(0, 9)}…${rawId.slice(-6)}`;
}

export interface GovernanceDialogProps {
  isOpen: boolean;
  onOpenChange: (isOpen: boolean) => void;
  role: UserRole;
  isAuthenticated: boolean;
  onOpenAuth: () => void;
  workbooks: GoogleSheetWorkbookConfig[];
  onConnectWorkbookUrl: (
    workbookTitle: string,
    sharedUrl: string,
    tabNamesRaw: string,
  ) => Promise<{ok: boolean; message: string}>;
  onRemoveWorkbook: (workbookId: string) => void;
  lastSyncText: string;
  isSyncingSheet: boolean;
  onSyncSheets: () => void;
}

export function GovernanceDialog({
  isOpen,
  onOpenChange,
  role,
  isAuthenticated,
  onOpenAuth,
  workbooks,
  onConnectWorkbookUrl,
  onRemoveWorkbook,
  lastSyncText,
  isSyncingSheet,
  onSyncSheets,
}: GovernanceDialogProps) {
  const canManageSheets = isAuthenticated && role === 'admin';
  const [urlDraft, setUrlDraft] = useState<string>('');
  const [tabsDraft, setTabsDraft] = useState<string>('');
  const [isConnecting, setIsConnecting] = useState<boolean>(false);
  const [pendingRemoveWorkbook, setPendingRemoveWorkbook] = useState<{
    id: string;
    title: string;
  } | null>(null);
  const [urlStatus, setUrlStatus] = useState<
    {type: 'error' | 'warning' | 'success'; message: string} | undefined
  >(undefined);

  const columns: TableColumn<GoogleSheetWorkbookConfig>[] = [
    {
      key: 'workbookTitle',
      header: 'Workbook',
      width: proportional(1.15),
      renderCell: row => (
        <VStack gap={0.5}>
          <Text type="label" weight="semibold">
            {String(row.workbookTitle)}
          </Text>
          <Text type="supporting" color="secondary">
            {`@${String(row.mentionKey)}`}
          </Text>
        </VStack>
      ),
    },
    {
      key: 'tabsSummary',
      header: 'Tabs & Live Schema',
      width: proportional(1.45),
      renderCell: row => (
        <VStack gap={0.5}>
          <Text type="supporting">{String(row.tabsSummary)}</Text>
          <Text type="supporting" color="secondary">
            {`${Number(row.rowCount).toLocaleString()} rows · ${
              Array.isArray(row.headers) ? row.headers.length : 0
            } columns`}
          </Text>
        </VStack>
      ),
    },
    {
      key: 'spreadsheetId',
      header: 'Sheet ID',
      width: proportional(1.05),
      renderCell: row => (
        <VStack gap={0.5}>
          <Text type="code">
            {formatCompactSpreadsheetId(String(row.spreadsheetId))}
          </Text>
          <Text type="supporting" color="secondary">
            {`Synced ${String(row.lastSyncedAt)}`}
          </Text>
        </VStack>
      ),
    },
    {
      key: 'connectionState',
      header: 'Status',
      width: proportional(1.15),
      renderCell: row => (
        <HStack gap={1.5} vAlign="center" hAlign="between" width="100%">
          <HStack gap={1.5} vAlign="center">
            <StatusDot
              variant={
                row.connectionState === 'Connected' ? 'success' : 'warning'
              }
              label={String(row.connectionState)}
            />
            <Text type="supporting">{String(row.connectionState)}</Text>
          </HStack>
          <HStack gap={0.5} vAlign="center">
            {(() => {
              const safeHref = toSafeGoogleSheetUrl(String(row.sharedUrl));
              return (
                <IconButton
                  label={`Open ${String(row.workbookTitle)} in Google Sheets`}
                  tooltip="Open Google Sheet"
                  variant="ghost"
                  size="sm"
                  href={safeHref ?? undefined}
                  target={safeHref ? '_blank' : undefined}
                  rel={safeHref ? 'noopener noreferrer' : undefined}
                  isDisabled={!safeHref}
                  icon={<Icon icon={ArrowTopRightOnSquareIcon} size="sm" />}
                />
              );
            })()}
            <IconButton
              label={`Remove ${String(row.workbookTitle)}`}
              tooltip="Remove sheet"
              variant="ghost"
              size="sm"
              isDisabled={!canManageSheets}
              icon={<Icon icon={TrashIcon} size="sm" />}
              onClick={() =>
                setPendingRemoveWorkbook({
                  id: String(row.id),
                  title: String(row.workbookTitle),
                })
              }
            />
          </HStack>
        </HStack>
      ),
    },
  ];

  const handleSaveSheetLink = async () => {
    const extractedId = extractSpreadsheetIdFromUrl(urlDraft);
    if (!extractedId) {
      setUrlStatus({
        type: 'error',
        message:
          'Paste a valid Google Sheet URL (https://docs.google.com/spreadsheets/d/<ID>/edit) or Spreadsheet ID.',
      });
      return;
    }

    setIsConnecting(true);
    setUrlStatus(undefined);
    try {
      const result = await onConnectWorkbookUrl(
        '',
        urlDraft.trim(),
        tabsDraft.trim(),
      );
      setUrlStatus({
        type: result.ok ? 'success' : 'warning',
        message: result.message,
      });
      if (result.ok) {
        setUrlDraft('');
        setTabsDraft('');
      }
    } finally {
      setIsConnecting(false);
    }
  };

  return (
    <Dialog
      isOpen={isOpen}
      onOpenChange={open => {
        if (!open) {
          setPendingRemoveWorkbook(null);
        }
        onOpenChange(open);
      }}
      width={760}
      maxHeight="85dvh"
      purpose="info">
      <Layout
        header={
          <DialogHeader
            title="Google Sheet Link Registry"
            subtitle="Connect live Google Sheets shared with 'Anyone with the link can view'"
            onOpenChange={onOpenChange}
            endContent={
              <HStack gap={2} vAlign="center">
                <Text type="supporting" color="secondary">
                  {isAuthenticated ? `Role: ${role.toUpperCase()}` : 'Signed Out'}
                </Text>
                <Button
                  label={isAuthenticated ? 'Switch Account' : 'Sign In'}
                  variant="secondary"
                  size="sm"
                  onClick={() => {
                    onOpenChange(false);
                    onOpenAuth();
                  }}
                />
              </HStack>
            }
          />
        }
        content={
          <LayoutContent>
            <VStack gap={4}>
              {!canManageSheets ? (
                <Banner
                  status="warning"
                  title={
                    isAuthenticated
                      ? 'Signed in as User — switch to an Admin account to add, sync, or delete Google Sheet links.'
                      : 'Sign in with your Admin account to save and sync Google Sheet links in the database.'
                  }
                  collapsible={false}
                />
              ) : null}

              <Card variant="muted" padding={4}>
                <VStack gap={3}>
                  <HStack gap={2} vAlign="end" width="100%">
                    <StackItem size="fill">
                      <TextInput
                        type="url"
                        label="Shared Google Sheet URL"
                        value={urlDraft}
                        onChange={nextVal => {
                          setUrlDraft(nextVal);
                          if (urlStatus) {
                            setUrlStatus(undefined);
                          }
                        }}
                        onEnter={() => {
                          void handleSaveSheetLink();
                        }}
                        placeholder="https://docs.google.com/spreadsheets/d/.../edit?usp=sharing"
                        startIcon={LinkIcon}
                        hasClear
                        width="100%"
                      />
                    </StackItem>

                    <Button
                      label="Connect Sheet"
                      variant="primary"
                      size="md"
                      isDisabled={!canManageSheets}
                      isLoading={isConnecting}
                      icon={<Icon icon={LinkIcon} size="sm" />}
                      onClick={() => {
                        void handleSaveSheetLink();
                      }}
                    />
                  </HStack>

                  <TextInput
                    type="text"
                    label="Worksheet Tabs"
                    isOptional
                    value={tabsDraft}
                    onChange={setTabsDraft}
                    placeholder="Blank for all tabs, or OPD_RFM, Res_RFM"
                    hasClear
                    width="100%"
                  />

                  {urlStatus ? (
                    <Banner
                      status={urlStatus.type}
                      title={urlStatus.message}
                      isDismissable
                      collapsible={false}
                      onDismiss={() => setUrlStatus(undefined)}
                    />
                  ) : null}
                </VStack>
              </Card>

              <VStack gap={2}>
                <HStack
                  gap={2}
                  vAlign="center"
                  hAlign="between"
                  wrap="wrap"
                  width="100%">
                  <HStack gap={2} vAlign="center">
                    <Heading level={3}>
                      Connected Sheets ({workbooks.length})
                    </Heading>
                    <Text type="supporting" color="secondary">
                      {lastSyncText}
                    </Text>
                  </HStack>

                  <Button
                    label="Sync All"
                    variant="secondary"
                    size="sm"
                    isDisabled={!canManageSheets || workbooks.length === 0}
                    isLoading={isSyncingSheet}
                    icon={<Icon icon={ArrowPathIcon} size="sm" />}
                    onClick={onSyncSheets}
                  />
                </HStack>

                {pendingRemoveWorkbook ? (
                  <Card variant="muted" padding={3}>
                    <HStack
                      gap={3}
                      vAlign="center"
                      hAlign="between"
                      wrap="wrap"
                      width="100%">
                      <StackItem size="fill">
                        <VStack gap={0.5}>
                          <Text type="label" weight="semibold">
                            {`Remove "${pendingRemoveWorkbook.title}"?`}
                          </Text>
                          <Text type="supporting" color="secondary">
                            This disconnects the Google Sheet link and clears
                            its cached rows from HAMAKA.
                          </Text>
                        </VStack>
                      </StackItem>
                      <HStack gap={2} vAlign="center">
                        <Button
                          label="Cancel"
                          variant="ghost"
                          size="sm"
                          onClick={() => setPendingRemoveWorkbook(null)}
                        />
                        <Button
                          label="Remove Sheet"
                          variant="destructive"
                          size="sm"
                          onClick={() => {
                            onRemoveWorkbook(pendingRemoveWorkbook.id);
                            setPendingRemoveWorkbook(null);
                          }}
                        />
                      </HStack>
                    </HStack>
                  </Card>
                ) : null}

                {workbooks.length === 0 ? (
                  <Card variant="muted" padding={4}>
                    <Text type="supporting" color="secondary">
                      No Google Sheets connected yet. Paste a shared Google
                      Sheet URL above and click Connect Sheet to index its live
                      rows and columns.
                    </Text>
                  </Card>
                ) : (
                  <Table data={workbooks} columns={columns} />
                )}
              </VStack>
            </VStack>
          </LayoutContent>
        }
      />
    </Dialog>
  );
}
