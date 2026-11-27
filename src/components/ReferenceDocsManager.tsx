import {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import {VStack, HStack, StackItem} from '@astryxdesign/core/Layout';
import {Heading, Text} from '@astryxdesign/core/Text';
import {Card} from '@astryxdesign/core/Card';
import {Banner} from '@astryxdesign/core/Banner';
import {Token} from '@astryxdesign/core/Token';
import {Table, proportional, type TableColumn} from '@astryxdesign/core/Table';
import {TextInput} from '@astryxdesign/core/TextInput';
import {Selector} from '@astryxdesign/core/Selector';
import {Switch} from '@astryxdesign/core/Switch';
import {Button} from '@astryxdesign/core/Button';
import {IconButton} from '@astryxdesign/core/IconButton';
import {Icon} from '@astryxdesign/core/Icon';
import {useAnnounce} from '@astryxdesign/core/hooks';
import {
  ArrowPathIcon,
  ArrowUpTrayIcon,
  DocumentTextIcon,
  TrashIcon,
} from '@heroicons/react/24/outline';
import type {UploadedReferenceDocItem, UserRole} from '../data/clinicalData';
import {ConfirmDialog} from './ConfirmDialog';

export interface ReferenceDocsManagerProps {
  refreshToken: number;
}

const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;

export function ReferenceDocsManager({
  refreshToken,
}: ReferenceDocsManagerProps) {
  const announce = useAnnounce();
  const [docs, setDocs] = useState<UploadedReferenceDocItem[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [titleInput, setTitleInput] = useState<string>('');
  const [accessScope, setAccessScope] = useState<UserRole>('user');
  const [busyIds, setBusyIds] = useState<ReadonlySet<string>>(
    () => new Set<string>(),
  );
  const [pendingDelete, setPendingDelete] =
    useState<UploadedReferenceDocItem | null>(null);
  const [statusBanner, setStatusBanner] = useState<
    {type: 'success' | 'warning' | 'error'; message: string} | undefined
  >(undefined);

  const abortRef = useRef<AbortController | null>(null);
  const busyIdsRef = useRef<Set<string>>(new Set());

  const markBusy = useCallback((id: string, busy: boolean) => {
    if (busy) {
      busyIdsRef.current.add(id);
    } else {
      busyIdsRef.current.delete(id);
    }
    setBusyIds(new Set(busyIdsRef.current));
  }, []);

  const fetchDocs = useCallback(
    async (signal?: AbortSignal) => {
      setIsLoading(true);
      try {
        const res = await fetch('/api/admin/docs', {
          credentials: 'include',
          signal,
        });
        if (signal?.aborted) {
          return;
        }
        if (!res.ok) {
          const err = (await res.json().catch(() => ({}))) as {detail?: string};
          const msg =
            err.detail ?? `Failed to load reference documents (HTTP ${res.status}).`;
          setStatusBanner({type: 'error', message: msg});
          announce(msg);
          return;
        }
        const data = (await res.json()) as {docs?: UploadedReferenceDocItem[]};
        if (!signal?.aborted && Array.isArray(data.docs)) {
          setDocs(data.docs);
        }
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          const msg = 'Unable to reach server to load reference documents.';
          setStatusBanner({type: 'error', message: msg});
          announce(msg);
        }
      } finally {
        if (!signal?.aborted) {
          setIsLoading(false);
        }
      }
    },
    [announce],
  );

  const reloadDocs = useCallback(() => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    void fetchDocs(controller.signal);
  }, [fetchDocs]);

  useEffect(() => {
    const controller = new AbortController();
    abortRef.current = controller;
    void fetchDocs(controller.signal);
    return () => controller.abort();
  }, [fetchDocs, refreshToken]);

  const handleUploadFile = async (file: File) => {
    if (isUploading) {
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      const msg = 'File exceeds the 5 MB upload limit.';
      setStatusBanner({type: 'error', message: msg});
      announce(msg);
      return;
    }
    setIsUploading(true);
    setStatusBanner(undefined);
    try {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('title', titleInput.trim());
      formData.append('access_scope', accessScope);

      const res = await fetch('/api/admin/docs', {
        method: 'POST',
        credentials: 'include',
        body: formData,
      });
      const data = (await res.json().catch(() => ({}))) as Partial<
        UploadedReferenceDocItem
      > & {detail?: string};
      if (!res.ok || !data.id) {
        const msg =
          typeof data.detail === 'string'
            ? data.detail
            : `Upload failed (HTTP ${res.status}).`;
        setStatusBanner({type: 'error', message: msg});
        announce(msg);
        return;
      }
      setTitleInput('');
      const msg = `Uploaded and indexed "${data.title ?? file.name}" (${data.chunk_count ?? 1} searchable chunk(s)).`;
      setStatusBanner({type: 'success', message: msg});
      announce(msg);
      reloadDocs();
    } catch {
      const msg = 'Network error while uploading reference document.';
      setStatusBanner({type: 'error', message: msg});
      announce(msg);
    } finally {
      setIsUploading(false);
    }
  };

  const handlePickAndUpload = () => {
    if (isUploading) {
      return;
    }
    const picker = document.createElement('input');
    picker.type = 'file';
    picker.accept = '.pdf,.docx,.txt,.md';
    picker.onchange = () => {
      const selected = picker.files?.[0];
      if (selected) {
        void handleUploadFile(selected);
      }
    };
    picker.click();
  };

  const handleToggleActive = useCallback(
    async (doc: UploadedReferenceDocItem, nextActive: boolean) => {
      if (busyIdsRef.current.has(doc.id)) {
        return;
      }
      markBusy(doc.id, true);
      try {
        const res = await fetch(`/api/admin/docs/${encodeURIComponent(doc.id)}`, {
          method: 'PATCH',
          credentials: 'include',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({is_active: nextActive}),
        });
        if (!res.ok) {
          const err = (await res.json().catch(() => ({}))) as {detail?: string};
          setStatusBanner({
            type: 'error',
            message: err.detail ?? 'Could not update document status.',
          });
          return;
        }
        announce(`${doc.title} ${nextActive ? 'enabled' : 'paused'}`);
        reloadDocs();
      } finally {
        markBusy(doc.id, false);
      }
    },
    [announce, markBusy, reloadDocs],
  );

  const handleDeleteDoc = useCallback(
    async (target: UploadedReferenceDocItem) => {
      if (busyIdsRef.current.has(target.id)) {
        return;
      }
      markBusy(target.id, true);
      try {
        const res = await fetch(
          `/api/admin/docs/${encodeURIComponent(target.id)}`,
          {
            method: 'DELETE',
            credentials: 'include',
          },
        );
        if (!res.ok) {
          const err = (await res.json().catch(() => ({}))) as {detail?: string};
          setStatusBanner({
            type: 'error',
            message: err.detail ?? 'Could not delete reference document.',
          });
          return;
        }
        const msg = `Removed "${target.title}" from live reference memory.`;
        setStatusBanner({type: 'success', message: msg});
        announce(msg);
        setPendingDelete(null);
        reloadDocs();
      } finally {
        markBusy(target.id, false);
      }
    },
    [announce, markBusy, reloadDocs],
  );

  const columns: TableColumn<UploadedReferenceDocItem>[] = useMemo(
    () => [
      {
        key: 'title',
        header: 'Reference Document',
        width: proportional(2.1),
        renderCell: row => (
          <VStack gap={0.5}>
            <HStack gap={1.5} vAlign="center" wrap="wrap">
              <Text type="label" weight="semibold">
                {row.title}
              </Text>
              <Token
                size="sm"
                color="gray"
                label={`${row.chunk_count} chunk(s)`}
              />
            </HStack>
            <Text type="supporting" color="secondary" maxLines={1}>
              {row.filename}
            </Text>
            {row.preview ? (
              <Text type="supporting" color="secondary" maxLines={2}>
                {row.preview}
              </Text>
            ) : null}
          </VStack>
        ),
      },
      {
        key: 'scope',
        header: 'RBAC Visibility',
        width: proportional(0.9),
        renderCell: row => (
          <VStack gap={0.5}>
            <Token
              size="sm"
              color={
                row.access_scope === 'admin'
                  ? 'red'
                  : row.access_scope === 'staff'
                    ? 'orange'
                    : 'teal'
              }
              label={
                row.access_scope === 'admin'
                  ? 'Admin Only'
                  : row.access_scope === 'staff'
                    ? 'Staff & Admin'
                    : 'All Roles'
              }
            />
            {row.created_at ? (
              <Text type="supporting" color="secondary">
                {row.created_at.slice(0, 10)}
              </Text>
            ) : null}
          </VStack>
        ),
      },
      {
        key: 'active',
        header: 'Active',
        width: proportional(0.5),
        renderCell: row => (
          <Switch
            label={`Toggle ${row.title} active`}
            isLabelHidden
            size="sm"
            value={row.is_active}
            isDisabled={busyIds.has(row.id)}
            onChange={checked => {
              void handleToggleActive(row, checked);
            }}
          />
        ),
      },
      {
        key: 'actions',
        header: 'Actions',
        width: proportional(0.45),
        renderCell: row => (
          <IconButton
            label={`Delete ${row.title}`}
            tooltip="Delete document"
            variant="ghost"
            size="sm"
            icon={<Icon icon={TrashIcon} size="sm" />}
            isDisabled={busyIds.has(row.id)}
            onClick={() => setPendingDelete(row)}
          />
        ),
      },
    ],
    [busyIds, handleToggleActive],
  );

  const isDeletingTarget =
    pendingDelete != null && busyIds.has(pendingDelete.id);

  return (
    <VStack gap={4} width="100%">
      <HStack gap={3} hAlign="between" vAlign="center" wrap="wrap" width="100%">
        <VStack gap={0.5}>
          <Heading level={2}>Live DOH-TRCLU Reference Documents</Heading>
          <Text type="supporting" color="secondary">
            Upload new DOH Department Memoranda, updated pricelists, or policies (PDF, DOCX, TXT, MD). HAMAKA indexes them immediately with strict RBAC visibility — no code deploy needed.
          </Text>
        </VStack>
        <Button
          label="Refresh"
          variant="ghost"
          size="sm"
          icon={<Icon icon={ArrowPathIcon} size="sm" />}
          isLoading={isLoading}
          onClick={reloadDocs}
        />
      </HStack>

      {statusBanner ? (
        <Banner
          status={statusBanner.type}
          title={statusBanner.message}
          isDismissable
          collapsible={false}
          onDismiss={() => setStatusBanner(undefined)}
        />
      ) : null}

      <Card variant="muted" padding={4}>
        <VStack gap={3} width="100%">
          <HStack gap={2} vAlign="center">
            <Icon icon={DocumentTextIcon} size="sm" color="accent" />
            <Heading level={3}>Upload Reference Document (Max 5 MB)</Heading>
          </HStack>
          <HStack gap={3} vAlign="end" wrap="wrap" width="100%">
            <StackItem size="fill">
              <TextInput
                label="Document Title (Optional)"
                value={titleInput}
                onChange={setTitleInput}
                placeholder="e.g., DOH Department Memo 2026-0142 — Updated OPD Guidelines"
                width="100%"
              />
            </StackItem>
            <Selector
              label="Who Can Search This Document?"
              value={accessScope}
              options={[
                {value: 'user', label: 'All Roles (Public / Policy)'},
                {value: 'staff', label: 'Staff & Admin Only'},
                {value: 'admin', label: 'Admin Only (Internal)'},
              ]}
              onChange={next => {
                if (next === 'user' || next === 'staff' || next === 'admin') {
                  setAccessScope(next);
                }
              }}
              width={230}
            />
            <Button
              label="Choose File & Upload"
              variant="primary"
              size="md"
              icon={<Icon icon={ArrowUpTrayIcon} size="sm" />}
              isLoading={isUploading}
              onClick={handlePickAndUpload}
            />
          </HStack>
        </VStack>
      </Card>

      {docs.length === 0 ? (
        <Card variant="muted" padding={5}>
          <VStack gap={1.5} hAlign="center" width="100%">
            <Text type="body" color="secondary">
              No custom reference documents uploaded yet.
            </Text>
            <Text type="supporting" color="secondary">
              Upload any PDF, Word (.docx), or text memo above to immediately expand HAMAKA&apos;s knowledge base.
            </Text>
          </VStack>
        </Card>
      ) : (
        <Table data={docs} columns={columns} idKey="id" />
      )}

      <ConfirmDialog
        isOpen={pendingDelete != null}
        onOpenChange={open => {
          if (!open && !isDeletingTarget) {
            setPendingDelete(null);
          }
        }}
        title="Delete reference document?"
        subtitle={pendingDelete?.title}
        description="HAMAKA will immediately stop citing this uploaded document in future chats."
        confirmLabel="Delete Document"
        isDestructive
        isLoading={isDeletingTarget}
        onConfirm={async () => {
          if (pendingDelete) {
            await handleDeleteDoc(pendingDelete);
          }
        }}
      />
    </VStack>
  );
}
