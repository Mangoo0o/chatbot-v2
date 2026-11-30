import {useCallback, useEffect, useState} from 'react';
import {
  LayoutContent,
  VStack,
  HStack,
  StackItem,
} from '@astryxdesign/core/Layout';
import {Center} from '@astryxdesign/core/Center';
import {Heading, Text} from '@astryxdesign/core/Text';
import {Card} from '@astryxdesign/core/Card';
import {Banner} from '@astryxdesign/core/Banner';
import {Table, proportional, type TableColumn} from '@astryxdesign/core/Table';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {
  ToggleButton,
  ToggleButtonGroup,
} from '@astryxdesign/core/ToggleButton';
import {Button} from '@astryxdesign/core/Button';
import {IconButton} from '@astryxdesign/core/IconButton';
import {Icon} from '@astryxdesign/core/Icon';
import {Timestamp} from '@astryxdesign/core/Timestamp';
import {
  ArrowPathIcon,
  CheckIcon,
  ShieldCheckIcon,
  TrashIcon,
} from '@heroicons/react/24/outline';
import type {UserRole} from '../data/clinicalData';
import {ConfirmDialog} from './ConfirmDialog';
import {UserPermissionsDialog} from './UserPermissionsDialog';

export interface ManagedUserAccount extends Record<string, unknown> {
  id: string;
  email: string;
  full_name?: string;
  department?: string;
  role: UserRole;
  user_level: number;
  approval_status: 'pending' | 'approved';
  approved_by?: string;
  approved_at?: string | null;
  permissions_version?: number;
  permitted_sheet_count: number;
  permitted_names_count: number;
  permitted_other_info_count: number;
  total_sheet_count: number;
  created_at: string;
}

export interface UserManagementViewProps {
  currentUserId: string | null;
  onPendingCountChange?: (count: number) => void;
}

export function UserManagementView({
  currentUserId,
  onPendingCountChange,
}: UserManagementViewProps) {
  const [users, setUsers] = useState<ManagedUserAccount[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [busyUserId, setBusyUserId] = useState<string | null>(null);
  const [confirmAction, setConfirmAction] = useState<
    | {kind: 'delete'; user: ManagedUserAccount}
    | {kind: 'promote_admin'; user: ManagedUserAccount}
    | null
  >(null);
  const [permissionsTargetUser, setPermissionsTargetUser] =
    useState<ManagedUserAccount | null>(null);
  const [filterMode, setFilterMode] = useState<'all' | 'pending' | 'approved'>(
    'all',
  );
  const [statusBanner, setStatusBanner] = useState<
    {type: 'success' | 'warning' | 'error'; message: string} | undefined
  >(undefined);

  const syncPendingCount = useCallback(
    (list: ManagedUserAccount[]) => {
      if (onPendingCountChange) {
        const count = list.filter(u => u.approval_status === 'pending').length;
        onPendingCountChange(count);
      }
    },
    [onPendingCountChange],
  );

  const fetchUsers = useCallback(async () => {
    setIsLoading(true);
    try {
      const res = await fetch('/api/admin/users', {
        credentials: 'include',
      });
      if (!res.ok) {
        const err = (await res.json().catch(() => ({}))) as {detail?: string};
        setStatusBanner({
          type: 'error',
          message: err.detail ?? `Failed to load users (HTTP ${res.status}).`,
        });
        return;
      }
      const data = (await res.json()) as {users?: ManagedUserAccount[]};
      if (Array.isArray(data.users)) {
        setUsers(data.users);
        syncPendingCount(data.users);
      }
    } catch {
      setStatusBanner({
        type: 'error',
        message: 'Unable to reach the server to load user accounts.',
      });
    } finally {
      setIsLoading(false);
    }
  }, [syncPendingCount]);

  useEffect(() => {
    void fetchUsers();
  }, [fetchUsers]);

  const handleUpdateUser = async (
    targetUser: ManagedUserAccount,
    nextRole: UserRole,
    nextApproval: 'approved' | 'pending',
  ) => {
    setBusyUserId(targetUser.id);
    setStatusBanner(undefined);
    try {
      const res = await fetch(
        `/api/admin/users/${encodeURIComponent(targetUser.id)}/role`,
        {
          method: 'PATCH',
          credentials: 'include',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            role: nextRole,
            approval_status: nextApproval,
          }),
        },
      );
      const payload = (await res.json().catch(() => ({}))) as Partial<
        ManagedUserAccount & {detail: string}
      >;
      if (!res.ok || typeof payload.id !== 'string') {
        setStatusBanner({
          type: 'error',
          message:
            (typeof payload.detail === 'string' && payload.detail) ||
            `Could not update ${targetUser.email}.`,
        });
        return;
      }
      const updatedUser = payload as ManagedUserAccount;
      setUsers(prev => {
        const nextList = prev.map(u =>
          u.id === updatedUser.id ? updatedUser : u,
        );
        syncPendingCount(nextList);
        return nextList;
      });
      const levelLabel =
        updatedUser.role === 'admin'
          ? 'Level 3 (Admin)'
          : updatedUser.role === 'staff'
            ? 'Level 2 (Staff)'
            : 'Level 1 (User)';
      setStatusBanner({
        type: 'success',
        message: `Updated ${updatedUser.email} — ${
          updatedUser.approval_status === 'approved' ? 'Accepted' : 'Pending'
        } · ${levelLabel}.`,
      });
    } catch {
      setStatusBanner({
        type: 'error',
        message: `Network error while updating ${targetUser.email}.`,
      });
    } finally {
      setBusyUserId(null);
    }
  };

  const handleDeleteUser = async (targetUser: ManagedUserAccount) => {
    setBusyUserId(targetUser.id);
    setStatusBanner(undefined);
    try {
      const res = await fetch(
        `/api/admin/users/${encodeURIComponent(targetUser.id)}`,
        {
          method: 'DELETE',
          credentials: 'include',
        },
      );
      if (!res.ok) {
        const err = (await res.json().catch(() => ({}))) as {detail?: string};
        setStatusBanner({
          type: 'error',
          message: err.detail ?? `Could not remove ${targetUser.email}.`,
        });
        return;
      }
      setUsers(prev => {
        const nextList = prev.filter(u => u.id !== targetUser.id);
        syncPendingCount(nextList);
        return nextList;
      });
      setStatusBanner({
        type: 'success',
        message: `Removed account ${targetUser.email}.`,
      });
    } catch {
      setStatusBanner({
        type: 'error',
        message: `Network error while removing ${targetUser.email}.`,
      });
    } finally {
      setBusyUserId(null);
    }
  };

  const pendingCount = users.filter(
    u => u.approval_status === 'pending',
  ).length;
  const approvedCount = users.length - pendingCount;
  const filteredUsers = users.filter(u => {
    if (filterMode === 'pending') {
      return u.approval_status === 'pending';
    }
    if (filterMode === 'approved') {
      return u.approval_status === 'approved';
    }
    return true;
  });

  const columns: TableColumn<ManagedUserAccount>[] = [
    {
      key: 'email',
      header: 'User Account',
      width: proportional(1.4),
      renderCell: row => (
        <VStack gap={0.5}>
          <Text type="label" weight="semibold">
            {row.full_name ? String(row.full_name) : String(row.email)}
          </Text>
          {row.full_name ? (
            <Text type="supporting" color="secondary">
              {String(row.email)}
            </Text>
          ) : null}
          <HStack gap={1} vAlign="center" wrap="wrap">
            {row.department ? (
              <Text type="supporting" color="secondary">
                {`${String(row.department)} ·`}
              </Text>
            ) : null}
            <Timestamp value={String(row.created_at)} format="date" />
            {row.id === currentUserId ? (
              <Text type="supporting" color="accent">
                · Current Admin
              </Text>
            ) : null}
          </HStack>
        </VStack>
      ),
    },
    {
      key: 'approval_status',
      header: 'Status',
      width: proportional(0.85),
      renderCell: row => {
        const isPending = row.approval_status === 'pending';
        return (
          <VStack gap={0.5}>
            <HStack gap={1.5} vAlign="center">
              <StatusDot
                variant={isPending ? 'warning' : 'success'}
                label={isPending ? 'Pending Approval' : 'Approved'}
              />
              <Text type="supporting">
                {isPending ? 'Pending' : 'Approved'}
              </Text>
            </HStack>
            {!isPending && row.approved_by ? (
              <Text type="supporting" color="secondary">
                {`by ${String(row.approved_by)}`}
              </Text>
            ) : null}
          </VStack>
        );
      },
    },
    {
      key: 'permitted_sheet_count',
      header: 'Sheet Access',
      width: proportional(1.2),
      renderCell: row => {
        const isPending = row.approval_status === 'pending';
        const isApprovedAdmin = !isPending && row.role === 'admin';
        if (isApprovedAdmin) {
          return (
            <VStack gap={0.5}>
              <Text type="label" weight="semibold">
                All Sheets (Full)
              </Text>
              <Text type="supporting" color="secondary">
                Names + Other Info
              </Text>
            </VStack>
          );
        }
        if (isPending) {
          return (
            <VStack gap={0.5}>
              <Text type="supporting" color="secondary">
                0 Sheets
              </Text>
              <Text type="supporting" color="secondary">
                Knowledge-Only until approved
              </Text>
            </VStack>
          );
        }
        const permSheets = Number(row.permitted_sheet_count || 0);
        const totalSheets = Number(row.total_sheet_count || 0);
        const namesCnt = Number(row.permitted_names_count || 0);
        const otherCnt = Number(row.permitted_other_info_count || 0);
        return (
          <VStack gap={0.5}>
            <Text type="label" weight="semibold">
              {permSheets > 0
                ? `${permSheets}/${totalSheets} sheet(s)`
                : '0 sheets (Knowledge-Only)'}
            </Text>
            {permSheets > 0 ? (
              <Text type="supporting" color="secondary">
                {`${namesCnt} Names · ${otherCnt} Other Info`}
              </Text>
            ) : null}
          </VStack>
        );
      },
    },
    {
      key: 'role',
      header: 'User Level',
      width: proportional(1.5),
      renderCell: row => {
        const isSelf = row.id === currentUserId;
        return (
          <ToggleButtonGroup
            label={`User level for ${String(row.email)}`}
            type="single"
            size="sm"
            isDisabled={busyUserId === row.id || isSelf}
            value={String(row.role)}
            onChange={nextVal => {
              if (
                (nextVal === 'user' ||
                  nextVal === 'staff' ||
                  nextVal === 'admin') &&
                nextVal !== row.role
              ) {
                if (nextVal === 'admin') {
                  setConfirmAction({kind: 'promote_admin', user: row});
                } else {
                  void handleUpdateUser(row, nextVal, row.approval_status);
                }
              }
            }}>
            <ToggleButton value="user" label="Lvl 1 · User">
              Lvl 1 · User
            </ToggleButton>
            <ToggleButton value="staff" label="Lvl 2 · Staff">
              Lvl 2 · Staff
            </ToggleButton>
            <ToggleButton value="admin" label="Lvl 3 · Admin">
              Lvl 3 · Admin
            </ToggleButton>
          </ToggleButtonGroup>
        );
      },
    },
    {
      key: 'id',
      header: 'Actions',
      width: proportional(1.15),
      renderCell: row => {
        const isPending = row.approval_status === 'pending';
        const isSelf = row.id === currentUserId;
        const isBusy = busyUserId === row.id;
        return (
          <HStack gap={1.5} vAlign="center" hAlign="end" width="100%">
            {isPending ? (
              <Button
                label="Review & Approve"
                variant="primary"
                size="sm"
                isDisabled={isBusy}
                icon={<Icon icon={CheckIcon} size="sm" />}
                onClick={() => {
                  setPermissionsTargetUser(row);
                }}
              />
            ) : (
              <Button
                label="Sheet Access"
                variant="secondary"
                size="sm"
                isDisabled={isBusy}
                icon={<Icon icon={ShieldCheckIcon} size="sm" />}
                onClick={() => {
                  setPermissionsTargetUser(row);
                }}
              />
            )}
            <IconButton
              label={`Remove ${String(row.email)}`}
              tooltip={isPending ? 'Reject & remove user' : 'Remove user'}
              variant="ghost"
              size="sm"
              isDisabled={isSelf || isBusy}
              icon={<Icon icon={TrashIcon} size="sm" />}
              onClick={() => {
                setConfirmAction({kind: 'delete', user: row});
              }}
            />
          </HStack>
        );
      },
    },
  ];

  return (
    <LayoutContent padding={6}>
      <Center width="100%">
        <Center width="100%" maxWidth={1120}>
          <VStack gap={4} width="100%">
            <HStack
              gap={3}
              vAlign="center"
              hAlign="between"
              wrap="wrap"
              width="100%">
              <StackItem size="fill">
                <VStack gap={0.5}>
                  <Heading level={2}>User Management & Sheet Access</Heading>
                  <Text type="supporting" color="secondary">
                    Approve new signups and configure per-sheet Client Names &
                    Other Info permissions per account
                  </Text>
                </VStack>
              </StackItem>

              <HStack gap={2} vAlign="center">
                <ToggleButtonGroup
                  label="Filter user accounts"
                  type="single"
                  size="sm"
                  value={filterMode}
                  onChange={nextVal => {
                    if (
                      nextVal === 'all' ||
                      nextVal === 'pending' ||
                      nextVal === 'approved'
                    ) {
                      setFilterMode(nextVal);
                    }
                  }}>
                  <ToggleButton value="all" label={`All (${users.length})`}>
                    {`All (${users.length})`}
                  </ToggleButton>
                  <ToggleButton
                    value="pending"
                    label={`Pending (${pendingCount})`}>
                    {`Pending (${pendingCount})`}
                  </ToggleButton>
                  <ToggleButton
                    value="approved"
                    label={`Approved (${approvedCount})`}>
                    {`Approved (${approvedCount})`}
                  </ToggleButton>
                </ToggleButtonGroup>

                <Button
                  label="Refresh"
                  variant="secondary"
                  size="sm"
                  isLoading={isLoading}
                  icon={<Icon icon={ArrowPathIcon} size="sm" />}
                  onClick={() => {
                    void fetchUsers();
                  }}
                />
              </HStack>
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

            {filteredUsers.length === 0 ? (
              <Card variant="muted" padding={4}>
                <Text type="supporting" color="secondary">
                  {filterMode === 'pending'
                    ? 'No user accounts are waiting for approval.'
                    : 'No registered user accounts found.'}
                </Text>
              </Card>
            ) : (
              <Table data={filteredUsers} columns={columns} />
            )}
          </VStack>
        </Center>
      </Center>

      <UserPermissionsDialog
        user={permissionsTargetUser}
        isSelf={
          permissionsTargetUser != null &&
          permissionsTargetUser.id === currentUserId
        }
        onClose={() => setPermissionsTargetUser(null)}
        onSaved={(updatedUser, summaryMessage) => {
          setUsers(prev => {
            const nextList = prev.map(u =>
              u.id === updatedUser.id ? updatedUser : u,
            );
            syncPendingCount(nextList);
            return nextList;
          });
          setStatusBanner({
            type: 'success',
            message: summaryMessage,
          });
        }}
      />

      <ConfirmDialog
        isOpen={confirmAction != null}
        onOpenChange={open => {
          if (!open) {
            setConfirmAction(null);
          }
        }}
        title={
          confirmAction?.kind === 'delete'
            ? confirmAction.user.approval_status === 'pending'
              ? 'Reject & remove user?'
              : 'Remove user account?'
            : 'Grant Admin privileges?'
        }
        subtitle={confirmAction?.user.email}
        description={
          confirmAction?.kind === 'delete'
            ? `Are you sure you want to permanently remove ${confirmAction.user.email}? This deletes their account and all saved consultation threads, and cannot be undone.`
            : confirmAction
              ? `Are you sure you want to promote ${confirmAction.user.email} to Level 3 · Admin? Admins can view all connected Google Sheets, manage sheet links, and approve or remove users.`
              : ''
        }
        confirmLabel={
          confirmAction?.kind === 'delete'
            ? 'Remove User'
            : 'Grant Admin Access'
        }
        isDestructive={confirmAction?.kind === 'delete'}
        isLoading={
          confirmAction != null && busyUserId === confirmAction.user.id
        }
        onConfirm={async () => {
          if (!confirmAction) return;
          const target = confirmAction;
          if (target.kind === 'delete') {
            await handleDeleteUser(target.user);
          } else {
            await handleUpdateUser(target.user, 'admin', 'approved');
          }
          setConfirmAction(null);
        }}
      />
    </LayoutContent>
  );
}
