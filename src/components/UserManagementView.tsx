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
  CheckCircleIcon,
  CheckIcon,
  NoSymbolIcon,
  ShieldCheckIcon,
  ShieldExclamationIcon,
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
  approval_status: 'pending' | 'approved' | 'suspended';
  approved_by?: string;
  approved_at?: string | null;
  permissions_version?: number;
  permitted_sheet_count: number;
  permitted_names_count: number;
  permitted_other_info_count: number;
  total_sheet_count: number;
  created_at: string;
}

interface SecurityAuditEvent extends Record<string, unknown> {
  id: string;
  user_id?: string | null;
  user_email: string;
  event_type: string;
  severity: 'info' | 'warning' | 'high';
  target_resource: string;
  detail: string;
  actor_email: string;
  created_at: string;
}

interface SecurityAuditSummary {
  total: number;
  high_count: number;
  warning_count: number;
  denied_count: number;
}

const AUDIT_EVENT_LABELS: Record<string, string> = {
  access_denied_sheet: 'Unpermitted Sheet Blocked',
  prompt_injection_blocked: 'Prompt Injection Blocked',
  bulk_export_blocked: 'Bulk Export Blocked',
  restricted_name_probe: 'Restricted Name Probe',
  output_redaction_triggered: 'Output Firewall Redacted',
  account_suspended: 'Account Suspended',
  account_reactivated: 'Account Reactivated',
  account_approved: 'Account Approved',
  account_deleted: 'Account Deleted',
  permission_changed: 'Permissions Updated',
  suspended_login_blocked: 'Suspended Login Blocked',
};

function formatAuditEventLabel(eventType: string): string {
  return (
    AUDIT_EVENT_LABELS[eventType] ??
    eventType
      .replace(/_/g, ' ')
      .replace(/\b\w/g, ch => ch.toUpperCase())
  );
}

export interface UserManagementViewProps {
  currentUserId: string | null;
  onPendingCountChange?: (count: number) => void;
}

export function UserManagementView({
  currentUserId,
  onPendingCountChange,
}: UserManagementViewProps) {
  const [activeTab, setActiveTab] = useState<'users' | 'audit'>('users');
  const [users, setUsers] = useState<ManagedUserAccount[]>([]);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [busyUserId, setBusyUserId] = useState<string | null>(null);
  const [confirmAction, setConfirmAction] = useState<
    | {kind: 'delete'; user: ManagedUserAccount}
    | {kind: 'promote_admin'; user: ManagedUserAccount}
    | {kind: 'suspend'; user: ManagedUserAccount}
    | null
  >(null);
  const [permissionsTargetUser, setPermissionsTargetUser] =
    useState<ManagedUserAccount | null>(null);
  const [filterMode, setFilterMode] = useState<
    'all' | 'pending' | 'approved' | 'suspended'
  >('all');
  const [auditEvents, setAuditEvents] = useState<SecurityAuditEvent[]>([]);
  const [auditSummary, setAuditSummary] = useState<SecurityAuditSummary>({
    total: 0,
    high_count: 0,
    warning_count: 0,
    denied_count: 0,
  });
  const [auditSeverityFilter, setAuditSeverityFilter] = useState<
    'all' | 'high' | 'warning' | 'info'
  >('all');
  const [isLoadingAudit, setIsLoadingAudit] = useState<boolean>(false);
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

  const fetchAuditLogs = useCallback(
    async (severityOverride?: 'all' | 'high' | 'warning' | 'info') => {
      setIsLoadingAudit(true);
      const sev = severityOverride ?? auditSeverityFilter;
      const params = new URLSearchParams({limit: '100'});
      if (sev !== 'all') {
        params.set('severity', sev);
      }
      try {
        const res = await fetch(
          `/api/admin/security/audit?${params.toString()}`,
          {credentials: 'include'},
        );
        if (!res.ok) {
          const err = (await res.json().catch(() => ({}))) as {detail?: string};
          setStatusBanner({
            type: 'error',
            message:
              err.detail ??
              `Failed to load security audit log (HTTP ${res.status}).`,
          });
          return;
        }
        const data = (await res.json()) as {
          events?: SecurityAuditEvent[];
          summary?: SecurityAuditSummary;
        };
        if (Array.isArray(data.events)) {
          setAuditEvents(data.events);
        }
        if (data.summary) {
          setAuditSummary(data.summary);
        }
      } catch {
        setStatusBanner({
          type: 'error',
          message: 'Unable to reach the server to load security audit logs.',
        });
      } finally {
        setIsLoadingAudit(false);
      }
    },
    [auditSeverityFilter],
  );

  useEffect(() => {
    void fetchUsers();
    void fetchAuditLogs('all');
  }, [fetchUsers, fetchAuditLogs]);

  const handleUpdateUser = async (
    targetUser: ManagedUserAccount,
    nextRole: UserRole,
    nextApproval: 'approved' | 'pending' | 'suspended',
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
      void fetchAuditLogs();
      const levelLabel =
        updatedUser.role === 'admin'
          ? 'Level 3 (Admin)'
          : updatedUser.role === 'staff'
            ? 'Level 2 (Staff)'
            : 'Level 1 (User)';
      const statusLabel =
        updatedUser.approval_status === 'suspended'
          ? 'Suspended (Immediate Lockout)'
          : updatedUser.approval_status === 'approved'
            ? 'Approved'
            : 'Pending';
      setStatusBanner({
        type:
          updatedUser.approval_status === 'suspended' ? 'warning' : 'success',
        message: `Updated ${updatedUser.email} — ${statusLabel} · ${levelLabel}.`,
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
      void fetchAuditLogs();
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
  const approvedCount = users.filter(
    u => u.approval_status === 'approved',
  ).length;
  const suspendedCount = users.filter(
    u => u.approval_status === 'suspended',
  ).length;
  const filteredUsers = users.filter(u => {
    if (filterMode === 'pending') {
      return u.approval_status === 'pending';
    }
    if (filterMode === 'approved') {
      return u.approval_status === 'approved';
    }
    if (filterMode === 'suspended') {
      return u.approval_status === 'suspended';
    }
    return true;
  });

  const columns: TableColumn<ManagedUserAccount>[] = [
    {
      key: 'email',
      header: 'User Account',
      width: proportional(1.35),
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
        const isSuspended = row.approval_status === 'suspended';
        const dotVariant = isSuspended
          ? 'error'
          : isPending
            ? 'warning'
            : 'success';
        const statusText = isSuspended
          ? 'Suspended'
          : isPending
            ? 'Pending'
            : 'Approved';
        return (
          <VStack gap={0.5}>
            <HStack gap={1.5} vAlign="center">
              <StatusDot variant={dotVariant} label={statusText} />
              <Text type="supporting">{statusText}</Text>
            </HStack>
            {!isPending && !isSuspended && row.approved_by ? (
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
      width: proportional(1.15),
      renderCell: row => {
        const isPending = row.approval_status === 'pending';
        const isSuspended = row.approval_status === 'suspended';
        const isApprovedAdmin =
          !isPending && !isSuspended && row.role === 'admin';
        if (isSuspended) {
          return (
            <VStack gap={0.5}>
              <Text type="supporting" color="secondary">
                0 Sheets (Locked)
              </Text>
              <Text type="supporting" color="secondary">
                Session blocked immediately
              </Text>
            </VStack>
          );
        }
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
      width: proportional(1.45),
      renderCell: row => {
        const isSelf = row.id === currentUserId;
        const isSuspended = row.approval_status === 'suspended';
        return (
          <ToggleButtonGroup
            label={`User level for ${String(row.email)}`}
            type="single"
            size="sm"
            isDisabled={busyUserId === row.id || isSelf || isSuspended}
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
      width: proportional(1.35),
      renderCell: row => {
        const isPending = row.approval_status === 'pending';
        const isSuspended = row.approval_status === 'suspended';
        const isSelf = row.id === currentUserId;
        const isBusy = busyUserId === row.id;
        return (
          <HStack gap={1} vAlign="center" hAlign="end" width="100%">
            {isSuspended ? (
              <Button
                label="Reactivate"
                variant="primary"
                size="sm"
                isDisabled={isBusy}
                icon={<Icon icon={CheckCircleIcon} size="sm" />}
                onClick={() => {
                  void handleUpdateUser(row, row.role, 'approved');
                }}
              />
            ) : isPending ? (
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
            {!isSuspended && !isPending ? (
              <IconButton
                label={`Suspend ${String(row.email)}`}
                tooltip="Suspend account (immediate lockout)"
                variant="ghost"
                size="sm"
                isDisabled={isSelf || isBusy}
                icon={<Icon icon={NoSymbolIcon} size="sm" />}
                onClick={() => {
                  setConfirmAction({kind: 'suspend', user: row});
                }}
              />
            ) : null}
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

  const auditColumns: TableColumn<SecurityAuditEvent>[] = [
    {
      key: 'created_at',
      header: 'Time',
      width: proportional(0.9),
      renderCell: row => (
        <Timestamp value={String(row.created_at)} format="date_time" />
      ),
    },
    {
      key: 'severity',
      header: 'Severity',
      width: proportional(0.65),
      renderCell: row => {
        const sev = row.severity;
        const variant =
          sev === 'high' ? 'error' : sev === 'warning' ? 'warning' : 'accent';
        const label =
          sev === 'high' ? 'High' : sev === 'warning' ? 'Warning' : 'Info';
        return (
          <HStack gap={1.5} vAlign="center">
            <StatusDot variant={variant} label={label} />
            <Text type="supporting">{label}</Text>
          </HStack>
        );
      },
    },
    {
      key: 'event_type',
      header: 'Security Event',
      width: proportional(1.15),
      renderCell: row => (
        <VStack gap={0.5}>
          <Text type="label" weight="semibold">
            {formatAuditEventLabel(String(row.event_type))}
          </Text>
          {row.target_resource ? (
            <Text type="supporting" color="secondary">
              {String(row.target_resource)}
            </Text>
          ) : null}
        </VStack>
      ),
    },
    {
      key: 'user_email',
      header: 'Account',
      width: proportional(1.15),
      renderCell: row => (
        <VStack gap={0.5}>
          <Text type="supporting">
            {row.user_email ? String(row.user_email) : 'System'}
          </Text>
          {row.actor_email ? (
            <Text type="supporting" color="secondary">
              {`by ${String(row.actor_email)}`}
            </Text>
          ) : null}
        </VStack>
      ),
    },
    {
      key: 'detail',
      header: 'Details',
      width: proportional(1.8),
      renderCell: row => (
        <Text type="supporting" color="secondary">
          {String(row.detail || '—')}
        </Text>
      ),
    },
  ];

  return (
    <LayoutContent padding={6}>
      <Center width="100%">
        <Center width="100%" maxWidth={1160}>
          <VStack gap={4} width="100%">
            <HStack
              gap={3}
              vAlign="center"
              hAlign="between"
              wrap="wrap"
              width="100%">
              <StackItem size="fill">
                <VStack gap={0.5}>
                  <Heading level={2}>
                    {activeTab === 'users'
                      ? 'User Management & Sheet Access'
                      : 'Security & RBAC Audit Log'}
                  </Heading>
                  <Text type="supporting" color="secondary">
                    {activeTab === 'users'
                      ? 'Approve signups, suspend accounts, and configure per-sheet Client Names & Other Info access'
                      : 'Real-time log of blocked sheet access, prompt-injection guards, redaction firewall triggers, and admin changes'}
                  </Text>
                </VStack>
              </StackItem>

              <HStack gap={2} vAlign="center" wrap="wrap">
                <ToggleButtonGroup
                  label="Admin security section"
                  type="single"
                  size="sm"
                  value={activeTab}
                  onChange={nextVal => {
                    if (nextVal === 'users' || nextVal === 'audit') {
                      setActiveTab(nextVal);
                      if (nextVal === 'audit') {
                        void fetchAuditLogs();
                      }
                    }
                  }}>
                  <ToggleButton
                    value="users"
                    label={`User Accounts (${users.length})`}>
                    {`User Accounts (${users.length})`}
                  </ToggleButton>
                  <ToggleButton
                    value="audit"
                    label={`Security Audit (${auditSummary.total})`}>
                    {`Security Audit (${auditSummary.total})`}
                  </ToggleButton>
                </ToggleButtonGroup>

                <Button
                  label="Refresh"
                  variant="secondary"
                  size="sm"
                  isLoading={activeTab === 'users' ? isLoading : isLoadingAudit}
                  icon={<Icon icon={ArrowPathIcon} size="sm" />}
                  onClick={() => {
                    if (activeTab === 'users') {
                      void fetchUsers();
                    } else {
                      void fetchAuditLogs();
                    }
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

            {activeTab === 'users' ? (
              <VStack gap={3} width="100%">
                <HStack gap={2} vAlign="center" hAlign="between" width="100%" wrap="wrap">
                  <ToggleButtonGroup
                    label="Filter user accounts"
                    type="single"
                    size="sm"
                    value={filterMode}
                    onChange={nextVal => {
                      if (
                        nextVal === 'all' ||
                        nextVal === 'pending' ||
                        nextVal === 'approved' ||
                        nextVal === 'suspended'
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
                    <ToggleButton
                      value="suspended"
                      label={`Suspended (${suspendedCount})`}>
                      {`Suspended (${suspendedCount})`}
                    </ToggleButton>
                  </ToggleButtonGroup>
                </HStack>

                {filteredUsers.length === 0 ? (
                  <Card variant="muted" padding={4}>
                    <Text type="supporting" color="secondary">
                      {filterMode === 'pending'
                        ? 'No user accounts are waiting for approval.'
                        : filterMode === 'suspended'
                          ? 'No suspended user accounts.'
                          : 'No registered user accounts found.'}
                    </Text>
                  </Card>
                ) : (
                  <Table data={filteredUsers} columns={columns} />
                )}
              </VStack>
            ) : (
              <VStack gap={3} width="100%">
                <HStack gap={3} width="100%" wrap="wrap">
                  <StackItem size="fill">
                    <Card variant="muted" padding={3}>
                      <VStack gap={0.5}>
                        <Text type="supporting" color="secondary">
                          Total Audit Events
                        </Text>
                        <Heading level={3}>{String(auditSummary.total)}</Heading>
                      </VStack>
                    </Card>
                  </StackItem>
                  <StackItem size="fill">
                    <Card variant="muted" padding={3}>
                      <VStack gap={0.5}>
                        <HStack gap={1.5} vAlign="center">
                          <StatusDot variant="error" label="High alerts" />
                          <Text type="supporting" color="secondary">
                            High-Severity Alerts
                          </Text>
                        </HStack>
                        <Heading level={3}>
                          {String(auditSummary.high_count)}
                        </Heading>
                      </VStack>
                    </Card>
                  </StackItem>
                  <StackItem size="fill">
                    <Card variant="muted" padding={3}>
                      <VStack gap={0.5}>
                        <HStack gap={1.5} vAlign="center">
                          <StatusDot variant="warning" label="Warnings" />
                          <Text type="supporting" color="secondary">
                            Warnings
                          </Text>
                        </HStack>
                        <Heading level={3}>
                          {String(auditSummary.warning_count)}
                        </Heading>
                      </VStack>
                    </Card>
                  </StackItem>
                  <StackItem size="fill">
                    <Card variant="muted" padding={3}>
                      <VStack gap={0.5}>
                        <HStack gap={1.5} vAlign="center">
                          <Icon
                            icon={ShieldExclamationIcon}
                            size="sm"
                            color="accent"
                          />
                          <Text type="supporting" color="secondary">
                            Blocked / Guarded
                          </Text>
                        </HStack>
                        <Heading level={3}>
                          {String(auditSummary.denied_count)}
                        </Heading>
                      </VStack>
                    </Card>
                  </StackItem>
                </HStack>

                <HStack gap={2} vAlign="center" hAlign="between" width="100%" wrap="wrap">
                  <ToggleButtonGroup
                    label="Filter security audit severity"
                    type="single"
                    size="sm"
                    value={auditSeverityFilter}
                    onChange={nextVal => {
                      if (
                        nextVal === 'all' ||
                        nextVal === 'high' ||
                        nextVal === 'warning' ||
                        nextVal === 'info'
                      ) {
                        setAuditSeverityFilter(nextVal);
                        void fetchAuditLogs(nextVal);
                      }
                    }}>
                    <ToggleButton value="all" label="All Severities">
                      All Severities
                    </ToggleButton>
                    <ToggleButton
                      value="high"
                      label={`High (${auditSummary.high_count})`}>
                      {`High (${auditSummary.high_count})`}
                    </ToggleButton>
                    <ToggleButton
                      value="warning"
                      label={`Warning (${auditSummary.warning_count})`}>
                      {`Warning (${auditSummary.warning_count})`}
                    </ToggleButton>
                    <ToggleButton value="info" label="Info">
                      Info
                    </ToggleButton>
                  </ToggleButtonGroup>
                </HStack>

                {auditEvents.length === 0 ? (
                  <Card variant="muted" padding={4}>
                    <Text type="supporting" color="secondary">
                      No security audit events recorded for this filter yet.
                    </Text>
                  </Card>
                ) : (
                  <Table data={auditEvents} columns={auditColumns} />
                )}
              </VStack>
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
          void fetchAuditLogs();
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
            : confirmAction?.kind === 'suspend'
              ? 'Suspend user account?'
              : 'Grant Admin privileges?'
        }
        subtitle={confirmAction?.user.email}
        description={
          confirmAction?.kind === 'delete'
            ? `Are you sure you want to permanently remove ${confirmAction.user.email}? This deletes their account and all saved consultation threads, and cannot be undone.`
            : confirmAction?.kind === 'suspend'
              ? `Suspend ${confirmAction.user.email}? Their active session will be locked out immediately (HTTP 403), all Google Sheet access will be blocked, and their audit history will be preserved until you reactivate them.`
              : confirmAction
                ? `Are you sure you want to promote ${confirmAction.user.email} to Level 3 · Admin? Admins can view all connected Google Sheets, manage sheet links, and approve or remove users.`
                : ''
        }
        confirmLabel={
          confirmAction?.kind === 'delete'
            ? 'Remove User'
            : confirmAction?.kind === 'suspend'
              ? 'Suspend Account'
              : 'Grant Admin Access'
        }
        isDestructive={
          confirmAction?.kind === 'delete' || confirmAction?.kind === 'suspend'
        }
        isLoading={
          confirmAction != null && busyUserId === confirmAction.user.id
        }
        onConfirm={async () => {
          if (!confirmAction) return;
          const target = confirmAction;
          if (target.kind === 'delete') {
            await handleDeleteUser(target.user);
          } else if (target.kind === 'suspend') {
            await handleUpdateUser(target.user, target.user.role, 'suspended');
          } else {
            await handleUpdateUser(target.user, 'admin', 'approved');
          }
          setConfirmAction(null);
        }}
      />
    </LayoutContent>
  );
}
