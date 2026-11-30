import {useCallback, useEffect, useState} from 'react';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {
  Layout,
  LayoutContent,
  LayoutFooter,
  VStack,
  HStack,
} from '@astryxdesign/core/Layout';
import {Card} from '@astryxdesign/core/Card';
import {Banner} from '@astryxdesign/core/Banner';
import {Text} from '@astryxdesign/core/Text';
import {Divider} from '@astryxdesign/core/Divider';
import {Table, proportional, type TableColumn} from '@astryxdesign/core/Table';
import {CheckboxInput} from '@astryxdesign/core/CheckboxInput';
import {
  ToggleButton,
  ToggleButtonGroup,
} from '@astryxdesign/core/ToggleButton';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {Button} from '@astryxdesign/core/Button';
import {Icon} from '@astryxdesign/core/Icon';
import {Timestamp} from '@astryxdesign/core/Timestamp';
import {
  ArrowLeftIcon,
  CheckCircleIcon,
  CheckIcon,
  NoSymbolIcon,
  PencilSquareIcon,
  ShieldCheckIcon,
  TableCellsIcon,
  TrashIcon,
  UserCircleIcon,
} from '@heroicons/react/24/outline';
import type {UserRole} from '../data/clinicalData';
import {ConfirmDialog} from './ConfirmDialog';
import type {ManagedUserAccount} from './UserManagementView';

export interface UserSheetPermissionRow extends Record<string, unknown> {
  sheet_link_id: string;
  workbook_title: string;
  mention_key: string;
  tabs_summary: string;
  row_count: number;
  can_view_names: boolean;
  can_view_other_info: boolean;
  updated_by: string;
  updated_at: string | null;
}

export interface UserPermissionsDialogProps {
  user: ManagedUserAccount | null;
  isSelf: boolean;
  isBusyAction?: boolean;
  onClose: () => void;
  onSaved: (updatedUser: ManagedUserAccount, summaryMessage: string) => void;
  onRequestSuspend?: (user: ManagedUserAccount) => void;
  onRequestReactivate?: (user: ManagedUserAccount) => void;
  onRequestDelete?: (user: ManagedUserAccount) => void;
}

function getEffectiveSheetAccessMeta(
  canNames: boolean,
  canOther: boolean,
): {variant: 'success' | 'accent' | 'warning' | 'neutral'; label: string} {
  if (canNames && canOther) {
    return {variant: 'success', label: 'Full Access'};
  }
  if (canOther) {
    return {variant: 'accent', label: 'Other Info Only'};
  }
  if (canNames) {
    return {variant: 'warning', label: 'Names Only'};
  }
  return {variant: 'neutral', label: 'No Access'};
}

function getRoleSecurityMeta(role: UserRole): {
  label: string;
  variant: 'neutral' | 'accent' | 'success';
  summary: string;
} {
  if (role === 'admin') {
    return {
      label: 'Level 3 · Admin',
      variant: 'success',
      summary:
        'Unrestricted access to all Google Sheets (Names + Other Info), all Memory/Reference Docs, Sheet Sync, User Management, and Security Audit Logs.',
    };
  }
  if (role === 'staff') {
    return {
      label: 'Level 2 · Staff',
      variant: 'accent',
      summary:
        'Sees User + Staff Memory rules, Staff-scoped reference docs, and staff_only/clinician_notes sheet columns on explicitly permitted sheets. No Admin panel access.',
    };
  }
  return {
    label: 'Level 1 · User',
    variant: 'neutral',
    summary:
      'Sees User-scoped Memory rules & public/user docs only. Sheet access is strictly limited to explicitly checked sheets, with staff_only & admin_only fields stripped.',
  };
}

export function UserPermissionsDialog({
  user,
  isSelf,
  isBusyAction = false,
  onClose,
  onSaved,
  onRequestSuspend,
  onRequestReactivate,
  onRequestDelete,
}: UserPermissionsDialogProps) {
  const [mode, setMode] = useState<'profile' | 'edit'>('profile');
  const [sheets, setSheets] = useState<UserSheetPermissionRow[]>([]);
  const [savedSheetsSnapshot, setSavedSheetsSnapshot] = useState<
    UserSheetPermissionRow[]
  >([]);
  const [selectedRole, setSelectedRole] = useState<UserRole>('user');
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [isSaving, setIsSaving] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [pendingConfirm, setPendingConfirm] = useState<
    null | 'save' | 'discard_back' | 'discard_close'
  >(null);

  const loadPermissions = useCallback(
    async (targetUser: ManagedUserAccount) => {
      setIsLoading(true);
      setErrorMsg(null);
      setSelectedRole(targetUser.role);
      try {
        const res = await fetch(
          `/api/admin/users/${encodeURIComponent(targetUser.id)}/permissions`,
          {credentials: 'include'},
        );
        const data = (await res.json().catch(() => ({}))) as {
          detail?: string;
          sheets?: UserSheetPermissionRow[];
          user?: ManagedUserAccount;
        };
        if (!res.ok || !Array.isArray(data.sheets)) {
          setErrorMsg(
            data.detail ??
              `Could not load sheet permissions (HTTP ${res.status}).`,
          );
          return;
        }
        setSheets(data.sheets);
        setSavedSheetsSnapshot(data.sheets);
        if (data.user?.role) {
          setSelectedRole(data.user.role);
        }
      } catch {
        setErrorMsg('Unable to reach the server to load sheet permissions.');
      } finally {
        setIsLoading(false);
      }
    },
    [],
  );

  const activeUserId = user?.id ?? null;

  useEffect(() => {
    if (user) {
      setMode('profile');
      setSavedNotice(null);
      setPendingConfirm(null);
      void loadPermissions(user);
    } else {
      setMode('profile');
      setSheets([]);
      setSavedSheetsSnapshot([]);
      setErrorMsg(null);
      setSavedNotice(null);
      setPendingConfirm(null);
    }
    // Reload only when opening a different user account
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeUserId, loadPermissions]);

  useEffect(() => {
    if (user) {
      setSelectedRole(user.role);
    }
  }, [user?.role, user?.approval_status]);

  const isAdminSelected = selectedRole === 'admin';
  const isCurrentAdmin = user?.role === 'admin';
  const isPending = user?.approval_status === 'pending';
  const isSuspended = user?.approval_status === 'suspended';

  const roleChanged = user != null && selectedRole !== user.role;
  const savedMap = new Map(
    savedSheetsSnapshot.map(s => [s.sheet_link_id, s] as const),
  );
  const changedSheets = isAdminSelected
    ? []
    : sheets.filter(row => {
        const orig = savedMap.get(row.sheet_link_id);
        if (!orig) return false;
        return (
          Boolean(row.can_view_names) !== Boolean(orig.can_view_names) ||
          Boolean(row.can_view_other_info) !== Boolean(orig.can_view_other_info)
        );
      });
  const hasUnsavedChanges = roleChanged || changedSheets.length > 0;

  const buildChangeSummary = (): string => {
    if (!user) return '';
    const parts: string[] = [];
    if (isPending) {
      parts.push('Account status: Pending → Approved');
    }
    if (roleChanged) {
      parts.push(
        `User level: ${getRoleSecurityMeta(user.role).label} → ${getRoleSecurityMeta(selectedRole).label}`,
      );
    }
    if (isAdminSelected && roleChanged) {
      parts.push(
        'Admins automatically receive Full Access (Client Names + Other Info) to all connected Google Sheets and Admin management tools.',
      );
    } else if (changedSheets.length > 0) {
      const shown = changedSheets.slice(0, 4).map(row => {
        const orig = savedMap.get(row.sheet_link_id);
        const beforeLbl = getEffectiveSheetAccessMeta(
          Boolean(orig?.can_view_names),
          Boolean(orig?.can_view_other_info),
        ).label;
        const afterLbl = getEffectiveSheetAccessMeta(
          Boolean(row.can_view_names),
          Boolean(row.can_view_other_info),
        ).label;
        return `${row.workbook_title}: ${beforeLbl} → ${afterLbl}`;
      });
      const extra =
        changedSheets.length > 4
          ? ` (+${changedSheets.length - 4} more sheet${changedSheets.length - 4 === 1 ? '' : 's'})`
          : '';
      parts.push(`Sheet access changes: ${shown.join('; ')}${extra}`);
    }
    return parts.join('. ');
  };

  const allNamesChecked =
    sheets.length > 0 && sheets.every(s => s.can_view_names);
  const someNamesChecked =
    !allNamesChecked && sheets.some(s => s.can_view_names);
  const allOtherChecked =
    sheets.length > 0 && sheets.every(s => s.can_view_other_info);
  const someOtherChecked =
    !allOtherChecked && sheets.some(s => s.can_view_other_info);

  const toggleSingleSheet = (
    sheetId: string,
    field: 'can_view_names' | 'can_view_other_info',
    checked: boolean,
  ) => {
    setSheets(prev =>
      prev.map(row =>
        row.sheet_link_id === sheetId ? {...row, [field]: checked} : row,
      ),
    );
  };

  const applyBulkPreset = (allowNames: boolean, allowOther: boolean) => {
    setSheets(prev =>
      prev.map(row => ({
        ...row,
        can_view_names: allowNames,
        can_view_other_info: allowOther,
      })),
    );
  };

  const toggleAllColumn = (
    field: 'can_view_names' | 'can_view_other_info',
    checked: boolean,
  ) => {
    setSheets(prev => prev.map(row => ({...row, [field]: checked})));
  };

  const handleCancelEdit = () => {
    setSheets(savedSheetsSnapshot);
    if (user) {
      setSelectedRole(user.role);
    }
    setErrorMsg(null);
    setPendingConfirm(null);
    setMode('profile');
  };

  const handleRequestBack = () => {
    if (hasUnsavedChanges) {
      setPendingConfirm('discard_back');
      return;
    }
    handleCancelEdit();
  };

  const handleRequestClose = () => {
    if (mode === 'edit' && hasUnsavedChanges) {
      setPendingConfirm('discard_close');
      return;
    }
    setPendingConfirm(null);
    onClose();
  };

  const handleSave = async () => {
    if (!user || isSaving) return;
    setIsSaving(true);
    setErrorMsg(null);
    setSavedNotice(null);
    try {
      const res = await fetch(
        `/api/admin/users/${encodeURIComponent(user.id)}/permissions`,
        {
          method: 'PUT',
          credentials: 'include',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            role: selectedRole,
            approve_user: isPending ? true : undefined,
            permissions: sheets.map(s => ({
              sheet_link_id: s.sheet_link_id,
              can_view_names: isAdminSelected ? true : s.can_view_names,
              can_view_other_info: isAdminSelected
                ? true
                : s.can_view_other_info,
            })),
          }),
        },
      );
      const data = (await res.json().catch(() => ({}))) as {
        detail?: string;
        user?: ManagedUserAccount;
        sheets?: UserSheetPermissionRow[];
      };
      if (!res.ok || !data.user) {
        setErrorMsg(
          data.detail ?? `Could not save permissions (HTTP ${res.status}).`,
        );
        return;
      }
      const u = data.user;
      if (Array.isArray(data.sheets)) {
        setSheets(data.sheets);
        setSavedSheetsSnapshot(data.sheets);
      } else {
        setSavedSheetsSnapshot(sheets);
      }
      const actionVerb = isPending ? 'Approved' : 'Updated';
      const summary =
        u.role === 'admin'
          ? `${actionVerb} ${u.email} as Level 3 (Admin) with full sheet access.`
          : `${actionVerb} ${u.email} as ${getRoleSecurityMeta(u.role).label} — ${u.permitted_sheet_count}/${u.total_sheet_count} sheet(s) (${u.permitted_names_count} Names · ${u.permitted_other_info_count} Other Info).`;
      onSaved(u, summary);
      setSavedNotice(summary);
      setMode('profile');
    } catch {
      setErrorMsg('Network error while saving user sheet permissions.');
    } finally {
      setIsSaving(false);
    }
  };

  const editColumns: TableColumn<UserSheetPermissionRow>[] = [
    {
      key: 'workbook_title',
      header: 'Google Sheet',
      width: proportional(1.65),
      renderCell: row => (
        <VStack gap={0.5}>
          <Text type="label" weight="semibold">
            {String(row.workbook_title)}
          </Text>
          <Text type="supporting" color="secondary">
            {`@${String(row.mention_key)} · ${Number(row.row_count).toLocaleString()} rows`}
          </Text>
        </VStack>
      ),
    },
    {
      key: 'can_view_names',
      header: 'Client Names',
      width: proportional(0.85),
      renderCell: row => (
        <CheckboxInput
          label={`Allow client names on ${String(row.workbook_title)}`}
          isLabelHidden
          size="sm"
          value={isAdminSelected ? true : Boolean(row.can_view_names)}
          isDisabled={isAdminSelected || isSaving}
          onChange={checked => {
            toggleSingleSheet(
              String(row.sheet_link_id),
              'can_view_names',
              checked,
            );
          }}
        />
      ),
    },
    {
      key: 'can_view_other_info',
      header: 'Other Info',
      width: proportional(0.85),
      renderCell: row => (
        <CheckboxInput
          label={`Allow other info on ${String(row.workbook_title)}`}
          isLabelHidden
          size="sm"
          value={isAdminSelected ? true : Boolean(row.can_view_other_info)}
          isDisabled={isAdminSelected || isSaving}
          onChange={checked => {
            toggleSingleSheet(
              String(row.sheet_link_id),
              'can_view_other_info',
              checked,
            );
          }}
        />
      ),
    },
    {
      key: 'sheet_link_id',
      header: 'Effective Access',
      width: proportional(1.05),
      renderCell: row => {
        const meta = getEffectiveSheetAccessMeta(
          isAdminSelected ? true : Boolean(row.can_view_names),
          isAdminSelected ? true : Boolean(row.can_view_other_info),
        );
        return (
          <HStack gap={1.5} vAlign="center">
            <StatusDot variant={meta.variant} label={meta.label} />
            <Text type="supporting">{meta.label}</Text>
          </HStack>
        );
      },
    },
  ];

  const profileSheetColumns: TableColumn<UserSheetPermissionRow>[] = [
    {
      key: 'workbook_title',
      header: 'Google Sheet',
      width: proportional(1.75),
      renderCell: row => (
        <VStack gap={0.5}>
          <Text type="label" weight="semibold">
            {String(row.workbook_title)}
          </Text>
          <Text type="supporting" color="secondary">
            {`@${String(row.mention_key)} · ${Number(row.row_count).toLocaleString()} rows`}
          </Text>
        </VStack>
      ),
    },
    {
      key: 'can_view_names',
      header: 'Client Names',
      width: proportional(0.8),
      renderCell: row => {
        const allowed = isCurrentAdmin ? true : Boolean(row.can_view_names);
        return (
          <Text type="supporting" color={allowed ? 'primary' : 'secondary'}>
            {allowed ? 'Allowed' : 'Hidden'}
          </Text>
        );
      },
    },
    {
      key: 'can_view_other_info',
      header: 'Other Info',
      width: proportional(0.8),
      renderCell: row => {
        const allowed = isCurrentAdmin ? true : Boolean(row.can_view_other_info);
        return (
          <Text type="supporting" color={allowed ? 'primary' : 'secondary'}>
            {allowed ? 'Allowed' : 'Hidden'}
          </Text>
        );
      },
    },
    {
      key: 'sheet_link_id',
      header: 'Effective Access',
      width: proportional(1.05),
      renderCell: row => {
        const meta = getEffectiveSheetAccessMeta(
          isCurrentAdmin ? true : Boolean(row.can_view_names),
          isCurrentAdmin ? true : Boolean(row.can_view_other_info),
        );
        return (
          <HStack gap={1.5} vAlign="center">
            <StatusDot variant={meta.variant} label={meta.label} />
            <Text type="supporting">{meta.label}</Text>
          </HStack>
        );
      },
    },
  ];

  const permittedCount = isAdminSelected
    ? sheets.length
    : sheets.filter(s => s.can_view_names || s.can_view_other_info).length;
  const namesCount = isAdminSelected
    ? sheets.length
    : sheets.filter(s => s.can_view_names).length;
  const otherCount = isAdminSelected
    ? sheets.length
    : sheets.filter(s => s.can_view_other_info).length;

  const currentRoleMeta = getRoleSecurityMeta(user?.role ?? 'user');
  const selectedRoleMeta = getRoleSecurityMeta(selectedRole);

  const statusDotVariant = isSuspended
    ? 'error'
    : isPending
      ? 'warning'
      : 'success';
  const statusLabel = isSuspended
    ? 'Suspended'
    : isPending
      ? 'Pending Approval'
      : 'Approved';

  return (
    <>
    <Dialog
      isOpen={user != null}
      onOpenChange={open => {
        if (!open && !isSaving) {
          handleRequestClose();
        }
      }}
      width={780}
      maxHeight="85dvh"
      purpose="form">
      {user ? (
        <Layout
          header={
            <DialogHeader
              title={
                mode === 'profile'
                  ? isPending
                    ? 'Pending User Profile'
                    : 'User Profile'
                  : isPending
                    ? 'Approve Account & Edit Access'
                    : 'Edit Role & Sheet Access'
              }
              subtitle={
                user.full_name
                  ? `${user.full_name} · ${user.email}`
                  : user.email
              }
              onOpenChange={open => {
                if (!open && !isSaving) {
                  handleRequestClose();
                }
              }}
            />
          }
          content={
            <LayoutContent padding={4}>
              <VStack gap={4} width="100%">
                {savedNotice ? (
                  <Banner
                    status="success"
                    title={savedNotice}
                    isDismissable
                    collapsible={false}
                    onDismiss={() => setSavedNotice(null)}
                  />
                ) : null}

                {errorMsg ? (
                  <Banner
                    status="error"
                    title={errorMsg}
                    isDismissable
                    collapsible={false}
                    onDismiss={() => setErrorMsg(null)}
                  />
                ) : null}

                {mode === 'profile' ? (
                  <VStack gap={4} width="100%">
                    <Card variant="muted" padding={4}>
                      <VStack gap={3} width="100%">
                        <HStack
                          gap={3}
                          vAlign="center"
                          hAlign="between"
                          wrap="wrap"
                          width="100%">
                          <HStack gap={2} vAlign="center">
                            <Icon
                              icon={UserCircleIcon}
                              size="lg"
                              color="accent"
                            />
                            <VStack gap={0.5}>
                              <HStack gap={1.5} vAlign="center" wrap="wrap">
                                <Text type="label" weight="semibold">
                                  {user.full_name || user.email}
                                </Text>
                                {isSelf ? (
                                  <Text type="supporting" color="accent">
                                    · Current Admin
                                  </Text>
                                ) : null}
                              </HStack>
                              <Text type="supporting" color="secondary">
                                {user.email}
                              </Text>
                            </VStack>
                          </HStack>

                          <HStack gap={2} vAlign="center" wrap="wrap">
                            <HStack gap={1.5} vAlign="center">
                              <StatusDot
                                variant={statusDotVariant}
                                label={statusLabel}
                              />
                              <Text type="supporting" weight="semibold">
                                {statusLabel}
                              </Text>
                            </HStack>
                            <Text type="supporting" color="secondary">
                              ·
                            </Text>
                            <HStack gap={1.5} vAlign="center">
                              <StatusDot
                                variant={currentRoleMeta.variant}
                                label={currentRoleMeta.label}
                              />
                              <Text type="supporting" weight="semibold">
                                {currentRoleMeta.label}
                              </Text>
                            </HStack>
                          </HStack>
                        </HStack>

                        <Divider />

                        <HStack gap={5} wrap="wrap" width="100%">
                          <VStack gap={0.5}>
                            <Text type="supporting" color="secondary">
                              Department / Unit
                            </Text>
                            <Text type="label" weight="medium">
                              {user.department || 'Not specified'}
                            </Text>
                          </VStack>
                          <VStack gap={0.5}>
                            <Text type="supporting" color="secondary">
                              Account Created
                            </Text>
                            <Timestamp
                              value={String(user.created_at)}
                              format="date_time"
                            />
                          </VStack>
                          {!isPending && user.approved_by ? (
                            <VStack gap={0.5}>
                              <Text type="supporting" color="secondary">
                                Approved By
                              </Text>
                              <Text type="label" weight="medium">
                                {user.approved_by}
                              </Text>
                            </VStack>
                          ) : null}
                          <VStack gap={0.5}>
                            <Text type="supporting" color="secondary">
                              Sheet Coverage
                            </Text>
                            <Text type="label" weight="medium">
                              {isSuspended
                                ? '0 Sheets (Session Locked)'
                                : isPending
                                  ? '0 Sheets (Knowledge-Only)'
                                  : isCurrentAdmin
                                    ? `All ${sheets.length || user.total_sheet_count} Sheet(s) (Full)`
                                    : user.permitted_sheet_count > 0
                                      ? `${user.permitted_sheet_count}/${user.total_sheet_count} Sheet(s) · ${user.permitted_names_count} Names · ${user.permitted_other_info_count} Other Info`
                                      : '0 Sheets (Knowledge-Only)'}
                            </Text>
                          </VStack>
                        </HStack>
                      </VStack>
                    </Card>

                    <Card variant="muted" padding={3}>
                      <HStack gap={2} vAlign="start">
                        <Icon icon={ShieldCheckIcon} size="md" color="accent" />
                        <VStack gap={0.5}>
                          <Text type="label" weight="semibold">
                            {`Security Scope · ${currentRoleMeta.label}`}
                          </Text>
                          <Text type="supporting" color="secondary">
                            {currentRoleMeta.summary}
                          </Text>
                        </VStack>
                      </HStack>
                    </Card>

                    {isSuspended ? (
                      <Banner
                        status="warning"
                        title="This account is currently suspended. Active sessions are blocked immediately (HTTP 403) and all Google Sheet access is disabled until reactivated."
                        collapsible={false}
                      />
                    ) : isPending ? (
                      <Banner
                        status="info"
                        title="This account is waiting for Admin approval. Until approved, it is restricted to public DOH-TRCLU Knowledge-Only answers with 0 Google Sheet access."
                        collapsible={false}
                      />
                    ) : isCurrentAdmin ? (
                      <Banner
                        status="info"
                        title="Level 3 · Admin accounts automatically have Full Access (Client Names + Other Info) to all connected Google Sheets and Admin management tools."
                        collapsible={false}
                      />
                    ) : isLoading ? (
                      <Card variant="muted" padding={4}>
                        <Text type="supporting" color="secondary">
                          Loading assigned Google Sheet permissions…
                        </Text>
                      </Card>
                    ) : sheets.length === 0 ? (
                      <Card variant="muted" padding={4}>
                        <HStack gap={2} vAlign="center">
                          <Icon
                            icon={TableCellsIcon}
                            size="md"
                            color="secondary"
                          />
                          <Text type="supporting" color="secondary">
                            No Google Sheets are connected yet.
                          </Text>
                        </HStack>
                      </Card>
                    ) : (
                      <VStack gap={2} width="100%">
                        <Text type="label" weight="semibold">
                          Assigned Google Sheet Permissions (Read-Only)
                        </Text>
                        <Table data={sheets} columns={profileSheetColumns} />
                      </VStack>
                    )}
                  </VStack>
                ) : (
                  <VStack gap={4} width="100%">
                    <Card variant="muted" padding={3}>
                      <VStack gap={2} width="100%">
                        <HStack
                          gap={3}
                          vAlign="center"
                          hAlign="between"
                          wrap="wrap"
                          width="100%">
                          <HStack gap={2} vAlign="center">
                            <Icon
                              icon={ShieldCheckIcon}
                              size="md"
                              color="accent"
                            />
                            <VStack gap={0.5}>
                              <Text type="label" weight="semibold">
                                User Security Level
                              </Text>
                              <Text type="supporting" color="secondary">
                                {isSelf
                                  ? 'You cannot downgrade your own Admin level.'
                                  : 'Choose the account role tier before saving.'}
                              </Text>
                            </VStack>
                          </HStack>

                          <ToggleButtonGroup
                            label="Select user level"
                            type="single"
                            size="sm"
                            isDisabled={isSelf || isSaving}
                            value={selectedRole}
                            onChange={nextVal => {
                              if (
                                nextVal === 'user' ||
                                nextVal === 'staff' ||
                                nextVal === 'admin'
                              ) {
                                setSelectedRole(nextVal);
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
                        </HStack>

                        <Text type="supporting" color="secondary">
                          {`${selectedRoleMeta.label}: ${selectedRoleMeta.summary}`}
                        </Text>
                      </VStack>
                    </Card>

                    {isAdminSelected ? (
                      <Banner
                        status="info"
                        title="Level 3 · Admin accounts automatically receive full access (Client Names + Other Info) to all connected Google Sheets and Admin management tools."
                        collapsible={false}
                      />
                    ) : (
                      <VStack gap={2} width="100%">
                        <HStack
                          gap={2}
                          vAlign="center"
                          hAlign="between"
                          wrap="wrap"
                          width="100%">
                          <HStack gap={1.5} vAlign="center" wrap="wrap">
                            <Text type="supporting" color="secondary">
                              Quick Presets:
                            </Text>
                            <Button
                              label="No Sheets"
                              variant="ghost"
                              size="sm"
                              isDisabled={isSaving || sheets.length === 0}
                              onClick={() => applyBulkPreset(false, false)}
                            />
                            <Button
                              label="Other Info Only (All)"
                              variant="secondary"
                              size="sm"
                              isDisabled={isSaving || sheets.length === 0}
                              onClick={() => applyBulkPreset(false, true)}
                            />
                            <Button
                              label="Names Only (All)"
                              variant="secondary"
                              size="sm"
                              isDisabled={isSaving || sheets.length === 0}
                              onClick={() => applyBulkPreset(true, false)}
                            />
                            <Button
                              label="Full Access (All)"
                              variant="secondary"
                              size="sm"
                              isDisabled={isSaving || sheets.length === 0}
                              onClick={() => applyBulkPreset(true, true)}
                            />
                          </HStack>
                        </HStack>

                        {sheets.length > 0 ? (
                          <Card variant="muted" padding={2}>
                            <HStack
                              gap={4}
                              vAlign="center"
                              hAlign="between"
                              wrap="wrap"
                              width="100%">
                              <HStack gap={4} vAlign="center" wrap="wrap">
                                <CheckboxInput
                                  label="Select All Client Names"
                                  size="sm"
                                  value={
                                    allNamesChecked
                                      ? true
                                      : someNamesChecked
                                        ? 'indeterminate'
                                        : false
                                  }
                                  isDisabled={isSaving}
                                  onChange={checked =>
                                    toggleAllColumn('can_view_names', checked)
                                  }
                                />
                                <CheckboxInput
                                  label="Select All Other Info"
                                  size="sm"
                                  value={
                                    allOtherChecked
                                      ? true
                                      : someOtherChecked
                                        ? 'indeterminate'
                                        : false
                                  }
                                  isDisabled={isSaving}
                                  onChange={checked =>
                                    toggleAllColumn(
                                      'can_view_other_info',
                                      checked,
                                    )
                                  }
                                />
                              </HStack>
                              <Text type="supporting" color="secondary">
                                {`${permittedCount}/${sheets.length} sheets (${namesCount} Names · ${otherCount} Info)`}
                              </Text>
                            </HStack>
                          </Card>
                        ) : null}
                      </VStack>
                    )}

                    {isLoading ? (
                      <Card variant="muted" padding={4}>
                        <Text type="supporting" color="secondary">
                          Loading connected Google Sheets…
                        </Text>
                      </Card>
                    ) : sheets.length === 0 ? (
                      <Card variant="muted" padding={4}>
                        <HStack gap={2} vAlign="center">
                          <Icon
                            icon={TableCellsIcon}
                            size="md"
                            color="secondary"
                          />
                          <Text type="supporting" color="secondary">
                            No Google Sheets are connected yet. Connect sheets
                            first, or approve this account for Knowledge-Only
                            access now.
                          </Text>
                        </HStack>
                      </Card>
                    ) : (
                      <Table data={sheets} columns={editColumns} />
                    )}
                  </VStack>
                )}
              </VStack>
            </LayoutContent>
          }
          footer={
            <LayoutFooter hasDivider>
              {mode === 'profile' ? (
                <HStack
                  gap={2}
                  vAlign="center"
                  hAlign="between"
                  width="100%">
                  <HStack gap={1.5} vAlign="center">
                    {!isSelf && isSuspended && onRequestReactivate ? (
                      <Button
                        label="Reactivate Account"
                        variant="secondary"
                        size="sm"
                        isDisabled={isBusyAction}
                        icon={<Icon icon={CheckCircleIcon} size="sm" />}
                        onClick={() => onRequestReactivate(user)}
                      />
                    ) : null}
                    {!isSelf &&
                    !isSuspended &&
                    !isPending &&
                    onRequestSuspend ? (
                      <Button
                        label="Suspend"
                        variant="ghost"
                        size="sm"
                        isDisabled={isBusyAction}
                        icon={<Icon icon={NoSymbolIcon} size="sm" />}
                        onClick={() => onRequestSuspend(user)}
                      />
                    ) : null}
                    {!isSelf && onRequestDelete ? (
                      <Button
                        label={isPending ? 'Reject & Remove' : 'Remove Account'}
                        variant="ghost"
                        size="sm"
                        isDisabled={isBusyAction}
                        icon={<Icon icon={TrashIcon} size="sm" />}
                        onClick={() => onRequestDelete(user)}
                      />
                    ) : null}
                  </HStack>

                  <HStack gap={2} vAlign="center" hAlign="end">
                    <Button
                      label="Close"
                      variant="ghost"
                      size="md"
                      onClick={onClose}
                    />
                    {!isSuspended ? (
                      <Button
                        label={
                          isPending ? 'Approve & Edit Access' : 'Edit Access'
                        }
                        variant="primary"
                        size="md"
                        isDisabled={isLoading || isBusyAction}
                        icon={<Icon icon={PencilSquareIcon} size="sm" />}
                        onClick={() => {
                          setSavedNotice(null);
                          setErrorMsg(null);
                          setMode('edit');
                        }}
                      />
                    ) : null}
                  </HStack>
                </HStack>
              ) : (
                <VStack gap={2} width="100%">
                  <Text type="supporting" color="secondary">
                    Unchecked Client Names are stripped in Python before AI
                    processing while preserving anonymous unique client counts.
                  </Text>
                  <HStack
                    gap={2}
                    vAlign="center"
                    hAlign="between"
                    width="100%">
                    <Button
                      label="Back to Profile"
                      variant="ghost"
                      size="md"
                      isDisabled={isSaving}
                      icon={<Icon icon={ArrowLeftIcon} size="sm" />}
                      onClick={handleRequestBack}
                    />
                    <Button
                      label={
                        isPending ? 'Approve & Save Access' : 'Save Access'
                      }
                      variant="primary"
                      size="md"
                      isDisabled={!hasUnsavedChanges && !isPending}
                      isLoading={isSaving}
                      icon={<Icon icon={CheckIcon} size="sm" />}
                      onClick={() => {
                        setPendingConfirm('save');
                      }}
                    />
                  </HStack>
                </VStack>
              )}
            </LayoutFooter>
          }
        />
      ) : null}
    </Dialog>

    <ConfirmDialog
      isOpen={pendingConfirm != null}
      onOpenChange={open => {
        if (!open && !isSaving) {
          setPendingConfirm(null);
        }
      }}
      title={
        pendingConfirm === 'save'
          ? isAdminSelected && roleChanged
            ? 'Confirm Admin Promotion & Access?'
            : isPending
              ? 'Approve Account & Apply Access?'
              : 'Confirm Access Changes?'
          : 'Discard unsaved access changes?'
      }
      subtitle={user?.email}
      description={
        pendingConfirm === 'save'
          ? `Apply these updates for ${user?.email ?? 'this account'}? ${buildChangeSummary()}`
          : 'You have unsaved role or Google Sheet permission changes. Leaving now will discard them.'
      }
      confirmLabel={
        pendingConfirm === 'save'
          ? isPending
            ? 'Approve & Save'
            : 'Confirm & Save'
          : 'Discard Changes'
      }
      cancelLabel={pendingConfirm === 'save' ? 'Cancel' : 'Keep Editing'}
      isDestructive={pendingConfirm !== 'save'}
      isLoading={pendingConfirm === 'save' && isSaving}
      onConfirm={async () => {
        if (pendingConfirm === 'save') {
          await handleSave();
          setPendingConfirm(null);
        } else if (pendingConfirm === 'discard_back') {
          handleCancelEdit();
        } else if (pendingConfirm === 'discard_close') {
          handleCancelEdit();
          onClose();
        }
      }}
    />
    </>
  );
}
