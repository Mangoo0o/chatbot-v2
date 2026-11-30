import {useCallback, useEffect, useState} from 'react';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {VStack, HStack, StackItem} from '@astryxdesign/core/Layout';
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
import {
  CheckIcon,
  ShieldCheckIcon,
  TableCellsIcon,
} from '@heroicons/react/24/outline';
import type {UserRole} from '../data/clinicalData';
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
  onClose: () => void;
  onSaved: (updatedUser: ManagedUserAccount, summaryMessage: string) => void;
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

export function UserPermissionsDialog({
  user,
  isSelf,
  onClose,
  onSaved,
}: UserPermissionsDialogProps) {
  const [sheets, setSheets] = useState<UserSheetPermissionRow[]>([]);
  const [selectedRole, setSelectedRole] = useState<UserRole>('user');
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [isSaving, setIsSaving] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadPermissions = useCallback(async (targetUser: ManagedUserAccount) => {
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
          data.detail ?? `Could not load sheet permissions (HTTP ${res.status}).`,
        );
        return;
      }
      setSheets(data.sheets);
      if (data.user?.role) {
        setSelectedRole(data.user.role);
      }
    } catch {
      setErrorMsg('Unable to reach the server to load sheet permissions.');
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (user) {
      void loadPermissions(user);
    } else {
      setSheets([]);
      setErrorMsg(null);
    }
  }, [user, loadPermissions]);

  const isAdminSelected = selectedRole === 'admin';
  const isPending = user?.approval_status === 'pending';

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

  const handleSave = async () => {
    if (!user || isSaving) return;
    setIsSaving(true);
    setErrorMsg(null);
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
              can_view_other_info: isAdminSelected ? true : s.can_view_other_info,
            })),
          }),
        },
      );
      const data = (await res.json().catch(() => ({}))) as {
        detail?: string;
        user?: ManagedUserAccount;
      };
      if (!res.ok || !data.user) {
        setErrorMsg(
          data.detail ?? `Could not save permissions (HTTP ${res.status}).`,
        );
        return;
      }
      const u = data.user;
      const actionVerb = isPending ? 'Approved' : 'Updated';
      const summary =
        u.role === 'admin'
          ? `${actionVerb} ${u.email} as Level 3 (Admin) with full sheet access.`
          : `${actionVerb} ${u.email} — ${u.permitted_sheet_count}/${u.total_sheet_count} sheet(s) (${u.permitted_names_count} Names · ${u.permitted_other_info_count} Other Info).`;
      onSaved(u, summary);
      onClose();
    } catch {
      setErrorMsg('Network error while saving user sheet permissions.');
    } finally {
      setIsSaving(false);
    }
  };

  const columns: TableColumn<UserSheetPermissionRow>[] = [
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

  const permittedCount = isAdminSelected
    ? sheets.length
    : sheets.filter(s => s.can_view_names || s.can_view_other_info).length;
  const namesCount = isAdminSelected
    ? sheets.length
    : sheets.filter(s => s.can_view_names).length;
  const otherCount = isAdminSelected
    ? sheets.length
    : sheets.filter(s => s.can_view_other_info).length;

  return (
    <Dialog
      isOpen={user != null}
      onOpenChange={open => {
        if (!open && !isSaving) {
          onClose();
        }
      }}
      width={780}
      maxHeight="85dvh"
      purpose="form">
      {user ? (
        <VStack gap={4} width="100%">
          <DialogHeader
            title={
              isPending
                ? 'Approve Account & Configure Sheet Access'
                : 'Manage Per-Sheet Access Permissions'
            }
            subtitle={
              user.full_name
                ? `${user.full_name} · ${user.email}`
                : user.email
            }
            onOpenChange={open => {
              if (!open && !isSaving) {
                onClose();
              }
            }}
          />

          <Card variant="muted" padding={3}>
            <HStack
              gap={3}
              vAlign="center"
              hAlign="between"
              wrap="wrap"
              width="100%">
              <HStack gap={2} vAlign="center">
                <Icon icon={ShieldCheckIcon} size="md" color="accent" />
                <VStack gap={0.5}>
                  <Text type="label" weight="semibold">
                    {user.full_name || user.email}
                  </Text>
                  <Text type="supporting" color="secondary">
                    {[
                      user.department || 'No department listed',
                      isPending ? 'Pending Approval' : 'Approved',
                      user.approved_by
                        ? `Approved by ${user.approved_by}`
                        : null,
                    ]
                      .filter(Boolean)
                      .join(' · ')}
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
          </Card>

          {errorMsg ? (
            <Banner
              status="error"
              title={errorMsg}
              isDismissable
              collapsible={false}
              onDismiss={() => setErrorMsg(null)}
            />
          ) : null}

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
                          toggleAllColumn('can_view_other_info', checked)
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
                <Icon icon={TableCellsIcon} size="md" color="secondary" />
                <Text type="supporting" color="secondary">
                  No Google Sheets are connected yet. Connect sheets first, or
                  approve this account for Knowledge-Only access now.
                </Text>
              </HStack>
            </Card>
          ) : (
            <Table data={sheets} columns={columns} />
          )}

          <Divider />

          <HStack gap={2} vAlign="center" hAlign="between" width="100%">
            <StackItem size="fill">
              <Text type="supporting" color="secondary">
                Unchecked Client Names are stripped in Python before AI
                processing while preserving anonymous unique client counts.
              </Text>
            </StackItem>
            <HStack gap={2} vAlign="center">
              <Button
                label="Cancel"
                variant="ghost"
                size="md"
                isDisabled={isSaving}
                onClick={onClose}
              />
              <Button
                label={
                  isPending ? 'Approve & Save Access' : 'Save Sheet Access'
                }
                variant="primary"
                size="md"
                isLoading={isSaving}
                icon={<Icon icon={CheckIcon} size="sm" />}
                onClick={() => {
                  void handleSave();
                }}
              />
            </HStack>
          </HStack>
        </VStack>
      ) : null}
    </Dialog>
  );
}
