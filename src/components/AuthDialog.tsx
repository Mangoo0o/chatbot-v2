import { useId, useState } from 'react';
import { Dialog, DialogHeader } from '@astryxdesign/core/Dialog';
import {
  Layout,
  LayoutContent,
  LayoutFooter,
  VStack,
  HStack,
} from '@astryxdesign/core/Layout';
import { Card } from '@astryxdesign/core/Card';
import { Text } from '@astryxdesign/core/Text';
import { TextInput } from '@astryxdesign/core/TextInput';
import { Button } from '@astryxdesign/core/Button';
import { Banner } from '@astryxdesign/core/Banner';
import { StatusDot } from '@astryxdesign/core/StatusDot';
import {
  ToggleButton,
  ToggleButtonGroup,
} from '@astryxdesign/core/ToggleButton';
import { Icon } from '@astryxdesign/core/Icon';
import {
  EnvelopeIcon,
  KeyIcon,
  ArrowRightOnRectangleIcon,
  ShieldCheckIcon,
  UserIcon,
  BuildingOffice2Icon,
  ArrowPathIcon,
  ClockIcon,
  CheckCircleIcon,
} from '@heroicons/react/24/outline';
import type { UserRole } from '../data/clinicalData';

export interface AuthSessionUser {
  id: string;
  email: string;
  full_name?: string;
  department?: string;
  role: UserRole;
  approval_status?: 'approved' | 'pending' | 'suspended';
  approved_by?: string;
  approved_at?: string | null;
  approval_notified_at?: string | null;
  permitted_sheet_count?: number;
}

export interface AuthDialogProps {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  currentUser: AuthSessionUser | null;
  onAuthSuccess: (user: AuthSessionUser) => void;
  onRequestLogout: () => void;
}

function getRoleLevelLabel(role: UserRole): string {
  if (role === 'admin') {
    return 'Level 3 · Admin';
  }
  if (role === 'staff') {
    return 'Level 2 · Staff';
  }
  return 'Level 1 · User';
}

export function AuthDialog({
  isOpen,
  onOpenChange,
  currentUser,
  onAuthSuccess,
  onRequestLogout,
}: AuthDialogProps) {
  const authFormId = useId();
  const [mode, setMode] = useState<'login' | 'signup'>('login');
  const [email, setEmail] = useState<string>('');
  const [password, setPassword] = useState<string>('');
  const [fullName, setFullName] = useState<string>('');
  const [department, setDepartment] = useState<string>('');
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [isCheckingStatus, setIsCheckingStatus] = useState<boolean>(false);
  const [justSignedUpUser, setJustSignedUpUser] =
    useState<AuthSessionUser | null>(null);
  const [statusBanner, setStatusBanner] = useState<
    { type: 'error' | 'success' | 'info'; message: string } | undefined
  >(undefined);

  const handleDialogOpenChange = (open: boolean) => {
    if (!open) {
      setJustSignedUpUser(null);
      setStatusBanner(undefined);
    }
    onOpenChange(open);
  };

  const isGuestSession =
    currentUser != null &&
    currentUser.email.startsWith('guest_') &&
    currentUser.email.includes('@guest.');
  const isSignedInAccount = currentUser != null && !isGuestSession;

  const handleGuestAccess = async () => {
    if (isSubmitting) return;
    setIsSubmitting(true);
    setStatusBanner(undefined);
    try {
      const response = await fetch('/api/auth/guest', {
        method: 'POST',
        credentials: 'include',
      });
      const payload = (await response.json().catch(() => ({}))) as {
        detail?: string;
        user?: AuthSessionUser;
      };
      if (!response.ok || !payload.user) {
        setStatusBanner({
          type: 'error',
          message: payload.detail ?? 'Guest login failed.',
        });
        return;
      }
      onAuthSuccess(payload.user);
      onOpenChange(false);
    } catch {
      setStatusBanner({
        type: 'error',
        message: 'Could not connect to authentication server.',
      });
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleCheckApprovalStatus = async () => {
    if (isCheckingStatus) return;
    setIsCheckingStatus(true);
    setStatusBanner(undefined);
    try {
      const response = await fetch('/api/auth/me', {
        credentials: 'include',
      });
      if (!response.ok) {
        const errPayload = (await response.json().catch(() => ({}))) as {
          detail?: string;
        };
        setStatusBanner({
          type: 'error',
          message:
            errPayload.detail ?? 'Could not refresh your approval status.',
        });
        return;
      }
      const profile = (await response.json()) as AuthSessionUser;
      onAuthSuccess(profile);
      setStatusBanner({
        type: profile.approval_status === 'approved' ? 'success' : 'info',
        message:
          profile.approval_status === 'approved'
            ? 'Your account has been approved! Your permitted Google Sheets are now active.'
            : 'Still pending Admin approval. You currently have Knowledge-Only access.',
      });
    } catch {
      setStatusBanner({
        type: 'error',
        message: 'Could not reach authentication server.',
      });
    } finally {
      setIsCheckingStatus(false);
    }
  };

  const handleSubmit = async () => {
    if (isSubmitting) return;
    const cleanEmail = email.trim().toLowerCase();
    const cleanFullName = fullName.trim();
    const cleanDepartment = department.trim();
    if (!cleanEmail || password.length < 8) {
      setStatusBanner({
        type: 'error',
        message: 'Enter a valid email and a password of at least 8 characters.',
      });
      return;
    }
    if (mode === 'signup' && (!cleanFullName || !cleanDepartment)) {
      setStatusBanner({
        type: 'error',
        message:
          'Please enter your Full Name and Department / Section so an Admin can verify your request.',
      });
      return;
    }

    setIsSubmitting(true);
    setStatusBanner(undefined);
    try {
      const endpoint =
        mode === 'login' ? '/api/auth/login' : '/api/auth/signup';
      const bodyPayload =
        mode === 'signup'
          ? {
            email: cleanEmail,
            password,
            full_name: cleanFullName,
            department: cleanDepartment,
          }
          : { email: cleanEmail, password };
      const response = await fetch(endpoint, {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(bodyPayload),
      });
      const payload = (await response.json().catch(() => ({}))) as {
        detail?: string;
        user?: AuthSessionUser;
      };
      if (!response.ok || !payload.user) {
        setStatusBanner({
          type: 'error',
          message:
            payload.detail ??
            `Authentication failed (HTTP ${response.status}).`,
        });
        return;
      }

      setPassword('');
      setFullName('');
      setDepartment('');
      onAuthSuccess(payload.user);
      if (
        mode === 'signup' &&
        payload.user.approval_status === 'pending'
      ) {
        setJustSignedUpUser(payload.user);
      } else {
        handleDialogOpenChange(false);
      }
    } catch {
      setStatusBanner({
        type: 'error',
        message: 'Could not reach authentication server.',
      });
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <Dialog
      isOpen={isOpen}
      onOpenChange={handleDialogOpenChange}
      width={480}
      maxHeight="90dvh"
      purpose={isSignedInAccount || justSignedUpUser != null ? 'info' : 'form'}>
      {justSignedUpUser ? (
        <Layout
          header={
            <DialogHeader
              title="Account Submitted for Approval"
              subtitle="Your registration is now being processed by a TRCLU Admin"
              onOpenChange={handleDialogOpenChange}
            />
          }
          content={
            <LayoutContent label="Registration confirmation details">
              <VStack gap={3} width="100%">
                <Banner
                  status="info"
                  title="Your account has been created and is waiting for Admin review. We will automatically notify you here as soon as it is approved."
                  collapsible={false}
                />

                <Card variant="muted" padding={4}>
                  <VStack gap={3} width="100%">
                    <HStack gap={2} vAlign="center" width="100%">
                      <Icon icon={ClockIcon} size="md" color="accent" />
                      <VStack gap={0.5}>
                        <Text type="label" weight="semibold">
                          {justSignedUpUser.full_name || justSignedUpUser.email}
                        </Text>
                        <Text type="supporting" color="secondary">
                          {[
                            justSignedUpUser.email,
                            justSignedUpUser.department || null,
                          ]
                            .filter(Boolean)
                            .join(' · ')}
                        </Text>
                      </VStack>
                    </HStack>

                    <HStack gap={1.5} vAlign="center">
                      <StatusDot variant="warning" label="Pending Admin Approval" />
                      <Text type="supporting" weight="semibold">
                        Pending Admin Approval · Knowledge-Only Mode
                      </Text>
                    </HStack>
                  </VStack>
                </Card>

                <Card variant="muted" padding={3}>
                  <VStack gap={1.5} width="100%">
                    <Text type="label" weight="semibold">
                      What happens next?
                    </Text>
                    <Text type="supporting" color="secondary">
                      1. A DOH-TRCLU Administrator will verify your details and assign
                      your role level and Google Sheet access.
                    </Text>
                    <Text type="supporting" color="secondary">
                      2. While waiting, you can already ask DOH-TRCLU policy, manual,
                      fee, and procedure questions in Knowledge-Only Mode.
                    </Text>
                    <Text type="supporting" color="secondary">
                      3. Once approved, HAMAKA will automatically notify you and
                      unlock your permitted Google Sheets.
                    </Text>
                  </VStack>
                </Card>
              </VStack>
            </LayoutContent>
          }
          footer={
            <LayoutFooter hasDivider>
              <HStack gap={2} hAlign="end" vAlign="center" width="100%">
                <Button
                  label="Continue in Knowledge-Only Mode"
                  variant="primary"
                  size="md"
                  icon={<Icon icon={CheckCircleIcon} size="sm" />}
                  onClick={() => handleDialogOpenChange(false)}
                />
              </HStack>
            </LayoutFooter>
          }
        />
      ) : isSignedInAccount && currentUser ? (
        <Layout
          header={
            <DialogHeader
              title="Account & Session"
              subtitle="You are currently signed in to the HAMAKA workspace"
              onOpenChange={onOpenChange}
            />
          }
          content={
            <LayoutContent label="Account session details">
              <VStack gap={3} width="100%">
                <Card variant="muted" padding={4}>
                  <VStack gap={3} width="100%">
                    <HStack gap={2} vAlign="center" width="100%">
                      <Icon icon={ShieldCheckIcon} size="md" color="accent" />
                      <VStack gap={0.5}>
                        <Text type="label" weight="semibold">
                          {currentUser.full_name || currentUser.email}
                        </Text>
                        <Text type="supporting" color="secondary">
                          {[
                            currentUser.full_name ? currentUser.email : null,
                            currentUser.department || null,
                            getRoleLevelLabel(currentUser.role),
                          ]
                            .filter(Boolean)
                            .join(' · ')}
                        </Text>
                      </VStack>
                    </HStack>

                    <HStack gap={1.5} vAlign="center">
                      <StatusDot
                        variant={
                          currentUser.approval_status === 'pending'
                            ? 'warning'
                            : 'success'
                        }
                        label={
                          currentUser.approval_status === 'pending'
                            ? 'Pending Admin Approval'
                            : 'Active Session'
                        }
                      />
                      <Text type="supporting" color="secondary">
                        {currentUser.approval_status === 'pending'
                          ? 'Pending Admin Approval · Knowledge-Only Mode (0 Google Sheets)'
                          : 'Active & Verified Session'}
                      </Text>
                    </HStack>
                  </VStack>
                </Card>

                {statusBanner ? (
                  <Banner
                    status={statusBanner.type}
                    title={statusBanner.message}
                    isDismissable
                    collapsible={false}
                    onDismiss={() => setStatusBanner(undefined)}
                  />
                ) : null}
              </VStack>
            </LayoutContent>
          }
          footer={
            <LayoutFooter hasDivider>
              <HStack gap={2} hAlign="between" vAlign="center" wrap="wrap" width="100%">
                {currentUser.approval_status === 'pending' ? (
                  <Button
                    label="Check Approval Status"
                    variant="secondary"
                    size="sm"
                    isLoading={isCheckingStatus}
                    icon={<Icon icon={ArrowPathIcon} size="sm" />}
                    onClick={() => {
                      void handleCheckApprovalStatus();
                    }}
                  />
                ) : (
                  <Text type="supporting" color="secondary">
                    Sheet permissions managed by Admin
                  </Text>
                )}
                <HStack gap={2} vAlign="center">
                  <Button
                    label="Close"
                    variant="ghost"
                    size="md"
                    onClick={() => onOpenChange(false)}
                  />
                  <Button
                    label="Sign Out"
                    variant="secondary"
                    size="md"
                    icon={<Icon icon={ArrowRightOnRectangleIcon} size="sm" />}
                    onClick={() => {
                      onOpenChange(false);
                      onRequestLogout();
                    }}
                  />
                </HStack>
              </HStack>
            </LayoutFooter>
          }
        />
      ) : (
        <Layout
          header={
            <DialogHeader
              title="HAMAKA Workspace Access"
              subtitle="Sign in to access role-filtered Google Sheets and consultation history"
              onOpenChange={onOpenChange}
              endContent={
                <ToggleButtonGroup
                  label="Select authentication mode"
                  type="single"
                  size="sm"
                  value={mode}
                  onChange={nextMode => {
                    if (nextMode === 'login' || nextMode === 'signup') {
                      setMode(nextMode);
                      setStatusBanner(undefined);
                    }
                  }}>
                  <ToggleButton value="login" label="Sign In">
                    Sign In
                  </ToggleButton>
                  <ToggleButton value="signup" label="Sign Up">
                    Sign Up
                  </ToggleButton>
                </ToggleButtonGroup>
              }
            />
          }
          content={
            <LayoutContent label="Authentication form">
              <form
                id={authFormId}
                onSubmit={e => {
                  e.preventDefault();
                  void handleSubmit();
                }}>
                <VStack gap={3} width="100%">
                  {mode === 'signup' ? (
                    <>
                      <TextInput
                        type="text"
                        label="Full Name"
                        value={fullName}
                        onChange={setFullName}
                        placeholder="e.g., Juan Dela Cruz"
                        startIcon={UserIcon}
                        autoComplete="name"
                        isRequired
                        width="100%"
                      />
                      <TextInput
                        type="text"
                        label="Department / Section"
                        value={department}
                        onChange={setDepartment}
                        placeholder="e.g., OPD, Residential, Pharmacy, Medical Records"
                        startIcon={BuildingOffice2Icon}
                        autoComplete="organization"
                        isRequired
                        width="100%"
                      />
                    </>
                  ) : null}
                  <TextInput
                    type="email"
                    label="Work Email"
                    value={email}
                    onChange={setEmail}
                    placeholder="clinician@hamaka.local"
                    startIcon={EnvelopeIcon}
                    autoComplete="email"
                    isRequired
                    width="100%"
                  />
                  <TextInput
                    type="password"
                    label="Password"
                    value={password}
                    onChange={setPassword}
                    placeholder="At least 8 characters"
                    startIcon={KeyIcon}
                    autoComplete={
                      mode === 'login' ? 'current-password' : 'new-password'
                    }
                    isRequired
                    width="100%"
                  />

                  {mode === 'signup' && !statusBanner ? (
                    <Banner
                      status="info"
                      title="New accounts start in Knowledge-Only mode (0 Google Sheets) until an Admin approves your account and assigns per-sheet permissions."
                      collapsible={false}
                    />
                  ) : null}

                  {statusBanner ? (
                    <Banner
                      status={statusBanner.type}
                      title={statusBanner.message}
                      isDismissable
                      collapsible={false}
                      onDismiss={() => setStatusBanner(undefined)}
                    />
                  ) : null}
                </VStack>
              </form>
            </LayoutContent>
          }
          footer={
            <LayoutFooter hasDivider>
              <HStack
                gap={2}
                hAlign={isGuestSession ? 'end' : 'between'}
                vAlign="center"
                wrap="wrap"
                width="100%">
                {!isGuestSession ? (
                  <Button
                    label="Guest Clinician"
                    variant="secondary"
                    size="sm"
                    isDisabled={isSubmitting}
                    onClick={() => {
                      void handleGuestAccess();
                    }}
                  />
                ) : null}
                <HStack gap={2} hAlign="end">
                  <Button
                    label="Cancel"
                    variant="ghost"
                    size="md"
                    onClick={() => onOpenChange(false)}
                  />
                  <Button
                    label={
                      mode === 'login' ? 'Sign In' : 'Create User Account'
                    }
                    variant="primary"
                    size="md"
                    type="submit"
                    form={authFormId}
                    isLoading={isSubmitting}
                  />
                </HStack>
              </HStack>
            </LayoutFooter>
          }
        />
      )}
    </Dialog>
  );
}
