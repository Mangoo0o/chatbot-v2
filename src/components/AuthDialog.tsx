import {useState} from 'react';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {VStack, HStack} from '@astryxdesign/core/Layout';
import {Card} from '@astryxdesign/core/Card';
import {Text} from '@astryxdesign/core/Text';
import {TextInput} from '@astryxdesign/core/TextInput';
import {Button} from '@astryxdesign/core/Button';
import {Banner} from '@astryxdesign/core/Banner';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {
  ToggleButton,
  ToggleButtonGroup,
} from '@astryxdesign/core/ToggleButton';
import {Icon} from '@astryxdesign/core/Icon';
import {
  EnvelopeIcon,
  KeyIcon,
  ArrowRightOnRectangleIcon,
  ShieldCheckIcon,
} from '@heroicons/react/24/outline';
import type {UserRole} from '../data/clinicalData';

export interface AuthSessionUser {
  id: string;
  email: string;
  role: UserRole;
  approval_status?: 'approved' | 'pending';
}

export interface AuthDialogProps {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  currentUser: AuthSessionUser | null;
  onAuthSuccess: (user: AuthSessionUser) => void;
  onLogout: () => Promise<void>;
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
  onLogout,
}: AuthDialogProps) {
  const [mode, setMode] = useState<'login' | 'signup'>('login');
  const [email, setEmail] = useState<string>('');
  const [password, setPassword] = useState<string>('');
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [isConfirmingSignOut, setIsConfirmingSignOut] =
    useState<boolean>(false);
  const [statusBanner, setStatusBanner] = useState<
    {type: 'error' | 'success'; message: string} | undefined
  >(undefined);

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

  const handleSubmit = async () => {
    if (isSubmitting) return;
    const cleanEmail = email.trim().toLowerCase();
    if (!cleanEmail || password.length < 8) {
      setStatusBanner({
        type: 'error',
        message: 'Enter a valid email and a password of at least 8 characters.',
      });
      return;
    }

    setIsSubmitting(true);
    setStatusBanner(undefined);
    try {
      const endpoint =
        mode === 'login' ? '/api/auth/login' : '/api/auth/signup';
      const response = await fetch(endpoint, {
        method: 'POST',
        credentials: 'include',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({email: cleanEmail, password}),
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
      onAuthSuccess(payload.user);
      onOpenChange(false);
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
      onOpenChange={open => {
        if (!open) {
          setIsConfirmingSignOut(false);
        }
        onOpenChange(open);
      }}
      width={460}
      purpose={isSignedInAccount ? 'info' : 'form'}>
      {isSignedInAccount && currentUser ? (
        <VStack gap={4}>
          <DialogHeader
            title={isConfirmingSignOut ? 'Sign out of HAMAKA?' : 'Account & Session'}
            subtitle={
              isConfirmingSignOut
                ? 'You will need to sign in again to access role-filtered sheets and history'
                : 'You are currently signed in to the HAMAKA workspace'
            }
            onOpenChange={open => {
              if (!open) {
                setIsConfirmingSignOut(false);
              }
              onOpenChange(open);
            }}
          />

          <Card variant="muted" padding={4}>
            <VStack gap={3} width="100%">
              <HStack gap={2} vAlign="center" width="100%">
                <Icon icon={ShieldCheckIcon} size="md" color="accent" />
                <VStack gap={0.5}>
                  <Text type="label" weight="semibold">
                    {currentUser.email}
                  </Text>
                  <Text type="supporting" color="secondary">
                    {getRoleLevelLabel(currentUser.role)}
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
                    ? 'Pending Admin Approval'
                    : 'Active & Verified Session'}
                </Text>
              </HStack>
            </VStack>
          </Card>

          {isConfirmingSignOut ? (
            <HStack gap={2} hAlign="end" vAlign="center" width="100%">
              <Button
                label="Cancel"
                variant="ghost"
                size="md"
                isDisabled={isSubmitting}
                onClick={() => setIsConfirmingSignOut(false)}
              />
              <Button
                label="Confirm Sign Out"
                variant="destructive"
                size="md"
                isLoading={isSubmitting}
                icon={<Icon icon={ArrowRightOnRectangleIcon} size="sm" />}
                onClick={async () => {
                  setIsSubmitting(true);
                  try {
                    await onLogout();
                  } finally {
                    setIsSubmitting(false);
                    setIsConfirmingSignOut(false);
                  }
                }}
              />
            </HStack>
          ) : (
            <HStack gap={2} hAlign="end" vAlign="center" width="100%">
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
                onClick={() => setIsConfirmingSignOut(true)}
              />
            </HStack>
          )}
        </VStack>
      ) : (
        <VStack gap={4}>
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

          <form
            onSubmit={e => {
              e.preventDefault();
              void handleSubmit();
            }}>
            <VStack gap={3}>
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

              {statusBanner ? (
                <Banner
                  status={statusBanner.type}
                  title={statusBanner.message}
                  isDismissable
                  collapsible={false}
                  onDismiss={() => setStatusBanner(undefined)}
                />
              ) : null}

              <HStack
                gap={2}
                hAlign={isGuestSession ? 'end' : 'between'}
                vAlign="center"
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
                    isLoading={isSubmitting}
                  />
                </HStack>
              </HStack>
            </VStack>
          </form>
        </VStack>
      )}
    </Dialog>
  );
}
