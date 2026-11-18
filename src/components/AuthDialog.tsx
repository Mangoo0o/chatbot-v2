import {useState} from 'react';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {VStack, HStack} from '@astryxdesign/core/Layout';
import {Card} from '@astryxdesign/core/Card';
import {Text} from '@astryxdesign/core/Text';
import {TextInput} from '@astryxdesign/core/TextInput';
import {Button} from '@astryxdesign/core/Button';
import {Banner} from '@astryxdesign/core/Banner';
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
}

export interface AuthDialogProps {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  currentUser: AuthSessionUser | null;
  onAuthSuccess: (user: AuthSessionUser) => void;
  onLogout: () => Promise<void>;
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
  const [statusBanner, setStatusBanner] = useState<
    {type: 'error' | 'success'; message: string} | undefined
  >(undefined);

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
          message: payload.detail ?? `Authentication failed (HTTP ${response.status}).`,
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
      onOpenChange={onOpenChange}
      width={460}
      purpose="form">
      <VStack gap={4}>
        <DialogHeader
          title="MedAxis Workspace Access"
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

        {currentUser ? (
          <Card variant="muted" padding={3}>
            <HStack gap={2} hAlign="between" vAlign="center" width="100%">
              <HStack gap={2} vAlign="center">
                <Icon icon={ShieldCheckIcon} size="sm" color="accent" />
                <VStack gap={0.5}>
                  <Text type="label" weight="semibold">
                    {currentUser.email}
                  </Text>
                  <Text type="supporting" color="secondary">
                    {`Active Role: ${currentUser.role.toUpperCase()}`}
                  </Text>
                </VStack>
              </HStack>
              <Button
                label="Sign Out"
                variant="secondary"
                size="sm"
                icon={<Icon icon={ArrowRightOnRectangleIcon} size="sm" />}
                onClick={() => {
                  void onLogout();
                }}
              />
            </HStack>
          </Card>
        ) : null}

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
              placeholder="clinician@medaxis.local"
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
              autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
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

            <HStack gap={2} hAlign="between" vAlign="center" width="100%">
              <Button
                label="Guest Clinician"
                variant="secondary"
                size="sm"
                isDisabled={isSubmitting}
                onClick={() => {
                  void handleGuestAccess();
                }}
              />
              <HStack gap={2} hAlign="end">
                <Button
                  label="Cancel"
                  variant="ghost"
                  size="md"
                  onClick={() => onOpenChange(false)}
                />
                <Button
                  label={mode === 'login' ? 'Sign In' : 'Create User Account'}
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
    </Dialog>
  );
}
