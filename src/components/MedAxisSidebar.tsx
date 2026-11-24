import {useEffect, useRef, useState} from 'react';
import {
  SideNav,
  SideNavHeading,
  SideNavSection,
  SideNavItem,
  SideNavCollapseButton,
} from '@astryxdesign/core/SideNav';
import {IconButton} from '@astryxdesign/core/IconButton';
import {Avatar} from '@astryxdesign/core/Avatar';
import {MoreMenu} from '@astryxdesign/core/MoreMenu';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {Divider} from '@astryxdesign/core/Divider';
import {
  AcademicCapIcon,
  PencilSquareIcon,
  Cog6ToothIcon,
  UserCircleIcon,
  UsersIcon,
  DocumentTextIcon,
} from '@heroicons/react/24/outline';
import type {
  ClinicalMode,
  ClinicalThread,
  UserRole,
} from '../data/clinicalData';
import type {AuthSessionUser} from './AuthDialog';

export interface MedAxisSidebarProps {
  role: UserRole;
  currentUser: AuthSessionUser | null;
  connectedSheetCount: number;
  threads: ClinicalThread[];
  activeThreadId: string | null;
  isZeroStateLanding: boolean;
  clinicalMode: ClinicalMode;
  isUserManagementActive?: boolean;
  isKnowledgeMemoryActive?: boolean;
  pendingUserCount?: number;
  knowledgeCount?: number;
  onStartNewChat: () => void;
  onOpenSettings: () => void;
  onOpenAuth: () => void;
  onSelectProtocols: () => void;
  onOpenUserManagement?: () => void;
  onOpenKnowledgeMemory?: () => void;
  onSelectThread: (threadId: string) => void;
  onTogglePinThread: (threadId: string) => void;
  onDeleteThread: (threadId: string) => void;
}

export function MedAxisSidebar({
  role,
  currentUser,
  threads,
  activeThreadId,
  isZeroStateLanding,
  clinicalMode,
  isUserManagementActive = false,
  isKnowledgeMemoryActive = false,
  pendingUserCount = 0,
  knowledgeCount = 0,
  onStartNewChat,
  onOpenSettings,
  onOpenAuth,
  onOpenUserManagement,
  onOpenKnowledgeMemory,
  onSelectThread,
  onTogglePinThread,
  onDeleteThread,
}: MedAxisSidebarProps) {
  const [isCollapsed, setIsCollapsed] = useState<boolean>(false);
  const sideNavRef = useRef<HTMLElement | null>(null);
  const pinnedThreads = threads.filter(thread => thread.isPinned);

  useEffect(() => {
    const navEl = sideNavRef.current;
    if (!isCollapsed || !navEl) {
      return;
    }
    navEl.style.cursor = 'e-resize';
    const handleRailClick = (event: MouseEvent) => {
      const target = event.target as HTMLElement | null;
      if (!target) {
        return;
      }
      const interactive = target.closest(
        'button, a, [role="button"], [role="menuitem"], input, select, textarea',
      );
      if (interactive) {
        return;
      }
      setIsCollapsed(false);
    };
    navEl.addEventListener('click', handleRailClick);
    return () => {
      navEl.style.cursor = '';
      navEl.removeEventListener('click', handleRailClick);
    };
  }, [isCollapsed]);

  const brandAvatar = (
    <Avatar
      src="/static/hamaka-logo.png"
      name="HAMAKA"
      alt="HAMAKA"
      size={24}
      shape="square"
      tooltip={false}
    />
  );

  return (
    <SideNav
      ref={sideNavRef}
      collapsible={{
        isCollapsed,
        onCollapsedChange: setIsCollapsed,
        hasButton: false,
      }}
      header={
        isCollapsed ? (
          <IconButton
            label="Expand sidebar"
            tooltip="Expand sidebar"
            variant="ghost"
            size="md"
            icon={brandAvatar}
            onClick={() => setIsCollapsed(false)}
          />
        ) : (
          <SideNavHeading
            heading="HAMAKA"
            icon={brandAvatar}
            headerEndContent={<SideNavCollapseButton size="sm" />}
          />
        )
      }
      footer={
        <SideNavSection title="Operator Account" isHeaderHidden>
          <SideNavItem
            label={currentUser ? currentUser.email : 'Sign In Required'}
            icon={UserCircleIcon}
            onClick={onOpenAuth}
            endContent={
              <StatusDot
                variant={
                  !currentUser
                    ? 'neutral'
                    : role === 'admin'
                      ? 'accent'
                      : 'success'
                }
                label={
                  !currentUser
                    ? 'Signed Out'
                    : role === 'admin'
                      ? 'Admin'
                      : role === 'staff'
                        ? 'Staff'
                        : 'User'
                }
              />
            }
          />
          <SideNavItem
            label="Settings & Sheet Links"
            icon={Cog6ToothIcon}
            onClick={onOpenSettings}
          />
        </SideNavSection>
      }>
      <SideNavSection title="Primary Navigation" isHeaderHidden>
        <SideNavItem
          label="New chat"
          icon={PencilSquareIcon}
          isSelected={
            !isUserManagementActive &&
            !isKnowledgeMemoryActive &&
            isZeroStateLanding &&
            clinicalMode === 'consult'
          }
          onClick={onStartNewChat}
        />
        {role === 'admin' ? (
          <>
            <SideNavItem
              label={
                pendingUserCount > 0
                  ? `User Management (${pendingUserCount})`
                  : 'User Management'
              }
              icon={UsersIcon}
              isSelected={isUserManagementActive}
              onClick={onOpenUserManagement}
              endContent={
                pendingUserCount > 0 ? (
                  <StatusDot
                    variant="warning"
                    label={`${pendingUserCount} pending user approval(s)`}
                  />
                ) : undefined
              }
            />
            <SideNavItem
              label={
                knowledgeCount > 0
                  ? `HAMAKA Memory (${knowledgeCount})`
                  : 'HAMAKA Memory'
              }
              icon={AcademicCapIcon}
              isSelected={isKnowledgeMemoryActive}
              onClick={onOpenKnowledgeMemory}
            />
          </>
        ) : null}
      </SideNavSection>

      {pinnedThreads.length > 0 ? (
        <>
          <Divider />
          <SideNavSection title="Pinned">
            {pinnedThreads.map(thread => (
              <SideNavItem
                key={`pinned-${thread.id}`}
                label={thread.title}
                icon={DocumentTextIcon}
                isSelected={
                  !isUserManagementActive &&
                  !isKnowledgeMemoryActive &&
                  activeThreadId === thread.id
                }
                onClick={() => onSelectThread(thread.id)}
                actions={
                  <MoreMenu
                    size="sm"
                    label={`Pinned options for ${thread.title}`}
                    items={[
                      {
                        label: 'Unpin',
                        onClick: () => onTogglePinThread(thread.id),
                      },
                    ]}
                  />
                }
              />
            ))}
          </SideNavSection>
        </>
      ) : null}

      <Divider />

      <SideNavSection title="Recent Consultations">
        {threads.length === 0 ? (
          <SideNavItem label="No consultations yet" isDisabled />
        ) : (
          threads.map(thread => (
            <SideNavItem
              key={thread.id}
              label={thread.title}
              isSelected={
                !isUserManagementActive &&
                !isKnowledgeMemoryActive &&
                activeThreadId === thread.id
              }
              onClick={() => onSelectThread(thread.id)}
              endContent={
                <StatusDot variant={thread.status} label={thread.statusLabel} />
              }
              actions={
                <MoreMenu
                  size="sm"
                  label={`Options for ${thread.title}`}
                  items={[
                    {
                      label: thread.isPinned ? 'Unpin' : 'Pin',
                      onClick: () => onTogglePinThread(thread.id),
                    },
                    {
                      label: 'Delete thread',
                      onClick: () => onDeleteThread(thread.id),
                    },
                  ]}
                />
              }
            />
          ))
        )}
      </SideNavSection>
    </SideNav>
  );
}
