import {
  SideNav,
  SideNavHeading,
  SideNavSection,
  SideNavItem,
} from '@astryxdesign/core/SideNav';
import {Avatar} from '@astryxdesign/core/Avatar';
import {MoreMenu} from '@astryxdesign/core/MoreMenu';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {Divider} from '@astryxdesign/core/Divider';
import {
  PencilSquareIcon,
  TableCellsIcon,
  BookOpenIcon,
  ShieldCheckIcon,
  Cog6ToothIcon,
  UserCircleIcon,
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
  onStartNewChat: () => void;
  onOpenSettings: () => void;
  onOpenAuth: () => void;
  onSelectProtocols: () => void;
  onSelectThread: (threadId: string) => void;
  onTogglePinThread: (threadId: string) => void;
  onDeleteThread: (threadId: string) => void;
}

export function MedAxisSidebar({
  role,
  currentUser,
  connectedSheetCount,
  threads,
  activeThreadId,
  isZeroStateLanding,
  clinicalMode,
  onStartNewChat,
  onOpenSettings,
  onOpenAuth,
  onSelectProtocols,
  onSelectThread,
  onTogglePinThread,
  onDeleteThread,
}: MedAxisSidebarProps) {
  const pinnedThreads = threads.filter(thread => thread.isPinned);

  return (
    <SideNav
      collapsible
      resizable={{
        defaultWidth: 268,
        minWidth: 220,
        maxWidth: 360,
        autoSaveId: 'hamaka-gemini-sidenav',
      }}
      header={
        <SideNavHeading
          heading="HAMAKA"
          icon={
            <Avatar
              src="/static/hamaka-logo.png"
              name="HAMAKA"
              alt="HAMAKA"
              size={24}
              shape="square"
              tooltip={false}
            />
          }
        />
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
          isSelected={isZeroStateLanding && clinicalMode === 'consult'}
          onClick={onStartNewChat}
        />
        <SideNavItem
          label={`Sheet Link Registry (${connectedSheetCount})`}
          icon={TableCellsIcon}
          onClick={onOpenSettings}
        />
        <SideNavItem
          label="Sheet Audit & Protocols"
          icon={BookOpenIcon}
          isSelected={isZeroStateLanding && clinicalMode === 'protocol'}
          onClick={onSelectProtocols}
        />
        <SideNavItem
          label={
            currentUser
              ? `Access: ${role === 'admin' ? 'Admin' : 'User'}`
              : 'Access: Sign In'
          }
          icon={ShieldCheckIcon}
          onClick={onOpenAuth}
        />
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
                isSelected={activeThreadId === thread.id}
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
              isSelected={activeThreadId === thread.id}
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
