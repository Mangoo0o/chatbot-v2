import {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import {AppShell} from '@astryxdesign/core/AppShell';
import {useAnnounce} from '@astryxdesign/core/hooks';
import {
  Layout,
  LayoutContent,
  LayoutHeader,
  LayoutPanel,
  VStack,
  HStack,
} from '@astryxdesign/core/Layout';
import {Text, Heading} from '@astryxdesign/core/Text';
import {
  ChatComposer,
  ChatComposerDrawer,
  ChatComposerInput,
  ChatDictationButton,
  useChatDictation,
  type ChatComposerInputHandle,
  type ChatComposerTrigger,
} from '@astryxdesign/core/Chat';
import {
  createStaticSource,
  TypeaheadItem,
  type SearchableItem,
} from '@astryxdesign/core/Typeahead';
import {DropdownMenu, DropdownMenuItem} from '@astryxdesign/core/DropdownMenu';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {Banner} from '@astryxdesign/core/Banner';
import {Card} from '@astryxdesign/core/Card';
import {Token} from '@astryxdesign/core/Token';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {Button} from '@astryxdesign/core/Button';
import {IconButton} from '@astryxdesign/core/IconButton';
import {Icon} from '@astryxdesign/core/Icon';
import {Divider} from '@astryxdesign/core/Divider';
import {Section} from '@astryxdesign/core/Section';
import {Markdown} from '@astryxdesign/core/Markdown';
import {
  SparklesIcon,
  PlusIcon,
  PencilSquareIcon,
  TableCellsIcon,
  UserCircleIcon,
  BeakerIcon,
  ArrowPathIcon,
  XMarkIcon,
  LinkIcon,
  SunIcon,
  MoonIcon,
  CheckCircleIcon,
  ShieldCheckIcon,
} from '@heroicons/react/24/outline';
import {
  MODE_SUGGESTIONS,
  MODEL_TIER_CONFIG,
  THINKING_LEVEL_CONFIG,
  SLASH_COMMAND_ITEMS,
  extractGidFromUrl,
  extractSpreadsheetIdFromUrl,
  fetchLiveGoogleSheetTab,
  queryLiveWorkbooksLocally,
  toMentionKey,
  toSafeGoogleSheetUrl,
  type AnswerStyle,
  type ChatTurn,
  type ClinicalMode,
  type ClinicalThread,
  type GoogleSheetWorkbookConfig,
  type ModelTier,
  type ThinkingLevel,
  type UserRole,
} from './data/clinicalData';
import {useFeedbackRatings} from './hooks/useFeedbackRatings';
import {MedAxisSidebar} from './components/MedAxisSidebar';
import {GovernanceDialog} from './components/GovernanceDialog';
import {AuthDialog, type AuthSessionUser} from './components/AuthDialog';
import {ChatThreadView} from './components/ChatThreadView';
import {
  UserManagementView,
  type ManagedUserAccount,
} from './components/UserManagementView';
import {KnowledgeMemoryView} from './components/KnowledgeMemoryView';
import {
  TeachCorrectionDialog,
  type TeachCorrectionDraft,
} from './components/TeachCorrectionDialog';
import {ConfirmDialog} from './components/ConfirmDialog';

const slashCommandTrigger: ChatComposerTrigger = {
  character: '/',
  menuLabel: 'Available HAMAKA slash commands',
  searchSource: createStaticSource(SLASH_COMMAND_ITEMS, {
    keywords: item =>
      (item.auxiliaryData as {keywords?: string[]; category?: string})
        ?.keywords ?? [],
  }),
  renderItem: item => {
    const aux = item.auxiliaryData as {category?: string; description?: string};
    return (
      <TypeaheadItem
        item={{...item, label: `/${item.label}`}}
        description={
          aux?.category
            ? `[${aux.category}] ${aux.description ?? ''}`
            : aux?.description
        }
      />
    );
  },
  onSelect: item => ({
    value: `/${item.label}`,
    label: `/${item.label}`,
    variant: 'teal',
  }),
};

export type ThemeMode = 'light' | 'dark';

export interface AppProps {
  themeMode?: ThemeMode;
  onToggleThemeMode?: () => void;
}

export default function App({
  themeMode = 'dark',
  onToggleThemeMode,
}: AppProps = {}) {
  const [currentUser, setCurrentUser] = useState<AuthSessionUser | null>(null);
  const [authChecked, setAuthChecked] = useState<boolean>(false);
  const [isAuthOpen, setIsAuthOpen] = useState<boolean>(false);
  const [modelTier] = useState<ModelTier>('auto');
  const [thinkingLevel, setThinkingLevel] = useState<ThinkingLevel>('low');
  const [answerStyle, setAnswerStyle] = useState<AnswerStyle>('concise');
  const [clinicalMode, setClinicalMode] = useState<ClinicalMode>('consult');
  const [workbooks, setWorkbooks] = useState<GoogleSheetWorkbookConfig[]>([]);
  const [threads, setThreads] = useState<ClinicalThread[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [draftValue, setDraftValue] = useState<string>('');
  const [contextTokens, setContextTokens] = useState<string[]>([]);
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [thinkingLabel, setThinkingLabel] = useState<string | null>(null);
  const [isSyncingSheet, setIsSyncingSheet] = useState<boolean>(false);
  const [isSettingsOpen, setIsSettingsOpen] = useState<boolean>(false);
  const [isUserManagementOpen, setIsUserManagementOpen] =
    useState<boolean>(false);
  const [isKnowledgeMemoryOpen, setIsKnowledgeMemoryOpen] =
    useState<boolean>(false);
  const [pendingUserCount, setPendingUserCount] = useState<number>(0);
  const [knowledgeCount, setKnowledgeCount] = useState<number>(0);
  const [knowledgeRefreshToken, setKnowledgeRefreshToken] = useState<number>(0);
  const [teachDraft, setTeachDraft] = useState<TeachCorrectionDraft | null>(
    null,
  );
  const [threadPendingDelete, setThreadPendingDelete] =
    useState<ClinicalThread | null>(null);
  const [isLogoutConfirmOpen, setIsLogoutConfirmOpen] =
    useState<boolean>(false);
  const [isLoggingOut, setIsLoggingOut] = useState<boolean>(false);
  const [isCheckingApproval, setIsCheckingApproval] = useState<boolean>(false);
  const [pendingCheckNote, setPendingCheckNote] = useState<string | null>(null);
  const [ackedApprovalIds, setAckedApprovalIds] = useState<string[]>([]);
  const [isAckingApproval, setIsAckingApproval] = useState<boolean>(false);
  const [workbookPendingRemove, setWorkbookPendingRemove] =
    useState<GoogleSheetWorkbookConfig | null>(null);
  const [isMobileViewport, setIsMobileViewport] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth < 768 : false,
  );
  const [activeMonograph, setActiveMonograph] = useState<
    ChatTurn['sheetCitation'] | null
  >(null);

  const composerInputRef = useRef<ChatComposerInputHandle>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const syncTimerRef = useRef<number | null>(null);
  const activeThreadIdRef = useRef<string | null>(null);
  const previousUserIdRef = useRef<string | null>(null);
  const isSubmittingRef = useRef<boolean>(false);
  const dictation = useChatDictation({inputRef: composerInputRef});

  useEffect(() => {
    activeThreadIdRef.current = activeThreadId;
  }, [activeThreadId]);

  const role: UserRole = currentUser?.role ?? 'user';
  const announce = useAnnounce();
  const handleRefreshKnowledge = useCallback(() => {
    setKnowledgeRefreshToken(prev => prev + 1);
  }, []);
  const {pendingRatingIds, rateAssistantTurn, cancelAllRatings} =
    useFeedbackRatings({
      currentUserId: currentUser?.id ?? null,
      role,
      isKnowledgeMemoryOpen,
      threads,
      setThreads,
      onRefreshKnowledge: handleRefreshKnowledge,
      announce,
    });

  const cancelInFlightOperations = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
  };

  useEffect(() => {
    const mediaQuery = window.matchMedia('(max-width: 767px)');
    const handleResize = (event: MediaQueryListEvent) => {
      setIsMobileViewport(event.matches);
    };
    setIsMobileViewport(mediaQuery.matches);
    mediaQuery.addEventListener('change', handleResize);
    return () => {
      mediaQuery.removeEventListener('change', handleResize);
      cancelInFlightOperations();
      if (syncTimerRef.current != null) {
        window.clearTimeout(syncTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const checkSession = async () => {
      try {
        const res = await fetch('/api/auth/session', {
          method: 'POST',
          credentials: 'include',
          signal: controller.signal,
        });
        if (res.ok) {
          const data = (await res.json()) as {user: AuthSessionUser};
          setCurrentUser(data.user);
        } else {
          setCurrentUser(null);
        }
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          setCurrentUser(null);
        }
      } finally {
        if (!controller.signal.aborted) {
          setAuthChecked(true);
        }
      }
    };
    void checkSession();
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!authChecked) {
      return;
    }

    const nextUserId = currentUser?.id ?? null;
    if (previousUserIdRef.current !== nextUserId) {
      const hadPreviousUser = previousUserIdRef.current !== null;
      previousUserIdRef.current = nextUserId;
      if (hadPreviousUser || nextUserId === null) {
        setActiveThreadId(null);
        setActiveMonograph(null);
        setIsUserManagementOpen(false);
        setIsKnowledgeMemoryOpen(false);
        setTeachDraft(null);
        cancelInFlightOperations();
      }
    }

    if (!currentUser) {
      setThreads([]);
      setWorkbooks([]);
      setActiveThreadId(null);
      setActiveMonograph(null);
      setIsUserManagementOpen(false);
      setIsKnowledgeMemoryOpen(false);
      setTeachDraft(null);
      setPendingUserCount(0);
      setKnowledgeCount(0);
      return;
    }

    if (currentUser.role !== 'admin') {
      setIsUserManagementOpen(false);
      setIsKnowledgeMemoryOpen(false);
      setTeachDraft(null);
      setPendingUserCount(0);
      setKnowledgeCount(0);
    }

    const controller = new AbortController();
    const loadWorkspaceData = async () => {
      const sheetsEndpoint =
        currentUser.role === 'admin'
          ? '/api/admin/sheets/links'
          : '/api/chat/sheets';
      try {
        const [sheetsRes, threadsRes] = await Promise.all([
          fetch(sheetsEndpoint, {
            credentials: 'include',
            signal: controller.signal,
          }),
          fetch('/api/chat/threads', {
            credentials: 'include',
            signal: controller.signal,
          }),
        ]);
        if (controller.signal.aborted) {
          return;
        }
        if (currentUser.role === 'admin') {
          void fetch('/api/admin/users', {
            credentials: 'include',
            signal: controller.signal,
          })
            .then(async res => {
              if (!res.ok || controller.signal.aborted) {
                return;
              }
              const data = (await res.json()) as {
                users?: ManagedUserAccount[];
              };
              if (!controller.signal.aborted && Array.isArray(data.users)) {
                setPendingUserCount(
                  data.users.filter(u => u.approval_status === 'pending')
                    .length,
                );
              }
            })
            .catch(() => {
              // Ignore transient errors
            });

          void fetch('/api/admin/knowledge', {
            credentials: 'include',
            signal: controller.signal,
          })
            .then(async res => {
              if (!res.ok || controller.signal.aborted) {
                return;
              }
              const data = (await res.json()) as {
                summary?: {active?: number};
              };
              if (
                !controller.signal.aborted &&
                typeof data.summary?.active === 'number'
              ) {
                setKnowledgeCount(data.summary.active);
              }
            })
            .catch(() => {
              // Ignore transient errors
            });
        }
        if (threadsRes.ok) {
          const threadsData = (await threadsRes.json()) as {
            threads?: ClinicalThread[];
          };
          if (Array.isArray(threadsData.threads)) {
            const incomingThreads = threadsData.threads;
            setThreads(prev => {
              const currentActiveId = activeThreadIdRef.current;
              const activeStreaming = prev.find(t => t.id === currentActiveId);
              if (
                activeStreaming &&
                !incomingThreads.some(t => t.id === activeStreaming.id)
              ) {
                return [activeStreaming, ...incomingThreads];
              }
              if (activeStreaming) {
                return incomingThreads.map(t =>
                  t.id === activeStreaming.id &&
                  activeStreaming.messages.length >= t.messages.length
                    ? activeStreaming
                    : t,
                );
              }
              return incomingThreads;
            });
          }
        }
        if (sheetsRes.ok) {
          const sheetsData = (await sheetsRes.json()) as {
            workbooks?: GoogleSheetWorkbookConfig[];
          };
          if (Array.isArray(sheetsData.workbooks)) {
            setWorkbooks(sheetsData.workbooks);
          }
        }
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          setThreads([]);
        }
      }
    };

    void loadWorkspaceData();
    return () => controller.abort();
  }, [authChecked, currentUser]);

  const composerTriggers = useMemo<ChatComposerTrigger[]>(() => {
    const getAccessBadge = (wb: GoogleSheetWorkbookConfig): string => {
      if (role === 'admin') {
        return 'Full Access';
      }
      const names = wb.canViewNames !== false;
      const other = wb.canViewOtherInfo !== false;
      if (names && other) {
        return 'Full Access';
      }
      if (other) {
        return 'Other Info Only';
      }
      if (names) {
        return 'Names Only';
      }
      return 'Restricted';
    };

    const mentionItems: SearchableItem<{roleScope: string; rows: string}>[] =
      workbooks.map(wb => ({
        id: wb.mentionKey,
        label: wb.mentionKey,
        auxiliaryData: {
          roleScope: `${wb.workbookTitle} · ${getAccessBadge(wb)} · ${wb.tabsSummary}`,
          rows: `${wb.rowCount} rows`,
        },
      }));

    const sheetConnectorTrigger: ChatComposerTrigger = {
      character: '@',
      searchSource: createStaticSource(mentionItems),
      renderItem: item => (
        <TypeaheadItem
          item={item}
          description={
            (item.auxiliaryData as {roleScope: string; rows: string})?.roleScope
          }
        />
      ),
      onSelect: item => ({
        value: `@${item.id}`,
        label: `@${item.label}`,
        variant: 'blue',
      }),
    };

    return [sheetConnectorTrigger, slashCommandTrigger];
  }, [workbooks, role]);

  const activeThread =
    threads.find(thread => thread.id === activeThreadId) ?? null;
  const isZeroStateLanding =
    activeThread == null || activeThread.messages.length === 0;

  const activeSuggestions = useMemo(() => {
    if (role === 'admin') {
      return MODE_SUGGESTIONS[clinicalMode];
    }
    if (workbooks.length === 0) {
      return [
        {
          id: 'kb-pricelist',
          label: 'View the official DOH-TRCLU 2026 pricelist & discount tiers',
          prompt: 'Show the DOH-TRCLU 2026 official pricelist and MAIFIP discount tiers.',
          iconName: 'protocol' as const,
        },
        {
          id: 'kb-terminology',
          label: 'Explain Patients vs. Clients and the 14 TRC institutional databases',
          prompt: 'Explain the official difference between Patients and Clients in TRC and how the 14 databases connect.',
          iconName: 'triage' as const,
        },
        {
          id: 'kb-discharge',
          label: 'List the 7 official TRC discharge classifications and Citizen’s Charter',
          prompt: 'List the 7 official discharge classifications in TRC.',
          iconName: 'shield' as const,
        },
      ];
    }
    const firstMention = `@${workbooks[0].mentionKey}`;
    const hasOtherInfo = workbooks.some(wb => wb.canViewOtherInfo !== false);
    const hasNames = workbooks.some(wb => wb.canViewNames !== false);
    if (!hasOtherInfo && hasNames) {
      return [
        {
          id: 'roster-count',
          label: `Count total unique names listed in ${firstMention} (Names-Only roster)`,
          prompt: `How many unique names are listed in ${firstMention}?`,
          iconName: 'sheet' as const,
        },
        {
          id: 'roster-sample',
          label: `List the first 10 names on the ${firstMention} roster`,
          prompt: `List the first 10 names in ${firstMention}.`,
          iconName: 'triage' as const,
        },
        {
          id: 'my-access',
          label: 'Check which Google Sheets and permissions are enabled for my account',
          prompt: 'What sheets do I have access to?',
          iconName: 'shield' as const,
        },
      ];
    }
    if (hasOtherInfo && !hasNames) {
      return [
        {
          id: 'anon-dashboard',
          label: `Generate an aggregate demographics & trends dashboard for ${firstMention}`,
          prompt: `Make a dashboard for ${firstMention}`,
          iconName: 'sheet' as const,
        },
        {
          id: 'anon-summary',
          label: 'Summarize active counts & breakdowns across my permitted sheets (Other Info Only)',
          prompt: 'Summarize active counts and sex/status breakdowns across my permitted Google Sheets.',
          iconName: 'triage' as const,
        },
        {
          id: 'my-access',
          label: 'Check which Google Sheets and permissions are enabled for my account',
          prompt: 'What sheets do I have access to?',
          iconName: 'shield' as const,
        },
      ];
    }
    return [
      {
        id: 'user-dashboard',
        label: `Generate a live dashboard for ${firstMention}`,
        prompt: `Make a dashboard for ${firstMention}`,
        iconName: 'sheet' as const,
      },
      {
        id: 'user-summary',
        label: 'Summarize active counts, tabs, and breakdowns across my permitted sheets',
        prompt: 'Summarize all my permitted Google Sheets, their tabs, and active counts.',
        iconName: 'triage' as const,
      },
      {
        id: 'my-access',
        label: 'Check which Google Sheets and permissions are enabled for my account',
        prompt: 'What sheets do I have access to?',
        iconName: 'shield' as const,
      },
    ];
  }, [role, workbooks, clinicalMode]);
  const totalLiveRows = workbooks.reduce(
    (sum, wb) => sum + (Number(wb.rowCount) || 0),
    0,
  );
  const lastSyncText =
    workbooks.length > 0
      ? `Synced (${totalLiveRows} rows)`
      : 'Connect Google Sheets';
  const isGuestAccount =
    currentUser != null &&
    currentUser.email.startsWith('guest_') &&
    currentUser.email.includes('@guest.');
  const isPendingAccount =
    currentUser != null &&
    !isGuestAccount &&
    currentUser.approval_status === 'pending';

  const isApprovalWelcomeOpen =
    currentUser != null &&
    !isGuestAccount &&
    currentUser.approval_status === 'approved' &&
    Boolean(currentUser.approved_at) &&
    !currentUser.approval_notified_at &&
    !isAuthOpen &&
    !ackedApprovalIds.includes(currentUser.id);

  const checkPendingApprovalStatus = useCallback(
    async (manual = false) => {
      if (!isPendingAccount) {
        return;
      }
      if (manual) {
        setIsCheckingApproval(true);
        setPendingCheckNote(null);
      }
      try {
        const res = await fetch('/api/auth/me', {credentials: 'include'});
        if (res.status === 403 || res.status === 401) {
          setCurrentUser(null);
          return;
        }
        if (!res.ok) {
          if (manual) {
            setPendingCheckNote('Could not refresh status right now.');
          }
          return;
        }
        const profile = (await res.json()) as AuthSessionUser;
        if (profile.approval_status !== 'pending') {
          setPendingCheckNote(null);
          setCurrentUser(profile);
          if (profile.approval_status === 'approved') {
            announce(
              'Your HAMAKA account has been approved! Your workspace access is now active.',
              'polite',
            );
          }
        } else if (manual) {
          setPendingCheckNote(
            'Still awaiting Admin review — we check automatically and will notify you here once approved.',
          );
        }
      } catch {
        if (manual) {
          setPendingCheckNote('Unable to reach server to check status.');
        }
      } finally {
        if (manual) {
          setIsCheckingApproval(false);
        }
      }
    },
    [isPendingAccount, announce],
  );

  useEffect(() => {
    if (!isPendingAccount) {
      setPendingCheckNote(null);
      return;
    }
    const intervalId = window.setInterval(() => {
      if (document.visibilityState === 'visible') {
        void checkPendingApprovalStatus(false);
      }
    }, 25000);
    const onFocusOrVisible = () => {
      if (document.visibilityState === 'visible') {
        void checkPendingApprovalStatus(false);
      }
    };
    window.addEventListener('focus', onFocusOrVisible);
    document.addEventListener('visibilitychange', onFocusOrVisible);
    return () => {
      window.clearInterval(intervalId);
      window.removeEventListener('focus', onFocusOrVisible);
      document.removeEventListener('visibilitychange', onFocusOrVisible);
    };
  }, [isPendingAccount, checkPendingApprovalStatus]);

  const handleAcknowledgeApproval = async () => {
    if (!currentUser || isAckingApproval) {
      return;
    }
    const uid = currentUser.id;
    setIsAckingApproval(true);
    setAckedApprovalIds(prev => (prev.includes(uid) ? prev : [...prev, uid]));
    try {
      const res = await fetch('/api/auth/ack-approval', {
        method: 'POST',
        credentials: 'include',
      });
      if (res.ok) {
        const updated = (await res.json()) as AuthSessionUser;
        setCurrentUser(updated);
      }
    } catch {
      // Local acknowledgement already dismissed the dialog cleanly
    } finally {
      setIsAckingApproval(false);
    }
  };

  const permittedRowSummary =
    workbooks.length > 0
      ? `${workbooks.length} Google Sheet(s) Permitted · ${totalLiveRows} live rows`
      : isPendingAccount
        ? 'Pending Admin Approval · Knowledge-Only Mode'
        : isGuestAccount
          ? 'Guest Mode · Knowledge-Only (Sign in for Sheet Access)'
          : currentUser
            ? 'No Google Sheets assigned yet · Knowledge-Only Mode'
            : 'Sign in to access connected Google Sheets';

  const activeModelConfig = MODEL_TIER_CONFIG[modelTier];
  const modelSelectorLabel = `${activeModelConfig.shortLabel} · ${
    currentUser ? (role === 'admin' ? 'Admin' : 'User') : 'Guest'
  }`;

  const handleLogout = async () => {
    cancelAllRatings();
    try {
      await fetch('/api/auth/logout', {
        method: 'POST',
        credentials: 'include',
      });
    } finally {
      setCurrentUser(null);
      setIsAuthOpen(false);
    }
  };

  const handleConnectWorkbookUrl = async (
    workbookTitle: string,
    sharedUrl: string,
    tabNamesRaw: string,
  ): Promise<{ok: boolean; message: string}> => {
    const safeUrl = toSafeGoogleSheetUrl(sharedUrl);
    const extractedId = safeUrl ? extractSpreadsheetIdFromUrl(safeUrl) : null;
    if (!safeUrl || !extractedId) {
      return {
        ok: false,
        message:
          'Invalid Google Sheet URL. Use https://docs.google.com/spreadsheets/d/<ID>/edit.',
      };
    }

    const requestedTabs = tabNamesRaw
      .split(',')
      .map(t => t.trim())
      .filter(Boolean);
    const cleanTitle = workbookTitle.trim();
    const mentionKey = cleanTitle ? toMentionKey(cleanTitle) : '';

    try {
      const response = await fetch('/api/admin/sheets/links', {
        method: 'POST',
        credentials: 'include',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          workbook_title: cleanTitle,
          mention_key: mentionKey,
          shared_url: safeUrl,
          spreadsheet_id: extractedId,
          tabs: requestedTabs,
          access_scope: role,
        }),
      });

      if (!response.ok) {
        const errPayload = (await response.json().catch(() => ({}))) as {
          detail?: string;
        };
        if (response.status === 401 || response.status === 403) {
          setIsAuthOpen(true);
          return {
            ok: false,
            message:
              errPayload.detail ??
              'Sign in with an Admin account to add or update Google Sheets.',
          };
        }
        return {
          ok: false,
          message:
            errPayload.detail ??
            `Failed to connect sheet (HTTP ${response.status}).`,
        };
      }

      const payload = (await response.json()) as {
        workbooks?: GoogleSheetWorkbookConfig[];
      };
      if (Array.isArray(payload.workbooks)) {
        setWorkbooks(payload.workbooks);
        const added =
          payload.workbooks.find(wb => wb.spreadsheetId === extractedId) ??
          payload.workbooks[payload.workbooks.length - 1];
        const resolvedTitle =
          added?.workbookTitle || cleanTitle || 'Google Sheet';
        const fetchedRows = added?.rowCount ?? 0;
        const fetchedCols = Array.isArray(added?.headers)
          ? added.headers.length
          : 0;
        return {
          ok: true,
          message: `Saved "${resolvedTitle}" — fetched ${fetchedRows} live row(s) and ${fetchedCols} column(s).`,
        };
      }
      return {ok: false, message: 'Unexpected server response.'};
    } catch {
      return {
        ok: false,
        message:
          'Unable to reach the FastAPI backend. Make sure port 8000 is running.',
      };
    }
  };

  const handleRemoveWorkbook = (workbookId: string) => {
    setWorkbooks(prev => prev.filter(wb => wb.id !== workbookId));
    void fetch(`/api/admin/sheets/links/${encodeURIComponent(workbookId)}`, {
      method: 'DELETE',
      credentials: 'include',
    })
      .then(async res => {
        if (!res.ok) {
          return;
        }
        const data = (await res.json()) as {
          workbooks?: GoogleSheetWorkbookConfig[];
        };
        if (Array.isArray(data.workbooks)) {
          setWorkbooks(data.workbooks);
        }
      })
      .catch(() => {
        // Ignore transient network errors
      });
  };

  const handleSyncSheets = async () => {
    if (!currentUser || role !== 'admin') {
      setIsAuthOpen(true);
      return;
    }
    if (workbooks.length === 0) {
      setIsSettingsOpen(true);
      return;
    }
    if (syncTimerRef.current != null) {
      window.clearTimeout(syncTimerRef.current);
    }
    setIsSyncingSheet(true);
    try {
      const syncRes = await fetch('/api/admin/sheets/sync', {
        method: 'POST',
        credentials: 'include',
      });
      if (syncRes.ok) {
        const syncPayload = (await syncRes.json()) as {
          workbooks?: GoogleSheetWorkbookConfig[];
        };
        if (Array.isArray(syncPayload.workbooks)) {
          setWorkbooks(syncPayload.workbooks);
        }
        return;
      }

      if (syncRes.status === 401 || syncRes.status === 403) {
        setIsAuthOpen(true);
        return;
      }

      const snapshot = [...workbooks];
      const updatedMap = new Map<string, GoogleSheetWorkbookConfig>();
      for (const wb of snapshot) {
        try {
          const gid = extractGidFromUrl(wb.sharedUrl);
          const parsed = await fetchLiveGoogleSheetTab(
            wb.spreadsheetId,
            wb.tabNames[0],
            gid,
          );
          updatedMap.set(wb.id, {
            ...wb,
            headers: parsed.headers,
            rows: parsed.rows,
            rowCount: parsed.rows.length,
            connectionState: 'Connected',
            lastSyncedAt: new Date().toLocaleTimeString([], {
              hour: '2-digit',
              minute: '2-digit',
            }),
          });
        } catch {
          updatedMap.set(wb.id, {...wb, connectionState: 'Sync Error'});
        }
      }
      setWorkbooks(prev => prev.map(wb => updatedMap.get(wb.id) ?? wb));
    } finally {
      syncTimerRef.current = window.setTimeout(() => {
        setIsSyncingSheet(false);
      }, 240);
    }
  };

  const handleStartNewChat = () => {
    cancelInFlightOperations();
    setIsStreaming(false);
    setThinkingLabel(null);
    setActiveThreadId(null);
    setActiveMonograph(null);
    setIsUserManagementOpen(false);
    setIsKnowledgeMemoryOpen(false);
    setDraftValue('');
  };

  const insertConnectorToken = (sheetId: string) => {
    setContextTokens(prev =>
      prev.includes(sheetId) ? prev : [...prev, sheetId],
    );
    const input = composerInputRef.current;
    if (input) {
      input.focus();
      input.insertToken({
        value: `@${sheetId}`,
        label: `@${sheetId}`,
        variant: 'blue',
      });
    }
  };

  const submitClinicalPrompt = async (
    rawPrompt: string,
    options?: {
      verifyMode?: boolean;
      previousAnswer?: string;
      forceSync?: boolean;
      overrideContextTokens?: string[];
    },
  ) => {
    const trimmed = rawPrompt.trim();
    if (!trimmed || isStreaming || isSubmittingRef.current) {
      return;
    }

    if (trimmed === '/link-sheet') {
      setDraftValue('');
      setIsSettingsOpen(true);
      return;
    }

    if (trimmed === '/sync-sheet') {
      setDraftValue('');
      if (role !== 'admin') {
        setIsAuthOpen(true);
        return;
      }
      await handleSyncSheets();
      setIsSettingsOpen(true);
      return;
    }

    isSubmittingRef.current = true;
    try {
    cancelInFlightOperations();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    let activeUser = currentUser;
    if (!activeUser) {
      try {
        const guestRes = await fetch('/api/auth/session', {
          method: 'POST',
          credentials: 'include',
          signal: controller.signal,
        });
        if (controller.signal.aborted) {
          return;
        }
        if (guestRes.ok) {
          const guestData = (await guestRes.json()) as {
            user: AuthSessionUser;
          };
          if (controller.signal.aborted) {
            return;
          }
          activeUser = guestData.user;
          previousUserIdRef.current = guestData.user.id;
          setCurrentUser(guestData.user);
        } else {
          setIsAuthOpen(true);
          return;
        }
      } catch (err) {
        if (!(err instanceof DOMException && err.name === 'AbortError')) {
          setIsAuthOpen(true);
        }
        return;
      }
    }

    const effectiveRole = activeUser.role;

    const nowIso = new Date().toISOString();
    const isVerify = Boolean(options?.verifyMode && effectiveRole === 'admin');
    const isForceSync = Boolean(
      (options?.forceSync || options?.verifyMode) && effectiveRole === 'admin',
    );
    const activeContextTokens =
      options?.overrideContextTokens ?? [...contextTokens];
    const submittedTokens = activeContextTokens.map(t =>
      t.startsWith('@') ? t : `@${t}`,
    );
    const userTurn: ChatTurn = {
      id: `user-${Date.now()}`,
      sender: 'user',
      text: isVerify ? `[Double-check] ${trimmed}` : trimmed,
      timestamp: nowIso,
      roleAtTurn: effectiveRole,
      attachedTokens: submittedTokens.length > 0 ? submittedTokens : undefined,
    };

    const targetThreadId = activeThreadId ?? `thread-${Date.now()}`;
    const threadTitle =
      trimmed.length > 44 ? `${trimmed.slice(0, 44)}…` : trimmed;

    setThreads(prev => {
      const existing = prev.find(t => t.id === targetThreadId);
      if (existing) {
        return prev.map(t =>
          t.id === targetThreadId
            ? {
                ...t,
                updatedAt: nowIso,
                messages: [...t.messages, userTurn],
              }
            : t,
        );
      }
      const created: ClinicalThread = {
        id: targetThreadId,
        title: threadTitle,
        updatedAt: nowIso,
        status: 'accent',
        statusLabel: 'Active',
        messages: [userTurn],
      };
      return [created, ...prev];
    });

    setActiveThreadId(targetThreadId);
    setDraftValue('');
    setContextTokens([]);
    const lowerTrimmed = trimmed.toLowerCase();
    const mentionsInPrompt = trimmed.match(/(?<![\w.])@[a-zA-Z0-9_-]+/g) ?? [];
    const targetLabel =
      mentionsInPrompt[0] ??
      (activeContextTokens[0] ? `@${activeContextTokens[0].replace(/^@/, '')}` : '');
    const stageThinkingLabel = isVerify
      ? 'Double-checking with live sheet sync · Gemini 3.5 Flash (High)…'
      : /\b(?:dashboard|chart|graph|plot|tsart|grap)\b/i.test(lowerTrimmed)
        ? 'Building visual dashboard & charts…'
        : workbooks.length === 0 ||
            /\b(?:pricelist|fee|fees|charter|policy|policies|magkano|bayad|discharge\s+class|rara|terminolog)\b/i.test(
              lowerTrimmed,
            )
          ? 'Checking DOH-TRCLU official reference…'
          : targetLabel
            ? `Analyzing ${targetLabel}…`
            : `Analyzing ${workbooks.length} permitted Google Sheet(s)…`;

    setIsStreaming(true);
    setThinkingLabel(stageThinkingLabel);

    const assistantTurnId = `assistant-${Date.now()}`;
    let hasEmittedPartialChunk = false;

    try {
      const response = await fetch('/api/chat/stream', {
        method: 'POST',
        credentials: 'include',
        headers: {'Content-Type': 'application/json'},
        signal: controller.signal,
        body: JSON.stringify({
          thread_id: targetThreadId,
          message: trimmed,
          context_tabs: activeContextTokens.map(t => t.replace(/^@/, '')),
          model: isVerify ? 'gemini-3.5-flash' : activeModelConfig.id,
          thinking_level: isVerify ? 'high' : thinkingLevel,
          answer_style: answerStyle,
          verify_mode: isVerify,
          previous_answer: isVerify ? options?.previousAnswer ?? '' : '',
          force_sync: isForceSync,
        }),
      });

      if (response.status === 401) {
        setCurrentUser(null);
        setIsAuthOpen(true);
        setIsStreaming(false);
        setThinkingLabel(null);
        return;
      }

      if (!response.ok) {
        const errTurn: ChatTurn = {
          id: assistantTurnId,
          sender: 'assistant',
          text: `### Request Error (${response.status})\n\nThe backend returned HTTP \`${response.status}\`. Verify your Google Sheet link sharing permissions and session.`,
          timestamp: new Date().toISOString(),
          roleAtTurn: effectiveRole,
        };
        setThreads(prev =>
          prev.map(t =>
            t.id === targetThreadId
              ? {
                  ...t,
                  status: 'warning',
                  statusLabel: 'HTTP Error',
                  messages: [...t.messages, errTurn],
                }
              : t,
          ),
        );
        setIsStreaming(false);
        setThinkingLabel(null);
        return;
      }

      if (response.body) {
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let lineBuffer = '';
        let accumulated = '';
        let currentAssistantTurnId = assistantTurnId;
        const assistantTimestamp = new Date().toISOString();

        const appendAssistantChunk = (chunkText: string) => {
          hasEmittedPartialChunk = true;
          accumulated += chunkText;
          const nextText = accumulated;
          const turnIdSnapshot = currentAssistantTurnId;
          setThinkingLabel(null);
          setThreads(prev => {
            const hasThread = prev.some(t => t.id === targetThreadId);
            if (!hasThread) {
              return [
                {
                  id: targetThreadId,
                  title: threadTitle,
                  updatedAt: assistantTimestamp,
                  status: 'success',
                  statusLabel: 'Complete',
                  messages: [
                    userTurn,
                    {
                      id: turnIdSnapshot,
                      clientKey: assistantTurnId,
                      sender: 'assistant',
                      text: nextText,
                      timestamp: assistantTimestamp,
                      roleAtTurn: effectiveRole,
                    },
                  ],
                },
                ...prev,
              ];
            }

            return prev.map(t => {
              if (t.id !== targetThreadId) {
                return t;
              }
              const hasAssistantTurn = t.messages.some(
                m => m.id === turnIdSnapshot || m.clientKey === assistantTurnId,
              );
              if (!hasAssistantTurn) {
                return {
                  ...t,
                  status: 'success',
                  statusLabel: 'Complete',
                  messages: [
                    ...t.messages,
                    {
                      id: turnIdSnapshot,
                      clientKey: assistantTurnId,
                      sender: 'assistant',
                      text: nextText,
                      timestamp: assistantTimestamp,
                      roleAtTurn: effectiveRole,
                    },
                  ],
                };
              }
              return {
                ...t,
                status: 'success',
                statusLabel: 'Complete',
                messages: t.messages.map(m =>
                  m.id === turnIdSnapshot || m.clientKey === assistantTurnId
                    ? {...m, text: nextText}
                    : m,
                ),
              };
            });
          });
        };

        const processLine = (rawLine: string) => {
          if (controller.signal.aborted) {
            return;
          }
          const line = rawLine.trim();
          if (!line.startsWith('data:')) {
            return;
          }
          const jsonStr = line.slice(5).trim();
          if (!jsonStr || jsonStr === '[DONE]') {
            return;
          }
          try {
            const payload = JSON.parse(jsonStr) as {
              type?: string;
              status?: string;
              content?: string;
              message_id?: string;
              implicit_feedback_flagged?: boolean;
              numeric_grounding?: ChatTurn['numericGrounding'];
              privacy_scope?: ChatTurn['privacyScope'];
              source_grounding?: ChatTurn['sourceGrounding'];
              follow_ups?: string[];
              fast_path?: string;
              cache_hit?: boolean;
              latency_ms?: number;
              model_used?: string;
            };
            if (payload.status === 'thinking') {
              setThinkingLabel(prev => prev ?? stageThinkingLabel);
              return;
            }
            if (payload.type === 'text' && typeof payload.content === 'string') {
              appendAssistantChunk(payload.content);
              return;
            }
            if (payload.type === 'done') {
              const serverMsgId =
                typeof payload.message_id === 'string' && payload.message_id
                  ? payload.message_id
                  : null;
              const flaggedPrior = Boolean(payload.implicit_feedback_flagged);
              const grounding = payload.numeric_grounding;
              const privacyScope =
                payload.privacy_scope &&
                typeof payload.privacy_scope.label === 'string' &&
                payload.privacy_scope.label.trim().length > 0
                  ? payload.privacy_scope
                  : undefined;
              const sourceGrounding =
                payload.source_grounding &&
                typeof payload.source_grounding.label === 'string' &&
                payload.source_grounding.label.trim().length > 0
                  ? payload.source_grounding
                  : undefined;
              const followUps = Array.isArray(payload.follow_ups)
                ? payload.follow_ups.filter(
                    (item): item is string => typeof item === 'string' && item.trim().length > 0,
                  )
                : undefined;
              const fastPath =
                typeof payload.fast_path === 'string' && payload.fast_path
                  ? payload.fast_path
                  : undefined;
              const cacheHit = Boolean(payload.cache_hit);
              const latencyMs =
                typeof payload.latency_ms === 'number' ? payload.latency_ms : undefined;
              const modelUsed =
                typeof payload.model_used === 'string' && payload.model_used
                  ? payload.model_used
                  : undefined;
              const oldTurnId = currentAssistantTurnId;
              if (serverMsgId) {
                currentAssistantTurnId = serverMsgId;
              }
              setThreads(prev =>
                prev.map(t => {
                  if (t.id !== targetThreadId) {
                    return t;
                  }
                  let priorAssistantIdx = -1;
                  const userTurnIdx = t.messages.findIndex(
                    m => m.id === userTurn.id,
                  );
                  if (flaggedPrior && userTurnIdx > 0) {
                    for (let idx = userTurnIdx - 1; idx >= 0; idx -= 1) {
                      if (t.messages[idx]?.sender === 'assistant') {
                        priorAssistantIdx = idx;
                        break;
                      }
                    }
                  }
                  return {
                    ...t,
                    messages: t.messages.map((m, idx) => {
                      let updated = m;
                      if (m.id === oldTurnId || m.clientKey === assistantTurnId) {
                        updated = {
                          ...updated,
                          id: serverMsgId ?? updated.id,
                          clientKey: updated.clientKey ?? assistantTurnId,
                          numericGrounding: grounding ?? updated.numericGrounding,
                          privacyScope: privacyScope ?? updated.privacyScope,
                          sourceGrounding:
                            sourceGrounding ?? updated.sourceGrounding,
                          followUps: followUps ?? updated.followUps,
                          fastPath: fastPath ?? updated.fastPath,
                          cacheHit: cacheHit || updated.cacheHit,
                          latencyMs: latencyMs ?? updated.latencyMs,
                          modelUsed: modelUsed ?? updated.modelUsed,
                        };
                      }
                      if (idx === priorAssistantIdx) {
                        updated = {...updated, implicitFlagged: true};
                      }
                      return updated;
                    }),
                  };
                }),
              );
            }
          } catch {
            // Ignore malformed SSE chunks
          }
        };

        try {
          while (true) {
            const {value, done} = await reader.read();
            if (done) {
              lineBuffer += decoder.decode();
              break;
            }
            lineBuffer += decoder.decode(value, {stream: true});
            const lines = lineBuffer.split(/\r?\n/);
            lineBuffer = lines.pop() ?? '';
            for (const line of lines) {
              processLine(line);
            }
          }
          if (lineBuffer.trim().length > 0) {
            processLine(lineBuffer);
          }
        } finally {
          reader.releaseLock();
        }

        if (controller.signal.aborted || accumulated.trim().length > 0) {
          setIsStreaming(false);
          setThinkingLabel(null);
          return;
        }
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setIsStreaming(false);
        setThinkingLabel(null);
        return;
      }
      if (hasEmittedPartialChunk) {
        setIsStreaming(false);
        setThinkingLabel(null);
        return;
      }
    }

    if (controller.signal.aborted) {
      setIsStreaming(false);
      setThinkingLabel(null);
      return;
    }

    const liveResult = queryLiveWorkbooksLocally(
      trimmed,
      workbooks,
      activeContextTokens,
    );
    setThinkingLabel(null);
    const replyTurn: ChatTurn = {
      id: `${assistantTurnId}-fallback`,
      sender: 'assistant',
      text: liveResult.text,
      timestamp: new Date().toISOString(),
      roleAtTurn: effectiveRole,
      sheetCitation: liveResult.citation,
    };
    setThreads(prev =>
      prev.map(t =>
        t.id === targetThreadId
          ? {
              ...t,
              status: workbooks.length > 0 ? 'success' : 'neutral',
              statusLabel: workbooks.length > 0 ? 'Live Sheet' : 'No Sheet',
              messages: [...t.messages, replyTurn],
            }
          : t,
      ),
    );
    setIsStreaming(false);
    } finally {
      isSubmittingRef.current = false;
    }
  };

  const appendComposerSnippet = (snippet: string) => {
    setDraftValue(prev => {
      const base = prev.trimEnd();
      return base ? `${base} ${snippet}` : snippet;
    });
    window.setTimeout(() => {
      composerInputRef.current?.focus();
    }, 0);
  };

  const composerPlaceholder =
    workbooks.length === 0
      ? "Ask HAMAKA about DOH-TRCLU policies, 2026 fees, programs, or Citizen's Charter…"
      : 'Ask HAMAKA — type @ for sheets, / for commands, or ask in English / Taglish';

  const hasChartableSheets = workbooks.some(wb => wb.canViewOtherInfo !== false);
  const quickSlashOptions = hasChartableSheets
    ? [
        {cmd: '/dashboard', desc: 'Multi-chart executive dashboard'},
        {cmd: '/demographics', desc: 'Sex, age, province & status breakdown'},
        {cmd: '/pulse', desc: 'Live clinical & operational alerts'},
        {cmd: '/compare', desc: 'Compare periods (e.g. this month vs last month)'},
        {cmd: '/fees', desc: 'DOH-TRCLU 2026 official pricelist & MAIFIP tiers'},
        {cmd: '/terminology', desc: 'Patients vs. Clients & official definitions'},
      ]
    : [
        {cmd: '/fees', desc: 'DOH-TRCLU 2026 official pricelist & MAIFIP tiers'},
        {cmd: '/terminology', desc: 'Patients vs. Clients & official definitions'},
        {cmd: '/charter', desc: "DOH-TRCLU Citizen's Charter steps & timelines"},
      ];

  const renderComposer = () => (
    <ChatComposer
      value={draftValue}
      onChange={setDraftValue}
      onSubmit={value => {
        void submitClinicalPrompt(value || draftValue);
      }}
      onStop={() => {
        cancelInFlightOperations();
        setIsStreaming(false);
        setThinkingLabel(null);
      }}
      isStopShown={isStreaming}
      placeholder={composerPlaceholder}
      input={
        <ChatComposerInput
          label="Clinical prompt input"
          handleRef={composerInputRef}
          triggers={composerTriggers}
          onFiles={files =>
            setContextTokens(prev => {
              const incoming = files.map(file => file.name);
              return Array.from(new Set([...prev, ...incoming]));
            })
          }
        />
      }
      drawer={
        contextTokens.length > 0 ? (
          <ChatComposerDrawer count={contextTokens.length}>
            {contextTokens.map(tokenName => (
              <Token
                key={tokenName}
                label={`@${tokenName}`}
                color="blue"
                onRemove={() =>
                  setContextTokens(prev =>
                    prev.filter(item => item !== tokenName),
                  )
                }
              />
            ))}
          </ChatComposerDrawer>
        ) : undefined
      }
      footerActions={
        <HStack gap={1} vAlign="center">
          {workbooks.length > 0 || role === 'admin' ? (
            <DropdownMenu
              button={{
                label:
                  workbooks.length > 0
                    ? 'Select permitted Google Sheet or time period'
                    : 'Connect Google Sheet',
                variant: 'ghost',
                size: 'sm',
                icon: <Icon icon={PlusIcon} size="sm" />,
                isIconOnly: true,
              }}
              hasChevron={false}
              menuWidth={320}>
              {workbooks.map(wb => (
                <DropdownMenuItem
                  key={wb.id}
                  label={`@${wb.mentionKey}`}
                  description={`${wb.workbookTitle} · ${wb.rowCount} live row(s)`}
                  icon={TableCellsIcon}
                  onClick={() => insertConnectorToken(wb.mentionKey)}
                />
              ))}
              {workbooks.length > 0 ? (
                <>
                  <DropdownMenuItem
                    label="Filter: This Month"
                    description="Insert live Philippine-time 'this month' filter"
                    icon={SparklesIcon}
                    onClick={() => appendComposerSnippet('this month')}
                  />
                  <DropdownMenuItem
                    label="Filter: Last Month"
                    description="Insert live Philippine-time 'last month' filter"
                    icon={SparklesIcon}
                    onClick={() => appendComposerSnippet('last month')}
                  />
                  <DropdownMenuItem
                    label="Filter: Today"
                    description="Insert live Philippine-time 'today' filter"
                    icon={SparklesIcon}
                    onClick={() => appendComposerSnippet('today')}
                  />
                </>
              ) : null}
              {role === 'admin' ? (
                <DropdownMenuItem
                  label="Add / Connect Google Sheet Link…"
                  description="Paste a shared https://docs.google.com/spreadsheets/d/... URL"
                  icon={LinkIcon}
                  onClick={() => setIsSettingsOpen(true)}
                />
              ) : null}
            </DropdownMenu>
          ) : null}

          <DropdownMenu
            button={{
              label: 'Commands',
              variant: 'ghost',
              size: 'sm',
              icon: <Icon icon={SparklesIcon} size="sm" />,
            }}
            menuWidth={280}>
            {quickSlashOptions.map(opt => (
              <DropdownMenuItem
                key={opt.cmd}
                label={opt.cmd}
                description={opt.desc}
                onClick={() => {
                  setDraftValue(`${opt.cmd} `);
                  window.setTimeout(() => {
                    composerInputRef.current?.focus();
                  }, 0);
                }}
              />
            ))}
          </DropdownMenu>
        </HStack>
      }
      sendActions={
        <HStack gap={1} vAlign="center">
          <DropdownMenu
            button={{
              label: answerStyle === 'detailed' ? 'Detailed' : 'Concise',
              variant: 'ghost',
              size: 'sm',
            }}
            menuWidth={240}>
            <DropdownMenuItem
              label="Concise"
              description="Crisp 1-sentence facts & auto-tables for comparisons"
              onClick={() => setAnswerStyle('concise')}
            />
            <DropdownMenuItem
              label="Detailed Report"
              description="Headline summary + structured table or breakdown"
              onClick={() => setAnswerStyle('detailed')}
            />
          </DropdownMenu>

          <DropdownMenu
            button={{
              label: `Thinking: ${THINKING_LEVEL_CONFIG[thinkingLevel].label}`,
              variant: 'ghost',
              size: 'sm',
            }}
            menuWidth={240}>
            {(Object.keys(THINKING_LEVEL_CONFIG) as ThinkingLevel[]).map(
              lvlKey => {
                const cfg = THINKING_LEVEL_CONFIG[lvlKey];
                return (
                  <DropdownMenuItem
                    key={lvlKey}
                    label={`${cfg.label} Thinking`}
                    description={cfg.description}
                    onClick={() => setThinkingLevel(lvlKey)}
                  />
                );
              },
            )}
          </DropdownMenu>

          <ChatDictationButton dictation={dictation} />
        </HStack>
      }
    />
  );

  return (
    <>
      <AppShell
        contentPadding={0}
        sideNav={
          <MedAxisSidebar
            role={role}
            currentUser={currentUser}
            connectedSheetCount={workbooks.length}
            threads={threads}
            activeThreadId={activeThreadId}
            isZeroStateLanding={
              isZeroStateLanding &&
              !isUserManagementOpen &&
              !isKnowledgeMemoryOpen
            }
            isUserManagementActive={isUserManagementOpen && role === 'admin'}
            isKnowledgeMemoryActive={isKnowledgeMemoryOpen && role === 'admin'}
            pendingUserCount={pendingUserCount}
            knowledgeCount={knowledgeCount}
            clinicalMode={clinicalMode}
            onStartNewChat={() => {
              setClinicalMode('consult');
              handleStartNewChat();
            }}
            onOpenUserManagement={() => {
              setIsUserManagementOpen(true);
              setIsKnowledgeMemoryOpen(false);
              setActiveMonograph(null);
            }}
            onOpenKnowledgeMemory={() => {
              setIsKnowledgeMemoryOpen(true);
              setIsUserManagementOpen(false);
              setActiveMonograph(null);
            }}
            onOpenSettings={() => setIsSettingsOpen(true)}
            onOpenAuth={() => setIsAuthOpen(true)}
            onSelectProtocols={() => {
              setClinicalMode('protocol');
              handleStartNewChat();
            }}
            onSelectThread={threadId => {
              setIsUserManagementOpen(false);
              setIsKnowledgeMemoryOpen(false);
              setActiveThreadId(threadId);
            }}
            onTogglePinThread={threadId =>
              setThreads(prev =>
                prev.map(item =>
                  item.id === threadId
                    ? {...item, isPinned: !item.isPinned}
                    : item,
                ),
              )
            }
            onDeleteThread={threadId => {
              const target = threads.find(item => item.id === threadId) ?? null;
              if (target) {
                setThreadPendingDelete(target);
              }
            }}
          />
        }>
        <Layout
          height="fill"
          header={
            <VStack gap={0} width="100%">
              <LayoutHeader>
                <HStack gap={2} vAlign="center" hAlign="between" width="100%">
                  <HStack gap={2} vAlign="center">
                    <StatusDot
                      variant={
                        isPendingAccount
                          ? 'warning'
                          : workbooks.length > 0
                            ? 'success'
                            : 'neutral'
                      }
                      label={permittedRowSummary}
                    />
                    {isUserManagementOpen && role === 'admin' ? (
                      <Heading level={1}>User Management & Access Levels</Heading>
                    ) : isKnowledgeMemoryOpen && role === 'admin' ? (
                      <Heading level={1}>HAMAKA Verified Memory</Heading>
                    ) : isZeroStateLanding ? (
                      <Text type="supporting" color="secondary">
                        {`${activeModelConfig.fullLabel} · ${permittedRowSummary}`}
                      </Text>
                    ) : (
                      <Heading level={1}>{activeThread?.title}</Heading>
                    )}
                  </HStack>
                  <HStack gap={1.5} vAlign="center">
                    {onToggleThemeMode ? (
                      <IconButton
                        label={
                          themeMode === 'dark'
                            ? 'Switch to Light mode'
                            : 'Switch to Dark mode'
                        }
                        tooltip={
                          themeMode === 'dark' ? 'Light mode' : 'Dark mode'
                        }
                        variant="ghost"
                        size="sm"
                        icon={
                          <Icon
                            icon={themeMode === 'dark' ? SunIcon : MoonIcon}
                            size="sm"
                          />
                        }
                        onClick={() => {
                          onToggleThemeMode();
                          announce(
                            themeMode === 'dark'
                              ? 'Switched to Light mode'
                              : 'Switched to Dark mode',
                            'polite',
                          );
                        }}
                      />
                    ) : null}
                    <Button
                      label={currentUser ? currentUser.role.toUpperCase() : 'Sign In'}
                      variant={currentUser ? 'ghost' : 'primary'}
                      size="sm"
                      icon={<Icon icon={UserCircleIcon} size="sm" />}
                      onClick={() => setIsAuthOpen(true)}
                    />
                    <IconButton
                      label="New consultation"
                      tooltip="New chat"
                      variant="ghost"
                      size="sm"
                      icon={<Icon icon={PencilSquareIcon} size="sm" />}
                      onClick={handleStartNewChat}
                    />
                  </HStack>
                </HStack>
              </LayoutHeader>
              {isPendingAccount ? (
                <LayoutHeader hasDivider>
                  <HStack
                    gap={2}
                    vAlign="center"
                    hAlign="between"
                    wrap="wrap"
                    width="100%">
                    <HStack gap={2} vAlign="center">
                      <StatusDot
                        variant="warning"
                        label="Account pending approval"
                      />
                      <VStack gap={0.5}>
                        <Text type="label" weight="semibold">
                          Account Pending Admin Approval · Knowledge-Only Mode
                        </Text>
                        <Text type="supporting" color="secondary">
                          {pendingCheckNote ??
                            'Your registration is being processed by a TRCLU Admin. Live Google Sheets will unlock automatically once approved.'}
                        </Text>
                      </VStack>
                    </HStack>
                    <Button
                      label="Check Status"
                      variant="secondary"
                      size="sm"
                      isLoading={isCheckingApproval}
                      icon={<Icon icon={ArrowPathIcon} size="sm" />}
                      onClick={() => {
                        void checkPendingApprovalStatus(true);
                      }}
                    />
                  </HStack>
                </LayoutHeader>
              ) : null}
            </VStack>
          }
          end={
            activeMonograph != null && !isMobileViewport ? (
              <LayoutPanel
                hasDivider
                width={360}
                role="complementary"
                label="Connected Google Sheet Details">
                <VStack gap={3} width="100%">
                  <HStack gap={2} vAlign="center" hAlign="between" width="100%">
                    <VStack gap={0.5}>
                      <Heading level={2}>{activeMonograph.title}</Heading>
                      <Text type="supporting" color="secondary">
                        {activeMonograph.tabName} · {activeMonograph.rowsCited}
                      </Text>
                    </VStack>
                    <IconButton
                      label="Close details panel"
                      tooltip="Close panel"
                      variant="ghost"
                      size="sm"
                      icon={<Icon icon={XMarkIcon} size="sm" />}
                      onClick={() => setActiveMonograph(null)}
                    />
                  </HStack>
                  <Divider />
                  <Section variant="transparent">
                    <Markdown headingLevelStart={3}>
                      {activeMonograph.monographMarkdown}
                    </Markdown>
                  </Section>
                </VStack>
              </LayoutPanel>
            ) : undefined
          }
          content={
            isUserManagementOpen && role === 'admin' ? (
              <UserManagementView
                currentUserId={currentUser?.id ?? null}
                onPendingCountChange={setPendingUserCount}
              />
            ) : isKnowledgeMemoryOpen && role === 'admin' ? (
              <KnowledgeMemoryView
                workbooks={workbooks}
                refreshToken={knowledgeRefreshToken}
                onRequestOpenTeach={draft => setTeachDraft(draft)}
                onKnowledgeCountChange={setKnowledgeCount}
                onRunPromptInChat={promptText => {
                  setIsKnowledgeMemoryOpen(false);
                  setIsUserManagementOpen(false);
                  void submitClinicalPrompt(promptText);
                }}
              />
            ) : (
              <ChatThreadView
                role={role}
                isAuthenticated={currentUser != null}
                isZeroStateLanding={isZeroStateLanding}
                clinicalMode={clinicalMode}
                onChangeClinicalMode={setClinicalMode}
                activeSuggestions={activeSuggestions}
                activeThread={activeThread}
                isStreaming={isStreaming}
                connectedSheetCount={workbooks.length}
                totalLiveRows={totalLiveRows}
                thinkingLabel={thinkingLabel}
                pendingRatingIds={pendingRatingIds}
                composer={renderComposer()}
                onSubmitPrompt={promptText => {
                  void submitClinicalPrompt(promptText);
                }}
                onEditPrompt={(promptText, attached) => {
                  setDraftValue(promptText);
                  if (Array.isArray(attached) && attached.length > 0) {
                    setContextTokens(
                      attached.map(t => t.replace(/^@/, '')).filter(Boolean),
                    );
                  }
                  window.setTimeout(() => {
                    composerInputRef.current?.focus();
                  }, 0);
                }}
                onSelectCitation={setActiveMonograph}
                onRateTurn={payload => {
                  void rateAssistantTurn(payload);
                }}
                onAdminDoubleCheck={
                  role === 'admin'
                    ? ({question, previousAnswer, attachedTokens}) => {
                        void submitClinicalPrompt(question, {
                          verifyMode: true,
                          previousAnswer,
                          forceSync: true,
                          overrideContextTokens: attachedTokens.map(t =>
                            t.replace(/^@/, ''),
                          ),
                        });
                      }
                    : undefined
                }
                onAdminCorrectAnswer={
                  role === 'admin'
                    ? ({question, wrongAnswer, attachedTokens}) => {
                        const rawMention =
                          question.match(/(?<![\w.])@([a-zA-Z0-9_-]+)/)?.[1] ??
                          attachedTokens[0]?.replace(/^@/, '') ??
                          '';
                        const validWb = workbooks.find(
                          wb =>
                            wb.mentionKey.toLowerCase() ===
                            rawMention.toLowerCase(),
                        );
                        setTeachDraft({
                          draftKey: `chat-${Date.now()}`,
                          questionPattern: question,
                          wrongAnswer,
                          workbookScope: validWb?.mentionKey ?? '',
                          allowReAnswer: true,
                        });
                      }
                    : undefined
                }
              />
            )
          }
        />
      </AppShell>

      <AuthDialog
        isOpen={isAuthOpen}
        onOpenChange={setIsAuthOpen}
        currentUser={currentUser}
        onAuthSuccess={user => setCurrentUser(user)}
        onRequestLogout={() => setIsLogoutConfirmOpen(true)}
      />

      <Dialog
        isOpen={isApprovalWelcomeOpen}
        onOpenChange={open => {
          if (!open) {
            void handleAcknowledgeApproval();
          }
        }}
        width={480}
        purpose="info">
        {currentUser ? (
          <VStack gap={4} width="100%">
            <DialogHeader
              title="Your Account Has Been Approved!"
              subtitle="Your HAMAKA workspace access is now active"
              onOpenChange={open => {
                if (!open) {
                  void handleAcknowledgeApproval();
                }
              }}
            />

            <Banner
              status="success"
              title="A DOH-TRCLU Administrator has approved your account registration."
              collapsible={false}
            />

            <Card variant="muted" padding={4}>
              <VStack gap={3} width="100%">
                <HStack gap={2} vAlign="center">
                  <Icon icon={ShieldCheckIcon} size="md" color="accent" />
                  <VStack gap={0.5}>
                    <Text type="label" weight="semibold">
                      {currentUser.role === 'admin'
                        ? 'Level 3 · Admin'
                        : currentUser.role === 'staff'
                          ? 'Level 2 · Staff'
                          : 'Level 1 · User'}
                    </Text>
                    <Text type="supporting" color="secondary">
                      {currentUser.approved_by
                        ? `Approved by ${currentUser.approved_by}`
                        : 'Verified DOH-TRCLU Account'}
                    </Text>
                  </VStack>
                </HStack>

                <Divider />

                <HStack gap={1.5} vAlign="center">
                  <StatusDot variant="success" label="Approved" />
                  <Text type="supporting">
                    {(() => {
                      const sheetCnt = Math.max(
                        workbooks.length,
                        Number(currentUser.permitted_sheet_count ?? 0),
                      );
                      if (currentUser.role === 'admin') {
                        return `Full access to all ${sheetCnt} connected Google Sheet(s) and Admin tools.`;
                      }
                      if (sheetCnt > 0) {
                        return `${sheetCnt} connected Google Sheet(s) are now unlocked and ready in your @ menu.`;
                      }
                      return 'Knowledge-Only Mode is active. Ask a TRCLU Admin if your work requires access to specific Google Sheets.';
                    })()}
                  </Text>
                </HStack>
              </VStack>
            </Card>

            <HStack gap={2} hAlign="end" vAlign="center" width="100%">
              <Button
                label="Start Using HAMAKA"
                variant="primary"
                size="md"
                isLoading={isAckingApproval}
                icon={<Icon icon={CheckCircleIcon} size="sm" />}
                onClick={() => {
                  void handleAcknowledgeApproval();
                }}
              />
            </HStack>
          </VStack>
        ) : null}
      </Dialog>

      {role === 'admin' ? (
        <TeachCorrectionDialog
          isOpen={teachDraft != null}
          onOpenChange={open => {
            if (!open) {
              setTeachDraft(null);
            }
          }}
          draft={teachDraft}
          workbooks={workbooks}
          onSaved={(
            _savedEntry,
            {reAnswerQuestion, workbookScope, sourceFeedbackId, resolveFeedbackIds},
          ) => {
            const finalizeSave = async () => {
              if (resolveFeedbackIds && resolveFeedbackIds.length > 1) {
                try {
                  await fetch('/api/admin/feedback/bulk-review', {
                    method: 'POST',
                    credentials: 'include',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                      feedback_ids: resolveFeedbackIds,
                      review_status: 'resolved',
                    }),
                  });
                } catch {
                  // Ignore transient bulk resolution error
                }
              } else if (sourceFeedbackId) {
                try {
                  await fetch(
                    `/api/admin/feedback/${encodeURIComponent(sourceFeedbackId)}`,
                    {
                      method: 'PATCH',
                      credentials: 'include',
                      headers: {'Content-Type': 'application/json'},
                      body: JSON.stringify({review_status: 'resolved'}),
                    },
                  );
                } catch {
                  // Ignore transient resolution error
                }
              }
              setKnowledgeRefreshToken(prev => prev + 1);
            };
            void finalizeSave();
            if (!isKnowledgeMemoryOpen) {
              void fetch('/api/admin/knowledge', {credentials: 'include'})
                .then(res => (res.ok ? res.json() : null))
                .then((data: {summary?: {active?: number}} | null) => {
                  if (typeof data?.summary?.active === 'number') {
                    setKnowledgeCount(data.summary.active);
                  }
                })
                .catch(() => {
                  // Ignore transient errors
                });
            }
            if (reAnswerQuestion) {
              setIsKnowledgeMemoryOpen(false);
              setIsUserManagementOpen(false);
              void submitClinicalPrompt(reAnswerQuestion, {
                overrideContextTokens: workbookScope ? [workbookScope] : [],
              });
            }
          }}
        />
      ) : null}

      <ConfirmDialog
        isOpen={isLogoutConfirmOpen}
        onOpenChange={setIsLogoutConfirmOpen}
        title="Sign out of HAMAKA?"
        subtitle={currentUser?.email}
        description="Are you sure you want to sign out? You will need to sign in again to access role-filtered Google Sheets and your saved consultation history."
        confirmLabel="Sign Out"
        isDestructive
        isLoading={isLoggingOut}
        onConfirm={async () => {
          setIsLoggingOut(true);
          try {
            await handleLogout();
          } finally {
            setIsLoggingOut(false);
            setIsLogoutConfirmOpen(false);
          }
        }}
      />

      <ConfirmDialog
        isOpen={threadPendingDelete != null}
        onOpenChange={open => {
          if (!open) {
            setThreadPendingDelete(null);
          }
        }}
        title="Delete consultation thread?"
        subtitle={threadPendingDelete?.title}
        description="Are you sure you want to permanently delete this consultation thread and all of its messages? This action cannot be undone."
        confirmLabel="Delete Thread"
        isDestructive
        onConfirm={() => {
          if (!threadPendingDelete) return;
          const targetId = threadPendingDelete.id;
          setThreads(prev => prev.filter(item => item.id !== targetId));
          if (activeThreadId === targetId) {
            handleStartNewChat();
          }
          setThreadPendingDelete(null);
          void fetch(`/api/chat/threads/${encodeURIComponent(targetId)}`, {
            method: 'DELETE',
            credentials: 'include',
          }).catch(() => {
            // Ignore transient errors
          });
        }}
      />

      <GovernanceDialog
        isOpen={isSettingsOpen}
        onOpenChange={setIsSettingsOpen}
        role={role}
        isAuthenticated={currentUser != null}
        onOpenAuth={() => setIsAuthOpen(true)}
        workbooks={workbooks}
        onConnectWorkbookUrl={handleConnectWorkbookUrl}
        onRemoveWorkbook={workbookId => {
          const target = workbooks.find(wb => wb.id === workbookId) ?? null;
          if (target) {
            setIsSettingsOpen(false);
            setWorkbookPendingRemove(target);
          }
        }}
        lastSyncText={lastSyncText}
        isSyncingSheet={isSyncingSheet}
        onSyncSheets={() => {
          void handleSyncSheets();
        }}
      />

      <ConfirmDialog
        isOpen={workbookPendingRemove != null}
        onOpenChange={open => {
          if (!open) {
            setWorkbookPendingRemove(null);
            setIsSettingsOpen(true);
          }
        }}
        title="Remove connected Google Sheet?"
        subtitle={workbookPendingRemove?.workbookTitle}
        description={
          workbookPendingRemove
            ? `Are you sure you want to remove "${workbookPendingRemove.workbookTitle}" from HAMAKA? This disconnects the Google Sheet link and clears its cached rows from the database.`
            : ''
        }
        confirmLabel="Remove Sheet"
        isDestructive
        onConfirm={() => {
          if (!workbookPendingRemove) return;
          handleRemoveWorkbook(workbookPendingRemove.id);
          setWorkbookPendingRemove(null);
          setIsSettingsOpen(true);
        }}
      />

      <Dialog
        isOpen={activeMonograph != null && isMobileViewport}
        onOpenChange={open => {
          if (!open) {
            setActiveMonograph(null);
          }
        }}
        width={520}
        purpose="info">
        {activeMonograph != null ? (
          <Layout
            header={
              <DialogHeader
                title={activeMonograph.title}
                subtitle={`${activeMonograph.tabName} · ${activeMonograph.rowsCited}`}
                onOpenChange={open => {
                  if (!open) {
                    setActiveMonograph(null);
                  }
                }}
              />
            }
            content={
              <LayoutContent>
                <Section variant="transparent">
                  <Markdown headingLevelStart={3}>
                    {activeMonograph.monographMarkdown}
                  </Markdown>
                </Section>
              </LayoutContent>
            }
          />
        ) : null}
      </Dialog>
    </>
  );
}
