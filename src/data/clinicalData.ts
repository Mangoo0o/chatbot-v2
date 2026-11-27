import type {StatusDotVariant} from '@astryxdesign/core/StatusDot';

export type UserRole = 'user' | 'staff' | 'admin';
export type ClinicalMode = 'consult' | 'protocol' | 'sheet';
export type ModelTier = 'auto' | 'hydrogen' | 'instant' | 'flash' | 'pro' | 'neon';
export type ThinkingLevel = 'low' | 'medium' | 'high';

export const MODEL_TIER_CONFIG: Record<
  ModelTier,
  {id: string; shortLabel: string; fullLabel: string; description: string}
> = {
  auto: {
    id: 'auto',
    shortLabel: 'Auto Smart',
    fullLabel: 'Auto (Smart Router)',
    description: '0-token Python fast path + adaptive Gemini routing',
  },
  hydrogen: {
    id: 'gemini-4-hydrogen',
    shortLabel: 'Hydrogen',
    fullLabel: 'Gemini 4 Hydrogen',
    description: 'Fast & accurate · Free Tier',
  },
  instant: {
    id: 'gemini-3.5-flash-lite',
    shortLabel: 'Flash-Lite',
    fullLabel: 'Gemini 3.5 Flash-Lite',
    description: 'Ultra-fast instant replies',
  },
  flash: {
    id: 'gemini-3.5-flash',
    shortLabel: '3.5 Flash',
    fullLabel: 'Gemini 3.5 Flash',
    description: 'Balanced speed & reasoning',
  },
  pro: {
    id: 'gemini-3.8-pro',
    shortLabel: '3.8 Pro',
    fullLabel: 'Gemini 3.8 Pro',
    description: 'Deep clinical analysis',
  },
  neon: {
    id: 'gemini-4-neon',
    shortLabel: 'Neon',
    fullLabel: 'Gemini 4 Neon',
    description: 'Frontier intelligence · Paid Tier',
  },
};

export const THINKING_LEVEL_CONFIG: Record<
  ThinkingLevel,
  {label: string; description: string}
> = {
  low: {
    label: 'Low',
    description: 'Fastest responses, light reasoning',
  },
  medium: {
    label: 'Medium',
    description: 'Balanced speed & depth',
  },
  high: {
    label: 'High',
    description: 'Deepest multi-step reasoning',
  },
};

export interface GoogleSheetWorkbookConfig extends Record<string, unknown> {
  id: string;
  mentionKey: string;
  workbookTitle: string;
  tabsSummary: string;
  tabNames: string[];
  tabCount: number;
  rowCount: number;
  headers: string[];
  rows: Record<string, string>[];
  sharedUrl: string;
  spreadsheetId: string;
  connectionState: 'Connected' | 'Sync Error';
  accessScope?: UserRole;
  lastSyncedAt: string;
}

export interface VerifiedKnowledgeEntry extends Record<string, unknown> {
  id: string;
  title: string;
  entry_type: 'fact' | 'rule';
  question_pattern: string;
  wrong_answer: string;
  verified_answer: string;
  workbook_scope: string;
  access_scope: UserRole;
  is_pinned: boolean;
  is_active: boolean;
  is_expired: boolean;
  expires_at: string | null;
  usage_count: number;
  last_used_at: string | null;
  created_by: string;
  updated_by: string;
  created_at: string | null;
  updated_at: string | null;
}

export interface KnowledgeConflictCandidate {
  id: string;
  title: string;
  entry_type: 'fact' | 'rule';
  question_pattern: string;
  verified_answer: string;
  workbook_scope: string;
  access_scope: UserRole;
  is_pinned: boolean;
  expires_at: string | null;
  similarity: number;
}

export interface KnowledgeSummary {
  total: number;
  active: number;
  pinned: number;
  max_pinned?: number;
  expired?: number;
  unused?: number;
  total_hits: number;
}

export interface KnowledgeTestDiagnostic {
  score: number;
  reason_code:
    | 'paused'
    | 'expired'
    | 'rbac_blocked'
    | 'workbook_scope'
    | 'pin_limit'
    | 'low_score'
    | string;
  reason: string;
  entry: VerifiedKnowledgeEntry;
}

export interface SmartRuleDraftResponse {
  title: string;
  entry_type: 'fact' | 'rule';
  question_pattern: string;
  verified_answer: string;
  workbook_scope: string;
  access_scope: UserRole;
  is_pinned: boolean;
  rationale: string;
}

export type FeedbackReasonTag =
  | 'wrong_count'
  | 'wrong_sheet'
  | 'wrong_definition'
  | 'incomplete'
  | 'too_verbose';

export interface FeedbackQueueItem extends Record<string, unknown> {
  id: string;
  message_id: string;
  conversation_id: string;
  user_role: UserRole;
  rating: 'up' | 'down';
  signal_source: 'explicit' | 'implicit_trigger';
  reason_tag: string;
  comment: string;
  trigger_confidence: number;
  question_text: string;
  answer_text: string;
  workbook_scope: string;
  matched_corpus_ids: string[];
  matched_knowledge_ids: string[];
  review_status: 'open' | 'resolved' | 'dismissed';
  created_at: string | null;
  updated_at: string | null;
}

export interface RecurringFeedbackCluster {
  key: string;
  workbook_scope: string;
  reason_tag: string;
  count: number;
  sample_question: string;
  feedback_ids: string[];
}

export interface FeedbackTriggerTestResult {
  triggered: boolean;
  probability: number;
  confidence: number;
  trigger_phrase: string;
  bias: number;
  matched_features: Array<{raw_key?: string; feature: string; weight: number}>;
}

export interface FeedbackModelSummary {
  total: number;
  total_likes: number;
  explicit_dislikes: number;
  implicit_triggers: number;
  open_triage_count: number;
  satisfaction_rate: number;
  sgd_training_samples: number;
  top_learned_triggers: Array<{raw_key?: string; feature: string; weight: number}>;
  corpus_bandit_weights: Array<{section_id: string; multiplier: number}>;
  recurring_issues?: RecurringFeedbackCluster[];
}

export interface NumericGroundingInfo {
  verified: boolean;
  total_claims: number;
  grounded_claims: number;
  ungrounded_claims: string[];
  grounding_ratio: number;
}

export interface ClinicalPulseAlert {
  id: string;
  severity: 'info' | 'warning' | 'error';
  title: string;
  detail: string;
  suggested_prompt: string;
  workbook_scope: string;
}

export interface RuntimeTelemetrySummary {
  total_turns: number;
  zero_token_turns: number;
  fast_path_turns: number;
  cache_hit_turns: number;
  live_gemini_turns: number;
  zero_token_rate: number;
  avg_latency_ms: number;
  fast_avg_latency_ms: number;
  live_avg_latency_ms: number;
  grounding_checked: number;
  grounding_passed: number;
  grounding_pass_rate: number;
  auto_corrected_turns: number;
  python_tool_calls: number;
  model_breakdown: Record<string, number>;
  fast_path_breakdown: Record<string, number>;
}

export interface UploadedReferenceDocItem extends Record<string, unknown> {
  id: string;
  title: string;
  filename: string;
  content_type: string;
  access_scope: UserRole;
  is_active: boolean;
  chunk_count: number;
  char_count: number;
  preview: string;
  uploaded_by: string;
  created_at: string | null;
}

export interface ChatTurn {
  id: string;
  clientKey?: string;
  sender: 'user' | 'assistant';
  text: string;
  timestamp: string;
  roleAtTurn: UserRole;
  userFeedback?: 'up' | 'down' | null;
  userReasonTag?: string;
  implicitFlagged?: boolean;
  numericGrounding?: NumericGroundingInfo;
  followUps?: string[];
  fastPath?: string;
  cacheHit?: boolean;
  latencyMs?: number;
  modelUsed?: string;
  sheetCitation?: {
    title: string;
    tabName: string;
    rowsCited: string;
    monographMarkdown: string;
  };
  attachedTokens?: string[];
}

export interface ClinicalThread {
  id: string;
  title: string;
  updatedAt: string;
  status: StatusDotVariant;
  statusLabel: string;
  isPinned?: boolean;
  messages: ChatTurn[];
}

export interface ModeSuggestion {
  id: string;
  label: string;
  prompt: string;
  iconName: 'triage' | 'dosing' | 'sheet' | 'protocol' | 'shield';
}

export const SLASH_COMMAND_ITEMS = [
  {
    id: 'link-sheet',
    label: 'link-sheet',
    auxiliaryData: {
      description: 'Open Google Sheet Link Registry to paste a shared URL',
    },
  },
  {
    id: 'sync-sheet',
    label: 'sync-sheet',
    auxiliaryData: {
      description: 'Trigger live sync across all connected Google Sheets',
    },
  },
];

export const MODE_SUGGESTIONS: Record<ClinicalMode, ModeSuggestion[]> = {
  consult: [
    {
      id: 'connect-first-sheet',
      label: 'Connect a shared Google Sheet link to start querying live data',
      prompt: '/link-sheet',
      iconName: 'sheet',
    },
    {
      id: 'summarize-connected',
      label: 'Summarize all connected Google Sheets, tabs, and column headers',
      prompt:
        'Summarize all currently connected Google Sheets, their worksheet tabs, column headers, and total row counts.',
      iconName: 'triage',
    },
    {
      id: 'search-records',
      label: 'Search and cross-reference records across connected sheets',
      prompt:
        'List the latest records and status breakdown from the connected Google Sheets.',
      iconName: 'protocol',
    },
  ],
  protocol: [
    {
      id: 'audit-columns',
      label: 'Inspect column structure and field completeness across sheets',
      prompt:
        'Inspect the column headers and check for missing or incomplete fields in the connected Google Sheets.',
      iconName: 'protocol',
    },
    {
      id: 'status-breakdown',
      label: 'Group and count records by status or category column',
      prompt:
        'Group the rows in the connected Google Sheets by their status or program column and show the count for each.',
      iconName: 'dosing',
    },
    {
      id: 'sync-all',
      label: 'Refresh and re-sync all connected Google Sheet links',
      prompt: '/sync-sheet',
      iconName: 'shield',
    },
  ],
  sheet: [
    {
      id: 'open-link-registry',
      label: 'Open the Google Sheet Link Registry to add or remove links',
      prompt: '/link-sheet',
      iconName: 'sheet',
    },
    {
      id: 'preview-rows',
      label: 'Show the first 10 rows of each connected Google Sheet',
      prompt:
        'Show a markdown table of the first 10 rows from each connected Google Sheet.',
      iconName: 'triage',
    },
    {
      id: 'verify-sync',
      label: 'Trigger an instant live sync of all connected Google Sheets',
      prompt: '/sync-sheet',
      iconName: 'shield',
    },
  ],
};

const SPREADSHEET_ID_PATTERN = /^[a-zA-Z0-9-_]{15,64}$/;

export function toSafeGoogleSheetUrl(rawUrl: string): string | null {
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    return null;
  }
  if (SPREADSHEET_ID_PATTERN.test(trimmed)) {
    return `https://docs.google.com/spreadsheets/d/${trimmed}/edit`;
  }
  try {
    const parsed = new URL(trimmed);
    if (
      parsed.protocol !== 'https:' ||
      parsed.hostname !== 'docs.google.com'
    ) {
      return null;
    }
    const idMatch = parsed.pathname.match(
      /^\/spreadsheets\/d\/([a-zA-Z0-9-_]{15,64})(?:\/|$)/,
    );
    if (!idMatch) {
      return null;
    }
    return parsed.toString();
  } catch {
    return null;
  }
}

export function extractSpreadsheetIdFromUrl(rawUrl: string): string | null {
  const safeUrl = toSafeGoogleSheetUrl(rawUrl);
  if (!safeUrl) {
    return null;
  }
  const match = safeUrl.match(/\/spreadsheets\/d\/([a-zA-Z0-9-_]{15,64})/);
  return match && match[1] ? match[1] : null;
}

export function extractGidFromUrl(rawUrl: string): string | null {
  const match = rawUrl.match(/[?#&]gid=([0-9]+)/);
  return match && match[1] ? match[1] : null;
}

export function toMentionKey(title: string): string {
  const cleaned = title
    .trim()
    .replace(/[^a-zA-Z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
  return cleaned || 'Sheet';
}

export function parseCsvToRecords(csvText: string): {
  headers: string[];
  rows: Record<string, string>[];
} {
  const rows: string[][] = [];
  let currentRow: string[] = [];
  let currentCell = '';
  let inQuotes = false;

  for (let i = 0; i < csvText.length; i++) {
    const ch = csvText[i];
    const next = csvText[i + 1];

    if (inQuotes) {
      if (ch === '"' && next === '"') {
        currentCell += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        currentCell += ch;
      }
    } else {
      if (ch === '"') {
        inQuotes = true;
      } else if (ch === ',') {
        currentRow.push(currentCell.trim());
        currentCell = '';
      } else if (ch === '\n' || (ch === '\r' && next === '\n')) {
        if (ch === '\r') {
          i++;
        }
        currentRow.push(currentCell.trim());
        if (currentRow.some(cell => cell.length > 0)) {
          rows.push(currentRow);
        }
        currentRow = [];
        currentCell = '';
      } else {
        currentCell += ch;
      }
    }
  }
  if (currentCell.length > 0 || currentRow.length > 0) {
    currentRow.push(currentCell.trim());
    if (currentRow.some(cell => cell.length > 0)) {
      rows.push(currentRow);
    }
  }

  if (rows.length === 0) {
    return {headers: [], rows: []};
  }

  // Find the first row with at least 2 non-empty values to act as the header row
  let headerRowIndex = 0;
  for (let i = 0; i < Math.min(rows.length, 5); i++) {
    const nonEmptyCount = rows[i].filter(c => c.length > 0).length;
    if (nonEmptyCount >= 2) {
      headerRowIndex = i;
      break;
    }
  }

  const rawHeaders = rows[headerRowIndex];
  const headers = rawHeaders.map((h, idx) =>
    h ? h.replace(/\s+/g, ' ').trim() : `Column_${idx + 1}`,
  );

  const records: Record<string, string>[] = [];
  for (let r = headerRowIndex + 1; r < rows.length; r++) {
    const rowCells = rows[r];
    if (!rowCells.some(c => c.length > 0)) {
      continue;
    }
    const record: Record<string, string> = {};
    for (let c = 0; c < headers.length; c++) {
      const val = rowCells[c] ?? '';
      if (val.length > 0) {
        record[headers[c]] = val;
      }
    }
    if (Object.keys(record).length > 0) {
      records.push(record);
    }
  }

  return {headers, rows: records};
}

export async function fetchLiveGoogleSheetTab(
  spreadsheetId: string,
  tabName?: string,
  gid?: string | null,
): Promise<{headers: string[]; rows: Record<string, string>[]}> {
  const baseUrl = `https://docs.google.com/spreadsheets/d/${encodeURIComponent(spreadsheetId)}/gviz/tq?tqx=out:csv`;
  const url = tabName
    ? `${baseUrl}&sheet=${encodeURIComponent(tabName)}`
    : gid
      ? `${baseUrl}&gid=${encodeURIComponent(gid)}`
      : baseUrl;

  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} when fetching Google Sheet`);
  }
  const csvText = await response.text();
  if (
    csvText.trim().startsWith('<!DOCTYPE html') ||
    csvText.trim().startsWith('<html')
  ) {
    throw new Error(
      'Google Sheet requires link sharing ("Anyone with the link can view") or Service Account access.',
    );
  }
  return parseCsvToRecords(csvText);
}

export function queryLiveWorkbooksLocally(
  prompt: string,
  workbooks: GoogleSheetWorkbookConfig[],
  contextTokens: string[],
): {
  text: string;
  citation?: ChatTurn['sheetCitation'];
} {
  if (workbooks.length === 0) {
    return {
      text: `### No Google Sheets Connected Yet

No Google Sheet links are currently registered.

1. Click **Sheet Link Registry** in the left sidebar (or the **Connect Google Sheets** button in the top-right header).
2. Enter a **Workbook Name** and paste your shared Google Sheet link (\`https://docs.google.com/spreadsheets/d/...\`).
3. Click **Connect & Sync Sheet** to load its live rows into the system.`,
    };
  }

  const scopedWorkbooks =
    contextTokens.length > 0
      ? workbooks.filter(wb => contextTokens.includes(wb.mentionKey))
      : workbooks;
  const activeList = scopedWorkbooks.length > 0 ? scopedWorkbooks : workbooks;

  const keywords = prompt
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter(
      w =>
        w.length >= 3 &&
        ![
          'the',
          'and',
          'for',
          'from',
          'with',
          'show',
          'list',
          'all',
          'sheet',
          'sheets',
          'connected',
          'google',
          'rows',
          'columns',
          'table',
          'summarize',
          'summary',
          'check',
          'what',
          'are',
        ].includes(w),
    );

  const sections: string[] = [];
  let totalMatchedRows = 0;

  for (const wb of activeList) {
    const matchedRows =
      keywords.length > 0
        ? wb.rows.filter(row => {
            const haystack = Object.values(row).join(' ').toLowerCase();
            return keywords.some(kw => haystack.includes(kw));
          })
        : wb.rows;

    const displayRows = (
      matchedRows.length > 0 ? matchedRows : wb.rows
    ).slice(0, 10);
    totalMatchedRows += matchedRows.length;

    const displayHeaders = wb.headers.slice(0, 6);
    if (displayHeaders.length > 0 && displayRows.length > 0) {
      const headerLine = `| ${displayHeaders.join(' | ')} |`;
      const dividerLine = `| ${displayHeaders.map(() => ':---').join(' | ')} |`;
      const bodyLines = displayRows.map(
        row =>
          `| ${displayHeaders
            .map(h => (row[h] ?? '—').replace(/\|/g, '/').replace(/\n/g, ' '))
            .join(' | ')} |`,
      );

      sections.push(
        `#### ${wb.workbookTitle} (\`@${wb.mentionKey}\` · ${wb.rowCount} live rows · Tabs: ${wb.tabsSummary})\n\n${headerLine}\n${dividerLine}\n${bodyLines.join('\n')}`,
      );
    } else {
      sections.push(
        `#### ${wb.workbookTitle} (\`@${wb.mentionKey}\`)\n- **Status:** ${wb.connectionState} (${wb.rowCount} rows fetched)\n- **Tabs:** ${wb.tabsSummary}`,
      );
    }
  }

  const firstWb = activeList[0];
  return {
    text: `### Live Google Sheet Query Results (${activeList.length} Workbook${activeList.length === 1 ? '' : 's'})\n\n${sections.join('\n\n---\n\n')}`,
    citation: firstWb
      ? {
          title: `${firstWb.workbookTitle} (Live Sheet)`,
          tabName: firstWb.tabsSummary,
          rowsCited: `${totalMatchedRows || firstWb.rowCount} row(s) matched`,
          monographMarkdown: `## ${firstWb.workbookTitle}\n\n- **Spreadsheet ID:** \`${firstWb.spreadsheetId}\`\n- **Tabs:** ${firstWb.tabsSummary}\n- **Total Live Rows:** ${firstWb.rowCount}\n- **Columns (${firstWb.headers.length}):** ${firstWb.headers.join(', ') || 'None'}\n- **Last Synced:** ${firstWb.lastSyncedAt}`,
        }
      : undefined,
  };
}
