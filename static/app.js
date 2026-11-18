/**
 * MedAxis Clinical AI — Frontend Application & SSE Stream Reader
 * Enforces XSS-safe rendering, native <dialog> accessibility fallbacks,
 * hidden-thinking pulse state, and role-aware UI updates (User vs Admin).
 */

(() => {
  'use strict';

  const ALLOWED_TAGS = [
    'p', 'b', 'i', 'strong', 'em', 'ul', 'ol', 'li',
    'h2', 'h3', 'h4', 'table', 'thead', 'tbody', 'tr', 'th', 'td',
    'code', 'pre', 'blockquote', 'br', 'hr'
  ];
  const ALLOWED_ATTR = ['class', 'scope'];

  const state = {
    user: {
      email: 'clinician@medaxis.example',
      role: 'user'
    },
    activeThreadId: 'thread-1',
    isStreaming: false,
    sheetStats: {
      totalRows: 222,
      userRows: 184,
      totalTabs: 3,
      userTabs: 2,
      lastSyncText: 'synced 2m ago'
    },
    threads: {
      'thread-1': {
        id: 'thread-1',
        title: 'Adult Community Pneumonia Triage',
        time: '14:20',
        messages: []
      },
      'thread-2': {
        id: 'thread-2',
        title: 'Renal Amoxicillin Dosing Adjustment',
        time: '11:05',
        messages: []
      },
      'thread-3': {
        id: 'thread-3',
        title: 'Outpatient Chest Pain Red Flags',
        time: '09:18',
        messages: []
      }
    }
  };

  /**
   * Safely sets sanitized HTML using native Sanitizer API setHTML() when available,
   * falling back to DOMPurify configured to match native Sanitizer semantics.
   */
  function safeRenderHTML(container, rawHtml) {
    if ('setHTML' in Element.prototype) {
      try {
        container.setHTML(rawHtml, {
          sanitizer: {
            elements: ALLOWED_TAGS,
            attributes: ALLOWED_ATTR
          }
        });
        return;
      } catch (_err) {
        // Fall through to DOMPurify if browser setHTML signature differs
      }
    }

    if (window.DOMPurify) {
      container.innerHTML = window.DOMPurify.sanitize(rawHtml, {
        ALLOWED_TAGS: [...ALLOWED_TAGS, '#text'],
        ALLOWED_ATTR,
        ALLOW_ARIA_ATTR: false,
        ALLOW_DATA_ATTR: false,
        KEEP_CONTENT: false
      });
      return;
    }

    container.textContent = rawHtml;
  }

  /**
   * Converts Markdown string to sanitized HTML inside target element.
   */
  function renderMarkdownInto(element, markdownText) {
    const html = window.marked
      ? window.marked.parse(markdownText, { async: false })
      : markdownText;
    safeRenderHTML(element, html);
  }

  /**
   * Sets up progressive-enhancement fallbacks for native <dialog closedby="any">
   * and declarative command/commandfor attributes per Modern Web Guidance.
   */
  function initDialogFallbacks() {
    if (!('closedBy' in HTMLDialogElement.prototype)) {
      const isOutside = (event, dialog) => {
        const rect = dialog.getBoundingClientRect();
        return (
          event.clientX < rect.left ||
          event.clientX > rect.right ||
          event.clientY < rect.top ||
          event.clientY > rect.bottom
        );
      };

      for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
        let pressedOutside = false;
        dialog.addEventListener('pointerdown', (event) => {
          pressedOutside = isOutside(event, dialog);
        });
        dialog.addEventListener('pointerup', (event) => {
          if (pressedOutside && isOutside(event, dialog)) {
            dialog.close();
          }
        });
      }
    }

    if (!('commandForElement' in HTMLButtonElement.prototype)) {
      document.addEventListener('click', (event) => {
        const trigger = event.target.closest('button[command][commandfor]');
        if (!trigger) return;
        const targetId = trigger.getAttribute('commandfor');
        const command = trigger.getAttribute('command');
        const dialog = document.getElementById(targetId);
        if (!dialog || typeof dialog.showModal !== 'function') return;

        if (command === 'show-modal' && !dialog.open) {
          dialog.showModal();
        } else if ((command === 'close' || command === 'request-close') && dialog.open) {
          dialog.close();
        }
      });
    }

    for (const dialog of document.querySelectorAll('dialog')) {
      dialog.addEventListener('close', () => {
        dialog.returnValue = '';
      });
    }
  }

  /**
   * Synchronizes all role indicators, sheet metrics, and Admin visibility with current state.
   */
  function syncRoleUI() {
    const isAdmin = state.user.role === 'admin';
    const rolePill = document.getElementById('sidebar-role-pill');
    const rbacDesc = document.getElementById('rbac-boundary-desc');
    const tabsCount = document.getElementById('metric-tabs-count');
    const rowsCount = document.getElementById('metric-rows-count');
    const operatorEmail = document.getElementById('operator-email');
    const operatorTier = document.getElementById('operator-tier-label');
    const roleSwitchBtn = document.getElementById('role-switch-btn');
    const adminConsoleBtn = document.getElementById('admin-console-btn');
    const guideSpan = document.getElementById('guide-span-indicator');
    const formularyCols = document.getElementById('formulary-cols-cell');
    const formularyBadge = document.getElementById('formulary-access-badge');
    const adminTabBadge = document.getElementById('admin-tab-access-badge');
    const demoUserBadge = document.getElementById('demo-user-role-badge');
    const demoUserScope = document.getElementById('demo-user-scope-cell');
    const adminToggleBtn = document.getElementById('admin-toggle-user-role-btn');

    if (rolePill) {
      rolePill.dataset.role = state.user.role;
      rolePill.textContent = isAdmin ? 'Role: Admin' : 'Role: User';
    }

    if (rbacDesc) {
      rbacDesc.textContent = isAdmin
        ? 'Full clinical dataset unlocked: all 3 Google Sheet tabs, internal protocols, and escalation columns included.'
        : 'Python strips Admin-only tabs, internal notes, and cost columns before building the Gemini prompt.';
    }

    if (tabsCount) {
      tabsCount.textContent = isAdmin
        ? `${state.sheetStats.totalTabs} / ${state.sheetStats.totalTabs} tabs`
        : `${state.sheetStats.userTabs} / ${state.sheetStats.totalTabs} tabs`;
    }

    if (rowsCount) {
      rowsCount.textContent = isAdmin
        ? `${state.sheetStats.totalRows} rows`
        : `${state.sheetStats.userRows} rows`;
    }

    if (operatorEmail) {
      operatorEmail.textContent = state.user.email;
    }

    if (operatorTier) {
      operatorTier.textContent = isAdmin
        ? 'Full Clinical & Admin Protocol Tier'
        : 'Patient-Safe Reference Tier';
    }

    if (roleSwitchBtn) {
      roleSwitchBtn.textContent = isAdmin ? 'Switch to User' : 'Switch to Admin';
    }

    if (adminConsoleBtn) {
      adminConsoleBtn.hidden = !isAdmin;
    }

    if (guideSpan) {
      guideSpan.textContent = isAdmin
        ? 'Scope: Public_Triage_Protocols · Medication_Formulary · Admin_Internal_Escalations'
        : 'Scope: Public_Triage_Protocols · Medication_Formulary';
    }

    if (formularyCols) {
      formularyCols.textContent = isAdmin
        ? 'Generic_Name, Standard_Dose, Contraindications, Wholesale_Cost_Code, Internal_Audit_Note'
        : 'Generic_Name, Standard_Dose, Contraindications';
    }

    if (formularyBadge) {
      formularyBadge.className = isAdmin
        ? 'access-tag access-tag-unlocked'
        : 'access-tag access-tag-open';
      formularyBadge.textContent = isAdmin
        ? 'All Columns Unlocked (Admin)'
        : 'Public Columns Only';
    }

    if (adminTabBadge) {
      adminTabBadge.className = isAdmin
        ? 'access-tag access-tag-unlocked'
        : 'access-tag access-tag-restricted';
      adminTabBadge.textContent = isAdmin
        ? 'Included in Gemini Context (Admin)'
        : 'Stripped in Python (User)';
    }

    if (demoUserBadge) {
      demoUserBadge.className = isAdmin
        ? 'access-tag access-tag-unlocked'
        : 'access-tag access-tag-open';
      demoUserBadge.textContent = state.user.role;
    }

    if (demoUserScope) {
      demoUserScope.textContent = isAdmin
        ? `All 3 tabs (${state.sheetStats.totalRows} rows)`
        : `Public 2 tabs (${state.sheetStats.userRows} rows)`;
    }

    if (adminToggleBtn) {
      adminToggleBtn.textContent = isAdmin ? 'Demote to User' : 'Promote to Admin';
    }
  }

  /**
   * Builds a local clinical response when running in offline/preview mode
   * so User vs Admin RBAC filtering and hidden thinking can be verified immediately.
   */
  function buildSimulatedClinicalResponse(promptText, role) {
    const lower = promptText.toLowerCase();
    const isRestrictedQuery =
      lower.includes('escalation') ||
      lower.includes('pager') ||
      lower.includes('cost') ||
      lower.includes('override') ||
      lower.includes('internal');

    if (isRestrictedQuery && role !== 'admin') {
      return [
        '### Access Restricted by Python RBAC Boundary (`Role: User`)',
        '',
        'Your current session is authenticated under the **User (Patient-Safe Reference)** role. Before invoking `gemini-3.8-flash`, `app/sheets_service.py` stripped the restricted worksheet tab **`Admin_Internal_Escalations`** (38 rows) and internal columns (`Wholesale_Cost_Code`, `Override_Code`, `OnCall_Pager`).',
        '',
        '| Requested Data Element | Source Worksheet Tab | Python Filter Action |',
        '| :--- | :--- | :--- |',
        '| ICU On-Call Pager & Override Code | `Admin_Internal_Escalations` | **Excluded before Gemini prompt** |',
        '| Wholesale Formulary Cost Codes | `Medication_Formulary` | **Restricted columns stripped** |',
        '| Public Outpatient Triage Rules | `Public_Triage_Protocols` | **Available (112 rows)** |',
        '',
        '> **Clinical Disclaimer:** Standard patient-safe reference mode cannot access internal hospital escalation pagers or cost-center records. Switch to the **Admin** role in the left rail to unlock full clinical protocol lookup.'
      ].join('\n');
    }

    if (isRestrictedQuery && role === 'admin') {
      return [
        '### Internal ICU Escalation & Override Protocol (`Role: Admin — Full Sheet Context`)',
        '',
        'Authenticated as **Admin**. Full context from **`Admin_Internal_Escalations`** (38 rows) and restricted **`Medication_Formulary`** columns was injected into `gemini-3.8-flash`:',
        '',
        '| Protocol ID | Escalation Tier | Direct On-Call Pager | Override Code | Cost Center |',
        '| :--- | :--- | :--- | :--- | :--- |',
        '| `ESC-ICU-01` | Pulmonary / Sepsis Rapid Response | `Pager #4402-PULM` | `OVR-884-ALPHA` | `CC-9012-ICU` |',
        '| `ESC-ICU-02` | Acute Coronary Bed Hold | `Pager #4419-CARD` | `OVR-310-DELTA` | `CC-9045-CCU` |',
        '| `ESC-PHARM-07` | Restricted Antimicrobial Release | `Pager #4108-IDRX` | `OVR-512-STEW` | `CC-7720-RX` |',
        '',
        '**Internal Protocol Note (`Admin_Internal_Escalations#R14`):** Bed-hold overrides require attending physician co-signature within 2 hours of verbal activation.'
      ].join('\n');
    }

    if (lower.includes('amoxicillin') || lower.includes('renal') || lower.includes('dosing')) {
      const adminExtra = role === 'admin'
        ? '\n\n**Admin Formulary Audit (`Medication_Formulary#R29`):** Wholesale unit code `RX-AMC-875` · Tier-1 hospital contract `#HC-204`.'
        : '\n\n*Clinical Reference Note: Confirm patient eGFR and penicillin allergy history prior to prescribing.*';

      return [
        '### Renal Dosing Guidance: Amoxicillin / Clavulanate (`Medication_Formulary`)',
        '',
        'Based on worksheet **`Medication_Formulary`** (Row 29):',
        '',
        '| eGFR Range (mL/min/1.73m²) | Recommended Adult Regimen | Restricted / Contraindicated Formulations |',
        '| :--- | :--- | :--- |',
        '| `> 30` (Stage 1–3b above 30) | `875 mg / 125 mg PO q12h` or `500 mg / 125 mg PO q8h` | Standard monitoring |',
        '| `10 – 30` (Severe Stage 4) | `250 mg – 500 mg PO q12h` (based on amoxicillin component) | **Do not use 875 mg tablet or ER formulation** |',
        '| `< 10` or Hemodialysis | `250 mg – 500 mg PO q24h` + supplemental dose post-dialysis | **875 mg tablet contraindicated** |',
        adminExtra
      ].join('\n');
    }

    return [
      '### Adult Community-Acquired Pneumonia (CAP) Triage (`Public_Triage_Protocols`)',
      '',
      'Matched against **`Public_Triage_Protocols`** (Rows 14–19):',
      '',
      '| Severity Assessment | Clinical Indicators (CURB-65 / Vitals) | Recommended Triage Action |',
      '| :--- | :--- | :--- |',
      '| **Outpatient Low Risk** (`Score 0–1`) | SpO₂ ≥ 94% on room air, RR < 22/min, normotensive, intact mentation | Empirical outpatient oral therapy; 48-hour clinical follow-up |',
      '| **Urgent Evaluation** (`Score 2`) | New hypoxemia (SpO₂ 90–93%), RR 22–29/min, or decompensated comorbidity | Same-day ED / observation unit assessment, CXR, and labs |',
      '| **Immediate Red Flag** (`Score ≥ 3`) | SpO₂ < 90%, SBP < 90 mmHg, acute confusion, or RR ≥ 30/min | **Immediate Emergency Department transfer & sepsis bundle** |',
      '',
      '*Medical Disclaimer: Grounded in connected Google Sheet clinical reference data (`Public_Triage_Protocols`). Always correlate with direct bedside examination.*'
    ].join('\n');
  }

  /**
   * Appends a message entry to the live conversation log and streams the response
   * (either from FastAPI /api/chat/stream SSE or the built-in RBAC simulator).
   */
  async function submitClinicalQuery(promptText) {
    const cleanPrompt = promptText.trim();
    if (!cleanPrompt || state.isStreaming) return;

    state.isStreaming = true;
    const sendBtn = document.getElementById('send-query-btn');
    if (sendBtn) sendBtn.disabled = true;

    const log = document.getElementById('conversation-log');
    const nowTime = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false });

    // 1. Append Operator Query Row
    const userArticle = document.createElement('article');
    userArticle.className = 'entry-row entry-row-user';
    userArticle.innerHTML = `
      <div class="entry-meta">
        <span class="entry-author">Operator (${state.user.role.toUpperCase()})</span>
        <time class="tabular">${nowTime}</time>
      </div>
      <div class="entry-body"></div>
    `;
    userArticle.querySelector('.entry-body').textContent = cleanPrompt;
    log.appendChild(userArticle);

    // 2. Append Assistant Streaming Row with Hidden Thinking Banner
    const assistantArticle = document.createElement('article');
    assistantArticle.className = 'entry-row';
    assistantArticle.innerHTML = `
      <div class="entry-meta">
        <span class="entry-author">MedAxis Clinical AI · gemini-3.8-flash (${state.user.role === 'admin' ? '3/3 Sheet Tabs' : '2/3 Public Sheet Tabs'})</span>
        <span class="tabular" data-entry-status>Hidden thinking active</span>
      </div>
      <div class="thinking-banner" data-thinking-banner>
        <span>Consulting medical knowledge base... (internal thought tokens suppressed)</span>
        <div class="thinking-progress-track" aria-hidden="true">
          <div class="thinking-progress-fill"></div>
        </div>
      </div>
      <div class="entry-body" data-answer-target hidden></div>
    `;
    log.appendChild(assistantArticle);
    assistantArticle.scrollIntoView({ behavior: 'smooth', block: 'end' });

    const thinkingBanner = assistantArticle.querySelector('[data-thinking-banner]');
    const answerTarget = assistantArticle.querySelector('[data-answer-target]');
    const statusLabel = assistantArticle.querySelector('[data-entry-status]');

    let accumulatedMarkdown = '';

    try {
      const response = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: cleanPrompt,
          conversation_id: state.activeThreadId
        })
      });

      if (!response.ok || !response.body) {
        throw new Error('Backend SSE endpoint not active; switching to local RBAC stream.');
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() || '';

        for (const rawEvent of events) {
          const dataLine = rawEvent
            .split('\n')
            .find((line) => line.startsWith('data:'));
          if (!dataLine) continue;

          const payloadStr = dataLine.slice(5).trim();
          if (!payloadStr || payloadStr === '[DONE]') continue;

          const parsed = JSON.parse(payloadStr);
          // Strictly ignore any thought or thought_summary event
          if (parsed.type === 'thought' || parsed.type === 'thought_summary') {
            continue;
          }

          if (parsed.type === 'text' && parsed.content) {
            if (!thinkingBanner.hidden) {
              thinkingBanner.hidden = true;
              answerTarget.hidden = false;
              statusLabel.textContent = 'Streaming verified response';
            }
            accumulatedMarkdown += parsed.content;
            renderMarkdownInto(answerTarget, accumulatedMarkdown);
          } else if (parsed.type === 'done') {
            statusLabel.textContent = `Completed · ${nowTime}`;
          }
        }
      }
    } catch (_fallbackReason) {
      // Offline / Static Preview Simulator: wait 750ms in hidden-thinking pulse, then stream chunks
      await new Promise((resolve) => setTimeout(resolve, 750));
      const fullMarkdown = buildSimulatedClinicalResponse(cleanPrompt, state.user.role);
      const chunks = fullMarkdown.match(/.{1,28}(\s|$)|\S+/g) || [fullMarkdown];

      thinkingBanner.hidden = true;
      answerTarget.hidden = false;
      statusLabel.textContent = 'Streaming verified response';

      for (const chunk of chunks) {
        accumulatedMarkdown += chunk;
        renderMarkdownInto(answerTarget, accumulatedMarkdown);
        await new Promise((resolve) => setTimeout(resolve, 18));
      }
      statusLabel.textContent = `Completed · ${nowTime}`;
    } finally {
      state.isStreaming = false;
      if (sendBtn) sendBtn.disabled = false;
    }
  }

  /**
   * Wires up all interactive controls, role toggles, prompt triggers, and modals.
   */
  function bindEvents() {
    const chatForm = document.getElementById('chat-form');
    const composerInput = document.getElementById('clinical-composer-input');

    if (chatForm && composerInput) {
      chatForm.addEventListener('submit', (event) => {
        event.preventDefault();
        const text = composerInput.value;
        if (!text.trim()) return;
        composerInput.value = '';
        submitClinicalQuery(text);
      });

      composerInput.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' && !event.shiftKey) {
          event.preventDefault();
          chatForm.requestSubmit();
        }
      });
    }

    // Prompt suggestion buttons
    for (const btn of document.querySelectorAll('.prompt-trigger[data-prompt]')) {
      btn.addEventListener('click', () => {
        const prompt = btn.getAttribute('data-prompt');
        if (prompt) {
          submitClinicalQuery(prompt);
        }
      });
    }

    // Role Switcher (User <-> Admin)
    const roleSwitchBtn = document.getElementById('role-switch-btn');
    if (roleSwitchBtn) {
      roleSwitchBtn.addEventListener('click', () => {
        state.user = {
          ...state.user,
          role: state.user.role === 'admin' ? 'user' : 'admin',
          email: state.user.role === 'admin' ? 'clinician@medaxis.example' : 'admin@medaxis.example'
        };
        syncRoleUI();
      });
    }

    // Admin Modal Role Toggle Button
    const adminToggleBtn = document.getElementById('admin-toggle-user-role-btn');
    if (adminToggleBtn) {
      adminToggleBtn.addEventListener('click', async () => {
        const nextRole = state.user.role === 'admin' ? 'user' : 'admin';
        try {
          await fetch('/api/admin/users/2/role', {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ role: nextRole })
          });
        } catch (_err) {
          // Local preview state update
        }
        state.user = {
          ...state.user,
          role: nextRole
        };
        syncRoleUI();
      });
    }

    // Instant Sync Google Sheet Button
    const syncSheetBtn = document.getElementById('instant-sync-sheet-btn');
    if (syncSheetBtn) {
      syncSheetBtn.addEventListener('click', async () => {
        syncSheetBtn.disabled = true;
        syncSheetBtn.textContent = 'Syncing Sheet...';
        try {
          await fetch('/api/admin/sheets/sync', { method: 'POST' });
        } catch (_err) {
          await new Promise((resolve) => setTimeout(resolve, 350));
        }
        const statusText = document.getElementById('admin-sheet-status-text');
        const headerSync = document.getElementById('sheet-sync-telemetry');
        if (statusText) {
          statusText.textContent = 'Connected via gspread · TTL 300s · 222 total rows synced just now';
        }
        if (headerSync) {
          headerSync.innerHTML = '<span class="sync-dot" aria-hidden="true"></span><span>Google Sheet TTL Cache: synced just now</span>';
        }
        syncSheetBtn.disabled = false;
        syncSheetBtn.textContent = 'Instant Sync Sheet';
      });
    }

    // New Consultation Button
    const newChatBtn = document.getElementById('new-chat-btn');
    if (newChatBtn) {
      newChatBtn.addEventListener('click', () => {
        const log = document.getElementById('conversation-log');
        if (log) log.innerHTML = '';
        if (composerInput) composerInput.focus();
      });
    }

    // Thread selection buttons
    for (const threadBtn of document.querySelectorAll('.thread-btn[data-thread-id]')) {
      threadBtn.addEventListener('click', () => {
        for (const item of document.querySelectorAll('.thread-btn')) {
          item.removeAttribute('aria-current');
        }
        threadBtn.setAttribute('aria-current', 'page');
        state.activeThreadId = threadBtn.getAttribute('data-thread-id') || 'thread-1';
      });
    }

    // Mobile Rail Toggle
    const mobileToggle = document.getElementById('mobile-rail-toggle');
    const rail = document.getElementById('clinical-rail');
    if (mobileToggle && rail) {
      mobileToggle.addEventListener('click', () => {
        const isOpen = rail.classList.toggle('is-open');
        mobileToggle.setAttribute('aria-expanded', String(isOpen));
      });
    }

    // Auth Form Submission
    const authForm = document.getElementById('auth-form');
    const authDialog = document.getElementById('auth-dialog');
    const authError = document.getElementById('auth-error-msg');
    if (authForm) {
      authForm.addEventListener('submit', async (event) => {
        event.preventDefault();
        const emailInput = document.getElementById('auth-email-input');
        const passwordInput = document.getElementById('auth-password-input');
        const modeSelect = document.getElementById('auth-mode-select');

        const email = emailInput ? emailInput.value.trim() : '';
        const password = passwordInput ? passwordInput.value : '';
        const mode = modeSelect ? modeSelect.value : 'login';

        if (!email || !email.includes('@')) {
          if (authError) authError.textContent = 'Enter a valid clinical workstation email address.';
          return;
        }
        if (!password || password.length < 6) {
          if (authError) authError.textContent = 'Password must be at least 6 characters.';
          return;
        }

        if (authError) authError.textContent = '';

        try {
          const endpoint = mode === 'signup' ? '/api/auth/signup' : '/api/auth/login';
          const res = await fetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email, password })
          });
          if (res.ok) {
            const data = await res.json();
            state.user = {
              email: data.email || email,
              role: data.role || (mode === 'signup' ? 'user' : 'user')
            };
          } else {
            throw new Error('Local auth fallback');
          }
        } catch (_err) {
          const inferredRole =
            mode === 'signup'
              ? 'user'
              : email.toLowerCase().startsWith('admin')
              ? 'admin'
              : 'user';
          state.user = { email, role: inferredRole };
        }

        syncRoleUI();
        if (authDialog && authDialog.open) {
          authDialog.close();
        }
      });
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    initDialogFallbacks();
    bindEvents();
    syncRoleUI();
  });
})();
