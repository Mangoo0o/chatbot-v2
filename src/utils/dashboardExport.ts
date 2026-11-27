import type {ChartKpiSpec, ChartSpec} from '../components/ChatChartCard';

// Guards Excel/Sheets formula injection including leading whitespace/NBSP before trigger characters
const CSV_FORMULA_PREFIX_RE = /^(?:[=+\-@\t\r\n]|[\s\u00A0]+[=+\-@])/;

function readOwnCell(
  row: Record<string, string | number>,
  key: string,
): string | number {
  return Object.hasOwn(row, key) ? row[key] : '';
}

export function sanitizeCsvCell(raw: string | number | undefined | null): string {
  const text = String(raw ?? '');
  const guarded = CSV_FORMULA_PREFIX_RE.test(text) ? `'${text}` : text;
  if (/[",\r\n]/.test(guarded)) {
    return `"${guarded.replace(/"/g, '""')}"`;
  }
  return guarded;
}

export function escapeHtml(raw: string | number | undefined | null): string {
  return String(raw ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function buildCsvContent(
  title: string,
  subtitle: string | undefined,
  kpis: ChartKpiSpec[],
  charts: ChartSpec[],
): string {
  const lines: string[] = [
    [sanitizeCsvCell('Dashboard'), sanitizeCsvCell(title)].join(','),
  ];
  if (subtitle) {
    lines.push([sanitizeCsvCell('Scope'), sanitizeCsvCell(subtitle)].join(','));
  }
  if (kpis.length > 0) {
    lines.push('');
    lines.push(['KPI', 'Value'].map(sanitizeCsvCell).join(','));
    for (const kpi of kpis) {
      lines.push(
        [sanitizeCsvCell(kpi.label), sanitizeCsvCell(kpi.value)].join(','),
      );
    }
  }
  for (const chart of charts) {
    lines.push('');
    lines.push(
      [sanitizeCsvCell('Chart'), sanitizeCsvCell(chart.title)].join(','),
    );
    if (chart.referenceLine) {
      lines.push(
        [
          sanitizeCsvCell('Benchmark'),
          sanitizeCsvCell(chart.referenceLine.label),
          sanitizeCsvCell(chart.referenceLine.value),
        ].join(','),
      );
    }
    const headers = [chart.xKey, ...chart.series.map(s => s.label)];
    lines.push(headers.map(sanitizeCsvCell).join(','));
    for (const row of chart.data) {
      const cells = [
        sanitizeCsvCell(readOwnCell(row, chart.xKey)),
        ...chart.series.map(s => sanitizeCsvCell(readOwnCell(row, s.key))),
      ];
      lines.push(cells.join(','));
    }
  }
  return lines.join('\r\n');
}

export function downloadDashboardCsv(
  title: string,
  subtitle: string | undefined,
  kpis: ChartKpiSpec[],
  charts: ChartSpec[],
): void {
  const csv = buildCsvContent(title, subtitle, kpis, charts);
  // Prepend UTF-8 BOM so Microsoft Excel preserves Philippine Peso (₱) and diacritics
  const blob = new Blob(['\uFEFF', csv], {type: 'text/csv;charset=utf-8;'});
  const url = URL.createObjectURL(blob);
  const slug =
    title
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'hamaka-dashboard';
  const link = document.createElement('a');
  link.href = url;
  link.download = `${slug}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function printDashboardReport(
  title: string,
  subtitle: string | undefined,
  badge: string | undefined,
  kpis: ChartKpiSpec[],
  charts: ChartSpec[],
): void {
  const previousFocus =
    document.activeElement instanceof HTMLElement
      ? document.activeElement
      : null;

  const generatedAt = new Date().toLocaleString();
  const kpiHtml = kpis
    .map(
      kpi =>
        `<div class="kpi"><div class="kpi-label">${escapeHtml(kpi.label)}</div><div class="kpi-val">${escapeHtml(kpi.value)}</div></div>`,
    )
    .join('');

  const chartTablesHtml = charts
    .map(chart => {
      const headCells = [chart.xKey, ...chart.series.map(s => s.label)]
        .map(h => `<th>${escapeHtml(h)}</th>`)
        .join('');
      const bodyRows = chart.data
        .map(row => {
          const cells = [
            readOwnCell(row, chart.xKey),
            ...chart.series.map(s => readOwnCell(row, s.key)),
          ]
            .map(v => `<td>${escapeHtml(v)}</td>`)
            .join('');
          return `<tr>${cells}</tr>`;
        })
        .join('');
      const benchmarkHtml = chart.referenceLine
        ? `<p class="sub">Benchmark: ${escapeHtml(chart.referenceLine.label)}${
            chart.referenceLine.label.includes(String(chart.referenceLine.value))
              ? ''
              : ` (${escapeHtml(chart.referenceLine.value)})`
          }</p>`
        : '';
      return `
        <section class="panel">
          <h2>${escapeHtml(chart.title)}</h2>
          ${chart.subtitle ? `<p class="sub">${escapeHtml(chart.subtitle)}</p>` : ''}
          ${benchmarkHtml}
          <table><thead><tr>${headCells}</tr></thead><tbody>${bodyRows}</tbody></table>
        </section>`;
    })
    .join('');

  const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';" />
<title>${escapeHtml(title)}</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; color: #111827; margin: 24px; }
  header { border-bottom: 1px solid #d1d5db; padding-bottom: 12px; margin-bottom: 16px; }
  h1 { font-size: 20px; margin: 0 0 4px 0; }
  .meta { font-size: 12px; color: #4b5563; margin: 0; }
  .kpis { display: grid; grid-template-columns: repeat(4, minmax(120px, 1fr)); gap: 10px; margin-bottom: 18px; }
  .kpi { border: 1px solid #e5e7eb; border-radius: 8px; padding: 10px 12px; background: #f9fafb; }
  .kpi-label { font-size: 11px; color: #6b7280; margin-bottom: 4px; }
  .kpi-val { font-size: 18px; font-weight: 600; }
  .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
  .panel { border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px; break-inside: avoid; }
  .panel h2 { font-size: 14px; margin: 0 0 2px 0; }
  .sub { font-size: 11px; color: #6b7280; margin: 0 0 8px 0; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { border-bottom: 1px solid #e5e7eb; padding: 5px 6px; text-align: left; }
  th { font-weight: 600; background: #f3f4f6; }
  @media print { body { margin: 12px; } }
</style>
</head>
<body>
  <header>
    <h1>${escapeHtml(title)}</h1>
    <p class="meta">${badge ? `${escapeHtml(badge)} · ` : ''}${subtitle ? `${escapeHtml(subtitle)} · ` : ''}Generated by HAMAKA (${escapeHtml(generatedAt)})</p>
  </header>
  ${kpis.length > 0 ? `<div class="kpis">${kpiHtml}</div>` : ''}
  <div class="grid">${chartTablesHtml}</div>
</body>
</html>`;

  const iframe = document.createElement('iframe');
  iframe.setAttribute('aria-hidden', 'true');
  iframe.tabIndex = -1;
  iframe.style.position = 'fixed';
  iframe.style.width = '0';
  iframe.style.height = '0';
  iframe.style.border = '0';
  document.body.appendChild(iframe);

  let cleaned = false;
  let fallbackTimerId: number | null = null;
  const cleanup = () => {
    if (cleaned) return;
    cleaned = true;
    if (fallbackTimerId !== null) {
      window.clearTimeout(fallbackTimerId);
      fallbackTimerId = null;
    }
    if (iframe.parentNode) {
      iframe.parentNode.removeChild(iframe);
    }
    if (previousFocus && previousFocus.isConnected) {
      previousFocus.focus({preventScroll: true});
    }
  };

  iframe.onerror = cleanup;
  iframe.onload = () => {
    const win = iframe.contentWindow;
    if (!win) {
      cleanup();
      return;
    }
    win.onafterprint = cleanup;
    win.focus();
    win.print();
    fallbackTimerId = window.setTimeout(cleanup, 60_000);
  };
  iframe.srcdoc = html;
}
