import type {ChartKpiSpec, ChartSpec} from '../components/ChatChartCard';

// Guards Excel/Sheets formula injection including leading whitespace/NBSP before trigger characters
const CSV_FORMULA_PREFIX_RE = /^(?:[=+\-@\t\r\n]|[\s\u00A0]+[=+\-@])/;
const CSS_VAR_RE = /var\(\s*(--[a-zA-Z0-9_-]+)(?:\s*,\s*([^()]+))?\s*\)/g;

const PRINT_TOKEN_OVERRIDES: Readonly<Record<string, string>> = {
  '--color-text-primary': '#111827',
  '--color-text-secondary': '#374151',
  '--color-border': '#d1d5db',
  '--color-background-popover': '#ffffff',
};

const FALLBACK_SERIES_HEX: Readonly<Record<string, string>> = {
  '--color-data-categorical-blue': '#2563eb',
  '--color-data-categorical-teal': '#0d9488',
  '--color-data-categorical-purple': '#7c3aed',
  '--color-data-categorical-orange': '#ea580c',
  '--color-data-categorical-green': '#16a34a',
  '--color-data-categorical-pink': '#db2777',
  '--color-data-categorical-cyan': '#0891b2',
  '--color-data-categorical-indigo': '#4f46e5',
};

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
  const slug = slugifyFilename(title);
  const link = document.createElement('a');
  link.href = url;
  link.download = `${slug}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function safeAttrSelectorValue(raw: string): string {
  if (typeof CSS !== 'undefined' && typeof CSS.escape === 'function') {
    return CSS.escape(raw);
  }
  return raw.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
}

function slugifyFilename(title: string): string {
  return (
    title
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'hamaka-dashboard'
  );
}

/** Normalizes non-WinAnsi symbols (e.g. ₱, en-dash, middle dot) so built-in PDF Helvetica never garbles them. */
function toPdfText(raw: string | number | undefined | null): string {
  return String(raw ?? '')
    .replace(/₱/g, 'PHP ')
    .replace(/[–—]/g, '-')
    .replace(/·/g, ' | ')
    .replace(/…/g, '...')
    .replace(/≤/g, '<=')
    .replace(/≥/g, '>=')
    .replace(/[^\x20-\x7E\u00A0-\u00FF]/g, '');
}

/** Extracts the light-mode argument from CSS `light-dark(lightVal, darkVal)` so isolated PDF SVGs always get print-safe colors. */
function unwrapLightDark(raw: string): string {
  let out = raw;
  let guard = 0;
  while (out.includes('light-dark(') && guard < 6) {
    guard += 1;
    const start = out.indexOf('light-dark(');
    const argsStart = start + 'light-dark('.length;
    let depth = 1;
    let commaIdx = -1;
    let endIdx = -1;
    for (let i = argsStart; i < out.length; i += 1) {
      const ch = out[i];
      if (ch === '(') depth += 1;
      else if (ch === ')') {
        depth -= 1;
        if (depth === 0) {
          endIdx = i;
          break;
        }
      } else if (ch === ',' && depth === 1 && commaIdx === -1) {
        commaIdx = i;
      }
    }
    if (endIdx === -1 || commaIdx === -1) {
      break;
    }
    const lightPart = out.slice(argsStart, commaIdx).trim();
    out = `${out.slice(0, start)}${lightPart}${out.slice(endIdx + 1)}`;
  }
  return out;
}

function resolveCssVarsForPrint(
  rawValue: string,
  computed: CSSStyleDeclaration,
): string {
  let resolved = rawValue;
  for (let pass = 0; pass < 4; pass += 1) {
    let changed = false;
    resolved = resolved.replace(
      CSS_VAR_RE,
      (_match, varName: string, fallback?: string) => {
        changed = true;
        if (Object.hasOwn(PRINT_TOKEN_OVERRIDES, varName)) {
          return PRINT_TOKEN_OVERRIDES[varName];
        }
        const liveVal = computed.getPropertyValue(varName).trim();
        if (liveVal) {
          return liveVal;
        }
        if (Object.hasOwn(FALLBACK_SERIES_HEX, varName)) {
          return FALLBACK_SERIES_HEX[varName];
        }
        return fallback?.trim() || '#2563eb';
      },
    );
    resolved = unwrapLightDark(resolved);
    if (!changed && !resolved.includes('light-dark(')) {
      break;
    }
  }
  return resolved;
}

function parseRgbColor(colorStr: string): [number, number, number] {
  const clean = unwrapLightDark(colorStr).trim();
  const hexMatch = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(clean);
  if (hexMatch) {
    const rawHex = hexMatch[1];
    const fullHex =
      rawHex.length === 3
        ? rawHex
            .split('')
            .map(c => `${c}${c}`)
            .join('')
        : rawHex;
    const n = parseInt(fullHex, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  const rgbMatch = /rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i.exec(clean);
  if (rgbMatch) {
    return [Number(rgbMatch[1]), Number(rgbMatch[2]), Number(rgbMatch[3])];
  }
  return [37, 99, 235];
}

interface CapturedLegendItem {
  label: string;
  color: [number, number, number];
}

interface CapturedChartVisual {
  dataUrl: string;
  widthPx: number;
  heightPx: number;
  legend: CapturedLegendItem[];
}

function extractLegendItems(
  panelEl: Element,
  computedRoot: CSSStyleDeclaration,
): CapturedLegendItem[] {
  const items: CapturedLegendItem[] = [];
  const legendNodes = panelEl.querySelectorAll('.recharts-legend-item');
  for (const node of Array.from(legendNodes).slice(0, 12)) {
    const label = (node.textContent ?? '').trim();
    if (!label) continue;
    // Query SVG shape primitives first (Recharts LineChart wraps <path stroke=...> inside <g class="recharts-legend-icon">)
    const shapeEl = node.querySelector(
      '.recharts-legend-icon path, .recharts-legend-icon line, .recharts-legend-icon rect, .recharts-legend-icon circle, .recharts-surface path, .recharts-surface rect, .recharts-legend-icon',
    );
    let colorStr = '#2563eb';
    if (shapeEl) {
      const attrFill = shapeEl.getAttribute('fill');
      const attrStroke = shapeEl.getAttribute('stroke');
      const rawAttr =
        attrFill && attrFill !== 'none'
          ? attrFill
          : attrStroke && attrStroke !== 'none'
            ? attrStroke
            : '';
      if (rawAttr) {
        colorStr = resolveCssVarsForPrint(rawAttr, computedRoot);
      } else {
        const cs = window.getComputedStyle(shapeEl);
        const computedColor =
          cs.stroke && cs.stroke !== 'none' && cs.stroke !== 'rgb(0, 0, 0)'
            ? cs.stroke
            : cs.fill && cs.fill !== 'none' && cs.fill !== 'rgb(0, 0, 0)'
              ? cs.fill
              : '';
        if (computedColor) {
          colorStr = resolveCssVarsForPrint(computedColor, computedRoot);
        }
      }
    }
    items.push({label: toPdfText(label), color: parseRgbColor(colorStr)});
  }
  return items;
}

async function rasterizeSvgToPng(
  svgEl: SVGSVGElement,
  computedRoot: CSSStyleDeclaration,
): Promise<{dataUrl: string; widthPx: number; heightPx: number} | null> {
  const rect = svgEl.getBoundingClientRect();
  const width = Math.max(
    120,
    Math.round(rect.width || Number(svgEl.getAttribute('width')) || 520),
  );
  const height = Math.max(
    120,
    Math.round(rect.height || Number(svgEl.getAttribute('height')) || 240),
  );

  const clone = svgEl.cloneNode(true) as SVGSVGElement;
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  clone.setAttribute('width', String(width));
  clone.setAttribute('height', String(height));
  if (!clone.getAttribute('viewBox')) {
    clone.setAttribute('viewBox', `0 0 ${width} ${height}`);
  }

  const allNodes = [clone, ...Array.from(clone.querySelectorAll('*'))];
  for (const el of allNodes) {
    for (const attr of ['fill', 'stroke', 'color', 'stop-color', 'style']) {
      const val = el.getAttribute(attr);
      if (val && (val.includes('var(') || val.includes('light-dark('))) {
        el.setAttribute(attr, resolveCssVarsForPrint(val, computedRoot));
      }
    }
    if (el.tagName.toLowerCase() === 'text' || el.tagName.toLowerCase() === 'tspan') {
      el.setAttribute('font-family', 'Helvetica, Arial, sans-serif');
      const fill = el.getAttribute('fill');
      if (!fill || fill === 'currentColor') {
        el.setAttribute('fill', '#374151');
      }
    }
  }

  const serialized = new XMLSerializer().serializeToString(clone);
  const svgBlob = new Blob([serialized], {
    type: 'image/svg+xml;charset=utf-8',
  });
  const url = URL.createObjectURL(svgBlob);

  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error('Failed to load chart SVG'));
      image.src = url;
    });

    const scale = 2.5;
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return null;
    }
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.scale(scale, scale);
    ctx.drawImage(img, 0, 0, width, height);
    return {
      dataUrl: canvas.toDataURL('image/png'),
      widthPx: width,
      heightPx: height,
    };
  } catch {
    return null;
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function capturePanelVisuals(
  containerEl: Element | null,
): Promise<Array<CapturedChartVisual | null>> {
  if (!containerEl) {
    return [];
  }
  const computedRoot = window.getComputedStyle(containerEl);
  const panels = Array.from(
    containerEl.querySelectorAll('[data-chart-export-panel="true"]'),
  );
  // Extract legends synchronously BEFORE awaiting image rasterization (prevents detached-DOM race)
  const snapshots = panels.map(panel => ({
    svgEl: (panel.querySelector('.recharts-wrapper > svg.recharts-surface') ??
      panel.querySelector('svg.recharts-surface')) as SVGSVGElement | null,
    legend: extractLegendItems(panel, computedRoot),
  }));

  return Promise.all(
    snapshots.map(async snap => {
      if (!snap.svgEl) {
        return null;
      }
      const raster = await rasterizeSvgToPng(snap.svgEl, computedRoot);
      if (!raster) {
        return null;
      }
      return {
        ...raster,
        legend: snap.legend,
      };
    }),
  );
}

export interface DownloadDashboardPdfOptions {
  title: string;
  subtitle?: string;
  badge?: string;
  kpis: ChartKpiSpec[];
  charts: ChartSpec[];
  containerEl: Element | null;
}

/**
 * Generates and directly downloads a high-DPI visual PDF report preserving the actual
 * rendered Recharts graphs (Bar, Horizontal Bar, Line, Area, Pie, ReferenceLine benchmarks,
 * legends, and KPI summary strip) without converting graphs into number-only tables.
 */
export async function downloadDashboardPdf({
  title,
  subtitle,
  badge,
  kpis,
  charts,
  containerEl,
}: DownloadDashboardPdfOptions): Promise<void> {
  const [{jsPDF}, capturedVisuals] = await Promise.all([
    import('jspdf'),
    capturePanelVisuals(containerEl),
  ]);

  const doc = new jsPDF({
    orientation: 'landscape',
    unit: 'mm',
    format: 'a4',
    compress: true,
  });

  const pageW = doc.internal.pageSize.getWidth(); // 297mm
  const pageH = doc.internal.pageSize.getHeight(); // 210mm
  const margin = 12;
  const contentW = pageW - margin * 2;
  const footerReserve = 10;
  let cursorY = margin;

  // 1. Header Banner (measured line wrapping so long titles/subtitles never overlap)
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(14);
  doc.setTextColor(17, 24, 39);
  const titleLines = doc.splitTextToSize(toPdfText(title), contentW) as string[];
  const visibleTitleLines = titleLines.slice(0, 2);
  doc.text(visibleTitleLines, margin, cursorY + 5);
  cursorY += visibleTitleLines.length * 5.8 + 1;

  const metaParts = [
    badge ? toPdfText(badge) : '',
    subtitle ? toPdfText(subtitle) : '',
    `Generated ${toPdfText(new Date().toLocaleString())}`,
  ].filter(Boolean);
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.5);
  doc.setTextColor(75, 85, 99);
  const metaLines = doc.splitTextToSize(metaParts.join('  |  '), contentW) as string[];
  const visibleMetaLines = metaLines.slice(0, 2);
  doc.text(visibleMetaLines, margin, cursorY + 3.2);
  cursorY += visibleMetaLines.length * 4 + 2.5;

  doc.setDrawColor(209, 213, 219);
  doc.setLineWidth(0.3);
  doc.line(margin, cursorY, pageW - margin, cursorY);
  cursorY += 4;

  // 2. KPI Summary Strip
  if (kpis.length > 0) {
    const visibleKpis = kpis.slice(0, 4);
    const kpiGap = 4;
    const kpiW = (contentW - kpiGap * (visibleKpis.length - 1)) / visibleKpis.length;
    const kpiH = 15.5;

    visibleKpis.forEach((kpi, idx) => {
      const x = margin + idx * (kpiW + kpiGap);
      doc.setFillColor(249, 250, 251);
      doc.setDrawColor(229, 231, 235);
      doc.roundedRect(x, cursorY, kpiW, kpiH, 2, 2, 'FD');

      doc.setFont('helvetica', 'normal');
      doc.setFontSize(7.5);
      doc.setTextColor(107, 114, 128);
      const lblLine = (doc.splitTextToSize(toPdfText(kpi.label), kpiW - 6) as string[])[0] ?? '';
      doc.text(lblLine, x + 3, cursorY + 5.2);

      doc.setFont('helvetica', 'bold');
      doc.setFontSize(10.5);
      doc.setTextColor(17, 24, 39);
      const valLine = (doc.splitTextToSize(toPdfText(kpi.value), kpiW - 6) as string[])[0] ?? '';
      doc.text(valLine, x + 3, cursorY + 11.8);
    });

    cursorY += kpiH + 5;
  }

  // 3. Group charts into visual rows (full-span = 1 per row, half-span = 2 per row)
  type RowSlot = {chart: ChartSpec; visual: CapturedChartVisual | null; full: boolean};
  const rows: RowSlot[][] = [];
  let pendingHalf: RowSlot | null = null;

  charts.forEach((chart, idx) => {
    const visual = capturedVisuals[idx] ?? null;
    const isFull = chart.span === 'full' || charts.length === 1;
    if (isFull) {
      if (pendingHalf) {
        rows.push([pendingHalf]);
        pendingHalf = null;
      }
      rows.push([{chart, visual, full: true}]);
    } else if (pendingHalf) {
      rows.push([pendingHalf, {chart, visual, full: false}]);
      pendingHalf = null;
    } else {
      pendingHalf = {chart, visual, full: false};
    }
  });
  if (pendingHalf) {
    rows.push([pendingHalf]);
  }

  // 4. Render each row of visual chart cards with automatic multi-page pagination
  const colGap = 5;
  const rowGap = 5;
  const maxPageCardH = pageH - margin - footerReserve;

  for (const rowSlots of rows) {
    const isFullRow = rowSlots.length === 1 && rowSlots[0].full;
    const slotW = isFullRow ? contentW : (contentW - colGap) / 2;
    const hasTallVertical = rowSlots.some(
      s => s.chart.layout === 'vertical' && s.chart.data.length >= 7,
    );
    const desiredH = isFullRow
      ? hasTallVertical
        ? 126
        : 88
      : hasTallVertical
        ? 86
        : 74;
    const cardH = Math.min(desiredH, maxPageCardH);

    if (cursorY + cardH > pageH - footerReserve) {
      doc.addPage();
      cursorY = margin;
    }

    rowSlots.forEach((slot, slotIdx) => {
      const cardX = margin + slotIdx * (slotW + colGap);
      doc.setFillColor(255, 255, 255);
      doc.setDrawColor(229, 231, 235);
      doc.setLineWidth(0.3);
      doc.roundedRect(cardX, cursorY, slotW, cardH, 2.5, 2.5, 'FD');

      const innerX = cardX + 3.5;
      const innerW = slotW - 7;
      let innerY = cursorY + 5.2;

      doc.setFont('helvetica', 'bold');
      doc.setFontSize(9.5);
      doc.setTextColor(17, 24, 39);
      const panelTitleLine = (doc.splitTextToSize(toPdfText(slot.chart.title), innerW) as string[])[0] ?? '';
      doc.text(panelTitleLine, innerX, innerY);

      const subParts = [
        slot.chart.subtitle ? toPdfText(slot.chart.subtitle) : '',
        slot.chart.referenceLine
          ? `Benchmark: ${toPdfText(slot.chart.referenceLine.label)}`
          : '',
      ].filter(Boolean);
      if (subParts.length > 0) {
        innerY += 3.8;
        doc.setFont('helvetica', 'normal');
        doc.setFontSize(7.5);
        doc.setTextColor(107, 114, 128);
        const subLine = (doc.splitTextToSize(subParts.join('  |  '), innerW) as string[])[0] ?? '';
        doc.text(subLine, innerX, innerY);
      }

      const legendItems = slot.visual?.legend ?? [];
      // Reserve 1 or 2 legend rows if legend entries exist
      const legendReserve = legendItems.length > 5 ? 9.5 : legendItems.length > 0 ? 5.5 : 0;
      const imgTop = innerY + 2.5;
      const availH = Math.max(20, cursorY + cardH - imgTop - legendReserve - 2.5);

      if (slot.visual) {
        const aspect = slot.visual.widthPx / Math.max(1, slot.visual.heightPx);
        let drawW = innerW;
        let drawH = drawW / aspect;
        if (drawH > availH) {
          drawH = availH;
          drawW = drawH * aspect;
        }
        const drawX = innerX + (innerW - drawW) / 2;
        const drawY = imgTop + (availH - drawH) / 2;
        doc.addImage(
          slot.visual.dataUrl,
          'PNG',
          drawX,
          drawY,
          drawW,
          drawH,
          undefined,
          'FAST',
        );
      } else {
        doc.setFont('helvetica', 'italic');
        doc.setFontSize(8);
        doc.setTextColor(156, 163, 175);
        doc.text('Chart graphic unavailable', innerX, imgTop + 10);
      }

      // Draw crisp wrapped legend rows (up to 2 lines)
      if (legendItems.length > 0) {
        let legX = innerX;
        let legRow = 0;
        const firstRowY = cursorY + cardH - (legendReserve > 6 ? 6.8 : 3.2);
        doc.setFont('helvetica', 'normal');
        doc.setFontSize(7);
        for (const item of legendItems) {
          const textW = doc.getTextWidth(item.label);
          const itemW = 3.4 + textW + 4;
          if (legX + itemW > cardX + slotW - 3) {
            legRow += 1;
            if (legRow >= 2) break;
            legX = innerX;
          }
          const legY = firstRowY + legRow * 3.8;
          doc.setFillColor(item.color[0], item.color[1], item.color[2]);
          doc.rect(legX, legY - 2.1, 2.3, 2.3, 'F');
          doc.setTextColor(55, 65, 81);
          doc.text(item.label, legX + 3.2, legY);
          legX += itemW;
        }
      }
    });

    cursorY += cardH + rowGap;
  }

  // 5. Page numbers & footer on every page
  const totalPages = doc.getNumberOfPages();
  for (let p = 1; p <= totalPages; p += 1) {
    doc.setPage(p);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(7.5);
    doc.setTextColor(156, 163, 175);
    doc.text('HAMAKA Clinical AI  |  DOH-TRC La Union', margin, pageH - 4.5);
    doc.text(`Page ${p} of ${totalPages}`, pageW - margin, pageH - 4.5, {
      align: 'right',
    });
  }

  doc.save(`${slugifyFilename(title)}.pdf`);
}
