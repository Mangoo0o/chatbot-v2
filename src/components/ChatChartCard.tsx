import { useEffect, useId, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  AreaChart,
  Area,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
} from 'recharts';
import { Card } from '@astryxdesign/core/Card';
import { VStack, HStack, Stack, StackItem } from '@astryxdesign/core/Layout';
import { Heading, Text } from '@astryxdesign/core/Text';
import { Divider } from '@astryxdesign/core/Divider';
import { StatusDot } from '@astryxdesign/core/StatusDot';
import { Button } from '@astryxdesign/core/Button';
import { Icon } from '@astryxdesign/core/Icon';
import {
  ToggleButton,
  ToggleButtonGroup,
} from '@astryxdesign/core/ToggleButton';
import { DocumentArrowDownIcon } from '@heroicons/react/24/outline';
import { useAnnounce } from '@astryxdesign/core/hooks';
import {
  downloadDashboardPdf,
  safeAttrSelectorValue,
} from '../utils/dashboardExport';

export type ChartKind = 'bar' | 'line' | 'area' | 'pie';

export interface ChartSeriesSpec {
  key: string;
  label: string;
}

export interface ChartKpiSpec {
  label: string;
  value: string;
}

export interface ChartReferenceLineSpec {
  value: number;
  label: string;
}

export interface ChartSpec {
  title: string;
  subtitle?: string;
  chartType: ChartKind;
  layout?: 'horizontal' | 'vertical';
  span?: 'full' | 'half';
  xKey: string;
  series: ChartSeriesSpec[];
  kpis?: ChartKpiSpec[];
  valueFormat?: 'currency' | 'number' | 'percent';
  currencySymbol?: string;
  referenceLine?: ChartReferenceLineSpec;
  data: Array<Record<string, string | number>>;
}

export interface DashboardSlicerOption {
  id: string;
  label: string;
}

export interface DashboardSlicerSpec {
  group: string;
  label: string;
  options: DashboardSlicerOption[];
}

export interface DashboardSliceSpec {
  subtitle?: string;
  kpis: ChartKpiSpec[];
  charts: ChartSpec[];
}

export interface DashboardSpec {
  title: string;
  subtitle?: string;
  badge?: string;
  kpis: ChartKpiSpec[];
  charts: ChartSpec[];
  slicers?: DashboardSlicerSpec[];
  slices?: Record<string, DashboardSliceSpec>;
}

export type AssistantContentSegment =
  | { type: 'markdown'; content: string }
  | { type: 'chart'; spec: ChartSpec }
  | { type: 'chart-loading' }
  | { type: 'dashboard'; spec: DashboardSpec }
  | { type: 'dashboard-loading' };

const DATA_SERIES_COLORS = [
  'var(--color-data-categorical-blue)',
  'var(--color-data-categorical-teal)',
  'var(--color-data-categorical-purple)',
  'var(--color-data-categorical-orange)',
  'var(--color-data-categorical-green)',
  'var(--color-data-categorical-pink)',
  'var(--color-data-categorical-cyan)',
  'var(--color-data-categorical-indigo)',
] as const;

const CURRENCY_HINT_RE =
  /(₱|\bphp\b|\bpeso\b|\bpesos\b|\bprice\b|\bprices\b|\bpricelist\b|\bfee\b|\bfees\b|\bcost\b|\bcosts\b|\bsales\b|\brevenue\b|\bbudget\b|\bincome\b|\bpayment\b|\bpayments\b|\bamount\b|\bbilling\b|\bexpense\b|\bexpenses\b)/i;

const PERCENT_HINT_RE = /(%|\bpercent\b|\bpercentage\b|\brate\b|\bratio\b)/i;

function formatChartValue(
  rawValue: number | string,
  valueFormat: 'currency' | 'number' | 'percent',
  currencySymbol: string,
  compact = false,
): string {
  const num =
    typeof rawValue === 'number'
      ? rawValue
      : Number(String(rawValue).replace(/[₱,\s%]/g, ''));
  if (!Number.isFinite(num)) {
    return String(rawValue);
  }

  if (valueFormat === 'currency') {
    if (compact && Math.abs(num) >= 1_000_000) {
      return `${currencySymbol}${(num / 1_000_000).toLocaleString('en-PH', {
        maximumFractionDigits: 1,
      })}M`;
    }
    if (compact && Math.abs(num) >= 10_000) {
      return `${currencySymbol}${(num / 1_000).toLocaleString('en-PH', {
        maximumFractionDigits: 1,
      })}k`;
    }
    return `${currencySymbol}${num.toLocaleString('en-PH', {
      minimumFractionDigits: compact ? 0 : 2,
      maximumFractionDigits: compact ? 0 : 2,
    })}`;
  }

  if (valueFormat === 'percent') {
    return `${num.toLocaleString('en-PH', {
      maximumFractionDigits: 1,
    })}%`;
  }

  return num.toLocaleString('en-PH', {
    maximumFractionDigits: Number.isInteger(num) ? 0 : 2,
  });
}

const DANGEROUS_OBJECT_KEYS = new Set([
  '__proto__',
  'constructor',
  'prototype',
]);
const MAX_PARSED_VISUAL_BLOCKS = 12;
const MAX_VISUAL_JSON_CHARS = 131_072;

function isSafeKey(key: string): boolean {
  return key.length > 0 && key.length <= 64 && !DANGEROUS_OBJECT_KEYS.has(key);
}

function clampText(raw: unknown, maxLen: number): string {
  if (typeof raw !== 'string') {
    return '';
  }
  const trimmed = raw.trim();
  return trimmed.length > maxLen ? trimmed.slice(0, maxLen) : trimmed;
}

export function normalizeChartSpec(raw: unknown): ChartSpec | null {
  if (!raw || typeof raw !== 'object') {
    return null;
  }
  const obj = raw as Record<string, unknown>;
  const rawData = Array.isArray(obj.data) ? obj.data : [];
  if (rawData.length === 0) {
    return null;
  }

  const data: Array<Record<string, string | number>> = [];
  for (const item of rawData.slice(0, 24)) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
    const row: Record<string, string | number> = {};
    for (const [k, v] of Object.entries(item as Record<string, unknown>).slice(
      0,
      16,
    )) {
      if (!isSafeKey(k)) continue;
      if (typeof v === 'number' && Number.isFinite(v)) {
        row[k] = v;
      } else if (typeof v === 'string') {
        const clamped = v.length > 120 ? v.slice(0, 120) : v;
        const numeric = Number(clamped.replace(/[₱,\s%]/g, '').trim());
        row[k] =
          clamped.trim() !== '' &&
            Number.isFinite(numeric) &&
            k !== 'label' &&
            k !== 'name'
            ? numeric
            : clamped;
      }
    }
    if (Object.keys(row).length > 0) {
      data.push(row);
    }
  }
  if (data.length === 0) {
    return null;
  }

  const firstRow = data[0];
  const rawXKey = typeof obj.xKey === 'string' ? obj.xKey : '';
  const xKey =
    isSafeKey(rawXKey) && Object.hasOwn(firstRow, rawXKey)
      ? rawXKey
      : Object.keys(firstRow).find(k => typeof firstRow[k] === 'string') ??
      Object.keys(firstRow)[0];

  const rawSeries = Array.isArray(obj.series) ? obj.series : [];
  let series: ChartSeriesSpec[] = rawSeries
    .slice(0, 12)
    .filter(
      (s): s is { key: string; label?: string } =>
        Boolean(s) &&
        typeof s === 'object' &&
        typeof (s as { key?: unknown }).key === 'string' &&
        isSafeKey((s as { key: string }).key),
    )
    .map(s => ({
      key: s.key,
      label: clampText(s.label, 64) || s.key,
    }));

  if (series.length === 0) {
    series = Object.keys(firstRow)
      .filter(k => k !== xKey && typeof firstRow[k] === 'number')
      .slice(0, 12)
      .map(k => ({ key: k, label: k }));
  }
  if (series.length === 0) {
    return null;
  }

  const rawType =
    typeof obj.chartType === 'string' ? obj.chartType.toLowerCase() : 'bar';
  const chartType: ChartKind =
    rawType === 'line' || rawType === 'area' || rawType === 'pie'
      ? rawType
      : 'bar';

  const kpis = normalizeKpiList(obj.kpis);
  const titleStr = clampText(obj.title, 120) || 'Clinical Data Chart';
  const subtitleStr = clampText(obj.subtitle, 180) || undefined;

  const hintHaystack = [
    titleStr,
    subtitleStr ?? '',
    ...series.map(s => `${s.key} ${s.label}`),
    ...kpis.map(k => `${k.label} ${k.value}`),
  ].join(' ');

  const rawFormat =
    typeof obj.valueFormat === 'string' ? obj.valueFormat.toLowerCase() : '';
  const valueFormat: 'currency' | 'number' | 'percent' =
    rawFormat === 'currency' || rawFormat === 'peso' || rawFormat === 'php'
      ? 'currency'
      : rawFormat === 'percent'
        ? 'percent'
        : rawFormat === 'number'
          ? 'number'
          : CURRENCY_HINT_RE.test(hintHaystack)
            ? 'currency'
            : PERCENT_HINT_RE.test(hintHaystack)
              ? 'percent'
              : 'number';

  const currencySymbol = clampText(obj.currencySymbol, 6) || '₱';

  const rawSpan = typeof obj.span === 'string' ? obj.span.toLowerCase() : '';
  const span: 'full' | 'half' | undefined =
    rawSpan === 'full' || rawSpan === 'half' ? rawSpan : undefined;

  const rawLayout =
    typeof obj.layout === 'string' ? obj.layout.toLowerCase() : '';
  const layout: 'horizontal' | 'vertical' | undefined =
    rawLayout === 'vertical' ? 'vertical' : undefined;

  let referenceLine: ChartReferenceLineSpec | undefined;
  if (
    obj.referenceLine &&
    typeof obj.referenceLine === 'object' &&
    !Array.isArray(obj.referenceLine)
  ) {
    const refObj = obj.referenceLine as Record<string, unknown>;
    let rawRefVal = NaN;
    if (typeof refObj.value === 'number') {
      rawRefVal = refObj.value;
    } else if (typeof refObj.value === 'string') {
      const cleanedRef = refObj.value.replace(/[₱,\s%]/g, '').trim();
      if (cleanedRef !== '') {
        rawRefVal = Number(cleanedRef);
      }
    }
    if (Number.isFinite(rawRefVal)) {
      const refLabel =
        clampText(refObj.label, 48) || `Benchmark: ${rawRefVal}`;
      referenceLine = { value: rawRefVal, label: refLabel };
    }
  }

  return {
    title: titleStr,
    subtitle: subtitleStr,
    chartType,
    layout,
    span,
    xKey,
    series,
    kpis: kpis.length > 0 ? kpis : undefined,
    valueFormat,
    currencySymbol,
    referenceLine,
    data,
  };
}

function normalizeKpiList(rawKpis: unknown): ChartKpiSpec[] {
  if (!Array.isArray(rawKpis)) {
    return [];
  }
  return rawKpis
    .filter(
      (k): k is { label: string; value: string | number } =>
        Boolean(k) &&
        typeof k === 'object' &&
        typeof (k as { label?: unknown }).label === 'string' &&
        (typeof (k as { value?: unknown }).value === 'string' ||
          typeof (k as { value?: unknown }).value === 'number'),
    )
    .slice(0, 4)
    .map(k => ({
      label: clampText(k.label, 80),
      value: String(k.value).trim().slice(0, 80),
    }))
    .filter(k => k.label.length > 0 && k.value.length > 0);
}

function normalizeChartArray(rawCharts: unknown): ChartSpec[] {
  if (!Array.isArray(rawCharts)) {
    return [];
  }
  const normalized: ChartSpec[] = [];
  for (const item of rawCharts.slice(0, 8)) {
    const spec = normalizeChartSpec(item);
    if (spec) {
      normalized.push(spec);
    }
  }
  if (normalized.length === 1) {
    normalized[0] = { ...normalized[0], span: 'full' };
  } else if (
    normalized.length % 2 === 1 &&
    normalized.every(c => c.span !== 'full')
  ) {
    normalized[0] = { ...normalized[0], span: 'full' };
  }
  return normalized;
}

export function normalizeDashboardSpec(raw: unknown): DashboardSpec | null {
  if (!raw || typeof raw !== 'object') {
    return null;
  }
  const obj = raw as Record<string, unknown>;
  const charts = normalizeChartArray(obj.charts);
  if (charts.length === 0) {
    return null;
  }

  const title = clampText(obj.title, 120) || 'Executive Dashboard';
  const subtitle = clampText(obj.subtitle, 180) || undefined;
  const badge = clampText(obj.badge, 64) || undefined;
  const kpis = normalizeKpiList(obj.kpis);

  const slicers: DashboardSlicerSpec[] = [];
  if (Array.isArray(obj.slicers)) {
    for (const rawSlicer of obj.slicers.slice(0, 3)) {
      if (!rawSlicer || typeof rawSlicer !== 'object') continue;
      const sObj = rawSlicer as Record<string, unknown>;
      const group = clampText(sObj.group, 40);
      if (!isSafeKey(group)) continue;
      const label = clampText(sObj.label, 48) || group;
      const rawOpts = Array.isArray(sObj.options) ? sObj.options : [];
      const options: DashboardSlicerOption[] = rawOpts
        .filter(
          (opt): opt is { id: string; label: string } =>
            Boolean(opt) &&
            typeof opt === 'object' &&
            typeof (opt as { id?: unknown }).id === 'string' &&
            typeof (opt as { label?: unknown }).label === 'string',
        )
        .slice(0, 8)
        .map(opt => ({
          id: clampText(opt.id, 64),
          label: clampText(opt.label, 48),
        }))
        .filter(opt => isSafeKey(opt.id) && opt.label.length > 0);
      if (options.length >= 2) {
        slicers.push({ group, label, options });
      }
    }
  }

  const slices: Record<string, DashboardSliceSpec> = {};
  if (obj.slices && typeof obj.slices === 'object' && !Array.isArray(obj.slices)) {
    for (const [sliceKey, rawSlice] of Object.entries(
      obj.slices as Record<string, unknown>,
    ).slice(0, 24)) {
      if (
        !sliceKey ||
        sliceKey.length > 96 ||
        DANGEROUS_OBJECT_KEYS.has(sliceKey) ||
        !rawSlice ||
        typeof rawSlice !== 'object'
      ) {
        continue;
      }
      const slObj = rawSlice as Record<string, unknown>;
      const sliceCharts = normalizeChartArray(slObj.charts);
      if (sliceCharts.length === 0) continue;
      slices[sliceKey] = {
        subtitle: clampText(slObj.subtitle, 180) || undefined,
        kpis: normalizeKpiList(slObj.kpis),
        charts: sliceCharts,
      };
    }
  }

  return {
    title,
    subtitle,
    badge,
    kpis,
    charts,
    slicers:
      slicers.length > 0 && Object.keys(slices).length > 0
        ? slicers
        : undefined,
    slices: Object.keys(slices).length > 0 ? slices : undefined,
  };
}

export function parseAssistantSegments(
  rawText: string,
  isStreaming: boolean,
): AssistantContentSegment[] {
  const segments: AssistantContentSegment[] = [];
  const fencedRegex = /```(dashboard|chart)[ \t]*\r?\n([\s\S]*?)```/gi;
  let lastIndex = 0;
  let visualBlockCount = 0;
  let match: RegExpExecArray | null;

  while ((match = fencedRegex.exec(rawText)) !== null) {
    const before = rawText.slice(lastIndex, match.index).trim();
    if (before) {
      segments.push({ type: 'markdown', content: before });
    }
    const fenceKind = match[1].toLowerCase();
    const jsonBlock = match[2].trim();
    if (
      visualBlockCount >= MAX_PARSED_VISUAL_BLOCKS ||
      jsonBlock.length > MAX_VISUAL_JSON_CHARS
    ) {
      segments.push({ type: 'markdown', content: match[0] });
      lastIndex = match.index + match[0].length;
      continue;
    }
    try {
      const parsed = JSON.parse(jsonBlock) as unknown;
      if (fenceKind === 'dashboard') {
        const dashSpec = normalizeDashboardSpec(parsed);
        if (dashSpec) {
          visualBlockCount += 1;
          segments.push({ type: 'dashboard', spec: dashSpec });
        } else {
          segments.push({ type: 'markdown', content: match[0] });
        }
      } else {
        const chartSpec = normalizeChartSpec(parsed);
        if (chartSpec) {
          visualBlockCount += 1;
          segments.push({ type: 'chart', spec: chartSpec });
        } else {
          segments.push({ type: 'markdown', content: match[0] });
        }
      }
    } catch {
      segments.push({ type: 'markdown', content: match[0] });
    }
    lastIndex = match.index + match[0].length;
  }

  const tail = rawText.slice(lastIndex);
  const partialMatch = /```(dashboard|chart)(?:[ \t\r\n]|$)/i.exec(tail);
  if (partialMatch && isStreaming) {
    const beforePartial = tail.slice(0, partialMatch.index).trim();
    if (beforePartial) {
      segments.push({ type: 'markdown', content: beforePartial });
    }
    segments.push({
      type:
        partialMatch[1].toLowerCase() === 'dashboard'
          ? 'dashboard-loading'
          : 'chart-loading',
    });
    return segments;
  }

  const remaining = tail.trim();
  if (remaining) {
    segments.push({ type: 'markdown', content: remaining });
  }

  return segments;
}

export interface ChatChartCardProps {
  spec: ChartSpec;
  compact?: boolean;
  showKpis?: boolean;
  headingLevel?: 2 | 3;
}

export function ChatChartCard({
  spec,
  compact = false,
  showKpis = true,
  headingLevel = 2,
}: ChatChartCardProps) {
  const [activeType, setActiveType] = useState<ChartKind>(spec.chartType);
  const [isExportingPdf, setIsExportingPdf] = useState<boolean>(false);
  const singleExportId = useId();
  const announce = useAnnounce({hasReplace: true});

  useEffect(() => {
    setActiveType(spec.chartType);
  }, [spec.chartType]);

  const handleDownloadSinglePdf = async () => {
    if (isExportingPdf) return;
    setIsExportingPdf(true);
    try {
      const containerEl = document.querySelector(
        `[data-single-chart-export-id="${safeAttrSelectorValue(singleExportId)}"]`,
      );
      await downloadDashboardPdf({
        title: spec.title,
        subtitle: spec.subtitle,
        kpis: spec.kpis ?? [],
        charts: [{...spec, chartType: activeType, span: 'full'}],
        containerEl,
      });
      announce(`${spec.title} PDF downloaded`, 'polite');
    } catch {
      announce(`Unable to generate PDF for ${spec.title}`, 'assertive');
    } finally {
      setIsExportingPdf(false);
    }
  };

  const primarySeries = spec.series[0];
  const valueFormat = spec.valueFormat ?? 'number';
  const currencySymbol = spec.currencySymbol ?? '₱';

  const formatAxisTick = (val: number | string) =>
    formatChartValue(val, valueFormat, currencySymbol, true);

  const formatTooltipValue = (val: unknown) =>
    formatChartValue(
      typeof val === 'number' || typeof val === 'string' ? val : String(val ?? ''),
      valueFormat,
      currencySymbol,
      false,
    );

  const yAxisWidth = valueFormat === 'currency' ? 78 : 54;

  const tooltipContentStyle = {
    backgroundColor: 'var(--color-background-popover)',
    border: 'var(--border-width) solid var(--color-border)',
    borderRadius: 'var(--radius-inner)',
    color: 'var(--color-text-primary)',
    fontSize: 'var(--text-supporting-size)',
  };

  const isVerticalBar = activeType === 'bar' && spec.layout === 'vertical';
  const chartHeight = isVerticalBar
    ? Math.min(680, Math.max(compact ? 240 : 280, spec.data.length * 28 + 48))
    : compact
      ? 220
      : 280;

  const formatCategoryTick = (val: unknown) => {
    const text = String(val ?? '');
    return text.length > 22 ? `${text.slice(0, 21)}…` : text;
  };

  const chartAriaLabel =
    spec.referenceLine && activeType !== 'pie'
      ? `${spec.title} (${activeType} chart with ${spec.data.length} data points, benchmark ${spec.referenceLine.label})`
      : `${spec.title} (${activeType} chart with ${spec.data.length} data points)`;

  return (
    <Card variant="muted" padding={4} width="100%">
      <VStack
        gap={3}
        width="100%"
        data-single-chart-export-id={showKpis ? singleExportId : undefined}>
        <HStack
          gap={2}
          vAlign="center"
          hAlign="between"
          wrap="wrap"
          width="100%">
          <StackItem size="fill">
            <VStack gap={0.5}>
              <Heading level={headingLevel}>{spec.title}</Heading>
              {spec.subtitle ? (
                <Text type="supporting" color="secondary">
                  {spec.subtitle}
                </Text>
              ) : null}
            </VStack>
          </StackItem>

          <HStack gap={1.5} vAlign="center" wrap="wrap">
            {showKpis ? (
              <Button
                label={isExportingPdf ? 'Saving PDF…' : 'Download PDF'}
                variant="ghost"
                size="sm"
                isDisabled={isExportingPdf}
                icon={<Icon icon={DocumentArrowDownIcon} size="sm" />}
                onClick={() => {
                  void handleDownloadSinglePdf();
                }}
              />
            ) : null}
            <ToggleButtonGroup
              label={`Chart visualization type for ${spec.title}`}
              type="single"
              size="sm"
              value={activeType}
              onChange={nextVal => {
                if (
                  nextVal === 'bar' ||
                  nextVal === 'line' ||
                  nextVal === 'area' ||
                  nextVal === 'pie'
                ) {
                  setActiveType(nextVal);
                }
              }}>
              <ToggleButton value="bar" label="Bar">
                Bar
              </ToggleButton>
              <ToggleButton value="line" label="Line">
                Line
              </ToggleButton>
              <ToggleButton value="area" label="Area">
                Area
              </ToggleButton>
              <ToggleButton value="pie" label="Pie">
                Pie
              </ToggleButton>
            </ToggleButtonGroup>
          </HStack>
        </HStack>

        {showKpis && spec.kpis && spec.kpis.length > 0 ? (
          <HStack gap={4} wrap="wrap" width="100%">
            {spec.kpis.map((kpi, idx) => (
              <StackItem key={`${kpi.label}-${idx}`} size="fill">
                <VStack gap={0.5}>
                  <Text type="supporting" color="secondary">
                    {kpi.label}
                  </Text>
                  <Text type="large" weight="semibold">
                    {kpi.value}
                  </Text>
                </VStack>
              </StackItem>
            ))}
          </HStack>
        ) : null}

        <Divider />

        <Stack
          width="100%"
          height={chartHeight}
          role="region"
          aria-label={chartAriaLabel}
          data-chart-export-panel="true">
          <ResponsiveContainer width="100%" height="100%">
            {activeType === 'bar' && isVerticalBar ? (
              <BarChart
                data={spec.data}
                layout="vertical"
                margin={{ top: 12, right: 24, left: 8, bottom: 8 }}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="var(--color-border)"
                  horizontal={false}
                />
                <XAxis
                  type="number"
                  tickFormatter={formatAxisTick}
                  tick={{ fill: 'var(--color-text-secondary)', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey={spec.xKey}
                  width={136}
                  interval={0}
                  tickFormatter={formatCategoryTick}
                  tick={{ fill: 'var(--color-text-secondary)', fontSize: 11 }}
                  axisLine={{ stroke: 'var(--color-border)' }}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={tooltipContentStyle}
                  formatter={formatTooltipValue}
                />
                {spec.series.length > 1 ? <Legend /> : null}
                {spec.referenceLine ? (
                  <ReferenceLine
                    x={spec.referenceLine.value}
                    ifOverflow="extendDomain"
                    stroke="var(--color-data-categorical-pink)"
                    strokeWidth={2}
                    strokeDasharray="4 3"
                    label={{
                      value: spec.referenceLine.label,
                      position: 'insideTopRight',
                      fill: 'var(--color-text-primary)',
                      fontSize: 11,
                    }}
                  />
                ) : null}
                {spec.series.map((seriesItem, idx) => (
                  <Bar
                    key={`${seriesItem.key}-${idx}`}
                    dataKey={seriesItem.key}
                    name={seriesItem.label}
                    fill={DATA_SERIES_COLORS[idx % DATA_SERIES_COLORS.length]}
                    radius={[0, 6, 6, 0]}
                  />
                ))}
              </BarChart>
            ) : activeType === 'bar' ? (
              <BarChart
                data={spec.data}
                margin={{ top: 8, right: 16, left: 0, bottom: 16 }}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="var(--color-border)"
                  vertical={false}
                />
                <XAxis
                  dataKey={spec.xKey}
                  tickFormatter={formatCategoryTick}
                  tick={{ fill: 'var(--color-text-secondary)', fontSize: 12 }}
                  axisLine={{ stroke: 'var(--color-border)' }}
                  tickLine={false}
                />
                <YAxis
                  width={yAxisWidth}
                  tickFormatter={formatAxisTick}
                  tick={{ fill: 'var(--color-text-secondary)', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={tooltipContentStyle}
                  formatter={formatTooltipValue}
                />
                {spec.series.length > 1 ? <Legend /> : null}
                {spec.referenceLine ? (
                  <ReferenceLine
                    y={spec.referenceLine.value}
                    ifOverflow="extendDomain"
                    stroke="var(--color-data-categorical-pink)"
                    strokeWidth={2}
                    strokeDasharray="4 3"
                    label={{
                      value: spec.referenceLine.label,
                      position: 'insideTopRight',
                      fill: 'var(--color-text-primary)',
                      fontSize: 11,
                    }}
                  />
                ) : null}
                {spec.series.map((seriesItem, idx) => (
                  <Bar
                    key={`${seriesItem.key}-${idx}`}
                    dataKey={seriesItem.key}
                    name={seriesItem.label}
                    fill={DATA_SERIES_COLORS[idx % DATA_SERIES_COLORS.length]}
                    radius={[6, 6, 0, 0]}
                  />
                ))}
              </BarChart>
            ) : activeType === 'line' ? (
              <LineChart
                data={spec.data}
                margin={{ top: 8, right: 16, left: 0, bottom: 16 }}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="var(--color-border)"
                  vertical={false}
                />
                <XAxis
                  dataKey={spec.xKey}
                  tickFormatter={formatCategoryTick}
                  tick={{ fill: 'var(--color-text-secondary)', fontSize: 12 }}
                  axisLine={{ stroke: 'var(--color-border)' }}
                  tickLine={false}
                />
                <YAxis
                  width={yAxisWidth}
                  tickFormatter={formatAxisTick}
                  tick={{ fill: 'var(--color-text-secondary)', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={tooltipContentStyle}
                  formatter={formatTooltipValue}
                />
                {spec.series.length > 1 ? <Legend /> : null}
                {spec.referenceLine ? (
                  <ReferenceLine
                    y={spec.referenceLine.value}
                    ifOverflow="extendDomain"
                    stroke="var(--color-data-categorical-pink)"
                    strokeWidth={2}
                    strokeDasharray="4 3"
                    label={{
                      value: spec.referenceLine.label,
                      position: 'insideTopRight',
                      fill: 'var(--color-text-primary)',
                      fontSize: 11,
                    }}
                  />
                ) : null}
                {spec.series.map((seriesItem, idx) => (
                  <Line
                    key={`${seriesItem.key}-${idx}`}
                    type="monotone"
                    dataKey={seriesItem.key}
                    name={seriesItem.label}
                    stroke={DATA_SERIES_COLORS[idx % DATA_SERIES_COLORS.length]}
                    strokeWidth={2}
                    dot={{ r: 4 }}
                    activeDot={{ r: 6 }}
                  />
                ))}
              </LineChart>
            ) : activeType === 'area' ? (
              <AreaChart
                data={spec.data}
                margin={{ top: 8, right: 16, left: 0, bottom: 16 }}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="var(--color-border)"
                  vertical={false}
                />
                <XAxis
                  dataKey={spec.xKey}
                  tickFormatter={formatCategoryTick}
                  tick={{ fill: 'var(--color-text-secondary)', fontSize: 12 }}
                  axisLine={{ stroke: 'var(--color-border)' }}
                  tickLine={false}
                />
                <YAxis
                  width={yAxisWidth}
                  tickFormatter={formatAxisTick}
                  tick={{ fill: 'var(--color-text-secondary)', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={tooltipContentStyle}
                  formatter={formatTooltipValue}
                />
                {spec.series.length > 1 ? <Legend /> : null}
                {spec.referenceLine ? (
                  <ReferenceLine
                    y={spec.referenceLine.value}
                    ifOverflow="extendDomain"
                    stroke="var(--color-data-categorical-pink)"
                    strokeWidth={2}
                    strokeDasharray="4 3"
                    label={{
                      value: spec.referenceLine.label,
                      position: 'insideTopRight',
                      fill: 'var(--color-text-primary)',
                      fontSize: 11,
                    }}
                  />
                ) : null}
                {spec.series.map((seriesItem, idx) => (
                  <Area
                    key={`${seriesItem.key}-${idx}`}
                    type="monotone"
                    dataKey={seriesItem.key}
                    name={seriesItem.label}
                    stroke={DATA_SERIES_COLORS[idx % DATA_SERIES_COLORS.length]}
                    fill={DATA_SERIES_COLORS[idx % DATA_SERIES_COLORS.length]}
                    fillOpacity={0.22}
                    strokeWidth={2}
                  />
                ))}
              </AreaChart>
            ) : (
              <PieChart>
                <Tooltip
                  contentStyle={tooltipContentStyle}
                  formatter={formatTooltipValue}
                />
                <Legend />
                <Pie
                  data={spec.data}
                  dataKey={primarySeries.key}
                  nameKey={spec.xKey}
                  cx="50%"
                  cy="50%"
                  innerRadius="48%"
                  outerRadius="78%"
                  paddingAngle={2}>
                  {spec.data.map((entry, idx) => {
                    const labelVal = Object.hasOwn(entry, spec.xKey)
                      ? entry[spec.xKey]
                      : idx;
                    return (
                      <Cell
                        key={`slice-${String(labelVal)}-${idx}`}
                        fill={DATA_SERIES_COLORS[idx % DATA_SERIES_COLORS.length]}
                      />
                    );
                  })}
                </Pie>
              </PieChart>
            )}
          </ResponsiveContainer>
        </Stack>
      </VStack>
    </Card>
  );
}

export function ChartLoadingCard() {
  return (
    <Card variant="muted" padding={3} width="100%">
      <HStack gap={2} vAlign="center">
        <StatusDot variant="accent" label="Rendering dashboard chart" />
        <Text type="supporting" color="secondary">
          Building interactive dashboard chart…
        </Text>
      </HStack>
    </Card>
  );
}
