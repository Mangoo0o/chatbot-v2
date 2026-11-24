import {useState} from 'react';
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
} from 'recharts';
import {Card} from '@astryxdesign/core/Card';
import {VStack, HStack, Stack, StackItem} from '@astryxdesign/core/Layout';
import {Heading, Text} from '@astryxdesign/core/Text';
import {Divider} from '@astryxdesign/core/Divider';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {
  ToggleButton,
  ToggleButtonGroup,
} from '@astryxdesign/core/ToggleButton';

export type ChartKind = 'bar' | 'line' | 'area' | 'pie';

export interface ChartSeriesSpec {
  key: string;
  label: string;
}

export interface ChartKpiSpec {
  label: string;
  value: string;
}

export interface ChartSpec {
  title: string;
  subtitle?: string;
  chartType: ChartKind;
  xKey: string;
  series: ChartSeriesSpec[];
  kpis?: ChartKpiSpec[];
  valueFormat?: 'currency' | 'number' | 'percent';
  currencySymbol?: string;
  data: Array<Record<string, string | number>>;
}

export type AssistantContentSegment =
  | {type: 'markdown'; content: string}
  | {type: 'chart'; spec: ChartSpec}
  | {type: 'chart-loading'};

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

function normalizeChartSpec(raw: unknown): ChartSpec | null {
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
    if (!item || typeof item !== 'object') continue;
    const row: Record<string, string | number> = {};
    for (const [k, v] of Object.entries(item as Record<string, unknown>)) {
      if (typeof v === 'number' && Number.isFinite(v)) {
        row[k] = v;
      } else if (typeof v === 'string') {
        const numeric = Number(v.replace(/[₱,\s%]/g, '').trim());
        row[k] =
          v.trim() !== '' && Number.isFinite(numeric) && k !== 'label' && k !== 'name'
            ? numeric
            : v;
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
  const xKey =
    typeof obj.xKey === 'string' && obj.xKey in firstRow
      ? obj.xKey
      : Object.keys(firstRow).find(k => typeof firstRow[k] === 'string') ??
        Object.keys(firstRow)[0];

  const rawSeries = Array.isArray(obj.series) ? obj.series : [];
  let series: ChartSeriesSpec[] = rawSeries
    .filter(
      (s): s is {key: string; label?: string} =>
        Boolean(s) && typeof s === 'object' && typeof (s as {key?: unknown}).key === 'string',
    )
    .map(s => ({
      key: s.key,
      label: typeof s.label === 'string' && s.label.trim() ? s.label : s.key,
    }));

  if (series.length === 0) {
    series = Object.keys(firstRow)
      .filter(k => k !== xKey && typeof firstRow[k] === 'number')
      .map(k => ({key: k, label: k}));
  }
  if (series.length === 0) {
    return null;
  }

  const rawType = typeof obj.chartType === 'string' ? obj.chartType.toLowerCase() : 'bar';
  const chartType: ChartKind =
    rawType === 'line' || rawType === 'area' || rawType === 'pie'
      ? rawType
      : 'bar';

  const kpis: ChartKpiSpec[] = Array.isArray(obj.kpis)
    ? obj.kpis
        .filter(
          (k): k is {label: string; value: string | number} =>
            Boolean(k) &&
            typeof k === 'object' &&
            typeof (k as {label?: unknown}).label === 'string' &&
            (typeof (k as {value?: unknown}).value === 'string' ||
              typeof (k as {value?: unknown}).value === 'number'),
        )
        .slice(0, 4)
        .map(k => ({label: k.label, value: String(k.value)}))
    : [];

  const titleStr =
    typeof obj.title === 'string' && obj.title.trim()
      ? obj.title.trim()
      : 'Clinical Data Chart';
  const subtitleStr =
    typeof obj.subtitle === 'string' && obj.subtitle.trim()
      ? obj.subtitle.trim()
      : undefined;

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

  const currencySymbol =
    typeof obj.currencySymbol === 'string' && obj.currencySymbol.trim()
      ? obj.currencySymbol.trim()
      : '₱';

  return {
    title: titleStr,
    subtitle: subtitleStr,
    chartType,
    xKey,
    series,
    kpis: kpis.length > 0 ? kpis : undefined,
    valueFormat,
    currencySymbol,
    data,
  };
}

export function parseAssistantSegments(
  rawText: string,
  isStreaming: boolean,
): AssistantContentSegment[] {
  const segments: AssistantContentSegment[] = [];
  const fencedRegex = /```chart\s*\n([\s\S]*?)```/gi;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = fencedRegex.exec(rawText)) !== null) {
    const before = rawText.slice(lastIndex, match.index).trim();
    if (before) {
      segments.push({type: 'markdown', content: before});
    }
    const jsonBlock = match[1].trim();
    try {
      const parsed = JSON.parse(jsonBlock) as unknown;
      const spec = normalizeChartSpec(parsed);
      if (spec) {
        segments.push({type: 'chart', spec});
      } else {
        segments.push({type: 'markdown', content: match[0]});
      }
    } catch {
      segments.push({type: 'markdown', content: match[0]});
    }
    lastIndex = match.index + match[0].length;
  }

  const tail = rawText.slice(lastIndex);
  const partialChartIdx = tail.search(/```chart(?:\s|$)/i);
  if (partialChartIdx !== -1 && isStreaming) {
    const beforePartial = tail.slice(0, partialChartIdx).trim();
    if (beforePartial) {
      segments.push({type: 'markdown', content: beforePartial});
    }
    segments.push({type: 'chart-loading'});
    return segments;
  }

  const remaining = tail.trim();
  if (remaining) {
    segments.push({type: 'markdown', content: remaining});
  }

  return segments;
}

export interface ChatChartCardProps {
  spec: ChartSpec;
}

export function ChatChartCard({spec}: ChatChartCardProps) {
  const [activeType, setActiveType] = useState<ChartKind>(spec.chartType);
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
    border: '1px solid var(--color-border)',
    borderRadius: 'var(--radius-inner)',
    color: 'var(--color-text-primary)',
    fontSize: 'var(--text-supporting-size)',
  };

  return (
    <Card variant="muted" padding={4} width="100%">
      <VStack gap={3} width="100%">
        <HStack
          gap={2}
          vAlign="center"
          hAlign="between"
          wrap="wrap"
          width="100%">
          <StackItem size="fill">
            <VStack gap={0.5}>
              <Heading level={3}>{spec.title}</Heading>
              {spec.subtitle ? (
                <Text type="supporting" color="secondary">
                  {spec.subtitle}
                </Text>
              ) : null}
            </VStack>
          </StackItem>

          <ToggleButtonGroup
            label="Chart visualization type"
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

        {spec.kpis && spec.kpis.length > 0 ? (
          <HStack gap={4} wrap="wrap" width="100%">
            {spec.kpis.map(kpi => (
              <StackItem key={kpi.label} size="fill">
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

        <Stack width="100%" height={280}>
          <ResponsiveContainer width="100%" height="100%">
            {activeType === 'bar' ? (
              <BarChart
                data={spec.data}
                margin={{top: 8, right: 16, left: 0, bottom: 16}}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="var(--color-border)"
                  vertical={false}
                />
                <XAxis
                  dataKey={spec.xKey}
                  tick={{fill: 'var(--color-text-secondary)', fontSize: 12}}
                  axisLine={{stroke: 'var(--color-border)'}}
                  tickLine={false}
                />
                <YAxis
                  width={yAxisWidth}
                  tickFormatter={formatAxisTick}
                  tick={{fill: 'var(--color-text-secondary)', fontSize: 12}}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={tooltipContentStyle}
                  formatter={formatTooltipValue}
                />
                {spec.series.length > 1 ? <Legend /> : null}
                {spec.series.map((seriesItem, idx) => (
                  <Bar
                    key={seriesItem.key}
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
                margin={{top: 8, right: 16, left: 0, bottom: 16}}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="var(--color-border)"
                  vertical={false}
                />
                <XAxis
                  dataKey={spec.xKey}
                  tick={{fill: 'var(--color-text-secondary)', fontSize: 12}}
                  axisLine={{stroke: 'var(--color-border)'}}
                  tickLine={false}
                />
                <YAxis
                  width={yAxisWidth}
                  tickFormatter={formatAxisTick}
                  tick={{fill: 'var(--color-text-secondary)', fontSize: 12}}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={tooltipContentStyle}
                  formatter={formatTooltipValue}
                />
                {spec.series.length > 1 ? <Legend /> : null}
                {spec.series.map((seriesItem, idx) => (
                  <Line
                    key={seriesItem.key}
                    type="monotone"
                    dataKey={seriesItem.key}
                    name={seriesItem.label}
                    stroke={DATA_SERIES_COLORS[idx % DATA_SERIES_COLORS.length]}
                    strokeWidth={2}
                    dot={{r: 4}}
                    activeDot={{r: 6}}
                  />
                ))}
              </LineChart>
            ) : activeType === 'area' ? (
              <AreaChart
                data={spec.data}
                margin={{top: 8, right: 16, left: 0, bottom: 16}}>
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="var(--color-border)"
                  vertical={false}
                />
                <XAxis
                  dataKey={spec.xKey}
                  tick={{fill: 'var(--color-text-secondary)', fontSize: 12}}
                  axisLine={{stroke: 'var(--color-border)'}}
                  tickLine={false}
                />
                <YAxis
                  width={yAxisWidth}
                  tickFormatter={formatAxisTick}
                  tick={{fill: 'var(--color-text-secondary)', fontSize: 12}}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={tooltipContentStyle}
                  formatter={formatTooltipValue}
                />
                {spec.series.length > 1 ? <Legend /> : null}
                {spec.series.map((seriesItem, idx) => (
                  <Area
                    key={seriesItem.key}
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
                  innerRadius={56}
                  outerRadius={96}
                  paddingAngle={2}>
                  {spec.data.map((entry, idx) => (
                    <Cell
                      key={`slice-${String(entry[spec.xKey] ?? idx)}`}
                      fill={DATA_SERIES_COLORS[idx % DATA_SERIES_COLORS.length]}
                    />
                  ))}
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
