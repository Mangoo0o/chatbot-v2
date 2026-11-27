import {useEffect, useId, useMemo, useState} from 'react';
import {useAnnounce} from '@astryxdesign/core/hooks';
import {Card} from '@astryxdesign/core/Card';
import {Grid, GridSpan} from '@astryxdesign/core/Grid';
import {
  Layout,
  LayoutContent,
  VStack,
  HStack,
  StackItem,
} from '@astryxdesign/core/Layout';
import {Heading, Text} from '@astryxdesign/core/Text';
import {Divider} from '@astryxdesign/core/Divider';
import {Button} from '@astryxdesign/core/Button';
import {Icon} from '@astryxdesign/core/Icon';
import {Token} from '@astryxdesign/core/Token';
import {StatusDot} from '@astryxdesign/core/StatusDot';
import {Dialog, DialogHeader} from '@astryxdesign/core/Dialog';
import {
  ToggleButton,
  ToggleButtonGroup,
} from '@astryxdesign/core/ToggleButton';
import {
  ArrowDownTrayIcon,
  ArrowPathIcon,
  ArrowsPointingOutIcon,
  DocumentArrowDownIcon,
} from '@heroicons/react/24/outline';
import {
  ChatChartCard,
  type DashboardSliceSpec,
  type DashboardSlicerSpec,
  type DashboardSpec,
} from './ChatChartCard';
import {
  downloadDashboardCsv,
  downloadDashboardPdf,
  safeAttrSelectorValue,
} from '../utils/dashboardExport';

function getDefaultSlicerOption(slicer: DashboardSlicerSpec): string {
  if (slicer.options.some(opt => opt.id === 'all')) {
    return 'all';
  }
  return slicer.options[0]?.id ?? 'all';
}

function resolveActiveSlice(
  spec: DashboardSpec,
  selections: Record<string, string>,
): {sliceKey: string; view: DashboardSliceSpec} {
  const fallback: DashboardSliceSpec = {
    subtitle: spec.subtitle,
    kpis: spec.kpis,
    charts: spec.charts,
  };
  if (!spec.slices || !spec.slicers || spec.slicers.length === 0) {
    return {sliceKey: 'base', view: fallback};
  }
  const activePairs = spec.slicers
    .map(slicer => {
      const defaultOpt = getDefaultSlicerOption(slicer);
      const selected = Object.hasOwn(selections, slicer.group)
        ? selections[slicer.group]
        : defaultOpt;
      return [slicer.group, selected, defaultOpt] as const;
    })
    .filter(([, val, defaultOpt]) => val !== defaultOpt && val !== '');

  if (activePairs.length === 0) {
    return {sliceKey: 'base', view: fallback};
  }

  const combinedKey = activePairs.map(([g, v]) => `${g}=${v}`).join('|');
  if (Object.hasOwn(spec.slices, combinedKey)) {
    return {sliceKey: combinedKey, view: spec.slices[combinedKey]};
  }
  for (const [g, v] of activePairs) {
    const singleKey = `${g}=${v}`;
    if (Object.hasOwn(spec.slices, singleKey)) {
      return {sliceKey: singleKey, view: spec.slices[singleKey]};
    }
  }
  return {sliceKey: 'base', view: fallback};
}

export interface ChatDashboardCardProps {
  spec: DashboardSpec;
}

export function ChatDashboardCard({spec}: ChatDashboardCardProps) {
  const [isExpanded, setIsExpanded] = useState<boolean>(false);
  const [isExportingPdf, setIsExportingPdf] = useState<boolean>(false);
  const [selections, setSelections] = useState<Record<string, string>>({});
  const announce = useAnnounce({hasReplace: true});
  const baseId = useId();
  const inlineExportId = `${baseId}-inline`;
  const expandedExportId = `${baseId}-expanded`;

  const specSignature = `${spec.title}|${spec.badge ?? ''}|${spec.subtitle ?? ''}|${spec.charts.length}|${(spec.slicers ?? []).map(s => s.group).join(',')}`;

  useEffect(() => {
    setSelections({});
    setIsExpanded(false);
  }, [specSignature]);

  const {sliceKey: activeSliceKey, view: activeView} = useMemo(
    () => resolveActiveSlice(spec, selections),
    [spec, selections],
  );
  const hasActiveFilter = useMemo(() => {
    if (!spec.slicers || spec.slicers.length === 0) {
      return false;
    }
    return spec.slicers.some(slicer => {
      const defaultOpt = getDefaultSlicerOption(slicer);
      const val = Object.hasOwn(selections, slicer.group)
        ? selections[slicer.group]
        : defaultOpt;
      return val !== defaultOpt && val !== '';
    });
  }, [spec.slicers, selections]);
  const activeSubtitle = activeView.subtitle ?? spec.subtitle;

  const handleDownloadPdf = async (exportContainerId: string) => {
    if (isExportingPdf) return;
    setIsExportingPdf(true);
    try {
      const selector = `[data-dashboard-export-id="${safeAttrSelectorValue(exportContainerId)}"]`;
      const containerEl = document.querySelector(selector);
      await downloadDashboardPdf({
        title: spec.title,
        subtitle: activeSubtitle,
        badge: spec.badge,
        kpis: activeView.kpis,
        charts: activeView.charts,
        containerEl,
      });
      announce(`${spec.title} PDF downloaded`, 'polite');
    } catch {
      announce(`Unable to generate PDF for ${spec.title}`, 'assertive');
    } finally {
      setIsExportingPdf(false);
    }
  };

  const renderDashboardBody = (expanded: boolean, exportContainerId: string) => (
    <VStack
      gap={3}
      width="100%"
      data-dashboard-export-id={exportContainerId}>
      {spec.slicers && spec.slicers.length > 0 ? (
        <HStack gap={2} vAlign="center" wrap="wrap" width="100%">
          {spec.slicers.map((slicer, slicerIdx) => {
            const defaultOpt = getDefaultSlicerOption(slicer);
            const currentVal = Object.hasOwn(selections, slicer.group)
              ? selections[slicer.group]
              : defaultOpt;
            return (
              <HStack
                key={`${slicer.group}-${slicerIdx}`}
                gap={1.5}
                vAlign="center"
                wrap="wrap">
                <Text type="supporting" color="secondary" weight="medium">
                  {slicer.label}:
                </Text>
                <ToggleButtonGroup
                  label={`Filter dashboard by ${slicer.label}`}
                  type="single"
                  size="sm"
                  value={currentVal}
                  onChange={nextVal => {
                    if (typeof nextVal === 'string' && nextVal) {
                      setSelections(prev => ({
                        ...prev,
                        [slicer.group]: nextVal,
                      }));
                      const matched = slicer.options.find(
                        opt => opt.id === nextVal,
                      );
                      announce(
                        `${spec.title} filtered by ${slicer.label}: ${matched?.label ?? nextVal}`,
                        'polite',
                      );
                    }
                  }}>
                  {slicer.options.map((opt, optIdx) => (
                    <ToggleButton
                      key={`${opt.id}-${optIdx}`}
                      value={opt.id}
                      label={opt.label}>
                      {opt.label}
                    </ToggleButton>
                  ))}
                </ToggleButtonGroup>
              </HStack>
            );
          })}
          {hasActiveFilter ? (
            <Button
              label="Reset filters"
              variant="ghost"
              size="sm"
              icon={<Icon icon={ArrowPathIcon} size="sm" />}
              onClick={() => {
                setSelections({});
                announce(`${spec.title} filters reset`, 'polite');
              }}
            />
          ) : null}
        </HStack>
      ) : null}

      {activeView.kpis.length > 0 ? (
        <Grid columns={{minWidth: 130, max: 4}} gap={2} width="100%">
          {activeView.kpis.map((kpi, idx) => (
            <Card
              key={`${kpi.label}-${idx}`}
              variant="default"
              padding={3}
              width="100%">
              <VStack gap={0.5}>
                <Text type="supporting" color="secondary">
                  {kpi.label}
                </Text>
                <Text type="large" weight="semibold">
                  {kpi.value}
                </Text>
              </VStack>
            </Card>
          ))}
        </Grid>
      ) : null}

      <Divider />

      <Grid
        columns={{minWidth: expanded ? 420 : 280, max: 2}}
        gap={3}
        width="100%">
        {activeView.charts.map((chart, idx) => {
          const chartKey = `${activeSliceKey}-${chart.title}-${idx}`;
          if (chart.span === 'full') {
            return (
              <GridSpan key={chartKey} columns="full">
                <ChatChartCard
                  spec={chart}
                  compact={!expanded}
                  showKpis={false}
                  headingLevel={3}
                />
              </GridSpan>
            );
          }
          return (
            <ChatChartCard
              key={chartKey}
              spec={chart}
              compact={!expanded}
              showKpis={false}
              headingLevel={3}
            />
          );
        })}
      </Grid>
    </VStack>
  );

  return (
    <>
      <Card variant="muted" padding={4} width="100%">
        <VStack gap={3} width="100%">
          <HStack
            gap={2}
            vAlign="center"
            hAlign="between"
            wrap="wrap"
            width="100%">
            <StackItem size="fill">
              <VStack gap={1}>
                <HStack gap={2} vAlign="center" wrap="wrap">
                  <Heading level={2}>{spec.title}</Heading>
                  {spec.badge ? (
                    <Token label={spec.badge} color="blue" size="sm" />
                  ) : null}
                </HStack>
                {activeSubtitle ? (
                  <Text type="supporting" color="secondary">
                    {activeSubtitle}
                  </Text>
                ) : null}
              </VStack>
            </StackItem>

            <HStack gap={1} vAlign="center" wrap="wrap">
              <Button
                label="Export CSV"
                variant="ghost"
                size="sm"
                icon={<Icon icon={ArrowDownTrayIcon} size="sm" />}
                onClick={() =>
                  downloadDashboardCsv(
                    spec.title,
                    activeSubtitle,
                    activeView.kpis,
                    activeView.charts,
                  )
                }
              />
              <Button
                label={isExportingPdf ? 'Saving PDF…' : 'Download PDF'}
                variant="ghost"
                size="sm"
                isDisabled={isExportingPdf}
                icon={<Icon icon={DocumentArrowDownIcon} size="sm" />}
                onClick={() => {
                  void handleDownloadPdf(inlineExportId);
                }}
              />
              <Button
                label="Expand"
                variant="secondary"
                size="sm"
                icon={<Icon icon={ArrowsPointingOutIcon} size="sm" />}
                onClick={() => setIsExpanded(true)}
              />
            </HStack>
          </HStack>

          {renderDashboardBody(false, inlineExportId)}
        </VStack>
      </Card>

      <Dialog
        isOpen={isExpanded}
        onOpenChange={setIsExpanded}
        variant="fullscreen"
        purpose="info">
        <Layout
          header={
            <DialogHeader
              title={spec.title}
              subtitle={activeSubtitle}
              onOpenChange={setIsExpanded}
            />
          }
          content={
            isExpanded ? (
              <LayoutContent padding={4}>
                <VStack gap={3} width="100%">
                  <HStack
                    gap={1.5}
                    vAlign="center"
                    hAlign="end"
                    wrap="wrap"
                    width="100%">
                    <Button
                      label="Export CSV"
                      variant="secondary"
                      size="sm"
                      icon={<Icon icon={ArrowDownTrayIcon} size="sm" />}
                      onClick={() =>
                        downloadDashboardCsv(
                          spec.title,
                          activeSubtitle,
                          activeView.kpis,
                          activeView.charts,
                        )
                      }
                    />
                    <Button
                      label={isExportingPdf ? 'Saving PDF…' : 'Download PDF'}
                      variant="secondary"
                      size="sm"
                      isDisabled={isExportingPdf}
                      icon={<Icon icon={DocumentArrowDownIcon} size="sm" />}
                      onClick={() => {
                        void handleDownloadPdf(expandedExportId);
                      }}
                    />
                  </HStack>
                  {renderDashboardBody(true, expandedExportId)}
                </VStack>
              </LayoutContent>
            ) : null
          }
        />
      </Dialog>
    </>
  );
}

export function DashboardLoadingCard() {
  return (
    <Card variant="muted" padding={3} width="100%">
      <HStack gap={2} vAlign="center">
        <StatusDot variant="accent" label="Building executive dashboard" />
        <Text type="supporting" color="secondary">
          Building multi-chart executive dashboard…
        </Text>
      </HStack>
    </Card>
  );
}
