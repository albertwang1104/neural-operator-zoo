import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Background,
  BackgroundVariant,
  Controls,
  MarkerType,
  MiniMap,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type NodeMouseHandler,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { Maximize2, RotateCcw } from 'lucide-react';
import { useCorpus } from '../../context/CorpusContext';
import { useTheme } from '../../context/ThemeContext';
import type { LineageEdge, Paper } from '../../types/corpus';
import {
  EDGE_RELATION_ORDER,
  EDGE_RELATION_STYLES,
  buildDagreLayout,
  getEdgeRelationColor,
  getLineageChain,
  getTrackAccentColor,
  type LineageFlowEdge,
  type PaperFlowNode,
} from './layoutDagre';
import { PaperNode } from './PaperNode';

const NODE_TYPES = {
  paper: PaperNode,
};

export interface GenealogyDagProps {
  papers: Paper[];
  allEdges: LineageEdge[];
  selectedPaperId: string | null;
  onSelectPaper: (paperId: string) => void;
  onResetFilters?: () => void;
}

function GenealogyDagCanvas({
  papers,
  allEdges,
  selectedPaperId,
  onSelectPaper,
  onResetFilters,
}: GenealogyDagProps) {
  const { trackById, paperById } = useCorpus();
  const { theme } = useTheme();
  const isDark = theme === 'dark';
  const { fitView } = useReactFlow();
  const [hoveredPaperId, setHoveredPaperId] = useState<string | null>(null);

  const visibleIdSet = useMemo(
    () => new Set(papers.map((p) => p.id)),
    [papers],
  );

  // Clear hovered paper if filtered out
  const effectiveHoveredId =
    hoveredPaperId && visibleIdSet.has(hoveredPaperId) ? hoveredPaperId : null;
  const effectiveSelectedId =
    selectedPaperId && visibleIdSet.has(selectedPaperId)
      ? selectedPaperId
      : null;

  const activeFocusId = effectiveHoveredId ?? effectiveSelectedId;

  const baseLayout = useMemo(
    () => buildDagreLayout(papers, allEdges, { trackById, isDark }),
    [papers, allEdges, trackById, isDark],
  );

  const visibleLineageEdges = useMemo(
    () =>
      allEdges.filter(
        (edge) =>
          visibleIdSet.has(edge.source) && visibleIdSet.has(edge.target),
      ),
    [allEdges, visibleIdSet],
  );

  const relationCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const edge of visibleLineageEdges) {
      counts.set(edge.relation, (counts.get(edge.relation) ?? 0) + 1);
    }
    return counts;
  }, [visibleLineageEdges]);

  const activeChain = useMemo(() => {
    if (!activeFocusId) {
      return null;
    }
    return getLineageChain(activeFocusId, visibleLineageEdges);
  }, [activeFocusId, visibleLineageEdges]);

  const styledNodes: PaperFlowNode[] = useMemo(() => {
    if (!activeFocusId || !activeChain) {
      return baseLayout.nodes;
    }

    return baseLayout.nodes.map((node) => {
      const isFocus = node.id === activeFocusId;
      const isAncestor = activeChain.ancestors.has(node.id);
      const isDescendant = activeChain.descendants.has(node.id);
      const isInChain = isFocus || isAncestor || isDescendant;

      return {
        ...node,
        zIndex: isFocus ? 20 : isInChain ? 10 : 1,
        data: {
          ...node.data,
          isSelected: node.id === effectiveSelectedId,
          isHovered: node.id === effectiveHoveredId,
          isInChain,
          isDimmed: !isInChain,
          chainRole: isFocus
            ? 'focus'
            : isAncestor
              ? 'ancestor'
              : isDescendant
                ? 'descendant'
                : null,
        },
      };
    });
  }, [
    baseLayout.nodes,
    activeFocusId,
    activeChain,
    effectiveSelectedId,
    effectiveHoveredId,
  ]);

  const styledEdges: LineageFlowEdge[] = useMemo(() => {
    if (!activeFocusId || !activeChain) {
      return baseLayout.edges;
    }

    return baseLayout.edges.map((edge) => {
      const edgeKey = edge.data?.edgeKey ?? `${edge.source}->${edge.target}`;
      const inChain = activeChain.edgeKeys.has(edgeKey);
      const rel = edge.data?.relation ?? 'extends';
      const strokeColor = getEdgeRelationColor(rel, isDark);
      const relStyle = EDGE_RELATION_STYLES[rel];

      return {
        ...edge,
        animated: inChain,
        zIndex: inChain ? 15 : 0,
        markerEnd: {
          type: MarkerType.ArrowClosed,
          width: inChain ? 16 : 12,
          height: inChain ? 16 : 12,
          color: strokeColor,
        },
        style: {
          ...edge.style,
          stroke: strokeColor,
          strokeWidth: inChain ? 2.5 : 1.2,
          strokeDasharray: relStyle.strokeDasharray,
          opacity: inChain ? 1 : 0.14,
        },
      };
    });
  }, [baseLayout.edges, activeFocusId, activeChain, isDark]);

  // Refit viewport smoothly when the filtered node set changes
  const paperKeySignature = useMemo(
    () => papers.map((p) => p.id).join(','),
    [papers],
  );

  useEffect(() => {
    if (papers.length === 0) {
      return;
    }
    const rafId = window.requestAnimationFrame(() => {
      fitView({ padding: 0.16, duration: 220, maxZoom: 1.15 });
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [paperKeySignature, papers.length, fitView]);

  const handleNodeClick: NodeMouseHandler<PaperFlowNode> = useCallback(
    (_event, node) => {
      onSelectPaper(node.id);
    },
    [onSelectPaper],
  );

  const handleNodeMouseEnter: NodeMouseHandler<PaperFlowNode> = useCallback(
    (_event, node) => {
      setHoveredPaperId(node.id);
    },
    [],
  );

  const handleNodeMouseLeave: NodeMouseHandler<PaperFlowNode> = useCallback(
    () => {
      setHoveredPaperId(null);
    },
    [],
  );

  const handleFitView = useCallback(() => {
    fitView({ padding: 0.16, duration: 260, maxZoom: 1.15 });
  }, [fitView]);

  const miniMapNodeColor = useCallback(
    (node: PaperFlowNode) => {
      const track = trackById.get(node.data.paper.track);
      return getTrackAccentColor(track, isDark);
    },
    [trackById, isDark],
  );

  const focusPaper = activeFocusId ? paperById.get(activeFocusId) : undefined;

  if (papers.length === 0) {
    return (
      <div className="space-y-3" data-testid="genealogy-dag-empty">
        <div className="flex flex-col items-center justify-center rounded-xl border border-hairline bg-subtle/40 px-6 py-20 text-center">
          <p className="font-editorial text-lg font-medium text-ink">
            沒有符合目前篩選條件的文獻
          </p>
          <p className="mt-1.5 text-sm text-ink-secondary">
            請嘗試放寬年份範圍或移除部分主線與屬性篩選條件，以顯示系譜演化圖。
          </p>
          {onResetFilters && (
            <button
              type="button"
              onClick={onResetFilters}
              className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-border-strong bg-surface px-3.5 py-2 text-[13px] font-medium text-ink transition-colors hover:bg-subtle"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              重設篩選
            </button>
          )}
        </div>
        <EdgeRelationLegend isDark={isDark} relationCounts={relationCounts} />
      </div>
    );
  }

  return (
    <div className="space-y-2.5" data-testid="genealogy-dag">
      <div
        className="relative h-[520px] w-full overflow-hidden rounded-xl border border-hairline sm:h-[580px]"
        style={{ backgroundColor: 'var(--bg-canvas)' }}
      >
        {/* Top-right fit view button */}
        <div className="absolute top-3 right-3 z-20">
          <button
            type="button"
            onClick={handleFitView}
            aria-label="重置視角至全圖"
            className="inline-flex items-center gap-1.5 rounded-lg border border-hairline bg-surface/92 px-2.5 py-1.5 text-[13px] font-medium text-ink-secondary backdrop-blur-xs transition-colors hover:border-border-strong hover:text-ink"
          >
            <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
            <span className="hidden sm:inline">全圖適配</span>
          </button>
        </div>

        <ReactFlow
          nodes={styledNodes}
          edges={styledEdges}
          nodeTypes={NODE_TYPES}
          onNodeClick={handleNodeClick}
          onNodeMouseEnter={handleNodeMouseEnter}
          onNodeMouseLeave={handleNodeMouseLeave}
          onPaneClick={() => setHoveredPaperId(null)}
          fitView
          fitViewOptions={{ padding: 0.16, maxZoom: 1.15 }}
          minZoom={0.18}
          maxZoom={1.8}
          nodesDraggable={false}
          nodesConnectable={false}
          elementsSelectable
          proOptions={{ hideAttribution: true }}
          colorMode={isDark ? 'dark' : 'light'}
        >
          <Background
            variant={BackgroundVariant.Dots}
            gap={20}
            size={1.25}
            color={isDark ? '#2A303B' : '#D8DCE0'}
          />
          <Controls
            showInteractive={false}
            position="bottom-left"
            className="editorial-rf-controls"
          />
          <MiniMap
            nodeColor={miniMapNodeColor}
            maskColor={
              isDark ? 'rgba(17, 19, 23, 0.72)' : 'rgba(255, 255, 255, 0.72)'
            }
            pannable
            zoomable
            position="bottom-right"
            className="editorial-rf-minimap hidden sm:block"
          />
        </ReactFlow>
      </div>

      {/* Quiet caption line below canvas frame (zero overlap with Fit View on 390px mobile) */}
      <div
        data-testid="dag-hint-caption"
        className="flex flex-wrap items-center justify-between gap-2 text-[13px] text-ink-secondary"
      >
        {focusPaper && activeChain ? (
          <p className="text-ink tabular-nums">
            <strong className="font-editorial font-semibold">
              {focusPaper.shortName}
            </strong>
            <span className="ml-2 text-ink-secondary">
              上游 {activeChain.ancestors.size} 篇 · 下游{' '}
              {activeChain.descendants.size} 篇
            </span>
          </p>
        ) : (
          <p>
            懸停節點可高亮完整上下游系譜 · 點擊節點開啟側欄預覽（左→右依時間演化）
          </p>
        )}
      </div>

      {/* Color-coded edge relation legend */}
      <EdgeRelationLegend isDark={isDark} relationCounts={relationCounts} />
    </div>
  );
}

function EdgeRelationLegend({
  isDark,
  relationCounts,
}: {
  isDark: boolean;
  relationCounts: Map<string, number>;
}) {
  return (
    <div
      data-testid="edge-relation-legend"
      className="border-t border-hairline pt-2.5"
    >
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[13px]">
        <span className="font-medium text-ink-muted">系譜關聯圖例</span>
        {EDGE_RELATION_ORDER.map((rel) => {
          const meta = EDGE_RELATION_STYLES[rel];
          const color = isDark ? meta.strokeDark : meta.strokeLight;
          const count = relationCounts.get(rel) ?? 0;

          return (
            <div
              key={rel}
              className="inline-flex items-center gap-1.5 text-ink-secondary"
            >
              <svg
                width="22"
                height="10"
                viewBox="0 0 22 10"
                aria-hidden="true"
                className="shrink-0"
              >
                <line
                  x1="1"
                  y1="5"
                  x2="16"
                  y2="5"
                  stroke={color}
                  strokeWidth="2"
                  strokeDasharray={meta.strokeDasharray}
                />
                <polygon points="15,2 21,5 15,8" fill={color} />
              </svg>
              <span>{meta.labelZh}</span>
              <span className="text-ink-muted tabular-nums">({count})</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function GenealogyDag(props: GenealogyDagProps) {
  return (
    <ReactFlowProvider>
      <GenealogyDagCanvas {...props} />
    </ReactFlowProvider>
  );
}
