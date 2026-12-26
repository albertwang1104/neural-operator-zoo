import dagre from 'dagre';
import {
  MarkerType,
  Position,
  type Edge,
  type Node,
} from '@xyflow/react';
import type {
  EdgeRelation,
  LineageEdge,
  Paper,
  Track,
} from '../../types/corpus';

export const NODE_WIDTH = 236;
export const NODE_HEIGHT = 96;

export type DagEraId =
  | 'era-1995'
  | 'era-2019-2021'
  | 'era-2022-2023'
  | 'era-2024-2026';

export interface DagEraDefinition {
  id: DagEraId;
  label: string;
  minYear: number;
  maxYear: number;
}

export const DAG_ERA_DEFINITIONS: readonly DagEraDefinition[] = [
  { id: 'era-1995', label: '1995 理論奠基', minYear: 1990, maxYear: 2018 },
  {
    id: 'era-2019-2021',
    label: '2019–2021 算子網路誕生',
    minYear: 2019,
    maxYear: 2021,
  },
  {
    id: 'era-2022-2023',
    label: '2022–2023 基底／物理／幾何擴展',
    minYear: 2022,
    maxYear: 2023,
  },
  {
    id: 'era-2024-2026',
    label: '2024–2026 基礎算子模型',
    minYear: 2024,
    maxYear: 2026,
  },
];

export interface EraSwimlaneBand {
  id: DagEraId;
  label: string;
  xStart: number;
  xEnd: number;
  width: number;
  yStart: number;
  yEnd: number;
  height: number;
  paperCount: number;
}

export function getPaperEraId(year: number): DagEraId {
  if (year <= 2018) return 'era-1995';
  if (year <= 2021) return 'era-2019-2021';
  if (year <= 2023) return 'era-2022-2023';
  return 'era-2024-2026';
}

export function getNeutralEdgeColor(isDark: boolean): string {
  return isDark ? '#4B5565' : '#94A3B8';
}

export interface EdgeRelationStyle {
  relation: EdgeRelation;
  labelZh: string;
  strokeLight: string;
  strokeDark: string;
  strokeDasharray?: string;
}

export const EDGE_RELATION_STYLES: Record<EdgeRelation, EdgeRelationStyle> = {
  extends: {
    relation: 'extends',
    labelZh: '直接延伸',
    strokeLight: '#2B5B84',
    strokeDark: '#7CB4E8',
  },
  replaces_trunk: {
    relation: 'replaces_trunk',
    labelZh: '替換 Trunk 基底',
    strokeLight: '#9C4A2D',
    strokeDark: '#F09673',
  },
  adds_physics: {
    relation: 'adds_physics',
    labelZh: '引入物理約束',
    strokeLight: '#2E6F5E',
    strokeDark: '#6AD0B4',
  },
  overcomes_nwidth: {
    relation: 'overcomes_nwidth',
    labelZh: '突破 n-width',
    strokeLight: '#B83B5E',
    strokeDark: '#F284A2',
  },
  generalizes: {
    relation: 'generalizes',
    labelZh: '範式推廣',
    strokeLight: '#6D4C91',
    strokeDark: '#B99CE0',
  },
  hybrids_with: {
    relation: 'hybrids_with',
    labelZh: '架構混合',
    strokeLight: '#9E6B1E',
    strokeDark: '#EAB866',
    strokeDasharray: '6 3',
  },
  contrasts_with: {
    relation: 'contrasts_with',
    labelZh: '範式對照',
    strokeLight: '#64748B',
    strokeDark: '#94A3B8',
    strokeDasharray: '4 4',
  },
  foundation_evolution: {
    relation: 'foundation_evolution',
    labelZh: '基礎模型演進',
    strokeLight: '#0F766E',
    strokeDark: '#5EEAD4',
  },
};

export const EDGE_RELATION_ORDER: EdgeRelation[] = [
  'extends',
  'replaces_trunk',
  'adds_physics',
  'overcomes_nwidth',
  'generalizes',
  'hybrids_with',
  'contrasts_with',
  'foundation_evolution',
];

const DEFAULT_TRACK_ORDER: Record<string, number> = {
  'foundation-theory': 0,
  'physics-weak': 1,
  'basis-nwidth': 2,
  'multi-uq': 3,
  'geometry-hybrid': 4,
  'operator-baselines': 5,
  'interface-problems': 6,
};

export interface PaperNodeData extends Record<string, unknown> {
  paper: Paper;
  trackTitleZh: string;
  trackColor: string;
  trackDarkColor: string;
  incomingCount: number;
  outgoingCount: number;
  isSelected: boolean;
  isHovered: boolean;
  isInChain: boolean;
  isDimmed: boolean;
  chainRole: 'focus' | 'ancestor' | 'descendant' | null;
}

export interface LineageEdgeData extends Record<string, unknown> {
  edge: LineageEdge;
  edgeKey: string;
  relation: EdgeRelation;
  labelText: string;
}

export type PaperFlowNode = Node<PaperNodeData, 'paper'>;
export type LineageFlowEdge = Edge<LineageEdgeData>;

export interface BuildDagreLayoutOptions {
  trackById?: Map<string, Track>;
  isDark?: boolean;
}

export function getEdgeKey(source: string, target: string): string {
  return `${source}->${target}`;
}

export function getEdgeRelationColor(
  relation: EdgeRelation,
  isDark: boolean,
): string {
  const style = EDGE_RELATION_STYLES[relation];
  return isDark ? style.strokeDark : style.strokeLight;
}

export function getTrackAccentColor(
  track: Track | undefined,
  isDark: boolean,
): string {
  if (!track) {
    return isDark ? '#7CB4E8' : '#2B5B84';
  }
  return isDark ? (track.darkColor ?? track.color) : track.color;
}

/**
 * Computes complete transitive upstream ancestors, downstream descendants,
 * and connecting edge keys (`source->target`) for a given paper in the lineage DAG.
 * Guards cycles defensively with visited sets.
 */
export function getLineageChain(
  paperId: string,
  edges: LineageEdge[],
): {
  ancestors: Set<string>;
  descendants: Set<string>;
  edgeKeys: Set<string>;
} {
  const ancestors = new Set<string>();
  const descendants = new Set<string>();
  const edgeKeys = new Set<string>();

  if (!paperId || edges.length === 0) {
    return { ancestors, descendants, edgeKeys };
  }

  const incomingMap = new Map<string, LineageEdge[]>();
  const outgoingMap = new Map<string, LineageEdge[]>();

  for (const edge of edges) {
    if (edge.source === edge.target) {
      continue;
    }
    const inList = incomingMap.get(edge.target);
    if (inList) {
      inList.push(edge);
    } else {
      incomingMap.set(edge.target, [edge]);
    }
    const outList = outgoingMap.get(edge.source);
    if (outList) {
      outList.push(edge);
    } else {
      outgoingMap.set(edge.source, [edge]);
    }
  }

  // BFS upstream (ancestors)
  const visitedUp = new Set<string>([paperId]);
  const queueUp: string[] = [paperId];
  while (queueUp.length > 0) {
    const current = queueUp.shift()!;
    const inEdges = incomingMap.get(current) ?? [];
    for (const edge of inEdges) {
      if (edge.source === paperId) {
        continue;
      }
      edgeKeys.add(getEdgeKey(edge.source, edge.target));
      if (!visitedUp.has(edge.source)) {
        visitedUp.add(edge.source);
        ancestors.add(edge.source);
        queueUp.push(edge.source);
      }
    }
  }

  // BFS downstream (descendants)
  const visitedDown = new Set<string>([paperId]);
  const queueDown: string[] = [paperId];
  while (queueDown.length > 0) {
    const current = queueDown.shift()!;
    const outEdges = outgoingMap.get(current) ?? [];
    for (const edge of outEdges) {
      if (edge.target === paperId) {
        continue;
      }
      edgeKeys.add(getEdgeKey(edge.source, edge.target));
      if (!visitedDown.has(edge.target)) {
        visitedDown.add(edge.target);
        descendants.add(edge.target);
        queueDown.push(edge.target);
      }
    }
  }

  return { ancestors, descendants, edgeKeys };
}

function sortPapersChronologically(papers: Paper[]): Paper[] {
  return [...papers].sort((a, b) => {
    if (a.year !== b.year) {
      return a.year - b.year;
    }
    const trackDiff =
      (DEFAULT_TRACK_ORDER[a.track] ?? 99) -
      (DEFAULT_TRACK_ORDER[b.track] ?? 99);
    if (trackDiff !== 0) {
      return trackDiff;
    }
    return a.shortName.localeCompare(b.shortName, 'en');
  });
}

function resolveAnyOverlaps(
  positions: Map<string, { x: number; y: number }>,
  orderedIds: string[],
): void {
  const placed: Array<{ id: string; x: number; y: number }> = [];
  const gapX = 24;
  const gapY = 24;

  for (const id of orderedIds) {
    const pos = positions.get(id);
    if (!pos) continue;

    let x = Number.isFinite(pos.x) ? pos.x : 0;
    let y = Number.isFinite(pos.y) ? pos.y : 0;

    let guard = 0;
    while (guard < 200) {
      const collider = placed.find(
        (other) =>
          x < other.x + NODE_WIDTH + gapX * 0.25 &&
          x + NODE_WIDTH + gapX * 0.25 > other.x &&
          y < other.y + NODE_HEIGHT + gapY * 0.25 &&
          y + NODE_HEIGHT + gapY * 0.25 > other.y,
      );
      if (!collider) {
        break;
      }
      y = collider.y + NODE_HEIGHT + gapY;
      guard += 1;
    }

    positions.set(id, { x, y });
    placed.push({ id, x, y });
  }
}

/**
 * Applies hover/selection lineage focus styling to edges:
 * - Active chain edges use the focal accent color AND render their `edge.label`
 *   with a solid canvas ground halo (`var(--bg-canvas)` + hairline border).
 * - Non-chain edges fade into quiet low-opacity neutral gray with no label clutter.
 */
export function applyDagFocusEdges(
  edges: LineageFlowEdge[],
  activeChainEdgeKeys: Set<string> | null,
  focusAccentColor: string,
  isDark: boolean,
): LineageFlowEdge[] {
  if (!activeChainEdgeKeys) {
    return edges;
  }

  const neutralStroke = getNeutralEdgeColor(isDark);

  return edges.map((edge) => {
    const edgeKey = edge.data?.edgeKey ?? `${edge.source}->${edge.target}`;
    const inChain = activeChainEdgeKeys.has(edgeKey);
    const rel = edge.data?.relation ?? 'extends';
    const relStyle = EDGE_RELATION_STYLES[rel];

    if (inChain) {
      const displayLabel = edge.data?.labelText?.trim() || relStyle.labelZh;
      return {
        ...edge,
        animated: true,
        zIndex: 15,
        label: displayLabel,
        labelShowBg: true,
        labelBgPadding: [7, 3] as [number, number],
        labelBgBorderRadius: 6,
        labelStyle: {
          fill: isDark ? '#E8E6E1' : '#111111',
          fontSize: 11,
          fontWeight: 500,
          fontFamily: 'var(--font-sans)',
        },
        labelBgStyle: {
          fill: 'var(--bg-canvas)',
          fillOpacity: 0.96,
          stroke: 'var(--border-hairline)',
          strokeWidth: 1,
        },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          width: 15,
          height: 15,
          color: focusAccentColor,
        },
        style: {
          ...edge.style,
          stroke: focusAccentColor,
          strokeWidth: 2.3,
          strokeDasharray: relStyle.strokeDasharray,
          opacity: 1,
        },
      };
    }

    return {
      ...edge,
      animated: false,
      zIndex: 0,
      label: undefined,
      markerEnd: {
        type: MarkerType.ArrowClosed,
        width: 11,
        height: 11,
        color: neutralStroke,
      },
      style: {
        ...edge.style,
        stroke: neutralStroke,
        strokeWidth: 1.1,
        strokeDasharray: relStyle.strokeDasharray,
        opacity: 0.14,
      },
    };
  });
}

/**
 * Builds a left-to-right chronological era-swimlane Dagre layout for React Flow.
 * Uses Dagre crossing-minimization for vertical ordering while placing every paper
 * cleanly inside its chronological era swimlane band with zero overlaps and quiet
 * neutral hairline rest edges.
 */
export function buildDagreLayout(
  papers: Paper[],
  edges: LineageEdge[],
  options: BuildDagreLayoutOptions = {},
): {
  nodes: PaperFlowNode[];
  edges: LineageFlowEdge[];
  eraSwimlanes: EraSwimlaneBand[];
} {
  if (papers.length === 0) {
    return { nodes: [], edges: [], eraSwimlanes: [] };
  }

  const { trackById, isDark = false } = options;
  const sortedPapers = sortPapersChronologically(papers);
  const paperIdSet = new Set(sortedPapers.map((p) => p.id));

  // Keep only edges whose endpoints are both visible in the filtered set
  const visibleEdges = edges.filter(
    (edge) =>
      edge.source !== edge.target &&
      paperIdSet.has(edge.source) &&
      paperIdSet.has(edge.target),
  );

  // Degree counts within visible subgraph
  const incomingCounts = new Map<string, number>();
  const outgoingCounts = new Map<string, number>();
  for (const edge of visibleEdges) {
    outgoingCounts.set(
      edge.source,
      (outgoingCounts.get(edge.source) ?? 0) + 1,
    );
    incomingCounts.set(
      edge.target,
      (incomingCounts.get(edge.target) ?? 0) + 1,
    );
  }

  // Compute crossing-minimized Dagre vertical hints when edges exist
  const dagreYHint = new Map<string, number>();
  if (sortedPapers.length > 1 && visibleEdges.length > 0) {
    const graph = new dagre.graphlib.Graph();
    graph.setDefaultEdgeLabel(() => ({}));
    graph.setGraph({
      rankdir: 'LR',
      nodesep: 32,
      ranksep: 96,
      edgesep: 18,
      marginx: 24,
      marginy: 24,
      ranker: 'network-simplex',
    });

    for (const paper of sortedPapers) {
      graph.setNode(paper.id, { width: NODE_WIDTH, height: NODE_HEIGHT });
    }
    for (const edge of visibleEdges) {
      graph.setEdge(edge.source, edge.target);
    }

    dagre.layout(graph);

    for (const paper of sortedPapers) {
      const layoutNode = graph.node(paper.id);
      if (layoutNode && Number.isFinite(layoutNode.y)) {
        dagreYHint.set(paper.id, layoutNode.y);
      }
    }
  }

  // Group papers by chronological era and assign non-overlapping era columns
  const papersByEra = new Map<DagEraId, Paper[]>();
  for (const def of DAG_ERA_DEFINITIONS) {
    papersByEra.set(def.id, []);
  }
  for (const paper of sortedPapers) {
    const eraId = getPaperEraId(paper.year);
    papersByEra.get(eraId)!.push(paper);
  }

  const COL_STRIDE = NODE_WIDTH + 92; // 328px between adjacent sub-columns
  const ERA_EXTRA_GAP = 64; // breathing room between distinct era bands
  const ROW_STRIDE = NODE_HEIGHT + 28; // 124px vertical pitch
  const BAND_PAD_X = 28;
  const BAND_HEADER_TOP = 64;
  const BAND_PAD_BOTTOM = 28;

  // Build ordered sub-columns per non-empty era
  const eraColumns: Array<{
    def: DagEraDefinition;
    cols: Paper[][];
    paperCount: number;
  }> = [];

  for (const def of DAG_ERA_DEFINITIONS) {
    const eraPapers = papersByEra.get(def.id) ?? [];
    if (eraPapers.length === 0) continue;

    const eraIdSet = new Set(eraPapers.map((p) => p.id));
    const hasIntraParent = new Set<string>();
    for (const edge of visibleEdges) {
      if (eraIdSet.has(edge.source) && eraIdSet.has(edge.target)) {
        hasIntraParent.add(edge.target);
      }
    }

    const sortSubCol = (list: Paper[]) =>
      [...list].sort((a, b) => {
        const ya = dagreYHint.get(a.id);
        const yb = dagreYHint.get(b.id);
        if (ya !== undefined && yb !== undefined && ya !== yb) {
          return ya - yb;
        }
        const trackDiff =
          (DEFAULT_TRACK_ORDER[a.track] ?? 99) -
          (DEFAULT_TRACK_ORDER[b.track] ?? 99);
        if (trackDiff !== 0) return trackDiff;
        if (a.year !== b.year) return a.year - b.year;
        return a.shortName.localeCompare(b.shortName, 'en');
      });

    let cols: Paper[][];
    if (eraPapers.length <= 3 && hasIntraParent.size === 0) {
      cols = [sortSubCol(eraPapers)];
    } else if (def.id === 'era-2022-2023' && eraPapers.length > 5) {
      // Split 2022 (left) vs 2023 or intra-era descendants (right) for compact aspect ratio
      const col0: Paper[] = [];
      const col1: Paper[] = [];
      for (const p of eraPapers) {
        if (p.year >= 2023 || hasIntraParent.has(p.id)) {
          col1.push(p);
        } else {
          col0.push(p);
        }
      }
      cols = [col0, col1].filter((c) => c.length > 0).map(sortSubCol);
    } else if (hasIntraParent.size > 0 && hasIntraParent.size < eraPapers.length) {
      const col0 = eraPapers.filter((p) => !hasIntraParent.has(p.id));
      const col1 = eraPapers.filter((p) => hasIntraParent.has(p.id));
      cols = [col0, col1].filter((c) => c.length > 0).map(sortSubCol);
    } else if (eraPapers.length > 7) {
      const sorted = sortSubCol(eraPapers);
      const mid = Math.ceil(sorted.length / 2);
      cols = [sorted.slice(0, mid), sorted.slice(mid)];
    } else {
      cols = [sortSubCol(eraPapers)];
    }

    eraColumns.push({ def, cols, paperCount: eraPapers.length });
  }

  const maxColHeight = eraColumns.reduce((acc, era) => {
    for (const col of era.cols) {
      const h = col.length * ROW_STRIDE - (ROW_STRIDE - NODE_HEIGHT);
      if (h > acc) acc = h;
    }
    return acc;
  }, NODE_HEIGHT);

  const positions = new Map<string, { x: number; y: number }>();
  const rawBands: Array<{
    def: DagEraDefinition;
    xStart: number;
    xEnd: number;
    paperCount: number;
  }> = [];

  let cursorX = 36;
  eraColumns.forEach((era, eraIdx) => {
    if (eraIdx > 0) {
      cursorX += ERA_EXTRA_GAP;
    }
    const eraMinX = cursorX;
    let eraMaxX = cursorX;

    era.cols.forEach((col, colIdx) => {
      const colX = cursorX + colIdx * COL_STRIDE;
      eraMaxX = colX;
      const colHeight = col.length * ROW_STRIDE - (ROW_STRIDE - NODE_HEIGHT);
      const startY = Math.round((maxColHeight - colHeight) / 2);

      col.forEach((paper, rowIdx) => {
        positions.set(paper.id, {
          x: colX,
          y: startY + rowIdx * ROW_STRIDE,
        });
      });
    });

    rawBands.push({
      def: era.def,
      xStart: eraMinX - BAND_PAD_X,
      xEnd: eraMaxX + NODE_WIDTH + BAND_PAD_X,
      paperCount: era.paperCount,
    });

    cursorX = eraMaxX + COL_STRIDE;
  });

  resolveAnyOverlaps(
    positions,
    sortedPapers.map((p) => p.id),
  );

  // Compute uniform vertical bounds across all placed nodes for era swimlanes
  let globalMinY = Number.POSITIVE_INFINITY;
  let globalMaxY = Number.NEGATIVE_INFINITY;
  for (const pos of positions.values()) {
    if (pos.y < globalMinY) globalMinY = pos.y;
    if (pos.y + NODE_HEIGHT > globalMaxY) globalMaxY = pos.y + NODE_HEIGHT;
  }
  if (!Number.isFinite(globalMinY)) globalMinY = 0;
  if (!Number.isFinite(globalMaxY)) globalMaxY = NODE_HEIGHT;

  const bandYStart = Math.round(globalMinY - BAND_HEADER_TOP);
  const bandYEnd = Math.round(globalMaxY + BAND_PAD_BOTTOM);
  const bandHeight = Math.max(NODE_HEIGHT + BAND_HEADER_TOP + BAND_PAD_BOTTOM, bandYEnd - bandYStart);

  const eraSwimlanes: EraSwimlaneBand[] = rawBands.map((b) => ({
    id: b.def.id,
    label: b.def.label,
    xStart: b.xStart,
    xEnd: b.xEnd,
    width: b.xEnd - b.xStart,
    yStart: bandYStart,
    yEnd: bandYEnd,
    height: bandHeight,
    paperCount: b.paperCount,
  }));

  const nodes: PaperFlowNode[] = sortedPapers.map((paper) => {
    const pos = positions.get(paper.id) ?? { x: 0, y: 0 };
    const track = trackById?.get(paper.track);
    return {
      id: paper.id,
      type: 'paper',
      position: pos,
      sourcePosition: Position.Right,
      targetPosition: Position.Left,
      width: NODE_WIDTH,
      height: NODE_HEIGHT,
      data: {
        paper,
        trackTitleZh: track?.titleZh ?? paper.track,
        trackColor: track?.color ?? '#2B5B84',
        trackDarkColor: track?.darkColor ?? track?.color ?? '#7CB4E8',
        incomingCount: incomingCounts.get(paper.id) ?? 0,
        outgoingCount: outgoingCounts.get(paper.id) ?? 0,
        isSelected: false,
        isHovered: false,
        isInChain: false,
        isDimmed: false,
        chainRole: null,
      },
    };
  });

  const neutralStroke = getNeutralEdgeColor(isDark);
  const seenEdgeIds = new Map<string, number>();
  const flowEdges: LineageFlowEdge[] = visibleEdges.map((edge) => {
    const edgeKey = getEdgeKey(edge.source, edge.target);
    const seen = seenEdgeIds.get(edgeKey) ?? 0;
    seenEdgeIds.set(edgeKey, seen + 1);
    const id = seen === 0 ? edgeKey : `${edgeKey}#${seen}`;

    const relStyle = EDGE_RELATION_STYLES[edge.relation];

    return {
      id,
      source: edge.source,
      target: edge.target,
      type: 'default',
      animated: false,
      markerEnd: {
        type: MarkerType.ArrowClosed,
        width: 13,
        height: 13,
        color: neutralStroke,
      },
      style: {
        stroke: neutralStroke,
        strokeWidth: 1.35,
        strokeDasharray: relStyle.strokeDasharray,
        opacity: 0.78,
      },
      data: {
        edge,
        edgeKey,
        relation: edge.relation,
        labelText: edge.label,
      },
    };
  });

  return { nodes, edges: flowEdges, eraSwimlanes };
}
