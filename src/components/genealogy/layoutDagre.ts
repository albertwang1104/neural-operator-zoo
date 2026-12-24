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
 * Builds a left-to-right chronological Dagre layout for React Flow nodes & edges.
 * Safely guards empty sets, single-node subsets, and filtered subgraphs so all
 * coordinates are finite and non-overlapping.
 */
export function buildDagreLayout(
  papers: Paper[],
  edges: LineageEdge[],
  options: BuildDagreLayoutOptions = {},
): { nodes: PaperFlowNode[]; edges: LineageFlowEdge[] } {
  if (papers.length === 0) {
    return { nodes: [], edges: [] };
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

  const positions = new Map<string, { x: number; y: number }>();

  if (sortedPapers.length === 1) {
    positions.set(sortedPapers[0].id, { x: 0, y: 0 });
  } else if (visibleEdges.length === 0) {
    // Disconnected filtered subset: clean chronological left-to-right grid
    const cols = Math.min(4, Math.ceil(Math.sqrt(sortedPapers.length)));
    sortedPapers.forEach((paper, idx) => {
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      positions.set(paper.id, {
        x: col * (NODE_WIDTH + 56),
        y: row * (NODE_HEIGHT + 36),
      });
    });
  } else {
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

    sortedPapers.forEach((paper, idx) => {
      const layoutNode = graph.node(paper.id);
      if (
        layoutNode &&
        Number.isFinite(layoutNode.x) &&
        Number.isFinite(layoutNode.y)
      ) {
        positions.set(paper.id, {
          x: Math.round(layoutNode.x - NODE_WIDTH / 2),
          y: Math.round(layoutNode.y - NODE_HEIGHT / 2),
        });
      } else {
        positions.set(paper.id, {
          x: (idx % 4) * (NODE_WIDTH + 56),
          y: Math.floor(idx / 4) * (NODE_HEIGHT + 36),
        });
      }
    });

    resolveAnyOverlaps(
      positions,
      sortedPapers.map((p) => p.id),
    );
  }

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

  const seenEdgeIds = new Map<string, number>();
  const flowEdges: LineageFlowEdge[] = visibleEdges.map((edge) => {
    const edgeKey = getEdgeKey(edge.source, edge.target);
    const seen = seenEdgeIds.get(edgeKey) ?? 0;
    seenEdgeIds.set(edgeKey, seen + 1);
    const id = seen === 0 ? edgeKey : `${edgeKey}#${seen}`;

    const relStyle = EDGE_RELATION_STYLES[edge.relation];
    const strokeColor = isDark ? relStyle.strokeDark : relStyle.strokeLight;

    return {
      id,
      source: edge.source,
      target: edge.target,
      type: 'default',
      animated: false,
      markerEnd: {
        type: MarkerType.ArrowClosed,
        width: 14,
        height: 14,
        color: strokeColor,
      },
      style: {
        stroke: strokeColor,
        strokeWidth: 1.6,
        strokeDasharray: relStyle.strokeDasharray,
      },
      data: {
        edge,
        edgeKey,
        relation: edge.relation,
        labelText: edge.label,
      },
    };
  });

  return { nodes, edges: flowEdges };
}
