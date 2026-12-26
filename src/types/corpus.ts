import { z } from 'zod';

export const DEEPONET_BLOCK_IDS = [
  'input',
  'branch',
  'trunk',
  'fusion',
  'loss',
  'geometry',
] as const;

export const DeepONetBlockIdSchema = z.enum(DEEPONET_BLOCK_IDS);
export type DeepONetBlockId = z.infer<typeof DeepONetBlockIdSchema>;

export const BLUEPRINT_FAMILIES = [
  'deeponet',
  'fno',
  'gno',
  'cno',
  'transformer',
  'foundation',
  'interface_solver',
] as const;

export const BlueprintFamilySchema = z.enum(BLUEPRINT_FAMILIES);
export type BlueprintFamily = z.infer<typeof BlueprintFamilySchema>;

export const EDGE_RELATIONS = [
  'extends',
  'replaces_trunk',
  'adds_physics',
  'overcomes_nwidth',
  'generalizes',
  'hybrids_with',
  'contrasts_with',
  'foundation_evolution',
] as const;

export const EdgeRelationSchema = z.enum(EDGE_RELATIONS);
export type EdgeRelation = z.infer<typeof EdgeRelationSchema>;

export const BlockChangeTypeSchema = z.enum(['added', 'modified', 'replaced']);
export type BlockChangeType = z.infer<typeof BlockChangeTypeSchema>;

const HexColorSchema = z
  .string()
  .regex(/^#[0-9A-Fa-f]{6}$/, 'Expected 6-digit hex color (e.g. #2B5B84)');

const HttpUrlSchema = z
  .string()
  .url('Expected a valid URL')
  .refine((u) => /^https?:\/\//i.test(u), 'URL must use http:// or https://');

export const TrackSchema = z.object({
  id: z.string().min(1),
  titleZh: z.string().min(1),
  titleEn: z.string().min(1),
  color: HexColorSchema,
  darkColor: HexColorSchema.optional(),
  description: z.string().min(1),
});
export type Track = z.infer<typeof TrackSchema>;

export const TracksFileSchema = z.object({
  tracks: z.array(TrackSchema).min(1),
});

export const PaperLinksSchema = z.object({
  arxiv: HttpUrlSchema.nullable().default(null),
  doi: HttpUrlSchema.nullable().default(null),
  code: HttpUrlSchema.nullable().default(null),
  project: HttpUrlSchema.nullable().optional().default(null),
});
export type PaperLinks = z.infer<typeof PaperLinksSchema>;

export const MathFormulationSchema = z.object({
  equation: z.string().min(1),
  explanation: z.string().min(1),
});
export type MathFormulation = z.infer<typeof MathFormulationSchema>;

export const BlockAnnotationSchema = z.object({
  changeType: BlockChangeTypeSchema,
  title: z.string().min(1),
  delta: z.string().min(1),
});
export type BlockAnnotation = z.infer<typeof BlockAnnotationSchema>;

export const DeeponetContrastSchema = z.object({
  paradigm: z.string().min(1),
  inputHandling: z.string().min(1),
  discretization: z.string().min(1),
  strengthsVsDeepONet: z.array(z.string().min(1)).min(1),
  tradeoffsVsDeepONet: z.array(z.string().min(1)).min(1),
});
export type DeeponetContrast = z.infer<typeof DeeponetContrastSchema>;

const deeponetBlockIdSet = new Set<string>(DEEPONET_BLOCK_IDS);

export const ArchitectureDiffSchema = z
  .object({
    family: BlueprintFamilySchema,
    baseDiagram: BlueprintFamilySchema,
    isBaselineOrTheory: z.boolean().optional().default(false),
    modifiedBlocks: z.array(DeepONetBlockIdSchema).optional().default([]),
    vanillaFormula: z.string().min(1),
    variantFormula: z.string().min(1),
    blockAnnotations: z.record(z.string(), BlockAnnotationSchema).default({}),
    deeponetContrast: DeeponetContrastSchema.nullable().optional().default(null),
  })
  .superRefine((diff, ctx) => {
    if (diff.baseDiagram === 'deeponet') {
      if (!diff.isBaselineOrTheory && diff.modifiedBlocks.length === 0) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['modifiedBlocks'],
          message:
            'modifiedBlocks must contain at least one block when baseDiagram is "deeponet" (set isBaselineOrTheory: true for Vanilla DeepONet or pure theory papers).',
        });
      }

      for (const key of Object.keys(diff.blockAnnotations)) {
        if (!deeponetBlockIdSet.has(key)) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ['blockAnnotations', key],
            message: `Invalid DeepONet block annotation key "${key}". Expected one of: ${DEEPONET_BLOCK_IDS.join(', ')}.`,
          });
        }
      }
    }
  });
export type ArchitectureDiff = z.infer<typeof ArchitectureDiffSchema>;

export const BenchmarkEntrySchema = z.object({
  pde: z.string().min(1),
  metric: z.string().min(1),
  result: z.string().min(1),
  source: z.string().min(1),
  notes: z.string().optional().default(''),
});
export type BenchmarkEntry = z.infer<typeof BenchmarkEntrySchema>;

export const DiscretizationInvarianceSchema = z.enum([
  'Yes',
  'Query-only',
  'Mesh-dependent',
  'Token-based',
]);

export const ComplexGeometrySchema = z.enum([
  'Native',
  'Moderate',
  'Limited',
]);

export const DataRequirementSchema = z.enum([
  'High',
  'Medium',
  'Low / Zero interior',
  'Pretrain + Few-shot',
]);

export const MatrixAttributesSchema = z.object({
  inputRepresentation: z.string().min(1),
  discretizationInvariant: DiscretizationInvarianceSchema,
  complexGeometry: ComplexGeometrySchema,
  physicsInformed: z.boolean(),
  multiInput: z.boolean(),
  uqSupport: z.boolean(),
  dataRequirement: DataRequirementSchema,
  complexity: z.string().min(1),
  primaryPdes: z.array(z.string().min(1)),
});
export type MatrixAttributes = z.infer<typeof MatrixAttributesSchema>;

export const PaperSchema = z.object({
  id: z
    .string()
    .regex(
      /^[a-z0-9][a-z0-9_-]*$/,
      'Paper id must be a lowercase slug matching its YAML filename',
    ),
  shortName: z.string().min(1),
  title: z.string().min(1),
  authors: z.array(z.string().min(1)).min(1),
  year: z.number().int().min(1950).max(2035),
  venue: z.string().min(1),
  track: z.string().min(1),
  tags: z.array(z.string().min(1)).default([]),
  links: PaperLinksSchema,
  bibtex: z.string().min(1),
  summary: z.string().min(1),
  problemBackground: z.string().min(1),
  mathFormulation: MathFormulationSchema,
  architectureDiff: ArchitectureDiffSchema,
  theoryGuarantees: z.string().min(1),
  benchmarks: z.array(BenchmarkEntrySchema).default([]),
  limitations: z.array(z.string().min(1)).default([]),
  extensions: z.array(z.string().min(1)).default([]),
  matrixAttributes: MatrixAttributesSchema,
  pdeDemoIds: z.array(z.string().min(1)).default([]),
});
export type Paper = z.infer<typeof PaperSchema>;

export const EdgeSchema = z
  .object({
    source: z.string().min(1),
    target: z.string().min(1),
    relation: EdgeRelationSchema,
    label: z.string().min(1),
  })
  .refine((edge) => edge.source !== edge.target, {
    message: 'Self-loop edge (source === target) is not allowed in a DAG',
  });
export type LineageEdge = z.infer<typeof EdgeSchema>;

export const EdgesFileSchema = z.object({
  edges: z.array(EdgeSchema),
});

export const CorpusSchema = z.object({
  generatedAt: z.string(),
  tracks: z.array(TrackSchema),
  papers: z.array(PaperSchema),
  edges: z.array(EdgeSchema),
  adjacency: z.object({
    incoming: z.record(z.string(), z.array(EdgeSchema)),
    outgoing: z.record(z.string(), z.array(EdgeSchema)),
  }),
});
export type Corpus = z.infer<typeof CorpusSchema>;
