import { z } from 'zod';

const FiniteNumber = z.number().finite();
const Array1D = z.array(FiniteNumber).min(1);
const Array2D = z.array(Array1D).min(1);
const Array3D = z.array(Array2D).min(1);

export const PdeDimensionSchema = z.enum(['1d', '1d_spacetime', '2d']);
export type PdeDimension = z.infer<typeof PdeDimensionSchema>;

export const PdeModelMetaSchema = z.object({
  id: z.string().min(1),
  name: z.string().min(1),
  paperId: z.string().min(1).nullable().optional().default(null),
  meanRelL2: FiniteNumber.nonnegative(),
  params: z.number().int().nonnegative(),
  color: z.string().min(1),
});
export type PdeModelMeta = z.infer<typeof PdeModelMetaSchema>;

export const BasisDecompositionSchema = z
  .object({
    bias: FiniteNumber,
    branchCoeffs: z.array(FiniteNumber).min(1),
    relL2ByRank: z.array(FiniteNumber.nonnegative()).min(1),
    trunkModes: z.array(Array1D).optional(),
  })
  .superRefine((decomp, ctx) => {
    const rank = decomp.branchCoeffs.length;
    if (decomp.relL2ByRank.length !== rank) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['relL2ByRank'],
        message: `relL2ByRank length (${decomp.relL2ByRank.length}) must match branchCoeffs length (${rank}).`,
      });
    }
    if (decomp.trunkModes && decomp.trunkModes.length !== rank) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: ['trunkModes'],
        message: `trunkModes count (${decomp.trunkModes.length}) must match branchCoeffs length (${rank}).`,
      });
    }
  });
export type BasisDecomposition = z.infer<typeof BasisDecompositionSchema>;

const PdeDatasetBaseFields = {
  id: z.string().min(1),
  title: z.string().min(1),
  titleZh: z.string().min(1),
  equation: z.string().min(1),
  description: z.string().min(1),
  relatedPaperIds: z.array(z.string().min(1)).default([]),
  models: z.array(PdeModelMetaSchema).min(1),
};

const Prediction1DSchema = z.object({
  pred: Array1D,
  absError: Array1D,
  relL2: FiniteNumber.nonnegative(),
});

const Prediction2DSchema = z.object({
  pred: Array2D,
  absError: Array2D,
  relL2: FiniteNumber.nonnegative(),
});

const SampleBaseFields = {
  id: z.string().min(1),
  label: z.string().min(1),
  inputLabel: z.string().min(1),
  outputLabel: z.string().min(1),
  basisDecomposition: z.record(z.string(), BasisDecompositionSchema).optional(),
};

export const SharedBasisModes1DSchema = z.object({
  label: z.string().min(1),
  modes: Array2D,
});

export const SharedBasisModes2DSchema = z.object({
  label: z.string().min(1),
  modes: Array3D,
});

export const PdeDataset1DSchema = z.object({
  ...PdeDatasetBaseFields,
  dimension: z.literal('1d'),
  grid: z.object({
    x: Array1D,
    xLabel: z.string().min(1),
  }),
  samples: z
    .array(
      z.object({
        ...SampleBaseFields,
        input: Array1D,
        groundTruth: Array1D,
        predictions: z.record(z.string(), Prediction1DSchema),
      }),
    )
    .min(1),
  sharedBasisModes: z.record(z.string(), SharedBasisModes1DSchema).optional(),
});

export const PdeDataset1DSpacetimeSchema = z.object({
  ...PdeDatasetBaseFields,
  dimension: z.literal('1d_spacetime'),
  grid: z.object({
    x: Array1D,
    t: Array1D,
    xLabel: z.string().min(1),
    tLabel: z.string().min(1),
  }),
  samples: z
    .array(
      z.object({
        ...SampleBaseFields,
        input: Array1D,
        groundTruth: Array2D,
        predictions: z.record(z.string(), Prediction2DSchema),
      }),
    )
    .min(1),
  sharedBasisModes: z.record(z.string(), SharedBasisModes2DSchema).optional(),
});

export const PdeDataset2DSchema = z.object({
  ...PdeDatasetBaseFields,
  dimension: z.literal('2d'),
  grid: z.object({
    x: Array1D,
    y: Array1D,
    xLabel: z.string().min(1),
    yLabel: z.string().min(1),
  }),
  samples: z
    .array(
      z.object({
        ...SampleBaseFields,
        input: Array2D,
        groundTruth: Array2D,
        predictions: z.record(z.string(), Prediction2DSchema),
      }),
    )
    .min(1),
  sharedBasisModes: z.record(z.string(), SharedBasisModes2DSchema).optional(),
});

function validate1DLength(
  arr: number[],
  expected: number,
  path: (string | number)[],
  ctx: z.RefinementCtx,
  label: string,
): void {
  if (arr.length !== expected) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      path,
      message: `${label} length (${arr.length}) must equal expected grid length (${expected}).`,
    });
  }
}

function validate2DShape(
  mat: number[][],
  expectedRows: number,
  expectedCols: number,
  path: (string | number)[],
  ctx: z.RefinementCtx,
  label: string,
): void {
  if (mat.length !== expectedRows) {
    ctx.addIssue({
      code: z.ZodIssueCode.custom,
      path,
      message: `${label} row count (${mat.length}) must equal ${expectedRows}.`,
    });
    return;
  }
  for (let r = 0; r < mat.length; r++) {
    if (mat[r].length !== expectedCols) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        path: [...path, r],
        message: `${label}[${r}] column count (${mat[r].length}) must equal ${expectedCols}.`,
      });
    }
  }
}

export const PdeDatasetSchema = z
  .discriminatedUnion('dimension', [
    PdeDataset1DSchema,
    PdeDataset1DSpacetimeSchema,
    PdeDataset2DSchema,
  ])
  .superRefine((dataset, ctx) => {
    const modelIds = new Set<string>();
    dataset.models.forEach((model, idx) => {
      if (modelIds.has(model.id)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['models', idx, 'id'],
          message: `Duplicate model id "${model.id}".`,
        });
      }
      modelIds.add(model.id);
    });

    const nx = dataset.grid.x.length;

    if (dataset.dimension === '1d') {
      dataset.samples.forEach((sample, si) => {
        validate1DLength(sample.input, nx, ['samples', si, 'input'], ctx, 'input');
        validate1DLength(
          sample.groundTruth,
          nx,
          ['samples', si, 'groundTruth'],
          ctx,
          'groundTruth',
        );

        const predEntries = Object.entries(sample.predictions);
        if (predEntries.length === 0) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ['samples', si, 'predictions'],
            message: 'Each sample must include at least one model prediction.',
          });
        }
        for (const [modelId, predObj] of predEntries) {
          if (!modelIds.has(modelId)) {
            ctx.addIssue({
              code: z.ZodIssueCode.custom,
              path: ['samples', si, 'predictions', modelId],
              message: `Prediction references unknown model id "${modelId}".`,
            });
          }
          validate1DLength(
            predObj.pred,
            nx,
            ['samples', si, 'predictions', modelId, 'pred'],
            ctx,
            `predictions.${modelId}.pred`,
          );
          validate1DLength(
            predObj.absError,
            nx,
            ['samples', si, 'predictions', modelId, 'absError'],
            ctx,
            `predictions.${modelId}.absError`,
          );
        }

        if (sample.basisDecomposition) {
          for (const [modelId, decomp] of Object.entries(sample.basisDecomposition)) {
            if (!modelIds.has(modelId)) {
              ctx.addIssue({
                code: z.ZodIssueCode.custom,
                path: ['samples', si, 'basisDecomposition', modelId],
                message: `basisDecomposition references unknown model id "${modelId}".`,
              });
            }
            if (decomp.trunkModes) {
              decomp.trunkModes.forEach((mode, mi) => {
                validate1DLength(
                  mode,
                  nx,
                  ['samples', si, 'basisDecomposition', modelId, 'trunkModes', mi],
                  ctx,
                  `trunkModes[${mi}]`,
                );
              });
            }
          }
        }
      });

      if (dataset.sharedBasisModes) {
        for (const [modelId, shared] of Object.entries(dataset.sharedBasisModes)) {
          if (!modelIds.has(modelId)) {
            ctx.addIssue({
              code: z.ZodIssueCode.custom,
              path: ['sharedBasisModes', modelId],
              message: `sharedBasisModes references unknown model id "${modelId}".`,
            });
          }
          shared.modes.forEach((mode, mi) => {
            validate1DLength(
              mode,
              nx,
              ['sharedBasisModes', modelId, 'modes', mi],
              ctx,
              `sharedBasisModes.${modelId}.modes[${mi}]`,
            );
          });
        }
      }
      return;
    }

    if (dataset.dimension === '1d_spacetime') {
      const nt = dataset.grid.t.length;
      dataset.samples.forEach((sample, si) => {
        validate1DLength(sample.input, nx, ['samples', si, 'input'], ctx, 'input');
        validate2DShape(
          sample.groundTruth,
          nt,
          nx,
          ['samples', si, 'groundTruth'],
          ctx,
          'groundTruth',
        );

        const predEntries = Object.entries(sample.predictions);
        if (predEntries.length === 0) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ['samples', si, 'predictions'],
            message: 'Each sample must include at least one model prediction.',
          });
        }
        for (const [modelId, predObj] of predEntries) {
          if (!modelIds.has(modelId)) {
            ctx.addIssue({
              code: z.ZodIssueCode.custom,
              path: ['samples', si, 'predictions', modelId],
              message: `Prediction references unknown model id "${modelId}".`,
            });
          }
          validate2DShape(
            predObj.pred,
            nt,
            nx,
            ['samples', si, 'predictions', modelId, 'pred'],
            ctx,
            `predictions.${modelId}.pred`,
          );
          validate2DShape(
            predObj.absError,
            nt,
            nx,
            ['samples', si, 'predictions', modelId, 'absError'],
            ctx,
            `predictions.${modelId}.absError`,
          );
        }
      });

      if (dataset.sharedBasisModes) {
        for (const [modelId, shared] of Object.entries(dataset.sharedBasisModes)) {
          if (!modelIds.has(modelId)) {
            ctx.addIssue({
              code: z.ZodIssueCode.custom,
              path: ['sharedBasisModes', modelId],
              message: `sharedBasisModes references unknown model id "${modelId}".`,
            });
          }
          shared.modes.forEach((mode, mi) => {
            validate2DShape(
              mode,
              nt,
              nx,
              ['sharedBasisModes', modelId, 'modes', mi],
              ctx,
              `sharedBasisModes.${modelId}.modes[${mi}]`,
            );
          });
        }
      }
      return;
    }

    // dimension === '2d'
    const ny = dataset.grid.y.length;
    dataset.samples.forEach((sample, si) => {
      validate2DShape(sample.input, ny, nx, ['samples', si, 'input'], ctx, 'input');
      validate2DShape(
        sample.groundTruth,
        ny,
        nx,
        ['samples', si, 'groundTruth'],
        ctx,
        'groundTruth',
      );

      const predEntries = Object.entries(sample.predictions);
      if (predEntries.length === 0) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          path: ['samples', si, 'predictions'],
          message: 'Each sample must include at least one model prediction.',
        });
      }
      for (const [modelId, predObj] of predEntries) {
        if (!modelIds.has(modelId)) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ['samples', si, 'predictions', modelId],
            message: `Prediction references unknown model id "${modelId}".`,
          });
        }
        validate2DShape(
          predObj.pred,
          ny,
          nx,
          ['samples', si, 'predictions', modelId, 'pred'],
          ctx,
          `predictions.${modelId}.pred`,
        );
        validate2DShape(
          predObj.absError,
          ny,
          nx,
          ['samples', si, 'predictions', modelId, 'absError'],
          ctx,
          `predictions.${modelId}.absError`,
        );
      }
    });

    if (dataset.sharedBasisModes) {
      for (const [modelId, shared] of Object.entries(dataset.sharedBasisModes)) {
        if (!modelIds.has(modelId)) {
          ctx.addIssue({
            code: z.ZodIssueCode.custom,
            path: ['sharedBasisModes', modelId],
            message: `sharedBasisModes references unknown model id "${modelId}".`,
          });
        }
        shared.modes.forEach((mode, mi) => {
          validate2DShape(
            mode,
            ny,
            nx,
            ['sharedBasisModes', modelId, 'modes', mi],
            ctx,
            `sharedBasisModes.${modelId}.modes[${mi}]`,
          );
        });
      }
    }
  });

export type PdeDataset1D = z.infer<typeof PdeDataset1DSchema>;
export type PdeDataset1DSpacetime = z.infer<typeof PdeDataset1DSpacetimeSchema>;
export type PdeDataset2D = z.infer<typeof PdeDataset2DSchema>;
export type PdeDataset = z.infer<typeof PdeDatasetSchema>;

export const PdeManifestEntrySchema = z.object({
  id: z.string().min(1),
  file: z.string().min(1),
  dimension: PdeDimensionSchema,
  title: z.string().min(1),
  titleZh: z.string().min(1),
  equation: z.string().min(1),
  description: z.string().min(1),
  relatedPaperIds: z.array(z.string().min(1)).default([]),
  modelCount: z.number().int().nonnegative().optional(),
  sampleCount: z.number().int().nonnegative().optional(),
});
export type PdeManifestEntry = z.infer<typeof PdeManifestEntrySchema>;

export const PdeManifestSchema = z.object({
  generatedAt: z.string().optional(),
  problems: z.array(PdeManifestEntrySchema).min(1),
});
export type PdeManifest = z.infer<typeof PdeManifestSchema>;
