import { useCallback, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ChevronDown,
  ChevronUp,
  Compass,
  Layers,
  RotateCcw,
} from 'lucide-react';
import { MathText } from '../math/KaTeXMath';
import {
  DEFAULT_WIZARD_ANSWERS,
  WIZARD_QUESTIONS,
  recommendOperators,
  type WizardAnswers,
} from './decisionWizard';
import type { Paper, Track } from '../../types/corpus';

export interface DecisionWizardPanelProps {
  papers: Paper[];
  trackById: Map<string, Track>;
  isDark: boolean;
}

function getTrackColor(track: Track | undefined, isDark: boolean): string {
  if (!track) {
    return isDark ? '#7CB4E8' : '#2B5B84';
  }
  return isDark ? (track.darkColor ?? track.color) : track.color;
}

export function DecisionWizardPanel({
  papers,
  trackById,
  isDark,
}: DecisionWizardPanelProps) {
  const [expanded, setExpanded] = useState(false);
  const [answers, setAnswers] = useState<WizardAnswers>(DEFAULT_WIZARD_ANSWERS);

  const isCustomized =
    answers.geometry !== DEFAULT_WIZARD_ANSWERS.geometry ||
    answers.dataRegime !== DEFAULT_WIZARD_ANSWERS.dataRegime ||
    answers.extraNeed !== DEFAULT_WIZARD_ANSWERS.extraNeed ||
    answers.inferenceScale !== DEFAULT_WIZARD_ANSWERS.inferenceScale;

  const recommendations = useMemo(
    () => recommendOperators(papers, answers, 3),
    [papers, answers],
  );

  const handleSelect = useCallback(
    <K extends keyof WizardAnswers>(key: K, value: WizardAnswers[K]) => {
      setAnswers((prev) => ({ ...prev, [key]: value }));
    },
    [],
  );

  const handleReset = useCallback(() => {
    setAnswers(DEFAULT_WIZARD_ANSWERS);
  }, []);

  const top1 = recommendations[0]?.paper;
  const top2 = recommendations[1]?.paper;

  return (
    <section
      aria-label="選型決策精靈"
      data-testid="decision-wizard-section"
      className="border-y border-hairline bg-subtle/60 px-4 py-3"
    >
      {/* Collapsible Band Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          aria-expanded={expanded}
          onClick={() => setExpanded((prev) => !prev)}
          className="inline-flex cursor-pointer items-center gap-2 text-left text-sm font-semibold text-ink transition-colors hover:text-accent"
        >
          <Compass className="h-4 w-4 text-accent" aria-hidden="true" />
          <span>選型決策精靈</span>
          <span className="font-normal text-ink-secondary">
            · 我該用哪個神經算子？
          </span>
          {expanded ? (
            <ChevronUp
              className="h-4 w-4 text-ink-muted"
              aria-hidden="true"
            />
          ) : (
            <ChevronDown
              className="h-4 w-4 text-ink-muted"
              aria-hidden="true"
            />
          )}
        </button>

        {!expanded && top1 && top2 && (
          <div className="flex flex-wrap items-center gap-2 text-[13px] text-ink-secondary">
            <span className="tabular-nums">
              4 題互動問答，從 {papers.length} 篇算子自動評分推薦 Top 3
            </span>
            <button
              type="button"
              onClick={() => setExpanded(true)}
              className="cursor-pointer rounded-md border border-hairline bg-surface px-2.5 py-0.5 text-[13px] font-medium text-accent transition-colors hover:border-accent"
            >
              開始選型
            </button>
          </div>
        )}

        {expanded && isCustomized && (
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-hairline bg-surface px-2.5 py-0.5 text-[13px] font-medium text-ink-secondary transition-colors hover:border-border-strong hover:text-ink"
          >
            <RotateCcw className="h-3 w-3" aria-hidden="true" />
            重設條件
          </button>
        )}
      </div>

      {/* Expanded 4-Question Segmented Radio Form + Top 3 Recommendations */}
      {expanded && (
        <div className="mt-3 space-y-4 border-t border-hairline pt-3">
          <div className="grid grid-cols-1 gap-x-8 gap-y-3 lg:grid-cols-2">
            {WIZARD_QUESTIONS.map((question) => {
              const currentValue = answers[question.key];
              return (
                <fieldset key={question.key} className="min-w-0 space-y-1.5">
                  <legend className="text-[13px] font-semibold text-ink">
                    {question.title}
                  </legend>
                  <div
                    role="radiogroup"
                    aria-label={question.title}
                    className="inline-flex flex-wrap items-center gap-1 rounded-lg border border-hairline bg-surface p-0.5"
                  >
                    {question.options.map((opt) => {
                      const checked = currentValue === opt.value;
                      const accessibleLabel = opt.label.replace(/\$/g, '');
                      return (
                        <label
                          key={opt.value}
                          className={`inline-flex cursor-pointer items-center rounded-md px-2.5 py-1 text-[13px] font-medium transition-colors ${
                            checked
                              ? 'bg-accent text-white dark:text-slate-950'
                              : 'text-ink-secondary hover:bg-subtle hover:text-ink'
                          }`}
                        >
                          <input
                            type="radio"
                            name={`wizard-${question.key}`}
                            value={opt.value}
                            aria-label={accessibleLabel}
                            checked={checked}
                            onChange={() =>
                              handleSelect(
                                question.key,
                                opt.value as WizardAnswers[typeof question.key],
                              )
                            }
                            className="sr-only"
                          />
                          <span aria-hidden="true">
                            <MathText text={opt.label} />
                          </span>
                        </label>
                      );
                    })}
                  </div>
                </fieldset>
              );
            })}
          </div>

          {/* Transparent Top 3 Recommendations Strip (Flat Hairline-Divided Columns) */}
          {recommendations.length > 0 && (
            <div
              data-testid="wizard-recommendations"
              className="space-y-2.5 border-t border-hairline pt-3"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold text-ink tabular-nums">
                  Top {recommendations.length} 推薦架構
                </h2>
                {top1 && top2 && (
                  <Link
                    to={`/studio?tab=diff&paper=${top1.id}&compare=${top2.id}`}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3 py-1 text-[13px] font-medium text-white no-underline transition-colors hover:bg-accent-hover dark:text-slate-950"
                  >
                    <Layers className="h-3.5 w-3.5" aria-hidden="true" />
                    並排比較前 2 名（{top1.shortName} vs {top2.shortName}）
                  </Link>
                )}
              </div>

              <ol className="grid grid-cols-1 divide-y divide-hairline md:grid-cols-3 md:divide-x md:divide-y-0">
                {recommendations.map((rec, idx) => {
                  const track = trackById.get(rec.paper.track);
                  const trackColor = getTrackColor(track, isDark);
                  return (
                    <li
                      key={rec.paper.id}
                      data-testid={`wizard-rec-${idx + 1}`}
                      className="flex flex-col justify-between gap-1.5 py-2.5 first:pt-0 md:px-4 md:py-0.5 md:first:pl-0 md:last:pr-0"
                    >
                      <div className="space-y-1">
                        <div className="flex items-baseline justify-between gap-2">
                          <div className="flex min-w-0 items-baseline gap-1.5">
                            <span className="text-[13px] font-semibold text-accent tabular-nums">
                              #{idx + 1}
                            </span>
                            <Link
                              to={`/paper/${rec.paper.id}`}
                              className="truncate font-editorial text-sm font-semibold text-ink no-underline hover:text-accent hover:underline"
                            >
                              {rec.paper.shortName}
                            </Link>
                            <span className="text-[13px] text-ink-muted tabular-nums">
                              ({rec.paper.year})
                            </span>
                          </div>
                          <span
                            className="inline-flex shrink-0 items-center gap-1 text-[13px] font-medium"
                            style={{ color: trackColor }}
                          >
                            <span
                              className="h-1.5 w-1.5 rounded-full"
                              style={{ backgroundColor: trackColor }}
                              aria-hidden="true"
                            />
                            {track?.titleZh ?? rec.paper.track}
                          </span>
                        </div>

                        <ul className="space-y-0.5 text-[13px] leading-snug text-ink-secondary">
                          {rec.matchReasons.map((reason) => (
                            <li key={reason} className="flex items-start gap-1.5">
                              <span
                                className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-ink-muted"
                                aria-hidden="true"
                              />
                              <span>
                                <MathText text={reason} />
                              </span>
                            </li>
                          ))}
                        </ul>
                      </div>

                      <div className="flex items-center justify-between pt-1 text-[13px] text-ink-muted tabular-nums">
                        <span>
                          {rec.paper.matrixAttributes.discretizationInvariant} ·{' '}
                          {rec.paper.matrixAttributes.complexGeometry}
                        </span>
                        <Link
                          to={`/paper/${rec.paper.id}`}
                          className="font-medium text-accent no-underline hover:underline"
                        >
                          詳閱解析 →
                        </Link>
                      </div>
                    </li>
                  );
                })}
              </ol>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
