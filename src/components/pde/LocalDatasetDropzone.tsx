import { useId, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileJson2,
  Upload,
  X,
} from 'lucide-react';
import { PdeDatasetSchema, type PdeDataset } from '../../types/pde';

export interface LocalDatasetDropzoneProps {
  onLoadDataset: (dataset: PdeDataset) => void;
  compact?: boolean;
}

interface ValidationErrorItem {
  path: string;
  message: string;
}

const MAX_DISPLAY_ERRORS = 12;

function readFileAsText(file: File): Promise<string> {
  if (typeof file.text === 'function') {
    return file.text();
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ''));
    reader.onerror = () => reject(new Error('無法讀取檔案內容'));
    reader.readAsText(file);
  });
}

export function LocalDatasetDropzone({
  onLoadDataset,
  compact = false,
}: LocalDatasetDropzoneProps) {
  const inputId = useId();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isParsing, setIsParsing] = useState(false);
  const [errors, setErrors] = useState<ValidationErrorItem[]>([]);
  const [totalErrorCount, setTotalErrorCount] = useState(0);
  const [loadedSummary, setLoadedSummary] = useState<{
    fileName: string;
    title: string;
    dimension: string;
    modelCount: number;
    sampleCount: number;
  } | null>(null);

  const schemaHref = `${import.meta.env.BASE_URL}schemas/pde-dataset.schema.json`;

  const processFile = async (file: File) => {
    setIsParsing(true);
    setErrors([]);
    setTotalErrorCount(0);
    setLoadedSummary(null);

    try {
      const rawText = await readFileAsText(file);
      let parsed: unknown;
      try {
        parsed = JSON.parse(rawText);
      } catch (syntaxErr) {
        const detail =
          syntaxErr instanceof Error ? syntaxErr.message : '無效的 JSON 語法';
        setErrors([
          {
            path: 'JSON 語法解析',
            message: `無法解析檔案 "${file.name}"：${detail}`,
          },
        ]);
        setTotalErrorCount(1);
        return;
      }

      const result = PdeDatasetSchema.safeParse(parsed);
      if (!result.success) {
        const formatted: ValidationErrorItem[] = result.error.issues.map(
          (issue) => ({
            path: issue.path.length > 0 ? issue.path.join('.') : '(root)',
            message: issue.message,
          }),
        );
        setTotalErrorCount(formatted.length);
        setErrors(formatted.slice(0, MAX_DISPLAY_ERRORS));
        return;
      }

      const dataset = result.data;
      setLoadedSummary({
        fileName: file.name,
        title: dataset.titleZh || dataset.title,
        dimension: dataset.dimension,
        modelCount: dataset.models.length,
        sampleCount: dataset.samples.length,
      });
      onLoadDataset(dataset);
    } catch (err) {
      const detail = err instanceof Error ? err.message : '未知讀取錯誤';
      setErrors([{ path: '檔案讀取', message: detail }]);
      setTotalErrorCount(1);
    } finally {
      setIsParsing(false);
    }
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    // Reset input value so re-selecting a fixed version of the same file fires onChange
    event.target.value = '';
    if (file) {
      void processFile(file);
    }
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    if (!isDragging) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
      setIsDragging(false);
    }
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      void processFile(file);
    }
  };

  const clearFeedback = () => {
    setErrors([]);
    setTotalErrorCount(0);
    setLoadedSummary(null);
  };

  return (
    <section
      aria-label="載入本地 PDE JSON 實驗資料集"
      className={`editorial-card rounded-xl ${compact ? 'p-4' : 'p-5'}`}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <FileJson2 className="h-4 w-4 text-accent" aria-hidden="true" />
            <h3 className="font-editorial text-base font-semibold text-ink">
              載入本地 PDE JSON 實測結果
            </h3>
            <span className="rounded-full border border-hairline bg-subtle px-2 py-0.5 font-mono text-[10px] text-ink-secondary">
              Client-Side Zod Schema
            </span>
          </div>
          <p className="mt-1 text-xs leading-relaxed text-ink-secondary">
            拖曳或選取符合標準格式的 <code className="font-mono">.json</code> 檔案，即可於上方探索器掛載為「本地預覽」分頁。純前端瀏覽器驗證與渲染，檔案不會上傳至任何伺服器。
          </p>
        </div>

        <a
          href={schemaHref}
          download="pde-dataset.schema.json"
          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-hairline bg-surface px-3 py-1.5 font-mono text-xs font-medium text-ink no-underline transition-colors hover:border-accent hover:text-accent"
        >
          <Download className="h-3.5 w-3.5" aria-hidden="true" />
          <span>下載 JSON Schema</span>
        </a>
      </div>

      {/* Dropzone interactive target */}
      <div
        data-testid="local-dataset-dropzone"
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`mt-3.5 flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 text-center transition-colors ${
          compact ? 'py-5' : 'py-6'
        } ${
          isDragging
            ? 'border-accent bg-accent/10'
            : 'border-border-strong bg-subtle/45 hover:border-accent/60'
        }`}
      >
        <Upload
          className={`h-5 w-5 ${isDragging ? 'text-accent' : 'text-ink-muted'}`}
          aria-hidden="true"
        />
        <p className="mt-2 text-xs font-medium text-ink">
          {isParsing
            ? '正在驗證 JSON 結構與張量維度…'
            : '拖曳 PDE 實驗 JSON 至此處，或點擊下方按鈕選取檔案'}
        </p>
        <p className="mt-1 font-mono text-[11px] text-ink-muted">
          支援 dimension: &quot;1d&quot; | &quot;1d_spacetime&quot; | &quot;2d&quot; · 自動檢查網格與張量形狀一致
        </p>

        <input
          id={inputId}
          ref={fileInputRef}
          data-testid="local-json-input"
          type="file"
          accept=".json,application/json"
          onChange={handleFileChange}
          className="sr-only"
        />

        <div className="mt-3 flex flex-wrap items-center justify-center gap-2">
          <button
            type="button"
            disabled={isParsing}
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3.5 py-1.5 text-xs font-medium text-white transition-colors hover:bg-accent-hover disabled:opacity-60 dark:text-slate-950"
          >
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            <span>選取 .json 檔案</span>
          </button>
          <span className="font-mono text-[11px] text-ink-muted">
            Schema: pde-dataset.schema.json
          </span>
        </div>
      </div>

      {/* Validation error banner */}
      {errors.length > 0 && (
        <div
          role="alert"
          data-testid="local-dataset-errors"
          className="mt-3.5 rounded-lg border border-rose-500/35 bg-rose-500/10 p-3.5 text-xs"
        >
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-2 font-semibold text-rose-700 dark:text-rose-300">
              <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>
                JSON 驗證失敗（共 {totalErrorCount} 項欄位問題）
              </span>
            </div>
            <button
              type="button"
              onClick={clearFeedback}
              aria-label="關閉錯誤訊息"
              className="rounded p-0.5 text-rose-700/80 transition-colors hover:bg-rose-500/15 hover:text-rose-900 dark:text-rose-300 dark:hover:text-rose-100"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
          <ul className="mt-2 space-y-1 pl-1 font-mono text-[11px] leading-relaxed text-ink">
            {errors.map((err, idx) => (
              <li key={`${err.path}-${idx}`} className="break-words">
                <span className="font-semibold text-rose-700 dark:text-rose-300">
                  {err.path}:
                </span>{' '}
                <span>{err.message}</span>
              </li>
            ))}
          </ul>
          {totalErrorCount > errors.length && (
            <p className="mt-2 font-mono text-[11px] text-ink-secondary">
              …另省略其餘 {totalErrorCount - errors.length} 項驗證錯誤，請對照{' '}
              <code className="font-mono">pde-dataset.schema.json</code> 修正後重試。
            </p>
          )}
        </div>
      )}

      {/* Success confirmation banner */}
      {loadedSummary && (
        <div
          role="status"
          data-testid="local-dataset-success"
          className="mt-3.5 flex items-start justify-between gap-2 rounded-lg border border-emerald-600/35 bg-emerald-500/10 p-3 text-xs"
        >
          <div className="flex items-start gap-2 text-emerald-800 dark:text-emerald-300">
            <CheckCircle2
              className="mt-0.5 h-4 w-4 shrink-0"
              aria-hidden="true"
            />
            <div>
              <p className="font-semibold">
                已掛載本地預覽：{loadedSummary.title}
              </p>
              <p className="mt-0.5 font-mono text-[11px] text-ink-secondary">
                {loadedSummary.fileName} · dim={loadedSummary.dimension} ·{' '}
                {loadedSummary.modelCount} 個模型 · {loadedSummary.sampleCount}{' '}
                組測試樣本
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={clearFeedback}
            aria-label="關閉成功提示"
            className="rounded p-0.5 text-emerald-700/80 transition-colors hover:bg-emerald-500/15 dark:text-emerald-300"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      )}
    </section>
  );
}

export default LocalDatasetDropzone;
