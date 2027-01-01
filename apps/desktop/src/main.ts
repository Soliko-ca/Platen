import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { open as openFileDialog } from "@tauri-apps/plugin-dialog";

// ---- Types matching Rust `platen-core` & `platen-desktop` DTOs ----

interface TextSpan {
  start: number;
  end: number;
}

interface Diagnostic {
  id: string;
  span: TextSpan;
  original: string;
  replacement: string;
  kind: string;
  severity: "error" | "warning" | "suggestion";
  message: string;
  rule_id: string;
  source: "stage1_rules" | "stage1_harper" | "stage2_slm";
  confidence_bps: number;
}

interface BlockedRewrite {
  original: string;
  proposed: string;
  reason: string;
  token_change_ratio: number;
}

interface DiffSegment {
  op: "equal" | "delete" | "insert";
  text: string;
}

interface PipelineMetrics {
  stage1_ms: number;
  stage2_ms: number;
  guardrail_ms: number;
  total_ms: number;
  stage2_invoked: boolean;
  stage2_backend_name: string;
  bytes_sent: number;
  offline_verified: boolean;
}

interface CheckResult {
  original_text: string;
  corrected_text: string;
  diagnostics: Diagnostic[];
  blocked_rewrites: BlockedRewrite[];
  diff: DiffSegment[];
  preserve_tone: boolean;
  metrics: PipelineMetrics;
}

interface BackendInfo {
  name: string;
  model_name: string | null;
  ready: boolean;
  hardware_accelerator: string;
  supports_gbnf: boolean;
}

interface LocalModelFile {
  name: string;
  path: string;
  size_bytes: number;
  preset: string;
}

interface AccessibilityStatus {
  platform: string;
  granted: boolean;
  instructions: string;
}

interface EngineStatusDto {
  stage1_ready: boolean;
  stage2: BackendInfo;
  local_models: LocalModelFile[];
  default_models_dir: string;
  recommended_model: string;
  active_hotkey: string;
  accessibility: AccessibilityStatus;
  bytes_sent: number;
  offline_verified: boolean;
}

interface SentenceRoutingDto {
  sentence: string;
  selective_trigger: boolean;
}

interface PromptPreviewDto {
  model_loaded: boolean;
  model_preset: string;
  decoding_mode: string;
  formatted_prompt: string;
  expected_response_format: string;
  sentences: SentenceRoutingDto[];
}

interface CallLogEntry {
  time: string;
  trigger: string;
  summary: string;
}

// ---- Sample drafts mirroring `examples/` ----

const SAMPLES: Record<string, string> = {
  cold_email: `Hi Clara,

I wanted to follow up on the proposal we discuss yesterday. I recieved you're notes this morning and i dont want to miss teh deadline on our side.

Lets make sure the timeline aligns with you're priorities before we share a update with the the broader team. We could of sent this earlier, so thanks for you're patience!

Best,
James`,
  quick_message: `Hey Sarah — sounds good, im gonna be there at 2 PM! Dont worry about teh slides, we was already done with that section and its ready to go. See you soon!`,
  paper_excerpt: `Our preliminary evaluation demonstrates that local deterministic rules catch over 80% of mechanical typos in under 5 ms. Although the results shows strong precision across confidential drafts, their are still edge cases where a compact quantized language model improves homophone accuracy. In order to preserve institutional privacy, all inference runs strictly offline on the user's device without transmitting any data.`,
};

// ---- Detect Tauri runtime vs standalone browser preview ----

const isTauriRuntime = Boolean(
  typeof window !== "undefined" &&
    ("__TAURI_INTERNALS__" in window || "__TAURI__" in window),
);
const isPopoverMode =
  new URLSearchParams(window.location.search).get("mode") === "popover";

if (isPopoverMode) {
  document.body.classList.add("mode-popover");
  document.title = "Platen Quick Fix";
}

// ---- DOM References ----

const draftInput = document.getElementById("draft-input") as HTMLTextAreaElement;
const editorBackdrop = document.getElementById("editor-backdrop") as HTMLDivElement;
const diffOutput = document.getElementById("diff-output") as HTMLDivElement;
const inlineIssueSummary = document.getElementById("inline-issue-summary") as HTMLSpanElement;
const stageTraceChip = document.getElementById("stage-trace-chip") as HTMLSpanElement;
const wordCountEl = document.getElementById("word-count") as HTMLSpanElement;
const latencyChipEl = document.getElementById("latency-chip") as HTMLSpanElement;
const privacyLineEl = document.getElementById("privacy-line") as HTMLParagraphElement;
const bytesBadgeEl = document.getElementById("bytes-badge") as HTMLSpanElement;
const preserveToneSwitch = document.getElementById("preserve-tone-switch") as HTMLInputElement;
const toneHintEl = document.getElementById("tone-hint") as HTMLSpanElement;
const btnFixAll = document.getElementById("btn-fix-all") as HTMLButtonElement;
const btnUndo = document.getElementById("btn-undo") as HTMLButtonElement;
const btnCopyFixed = document.getElementById("btn-copy-fixed") as HTMLButtonElement;
const btnPasteBack = document.getElementById("btn-paste-back") as HTMLButtonElement;
const btnOpenScratchpad = document.getElementById("btn-open-scratchpad") as HTMLButtonElement;
const btnClosePopover = document.getElementById("btn-close-popover") as HTMLButtonElement;
const guardrailBanner = document.getElementById("guardrail-banner") as HTMLDivElement;
const suggestionsList = document.getElementById("suggestions-list") as HTMLUListElement;
const suggestionCountEl = document.getElementById("suggestion-count") as HTMLSpanElement;
const emptyStateEl = document.getElementById("empty-state") as HTMLParagraphElement;
const slmStatusText = document.getElementById("slm-status-text") as HTMLParagraphElement;
const slmAccelPill = document.getElementById("slm-accel-pill") as HTMLSpanElement;
const btnLoadModel = document.getElementById("btn-load-model") as HTMLButtonElement;
const btnDeepCheck = document.getElementById("btn-deep-check") as HTMLButtonElement;
const btnUnloadModel = document.getElementById("btn-unload-model") as HTMLButtonElement;
const discoveredModelsEl = document.getElementById("discovered-models") as HTMLDivElement;
const footerEngineEl = document.getElementById("footer-engine") as HTMLSpanElement;
const footerHotkeyEl = document.getElementById("footer-hotkey") as HTMLSpanElement;
const announcer = document.getElementById("status-announcer") as HTMLDivElement;

// Accessibility banner
const axBanner = document.getElementById("accessibility-banner") as HTMLDivElement;
const axText = document.getElementById("accessibility-text") as HTMLParagraphElement;
const btnGrantAx = document.getElementById("btn-grant-accessibility") as HTMLButtonElement;
const btnDismissAx = document.getElementById("btn-dismiss-accessibility") as HTMLButtonElement;

// View switcher (Inline Review default + ⌘D Minimal Diff)
const tabReview = document.getElementById("tab-review") as HTMLButtonElement;
const tabDiff = document.getElementById("tab-diff") as HTMLButtonElement;
const panelReview = document.getElementById("panel-review") as HTMLDivElement;
const panelDiff = document.getElementById("panel-diff") as HTMLDivElement;

// Pipeline & Prompt Inspector
const btnToggleInspector = document.getElementById("btn-toggle-inspector") as HTMLButtonElement;
const btnCloseInspector = document.getElementById("btn-close-inspector") as HTMLButtonElement;
const pipelineInspector = document.getElementById("pipeline-inspector") as HTMLElement;
const pipelineCallLogEl = document.getElementById("pipeline-call-log") as HTMLUListElement;
const inspectorModePill = document.getElementById("inspector-mode-pill") as HTMLSpanElement;
const inspectorExpected = document.getElementById("inspector-expected") as HTMLParagraphElement;
const inspectorPromptPre = document.getElementById("inspector-prompt-pre") as HTMLPreElement;

// Floating Interactive Fix Hovercard
const fixHovercard = document.getElementById("fix-hovercard") as HTMLDivElement;
const fpKind = document.getElementById("fp-kind") as HTMLSpanElement;
const fpStage = document.getElementById("fp-stage") as HTMLSpanElement;
const fpOrig = document.getElementById("fp-orig") as HTMLElement;
const fpRep = document.getElementById("fp-rep") as HTMLElement;
const fpMsg = document.getElementById("fp-msg") as HTMLParagraphElement;
const fpAccept = document.getElementById("fp-accept") as HTMLButtonElement;
const fpDismiss = document.getElementById("fp-dismiss") as HTMLButtonElement;
const fpIgnoreWord = document.getElementById("fp-ignore-word") as HTMLButtonElement;

// Settings popover
const hotkeyInput = document.getElementById("hotkey-input") as HTMLInputElement;
const btnSaveHotkey = document.getElementById("btn-save-hotkey") as HTMLButtonElement;
const hotkeyFeedback = document.getElementById("hotkey-feedback") as HTMLParagraphElement;
const dictInput = document.getElementById("dict-input") as HTMLInputElement;
const btnAddDict = document.getElementById("btn-add-dict") as HTMLButtonElement;
const dictChips = document.getElementById("dict-chips") as HTMLDivElement;
const settingsAxStatus = document.getElementById("settings-ax-status") as HTMLParagraphElement;
const btnSettingsAx = document.getElementById("btn-settings-ax") as HTMLButtonElement;
const settingsModelsDir = document.getElementById("settings-models-dir") as HTMLElement;

// ---- Feature-detect native HTML `switch` attribute ----
if (!("switch" in HTMLInputElement.prototype)) {
  preserveToneSwitch.classList.add("switch-fallback");
  preserveToneSwitch.setAttribute("role", "switch");
}

// ---- App State ----

const state = {
  view: "review" as "review" | "diff",
  text: isPopoverMode ? "" : SAMPLES.cold_email,
  preserveTone: true,
  personalDictionary: [] as string[],
  dismissedIds: new Set<string>(),
  undoStack: [] as string[],
  lastResult: null as CheckResult | null,
  activeHoverDiag: null as Diagnostic | null,
  hovercardPinnedByCursor: false,
  pointerOverCard: false,
  engineStatus: null as EngineStatusDto | null,
  axBannerDismissed: false,
  inspectorOpen: false,
  checkSeq: 0,
  callLog: [] as CallLogEntry[],
};

// Two-tier debouncing timers:
//  - Stage 1 (Harper + deterministic rules, <1 ms): 60 ms after keystroke
//  - Stage 2 (Local Metal SLM, ~220 ms): 650 ms typing pause (or 300 ms at sentence boundary)
let stage1Timer: number | undefined;
let stage2Timer: number | undefined;
let hoverShowTimer: number | undefined;
let hoverHideTimer: number | undefined;
const utf8Encoder = new TextEncoder();

function announce(message: string): void {
  announcer.textContent = "";
  window.setTimeout(() => {
    announcer.textContent = message;
  }, 20);
}

function nowStamp(): string {
  const d = new Date();
  return d.toTimeString().slice(0, 8);
}

function recordCallLog(trigger: string, summary: string): void {
  state.callLog.unshift({ time: nowStamp(), trigger, summary });
  if (state.callLog.length > 8) {
    state.callLog.pop();
  }
  renderCallLog();
}

function renderCallLog(): void {
  pipelineCallLogEl.replaceChildren();
  if (state.callLog.length === 0) {
    const li = document.createElement("li");
    li.textContent = "No pipeline checks recorded yet.";
    pipelineCallLogEl.appendChild(li);
    return;
  }
  for (const entry of state.callLog) {
    const li = document.createElement("li");
    li.textContent = `[${entry.time}] ${entry.trigger} → ${entry.summary}`;
    pipelineCallLogEl.appendChild(li);
  }
}

// Convert UTF-8 byte offsets from Rust `platen-core` into JS UTF-16 indices accurately.
function byteOffsetToUtf16Index(text: string): number[] {
  const map: number[] = [];
  let bytePos = 0;
  for (let i = 0; i < text.length; ) {
    const codePoint = text.codePointAt(i)!;
    const ch = String.fromCodePoint(codePoint);
    const bytesLen = utf8Encoder.encode(ch).length;
    for (let b = 0; b < bytesLen; b++) {
      map[bytePos + b] = i;
    }
    bytePos += bytesLen;
    i += ch.length;
  }
  map[bytePos] = text.length;
  return map;
}

function stageLabel(source: Diagnostic["source"]): string {
  if (source === "stage2_slm") return "Stage 2 SLM";
  if (source === "stage1_harper") return "Harper";
  return "Stage 1";
}

// ---- Two-Tier Backend Pipeline Invocation ----

async function runCheck(opts: {
  enableStage2: boolean;
  forceStage2: boolean;
  triggerLabel: string;
}): Promise<void> {
  const seq = ++state.checkSeq;
  const text = state.text;

  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  wordCountEl.textContent = `${words} ${words === 1 ? "word" : "words"}`;

  const slmLoaded = Boolean(state.engineStatus?.stage2.ready);
  if (opts.enableStage2 && slmLoaded) {
    stageTraceChip.dataset.busy = "true";
    stageTraceChip.textContent = opts.forceStage2
      ? "Stage 2: Deep Check (Metal)…"
      : "Stage 2: Checking on Metal…";
  }

  let result: CheckResult;
  if (isTauriRuntime) {
    result = await invoke<CheckResult>("check_text", {
      text,
      preserveTone: state.preserveTone,
      enableStage2: opts.enableStage2,
      forceStage2: opts.forceStage2,
      personalDictionary: state.personalDictionary,
    });
  } else {
    result = browserPreviewCheck(text, state.preserveTone);
  }

  if (seq !== state.checkSeq) {
    return;
  }

  state.lastResult = result;
  stageTraceChip.dataset.busy = "false";

  const m = result.metrics;
  const s1Str = `S1 ${m.stage1_ms.toFixed(1)}ms`;
  let traceSummary: string;
  if (!slmLoaded) {
    stageTraceChip.textContent = `${s1Str} • S2 Unloaded`;
    traceSummary = `${s1Str} | S2 unloaded | ${result.diagnostics.length} fix(es)`;
  } else if (m.stage2_invoked) {
    const modeTag = opts.forceStage2 ? "Full" : "Selective";
    stageTraceChip.textContent = `${s1Str} • S2 ${m.stage2_ms.toFixed(0)}ms (${modeTag})`;
    traceSummary = `${s1Str} + S2 ${m.stage2_ms.toFixed(0)}ms (${modeTag}) | ${result.diagnostics.length} fix(es)`;
  } else if (!opts.enableStage2) {
    stageTraceChip.textContent = `${s1Str} • S2 queued…`;
    traceSummary = `${s1Str} (fast keystroke pass) | ${result.diagnostics.length} fix(es)`;
  } else {
    stageTraceChip.textContent = `${s1Str} • S2 skipped (clean)`;
    traceSummary = `${s1Str} | S2 skipped (no selective cues) | ${result.diagnostics.length} fix(es)`;
  }

  recordCallLog(opts.triggerLabel, traceSummary);
  renderResult(result);

  if (state.inspectorOpen) {
    void refreshPromptInspector();
  }
}

/**
 * Two-tier keystroke scheduling:
 *  - Stage 1 (Harper + Platen rules, <1 ms): runs 60 ms after typing stops.
 *  - Stage 2 (Local Metal SLM, ~200-400 ms): runs only after a 650 ms pause
 *    (or 300 ms if the user just finished a sentence with `.`, `!`, `?`, or `\n`).
 */
function scheduleCheckOnInput(): void {
  window.clearTimeout(stage1Timer);
  window.clearTimeout(stage2Timer);

  const slmLoaded = Boolean(state.engineStatus?.stage2.ready);

  stage1Timer = window.setTimeout(() => {
    void runCheck({
      enableStage2: false,
      forceStage2: false,
      triggerLabel: "keystroke (60ms)",
    });
  }, 60);

  if (slmLoaded) {
    const trimmed = state.text.trimEnd();
    const sentenceBoundary = /[.!?\n]$/.test(trimmed);
    const delayMs = sentenceBoundary ? 300 : 650;
    stage2Timer = window.setTimeout(() => {
      void runCheck({
        enableStage2: true,
        forceStage2: false,
        triggerLabel: sentenceBoundary ? "sentence end (300ms)" : "typing pause (650ms)",
      });
    }, delayMs);
  }
}

function activeDiagnostics(result: CheckResult): Diagnostic[] {
  return result.diagnostics.filter((d) => !state.dismissedIds.has(d.id));
}

function computeCorrectedFromActive(text: string, diags: Diagnostic[]): string {
  if (diags.length === 0) return text;
  const byteMap = byteOffsetToUtf16Index(text);
  const sorted = [...diags].sort((a, b) => a.span.start - b.span.start);
  let out = "";
  let cursor = 0;
  for (const d of sorted) {
    const start = byteMap[d.span.start] ?? text.length;
    const end = byteMap[d.span.end] ?? text.length;
    if (start < cursor) continue;
    out += text.slice(cursor, start) + d.replacement;
    cursor = end;
  }
  out += text.slice(cursor);
  return out;
}

// ---- Rendering (100% safe DOM creation; zero innerHTML on user text) ----

function renderResult(result: CheckResult): void {
  const visible = activeDiagnostics(result);
  const count = visible.length;

  latencyChipEl.textContent = `${result.metrics.total_ms.toFixed(1)} ms`;
  bytesBadgeEl.textContent = `${result.metrics.bytes_sent} bytes sent`;
  privacyLineEl.textContent = `100% Local • Offline • ${result.metrics.bytes_sent} bytes sent`;

  suggestionCountEl.textContent = String(count);
  inlineIssueSummary.textContent =
    count === 0 ? "Clean" : `${count} ${count === 1 ? "issue" : "issues"}`;

  btnFixAll.disabled = count === 0;
  btnFixAll.textContent = count > 0 ? `Fix all (${count})` : "All clean";
  btnUndo.disabled = state.undoStack.length === 0;

  if (result.blocked_rewrites.length > 0) {
    const n = result.blocked_rewrites.length;
    guardrailBanner.hidden = false;
    guardrailBanner.textContent = `Voice lock blocked ${n} heavy ${n === 1 ? "rewrite" : "rewrites"} to preserve your tone.`;
  } else {
    guardrailBanner.hidden = true;
  }

  renderEditorBackdrop(result.original_text, visible);
  renderDiffWithReasons(result.original_text, visible);
  renderSuggestionsList(visible);

  // Refresh active hovercard if its diagnostic disappeared
  if (state.activeHoverDiag && !visible.some((d) => d.id === state.activeHoverDiag?.id)) {
    hideHovercard();
  }
}

/**
 * Renders transparent text with colored wavy-underlined `<mark>` spans inside `#editor-backdrop`,
 * aligned 1:1 beneath `#draft-input`. Trailing newline ensures identical scroll height.
 */
function renderEditorBackdrop(text: string, diags: Diagnostic[]): void {
  editorBackdrop.replaceChildren();
  const byteMap = byteOffsetToUtf16Index(text);
  const sorted = [...diags].sort((a, b) => a.span.start - b.span.start);
  let cursor = 0;

  for (const diag of sorted) {
    const start = byteMap[diag.span.start] ?? text.length;
    const end = byteMap[diag.span.end] ?? text.length;
    if (start < cursor) continue;

    if (start > cursor) {
      editorBackdrop.appendChild(document.createTextNode(text.slice(cursor, start)));
    }

    const mark = document.createElement("mark");
    mark.className = "hl-diag";
    mark.dataset.diagId = diag.id;
    mark.dataset.severity = diag.severity;
    mark.textContent = text.slice(start, end);
    if (state.activeHoverDiag?.id === diag.id) {
      mark.classList.add("hl-diag-active");
    }
    editorBackdrop.appendChild(mark);
    cursor = end;
  }

  if (cursor < text.length) {
    editorBackdrop.appendChild(document.createTextNode(text.slice(cursor)));
  }
  if (text.endsWith("\n")) {
    editorBackdrop.appendChild(document.createTextNode(" "));
  }
  syncBackdropScroll();
}

function syncBackdropScroll(): void {
  editorBackdrop.scrollTop = draftInput.scrollTop;
  editorBackdrop.scrollLeft = draftInput.scrollLeft;
}

/**
 * Renders Minimal Diff directly from active diagnostics so every deleted/inserted pair
 * is interactive (hover or click shows the exact reason, stage, and Accept/Dismiss actions).
 */
function renderDiffWithReasons(text: string, diags: Diagnostic[]): void {
  diffOutput.replaceChildren();
  if (!text) {
    const p = document.createElement("span");
    p.style.color = "var(--ink-muted)";
    p.textContent = "Type or paste a draft to inspect minimal token-level changes.";
    diffOutput.appendChild(p);
    return;
  }

  const byteMap = byteOffsetToUtf16Index(text);
  const sorted = [...diags].sort((a, b) => a.span.start - b.span.start);
  let cursor = 0;

  for (const diag of sorted) {
    const start = byteMap[diag.span.start] ?? text.length;
    const end = byteMap[diag.span.end] ?? text.length;
    if (start < cursor) continue;

    if (start > cursor) {
      diffOutput.appendChild(document.createTextNode(text.slice(cursor, start)));
    }

    const group = document.createElement("span");
    group.className = "diff-change-group";
    group.tabIndex = 0;
    group.setAttribute(
      "aria-label",
      `Change "${diag.original}" to "${diag.replacement}": ${diag.message}`,
    );

    if (diag.original) {
      const del = document.createElement("del");
      del.className = "diff-del";
      del.textContent = diag.original;
      group.appendChild(del);
    }
    if (diag.replacement) {
      const ins = document.createElement("ins");
      ins.className = "diff-ins";
      ins.textContent = diag.replacement;
      group.appendChild(ins);
    }

    const openForGroup = () => {
      const rect = group.getBoundingClientRect();
      showHovercardAtRect(diag, rect, false);
    };
    group.addEventListener("mouseenter", () => {
      window.clearTimeout(hoverHideTimer);
      openForGroup();
    });
    group.addEventListener("mouseleave", scheduleHideHovercard);
    group.addEventListener("click", openForGroup);
    group.addEventListener("focus", openForGroup);

    diffOutput.appendChild(group);
    cursor = end;
  }

  if (cursor < text.length) {
    diffOutput.appendChild(document.createTextNode(text.slice(cursor)));
  }
}

function renderSuggestionsList(diags: Diagnostic[]): void {
  suggestionsList.replaceChildren();
  emptyStateEl.hidden = diags.length > 0;

  for (const diag of diags) {
    const li = document.createElement("li");
    li.className = "suggestion-card";

    const top = document.createElement("div");
    top.className = "suggestion-top";

    const kindPill = document.createElement("span");
    kindPill.className = "kind-pill";
    kindPill.textContent = diag.kind.replace("_", " ");

    const stagePill = document.createElement("span");
    stagePill.className = "stage-pill";
    stagePill.textContent = stageLabel(diag.source);

    top.append(kindPill, stagePill);

    const change = document.createElement("div");
    change.className = "suggestion-change";
    const del = document.createElement("del");
    del.textContent = diag.original;
    const arrow = document.createElement("span");
    arrow.setAttribute("aria-hidden", "true");
    arrow.textContent = "→";
    const ins = document.createElement("ins");
    ins.textContent = diag.replacement;
    change.append(del, arrow, ins);

    const msg = document.createElement("p");
    msg.className = "suggestion-msg";
    msg.textContent = diag.message;

    const actions = document.createElement("div");
    actions.className = "suggestion-actions";

    const acceptBtn = document.createElement("button");
    acceptBtn.type = "button";
    acceptBtn.className = "btn btn-primary btn-sm";
    acceptBtn.textContent = "Fix";
    acceptBtn.setAttribute("aria-label", `Fix "${diag.original}" to "${diag.replacement}"`);
    acceptBtn.addEventListener("click", () => applyOne(diag));

    const dismissBtn = document.createElement("button");
    dismissBtn.type = "button";
    dismissBtn.className = "btn btn-ghost btn-sm";
    dismissBtn.textContent = "Dismiss";
    dismissBtn.setAttribute("aria-label", `Dismiss suggestion for "${diag.original}"`);
    dismissBtn.addEventListener("click", () => dismissOne(diag));

    actions.append(acceptBtn, dismissBtn);
    li.append(top, change, msg, actions);

    // Highlight matching span in inline editor when hovering suggestion card
    li.addEventListener("mouseenter", () => setActiveMarkHighlight(diag.id));
    li.addEventListener("mouseleave", () => setActiveMarkHighlight(state.activeHoverDiag?.id ?? null));

    suggestionsList.appendChild(li);
  }
}

// ---- Floating Interactive Hovercard (Hover + Cursor/Selection Anchoring) ----

function setActiveMarkHighlight(diagId: string | null): void {
  editorBackdrop.querySelectorAll<HTMLElement>(".hl-diag").forEach((el) => {
    el.classList.toggle("hl-diag-active", el.dataset.diagId === diagId);
  });
}

function showHovercardAtRect(
  diag: Diagnostic,
  anchorRect: DOMRect,
  pinnedByCursor: boolean,
): void {
  window.clearTimeout(hoverHideTimer);
  state.activeHoverDiag = diag;
  state.hovercardPinnedByCursor = pinnedByCursor;

  fpKind.textContent = diag.kind.replace("_", " ");
  fpStage.textContent = stageLabel(diag.source);
  fpOrig.textContent = diag.original;
  fpRep.textContent = diag.replacement;
  fpMsg.textContent = diag.message;
  fpIgnoreWord.hidden = diag.original.includes(" ");

  setActiveMarkHighlight(diag.id);

  fixHovercard.hidden = false;
  // Measure after unhiding and clamp inside viewport (flip above anchor if overflowing bottom)
  const cardRect = fixHovercard.getBoundingClientRect();
  const pad = 10;
  let top = anchorRect.bottom + 8;
  if (top + cardRect.height > window.innerHeight - pad) {
    top = Math.max(pad, anchorRect.top - cardRect.height - 8);
  }
  let left = anchorRect.left;
  if (left + cardRect.width > window.innerWidth - pad) {
    left = Math.max(pad, window.innerWidth - cardRect.width - pad);
  }
  left = Math.max(pad, left);

  fixHovercard.style.top = `${Math.round(top)}px`;
  fixHovercard.style.left = `${Math.round(left)}px`;
}

function hideHovercard(): void {
  window.clearTimeout(hoverShowTimer);
  window.clearTimeout(hoverHideTimer);
  state.activeHoverDiag = null;
  state.hovercardPinnedByCursor = false;
  fixHovercard.hidden = true;
  setActiveMarkHighlight(null);
}

function scheduleHideHovercard(): void {
  window.clearTimeout(hoverShowTimer);
  window.clearTimeout(hoverHideTimer);
  hoverHideTimer = window.setTimeout(() => {
    if (!state.pointerOverCard && !state.hovercardPinnedByCursor) {
      hideHovercard();
    }
  }, 190);
}

/** Find which underlined `<mark>` rect in `#editor-backdrop` contains pointer `(x, y)`. */
function hitTestBackdropDiag(clientX: number, clientY: number): { diag: Diagnostic; rect: DOMRect } | null {
  if (!state.lastResult) return null;
  const visible = activeDiagnostics(state.lastResult);
  if (visible.length === 0) return null;

  const byId = new Map(visible.map((d) => [d.id, d]));
  const marks = editorBackdrop.querySelectorAll<HTMLElement>(".hl-diag");
  for (const mark of marks) {
    const id = mark.dataset.diagId;
    if (!id) continue;
    const diag = byId.get(id);
    if (!diag) continue;
    const rects = mark.getClientRects();
    for (let i = 0; i < rects.length; i++) {
      const r = rects[i];
      if (
        clientX >= r.left - 2 &&
        clientX <= r.right + 2 &&
        clientY >= r.top - 2 &&
        clientY <= r.bottom + 4
      ) {
        return { diag, rect: r };
      }
    }
  }
  return null;
}

/** Check if the textarea cursor or text highlight overlaps any diagnostic span. */
function inspectCursorOrSelection(): void {
  if (state.view !== "review" || !state.lastResult) return;
  const visible = activeDiagnostics(state.lastResult);
  if (visible.length === 0) {
    if (state.hovercardPinnedByCursor) hideHovercard();
    return;
  }

  const selStart = draftInput.selectionStart;
  const selEnd = draftInput.selectionEnd;
  const byteMap = byteOffsetToUtf16Index(state.text);

  const match = visible.find((d) => {
    const start = byteMap[d.span.start] ?? -1;
    const end = byteMap[d.span.end] ?? -1;
    if (start < 0 || end < start) return false;
    if (selStart === selEnd) {
      return selStart >= start && selStart <= end;
    }
    return selStart < end && selEnd > start;
  });

  if (!match) {
    if (state.hovercardPinnedByCursor && !state.pointerOverCard) {
      hideHovercard();
    }
    return;
  }

  const mark = editorBackdrop.querySelector<HTMLElement>(
    `.hl-diag[data-diag-id="${CSS.escape(match.id)}"]`,
  );
  if (mark) {
    const rect = mark.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      showHovercardAtRect(match, rect, true);
    }
  }
}

// ---- Actions: Apply One, Dismiss, Ignore Word, Fix All, Undo ----

function pushUndo(previous: string): void {
  state.undoStack.push(previous);
  if (state.undoStack.length > 40) {
    state.undoStack.shift();
  }
  btnUndo.disabled = false;
}

function setDraftText(newText: string, clearDismissed = false, triggerLabel = "edit"): void {
  state.text = newText;
  draftInput.value = newText;
  if (clearDismissed) {
    state.dismissedIds.clear();
  }
  const slmLoaded = Boolean(state.engineStatus?.stage2.ready);
  void runCheck({
    enableStage2: slmLoaded,
    forceStage2: false,
    triggerLabel,
  });
}

function applyOne(diag: Diagnostic): void {
  pushUndo(state.text);
  const byteMap = byteOffsetToUtf16Index(state.text);
  const start = byteMap[diag.span.start] ?? 0;
  const end = byteMap[diag.span.end] ?? 0;
  const updated = state.text.slice(0, start) + diag.replacement + state.text.slice(end);
  hideHovercard();
  setDraftText(updated, true, "accept fix");
  announce(`Replaced "${diag.original}" with "${diag.replacement}".`);
}

function dismissOne(diag: Diagnostic): void {
  state.dismissedIds.add(diag.id);
  hideHovercard();
  if (state.lastResult) {
    renderResult(state.lastResult);
  }
  announce(`Dismissed suggestion for "${diag.original}".`);
}

function ignoreWord(word: string): void {
  const clean = word.trim();
  if (!clean) return;
  if (!state.personalDictionary.some((w) => w.toLowerCase() === clean.toLowerCase())) {
    state.personalDictionary.push(clean);
    renderDictionaryChips();
  }
  hideHovercard();
  void runCheck({
    enableStage2: Boolean(state.engineStatus?.stage2.ready),
    forceStage2: false,
    triggerLabel: "ignore word",
  });
  announce(`Added "${clean}" to local personal dictionary.`);
}

function applyFixAll(): void {
  if (!state.lastResult) return;
  const visible = activeDiagnostics(state.lastResult);
  if (visible.length === 0) return;

  pushUndo(state.text);
  const fixed = computeCorrectedFromActive(state.text, visible);
  hideHovercard();
  setDraftText(fixed, true, "fix all");
  announce(`Applied ${visible.length} local fixes.`);
}

function undoLast(): void {
  const prev = state.undoStack.pop();
  if (prev === undefined) return;
  hideHovercard();
  setDraftText(prev, true, "undo");
  announce("Undid last edit.");
}

// ---- Pipeline & Prompt Inspector ----

async function refreshPromptInspector(): Promise<void> {
  if (!isTauriRuntime) {
    inspectorModePill.textContent = "Browser Preview";
    inspectorExpected.textContent = "Run via Platen Desktop to inspect live Stage 2 prompts.";
    inspectorPromptPre.textContent = "(Tauri runtime required)";
    return;
  }
  try {
    const preview = await invoke<PromptPreviewDto>("get_prompt_preview", {
      text: state.text,
      preserveTone: state.preserveTone,
    });
    inspectorModePill.textContent = `${preview.model_preset} • ${preview.decoding_mode}`;
    const routed = preview.sentences
      .map((s, i) => `S${i + 1} [${s.selective_trigger ? "triggers Stage 2" : "Stage 1 fast-path"}]: ${s.sentence.slice(0, 72)}`)
      .join("\n");
    inspectorExpected.textContent = preview.expected_response_format;
    inspectorPromptPre.textContent =
      `=== Sentence Selective-Routing ===\n${routed || "(empty draft)"}\n\n` +
      `=== Exact Stage 2 Prompt (first sentence) ===\n${preview.formatted_prompt}`;
  } catch (err) {
    inspectorPromptPre.textContent = `Could not load prompt preview: ${String(err)}`;
  }
}

function toggleInspector(force?: boolean): void {
  state.inspectorOpen = force ?? !state.inspectorOpen;
  pipelineInspector.hidden = !state.inspectorOpen;
  btnToggleInspector.setAttribute("aria-expanded", String(state.inspectorOpen));
  if (state.inspectorOpen) {
    renderCallLog();
    void refreshPromptInspector();
  }
}

// ---- Engine Status, Local GGUF Loader & macOS Accessibility ----

async function refreshEngineStatus(): Promise<void> {
  if (!isTauriRuntime) {
    slmStatusText.textContent = "Browser preview mode — run via Tauri desktop for native Metal SLM";
    settingsModelsDir.textContent = "~/Library/Application Support/Platen/models";
    settingsAxStatus.textContent = "Available when running the native macOS Platen app.";
    return;
  }

  const status = await invoke<EngineStatusDto>("get_engine_status");
  state.engineStatus = status;

  slmAccelPill.textContent = status.stage2.hardware_accelerator.includes("Metal")
    ? "Metal"
    : "Local";
  if (status.stage2.ready && status.stage2.model_name) {
    slmStatusText.textContent = `Loaded: ${status.stage2.model_name} (Minimal-Edit + KV Cache)`;
    btnDeepCheck.disabled = false;
    btnUnloadModel.hidden = false;
    footerEngineEl.textContent = `Stage 1 (Harper <1 ms) + Stage 2: ${status.stage2.model_name}`;
  } else {
    slmStatusText.textContent = `Stage 1 Harper active • Load ${status.recommended_model} for Stage 2`;
    btnDeepCheck.disabled = true;
    btnUnloadModel.hidden = true;
    footerEngineEl.textContent = "Stage 1: Harper + Rust Rules (<1 ms) • Stage 2: Unloaded";
  }

  footerHotkeyEl.textContent = `Minimal Diff: ⌘D • Inspect: ⌘I • Popover: ${formatShortcutLabel(status.active_hotkey)}`;
  hotkeyInput.value = status.active_hotkey;
  settingsModelsDir.textContent = status.default_models_dir;

  settingsAxStatus.textContent = status.accessibility.instructions;
  if (
    status.accessibility.platform === "macos" &&
    !status.accessibility.granted &&
    !state.axBannerDismissed
  ) {
    axText.textContent = status.accessibility.instructions;
    axBanner.hidden = false;
  } else {
    axBanner.hidden = true;
  }

  discoveredModelsEl.replaceChildren();
  for (const m of status.local_models) {
    const row = document.createElement("div");
    row.className = "model-row";
    const nameSpan = document.createElement("span");
    const mb = (m.size_bytes / (1024 * 1024)).toFixed(0);
    nameSpan.textContent = `${m.name} (${mb} MB)`;
    const loadBtn = document.createElement("button");
    loadBtn.type = "button";
    loadBtn.className = "btn btn-ghost btn-sm";
    loadBtn.textContent = "Load";
    loadBtn.setAttribute("aria-label", `Load local model ${m.name}`);
    loadBtn.addEventListener("click", () => {
      void loadModelPath(m.path);
    });
    row.append(nameSpan, loadBtn);
    discoveredModelsEl.appendChild(row);
  }
}

async function loadModelPath(path: string): Promise<void> {
  if (!isTauriRuntime) return;
  slmStatusText.textContent = "Loading local GGUF into Metal GPU memory…";
  try {
    const info = await invoke<BackendInfo>("load_gguf_model", { path });
    announce(`Loaded local model ${info.model_name ?? path}.`);
    await refreshEngineStatus();
    // Run Selective Hybrid immediately after model load so user sees Stage 2 improvements right away
    void runCheck({
      enableStage2: true,
      forceStage2: false,
      triggerLabel: "model loaded",
    });
  } catch (err) {
    slmStatusText.textContent = `Could not load model: ${String(err)}`;
  }
}

function formatShortcutLabel(shortcut: string): string {
  return shortcut
    .replace("CmdOrCtrl", "⌘")
    .replace("Shift", "⇧")
    .replace(/\+/g, "");
}

// ---- Theme Selector ----

function initThemeButtons(): void {
  const buttons = document.querySelectorAll<HTMLButtonElement>(".theme-tri-toggle [data-theme]");
  const stored = (() => {
    try {
      return localStorage.getItem("platen-color-scheme");
    } catch {
      return null;
    }
  })();
  const current = stored === "light" || stored === "dark" ? stored : "system";

  const applyTheme = (mode: string) => {
    const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
    if (meta) {
      meta.content = mode === "system" ? "light dark" : mode;
    }
    try {
      if (mode === "system") {
        localStorage.removeItem("platen-color-scheme");
      } else {
        localStorage.setItem("platen-color-scheme", mode);
      }
    } catch {
      // ignore storage errors
    }
    buttons.forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.theme === mode));
    });
  };

  applyTheme(current);
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.theme ?? "system"));
  });
}

function renderDictionaryChips(): void {
  dictChips.replaceChildren();
  for (const word of state.personalDictionary) {
    const chip = document.createElement("span");
    chip.className = "dict-chip";
    chip.textContent = word;
    const rm = document.createElement("button");
    rm.type = "button";
    rm.textContent = "×";
    rm.setAttribute("aria-label", `Remove ${word} from personal dictionary`);
    rm.addEventListener("click", () => {
      state.personalDictionary = state.personalDictionary.filter((w) => w !== word);
      renderDictionaryChips();
      void runCheck({
        enableStage2: Boolean(state.engineStatus?.stage2.ready),
        forceStage2: false,
        triggerLabel: "dictionary update",
      });
    });
    chip.appendChild(rm);
    dictChips.appendChild(chip);
  }
}

// ---- View Switching (Inline Review default <-> Minimal Diff via ⌘D) ----

function setActiveView(view: "review" | "diff"): void {
  state.view = view;
  hideHovercard();
  tabReview.setAttribute("aria-pressed", String(view === "review"));
  tabDiff.setAttribute("aria-pressed", String(view === "diff"));

  panelReview.hidden = view !== "review";
  panelDiff.hidden = view !== "diff";

  if (view === "review") {
    syncBackdropScroll();
    draftInput.focus();
  }
}

// ---- Event Wiring ----

draftInput.addEventListener("input", () => {
  state.text = draftInput.value;
  state.dismissedIds.clear();
  hideHovercard();
  // Immediately keep backdrop text aligned during typing before Stage 1 returns
  renderEditorBackdrop(state.text, state.lastResult ? activeDiagnostics(state.lastResult) : []);
  scheduleCheckOnInput();
});

draftInput.addEventListener("scroll", () => {
  syncBackdropScroll();
  if (!fixHovercard.hidden && !state.pointerOverCard) {
    hideHovercard();
  }
});

// Hover over underlined spans in the editable Inline Review editor
draftInput.addEventListener("mousemove", (ev) => {
  const hit = hitTestBackdropDiag(ev.clientX, ev.clientY);
  if (!hit) {
    if (!state.hovercardPinnedByCursor && !fixHovercard.hidden) {
      scheduleHideHovercard();
    }
    return;
  }
  window.clearTimeout(hoverHideTimer);
  if (state.activeHoverDiag?.id === hit.diag.id && !fixHovercard.hidden) {
    return;
  }
  window.clearTimeout(hoverShowTimer);
  const delay = fixHovercard.hidden ? 90 : 0;
  hoverShowTimer = window.setTimeout(() => {
    showHovercardAtRect(hit.diag, hit.rect, false);
  }, delay);
});

draftInput.addEventListener("mouseleave", scheduleHideHovercard);

// Cursor placement or highlighting over an underlined word immediately shows its fix card
draftInput.addEventListener("mouseup", () => window.setTimeout(inspectCursorOrSelection, 10));
draftInput.addEventListener("keyup", (ev) => {
  if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End"].includes(ev.key) || ev.shiftKey) {
    inspectCursorOrSelection();
  }
});

// WCAG 1.4.13 hoverable: keep hovercard open when pointer enters the card itself
fixHovercard.addEventListener("mouseenter", () => {
  state.pointerOverCard = true;
  window.clearTimeout(hoverHideTimer);
});
fixHovercard.addEventListener("mouseleave", () => {
  state.pointerOverCard = false;
  scheduleHideHovercard();
});

preserveToneSwitch.addEventListener("change", () => {
  state.preserveTone = preserveToneSwitch.checked;
  if (!("switch" in HTMLInputElement.prototype)) {
    preserveToneSwitch.setAttribute("aria-checked", String(state.preserveTone));
  }
  toneHintEl.textContent = state.preserveTone
    ? "Minimal targeted fixes only"
    : "Clarity & conciseness nudges unlocked";
  void runCheck({
    enableStage2: Boolean(state.engineStatus?.stage2.ready),
    forceStage2: false,
    triggerLabel: "tone toggle",
  });
});

btnFixAll.addEventListener("click", applyFixAll);
btnUndo.addEventListener("click", undoLast);

btnCopyFixed.addEventListener("click", async () => {
  const out = state.lastResult
    ? computeCorrectedFromActive(state.text, activeDiagnostics(state.lastResult))
    : state.text;
  try {
    if (isTauriRuntime) {
      await invoke("write_clipboard_text", { text: out });
    } else {
      await navigator.clipboard.writeText(out);
    }
    announce("Copied text to clipboard.");
    const prev = btnCopyFixed.textContent;
    btnCopyFixed.textContent = "Copied";
    window.setTimeout(() => {
      btnCopyFixed.textContent = prev;
    }, 1100);
  } catch {
    announce("Could not write to clipboard.");
  }
});

btnPasteBack.addEventListener("click", async () => {
  if (!isTauriRuntime) return;
  const out = state.lastResult
    ? computeCorrectedFromActive(state.text, activeDiagnostics(state.lastResult))
    : state.text;
  try {
    await invoke("apply_and_paste_back", { text: out });
  } catch (err) {
    announce(`Paste back failed: ${String(err)}`);
  }
});

btnOpenScratchpad.addEventListener("click", async () => {
  if (!isTauriRuntime) return;
  await invoke("open_scratchpad", { initialText: state.text });
});

btnClosePopover.addEventListener("click", async () => {
  if (isTauriRuntime) {
    await invoke("hide_popover");
  }
});

// Sample quick-loaders
document.querySelectorAll<HTMLButtonElement>("[data-sample]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const key = btn.dataset.sample;
    if (key && SAMPLES[key]) {
      pushUndo(state.text);
      setDraftText(SAMPLES[key], true, `sample: ${btn.textContent}`);
      announce(`Loaded ${btn.textContent} sample draft.`);
    }
  });
});

// View switcher & Inspector controls
tabReview.addEventListener("click", () => setActiveView("review"));
tabDiff.addEventListener("click", () => setActiveView("diff"));
btnToggleInspector.addEventListener("click", () => toggleInspector());
btnCloseInspector.addEventListener("click", () => toggleInspector(false));

// Floating hovercard actions
fpAccept.addEventListener("click", () => {
  if (state.activeHoverDiag) applyOne(state.activeHoverDiag);
});
fpDismiss.addEventListener("click", () => {
  if (state.activeHoverDiag) dismissOne(state.activeHoverDiag);
});
fpIgnoreWord.addEventListener("click", () => {
  if (state.activeHoverDiag) ignoreWord(state.activeHoverDiag.original);
});

// Stage 2 GGUF controls
btnLoadModel.addEventListener("click", async () => {
  if (!isTauriRuntime) return;
  const selected = await openFileDialog({
    multiple: false,
    filters: [{ name: "GGUF Quantized Models", extensions: ["gguf"] }],
  });
  if (typeof selected === "string") {
    await loadModelPath(selected);
  }
});

btnDeepCheck.addEventListener("click", () => {
  void runCheck({
    enableStage2: true,
    forceStage2: true,
    triggerLabel: "Deep Check (Full Hybrid)",
  });
});

btnUnloadModel.addEventListener("click", async () => {
  if (!isTauriRuntime) return;
  await invoke("unload_gguf_model");
  announce("Unloaded local GGUF model.");
  await refreshEngineStatus();
  void runCheck({
    enableStage2: false,
    forceStage2: false,
    triggerLabel: "model unloaded",
  });
});

// Accessibility & Hotkey settings
const requestAx = async () => {
  if (!isTauriRuntime) return;
  await invoke<boolean>("request_accessibility_permission");
  window.setTimeout(() => {
    void refreshEngineStatus();
  }, 1500);
};

btnGrantAx.addEventListener("click", requestAx);
btnSettingsAx.addEventListener("click", requestAx);
btnDismissAx.addEventListener("click", () => {
  state.axBannerDismissed = true;
  axBanner.hidden = true;
});

btnSaveHotkey.addEventListener("click", async () => {
  const shortcut = hotkeyInput.value.trim();
  if (!shortcut || !isTauriRuntime) return;
  try {
    const applied = await invoke<string>("set_hotkey", { shortcut });
    hotkeyFeedback.textContent = `Active hotkey updated to ${applied}`;
    footerHotkeyEl.textContent = `Minimal Diff: ⌘D • Inspect: ⌘I • Popover: ${formatShortcutLabel(applied)}`;
  } catch (err) {
    hotkeyFeedback.textContent = String(err);
  }
});

btnAddDict.addEventListener("click", () => {
  const word = dictInput.value.trim();
  if (!word) return;
  dictInput.value = "";
  ignoreWord(word);
});

dictInput.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter") {
    ev.preventDefault();
    btnAddDict.click();
  }
});

// Keyboard shortcuts:
//  - ⌘D / Ctrl+D      : Toggle Inline Review <-> Minimal Diff
//  - ⌘⇧D / Ctrl+Shift+D: Force Stage 2 Deep Check
//  - ⌘I / Ctrl+I      : Toggle Pipeline & Prompt Inspector
//  - ⌘Enter           : Fix all
//  - Escape           : Dismiss hovercard (or hide popover in popover mode)
window.addEventListener("keydown", (ev) => {
  const mod = ev.metaKey || ev.ctrlKey;
  if (mod && !ev.shiftKey && ev.key.toLowerCase() === "d") {
    ev.preventDefault();
    setActiveView(state.view === "review" ? "diff" : "review");
  } else if (mod && ev.shiftKey && ev.key.toLowerCase() === "d") {
    ev.preventDefault();
    if (!btnDeepCheck.disabled) {
      btnDeepCheck.click();
    }
  } else if (mod && !ev.shiftKey && ev.key.toLowerCase() === "i") {
    ev.preventDefault();
    if (!isPopoverMode) {
      toggleInspector();
    }
  } else if (mod && ev.key === "Enter") {
    ev.preventDefault();
    applyFixAll();
  } else if (ev.key === "Escape") {
    if (!fixHovercard.hidden) {
      ev.preventDefault();
      hideHovercard();
    } else if (isPopoverMode && isTauriRuntime) {
      void invoke("hide_popover");
    }
  }
});

// Listen for Tauri backend events
if (isTauriRuntime) {
  void listen<string>("platen:popover-text", (ev) => {
    state.undoStack = [];
    setDraftText(ev.payload || "", true, "popover capture");
    draftInput.focus();
  });

  void listen<string>("platen:load-text", (ev) => {
    pushUndo(state.text);
    setDraftText(ev.payload || "", true, "popover handoff");
  });
}

// Lightweight fallback for pure browser `vite dev` preview
function browserPreviewCheck(text: string, preserveTone: boolean): CheckResult {
  const t0 = performance.now();
  const pairs: Array<[RegExp, string, string, string]> = [
    [/\brecieved\b/gi, "received", "spelling", "Spelling: recieved → received."],
    [/\bteh\b/gi, "the", "spelling", "Spelling: teh → the."],
    [/\bdont\b/gi, "don't", "contraction", "Missing apostrophe in don't."],
    [/\byou're (?=notes|schedule|priorities|patience|email)/gi, "your ", "homophone", "Use possessive \"your\"."],
    [/\bthe the\b/gi, "the", "doubled_word", "Repeated word \"the\"."],
    [/\bcould of\b/gi, "could have", "grammar", "Use \"could have\"."],
  ];
  const diagnostics: Diagnostic[] = [];
  for (const [re, rep, kind, message] of pairs) {
    for (const m of text.matchAll(re)) {
      if (m.index === undefined) continue;
      const start = utf8Encoder.encode(text.slice(0, m.index)).length;
      const orig = m[0];
      const end = start + utf8Encoder.encode(orig).length;
      diagnostics.push({
        id: `preview:${start}:${end}`,
        span: { start, end },
        original: orig,
        replacement: rep,
        kind,
        severity: "error",
        message,
        rule_id: `preview.${kind}`,
        source: "stage1_rules",
        confidence_bps: 950,
      });
    }
  }
  const corrected = computeCorrectedFromActive(text, diagnostics);
  const elapsed = performance.now() - t0;
  return {
    original_text: text,
    corrected_text: corrected,
    diagnostics,
    blocked_rewrites: [],
    diff: [{ op: "equal", text: corrected }],
    preserve_tone: preserveTone,
    metrics: {
      stage1_ms: elapsed,
      stage2_ms: 0,
      guardrail_ms: 0,
      total_ms: elapsed,
      stage2_invoked: false,
      stage2_backend_name: "Browser Preview Fallback",
      bytes_sent: 0,
      offline_verified: true,
    },
  };
}

// ---- Boot ----

initThemeButtons();
draftInput.value = state.text;
setActiveView("review");
void refreshEngineStatus().then(() =>
  runCheck({
    enableStage2: false,
    forceStage2: false,
    triggerLabel: "startup",
  }),
);
