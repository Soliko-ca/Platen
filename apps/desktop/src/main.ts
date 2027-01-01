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
const inlinePreviewWrite = document.getElementById("inline-preview-write") as HTMLDivElement;
const inlinePreviewFull = document.getElementById("inline-preview-full") as HTMLDivElement;
const diffOutput = document.getElementById("diff-output") as HTMLDivElement;
const inlineIssueSummary = document.getElementById("inline-issue-summary") as HTMLSpanElement;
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

// View tabs
const tabWrite = document.getElementById("tab-write") as HTMLButtonElement;
const tabReview = document.getElementById("tab-review") as HTMLButtonElement;
const tabDiff = document.getElementById("tab-diff") as HTMLButtonElement;
const panelWrite = document.getElementById("panel-write") as HTMLDivElement;
const panelReview = document.getElementById("panel-review") as HTMLDivElement;
const panelDiff = document.getElementById("panel-diff") as HTMLDivElement;

// Inline fix popover
const fixPopover = document.getElementById("fix-popover") as HTMLDivElement;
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
  text: isPopoverMode ? "" : SAMPLES.cold_email,
  preserveTone: true,
  personalDictionary: [] as string[],
  dismissedIds: new Set<string>(),
  undoStack: [] as string[],
  lastResult: null as CheckResult | null,
  activePopoverDiag: null as Diagnostic | null,
  engineStatus: null as EngineStatusDto | null,
  axBannerDismissed: false,
  checkSeq: 0,
};

let debounceTimer: number | undefined;
const utf8Encoder = new TextEncoder();

function announce(message: string): void {
  announcer.textContent = "";
  window.setTimeout(() => {
    announcer.textContent = message;
  }, 20);
}

// Convert UTF-8 byte offsets from Rust `platen-core` into JS UTF-16 string slice indices accurately.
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

// ---- Backend IPC (with offline fallback when previewed in plain browser) ----

async function runCheck(forceStage2 = false): Promise<void> {
  const seq = ++state.checkSeq;
  const text = state.text;

  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  wordCountEl.textContent = `${words} ${words === 1 ? "word" : "words"}`;

  let result: CheckResult;
  if (isTauriRuntime) {
    result = await invoke<CheckResult>("check_text", {
      text,
      preserveTone: state.preserveTone,
      forceStage2,
      personalDictionary: state.personalDictionary,
    });
  } else {
    result = browserPreviewCheck(text, state.preserveTone);
  }

  if (seq !== state.checkSeq) {
    return;
  }

  state.lastResult = result;
  renderResult(result);
}

function scheduleCheck(): void {
  window.clearTimeout(debounceTimer);
  debounceTimer = window.setTimeout(() => {
    void runCheck(false);
  }, 35);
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

// ---- Rendering (100% safe DOM node creation; zero innerHTML on user text) ----

function renderResult(result: CheckResult): void {
  const visible = activeDiagnostics(result);
  const count = visible.length;

  latencyChipEl.textContent = `${result.metrics.total_ms.toFixed(1)} ms`;
  bytesBadgeEl.textContent = `${result.metrics.bytes_sent} bytes sent`;
  privacyLineEl.textContent = `100% Local • Offline • ${result.metrics.bytes_sent} bytes sent`;

  suggestionCountEl.textContent = String(count);
  inlineIssueSummary.textContent =
    count === 0 ? "Clean" : `${count} ${count === 1 ? "fix" : "fixes"}`;

  btnFixAll.disabled = count === 0;
  btnFixAll.textContent = count > 0 ? `Fix all (${count})` : "All clean";
  btnUndo.disabled = state.undoStack.length === 0;

  // Stage 3 Voice Guardrail indicator
  if (result.blocked_rewrites.length > 0) {
    const n = result.blocked_rewrites.length;
    guardrailBanner.hidden = false;
    guardrailBanner.textContent = `Voice lock blocked ${n} heavy ${n === 1 ? "rewrite" : "rewrites"} to preserve your tone.`;
  } else {
    guardrailBanner.hidden = true;
  }

  renderUnderlinedProse(inlinePreviewWrite, result.original_text, visible);
  renderUnderlinedProse(inlinePreviewFull, result.original_text, visible);
  renderDiff(result.diff);
  renderSuggestionsList(visible);
}

function renderUnderlinedProse(
  container: HTMLElement,
  text: string,
  diags: Diagnostic[],
): void {
  container.replaceChildren();
  if (!text) {
    const placeholder = document.createElement("span");
    placeholder.style.color = "var(--ink-muted)";
    placeholder.textContent = "Start typing to check spelling & grammar locally…";
    container.appendChild(placeholder);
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
      container.appendChild(document.createTextNode(text.slice(cursor, start)));
    }

    const mark = document.createElement("button");
    mark.type = "button";
    mark.className = "diag-mark";
    mark.dataset.severity = diag.severity;
    mark.textContent = text.slice(start, end);
    mark.setAttribute(
      "aria-label",
      `Fix "${diag.original}" to "${diag.replacement}": ${diag.message}`,
    );
    mark.addEventListener("click", (ev) => {
      openFixPopover(diag, ev.currentTarget as HTMLElement);
    });
    container.appendChild(mark);
    cursor = end;
  }

  if (cursor < text.length) {
    container.appendChild(document.createTextNode(text.slice(cursor)));
  }
}

function renderDiff(segments: DiffSegment[]): void {
  diffOutput.replaceChildren();
  if (segments.length === 0) {
    const p = document.createElement("span");
    p.style.color = "var(--ink-muted)";
    p.textContent = "Type or paste a draft to inspect minimal token-level changes.";
    diffOutput.appendChild(p);
    return;
  }

  for (const seg of segments) {
    if (seg.op === "equal") {
      diffOutput.appendChild(document.createTextNode(seg.text));
    } else if (seg.op === "delete") {
      const del = document.createElement("del");
      del.className = "diff-del";
      del.textContent = seg.text;
      diffOutput.appendChild(del);
    } else if (seg.op === "insert") {
      const ins = document.createElement("ins");
      ins.className = "diff-ins";
      ins.textContent = seg.text;
      diffOutput.appendChild(ins);
    }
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
    stagePill.textContent =
      diag.source === "stage2_slm"
        ? "Stage 2 SLM"
        : diag.source === "stage1_harper"
          ? "Harper"
          : "Stage 1";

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
    acceptBtn.addEventListener("click", () => {
      applyOne(diag);
    });

    const dismissBtn = document.createElement("button");
    dismissBtn.type = "button";
    dismissBtn.className = "btn btn-ghost btn-sm";
    dismissBtn.textContent = "Dismiss";
    dismissBtn.setAttribute("aria-label", `Dismiss suggestion for "${diag.original}"`);
    dismissBtn.addEventListener("click", () => {
      dismissOne(diag);
    });

    actions.append(acceptBtn, dismissBtn);
    li.append(top, change, msg, actions);
    suggestionsList.appendChild(li);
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

function setDraftText(newText: string, clearDismissed = false): void {
  state.text = newText;
  draftInput.value = newText;
  if (clearDismissed) {
    state.dismissedIds.clear();
  }
  void runCheck(false);
}

function applyOne(diag: Diagnostic): void {
  pushUndo(state.text);
  const byteMap = byteOffsetToUtf16Index(state.text);
  const start = byteMap[diag.span.start] ?? 0;
  const end = byteMap[diag.span.end] ?? 0;
  const updated = state.text.slice(0, start) + diag.replacement + state.text.slice(end);
  closeFixPopover();
  setDraftText(updated, true);
  announce(`Replaced "${diag.original}" with "${diag.replacement}".`);
}

function dismissOne(diag: Diagnostic): void {
  state.dismissedIds.add(diag.id);
  closeFixPopover();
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
  closeFixPopover();
  void runCheck(false);
  announce(`Added "${clean}" to local personal dictionary.`);
}

function applyFixAll(): void {
  if (!state.lastResult) return;
  const visible = activeDiagnostics(state.lastResult);
  if (visible.length === 0) return;

  pushUndo(state.text);
  const fixed = computeCorrectedFromActive(state.text, visible);
  setDraftText(fixed, true);
  announce(`Applied ${visible.length} local fixes.`);
}

function undoLast(): void {
  const prev = state.undoStack.pop();
  if (prev === undefined) return;
  setDraftText(prev, true);
  announce("Undid last edit.");
}

// ---- Inline Contextual Fix Popover ----

function openFixPopover(diag: Diagnostic, anchorEl: HTMLElement): void {
  state.activePopoverDiag = diag;
  fpKind.textContent = diag.kind.replace("_", " ");
  fpStage.textContent =
    diag.source === "stage2_slm"
      ? "Stage 2 SLM"
      : diag.source === "stage1_harper"
        ? "Harper"
        : "Stage 1";
  fpOrig.textContent = diag.original;
  fpRep.textContent = diag.replacement;
  fpMsg.textContent = diag.message;
  fpIgnoreWord.hidden = diag.original.includes(" ");

  // Use native anchor positioning if supported; otherwise show centered top-layer popover.
  if (CSS.supports("position-area: block-end")) {
    document.querySelectorAll<HTMLElement>(".diag-mark[data-anchored]").forEach((el) => {
      el.style.removeProperty("anchor-name");
      delete el.dataset.anchored;
    });
    anchorEl.style.setProperty("anchor-name", "--active-diag");
    anchorEl.dataset.anchored = "true";
    fixPopover.style.setProperty("position-anchor", "--active-diag");
  }

  if (typeof fixPopover.showPopover === "function") {
    fixPopover.showPopover();
  }
}

function closeFixPopover(): void {
  state.activePopoverDiag = null;
  if (typeof fixPopover.hidePopover === "function" && fixPopover.matches(":popover-open")) {
    fixPopover.hidePopover();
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
    slmStatusText.textContent = `Loaded: ${status.stage2.model_name} (GBNF constrained)`;
    btnDeepCheck.disabled = false;
    btnUnloadModel.hidden = false;
    footerEngineEl.textContent = `Stage 1 (<5 ms) + Stage 2: ${status.stage2.model_name}`;
  } else {
    slmStatusText.textContent = `Stage 1 ready • Drop ${status.recommended_model} locally for Stage 2`;
    btnDeepCheck.disabled = true;
    btnUnloadModel.hidden = true;
    footerEngineEl.textContent = "Stage 1: Rust Rules + SymSpell (<5 ms) • Stage 2: Unloaded";
  }

  footerHotkeyEl.textContent = `Global Popover: ${formatShortcutLabel(status.active_hotkey)}`;
  hotkeyInput.value = status.active_hotkey;
  settingsModelsDir.textContent = status.default_models_dir;

  // Accessibility status & onboarding banner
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

  // Discovered local `.gguf` files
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

// ---- Theme Selector (System / Light / Dark following Modern Web Guidance) ----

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
      void runCheck(false);
    });
    chip.appendChild(rm);
    dictChips.appendChild(chip);
  }
}

// ---- View Switching ----

function setActiveView(view: "write" | "review" | "diff"): void {
  tabWrite.setAttribute("aria-pressed", String(view === "write"));
  tabReview.setAttribute("aria-pressed", String(view === "review"));
  tabDiff.setAttribute("aria-pressed", String(view === "diff"));

  panelWrite.hidden = view !== "write";
  panelReview.hidden = view !== "review";
  panelDiff.hidden = view !== "diff";
}

// ---- Event Wiring ----

draftInput.addEventListener("input", () => {
  state.text = draftInput.value;
  state.dismissedIds.clear();
  scheduleCheck();
});

preserveToneSwitch.addEventListener("change", () => {
  state.preserveTone = preserveToneSwitch.checked;
  if (!("switch" in HTMLInputElement.prototype)) {
    preserveToneSwitch.setAttribute("aria-checked", String(state.preserveTone));
  }
  toneHintEl.textContent = state.preserveTone
    ? "Minimal targeted fixes only"
    : "Clarity & conciseness nudges unlocked";
  void runCheck(false);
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
      setDraftText(SAMPLES[key], true);
      announce(`Loaded ${btn.textContent} sample draft.`);
    }
  });
});

// View mode tabs
tabWrite.addEventListener("click", () => setActiveView("write"));
tabReview.addEventListener("click", () => setActiveView("review"));
tabDiff.addEventListener("click", () => setActiveView("diff"));

// Inline fix popover actions
fpAccept.addEventListener("click", () => {
  if (state.activePopoverDiag) applyOne(state.activePopoverDiag);
});
fpDismiss.addEventListener("click", () => {
  if (state.activePopoverDiag) dismissOne(state.activePopoverDiag);
});
fpIgnoreWord.addEventListener("click", () => {
  if (state.activePopoverDiag) ignoreWord(state.activePopoverDiag.original);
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
  void runCheck(true);
});

btnUnloadModel.addEventListener("click", async () => {
  if (!isTauriRuntime) return;
  await invoke("unload_gguf_model");
  announce("Unloaded local GGUF model.");
  await refreshEngineStatus();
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
    footerHotkeyEl.textContent = `Global Popover: ${formatShortcutLabel(applied)}`;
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

// Keyboard shortcuts: Cmd/Ctrl+Enter = Fix all, Escape = Hide popover
window.addEventListener("keydown", (ev) => {
  if ((ev.metaKey || ev.ctrlKey) && ev.key === "Enter") {
    ev.preventDefault();
    applyFixAll();
  } else if (ev.key === "Escape" && isPopoverMode && isTauriRuntime) {
    if (!fixPopover.matches(":popover-open")) {
      void invoke("hide_popover");
    }
  }
});

// Listen for Tauri backend events (selection capture into popover, or popover -> scratchpad handoff)
if (isTauriRuntime) {
  void listen<string>("platen:popover-text", (ev) => {
    state.undoStack = [];
    setDraftText(ev.payload || "", true);
    draftInput.focus();
  });

  void listen<string>("platen:load-text", (ev) => {
    pushUndo(state.text);
    setDraftText(ev.payload || "", true);
  });
}

// Lightweight fallback for pure browser `vite dev` preview (when not inside Tauri Rust runtime)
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
void runCheck(false);
void refreshEngineStatus();
