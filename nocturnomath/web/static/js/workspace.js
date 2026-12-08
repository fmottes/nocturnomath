import { elements, state } from "./state.js";
import { highlightBlocks, renderMarkdown, renderMath } from "./markdown.js";
import { openLightbox } from "./ui.js";
import { refreshSendButton, updateAgentStatus, updateKernelStatus } from "./status.js";
import { fetchDocuments, flushAutosave, refreshOpenDocument, setDocuments, showDocumentsView } from "./documents.js";
import { agentQuery, apiJson } from "./transport.js";

// ============================================================================
// Workspace & Files Management
// ============================================================================
export function applyWorkspace(ws) {
  document.getElementById("app-loading").classList.add("hidden");
  setAuthStatus(ws?.auth);
  if (!ws || !ws.is_open) {
    showLanding(ws);
    return;
  }
  if (state.workspace?.path !== ws.path) {
    state.documentContent = null;
    state.documentPath = null;
    state.docHistory = [];
    syncDocBackButton();
    state.openDocumentContent = null;
    state.documentsFolder = "";
    state.sessionDefaults = null;
    plotsGallerySignature = null;
    elements.modelSelect.value = "";
    elements.effortSelect.value = "";
    elements.sessionDefaultsStatus.textContent = "";
    elements.explorationPromptStatus.textContent = "";
    if (elements.promptModeStatus) elements.promptModeStatus.textContent = "";
    if (elements.recordContextStatus) elements.recordContextStatus.textContent = "";
    showDocumentsView("list");
  }
  state.workspace = ws;
  const selected = ws.agents?.find((agent) => agent.agent_id === state.activeAgentId)
    || ws.agents?.[0] || null;
  document.getElementById("environment-info").textContent = ws.environment
    ? `Python ${ws.environment.version} — ${ws.environment.python}` : "";
  document.getElementById("environment-python").value = ws.environment?.python || "";
  recordRecentWorkspace(ws.path);
  elements.landingScreen.classList.add("hidden");
  elements.workspaceApp.classList.remove("hidden");

  elements.workspacePath.textContent = workspaceName(ws.path);
  elements.workspacePill.title = ws.path;
  setSessionId(selected?.session_id);
  setModelCatalogue(
    ws.models || [],
    ws.model_labels || {},
    selected?.model || ws.model,
    ws.model_efforts || {},
    selected?.effort || ws.effort,
    ws.model_providers || {},
    null,
    ws.model_raw_ids || {},
  );
  setSessionDefaults(ws.session_defaults);
  setExplorationPrompt(ws.exploration_prompt, ws.exploration_prompt_is_custom);
  setPromptMode(ws.prompt_mode);
  setRecordContext(ws.record_context);

  updateKernelStatus(selected?.kernel_alive, selected?.kernel_busy);
  updateAgentStatus(selected?.is_busy ? (selected?.status && selected.status !== "idle" ? selected.status : "thinking") : "idle");
  setContextUsage(selected?.context_usage);

  if (![ws.evidence_path, ws.thoughts_path].includes(state.activeDoc)) {
    state.activeDoc = ws.evidence_path;
  }
  setDocuments(selected?.documents || [], selected?.documents_default, selected?.folders || []);

  // Refresh the record view without pulling the user off the figures or documents tab.
  loadDocument(state.activeDoc, "", ["plots", "documents"].includes(state.activeTab));

  // Refresh plots list
  loadPlots();
}

export function setSessionId(id) {
  state.currentSession = id || null;
}

export function setContextUsage(usage) {
  const indicator = elements.contextWindowIndicator;
  if (!Number.isFinite(usage?.used_tokens)) {
    indicator.textContent = "Ctx —";
    indicator.title = "Context usage appears after the first response";
    return;
  }
  const windowTokens = Number.isFinite(usage.window_tokens) ? usage.window_tokens : null;
  indicator.textContent = windowTokens
    ? `Ctx ${Math.min(100, Math.round((usage.used_tokens / windowTokens) * 100))}%`
    : `Ctx ${usage.used_tokens.toLocaleString()}`;
  indicator.title = `Last reported prompt: ${usage.used_tokens.toLocaleString()} input tokens`
    + (windowTokens ? ` of a ${windowTokens.toLocaleString()}-token context window` : "; window size unavailable")
    + (usage.model ? ` (${usage.model})` : "");
}

function workspaceName(path) {
  const parts = String(path || "").split(/[\\/]+/).filter(Boolean);
  return parts.at(-1) || path;
}

export function showLanding(ws) {
  document.getElementById("app-loading").classList.add("hidden");
  state.workspace = null;
  state.navigatorRoot = ws?.navigator_root || state.navigatorRoot || ".";
  elements.workspaceApp.classList.add("hidden");
  elements.landingScreen.classList.remove("hidden");
  renderRecentWorkspaces();
}

const PROVIDER_ORDER = ["anthropic", "openai", "google"];
const PROVIDER_TITLES = {
  anthropic: "Anthropic",
  openai: "OpenAI",
  google: "Google",
};

export function setAuthStatus(auth) {
  if (!auth) return;
  state.auth = auth;
  const label = auth.label || "Model provider authentication";
  elements.btnAuth.textContent = "Auth";
  elements.btnAuth.title = label;
  elements.btnAuthLanding.textContent = "Auth";
  elements.btnAuthLanding.title = label;

  const providers = auth.providers || {};
  const lines = PROVIDER_ORDER
    .map((id) => providers[id])
    .filter(Boolean)
    .map((info) => {
      const title = info.title || PROVIDER_TITLES[info.provider] || info.provider;
      const count = Number.isInteger(info.models_count)
        ? ` (${info.models_count} ${info.models_count === 1 ? "model" : "models"})`
        : "";
      const note = info.note ? ` — ${info.note}` : "";
      const error = info.error ? ` — Error: ${info.error}` : "";
      return `${title}: ${info.label}${count}${note}${error}`;
    });
  elements.authSummary.textContent = lines.length
    ? lines.join(" · ")
    : `Current: ${label}`;

  const activeProvider = elements.authProvider?.value || "anthropic";
  const active = providers[activeProvider];
  elements.authCurrent.textContent = active
    ? `Current (${active.title || PROVIDER_TITLES[activeProvider] || activeProvider}): ${active.label}`
    : `Current: ${label}`;
  const noteText = active?.note || "";
  elements.authNote.textContent = noteText;
  elements.authNote.classList.toggle("hidden", !noteText);
  if (active?.error) {
    elements.authError.textContent = active.error;
    elements.authError.classList.remove("hidden");
  } else {
    elements.authError.textContent = "";
    elements.authError.classList.add("hidden");
  }
}

function fillModelSelect(select, models, labels, preferred, providers = {}) {
  if (!models.length) {
    select.replaceChildren(new Option("No model available", ""));
    select.disabled = true;
    select.value = "";
    return;
  }

  const grouped = new Map();
  const ungrouped = [];
  for (const model of models) {
    const provider = providers[model];
    if (provider) {
      if (!grouped.has(provider)) grouped.set(provider, []);
      grouped.get(provider).push(model);
    } else {
      ungrouped.push(model);
    }
  }

  const orderedProviders = [
    ...PROVIDER_ORDER.filter((provider) => grouped.has(provider)),
    ...[...grouped.keys()].filter((provider) => !PROVIDER_ORDER.includes(provider)),
  ];

  const nodes = [];
  for (const provider of orderedProviders) {
    const group = document.createElement("optgroup");
    group.label = PROVIDER_TITLES[provider] || provider;
    for (const model of grouped.get(provider)) {
      group.appendChild(new Option(labels[model] || model, model));
    }
    nodes.push(group);
  }
  for (const model of ungrouped) {
    nodes.push(new Option(labels[model] || model, model));
  }

  select.replaceChildren(...nodes);
  select.disabled = false;
  select.value = models.includes(preferred) ? preferred : models[0] || "";
}

export function rawModelId(model, provider = null, modelRawIds = state.modelRawIds) {
  if (!model) return null;
  if (modelRawIds && Object.prototype.hasOwnProperty.call(modelRawIds, model)) {
    return modelRawIds[model];
  }
  if (provider && model.startsWith(`${provider}/`)) {
    return model.slice(provider.length + 1);
  }
  const slash = model.indexOf("/");
  if (slash > 0 && PROVIDER_ORDER.includes(model.slice(0, slash))) {
    return model.slice(slash + 1);
  }
  return model;
}

export function resolveCatalogueModel(
  rawOrCatalogueId,
  provider = null,
  models = state.models,
  modelProviders = state.modelProviders,
  modelRawIds = state.modelRawIds,
) {
  if (!rawOrCatalogueId || !models.length) return null;
  let targetProvider = provider;
  if (!targetProvider) {
    const slash = rawOrCatalogueId.indexOf("/");
    if (slash > 0 && PROVIDER_ORDER.includes(rawOrCatalogueId.slice(0, slash))) {
      targetProvider = rawOrCatalogueId.slice(0, slash);
    }
  }
  if (!targetProvider) {
    return models.includes(rawOrCatalogueId) ? rawOrCatalogueId : null;
  }
  if (
    models.includes(rawOrCatalogueId)
    && modelProviders[rawOrCatalogueId] === targetProvider
  ) {
    return rawOrCatalogueId;
  }
  for (const candidate of models) {
    if (
      modelProviders[candidate] === targetProvider
      && modelRawIds?.[candidate] === rawOrCatalogueId
    ) {
      return candidate;
    }
  }
  const raw = rawModelId(rawOrCatalogueId, targetProvider, modelRawIds);
  for (const candidate of [`${targetProvider}/${raw}`, raw]) {
    if (models.includes(candidate) && modelProviders[candidate] === targetProvider) {
      return candidate;
    }
  }
  return null;
}

function chooseEffort(efforts, preferred = null) {
  if (!efforts.length) return null;
  if (efforts.includes(preferred)) return preferred;
  if (efforts.includes("high")) return "high";
  return efforts[0] || null;
}

export function setEffortForModel(select, model, preferred = null) {
  const efforts = state.modelEfforts[model] || [];
  select.replaceChildren(...efforts.map((effort) => new Option(effort, effort)));
  if (!efforts.length) select.add(new Option("No effort setting", ""));
  select.disabled = !efforts.length;
  select.value = chooseEffort(efforts, preferred) || "";
}

export function setActiveModelAndEffort(model, effort) {
  if (state.models.includes(model)) elements.modelSelect.value = model;
  else if (state.models.length && !state.models.includes(elements.modelSelect.value)) {
    elements.modelSelect.value = state.models[0];
  }
  setEffortForModel(elements.effortSelect, elements.modelSelect.value, effort);
}

export function setSessionDefaults(defaults) {
  state.sessionDefaults = defaults || null;
  const preferredModel = defaults?.model || state.models[0] || "";
  fillModelSelect(
    elements.defaultModelSelect,
    state.models,
    state.modelLabels,
    preferredModel,
    state.modelProviders,
  );
  setEffortForModel(elements.defaultEffortSelect, elements.defaultModelSelect.value, defaults?.effort);
  elements.sessionDefaultsSave.disabled = !state.models.length;
}

export function clearDraftSelection(agent) {
  agent.draftModel = null;
  agent.draftProvider = null;
  agent.draftRawModel = null;
  agent.draftEffort = null;
}

export function syncDraftSelection(
  agent,
  {
    previousProviders = state.modelProviders,
    previousRawIds = state.modelRawIds,
    models = state.models,
    modelProviders = state.modelProviders,
    modelRawIds = state.modelRawIds,
    modelEfforts = state.modelEfforts,
  } = {},
) {
  if (!agent?.draftModel && !agent?.draftRawModel) return null;
  const draftProv = agent.draftProvider || previousProviders[agent.draftModel] || null;
  const draftRaw = agent.draftRawModel || rawModelId(agent.draftModel, draftProv, previousRawIds);
  const resolvedDraft = resolveCatalogueModel(draftRaw, draftProv, models, modelProviders, modelRawIds);
  if (!resolvedDraft) {
    clearDraftSelection(agent);
    return null;
  }
  agent.draftModel = resolvedDraft;
  agent.draftProvider = modelProviders[resolvedDraft] || draftProv || null;
  agent.draftRawModel = rawModelId(resolvedDraft, agent.draftProvider, modelRawIds);
  agent.draftEffort = chooseEffort(modelEfforts[resolvedDraft] || [], agent.draftEffort);
  return resolvedDraft;
}

export function setModelCatalogue(
  models = [],
  labels = {},
  serverModel = null,
  modelEfforts = {},
  serverEffort = null,
  modelProviders = {},
  agentModels = null,
  modelRawIds = {},
) {
  // The dropdown decides the model of the next message, so an unsent choice
  // survives a catalogue refresh; otherwise follow the active explorer's server model.
  const previousProviders = state.modelProviders || {};
  const previousRawIds = state.modelRawIds || {};
  const currentModel = elements.modelSelect.value;
  const currentEffort = elements.effortSelect.value;
  const currentProvider = previousProviders[currentModel] || null;
  const currentRaw = rawModelId(currentModel, currentProvider, previousRawIds);
  state.models = models;
  state.modelLabels = labels;
  state.modelEfforts = modelEfforts;
  state.modelProviders = modelProviders;
  state.modelRawIds = modelRawIds;
  const resolvedCurrent = resolveCatalogueModel(
    currentRaw || currentModel,
    currentProvider,
    models,
    modelProviders,
    modelRawIds,
  );
  for (const agent of state.agents.values()) {
    syncDraftSelection(agent, {
      previousProviders,
      previousRawIds,
      models,
      modelProviders,
      modelRawIds,
      modelEfforts,
    });
    if (agentModels && Object.prototype.hasOwnProperty.call(agentModels, agent.agent_id)) {
      const serverAgent = agentModels[agent.agent_id];
      agent.model = serverAgent.model;
      agent.effort = serverAgent.effort;
      agent.modelProvider = agent.model ? (modelProviders[agent.model] || null) : null;
    } else if (agent.model) {
      const modelProv = agent.modelProvider || previousProviders[agent.model] || null;
      const resolvedAgentModel = resolveCatalogueModel(
        rawModelId(agent.model, modelProv, previousRawIds),
        modelProv,
        models,
        modelProviders,
        modelRawIds,
      );
      agent.model = resolvedAgentModel || (models.includes(serverModel) ? serverModel : models[0] || null);
      agent.modelProvider = agent.model ? (modelProviders[agent.model] || null) : null;
    }
  }
  const activeAgent = state.activeAgentId ? state.agents.get(state.activeAgentId) : null;
  const activeServerModel = activeAgent ? activeAgent.model : serverModel;
  const activeServerEffort = activeAgent ? activeAgent.effort : serverEffort;
  const preferred = activeAgent
    ? (activeAgent.draftModel || (models.includes(activeServerModel) ? activeServerModel : resolvedCurrent))
    : (resolvedCurrent || (models.includes(activeServerModel) ? activeServerModel : null));
  fillModelSelect(elements.modelSelect, models, labels, preferred, modelProviders);
  const preferredEffort = activeAgent?.draftModel && activeAgent.draftModel === elements.modelSelect.value
    ? activeAgent.draftEffort
    : (!activeAgent && resolvedCurrent && resolvedCurrent === elements.modelSelect.value
      ? currentEffort
      : activeServerEffort);
  setEffortForModel(
    elements.effortSelect,
    elements.modelSelect.value,
    preferredEffort,
  );
  if (state.sessionDefaults) setSessionDefaults(state.sessionDefaults);
}

const RECENT_WORKSPACES_KEY = "nocturnomath.recent-workspaces";
const RECENT_WORKSPACE_LIMIT = 6;

function recentWorkspaces() {
  try {
    const stored = JSON.parse(localStorage.getItem(RECENT_WORKSPACES_KEY) || "[]");
    return Array.isArray(stored) ? stored.filter((path) => typeof path === "string") : [];
  } catch {
    return [];
  }
}

function recordRecentWorkspace(path) {
  if (!path) return;
  const projects = [path, ...recentWorkspaces().filter((item) => item !== path)]
    .slice(0, RECENT_WORKSPACE_LIMIT);
  localStorage.setItem(RECENT_WORKSPACES_KEY, JSON.stringify(projects));
}

function renderRecentWorkspaces() {
  const projects = recentWorkspaces();
  elements.recentWorkspaces.innerHTML = "";
  if (!projects.length) return;

  const heading = document.createElement("span");
  heading.className = "recent-workspaces-label";
  heading.textContent = "Recent projects";
  elements.recentWorkspaces.appendChild(heading);

  const list = document.createElement("div");
  list.className = "recent-workspaces-list";
  projects.forEach((path) => {
    const project = document.createElement("button");
    project.type = "button";
    project.className = "recent-workspace";
    project.textContent = path;
    project.title = path;
    project.addEventListener("click", () => openRecentWorkspace(path));
    list.appendChild(project);
  });
  elements.recentWorkspaces.appendChild(list);
}

export async function openWorkspace(path, python = null) {
  const data = await apiJson("/api/workspace", {
    method: "POST",
    body: { path, python },
    fallbackError: "Unable to prepare research environment",
  });
  applyWorkspace(data.workspace);
  window.dispatchEvent(new CustomEvent("nocturnomath:workspace-opened", { detail: data.workspace }));
  return data.workspace;
}

let loadingRecentWorkspace = false;
async function openRecentWorkspace(path) {
  if (loadingRecentWorkspace) return;
  loadingRecentWorkspace = true;
  const buttons = [...elements.recentWorkspaces.querySelectorAll("button"), document.getElementById("btn-open-workspace")];
  const loading = document.getElementById("recent-workspace-loading");
  const errorLabel = document.getElementById("recent-workspace-error");
  errorLabel.textContent = "";
  loading.classList.remove("hidden");
  buttons.forEach(button => button.disabled = true);
  try {
    await openWorkspace(path);
  } catch (error) {
    errorLabel.textContent = error.message;
  } finally {
    loadingRecentWorkspace = false;
    loading.classList.add("hidden");
    buttons.forEach(button => button.disabled = false);
  }
}

export function setExplorationPrompt(prompt, isCustom) {
  state.explorationPrompt = prompt || "";
  state.explorationPromptIsCustom = Boolean(isCustom);
  elements.explorationPromptInput.value = state.explorationPrompt;
  elements.explorationPromptReset.disabled = !state.explorationPromptIsCustom;
}

export function setPromptMode(mode) {
  state.promptMode = mode === "queue" ? "queue" : "steer";
  if (elements.promptModeSelect) elements.promptModeSelect.value = state.promptMode;
  refreshSendButton();
}

export function setRecordContext(mode) {
  state.recordContext = ["all", "recent", "off"].includes(mode) ? mode : "all";
  if (elements.recordContextSelect) elements.recordContextSelect.value = state.recordContext;
}

function docHistoryLabel(entry) {
  if (!entry) return "Back";
  if (entry.tab === "plots") return "Figures";
  if (entry.tab === "documents") return "Documents";
  if (entry.path === state.workspace?.evidence_path) return "Evidence";
  if (entry.path === state.workspace?.thoughts_path) return "Thoughts";
  return entry.path?.split("/").at(-1) || "Back";
}

function syncDocBackButton() {
  const button = elements.docBack;
  if (!button) return;
  const previous = state.docHistory.at(-1);
  button.classList.toggle("hidden", !previous);
  if (previous) {
    const label = docHistoryLabel(previous);
    button.textContent = `← ${label}`;
    button.title = `Back to ${label}`;
    button.setAttribute("aria-label", `Back to ${label}`);
  }
}

export async function goBackDocument() {
  const previous = state.docHistory.pop();
  syncDocBackButton();
  if (!previous) return;
  if (previous.tab === "plots" || previous.tab === "documents") {
    await selectViewerTab(previous.tab, { clearHistory: false });
  } else {
    await loadDocument(previous.path, "", false, previous.tab, { scrollTop: previous.scrollTop });
  }
}

export function selectViewerTab(tab, { clearHistory = true } = {}) {
  if (state.documentsView === "edit") flushAutosave();
  if (clearHistory) {
    state.docHistory = [];
    syncDocBackButton();
  }
  const resetDocuments = tab === "documents" && state.activeTab === "documents";
  setViewerTab(tab);
  if (tab === "plots") return loadPlots();
  if (tab === "documents") {
    if (resetDocuments) showDocumentsView("list");
    return fetchDocuments().then(refreshOpenDocument);
  }
  const path = tab === "evidence" ? state.workspace?.evidence_path : state.workspace?.thoughts_path;
  if (path) loadDocument(path, "", false, tab);
}

function setViewerTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll("[data-tab]").forEach((button) => {
    button.classList.toggle("active", button.dataset.tab === tab);
  });
  elements.viewDoc.classList.toggle("hidden", tab === "plots" || tab === "documents");
  elements.viewPlots.classList.toggle("hidden", tab !== "plots");
  elements.viewDocuments.classList.toggle("hidden", tab !== "documents");
}

// Which record tab a rendered file belongs to. Linked artifacts (probe code,
// output) stay under whichever record tab the reader was already on.
function tabForPath(filePath) {
  if (filePath === state.workspace?.evidence_path) return "evidence";
  if (filePath === state.workspace?.thoughts_path) return "thoughts";
  return ["evidence", "thoughts"].includes(state.activeTab) ? state.activeTab : "evidence";
}

let refreshing = false;
export async function refreshDocuments() {
  if (!state.workspace?.is_open || refreshing || state.exiting) return;
  if (state.ws && state.ws.readyState !== WebSocket.OPEN) return;
  refreshing = true;
  try {
    if (state.activeTab === "plots") await loadPlots();
    else if (state.activeTab === "documents") {
      await fetchDocuments();
      await refreshOpenDocument();
    } else {
      await loadDocument(state.activeDoc, "", true);
    }
  } finally { refreshing = false; }
}

export async function loadDocument(filePath, anchor = "", quiet = false, tab = null, { scrollTop = null } = {}) {
  if (!state.workspace?.is_open) return;
  if (!filePath) filePath = state.workspace.evidence_path;
  state.activeDoc = filePath;
  if (!quiet) setViewerTab(tab || tabForPath(filePath));
  elements.docPathLabel.textContent = filePath;
  if (!quiet && state.documentPath !== filePath) {
    state.documentPath = null;
    state.documentContent = null;
    elements.markdownContainer.replaceChildren();
    elements.docMetaLabel.textContent = "";
  }

  try {
    const res = await fetch(`/api/file?path=${encodeURIComponent(filePath)}`);
    if (state.activeDoc !== filePath) return;
    if (!res.ok) {
      if (!quiet) {
        showDocumentError(`File not found or empty: ${filePath}`);
        state.documentContent = null;
      }
      return;
    }
    const data = await res.json();
    const content = data.content || "";
    if (state.activeDoc !== filePath) return;
    if (quiet && window.getSelection()?.isCollapsed === false) return;
    if (state.documentPath === filePath && state.documentContent === content && !anchor && scrollTop === null) return;
    state.documentPath = filePath;
    state.documentContent = content;

    // Render markdown
    if (filePath.endsWith(".md")) {
      elements.markdownContainer.innerHTML = renderMarkdown(content, { breaks: false });
    } else {
      const pre = document.createElement("pre");
      const code = document.createElement("code");
      code.textContent = content;
      pre.appendChild(code);
      elements.markdownContainer.replaceChildren(pre);
    }
    rewriteEmbeddedImageUrls(elements.markdownContainer, filePath);
    rewriteDocumentLinks(elements.markdownContainer, filePath);
    highlightBlocks(elements.markdownContainer);
    if (filePath.endsWith(".md")) renderMath(elements.markdownContainer);
    if (anchor) {
      const target = [...elements.markdownContainer.querySelectorAll("[id]")]
        .find((element) => element.id === anchor);
      target?.scrollIntoView({ block: "start" });
    } else if (scrollTop !== null && elements.viewerContent) {
      elements.viewerContent.scrollTop = scrollTop;
    } else if (!quiet && elements.viewerContent) {
      elements.viewerContent.scrollTop = 0;
    }

    // Metadata
    const modifiedDate = new Date(data.modified * 1000).toLocaleTimeString();
    elements.docMetaLabel.textContent = `Updated: ${modifiedDate} (${data.size} B)`;
  } catch (e) {
    console.error("Error loading document:", e);
    if (!quiet) showDocumentError(`Failed to load document: ${e.message}`);
  }
}

function showDocumentError(text) {
  const message = document.createElement("p");
  message.className = "empty-state";
  message.textContent = text;
  elements.markdownContainer.replaceChildren(message);
}

export function rewriteDocumentLinks(container, documentPath) {
  container.querySelectorAll("a[href]").forEach((link) => {
    const source = link.getAttribute("href")?.trim();
    if (!source || source.startsWith("/") || /^[a-z][a-z0-9+.-]*:/i.test(source)) return;
    const target = new URL(source, `https://workspace.invalid/${documentPath}`);
    const path = decodeURIComponent(target.pathname.slice(1));
    const anchor = decodeURIComponent(target.hash.slice(1));
    link.href = `/api/asset?path=${encodeURIComponent(path)}`;
    link.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      if (/\.png$/i.test(path)) {
        const plot = state.plots.find((item) =>
          new URL(item.url, link.href).searchParams.get("path") === path
        );
        if (plot) openLightbox(plot.url, plot.filename, state.plots);
        else openLightbox(link.href, path);
      } else {
        if (path !== state.activeDoc || ["plots", "documents"].includes(state.activeTab)) {
          state.docHistory.push({
            path: state.activeDoc,
            tab: state.activeTab,
            scrollTop: elements.viewerContent?.scrollTop || 0,
          });
          syncDocBackButton();
        }
        loadDocument(path, anchor);
      }
    });
  });
}

export function rewriteEmbeddedImageUrls(container, documentPath) {
  container.querySelectorAll("img[src]").forEach((image) => {
    const source = image.getAttribute("src")?.trim();
    if (!source || source.startsWith("/") || source.startsWith("//") ||
      source.startsWith("#") || /^[a-z][a-z0-9+.-]*:/i.test(source)) {
      return;
    }
    try {
      const target = new URL(source, `https://workspace.invalid/${documentPath}`);
      const assetPath = decodeURIComponent(target.pathname.slice(1));
      image.src = `/api/asset?path=${encodeURIComponent(assetPath)}`;
    } catch (error) {
      // Leave malformed image paths unchanged.
    }
  });
}

export async function loadPlots() {
  if (!state.workspace?.is_open) return;
  try {
    const res = await fetch(`/api/plots${agentQuery()}`);
    if (!res.ok) return;
    const data = await res.json();
    const plots = data.plots || [];
    const current = data.current_session || null;
    const changed = current !== state.currentSession
      || JSON.stringify(state.plots) !== JSON.stringify(plots);
    state.plots = plots;
    state.currentSession = current;

    if (changed) applyPlotsFilter();
  } catch (e) {
    console.error("Error loading plots:", e);
  }
}

// Session filter for the figures gallery. "all" shows everything, "current"
// follows whichever session is active, "selected" shows the checked sessions.
function plotSessions() {
  const counts = new Map();
  state.plots.forEach((p) => counts.set(p.session, (counts.get(p.session) || 0) + 1));
  return [...counts.entries()]
    .sort(([a], [b]) => b.localeCompare(a, undefined, { numeric: true }))
    .map(([id, count]) => ({ id, count }));
}

function visiblePlots() {
  const { mode, sessions } = state.plotsFilter;
  if (mode === "current") return state.plots.filter((p) => p.session === state.currentSession);
  if (mode === "selected") return state.plots.filter((p) => sessions.includes(p.session));
  return state.plots;
}

export function setPlotsFilter(mode, sessions = state.plotsFilter.sessions) {
  const known = new Set(plotSessions().map((s) => s.id));
  state.plotsFilter = { mode, sessions: sessions.filter((id) => known.has(id)) };
  applyPlotsFilter();
}

export function applyPlotsFilter() {
  const sessions = plotSessions();
  const known = new Set(sessions.map((s) => s.id));
  const filter = state.plotsFilter;
  filter.sessions = filter.sessions.filter((id) => known.has(id));

  elements.plotsFilterCurrent.textContent = state.currentSession ? `· ${state.currentSession}` : "";
  elements.plotsFilterMenu.querySelectorAll("input[name=plots-filter-mode]").forEach((input) => {
    input.checked = input.value === filter.mode;
  });

  elements.plotsFilterSessions.replaceChildren(...sessions.map((s) => {
    const label = document.createElement("label");
    label.className = "plots-filter-option plots-filter-session";
    const box = document.createElement("input");
    box.type = "checkbox";
    box.value = s.id;
    box.checked = filter.sessions.includes(s.id);
    const name = document.createElement("span");
    name.textContent = s.id + (s.id === state.currentSession ? " (current)" : "");
    const count = document.createElement("span");
    count.className = "plots-filter-note";
    count.textContent = s.count;
    label.append(box, name, count);
    return label;
  }));
  if (!sessions.length) {
    const empty = document.createElement("div");
    empty.className = "plots-filter-empty";
    empty.textContent = "No sessions with figures";
    elements.plotsFilterSessions.replaceChildren(empty);
  }

  const shown = visiblePlots();
  elements.plotsFilterLabel.textContent = filter.mode === "current"
    ? `Current session${state.currentSession ? ` · ${state.currentSession}` : ""}`
    : filter.mode === "selected"
      ? (filter.sessions.length === 1 ? filter.sessions[0] : `${filter.sessions.length} sessions`)
      : "All sessions";
  elements.plotsCount.textContent = shown.length;
  renderPlotsGallery(shown, filter.mode !== "all" && state.plots.length > 0);
}

export function togglePlotsFilterMenu(open = elements.plotsFilterMenu.classList.contains("hidden")) {
  elements.plotsFilterMenu.classList.toggle("hidden", !open);
  elements.plotsFilterBtn.setAttribute("aria-expanded", String(open));
}

let plotsGallerySignature = null;
let currentGalleryPlots = [];

function createPlotCard(plot) {
  const card = document.createElement("div");
  card.className = "plot-card";
  card.dataset.plotKey = `${plot.url}:${plot.modified}`;

  const imgWrap = document.createElement("div");
  imgWrap.className = "plot-card-img-wrap";
  imgWrap.onclick = () => openLightbox(plot.url, plot.filename, currentGalleryPlots);

  const img = document.createElement("img");
  img.src = plot.url;
  img.alt = plot.filename;
  img.loading = "lazy";
  imgWrap.appendChild(img);

  const footer = document.createElement("div");
  footer.className = "plot-card-footer";

  const name = document.createElement("span");
  name.className = "plot-card-name";
  name.textContent = plot.filename;

  const time = document.createElement("span");
  time.textContent = new Date(plot.modified * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

  footer.append(name, time);
  card.append(imgWrap, footer);
  return card;
}

export function renderPlotsGallery(plots, filtered = false) {
  const list = plots || [];
  currentGalleryPlots = list;
  const signature = JSON.stringify({
    filtered,
    items: list.map((p) => `${p.url}:${p.modified}`),
  });
  if (signature === plotsGallerySignature) return;
  plotsGallerySignature = signature;

  if (!list.length) {
    elements.plotsGrid.innerHTML = filtered
      ? `<div class="empty-state">No figures match the selected sessions.</div>`
      : `<div class="empty-state">No figures yet. Ask the agent to probe the system and produce a plot.</div>`;
    return;
  }

  const existing = new Map();
  elements.plotsGrid.querySelectorAll(".plot-card[data-plot-key]").forEach((card) => {
    existing.set(card.dataset.plotKey, card);
  });
  const nodes = list.map((p) => existing.get(`${p.url}:${p.modified}`) || createPlotCard(p));
  elements.plotsGrid.replaceChildren(...nodes);
}

function showFolderPickerError(message = "") {
  elements.folderPickerError.textContent = message;
  elements.folderPickerError.classList.toggle("hidden", !message);
}

export async function browseFolders(path) {
  if (!path) return;
  showFolderPickerError();
  elements.folderBrowserPath.textContent = "Loading folders…";
  elements.folderList.innerHTML = "";
  try {
    const data = await apiJson(`/api/folders?path=${encodeURIComponent(path)}`);

    state.folderParent = data.parent;
    elements.newFolderInput.value = data.path;
    elements.folderBrowserPath.textContent = data.path;
    elements.btnFolderUp.disabled = !data.parent;

    if (!data.folders?.length) {
      elements.folderList.innerHTML = '<div class="folder-empty">No subfolders in this directory.</div>';
      return;
    }
    data.folders.forEach((folder) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "folder-entry";
      button.textContent = folder.name;
      button.addEventListener("click", () => browseFolders(folder.path));
      elements.folderList.appendChild(button);
    });
  } catch (error) {
    state.folderParent = null;
    elements.btnFolderUp.disabled = true;
    elements.folderBrowserPath.textContent = "Folder unavailable";
    showFolderPickerError(error.message);
  }
}

export function openFolderPicker(mode = "open") {
  state.folderPickerMode = mode;
  const opening = mode === "open";
  elements.folderModalTitle.textContent = opening
    ? "Open a workspace folder"
    : "Change workspace folder";
  elements.folderModalHelp.innerHTML = opening
    ? "Browse to an existing folder. Once opened, the agent will create and manage its files under <code>.nocturnomath/</code>."
    : "Choose another existing folder. The agent will start a fresh kernel and session using that workspace’s research environment.";
  elements.modalSubmit.textContent = opening ? "Open folder" : "Switch workspace";
  elements.folderModal.classList.remove("hidden");
  elements.newFolderInput.focus();
  browseFolders(state.workspace?.path || state.navigatorRoot || ".");
}

export function closeFolderPicker() {
  elements.folderModal.classList.add("hidden");
  showFolderPickerError();
}
