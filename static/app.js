"use strict";

const state = {
  user: null,
  health: null,
  activeView: "chat",
  messages: [],
  publicDocs: [],
  adminDocs: [],
  busyChat: false,
};

const el = (id) => document.getElementById(id);

const LANG_LABELS = {
  en: "English",
  kn: "Kannada",
  hi: "Hindi",
};

async function api(url, options = {}) {
  const res = await fetch(url, {
    credentials: "same-origin",
    ...options,
  });
  let data = null;
  const contentType = res.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    data = await res.json();
  }
  if (!res.ok) {
    const detail = (data && data.detail) || `Request failed (${res.status})`;
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return data;
}

function showElement(node, show) {
  node.classList.toggle("hidden", !show);
}

async function refreshHealth() {
  try {
    state.health = await api("/api/health");
    const banner = el("config-banner");
    const text = el("config-banner-text");
    if (state.health.pending_documents > 0) {
      text.textContent =
        `${state.health.pending_documents} document(s) are awaiting embedding indexing. Open Document Admin and click "Reindex pending documents".`;
      showElement(banner, true);
    } else {
      showElement(banner, false);
    }
  } catch {
    // Ignore transient health errors
  }
}

function updateTopbar() {
  const loggedIn = Boolean(state.user);
  showElement(el("main-nav"), loggedIn);
  showElement(el("topbar-user"), loggedIn);

  if (!loggedIn) {
    showElement(el("nav-admin-btn"), false);
    return;
  }

  const isAdmin = state.user.role === "admin";
  showElement(el("nav-admin-btn"), isAdmin);
  const roleLabel = isAdmin ? "Admin Staff" : "Student / Parent";
  el("user-display").textContent = `${state.user.name} (${roleLabel})`;
}

function switchView(view) {
  if (!state.user) {
    showElement(el("auth-view"), true);
    showElement(el("chat-view"), false);
    showElement(el("admin-view"), false);
    triggerScrollReveals();
    return;
  }

  if (view === "admin" && state.user.role !== "admin") {
    view = "chat";
  }

  state.activeView = view;
  showElement(el("auth-view"), false);
  showElement(el("chat-view"), view === "chat");
  showElement(el("admin-view"), view === "admin");

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === view);
  });

  if (view === "admin") {
    loadAdminDocuments();
  } else {
    loadPublicDocuments();
  }
  triggerScrollReveals();
}

/* ---------------- Auth ---------------- */

function setupAuth() {
  document.querySelectorAll(".auth-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const mode = tab.dataset.authMode;
      document.querySelectorAll(".auth-tab").forEach((t) => t.classList.toggle("active", t === tab));
      showElement(el("login-form"), mode === "login");
      showElement(el("register-form"), mode === "register");
      showElement(el("auth-error"), false);
      showElement(el("reg-error"), false);
    });
  });

  document.querySelectorAll(".demo-fill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelector('.auth-tab[data-auth-mode="login"]').click();
      el("login-email").value = btn.dataset.email;
      el("login-password").value = btn.dataset.pw;
    });
  });

  el("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errBox = el("auth-error");
    showElement(errBox, false);
    try {
      const res = await api("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          email: el("login-email").value.trim(),
          password: el("login-password").value,
        }),
      });
      await onSignedIn(res.user);
    } catch (err) {
      errBox.textContent = err.message;
      showElement(errBox, true);
    }
  });

  el("register-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errBox = el("reg-error");
    showElement(errBox, false);
    try {
      const res = await api("/api/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: el("reg-name").value.trim(),
          email: el("reg-email").value.trim(),
          password: el("reg-password").value,
        }),
      });
      await onSignedIn(res.user);
    } catch (err) {
      errBox.textContent = err.message;
      showElement(errBox, true);
    }
  });

  el("logout-btn").addEventListener("click", async () => {
    await api("/api/auth/logout", { method: "POST" });
    state.user = null;
    state.messages = [];
    updateTopbar();
    switchView("auth");
  });
}

async function onSignedIn(user) {
  state.user = user;
  updateTopbar();
  await Promise.all([refreshHealth(), loadPublicDocuments(), loadChatHistory()]);
  switchView("chat");
}

/* ---------------- Chat ---------------- */

async function loadPublicDocuments() {
  try {
    const res = await api("/api/documents/summary");
    state.publicDocs = res.documents || [];
    renderSidebarDocs();
  } catch {
    // Ignore
  }
}

function renderSidebarDocs() {
  const list = el("sidebar-doc-list");
  list.innerHTML = "";
  if (!state.publicDocs.length) {
    const li = document.createElement("li");
    li.className = "doc-ref-meta";
    li.textContent = "No documents indexed yet.";
    list.appendChild(li);
    return;
  }

  for (const doc of state.publicDocs) {
    const li = document.createElement("li");
    li.className = "doc-ref-item";

    const link = document.createElement("a");
    link.className = "doc-ref-title";
    link.href = `/api/documents/${doc.id}/file`;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = doc.title;

    const meta = document.createElement("div");
    meta.className = "doc-ref-meta";
    const statusLabel = doc.status === "indexed" ? "Indexed" : doc.status;
    meta.textContent = `${doc.category} · ${doc.page_count} pages · ${statusLabel}`;

    li.appendChild(link);
    li.appendChild(meta);
    list.appendChild(li);
  }
}

async function loadChatHistory() {
  const res = await api("/api/chat/history");
  state.messages = res.messages || [];
  renderMessages();
}

function renderMessages() {
  const container = el("chat-messages");
  container.innerHTML = "";

  if (!state.messages.length) {
    const empty = document.createElement("div");
    empty.className = "empty-thread";
    const h2 = document.createElement("h2");
    h2.textContent = "Ask a question from official college records";
    const p = document.createElement("p");
    p.textContent =
      "Ask about admissions, fee schedules, examination rules, circulars, or campus placements in English, Kannada, or Hindi. Every factual answer cites its exact source document and page number.";
    empty.appendChild(h2);
    empty.appendChild(p);
    container.appendChild(empty);
    return;
  }

  for (const msg of state.messages) {
    const block = document.createElement("article");
    if (msg.role === "user") {
      block.className = "msg-block msg-user";
    } else {
      block.className = msg.grounded ? "msg-block msg-assistant" : "msg-block msg-assistant msg-refusal";
    }

    const roleLine = document.createElement("div");
    roleLine.className = "msg-role-line";

    const roleLabel = document.createElement("span");
    roleLabel.textContent = msg.role === "user" ? "Question" : "UniGuide Answer";

    const langTag = document.createElement("span");
    langTag.className = "msg-lang-tag";
    langTag.textContent = LANG_LABELS[msg.language] || msg.language || "English";

    roleLine.appendChild(roleLabel);
    roleLine.appendChild(langTag);
    block.appendChild(roleLine);

    const body = document.createElement("div");
    body.className = "msg-body";
    body.textContent = msg.content;
    block.appendChild(body);

    if (msg.role === "assistant") {
      if (msg.grounded && Array.isArray(msg.citations) && msg.citations.length > 0) {
        const citSection = document.createElement("div");
        citSection.className = "citations-section";

        const citHead = document.createElement("div");
        citHead.className = "citations-heading";
        citHead.textContent = "Sources & Page Citations";
        citSection.appendChild(citHead);

        const ul = document.createElement("ul");
        ul.className = "citation-list";

        for (const cit of msg.citations) {
          const li = document.createElement("li");
          li.className = "citation-row";

          const header = document.createElement("div");
          header.className = "citation-header";

          const sourceSpan = document.createElement("span");
          sourceSpan.className = "citation-source";
          sourceSpan.textContent = `${cit.doc_title} (${cit.doc_name})`;

          const pageSpan = document.createElement("span");
          pageSpan.className = "citation-page";
          pageSpan.textContent = `Page ${cit.page_number}`;

          header.appendChild(sourceSpan);
          header.appendChild(pageSpan);
          li.appendChild(header);

          if (cit.quote) {
            const quoteDiv = document.createElement("div");
            quoteDiv.className = "citation-quote";
            quoteDiv.textContent = `"${cit.quote}"`;
            li.appendChild(quoteDiv);
          }

          const actions = document.createElement("div");
          actions.className = "citation-actions";

          const pdfLink = document.createElement("a");
          pdfLink.className = "btn-link";
          pdfLink.href = `/api/documents/${cit.document_id}/file#page=${cit.page_number}`;
          pdfLink.target = "_blank";
          pdfLink.rel = "noopener";
          pdfLink.textContent = `Open source (p. ${cit.page_number})`;
          actions.appendChild(pdfLink);

          if (cit.excerpt) {
            const excerptDiv = document.createElement("div");
            excerptDiv.className = "citation-excerpt hidden";
            excerptDiv.textContent = cit.excerpt;

            const toggleBtn = document.createElement("button");
            toggleBtn.type = "button";
            toggleBtn.className = "btn-link";
            toggleBtn.textContent = "View full passage";
            toggleBtn.addEventListener("click", () => {
              const hidden = excerptDiv.classList.toggle("hidden");
              toggleBtn.textContent = hidden ? "View full passage" : "Hide passage";
            });

            actions.appendChild(toggleBtn);
            li.appendChild(actions);
            li.appendChild(excerptDiv);
          } else {
            li.appendChild(actions);
          }

          ul.appendChild(li);
        }

        citSection.appendChild(ul);
        block.appendChild(citSection);
      } else if (!msg.grounded) {
        const note = document.createElement("div");
        note.className = "refusal-note";
        note.textContent =
          "No supporting passage found in the indexed college documents. No external knowledge was used.";
        block.appendChild(note);
      }
    }

    container.appendChild(block);
  }

  container.scrollTop = container.scrollHeight;
}

async function submitQuestion(questionText) {
  if (state.busyChat) return;
  const trimmed = questionText.trim();
  if (!trimmed) return;

  state.busyChat = true;
  const submitBtn = el("chat-submit-btn");
  const statusEl = el("chat-status");
  submitBtn.disabled = true;
  statusEl.textContent = "Searching indexed documents and verifying citations...";

  try {
    const res = await api("/api/chat/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: trimmed }),
    });
    state.messages.push(res.user_message, res.assistant_message);
    el("chat-input").value = "";
    statusEl.textContent = "";
    renderMessages();
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  } finally {
    state.busyChat = false;
    submitBtn.disabled = false;
  }
}

function setupChat() {
  el("chat-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    await submitQuestion(el("chat-input").value);
  });

  el("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      el("chat-form").requestSubmit();
    }
  });

  document.querySelectorAll(".sample-query-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      el("chat-input").value = btn.dataset.query;
      await submitQuestion(btn.dataset.query);
    });
  });

  el("clear-chat-btn").addEventListener("click", async () => {
    await api("/api/chat/history", { method: "DELETE" });
    state.messages = [];
    renderMessages();
  });
}

/* ---------------- Admin ---------------- */

async function loadAdminDocuments() {
  try {
    const res = await api("/api/admin/documents");
    state.adminDocs = res.documents || [];
    renderAdminTable();
  } catch (err) {
    const statusBox = el("upload-status");
    statusBox.textContent = err.message;
    statusBox.classList.add("error");
    showElement(statusBox, true);
  }
}

function renderAdminTable() {
  const tbody = el("admin-doc-tbody");
  tbody.innerHTML = "";

  const indexedCount = state.adminDocs.filter((d) => d.status === "indexed").length;
  const totalChunks = state.adminDocs.reduce((acc, d) => acc + (d.chunk_count || 0), 0);
  el("library-summary").textContent =
    `${state.adminDocs.length} documents · ${indexedCount} indexed · ${totalChunks} searchable chunks`;

  for (const doc of state.adminDocs) {
    const tr = document.createElement("tr");

    // Document column
    const tdDoc = document.createElement("td");
    const titleDiv = document.createElement("div");
    titleDiv.style.fontWeight = "500";
    titleDiv.textContent = doc.title;
    const fileDiv = document.createElement("div");
    fileDiv.className = "doc-filename";
    fileDiv.textContent = doc.filename;
    tdDoc.appendChild(titleDiv);
    tdDoc.appendChild(fileDiv);

    // Category
    const tdCat = document.createElement("td");
    tdCat.textContent = doc.category;

    // Pages
    const tdPages = document.createElement("td");
    tdPages.textContent = String(doc.page_count || 0);

    // Chunks
    const tdChunks = document.createElement("td");
    tdChunks.textContent = String(doc.chunk_count || 0);

    // Status
    const tdStatus = document.createElement("td");
    const statusSpan = document.createElement("span");
    statusSpan.className = `status-text status-${doc.status}`;
    statusSpan.textContent = doc.status;
    tdStatus.appendChild(statusSpan);
    if (doc.error_message) {
      const errDiv = document.createElement("div");
      errDiv.className = "doc-error-detail";
      errDiv.textContent = doc.error_message;
      tdStatus.appendChild(errDiv);
    }

    // Origin
    const tdOrigin = document.createElement("td");
    tdOrigin.textContent = doc.is_seeded ? "Seeded" : (doc.uploaded_by_name || "Admin upload");

    // Actions
    const tdActions = document.createElement("td");
    const actionsDiv = document.createElement("div");
    actionsDiv.className = "table-actions";

    const viewLink = document.createElement("a");
    viewLink.className = "btn-link";
    viewLink.href = `/api/documents/${doc.id}/file`;
    viewLink.target = "_blank";
    viewLink.rel = "noopener";
    viewLink.textContent = "View";

    const reindexBtn = document.createElement("button");
    reindexBtn.type = "button";
    reindexBtn.className = "btn-link";
    reindexBtn.textContent = "Reindex";
    reindexBtn.addEventListener("click", async () => {
      reindexBtn.disabled = true;
      reindexBtn.textContent = "Indexing...";
      try {
        await api(`/api/admin/documents/${doc.id}/reindex`, { method: "POST" });
        await Promise.all([loadAdminDocuments(), loadPublicDocuments(), refreshHealth()]);
      } finally {
        reindexBtn.disabled = false;
      }
    });

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn-danger-link";
    delBtn.textContent = "Remove";
    delBtn.addEventListener("click", async () => {
      if (!confirm(`Remove "${doc.title}" from the document library and index?`)) return;
      await api(`/api/admin/documents/${doc.id}`, { method: "DELETE" });
      await Promise.all([loadAdminDocuments(), loadPublicDocuments(), refreshHealth()]);
    });

    actionsDiv.appendChild(viewLink);
    actionsDiv.appendChild(reindexBtn);
    actionsDiv.appendChild(delBtn);
    tdActions.appendChild(actionsDiv);

    tr.append(tdDoc, tdCat, tdPages, tdChunks, tdStatus, tdOrigin, tdActions);
    tbody.appendChild(tr);
  }
}

function setupAdmin() {
  el("upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = el("upload-file");
    const file = fileInput.files[0];
    if (!file) return;

    const statusBox = el("upload-status");
    const submitBtn = el("upload-submit-btn");
    statusBox.classList.remove("error");
    statusBox.textContent = `Uploading "${file.name}", extracting pages, chunking, and embedding...`;
    showElement(statusBox, true);
    submitBtn.disabled = true;

    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("title", el("upload-title").value.trim());
      formData.append("category", el("upload-category").value);

      const res = await api("/api/admin/documents/upload", {
        method: "POST",
        body: formData,
      });

      const doc = res.document;
      if (doc.status === "indexed") {
        statusBox.textContent =
          `Indexed "${doc.title}" (${doc.page_count} pages, ${doc.chunk_count} chunks) into searchable vector index.`;
      } else {
        statusBox.textContent =
          `Uploaded "${doc.title}" with status "${doc.status}". ${doc.error_message || ""}`;
      }
      el("upload-form").reset();
      await Promise.all([loadAdminDocuments(), loadPublicDocuments(), refreshHealth()]);
    } catch (err) {
      statusBox.textContent = `Upload failed: ${err.message}`;
      statusBox.classList.add("error");
    } finally {
      submitBtn.disabled = false;
    }
  });

  el("reindex-pending-btn").addEventListener("click", async () => {
    const btn = el("reindex-pending-btn");
    const statusBox = el("upload-status");
    btn.disabled = true;
    statusBox.classList.remove("error");
    statusBox.textContent = "Reindexing pending documents...";
    showElement(statusBox, true);
    try {
      const res = await api("/api/admin/documents/reindex-pending", { method: "POST" });
      statusBox.textContent = `Reindex complete. Processed ${res.updated_count} pending document(s).`;
      await Promise.all([loadAdminDocuments(), loadPublicDocuments(), refreshHealth()]);
    } catch (err) {
      statusBox.textContent = `Reindex error: ${err.message}`;
      statusBox.classList.add("error");
    } finally {
      btn.disabled = false;
    }
  });
}

/* ---------------- Motion & Scroll Effects ---------------- */

function triggerScrollReveals() {
  const nodes = document.querySelectorAll(".reveal-on-scroll");
  if (!nodes.length) return;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduced || typeof IntersectionObserver === "undefined") {
    nodes.forEach((n) => n.classList.add("is-visible"));
    return;
  }
  nodes.forEach((node) => {
    const rect = node.getBoundingClientRect();
    if (rect.top < window.innerHeight + 60) {
      node.classList.add("is-visible");
    }
  });
}

function setupMotion() {
  const nodes = document.querySelectorAll(".reveal-on-scroll");
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduced || typeof IntersectionObserver === "undefined") {
    nodes.forEach((n) => n.classList.add("is-visible"));
    return;
  }

  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target);
        }
      }
    },
    { threshold: 0.08 }
  );
  nodes.forEach((n) => observer.observe(n));

  const secondaryMarquee = el("scroll-marquee-secondary");
  if (secondaryMarquee) {
    let ticking = false;
    window.addEventListener(
      "scroll",
      () => {
        if (ticking) return;
        ticking = true;
        window.requestAnimationFrame(() => {
          const offset = Math.min(window.scrollY * 0.25, 220);
          secondaryMarquee.style.transform = `translate3d(-${offset}px, 0, 0)`;
          ticking = false;
        });
      },
      { passive: true }
    );
  }
}

/* ---------------- Bootstrap ---------------- */

function setupNavigation() {
  document.querySelectorAll(".nav-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      switchView(tab.dataset.view);
    });
  });
}

async function init() {
  setupNavigation();
  setupAuth();
  setupChat();
  setupAdmin();
  setupMotion();

  await refreshHealth();
  try {
    const res = await api("/api/auth/me");
    await onSignedIn(res.user);
  } catch {
    updateTopbar();
    switchView("auth");
  }
}

init();
