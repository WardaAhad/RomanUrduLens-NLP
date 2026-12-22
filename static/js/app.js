/* RomanUrduLens client-side JavaScript (vanilla, zero external dependencies). */

(function () {
  "use strict";

  function escapeHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function pct(val) {
    return (Number(val || 0) * 100).toFixed(1) + "%";
  }

  function renderProbBars(container, probMap) {
    if (!container || !probMap) return;
    const entries = Object.entries(probMap).sort((a, b) => b[1] - a[1]);
    container.innerHTML = entries
      .map(([label, val]) => {
        const width = Math.max(0, Math.min(100, Number(val) * 100));
        return `
          <div class="prob-row">
            <span class="prob-name">${escapeHtml(label)}</span>
            <div class="prob-track">
              <div class="prob-fill ${escapeHtml(label)}" style="width: ${width.toFixed(1)}%"></div>
            </div>
            <span class="prob-pct">${pct(val)}</span>
          </div>
        `;
      })
      .join("");
  }

  function renderCountBars(container, countMap) {
    if (!container || !countMap) return;
    const entries = Object.entries(countMap).sort((a, b) => b[1] - a[1]);
    const total = entries.reduce((acc, [, v]) => acc + Number(v), 0) || 1;
    container.innerHTML = entries
      .map(([label, count]) => {
        const share = (Number(count) / total) * 100;
        return `
          <div class="prob-row">
            <span class="prob-name">${escapeHtml(label)}</span>
            <div class="prob-track">
              <div class="prob-fill ${escapeHtml(label)}" style="width: ${share.toFixed(1)}%"></div>
            </div>
            <span class="prob-pct">${escapeHtml(count)}</span>
          </div>
        `;
      })
      .join("");
  }

  function renderHighlightedTokens(container, cleanedText, wordsList) {
    if (!container) return;
    const map = new Map();
    (wordsList || []).forEach((item) => {
      map.set(String(item.word || "").toLowerCase(), item);
    });
    const tokens = String(cleanedText || "").split(/\s+/).filter(Boolean);
    container.innerHTML = tokens
      .map((tok) => {
        const info = map.get(tok.toLowerCase());
        if (info && info.is_top) {
          const strong = Number(info.influence) >= 0.08;
          let cls = "tok-neu-strong";
          if (info.direction === "positive") cls = strong ? "tok-pos-strong" : "tok-pos-med";
          else if (info.direction === "negative") cls = strong ? "tok-neg-strong" : "tok-neg-med";
          const title = `Leave-one-out delta: ${(Number(info.influence) * 100).toFixed(1)} pp`;
          return `<span class="tok ${cls}" title="${escapeHtml(title)}">${escapeHtml(tok)}</span>`;
        }
        return `<span class="tok tok-plain">${escapeHtml(tok)}</span>`;
      })
      .join(" ");
  }

  /* =====================================================================
     PAGE 2 — ANALYZE COMMENT
     ===================================================================== */
  function initAnalyzePage() {
    const form = document.getElementById("analyze-form");
    if (!form) return;

    const textEl = document.getElementById("comment-input");
    const ctxEl = document.getElementById("context-input");
    const btn = document.getElementById("analyze-btn");
    const arenaBtn = document.getElementById("arena-btn");
    const whatIfBtn = document.getElementById("whatif-btn");
    const copyJsonBtn = document.getElementById("copy-json-btn");
    const errBox = document.getElementById("analyze-error");
    const resultSection = document.getElementById("analyze-results");
    let lastTopWord = "";
    let lastJsonText = "{}";

    // Pre-fill from query parameters (when clicking "Try in Analyzer" from Context Demo)
    const params = new URLSearchParams(window.location.search);
    const qText = params.get("text");
    const qCtx = params.get("context");
    if (qText) textEl.value = qText;
    if (qCtx) ctxEl.value = qCtx;

    // One-click example chips
    document.querySelectorAll("[data-example-text]").forEach((chip) => {
      chip.addEventListener("click", () => {
        textEl.value = chip.getAttribute("data-example-text") || "";
        ctxEl.value = chip.getAttribute("data-example-context") || "";
        textEl.focus();
      });
    });

    const clearBtn = document.getElementById("clear-btn");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        textEl.value = "";
        ctxEl.value = "";
        errBox.classList.add("hidden");
        resultSection.classList.add("hidden");
      });
    }

    async function runAnalysis() {
      errBox.classList.add("hidden");
      const text = textEl.value.trim();
      const context = ctxEl.value.trim();
      if (!text) {
        errBox.textContent = "Please enter a Roman Urdu comment to analyze.";
        errBox.classList.remove("hidden");
        resultSection.classList.add("hidden");
        return;
      }

      btn.disabled = true;
      const origHtml = btn.innerHTML;
      btn.innerHTML = `<span class="spinner"></span> Analyzing...`;

      try {
        const resp = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, context: context || null }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          errBox.textContent = data.error || "Prediction failed. Please try again.";
          errBox.classList.remove("hidden");
          resultSection.classList.add("hidden");
          return;
        }

        // Sentiment card
        const sLabel = document.getElementById("sent-label");
        sLabel.textContent = data.sentiment.label;
        sLabel.className = "pred-label";
        document.getElementById("sent-badge").innerHTML =
          `<span class="badge badge-${escapeHtml(data.sentiment.label)}">${escapeHtml(data.sentiment.label)}</span>`;
        document.getElementById("sent-conf").textContent =
          `Confidence: ${pct(data.sentiment.confidence)} · Model: ${data.model.sentiment}`;
        document.getElementById("sent-low-conf").classList.toggle("hidden", !data.low_confidence_sentiment);
        renderProbBars(document.getElementById("sent-probs"), data.sentiment.probabilities);

        // Emotion card
        document.getElementById("emo-label").textContent = data.emotion.label;
        document.getElementById("emo-badge").innerHTML =
          `<span class="badge badge-${escapeHtml(data.emotion.label)}">${escapeHtml(data.emotion.label)}</span>`;
        document.getElementById("emo-conf").textContent =
          `Confidence: ${pct(data.emotion.confidence)} · Model: ${data.model.emotion}`;
        document.getElementById("emo-low-conf").classList.toggle("hidden", !data.low_confidence_emotion);
        renderProbBars(document.getElementById("emo-probs"), data.emotion.probabilities);

        // Explainability (leave-one-word-out)
        renderHighlightedTokens(
          document.getElementById("highlight-output"),
          data.cleaned_text,
          data.important_words
        );
        const topWords = (data.important_words || []).filter((w) => w.is_top);
        const topWordsSummary = document.getElementById("top-words-summary");
        if (topWords.length > 0) {
          topWordsSummary.innerHTML = topWords
            .map(
              (w) =>
                `<code>${escapeHtml(w.word)}</code> (${(Number(w.influence) * 100).toFixed(1)} pp)`
            )
            .join(" · ");
          lastTopWord = String(topWords[0].word || "");
          if (whatIfBtn && lastTopWord) {
            whatIfBtn.textContent = `What-If: Remove "${lastTopWord}"`;
            whatIfBtn.classList.remove("hidden");
          }
        } else {
          topWordsSummary.textContent = "No single word strongly shifted the prediction probability.";
          lastTopWord = "";
          if (whatIfBtn) whatIfBtn.classList.add("hidden");
        }

        // Preprocessing Trace Lab
        const traceGrid = document.getElementById("trace-grid");
        if (traceGrid && Array.isArray(data.preprocessing_trace)) {
          traceGrid.innerHTML = data.preprocessing_trace
            .map((st) => `
              <div class="trace-item">
                <div class="trace-step">${escapeHtml(st.step)}</div>
                <div class="trace-out">${escapeHtml(st.output || "(empty)")}</div>
                ${st.changes ? `<div style="font-size:11px; color:var(--ink-muted); margin-top:4px;">${escapeHtml(st.changes)}</div>` : ""}
              </div>
            `)
            .join("");
        }

        // Developer JSON API Output Viewer
        lastJsonText = JSON.stringify(data, null, 2);
        const jsonOut = document.getElementById("json-output");
        if (jsonOut) jsonOut.textContent = lastJsonText;

        // Reply-only vs With-Context comparison
        const cmpCard = document.getElementById("context-compare-card");
        if (data.reply_only) {
          cmpCard.classList.remove("hidden");
          document.getElementById("cmp-context-text").textContent = data.context;
          document.getElementById("cmp-reply-text").textContent = data.text;
          document.getElementById("cmp-only-sent").innerHTML =
            `<span class="badge badge-${escapeHtml(data.reply_only.sentiment.label)}">${escapeHtml(data.reply_only.sentiment.label)}</span> (${pct(data.reply_only.sentiment.confidence)})`;
          document.getElementById("cmp-only-emo").innerHTML =
            `<span class="badge badge-${escapeHtml(data.reply_only.emotion.label)}">${escapeHtml(data.reply_only.emotion.label)}</span> (${pct(data.reply_only.emotion.confidence)})`;
          document.getElementById("cmp-ctx-sent").innerHTML =
            `<span class="badge badge-${escapeHtml(data.sentiment.label)}">${escapeHtml(data.sentiment.label)}</span> (${pct(data.sentiment.confidence)})`;
          document.getElementById("cmp-ctx-emo").innerHTML =
            `<span class="badge badge-${escapeHtml(data.emotion.label)}">${escapeHtml(data.emotion.label)}</span> (${pct(data.emotion.confidence)})`;

          const changed = data.context_changed_sentiment || data.context_changed_emotion;
          document.getElementById("cmp-with-box").classList.toggle("changed", changed);
          document.getElementById("cmp-change-note").textContent = changed
            ? "Adding context changed the predicted label."
            : "Predicted label stayed the same when context was added (note: sarcasm can still challenge models trained on single comments).";
        } else {
          cmpCard.classList.add("hidden");
        }

        resultSection.classList.remove("hidden");
        resultSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
      } catch (err) {
        errBox.textContent = "Network error while contacting the local Flask server.";
        errBox.classList.remove("hidden");
      } finally {
        btn.disabled = false;
        btn.innerHTML = origHtml;
      }
    }

    async function runArena() {
      const text = textEl.value.trim();
      const context = ctxEl.value.trim();
      if (!text) {
        errBox.textContent = "Please enter a Roman Urdu comment to compare models.";
        errBox.classList.remove("hidden");
        return;
      }
      if (resultSection.classList.contains("hidden")) {
        await runAnalysis();
      }
      const orig = arenaBtn.innerHTML;
      arenaBtn.disabled = true;
      arenaBtn.innerHTML = `<span class="spinner"></span> Comparing...`;
      try {
        const resp = await fetch("/api/compare", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, context: context || null }),
        });
        const data = await resp.json();
        if (!resp.ok) {
          errBox.textContent = data.error || "Model comparison failed.";
          errBox.classList.remove("hidden");
          return;
        }
        const renderRows = (rows) =>
          (rows || [])
            .map(
              (r) => `
              <tr>
                <td><strong>${escapeHtml(r.display_name || r.model_name)}</strong>${r.is_live ? ' <span class="badge badge-accent">Live ★</span>' : ""}</td>
                <td><span class="badge badge-${escapeHtml(r.label)}">${escapeHtml(r.label)}</span></td>
                <td class="num">${pct(r.confidence)}</td>
              </tr>`
            )
            .join("");
        document.getElementById("arena-sent-body").innerHTML = renderRows(data.sentiment);
        document.getElementById("arena-emo-body").innerHTML = renderRows(data.emotion);
        const arenaCard = document.getElementById("arena-card");
        arenaCard.classList.remove("hidden");
        arenaCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
      } finally {
        arenaBtn.disabled = false;
        arenaBtn.innerHTML = orig;
      }
    }

    if (arenaBtn) arenaBtn.addEventListener("click", runArena);

    if (whatIfBtn) {
      whatIfBtn.addEventListener("click", () => {
        if (!lastTopWord) return;
        const re = new RegExp(`\\b${lastTopWord.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "gi");
        textEl.value = textEl.value.replace(re, "").replace(/\s+/g, " ").trim();
        if (textEl.value) runAnalysis();
      });
    }

    if (copyJsonBtn) {
      copyJsonBtn.addEventListener("click", async (e) => {
        e.preventDefault();
        e.stopPropagation();
        try {
          await navigator.clipboard.writeText(lastJsonText);
          copyJsonBtn.textContent = "Copied!";
          setTimeout(() => (copyJsonBtn.textContent = "Copy JSON"), 1400);
        } catch (_err) {
          copyJsonBtn.textContent = "Select & Ctrl+C";
        }
      });
    }

    // Ctrl+Enter / Cmd+Enter shortcut
    [textEl, ctxEl].forEach((el) => {
      el.addEventListener("keydown", (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
          e.preventDefault();
          runAnalysis();
        }
      });
    });

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      runAnalysis();
    });

    if (qText) {
      runAnalysis();
    }
  }

  /* =====================================================================
     PAGE 4 — BULK CSV ANALYSIS
     ===================================================================== */
  function initBulkPage() {
    const form = document.getElementById("bulk-form");
    if (!form) return;

    const fileInput = document.getElementById("csv-file-input");
    const dropzone = document.getElementById("dropzone");
    const fileLabel = document.getElementById("selected-file-label");
    const colSelect = document.getElementById("text-col-select");
    const btn = document.getElementById("bulk-submit-btn");
    const errBox = document.getElementById("bulk-error");
    const progressWrap = document.getElementById("bulk-progress-wrap");
    const progressBar = document.getElementById("bulk-progress-bar");
    const progressLabel = document.getElementById("bulk-progress-label");
    const resultsWrap = document.getElementById("bulk-results");
    const downloadBtn = document.getElementById("download-csv-btn");

    let lastCsvContent = "";
    let lastFilename = "romanurdulens_results.csv";

    function detectColumnsFromFile(file) {
      errBox.classList.add("hidden");
      if (!file) return;
      if (!file.name.toLowerCase().endsWith(".csv")) {
        errBox.textContent = "Invalid file type. Please choose a UTF-8 .csv file.";
        errBox.classList.remove("hidden");
        fileLabel.textContent = "No file selected";
        colSelect.innerHTML = `<option value="">Auto-detect (text / comment / review)</option>`;
        return;
      }
      if (file.size > 5 * 1024 * 1024) {
        errBox.textContent = "File exceeds the 5 MB limit. Please upload a smaller CSV.";
        errBox.classList.remove("hidden");
        return;
      }
      fileLabel.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;

      // Read only first 8 KB to populate column picker dropdown cleanly
      const reader = new FileReader();
      reader.onload = function (ev) {
        const text = String(ev.target.result || "").replace(/^\uFEFF/, "");
        const firstLine = text.split(/\r?\n/)[0] || "";
        const cols = firstLine
          .split(",")
          .map((c) => c.trim().replace(/^"|"$/g, ""))
          .filter(Boolean);
        if (cols.length === 0) return;

        colSelect.innerHTML = cols
          .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
          .join("");

        const preferred = cols.find((c) =>
          ["text", "comment", "review", "message"].includes(c.toLowerCase())
        );
        if (preferred) colSelect.value = preferred;
      };
      reader.readAsText(file.slice(0, 8192), "utf-8");
    }

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
        fileInput.files = e.dataTransfer.files;
        detectColumnsFromFile(e.dataTransfer.files[0]);
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files.length > 0) {
        detectColumnsFromFile(fileInput.files[0]);
      }
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      errBox.classList.add("hidden");
      resultsWrap.classList.add("hidden");

      const file = fileInput.files && fileInput.files[0];
      if (!file) {
        errBox.textContent = "Please select a CSV file first.";
        errBox.classList.remove("hidden");
        return;
      }

      const fd = new FormData();
      fd.append("file", file);
      if (colSelect.value) {
        fd.append("text_column", colSelect.value);
      }

      btn.disabled = true;
      progressWrap.classList.remove("hidden");
      progressBar.style.width = "30%";
      progressLabel.textContent = "Uploading and validating CSV in memory...";

      const timer = setTimeout(() => {
        progressBar.style.width = "70%";
        progressLabel.textContent = "Running batch sentiment & emotion predictions...";
      }, 300);

      try {
        const resp = await fetch("/api/bulk", { method: "POST", body: fd });
        clearTimeout(timer);
        const data = await resp.json();
        if (!resp.ok) {
          progressWrap.classList.add("hidden");
          errBox.textContent = data.error || "Bulk CSV processing failed.";
          errBox.classList.remove("hidden");
          return;
        }

        progressBar.style.width = "100%";
        progressLabel.textContent = `Completed ${data.total_rows.toLocaleString()} rows.`;

        document.getElementById("bulk-total").textContent = data.total_rows.toLocaleString();
        document.getElementById("bulk-analyzed").textContent = data.analyzed_rows.toLocaleString();
        document.getElementById("bulk-skipped").textContent = data.skipped_empty_rows.toLocaleString();
        document.getElementById("bulk-avg-conf").textContent =
          `${pct(data.avg_sentiment_confidence)} / ${pct(data.avg_emotion_confidence)}`;

        renderCountBars(document.getElementById("bulk-sent-chart"), data.sentiment_distribution);
        renderCountBars(document.getElementById("bulk-emo-chart"), data.emotion_distribution);

        const tbody = document.getElementById("bulk-table-body");
        tbody.innerHTML = (data.preview_rows || [])
          .map((row) => {
            const sConf = row.sentiment_confidence == null ? "—" : pct(row.sentiment_confidence);
            const eConf = row.emotion_confidence == null ? "—" : pct(row.emotion_confidence);
            return `
              <tr>
                <td class="num">${row.row}</td>
                <td>${escapeHtml(row.text || "(empty)")}</td>
                <td><span class="badge badge-${escapeHtml(row.predicted_sentiment)}">${escapeHtml(row.predicted_sentiment)}</span></td>
                <td class="num">${sConf}</td>
                <td><span class="badge badge-${escapeHtml(row.predicted_emotion)}">${escapeHtml(row.predicted_emotion)}</span></td>
                <td class="num">${eConf}</td>
              </tr>
            `;
          })
          .join("");

        const truncNote = document.getElementById("bulk-truncated-note");
        truncNote.classList.toggle("hidden", !data.preview_truncated);

        lastCsvContent = data.csv_content || "";
        lastFilename = "analyzed_" + (data.filename || "results.csv");

        setTimeout(() => {
          progressWrap.classList.add("hidden");
        }, 400);
        resultsWrap.classList.remove("hidden");
      } catch (err) {
        clearTimeout(timer);
        progressWrap.classList.add("hidden");
        errBox.textContent = "Network error while processing CSV on the local Flask server.";
        errBox.classList.remove("hidden");
      } finally {
        btn.disabled = false;
      }
    });

    if (downloadBtn) {
      downloadBtn.addEventListener("click", () => {
        if (!lastCsvContent) return;
        const blob = new Blob([lastCsvContent], { type: "text/csv;charset=utf-8;" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = lastFilename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
      });
    }
  }

  function initThemeToggle() {
    const btn = document.getElementById("theme-toggle");
    const saved = localStorage.getItem("rul_theme") || "light";
    if (saved === "dark") {
      document.documentElement.setAttribute("data-theme", "dark");
      if (btn) btn.textContent = "Light";
    }
    if (!btn) return;
    btn.addEventListener("click", () => {
      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      if (isDark) {
        document.documentElement.removeAttribute("data-theme");
        localStorage.setItem("rul_theme", "light");
        btn.textContent = "Dark";
      } else {
        document.documentElement.setAttribute("data-theme", "dark");
        localStorage.setItem("rul_theme", "dark");
        btn.textContent = "Light";
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initThemeToggle();
    initAnalyzePage();
    initBulkPage();
  });
})();
