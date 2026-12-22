(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // Simulated listings. rescuer/photo/bio/health drive the allocator gate + cap.
  const PETS = [
    { name: "Kopi", kind: "Senior Dog", ageMo: 84, urgency: 91, fee: 0, photos: 1,
      bio: "Senior dog recovering after surgery, gentle and calm at home.", healthKnown: true, rescuer: "Rescuer A" },
    { name: "Milo", kind: "Senior Dog", ageMo: 72, urgency: 89, fee: 0, photos: 1,
      bio: "Shy rescue dog learning to trust again, vaccinated and calm.", healthKnown: true, rescuer: "Rescuer B" },
    { name: "Boba", kind: "Mixed Dog", ageMo: 36, urgency: 77, fee: 80, photos: 2,
      bio: "Gentle, house-trained mixed dog who loves quiet walks daily.", healthKnown: true, rescuer: "Rescuer E" },
    { name: "Mochi", kind: "Adult Dog", ageMo: 30, urgency: 64, fee: 60, photos: 3,
      bio: "Friendly adult dog, vaccinated, leash trained and ready for a family.", healthKnown: true, rescuer: "Rescuer F" },
    { name: "Luna", kind: "Adult Cat", ageMo: 48, urgency: 82, fee: 50, photos: 2,
      bio: "Calm sterilized cat, litter trained and affectionate with people.", healthKnown: true, rescuer: "Rescuer C" },
    { name: "Pico", kind: "Kitten", ageMo: 3, urgency: 68, fee: 30, photos: 0,
      bio: "Cute kitten.", healthKnown: false, rescuer: "Rescuer D" },
  ].sort((a, b) => b.urgency - a.urgency);

  // Boost queue (top 3)
  $("boost-queue-list").innerHTML = PETS.slice(0, 3).map((p) => `
    <li class="queue-item">
      <div><strong>${esc(p.name)} · ${esc(p.kind)} (${p.ageMo} mo)</strong>
      <span class="muted small">${p.photos} photo${p.photos === 1 ? "" : "s"} · RM ${p.fee}${p.urgency >= 75 ? " · sponsor match" : ""}</span></div>
      <span class="badge ${p.urgency >= 75 ? "badge-high" : "badge-med"}">${p.urgency.toFixed(1)}</span>
    </li>`).join("");

  // Tabs
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));
  function activateTab(tabId, scroll = false) {
    tabs.forEach((t) => {
      const sel = t.id === tabId;
      t.setAttribute("aria-selected", String(sel));
      t.tabIndex = sel ? 0 : -1;
    });
    panels.forEach((p) => { p.hidden = p.getAttribute("aria-labelledby") !== tabId; });
    if (scroll) $("workbench").scrollIntoView({ behavior: "smooth", block: "start" });
  }
  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateTab(tab.id));
    tab.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        const next = (idx + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
        tabs[next].focus(); activateTab(tabs[next].id);
      }
    });
  });
  $("btn-jump-scorer").addEventListener("click", () => activateTab("tab-scorer", true));
  $("btn-inspect-ledger").addEventListener("click", () => {
    $("pool-input").value = "25";
    renderAllocation(25, true);
    activateTab("tab-ledger", true);
    setTimeout(() => $("ledger-output").scrollIntoView({ behavior: "smooth", block: "center" }), 50);
  });

  // Quest receipt
  const btnQuest = $("btn-complete-quest");
  btnQuest.addEventListener("click", () => {
    $("quest-pre-state").hidden = true;
    $("quest-receipt-state").hidden = false;
    btnQuest.textContent = "Quest completed ✓";
    btnQuest.disabled = true;
  });
  $("btn-reset-quest").addEventListener("click", () => {
    $("quest-pre-state").hidden = false;
    $("quest-receipt-state").hidden = true;
    btnQuest.textContent = "Complete today’s quest";
    btnQuest.disabled = false;
  });

  // Real model: models/model_export.json (logreg intake + TF-IDF), 5s fallback
  const statusEl = $("model-status"), btnScore = $("btn-score-pet"), scoreOut = $("score-output");
  let MODEL = null;
  const sigmoid = (z) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  async function initModel() {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 5000);
    try {
      const res = await fetch("models/model_export.json", { signal: controller.signal });
      if (!res.ok) throw new Error("HTTP " + res.status);
      MODEL = await res.json();
      clearTimeout(timeoutId);
      statusEl.textContent = `Model ready · ${Object.keys(MODEL.tfidf_vocab).length} text terms (client-side)`;
      statusEl.className = "status-pill status-ready";
      btnScore.disabled = false;
      scoreOut.textContent = "Ready to score.";
    } catch (err) {
      clearTimeout(timeoutId);
      statusEl.textContent = "Model weights failed to load. Refresh or check connection.";
      statusEl.className = "status-pill status-error";
      scoreOut.textContent = "Inference unavailable.";
    }
  }
  initModel();

  const LEX = {
    pos: "love loving sweet friendly playful happy gentle adorable cute affectionate cuddly loyal smart healthy active cheerful manja comel sayang jinak aktif sihat",
    neg: "shy scared fearful aggressive sick injured weak blind deaf disabled senior old stray abandoned suffering pain cacat sakit tua takut garang",
    urgent: "urgent urgently asap immediately desperate emergency help please rescue foster adopt adoption segera tolong bantu",
    health: "vaccinated vaccine dewormed sterilized neutered spayed vet healthy treatment medicine vaksin ubat mandul",
    trained: "trained litter toilet leash obedient calm quiet independent pandai terlatih",
    story: "found rescued roadside drain market abandoned dumped owner moved died terbuang dijumpai pasar longkang",
  };
  function textNums(desc) {
    const words = desc.toLowerCase().match(/[a-z]+/g) || [];
    const n = Math.max(words.length, 1), wc = {};
    words.forEach((w) => { wc[w] = (wc[w] || 0) + 1; });
    const o = {};
    for (const k in LEX) o["sent_" + k] = LEX[k].split(" ").reduce((a, w) => a + (wc[w] || 0), 0) / n;
    o.sent_net = o.sent_pos - o.sent_neg;
    const letters = desc.replace(/[^A-Za-z]/g, "");
    o.exclaim_rate = (desc.split("!").length - 1) / n;
    o.question_rate = (desc.split("?").length - 1) / n;
    o.caps_ratio = letters ? letters.replace(/[^A-Z]/g, "").length / letters.length : 0;
    o.digit_rate = desc.replace(/[^0-9]/g, "").length / Math.max(desc.length, 1);
    o.nonascii_rate = [...desc].filter((c) => c.charCodeAt(0) > 127).length / Math.max(desc.length, 1);
    o.avg_word_len = words.reduce((a, w) => a + w.length, 0) / n;
    o.has_phone = /\d{3}[-\s]?\d{3,4}[-\s]?\d{4}/.test(desc) ? 1 : 0;
    o.has_url = /http|www\./i.test(desc) ? 1 : 0;
    o.line_breaks = Math.log1p((desc.match(/\n/g) || []).length);
    o.desc_missing = desc.trim() ? 0 : 1;
    return o;
  }
  function scorePet({ type, sterilized, age, photos, fee, desc }) {
    const cats = { Type: String(type), Sterilized: String(sterilized) };
    let z = MODEL.intercept;
    MODEL.cat_layout.forEach((c) => {
      const v = cats[c.col]; if (v === undefined) return;
      const i = c.categories.indexOf(v); if (i >= 0) z += c.coef[i];
    });
    const num = {
      Age: age, Quantity: 1, Fee: Math.log1p(fee), VideoAmt: 0, PhotoAmt: photos,
      desc_len: Math.log1p(desc.length),
      desc_words: Math.log1p(desc.split(/\s+/).filter(Boolean).length),
      name_present: 1, breed2_present: 0, color_count: 1,
      age_x_photo: Math.log1p(age) * photos, ...textNums(desc),
    };
    MODEL.num_cols.forEach((c, i) => {
      const v = num[c] ?? MODEL.num_median[i];
      z += MODEL.num_coef[i] * (v - MODEL.num_mean[i]) / MODEL.num_scale[i];
    });
    const toks = desc.toLowerCase().match(/\b\w\w+\b/g) || [], counts = {};
    toks.forEach((t, i) => {
      counts[t] = (counts[t] || 0) + 1;
      if (i + 1 < toks.length) { const b = t + " " + toks[i + 1]; counts[b] = (counts[b] || 0) + 1; }
    });
    let norm = 0; const terms = [];
    for (const t in counts) {
      const i = MODEL.tfidf_vocab[t]; if (i === undefined) continue;
      const v = (1 + Math.log(counts[t])) * MODEL.tfidf_idf[i];
      terms.push([i, v]); norm += v * v;
    }
    norm = Math.sqrt(norm) || 1;
    terms.forEach(([i, v]) => { z += MODEL.tfidf_coef[i] * v / norm; });
    return Math.round(100 * sigmoid(z));
  }
  const qualityWarning = $("quality-gate-warning");
  function updateQualityGate() {
    const form = $("pet-scorer-form");
    const photos = Number(new FormData(form).get("photos") || 0);
    const desc = String(new FormData(form).get("description") || "").trim();
    const issues = [];
    if (photos < 1) issues.push("add at least 1 photo");
    if (desc.length < 30) issues.push(`write a description of at least 30 characters (currently ${desc.length})`);
    qualityWarning.hidden = issues.length === 0;
    qualityWarning.textContent = issues.length
      ? `Quality gate warning: this listing would be blocked from sponsor allocation — please ${issues.join(" and ")}.`
      : "";
    return issues.length === 0;
  }
  $("pet-scorer-form").addEventListener("input", updateQualityGate);
  updateQualityGate();
  $("pet-scorer-form").addEventListener("submit", (e) => {
    e.preventDefault();
    if (!MODEL) { scoreOut.textContent = "Model still loading…"; return; }
    const d = Object.fromEntries(new FormData(e.target));
    const urg = scorePet({
      type: d.type, sterilized: d.sterilized,
      age: Number(d.age) || 0, photos: Number(d.photos) || 0,
      fee: Number(d.fee) || 0, desc: String(d.description || ""),
    });
    const label = urg >= 75 ? "Likely to wait — feature first, sponsor match eligible."
      : urg >= 50 ? "Moderate wait risk." : "Likely adopted sooner.";
    scoreOut.textContent = `Urgency ${urg}/100 — ${label}` + (updateQualityGate() ? " Quality gate passed." : " Quality gate blocked: see warning above.");
  });

  // Allocator: gate + urgency-weighted 90% direct + 20% per-rescuer cap
  function allocate(pool) {
    const eligible = PETS.filter((p) => p.photos >= 1 && p.bio.trim().length >= 30 && p.healthKnown);
    const blocked = PETS.filter((p) => !eligible.includes(p));
    const direct = pool * 0.90, ops = pool * 0.05, reserve = pool * 0.05;
    const cap = pool * 0.20;
    const totalUrg = eligible.reduce((a, p) => a + p.urgency, 0) || 1;
    const perRescuer = {}, rows = [];
    let remaining = direct;
    // Two passes so cap overflow redistributes to uncapped rescuers.
    for (let pass = 0; pass < 3 && remaining > 0.005; pass++) {
      const open = eligible.filter((p) => (perRescuer[p.rescuer] || 0) < cap - 0.005);
      if (!open.length) break;
      const openUrg = open.reduce((a, p) => a + p.urgency, 0) || 1;
      const budget = remaining;
      open.forEach((p) => {
        const want = budget * p.urgency / openUrg;
        const room = cap - (perRescuer[p.rescuer] || 0);
        const amt = Math.max(0, Math.min(want, room, remaining));
        if (amt <= 0.005) return;
        perRescuer[p.rescuer] = (perRescuer[p.rescuer] || 0) + amt;
        remaining -= amt;
        const row = rows.find((r) => r.name === p.name);
        if (row) row.amt += amt;
        else rows.push({ name: p.name, rescuer: p.rescuer, urgency: p.urgency, amt });
      });
    }
    return { rows: rows.sort((a, b) => b.urgency - a.urgency), blocked, direct, ops, reserve, cap, unallocated: remaining };
  }
  function renderAllocation(pool, highlight = false) {
    if (!(pool > 0)) return;
    const r = allocate(pool);
    const lines = r.rows.map((x) =>
      `<p>SANDBOX · <strong>${esc(x.name)}</strong> (${esc(x.rescuer)}) · urgency ${x.urgency}` +
      `${x.urgency >= 75 ? " · sponsor match" : ""} · <strong>RM ${x.amt.toFixed(2)}</strong></p>`);
    if (r.blocked.length) {
      lines.push(`<p class="muted">Gate blocked: ${r.blocked.map((p) => esc(p.name)).join(", ")} (needs photo + 30-char bio + known health).</p>`);
    }
    lines.push(`<p class="muted">Pool RM ${pool.toFixed(2)} = 90% direct RM ${r.direct.toFixed(2)} · 5% ops RM ${r.ops.toFixed(2)} · 5% reserve RM ${r.reserve.toFixed(2)} · per-rescuer cap RM ${r.cap.toFixed(2)}` +
      (r.unallocated > 0.005 ? ` · unallocated (cap) RM ${r.unallocated.toFixed(2)}` : "") + `</p>`);
    if (highlight) lines.unshift(`<p class="ledger-highlight-title"><strong>Quest receipt · RM ${pool.toFixed(2)} simulated match</strong></p>`);
    const out = $("ledger-output");
    out.innerHTML = lines.join("");
    out.classList.toggle("ledger-highlight", highlight);
  }
  $("allocator-form").addEventListener("submit", (e) => {
    e.preventDefault();
    renderAllocation(Number($("pool-input").value || 0), false);
  });
  $("btn-reset-ledger").addEventListener("click", () => {
    const out = $("ledger-output");
    out.classList.remove("ledger-highlight");
    out.textContent = "No allocations yet. Enter a pool in RM and run the allocator to generate a receipt.";
  });

  // Synthetic donor-intent controls
  function updateDonorIntent() {
    const mins = Number($("di-mins").value);
    $("di-mins-val").textContent = String(mins);
    const ask = 10 + ($("di-returning").checked ? 5 : 0) + (mins >= 4 ? 10 : 0);
    $("di-ask").textContent = `RM ${ask}`;
    $("di-unlock").textContent = $("di-sponsor").checked ? "2× Active" : "Standard (1×)";
    $("di-risk").textContent = mins < 2 ? "Review (0.35)" : "Low (0.08)";
  }
  ["di-returning", "di-sponsor", "di-mins"].forEach((id) =>
    $(id).addEventListener("input", updateDonorIntent));
  updateDonorIntent();

  // Demo video captions: off by default, toggle underneath controls WebVTT track
  const video = $("pawpulse-video");
  const captionToggle = $("caption-toggle");
  if (video && captionToggle) {
    const setCaptions = (on) => {
      const track = video.textTracks && video.textTracks[0];
      if (track) track.mode = on ? "showing" : "hidden";
      captionToggle.setAttribute("aria-pressed", String(on));
      captionToggle.textContent = on ? "Captions: On" : "Captions: Off";
    };
    setCaptions(false);
    video.addEventListener("loadedmetadata", () => setCaptions(false));
    captionToggle.addEventListener("click", () => {
      const track = video.textTracks && video.textTracks[0];
      setCaptions(!(track && track.mode === "showing"));
    });
  }
})();
