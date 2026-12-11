let DATA = null;

const PRESETS = {
  default: {
    collegeGPA: 74.0, perc10: 80.0, perc12: 76.0, quant: 560, logical: 530,
    english: 520, coding: 480, domain: 0.65, tier: "2", cityTier: "1",
    branch: "CS", degree: "UG", gender: "1",
    consc: 0.0, agree: 0.0, extra: 0.0, neuro: 0.0, openn: 0.0,
  },
  elite: {
    collegeGPA: 83.0, perc10: 90.0, perc12: 88.0, quant: 710, logical: 640,
    english: 630, coding: 650, domain: 0.85, tier: "1", cityTier: "1",
    branch: "CS", degree: "UG", gender: "1",
    consc: 0.6, agree: 0.3, extra: 0.2, neuro: -0.5, openn: 0.4,
  },
  under: {
    collegeGPA: 64.0, perc10: 66.0, perc12: 63.0, quant: 380, logical: 400,
    english: 410, coding: 310, domain: 0.35, tier: "2", cityTier: "0",
    branch: "ME", degree: "UG", gender: "1",
    consc: -0.3, agree: 0.0, extra: 0.0, neuro: 0.3, openn: -0.2,
  },
};

const els = {
  collegeGPA: document.getElementById("collegeGPA"),
  perc10: document.getElementById("perc10"),
  perc12: document.getElementById("perc12"),
  quant: document.getElementById("quant"),
  logical: document.getElementById("logical"),
  english: document.getElementById("english"),
  coding: document.getElementById("coding"),
  domain: document.getElementById("domain"),
  tier: document.getElementById("tier"),
  cityTier: document.getElementById("cityTier"),
  branch: document.getElementById("branch"),
  degree: document.getElementById("degree"),
  gender: document.getElementById("gender"),
  consc: document.getElementById("consc"),
  agree: document.getElementById("agree"),
  extra: document.getElementById("extra"),
  neuro: document.getElementById("neuro"),
  openn: document.getElementById("openn"),
};

function syncOutputs() {
  document.getElementById("out-collegeGPA").textContent = `${parseFloat(els.collegeGPA.value).toFixed(1)}%`;
  document.getElementById("out-perc10").textContent = `${parseFloat(els.perc10.value).toFixed(1)}%`;
  document.getElementById("out-perc12").textContent = `${parseFloat(els.perc12.value).toFixed(1)}%`;
  document.getElementById("out-quant").textContent = els.quant.value;
  document.getElementById("out-logical").textContent = els.logical.value;
  document.getElementById("out-english").textContent = els.english.value;
  document.getElementById("out-coding").textContent = els.coding.value;
  document.getElementById("out-domain").textContent = parseFloat(els.domain.value).toFixed(2);
  document.getElementById("out-consc").textContent = parseFloat(els.consc.value).toFixed(1);
  document.getElementById("out-agree").textContent = parseFloat(els.agree.value).toFixed(1);
  document.getElementById("out-extra").textContent = parseFloat(els.extra.value).toFixed(1);
  document.getElementById("out-neuro").textContent = parseFloat(els.neuro.value).toFixed(1);
  document.getElementById("out-openn").textContent = parseFloat(els.openn.value).toFixed(1);
}

function buildFeatureVector() {
  const m = DATA.model;
  const row = {};
  for (const col of m.columns) {
    row[col] = m.medians[col] ?? 0.0;
  }
  const optCols = [
    "ElectronicsAndSemicon", "ComputerScience", "MechanicalEngg",
    "ElectricalEngg", "TelecomEngg", "CivilEngg",
    "Spec_Civil", "Spec_ECE_Telecom", "Spec_Electrical", "Spec_Mechanical", "Spec_Other",
  ];
  for (const c of optCols) {
    if (c in row) row[c] = 0.0;
  }

  const branch = els.branch.value;
  Object.assign(row, {
    "10percentage": parseFloat(els.perc10.value),
    "12percentage": parseFloat(els.perc12.value),
    "collegeGPA": parseFloat(els.collegeGPA.value),
    "CollegeTier": parseFloat(els.tier.value),
    "CollegeCityTier": parseFloat(els.cityTier.value),
    "English": parseFloat(els.english.value),
    "Logical": parseFloat(els.logical.value),
    "Quant": parseFloat(els.quant.value),
    "Domain": parseFloat(els.domain.value),
    "ComputerProgramming": parseFloat(els.coding.value),
    "conscientiousness": parseFloat(els.consc.value),
    "agreeableness": parseFloat(els.agree.value),
    "extraversion": parseFloat(els.extra.value),
    "nueroticism": parseFloat(els.neuro.value),
    "openess_to_experience": parseFloat(els.openn.value),
    "attempted_Domain": 1,
    "attempted_ComputerProgramming": 1,
    "Gender_m": parseFloat(els.gender.value),
    "Degree_Postgrad (M.Tech/MCA/MSc)": els.degree.value === "PG" ? 1 : 0,
    "Spec_ECE_Telecom": branch === "ECE" ? 1 : 0,
    "Spec_Electrical": branch === "EE" ? 1 : 0,
    "Spec_Mechanical": branch === "ME" ? 1 : 0,
    "Spec_Civil": branch === "CE" ? 1 : 0,
  });
  return row;
}

function predictProbability(row) {
  const m = DATA.model;
  let logit = m.intercept;
  const contribs = [];
  for (let i = 0; i < m.columns.length; i++) {
    const col = m.columns[i];
    const z = (row[col] - m.scaler_mean[i]) / m.scaler_scale[i];
    const c = m.coef[i] * z;
    logit += c;
    contribs.push({ col, val: c });
  }
  const prob = 1.0 / (1.0 + Math.exp(-logit));
  return { prob, contribs };
}

function quantileSorted(arr, q) {
  const pos = (arr.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (arr[base + 1] !== undefined) {
    return arr[base] + rest * (arr[base + 1] - arr[base]);
  }
  return arr[base];
}

function computeNearestPeers() {
  const ps = DATA.peer_stats;
  const cand = [
    (parseFloat(els.collegeGPA.value) - ps.means[0]) / ps.stds[0],
    (parseFloat(els.quant.value) - ps.means[1]) / ps.stds[1],
    (parseFloat(els.logical.value) - ps.means[2]) / ps.stds[2],
    (parseFloat(els.english.value) - ps.means[3]) / ps.stds[3],
  ];
  const scored = ps.rows.map((r) => {
    const d0 = (r[0] - ps.means[0]) / ps.stds[0] - cand[0];
    const d1 = (r[1] - ps.means[1]) / ps.stds[1] - cand[1];
    const d2 = (r[2] - ps.means[2]) / ps.stds[2] - cand[2];
    const d3 = (r[3] - ps.means[3]) / ps.stds[3] - cand[3];
    return { dist: d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3, salary: r[4] };
  });
  scored.sort((a, b) => a.dist - b.dist);
  const top50 = scored.slice(0, 50).map((x) => x.salary).sort((a, b) => a - b);
  return {
    med: quantileSorted(top50, 0.5),
    p25: quantileSorted(top50, 0.25),
    p75: quantileSorted(top50, 0.75),
  };
}

function showTooltip(evt, text) {
  const tt = document.getElementById("tooltip");
  tt.textContent = text;
  tt.hidden = false;
  const maxX = window.innerWidth - 285;
  const x = evt.clientX ? Math.min(evt.clientX + 12, maxX) : 20;
  const y = evt.clientY ? Math.max(12, evt.clientY - 34) : 20;
  tt.style.left = `${x}px`;
  tt.style.top = `${y}px`;
}
function showTooltipForElement(el, text) {
  const rect = el.getBoundingClientRect();
  const tt = document.getElementById("tooltip");
  tt.textContent = text;
  tt.hidden = false;
  const maxX = window.innerWidth - 285;
  const x = Math.min(rect.right + 8, maxX);
  const y = Math.max(12, Math.min(rect.top - 6, window.innerHeight - tt.offsetHeight - 12));
  tt.style.left = `${x}px`;
  tt.style.top = `${y}px`;
}
function hideTooltip() {
  document.getElementById("tooltip").hidden = true;
}

function renderHistogram(peerMed, q3Cut) {
  const wrap = document.getElementById("hist-wrap");
  const h = DATA.histogram;
  const W = 540, H = 300, mL = 46, mR = 16, mT = 26, mB = 40;
  const pw = W - mL - mR, ph = H - mT - mB;
  const totals = h.tier1.map((v, i) => v + h.tier2[i]);
  const maxY = Math.max(...totals, 10) * 1.12;
  const barW = pw / totals.length;
  const xScale = (lakh) => mL + (lakh / 12.0) * pw;
  const yScale = (cnt) => mT + ph - (cnt / maxY) * ph;

  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Starting salary histogram">`;
  for (let y = 0; y <= 600; y += 200) {
    const yy = yScale(y);
    svg += `<line x1="${mL}" y1="${yy}" x2="${W - mR}" y2="${yy}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${mL - 6}" y="${yy + 4}" text-anchor="end" font-size="10.5" fill="#475569">${y}</text>`;
  }

  totals.forEach((_, i) => {
    const x = mL + i * barW + 1.5;
    const w = Math.max(barW - 3, 2);
    const t2h = (h.tier2[i] / maxY) * ph;
    const t1h = (h.tier1[i] / maxY) * ph;
    const y2 = mT + ph - t2h;
    const y1 = y2 - t1h;
    const binLabel = `${h.edges_lakhs[i].toFixed(1)}–${h.edges_lakhs[i + 1].toFixed(1)}L: T1 ${h.tier1[i]}, T2 ${h.tier2[i]}`;
    svg += `<rect x="${x}" y="${y2}" width="${w}" height="${t2h}" fill="#93b8dc" data-tip="${binLabel}"/>`;
    if (t1h > 0) {
      svg += `<rect x="${x}" y="${y1}" width="${w}" height="${t1h}" fill="#1d5b9b" data-tip="${binLabel}"/>`;
    }
  });

  for (let x = 0; x <= 12; x += 2) {
    const xx = xScale(x);
    svg += `<text x="${xx}" y="${H - 18}" text-anchor="middle" font-size="10.5" fill="#475569">${x}L</text>`;
  }
  svg += `<text x="${mL + pw / 2}" y="${H - 3}" text-anchor="middle" font-size="11" fill="#1f2937" font-weight="600">Starting Salary (INR Lakhs, &le; 12L)</text>`;

  const xPeer = Math.min(Math.max(xScale(peerMed / 1e5), mL), W - mR);
  const xQ3 = xScale(q3Cut / 1e5);
  const peerAnchor = peerMed <= q3Cut ? "end" : "start";
  const peerDx = peerMed <= q3Cut ? -5 : 5;
  const q3Anchor = peerMed <= q3Cut ? "start" : "end";
  const q3Dx = peerMed <= q3Cut ? 5 : -5;

  svg += `<line x1="${xPeer}" y1="${mT}" x2="${xPeer}" y2="${mT + ph}" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="5,4"/>`;
  svg += `<text x="${xPeer + peerDx}" y="${mT + 12}" text-anchor="${peerAnchor}" font-size="10.5" font-weight="700" fill="#dc2626">Peer: ${(peerMed / 1e5).toFixed(2)}L</text>`;

  svg += `<line x1="${xQ3}" y1="${mT}" x2="${xQ3}" y2="${mT + ph}" stroke="#059669" stroke-width="2.2" stroke-dasharray="3,3"/>`;
  svg += `<text x="${xQ3 + q3Dx}" y="${mT + 25}" text-anchor="${q3Anchor}" font-size="10.5" font-weight="700" fill="#059669">Q3: ${(q3Cut / 1e5).toFixed(2)}L</text>`;
  svg += `</svg>`;

  wrap.innerHTML = svg;
  wrap.querySelectorAll("[data-tip]").forEach((el) => {
    el.addEventListener("mousemove", (e) => showTooltip(e, el.dataset.tip));
    el.addEventListener("mouseleave", hideTooltip);
  });
}

function renderRadar() {
  const wrap = document.getElementById("radar-wrap");
  const r = DATA.radar;
  const vals = [
    parseFloat(els.collegeGPA.value), parseFloat(els.perc10.value), parseFloat(els.perc12.value),
    parseFloat(els.quant.value), parseFloat(els.logical.value), parseFloat(els.english.value),
    parseFloat(els.coding.value),
  ];
  const candZ = vals.map((v, i) => Math.max(-2, Math.min(2, (v - r.means[i]) / r.stds[i])));
  const W = 440, H = 300, cx = W / 2, cy = H / 2 + 4, R = 104;
  const n = r.labels.length;
  const zToR = (z) => ((z + 2.0) / 4.0) * R;

  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Candidate Z-score radar chart">`;
  [-1, 0, 1, 2].forEach((ring) => {
    const rad = zToR(ring);
    svg += `<circle cx="${cx}" cy="${cy}" r="${rad}" fill="none" stroke="${ring === 0 ? "#94a3b8" : "#e2e8f0"}" stroke-width="${ring === 0 ? 1.2 : 1}"/>`;
    svg += `<text x="${cx + 3}" y="${cy - rad + 10}" font-size="9" fill="#64748b">${ring > 0 ? `+${ring}` : ring}σ</text>`;
  });

  const ptAt = (i, z) => {
    const ang = -Math.PI / 2 + (2 * Math.PI * i) / n;
    const rad = zToR(z);
    return [cx + rad * Math.cos(ang), cy + rad * Math.sin(ang)];
  };

  for (let i = 0; i < n; i++) {
    const ang = -Math.PI / 2 + (2 * Math.PI * i) / n;
    const [x2, y2] = ptAt(i, 2.0);
    const lx = cx + (R + 22) * Math.cos(ang);
    const ly = cy + (R + 18) * Math.sin(ang) + 4;
    svg += `<line x1="${cx}" y1="${cy}" x2="${x2}" y2="${y2}" stroke="#e2e8f0" stroke-width="1"/>`;
    svg += `<text x="${lx}" y="${ly}" text-anchor="middle" font-size="11" font-weight="600" fill="#0d2b45">${r.labels[i]}</text>`;
  }

  const highPts = r.high_z.map((z, i) => ptAt(i, z).join(",")).join(" ");
  const candPts = candZ.map((z, i) => ptAt(i, z).join(",")).join(" ");
  svg += `<polygon points="${highPts}" fill="rgba(217, 119, 6, 0.16)" stroke="#d97706" stroke-width="2"/>`;
  svg += `<polygon points="${candPts}" fill="rgba(29, 91, 155, 0.22)" stroke="#1d5b9b" stroke-width="2.4"/>`;

  candZ.forEach((z, i) => {
    const [px, py] = ptAt(i, z);
    svg += `<circle cx="${px}" cy="${py}" r="4" fill="#1d5b9b" data-tip="${r.labels[i]}: z=${z.toFixed(2)} (Top-Q avg: ${r.high_z[i].toFixed(2)})"/>`;
  });
  svg += `</svg>`;

  wrap.innerHTML = svg;
  wrap.querySelectorAll("[data-tip]").forEach((el) => {
    el.addEventListener("mousemove", (e) => showTooltip(e, el.dataset.tip));
    el.addEventListener("mouseleave", hideTooltip);
  });
}

function renderDrivers(contribs) {
  const labels = {
    Quant: "AMCAT Quant",
    ComputerProgramming: "Computer Programming",
    CollegeTier: "College Tier",
    CollegeCityTier: "College City Tier",
    "10percentage": "10th Percentage",
    "12percentage": "12th Percentage",
    collegeGPA: "College GPA",
    English: "AMCAT English",
    Logical: "AMCAT Logical",
    Domain: "Domain Score",
    ComputerScience: "CS Domain Module",
    ElectronicsAndSemicon: "ECE Domain Module",
    MechanicalEngg: "Mechanical Module",
    ElectricalEngg: "Electrical Module",
    TelecomEngg: "Telecom Module",
    CivilEngg: "Civil Module",
    attempted_Domain: "Domain Test Attempted",
    attempted_ComputerProgramming: "Coding Test Attempted",
    Gender_m: "Gender",
    "Degree_Postgrad (M.Tech/MCA/MSc)": "Postgrad Degree",
    Spec_ECE_Telecom: "ECE / Telecom Branch",
    Spec_Mechanical: "Mechanical Branch",
    Spec_Electrical: "Electrical Branch",
    Spec_Civil: "Civil Branch",
    Spec_Other: "Other Specialization",
    conscientiousness: "Conscientiousness",
    agreeableness: "Agreeableness",
    extraversion: "Extraversion",
    nueroticism: "Neuroticism",
    openess_to_experience: "Openness",
  };
  const top = contribs
    .filter((d) => Math.abs(d.val) >= 0.015)
    .sort((a, b) => Math.abs(b.val) - Math.abs(a.val))
    .slice(0, 6);
  const maxAbs = Math.max(...top.map((d) => Math.abs(d.val)), 0.35);

  const wrap = document.getElementById("drivers-wrap");
  if (!top.length) {
    wrap.innerHTML = `<p class="muted-note">Current profile sits closely along the cohort baseline across all inputs.</p>`;
    return;
  }
  wrap.innerHTML = top.map((d) => {
    const pct = Math.min(100, (Math.abs(d.val) / maxAbs) * 100).toFixed(1);
    const pos = d.val >= 0;
    const color = pos ? "#059669" : "#dc2626";
    const sign = pos ? "+" : "";
    const label = labels[d.col] || d.col;
    return `
      <div class="driver-row">
        <span class="driver-name" title="${label}">${label}</span>
        <div class="driver-bar-track"><div class="driver-bar-fill" style="width:${pct}%;background:${color}"></div></div>
        <span class="driver-val" style="color:${color}">${sign}${d.val.toFixed(3)}</span>
      </div>`;
  }).join("");
}

function renderCohortTab() {
  // 1. Scatter Plot
  const sw = document.getElementById("scatter-wrap");
  const W = 540, H = 290, mL = 48, mR = 16, mT = 18, mB = 38;
  const pw = W - mL - mR, ph = H - mT - mB;
  const xS = (q) => mL + ((q - 150) / 750) * pw;
  const yS = (s) => mT + ph - (s / 1_500_000) * ph;

  let sSvg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Quant vs Salary scatter plot">`;
  [0, 5, 10, 15].forEach((l) => {
    const yy = yS(l * 1e5);
    sSvg += `<line x1="${mL}" y1="${yy}" x2="${W - mR}" y2="${yy}" stroke="#e2e8f0"/>`;
    sSvg += `<text x="${mL - 6}" y="${yy + 4}" text-anchor="end" font-size="10.5" fill="#475569">${l}L</text>`;
  });
  [200, 400, 600, 800].forEach((q) => {
    sSvg += `<text x="${xS(q)}" y="${H - 16}" text-anchor="middle" font-size="10.5" fill="#475569">${q}</text>`;
  });
  sSvg += `<text x="${mL + pw / 2}" y="${H - 2}" text-anchor="middle" font-size="11" font-weight="600" fill="#1f2937">AMCAT Quant Score</text>`;

  DATA.scatter.forEach(([q, sal, tier, gpa]) => {
    const fill = tier === 1 ? "#1d5b9b" : "#93b8dc";
    sSvg += `<circle cx="${xS(q).toFixed(1)}" cy="${yS(sal).toFixed(1)}" r="${tier === 1 ? 4 : 3}" fill="${fill}" fill-opacity="0.72" data-tip="Tier ${tier} | Quant ${q} | GPA ${gpa}% | ${(sal / 1e5).toFixed(2)}L"/>`;
  });
  sSvg += `</svg>`;
  sw.innerHTML = sSvg;

  // 2. Cohort Line Trend
  const cw = document.getElementById("cohort-wrap");
  const coh = DATA.cohort;
  const xC = (i) => mL + (i / (coh.length - 1)) * pw;
  const yC = (s) => mT + ph - ((s - 200_000) / 300_000) * ph;
  let cSvg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Cohort salary trend 2010 to 2015">`;
  [2, 3, 4, 5].forEach((l) => {
    const yy = yC(l * 1e5);
    cSvg += `<line x1="${mL}" y1="${yy}" x2="${W - mR}" y2="${yy}" stroke="#e2e8f0"/>`;
    cSvg += `<text x="${mL - 6}" y="${yy + 4}" text-anchor="end" font-size="10.5" fill="#475569">${l}L</text>`;
  });
  const meanPts = coh.map((d, i) => `${xC(i)},${yC(d.mean)}`).join(" ");
  const medPts = coh.map((d, i) => `${xC(i)},${yC(d.median)}`).join(" ");
  cSvg += `<polyline fill="none" stroke="#1d5b9b" stroke-width="2.6" points="${meanPts}"/>`;
  cSvg += `<polyline fill="none" stroke="#d97706" stroke-width="2.4" stroke-dasharray="5,4" points="${medPts}"/>`;
  coh.forEach((d, i) => {
    cSvg += `<circle cx="${xC(i)}" cy="${yC(d.mean)}" r="4.5" fill="#1d5b9b" data-tip="${d.year} (n=${d.n}): Mean ${(d.mean / 1e5).toFixed(2)}L, Median ${(d.median / 1e5).toFixed(2)}L"/>`;
    cSvg += `<circle cx="${xC(i)}" cy="${yC(d.median)}" r="4" fill="#d97706" data-tip="${d.year}: Median ${(d.median / 1e5).toFixed(2)}L"/>`;
    cSvg += `<text x="${xC(i)}" y="${H - 16}" text-anchor="middle" font-size="10.5" fill="#475569">${d.year}</text>`;
  });
  cSvg += `<text x="${mL + pw / 2}" y="${H - 2}" text-anchor="middle" font-size="11" font-weight="600" fill="#1f2937">Graduation Year (ADF p = 0.972)</text>`;
  cSvg += `</svg>`;
  cw.innerHTML = cSvg;

  // 3. Benchmark Table
  document.getElementById("bench-tbody").innerHTML = DATA.benchmark.map((b) => `
    <tr class="${b.champ ? "champ" : ""}">
      <td>${b.name}</td><td>${b.acc}</td><td>${b.prec}</td><td>${b.rec}</td><td>${b.f1}</td><td>${b.auc}</td>
    </tr>`).join("");

  // 4. Permutation Importance SVG
  const pm = document.getElementById("perm-wrap");
  const items = DATA.perm_importance;
  let pSvg = `<svg viewBox="0 0 540 245" role="img" aria-label="Permutation importance chart">`;
  items.forEach((it, idx) => {
    const y = 16 + idx * 36;
    const bw = (it.drop / 0.09) * 280;
    const fill = idx < 3 ? "#1d5b9b" : "#93b8dc";
    pSvg += `<text x="165" y="${y + 15}" text-anchor="end" font-size="12" font-weight="600" fill="#0d2b45">${it.feature}</text>`;
    pSvg += `<rect x="175" y="${y}" width="${bw.toFixed(1)}" height="22" rx="4" fill="${fill}"/>`;
    pSvg += `<text x="${(182 + bw).toFixed(1)}" y="${y + 15}" font-size="11.5" font-weight="700" fill="#0d2b45">${it.drop.toFixed(4)}</text>`;
  });
  pSvg += `</svg>`;
  pm.innerHTML = pSvg;

  [sw, cw].forEach((container) => {
    container.querySelectorAll("[data-tip]").forEach((el) => {
      el.addEventListener("mousemove", (e) => showTooltip(e, el.dataset.tip));
      el.addEventListener("mouseleave", hideTooltip);
    });
  });
}

function updateAll() {
  if (!DATA) return;
  syncOutputs();
  const row = buildFeatureVector();
  const { prob, contribs } = predictProbability(row);
  const peers = computeNearestPeers();

  document.getElementById("kpi-odds").textContent = `${(prob * 100).toFixed(1)}%`;
  const tierEl = document.getElementById("kpi-tier");
  const isHigh = prob >= 0.45;
  tierEl.textContent = isHigh ? "High Tier (Q3)" : "Standard";
  tierEl.classList.toggle("high-tier", isHigh);
  const CPI_2026_FACTOR = 1.65;
  const med2026 = Math.round(peers.med * CPI_2026_FACTOR);
  document.getElementById("kpi-med").textContent = `INR ${Math.round(peers.med).toLocaleString("en-IN")}`;
  document.getElementById("kpi-med-2026").textContent = `2026 CPI (~1.65x): INR ${med2026.toLocaleString("en-IN")}`;
  document.getElementById("kpi-iqr").textContent = `${(peers.p25 / 1e5).toFixed(1)}L – ${(peers.p75 / 1e5).toFixed(1)}L`;
  document.getElementById("kpi-iqr-2026").textContent = `2026 CPI (~1.65x): ${((peers.p25 * CPI_2026_FACTOR) / 1e5).toFixed(1)}L – ${((peers.p75 * CPI_2026_FACTOR) / 1e5).toFixed(1)}L`;

  renderHistogram(peers.med, DATA.model.q75);
  renderRadar();
  renderDrivers(contribs);
}

// Wire presets
document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = PRESETS[btn.dataset.preset];
    Object.entries(p).forEach(([k, v]) => {
      if (els[k]) els[k].value = v;
    });
    updateAll();
  });
});

// Wire tabs
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const active = b === btn;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    const showPred = btn.id === "tab-btn-pred";
    document.getElementById("panel-pred").hidden = !showPred;
    document.getElementById("panel-cohort").hidden = showPred;
  });
});

Object.values(els).forEach((el) => el.addEventListener("input", updateAll));

document.querySelectorAll(".info-btn").forEach((btn) => {
  const msg = btn.dataset.info;
  btn.addEventListener("mouseenter", () => showTooltipForElement(btn, msg));
  btn.addEventListener("focus", () => showTooltipForElement(btn, msg));
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    showTooltipForElement(btn, msg);
  });
  btn.addEventListener("mouseleave", hideTooltip);
  btn.addEventListener("blur", hideTooltip);
});
document.addEventListener("click", hideTooltip);

if (window.PLACEMENT_DATA) {
  DATA = window.PLACEMENT_DATA;
  renderCohortTab();
  updateAll();
}
