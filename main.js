(function () {
"use strict";

const { initBasics, initMLP, initTF, initLM, initGlossary } = window.VNN;
initBasics();
initMLP();
initTF();
initLM();
initGlossary();

const TABS = ["basics", "mlp", "tf", "lm"];
const showTab = (name) => {
  document.querySelectorAll("nav button").forEach((x) => x.classList.toggle("on", x.dataset.tab === name));
  for (const t of TABS) document.querySelector("#tab-" + t).hidden = name !== t;
  try { sessionStorage.setItem("vnn-tab", name); } catch {}
};
try { const saved = sessionStorage.getItem("vnn-tab"); if (TABS.includes(saved)) showTab(saved); } catch {}

for (const b of document.querySelectorAll("nav button")) {
  b.onclick = () => showTab(b.dataset.tab);
}

// ?debug shows a layout readout (for diagnosing sizing problems on a phone).
if (new URLSearchParams(location.search).has("debug")) {
  const box = document.createElement("pre");
  box.style.cssText = "position:fixed;left:0;right:0;bottom:0;margin:0;z-index:99;background:#000c;color:#0f0;font:12px monospace;padding:6px;white-space:pre-wrap";
  document.body.appendChild(box);
  const show = () => {
    const w = (s) => { const e = document.querySelector(s); return e && !e.closest("[hidden]") ? Math.round(e.getBoundingClientRect().width) : "-"; };
    const wide = [...document.querySelectorAll("section:not([hidden]) *")].filter((e) => e.getBoundingClientRect().right > innerWidth + 1 && !e.closest(".scroll")).slice(0, 3).map((e) => e.tagName + (e.id ? "#" + e.id : "") + "." + e.className);
    box.textContent = `inner ${innerWidth}x${innerHeight} client ${document.documentElement.clientWidth} scrollW ${document.documentElement.scrollWidth} dpr ${devicePixelRatio} vv ${visualViewport ? visualViewport.width.toFixed(0) + "@" + visualViewport.scale.toFixed(2) : "?"}\nmain ${w("main")} card ${w(".card")} panel ${w(".panel")}\noverflowing: ${wide.join(" | ") || "none"}`;
  };
  show(); setInterval(show, 1000);
}

})();
