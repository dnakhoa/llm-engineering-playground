/* Mermaid diagrams for mdBook. Fenced ```mermaid blocks arrive as
 * <pre><code class="language-mermaid">; swap them for rendered diagrams in
 * the page's light or dark theme. Mermaid loads only on pages that need it. */
(function () {
  "use strict";
  var blocks = document.querySelectorAll("pre > code.language-mermaid");
  if (!blocks.length) return;
  blocks.forEach(function (code) {
    var box = document.createElement("pre");
    box.className = "mermaid";
    box.textContent = code.textContent;
    code.parentNode.replaceWith(box);
  });
  var script = document.createElement("script");
  script.src = "https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js";
  script.onload = function () {
    var dark = /\b(navy|coal|ayu)\b/.test(document.documentElement.className);
    mermaid.initialize({ startOnLoad: false, theme: dark ? "dark" : "default", securityLevel: "strict" });
    mermaid.run({ querySelector: ".mermaid" });
  };
  document.head.appendChild(script);
})();
