"use strict";
// Python syntax colours, shared by the web app and the code box on the landing page.
const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;  // never innerHTML: the text comes from an AI
  if (cls) node.className = cls;
  return node;
};

// ---- Python colours
const TOKENS = new RegExp([
  /(?<com>#[^\n]*)/, /(?<str>(?:\b[rbfuRBFU]{1,2})?(?:"""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?))/,
  /(?<=\b(?:def|class)\s+)(?<def>\w+)/,
  /(?<key>\b(?:False|None|True|and|as|assert|async|await|break|class|continue|def|del|elif|else|except|finally|for|from|global|if|import|in|is|lambda|nonlocal|not|or|pass|raise|return|try|while|with|yield)\b)/,
  /(?<num>\b\d[\d_]*(?:\.\d+)?\b)/,
].map((r) => r.source).join("|"), "g");

// One array of text/span nodes per line, so lines can be marked one by one.
function colourLines(code) {
  const lines = [[]];
  const add = (text, kind) => text.split("\n").forEach((part, i) => {
    if (i) lines.push([]);
    if (part) lines[lines.length - 1].push(kind ? el("span", part, "t-" + kind) : document.createTextNode(part));
  });
  let last = 0;
  if (code.length < 200000) {  // plain text beyond that, to keep typing fast
    for (const m of code.matchAll(TOKENS)) {
      add(code.slice(last, m.index));
      add(m[0], Object.keys(m.groups).find((k) => m.groups[k] !== undefined));
      last = m.index + m[0].length;
    }
  }
  add(code.slice(last));
  return lines;
}
function colour(node, code) {
  const out = document.createDocumentFragment();
  colourLines(code).forEach((parts, i) => { if (i) out.append("\n"); out.append(...parts); });
  node.replaceChildren(out);
}
window.colourCode = colour;
