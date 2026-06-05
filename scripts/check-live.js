'use strict';

// Run manually: node scripts/check-live.js [html-file]
if (require.main === module) {
  const fs = require('fs');
  const path = require('path');

  const file = process.argv[2] || 'live-page.html';
  const h = fs.readFileSync(path.join(__dirname, '..', file), 'utf8');

  const start = h.indexOf('markdown-body');
  const end = h.indexOf('article-copyright');
  const main = start > -1 && end > start ? h.slice(start, end) : h;

  console.log('file:', file);
  console.log('mjx-container', (main.match(/<mjx-container/g) || []).length);
  console.log('display mjx', (main.match(/<mjx-container[^>]*display="true"/g) || []).length);
  console.log('inline mjx (no display)', (main.match(/<mjx-container class="MathJax" jax="SVG"><svg/g) || []).length);
  console.log('raw $$', (main.match(/\$\$/g) || []).length);
  console.log('raw inline $...$', (main.match(/\$[^$\n<]{2,}\$/g) || []).length);

  const bad = [];
  for (const m of main.matchAll(/<p>([\s\S]*?)<\/p>/g)) {
    const t = m[1];
    if ((t.includes('\\') || t.includes('mathbf') || t.includes('begin{') || /\$[^$]+\$/.test(t)) && !t.includes('mjx-container')) {
      bad.push(t.replace(/\s+/g, ' ').slice(0, 180));
    }
  }
  console.log('bad paragraphs:', bad.length);
  bad.slice(0, 25).forEach((b, i) => console.log(`${i + 1}. ${b}`));
}
