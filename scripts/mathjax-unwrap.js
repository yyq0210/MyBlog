'use strict';

// Replace MathJax custom elements with standard HTML so formulas render
// in WeChat / WebView browsers that ignore unknown tags like mjx-container.

hexo.extend.filter.register('after_post_render', data => {
  const config = hexo.config.mathjax || {};
  if (!data.mathjax && !config.every_page) {
    return data;
  }

  data.content = data.content.replace(
    /<mjx-container\b([^>]*)>([\s\S]*?)<\/mjx-container>/g,
    (_, attrs, inner) => {
      const isDisplay = /display\s*=\s*["']true["']/.test(attrs);
      const klass = isDisplay ? 'mathjax-svg math-display' : 'mathjax-svg math-inline';
      return `<span class="${klass}">${inner}</span>`;
    }
  );

  return data;
}, 10);
