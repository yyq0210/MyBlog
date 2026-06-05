'use strict';

const fs = require('fs');
const path = require('path');

const overrides = [
  'pages/home/home-banner.ejs',
];

function overrideHomeLayouts() {
  for (const viewPath of overrides) {
    const layoutPath = path.join(hexo.base_dir, 'layout', viewPath);
    if (!fs.existsSync(layoutPath)) continue;

    hexo.theme.setView(viewPath, fs.readFileSync(layoutPath, 'utf8'));
  }
}

hexo.extend.filter.register('before_generate', overrideHomeLayouts);
