// Test the checked-out static pages at desktop and mobile viewport widths.
// The local server never serves secrets or contacts the project backends.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const path = require('node:path');
const ROOT = path.resolve(__dirname, '..');
const PORT = 18761;
const URL = 'http://127.0.0.1:' + PORT;
const server = spawn('python3', ['-m', 'http.server', String(PORT), '--bind', '127.0.0.1'], {
  cwd: ROOT, stdio: 'ignore'
});
async function waitForServer() {
  for (let i = 0; i < 50; i++) {
    try { if ((await fetch(URL)).ok) return; } catch {}
    await new Promise(resolve => setTimeout(resolve, 100));
  }
  throw new Error('Local website did not start');
}
async function run() {
  let browser;
  try {
    await waitForServer();
    browser = await chromium.launch({ headless: true });
    const expected = new Map([
      ['ML systems', 2], ['Backend / AI infra', 3],
      ['C++ systems', 2], ['AI evaluation', 1], ['All four', 4]
    ]);
    for (const width of [320, 390, 768, 1366]) {
      const page = await browser.newPage({ viewport: { width, height: 900 } });
      for (const route of ['/', '/lab/']) {
        await page.goto(URL + route, { waitUntil: 'domcontentloaded' });
        const layout = await page.evaluate(() => ({
          viewport: document.documentElement.clientWidth,
          content: document.documentElement.scrollWidth
        }));
        assert.ok(layout.content <= layout.viewport + 1,
          route + ' horizontally overflows at ' + width + ': ' + JSON.stringify(layout));
        if (route === '/lab/') {
          assert.equal(await page.getByRole('link', { name: 'Code + tests ↗' }).count(), 4);
          for (const [label, count] of expected) {
            await page.getByRole('button', { name: label, exact: true }).click();
            assert.equal(await page.locator('article.card:not([hidden])').count(), count, label);
          }
          // The source links should remain visible within each responsive card.
          const links = await page.locator('article.card .links a').evaluateAll(nodes =>
            nodes.map(a => ({ href: a.href, left: a.getBoundingClientRect().left,
              right: a.getBoundingClientRect().right, width: document.documentElement.clientWidth }))
          );
          for (const link of links) assert.ok(link.left >= -1 && link.right <= link.width + 1,
            'Link exceeds viewport: ' + JSON.stringify(link));
        } else {
          assert.equal(await page.getByRole('link', { name: 'Run code and tests', exact: true }).count(), 1);
        }
        console.log('PASS', route, width + 'px');
      }
      await page.close();
    }
  } finally {
    if (browser) await browser.close();
    server.kill();
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
