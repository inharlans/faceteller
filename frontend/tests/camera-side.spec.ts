import {expect, test, type Page} from '@playwright/test';

// The camera view goes to the side the person has to turn to (style.css, 2026-12-04). A synthetic video stream and a
// check that always passes; no real camera, no real face.
const good = {face: true, direction: true, size: true, brightness: true, expression: true, message: '합성 프레임 조건 충족'};
async function camera(page: Page) {
  await page.addInitScript(check => {
    window.__FACETELLER_TEST__ = {fixture: true, evaluate: async () => check};
    Object.defineProperty(navigator.mediaDevices, 'getUserMedia', {value: async () => {const c = document.createElement('canvas'); c.width = 640; c.height = 480; const ctx = c.getContext('2d')!; let n = 0;
      const draw = () => {ctx.fillStyle = n++ % 2 ? '#bbc0cc' : '#bbc1cc'; ctx.fillRect(0, 0, 640, 480);}; draw(); setInterval(draw, 50); return c.captureStream(20);}});
  }, good);
  await page.addStyleTag({content: '.camera-viewport{transition:none!important}'}).catch(() => {});
  await page.route('**/api/v1/analysis', route => route.fulfill({status: 200, contentType: 'application/x-ndjson', body: JSON.stringify({type: 'result', data: {status: 'COMPLETE', items: [], passages: []}}) + '\n'}));
  await page.goto('/'); await page.addStyleTag({content: '.camera-viewport{transition:none!important}'});
  await page.getByRole('button', {name: '웹캠으로 촬영하기'}).click();
}
/** Where the view stands while the given direction is asked for and no finished shot covers it: its edges, and the words on it. */
const seen = (page: Page, direction: string) => page.waitForFunction(direction => {
  const view = document.querySelector<HTMLElement>(`section[data-capture-direction="${direction}"] .camera-viewport`);
  if (!view || view.querySelector('.capture-pause')) return null;
  const r = view.getBoundingClientRect();
  return {left: Math.round(r.left), right: Math.round(innerWidth - r.right), words: getComputedStyle(view, '::after').content, overflow: document.documentElement.scrollWidth - innerWidth};
}, direction, {polling: 'raf', timeout: 15000}).then(h => h.jsonValue() as Promise<{left: number; right: number; words: string; overflow: number}>);

test('the camera view stays in the middle for the frontal photo and goes to the side to turn to for the other two', async ({page}) => {
  await page.setViewportSize({width: 1280, height: 900}); await camera(page);
  const front = await seen(page, 'front');
  expect(Math.abs(front.left - front.right)).toBeLessThan(4); expect(front.words).toBe('none');
  const right = await seen(page, 'left_oblique');   // in the mirrored preview this is the turn to the right of the screen
  expect(right.right).toBeLessThan(40); expect(right.left).toBeGreaterThan(500); expect(right.words).toBe('"이쪽을 보세요 →"'); expect(right.overflow).toBeLessThanOrEqual(0);
  const left = await seen(page, 'right_oblique');
  expect(left.left).toBeLessThan(40); expect(left.right).toBeGreaterThan(500); expect(left.words).toBe('"← 이쪽을 보세요"'); expect(left.overflow).toBeLessThanOrEqual(0);
});
test('on a narrow window the view cannot move, so only the words appear at its side', async ({page}) => {
  await page.setViewportSize({width: 390, height: 800}); await camera(page);
  const right = await seen(page, 'left_oblique');
  expect(Math.abs(right.left - right.right)).toBeLessThan(6); expect(right.words).toBe('"이쪽을 보세요 →"'); expect(right.overflow).toBeLessThanOrEqual(0);
});
