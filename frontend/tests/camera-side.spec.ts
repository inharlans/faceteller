import {expect, test, type Page} from '@playwright/test';

// The camera view goes to the side the person has to turn to (style.css, 2026-12-04), by the same distance on every
// monitor, and carries the list of the conditions at its lower edge. A synthetic video stream and a check that always passes; no real camera, no real face.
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
interface Seen {left: number; right: number; overflow: number; words: string; items: string[]; inside: boolean; rows: number}
/** Where the view stands while the given direction is asked for and no finished shot covers it: its edges, and the
    list of the conditions on it (its items without their marks, whether it lies inside the view, and on how many lines). */
const seen = (page: Page, direction: string) => page.waitForFunction(direction => {
  const view = document.querySelector<HTMLElement>(`section[data-capture-direction="${direction}"] .camera-viewport`);
  const list = view?.querySelector<HTMLElement>('.condition-list');
  if (!view || !list || view.querySelector('.capture-pause')) return null;
  const r = view.getBoundingClientRect(), l = list.getBoundingClientRect(), items = [...list.querySelectorAll('li')];
  return {left: Math.round(r.left), right: Math.round(innerWidth - r.right), overflow: document.documentElement.scrollWidth - innerWidth,
    words: getComputedStyle(view, '::after').content, items: items.map(li => li.textContent!.trim().replace(/^[✓○]\s*/, '')),
    inside: l.left >= r.left && l.right <= r.right && l.top >= r.top && l.bottom <= r.bottom, rows: new Set(items.map(li => Math.round(li.getBoundingClientRect().top))).size};
}, direction, {polling: 'raf', timeout: 15000}).then(h => h.jsonValue() as Promise<Seen>);
const SHIFT = 400;   // --turn-shift
/** Where the view stands while the photo just taken in the given direction is shown on it. */
const shown = (page: Page, done: string) => page.waitForFunction(done => {
  const view = document.querySelector<HTMLElement>(`.camera-viewport[data-side="${done}"]`);
  if (!view || !view.querySelector('.capture-pause')) return null;
  const r = view.getBoundingClientRect();
  return {left: Math.round(r.left), asked: view.closest('section')!.getAttribute('data-capture-direction')};
}, done, {polling: 'raf', timeout: 15000}).then(h => h.jsonValue() as Promise<{left: number; asked: string}>);
const LIST = ['얼굴 1명', '방향', '안내선·거리', '밝기', '무표정·눈 뜨기'];   // each with ✓ or ○ in front, as the check stands

test('the camera view stays in the middle for the frontal photo and goes to the side to turn to for the other two', async ({page}) => {
  await page.setViewportSize({width: 1800, height: 900}); await camera(page);
  const front = await seen(page, 'front');
  expect(Math.abs(front.left - front.right)).toBeLessThan(4);
  const right = await seen(page, 'left_oblique');   // in the mirrored preview this is the turn to the right of the screen
  expect(right.left - front.left).toBe(SHIFT); expect(right.right).toBeGreaterThanOrEqual(16); expect(right.overflow).toBeLessThanOrEqual(0);
  const left = await seen(page, 'right_oblique');
  expect(front.left - left.left).toBe(SHIFT); expect(left.left).toBeGreaterThanOrEqual(16); expect(left.overflow).toBeLessThanOrEqual(0);
  for (const s of [front, right, left]) {expect(s.items).toEqual(LIST); expect(s.inside).toBe(true); expect(s.rows).toBe(1); expect(s.words).toBe('none');}
});
test('while the photo just taken is shown the view stays on the side where it was taken', async ({page}) => {
  await page.setViewportSize({width: 1800, height: 900}); await camera(page);
  const front = await seen(page, 'front'), afterFront = await shown(page, 'front');
  expect(afterFront.left).toBe(front.left); expect(afterFront.asked).toBe('left_oblique');
  const right = await seen(page, 'left_oblique'), afterRight = await shown(page, 'left_oblique');
  expect(afterRight.left).toBe(right.left); expect(afterRight.left - front.left).toBe(SHIFT); expect(afterRight.asked).toBe('right_oblique');
  const left = await seen(page, 'right_oblique'), afterLeft = await shown(page, 'right_oblique');
  expect(afterLeft.left).toBe(left.left); expect(front.left - afterLeft.left).toBe(SHIFT);
});
test('the view settles softly both on the way from the middle to a side and from one side to the other', async ({page}) => {
  await page.goto('/');   // the rules alone, on a view put into the page: camera() switches the motion off for the other tests
  const seconds = await page.evaluate(() => {
    const probe = (side: string) => {const d = document.createElement('div'); d.className = 'camera-viewport'; d.dataset.side = side; document.body.append(d); const cs = getComputedStyle(d), t = {seconds: parseFloat(cs.transitionDuration), curve: cs.transitionTimingFunction}; d.remove(); return t;};
    return {toSide: probe('left_oblique'), acrossToOtherSide: probe('right_oblique')};
  });
  expect(seconds.toSide.seconds).toBeGreaterThan(0); expect(seconds.acrossToOtherSide.seconds).toBeGreaterThan(0);
  expect(seconds.toSide.curve).toMatch(/^cubic-bezier/); expect(seconds.acrossToOtherSide.curve).toBe(seconds.toSide.curve);
  expect(seconds.acrossToOtherSide.seconds).toBeGreaterThanOrEqual(seconds.toSide.seconds);   // twice as far
});
test('the view carries the list of the conditions, and neither the mirror caption nor the sentence about the nose', async ({page}) => {
  await page.setViewportSize({width: 1280, height: 900}); await camera(page);
  await seen(page, 'left_oblique');
  await expect(page.locator('.camera-caption')).toHaveCount(0);
  await expect(page.locator('.direction-hint')).toHaveCount(0);
  await expect(page.locator('.condition-list')).toHaveCount(1);
  await expect(page.locator('section[data-capture-direction]')).not.toContainText('코가');
});
test('the view moves no farther on a wide monitor, and only as far as the edge where the window has less room', async ({page}) => {
  await page.setViewportSize({width: 2560, height: 1100}); await camera(page);
  const front = await seen(page, 'front'), right = await seen(page, 'left_oblique'), left = await seen(page, 'right_oblique');
  expect(right.left - front.left).toBe(SHIFT); expect(front.left - left.left).toBe(SHIFT); expect(left.left).toBeGreaterThan(400);
  await page.setViewportSize({width: 1000, height: 900}); await page.goto('about:blank'); await camera(page);
  const middle = await seen(page, 'front'), edge = await seen(page, 'left_oblique');
  expect(edge.right).toBe(16); expect(edge.left - middle.left).toBeLessThan(SHIFT); expect(edge.left - middle.left).toBeGreaterThan(100); expect(edge.overflow).toBeLessThanOrEqual(0);
});
test('on a narrow window the view cannot move, and the list still fits on it in one line', async ({page}) => {
  await page.setViewportSize({width: 390, height: 800}); await camera(page);
  const right = await seen(page, 'left_oblique');
  expect(Math.abs(right.left - right.right)).toBeLessThan(6); expect(right.overflow).toBeLessThanOrEqual(0);
  expect(right.items).toEqual(LIST); expect(right.inside).toBe(true); expect(right.rows).toBe(1);
});
