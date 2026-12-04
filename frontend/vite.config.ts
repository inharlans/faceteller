import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
// The face-check worker (scripts/prepare-assets.mjs) is a public file with a fixed name and the server sends no cache
// header, so a browser went on using the copy it had for hours after a new one was put up (2026-12-04: the old
// messages and the old guide check stayed). Its address carries a hash of its content.
const visionWorkerVersion = (() => {try {return createHash('sha256').update(readFileSync(new URL('./public/assets/mediapipe/vision-worker.js', import.meta.url))).digest('hex').slice(0, 12);} catch {return 'dev';}})();
export default defineConfig({ plugins: [react()], define: {__VISION_WORKER_VERSION__: JSON.stringify(visionWorkerVersion)}, server: {port: 5173, strictPort: true, proxy: {'/api': process.env.FACETELLER_API || 'http://127.0.0.1:8767'}}, build: {sourcemap: false} });
