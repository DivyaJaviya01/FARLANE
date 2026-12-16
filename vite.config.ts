import { defineConfig } from 'vite';

// base './' so the build works on GitHub Pages / Cloudflare Pages sub-paths
export default defineConfig({
  base: './',
  build: {
    target: 'es2022',
    // three/webgpu alone is ~800 kB minified; it lives in its own chunk (below),
    // so only warn if *our* code or a new dependency grows past this.
    chunkSizeWarningLimit: 1200,
    // public/ textures and GLBs are fetched at runtime; never inline them as base64
    assetsInlineLimit: 4096,
    // source maps cost download + parse time for players; keep them out of prod
    sourcemap: false,
    reportCompressedSize: false, // faster builds; gzip sizes are not needed every build
    cssCodeSplit: true,
    rolldownOptions: {
      output: {
        // Vite 8 / Rolldown replacement for Rollup's `manualChunks`:
        // three.js (+ addons) gets its own long-cacheable chunk, so a game
        // code change does not invalidate the ~800 kB engine download.
        codeSplitting: {
          groups: [
            { name: 'three', test: /[\\/]node_modules[\\/]three[\\/]/, priority: 10 },
            { name: 'vendor', test: /[\\/]node_modules[\\/]/, priority: 1 },
          ],
        },
      },
    },
  },
});
