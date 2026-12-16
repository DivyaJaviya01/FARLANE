// Downloads raw (heavy) CC0 Poly Haven models to a working folder, outside the repo.
// Usage: node tools/fetch-polyhaven-models.mjs <outDir> id1 id2 ...
// They are then shrunk with tools/blender/optimize_model.py into public/assets/models.
import { mkdir, writeFile, access } from 'node:fs/promises';
import { dirname, join } from 'node:path';

const [out, ...ids] = process.argv.slice(2);
for (const id of ids) {
  const files = await (await fetch(`https://api.polyhaven.com/files/${id}`, { headers: { 'User-Agent': 'neon-tide-dev' } })).json();
  const g = files.gltf['1k'].gltf;
  const all = { [`${id}_1k.gltf`]: g, ...g.include };
  for (const [rel, f] of Object.entries(all)) {
    const dest = join(out, id, rel);
    try { await access(dest); continue; } catch {}
    await mkdir(dirname(dest), { recursive: true });
    const buf = Buffer.from(await (await fetch(f.url)).arrayBuffer());
    await writeFile(dest, buf);
    console.log(dest, (buf.length / 1e6).toFixed(1), 'MB');
  }
}
