// Downloads the CC0 PBR textures used by the game from Poly Haven.
// Usage: node scripts/fetch-textures.mjs
// Licence: all Poly Haven assets are CC0 (https://polyhaven.com/license).
import { mkdir, writeFile, access } from 'node:fs/promises';

const SETS = {
  asphalt_02: '1k',          // roads
  large_grey_tiles: '1k',    // sidewalks
  red_brick_03: '1k',        // brick facades
  concrete_wall_008: '1k',   // concrete facades
  white_plaster_02: '1k',    // plaster facades
  brick_wall_001: '1k',      // light brick facades
  concrete_floor_worn_001: '1k', // rooftops, plazas
  aerial_grass_rock: '1k',   // countryside: meadow / hill grass
  rock_face: '1k',           // countryside: cliffs and road cuts (triplanar)
  forest_ground_04: '1k',    // countryside: forest floor / dirt
  snow_02: '1k',             // countryside: snow caps
};
const MAPS = { diff: 'Diffuse', nor: 'nor_gl', arm: 'arm' };

for (const [id, res] of Object.entries(SETS)) {
  const files = await (await fetch(`https://api.polyhaven.com/files/${id}`, { headers: { 'User-Agent': 'neon-tide-dev' } })).json();
  const dir = `public/assets/textures/${id}`;
  await mkdir(dir, { recursive: true });
  for (const [short, key] of Object.entries(MAPS)) {
    const out = `${dir}/${short}.jpg`;
    try { await access(out); continue; } catch {}
    const url = files[key][res].jpg.url;
    const buf = Buffer.from(await (await fetch(url)).arrayBuffer());
    await writeFile(out, buf);
    console.log(`${out}  ${(buf.length / 1e6).toFixed(1)} MB`);
  }
}
