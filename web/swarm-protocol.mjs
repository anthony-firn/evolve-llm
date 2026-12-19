// The weight swarm's pure parts, shared by the page and tests: chunk ranges, the messages peers
// exchange over a WebRTC data channel, and checking chunks against the published manifests.
//
// Model files are cut into 256 KiB chunks and named by the SHA-256 of the whole file (Hugging
// Face lists it for every GGUF), so the same file in any repository is one swarm. Every chunk a
// peer sends is checked against the manifest (tools/chunk_manifest.py) before it is used.

/** Published chunk hashes, by file SHA-256 (tools/chunk_manifest.py). */
export const MANIFESTS = 'https://raw.githubusercontent.com/anthony-firn/evolve-llm-manifests/main/v1/';
export const CHUNK = 256 * 1024;
export const PAGE_CHUNKS = 4096;
/** Largest request one peer serves at once, in chunks (4 MiB). */
export const MAX_REQUEST_CHUNKS = 16;
/** Data frames on the channel, under every browser's message size limit. */
export const FRAME = 64 * 1024;
export const PROTOCOL = 'evolve-swarm/1';

/** Chunk indices [start, end) covering the byte range [offset, offset + len) of a file. */
export function chunkSpan(offset, len) {
  return [Math.floor(offset / CHUNK), Math.ceil((offset + len) / CHUNK)];
}

/** Sorted, merged chunk ranges [[start, end), ...]. */
export class RangeSet {
  constructor(ranges = []) {
    this.r = [];
    for (const [s, e] of ranges) this.add(s, e);
  }

  add(s, e) {
    if (!(e > s)) return;
    const out = [];
    let placed = false;
    for (const [a, b] of this.r) {
      if (b < s) out.push([a, b]);
      else if (a > e) {
        if (!placed) { out.push([s, e]); placed = true; }
        out.push([a, b]);
      } else {
        s = Math.min(s, a);
        e = Math.max(e, b);
      }
    }
    if (!placed) out.push([s, e]);
    this.r = out.sort((x, y) => x[0] - y[0]);
  }

  has(s, e) {
    return this.r.some(([a, b]) => a <= s && e <= b);
  }

  get size() {
    return this.r.reduce((n, [a, b]) => n + b - a, 0);
  }

  toJSON() {
    return this.r.map(([a, b]) => [a, b]);
  }
}

/** A data frame: [request id u32][byte offset in the response u32][bytes]. */
export function encodeFrame(id, at, bytes) {
  const out = new Uint8Array(8 + bytes.byteLength);
  const v = new DataView(out.buffer);
  v.setUint32(0, id);
  v.setUint32(4, at);
  out.set(bytes, 8);
  return out;
}

export function decodeFrame(buf) {
  const u = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  const v = new DataView(u.buffer, u.byteOffset, u.byteLength);
  return { id: v.getUint32(0), at: v.getUint32(4), bytes: u.subarray(8) };
}

/**
 * Control messages are JSON text: hello {files: {sha: ranges}}, have {sha, ranges},
 * req {id, sha, s, e}, nope {id}. Anything else, or anything malformed, is null.
 */
export function parseControl(text) {
  let m;
  try { m = JSON.parse(text); } catch { return null; }
  if (!m || typeof m !== 'object') return null;
  const sha = (x) => typeof x === 'string' && /^[0-9a-f]{64}$/.test(x);
  const ranges = (x) => Array.isArray(x) && x.length <= 100000 && x.every((r) => Array.isArray(r) && r.length === 2 && Number.isInteger(r[0]) && Number.isInteger(r[1]) && r[0] >= 0 && r[1] > r[0]);
  const uint = (x) => Number.isInteger(x) && x >= 0 && x < 2 ** 32;
  switch (m.t) {
    case 'hello':
      if (m.v !== PROTOCOL || !m.files || typeof m.files !== 'object') return null;
      if (!Object.entries(m.files).every(([k, v]) => sha(k) && ranges(v))) return null;
      return { t: 'hello', files: m.files };
    case 'have':
      return sha(m.sha) && ranges(m.ranges) ? { t: 'have', sha: m.sha, ranges: m.ranges } : null;
    case 'req':
      return uint(m.id) && sha(m.sha) && uint(m.s) && uint(m.e) && m.e > m.s && m.e - m.s <= MAX_REQUEST_CHUNKS
        ? { t: 'req', id: m.id, sha: m.sha, s: m.s, e: m.e } : null;
    case 'nope':
      return uint(m.id) ? { t: 'nope', id: m.id } : null;
    default:
      return null;
  }
}

const hex = (buf) => Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, '0')).join('');

export async function sha256(bytes) {
  return new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
}

const K = Int32Array.from([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

/** SHA-256 fed in parts, for files too large to hold in memory (Web Crypto digests one buffer). */
export class Sha256 {
  constructor() {
    // Int32 throughout: the engine keeps the arithmetic in integers.
    this.h = Int32Array.from([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
    this.w = new Int32Array(64);
    this.buf = new Uint8Array(64);
    this.n = 0;
    this.len = 0;
  }

  block(b, o) {
    const w = this.w, h = this.h;
    for (let i = 0; i < 16; i++) w[i] = (b[o + 4 * i] << 24) | (b[o + 4 * i + 1] << 16) | (b[o + 4 * i + 2] << 8) | b[o + 4 * i + 3];
    for (let i = 16; i < 64; i++) {
      const x = w[i - 15], y = w[i - 2];
      w[i] = (w[i - 16] + ((x >>> 7 | x << 25) ^ (x >>> 18 | x << 14) ^ (x >>> 3)) + w[i - 7] + ((y >>> 17 | y << 15) ^ (y >>> 19 | y << 13) ^ (y >>> 10))) | 0;
    }
    let a = h[0], b2 = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
    for (let i = 0; i < 64; i++) {
      const t1 = (k + ((e >>> 6 | e << 26) ^ (e >>> 11 | e << 21) ^ (e >>> 25 | e << 7)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) | 0;
      const t2 = (((a >>> 2 | a << 30) ^ (a >>> 13 | a << 19) ^ (a >>> 22 | a << 10)) + ((a & b2) ^ (a & c) ^ (b2 & c))) | 0;
      k = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b2; b2 = a; a = (t1 + t2) | 0;
    }
    h[0] = (h[0] + a) | 0; h[1] = (h[1] + b2) | 0; h[2] = (h[2] + c) | 0; h[3] = (h[3] + d) | 0;
    h[4] = (h[4] + e) | 0; h[5] = (h[5] + f) | 0; h[6] = (h[6] + g) | 0; h[7] = (h[7] + k) | 0;
  }

  update(data) {
    this.len += data.length;
    let i = 0;
    if (this.n) {
      i = Math.min(64 - this.n, data.length);
      this.buf.set(data.subarray(0, i), this.n);
      this.n += i;
      if (this.n < 64) return this;
      this.block(this.buf, 0);
      this.n = 0;
    }
    for (; i + 64 <= data.length; i += 64) this.block(data, i);
    if (i < data.length) {
      this.buf.set(data.subarray(i), 0);
      this.n = data.length - i;
    }
    return this;
  }

  /** The hash as hex. */
  hex() {
    const bits = this.len * 8;
    const pad = new Uint8Array((this.n < 56 ? 64 : 128) - this.n);
    pad[0] = 0x80;
    const v = new DataView(pad.buffer);
    v.setUint32(pad.length - 8, Math.floor(bits / 2 ** 32));
    v.setUint32(pad.length - 4, bits >>> 0);
    this.update(pad);
    return Array.from(this.h, (x) => (x >>> 0).toString(16).padStart(8, '0')).join('');
  }
}

/** Whether a `size`-byte file read by `read(offset, length)` (bytes) has SHA-256 `sha` (hex). */
export async function fileMatches(size, read, sha, onProgress = () => {}, signal) {
  const h = new Sha256();
  for (let at = 0; at < size; at += 8 << 20) {
    // Let other work (a pause) in between blocks.
    if (at) await new Promise((r) => setTimeout(r, 0));
    signal?.throwIfAborted();
    h.update(await read(at, Math.min(8 << 20, size - at)));
    onProgress(Math.min(size, at + (8 << 20)));
  }
  return h.hex() === sha;
}

/**
 * The published chunk hashes: index.json per file (trusted, from the manifests repository over
 * TLS) and pages of 4096 chunk hashes, each checked against the index before use.
 */
export class Manifests {
  constructor(base, { fetchFn = (...a) => fetch(...a) } = {}) {
    this.base = base.endsWith('/') ? base : base + '/';
    this.fetchFn = fetchFn;
    this.indexes = new Map();
    this.pages = new Map();
  }

  /** The index of a file, or null when no manifest is published for it. */
  async index(sha) {
    if (!this.indexes.has(sha)) {
      this.indexes.set(sha, (async () => {
        const res = await this.fetchFn(`${this.base}${sha}/index.json`);
        if (res.status === 404) return null;
        if (!res.ok) throw new Error(`manifest index: HTTP ${res.status}`);
        const ix = await res.json();
        if (ix.format !== 'evolve-llm-chunks/1' || ix.sha256 !== sha || ix.chunk !== CHUNK || ix.page_chunks !== PAGE_CHUNKS) return null;
        return ix;
      })().catch((e) => { this.indexes.delete(sha); throw e; }));
    }
    return this.indexes.get(sha);
  }

  /** The 32-byte hashes of page `n` of a file, checked against its index. */
  async page(sha, n) {
    const key = `${sha}/${n}`;
    if (!this.pages.has(key)) {
      this.pages.set(key, (async () => {
        const ix = await this.index(sha);
        if (!ix || !ix.pages[n]) throw new Error('no manifest for this part of the file');
        const res = await this.fetchFn(`${this.base}${sha}/${n}.bin`);
        if (!res.ok) throw new Error(`manifest page: HTTP ${res.status}`);
        const bytes = new Uint8Array(await res.arrayBuffer());
        if (hex(await sha256(bytes)) !== ix.pages[n]) throw new Error('a manifest page does not match its index');
        return bytes;
      })().catch((e) => { this.pages.delete(key); throw e; }));
    }
    return this.pages.get(key);
  }

  /** True when `bytes` are exactly chunks [s, e) of the file. */
  async verify(sha, s, e, bytes) {
    const ix = await this.index(sha);
    if (!ix) return false;
    const want = Math.min(e * CHUNK, ix.size) - s * CHUNK;
    if (bytes.byteLength !== want) return false;
    for (let c = s; c < e; c++) {
      const page = await this.page(sha, Math.floor(c / PAGE_CHUNKS));
      const i = (c % PAGE_CHUNKS) * 32;
      const got = await sha256(bytes.subarray((c - s) * CHUNK, Math.min((c - s + 1) * CHUNK, bytes.byteLength)));
      for (let k = 0; k < 32; k++) if (got[k] !== page[i + k]) return false;
    }
    return true;
  }
}
