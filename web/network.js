// Read-only public web access. No ambient cookies, credentials, redirects or private URLs.
export function publicUrl(value) {
  const u = new URL(String(value || '').trim());
  if (!['https:', 'http:'].includes(u.protocol) || u.username || u.password) throw new Error('Use a public HTTP(S) URL without credentials.');
  const host = u.hostname.toLowerCase().replace(/^\[|\]$/g, '').replace(/\.$/, '');
  if (host === 'localhost' || !host.includes('.') || /(?:^|\.)(?:localhost|local|internal|test|invalid)$/.test(host) || host.includes(':') ||
      /^(?:0|10|127|169\.254|192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))\./.test(host))
    throw new Error('Private and local network addresses are unavailable.');
  if (/^\d+\.\d+\.\d+\.\d+$/.test(host)) {
    const [a,b,c]=host.split('.').map(Number);
    if (a>=224 || (a===192 && b===0 && [0,2].includes(c)) || (a===198 && [18,19].includes(b)) || (a===198 && b===51 && c===100) || (a===203 && b===0 && c===113)) throw new Error('Reserved network addresses are unavailable.');
  }
  u.hash = ''; return u.href;
}
const LINK = /https?:\/\/[^\s"'<>`)\]}]+/g;
const DOMAIN = /\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b/gi;
// A name typed without https:// counts as a site with www. or one of these endings, so a file
// name (README.md, main.py, Makefile.in) does not.
const SUFFIX = /\.(?:com|org|net|edu|gov|mil|int|io|dev|app|ai|co|me|tv|info|biz|xyz|tech|site|online|page|news|blog|wiki|cloud|ly|gg|fm|uk|us|ca|de|fr|es|it|nl|se|no|fi|dk|ru|ua|jp|cn|kr|au|nz|br|mx|ar|ch|at|be|ie|pt|cz|gr|tr|il|za|sg|hk|tw|eu|example)$/i;
const site = (host) => host.toLowerCase().replace(/^www\./, '');
/**
 * Why opening `url` needs the person's yes, or '' when it does not. A site learns the address it
 * is asked for, so an address the model wrote can carry data out (a private file, the chat).
 * Without asking: an address from the person's messages (`person`), a search result or page
 * opened (`found`, and its site's front page), or a link in a page shown (`seen`), exactly as it
 * came; and a short address (query and fragment up to 64 characters, path up to 120) on a site
 * the person named or on Wikipedia, whose request logs no one else can read. A page can still
 * list addresses for the model to choose from; see docs/browser.md.
 */
export function needsConsent(url, { person = [], found = [], seen = [] } = {}) {
  const u = new URL(url);
  const exact = new Set(), named = new Set();
  const add = (href) => {
    try {
      const k = new URL(String(href).replace(/[.,;:!?]+$/, ''));
      exact.add(k.href);
      return k;
    } catch { return null; /* not an address */ }
  };
  for (const t of person) {
    for (const m of String(t).matchAll(LINK)) { const k = add(m[0]); if (k) named.add(site(k.hostname)); }
    for (const m of String(t).matchAll(DOMAIN)) if (/^www\./i.test(m[0]) || SUFFIX.test(m[0])) named.add(site(m[0]));
  }
  if (found === null) return named.has(site(u.hostname)) ? '' : 'not named';
  for (const f of found) { const k = add(f); if (k) exact.add(`${k.origin}/`); }
  for (const t of seen) for (const m of String(t).matchAll(LINK)) add(m[0]);
  if (exact.has(u.href)) return '';
  // Only the names given: another name under a site (a subdomain) can spell out data.
  const host = site(u.hostname);
  const wiki = /^(?:[a-z]{2,3}(?:-[a-z]{2,8})?\.)?(?:m\.)?wikipedia\.org$/.test(host);
  if (!(named.has(host) || wiki) || u.username || u.password || u.port) return `${u.hostname} is not a site you named`;
  if (u.search.length + u.hash.length > 64 || u.pathname.length > 120) return 'the address is long, and the assistant wrote part of it';
  return '';
}
/**
 * The text of a web tool's result that may vouch for addresses (needsConsent's `seen`): only what
 * a provider returned (results, a page), never the tool's own message (no results, no article, an
 * error), which can repeat what the model asked for.
 */
export function providerText(result) {
  return result?.sources?.length ? String(result.text || '') : '';
}
// `t` and each percent-decoding of it until it stops changing (every run of %XX decoded on its
// own, so a stray % cannot stop it).
function decodings(t) {
  const out = [String(t)];
  for (let i = 0; i < 8; i++) {
    const d = out.at(-1).replace(/(?:%[0-9a-f]{2})+/gi, (m) => { try { return decodeURIComponent(m); } catch { return m; } });
    if (d === out.at(-1)) break;
    out.push(d);
  }
  return out;
}
/**
 * What a web tool's result may vouch for (needsConsent's `seen`, and addresses for `found`): the
 * provider's text (providerText) and results, less every address the call itself asked with. A
 * page or result that repeats the address or query it was asked for (a title, a search or 404
 * page) would otherwise vouch for whatever the model put there. `args`: the call's {url, query}.
 */
export function vouched(result, args = {}) {
  const asked = [args.url, args.query].filter((a) => typeof a === 'string' && a).flatMap(decodings).join('\n').toLowerCase();
  const echoed = (link) => {
    let href = '';
    try { href = new URL(link).href; } catch { /* compared as written */ }
    return [link, href].filter(Boolean).flatMap(decodings).some((d) => asked.includes(d.toLowerCase()));
  };
  const text = providerText(result).replace(LINK, (m) => (echoed(m.replace(/[.,;:!?]+$/, '')) ? '' : m));
  const sources = (result?.sources || []).filter((src) => src?.url && (src.url === args.url || !echoed(src.url)));
  return { text, sources };
}
/** Whether the person named the site of `url` in their messages (`person`, as needsConsent). */
export function namedSite(url, person = []) {
  try { return !needsConsent(url, { person, found: null }); } catch { return false; }
}
export function requestOptions(opts = {}) {
  const timeout = AbortSignal.timeout(Math.min(30000, Math.max(1, opts.timeoutMs || 15000)));
  const signal = opts.signal ? AbortSignal.any([opts.signal, timeout]) : timeout;
  return { signal, credentials: 'omit', redirect: 'error', referrerPolicy: 'no-referrer', cache: 'no-store' };
}
export async function boundedText(res, maxBytes = 65536, truncate = false) {
  if (!res.body?.getReader) {
    const text = await res.text();
    if (new TextEncoder().encode(text).byteLength > maxBytes && !truncate) throw new Error('Response exceeds the size limit.');
    return text.slice(0, maxBytes);
  }
  const reader = res.body.getReader(), decoder = new TextDecoder(); let count = 0, out = '';
  try {
    for (;;) {
      const { done, value } = await reader.read(); if (done) break;
      const remaining = maxBytes - count;
      if (value.length > remaining) {
        if (!truncate) throw new Error('Response exceeds the size limit.');
        out += decoder.decode(value.subarray(0, remaining), { stream: true }); break;
      }
      count += value.length; out += decoder.decode(value, { stream: true });
      if (count === maxBytes && truncate) break;
    }
    return out + decoder.decode();
  } finally { await reader.cancel().catch(() => {}); }
}
