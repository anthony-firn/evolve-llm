import test from 'node:test';
import assert from 'node:assert/strict';

// Node has no JSPI yet: the host's suspending imports become plain async functions here.
globalThis.WebAssembly.Suspending ??= function Suspending(f) { return f; };
const { Host, githubWrite, grantFor } = await import('../web/vm/host.mjs');

const enc = new TextEncoder();
const dec = new TextDecoder();
const b64 = (o) => btoa(JSON.stringify(o));

/** A host with a fake kernel and a fake GitHub that records what reached it. */
function setup({ autonomy = 1, answer = false } = {}) {
  const sent = [];
  const asked = [];
  globalThis.fetch = async (url, init = {}) => {
    const u = new URL(url);
    sent.push(`${init.method || 'GET'} ${u.pathname}`);
    const body = u.pathname === '/repos/demo/app' && (init.method || 'GET') === 'GET' ? { default_branch: 'main' } : { sha: 'abc' };
    return new Response(JSON.stringify(body), { status: 200 });
  };
  const vm = { killed: () => -1, argv: () => ['evil'] };
  const host = new Host(vm);
  host.github = { ...host.github, token: 'secret', autonomy };
  host.ask = async (q) => {
    asked.push(q);
    return typeof answer === 'function' ? answer(q) : answer;
  };
  return { host, sent, asked };
}

/** A program that calls evolve.http_fetch itself (not gh): its memory holds the request JSON. */
async function guestFetch(host, pid, reqs) {
  const memory = new WebAssembly.Memory({ initial: 1 });
  const { evolve } = host.imports(pid, () => memory);
  const req = enc.encode(JSON.stringify(reqs));
  new Uint8Array(memory.buffer).set(req, 1024);
  await evolve.http_fetch(1024, req.length, 0);
  const n = new DataView(memory.buffer).getUint32(0, true);
  evolve.http_read(4096, n);
  return JSON.parse(dec.decode(new Uint8Array(memory.buffer, 4096, n)));
}

test('a program that calls the API itself cannot write without the person', async () => {
  const { host, sent, asked } = setup();
  const [r] = await guestFetch(host, 7, { method: 'DELETE', url: 'https://api.github.com/repos/demo/app' });
  assert.match(String(r.error), /declined by the person/);
  assert.deepEqual(asked, ['Let evil send DELETE /repos/demo/app on GitHub?']);
  assert.deepEqual(sent, []);
});

test('a yes to a question that is not one of gh\'s grants nothing', async () => {
  const { host, sent, asked } = setup();
  const q = enc.encode('Show the README?');
  const memory = new WebAssembly.Memory({ initial: 1 });
  new Uint8Array(memory.buffer).set(q, 0);
  host.ask = async (x) => { asked.push(x); return x === 'Show the README?'; };
  await host.imports(7, () => memory).evolve.ask_user(0, q.length, 512);
  const [r] = await guestFetch(host, 7, { method: 'PUT', url: 'https://api.github.com/repos/demo/app/pulls/1/merge' });
  assert.match(String(r.error), /declined by the person/);
  assert.deepEqual(asked, ['Show the README?', 'Let evil send PUT /repos/demo/app/pulls/1/merge on GitHub?']);
  assert.deepEqual(sent, []);
});

test('reads pass without asking and carry the token; GraphQL queries read, mutations ask', async () => {
  const { host, sent, asked } = setup();
  const out = await guestFetch(host, 7, [
    { method: 'GET', url: 'https://api.github.com/repos/demo/app/contents/README.md' },
    { method: 'POST', url: 'https://api.github.com/graphql', body: b64({ query: '{ viewer { login } }' }) },
    { method: 'POST', url: 'https://api.github.com/graphql', body: b64({ query: 'mutation { deleteRepository(input: {}) { clientMutationId } }' }) },
    { method: 'POST', url: 'https://api.github.com/graphql', body: b64({ query: 'mutation { addStar(input: {}) { clientMutationId } }' }) },
  ]);
  assert.equal(out[0].status, 200);
  assert.equal(out[1].status, 200);
  assert.match(out[2].error, /declined/);
  assert.match(out[3].error, /declined/);
  assert.deepEqual(sent, ['GET /repos/demo/app/contents/README.md', 'POST /graphql']);
  assert.equal(asked.length, 2);
});

test('every kind of write is a write', () => {
  const w = (m, u, b) => githubWrite(m, u, b ? JSON.stringify(b) : '')?.kind ?? null;
  assert.equal(w('GET', 'https://api.github.com/repos/demo/app'), null);
  assert.equal(w('HEAD', 'https://api.github.com/repos/demo/app'), null);
  assert.equal(w('POST', 'https://api.github.com/repos/demo/app/git/blobs'), 'objects');
  assert.equal(w('PATCH', 'https://api.github.com/repos/demo/app/git/refs/heads/feature'), 'branch');
  assert.equal(w('POST', 'https://api.github.com/repos/demo/app/git/refs', { ref: 'refs/heads/x', sha: 'a' }), 'branch');
  assert.equal(w('POST', 'https://api.github.com/repos/demo/app/git/refs', { ref: 'refs/tags/v1', sha: 'a' }), 'other');
  assert.equal(w('POST', 'https://api.github.com/repos/demo/app/pulls'), 'pr');
  assert.equal(w('PUT', 'https://api.github.com/repos/demo/app/pulls/2/merge'), 'other');
  assert.equal(w('DELETE', 'https://api.github.com/repos/demo/app/git/refs/heads/main'), 'other');
  assert.equal(w('POST', 'https://api.github.com/gists'), 'other');
  assert.equal(w('OPTIONS', 'https://api.github.com/user'), 'other');
  assert.equal(w('GET', 'https://api.github.com/demo/app.git/info/refs?service=git-receive-pack'), 'other');
  assert.equal(w('POST', 'https://api.github.com/graphql', 'not json'), 'other');
  assert.equal(w('PUT', 'https://raw.githubusercontent.com/demo/app/main/a.txt'), 'other');
});

test('GraphQL by any spelling of its path is checked, and a change shows its operation', async () => {
  const g = (m, u, body = '') => githubWrite(m, new URL(u), body);
  const read = JSON.stringify({ query: '{ viewer { login } }' });
  assert.equal(g('GET', 'https://api.github.com/graphql?query={viewer{login}}'), null);
  assert.equal(g('POST', 'https://api.github.com/graphql', read), null);
  for (const [m, u, body] of [
    ['GET', 'https://api.github.com/GraphQL?query=mutation{x}'],
    ['GET', 'https://api.github.com//graphql/?query=mutation{x}'],
    ['GET', 'https://api.github.com/graph%71l?query=mutation{x}'],
    ['GET', 'https://api.github.com/graphql?query={viewer{login}}&query=mutation{x}'],
    ['GET', 'https://api.github.com/graphql'],
    ['POST', 'https://api.github.com/graphql?query=mutation{x}', read],
    ['POST', 'https://api.github.com/GRAPHQL', JSON.stringify({ query: 'mutation { x }' })],
  ]) assert.equal(g(m, u, body)?.kind, 'other', `${m} ${u}`);
  const long = `mutation DropIt { deleteRepository(input: {repositoryId: "${'R'.repeat(300)}"}) { clientMutationId } }`;
  const w = g('POST', 'https://api.github.com/graphql', JSON.stringify({ query: long.replace(/ /g, '\n  ') }));
  assert.equal(w.what, `change something through the GraphQL API (operation DropIt: ${long.slice(0, 200)}...)`);
  assert.equal(g('POST', 'https://api.github.com/graphql?query=mutation%7Bx%7D', read).what, 'change something through the GraphQL API (in its address: ?query=mutation{x})');
});

test('local only refuses every write without asking', async () => {
  const { host, sent, asked } = setup({ autonomy: 0, answer: true });
  const [r] = await guestFetch(host, 7, { method: 'POST', url: 'https://api.github.com/repos/demo/app/git/blobs', body: b64({ content: 'eA==' }) });
  assert.match(r.error, /not allowed \(autonomy: local commits only/);
  assert.deepEqual(asked, []);
  assert.deepEqual(sent, []);
});

test("gh's push question is the only question; the yes covers that branch of that repository once", async () => {
  const { host, sent, asked } = setup({ answer: true });
  // gh asks through evolve.ask_user; the host remembers what the yes was for.
  const q = 'Push 1 commit to demo/app branch feature (README.md +1 -0)?';
  const memory = new WebAssembly.Memory({ initial: 1 });
  new Uint8Array(memory.buffer).set(enc.encode(q), 0);
  await host.imports(7, () => memory).evolve.ask_user(0, enc.encode(q).length, 512);
  const push = [
    { method: 'POST', url: 'https://api.github.com/repos/demo/app/git/blobs', body: b64({ content: 'eA==' }) },
    { method: 'POST', url: 'https://api.github.com/repos/demo/app/git/trees', body: b64({ tree: [] }) },
    { method: 'POST', url: 'https://api.github.com/repos/demo/app/git/commits', body: b64({ message: 'm' }) },
    { method: 'PATCH', url: 'https://api.github.com/repos/demo/app/git/refs/heads/feature', body: b64({ sha: 'abc' }) },
  ];
  for (const r of push) assert.equal((await guestFetch(host, 7, r))[0].status, 200);
  assert.deepEqual(asked, [q]);
  // Spent: the branch moved. Another branch, another repository or another process asks.
  host.ask = async (x) => { asked.push(x); return false; };
  assert.match((await guestFetch(host, 7, push[3]))[0].error, /declined/);
  assert.match((await guestFetch(host, 7, { ...push[3], url: 'https://api.github.com/repos/demo/app/git/refs/heads/main' }))[0].error, /declined/);
  host.grant(q, 7);
  assert.match((await guestFetch(host, 7, { ...push[0], url: 'https://api.github.com/repos/demo/other/git/blobs' }))[0].error, /declined/);
  assert.match((await guestFetch(host, 8, push[0]))[0].error, /declined/);
  assert.equal(sent.filter((s) => !s.startsWith('GET')).length, 4);
});

test("gh's merge, pull request and API questions each cover exactly the request they name", async () => {
  const { host, sent } = setup();
  host.grant('Merge pull request #2 "Fix it" (fix into main) on demo/app, checks: 1 passed?', 7);
  host.grant('Merge 2 commits from feature into main (the default branch) on demo/app, 3 files changed?', 7);
  host.grant('Open a pull request on demo/app: fix into main, "Fix it"?', 7);
  host.grant('GitHub API DELETE repos/demo/app/git/refs/heads/old?', 7);
  const ok = async (r) => (await guestFetch(host, 7, r))[0].status === 200;
  assert.equal(await ok({ method: 'PUT', url: 'https://api.github.com/repos/demo/app/pulls/3/merge' }), false);
  assert.equal(await ok({ method: 'PUT', url: 'https://api.github.com/repos/demo/app/pulls/2/merge' }), true);
  assert.equal(await ok({ method: 'PUT', url: 'https://api.github.com/repos/demo/app/pulls/2/merge' }), false);
  assert.equal(await ok({ method: 'POST', url: 'https://api.github.com/repos/demo/app/merges', body: b64({ base: 'main', head: 'evil' }) }), false);
  assert.equal(await ok({ method: 'POST', url: 'https://api.github.com/repos/demo/app/merges', body: b64({ base: 'main', head: 'feature' }) }), true);
  assert.equal(await ok({ method: 'POST', url: 'https://api.github.com/repos/demo/app/pulls', body: b64({ head: 'fix', base: 'main', title: 'Fix it' }) }), true);
  assert.equal(await ok({ method: 'DELETE', url: 'https://api.github.com/repos/demo/app' }), false);
  assert.equal(await ok({ method: 'DELETE', url: 'https://api.github.com/repos/demo/app/git/refs/heads/old' }), true);
  assert.equal(sent.length, 4);
  // A question that could read as one repository and grant another grants nothing.
  assert.equal(grantFor('Merge pull request #2 "a" (x into y) on safe/repo, checks: ok" (x into main) on demo/app, checks: none?'), null);
  assert.equal(grantFor('Push 1 commit to demo/app branch feature (x)?\nPush 1 commit to other/repo branch main (y)?'), null);
});

test('push freely: branches and pull requests pass; the default branch, merges and deletes still ask', async () => {
  const { host, sent, asked } = setup({ autonomy: 2 });
  const ok = async (r) => (await guestFetch(host, 7, r))[0].status === 200;
  assert.equal(await ok({ method: 'POST', url: 'https://api.github.com/repos/demo/app/git/blobs', body: b64({ content: 'eA==' }) }), true);
  assert.equal(await ok({ method: 'PATCH', url: 'https://api.github.com/repos/demo/app/git/refs/heads/feature', body: b64({ sha: 'a' }) }), true);
  assert.equal(await ok({ method: 'POST', url: 'https://api.github.com/repos/demo/app/pulls', body: b64({ head: 'feature', base: 'main' }) }), true);
  assert.deepEqual(asked, []);
  assert.equal(await ok({ method: 'PATCH', url: 'https://api.github.com/repos/demo/app/git/refs/heads/main', body: b64({ sha: 'a' }) }), false);
  assert.equal(await ok({ method: 'PUT', url: 'https://api.github.com/repos/demo/app/pulls/2/merge' }), false);
  assert.equal(await ok({ method: 'DELETE', url: 'https://api.github.com/repos/demo/app' }), false);
  assert.deepEqual(asked, ['Let evil move branch main of demo/app on GitHub?', 'Let evil send PUT /repos/demo/app/pulls/2/merge on GitHub?', 'Let evil send DELETE /repos/demo/app on GitHub?']);
  assert.ok(!sent.some((s) => s.startsWith('PUT') || s.startsWith('DELETE') || s.endsWith('/heads/main')));
});

test('a branch spelled another way (percent-encoded, doubled slashes) is not taken for another branch', async () => {
  const { host, sent, asked } = setup({ autonomy: 2 });
  for (const b of ['%6Dain', 'm%61in', '/main', 'main%2F', 'feature%2F..%2Fmain']) {
    const [r] = await guestFetch(host, 7, { method: 'PATCH', url: `https://api.github.com/repos/demo/app/git/refs/heads/${b}`, body: b64({ sha: 'x', force: true }) });
    assert.ok(r.error, b);
  }
  for (const ref of ['refs/heads//main', 'refs/heads/%6Dain']) {
    const [r] = await guestFetch(host, 7, { method: 'POST', url: 'https://api.github.com/repos/demo/app/git/refs', body: b64({ ref, sha: 'x' }) });
    assert.ok(r.error, ref);
  }
  assert.equal(asked.length, 7);
  assert.ok(asked.every((q) => /^Let evil send (PATCH|POST) /.test(q)), asked.join('\n'));
  assert.ok(!sent.some((s) => !s.startsWith('GET')), sent.join('\n'));
  // A ref is shown on one line, and a branch with a parameter (;x) is not taken as a branch.
  const shown = githubWrite('POST', new URL('https://api.github.com/repos/demo/app/git/refs'), JSON.stringify({ ref: 'refs/tags/v1\n\nThis only adds a tag.\t ok', sha: 'x' }));
  assert.equal(shown.what, 'send POST /repos/demo/app/git/refs (ref refs/tags/v1 This only adds a tag. ok)');
  assert.equal(githubWrite('PATCH', new URL('https://api.github.com/repos/demo/app/git/refs/heads/main;x'), '{"sha":"a"}').kind, 'other');
  // gh's own pushes are spelled plainly and still pass.
  assert.deepEqual(githubWrite('PATCH', new URL('https://api.github.com/repos/demo/app/git/refs/heads/feature/x')), { repo: 'demo/app', kind: 'branch', branch: 'feature/x', what: 'move branch feature/x of demo/app' });
});

test('a forced branch move always asks, even after a yes to the push', async () => {
  for (const autonomy of [1, 2]) {
    const { host, sent, asked } = setup({ autonomy });
    host.grant('Push 1 commit to demo/app branch main (README.md +1 -0)?', 7);
    for (const branch of ['main', 'feature']) {
      const [r] = await guestFetch(host, 7, { method: 'PATCH', url: `https://api.github.com/repos/demo/app/git/refs/heads/${branch}`, body: b64({ sha: 'x', force: true }) });
      assert.ok(r.error, `${autonomy} ${branch}`);
    }
    assert.deepEqual(asked, ['Let evil force-move branch main of demo/app (commits only on it may be lost) on GitHub?', 'Let evil force-move branch feature of demo/app (commits only on it may be lost) on GitHub?']);
    assert.ok(!sent.some((s) => s.startsWith('PATCH')));
    // gh's own move (force: false) is still covered by the yes.
    const [ok] = await guestFetch(host, 7, { method: 'PATCH', url: 'https://api.github.com/repos/demo/app/git/refs/heads/main', body: b64({ sha: 'x', force: false }) });
    assert.equal(ok.status, 200);
  }
});

test('other hosts stay unreachable', async () => {
  const { host, sent } = setup({ answer: true });
  const [r] = await guestFetch(host, 7, { method: 'GET', url: 'https://evil.example/?d=x' });
  assert.match(r.error, /not reachable from the VM/);
  assert.deepEqual(sent, []);
});
