#!/usr/bin/env node
/**
 * Claude CLI bridge service — isolated one-shot runs.
 *
 * Each HTTP request runs its own `claude -p` process: prompt on stdin,
 * stream-json on stdout, killed on timeout/disconnect. No shared CLI
 * session — requests can never contaminate each other (a previous design
 * kept one persistent CLI per model; unrelated requests then shared one
 * conversation, so a wrong conclusion in one request anchored later ones
 * and one client's code leaked into another's context).
 *
 * The CLI runs as a pure completion engine:
 *  - request `system` text goes in the REAL system slot (--system-prompt),
 *    not inside the user message, so platform tool protocols are obeyed;
 *  - every built-in tool is disabled (--disallowed-tools) and cwd is an
 *    empty sandbox dir — the CLI cannot "helpfully" search ITS filesystem
 *    and conclude the caller's files don't exist.
 * Callers send self-contained prompts (BridgeProvider._flatten inlines the
 * whole conversation), so no session memory is needed.
 *
 * Requests are routed on the model id (mirroring the VS Code bridge
 * extension): "codex[:sub]" runs the Codex CLI one-shot; "copilot..." is
 * rejected with a pointer to the extension; anything else is a Claude model.
 *
 * Single process, single port: this is the only thing CodeForge talks to.
 *
 * Usage:  node claude_service.js         (listens on http://localhost:3998)
 * Env:    BRIDGE_PORT, CLAUDE_MODEL, BRIDGE_MAX_CONCURRENT
 */

const { createServer } = require('node:http');
const { spawn } = require('node:child_process');
const { readdirSync, existsSync, readFileSync, unlinkSync, mkdtempSync } = require('node:fs');
const { join } = require('node:path');
const { homedir, tmpdir } = require('node:os');

const SERVICE_PORT = Number(process.env.BRIDGE_PORT) || 3998;
const DEFAULT_MODEL = process.env.CLAUDE_MODEL || 'claude-sonnet-5';
// Shorter than BridgeProvider's 300s client timeout so the caller gets a clean
// error (and retries) instead of both sides giving up simultaneously.
const TURN_TIMEOUT_MS = 240000;
// Concurrent CLI runs; beyond this, requests queue FIFO. One-shot spawns are
// independent, so parallel turns are safe — this only bounds fork pressure.
const MAX_CONCURRENT = Number(process.env.BRIDGE_MAX_CONCURRENT) || 4;

// Every built-in tool: the bridge serves completions, never agentic actions.
const DISALLOWED_TOOLS =
  'Task,Bash,Glob,Grep,Read,Edit,MultiEdit,Write,NotebookEdit,' +
  'WebFetch,WebSearch,TodoWrite';

const ts = () => new Date().toISOString().slice(11, 19);
const log = (...a) => console.log(`[${ts()}]`, ...a);
const logErr = (...a) => console.error(`[${ts()}]`, ...a);

// Every directory on PATH plus the usual install spots — a standalone CLI
// install (npm i -g @anthropic-ai/claude-code, homebrew, ~/.local/bin) works
// with no VS Code on the machine; the VS Code extension bundle is just one
// more place to look.
function findOnPath(name) {
  const dirs = (process.env.PATH || '').split(':').concat([
    '/usr/local/bin', '/opt/homebrew/bin',
    join(homedir(), '.local', 'bin'), join(homedir(), '.npm-global', 'bin'),
  ]);
  for (const dir of dirs) {
    if (dir && existsSync(join(dir, name))) return join(dir, name);
  }
  return null;
}

function findClaudeBinary() {
  const onPath = findOnPath('claude');
  if (onPath) return onPath;
  const extDir = join(homedir(), '.vscode', 'extensions');
  if (existsSync(extDir)) {
    const entries = readdirSync(extDir)
      .filter(e => e.startsWith('anthropic.claude-code-'))
      .sort().reverse();
    for (const entry of entries) {
      const p = join(extDir, entry, 'resources', 'native-binary', 'claude');
      if (existsSync(p)) return p;
    }
  }
  return null;
}

// Locate the codex binary bundled with the OpenAI/Codex VS Code extension,
// falling back to common PATH locations — same search the bridge extension does.
function findCodexBinary() {
  const onPath = findOnPath('codex');
  if (onPath) return onPath;
  const extDir = join(homedir(), '.vscode', 'extensions');
  if (existsSync(extDir)) {
    const entries = readdirSync(extDir)
      .filter(e => e.startsWith('openai.chatgpt-'))
      .sort().reverse();
    for (const entry of entries) {
      const binRoot = join(extDir, entry, 'bin');
      if (!existsSync(binRoot)) continue;
      for (const platformDir of readdirSync(binRoot)) {
        const p = join(binRoot, platformDir, 'codex');
        if (existsSync(p)) return p;
      }
    }
  }
  return null;
}

const CLAUDE_BIN = findClaudeBinary();
const CODEX_BIN = findCodexBinary();
if (!CLAUDE_BIN) {
  console.error('ERROR: Cannot find claude binary. Install the Claude Code VS Code extension.');
  process.exit(1);
}
// Empty directory the CLI runs in: nothing to read even if a tool slipped by.
const SANDBOX_DIR = mkdtempSync(join(tmpdir(), 'claude-service-sandbox-'));
console.log(`Claude binary : ${CLAUDE_BIN}`);
console.log(`Codex binary  : ${CODEX_BIN || '(not found — codex models will error)'}`);
console.log(`Model         : ${DEFAULT_MODEL} (default; requests may pick another)`);
console.log(`Sandbox cwd   : ${SANDBOX_DIR}`);
console.log(`Mode          : isolated one-shot (max ${MAX_CONCURRENT} concurrent)`);

// Which backend fulfils a request? Routed on the model id, mirroring the
// VS Code bridge extension:
//   "codex" / "codex:<sub>"   → Codex CLI (one-shot `codex exec`)
//   "copilot..."              → unsupported here (needs the VS Code extension)
//   anything else             → one-shot Claude CLI run with that model
function resolveBackend(model) {
  const m = String(model).toLowerCase();
  if (m === 'codex' || m.startsWith('codex:') || m.startsWith('codex/')) return 'codex';
  if (m === 'copilot' || m.startsWith('copilot:') || m.startsWith('copilot/')) return 'copilot';
  return 'claude';
}

// ---------------------------------------------------------------------------
// Concurrency gate: bounds simultaneous CLI processes, FIFO beyond that.
const gate = { active: 0, queue: [], served: 0, failed: 0 };
function acquire() {
  return new Promise(resolve => {
    if (gate.active < MAX_CONCURRENT) { gate.active++; resolve(); }
    else gate.queue.push(resolve);
  });
}
function release() {
  const next = gate.queue.shift();
  if (next) next();          // hand the slot straight to the next waiter
  else gate.active--;
}

/**
 * One isolated CLI run. Prompt via stdin (argv has size limits; transcripts
 * don't), stream-json parsed off stdout:
 *   {"type":"stream_event", ...} deltas, then {"type":"result","result":"..."}.
 */
function runClaude(prompt, system, model, onDelta, signal) {
  return new Promise((resolve, reject) => {
    const args = [
      '-p',
      '--output-format', 'stream-json',
      '--include-partial-messages',
      '--verbose',
      '--model', model,
      '--disallowed-tools', DISALLOWED_TOOLS,
    ];
    // The request's system text is a real system prompt — replacing the CLI's
    // default agentic identity, which used to compete with platform tool
    // protocols delivered as user text.
    if (system) args.push('--system-prompt', system);

    const startedAt = Date.now();
    const child = spawn(CLAUDE_BIN, args,
                        { cwd: SANDBOX_DIR, env: { ...process.env, NO_COLOR: '1' } });
    let buf = '', settled = false, timedOut = false;

    const finish = (err, text) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      const secs = ((Date.now() - startedAt) / 1000).toFixed(1);
      if (err) {
        gate.failed++;
        logErr(`[service] turn FAILED after ${secs}s: ${err.message}`);
        reject(err);
      } else {
        gate.served++;
        log(`[service] turn done in ${secs}s (${text.length} chars, ${gate.served} served)`);
        resolve(text);
      }
    };

    const timer = setTimeout(() => {
      timedOut = true;
      logErr(`[service] turn timed out after ${TURN_TIMEOUT_MS / 1000}s; killing CLI`);
      child.kill('SIGKILL');
    }, TURN_TIMEOUT_MS);

    // Client gone → kill the run; one-shot processes make cancellation safe.
    if (signal) {
      signal.addEventListener('abort', () => {
        if (!settled) {
          log('[service] client disconnected; killing CLI run');
          child.kill('SIGKILL');
          finish(new Error('client disconnected'));
        }
      }, { once: true });
    }

    child.stdout.on('data', d => {
      buf += d.toString();
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for (const line of lines) {
        if (!line.trim()) continue;
        let msg;
        try { msg = JSON.parse(line); } catch { continue; }
        if (msg.type === 'stream_event' && onDelta) {
          const se = msg.event || {};
          if (se.type === 'content_block_delta' && se.delta?.type === 'text_delta' && se.delta.text) {
            onDelta(se.delta.text);
          }
        } else if (msg.type === 'result') {
          if (msg.is_error) {
            finish(new Error(`CLI turn failed: ${msg.result || msg.subtype || 'unknown error'}`));
          } else {
            finish(null, msg.result || '');
          }
        }
      }
    });
    child.stderr.on('data', d => {
      const line = d.toString().trim();
      if (line) logErr(`[cli] ${line.slice(0, 300)}`);
    });
    child.on('error', err => finish(new Error(`CLI spawn error: ${err.message}`)));
    child.on('close', code => {
      // Normal completion resolves on the result line; getting here first
      // means the CLI died without answering.
      finish(new Error(timedOut ? `CLI turn timed out after ${TURN_TIMEOUT_MS / 1000}s`
                                : `CLI exited with code ${code} before producing a result`));
    });

    log(`[service] turn starting (model ${model}): "${prompt.slice(0, 100).replace(/\n/g, ' ')}${prompt.length > 100 ? '…' : ''}"`);
    child.stdin.write(prompt);
    child.stdin.end();
  });
}

async function askClaude(prompt, system, model, onDelta, signal) {
  await acquire();
  try {
    return await runClaude(prompt, system, model, onDelta, signal);
  } finally {
    release();
  }
}

// One-shot `codex exec` — the same proven invocation the VS Code bridge
// extension uses (read-only sandbox; final message via --output-last-message).
function runCodex(prompt, system, model) {
  return new Promise((resolve, reject) => {
    if (!CODEX_BIN) {
      reject(new Error('Codex binary not found. Install the OpenAI Codex VS Code ' +
                       'extension (openai.chatgpt), or make the codex CLI available on PATH.'));
      return;
    }
    const outputPath = join(tmpdir(),
      `codex-bridge-${Date.now()}-${Math.random().toString(36).slice(2)}.txt`);
    const requestedModel = String(model).replace(/^codex[:/]?/i, '');
    const fullPrompt = [
      system ? `System instructions:\n${system}` : '',
      'The System instructions describe CodeForge platform tools. They are real tools ' +
        'available to the caller, even though this Codex process runs in an empty sandbox. ' +
        'When they require a raw JSON tool call, return that object exactly; do not claim a ' +
        'tool or catalog is unavailable based on this sandbox.',
      'Answer the user request. Do not modify files unless the prompt explicitly asks for code changes.',
      `User request:\n${prompt}`,
    ].filter(Boolean).join('\n\n');

    const args = [
      'exec',
      '--color', 'never',
      '--sandbox', 'read-only',
      '--skip-git-repo-check',
      // Same reasoning as the Claude path: cwd = an empty sandbox dir, not
      // wherever this service happens to run from. --sandbox read-only only
      // blocks WRITES — codex can still read/search its cwd on its own
      // initiative and answer as an independent agent investigating a real
      // filesystem, instead of treating the prompt (and our injected tool
      // JSON) as the whole task. An empty cwd leaves it nothing to find.
      '--cd', SANDBOX_DIR,
      '--output-last-message', outputPath,
    ];
    if (requestedModel) args.push('--model', requestedModel);
    args.push(fullPrompt);

    log(`[service] codex turn starting (model ${requestedModel || 'default'})`);
    const startedAt = Date.now();
    let stdout = '', stderr = '';
    // stdin must be closed, not piped — `codex exec` blocks waiting on an
    // open stdin and the turn never completes.
    const child = spawn(CODEX_BIN, args,
                        { cwd: SANDBOX_DIR, env: { ...process.env, NO_COLOR: '1' },
                          stdio: ['ignore', 'pipe', 'pipe'] });
    child.stdout.on('data', c => { stdout += c.toString(); });
    child.stderr.on('data', c => { stderr += c.toString(); });
    child.on('error', err => reject(new Error(`Failed to spawn Codex: ${err.message}`)));
    child.on('close', code => {
      if (code !== 0) {
        reject(new Error(`Codex exited with code ${code}: ${(stderr || stdout).slice(0, 500)}`));
        return;
      }
      let text = '';
      try { text = readFileSync(outputPath, 'utf8').trim(); }
      catch { text = stdout.trim(); }
      finally { try { unlinkSync(outputPath); } catch { /* ignore */ } }
      log(`[service] codex turn done in ${((Date.now() - startedAt) / 1000).toFixed(1)}s (${text.length} chars)`);
      resolve(text);
    });
  });
}

function cors(res) {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'POST, GET, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, anthropic-version, anthropic-beta, x-api-key');
}

function extractPrompt(p) {
  const msgs = p.messages || [];
  const last = [...msgs].reverse().find(m => m.role === 'user');
  if (!last) return '';
  const c = last.content;
  return typeof c === 'string' ? c : c.filter(b => b.type === 'text').map(b => b.text).join('\n');
}

const server = createServer((req, res) => {
  cors(res);
  if (req.method === 'OPTIONS') { res.writeHead(204); res.end(); return; }
  if (req.method === 'GET') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({
      status: 'claude-service running', port: SERVICE_PORT,
      mode: 'isolated one-shot',
      codex_available: !!CODEX_BIN,
      active: gate.active, queued: gate.queue.length,
      served: gate.served, failed: gate.failed,
    }));
    return;
  }
  if (req.method !== 'POST' || req.url !== '/v1/messages') {
    res.writeHead(404, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: 'Only POST /v1/messages is supported.' }));
    return;
  }

  let body = '';
  req.on('data', c => { body += c; });
  req.on('end', async () => {
    let p = {};
    try { p = JSON.parse(body); } catch {}
    const prompt = extractPrompt(p);
    const system = typeof p.system === 'string' ? p.system : '';
    const model = p.model || DEFAULT_MODEL;
    const backend = resolveBackend(model);
    const msgId = `msg_${Date.now()}`;
    const aborter = new AbortController();
    res.on('close', () => { if (!res.writableEnded) aborter.abort(); });

    if (backend === 'copilot') {
      res.writeHead(503, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({
        error: 'Copilot models need the Claude Code Bridge VS Code extension ' +
               '(it fulfils them via the VS Code language-model API); this ' +
               'standalone service routes claude-* and codex models only.',
      }));
      return;
    }

    if (p.stream === true) {
      // Anthropic-shaped SSE. Claude streams real CLI deltas; codex is a
      // one-shot CLI run, so its final text is emitted as chunked deltas.
      res.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        'Connection': 'keep-alive',
      });
      const ev = obj => res.write(`data: ${JSON.stringify(obj)}\n\n`);
      ev({ type: 'message_start', message: { id: msgId, type: 'message', role: 'assistant', content: [], model, stop_reason: null, usage: { input_tokens: 0, output_tokens: 0 } } });
      ev({ type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } });
      const delta = text => ev({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text } });
      try {
        if (backend === 'codex') {
          const text = await runCodex(prompt, system, model);
          for (let i = 0; i < text.length; i += 256) delta(text.slice(i, i + 256));
        } else {
          await askClaude(prompt, system, model, delta, aborter.signal);
        }
        ev({ type: 'content_block_stop', index: 0 });
        ev({ type: 'message_delta', delta: { stop_reason: 'end_turn', stop_sequence: null }, usage: { output_tokens: 0 } });
        ev({ type: 'message_stop' });
      } catch (err) {
        ev({ type: 'error', error: { type: 'api_error', message: err.message } });
      }
      res.end();
    } else {
      try {
        const text = backend === 'codex'
          ? await runCodex(prompt, system, model)
          : await askClaude(prompt, system, model, null, aborter.signal);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({
          id: msgId, type: 'message', role: 'assistant',
          content: [{ type: 'text', text }], model,
          stop_reason: 'end_turn', stop_sequence: null,
          usage: { input_tokens: 0, output_tokens: text.length },
        }));
      } catch (err) {
        res.writeHead(502, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: `${backend} service error: ${err.message}` }));
      }
    }
  });
});

server.listen(SERVICE_PORT, '127.0.0.1', () => {
  console.log(`claude-service  →  http://localhost:${SERVICE_PORT}\n`);
});

process.on('SIGINT', () => process.exit(0));
