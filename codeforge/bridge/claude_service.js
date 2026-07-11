#!/usr/bin/env node
/**
 * Claude CLI persistent service.
 *
 * Uses the same wire protocol as the VS Code Claude Code extension:
 * one CLI process per requested Claude model is spawned lazily with
 * --input-format stream-json / --output-format stream-json and kept alive.
 * Each HTTP request writes one JSON user message to that CLI's stdin and
 * waits for the turn's {"type":"result"} on stdout. No per-request process
 * spawning — no startup overhead, prompt cache reused per model.
 *
 * Requests are routed on the model id (mirroring the VS Code bridge
 * extension): "codex[:sub]" runs the Codex CLI one-shot; "copilot..." is
 * rejected with a pointer to the extension; anything else goes to the
 * persistent Claude CLI for that model.
 *
 * Single process, single port: this is the only thing CodeForge talks to.
 *
 * Usage:  node claude_service.js         (listens on http://localhost:3998)
 * Env:    BRIDGE_PORT, CLAUDE_MODEL
 */

const { createServer } = require('node:http');
const { spawn } = require('node:child_process');
const { readdirSync, existsSync, readFileSync, unlinkSync } = require('node:fs');
const { join } = require('node:path');
const { homedir, tmpdir } = require('node:os');

const SERVICE_PORT = Number(process.env.BRIDGE_PORT) || 3998;
const DEFAULT_MODEL = process.env.CLAUDE_MODEL || 'claude-sonnet-5';
// Shorter than BridgeProvider's 300s client timeout so the caller gets a clean
// error (and retries) instead of both sides giving up simultaneously.
const TURN_TIMEOUT_MS = 240000;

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
console.log(`Claude binary : ${CLAUDE_BIN}`);
console.log(`Codex binary  : ${CODEX_BIN || '(not found — codex models will error)'}`);
console.log(`Model         : ${DEFAULT_MODEL} (default; requests may pick another)`);

// Which backend fulfils a request? Routed on the model id, mirroring the
// VS Code bridge extension:
//   "codex" / "codex:<sub>"   → Codex CLI (one-shot `codex exec`)
//   "copilot..."              → unsupported here (needs the VS Code extension)
//   anything else             → persistent Claude CLI for that model
function resolveBackend(model) {
  const m = String(model).toLowerCase();
  if (m === 'codex' || m.startsWith('codex:') || m.startsWith('codex/')) return 'codex';
  if (m === 'copilot' || m.startsWith('copilot:') || m.startsWith('copilot/')) return 'copilot';
  return 'claude';
}

/**
 * One persistent CLI process handling turns sequentially.
 * The stream-json input protocol (what the VS Code extension uses):
 *   in : {"type":"user","message":{"role":"user","content":[{"type":"text","text":"..."}]}}
 *   out: {"type":"stream_event", ...} deltas, then {"type":"result","result":"..."} per turn.
 */
class PersistentClaude {
  constructor(model) {
    this.model = model;
    this.child = null;
    this.buf = '';
    this.queue = [];        // waiting requests
    this.current = null;    // in-flight request {resolve, reject, onDelta, timeout}
    this.turns = 0;
    this.start();
  }

  start() {
    const args = [
      '-p',
      '--input-format', 'stream-json',
      '--output-format', 'stream-json',
      '--include-partial-messages',
      '--verbose',
      '--model', this.model,
      // read-only by default: the workflow engine applies edits itself from
      // the returned text; the CLI must not touch files on its own.
      '--allowed-tools', 'Read',
    ];
    log(`[service] starting persistent CLI process (model ${this.model})...`);
    this.child = spawn(CLAUDE_BIN, args, { env: { ...process.env, NO_COLOR: '1' } });

    this.child.stdout.on('data', d => this.onData(d));
    this.child.stderr.on('data', d => {
      const line = d.toString().trim();
      if (line) logErr(`[cli] ${line.slice(0, 300)}`);
    });
    this.child.on('error', err => {
      logErr(`[service] spawn error: ${err.message}`);
      this.failCurrent(new Error(`CLI spawn error: ${err.message}`));
    });
    this.child.on('close', code => {
      logErr(`[service] CLI exited (code ${code}) after ${this.turns} turn(s); restarting in 1s`);
      this.failCurrent(new Error(`CLI exited with code ${code}`));
      this.child = null;
      setTimeout(() => this.start(), 1000);
    });

    // Drain anything that queued while the CLI was down.
    this.next();
  }

  onData(d) {
    this.buf += d.toString();
    const lines = this.buf.split('\n');
    this.buf = lines.pop() || '';
    for (const line of lines) {
      if (!line.trim()) continue;
      let msg;
      try { msg = JSON.parse(line); } catch { continue; }
      this.onMessage(msg);
    }
  }

  onMessage(msg) {
    const cur = this.current;
    if (!cur) return; // system/init messages between turns

    if (msg.type === 'stream_event' && cur.onDelta) {
      const se = msg.event || {};
      if (se.type === 'content_block_delta' && se.delta?.type === 'text_delta' && se.delta.text) {
        cur.onDelta(se.delta.text);
      }
      return;
    }

    if (msg.type === 'result') {
      clearTimeout(cur.timeout);
      this.current = null;
      this.turns++;
      const secs = ((Date.now() - cur.startedAt) / 1000).toFixed(1);
      if (msg.is_error) {
        logErr(`[service] turn #${this.turns} FAILED after ${secs}s: ${msg.result || msg.subtype}`);
        cur.reject(new Error(`CLI turn failed: ${msg.result || msg.subtype || 'unknown error'}`));
      } else {
        log(`[service] turn #${this.turns} done in ${secs}s (${(msg.result || '').length} chars)`);
        cur.resolve(msg.result || '');
      }
      this.next();
    }
  }

  failCurrent(err) {
    if (this.current) {
      clearTimeout(this.current.timeout);
      this.current.reject(err);
      this.current = null;
    }
    // Also fail queued requests — they'd otherwise wait on a dead process;
    // callers retry (with_retries in the platform) and hit the restarted CLI.
    for (const q of this.queue.splice(0)) q.reject(err);
  }

  ask(prompt, system, onDelta, signal) {
    return new Promise((resolve, reject) => {
      const req = { prompt, system, onDelta, resolve, reject };
      // If the HTTP client gives up while we're still queued, drop the
      // request instead of burning a CLI turn on an answer nobody reads.
      // (An in-flight turn is left to finish — the CLI can't be interrupted
      // per-turn without killing the whole process.)
      if (signal) {
        signal.addEventListener('abort', () => {
          const i = this.queue.indexOf(req);
          if (i !== -1) {
            this.queue.splice(i, 1);
            log('[service] client disconnected; dropped queued request');
            reject(new Error('client disconnected'));
          }
        }, { once: true });
      }
      this.queue.push(req);
      this.next();
    });
  }

  next() {
    if (this.current || this.queue.length === 0) return;
    if (!this.child) return; // restarting; queue drains once up

    const req = this.queue.shift();
    // The system prompt is fixed at spawn time in stream-json mode, so each
    // request's system text rides inside the user message instead.
    const text = req.system
      ? `System instructions for this request:\n${req.system}\n\n---\n\n${req.prompt}`
      : req.prompt;

    log(`[service] turn starting: "${text.slice(0, 120).replace(/\n/g, ' ')}${text.length > 120 ? '…' : ''}"`);
    this.current = {
      resolve: req.resolve,
      reject: req.reject,
      onDelta: req.onDelta,
      startedAt: Date.now(),
      timeout: setTimeout(() => {
        logErr(`[service] turn timed out after ${TURN_TIMEOUT_MS / 1000}s; killing CLI to recover`);
        this.child?.kill(); // close handler fails current + restarts
      }, TURN_TIMEOUT_MS),
    };

    this.child.stdin.write(JSON.stringify({
      type: 'user',
      message: { role: 'user', content: [{ type: 'text', text }] },
    }) + '\n');
  }
}

// One persistent CLI per requested Claude model, created lazily. In practice
// this holds one or two entries (llm_model + an optional faster chat_model).
const claudePool = new Map();
function claudeFor(model) {
  const key = model || DEFAULT_MODEL;
  if (!claudePool.has(key)) claudePool.set(key, new PersistentClaude(key));
  return claudePool.get(key);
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
      'Answer the user request. Do not modify files unless the prompt explicitly asks for code changes.',
      `User request:\n${prompt}`,
    ].filter(Boolean).join('\n\n');

    const args = [
      'exec',
      '--color', 'never',
      '--sandbox', 'read-only',
      '--skip-git-repo-check',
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
                        { env: { ...process.env, NO_COLOR: '1' },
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
    const models = {};
    for (const [model, c] of claudePool) {
      models[model] = { cli_alive: !!c.child, busy: !!c.current,
                        queued: c.queue.length, turns_served: c.turns };
    }
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({
      status: 'claude-service running', port: SERVICE_PORT,
      codex_available: !!CODEX_BIN, models,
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
          await claudeFor(model).ask(prompt, system, delta, aborter.signal);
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
          : await claudeFor(model).ask(prompt, system, null, aborter.signal);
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

// Warm the default model's CLI at startup so the first request doesn't pay
// the spawn cost (and a broken install surfaces in the logs immediately).
claudeFor(DEFAULT_MODEL);

server.listen(SERVICE_PORT, '127.0.0.1', () => {
  console.log(`claude-service  →  http://localhost:${SERVICE_PORT}\n`);
});

process.on('SIGINT', () => {
  for (const c of claudePool.values()) c.child?.kill();
  process.exit(0);
});