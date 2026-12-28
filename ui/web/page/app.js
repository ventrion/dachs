const $ = id => document.getElementById(id);

// el makes an element. Children that are strings become text, never HTML.
function el(tag, props, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (k === 'on') for (const [name, f] of Object.entries(v)) e.addEventListener(name, f);
    else if (k in e) e[k] = v;
    else e.setAttribute(k, v);
  }
  e.append(...children.filter(c => c !== null && c !== undefined));
  return e;
}

let config = {title: 'Chat', models: [], builtinTools: [], efforts: [], stored: false, maxBytes: 32 << 20};
let chats = [];     // {id, title, updated, messages, run, error}, newest first
let current = null; // the chat on screen
let ready = false;  // the configuration has arrived
let editing = '';   // ID of the message that is being edited
let attachments = [];

// ---- Requests ----

async function api(path, options) {
  const r = await fetch('api/' + path, options);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || `The server answered with status ${r.status}.`);
  return r;
}

const getJSON = async path => (await api(path)).json();

// uid does not use crypto.randomUUID, which only exists on secure pages.
function uid() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, '0')).join('');
}

// ---- Where the chats are kept ----

const onServer = {
  list: () => getJSON('chats'),
  load: async id => (await getJSON('chats/' + encodeURIComponent(id))).messages,
  remove: id => api('chats/' + encodeURIComponent(id), {method: 'DELETE'}),
  save: async () => {}, // the server has done that
};

const inBrowser = {
  async do(mode, f) {
    this.db ||= new Promise((resolve, reject) => {
      const r = indexedDB.open('dachs ' + location.pathname, 1);
      r.onupgradeneeded = () => r.result.createObjectStore('chats', {keyPath: 'id'});
      r.onsuccess = () => resolve(r.result);
      r.onerror = () => reject(r.error);
    });
    const tx = (await this.db).transaction('chats', mode), r = f(tx.objectStore('chats'));
    return new Promise((resolve, reject) => {
      tx.oncomplete = () => resolve(r.result);
      tx.onerror = tx.onabort = () => reject(tx.error);
    });
  },
  async list() { return (await this.do('readonly', s => s.getAll())).sort((a, b) => b.updated.localeCompare(a.updated)); },
  async load(id) { return (await this.do('readonly', s => s.get(id)))?.messages || []; },
  remove(id) { return this.do('readwrite', s => s.delete(id)); },
  save({id, title, updated, messages}) { return this.do('readwrite', s => s.put({id, title, updated, messages})); },
};

const storage = () => config.stored ? onServer : inBrowser;

async function save(chat) {
  try {
    await storage().save(chat);
  } catch (e) {
    say('The chat could not be saved in this browser: ' + e.message);
  }
}

// ---- Settings, remembered in this browser ----

const settings = {
  get(key) { try { return JSON.parse(localStorage.getItem('dachs ' + key)); } catch { return null; } },
  set(key, value) { try { localStorage.setItem('dachs ' + key, JSON.stringify(value)); } catch { /* not allowed */ } },
};

const model = () => config.models.find(m => m.id === $('model').value) || config.models[0] || {id: '', builtinTools: [], thinking: true};
const chosenTools = () => Array.from($('tools').querySelectorAll('[aria-pressed=true]'), b => b.value);

function showSettings() {
  const options = (select, list, chosen) => {
    select.replaceChildren(...list.map(([value, name]) => el('option', {value}, name)));
    if (list.some(([value]) => value === chosen)) select.value = chosen;
  };
  options($('model'), config.models.map(m => [m.id, m.name]), settings.get('model'));
  $('model-label').hidden = config.models.length < 2;
  options($('effort'), [['', 'default'], ...config.efforts.map(e => [e, e])], settings.get('effort'));
  showTools();
}

function showTools() {
  const m = model(), chosen = settings.get('tools') || [];
  $('effort-label').hidden = !config.efforts.length || !m.thinking;
  $('tools').replaceChildren(...config.builtinTools.filter(t => m.builtinTools.includes(t.id)).map(t => {
    const b = el('button', {type: 'button', className: 'quiet', value: t.id, 'aria-pressed': String(chosen.includes(t.id))}, t.name);
    b.addEventListener('click', () => {
      b.setAttribute('aria-pressed', String(b.getAttribute('aria-pressed') !== 'true'));
      settings.set('tools', chosenTools());
    });
    return b;
  }));
}

function showTheme() {
  const theme = settings.get('theme') || '';
  document.documentElement.style.colorScheme = theme || 'light dark';
  const dark = theme ? theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  $('theme').textContent = dark ? 'Light' : 'Dark';
  return dark;
}

// ---- Messages ----

const versions = new WeakMap(); // counts the changes of a part, to know what to draw again
const touch = part => { versions.set(part, (versions.get(part) || 0) + 1); return part; };

// applyChunk changes a message as an event of the stream asks for.
function applyChunk(message, c, open) {
  const parts = message.parts;
  const add = part => { parts.push(touch(part)); return part; };
  const call = () => touch(parts.find(p => p.toolCallId === c.toolCallId) || add({type: 'tool-' + c.toolName, toolCallId: c.toolCallId}));
  switch (c.type) {
  case 'start-step': add({type: 'step-start'}); break;
  case 'text-start': case 'reasoning-start':
    open[c.id] = add({type: c.type.slice(0, -6), text: '', state: 'streaming'});
    break;
  case 'text-delta': case 'reasoning-delta': touch(open[c.id]).text += c.delta; break;
  case 'text-end': case 'reasoning-end':
    touch(open[c.id]).state = 'done';
    if (c.providerMetadata) open[c.id].providerMetadata = c.providerMetadata;
    break;
  case 'tool-input-start': {
    const p = call();
    Object.assign(p, {type: 'tool-' + c.toolName, state: 'input-streaming'});
    if (c.providerExecuted) p.providerExecuted = true;
    open[c.toolCallId] = '';
    break;
  }
  case 'tool-input-delta': open[c.toolCallId] = (open[c.toolCallId] || '') + c.inputTextDelta; break;
  case 'tool-input-available': case 'tool-input-error': {
    const p = Object.assign(call(), {type: 'tool-' + c.toolName, state: 'input-available', input: c.input});
    if (c.providerMetadata) p.callProviderMetadata = c.providerMetadata;
    if (c.type === 'tool-input-error') Object.assign(p, {state: 'output-error', errorText: c.errorText});
    break;
  }
  case 'tool-output-available': Object.assign(call(), {state: 'output-available', output: c.output}); break;
  case 'tool-output-error': Object.assign(call(), {state: 'output-error', errorText: c.errorText}); break;
  case 'tool-output-denied': call().state = 'output-denied'; break;
  case 'tool-approval-request': Object.assign(call(), {state: 'approval-requested', approval: {id: c.approvalId}}); break;
  case 'source-url': case 'source-document': case 'file': add(c); break;
  case 'message-metadata': message.metadata = {...message.metadata, ...c.messageMetadata}; break;
  default:
    if (c.type.startsWith('data-') && !c.transient) {
      const old = c.id && parts.find(p => p.type === c.type && p.id === c.id);
      if (old) touch(old).data = c.data; else add({type: c.type, id: c.id, data: c.data});
    }
  }
}

const toolName = part => part.type === 'dynamic-tool' ? part.toolName : part.type.startsWith('tool-') ? part.type.slice(5) : '';
const waits = part => part.state === 'approval-requested' || part.state === 'input-available' && !!toolName(part) && !part.providerExecuted;
const last = chat => chat.messages[chat.messages.length - 1];

// pending returns what the server has told about a call that waits.
const pending = (part, message) => message.parts.find(p => p.type === 'data-pending' && p.id === part.toolCallId)?.data;
// open returns the calls of a message that wait for the user, and not for something else.
const openCalls = message => message.parts.filter(p => waits(p) && !pending(p, message)?.elsewhere);

// lost marks the calls whose approval was sent without an answer to it. It must
// not be sent again, because the server may have done what was approved.
function lost(message) {
  for (const p of message?.parts || []) {
    if (p.state === 'approval-responded') Object.assign(touch(p), {state: 'output-error', errorText: 'This was interrupted. It may have been done or not.'});
  }
}

// run sends a chat to the server and receives the answer.
async function run(chat, trigger) {
  const abort = chat.run = new AbortController();
  chat.error = '';
  chat.updated = new Date().toISOString();
  chats = [chat, ...chats.filter(c => c !== chat)];
  say('Waiting for an answer.');
  save(chat);
  show();
  let message = null, finished = false;
  try {
    const effort = $('effort-label').hidden ? '' : $('effort').value;
    const r = await api('chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      signal: abort.signal,
      body: JSON.stringify({
        id: chat.id, trigger, messages: config.stored ? chat.messages.slice(-1) : chat.messages,
        model: model().id, builtinTools: chosenTools(), effort,
      }),
    });
    const open = {};
    for await (const c of events(r.body)) {
      if (c.type === 'start') {
        message = last(chat);
        if (message?.role !== 'assistant') chat.messages.push(message = {id: c.messageId, role: 'assistant', parts: []});
      } else if (c.type === 'error') {
        chat.error = c.errorText;
      } else if (c.type === 'finish') {
        finished = true;
        if (c.finishReason === 'content-filter') chat.error = 'The model declined to answer this.';
        if (c.finishReason === 'length') chat.error = 'The answer was cut off because it became too long.';
      } else if (message) {
        applyChunk(message, c, open);
      }
      if (chat === current) drawSoon();
    }
    if (!finished && !chat.error) chat.error = 'The answer was interrupted.';
  } catch (e) {
    if (!abort.signal.aborted) chat.error = e.message;
  }
  for (const p of message?.parts || []) {
    if (p.state === 'streaming') touch(p).state = 'done';
    if (p.state === 'input-streaming' || p.state === 'input-available' && !finished) Object.assign(touch(p), {state: 'output-error', input: p.input || {}, errorText: 'This was stopped.'});
  }
  if (last(chat).role === 'assistant') lost(last(chat));
  chat.run = null;
  if (chat.removed) return;
  say(chat.error || (message && openCalls(message).length ? 'The agent waits for you.' : 'The answer is complete.'));
  await save(chat);
  show();
}

// events yields the events of a stream of server-sent events.
async function* events(body) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  for (;;) {
    const {value, done} = await reader.read();
    if (done) return;
    buffer += value;
    const blocks = buffer.split('\n\n');
    buffer = blocks.pop();
    for (const block of blocks) {
      if (!block.startsWith('data: ')) continue; // a comment that keeps the connection alive
      const data = block.slice(6);
      if (data === '[DONE]') return;
      yield JSON.parse(data);
    }
  }
}

// answered goes on as soon as nothing waits for the user any more.
function answered(part, changes) {
  Object.assign(touch(part), changes);
  if (openCalls(last(current)).length) draw(); else run(current, 'submit-message');
}

function regenerate() {
  if (last(current).role === 'assistant') current.messages.pop();
  run(current, 'regenerate-message');
}

function send() {
  const text = $('input').value.trim();
  // Before a chat has been loaded, sending would replace what is in it.
  if (!ready || current.loading || current.run || !text && !attachments.length) return;
  const parts = attachments.map(({name, type, url}) => ({type: 'file', mediaType: type || 'application/octet-stream', filename: name, url}));
  if (text) parts.push({type: 'text', text});
  const at = editing ? current.messages.findIndex(m => m.id === editing) : -1;
  if (at >= 0) current.messages.length = at;
  current.messages.push({id: at >= 0 ? editing : uid(), role: 'user', parts});
  current.title ||= (text.split('\n')[0] || parts[0].filename).slice(0, 60);
  $('input').value = '';
  editing = '';
  attachments = [];
  showAttachments();
  grow();
  if (location.hash.slice(1) !== encodeURIComponent(current.id)) history.replaceState(null, '', '#' + encodeURIComponent(current.id));
  follow = true;
  run(current, 'submit-message');
}

// ---- Drawing ----

function say(text) { $('status').textContent = text; }

function copyButton(text) {
  const b = el('button', {type: 'button', className: 'quiet'}, 'Copy');
  b.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(text);
    } catch { // only secure pages have a clipboard
      const area = el('textarea', {className: 'hidden', value: text});
      document.body.append(area);
      area.select();
      document.execCommand('copy');
      area.remove();
      b.focus();
    }
    b.textContent = 'Copied';
    say('Copied.');
    setTimeout(() => { b.textContent = 'Copy'; }, 1500);
  });
  return b;
}

const pretty = v => typeof v === 'string' ? v : JSON.stringify(v, null, 2) ?? '';
const markdown = text => el('div', {className: 'text'}, ...markdownNodes(parseMarkdown(text), copyButton));

// fileView shows a file. Only what is part of the message is loaded, not what is
// somewhere else.
function fileView({url = '', mediaType = '', filename}) {
  const name = filename || mediaType || 'file', kind = mediaType.split('/')[0];
  if (url.startsWith('data:')) {
    if (kind === 'image') return el('img', {src: url, alt: name});
    if (kind === 'audio' || kind === 'video') return el(kind, {src: url, controls: true, 'aria-label': name});
    return el('a', {href: url, download: filename || 'file'}, name);
  }
  const href = safeURL(url);
  return href ? el('a', {href, target: '_blank', rel: 'noopener noreferrer'}, name) : el('span', {}, name);
}

const states = {
  'input-streaming': 'preparing', 'input-available': 'running', 'approval-requested': 'waits for your approval',
  'approval-responded': 'answered', 'output-available': 'done', 'output-error': 'failed', 'output-denied': 'denied',
};

// questionsView shows what the tool of package kit/ask wants to know, and
// answers in the format of that package.
function questionsView(part, questions) {
  const groups = questions.map((q, i) => {
    const type = q.several ? 'checkbox' : 'radio';
    const boxes = q.options.map(o => el('input', {type, name: part.toolCallId + '-' + i, value: o.label}));
    const text = el('input', {placeholder: 'Or in your own words', 'aria-label': 'Your own answer: ' + q.header, on: {
      input: () => { if (text.value.trim()) for (const b of boxes) b.checked = false; },
    }});
    for (const b of boxes) b.addEventListener('change', () => { text.value = ''; });
    const view = el('fieldset', {}, el('legend', {}, q.question),
      ...q.options.map((o, n) => el('label', {}, boxes[n], el('span', {}, o.label, o.description ? el('small', {}, o.description) : null))), text);
    return {view, answer() {
      const chosen = boxes.filter(b => b.checked).map(b => b.value), own = text.value.trim();
      text.setCustomValidity(chosen.length || own ? '' : 'Choose an answer or write your own.');
      return own ? {header: q.header, text: own} : {header: q.header, chosen};
    }};
  });
  const form = el('form', {className: 'questions', on: {
    // As long as something is marked as invalid, there is no submit event.
    input: () => { for (const e of form.elements) e.setCustomValidity?.(''); },
    submit: e => {
      e.preventDefault();
      const answers = groups.map(g => g.answer());
      if (form.reportValidity()) answered(part, {state: 'output-available', output: {answers}});
    },
  }}, el('p', {className: 'note'}, 'The assistant asks:'), ...groups.map(g => g.view),
  el('div', {className: 'ask'}, el('button', {className: 'main'}, 'Answer'),
    el('button', {type: 'button', on: {click: () => answered(part, {state: 'output-available', output: 'The user has declined to answer. Go on without an answer, or ask differently if it is essential.'})}}, 'Decline')));
  return form;
}

const isQuestions = part => toolName(part) === 'ask_user' && Array.isArray(part.input?.questions) &&
  part.input.questions.every(q => q && typeof q.question === 'string' && Array.isArray(q.options) && q.options.every(o => o && typeof o.label === 'string'));

// toolView shows a tool call. asks says whether it can still be answered.
function toolView(part, message, asks) {
  const about = pending(part, message), waiting = waits(part) && asks && !about?.elsewhere;
  let state = states[part.state] || '';
  if (about?.elsewhere && part.state === 'input-available') state = 'waits for a result';
  if (waiting && part.state === 'input-available') state = 'waits for your answer';
  if (part.state === 'approval-requested' && !waiting) state = 'not approved';
  const body = el('div', {});
  const section = (name, value) => body.append(el('h3', {}, name), el('pre', {}, pretty(value)));
  const questions = waiting && part.state === 'input-available' && isQuestions(part);
  if (questions) body.append(questionsView(part, part.input.questions));
  else if (part.input !== undefined) section('Arguments', part.input);
  if (part.state === 'output-available') {
    const files = part.output?.files;
    if (Array.isArray(files) && 'result' in part.output) {
      section('Result', part.output.result);
      body.append(el('div', {className: 'files'}, ...files.map(fileView)));
    } else section('Result', part.output);
  }
  if (part.state === 'output-error') section('Error', part.errorText);
  if (part.state === 'output-denied' && part.approval?.reason) section('Reason', part.approval.reason);
  if (waiting && !questions) {
    if (about?.meta?.message) body.append(el('p', {}, String(about.meta.message)));
    const name = toolName(part);
    if (part.state === 'approval-requested') {
      const reason = el('input', {placeholder: 'Reason, if you deny', 'aria-label': 'Reason for denying ' + name});
      const decide = approved => answered(part, {state: 'approval-responded', approval: {id: part.approval.id, approved, reason: approved ? undefined : reason.value.trim() || undefined}});
      body.append(el('div', {className: 'ask'},
        el('button', {type: 'button', className: 'main', on: {click: () => decide(true)}}, 'Approve'),
        el('button', {type: 'button', on: {click: () => decide(false)}}, 'Deny'), reason));
    } else {
      const input = el('input', {placeholder: 'Your answer', 'aria-label': 'Answer to ' + name, required: true});
      body.append(el('form', {className: 'ask', on: {submit: e => {
        e.preventDefault();
        answered(part, {state: 'output-available', output: input.value});
      }}}, input, el('button', {className: 'main'}, 'Answer')));
    }
  }
  return el('details', {className: 'tool', open: waiting},
    el('summary', {}, toolName(part), el('span', {className: 'state' + (part.state === 'output-error' ? ' failed' : '')}, state)), body);
}

// partView returns the element for a part of an answer, or null if it is not shown.
function partView(part, message, asks) {
  if (toolName(part)) return toolView(part, message, asks);
  switch (part.type) {
  case 'text': return part.text ? markdown(part.text) : null;
  case 'reasoning': return part.text ? el('details', {className: 'thinking'},
    el('summary', {}, part.state === 'streaming' ? 'Thinking' : 'Thoughts'), el('div', {}, markdown(part.text))) : null;
  case 'file': return el('div', {className: 'files'}, fileView(part));
  case 'source-url': {
    const href = safeURL(part.url);
    return el('div', {className: 'sources'}, 'Source: ', href ? el('a', {href, target: '_blank', rel: 'noopener noreferrer'}, part.title || part.url) : part.title || part.url);
  }
  case 'source-document': return el('div', {className: 'sources'}, 'Source: ' + part.title);
  case 'step-start': case 'data-pending': return null;
  case 'data-user-message': return el('div', {className: 'steered'}, ...userContent(part.data));
  case 'data-compaction': return el('p', {className: 'note'}, 'Earlier messages were summarized.');
  case 'data-response-rejected': return el('p', {className: 'note'}, 'The answer above was not accepted. The model tries again.');
  }
  if (!part.type.startsWith('data-')) return null;
  return el('details', {}, el('summary', {}, part.type.slice(5)), el('div', {}, el('pre', {}, pretty(part.data))));
}

function userContent(message) {
  const files = message.parts.filter(p => p.type === 'file').map(fileView);
  return [files.length ? el('div', {className: 'files'}, ...files) : null, message.parts.filter(p => p.type === 'text').map(p => p.text).join('\n')];
}

let views = new Map(); // by message ID: {element, body, actions, parts: [{version, element}]}
let follow = true;     // keep the end of the conversation in sight

let drawing = 0;

// drawSoon draws once for all events that arrive at about the same time.
function drawSoon() {
  drawing ||= setTimeout(() => { drawing = 0; draw(); }, 40);
}

// draw brings the conversation on screen up to date. Only what has changed is
// made anew, so that opened sections stay open and selected text stays selected.
function draw() {
  const box = $('messages'), chat = current, wanted = [];
  chat.messages.forEach((message, n) => {
    const isLast = n === chat.messages.length - 1, asks = isLast && !chat.run;
    let view = views.get(message.id);
    if (!view || view.message !== message) {
      view = {message, parts: [], body: el('div', {className: 'body'}), actions: el('div', {className: 'actions'})};
      view.element = el('article', {className: 'message ' + (message.role === 'user' ? 'user' : 'answer'), 'aria-label': message.role === 'user' ? 'You' : 'Answer'}, view.body, view.actions);
      if (message.role === 'user') view.body.append(...userContent(message).filter(c => c));
      views.set(message.id, view);
    }
    if (message.role !== 'user') {
      message.parts.forEach((part, i) => {
        const version = (versions.get(part) || 0) + (asks && waits(part) ? '?' : '');
        const old = view.parts[i];
        if (old?.version === version) return;
        let element = partView(part, message, asks) || el('span', {hidden: true});
        if (!old) view.body.append(element);
        else if (element.tagName === 'DETAILS' && old.element.tagName === 'DETAILS') {
          // The old one stays, since it may be open or have the focus.
          old.element.firstChild.replaceChildren(...element.firstChild.childNodes);
          old.element.lastChild.replaceWith(element.lastChild);
          old.element.open ||= element.open;
          element = old.element;
        } else old.element.replaceWith(element);
        view.parts[i] = {version, element};
      });
    }
    const buttons = chat.run ? '' : isLast ? 'last' : 'other';
    if (view.buttons !== buttons) {
      view.buttons = buttons;
      const text = message.parts.filter(p => p.type === 'text').map(p => p.text).join('\n\n');
      view.actions.replaceChildren(...(chat.run ? [] : [
        text ? copyButton(text) : null,
        message.role === 'user' ? el('button', {type: 'button', className: 'quiet', on: {click: () => edit(message)}}, 'Edit') : null,
        isLast && message.role !== 'user' ? el('button', {type: 'button', className: 'quiet', on: {click: regenerate}}, 'Regenerate') : null,
      ].filter(b => b)));
    }
    wanted.push(view.element);
  });
  if (chat.run && last(chat)?.role !== 'assistant') wanted.push(el('p', {className: 'note wait'}, 'Waiting for an answer'));
  if (chat.error) {
    wanted.push(el('p', {className: 'error', role: 'alert'}, chat.error,
      chat.messages.length && !chat.run ? el('button', {type: 'button', on: {click: regenerate}}, 'Try again') : null));
  }
  wanted.forEach((e, i) => { if (box.children[i] !== e) box.insertBefore(e, box.children[i] || null); });
  while (box.children.length > wanted.length) box.lastChild.remove();
  box.setAttribute('aria-busy', String(!!chat.run));
  if (follow) $('scroll').scrollTop = $('scroll').scrollHeight;
}

// show draws everything.
function show() {
  $('send').hidden = !!current.run;
  $('send').disabled = !ready || !!current.loading;
  $('stop').hidden = !current.run;
  $('title').textContent = current.title || config.title;
  document.title = current.title ? current.title + ' - ' + config.title : config.title;
  $('chats').replaceChildren(...chats.map(chat => {
    const a = el('a', {href: '#' + encodeURIComponent(chat.id)}, chat.title || 'Untitled');
    if (chat === current) a.setAttribute('aria-current', 'page');
    return el('li', {}, a, el('button', {type: 'button', className: 'quiet', 'aria-label': 'Delete the chat ' + (chat.title || 'Untitled'), on: {click: () => remove(chat)}}, 'Delete'));
  }));
  draw();
}

function edit(message) {
  editing = message.id;
  $('input').value = message.parts.filter(p => p.type === 'text').map(p => p.text).join('\n');
  attachments = message.parts.filter(p => p.type === 'file').map(p => ({name: p.filename || 'file', type: p.mediaType, url: p.url}));
  showAttachments();
  grow();
  $('input').focus();
}

// ---- Chats ----

// hashID returns the ID of the chat in the address of the page.
function hashID() {
  try { return decodeURIComponent(location.hash.slice(1)); } catch { return ''; }
}

async function open(id) {
  let chat = chats.find(c => c.id === id);
  if (!chat) chat = {id: id || uid(), title: '', updated: '', messages: []};
  $('sidebar').classList.remove('open');
  $('menu').setAttribute('aria-expanded', 'false');
  current = chat;
  views = new Map();
  $('messages').replaceChildren();
  editing = '';
  follow = true;
  if (!chat.messages) {
    chat.messages = [];
    chat.loading = true;
    show();
    try {
      chat.messages = await storage().load(chat.id);
      chat.loading = false;
    } catch (e) {
      chat.messages = undefined; // so that it is loaded when it is opened again
      chat.loading = false;
      if (chat !== current) return;
      history.replaceState(null, '', location.pathname + location.search);
      current = {id: uid(), title: '', messages: [], error: e.message};
      show();
      return;
    }
    if (chat !== current) return;
  }
  if (!chat.run && chat.messages.length) lost(last(chat));
  show();
}

async function remove(chat) {
  if (!confirm(`Delete the chat "${chat.title || 'Untitled'}"?`)) return;
  chat.removed = true; // so that a run that is ending does not save it again
  chat.run?.abort();
  try {
    await storage().remove(chat.id);
  } catch (e) {
    chat.removed = false;
    await save(chat);
    show();
    say(e.message);
    alert(e.message);
    return;
  }
  chats = chats.filter(c => c !== chat);
  if (chat === current) newChat(); else show();
}

function newChat() {
  if (!ready) return;
  history.replaceState(null, '', location.pathname + location.search);
  open('');
  $('input').focus();
}

// ---- The message box ----

function grow() {
  $('input').style.height = 'auto';
  $('input').style.height = $('input').scrollHeight + 'px';
}

async function attach(files) {
  for (const file of files) {
    // Encoded for the request, a file takes a third more.
    const used = attachments.reduce((n, a) => n + a.url.length, 0);
    if (used + file.size * 4 / 3 > config.maxBytes * 0.95) {
      alert(`${file.name} is too large.`);
      continue;
    }
    const url = await new Promise((resolve, reject) => {
      const r = new FileReader();
      r.onload = () => resolve(r.result);
      r.onerror = () => reject(r.error);
      r.readAsDataURL(file);
    });
    attachments.push({name: file.name, type: file.type, url});
  }
  showAttachments();
}

function showAttachments() {
  $('attachments').replaceChildren(...attachments.map(a => el('li', {}, a.name, el('button', {
    type: 'button', className: 'quiet', 'aria-label': 'Remove ' + a.name,
    on: {click: () => { attachments = attachments.filter(b => b !== a); showAttachments(); $('input').focus(); }},
  }, '\u00d7'))));
}

function listen() {
  $('composer').addEventListener('submit', e => { e.preventDefault(); send(); });
  $('input').addEventListener('input', grow);
  $('input').addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
  });
  $('input').addEventListener('paste', e => { if (e.clipboardData.files.length) { e.preventDefault(); attach(e.clipboardData.files); } });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') current.run?.abort(); });
  $('stop').addEventListener('click', () => { current.run?.abort(); $('input').focus(); });
  $('attach').addEventListener('click', () => $('file').click());
  $('file').addEventListener('change', async e => { await attach(e.target.files); e.target.value = ''; });
  $('composer').addEventListener('dragover', e => { e.preventDefault(); $('composer').classList.add('drop'); });
  $('composer').addEventListener('dragleave', () => $('composer').classList.remove('drop'));
  $('composer').addEventListener('drop', e => { e.preventDefault(); $('composer').classList.remove('drop'); attach(e.dataTransfer.files); });
  $('new').addEventListener('click', newChat);
  $('skip').addEventListener('click', e => { e.preventDefault(); $('input').focus(); });
  $('menu').addEventListener('click', () => $('menu').setAttribute('aria-expanded', String($('sidebar').classList.toggle('open'))));
  $('theme').addEventListener('click', () => { settings.set('theme', showTheme() ? 'light' : 'dark'); showTheme(); });
  $('model').addEventListener('change', () => { settings.set('model', $('model').value); showTools(); });
  $('effort').addEventListener('change', () => settings.set('effort', $('effort').value));
  $('scroll').addEventListener('scroll', () => { const s = $('scroll'); follow = s.scrollHeight - s.scrollTop - s.clientHeight < 40; });
  addEventListener('hashchange', () => { if (ready) open(hashID()); });
}

async function begin() {
  showTheme();
  listen();
  current = {id: uid(), title: '', messages: []};
  try {
    config = {...config, ...await getJSON('configure')};
    chats = (await storage().list()).map(({id, title, updated}) => ({id, title, updated}));
  } catch (e) {
    current.error = e.message + ' Load the page again.';
    show();
    return;
  }
  ready = true;
  showSettings();
  await open(hashID());
  if (!matchMedia('(pointer: coarse)').matches) $('input').focus();
}

begin();
