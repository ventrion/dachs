// This runs in a world of its own: it sees the document, but the scripts of
// the page do not see it and cannot change what it does.
(op, a) => {
  const w = globalThis.dachs ??= {ids: new WeakMap(), elements: new Map()};
  const controls = 'a[href],button,input,select,textarea,summary,[contenteditable=""],[contenteditable=true],[role=button],[role=link],[role=checkbox],[role=radio],[role=switch],[role=tab],[role=menuitem],[role=menuitemcheckbox],[role=menuitemradio],[role=option],[role=combobox],[role=textbox],[role=searchbox],[role=slider],[role=treeitem],[onclick]';
  // What a page says must not look like the number of an element.
  const plain = s => s.replace(/\[(?=\d)/g, '[^');
  const clip = (s, n = 100) => { s = plain(String(s ?? '')).replace(/\s+/g, ' ').trim(); return s.length > n ? s.slice(0, n).trimEnd() + '…' : s };
  const parentOf = e => e.assignedSlot ?? e.parentNode ?? e.host;
  const within = (outer, e) => { for (; e; e = parentOf(e)) if (e === outer) return true; return false };

  const visible = e => {
    if (!e.checkVisibility({opacityProperty: true, visibilityProperty: true, contentVisibilityAuto: false})) return false;
    // Text for screen readers only is hidden like this, and so is what nobody is supposed to notice.
    const r = e.getBoundingClientRect();
    return r.width > 1 && r.height > 1 || getComputedStyle(e).overflow === 'visible';
  };
  // Many sites hide a checkbox and show only its label.
  const proxied = e => e.localName === 'label' && e.control && !visible(e.control) ? e.control : null;
  const role = e => {
    if (proxied(e)) return role(e.control);
    const r = e.getAttribute('role');
    if (r && /^[a-z]+$/.test(r)) return r;
    switch (e.localName) {
      case 'a': return 'link';
      case 'summary': case 'button': return 'button';
      case 'select': return e.multiple ? 'list' : 'select';
      case 'textarea': return 'textbox';
      case 'input': return {checkbox: 'checkbox', radio: 'radio', submit: 'button', button: 'button', reset: 'button', image: 'button', range: 'slider', file: 'file'}[e.type] ?? (e.type === 'text' ? 'textbox' : e.type);
    }
    return e.isContentEditable ? 'textbox' : 'clickable';
  };
  const editable = e => e.isContentEditable || e.localName === 'textarea' || e.localName === 'input' && !['checkbox', 'radio', 'submit', 'button', 'reset', 'image', 'file', 'hidden'].includes(e.type);
  const label = e => {
    const by = (e.getAttribute('aria-labelledby') ?? '').split(/\s+/).map(id => id && e.getRootNode().getElementById?.(id)?.textContent).filter(Boolean).join(' ');
    const text = [by, e.getAttribute('aria-label'), [...e.labels ?? []].map(l => l.innerText).join(' '),
      e.localName === 'input' && ['submit', 'button', 'reset'].includes(e.type) ? e.value || e.type : '',
      editable(e) || e.localName === 'select' ? '' : e.innerText, e.getAttribute('alt'), e.placeholder, e.title,
      [...e.querySelectorAll?.('img[alt],svg title') ?? []].slice(0, 3).map(i => i.alt ?? i.textContent).join(' '), e.name].find(s => s && s.trim());
    return clip(text);
  };
  const state = e => {
    e = proxied(e) ?? e;
    const list = [];
    if (editable(e)) {
      const value = e.isContentEditable ? e.innerText : e.value;
      if (value) list.push(e.type === 'password' ? '= (hidden)' : '= ' + JSON.stringify(clip(value, 200)));
    }
    if (e.localName === 'select') {
      list.push('= ' + JSON.stringify([...e.selectedOptions].map(o => clip(o.label)).join(', ')));
      const options = [...e.options];
      list.push('of ' + options.slice(0, 30).map(o => clip(o.label, 60)).join(' | ') + (options.length > 30 ? ` | and ${options.length - 30} more` : ''));
    }
    const checked = e.type === 'checkbox' || e.type === 'radio' ? e.checked : {true: true, false: false}[e.getAttribute('aria-checked')];
    if (checked !== undefined) list.push(checked ? 'checked' : 'not checked');
    if (e.getAttribute('aria-selected') === 'true') list.push('selected');
    const expanded = e.localName === 'summary' && e.parentElement?.localName === 'details' ? String(e.parentElement.open) : e.getAttribute('aria-expanded');
    if (expanded) list.push(expanded === 'true' ? 'expanded' : 'collapsed');
    if (e.disabled || e.getAttribute('aria-disabled') === 'true') list.push('disabled');
    return list.join(', ');
  };
  const describe = e => [role(e), label(e) && JSON.stringify(label(e)), state(e)].filter(Boolean).join(' ');
  const find = id => { const e = w.elements.get(id)?.deref(); return e?.isConnected ? e : null };

  const read = () => {
    const lines = [], skipped = new Set(['script', 'style', 'noscript', 'template', 'head', 'svg', 'canvas', 'object', 'embed', 'audio', 'video']);
    let line = '', size = 0, nodes = 0, next = a.next, cut = false;
    const end = () => {
      line = line.replace(/\s+/g, ' ').trim();
      if (line) { lines.push(line); size += line.length }
      line = '';
    };
    const number = e => {
      let id = w.ids.get(e);
      if (!id) { w.ids.set(e, id = next++); w.elements.set(id, new WeakRef(e)) }
      return id;
    };
    const children = (e, depth) => { for (const c of (e.shadowRoot ?? (e.localName === 'slot' && e.assignedNodes().length ? {childNodes: e.assignedNodes()} : e)).childNodes) walk(c, depth + 1) };
    const walk = (e, depth) => {
      if (size > a.max || ++nodes > 200000 || depth > 700) { cut = true; return }
      if (e.nodeType === 3) { line += plain(e.data.slice(0, a.max)); return }
      if (e.nodeType !== 1 || skipped.has(e.localName) || !visible(e) && getComputedStyle(e).display !== 'contents') return;
      const style = getComputedStyle(e), block = !/^inline|contents/.test(style.display) || e.localName === 'br';
      if (block && !/^table-cell/.test(style.display)) end();
      if (/^table-cell/.test(style.display) && line.trim()) line += ' | ';
      if (/^h[1-6]$/.test(e.localName)) line += '#'.repeat(+e.localName[1]) + ' ';
      if (e.localName === 'li') line += '- ';
      const control = e.matches(controls) || proxied(e) ||
        style.cursor === 'pointer' && e.parentElement && getComputedStyle(e.parentElement).cursor !== 'pointer' && !['label', 'option'].includes(e.localName);
      if (control) {
        const text = e.innerText ?? '', target = a.links && e.localName === 'a' ? ' -> ' + clip(e.href, 500) : '';
        const whole = editable(e) || e.localName === 'select' || text.length <= 100 && ![...e.querySelectorAll(controls)].some(visible);
        line += ` [${number(e)} ${whole ? describe(e) : [role(e), state(e)].filter(Boolean).join(' ')}${target}] `;
        if (!whole) children(e, depth);
      } else if (e.localName === 'details' && !e.open) {
        const summary = [...e.children].find(c => c.localName === 'summary');
        if (summary) walk(summary, depth + 1);
      } else if (e.localName === 'img') {
        if (e.alt) line += ` (image: ${clip(e.alt)}) `;
      } else if (e.localName === 'iframe') {
        end();
        if (e.contentDocument?.body) walk(e.contentDocument.body, depth + 1);
        else if (e.src) line += `(a part of the page from ${clip(e.src, 200)}, which can only be seen on a screenshot)`;
      } else if (e.localName === 'pre') {
        for (const l of e.innerText.slice(0, a.max).split('\n')) { lines.push(plain(l)); size += l.length + 1 }
      } else children(e, depth);
      if (block && !/^table-cell/.test(style.display)) end();
    };
    if (document.body) walk(document.body, 0);
    end();
    return {url: location.href, title: document.title.slice(0, 1000), text: lines.join('\n'), next, cut};
  };

  // locate returns where to click so that it hits the element.
  const locate = e => {
    if (e.localName === 'select') return {error: 'it is a list to select from'};
    if (e.localName === 'input' && e.type === 'file') return {error: 'it asks for a file, and files cannot be uploaded'};
    e.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'});
    const r = [...e.getClientRects()].find(r => r.width > 0 && r.height > 0);
    if (!r) return {error: 'it is not visible'};
    let x = r.x + r.width / 2, y = r.y + r.height / 2;
    let hit = e.ownerDocument.elementFromPoint(x, y);
    while (hit?.shadowRoot) { const inner = hit.shadowRoot.elementFromPoint(x, y); if (!inner || inner === hit) break; hit = inner }
    if (!hit) return {error: 'it is outside of the visible part of the page'};
    if (!within(e, hit) && !(hit.closest('label')?.control === e)) return {error: 'something else is in front of it', by: clip(hit.innerText || label(hit) || hit.localName)};
    for (let f = e.ownerDocument.defaultView.frameElement; f; f = f.ownerDocument.defaultView.frameElement) {
      const o = f.getBoundingClientRect();
      x += o.x + f.clientLeft; y += o.y + f.clientTop;
    }
    return {x, y};
  };

  const change = e => { e.dispatchEvent(new Event('input', {bubbles: true, composed: true})); e.dispatchEvent(new Event('change', {bubbles: true})) };
  const e = a.element ? find(a.element) : null;
  if (a.element && !e) return {error: 'gone'};
  switch (op) {
    case 'read': return read();
    case 'locate': return locate(e);
    case 'describe': return {url: location.href, text: e ? describe(e) : ''};
    // focus prepares an element for typing: what is in it will be replaced.
    case 'focus': {
      if (!editable(e)) return {error: 'nothing can be typed there'};
      if (e.disabled || e.readOnly) return {error: 'it cannot be changed'};
      e.scrollIntoView({block: 'center', behavior: 'instant'});
      e.focus();
      if (e.isContentEditable) { const s = e.ownerDocument.defaultView.getSelection(); s.selectAllChildren(e); return {} }
      if (['date', 'time', 'month', 'week', 'datetime-local', 'color', 'range'].includes(e.type)) {
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(e, a.text);
        if (a.text && e.value !== a.text && e.type !== 'range') return {error: `its value has to be written the way HTML does it for the type ${e.type}`};
        change(e);
        return {set: true};
      }
      e.select();
      return {};
    }
    case 'select': {
      if (e.localName !== 'select') return {error: 'it is not a list to select from; click it instead'};
      if (e.disabled) return {error: 'it cannot be changed'};
      const norm = s => s.replace(/\s+/g, ' ').trim(), chosen = [];
      for (const name of a.options) {
        const o = [...e.options].find(o => !o.disabled && (norm(o.label) === norm(name) || o.value === name));
        if (!o) return {error: `it has no option ${JSON.stringify(name)}`};
        chosen.push(o);
      }
      if (chosen.length !== 1 && !e.multiple) return {error: 'exactly one option can be selected'};
      e.focus();
      for (const o of e.options) o.selected = chosen.includes(o);
      change(e);
      return {};
    }
    case 'scroll': {
      let box = e;
      while (box && !(box.scrollHeight > box.clientHeight + 1 && /auto|scroll/.test(getComputedStyle(box).overflowY))) box = box.parentElement;
      box ??= document.scrollingElement ?? document.documentElement;
      if (!box) return {above: 0, below: 0};
      const page = Math.max(box === document.scrollingElement ? innerHeight : box.clientHeight, 100) * 0.85;
      box.scrollTo({top: {down: box.scrollTop + page, up: box.scrollTop - page, top: 0, bottom: box.scrollHeight}[a.to], behavior: 'instant'});
      return {above: Math.round(box.scrollTop), below: Math.max(0, Math.round(box.scrollHeight - box.scrollTop - box.clientHeight))};
    }
    case 'contains': return {found: (document.body?.innerText ?? '').replace(/\s+/g, ' ').includes(a.text)};
    // quiet waits until the document has not changed for a moment.
    case 'quiet': return new Promise(done => {
      let timer, limit;
      const end = () => { watch.disconnect(); clearTimeout(timer); clearTimeout(limit); done({}) };
      const again = () => { clearTimeout(timer); timer = setTimeout(end, a.quiet) };
      const watch = new MutationObserver(again);
      watch.observe(document, {subtree: true, childList: true, characterData: true, attributes: true});
      limit = setTimeout(end, a.limit);
      again();
    });
  }
}
