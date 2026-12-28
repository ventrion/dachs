'use strict';

// Markdown becomes a tree of plain objects, and the tree becomes elements that
// are made one by one. No step produces HTML, so that nothing a model writes can
// be taken for it. Addresses have to pass safeURL.

// parseMarkdown returns a list of blocks.
function parseMarkdown(text) {
  return parseBlocks(expandTabs(text.replace(/\r\n?/g, '\n').split('\n')), 0);
}

// expandTabs replaces tabs by spaces, but not in blocks of code, which people copy.
function expandTabs(lines) {
  const spaces = s => s.replace(/\t/g, '    ');
  let fence = null;
  return lines.map(line => {
    if (fence) {
      const end = line.replace(/^[\s>]*/, '').trim();
      if (end.length >= fence.mark.length && end === fence.mark[0].repeat(end.length)) fence = null;
      else return line.startsWith(fence.indent) ? spaces(fence.indent) + line.slice(fence.indent.length) : line;
    } else {
      const m = /^(\s*)(?:>[\s>]*)?(?:(?:[-*+]|\d{1,9}[.)])\s+)*(`{3,}|~{3,})[^`]*$/.exec(line);
      if (m) fence = {indent: m[1], mark: m[2]};
    }
    return spaces(line);
  });
}

const maxDepth = 12; // of nested lists, quotes and emphasis

const fenceStart = /^ {0,3}(`{3,}|~{3,})([^`]*)$/;
const headingStart = /^ {0,3}(#{1,6}) +(.*)$/;
const ruleLine = /^ {0,3}([-*_])(?: *\1){2,} *$/;
const itemStart = /^( *)([-*+]|\d{1,9}[.)])( +|$)/;
const quoteStart = /^ {0,3}> ?/;

function parseBlocks(lines, depth) {
  const blocks = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (line.trim() === '') { i++; continue; }

    let m = fenceStart.exec(line);
    if (m) {
      const indent = line.length - line.trimStart().length, body = [];
      for (i++; i < lines.length; i++) {
        const end = lines[i].trim();
        if (end.length >= m[1].length && end === m[1][0].repeat(end.length)) { i++; break; }
        body.push(lines[i].slice(Math.min(indent, lines[i].length - lines[i].trimStart().length)));
      }
      blocks.push({type: 'code', lang: m[2].trim().split(' ')[0], text: body.join('\n')});
      continue;
    }
    m = headingStart.exec(line);
    if (m) {
      blocks.push({type: 'heading', level: m[1].length, children: parseInline(m[2].trim())});
      i++;
      continue;
    }
    if (ruleLine.test(line)) { blocks.push({type: 'rule'}); i++; continue; }

    if (depth < maxDepth && quoteStart.test(line)) {
      const body = [];
      for (; i < lines.length && quoteStart.test(lines[i]); i++) body.push(lines[i].replace(quoteStart, ''));
      blocks.push({type: 'quote', children: parseBlocks(body, depth + 1)});
      continue;
    }
    m = itemStart.exec(line);
    if (m && depth < maxDepth) {
      const ordered = /\d/.test(m[2]), indent = m[1].length;
      const list = {type: 'list', ordered, start: ordered ? parseInt(m[2], 10) : 1, items: []};
      while (i < lines.length) {
        m = itemStart.exec(lines[i]);
        if (!m || Math.abs(m[1].length - indent) > 1 || /\d/.test(m[2]) !== ordered || ruleLine.test(lines[i])) break;
        const inner = m[1].length + 2, body = [lines[i].slice(m[0].length)];
        for (i++; i < lines.length; i++) {
          const blank = lines[i].trim() === '', next = blank ? lines[i + 1] || '' : lines[i];
          const deeper = next.length - next.trimStart().length >= inner;
          if (!deeper && (blank || startsBlock(lines[i]))) break;
          body.push(lines[i].slice(Math.min(m[0].length, lines[i].length - lines[i].trimStart().length)));
        }
        while (i < lines.length && lines[i].trim() === '' && i + 1 < lines.length && itemStart.test(lines[i + 1])) i++;
        const task = /^\[([ xX])\] /.exec(body[0]);
        if (task) body[0] = body[0].slice(4);
        list.items.push({task: task ? task[1] !== ' ' : null, children: parseBlocks(body, depth + 1)});
      }
      blocks.push(list);
      continue;
    }
    if (line.includes('|') && i + 1 < lines.length && lines[i + 1].includes('-')) {
      const head = cells(line), marks = cells(lines[i + 1]);
      if (marks.length === head.length && marks.every(c => /^:?-+:?$/.test(c))) {
        const align = marks.map(c => c.endsWith(':') ? (c.startsWith(':') ? 'center' : 'right') : '');
        const rows = [head.map(parseInline)];
        for (i += 2; i < lines.length && lines[i].includes('|') && lines[i].trim() !== ''; i++) {
          const row = cells(lines[i]);
          rows.push(head.map((_, n) => parseInline(row[n] || '')));
        }
        blocks.push({type: 'table', align, rows});
        continue;
      }
    }
    const body = [line.trim()];
    for (i++; i < lines.length && lines[i].trim() !== '' && !startsBlock(lines[i]); i++) body.push(lines[i].trim());
    blocks.push({type: 'paragraph', children: parseInline(body.join('\n'))});
  }
  return blocks;
}

function startsBlock(line) {
  return fenceStart.test(line) || headingStart.test(line) || quoteStart.test(line) || itemStart.test(line) || ruleLine.test(line);
}

// cells splits a row of a table.
function cells(line) {
  const out = [''];
  let code = false;
  line = line.trim();
  for (let i = 0; i < line.length; i++) {
    if (line[i] === '\\' && line[i + 1] === '|') { out[out.length - 1] += '|'; i++; continue; }
    if (line[i] === '`') code = !code;
    if (line[i] === '|' && !code) out.push(''); else out[out.length - 1] += line[i];
  }
  if (out[0].trim() === '') out.shift();
  if (out.length && out[out.length - 1].trim() === '') out.pop();
  return out.map(c => c.trim());
}

const autoLink = /https?:\/\/[^\s<>]+/y;
const angleLink = /<((?:https?:\/\/|mailto:)[^\s<>]+)>/y;
const word = /[\p{L}\p{N}]/u;

// parseInline returns the text, code, links and emphasis in a piece of text.
function parseInline(s, depth = 0) {
  const nodes = [], missing = new Set(); // delimiters that do not occur again
  let text = '', i = 0;
  const push = node => {
    if (text) nodes.push({type: 'text', text});
    text = '';
    if (node) nodes.push(node);
  };
  const find = (mark, from, ok) => {
    if (missing.has(mark)) return -1;
    for (let at = s.indexOf(mark, from), tries = 0; at >= 0 && tries < 100; at = s.indexOf(mark, at + 1), tries++) {
      if (!ok || ok(at)) return at;
    }
    if (s.indexOf(mark, from) < 0) missing.add(mark);
    return -1;
  };
  while (i < s.length) {
    const c = s[i];
    if (c === '\\' && i + 1 < s.length && /[!-/:-@[-`{-~]/.test(s[i + 1])) { text += s[i + 1]; i += 2; continue; }
    if (c === '\n') { push({type: 'break'}); i++; continue; }
    if (c === '`') {
      let n = 1;
      while (s[i + n] === '`') n++;
      const mark = '`'.repeat(n), end = find(mark, i + n, at => s[at - 1] !== '`' && s[at + n] !== '`');
      if (end < 0) { text += mark; i += n; continue; }
      push({type: 'codespan', text: s.slice(i + n, end).replace(/\n/g, ' ')});
      i = end + n;
      continue;
    }
    if (depth < maxDepth && (c === '[' || c === '!' && s[i + 1] === '[')) {
      const link = linkAt(s, c === '!' ? i + 1 : i, find);
      if (link) {
        // Pictures are not loaded: their address could carry away what the model knows.
        push({type: 'link', href: link.href, children: parseInline(link.label || link.href, depth + 1)});
        i = link.end;
        continue;
      }
    }
    if (c === '<') {
      angleLink.lastIndex = i;
      const m = angleLink.exec(s);
      if (m) { push({type: 'link', href: m[1], children: [{type: 'text', text: m[1]}]}); i += m[0].length; continue; }
    }
    if (c === 'h' && !word.test(s[i - 1] || ' ')) {
      autoLink.lastIndex = i;
      const m = autoLink.exec(s);
      if (m) {
        let href = m[0];
        // The end of a sentence, and brackets around the address, are not part of it.
        let level = 0;
        for (const c of href) level += c === '(' ? 1 : c === ')' ? -1 : 0;
        for (;;) {
          const end = href[href.length - 1];
          if (end === ')' && level < 0) level++;
          else if (!/[.,:;"'!?*_~`\]]/.test(end)) break;
          href = href.slice(0, -1);
        }
        push({type: 'link', href, children: [{type: 'text', text: href}]});
        i += href.length;
        continue;
      }
    }
    if (depth < maxDepth && (c === '*' || c === '_' || c === '~')) {
      const double = s[i + 1] === c, mark = double ? c + c : c;
      const opens = /\S/.test(s[i + mark.length] || ' ') && !(c === '_' && word.test(s[i - 1] || ' ')) && (c !== '~' || double);
      const end = !opens ? -1 : find(mark, i + mark.length + 1, at => /\S/.test(s[at - 1])
        && !(c === '_' && word.test(s[at + mark.length] || ' ')) && (double ? s[at + 2] !== c : s[at + 1] !== c && s[at - 1] !== c));
      if (end >= 0) {
        push({type: c === '~' ? 'strike' : double ? 'strong' : 'em', children: parseInline(s.slice(i + mark.length, end), depth + 1)});
        i = end + mark.length;
        continue;
      }
      text += mark;
      i += mark.length;
      continue;
    }
    text += c;
    i++;
  }
  push();
  return nodes;
}

// linkAt reads [label](address "title") at s[start].
function linkAt(s, start, find) {
  if (find('](', start) < 0) return null;
  let level = 0, close = -1;
  for (let i = start; i < s.length && i < start + 2000; i++) {
    if (s[i] === '\\') i++;
    else if (s[i] === '[') level++;
    else if (s[i] === ']' && --level === 0) { close = i; break; }
  }
  if (close < 0 || s[close + 1] !== '(') return null;
  level = 0;
  for (let i = close + 1; i < s.length && s[i] !== '\n'; i++) {
    // An address with more brackets inside of each other is none.
    if (s[i] === '(' && ++level > 32) return null;
    if (s[i] === ')' && --level === 0) {
      const href = s.slice(close + 2, i).trim().split(/\s/)[0].replace(/^<|>$/g, '');
      return {label: s.slice(start + 1, close), href, end: i + 1};
    }
  }
  return null;
}

// safeURL returns an address if it leads to a web page or a mail program, and ''
// for everything else, such as javascript: or data:.
function safeURL(href) {
  try {
    const u = new URL(href);
    return ['http:', 'https:', 'mailto:'].includes(u.protocol) ? u.href : '';
  } catch {
    return '';
  }
}

const inlineTags = {strong: 'strong', em: 'em', strike: 's'};

// markdownNodes returns the DOM nodes for a parsed text. copyButton makes a
// button that copies a text.
function markdownNodes(tree, copyButton) {
  const make = (tag, children) => {
    const e = document.createElement(tag);
    e.append(...children);
    return e;
  };
  const all = list => list.map(one);
  const one = node => {
    switch (node.type) {
    case 'text': return document.createTextNode(node.text);
    case 'break': return document.createElement('br');
    case 'codespan': return make('code', [node.text]);
    case 'strong': case 'em': case 'strike': return make(inlineTags[node.type], all(node.children));
    case 'link': {
      const href = safeURL(node.href);
      if (!href) return make('span', all(node.children));
      const a = make('a', all(node.children));
      a.href = href;
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
      a.title = href;
      return a;
    }
    case 'paragraph': return make('p', all(node.children));
    case 'heading': return make('h' + node.level, all(node.children));
    case 'rule': return document.createElement('hr');
    case 'quote': return make('blockquote', all(node.children));
    case 'code': {
      const box = make('div', [make('div', [make('span', [node.lang]), copyButton(node.text)]), make('pre', [make('code', [node.text])])]);
      box.className = 'code';
      return box;
    }
    case 'list': {
      const list = document.createElement(node.ordered ? 'ol' : 'ul');
      if (node.ordered) list.start = node.start;
      for (const item of node.items) {
        const li = document.createElement('li');
        if (item.task !== null) {
          const box = document.createElement('input');
          box.type = 'checkbox';
          box.checked = item.task;
          box.disabled = true;
          li.append(box, ' ');
        }
        // A single paragraph does not need the space around it.
        if (item.children[0]?.type === 'paragraph') li.append(...all(item.children[0].children), ...all(item.children.slice(1)));
        else li.append(...all(item.children));
        list.append(li);
      }
      return list;
    }
    case 'table': {
      const table = document.createElement('table');
      node.rows.forEach((row, r) => {
        const tr = document.createElement('tr');
        row.forEach((cell, n) => {
          const td = make(r === 0 ? 'th' : 'td', all(cell));
          if (node.align[n]) td.className = node.align[n];
          tr.append(td);
        });
        table.append(tr);
      });
      const box = make('div', [table]);
      box.className = 'table';
      return box;
    }
    }
    return document.createTextNode('');
  };
  return all(tree);
}
