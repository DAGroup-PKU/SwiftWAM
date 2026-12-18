'use strict';

// Content is readable without JS. Only enhance controls the browser supports.
const select = (selector, root = document) => root.querySelector(selector);
const all = (selector, root = document) => Array.from(root.querySelectorAll(selector));
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
const smallScreen = matchMedia('(max-width: 760px)');
const motion = () => reducedMotion.matches ? 'instant' : 'smooth';
const icon = (button, name) => select('use', button).setAttribute('href', '#i-' + name);

function navigation() {
  const menu = select('.toggle-menu');
  const links = all('nav a[href^="#"]');
  function expand(open) {
    menu.setAttribute('aria-expanded', String(open));
    icon(menu, open ? 'close' : 'menu');
  }
  function reset() {
    menu.hidden = !smallScreen.matches;
    expand(false);
  }
  reset();
  smallScreen.addEventListener('change', reset);
  menu.addEventListener('click', () => expand(menu.getAttribute('aria-expanded') !== 'true'));
  document.addEventListener('click', e => {
    if (!menu.contains(e.target)) expand(false);
  });
  document.addEventListener('focusin', e => {
    if (!e.target.closest('.nav-row')) expand(false);
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') {
      expand(false);
      menu.focus();
    }
  });
  const sections = links.map(link => select(link.hash));
  function highlight() {
    const last = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 4;
    let active = last ? sections.length - 1 : -1;
    if (!last) sections.forEach((section, i) => {
      if (section.getBoundingClientRect().top <= 120) active = i;
    });
    links.forEach((link, i) => {
      if (i === active) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }
  window.addEventListener('scroll', highlight, {passive: true});
  window.addEventListener('resize', highlight);
  highlight();
}

const cards = all('.clip');
const loops = cards.map(card => select('video', card));
const player = select('#player');
const diagram = select('#diagram');

function carousel() {
  const track = select('.gallery');
  const pages = select('.pagination');
  const dots = all('button', pages);
  const positions = () => cards.map(card => card.offsetLeft - cards[0].offsetLeft);
  function update() {
    const end = track.scrollWidth - track.clientWidth;
    const offsets = positions();
    let current = 0;
    offsets.forEach((pos, i) => {
      if (Math.abs(track.scrollLeft - Math.min(pos, end)) <
          Math.abs(track.scrollLeft - Math.min(offsets[current], end))) current = i;
    });
    dots.forEach((dot, i) => {
      if (i === current) dot.setAttribute('aria-current', 'true');
      else dot.removeAttribute('aria-current');
    });
  }
  dots.forEach((dot, i) => dot.addEventListener('click', () => {
    track.scrollTo({left: positions()[i], behavior: motion()});
  }));
  track.addEventListener('scroll', update, {passive: true});
  window.addEventListener('resize', update);
  pages.hidden = false;
}

// Only request the short, silent previews while they are visible. The full
// resolution videos are ordinary links, loaded on demand by the player below.
function previews() {
  const button = select('.toggle-loops');
  let enabled = !reducedMotion.matches && !navigator.connection?.saveData;
  const visible = new Set();
  function label() {
    icon(button, enabled ? 'pause' : 'play');
    select('span', button).textContent = enabled ? 'Pause previews' : 'Play previews';
  }
  function refresh() {
    const play = enabled && !document.hidden && !player.open && !diagram.open;
    loops.forEach(video => {
      if (!play || !visible.has(video)) {
        video.pause();
        return;
      }
      if (!video.hasAttribute('src')) video.src = video.dataset.src;
      if (!video.paused) return;
      video.muted = true;
      video.play().catch(error => {
        if (error.name === 'NotAllowedError' && video.paused && enabled && !document.hidden) {
          enabled = false;
          label();
          refresh();
        }
      });
    });
  }
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (entry.intersectionRatio >= 0.25) visible.add(entry.target);
        else visible.delete(entry.target);
      }
      refresh();
    }, {threshold: [0, 0.25]});
    loops.forEach(video => observer.observe(video));
  } else {
    loops.forEach(video => visible.add(video));
  }
  button.addEventListener('click', () => {
    enabled = !enabled;
    label();
    refresh();
  });
  reducedMotion.addEventListener('change', () => {
    if (reducedMotion.matches) {
      enabled = false;
      label();
      refresh();
    }
  });
  document.addEventListener('visibilitychange', refresh);
  window.addEventListener('pageshow', refresh);
  button.hidden = false;
  label();
  refresh();
  return refresh;
}

const demos = {
  conveyor: {
    title: 'Conveyor block stacking',
    instruction: 'Move the blocks to the other side of the table.',
    description: 'One arm loads two blocks onto the moving belt. The other catches them and stacks them on the opposite side.'
  },
  serving: {
    title: 'Serving cards and seeds',
    instruction: 'Pass the playing cards and sunflower seeds to the guests.',
    description: 'As the guest moves their hand, the robot passes them a pack of cards, then scoops sunflower seeds into their palm.'
  },
  cleanup: {
    title: 'Bimanual tabletop cleanup',
    instruction: 'Clean up playing cards and the sunflower seed shells on the desk.',
    description: 'The robot puts away the cards and gathers the shells with a cloth. One arm holds the bin against the table while the other sweeps the shells into it.'
  }
};

function dialogs(refresh) {
  if (typeof player.showModal !== 'function') return;
  const movie = select('video', player);
  const errorNote = select('.playback-error', player);
  movie.addEventListener('error', () => {
    if (player.open && movie.hasAttribute('src')) errorNote.hidden = false;
  });
  let current = 0;
  function showDemo(i) {
    current = (i + cards.length) % cards.length;
    const card = cards[current];
    const demo = demos[card.dataset.demo];
    select('#video-title').textContent = demo.title;
    select('#instruction').textContent = '“' + demo.instruction + '”';
    select('#video-desc').textContent = demo.description;
    movie.setAttribute('aria-label', demo.title);
    if (!player.open) player.showModal();
    refresh();
    errorNote.hidden = true;
    select('a', errorNote).href = card.href;
    movie.poster = loops[current].poster;
    movie.src = card.href;
    // Native controls stay available if the browser blocks playback.
    movie.play().catch(() => {});
  }
  function ordinaryClick(e) {
    return !e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey && e.button === 0;
  }
  cards.forEach((card, i) => card.addEventListener('click', e => {
    if (!ordinaryClick(e)) return;
    e.preventDefault();
    showDemo(i);
  }));
  all('[data-shift]', player).forEach(button => button.addEventListener('click', () => {
    showDemo(current + Number(button.dataset.shift));
  }));
  player.addEventListener('keydown', e => {
    if (e.target === movie) return; // Keep native seeking shortcuts.
    if (e.key === 'ArrowRight') showDemo(current + 1);
    if (e.key === 'ArrowLeft') showDemo(current - 1);
  });
  player.addEventListener('close', () => {
    movie.pause();
    movie.removeAttribute('src');
    movie.load();
  });

  const figure = select('.architecture');
  const viewport = select('.viewport');
  const image = select('img', viewport);
  const zoom = select('.zoom');
  function magnify(on, x = 0, y = 0) {
    viewport.classList.toggle('enlarged', on);
    zoom.textContent = on ? 'Fit view' : 'Zoom in';
    zoom.setAttribute('aria-pressed', String(on));
    viewport.scrollLeft = x * image.clientWidth - viewport.clientWidth / 2;
    viewport.scrollTop = y * image.clientHeight - viewport.clientHeight / 2;
  }
  figure.addEventListener('click', e => {
    if (!ordinaryClick(e)) return;
    e.preventDefault();
    image.loading = 'eager';
    diagram.showModal();
    refresh();
    magnify(false);
  });
  zoom.addEventListener('click', () => magnify(!viewport.classList.contains('enlarged')));
  image.addEventListener('click', e => {
    const bounds = image.getBoundingClientRect();
    magnify(!viewport.classList.contains('enlarged'),
      (e.clientX - bounds.left) / bounds.width, (e.clientY - bounds.top) / bounds.height);
  });
  [diagram, player].forEach(dialog => {
    select('[data-close]', dialog).addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', e => {
      if (e.target !== dialog) return;
      const b = dialog.getBoundingClientRect();
      if (e.clientX < b.left || e.clientX > b.right ||
          e.clientY < b.top || e.clientY > b.bottom) dialog.close();
    });
    dialog.addEventListener('close', refresh);
  });
}

function benchmarks() {
  const list = select('.tabs');
  const tabs = all('button', list);
  const panels = tabs.map(tab => document.getElementById(tab.getAttribute('aria-controls')));
  function activate(index, focus = false) {
    tabs.forEach((tab, i) => {
      tab.setAttribute('aria-selected', String(i === index));
      tab.tabIndex = (i === index) ? 0 : -1;
      panels[i].hidden = i !== index;
    });
    if (focus) tabs[index].focus();
  }
  list.setAttribute('role', 'tablist');
  tabs.forEach((tab, i) => {
    tab.setAttribute('role', 'tab');
    panels[i].setAttribute('role', 'tabpanel');
    panels[i].setAttribute('aria-labelledby', tab.id);
    panels[i].tabIndex = 0;
    tab.addEventListener('click', () => activate(i));
    tab.addEventListener('keydown', e => {
      const keys = {ArrowRight: (i + 1) % tabs.length, ArrowLeft: (i + tabs.length - 1) % tabs.length,
        Home: 0, End: tabs.length - 1};
      if (Object.prototype.hasOwnProperty.call(keys, e.key)) {
        e.preventDefault();
        activate(keys[e.key], true);
      }
    });
  });
  function followHash() {
    const index = panels.findIndex(panel => '#' + panel.id === location.hash);
    if (index >= 0) {
      activate(index);
      select('#results').scrollIntoView({behavior: 'instant'});
    }
  }
  list.hidden = false;
  activate(0);
  followHash();
  window.addEventListener('hashchange', followHash);
}

function citation() {
  const button = select('.copy');
  const label = select('span', button);
  const citation = select('#bibtex');
  let timeout;
  button.hidden = false;
  button.addEventListener('click', async () => {
    let copied = false;
    try {
      await navigator.clipboard.writeText(citation.textContent.trim());
      copied = true;
    } catch {
      // Local files and restricted browsers may deny the Clipboard API.
      const selection = getSelection();
      const range = document.createRange();
      range.selectNodeContents(citation);
      selection.removeAllRanges();
      selection.addRange(range);
      try { copied = document.execCommand('copy'); } catch { /* leave the text selected */ }
      if (copied) selection.removeAllRanges();
    }
    label.textContent = copied ? 'Copied' : 'Text selected';
    clearTimeout(timeout);
    timeout = setTimeout(() => { label.textContent = 'Copy BibTeX'; }, 2400);
  });
}

navigation();
carousel();
dialogs(previews());
benchmarks();
citation();
