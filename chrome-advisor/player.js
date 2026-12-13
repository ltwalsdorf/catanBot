(() => {
  const origin = 'http://127.0.0.1:8765';
  if (location.origin !== origin) return;

  const host = document.createElement('div');
  host.style.cssText = 'all:initial;position:fixed;top:16px;right:16px;z-index:2147483647;';
  const shadow = host.attachShadow({mode:'closed'});
  shadow.innerHTML = `
    <style>
      .card {
        box-sizing:border-box;width:min(234px,100vw);padding:10px 12px 12px;
        border:1px solid #506878;border-radius:12px;background:#172630;color:#f5fafb;
        box-shadow:0 6px 20px #10232c66;font:14px system-ui,sans-serif;
      }
      header {display:flex;align-items:center;gap:8px;min-height:30px;cursor:grab;touch-action:none;user-select:none}
      header:active {cursor:grabbing}
      header span {color:#9db5c0;font-size:18px;line-height:1}
      button {
        width:100%;margin-top:6px;padding:7px;border:0;border-radius:6px;
        background:#a3e6cb;color:#142b25;font:inherit;font-weight:700;cursor:pointer;
      }
      button:focus-visible {outline:2px solid #fff;outline-offset:2px}
      p {margin:8px 0 0;color:#d1e0e6;font-size:12px;overflow-wrap:anywhere}
    </style>
    <section class="card" aria-label="catanBot QA Player">
      <header><span aria-hidden="true">⠿</span><strong>catanBot QA Player</strong></header>
      <button type="button">Play</button>
      <p role="status">Start a private match, then press Play.</p>
    </section>`;
  const handle = shadow.querySelector('header');
  const button = shadow.querySelector('button');
  const status = shadow.querySelector('p');
  document.documentElement.append(host);

  function place(left, top) {
    const bounds = host.getBoundingClientRect();
    host.style.left = `${Math.max(0,Math.min(left,innerWidth-bounds.width))}px`;
    host.style.top = `${Math.max(0,Math.min(top,innerHeight-bounds.height))}px`;
    host.style.right = 'auto';
  }
  const positionKey = 'qaCardPosition';
  let drag;
  let moved = false;
  chrome.storage.local.get(positionKey).then(saved => {
    const position = saved[positionKey];
    if (!moved && !drag && Number.isFinite(position?.left) && Number.isFinite(position?.top)) {
      place(position.left,position.top);
    }
  }).catch(() => {});
  handle.addEventListener('pointerdown', event => {
    if (event.button !== 0 || drag) return;
    handle.setPointerCapture(event.pointerId);
    const {left, top} = host.getBoundingClientRect();
    drag = {id:event.pointerId,x:event.clientX-left,y:event.clientY-top};
  });
  handle.addEventListener('pointermove', event => {
    if (drag?.id !== event.pointerId) return;
    moved = true;
    place(event.clientX-drag.x,event.clientY-drag.y);
  });
  handle.addEventListener('lostpointercapture', event => {
    if (drag?.id !== event.pointerId) return;
    drag = undefined;
    const {left, top} = host.getBoundingClientRect();
    chrome.storage.local.set({[positionKey]:{left,top}}).catch(() => {});
  });
  window.addEventListener('resize', () => {
    const {left, top} = host.getBoundingClientRect();
    place(left,top);
  });

  const pending = new Map();
  window.addEventListener('message', event => {
    if (event.source !== window || event.origin !== origin) return;
    const reply = event.data;
    if (reply?.channel !== 'catanbot.qa.v1.reply') return;
    const request = pending.get(reply.id);
    if (!request) return;
    pending.delete(reply.id);
    clearTimeout(request.timeout);
    if (reply.error) request.reject(new Error(reply.error));
    else request.resolve(reply.result);
  });

  function send(operation, payload) {
    return new Promise((resolve,reject) => {
      const id = crypto.randomUUID();
      const timeout = setTimeout(() => {
        pending.delete(id);
        reject(new Error(operation === 'inspect' ? 'The QA game client is unavailable.' : 'The QA client did not answer.'));
      },operation === 'choose' ? 60000 : 5000);
      pending.set(id,{resolve,reject,timeout});
      window.postMessage({channel:'catanbot.qa.v1.request',id,operation,payload},origin);
    });
  }

  let active;
  function say(text) {
    if (status.textContent !== text) status.textContent = text;
  }
  function stop(text) {
    active = undefined;
    button.textContent = 'Play';
    say(text);
  }

  async function play(session) {
    try {
      let state = await send('inspect');
      if (active !== session) return;
      const matchId = state.matchId;
      if (!matchId) return stop('Start a private match, then press Play.');
      while (active === session) {
        if (state.matchId !== matchId) return stop('Match closed. Press Play in a new match.');
        if (state.status === 'finished') return stop('Match complete.');
        if (state.status === 'error') throw new Error(state.error || 'The game paused.');
        if (state.status === 'waiting') {
          say('Waiting for your turn…');
          await new Promise(resolve => setTimeout(resolve,200));
          if (active !== session) return;
          state = await send('inspect');
          continue;
        }
        if (state.status !== 'ready') throw new Error('The QA client returned an unknown match state.');
        const {revision} = state;
        say('Choosing a move…');
        const action = await send('choose',{matchId,revision});
        if (active !== session) return;
        say('Playing your move…');
        state = await send('submit',{matchId,revision,action});
      }
    } catch (error) {
      if (active === session) stop(error.message);
    }
  }

  button.addEventListener('click', () => {
    if (active) return stop('Stopped. You can play your seat.');
    active = {};
    button.textContent = 'Stop';
    say('Connecting to your match…');
    play(active);
  });
})();
