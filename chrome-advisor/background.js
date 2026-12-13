const COLONIST_ORIGIN = 'https://colonist.io';
const lastCapture = new Map();

function isColonist(url) {
  return typeof url === 'string' && URL.canParse(url) && new URL(url).origin === COLONIST_ORIGIN;
}

chrome.action.onClicked.addListener(async tab => {
  if (!isColonist(tab.url)) return;
  try {
    await chrome.scripting.executeScript({
      target:{tabId:tab.id}, files:['colonist-board.js','colonist-controls.js','colonist-reader.js'],
    });
  } catch (error) {
    console.warn('Could not open the Colonist screen reader',error);
  }
});

chrome.tabs.onRemoved.addListener(tabId => lastCapture.delete(tabId));
chrome.runtime.onMessage.addListener((message, sender, respond) => {
  if (message?.type !== 'colonist-board-frame' || sender.frameId !== 0 || !isColonist(sender.url)) return;
  const tab = sender.tab;
  if (!tab) return;

  async function capture() {
    const [before] = await chrome.tabs.query({active:true,windowId:tab.windowId});
    if (before?.id !== tab.id || before.url !== sender.url) throw new Error('Keep the Bots match tab visible.');
    const now = Date.now();
    if (now - (lastCapture.get(tab.id) ?? 0) < 650) throw new Error('Wait for the next board scan.');
    lastCapture.set(tab.id, now);
    const frame = await chrome.tabs.captureVisibleTab(tab.windowId,{format:'png'});
    const [after] = await chrome.tabs.query({active:true,windowId:tab.windowId});
    if (after?.id !== tab.id || after.url !== before.url) throw new Error('The active tab changed during the scan.');
    return frame;
  }

  capture().then(frame => respond({frame}),error => respond({error:error.message}));
  return true;
});
