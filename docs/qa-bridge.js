export const QA_ORIGIN = 'http://127.0.0.1:8765';

export function attachQaBridge(origin, controller) {
  if (location.origin !== origin) return;
  const operations = new Map([
    ['inspect', controller.inspect],
    ['choose', controller.choose],
    ['submit', controller.submit],
  ]);
  window.addEventListener('message', async event => {
    if (event.source !== window || event.origin !== origin) return;
    const request = event.data;
    if (request?.channel !== 'catanbot.qa.v1.request' || typeof request.id !== 'string') return;
    const operation = operations.get(request.operation);
    if (!operation) return;
    const reply = {channel:'catanbot.qa.v1.reply', id:request.id};
    try {
      reply.result = await operation(request.payload);
    } catch (error) {
      reply.error = error instanceof Error ? error.message : String(error);
    }
    window.postMessage(reply,origin);
  });
}
