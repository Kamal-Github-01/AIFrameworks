const out = document.getElementById('out');
const btn = document.getElementById('ping');

btn.addEventListener('click', async () => {
  const ws = new WebSocket(`ws://${location.host}/api/ws/ai`);
  ws.addEventListener('open', () => {
    ws.send(JSON.stringify({ action: 'huggingface_analyze', payload: { task: 'sentiment-analysis', texts: ['Hello world'] } }));
  });
  ws.addEventListener('message', (ev) => {
    out.textContent += `\n${ev.data}`;
  });
  ws.addEventListener('error', (ev) => {
    out.textContent += `\n[error] ${JSON.stringify(ev)}`;
  });
});