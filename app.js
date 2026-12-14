const $ = id => document.getElementById(id);
let worker;
function createWorker() {
  const w = new Worker('./worker.js', {type:'module'});
  w.onmessage = ({data}) => {
    if (data.type === 'status') $('status').textContent = data.text;
    if (data.type === 'progress') { $('progress').hidden = false; $('progress').value = data.value; }
    if (data.type === 'story') { $('story').textContent = data.text; $('story').classList.remove('placeholder'); $('copy').disabled = false; }
    if (data.type === 'done' || data.type === 'error') {
      $('generate').disabled = false; $('stop').hidden = true; $('progress').hidden = true;
      $('status').textContent = data.text;
    }
  };
  w.onerror = e => { $('status').textContent = `运行失败：${e.message}`; $('generate').disabled = false; $('stop').hidden = true; };
  return w;
}
$('generate').onclick = () => {
  const prompt = $('prompt').value;
  if (!prompt.trim()) { $('status').textContent = '请先输入英文故事开头。'; return; }
  worker ||= createWorker();
  $('generate').disabled = true; $('stop').hidden = false; $('copy').disabled = true;
  $('story').textContent = prompt; $('story').classList.remove('placeholder');
  worker.postMessage({prompt, length:Number($('length').value)});
};
$('stop').onclick = () => { worker?.terminate(); worker = null; $('generate').disabled = false; $('stop').hidden = true; $('progress').hidden = true; $('status').textContent = '已停止生成。'; };
$('copy').onclick = async () => { try { await navigator.clipboard.writeText($('story').textContent); $('status').textContent = '已复制故事。'; } catch { $('status').textContent = '复制失败，请手动选择文字复制。'; } };
