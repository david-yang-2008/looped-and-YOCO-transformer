import * as ort from './ort.min.mjs';
import {Tokenizer} from './tokenizers.mjs';
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href;
let session, tokenizer;
const status = text => postMessage({type:'status', text});
async function download(url, already, total) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`无法下载模型：HTTP ${response.status}`);
  if (!response.body) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader(), chunks = []; let loaded = 0;
  while (true) { const {done,value} = await reader.read(); if (done) break; chunks.push(value); loaded += value.length;
    status(`正在下载模型：${((already+loaded)/1048576).toFixed(1)} / ${(total/1048576).toFixed(1)} MiB`);
    postMessage({type:'progress', value:100*(already+loaded)/total}); }
  const bytes = new Uint8Array(loaded); let offset = 0; for(const chunk of chunks){bytes.set(chunk,offset);offset += chunk.length} return bytes;
}
async function prepare() {
  if (session) return;
  status('正在加载分词器…');
  const response = await fetch('./tokenizer.json'); if (!response.ok) throw Error('无法加载分词器。');
  tokenizer = new Tokenizer(await response.json(), {});
  const total = 67018786;
  const model = new Uint8Array(total); let offset = 0;
  for (let i=1; i<=3; i++) {
    const part = await download(`./yoco.onnx.part${i}`, offset, total);
    model.set(part,offset); offset += part.length;
  }
  if (offset !== total) throw Error('模型文件不完整，请检查网络后重试。');
  status('正在初始化模型，首次运行可能需要一些时间…');
  session = await ort.InferenceSession.create(model,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
}
function sample(logits, temperature=0.8) {
  let max = -Infinity; for (const x of logits) if (x > max) max = x;
  const weights = Float64Array.from(logits, x=>Math.exp((x-max)/temperature));
  let total = 0; for (const x of weights) total+=x;
  let pick = Math.random()*total; for(let i=0;i<weights.length;i++){pick-=weights[i];if(pick<=0)return i} return weights.length-1;
}
onmessage = async ({data}) => {
  try {
    await prepare();
    const ids = tokenizer.encode(data.prompt,{add_special_tokens:false}).ids;
    if (!ids.length) throw Error('请输入有效的故事开头。');
    if (ids.length + data.length > 512) throw Error('输入与生成长度之和不能超过 512 tokens，请缩短开头。');
    const started = performance.now(); let generated = 0;
    for (let i=0;i<data.length;i++) {
      status(`正在本机生成：${i+1} / ${data.length} tokens`);
      const tensor = new ort.Tensor('int64',BigInt64Array.from(ids,BigInt),[1,ids.length]);
      const result = await session.run({ids:tensor});
      const next = sample(result.logits.data);
      if (next===2) break;
      ids.push(next); generated++; postMessage({type:'story',text:tokenizer.decode(ids)});
    }
    const seconds = (performance.now()-started)/1000;
    postMessage({type:'done',text:`生成完成 · ${generated} tokens / ${seconds.toFixed(1)} 秒`});
  } catch(e) { postMessage({type:'error',text:`运行失败：${e.message || e}`}); }
};
