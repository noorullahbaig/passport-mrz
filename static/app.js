const el=id=>document.getElementById(id);
const uploadTypes = Object.freeze({
  pdf: 'application/pdf', jpg: 'image/jpeg', jpeg: 'image/jpeg', png: 'image/png',
  webp: 'image/webp', heic: 'image/heic', heif: 'image/heif',
  tif: 'image/tiff', tiff: 'image/tiff', bmp: 'image/bmp', gif: 'image/gif',
});
const mimeTypes = new Set(Object.values(uploadTypes));
let file=null,fileType=null,busy=false;
const show=(id,visible)=>el(id).hidden=!visible;
function reset(){for(const id of ['loading','message','cropBlock','nameBlock','deepSearch'])show(id,false);show('empty',true);el('crop').removeAttribute('src');el('name').textContent='';el('resultSubtitle').textContent='The cropped MRZ and name will appear here.';el('page').textContent='';}
function choose(selected) {
  if (busy) return;
  reset();
  file = null;
  fileType = null;
  if (selected) {
    const extension = selected.name.includes('.') ? selected.name.split('.').at(-1).toLowerCase() : '';
    const type = Object.hasOwn(uploadTypes, extension) ? uploadTypes[extension] : selected.type;
    let error;
    if (!mimeTypes.has(type)) error = 'Choose a PDF or supported image.';
    else if (!selected.size) error = 'The selected file is empty. Choose a nonempty PDF or image.';
    else if (selected.size > 50 * 1024 * 1024) error = 'The selected file exceeds 50 MB.';
    if (error) {
      show('empty', false);
      show('message', true);
      el('message').textContent = error;
    } else {
      file = selected;
      fileType = type;
    }
  }
  el('fileLabel').textContent = file ? file.name : 'Choose a passport file';
  el('fileHint').textContent = file ? `${(file.size / 1024 / 1024).toFixed(2)} MB · Ready to process` : 'or drag and drop here';
  el('extract').disabled = !file;
  el('clear').disabled = !file;
}
el('drop').addEventListener('click',()=>el('file').click());el('file').addEventListener('change',()=>choose(el('file').files[0]));
for(const evt of ['dragenter','dragover'])el('drop').addEventListener(evt,e=>{e.preventDefault();if(!busy)el('drop').classList.add('drag');});
for(const evt of ['dragleave','drop'])el('drop').addEventListener(evt,e=>{e.preventDefault();el('drop').classList.remove('drag');});
el('drop').addEventListener('drop',e=>choose(e.dataTransfer.files[0]));el('clear').addEventListener('click',()=>{el('file').value='';choose(null);});
async function status() {
  try {
    const response = await fetch('/api/status');
    if (!response.ok) throw new Error('Status request failed');
    const {detector, ocr, fast, build} = await response.json();
    el('engine').textContent = [fast || detector, ocr, build && `Build ${build}`].filter(Boolean).join(' · ');
  } catch {
    el('engine').textContent = 'Local server unavailable';
  }
}
async function submitFile(deepSearch) {
  if (!file || busy) return;
  busy = true;
  reset();
  show('empty', false);
  show('loading', true);
  el('result').setAttribute('aria-busy', 'true');
  const controls = ['drop', 'extract', 'clear', 'deepSearch'];
  for (const id of controls) el(id).disabled = true;
  el('resultSubtitle').textContent = deepSearch ? 'Running a deeper search.' :
    (fileType === 'application/pdf' ? 'Checking the PDF.' : 'Checking the image.');
  try {
    const url = deepSearch ? '/api/extract/deep' : '/api/extract';
    const response = await fetch(url, {
      method: 'POST',
      headers: {'Content-Type': fileType},
      body: file,
    });
    const result = await response.json();
    if (result.image) {
      el('cropLabel').textContent = result.status === 'ok' ? 'LOCALISED MRZ' : 'MRZ CANDIDATE';
      el('crop').src = result.image;
      show('cropBlock', true);
      el('page').textContent = result.page ? 'PDF page ' + result.page : '';
    }
    if (result.status === 'ok' && result.name) {
      el('name').textContent = result.name;
      show('nameBlock', true);
      el('resultSubtitle').textContent = 'Extraction complete. Compare the name with the image.';
    } else {
      el('message').textContent = result.message || 'Extraction unsuccessful.';
      show('message', true);
      show('deepSearch', result.reason === 'needs_deep_search' || (deepSearch && result.status === 'busy'));
      el('resultSubtitle').textContent = 'No reliable name returned.';
    }
  } catch {
    show('message', true);
    el('message').textContent = 'Could not reach the local reader. Check that the server is running.';
    show('deepSearch', deepSearch);
    el('resultSubtitle').textContent = 'Processing failed.';
  } finally {
    show('loading', false);
    busy = false;
    el('result').setAttribute('aria-busy', 'false');
    for (const id of controls) el(id).disabled = false;
    status();
  }
}
el('extract').addEventListener('click', () => submitFile(false));
el('deepSearch').addEventListener('click', () => submitFile(true));
el('copy').addEventListener('click',async()=>{try{await navigator.clipboard.writeText(el('name').textContent);el('copy').textContent='Copied';setTimeout(()=>el('copy').textContent='Copy',1200);}catch{el('copy').textContent='Select name to copy';}});status();
