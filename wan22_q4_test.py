import os,sys,subprocess,json,time,urllib.request,zipfile,uuid,requests,urllib.parse
from pathlib import Path
from google.colab import files

ROOT=Path('/content/viral_wan'); COMFY=Path('/content/ComfyUI'); ROOT.mkdir(parents=True,exist_ok=True)
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True))

if not COMFY.exists():
    subprocess.run(['git','clone','--depth','1','https://github.com/comfyanonymous/ComfyUI.git',str(COMFY)],check=True)
subprocess.run([sys.executable,'-m','pip','install','-q','-r',str(COMFY/'requirements.txt')],check=True)

nodes={
'ComfyUI-GGUF':'https://github.com/city96/ComfyUI-GGUF.git',
'ComfyUI-WanVideoWrapper':'https://github.com/kijai/ComfyUI-WanVideoWrapper.git',
'ComfyUI-KJNodes':'https://github.com/kijai/ComfyUI-KJNodes.git',
'comfyui_controlnet_aux':'https://github.com/Fannovel16/comfyui_controlnet_aux.git',
'ComfyUI-VideoHelperSuite':'https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git',
'ComfyUI-segment-anything-2':'https://github.com/kijai/ComfyUI-segment-anything-2.git'}
custom=COMFY/'custom_nodes'; custom.mkdir(exist_ok=True)
for name,url in nodes.items():
    dst=custom/name
    if not dst.exists(): subprocess.run(['git','clone','--depth','1',url,str(dst)],check=True)
    req=dst/'requirements.txt'
    if req.exists(): subprocess.run([sys.executable,'-m','pip','install','-q','-r',str(req)],check=False)

from huggingface_hub import hf_hub_download
def dl(repo,filename,folder):
    target=COMFY/'models'/folder
    target.mkdir(parents=True,exist_ok=True)
    out=target/Path(filename).name
    if out.exists(): return out
    return Path(hf_hub_download(repo_id=repo,filename=filename,local_dir=str(target),local_dir_use_symlinks=False))

print('Downloading models...')
model=dl('QuantStack/Wan2.2-Animate-14B-GGUF','Wan2.2-Animate-14B-Q4_K_M.gguf','unet')
text=dl('Comfy-Org/Wan_2.2_ComfyUI_Repackaged','split_files/text_encoders/umt5_xxl_fp16.safetensors','text_encoders')
vae=dl('Kijai/WanVideo_comfy','Wan2_1_VAE_bf16.safetensors','vae')
clipv=dl('Comfy-Org/Wan_2.1_ComfyUI_repackaged','split_files/clip_vision/clip_vision_h.safetensors','clip_vision')
dl('Kijai/WanVideo_comfy','LoRAs/Wan22_relight/WanAnimate_relight_lora_fp16.safetensors','loras')
dl('Kijai/WanVideo_comfy','Lightx2v/Lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors','loras')

workflow_path=ROOT/'workflow.json'
urllib.request.urlretrieve('https://raw.githubusercontent.com/kelvinweijun/wan-2.2-animate-comfyui-kaggle/main/WAN2.2%20Animate%2012GB-VRAM-API.json',workflow_path)

input_zip=os.environ.get('VIRAL_INPUT_ZIP','')
if input_zip:
    zip_name=input_zip
    print('Using Drive input:',zip_name)
else:
    print('Upload ZIP with reference video + character photo.')
    up=files.upload()
    assert len(up)==1
    zip_name=next(iter(up))
input_dir=ROOT/'inputs'; input_dir.mkdir(exist_ok=True)
with zipfile.ZipFile(zip_name) as z: z.extractall(input_dir)
video_files=list(input_dir.rglob('*.mov'))+list(input_dir.rglob('*.mp4'))
photo_files=[p for p in input_dir.rglob('*') if p.suffix.lower() in {'.png','.jpg','.jpeg','.webp'}]
assert video_files and photo_files
VIDEO=str(video_files[0])
cand=[p for p in photo_files if 'character' in p.name.lower() or 'polo' in p.name.lower()]
PHOTO=str(cand[0] if cand else photo_files[0])
print('VIDEO',VIDEO,'PHOTO',PHOTO)

proc=subprocess.Popen([sys.executable,'main.py','--listen','127.0.0.1','--port','8188'],cwd=str(COMFY),stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT)
for _ in range(90):
    try:
        requests.get('http://127.0.0.1:8188/system_stats',timeout=2)
        break
    except Exception: time.sleep(2)
else: raise RuntimeError('ComfyUI did not start')

wf=json.load(open(workflow_path))
def upload(path,is_video=False):
    with open(path,'rb') as f:
        r=requests.post('http://127.0.0.1:8188/upload/image',files={'image':(os.path.basename(path),f,'video/mp4' if is_video else 'image/png')},data={'overwrite':'true','type':'input'},timeout=120)
    r.raise_for_status()
    return r.json()['name']

wf['64']['inputs']['image']=upload(PHOTO)
wf['13']['inputs']['video']=upload(VIDEO,True)
wf['13']['inputs']['force_rate']=25
wf['13']['inputs']['frame_load_cap']=25
wf['28']['inputs']['value']=1.0
wf['29']['inputs']['value']=1
wf['30']['inputs']['value']=25
wf['32']['inputs']['value']=480
wf['75']['inputs']['model']='Wan2.2-Animate-14B-Q4_K_M.gguf'
wf['75']['inputs']['base_precision']='fp16'
wf['75']['inputs']['load_device']='offload_device'
wf['75']['inputs']['attention_mode']='sdpa'
wf['76']['inputs']['lora_0']='WanAnimate_relight_lora_fp16.safetensors'
wf['76']['inputs']['lora_1']='Lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors'
wf['81']['inputs']['model_name']='Wan2_1_VAE_bf16.safetensors'
wf['119']['inputs']['clip_name']='umt5_xxl_fp16.safetensors'
wf['119']['inputs']['device']='cpu'
wf['124']['inputs']['text']='Replace the selected dancer with the man from the reference photo. Preserve his face, identity, hairstyle, white polo shirt, camouflage shorts and body proportions. Preserve the original dance movement, camera, lighting, background and all other people unchanged.'
wf['122']['inputs']['text']='deformed face, duplicate person, extra limbs, bad anatomy, flicker, blur, warped clothing, background changes, identity drift'
wf['54']['inputs']['value']=0 if 'value' in wf['54']['inputs'] else wf['54']['inputs'].get('value',0)
wf['106']['inputs']['frame_rate']=25
wf['106']['inputs']['save_output']=True
if '178' in wf:
    wf['178']['inputs']['save_output']=False

r=requests.post('http://127.0.0.1:8188/prompt',json={'prompt':wf,'client_id':str(uuid.uuid4())},timeout=60)
print('QUEUE',r.status_code,r.text[:1000])
r.raise_for_status()
pid=r.json()['prompt_id']

for _ in range(360):
    h=requests.get(f'http://127.0.0.1:8188/history/{pid}',timeout=15).json()
    if pid in h and h[pid].get('status',{}).get('completed'):
        break
    if pid in h and h[pid].get('status',{}).get('status_str')=='error':
        print('ERROR STATUS',h[pid].get('status')); break
    time.sleep(3)

hist=requests.get(f'http://127.0.0.1:8188/history/{pid}',timeout=30).json()[pid]
print('OUTPUT NODES',list(hist.get('outputs',{}).keys()))
outdir=ROOT/'outputs'; outdir.mkdir(exist_ok=True)
files_out=[]
for nid,out in hist.get('outputs',{}).items():
    items=out.get('videos',[])+out.get('gifs',[])
    for item in items:
        fn=item.get('filename'); sub=item.get('subfolder',''); typ=item.get('type','output')
        if not fn: continue
        u='http://127.0.0.1:8188/view?filename='+urllib.parse.quote(fn)+'&subfolder='+urllib.parse.quote(sub)+'&type='+urllib.parse.quote(typ)
        p=outdir/fn
        p.write_bytes(requests.get(u,timeout=120).content)
        files_out.append(str(p))
print('OUTPUTS',files_out)
for p in files_out:
    files.download(p)

