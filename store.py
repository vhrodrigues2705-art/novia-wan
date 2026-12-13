"""Assemble public weights on a standard GitHub CPU runner. No local project inputs."""
from pathlib import Path
import os,io,tarfile,json,hashlib,tempfile,subprocess,urllib.request,zipfile,shutil,time
BASE='index.docker.io/pytorch/pytorch@sha256:c16f4c749e2d9e96878875cdf6cc45cddda1d1a36fddd371dd6f2360f1b6e2a2'
D=Path(__file__).resolve().parent
def read(path):return json.loads((D/path).read_text('utf-8-sig'))
def sha(data):return hashlib.sha256(data).hexdigest()
def version():return sha(json.dumps([read('weights.json'),read('wheels.json')],sort_keys=True).encode())
def fetch(url):
    return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Wan public runtime builder/1.0'}),timeout=180)
def put(t,name,data,mode=0o644):
    if name.startswith('/') or '..' in Path(name).parts:raise ValueError(name)
    x=tarfile.TarInfo(name);x.mode=mode;x.size=len(data)
    t.addfile(x,io.BytesIO(data))
def runtime(t):
    for file,h in read('wheels.json').items():
        package,v=file.split('-')[:2]
        with fetch(f'https://pypi.org/pypi/{package}/{v}/json') as reply:
            item=next(r for r in json.load(reply)['urls'] if r['filename']==file and r['digests']['sha256']==h)
        with fetch(item['url']) as r:b=r.read()
        if sha(b)!=h:raise ValueError(file)
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            for inf in z.infolist():
                if inf.is_dir():continue
                name=inf.filename.split('.data/purelib/')[-1]
                put(t,'opt/novia/'+name,z.read(inf),0o755 if (inf.external_attr>>16)&0o111 or 'binaries/ffmpeg' in name else 0o644)
    with fetch('https://www.apache.org/licenses/LICENSE-2.0.txt') as r:put(t,'opt/wan/LICENSE',r.read())
    put(t,'opt/wan/SOURCES.json',(D/'weights.json').read_bytes())
    put(t,'opt/wan/NOTICE',b'Wan2.1 I2V by Wan-AI. GGUF quantization by city96. Public model files redistributed under Apache-2.0. Large GGUF split for transport. See SOURCES.json for original revisions.')
def records():
    for repo,spec in read('weights.json').items():
        for path,meta in spec['files'].items():
            yield 'https://huggingface.co/'+repo+'/resolve/'+spec['revision']+'/'+path,path,meta
def small(t):
    runtime(t)
    for url,name,m in records():
        if m['size']>=100_000_000:continue
        with fetch(url) as r:b=r.read()
        if sha(b)!=m['sha256']:raise ValueError(name)
        put(t,'opt/wan/base/'+name,b)
def crane(*args):
    return subprocess.check_output(['crane',*args],text=True).strip()
class Slice:
    def __init__(self,fd,h):self.fd,self.h=fd,h
    def read(self,n):
        b=self.fd.read(n);self.h.update(b);return b
def layers(stream,name,meta,temp,limit=5_500_000_000):
    # Keep only one bounded layer on disk. Hash the original file across all parts.
    h=hashlib.sha256()
    left=meta['size']
    index=0
    while left:
        size=min(limit,left)
        key='opt/wan/base/'+name
        if name.endswith('.gguf'):key=f'opt/wan/gguf.{index}'
        elif left>limit:raise ValueError(name)
        with tarfile.open(temp,'w:gz',compresslevel=1) as t:
            ent=tarfile.TarInfo(key);ent.size=size
            t.addfile(ent,Slice(stream,h))
        index+=1;left-=size
        if not left and (stream.read(1) or h.hexdigest()!=meta['sha256']):raise ValueError(name)
        yield temp
        temp.unlink()
def main():
    if os.environ.get('GITHUB_ACTIONS')!='true':raise RuntimeError('Run from the public workflow only')
    repo='ghcr.io/'+os.environ['GITHUB_REPOSITORY_OWNER'].lower()+'/novia-wan'
    stage=repo+':stage-'+os.environ['GITHUB_RUN_ID']
    final=repo+':wan-'+version()[:16]
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)/'layer.tar.gz'
        with tarfile.open(tmp,'w:gz',compresslevel=2) as t:small(t)
        crane('mutate',BASE,'--label','org.opencontainers.image.source=https://github.com/'+os.environ['GITHUB_REPOSITORY'],'--platform','linux/amd64','--append',str(tmp),'--env','PYTHONPATH=/opt/novia','--env','HF_HUB_OFFLINE=1','--env','USE_TF=0','--env','USE_FLAX=0','--env','NOVIA_WAN='+version(),'--tag',stage)
        tmp.unlink()
        for url,name,meta in records():
            if meta['size']<100_000_000:continue
            print(name,flush=True)
            base=repo+'@'+crane('digest',stage)
            for attempt in range(3):
                try:
                    src=base
                    with fetch(url) as stream:
                        for chunk in layers(stream,name,meta,tmp):
                            crane('append','-b',src,'-f',str(chunk),'-t',stage)
                            src=repo+'@'+crane('digest',stage)
                    break
                except Exception:
                    tmp.unlink(missing_ok=True)
                    if attempt==2:raise
                    time.sleep(10)
        crane('tag',stage,final.split(':')[-1])
        ref=repo+'@'+crane('digest',final)
        print(ref)
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:f.write('Image: `'+ref+'`')
if __name__=='__main__':main()

