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
# Immutable verified manifest from the interrupted build, including gguf.0.
CHECKPOINT='sha256:c5b1e0bba318794f2e6b971e5631ce2770f14aebcfbbb6c978172a6d74a94b65'
PART0='sha256:367cf5b70358490de45987521bec67ea3449c1747298c9374329fa53fee24a0e'
OFFSET=5_500_000_000
def retry(fn):
    for n in range(5):
        try:return fn()
        except (OSError, subprocess.CalledProcessError,tarfile.TarError):
            if n==4:raise
            time.sleep(2**(n+1))

def prefix_hash(repo,tmp):
    # Read the existing layer only for whole-file integrity. Never push it again.
    with tmp.open('wb') as dst:
        subprocess.run(['crane','blob',repo+'@'+PART0],stdout=dst,check=True)
    with tmp.open('rb') as f:
        if 'sha256:'+hashlib.file_digest(f,'sha256').hexdigest()!=PART0:raise IOError('prefix digest')
    with tarfile.open(tmp,'r:gz') as t:
        entry=t.next()
        if entry.name!='opt/wan/gguf.0' or entry.size!=OFFSET:raise ValueError('wrong first part')
        with t.extractfile(entry) as data:h=hashlib.file_digest(data,'sha256')
    tmp.unlink()
    return h

def download_remaining(url,size,path,offset=OFFSET,opener=urllib.request.urlopen):
    # Each new request gets a fresh signed URL and resumes at the last byte on disk.
    import http.client
    failures=0
    with path.open('ab') as dst:
        if dst.tell()>size-offset:raise ValueError('invalid checkpoint')
        while offset+dst.tell()<size:
            start=offset+dst.tell()
            end=min(size-1,start+128*1024**2-1)
            req=urllib.request.Request(url+f'?download=true&offset={start}&attempt={failures}',
                headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
            try:
                with opener(req,timeout=120) as r:
                    if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}':
                        raise IOError('server did not honor exact range')
                    left=end-start+1
                    while left:
                        data=r.read(min(left,1024**2))
                        if not data:raise EOFError('short response')
                        dst.write(data)
                        left-=len(data)
                dst.flush()
                failures=0
                print('verified range through byte',end,flush=True)
            except (OSError,EOFError,http.client.HTTPException) as exc:
                dst.flush()
                failures+=1
                if failures>8:raise RuntimeError('resume limit') from None
                print('retry',type(exc).__name__,'offset',offset+dst.tell(),flush=True)
                time.sleep(min(45,2**failures))
    if path.stat().st_size!=size-offset:raise IOError('suffix length')

def main():
    if os.environ.get('GITHUB_ACTIONS')!='true':raise RuntimeError('Public workflow only')
    repo='ghcr.io/'+os.environ['GITHUB_REPOSITORY_OWNER'].lower()+'/novia-wan'
    source=repo+'@'+CHECKPOINT
    manifest=json.loads(retry(lambda:crane('manifest',source)))
    if version()[:16]!='14f8e9a77837d59f' or len(manifest['layers'])!=14 or manifest['layers'][-1]['digest']!=PART0:
        raise ValueError('checkpoint does not match; refusing clean build')
    url,name,meta=next(x for x in records() if x[1].endswith('.gguf'))
    stage=repo+':resume-'+version()[:16]
    tag='wan-'+version()[:16]
    def ready():
        try:
            digest=crane('digest',stage)
            ref=repo+'@'+digest
            current=json.loads(crane('manifest',ref))
            if len(current['layers'])==15 and current['layers'][:-1]==manifest['layers']:
                return ref
        except subprocess.CalledProcessError:pass
    ref=ready()
    if not ref:
        with tempfile.TemporaryDirectory() as td:
            td=Path(td)
            print('Reusing 14 published layers. Verifying first GGUF segment.',flush=True)
            prefix=retry(lambda:prefix_hash(repo,td/'prefix.gz'))
            suffix=td/'suffix.bin'
            download_remaining(url,meta['size'],suffix)
            with suffix.open('rb') as fd:
                while data:=fd.read(4*1024**2):prefix.update(data)
            if prefix.hexdigest()!=meta['sha256']:raise ValueError('full GGUF SHA256 mismatch')
            chunk=td/'suffix.tar.gz'
            with tarfile.open(chunk,'w:gz',compresslevel=1) as t,suffix.open('rb') as fd:
                entry=tarfile.TarInfo('opt/wan/gguf.1')
                entry.size=suffix.stat().st_size
                t.addfile(entry,fd)
            suffix.unlink()
            def push():
                prior=ready()
                if prior:return prior
                crane('append','-b',source,'-f',str(chunk),'-t',stage)
                return ready()
            ref=retry(push)
            if not ref:raise RuntimeError('missing verified manifest')
    retry(lambda:crane('tag',ref,tag))
    if crane('digest',repo+':'+tag)!=ref.split('@')[1]:raise RuntimeError('release digest mismatch')
    print(ref,flush=True)
    with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:f.write('Image: '+ref)
if __name__=='__main__':main()

