"""Action-driven references from a frozen SAM3/VGGT scene; no image regeneration.

Raster/grid math follows repair_memobench_semantic_full_v3.py and its helpers.
Geometry is initialized once, compiled rasterizer and meshes stay cached.
"""
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('/mnt/data/memobench/inputs/semantic_fixed_gray_v3/final/Real/001')
W,H,FPS,N=1344,768,24,22


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')


def camera_path(start_deg, end_deg, frames=N):
    poses=np.repeat(np.eye(4)[None],frames,axis=0)
    for p,t in zip(poses,np.deg2rad(np.linspace(start_deg,end_deg,frames))):
        p[:3,:3]=[[np.cos(t),0,np.sin(t)],[0,1,0],[-np.sin(t),0,np.cos(t)]]
    return poses


class Scene:
    def __init__(self, cache, source=SOURCE):
        started=time.perf_counter();cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
        source=Path(source)
        cv2.setNumThreads(1)
        manifest=json.loads((source/'manifest.json').read_text())
        sources={'geometry.npz':Path(manifest['geometry_source']),
                 'initial.png':source/'initial.png','camera_124.npz':source/'camera_124.npz',
                 'reference_first.png':source/'reference_first.png'}
        expected=dict(manifest['files_sha256'],**{'geometry.npz':manifest['geometry_sha256']})
        for name,path in sources.items():
            target=cache/name
            if not target.exists():shutil.copyfile(path,target)
            assert sha(target)==expected[name],name
        m=np.load(cache/'geometry.npz')
        self.layers=[(m['context_xyz'],m['context_faces'],176),
                     (m['target_xyz'],m['target_faces'],176),(m['target_xyz'],m['edge_faces'],96)]
        camera=np.load(cache/'camera_124.npz');self.k=camera['intrinsic'][0]
        assert np.allclose(camera['c2w'][0],np.eye(4),atol=1e-5)
        # Retain the original scaffold scale for direct first-frame parity.
        self.scale=max(float(np.linalg.norm(camera['c2w'][:,:3,3],axis=1).max()),1e-6)
        if self.scale==1e-6:self.scale=1.
        cpp=ROOT/'scripts/memobench_mesh_raster.cpp';lib=cache/('raster-'+sha(cpp)[:16]+'.so')
        if not lib.exists():
            subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(cpp),'-o',str(lib)],check=True)
        self.lib=ctypes.CDLL(str(lib));self.fn=self.lib.raster_depth
        self.fn.argtypes=[ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_int32),ctypes.c_int,
                          ctypes.POINTER(ctypes.c_double),ctypes.c_int,ctypes.c_int,ctypes.c_double,
                          ctypes.POINTER(ctypes.c_float)]
        self.fn.restype=None
        self.aa=np.array([[2.,0,.5],[0,2.,.5],[0,0,1.]])@self.k
        bounds=[(-4*self.scale,4*self.scale),(-2*self.scale,2*self.scale),(-4*self.scale,6*self.scale)]
        self.lines=[]
        for normal in range(3):
            axes=[a for a in range(3) if a!=normal]
            for plane in bounds[normal]:
                for fixed,vary in [axes,axes[::-1]]:
                    for t in np.arange(bounds[fixed][0],bounds[fixed][1]+self.scale/2,self.scale/2):
                        a=np.zeros(3);b=np.zeros(3);a[normal]=b[normal]=plane;a[fixed]=b[fixed]=t
                        a[vary],b[vary]=bounds[vary];self.lines.append((a,b))
        self.cache=cache
        self.init_s=time.perf_counter()-started
        # Rendering must preserve the reviewed scene at the original camera.
        first=self.frame(np.eye(4));expected_pixels=np.array(Image.open(cache/'reference_first.png'))
        self.parity_max_error=int(np.abs(first.astype(int)-expected_pixels.astype(int)).max())
        assert self.parity_max_error<=1,self.parity_max_error
        write(cache/'scene.json',dict(source=str(source),geometry_sha256=sha(cache/'geometry.npz'),
              initial_sha256=sha(cache/'initial.png'),init_s=self.init_s,
              first_frame_parity_max_error=self.parity_max_error,
              geometry='Existing first-image SAM3/VGGT 2.5D surfaces; no new reconstruction.',
              scaffold='Original fixed scaffold scale; action cameras replace the official path.'))

    def depth(self,xyz,faces,pose):
        xyz=np.ascontiguousarray((xyz-pose[:3,3])@pose[:3,:3],dtype=np.float64)
        faces=np.ascontiguousarray(faces,dtype=np.int32);k=np.ascontiguousarray(self.aa)
        out=np.empty((H*2,W*2),np.float32)
        self.fn(xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),faces.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),len(faces),
                k.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),W*2,H*2,self.scale*.002,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return out

    def grid(self,pose):
        out=np.zeros((H*2,W*2),np.uint8);near=self.scale*.002
        for line in self.lines:
            a,b=(np.asarray(line)-pose[:3,3])@pose[:3,:3]
            if max(a[2],b[2])<near:continue
            if a[2]<near:a=a+(b-a)*(near-a[2])/(b[2]-a[2])
            if b[2]<near:b=b+(a-b)*(near-b[2])/(a[2]-b[2])
            q=np.array([a,b])@self.aa.T;a,b=q[:,:2]/q[:,2:]
            dx,dy=b-a;lo,hi=0.,1.;valid=True
            for p,q in [(-dx,a[0]+2),(dx,W*2+1-a[0]),(-dy,a[1]+2),(dy,H*2+1-a[1])]:
                if abs(p)<1e-12:
                    if q<0:valid=False;break
                elif p<0:lo=max(lo,q/p)
                else:hi=min(hi,q/p)
                if lo>hi:valid=False;break
            if valid:
                u,v=[tuple(np.rint(x*256).astype(int)) for x in [a+lo*(b-a),a+hi*(b-a)]]
                cv2.line(out,u,v,255,2,cv2.LINE_AA,shift=8)
        return cv2.resize(out,(W,H),interpolation=cv2.INTER_AREA)

    def frame(self,pose):
        nearest=np.full((H*2,W*2),np.inf,np.float32);values=np.zeros_like(nearest);occupied=np.zeros_like(nearest,bool)
        for xyz,faces,gray in self.layers:
            z=self.depth(xyz,faces,pose);take=np.isfinite(z)&(z<=nearest+1e-6)
            nearest[take]=z[take];values[take]=gray;occupied|=take
        alpha=cv2.resize(occupied.astype(np.float32),(W,H),interpolation=cv2.INTER_AREA)
        value=cv2.resize(values,(W,H),interpolation=cv2.INTER_AREA)
        return np.rint(value+(1-alpha)*(255-self.grid(pose))).astype(np.uint8)

    def render(self,folder,start_deg,end_deg):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        if (folder/'reference_manifest.json').exists():
            record=json.loads((folder/'reference_manifest.json').read_text())
            assert (record['start_yaw_deg'],record['end_yaw_deg'])==(start_deg,end_deg)
            assert sha(folder/'reference.mp4')==record['reference_sha256'];return record
        started=time.perf_counter();poses=camera_path(start_deg,end_deg)
        cmd=['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','gray','-s',f'{W}x{H}',
             '-r',str(FPS),'-i','pipe:0','-an','-c:v','libx264','-threads','2','-crf','0','-pix_fmt','yuv420p',str(folder/'reference.mp4')]
        enc=subprocess.Popen(cmd,stdin=subprocess.PIPE);render_s=0.;cached=None;pixel_hashes=[]
        try:
            for i,pose in enumerate(poses):
                t=time.perf_counter()
                if cached is None or start_deg!=end_deg:cached=self.frame(pose)
                render_s+=time.perf_counter()-t;pixel_hashes.append(hashlib.sha256(cached.tobytes()).hexdigest())
                enc.stdin.write(cached.tobytes())
                if i==0:Image.fromarray(cached).save(folder/'reference_first.png')
                if i==N-1:Image.fromarray(cached).save(folder/'reference_last.png')
        finally:enc.stdin.close()
        assert enc.wait()==0
        np.savez_compressed(folder/'action_camera.npz',c2w=poses,intrinsic=np.repeat(self.k[None],N,axis=0))
        target=self.layers[1][0].mean(0)
        positions=[]
        for pose in [poses[0],poses[-1]]:
            q=(target-pose[:3,3])@pose[:3,:3]@self.k.T;positions.append((q[:2]/q[2]).tolist())
        if end_deg<start_deg:assert positions[1][0]>positions[0][0], 'Left yaw must move static objects right in the image'
        record=dict(start_yaw_deg=start_deg,end_yaw_deg=end_deg,frames=N,fps=FPS,
                    duration_s=N/FPS,render_s=render_s,render_and_encode_s=time.perf_counter()-started,
                    unique_reference_frames=len(set(pixel_hashes)),pixel_sha256=pixel_hashes,
                    target_centroid_pixels=positions,reference_sha256=sha(folder/'reference.mp4'),
                    geometry_sha256=sha(self.cache/'geometry.npz'),pose_convention='OpenCV c2w; negative yaw turns left')
        write(folder/'reference_manifest.json',record);return record
