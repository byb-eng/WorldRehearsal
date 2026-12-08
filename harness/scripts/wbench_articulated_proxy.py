"""Readable coarse kinematic bodies. Geometry only; no claim of physical simulation."""
import numpy as np
from world_harness.gaming_actor import ellipsoid

def body(species,phase=0.,direction=(0.,1.),moving=True):
 parts=[];d=np.array([direction[0],0.,direction[1]],float);d/=max(np.linalg.norm(d),1e-9)
 def oval(p,r,g):
  v,f=ellipsoid(np.array(p,float),np.array(r,float));parts.append((v,f,g))
 def bone(a,b,r,g):
  a,b=np.array(a,float),np.array(b,float);axis=b-a;length=np.linalg.norm(axis);axis/=max(length,1e-9);u=np.cross(axis,[0.,0.,1.])
  if np.linalg.norm(u)<.01:u=np.cross(axis,[1.,0.,0.])
  u/=np.linalg.norm(u);v,f=ellipsoid((a+b)/2,[r,length/2+r*.25,r],np.column_stack([u,axis,np.cross(u,axis)]));parts.append((v,f,g))
 def feet(side,front=0.,span=.15,amplitude=.24,lift=.15):
  t=(phase/(2*np.pi)+(0 if side>0 else .5)+(front*.25 if front else 0))%1
  if not moving:return np.array([side*span,-.06,front])
  # stance foot travels backward relative to moving root; swing returns with zero endpoint velocity.
  if t<.6:q=1-2*t/.6;up=0.
  else:s=(t-.6)/.4;q=-np.cos(np.pi*s);up=lift*np.sin(np.pi*s)**2
  return np.array([side*span,-.06-up,front])+d*amplitude*q
 if species=='human':
  bob=.022*np.cos(2*phase) if moving else 0.
  pelvis=np.array([0.,-.91+bob,0.]);oval(pelvis,[.19,.15,.13],128)
  oval([0,-1.25+bob,0],[.24,.32,.14],165);bone([0,-1.51+bob,0],[0,-1.60+bob,0],.065,145);oval([0,-1.76+bob,0],[.14,.17,.135],190)
  for side in [-1,1]:
   hip=pelvis+[side*.115,0,0];ankle=feet(side);mid=(hip+ankle)/2;dist=np.linalg.norm(ankle-hip);bend=np.sqrt(max(.44**2-(dist/2)**2,.002));knee=mid+np.array([0,0,bend])
   bone(hip,knee,.085,145);bone(knee,ankle,.065,175);oval(ankle+[0,.015,.055],[.075,.045,.14],105)
   shoulder=np.array([side*.255,-1.43+bob,0]);s=np.sin(phase+(0 if side>0 else np.pi)) if moving else 0.
   hand=np.array([side*.34,-.91+bob,0])-d*.21*s;elbow=(shoulder+hand)/2+[side*.045,0,-.045]
   bone(shoulder,elbow,.06,145);bone(elbow,hand,.048,180);oval(hand,[.052,.07,.045],130)
 elif species=='cat':
  oval([0,-.32,0],[.13,.14,.30],165);oval([0,-.43,.28],[.11,.115,.13],190);oval([0,-.40,.39],[.07,.055,.07],150)
  for side in [-1,1]:
   oval([side*.07,-.54,.28],[.035,.07,.032],130)
   for front in [-.21,.21]:
    foot=feet(side,front,span=.09,amplitude=.10,lift=.06);hip=np.array([side*.09,-.30,front]);knee=(hip+foot)/2+[0,0,.035];bone(hip,knee,.04,135);bone(knee,foot,.03,175);oval(foot+[0,.025,.025],[.045,.035,.065],105)
  tail=[[0,-.34,-.29],[.025*np.sin(phase*.5),-.53,-.38],[.04*np.sin(phase*.5),-.71,-.39]]
  for a,b in zip(tail,tail[1:]):bone(a,b,.028,135)
 elif species=='vehicle':
  # Same reused WorldOlympiad coarse car; wheel spokes make rolling observable.
  from world_harness.gaming_actor import layers
  tr=dict(spec=dict(species='vehicle'),position=np.zeros((1,3)),yaw=np.zeros(1),phase=np.zeros(1));parts=layers(tr,0)
  for x in [-.89,.89]:
   for z in [-.85,.85]:
    for k in range(3):
     a=phase+k*np.pi/3;bone([x,-.20-.14*np.cos(a),z-.20*np.sin(a)],[x,-.20+.14*np.cos(a),z+.20*np.sin(a)],.018,190)
 return parts

def shade(parts):
 """Fixed neutral lighting reveals volume; eight gray bins retain depth ordering."""
 bins={};light=np.array([-.4,-.7,-.6]);light/=np.linalg.norm(light)
 for v,f,g in parts:
  a=v[f];n=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)
  values=np.clip(np.rint((g+35*(n@light))/16)*16,80,224).astype(int)
  for val in np.unique(values):
   vs,fs=bins.setdefault(int(val),([],[]));off=sum(len(x) for x in vs);vs.append(v);fs.append(f[values==val]+off)
 return [(np.concatenate(v),np.concatenate(f),g) for g,(v,f) in bins.items()]
