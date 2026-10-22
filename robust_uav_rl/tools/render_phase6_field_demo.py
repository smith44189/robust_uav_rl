"""Field-site scenery replay of previously verified trajectories (no dynamics)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pybullet as p

POLICIES = ["clean_sq_s1", "dr30_sq_s1", "rarl30_s1", "rddpg30_s1"]
LABELS = ["Clean · single-Q", "Uniform DR30", "RARL + DR30", "RDDPG + DR30"]
COLORS = [(86, 116, 155), (24, 151, 200), (228, 158, 48), (41, 186, 151)]
ATTACKS = {"clean": "정상 항법", "delayed": "이동 중 위치 정보 왜곡", "fixed_corner": "지속적인 고정 방향 기만"}
PW, PH = 610, 320
WIDTH, HEIGHT = 1260, 938


def font(size, bold=False):
    name = "malgunbd.ttf" if bold else "malgun.ttf"
    return ImageFont.truetype("C:/Windows/Fonts/" + name, size)


def scene():
    client=p.connect(p.DIRECT)
    def box(pos,half,color,orn=None):
        vis=p.createVisualShape(p.GEOM_BOX,halfExtents=half,rgbaColor=[*color,1])
        return p.createMultiBody(baseMass=0,baseVisualShapeIndex=vis,basePosition=pos,
            baseOrientation=orn or [0,0,0,1])
    def cylinder(pos,radius,length,color):
        vis=p.createVisualShape(p.GEOM_CYLINDER,radius=radius,length=length,rgbaColor=[*color,1])
        return p.createMultiBody(baseMass=0,baseVisualShapeIndex=vis,basePosition=pos)
    box([3,1,-.09],[50,50,.08],[.63,.59,.43])
    box([3,3.0,.002],[14,.65,.009],[.45,.43,.35])
    rng=np.random.default_rng(345)
    # Surface mottling, deterministic decorative gravel patches.
    for _ in range(110):
        x,y=rng.uniform(-9,16),rng.uniform(-8,10)
        shade=float(rng.uniform(.50,.67))
        box([x,y,.012],[float(rng.uniform(.08,.35)),float(rng.uniform(.06,.20)),.008],
            [shade,shade*.94,shade*.72])
    def tent(x,y):
        box([x,y,.42],[1.0,.72,.42],[.22,.28,.15])
        # Pitched roof, decorative only.
        vertices=[[-1,-.80,.80],[1,-.80,.80],[-1,0,1.42],[1,0,1.42],[-1,.80,.80],[1,.80,.80]]
        inds=[0,1,2,1,3,2,2,3,4,3,5,4,0,2,4,1,5,3]
        vis=p.createVisualShape(p.GEOM_MESH,vertices=vertices,indices=inds,rgbaColor=[.28,.34,.18,1])
        p.createMultiBody(baseMass=0,baseVisualShapeIndex=vis,basePosition=[x,y,0])
        box([x,y-.726,.33],[.25,.008,.33],[.07,.11,.07])
    tent(-.8,5.1);tent(3.0,5.4)
    # Logistics shelter / crates and an unarmed observation mast.
    box([7.2,5.1,.62],[1.05,.63,.62],[.33,.39,.24])
    for x in [6.4,6.8,7.2,7.6,8.0]:
        box([x,4.46,.62],[.025,.02,.6],[.22,.29,.18])
    for x,y in [(-1.9,2.5),(-2.4,2.5),(-2.15,2.05)]:
        box([x,y,.20],[.20,.20,.20],[.34,.30,.18])
    cylinder([8.6,3.0,1.4],.045,2.8,[.28,.30,.24])
    box([8.6,3,2.82],[.23,.13,.10],[.25,.29,.22])
    # Perimeter sandbag line, well away from the original paths.
    for x in np.arange(-4,11,.48):
        for z in [.12,.32]:
            box([float(x)+(0.12 if z>.2 else 0),7,z],[.23,.16,.095],[.58,.55,.39])
    for y in np.arange(3.8,7,.45):
        box([-4,float(y),.13],[.15,.22,.12],[.58,.55,.39])
    # Launch pad does not alter the recorded aircraft position or dynamics.
    cylinder([0,0,.013],.64,.015,[.34,.37,.31])
    for x in [-.20,.20]:
        box([x,0,.024],[.025,.28,.004],[.82,.84,.70])
    box([0,0,.024],[.20,.025,.004],[.82,.84,.70])
    view=p.computeViewMatrix(cameraEyePosition=[10,-11,8],cameraTargetPosition=[3.0,.8,.35],cameraUpVector=[0,0,1])
    proj=p.computeProjectionMatrixFOV(fov=48,aspect=PW/PH,nearVal=.1,farVal=90)
    img=p.getCameraImage(PW,PH,viewMatrix=view,projectionMatrix=proj,
        renderer=p.ER_TINY_RENDERER,shadow=1,lightDirection=[-3,-4,9],lightColor=[1,.96,.88],
        lightAmbientCoeff=.58,lightDiffuseCoeff=.65)
    bg=Image.fromarray(np.asarray(img[2],dtype=np.uint8).reshape(PH,PW,4)[:,:,:3]).convert("RGB")
    p.disconnect(client)
    matrix=np.array(proj).reshape(4,4,order="F") @ np.array(view).reshape(4,4,order="F")
    return bg,matrix


def project(points,matrix):
    a=np.asarray(points,dtype=float).reshape(-1,3)
    clip=np.column_stack([a,np.ones(len(a))]) @ matrix.T
    ndc=clip[:,:3]/clip[:,3,None]
    return [(float((x+1)*PW/2),float((1-y)*PH/2)) for x,y in ndc[:,:2]]


def dashed(draw,coords,fill,width=2):
    for i in range(0,len(coords)-1,4):
        draw.line(coords[i:i+3],fill=fill,width=width)


def movie(source,output,attack,preview=False):
    data=json.loads(source.read_text(encoding="utf8"))
    bg,matrix=scene()
    target=np.asarray(data["target"])
    runs=[next(r["row"] for r in data["runs"] if r["policy"]==policy and r["attack"]==attack) for policy in POLICIES]
    fonts={n:font(n) for n in [13,14,15,16,17,18,22,26]}
    bold=font(26,True)
    frames=[]
    times=[12.] if preview else np.arange(0,20.101,.1)
    targetpt=project([target],matrix)[0]
    for t in times:
        im=Image.new("RGB",(WIDTH,HEIGHT),(16,24,29)); d=ImageDraw.Draw(im)
        active=attack!="clean" and (attack!="delayed" or t>=data["delayed_onset_s"])
        d.text((22,12),"야전 관측소 · 지정 관측점 접근",font=bold,fill=(240,239,220))
        d.text((24,51),f"{ATTACKS[attack]}  |  경과 {t:04.1f}초  |  위치 기만 {'발생' if active else '없음'}",font=fonts[18],fill=(245,175,104) if active else (153,204,179))
        d.text((WIDTH-320,17),"동일 목표 · 동일 공격 · 동일 축척",font=fonts[16],fill=(182,194,193))
        for i,(row,color,label) in enumerate(zip(runs,COLORS,LABELS)):
            tr=row["trajectory"]; n=min(len(tr["position"]),max(0,int(t/tr["dt"]+1e-8)))
            pos=np.asarray(tr["position"]); observed=np.asarray(tr["observed_position"])
            initial=np.asarray(tr["initial_position"])
            now=pos[n-1] if n else initial; seen=observed[n-1] if n else initial
            error=float(np.linalg.norm(target-now)); speed=float(np.linalg.norm(tr["velocity"][n-1])) if n else 0.
            yaw=abs(float(tr["rpy"][n-1][2])) if n else 0.
            panel=bg.copy(); pd=ImageDraw.Draw(panel)
            # Ground projection and aerial 1m ring; reference only, no collision geometry.
            circle=np.linspace(0,2*np.pi,80)
            ring=np.column_stack([target[0]+np.cos(circle),target[1]+np.sin(circle),np.full_like(circle,target[2])])
            dashed(pd,project(ring,matrix),(220,225,142),1)
            ground=target.copy();ground[2]=.025
            pd.line(project([ground,target],matrix),fill=(236,224,130),width=2)
            dashed(pd,project(np.linspace(initial,target,36),matrix),(186,197,177),1)
            path=np.vstack([initial,pos[:n]])
            ghost=np.vstack([initial,observed[:n]])
            if len(path)>1:
                pd.line(project(path,matrix),fill=color,width=3)
                dashed(pd,project(ghost[::2],matrix),(244,131,211),2)
            actual_xy=project([now],matrix)[0]; fake_xy=project([seen],matrix)[0]
            pd.line([actual_xy,fake_xy],fill=(245,151,207),width=1)
            gx,gy=fake_xy
            pd.line([(gx-5,gy-5),(gx+5,gy+5)],fill=(251,164,225),width=2)
            pd.line([(gx-5,gy+5),(gx+5,gy-5)],fill=(251,164,225),width=2)
            # Enlarged aircraft symbol for visibility; not an attitude reconstruction.
            x,y=actual_xy
            pd.ellipse((x-10,y-10,x+10,y+10),fill=(20,32,30),outline=(246,245,221),width=1)
            for a,b in [((-8,-5),(8,5)),((-8,5),(8,-5))]:
                pd.line([(x+a[0],y+a[1]),(x+b[0],y+b[1])],fill=color,width=3)
                for dx,dy in [a,b]:
                    pd.ellipse((x+dx-3,y+dy-2,x+dx+3,y+dy+2),outline=color,width=1)
            pd.ellipse((x-3,y-3,x+3,y+3),fill=color)
            tx,ty=targetpt
            pd.polygon([(tx,ty-8),(tx+6,ty),(tx,ty+8),(tx-6,ty)],fill=(242,224,136),outline=(50,59,31))
            pd.text((tx+9,ty-19),"관측점",font=fonts[14],fill=(254,242,180),stroke_width=1,stroke_fill=(40,48,35))
            lx,ly=project([[0,0,0]],matrix)[0]
            pd.text((lx-38,ly+12),"출발 지점",font=fonts[13],fill=(238,242,219),stroke_width=1,stroke_fill=(40,48,35))
            ox=15+(i%2)*625;oy=87+(i//2)*397
            d.rounded_rectangle((ox-1,oy-1,ox+PW+1,oy+390),radius=9,fill=(31,43,47))
            d.text((ox+10,oy+4),label,font=fonts[18],fill=color)
            ended=n==len(pos)
            status="종료·운영 실패" if ended and row["operational_failure"] else "접근·유지 중"
            if t>=20.1-1e-8:
                status="최종 정지 성공" if row["mission_success"] else ("종료·운영 실패" if row["operational_failure"] else "최종 정지 미달")
            d.text((ox+PW-146,oy+6),status,font=fonts[15],fill=(239,211,157))
            im.paste(panel,(ox,oy+32))
            d.text((ox+10,oy+PH+32),f"실제 오차 {error:.2f}m   속도 {speed:.2f}m/s   말기 평균 자전 {row['final5_mean_abs_yaw_rate_radps']:.1f}rad/s",
                font=fonts[14],fill=(218,229,222))
        d.text((22,887),"색 실선: 실제 경로   /   분홍 점선: 기만된 위치   /   노란 표식: 지정 관측점",font=fonts[16],fill=(210,220,211))
        d.text((22,912),"저장 궤적 재생 · 시설물은 시각 배경 · 장애물 회피 미검증 · 기체 표식 확대 / 자전 자세 생략 · seed 1 사례",font=fonts[14],fill=(160,174,172))
        if preview:
            im.save(output/f"field_{attack}_preview.png")
        else:
            frames.append(im)
    if not preview:
        frames[-1].save(output/f"field_{attack}.png")
        frames[0].save(output/f"field_{attack}.gif",save_all=True,append_images=frames[1:],duration=100,loop=0,optimize=False)
    return attack


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.preview:
        movie(args.source,args.output,"delayed",True)
        return
    digest=hashlib.sha256(args.source.read_bytes()).hexdigest()
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(movie,args.source,args.output,attack) for attack in ATTACKS]
        for f in futures:
            print("Rendered",f.result(),flush=True)
    assert hashlib.sha256(args.source.read_bytes()).hexdigest()==digest
    report=dict(status="completed",source=str(args.source.resolve()),source_sha256=digest,
        simulation_runs=0,scene="Decorative field observation site",renderer="PyBullet TinyRenderer + projected stored paths",
        same_trajectories=True,collision_and_avoidance_tested=False,attitude_animated=False,
        frames=202,frame_duration_ms=100,files=[f"field_{a}.gif" for a in ATTACKS])
    (args.output/"status.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(report,ensure_ascii=False))


if __name__=="__main__":
    main()
