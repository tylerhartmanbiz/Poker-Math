# Labelled text lines from every downloaded video: Apple OCR is the teacher. Keyframes only (cheap), evenly spread over the stream.
import sys,os,pickle,glob,subprocess,time,multiprocessing as mp,numpy as np
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,R); S=os.path.dirname(os.path.abspath(__file__))
def dur(p): return float(subprocess.run(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',p],capture_output=True,text=True).stdout)
def run(a):
    v,s,e,cap=a
    import cv2; cv2.setNumThreads(1)
    from src.vision import cards as C, config_ept as cfg, panel as P
    from src.vision.ocr import ocr
    clf=C.CardClassifier(); skins={k:x for k,x in cfg.SKINS.items() if 'text' in x}; sk0=skins['B']
    p=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-skip_frame','nokey','-ss',str(s),'-t',str(e-s),'-i',v,'-vf','scale=1280:720','-fps_mode','passthrough','-f','rawvideo','-pix_fmt','bgr24','-'],stdout=subprocess.PIPE)
    out=[]; last='B'; prev=None; pp=None; n=1280*720*3
    while len(out)<cap:
        b=p.stdout.read(n)
        if len(b)<n: break
        fr=np.frombuffer(b,np.uint8).reshape(720,1280,3)
        k=max(P.count_rows(fr,x) for x in skins.values())
        if k:
            last=P.pick_skin(fr,skins,k,clf,last); sk=skins[last]; top=sk['row_bottom_top']-sk['row_pitch']*(k-1); x0,x1=sk['panel_x']; im=fr[top:sk['row_bottom_top']+sk['row_h'],x0:x1]
            if prev is None or prev.shape!=im.shape or np.abs(prev.astype(int)-im).mean()>2:
                prev=im.copy(); out.append(('panel',last,k,prev,ocr(prev,scale=2.0)))
        if P.bar_present(fr,sk0['pot_bar']):
            x0,x1,y0,y1=sk0['pot_bar']; im=fr[y0-2:y1+2,x0:x1]
            if pp is None or np.abs(pp.astype(int)-im).mean()>2: pp=im.copy(); out.append(('pot','',1,pp,ocr(pp,scale=2.0)))
    p.kill(); p.wait(); f=f"{S}/{os.path.basename(v)[:-4]}_{int(s)}.pkl"; pickle.dump(out,open(f,'wb')); return f,len(out)
if __name__=='__main__':
    V=[v for v in glob.glob(os.path.expanduser('~/.cache/pokermath/video/*.mp4')) if '.tmp.' not in v and not glob.glob(S+'/'+os.path.basename(v)[:-4]+'_*.pkl')]; J=[]
    for v in V:
        d=dur(v)
        J+=[(v,d*(i+.15)/6,d*(i+.15)/6+d*.11,420) for i in range(6)]
    J.sort(key=lambda j:(j[1]/1e6+hash(j[0])%97)); t=time.time(); n=0
    with mp.get_context('spawn').Pool(8) as p:
        for f,k in p.imap_unordered(run,J): n+=k
    print(len(V),'videos',n,'crops',round(time.time()-t),'s')
