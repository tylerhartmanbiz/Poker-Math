import glob,pickle,re,os,time,random,collections,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,sys
S=os.path.dirname(os.path.abspath(__file__)); CH="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789,.+-%/'"; IX={c:i+1 for i,c in enumerate(CH)}
CYR=str.maketrans("АВЕКМНОРСТХІ","ABEKMHOPCTXI"); H=28; W=256; PAD=6
LN=dict(eq=(20,48),name=(44,72),bar=(68,96))
def lines_of(kind,skin,k,im,res):
    if kind=='pot':
        y=(im.shape[0]-H)//2; w=im.shape[1]; R=[x for x in res if x[0].strip()]
        a=clean(R)
        m=re.fullmatch(r'POT(\d{1,3}(,\d{3})*)',a)
        if m: yield 'pot',im[y:y+H,w-200:],[(m.group(1),1,(0,0,1,1))]; yield 'pot',im[y:y+H,:90],[('POT',1,(0,0,1,1))]
        return
    for r in range(k):
        R=[(t,c,b) for t,c,b in res if 96*r<=b[1]+b[3]/2<96*(r+1)]
        for nm,(a,b_) in LN.items():
            x0={'eq':(172 if skin=='B' else 122),'name':(52 if skin=='B' else 0)}.get(nm,0); st=im[96*r+a:min(96*r+b_,im.shape[0]),x0:]
            if st.shape[0]<H: st=np.pad(st,((0,H-st.shape[0]),(0,0),(0,0)),mode='edge')
            q=[]
            for t,c,b in R:
                yc=b[1]+b[3]/2-96*r
                if nm=='eq':
                    if yc<46 and b[0]>=x0-4: q.append((t,c,b))
                elif nm=='name':
                    if 46<=yc<70 and b[0]>=x0-4: q.append((t,c,b))
                elif yc>=70: q.append((t,c,b))
            yield nm,st,q
def clean(q):
    t=' '.join(x[0] for x in sorted(q,key=lambda x:x[2][0])).upper().translate(CYR).replace('’',"'")
    return re.sub(r'\s+','',t)
def load():
    D=collections.defaultdict(list)
    for f in glob.glob(S+'/v*_*.pkl'):
        v=os.path.basename(f).rsplit('_',1)[0]
        if v=='v2407180828': continue     # another design (light blue)
        for kind,skin,k,im,res in pickle.load(open(f,'rb')):
            for nm,st,q in lines_of(kind,skin,k,im,res):
                t=clean(q); conf=min([x[1] for x in q],default=1)
                if any(c not in IX for c in t) or len(t)>34: continue
                D[v].append((nm,np.pad(st,((0,0),(PAD,W-PAD-st.shape[1]),(0,0)),mode='edge'),t,conf))
    return D
class Net(nn.Module):
    def __init__(s,n=len(CH)+1):
        super().__init__(); c=lambda a,b,k=3,p=1:nn.Sequential(nn.Conv2d(a,b,k,padding=p,bias=False),nn.BatchNorm2d(b),nn.ReLU())
        s.f=nn.Sequential(c(3,24),c(24,32),nn.MaxPool2d(2),c(32,64),nn.MaxPool2d((2,1)),c(64,80),c(80,80),c(80,160,(7,3),(0,1)),nn.Dropout(.1),c(160,128,(1,7),(0,3)),c(128,128,(1,5),(0,2)),nn.Conv2d(128,n,1))
    def forward(s,x): return s.f(x)[:,:,0]
def pack(b,aug=False):
    X=np.zeros((len(b),H,W,3),np.float32)
    for i,(nm,st,t,c) in enumerate(b):
        x=st.astype(np.float32)
        if aug:
            dy,dx=random.choice([-2,-1,-1,0,0,0,1,1,2]),random.randint(-3,3); x=np.roll(x,(dy,dx),(0,1))
            if dy>0:x[:dy]=x[dy]
            if dy<0:x[dy:]=x[dy-1]
            x=x*random.uniform(.85,1.15)+random.uniform(-15,15)+np.random.randn(*x.shape)*random.uniform(0,5)
        X[i,:,:x.shape[1]]=x; 
        if x.shape[1]<W: X[i,:,x.shape[1]:]=x[:,-1:]
    return torch.from_numpy((X/127.5-1).transpose(0,3,1,2))
def seqprob(lp,seq):      # log-probability of the decoded string, summed over every alignment (CTC forward pass)
    z=np.zeros(2*len(seq)+1,int); z[1::2]=seq; n=len(z); a=np.full(n,-1e9); a[0]=lp[0,0]
    if n>1: a[1]=lp[z[1],0]
    skip=np.zeros(n,bool); skip[3::2]=z[3::2]!=z[1:-2:2]
    for t_ in range(1,lp.shape[1]):
        b=a.copy(); b[1:]=np.logaddexp(b[1:],a[:-1]); c=np.full(n,-1e9); c[2:]=a[:-2]; b=np.where(skip,np.logaddexp(b,c),b); a=b+lp[z,t_]
    return np.logaddexp(a[-1],a[-2]) if n>1 else a[-1]
def decode(lo):
    L=lo.log_softmax(1).cpu().numpy(); out=[]
    for lp in L:
        a=lp.argmax(0); q=[int(c) for i,c in enumerate(a) if c and (i==0 or a[i-1]!=c)]
        out.append((''.join(CH[c-1] for c in q),float(np.exp(seqprob(lp,q)))))
    return out
HOLD=('v2763155404','v2588885452',*sys.argv[2:])
if __name__=='__main__':
    D=load(); print({v:len(x) for v,x in D.items()}); tr=[x for v,X in D.items() if v not in HOLD for x in X if x[3]>=.3]; te=[(v,)+x for v in HOLD for x in D[v]]
    GR=dict(name=r"[A-Z'-]{2,}(UTG(\+\d)?|\+\d)?|",bar=r'(\d{1,3}(\.\d{1,2})?[MK])?((RAISE|BET|CALL|\d-?BET|ALLINFOR|ALLINTOCALL)\d{1,3}(,\d{3})*|\d{1,3}(,\d{3})*TOCALL|CHECK|FOLD|[+-]\d{1,3}(,\d{3})*|ALLIN)?(\d{1,3}(\.\d{1,2})?[MK])?|SPLIT\d+%',eq=r'(100|\d{1,2})%|',pot=r'POT|\d{1,3}(,\d{3})*')
    tr=[x for x in tr if re.fullmatch(GR[x[0]],x[2])]      # the teacher's misreadings break the overlay's own format: leave them out
    cnt=collections.Counter((x[0],x[2]) for x in tr); w=np.array([1/ (cnt[(x[0],x[2])]**(.6 if x[0]!='bar' else .5)) for x in tr]); w/=w.sum(); print('train',len(tr),'distinct',len(cnt),'test',len(te))
    dev='mps'; net=Net(); net.load_state_dict(torch.load(S+'/net.pt')); net=net.to(dev); B=192; STEPS=int(sys.argv[1])
    ALL=torch.from_numpy(np.stack([np.pad(x[1],((3,3),(4,4),(0,0)),mode='edge') for x in tr]))      # uint8, with a margin for shifting
    opt=torch.optim.AdamW(net.parameters(),1.5e-3,weight_decay=1e-2); sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,STEPS,pct_start=.1); t0=time.time(); rng=np.random.default_rng(1)
    for s in range(STEPS):
        I=rng.choice(len(tr),B,p=w); T=[tr[i][2] for i in I]; X=ALL[torch.from_numpy(I)].to(dev).float(); parts=[]
        for q in X.split(12):
            dy,dx=int(rng.choice([1,2,2,3,3,3,4,4,5])),int(rng.integers(1,8)); parts.append(q[:,dy:dy+H,dx:dx+W])
        X=torch.cat(parts); X=X*(torch.rand(B,1,1,1,device=dev)*.3+.85)+(torch.rand(B,1,1,1,device=dev)-.5)*30+torch.randn_like(X)*torch.rand(B,1,1,1,device=dev)*5
        net.train(); lo=net((X/127.5-1).permute(0,3,1,2)).permute(2,0,1).log_softmax(2).cpu()
        y=torch.tensor([IX[c] for t in T for c in t],dtype=torch.long); loss=F.ctc_loss(lo,y,torch.full((B,),lo.shape[0]),torch.tensor([len(t) for t in T]),zero_infinity=True)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),5); opt.step(); sch.step()
        if s%250==0: print(s,round(loss.item(),4),round(time.time()-t0),'s',flush=True)
    net.eval(); torch.save(net.state_dict(),S+'/net.pt'); R=[]
    with torch.no_grad():
        for i in range(0,len(te),512): R+=decode(net(pack([x[1:] for x in te[i:i+512]]).to(dev)))
    pickle.dump([(x[0],x[1],x[2],x[3],x[4],r) for x,r in zip(te,R)],open(S+'/eval.pkl','wb'))
    for nm in ('eq','name','bar','pot'):
        I=[(x[3],r) for x,r in zip(te,R) if x[1]==nm]; n=len(I)
        print(nm,n,'all agree',f'{sum(a==r[0] for a,r in I)/n:.2%}',*[f'| conf>{c}: covers {sum(r[1]>c for a,r in I)/n:.1%} disagree {sum(r[1]>c and a!=r[0] for a,r in I)}' for c in (.5,.8,.9,.97)])
        for v in HOLD: I=[(x[3],r) for x,r in zip(te,R) if x[1]==nm and x[0]==v]; print('    ',v,len(I),'covers',round(sum(r[1]>.8 for a,r in I)/max(1,len(I)),3),'disagree',collections.Counter((a,r[0]) for a,r in I if r[1]>.8 and a!=r[0]).most_common(7))
