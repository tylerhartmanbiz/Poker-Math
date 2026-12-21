import sys,os,torch,numpy as np,coremltools as ct,shutil,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'.'); import train as T
out,B=sys.argv[1],int(sys.argv[2]); n=T.Net(); n.load_state_dict(torch.load('net.pt')); n.eval()
class U(torch.nn.Module):
    def __init__(s): super().__init__(); s.n=n
    def forward(s,x): return s.n.f(x*(1/127.5)-1).flatten(2).log_softmax(1)
u=U().eval(); ex=torch.zeros(B,3,T.H,T.W); tr=torch.jit.trace(u,ex)
m=ct.convert(tr,inputs=[ct.TensorType('x',ex.shape,dtype=np.float32)],outputs=[ct.TensorType('y',dtype=np.float32)],minimum_deployment_target=ct.target.macOS14,compute_precision=ct.precision.FLOAT16)
shutil.rmtree(out,ignore_errors=True); m.save('/tmp/fr.mlpackage'); c=ct.models.utils.compile_model('/tmp/fr.mlpackage',out) ; print('saved',c)
