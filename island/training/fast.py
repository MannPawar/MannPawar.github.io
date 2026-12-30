"""The same island as island.py, traced by one small GPU program so that training never runs out of new views.
see(poses, w, h) gives, for every pixel: the way the surface faces (3), nearness, brightness, dark parts; and what it is."""
import os
os.environ.setdefault('CUDA_HOME', os.path.dirname(os.path.abspath(__file__)))
from island import *
KINDS = ['sky', 'hills', 'grass', 'sea', 'sand', 'path', 'tree'] + list(PLACES)
NEAR, FAR = 1.6, 70.
table = lambda name, T: f'__constant__ float {name}_h[]={{' + ','.join(f'{float(a)}f' for a, _ in T) + f'}}; __constant__ float {name}_r[]={{' + ','.join(f'{float(b)}f' for _, b in T) + '};\n' + f'__device__ float {name}(float z){{ int n={len(T)}; if(z<={name}_h[0]) return {name}_r[0]; for(int i=1;i<n;i++) if(z<{name}_h[i]) return {name}_r[i-1]+({name}_r[i]-{name}_r[i-1])*(z-{name}_h[i-1])/({name}_h[i]-{name}_h[i-1]); return {name}_r[n-1]; }}\n'
order = list(PLACES); boxes = {n: (lo, hi) for n, _, _, lo, hi in SHAPES}; NP = len(order)
boxes.update(letter=((-2.55, -.85, 0), (2.55, .85, 5.6)), stones=((-3.6, -2.2, 0), (3.6, 2.6, 5.2)), gramophone=((-1.75, -2.6, 0), (1.75, 1.8, 6.3)), poems=((-2.3, -1.4, 0), (2.3, 1.4, 4.4)), blackhole=((0, 0, -9), (0, 0, -9)))
STONES = [(-2.7, .3, 3.3, .1), (-1.35, 1.6, 4.3, -.05), (.3, 2., 4.9, .04), (1.75, 1.4, 4.0, -.06), (2.75, .1, 3.0, -.12)]      # x, y, height, lean
arr = lambda name, v: f'__constant__ float {name}[]={{' + ','.join(f'{float(q)}f' for q in v) + '};\n'
SRC = table('outline', OUTLINE) + table('skep', SKEP) + table('tower', TOWER) + arr('PX', [PLACES[k][0][0] for k in order]) + arr('PY', [PLACES[k][0][1] for k in order]) + arr('PC', [math.cos(facing(k)) for k in order]) + arr('PS', [math.sin(facing(k)) for k in order]) \
    + arr('LO', [q for k in order for q in boxes[k][0]]) + arr('HI', [q for k in order for q in boxes[k][1]]) + arr('ST', [q for t in STONES for q in t]) + arr('GL', [int(v) / 1000 for v in GLYPH[2].split()]) + f'#define GW {GLYPH[0]}\n#define GH {GLYPH[1]}\n#define NP {NP}\n' + arr('TR', [q for t in TREES for q in t]) + f'#define NT {len(TREES)}\n#define ISLE {R}f\n#define EYEH {EYE}f\n' + '''
#define PI 3.14159265f
struct V{float x,y,z;};
__device__ float mn(float a,float b){return a<b?a:b;} __device__ float mx(float a,float b){return a>b?a:b;} __device__ float cl(float v,float a,float b){return mn(mx(v,a),b);}
__device__ float box(V p,float cx,float cy,float cz,float bx,float by,float bz){ float x=fabsf(p.x-cx)-bx,y=fabsf(p.y-cy)-by,z=fabsf(p.z-cz)-bz; float a=mx(x,0),b=mx(y,0),c=mx(z,0); return sqrtf(a*a+b*b+c*c)+mn(mx(x,mx(y,z)),0); }
__device__ float tube(V p,float cx,float cy,float cz,float r,float h){ return mx(hypotf(p.x-cx,p.y-cy)-r,fabsf(p.z-cz-h/2)-h/2); }
__device__ float shape(int k,V p){
  if(k==0){ float d=mn(box(p,0,0,1.9f,5.2f,2,1.9f),mn(box(p,0,0,2.5f,2.6f,2.1f,2.5f),box(p,0,0,3.85f,5.4f,2.2f,.14f)));
    for(int i=0;i<3;i++){ float x=i==0?0:(i==1?-3.9f:3.9f),w=i==0?1.25f:.72f,h=i==0?2.6f:1.9f; float a=mn(mx(fabsf(p.x-x)-w,p.z-h),hypotf(p.x-x,p.z-h)-w); d=mx(d,-mx(a,p.y+1.2f)); }
    return mn(d,mx(hypotf(p.x,p.z-6.5f)-1.55f,fabsf(p.y)-.5f)); }
  if(k==1){ float d=mx((hypotf(p.x,p.y)-outline(cl(p.z,0,6.5f)))*.62f,p.z-6.5f); return mn(d,mn(box(p,0,0,7.15f,.24f,.2f,.85f),box(p,0,0,7.3f,.72f,.2f,.24f))); }
  if(k==2){ float r=hypotf(p.x,p.z-2.8f),d=mx(mx(r-2.7f,1.3f-r),fabsf(p.y)-.95f); float yy=p.y-cl(p.y,-2.7f,-.9f),xx=p.x/1.35f,zz=p.z-2.45f; d=mn(d,sqrtf(xx*xx+yy*yy+zz*zz)*.8f-.33f); return mn(mn(d,box(p,0,0,.3f,2.1f,1.2f,.3f)),mn(box(p,0,-1.2f,2.f,.72f,2.3f,.16f),box(p,0,-2.7f,.95f,.4f,.4f,.95f))); }
  if(k==3){ float c=sqrtf(.5f); V t={(p.x+p.y)*c,(p.y-p.x)*c,p.z}; float d=mn(box(p,0,0,.55f,2.5f,1.75f,.55f),mn(box(p,.25f,.1f,1.6f,2.15f,1.5f,.5f),box(p,-.15f,0,2.55f,1.9f,1.4f,.45f))); return mn(d,mn(tube(p,0,0,3.f,1.f,.9f),mn(box(t,0,0,4.f,1.6f,1.6f,.11f),box(p,.95f,-1.2f,3.55f,.1f,.1f,.5f)))); }
  if(k==4){ float bz=3.5f,q=cl((p.x*1.f+(p.z-1.2f)*bz)/(1.f+bz*bz),0,1),x=p.x-q,z=p.z-1.2f-q*bz; float d=sqrtf(x*x+p.y*p.y+z*z)-.3f; x=p.x-1.12f; z=p.z-5.1f; d=mn(d,sqrtf(x*x+p.y*p.y+z*z)-1.05f); d=mn(d,mn(box(p,0,0,.7f,2.2f,2.2f,.7f),tube(p,0,0,1.2f,.95f,.6f))); V m={fabsf(p.x),p.y,p.z}; return mn(d,tube(m,1.35f,-1.35f,1.3f,.48f,.4f)); }
  if(k==5){ V a={fabsf(p.x),fabsf(p.y),p.z},b={fabsf(p.x),p.y,p.z}; return mn(mn(box(a,1.4f,1.2f,1.1f,.27f,.27f,1.1f),box(b,1.4f,1.27f,3.9f,.26f,.2f,2.f)),mn(box(p,0,0,2.35f,1.67f,1.47f,.28f),box(p,0,1.27f,5.1f,1.6f,.16f,.85f))); }
  if(k==6) return mx((hypotf(p.x,p.y)-tower(cl(p.z,0,7.7f)))*.55f,p.z-7.7f);
  if(k==8){ const float S=5.f; float gx=(p.x/S+.5f)*GW-.5f,gy=GH-.5f-(p.z-.5f)/S*GW,ex=gx-cl(gx,0,GW-1.001f),ey=gy-cl(gy,0,GH-1.001f); gx-=ex; gy-=ey; int i=(int)gx,j=(int)gy; float a=gx-i,b=gy-j; const float* m=GL+j*GW+i; float e=((m[0]*(1-a)+m[1]*a)*(1-b)+(m[GW]*(1-a)+m[GW+1]*a)*b)*S+hypotf(ex,ey)*S/GW; return mn(mx(e,fabsf(p.y)-.42f)*.8f,box(p,0,0,.48f,1.9f,.8f,.48f)); }   // a letter, standing up
  if(k==9){ float d=1e9f; for(int i=0;i<5;i++){ float h=ST[i*4+2],x=p.x-ST[i*4]-ST[i*4+3]*p.z,y=p.y-ST[i*4+1]; V q={x,y,p.z}; float e=box(q,0,0,h/2,.62f-.055f*p.z,.34f,h/2)*.9f; d=mn(d,mx(e,(p.z-h+.35f+x*.55f)*.8f)); } return d; }   // standing stones in an arc, tops cut at a slant
  if(k==10){ float d=mn(box(p,0,.1f,1.5f,1.35f,1.25f,.5f),box(p,0,.1f,.9f,1.5f,1.4f,.12f)); V m={fabsf(p.x),fabsf(p.y-.1f),p.z}; d=mn(d,box(m,1.15f,1.05f,.4f,.14f,.14f,.4f)); d=mn(d,tube(p,0,-.05f,2.f,1.12f,.14f));
    float ay=-.62f,az=.785f,y=p.y-.75f,z=p.z-2.75f,t=y*ay+z*az,u=cl(t,0,2.9f),X=p.x,Y=y-t*ay,Z=z-t*az,r=sqrtf(X*X+Y*Y+Z*Z),f=u/2.9f,R=.13f+.3f*f+1.12f*f*f*f; float horn=mx(fabsf(r-R)-.09f,mx(-t,t-2.9f))*.5f; V q={p.x,p.y-.75f,p.z}; return mn(mn(d,horn),tube(q,0,0,2.f,.13f,.85f)); }   // a gramophone
  if(k==11){ float c=.80f,sn=.60f,y=p.y,z=p.z-2.9f,Y=-(y*c)-z*(-sn),V_=y*sn+z*c; Y=-y*c+z*sn; float x=fabsf(p.x),bend=.32f*sinf(cl(x/1.95f,0,1)*PI*.62f); V o={x-1.02f,V_,Y-bend}; float d=box(o,0,0,0,.98f,1.32f,.13f)*.8f; V e={p.x,V_,Y}; d=mn(d,box(e,0,0,-.17f,2.12f,1.42f,.07f)); return mn(d,mn(tube(p,0,.1f,0,.2f,2.7f),tube(p,0,.1f,0,.95f,.22f))); }   // an open book on a stand, tipped towards the reader
  if(k==12) return 1e9f;
  return mx((hypotf(p.x,p.y)-skep(cl(p.z,0,5.2f))-.16f*fabsf(sinf(p.z*PI/.7f)))*.5f,p.z-5.25f); }
__device__ float dark(int k,V q,V n){ float r;
  if(k==0){ if(q.y>-1.6f&&q.y<-1.1f&&n.y<-.5f&&q.z<4) return 1; if(q.y<-.45f&&q.z>5.02f&&n.y<-.7f){ r=hypotf(q.x,q.z-6.5f); return r>1.27f||(fabsf(q.x)<.17f&&q.z>6.33f&&q.z<7.6f)||(fabsf(q.z-6.5f)<.17f&&q.x>0&&q.x<.9f); } return 0; }
  if(k==2){ r=hypotf(q.x,q.z-2.8f); return (fabsf(q.y)<.97f&&r<1.36f&&fabsf(n.y)<.7f&&q.z>2.2f)||(n.y<-.7f&&r>1.3f&&r<1.62f)||(q.y<-1&&q.z>1.8f&&q.z<2.2f); }
  if(k==3){ float z=q.z; if(z>3.02f) return 1; int e=n.y<-.7f||fabsf(n.x)>.7f; return !(e&&((z>.18f&&z<.92f)||(z>1.24f&&z<1.96f)||(z>2.24f&&z<2.86f))); }
  if(k==4) return q.z>1.42f&&q.z<4&&hypotf(q.x,q.y)>1.2f;
  if(k==6){ float z=q.z; if(z>6.72f) return 1; if(z>5.58f) return sinf(atan2f(q.y,q.x)*6)>.8f; if(z>5.2f) return 1; return ((int)floorf(z/1.04f))%2==1; }
  if(k==7) return (q.y<0&&hypotf(q.x,q.z-.3f)<.85f)||fabsf(sinf(q.z*PI/.7f))<.3f;
  if(k==8) return q.z<.98f;
  if(k==10){ float t=(q.y-.75f)*-.62f+(q.z-2.75f)*.785f; if(q.z>1.98f&&q.z<2.3f&&hypotf(q.x,q.y+.05f)<1.14f) return hypotf(q.x,q.y+.05f)>.35f; if(t>0&&q.z>2.6f){ float X=q.x,Y=q.y-.75f+t*.62f,Z=q.z-2.75f-t*.785f; return X*n.x+Y*n.y+Z*n.z<0; } return q.z<1.05f&&q.z>.75f; }
  if(k==11){ float c=.80f,sn=.60f,z=q.z-2.9f,Y=-q.y*c+z*sn,v=q.y*sn+z*c,x=fabsf(q.x)-.18f; if(q.z<1.6f||Y<-.12f) return 1; float u=(1.02f-v)/.42f; int i=(int)floorf(u); float len=(i==0||i==2)?1.05f:1.5f; return v<1.02f&&i>=0&&i<5&&u-i<.45f&&x>.12f&&x<.12f+len; }   // five lines on each page, short, long, short, long, long
  return 0; }
extern "C" __global__ void cast(float* out,const float* sun,int N){ int id=blockIdx.x*blockDim.x+threadIdx.x; if(id>=N*N) return; float gx=((id%N)+.5f)/N*40-20,gy=((id/N)+.5f)/N*40-20; float hit=0;
  for(int k=0;k<NP&&hit==0;k++){ float C=PC[k],S=PS[k],x=gx-PX[k],y=gy-PY[k]; if(x*x+y*y>400) continue; V o={x*C+y*S,-x*S+y*C,.02f},d={sun[0]*C+sun[1]*S,-sun[0]*S+sun[1]*C,sun[2]}; float A=0,E=60,oo[3]={o.x,o.y,o.z},dd[3]={d.x,d.y,d.z};
    for(int j=0;j<3;j++){ float q=fabsf(dd[j])<1e-6f?1e-6f:dd[j],f=(LO[k*3+j]-oo[j])/q,g=(HI[k*3+j]-oo[j])/q; A=mx(A,mn(f,g)); E=mn(E,mx(f,g)); }
    float q=A+1e-3f; for(int j=0;j<90&&q<E;j++){ V p={o.x+d.x*q,o.y+d.y*q,o.z+d.z*q}; float g=shape(k,p); if(g<.004f){ hit=1; break; } q+=g; } } out[id]=hit; }
extern "C" __global__ void trace(const float* pose,float* out,unsigned char* kind,const float* shadow,int B,int W,int H,double focal_){ float focal=(float)focal_;
  int id=blockIdx.x*blockDim.x+threadIdx.x; if(id>=B*W*H) return; int b=id/(W*H),px=id%W,py=(id/W)%H;
  float ox=pose[b*3],oy=pose[b*3+1],a=pose[b*3+2],c=cosf(a),s=sinf(a),u=((px+.5f)/W*2-1)*focal,v=.10f-((py+.5f)/H*2-1)*.6f*focal;
  float dx=c+s*u,dy=s-c*u,dz=v,l=1/sqrtf(dx*dx+dy*dy+dz*dz); dx*=l; dy*=l; dz*=l; float t=1e9f,nx=0,ny=0,nz=0,dk=0; int kd=0;
  for(int k=0;k<NP;k++){ float C=PC[k],S=PS[k],x=ox-PX[k],y=oy-PY[k]; V o={x*C+y*S,-x*S+y*C,EYEH},d={dx*C+dy*S,-dx*S+dy*C,dz}; float A=0,E=t; float oo[3]={o.x,o.y,o.z},dd[3]={d.x,d.y,d.z};
    for(int j=0;j<3;j++){ float q=fabsf(dd[j])<1e-6f?1e-6f:dd[j],f=(LO[k*3+j]-oo[j])/q,g=(HI[k*3+j]-oo[j])/q; A=mx(A,mn(f,g)); E=mn(E,mx(f,g)); } if(A>=E) continue;
    float q=A+1e-3f,g=1; V p; for(int j=0;j<90&&q<E;j++){ p.x=o.x+d.x*q; p.y=o.y+d.y*q; p.z=o.z+d.z*q; g=shape(k,p); if(g<.002f) break; q+=g; } if(g>=.03f||q>=E) continue;
    float e=.02f; V n={0,0,0}; for(int j=0;j<4;j++){ float ex=(j==0||j==3)?1:-1,ey=(j>=2)?1:-1,ez=(j==1||j==3)?1:-1; V r={p.x+ex*e,p.y+ey*e,p.z+ez*e}; float f=shape(k,r); n.x+=ex*f; n.y+=ey*f; n.z+=ez*f; }
    float m=1/sqrtf(n.x*n.x+n.y*n.y+n.z*n.z+1e-12f); n.x*=m; n.y*=m; n.z*=m; t=q; nx=n.x*C-n.y*S; ny=n.x*S+n.y*C; nz=n.z; dk=dark(k,p,n); kd=7+k; }
  for(int i=0;i<NT;i++){ float R=TR[i*4+2],h=TR[i*4+3],X=(ox-TR[i*4])/R,Y=(oy-TR[i*4+1])/R,Zz=(EYEH-h*.64f)/(h*.36f),x=dx/R,y=dy/R,z=dz/(h*.36f),A=x*x+y*y+z*z,Bb=X*x+Y*y+Zz*z,Cc=X*X+Y*Y+Zz*Zz-1,q=Bb*Bb-A*Cc;
    { float X=ox-TR[i*4],Y=oy-TR[i*4+1],A=mx(dx*dx+dy*dy,1e-9f),B=X*dx+Y*dy,q=B*B-A*(X*X+Y*Y-.0625f); if(q>0){ float e=(-B-sqrtf(q))/A,z=EYEH+dz*e; if(e>0&&e<t&&z>0&&z<h*.4f){ t=e; nx=(X+dx*e)/.25f; ny=(Y+dy*e)/.25f; nz=0; dk=1; kd=6; } } }
    if(q<=0) continue; float e=(-Bb-sqrtf(q))/A; if(e<=0||e>=t) continue;
    t=e; nx=(X+x*e)/R; ny=(Y+y*e)/R; nz=(Zz+z*e)/(h*.36f); float m=1/sqrtf(nx*nx+ny*ny+nz*nz); nx*=m; ny*=m; nz*=m; dk=0; kd=6; }
  { const float M=.62f,cx=PX[12]-ox,cy=PY[12]-oy,cz=7.3f-EYEH; float along=cx*dx+cy*dy+cz*dz,off=cx*cx+cy*cy+cz*cz-along*along;      // a black hole over the sea: light is followed along its bent path round it
    if(along>0&&off<8.6f*8.6f&&along<t){ float s0=along-sqrtf(9.f*9.f-off),x=dx*s0-cx,y=dy*s0-cy,z=dz*s0-cz,vx=dx,vy=dy,vz=dz,hx=y*vz-z*vy,hy=z*vx-x*vz,hz=x*vy-y*vx,h2=hx*hx+hy*hy+hz*hz;
      float L=hypotf(PX[12],PY[12]),ux=(-PX[12]*.45f+PY[12]*.12f)/L,uy=(-PY[12]*.45f-PX[12]*.12f)/L,uz=1,ul=1/sqrtf(ux*ux+uy*uy+uz*uz); ux*=ul; uy*=ul; uz*=ul; float side=x*ux+y*uy+z*uz; int hit=0;      // the disc of hot gas is tipped a little towards the island
      for(int j=0;j<500;j++){ float r2=x*x+y*y+z*z,r=sqrtf(r2); if(r<2.02f*M){ hit=1; break; } if(r>9.4f&&x*vx+y*vy+z*vz>0) break; float dt=mn(.12f,.05f*r),a=-3*M*h2/(r2*r2*r); vx+=a*x*dt; vy+=a*y*dt; vz+=a*z*dt; float X=x+vx*dt,Y=y+vy*dt,Z=z+vz*dt,q=X*ux+Y*uy+Z*uz;
        if((q>0)!=(side>0)){ float m=side/(side-q),jx=x+(X-x)*m,jy=y+(Y-y)*m,jz=z+(Z-z)*m,R=sqrtf(jx*jx+jy*jy+jz*jz); if(R>5.6f*M&&R<7.6f){ hit=2; float w=side>0?.6f:-.6f; nx=jx/R*.8f+ux*w; ny=jy/R*.8f+uy*w; nz=jz/R*.8f+uz*w; dk=sinf(R*4.2f)>.72f; break; } }
        side=q; x=X; y=Y; z=Z; }
      if(hit){ t=along; kd=7+12; if(hit==1){ nx=-dx; ny=-dy; nz=-dz; dk=1; } } } }
  float shade=1,dist=t;
  if(dz<-1e-4f&&-EYEH/dz<t){ dist=-EYEH/dz; nx=ny=0; nz=1; dk=0; float x=ox+dx*dist,y=oy+dy*dist,r=hypotf(x,y); kd=r>ISLE+1.1f?3:(r>ISLE-.9f?4:2);
    if(kd!=3){ int way=r<2.2f; for(int k=0;k<NP;k++){ float ax=PX[k],ay=PY[k]-(k==0?2:0),q=hypotf(ax,ay),al=(x*ax+y*ay)/q; way|=al>0&&al<q&&fabsf(x*ay-y*ax)/q<.85f; } if(way) kd=5; }
    float fx=(x+20)/40*768-.5f,fy=(y+20)/40*768-.5f; if(fx>0&&fy>0&&fx<766&&fy<766){ int i=(int)fx,j=(int)fy; float p=fx-i,q=fy-j; const float* m=shadow+j*768+i; shade=1-((m[0]*(1-p)+m[1]*p)*(1-q)+(m[768]*(1-p)+m[769]*p)*q); } }
  else if(kd==0&&dz>0){ float az=atan2f(dy,dx); if(dz<(.07f+.05f*sinf(az*3+1)+.03f*sinf(az*7+2))*cl(cosf(az-2.6f)+.35f,0,1)*1.5f) kd=1; }
  int n=B*W*H; float* o=out; out[id]=nx*s-ny*c; o[id+n]=nz; o[id+2*n]=-(nx*c+ny*s); o[id+3*n]=kd<2?0:cl(1-logf(mx(dist,1.6f)/1.6f)/logf(70/1.6f),0,1); o[id+4*n]=shade; o[id+5*n]=dk; kind[id]=kd; }
'''
_k = _cast = None
_plain = ground_shadow
@torch.no_grad()
def ground_shadow(dev):                         # shadows of everything, the things only this file knows included
    global _cast
    if _cast is None: c = torch.cuda._compile_kernel(SRC, 'cast'); m = torch.empty(768, 768, device='cuda'); c(grid=((768 * 768 + 255) // 256, 1, 1), block=(256, 1, 1), args=[m, SUN.to('cuda').contiguous(), 768]); _cast = torch.maximum(_plain('cuda'), F.avg_pool2d(m[None, None], 5, 1, 2))
    return _cast
@torch.no_grad()
@torch.autocast('cuda', enabled=False)
def see(pose, w=320, h=192):
    global _k
    if _k is None: _k = torch.cuda._compile_kernel(SRC, 'trace')
    B = len(pose); out = torch.empty(6, B, h, w, device='cuda'); kind = torch.empty(B, h, w, dtype=torch.uint8, device='cuda')
    _a = [pose.float().contiguous(), out, kind, ground_shadow('cuda').contiguous(), B, w, h, math.tan(math.radians(FOV) / 2)]; _k(grid=((B * w * h + 255) // 256, 1, 1), block=(256, 1, 1), args=_a)
    return out.transpose(0, 1), kind.long()

C = lambda s: torch.tensor([int(s[i:i + 2], 16) / 255 for i in (0, 2, 4)], device='cuda')
def surfaces(o, k):                            # the colours the page uses, for looking at results here
    n = o[:, :3] * .5 + .5; I = n.movedim(1, -1).clone(); I[k == 3] = C('7fe0d2'); I[k == 4] = I[k == 4] * .55 + .45; I[k == 5] = I[k == 5] * .72 + .28; I = I * (1 - .72 * o[:, 5, ..., None]) * (.84 + .16 * o[:, 4, ..., None]); far = ((o[:, 3] * 5).clamp(0, 1))[..., None]; sky = C('d9dcf7'); I = I * far + sky * (1 - far); I[k == 0] = sky; I[k == 1] = C('b9bfee'); return I.clamp(0, 1)

if __name__ == '__main__':
    import sys, time
    from PIL import Image
    P = torch.tensor([START] + [view(k) for k in PLACES] + [(0, 0, 1.1)], device='cuda'); o, k = see(P); I = (surfaces(o, k) * 255).byte().cpu().numpy(); S = Image.new('RGB', (1220, 1240), 'white')
    for i in range(15): S.paste(Image.fromarray(I[i]).resize((400, 240), Image.BICUBIC), (i % 3 * 410, i // 3 * 250))
    S.save(sys.argv[1])
    p = scatter(192, 'cuda'); see(p); torch.cuda.synchronize(); t0 = time.time()
    for _ in range(20): see(p)
    torch.cuda.synchronize(); print('large views a second', round(192 * 20 / (time.time() - t0)))