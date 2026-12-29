// Parallel MuJoCo racing environment. No device, network, or radio support.
#include <mujoco/mujoco.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <algorithm>
#include <vector>
#include <array>
using namespace std;
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
constexpr int NG=8, OBS=22, SUB=20;
#include "camera.h"
// Article intervention. Leave all RNG draws in place, then override visibility.
static double gateSpeed=0.;
API void set_gate_speed(double v){gateSpeed=v;}
static int startGap=-1,restore=-1;
API void intervene(int first,int tick){startGap=first;restore=tick;}
static int mode=1;
static int starts[128]{}, spans[128]{};
API void mask_window(const int *s,const int *n){
  copy_n(s,128,starts);copy_n(n,128,spans);
}
static double dropout=0;
static int block=0,shift=0;
API void loss_pattern(int size,int phase){block=size;shift=phase;}
API void sensor(int m,double lost){mode=m;dropout=lost;}
struct Gate {
  double x,y,z,a,b,f,ph,rad;
  array<double,4> at(double t)const{
    double u=f*t+ph;
    return {y+a*sin(u),z+b*cos(u),a*f*cos(u),-b*f*sin(u)};
  }
};
struct Race{
  mjData* d=nullptr;
  mt19937 rng;
  Gate g[NG+1];
  double wind,phase,peak;
  Eye eye;
  double rpm[4],lag,thrustScale,drag;
  double gustTime=0,gust=0;
  int passed,steps,reason;
  double u[3],miss;
  double crossing[8][5];
  double rand1(){return uniform_real_distribution<double>(-1.,1.)(rng);}
};
static vector<Race> races;
static mjModel* model;
static double level=.15;

static double disturbance=0.,onset=-1.;
API void set_gust(double strength,double start){disturbance=strength;onset=start;}
void reset(Race& r,double L){
  auto d=r.d;
  mj_resetData(model,d);
  r.eye.clear();
  for(auto& s:r.rpm)s=sqrt(.027*9.81*.25);
  r.lag=.023+.006*r.eye.noise();
  r.thrustScale=1.+.035*r.eye.noise();
  r.drag=.155+.038*r.eye.noise();
  double x=0;
  for(int j=0;j<=NG;j++){
    x+=3.65+.5*r.rand1();
    double y=r.rand1()*(.24+1.08*L);
    double z=2.1+r.rand1()*(.16+.61*L);
    r.g[j]={x,y,z,.53*L*L*(.8+.2*r.rand1()),.33*L*L*(.8+.2*r.rand1()),1.45+.56*r.rand1(),3.14159*r.rand1(),1.23-.48*L+.055*r.rand1()};
  }
  if(gateSpeed>0)for(auto &g:r.g)g.f=gateSpeed/g.a;
  r.wind=L*(.6+.46*r.rand1());r.phase=3.14159*r.rand1();
  for(auto &c:r.crossing)fill_n(c,5,0.);
  r.passed=r.steps=r.reason=0;r.miss=r.peak=0.;
  d->qpos[0]=0.; d->qpos[1]=.32*r.rand1();d->qpos[2]=2.1+.28*r.rand1();
  d->qvel[0]=.65+.5*r.rand1();d->qvel[1]=.26*r.rand1();d->qvel[2]=.24*r.rand1();
  r.gust=disturbance;r.gustTime=onset;
  if(disturbance&&onset<0){
    r.gustTime=3.6+3.2*r.rand1();
    r.gust=disturbance*r.rand1();
  }
  r.u[0]=r.u[1]=r.u[2]=0;
}
void observe(Race& r,float* o){
  auto q=r.d->qpos,v=r.d->qvel;
  double t=r.d->time;
  auto& eye=r.eye;
  Lens cam(q+3);
  eye.begin();
  // Always consume the same sensor RNG draw, even for a timed blackout.
  bool available=eye.noise()>=dropout*2-1;
  if(block>0)available=((r.steps+shift)%(block*2))>=block;
  if(startGap>=0 && r.steps>=startGap && r.steps<startGap+10)available=false;
  if(r.steps==restore)available=true;
  int lane=int(&r-races.data());
  if(r.steps>=starts[lane] && r.steps<starts[lane]+spans[lane])available=false;
  if(available){
    for(int k=NG-1;k>=0;k--){
      auto& ring=r.g[k];auto a=ring.at(t);
      eye.ring(cam,{ring.x-q[0],a[0]-q[1],a[1]-q[2]},ring.rad,k+1);
    }
  }
  double pose[4];for(int j=0;j<4;j++)pose[j]=q[3+j]+.002*eye.noise();
  Vec self{v[0]+.045*eye.noise(),v[1]+.045*eye.noise(),v[2]+.045*eye.noise()};
  eye.estimate(Lens(pose),self,r.passed,o,mode==2);
  if(mode==0)for(int j=0;j<2;j++){
    auto& g=r.g[min(r.passed+j,NG)];
    auto a=g.at(t);
    *o++=(g.x-q[0])/4.; *o++=(a[0]-q[1])/2.;*o++=a[1]-q[2];
    *o++=a[2];*o++=a[3];*o++=g.rad;
  }
  if(mode!=0)o+=12;
  *o++=self.x/4.;*o++=self.y/3.;*o++=self.z/3.;
  *o++=pose[1]*3.;*o++=pose[2]*3.;*o++=(v[3]+eye.noise()*.02)/6.;*o++=(v[4]+eye.noise()*.02)/6.;
  for(double u:r.u)*o++=u;
}
void motors(mjData* d,double thrust,double roll,double pitch,double yaw){
  double a[]={thrust+roll-pitch+yaw,thrust-roll-pitch-yaw,thrust-roll+pitch+yaw,thrust+roll+pitch-yaw};
  for(int i=0;i<4;i++)d->ctrl[i]=clamp(a[i],0.,.115);
}
void servo(Race& r){
  auto d=r.d;auto q=d->qpos,v=d->qvel;
  double w=q[3],x=q[4],y=q[5],z=q[6];
  double tx=2*(w*y-x*z),ty=-2*(w*x+y*z),up=1-2*(x*x+y*y);
  // Stabilize desired horizontal components of the body normal, vertical force and heading.
  double force=.027*(9.81+6.*r.u[2])/max(.65,up);
  double a=.60*r.u[0], b=.60*r.u[1];
  double pitch=.045*(a-tx)-.0047*v[4];
  double roll=.045*(b-ty)+.0047*v[3];
  motors(d,force*.25,roll,pitch,-.02*z-.0045*v[5]);
}
// Optional high-rate recording for the first lane of a replay.
API void record(int id,double* out);
static double* samples=nullptr;
static int sampleCount=0, traceLane=0;
API void trace_lane(int i){ traceLane=i; }
API void trace_on(double* buffer){samples=buffer;sampleCount=0;}
API int trace_count(){return sampleCount;}
double step(Race& r,const float* act,double speed){
  if(r.reason)return 0;
  auto d=r.d;auto q=d->qpos,v=d->qvel;
  auto& g=r.g[r.passed]; auto a=g.at(d->time);
  double ox=q[0],dy=a[0]-q[1],dz=a[1]-q[2],pen=0;
  for(int j=0;j<3;j++){
    double m=clamp((double)act[j],-1.,1.);
    pen+=.008*(m-r.u[j])*(m-r.u[j])+.001*m*m;
    r.u[j]=m;
  }
  r.steps++;
  double bonus=0;
  for(int k=0;k<SUB;k++){
    double x=q[0],y=q[1],z=q[2],t=d->time;
    d->xfrc_applied[7]=.027*r.wind*sin(1.7*t+r.phase);
    if(t+1e-7>=r.gustTime&&t+1e-7<r.gustTime+.30)d->xfrc_applied[7]+=.027*r.gust;
    d->xfrc_applied[8]=.012*r.wind*cos(2.6*t+r.phase);
    servo(r);
    for(int i=0;i<4;i++){
      r.rpm[i]+=(sqrt(d->ctrl[i])-r.rpm[i])*(1-exp(-.005/r.lag));
      d->ctrl[i]=min(.115,r.thrustScale*r.rpm[i]*r.rpm[i]);
    }
    d->xfrc_applied[6]=0.;
    for(int i=0;i<3;i++)
      d->xfrc_applied[i+6]-=.027*(r.drag+.016*abs(v[i]))*v[i];
    mj_step(model,d);
    if(samples && &r==&races[traceLane] && sampleCount<4000)record(traceLane,samples+49*(sampleCount++));
    r.peak=max(r.peak,v[0]);
    if(q[2]<.12||q[2]>4.15||abs(q[1])>4.2||q[0]<-1.||q[4]*q[4]+q[5]*q[5]>.36){r.reason=2;break;}
    if(x<g.x && q[0]>=g.x){
      double f=(g.x-x)/(q[0]-x);
      auto c=g.at(t+f*.005);r.miss=hypot(y+f*(q[1]-y)-c[0],z+f*(q[2]-z)-c[1]);
      auto hit=r.crossing[r.passed];
      hit[0]=t+f*.005;hit[1]=y+f*(q[1]-y)-c[0];hit[2]=z+f*(q[2]-z)-c[1];
      hit[3]=g.rad;hit[4]=g.rad-.10-r.miss;
      if(r.miss<=g.rad-.10){
        bonus=3.0+1.0*(1-r.miss/g.rad);
        if(++r.passed==NG){r.reason=1;bonus+=5;break;}
      }else{r.reason=3;break;}
    }
  }
  if(!r.reason&&r.steps>=200)r.reason=4;
  double ey=a[0]-q[1],ez=a[1]-q[2];
  double progress=hypot(g.x-ox,hypot(dy,dz))-hypot(g.x-q[0],hypot(ey,ez));
  double off=hypot(ey,ez);
  double reward=1.1*progress+.08*(q[0]-ox)-.065-.045*min(4.,off*off)-pen-.006*(v[1]*v[1]+v[2]*v[2])+bonus;
  if(r.reason>=2)reward-=2.2+min(2.,off);
  return reward;
}
API int init_sim(int n,int seed,double*){
  char err[1024]={};
  model=mj_loadXML("quad.xml",nullptr,err,sizeof(err));
  if(!model){puts(err);return 0;}
  races.resize(n);
  for(int i=0;i<n;i++){races[i].d=mj_makeData(model);races[i].rng.seed(seed+i*7211);}
  return 1;
}
API void begin_batch(float* o,int seed,double diff){
  level=diff;
  for(size_t i=0;i<races.size();i++){
    auto& r=races[i];r.rng.seed(seed+i*7211);r.eye.gen=unsigned(seed+i*7211)^0xda7207u;reset(r,diff);observe(r,o+i*OBS);
  }
}
API void set_level(double l){level=l;}
API void batch(const float* actions,float* o,float* out,int autoreset,double speed){
  const int n=int(races.size());
  #pragma omp parallel for num_threads(4) schedule(static) if(n>=48)
  for(int i=0;i<n;i++){
    auto& r=races[i];
    double rew=step(r,actions+3*i,speed);
    auto z=out+6*i;z[0]=rew;z[1]=r.reason;z[2]=r.passed;z[3]=r.d->time;z[4]=r.peak;z[5]=r.miss;
    if(r.reason&&autoreset)reset(r,level);
    observe(r,o+i*OBS);
  }
}
// Explicit vehicle state and fitted measurements. No true gate coordinates.
API void read_state(float* out){
  for(auto &r:races){
    for(int j=0;j<7;j++)*out++=r.d->qpos[j];
    for(int j=0;j<6;j++)*out++=r.d->qvel[j];
    for(auto x:r.rpm)*out++=x;
    for(auto &tr:r.eye.tracks){
      *out++=tr.p.x;*out++=tr.p.y;*out++=tr.p.z;*out++=tr.vel.y;*out++=tr.vel.z;*out++=tr.fresh;
    }
  }
}
// Supervision for fitting the world model, never called for policy input.
API void targets(float* out){
  for(auto &r:races)for(int j=0;j<NG;j++){
    auto &g=r.g[j];auto s=g.at(r.d->time);
    *out++=g.x;
    for(auto x:s)*out++=x;
    *out++=g.rad;
  }
}
API void crossings(int id,double* dst){
  for(auto& row:races[id].crossing){copy_n(row,5,dst);dst+=5;}
}
API void ages(float* dst){
  for(auto& r:races)for(int k=0;k<2;k++){
    int j=r.passed+k;
    *dst++=j<NG && r.eye.tracks[j].seen?min(20,r.eye.tracks[j].age)*.1f:-1.f;
  }
}
API void record(int id,double* out){
  auto& r=races[id];auto d=r.d;
  *out++=d->time;
  for(int k=0;k<7;k++)*out++=d->qpos[k];
  for(int k=0;k<3;k++)*out++=d->qvel[k];
  for(int k=0;k<4;k++)*out++=d->ctrl[k];
  *out++=r.passed;*out++=r.reason;
  for(int k=0;k<NG;k++){
    auto& g=r.g[k];auto a=g.at(d->time);
    *out++=g.x;*out++=a[0];*out++=a[1];*out++=g.rad;
  }
}


API void photo(int lane,unsigned char* pixels,double* status){
  auto& r=races[lane];
  copy_n(r.eye.image,W*H,pixels);
  for(auto& tr:r.eye.tracks){
    *status++=tr.fresh;*status++=tr.seen;*status++=tr.age;
    *status++=tr.p.x;*status++=tr.p.y;*status++=tr.p.z;
  }
}
// Open-loop benchmark only. Query future centers after the prediction is saved.
API void future_labels(double dt,float* out){
  for(auto& r:races)for(int k=0;k<NG;k++){
    auto& g=r.g[k];auto c=g.at(r.d->time+dt);
    *out++=g.x;*out++=c[0];*out++=c[1];
  }
}

// Regression test only, after reset. Leaves course geometry unchanged.
API void nominal_test() {
  for(auto &r:races){r.wind=r.gust=0.;r.lag=.023;r.thrustScale=1.;r.drag=.155;}
}
