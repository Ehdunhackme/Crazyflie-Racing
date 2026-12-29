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
constexpr int NG=8, OBS=22, SUB=10;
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
  double gustTime=0,gust=0;
  int passed,steps,reason;
  double u[3],miss;
  double rand1(){return uniform_real_distribution<double>(-1.,1.)(rng);}
};
static vector<Race> races;
static mjModel* model;
static double level=.15;
static double hover[10];
static double disturbance=0.,onset=-1.;
API void set_gust(double strength,double start){disturbance=strength;onset=start;}
void reset(Race& r,double L){
  auto d=r.d;
  mj_resetData(model,d);
  double x=0;
  for(int j=0;j<=NG;j++){
    x+=3.65+.5*r.rand1();
    double y=r.rand1()*(.24+1.08*L);
    double z=2.1+r.rand1()*(.16+.61*L);
    r.g[j]={x,y,z,.53*L*L*(.8+.2*r.rand1()),.33*L*L*(.8+.2*r.rand1()),1.45+.56*r.rand1(),3.14159*r.rand1(),1.23-.48*L+.055*r.rand1()};
  }
  r.wind=L*(.6+.46*r.rand1());r.phase=3.14159*r.rand1();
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
  for(int j=0;j<2;j++){
    auto& g=r.g[min(r.passed+j,NG)];
    auto a=g.at(t);
    *o++=(g.x-q[0])/4.; *o++=(a[0]-q[1])/2.;*o++=a[1]-q[2];
    *o++=a[2];*o++=a[3];*o++=g.rad;
  }
  *o++=v[0]/4.;*o++=v[1]/3.;*o++=v[2]/3.;
  *o++=q[4]*3.;*o++=q[5]*3.;*o++=v[3]/6.;*o++=v[4]/6.;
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
void baseline(Race& r,double speed){
  // Original Lift Lab standard policy. Feed it a linear interpolation of future
  // gate centres at scheduled crossing times, exactly as in the slalom concept.
  auto d=r.d;auto q=d->qpos,v=d->qvel; auto p=hover;
  double gx=d->time*speed,gy=0,gz=2.1;
  for(int i=0;i<=NG;i++)if(gx<r.g[i].x){
    auto a=r.g[i].at(r.g[i].x/speed);
    double start=i?r.g[i-1].x:0,frac=(gx-start)/(r.g[i].x-start);
    auto b=i?r.g[i-1].at(start/speed):array<double,4>{0,2.1,0,0};
    gy=b[0]+frac*(a[0]-b[0]);gz=b[1]+frac*(a[1]-b[1]);break;
  }
  double w=q[3],x=q[4],y=q[5],z=q[6];
  double yaw=atan2(2*(w*z+x*y),1-2*(y*y+z*z)),c=cos(yaw),b=sin(yaw);
  double tx=2*(w*y-x*z),ty=-2*(w*x+y*z);
  double dx=gx-q[0],dy=gy-q[1];
  double lift=.057+.029*p[0]+.031*p[1]*(gz-q[2])+.022*p[2]*v[2]+.05*p[3]*(tx*tx+ty*ty);
  double pitch=.007*p[4]*(c*dx+b*dy)+.006*p[5]*(c*v[0]+b*v[1])+.043*p[6]*tx+.003*p[7]*v[4];
  double roll=.007*p[4]*(-b*dx+c*dy)+.006*p[5]*(-b*v[0]+c*v[1])+.043*p[6]*ty-.003*p[7]*v[3];
  motors(d,lift,roll,pitch,.008*p[8]*yaw+.0035*p[9]*v[5]);
}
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
    if(speed>0)baseline(r,speed);else servo(r);
    mj_step(model,d);
    r.peak=max(r.peak,v[0]);
    if(q[2]<.12||q[2]>4.15||abs(q[1])>4.2||q[0]<-1.||q[4]*q[4]+q[5]*q[5]>.36){r.reason=2;break;}
    if(x<g.x && q[0]>=g.x){
      double f=(g.x-x)/(q[0]-x);
      auto c=g.at(t+f*.01);r.miss=hypot(y+f*(q[1]-y)-c[0],z+f*(q[2]-z)-c[1]);
      if(r.miss<=g.rad-.07){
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
API int init_sim(int n,int seed,double* w){
  char err[1024]={};
  model=mj_loadXML("quad.xml",nullptr,err,sizeof(err));
  if(!model){puts(err);return 0;}
  copy_n(w,10,hover);races.resize(n);
  for(int i=0;i<n;i++){races[i].d=mj_makeData(model);races[i].rng.seed(seed+i*7211);}
  return 1;
}
API void begin_batch(float* o,int seed,double diff){
  level=diff;
  for(size_t i=0;i<races.size();i++){
    auto& r=races[i];r.rng.seed(seed+i*7211);reset(r,diff);observe(r,o+i*OBS);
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
