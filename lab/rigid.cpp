// Differentiable 100 ms transition. Mirrors quad.xml + race.cpp in free flight.
// Jacobians by centered perturbation of state, attitude, motors and command.
#include <cmath>
#include <algorithm>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using namespace std;
static void evolve(double *s,const double *u){
  double *q=s+3,*v=s+7,*w=s+10,*m=s+13;
  constexpr double dt=.005,I=2.3951e-5,J=3.2347e-5;
  double beta=1-exp(-dt/.023);
  for(int k=0;k<20;k++){
    double a=q[0],b=q[1],c=q[2],d=q[3];
    double axis[]={2*(a*c+b*d),2*(c*d-a*b),1-2*(b*b+c*c)};
    double f=.027*(9.81+6*u[2])/max(.65,axis[2])*.25;
    // Match the servo's feedback convention separately from the world thrust axis.
    double tx=2*(a*c-b*d),ty=-2*(a*b+c*d);
    double pr=.045*(.60*u[0]-tx)-.0047*w[1];
    double ro=.045*(.60*u[1]-ty)+.0047*w[0];
    double ya=-.02*d-.0045*w[2];
    double l[]={f+ro-pr+ya,f-ro-pr-ya,f-ro+pr+ya,f+ro+pr-ya};
    double total=0;
    for(int i=0;i<4;i++){
      m[i]+=beta*(sqrt(clamp(l[i],0.,.115))-m[i]);
      l[i]=m[i]*m[i];total+=l[i];
    }
    for(int i=0;i<3;i++){
      v[i]+=dt*(axis[i]*total/.027-(i==2?9.81:0.)-(.155+.016*abs(v[i]))*v[i]);
      s[i]+=dt*v[i];
    }
    // Roll moment is sum(y_i F_i). quad.xml has y = (-,+,+,-) for fr, fl, rl, rr.
    double dwx=(.032*(-l[0]+l[1]+l[2]-l[3])-(J-I)*w[1]*w[2])/I;
    double dwy=(.032*(-l[0]-l[1]+l[2]+l[3])+(J-I)*w[0]*w[2])/I;
    w[0]+=dt*dwx;w[1]+=dt*dwy;w[2]+=dt*.0059*(l[0]-l[1]+l[2]-l[3])/J;
    double rate=sqrt(w[0]*w[0]+w[1]*w[1]+w[2]*w[2]);
    double step=rate>1e-10 ? sin(.5*dt*rate)/rate : .5*dt;
    double x=step*w[0],y=step*w[1],z=step*w[2],r=cos(.5*dt*rate);
    double norm=1/sqrt(a*a+b*b+c*c+d*d);
    q[0]=(a*r-b*x-c*y-d*z)*norm;q[1]=(b*r+a*x+c*z-d*y)*norm;
    q[2]=(c*r+a*y+d*x-b*z)*norm;q[3]=(d*r+a*z+b*y-c*x)*norm;
  }
}
API void dynamics(int n,const float* X,float* Y,float* grad){
  #pragma omp parallel for num_threads(4) schedule(static) if(n>=48)
  for(int k=0;k<n;k++){
    double base[20],s[20],t[20];
    copy_n(X+k*20,20,base);
    copy_n(base,20,s);evolve(s,s+17);copy_n(s,17,Y+k*17);
    if(!grad)continue;
    for(int j=0;j<20;j++){
      float *g=grad+340*k+17*j;
      if(j<3){fill_n(g,17,0.f);g[j]=1;continue;}
      constexpr double h=1e-5;
      copy_n(base,20,s);copy_n(base,20,t);s[j]+=h;t[j]-=h;
      evolve(s,s+17);evolve(t,t+17);
      for(int i=0;i<17;i++)g[i]=float((s[i]-t[i])/(2*h));
    }
  }
}
