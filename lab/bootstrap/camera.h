// Body-mounted, upward pitched pinhole camera. Colour-coded hoops are the
// only high-chroma objects in the sensor render. No depth buffer is exported.
constexpr int W=112,H=84;
constexpr double F=42.,rim=.75;
struct Vec{
  double x,y,z;
  double dot(Vec b)const{return x*b.x+y*b.y+z*b.z;}
  Vec operator+(Vec b)const{return {x+b.x,y+b.y,z+b.z};}
  Vec operator*(double s)const{return{x*s,y*s,z*s};}
};
struct Lens{
  Vec forward,left,up;
  Lens(const double* q){
    auto w=q[0],x=q[1],y=q[2],z=q[3];
    Vec a{1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w)};
    Vec b{2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)};
    Vec c{2*(x*z+y*w),2*(y*z-x*w),1-2*(x*x+y*y)};
    forward=a*cos(.19)+c*sin(.19);left=b;up=c*cos(.19)+a*(-sin(.19));
  }
  Vec ray(double u,double v)const{
    return forward+left*((W/2-u)/F)+up*((H/2-v)/F);
  }
};
struct Fit{
  double n=0,y=0,z=0,yy=0,zz=0,yz=0,yr=0,zr=0;
  void add(double a,double b){
    n++;y+=a;z+=b;yy+=a*a;zz+=b*b;yz+=a*b;
    yr+=a*(a*a+b*b);zr+=b*(a*a+b*b);
  }
  bool solve(Vec& p)const{
    if(n<10)return false;
    double a=yy-y*y/n,b=yz-y*z/n,d=zz-z*z/n,det=a*d-b*b;
    if(det<.025*(a+d)*(a+d))return false;
    double f=(yr-(yy+zz)*y/n)/2,g=(zr-(yy+zz)*z/n)/2;
    double u=(d*f-b*g)/det,v=(a*g-b*f)/det;
    double r2=(yy+zz-2*u*y-2*v*z)/n+u*u+v*v;
    if(r2<.0025||r2>9.)return false;
    double x=rim/sqrt(r2);
    p={x,u*x,v*x};
    return abs(p.y)<5&&abs(p.z)<4.5;
  }
};
// Exposed for post-training tracker sensitivity tests. Training used 5.
static int cutoff=5;
API void set_cutoff(int n){cutoff=n;}
struct Track{
  Vec p{},vel{};
  int age=0,seen=0;
  bool fresh=false;
  void update(const Fit& fit,Vec self){
    if(seen){p=p+(vel+self*(-1))*.1;age++;}
    Vec meas{};
    fresh=fit.solve(meas);
    if(!fresh)return;
    Vec e=meas+p*(-1);
    if(seen&&age<=cutoff&&(abs(e.x)>1.55||abs(e.y)>1.2||abs(e.z)>1.2)){fresh=false;return;}
    if(!seen||age>cutoff){p=meas;vel={};}
    else{
      p=p+e*.76;
      double gain=1.95/age;
      vel={0,clamp(vel.y*.81+gain*e.y,-1.1,1.1),clamp(vel.z*.81+gain*e.z,-.75,.75)};
    }
    age=0;seen++;
  }
};
struct Eye{
  unsigned char image[W*H]{};
  Track tracks[NG]{};
  unsigned gen=1;
  double noise(){gen=1664525*gen+1013904223;return double(gen)/2147483648.-1.;}
  void clear(){for(auto& t:tracks)t=Track{};}
  void begin(){std::fill_n(image,W*H,(unsigned char)0);}
  void ring(const Lens& cam,Vec delta,double radius,int pigment){
    if(delta.x<.18||delta.x>11.5)return;
    // Sample the circumference in 3D and rasterize each point through the lens.
    static const auto table=[]{
      array<Vec,384> t{};
      for(int i=0;i<384;i++){double a=i*6.28318530718/384.;t[i]={0,cos(a),sin(a)};}
      return t;
    }();
    int step=delta.x>4?4:delta.x>1.6?2:1;
    for(int i=0;i<384;i+=step){
      Vec p=delta+table[i]*radius;
      double depth=cam.forward.dot(p);
      if(depth<.08)continue;
      double k=F/depth,u=W*.5-k*cam.left.dot(p),v=H*.5-k*cam.up.dot(p);
      if(u<0||u>=W||v<0||v>=H)continue;
      int x=int(u),y=int(v);
      image[y*W+x]=pigment;
      if(k>.96/.035&&x>0&&x<W-1&&y>0&&y<H-1){
        image[y*W+x+1]=image[y*W+x-1]=image[(y+1)*W+x]=image[(y-1)*W+x]=pigment;
      }
    }
  }
  // Only pixels, estimated attitude, self velocity and gate counter enter here.
  void estimate(const Lens& cam,Vec self,int counter,float* out,bool noMemory){
    Fit fits[NG];
    for(int i=0;i<W*H;i++)if(image[i]){
      Vec d=cam.ray(i%W+.5,i/W+.5);
      if(d.x>.17)fits[image[i]-1].add(d.y/d.x,d.z/d.x);
    }
    for(int j=0;j<NG;j++){
      if(noMemory)tracks[j]=Track{};
      tracks[j].update(fits[j],self);
    }
    for(int k=0;k<2;k++){
      int j=counter+k;
      Track t=j<NG?tracks[j]:Track{};
      if(!t.seen)t.p={k?5.4:2.4,0,0};
      *out++=clamp(t.p.x/4.,-.4,2.7);*out++=t.p.y/2.;*out++=t.p.z;
      *out++=t.vel.y;*out++=t.vel.z;*out++=rim;
    }
  }
};
